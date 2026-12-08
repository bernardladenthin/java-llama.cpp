// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
//
// DeepSeek-V2/V3's decoder (arch "deepseek2", also Kimi K2 and GLM 4.7 Flash) against an independent
// double-precision reference written from DeepSeek's own implementation (modeling_deepseek_v2.py of the
// Hugging Face checkpoints: DeepseekV2Attention, DeepseekV2YarnRotaryEmbedding, the MoE gate of V3) -- not
// from llama.cpp, whose graph absorbs the nope half of the keys into the query and keeps one latent row per
// token in its cache, where the reference decompresses every key and value per head.
//
// The model is the generator's tiny_model_spec::deepseek2() (three layers: a dense one, then four experts
// behind a sigmoid router with a selection bias plus a shared expert), with a selection bias that chooses and
// norm weights that are not one (the generator writes both as ones), read back from its GGUF. The CApiDeepseek2
// tests of test_c_api.cpp compare the model only with itself (cached against restored, one batch against one
// token at a time, two slots, YaRN against a file with its query folded); this file holds the absolute numbers:
//
//  - the latent attention: the query through its low rank and norm, the latent through its norm, attn_k_b and
//    attn_v_b in the layout the converter writes, RoPE over the last rope dimensions of each head and of the one
//    shared key row, the norms of the query's rank and of the latent, and the softmax scale 1/sqrt(nope + rope)
//    -- the generator keeps the sizes apart (query rank 28, latent 16, rope 8, a cached key row 24, a head's query
//    and key 20; only nope == v == 12, as in the real models), so a size taken for another one is off;
//  - YaRN with DeepSeek's magnitude (b12865, #33314): mscale == mscale_all_dim, so cos and sin keep magnitude 1
//    and the softmax scale is multiplied by (1 + 0.1 mscale_all_dim ln factor)^2; the frequencies of the YaRN
//    ramp, which an original context of 4096 makes fractional for one pair;
//  - the router of V3: experts chosen by sigmoid + selection bias, weighted by the sigmoid alone, normalised and
//    scaled by routed_scaling_factor, plus the shared expert.
//
// A red comparison means llama.cpp computes something else than DeepSeek's reference -- a finding, not a test
// to adjust.

#include "llama.h"
#include "ggml.h"
#include "gguf.h"

#include "tiny_llama_gguf.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace jllama_test;

namespace {

using Vec = std::vector<double>;

constexpr double RMS_EPS = 1e-5;              // what the generator writes
constexpr double ROPE_BASE = 10000.0;         // llama.cpp's default, the generator writes no rope.freq_base
constexpr double ROUTED_SCALE = 2.0;          // expert_weights_scale (routed_scaling_factor)
constexpr double PI = 3.14159265358979323846; // M_PI needs _USE_MATH_DEFINES on MSVC

// the weights of a GGUF file, read back
struct Gguf {
    ggml_context *ctx = nullptr;
    gguf_context *g = nullptr;
    Gguf() = default;
    Gguf(const Gguf &) = delete;
    Gguf &operator=(const Gguf &) = delete;
    ~Gguf() {
        if (g != nullptr) {
            gguf_free(g);
        }
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
    bool open(const std::string &path) {
        gguf_init_params params = {false, &ctx};
        g = gguf_init_from_file(path.c_str(), params);
        return g != nullptr && ctx != nullptr;
    }
    const ggml_tensor *t(const std::string &name) const {
        const ggml_tensor *t = ggml_get_tensor(ctx, name.c_str());
        EXPECT_NE(t, nullptr) << name;
        if (t != nullptr) {
            EXPECT_EQ(t->type, GGML_TYPE_F32) << name;
        }
        return t;
    }
    uint32_t u32(const std::string &key) const {
        const int64_t id = gguf_find_key(g, key.c_str());
        EXPECT_GE(id, 0) << key;
        return id < 0 ? 0 : gguf_get_val_u32(g, id);
    }
};

double at(const ggml_tensor *t, int64_t i) { return static_cast<const float *>(t->data)[i]; }

// W x for a weight of ne {in, out}: out[o] = sum_i W[i + in * o] x[i]; a 3-D weight takes its matrix `slice`
Vec matvec(const ggml_tensor *w, const Vec &x, int64_t slice = 0) {
    const int64_t in = w->ne[0], out = w->ne[1];
    EXPECT_EQ(static_cast<int64_t>(x.size()), in) << ggml_get_name(w);
    Vec y(static_cast<size_t>(out), 0.0);
    const int64_t base = slice * in * out;
    for (int64_t o = 0; o < out; ++o) {
        double s = 0.0;
        for (int64_t i = 0; i < in; ++i) {
            s += at(w, base + i + in * o) * x[static_cast<size_t>(i)];
        }
        y[static_cast<size_t>(o)] = s;
    }
    return y;
}

Vec rms_norm(const Vec &x, const ggml_tensor *w) {
    double ss = 0.0;
    for (double v : x) {
        ss += v * v;
    }
    const double r = 1.0 / std::sqrt(ss / static_cast<double>(x.size()) + RMS_EPS);
    Vec y(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        y[i] = x[i] * r * at(w, static_cast<int64_t>(i));
    }
    return y;
}

double silu(double x) { return x / (1.0 + std::exp(-x)); }
double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// down(silu(gate x) * up x) -- with `slice` an expert of the stacked tensors
Vec swiglu(const ggml_tensor *gate, const ggml_tensor *up, const ggml_tensor *down, const Vec &x, int64_t slice = 0) {
    Vec g = matvec(gate, x, slice);
    const Vec u = matvec(up, x, slice);
    for (size_t i = 0; i < g.size(); ++i) {
        g[i] = silu(g[i]) * u[i];
    }
    return matvec(down, g, slice);
}

struct Yarn {
    double factor = 1.0;      // rope.scaling.factor; 1: plain RoPE
    double mscale_all = 0.0;  // mscale_all_dim of the config (= mscale), yarn_log_multiplier / 0.1
    double orig_ctx = 4096.0; // original_max_position_embeddings
};

// DeepseekV2YarnRotaryEmbedding's inverse frequencies (yarn_find_correction_range, yarn_linear_ramp_mask with
// beta_fast 32 and beta_slow 1); with factor 1 the plain ones
Vec inverse_frequencies(int dim, const Yarn &yarn) {
    Vec inv(static_cast<size_t>(dim / 2));
    const auto correction_dim = [&](double rotations) {
        return (dim * std::log(yarn.orig_ctx / (rotations * 2.0 * PI))) / (2.0 * std::log(ROPE_BASE));
    };
    const double low = std::max(std::floor(correction_dim(32.0)), 0.0);
    double high = std::min(std::ceil(correction_dim(1.0)), static_cast<double>(dim - 1));
    if (low == high) {
        high += 0.001;
    }
    for (int i = 0; i < dim / 2; ++i) {
        const double extra = 1.0 / std::pow(ROPE_BASE, (2.0 * i) / dim);
        if (yarn.factor == 1.0) {
            inv[static_cast<size_t>(i)] = extra;
            continue;
        }
        const double inter = extra / yarn.factor;
        const double ramp = std::min(std::max((i - low) / (high - low), 0.0), 1.0);
        const double mask = 1.0 - ramp; // inv_freq_mask: 1 extrapolates (the fast pairs), 0 interpolates
        inv[static_cast<size_t>(i)] = inter * (1.0 - mask) + extra * mask;
    }
    return inv;
}

// rotates x[off .. off + dim) at position pos. DeepSeek's apply_rotary_pos_emb de-interleaves a head before
// rotate_half, i.e. it rotates the pairs (2i, 2i + 1) by the frequency of pair i, with cos and sin of magnitude
// get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dim) = 1 (the configs set both alike).
void rope(Vec &x, size_t off, int dim, int pos, const Vec &inv) {
    for (int i = 0; i < dim / 2; ++i) {
        const double th = pos * inv[static_cast<size_t>(i)];
        const double c = std::cos(th), s = std::sin(th);
        const double a = x[off + 2 * i], b = x[off + 2 * i + 1];
        x[off + 2 * i] = a * c - b * s;
        x[off + 2 * i + 1] = a * s + b * c;
    }
}

// the logits of every position of `tokens`, causal, as DeepSeek's implementation computes them
std::vector<Vec> reference(const Gguf &m, const std::vector<llama_token> &tokens, const Yarn &yarn) {
    const std::string a = "deepseek2.";
    const int n_layer = static_cast<int>(m.u32(a + "block_count"));
    const int n_head = static_cast<int>(m.u32(a + "attention.head_count"));
    const int n_dense = static_cast<int>(m.u32(a + "leading_dense_block_count"));
    const int n_used = static_cast<int>(m.u32(a + "expert_used_count"));
    const int kv_lora = static_cast<int>(m.u32(a + "attention.kv_lora_rank"));
    const int rope_dim = static_cast<int>(m.u32(a + "rope.dimension_count"));
    const int qk_head = static_cast<int>(m.u32(a + "attention.key_length_mla")); // nope + rope
    const int nope = qk_head - rope_dim;
    const int v_dim = static_cast<int>(m.u32(a + "attention.value_length_mla"));
    const Vec inv = inverse_frequencies(rope_dim, yarn);
    // DeepseekV2Attention: softmax_scale = q_head_dim^-0.5, times yarn_get_mscale(factor, mscale_all_dim)^2
    double scale = 1.0 / std::sqrt(static_cast<double>(qk_head));
    if (yarn.factor > 1.0 && yarn.mscale_all != 0.0) {
        const double ms = 0.1 * yarn.mscale_all * std::log(yarn.factor) + 1.0;
        scale *= ms * ms;
    }

    const ggml_tensor *embd = m.t("token_embd.weight");
    const int64_t n_embd = embd->ne[0];
    const size_t n = tokens.size();
    std::vector<Vec> x(n);
    for (size_t t = 0; t < n; ++t) {
        x[t].resize(static_cast<size_t>(n_embd));
        for (int64_t i = 0; i < n_embd; ++i) {
            x[t][static_cast<size_t>(i)] = at(embd, tokens[t] * n_embd + i);
        }
    }
    for (int il = 0; il < n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const ggml_tensor *k_b = m.t(p + "attn_k_b.weight"); // {nope, kv_lora, n_head}
        const ggml_tensor *v_b = m.t(p + "attn_v_b.weight"); // {kv_lora, v, n_head}
        std::vector<Vec> q(n), k_nope(n), k_pe(n), v(n);
        for (size_t t = 0; t < n; ++t) {
            const Vec h = rms_norm(x[t], m.t(p + "attn_norm.weight"));
            q[t] = matvec(m.t(p + "attn_q_b.weight"),
                          rms_norm(matvec(m.t(p + "attn_q_a.weight"), h), m.t(p + "attn_q_a_norm.weight")));
            for (int hd = 0; hd < n_head; ++hd) {
                rope(q[t], static_cast<size_t>(hd * qk_head + nope), rope_dim, static_cast<int>(t), inv);
            }
            const Vec kv = matvec(m.t(p + "attn_kv_a_mqa.weight"), h); // the latent, then the shared rope key
            const Vec c = rms_norm(Vec(kv.begin(), kv.begin() + kv_lora), m.t(p + "attn_kv_a_norm.weight"));
            k_pe[t] = Vec(kv.begin() + kv_lora, kv.end());
            rope(k_pe[t], 0, rope_dim, static_cast<int>(t), inv);
            // kv_b_proj, split per head into the nope rows of the key and the rows of the value
            k_nope[t].assign(static_cast<size_t>(n_head * nope), 0.0);
            v[t].assign(static_cast<size_t>(n_head * v_dim), 0.0);
            for (int hd = 0; hd < n_head; ++hd) {
                for (int mm = 0; mm < kv_lora; ++mm) {
                    for (int k = 0; k < nope; ++k) {
                        k_nope[t][static_cast<size_t>(hd * nope + k)] +=
                            at(k_b, k + nope * (mm + kv_lora * hd)) * c[static_cast<size_t>(mm)];
                    }
                    for (int j = 0; j < v_dim; ++j) {
                        v[t][static_cast<size_t>(hd * v_dim + j)] +=
                            at(v_b, mm + kv_lora * (j + v_dim * hd)) * c[static_cast<size_t>(mm)];
                    }
                }
            }
        }
        for (size_t t = 0; t < n; ++t) {
            Vec o(static_cast<size_t>(n_head * v_dim), 0.0);
            for (int hd = 0; hd < n_head; ++hd) {
                Vec score(t + 1);
                for (size_t s = 0; s <= t; ++s) {
                    double d = 0.0;
                    for (int k = 0; k < nope; ++k) {
                        d +=
                            q[t][static_cast<size_t>(hd * qk_head + k)] * k_nope[s][static_cast<size_t>(hd * nope + k)];
                    }
                    for (int k = 0; k < rope_dim; ++k) {
                        d += q[t][static_cast<size_t>(hd * qk_head + nope + k)] * k_pe[s][static_cast<size_t>(k)];
                    }
                    score[s] = d * scale;
                }
                const double mx = *std::max_element(score.begin(), score.end());
                double sum = 0.0;
                for (double &e : score) {
                    e = std::exp(e - mx);
                    sum += e;
                }
                for (size_t s = 0; s <= t; ++s) {
                    for (int j = 0; j < v_dim; ++j) {
                        o[static_cast<size_t>(hd * v_dim + j)] +=
                            score[s] / sum * v[s][static_cast<size_t>(hd * v_dim + j)];
                    }
                }
            }
            const Vec attn = matvec(m.t(p + "attn_output.weight"), o);
            for (size_t i = 0; i < attn.size(); ++i) {
                x[t][i] += attn[i];
            }
        }
        for (size_t t = 0; t < n; ++t) {
            const Vec h = rms_norm(x[t], m.t(p + "ffn_norm.weight"));
            Vec ffn;
            if (il < n_dense) {
                ffn = swiglu(m.t(p + "ffn_gate.weight"), m.t(p + "ffn_up.weight"), m.t(p + "ffn_down.weight"), h);
            } else {
                // DeepSeek-V3's MoEGate: experts chosen by sigmoid + e_score_correction_bias, weighted by the
                // sigmoid alone, normalised (norm_topk_prob) and times routed_scaling_factor
                const Vec logits = matvec(m.t(p + "ffn_gate_inp.weight"), h);
                const ggml_tensor *bias = m.t(p + "exp_probs_b.bias");
                Vec prob(logits.size()), choice(logits.size());
                for (size_t e = 0; e < logits.size(); ++e) {
                    prob[e] = sigmoid(logits[e]);
                    choice[e] = prob[e] + at(bias, static_cast<int64_t>(e));
                }
                std::vector<int> order(logits.size());
                std::iota(order.begin(), order.end(), 0);
                std::stable_sort(order.begin(), order.end(), [&](int l, int r) {
                    return choice[static_cast<size_t>(l)] > choice[static_cast<size_t>(r)];
                });
                double wsum = 0.0;
                for (int i = 0; i < n_used; ++i) {
                    wsum += prob[static_cast<size_t>(order[static_cast<size_t>(i)])];
                }
                ffn = swiglu(m.t(p + "ffn_gate_shexp.weight"), m.t(p + "ffn_up_shexp.weight"),
                             m.t(p + "ffn_down_shexp.weight"), h);
                for (int i = 0; i < n_used; ++i) {
                    const int e = order[static_cast<size_t>(i)];
                    const double w = prob[static_cast<size_t>(e)] / wsum * ROUTED_SCALE;
                    const Vec out = swiglu(m.t(p + "ffn_gate_exps.weight"), m.t(p + "ffn_up_exps.weight"),
                                           m.t(p + "ffn_down_exps.weight"), h, e);
                    for (size_t j = 0; j < out.size(); ++j) {
                        ffn[j] += w * out[j];
                    }
                }
            }
            for (size_t i = 0; i < ffn.size(); ++i) {
                x[t][i] += ffn[i];
            }
        }
    }
    std::vector<Vec> logits(n);
    for (size_t t = 0; t < n; ++t) {
        logits[t] = matvec(m.t("output.weight"), rms_norm(x[t], m.t("output_norm.weight")));
    }
    return logits;
}

struct Loaded {
    llama_model *model = nullptr;
    llama_context *ctx = nullptr;
    Loaded() = default;
    Loaded(const Loaded &) = delete;
    Loaded &operator=(const Loaded &) = delete;
    ~Loaded() {
        if (ctx != nullptr) {
            llama_free(ctx);
        }
        if (model != nullptr) {
            llama_model_free(model);
        }
    }
};

void quiet_log(ggml_log_level, const char *, void *) {}

bool load(const std::string &path, int yarn_orig_ctx, Loaded &out) {
    llama_backend_init();
    llama_log_set(quiet_log, nullptr);
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    // the CPU alone: an RPC server another test of the same process registered stays a device
    static ggml_backend_dev_t no_devices[] = {nullptr};
    mp.devices = no_devices;
    out.model = llama_model_load_from_file(path.c_str(), mp);
    llama_log_set(nullptr, nullptr);
    if (out.model == nullptr) {
        return false;
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 64;
    cp.n_batch = 64;
    cp.n_ubatch = 64;
    cp.n_seq_max = 1;
    cp.n_threads = 2;
    cp.n_threads_batch = 2;
    cp.yarn_orig_ctx = static_cast<uint32_t>(yarn_orig_ctx);
    // an F32 cache and no flash attention: the reference is double precision (see test_kolibri1.cpp)
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.op_offload = false;
    out.ctx = llama_init_from_model(out.model, cp);
    return out.ctx != nullptr;
}

llama_batch_ext *make_batch(llama_context *ctx, const llama_token *tokens, size_t n, llama_pos first) {
    llama_batch_ext *batch = llama_batch_ext_init(ctx);
    for (size_t i = 0; i < n; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos pos = first + static_cast<llama_pos>(i);
        if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos) ||
            !llama_batch_ext_set_output_logits(batch, idx, true)) {
            llama_batch_ext_free(batch);
            return nullptr;
        }
    }
    return batch;
}

int n_vocab(const Loaded &m) { return llama_vocab_n_tokens(llama_model_get_vocab(m.model)); }

// the logits of every position: the whole sequence in one batch
std::vector<std::vector<float>> run_batch(Loaded &m, const std::vector<llama_token> &tokens) {
    std::vector<std::vector<float>> res;
    llama_batch_ext *batch = make_batch(m.ctx, tokens.data(), tokens.size(), 0);
    if (batch != nullptr && llama_process(m.ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0) {
        for (size_t i = 0; i < tokens.size(); ++i) {
            const float *l = llama_get_logits_ith(m.ctx, static_cast<int32_t>(i));
            res.emplace_back(l, l + n_vocab(m));
        }
    }
    llama_batch_ext_free(batch);
    return res;
}

// the logits of every position: token by token through the latent cache
std::vector<std::vector<float>> run_incremental(Loaded &m, const std::vector<llama_token> &tokens) {
    llama_memory_clear(llama_get_memory(m.ctx), true);
    std::vector<std::vector<float>> res;
    for (size_t i = 0; i < tokens.size(); ++i) {
        llama_batch_ext *batch = make_batch(m.ctx, &tokens[i], 1, static_cast<llama_pos>(i));
        const bool ok = batch != nullptr && llama_process(m.ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0;
        llama_batch_ext_free(batch);
        if (!ok) {
            res.clear();
            break;
        }
        const float *l = llama_get_logits_ith(m.ctx, 0);
        res.emplace_back(l, l + n_vocab(m));
    }
    return res;
}

double max_abs_diff(const std::vector<std::vector<float>> &got, const std::vector<Vec> &want) {
    double d = 0.0;
    for (size_t t = 0; t < want.size(); ++t) {
        for (size_t i = 0; i < want[t].size(); ++i) {
            d = std::max(d, std::fabs(static_cast<double>(got[t][i]) - want[t][i]));
        }
    }
    return d;
}

double max_abs_diff(const std::vector<Vec> &a, const std::vector<Vec> &b) {
    double d = 0.0;
    for (size_t t = 0; t < a.size(); ++t) {
        for (size_t i = 0; i < a[t].size(); ++i) {
            d = std::max(d, std::fabs(a[t][i] - b[t][i]));
        }
    }
    return d;
}

double max_abs(const std::vector<Vec> &v) {
    double m = 0.0;
    for (const Vec &r : v) {
        for (double x : r) {
            m = std::max(m, std::fabs(x));
        }
    }
    return m;
}

// 20 positions: past the window of the generator's other tests, and every pair of the rope part turns
const std::vector<llama_token> TOKENS = {3,  141, 59, 26,  53,  58,  97,  93, 238, 46,
                                         26, 43,  72, 101, 108, 108, 111, 44, 32,  87};

// the generator's deepseek2 with YaRN when factor > 1
// Every norm weight of the file 1 + N(0, 0.5): the generator writes the 1-D tensors as ones, which leave a norm
// weight read for another place, or not at all, unseen. Returns the new file and removes the old one.
std::string with_noisy_norms(const std::string &src) {
    ggml_context *data = nullptr;
    gguf_init_params params = {false, &data};
    gguf_context *in = gguf_init_from_file(src.c_str(), params);
    if (in == nullptr) {
        return std::string();
    }
    std::mt19937 rng(23);
    portable_normal dist(1.0f, 0.5f);
    const std::string suffix = "norm.weight";
    gguf_context *out = gguf_init_empty();
    gguf_set_kv(out, in);
    for (int64_t i = 0; i < gguf_get_n_tensors(in); ++i) {
        const std::string name = gguf_get_tensor_name(in, i);
        ggml_tensor *t = ggml_get_tensor(data, name.c_str());
        if (name.size() >= suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
            float *w = static_cast<float *>(t->data);
            for (int64_t j = 0; j < ggml_nelements(t); ++j) {
                w[j] = dist(rng);
            }
        }
        gguf_add_tensor(out, t);
    }
    const std::string dst = src + ".norms.gguf";
    const bool written = gguf_write_to_file(out, dst.c_str(), false);
    gguf_free(out);
    gguf_free(in);
    ggml_free(data);
    std::error_code ignored;
    std::filesystem::remove(src, ignored);
    return written ? dst : std::string();
}

// the generator's deepseek2 with a selection bias that chooses (a bias of ones, the generator's default, biases
// every expert alike), norm weights that are not one, and YaRN when factor > 1
std::string write_model(const Yarn &yarn, const std::string &prefix) {
    tiny_model_spec spec = tiny_model_spec::deepseek2(prefix);
    spec.expert_selection_bias = {0.6f, -0.6f, 0.3f, -0.3f};
    if (yarn.factor > 1.0) {
        spec.extra_str = {{"rope.scaling.type", "yarn"}};
        spec.extra_f32 = {{"rope.scaling.factor", static_cast<float>(yarn.factor)},
                          {"rope.scaling.yarn_log_multiplier", static_cast<float>(0.1 * yarn.mscale_all)}};
    }
    return with_noisy_norms(write_tiny_llama_gguf(spec));
}

void expect_matches_reference(const Yarn &yarn, const std::string &prefix) {
    const std::string path = write_model(yarn, prefix);
    ASSERT_FALSE(path.empty());
    {
        Gguf weights;
        ASSERT_TRUE(weights.open(path));
        const std::vector<Vec> want = reference(weights, TOKENS, yarn);
        if (yarn.factor > 1.0) {
            // the comparison could pass with the scaling ignored on both sides: the reference's YaRN is far
            // from the plain RoPE of the same weights
            EXPECT_GT(max_abs_diff(want, reference(weights, TOKENS, Yarn{})), 1e-2 * std::max(1.0, max_abs(want)));
        }
        Loaded m;
        ASSERT_TRUE(load(path, static_cast<int>(yarn.orig_ctx), m)) << "the library did not load the deepseek2 GGUF";
        ASSERT_EQ(static_cast<size_t>(n_vocab(m)), want[0].size());
        // With an F32 cache the library matches the double reference to ~1e-6 relative; 1e-4 keeps a wide
        // margin and stays far below a wrong scale, rope or router.
        const double tol = 1e-4 * std::max(1.0, max_abs(want));
        const auto batch = run_batch(m, TOKENS);
        ASSERT_EQ(batch.size(), TOKENS.size());
        std::printf("deepseek2 (factor %.0f): one batch %.3g, token by token ", yarn.factor, max_abs_diff(batch, want));
        EXPECT_LT(max_abs_diff(batch, want), tol) << "one batch";
        const auto inc = run_incremental(m, TOKENS);
        ASSERT_EQ(inc.size(), TOKENS.size());
        std::printf("%.3g (tolerance %.3g)\n", max_abs_diff(inc, want), tol);
        EXPECT_LT(max_abs_diff(inc, want), tol) << "token by token through the latent cache";
    }
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
}

} // namespace

TEST(Deepseek2, TheLatentAttentionAndTheRouterMatchTheReference) {
    expect_matches_reference(Yarn{}, "jllama-deepseek2-reference");
}

TEST(Deepseek2, YarnWithDeepSeeksMagnitudeMatchesTheReference) {
    // DeepSeek-V2's own values: factor 40, mscale = mscale_all_dim = 0.707; an original context of 4096 puts the
    // third pair of the rope part half way up the ramp
    expect_matches_reference(Yarn{40.0, 0.707, 4096.0}, "jllama-deepseek2-reference-yarn");
}
