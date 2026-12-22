// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

// Helpers of the tests that drive llama.h directly, without the C API: a model loaded quietly on the CPU alone, the
// parameters of a CPU context, the decode of one or several sequences with the logits of their outputs, the
// comparison of logits, a deterministic token list, the double-precision primitives the reference implementations
// (test_kolibri1.cpp, test_deepseek2.cpp) are written with, and the contexts, inputs and compute of the tests that
// run one ggml op on the CPU.

#pragma once

#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace jllama_test {

// a logger that drops every line
inline void quiet_log(ggml_log_level, const char *, void *) {}

// llama's log dropped for the life of the guard, the default logger afterwards
struct quiet_llama_log {
    quiet_llama_log() { llama_log_set(quiet_log, nullptr); }
    ~quiet_llama_log() { llama_log_set(nullptr, nullptr); }
    quiet_llama_log(const quiet_llama_log &) = delete;
    quiet_llama_log &operator=(const quiet_llama_log &) = delete;
};

// The model at path on the CPU alone, loaded quietly; nullptr when it does not load.
inline llama_model *load_cpu_model(const std::string &path) {
    llama_backend_init();
    const quiet_llama_log quiet;
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    // the CPU alone: an RPC server another test of the same process registered stays a device
    static ggml_backend_dev_t no_devices[] = {nullptr};
    mp.devices = no_devices;
    return llama_model_load_from_file(path.c_str(), mp);
}

// A generated model file loaded on the CPU (nothing loaded for an empty path); the model is freed and the file
// removed with the object.
struct cpu_model {
    std::string path;
    llama_model *model = nullptr;

    explicit cpu_model(std::string file) : path(std::move(file)) {
        if (!path.empty()) {
            model = load_cpu_model(path);
        }
    }
    ~cpu_model() {
        if (model != nullptr) {
            llama_model_free(model);
        }
        if (!path.empty()) {
            std::remove(path.c_str());
        }
    }
    cpu_model(const cpu_model &) = delete;
    cpu_model &operator=(const cpu_model &) = delete;

    int n_vocab() const { return llama_vocab_n_tokens(llama_model_get_vocab(model)); }
};

// A context of n_seq sequences on the CPU: two threads, no op offload (a GPU build must not take over an op) and no
// flash attention; everything else llama.cpp's default.
inline llama_context_params cpu_context_params(uint32_t n_ctx, uint32_t n_batch, uint32_t n_ubatch,
                                               uint32_t n_seq = 1) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = n_batch;
    cp.n_ubatch = n_ubatch;
    cp.n_seq_max = n_seq;
    cp.n_threads = 2;
    cp.n_threads_batch = 2;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.op_offload = false;
    return cp;
}

// An F32 KV cache: the comparisons are about the graph, not about the rounding of an F16 cache.
inline llama_context_params with_f32_cache(llama_context_params cp) {
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    return cp;
}

// a context of the model created quietly, or nullptr (also for no model)
inline llama_context *init_quietly(llama_model *model, const llama_context_params &cp) {
    if (model == nullptr) {
        return nullptr;
    }
    const quiet_llama_log quiet;
    return llama_init_from_model(model, cp);
}

// llama_context's destructor logs its compute buffers at DEBUG, which the default logger prints
inline void free_quietly(llama_context *ctx) {
    const quiet_llama_log quiet;
    llama_free(ctx);
}

// a context freed quietly with its owner
struct free_context_quietly {
    void operator()(llama_context *ctx) const { free_quietly(ctx); }
};
using context_ptr = std::unique_ptr<llama_context, free_context_quietly>;

// One sequence of a batch: its tokens from position first on, and which of them ask for logits.
struct batch_part {
    llama_seq_id seq;
    std::vector<llama_token> tokens;
    std::vector<bool> output;
    llama_pos first = 0;
};

// every token of a part an output
inline std::vector<bool> all_outputs(size_t n) { return std::vector<bool>(n, true); }

// the last token of a part the only output
inline std::vector<bool> last_output(size_t n) {
    std::vector<bool> out(n, false);
    if (n > 0) {
        out.back() = true;
    }
    return out;
}

// outputs at the given places of n tokens
inline std::vector<bool> outputs_at(int n, std::initializer_list<int> at) {
    std::vector<bool> out(static_cast<size_t>(n), false);
    for (const int i : at) {
        out.at(static_cast<size_t>(i)) = true;
    }
    return out;
}

// Adds a part's tokens to the batch, recording the batch index of each output in outputs; false when llama.h
// refuses one.
inline bool add_part(llama_batch_ext *batch, const batch_part &p, std::vector<int32_t> &outputs) {
    for (size_t i = 0; i < p.tokens.size(); ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, p.seq, p.tokens[i]);
        const llama_pos pos = p.first + static_cast<llama_pos>(i);
        if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos) ||
            (p.output[i] && !llama_batch_ext_set_output_logits(batch, idx, true))) {
            return false;
        }
        if (p.output[i]) {
            outputs.push_back(idx);
        }
    }
    return true;
}

// Decodes the parts as one batch and returns the logits of every output, part by part in order; nothing when the
// decode failed (a failed decode logs its reason, which is dropped: the caller's assertion names it).
inline std::vector<std::vector<float>> decode_outputs(llama_context *ctx, const std::vector<batch_part> &parts,
                                                      int n_vocab) {
    std::vector<std::vector<float>> res;
    llama_batch_ext *batch = llama_batch_ext_init(ctx);
    std::vector<int32_t> outputs;
    bool ok = batch != nullptr;
    for (size_t i = 0; ok && i < parts.size(); ++i) {
        ok = add_part(batch, parts[i], outputs);
    }
    bool decoded = false;
    {
        const quiet_llama_log quiet;
        decoded = ok && llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0;
    }
    if (decoded) {
        for (const int32_t idx : outputs) {
            const float *l = llama_get_logits_ith(ctx, idx);
            res.emplace_back(l, l + n_vocab);
        }
    }
    llama_batch_ext_free(batch);
    return res;
}

// The logits of every position of sequence 0, decoding the whole sequence in one batch.
inline std::vector<std::vector<float>> logits_of_every_token(llama_context *ctx, const std::vector<llama_token> &tokens,
                                                             int n_vocab) {
    return decode_outputs(ctx, {{0, tokens, all_outputs(tokens.size())}}, n_vocab);
}

// The logits of every position of sequence 0, decoding token by token through the KV cache of an emptied memory;
// nothing when a decode failed.
inline std::vector<std::vector<float>> logits_token_by_token(llama_context *ctx, const std::vector<llama_token> &tokens,
                                                             int n_vocab) {
    llama_memory_clear(llama_get_memory(ctx), true);
    std::vector<std::vector<float>> res;
    for (size_t i = 0; i < tokens.size(); ++i) {
        std::vector<std::vector<float>> step =
            decode_outputs(ctx, {{0, {tokens[i]}, {true}, static_cast<llama_pos>(i)}}, n_vocab);
        if (step.empty()) {
            res.clear();
            break;
        }
        res.push_back(std::move(step[0]));
    }
    return res;
}

// Decodes tokens of sequence seq from position first on; the logits of the last token, or nothing when the decode
// failed.
inline std::vector<float> last_logits(llama_context *ctx, llama_seq_id seq, const std::vector<llama_token> &tokens,
                                      llama_pos first, int n_vocab) {
    std::vector<std::vector<float>> res =
        decode_outputs(ctx, {{seq, tokens, last_output(tokens.size()), first}}, n_vocab);
    return res.empty() ? std::vector<float>() : std::move(res[0]);
}

// the largest absolute difference of two vectors, over the shorter
template <class A, class B> double max_abs_diff(const std::vector<A> &a, const std::vector<B> &b) {
    double d = 0.0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        d = std::max(d, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    return d;
}

// the largest absolute difference of two lists of rows, over the shorter of each
template <class A, class B>
double max_abs_diff(const std::vector<std::vector<A>> &a, const std::vector<std::vector<B>> &b) {
    double d = 0.0;
    for (size_t t = 0; t < a.size() && t < b.size(); ++t) {
        d = std::max(d, max_abs_diff(a[t], b[t]));
    }
    return d;
}

// the largest absolute value of a list of rows
inline double max_abs(const std::vector<std::vector<double>> &rows) {
    double m = 0.0;
    for (const std::vector<double> &r : rows) {
        for (const double x : r) {
            m = std::max(m, std::fabs(x));
        }
    }
    return m;
}

// n printable ASCII tokens, a different sequence for each seed
inline std::vector<llama_token> tokens_of(int seed, int n) {
    std::vector<llama_token> tokens;
    for (int i = 0; i < n; ++i) {
        tokens.push_back(static_cast<llama_token>(33 + (seed * 37 + i * 11) % 90));
    }
    return tokens;
}

// ---------------------------------------------------------------------------------------------------------------
// One ggml op on the CPU.
// ---------------------------------------------------------------------------------------------------------------

// A context of bytes whose tensors take their memory from it (from mem when given), freed with the pointer.
inline ggml_context_ptr cpu_context(size_t bytes, void *mem = nullptr) {
    ggml_init_params ip = {bytes, mem, false};
    return ggml_context_ptr(ggml_init(ip));
}

// A context of bytes that holds tensor and graph metadata only (no_alloc): its tensors get their memory from a
// backend buffer or an allocator. Declare it before the buffers allocated from it, so a buffer is freed first.
inline ggml_context_ptr metadata_context(size_t bytes) {
    ggml_init_params ip = {bytes, nullptr, true};
    return ggml_context_ptr(ggml_init(ip));
}

// The same, sized for n_tensors tensors and one graph of graph_size nodes (with gradients when grads).
inline ggml_context_ptr metadata_context(size_t n_tensors, size_t graph_size, bool grads = false) {
    return metadata_context(n_tensors * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, grads));
}

// A context over memory filled with NaN: an output element no kernel writes shows as NaN, where the zeroed pages of a
// fresh context would pass for a zero.
struct nan_arena_context {
    std::vector<float> arena;
    ggml_context_ptr ctx;
    explicit nan_arena_context(size_t bytes)
        : arena(bytes / sizeof(float), std::numeric_limits<float>::quiet_NaN()),
          ctx(cpu_context(arena.size() * sizeof(float), arena.data())) {}
};

// out computed on the CPU on threads, over a graph of its own in ctx.
inline ggml_status compute_on_cpu(ggml_context *ctx, ggml_tensor *out, int threads) {
    ggml_cgraph *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    return ggml_graph_compute_with_ctx(ctx, gf, threads);
}

// The i-th value of a grid of multiples of 1/8 in [-2, 2], shifted by salt: inputs every type of F32, F16 and BF16
// holds exactly, so a result over them can be held to the same result in another type.
inline float grid_value(int64_t i, int salt) { return static_cast<float>(((i * 7 + salt * 13) % 33) - 16) / 8.0f; }

// The elements of an F32 tensor.
inline std::vector<float> f32_values(const ggml_tensor *t) {
    const auto *data = static_cast<const float *>(t->data);
    return std::vector<float>(data, data + ggml_nelements(t));
}

// A tensor of type and shape ne in ctx holding the bytes of data.
template <class T>
ggml_tensor *tensor_from(ggml_context *ctx, ggml_type type, std::initializer_list<int64_t> ne,
                         const std::vector<T> &data) {
    ggml_tensor *t = ggml_new_tensor(ctx, type, static_cast<int>(ne.size()), ne.begin());
    std::memcpy(t->data, data.data(), data.size() * sizeof(T));
    return t;
}

// The I32 routing tensor of MUL_MAT_ID: ids[token][slot] -> expert, n_used slots per token.
inline ggml_tensor *routing_tensor(ggml_context *ctx, const std::vector<std::vector<int32_t>> &ids, int64_t n_used) {
    const auto n_tokens = static_cast<int64_t>(ids.size());
    ggml_tensor *t = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);
    for (int64_t token = 0; token < n_tokens; ++token) {
        for (int64_t slot = 0; slot < n_used; ++slot) {
            static_cast<int32_t *>(t->data)[token * n_used + slot] = ids[token][slot];
        }
    }
    return t;
}

// ---------------------------------------------------------------------------------------------------------------
// The double-precision primitives of the reference implementations.
// ---------------------------------------------------------------------------------------------------------------

namespace ref {

using Vec = std::vector<double>;

inline double silu(double v) { return v / (1.0 + std::exp(-v)); }
inline double sigmoid(double v) { return 1.0 / (1.0 + std::exp(-v)); }

// W x for a weight of `in` columns and `out` rows in GGML order (ne {in, out}): y[o] = sum_i w[i + in * o] x[i]
inline Vec matvec(const float *w, int64_t in, int64_t out, const Vec &x) {
    Vec y(static_cast<size_t>(out), 0.0);
    for (int64_t o = 0; o < out; ++o) {
        double s = 0.0;
        for (int64_t i = 0; i < in; ++i) {
            s += static_cast<double>(w[i + in * o]) * x[static_cast<size_t>(i)];
        }
        y[static_cast<size_t>(o)] = s;
    }
    return y;
}

// the RMS norm of the n values at x, times the weight w
inline Vec rms_norm(const double *x, size_t n, const float *w, double eps) {
    double ss = 0.0;
    for (size_t i = 0; i < n; ++i) {
        ss += x[i] * x[i];
    }
    const double scale = 1.0 / std::sqrt(ss / static_cast<double>(n) + eps);
    Vec y(n);
    for (size_t i = 0; i < n; ++i) {
        y[i] = x[i] * scale * static_cast<double>(w[i]);
    }
    return y;
}

// the softmax of the scores, in place
inline void softmax_in_place(Vec &scores) {
    const double mx = *std::max_element(scores.begin(), scores.end());
    double sum = 0.0;
    for (double &e : scores) {
        e = std::exp(e - mx);
        sum += e;
    }
    for (double &e : scores) {
        e /= sum;
    }
}

} // namespace ref

} // namespace jllama_test
