// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
//
// Guard for llama.cpp's reuse of sliding-window KV cells that several sequences share (b12891, #32309).
//
// llama_memory_seq_cp() in a unified KV cache does not copy cells: it adds the second sequence to every cell of the
// first, so a shared prefix occupies its cells once. Until b12891 the sliding-window cache reused a cell only when
// one sequence held it and the window had passed it; a cell two sequences share stayed occupied for ever, and once
// the shared prefix filled the window cache (which llama.cpp sizes to the window, not to the context) the two
// sequences ran out of cells a few tokens later -- the decode failed. Since #32309 such a cell is reused once the
// window has passed it for every sequence it belongs to. The server copies a slot's prompt this way for several
// completions of one request (n > 1) and for a request that takes over another slot's prompt.
//
// The model is tiny_model_spec::swa() (random, a sliding-window layer and a full-attention one, window 4). With a
// unified cache of 512 cells and ubatches of 8 tokens, the window cache holds 256 cells: a prefix of 250 tokens in
// sequence 0, copied to sequence 1, leaves 6 free cells, and each sequence keeps the cells of its window. Both
// sequences then go on, one token at a time and with different tokens, for 40 tokens, well past the window: every
// decode must succeed, the prefix's cells must have been given up for both, and every next-token logit must be what
// the same tokens give in a context of their own (F32 cache, no flash attention). Red-checked against the fetched
// tree with the shared-cell branch of llama_kv_cache::find_slot removed: the decode of the fourth token of sequence
// 0 fails (no KV slot). Measured: 5.4e-7 apart at most, the tolerance is 1e-3.

#include "llama.h"

#include "tiny_llama_gguf.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

void quiet_log(ggml_log_level, const char *, void *) {}

constexpr int WINDOW = 4;
constexpr int PREFIX = 250;
constexpr int STEPS = 40;
constexpr uint32_t N_CTX = 512;
constexpr uint32_t N_UBATCH = 8;

struct swa_model {
    std::string path;
    llama_model *model = nullptr;

    swa_model() {
        jllama_test::tiny_model_spec spec = jllama_test::tiny_model_spec::swa(WINDOW, "jllama-kv-swa-cells");
        spec.n_ctx_train = static_cast<int>(N_CTX);
        path = jllama_test::write_tiny_llama_gguf(spec);
        llama_backend_init();
        llama_log_set(quiet_log, nullptr);
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        // the CPU alone: an RPC server another test of the same process registered stays a device
        static ggml_backend_dev_t no_devices[] = {nullptr};
        mp.devices = no_devices;
        if (!path.empty()) {
            model = llama_model_load_from_file(path.c_str(), mp);
        }
        llama_log_set(nullptr, nullptr);
    }
    ~swa_model() {
        if (model != nullptr) {
            llama_model_free(model);
        }
        if (!path.empty()) {
            std::remove(path.c_str());
        }
    }
    swa_model(const swa_model &) = delete;
    swa_model &operator=(const swa_model &) = delete;

    // a unified cache whose window half llama.cpp sizes to the window (swa_full off): 256 cells
    llama_context *context(uint32_t n_seq) const {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = N_CTX;
        cp.n_batch = 256;
        cp.n_ubatch = N_UBATCH;
        cp.n_seq_max = n_seq;
        cp.kv_unified = true;
        cp.swa_full = false;
        cp.n_threads = 2;
        cp.n_threads_batch = 2;
        cp.type_k = GGML_TYPE_F32;
        cp.type_v = GGML_TYPE_F32;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.op_offload = false;
        llama_log_set(quiet_log, nullptr);
        llama_context *ctx = llama_init_from_model(model, cp);
        llama_log_set(nullptr, nullptr);
        return ctx;
    }

    int n_vocab() const { return llama_vocab_n_tokens(llama_model_get_vocab(model)); }
};

// Decodes `tokens` of sequence `seq` from position `first` on; the logits of the last token, or nothing when the
// decode failed.
std::vector<float> decode(llama_context *ctx, llama_seq_id seq, const std::vector<llama_token> &tokens, llama_pos first,
                          int n_vocab) {
    std::vector<float> logits;
    llama_batch_ext *batch = llama_batch_ext_init(ctx);
    bool ok = batch != nullptr;
    int32_t last = -1;
    for (size_t i = 0; ok && i < tokens.size(); ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, seq, tokens[i]);
        const llama_pos pos = first + static_cast<llama_pos>(i);
        ok = idx >= 0 && llama_batch_ext_set_pos(batch, idx, &pos) &&
             (i + 1 < tokens.size() || llama_batch_ext_set_output_logits(batch, idx, true));
        last = idx;
    }
    llama_log_set(quiet_log, nullptr); // a failed decode logs its reason; the assertion names it
    if (ok && llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0) {
        const float *l = llama_get_logits_ith(ctx, last);
        logits.assign(l, l + n_vocab);
    }
    llama_log_set(nullptr, nullptr);
    llama_batch_ext_free(batch);
    return logits;
}

// llama_context's destructor logs its compute buffers at DEBUG, which the default logger prints
void free_quietly(llama_context *ctx) {
    llama_log_set(quiet_log, nullptr);
    llama_free(ctx);
    llama_log_set(nullptr, nullptr);
}

std::vector<llama_token> tokens_of(int seed, int n) {
    std::vector<llama_token> tokens;
    for (int i = 0; i < n; ++i) {
        tokens.push_back(static_cast<llama_token>(33 + (seed * 37 + i * 11) % 90));
    }
    return tokens;
}

double max_abs_diff(const std::vector<float> &a, const std::vector<float> &b) {
    double d = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        d = std::max(d, std::fabs(static_cast<double>(a[i]) - b[i]));
    }
    return d;
}

// The next-token logits of `continuation` after the prefix, decoded alone in a context of one sequence.
std::vector<std::vector<float>> alone(const swa_model &m, const std::vector<llama_token> &prefix,
                                      const std::vector<llama_token> &continuation) {
    std::vector<std::vector<float>> res;
    llama_context *ctx = m.context(1);
    if (ctx == nullptr) {
        return res;
    }
    if (!decode(ctx, 0, prefix, 0, m.n_vocab()).empty()) {
        for (size_t i = 0; i < continuation.size(); ++i) {
            std::vector<float> l =
                decode(ctx, 0, {continuation[i]}, static_cast<llama_pos>(prefix.size() + i), m.n_vocab());
            if (l.empty()) {
                break;
            }
            res.push_back(std::move(l));
        }
    }
    free_quietly(ctx);
    return res;
}

} // namespace

TEST(KvSwaCells, TwoSequencesSharingAPrefixGoOnPastTheWindowAsEachAlone) {
    swa_model m;
    ASSERT_NE(m.model, nullptr);
    const int n_vocab = m.n_vocab();
    const std::vector<llama_token> prefix = tokens_of(1, PREFIX);
    const std::vector<std::vector<llama_token>> continuation = {tokens_of(2, STEPS), tokens_of(3, STEPS)};

    llama_context *together = m.context(2);
    ASSERT_NE(together, nullptr);
    ASSERT_FALSE(decode(together, 0, prefix, 0, n_vocab).empty());
    llama_memory_t mem = llama_get_memory(together);
    llama_memory_seq_cp(mem, 0, 1, -1, -1);
    std::vector<std::vector<std::vector<float>>> got(2);
    for (int i = 0; i < STEPS; ++i) {
        for (llama_seq_id s = 0; s < 2; ++s) {
            std::vector<float> l = decode(together, s, {continuation[s][i]}, PREFIX + i, n_vocab);
            ASSERT_FALSE(l.empty()) << "the decode of token " << i << " of sequence " << s
                                    << " failed: the shared prefix's cells were never given up";
            got[s].push_back(std::move(l));
        }
    }
    // the prefix's cells left the window cache for both sequences (a shared cell is reused for both at once)
    EXPECT_GT(llama_memory_seq_pos_min(mem, 0), 0);
    EXPECT_EQ(llama_memory_seq_pos_min(mem, 0), llama_memory_seq_pos_min(mem, 1));
    free_quietly(together);

    double worst = 0.0;
    for (llama_seq_id s = 0; s < 2; ++s) {
        const std::vector<std::vector<float>> want = alone(m, prefix, continuation[s]);
        ASSERT_EQ(want.size(), got[s].size());
        for (size_t i = 0; i < want.size(); ++i) {
            const double d = max_abs_diff(got[s][i], want[i]);
            worst = std::max(worst, d);
            EXPECT_LT(d, 1e-3) << "sequence " << s << ", token " << i;
        }
    }
    // the comparison would pass vacuously if the two continuations gave the same logits
    EXPECT_GT(max_abs_diff(got[0].back(), got[1].back()), 1e-2);
    std::printf("[kv-swa-cells] largest difference %.3g\n", worst);
}

namespace {

// llama_model_n_layer_swa (b13145, upstream #33578): the number of a model's sliding-window layers, which
// DeepSeek-V4.1's DSpark draft is checked by. A new function of upstream's C API, which the library jars ship (layer
// A).
int n_layer_swa_of(const jllama_test::tiny_model_spec &spec, int *n_layer) {
    const std::string path = jllama_test::write_tiny_llama_gguf(spec);
    if (path.empty()) {
        return -1;
    }
    llama_backend_init();
    llama_log_set(quiet_log, nullptr);
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    static ggml_backend_dev_t no_devices[] = {nullptr};
    mp.devices = no_devices;
    llama_model *model = llama_model_load_from_file(path.c_str(), mp);
    llama_log_set(nullptr, nullptr);
    int n = -1;
    if (model != nullptr) {
        n = llama_model_n_layer_swa(model);
        *n_layer = llama_model_n_layer(model);
        llama_model_free(model);
    }
    std::remove(path.c_str());
    return n;
}

} // namespace

TEST(LlamaApi, NLayerSwaCountsTheSlidingWindowLayers) {
    jllama_test::tiny_model_spec plain;
    plain.prefix = "jllama-n-layer-swa-plain";
    int n_layer = 0;
    EXPECT_EQ(n_layer_swa_of(plain, &n_layer), 0);
    EXPECT_EQ(n_layer, plain.n_layer);
    EXPECT_EQ(n_layer_swa_of(jllama_test::tiny_model_spec::swa(4, "jllama-n-layer-swa-swa"), &n_layer), 1);
    EXPECT_EQ(n_layer, 2);
    EXPECT_EQ(n_layer_swa_of(jllama_test::tiny_model_spec::domyn_edge(8, "jllama-n-layer-swa-domyn"), &n_layer), 2);
    EXPECT_EQ(n_layer, 3);
}
