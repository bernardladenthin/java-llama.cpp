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

#include "llama_direct_support.hpp"
#include "tiny_llama_gguf.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

constexpr int WINDOW = 4;
constexpr int PREFIX = 250;
constexpr int STEPS = 40;
constexpr uint32_t N_CTX = 512;
constexpr uint32_t N_UBATCH = 8;

using jllama_test::free_quietly;
using jllama_test::last_logits;
using jllama_test::max_abs_diff;
using jllama_test::tokens_of;

std::string write_swa_model() {
    jllama_test::tiny_model_spec spec = jllama_test::tiny_model_spec::swa(WINDOW, "jllama-kv-swa-cells");
    spec.n_ctx_train = static_cast<int>(N_CTX);
    return jllama_test::write_tiny_llama_gguf(spec);
}

struct swa_model : jllama_test::cpu_model {
    swa_model() : cpu_model(write_swa_model()) {}

    // a unified cache whose window half llama.cpp sizes to the window (swa_full off): 256 cells
    llama_context *context(uint32_t n_seq) const {
        llama_context_params cp =
            jllama_test::with_f32_cache(jllama_test::cpu_context_params(N_CTX, 256, N_UBATCH, n_seq));
        cp.kv_unified = true;
        cp.swa_full = false;
        return jllama_test::init_quietly(model, cp);
    }
};

// The next-token logits of `continuation` after the prefix, decoded alone in a context of one sequence.
std::vector<std::vector<float>> alone(const swa_model &m, const std::vector<llama_token> &prefix,
                                      const std::vector<llama_token> &continuation) {
    std::vector<std::vector<float>> res;
    llama_context *ctx = m.context(1);
    if (ctx == nullptr) {
        return res;
    }
    if (!last_logits(ctx, 0, prefix, 0, m.n_vocab()).empty()) {
        for (size_t i = 0; i < continuation.size(); ++i) {
            std::vector<float> l =
                last_logits(ctx, 0, {continuation[i]}, static_cast<llama_pos>(prefix.size() + i), m.n_vocab());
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
    ASSERT_FALSE(last_logits(together, 0, prefix, 0, n_vocab).empty());
    llama_memory_t mem = llama_get_memory(together);
    llama_memory_seq_cp(mem, 0, 1, -1, -1);
    std::vector<std::vector<std::vector<float>>> got(2);
    for (int i = 0; i < STEPS; ++i) {
        for (llama_seq_id s = 0; s < 2; ++s) {
            std::vector<float> l = last_logits(together, s, {continuation[s][i]}, PREFIX + i, n_vocab);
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
    const jllama_test::cpu_model m(jllama_test::write_tiny_llama_gguf(spec));
    if (m.model == nullptr) {
        return -1;
    }
    *n_layer = llama_model_n_layer(m.model);
    return llama_model_n_layer_swa(m.model);
}

} // namespace

TEST(LlamaApi, NLayerSwaCountsTheSlidingWindowLayers) {
    jllama_test::tiny_model_spec plain = jllama_test::tiny_model_spec::llama("jllama-n-layer-swa-plain");
    int n_layer = 0;
    EXPECT_EQ(n_layer_swa_of(plain, &n_layer), 0);
    EXPECT_EQ(n_layer, plain.n_layer);
    EXPECT_EQ(n_layer_swa_of(jllama_test::tiny_model_spec::swa(4, "jllama-n-layer-swa-swa"), &n_layer), 1);
    EXPECT_EQ(n_layer, 2);
    EXPECT_EQ(n_layer_swa_of(jllama_test::tiny_model_spec::domyn_edge(8, "jllama-n-layer-swa-domyn"), &n_layer), 2);
    EXPECT_EQ(n_layer, 3);
}
