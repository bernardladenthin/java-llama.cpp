// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
//
// Guard for llama.cpp's Gemma 4 graph with several sequences in one batch (b12593, #32342).
//
// The last layers of Gemma 4 keep no KV of their own (they read the KV of an earlier layer), so the
// graph drops every row that asks for no output before the first of them. Until b12593 it did so
// only in a context of one sequence; since #32342 it also prunes a batch of several, slice by slice
// of the attention mask: the rows of each sequence (a stream of a split KV cache) are padded to the
// largest number of outputs of a slice, and the outputs are taken back by their place in their
// slice. A wrong place hands one sequence the logits of another -- which no answer of a single slot
// would show.
//
// The model is tiny_model_spec::gemma4() (random, two layers with KV of their own and two that
// share it, sliding window 8). Three prompts longer than the window are decoded as three sequences
// of one batch, each with outputs at other places and a different number of them, then a next token
// per sequence in one batch, in a context with a split and with a unified KV cache; every output
// must be what the same prompt gives decoded alone (measured: 2.3e-5 apart at most, the tolerance is
// 1e-3). Red-checked against the patched tree: an output taken back by its place in the batch
// instead of in its slice is 2.45 apart in the split cache, and pruned rows given the mask rows of
// the first tokens instead of their own 1.15 (split) and 1.72 (unified). A unified cache is one
// slice, so only the second reaches it.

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

using jllama_test::batch_part;
using jllama_test::decode_outputs;
using jllama_test::max_abs_diff;
using jllama_test::outputs_at;
using jllama_test::tokens_of;

struct gemma4_model : jllama_test::cpu_model {
    explicit gemma4_model(const jllama_test::tiny_model_spec &spec = jllama_test::tiny_model_spec::gemma4())
        : cpu_model(jllama_test::write_tiny_llama_gguf(spec)) {}

    // a context of n_seq sequences; F32 cache and no flash attention, so the comparison is about the
    // graph and not about the cache's rounding
    llama_context *context(uint32_t n_seq, bool unified) const {
        llama_context_params cp =
            jllama_test::with_f32_cache(jllama_test::cpu_context_params(128 * n_seq, 128, 128, n_seq));
        cp.kv_unified = unified;
        return jllama_test::init_quietly(model, cp);
    }
};

// Three prompts of 12 tokens (longer than the window of 8) with 1, 3 and 2 outputs at other
// places, then one next token each: every output, decoded together, against the same prompt alone.
void expect_each_sequence_as_alone(const gemma4_model &m, bool unified) {
    const int n_vocab = m.n_vocab();
    constexpr int N = 12;
    const std::vector<batch_part> prompts = {
        {0, tokens_of(1, N), outputs_at(N, {N - 1})},
        {1, tokens_of(2, N), outputs_at(N, {3, N - 2, N - 1})},
        {2, tokens_of(3, N), outputs_at(N, {0, N - 1})},
    };
    const std::vector<llama_token> next = {65, 66, 67};

    llama_context *together = m.context(3, unified);
    ASSERT_NE(together, nullptr);
    const std::vector<std::vector<float>> got = decode_outputs(together, prompts, n_vocab);
    std::vector<batch_part> step;
    for (size_t s = 0; s < prompts.size(); ++s) {
        step.push_back({prompts[s].seq, {next[s]}, {true}, N});
    }
    const std::vector<std::vector<float>> got_next = decode_outputs(together, step, n_vocab);
    llama_free(together);
    ASSERT_EQ(got.size(), 6u);
    ASSERT_EQ(got_next.size(), 3u);

    llama_context *alone = m.context(1, true);
    ASSERT_NE(alone, nullptr);
    size_t at = 0;
    double worst = 0.0;
    for (size_t s = 0; s < prompts.size(); ++s) {
        llama_memory_clear(llama_get_memory(alone), true);
        batch_part p = prompts[s];
        p.seq = 0;
        const std::vector<std::vector<float>> want = decode_outputs(alone, {p}, n_vocab);
        const std::vector<std::vector<float>> want_next = decode_outputs(alone, {{0, {next[s]}, {true}, N}}, n_vocab);
        ASSERT_EQ(want_next.size(), 1u);
        for (const std::vector<float> &w : want) {
            ASSERT_LT(at, got.size());
            const double d = max_abs_diff(got[at], w);
            worst = std::max(worst, d);
            EXPECT_LT(d, 1e-3) << "sequence " << s << ", output " << at;
            ++at;
        }
        const double d = max_abs_diff(got_next[s], want_next[0]);
        worst = std::max(worst, d);
        EXPECT_LT(d, 1e-3) << "next token of sequence " << s;
    }
    llama_free(alone);
    EXPECT_EQ(at, got.size());
    std::printf("[gemma4] %s KV cache: largest difference %.3g\n", unified ? "unified" : "split", worst);
}

} // namespace

TEST(Gemma4, ThreeSequencesInOneBatchOfASplitCacheGetTheLogitsEachGetsAlone) {
    gemma4_model m;
    ASSERT_NE(m.model, nullptr);
    expect_each_sequence_as_alone(m, false);
}

TEST(Gemma4, ThreeSequencesInOneBatchOfAUnifiedCacheGetTheLogitsEachGetsAlone) {
    gemma4_model m;
    ASSERT_NE(m.model, nullptr);
    expect_each_sequence_as_alone(m, true);
}

// The small models (E2B, E4B) add per-layer embeddings, whose rows the pruning before the KV-shared layers has to take
// with those of the residual stream: a row of another token would reach a sequence through them alone.
TEST(Gemma4, ThreeSequencesWithPerLayerEmbeddingsGetTheLogitsEachGetsAlone) {
    gemma4_model m(jllama_test::tiny_model_spec::gemma4_ple());
    ASSERT_NE(m.model, nullptr);
    expect_each_sequence_as_alone(m, false);
    expect_each_sequence_as_alone(m, true);
}

// The comparison would pass vacuously if the three prompts gave the same logits.
TEST(Gemma4, TheThreePromptsGiveDifferentLogits) {
    gemma4_model m;
    ASSERT_NE(m.model, nullptr);
    llama_context *ctx = m.context(1, true);
    ASSERT_NE(ctx, nullptr);
    std::vector<std::vector<float>> last;
    for (int s = 1; s <= 3; ++s) {
        llama_memory_clear(llama_get_memory(ctx), true);
        const std::vector<std::vector<float>> l =
            decode_outputs(ctx, {{0, tokens_of(s, 12), outputs_at(12, {11})}}, m.n_vocab());
        ASSERT_EQ(l.size(), 1u);
        last.push_back(l[0]);
    }
    llama_free(ctx);
    EXPECT_GT(max_abs_diff(last[0], last[1]), 1e-2);
    EXPECT_GT(max_abs_diff(last[1], last[2]), 1e-2);
}

namespace {
// What llama_model_desc() says of the model `spec` writes with `n_layer` layers, sliding-window and full-attention ones
// in turn. The size label in it is also what the load log's "model type" line reports (the binding exposes neither).
std::string description_with_layers(jllama_test::tiny_model_spec spec, int n_layer) {
    spec.n_layer = n_layer;
    spec.swa_pattern.clear();
    for (int il = 0; il < n_layer; ++il) {
        spec.swa_pattern.push_back(il % 2 == 0 ? 1 : 0);
    }
    const jllama_test::cpu_model m(jllama_test::write_tiny_llama_gguf(spec));
    if (m.model == nullptr) {
        return "no model";
    }
    char desc[128] = {0};
    llama_model_desc(m.model, desc, sizeof(desc));
    return desc;
}
} // namespace

// b12844 (#33275): a Gemma 4 of 48 layers is the 12B model, which llama.cpp named "?B" until then.
TEST(Gemma4, FortyEightLayersAreThe12BModel) {
    const std::string desc = description_with_layers(jllama_test::tiny_model_spec::gemma4(8, "jllama-gemma4-12b"), 48);
    EXPECT_NE(desc.find(" 12B "), std::string::npos) << desc;
}

// b13801 (#35863): a Spark-X2.5 or X2.6 of 36 layers is the 4B model, "?B" until then.
TEST(Spark, ThirtySixLayersAreThe4BModel) {
    const std::string desc = description_with_layers(jllama_test::tiny_model_spec::spark2_5(8, "jllama-spark-4b"), 36);
    EXPECT_NE(desc.find(" 4B "), std::string::npos) << desc;
}
