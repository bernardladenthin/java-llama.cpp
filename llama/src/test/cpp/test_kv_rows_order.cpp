// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
//
// With flash attention on the CPU, the attention reads a sequence's keys and values through a list of its KV cells
// (KV rows). Since b13445 (#32358) a slice of one sequence lists them in the order of their positions; until b13444
// it listed them in the order of the cells, so a sequence whose tokens landed in cells out of their order -- the
// cache wraps around to cells another sequence freed -- summed its attention in another order than the same tokens in
// a fresh context, and its logits differed in their last bits. The server's prompt sharing across slots (the same
// commit) copies a donor's cells into another sequence and relies on the order.
//
// The model is the generator's llama model with a context of 256 cells, unified, F16 cache, flash attention on.
// Sequence 0 takes cells 0-99, sequence 1 the next 140; sequence 1 is removed, sequence 2's first 16 tokens take
// cells 100-115, then sequence 0 is removed and sequence 2's next 24 tokens take cells 0-23. Its next-token logits must
// equal, bit for bit, those of the same two decodes in a fresh context, where the 40 tokens sit in cells 0 to 39.

#include "llama.h"

#include "llama_direct_support.hpp"
#include "tiny_llama_gguf.hpp"

#include <gtest/gtest.h>

#include <cstdio>
#include <string>
#include <vector>

namespace {

using jllama_test::last_logits;
using jllama_test::tokens_of;

constexpr uint32_t N_CTX = 256;

TEST(KvRows, ASequenceWhoseCellsWrapAroundAttendsInTheOrderOfItsPositions) {
    jllama_test::tiny_model_spec spec = jllama_test::tiny_model_spec::llama("jllama-kv-rows-order");
    spec.n_ctx_train = static_cast<int>(N_CTX);
    const jllama_test::cpu_model m(jllama_test::write_tiny_llama_gguf(spec));
    ASSERT_FALSE(m.path.empty());
    ASSERT_NE(m.model, nullptr);
    const int n_vocab = m.n_vocab();
    const auto context = [&]() {
        llama_context_params cp = jllama_test::cpu_context_params(N_CTX, 256, 256, 3);
        cp.kv_unified = true;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        return jllama_test::context_ptr(jllama_test::init_quietly(m.model, cp));
    };
    const std::vector<llama_token> tokens = tokens_of(3, 40);
    const std::vector<llama_token> head(tokens.begin(), tokens.begin() + 16);
    const std::vector<llama_token> tail(tokens.begin() + 16, tokens.end());

    // the same two decodes in a fresh context: cells 0 to 39, in order
    const jllama_test::context_ptr fresh = context();
    ASSERT_NE(fresh, nullptr);
    ASSERT_FALSE(last_logits(fresh.get(), 2, head, 0, n_vocab).empty());
    const std::vector<float> expected = last_logits(fresh.get(), 2, tail, 16, n_vocab);
    ASSERT_EQ(expected.size(), static_cast<size_t>(n_vocab));

    // sequence 0 in cells 0-99, sequence 1 in 100-239; sequence 1 is removed and sequence 2's first 16 tokens take
    // cells 100-115 (a removal moves the search to the lowest free cell), then sequence 0 is removed and the next 24
    // take cells 0-23: positions 16 to 39 lie in cells before positions 0 to 15
    const jllama_test::context_ptr owned = context();
    llama_context *ctx = owned.get();
    ASSERT_NE(ctx, nullptr);
    ASSERT_FALSE(last_logits(ctx, 0, tokens_of(1, 100), 0, n_vocab).empty());
    ASSERT_FALSE(last_logits(ctx, 1, tokens_of(2, 140), 0, n_vocab).empty());
    ASSERT_TRUE(llama_memory_seq_rm(llama_get_memory(ctx), 1, -1, -1));
    ASSERT_FALSE(last_logits(ctx, 2, head, 0, n_vocab).empty());
    ASSERT_TRUE(llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1));
    const std::vector<float> wrapped = last_logits(ctx, 2, tail, 16, n_vocab);
    ASSERT_EQ(wrapped.size(), static_cast<size_t>(n_vocab)) << "the decode of sequence 2 failed";
    int differ = 0;
    for (int i = 0; i < n_vocab; ++i) {
        differ += wrapped[i] != expected[i] ? 1 : 0;
    }
    EXPECT_EQ(differ, 0) << "of " << n_vocab << " logits differ from the same tokens in a fresh context";
}

} // namespace
