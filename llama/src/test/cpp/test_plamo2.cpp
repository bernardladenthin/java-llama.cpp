// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
//
// PLaMo 2 with several sequences in one batch, over llama.h and the generator's model (tiny_model_spec::plamo2: Mamba
// layers and an attention layer in turn). Until patches/0117 its Mamba layers handed every sequence of a ubatch the
// tokens of the others, and wrote the states of several sequences behind another one past the state cache.

#include "llama.h"

#include "llama_direct_support.hpp"
#include "tiny_llama_gguf.hpp"

#include <gtest/gtest.h>

#include <string>
#include <vector>

namespace {

using jllama_test::batch_part;
using jllama_test::decode_outputs;
using jllama_test::last_output;
using jllama_test::max_abs_diff;
using jllama_test::tokens_of;

constexpr int N_PROMPT = 24;

// the prompt of sequence `seq`, and its next token
batch_part prompt_of(llama_seq_id seq) { return {seq, tokens_of(seq + 1, N_PROMPT), last_output(N_PROMPT)}; }
batch_part next_of(llama_seq_id seq) { return {seq, {65 + seq}, {true}, N_PROMPT}; }

TEST(Plamo2, SeveralSequencesInOneBatchAnswerAsEachAlone) {
    // Each sequence's prompt and one token after it, which reads the states the prompt left: alone, two in one batch,
    // and two in one batch behind a third one that was evaluated before.
    const jllama_test::cpu_model m(
        jllama_test::write_tiny_llama_gguf(jllama_test::tiny_model_spec::plamo2("jllama-plamo2-sequences")));
    ASSERT_FALSE(m.path.empty());
    ASSERT_NE(m.model, nullptr);
    const int n_vocab = m.n_vocab();
    const auto context = [&](uint32_t n_seq) {
        return jllama_test::context_ptr(
            jllama_test::init_quietly(m.model, jllama_test::cpu_context_params(128 * n_seq, 256, 256, n_seq)));
    };
    std::vector<std::vector<float>> prompt_alone, next_alone;
    for (llama_seq_id seq = 0; seq < 3; ++seq) {
        const jllama_test::context_ptr ctx = context(3);
        ASSERT_NE(ctx, nullptr);
        const auto prompt = decode_outputs(ctx.get(), {prompt_of(seq)}, n_vocab);
        const auto next = decode_outputs(ctx.get(), {next_of(seq)}, n_vocab);
        ASSERT_EQ(prompt.size(), 1u);
        ASSERT_EQ(next.size(), 1u);
        prompt_alone.push_back(prompt[0]);
        next_alone.push_back(next[0]);
    }
    ASSERT_GT(max_abs_diff(prompt_alone[0], prompt_alone[1]), 1e-2) << "the prompts are answered alike";
    ASSERT_GT(max_abs_diff(prompt_alone[1], prompt_alone[2]), 1e-2) << "the prompts are answered alike";

    const auto expect_as_alone = [&](llama_context *ctx, llama_seq_id a, llama_seq_id b) {
        const auto prompts = decode_outputs(ctx, {prompt_of(a), prompt_of(b)}, n_vocab);
        const auto nexts = decode_outputs(ctx, {next_of(a), next_of(b)}, n_vocab);
        ASSERT_EQ(prompts.size(), 2u);
        ASSERT_EQ(nexts.size(), 2u);
        const llama_seq_id seqs[] = {a, b};
        for (int i = 0; i < 2; ++i) {
            EXPECT_LT(max_abs_diff(prompts[i], prompt_alone[seqs[i]]), 1e-4) << "the prompt of sequence " << seqs[i];
            EXPECT_LT(max_abs_diff(nexts[i], next_alone[seqs[i]]), 1e-4) << "the next token of sequence " << seqs[i];
        }
    };
    {
        SCOPED_TRACE("two sequences in one batch");
        const jllama_test::context_ptr ctx = context(3);
        ASSERT_NE(ctx, nullptr);
        ASSERT_NO_FATAL_FAILURE(expect_as_alone(ctx.get(), 0, 1));
    }
    {
        SCOPED_TRACE("two sequences in one batch behind a third one");
        const jllama_test::context_ptr ctx = context(3);
        ASSERT_NE(ctx, nullptr);
        ASSERT_EQ(decode_outputs(ctx.get(), {prompt_of(0)}, n_vocab).size(), 1u);
        ASSERT_NO_FATAL_FAILURE(expect_as_alone(ctx.get(), 1, 2));
        // and the one before them kept its own states
        const auto next = decode_outputs(ctx.get(), {next_of(0)}, n_vocab);
        ASSERT_EQ(next.size(), 1u);
        EXPECT_LT(max_abs_diff(next[0], next_alone[0]), 1e-4) << "sequence 0 after the other two";
    }
}

} // namespace
