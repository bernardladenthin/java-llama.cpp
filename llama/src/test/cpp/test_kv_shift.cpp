// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
//
// A shift of the KV cache (llama_memory_seq_add: the server's --context-shift and --cache-reuse) turns the cached
// keys to their new positions. RoPE with a magnitude factor -- YaRN's mscale, a LongRoPE model's
// rope.scaling.attn_factor -- has already scaled a key when it was stored, and until b13788 every shift scaled it
// again (#36012): after n shifts the keys carried the factor to the power n + 1.
//
// The oracle is a fresh context. The model is the generator's llama decoder with one layer, whose keys and values
// depend on nothing but their token and its position, so after a prefix is removed and the rest is moved to the front,
// the next logits are those of the same tokens decoded at those positions from the start. Three rounds, with F32 keys
// (rotated in place) and Q8_0 keys (converted, rotated and quantized again: only as close as the quantization).

#include "llama.h"

#include "llama_direct_support.hpp"
#include "tiny_llama_gguf.hpp"

#include <gtest/gtest.h>

#include <cstdio>
#include <string>
#include <vector>

namespace {

using jllama_test::last_logits;
using jllama_test::max_abs_diff;
using jllama_test::tokens_of;

constexpr uint32_t N_CTX = 256;
constexpr int WIDTH = 128;        // heads of 32, a whole Q8_0 block
constexpr int N_PROMPT = 40;      // tokens decoded first
constexpr int N_REMOVED = 7;      // tokens each round removes from the front
constexpr int N_ROUNDS = 3;       // shifts
constexpr uint32_t ORIG_CTX = 16; // YaRN's original context: every position past it is stretched

struct shift_case {
    const char *name;
    llama_rope_scaling_type scaling;
    float attn_factor; // rope.scaling.attn_factor, 0 writes none
    ggml_type type_k;
    double tolerance;
};

void PrintTo(const shift_case &c, std::ostream *os) { *os << c.name; }

class KvShift : public ::testing::TestWithParam<shift_case> {};

// Decodes the tokens from position first on and returns the logits of the last one; a failure is reported.
std::vector<float> decode(llama_context *ctx, const std::vector<llama_token> &tokens, llama_pos first, int n_vocab) {
    std::vector<float> logits = last_logits(ctx, 0, tokens, first, n_vocab);
    EXPECT_EQ(logits.size(), static_cast<size_t>(n_vocab)) << "the decode at position " << first << " failed";
    return logits;
}

} // namespace

TEST_P(KvShift, AShiftedCacheAnswersAsTheSameTokensInAFreshContext) {
    const shift_case &c = GetParam();
    jllama_test::tiny_model_spec spec = jllama_test::tiny_model_spec::wide(WIDTH, "jllama-kv-shift");
    spec.n_layer = 1;
    spec.n_ctx_train = static_cast<int>(N_CTX);
    if (c.attn_factor != 0.0f) {
        spec.extra_f32 = {{"rope.scaling.attn_factor", c.attn_factor}};
    }
    const jllama_test::cpu_model m(jllama_test::write_tiny_llama_gguf(spec));
    ASSERT_FALSE(m.path.empty());
    ASSERT_NE(m.model, nullptr);
    const auto context = [&]() {
        llama_context_params cp = jllama_test::with_f32_cache(jllama_test::cpu_context_params(N_CTX, N_CTX, N_CTX));
        cp.type_k = c.type_k;
        cp.rope_scaling_type = c.scaling;
        cp.rope_freq_scale = 0.5f;
        cp.yarn_orig_ctx = ORIG_CTX;
        return jllama_test::context_ptr(jllama_test::init_quietly(m.model, cp));
    };

    const jllama_test::context_ptr shifted = context();
    ASSERT_NE(shifted, nullptr);
    llama_memory_t memory = llama_get_memory(shifted.get());
    ASSERT_TRUE(llama_memory_can_shift(memory));
    std::vector<llama_token> tokens = tokens_of(1, N_PROMPT);
    decode(shifted.get(), tokens, 0, m.n_vocab());
    for (int round = 1; round <= N_ROUNDS; ++round) {
        SCOPED_TRACE("after shift " + std::to_string(round));
        ASSERT_TRUE(llama_memory_seq_rm(memory, 0, 0, N_REMOVED));
        llama_memory_seq_add(memory, 0, N_REMOVED, -1, -N_REMOVED);
        tokens.erase(tokens.begin(), tokens.begin() + N_REMOVED);
        // the next decode applies the shift
        const auto next = static_cast<llama_pos>(tokens.size());
        const std::vector<llama_token> token = tokens_of(1 + round, 1);
        tokens.push_back(token.front());
        const std::vector<float> actual = decode(shifted.get(), token, next, m.n_vocab());

        const jllama_test::context_ptr fresh = context();
        ASSERT_NE(fresh, nullptr);
        const std::vector<float> expected = decode(fresh.get(), tokens, 0, m.n_vocab());
        const double diff = max_abs_diff(actual, expected);
        std::printf("kv shift %s, round %d: %.3g\n", c.name, round, diff);
        EXPECT_LT(diff, c.tolerance);
    }
}

INSTANTIATE_TEST_SUITE_P(
    RopeScalings, KvShift,
    ::testing::Values(shift_case{"NoFactorF32", LLAMA_ROPE_SCALING_TYPE_LINEAR, 0.0f, GGML_TYPE_F32, 1e-3},
                      shift_case{"AttnFactorF32", LLAMA_ROPE_SCALING_TYPE_LINEAR, 1.25f, GGML_TYPE_F32, 1e-3},
                      shift_case{"YarnF32", LLAMA_ROPE_SCALING_TYPE_YARN, 0.0f, GGML_TYPE_F32, 1e-3},
                      shift_case{"YarnWithAttnFactorF32", LLAMA_ROPE_SCALING_TYPE_YARN, 1.25f, GGML_TYPE_F32, 1e-3},
                      shift_case{"AttnFactorQ8", LLAMA_ROPE_SCALING_TYPE_LINEAR, 1.25f, GGML_TYPE_Q8_0, 1e-1},
                      shift_case{"YarnQ8", LLAMA_ROPE_SCALING_TYPE_YARN, 0.0f, GGML_TYPE_Q8_0, 1e-1}),
    [](const ::testing::TestParamInfo<shift_case> &info) { return std::string(info.param.name); });
