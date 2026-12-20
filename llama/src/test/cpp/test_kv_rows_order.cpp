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

#include "tiny_llama_gguf.hpp"

#include <gtest/gtest.h>

#include <cstdio>
#include <string>
#include <vector>

namespace {

void quiet_log(ggml_log_level, const char *, void *) {}

constexpr uint32_t N_CTX = 256;

std::vector<llama_token> tokens_of(int seed, int n) {
    std::vector<llama_token> tokens;
    for (int i = 0; i < n; ++i) {
        tokens.push_back(static_cast<llama_token>(33 + (seed * 37 + i * 11) % 90));
    }
    return tokens;
}

// Decodes `tokens` of sequence `seq` from position `first` on; the logits of the last token, or nothing when the
// decode failed.
std::vector<float> decode(llama_context *ctx, llama_seq_id seq, const std::vector<llama_token> &tokens, int n_vocab,
                          llama_pos first = 0) {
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
    llama_log_set(quiet_log, nullptr);
    if (ok && llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0) {
        const float *l = llama_get_logits_ith(ctx, last);
        logits.assign(l, l + n_vocab);
    }
    llama_log_set(nullptr, nullptr);
    llama_batch_ext_free(batch);
    return logits;
}

TEST(KvRows, ASequenceWhoseCellsWrapAroundAttendsInTheOrderOfItsPositions) {
    jllama_test::tiny_model_spec spec;
    spec.prefix = "jllama-kv-rows-order";
    spec.n_ctx_train = static_cast<int>(N_CTX);
    const std::string path = jllama_test::write_tiny_llama_gguf(spec);
    ASSERT_FALSE(path.empty());
    llama_backend_init();
    llama_log_set(quiet_log, nullptr);
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    static ggml_backend_dev_t no_devices[] = {nullptr};
    mp.devices = no_devices;
    llama_model *model = llama_model_load_from_file(path.c_str(), mp);
    llama_log_set(nullptr, nullptr);
    ASSERT_NE(model, nullptr);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const auto context = [&]() {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = N_CTX;
        cp.n_batch = 256;
        cp.n_ubatch = 256;
        cp.n_seq_max = 3;
        cp.kv_unified = true;
        cp.n_threads = 2;
        cp.n_threads_batch = 2;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.op_offload = false;
        llama_log_set(quiet_log, nullptr);
        llama_context *ctx = llama_init_from_model(model, cp);
        llama_log_set(nullptr, nullptr);
        return ctx;
    };
    const std::vector<llama_token> tokens = tokens_of(3, 40);
    const std::vector<llama_token> head(tokens.begin(), tokens.begin() + 16);
    const std::vector<llama_token> tail(tokens.begin() + 16, tokens.end());

    // the same two decodes in a fresh context: cells 0 to 39, in order
    llama_context *fresh = context();
    ASSERT_NE(fresh, nullptr);
    ASSERT_FALSE(decode(fresh, 2, head, n_vocab).empty());
    const std::vector<float> expected = decode(fresh, 2, tail, n_vocab, 16);
    ASSERT_EQ(expected.size(), static_cast<size_t>(n_vocab));

    // sequence 0 in cells 0-99, sequence 1 in 100-239; sequence 1 is removed and sequence 2's first 16 tokens take
    // cells 100-115 (a removal moves the search to the lowest free cell), then sequence 0 is removed and the next 24
    // take cells 0-23: positions 16 to 39 lie in cells before positions 0 to 15
    llama_context *ctx = context();
    ASSERT_NE(ctx, nullptr);
    ASSERT_FALSE(decode(ctx, 0, tokens_of(1, 100), n_vocab).empty());
    ASSERT_FALSE(decode(ctx, 1, tokens_of(2, 140), n_vocab).empty());
    ASSERT_TRUE(llama_memory_seq_rm(llama_get_memory(ctx), 1, -1, -1));
    ASSERT_FALSE(decode(ctx, 2, head, n_vocab).empty());
    ASSERT_TRUE(llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1));
    const std::vector<float> wrapped = decode(ctx, 2, tail, n_vocab, 16);
    ASSERT_EQ(wrapped.size(), static_cast<size_t>(n_vocab)) << "the decode of sequence 2 failed";
    int differ = 0;
    for (int i = 0; i < n_vocab; ++i) {
        differ += wrapped[i] != expected[i] ? 1 : 0;
    }
    EXPECT_EQ(differ, 0) << "of " << n_vocab << " logits differ from the same tokens in a fresh context";

    llama_log_set(quiet_log, nullptr);
    llama_free(ctx);
    llama_free(fresh);
    llama_model_free(model);
    llama_log_set(nullptr, nullptr);
    std::remove(path.c_str());
}

} // namespace
