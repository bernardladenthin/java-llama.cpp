// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
//
// LFM2 in embeddings mode (b13193, #34407), over llama.h and the generator's LFM2 (write_tiny_lfm2_gguf: a short
// convolution, an attention and a short convolution layer).
//
// Until b13192 the LFM2 graph built its LM head only outside embeddings mode, so a context that asks for the hidden
// states (embeddings on, no pooling) had no logits: llama_get_logits answered nullptr, while every other decoder
// keeps both. Since #34407 the head is built always, and the graph skips it in embeddings mode only for a model with
// dense output modules (LFM2-ColBERT): an embedding model, whose outputs are its projected rows.
//
// Red-checked against the fetched tree: with the `if (!cparams.embeddings)` around the LM head of
// src/models/lfm2.cpp put back, the first test finds no logits; with the dense check of build_logits in
// src/llama-graph.cpp taken out, the second finds logits in the dense model's embeddings context.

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

using jllama_test::max_abs_diff;

struct lfm2_model : jllama_test::cpu_model {
    explicit lfm2_model(bool dense_out)
        : cpu_model(jllama_test::write_tiny_lfm2_gguf(dense_out ? "jllama-lfm2-dense" : "jllama-lfm2", dense_out)) {}

    llama_context *context(bool embeddings) const {
        llama_context_params cp = jllama_test::cpu_context_params(256, 64, 64);
        cp.embeddings = embeddings;
        cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
        return jllama_test::init_quietly(model, cp);
    }
};

const std::vector<llama_token> TOKENS = {72, 101, 108, 108, 111, 33, 32, 76};

// What a decode of TOKENS (every token an output) leaves: the logits and the embeddings of every token, each empty
// when the context has none.
struct outputs {
    bool decoded = false;
    std::vector<std::vector<float>> logits;
    std::vector<std::vector<float>> embd;
};

outputs decode_all(const lfm2_model &m, bool embeddings) {
    outputs out;
    llama_context *ctx = m.context(embeddings);
    if (ctx == nullptr) {
        return out;
    }
    llama_batch_ext *batch = llama_batch_ext_init(ctx);
    std::vector<int32_t> indices;
    const bool ok =
        batch != nullptr && jllama_test::add_part(batch, {0, TOKENS, jllama_test::all_outputs(TOKENS.size())}, indices);
    // the rows are read by position, so every token must be the output of its own place in the batch
    bool in_order = ok && indices.size() == TOKENS.size();
    for (size_t i = 0; in_order && i < indices.size(); ++i) {
        in_order = indices[i] == static_cast<int32_t>(i);
    }
    const jllama_test::quiet_llama_log quiet;
    out.decoded = in_order && llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0;
    if (out.decoded) {
        const int n_vocab = m.n_vocab();
        const int n_embd_out = llama_model_n_embd_out(m.model);
        // llama_get_logits and not _ith: the latter aborts a debug build when the context keeps no logits
        const float *logits = llama_get_logits(ctx);
        const float *embd = llama_get_embeddings(ctx);
        for (size_t i = 0; i < TOKENS.size(); ++i) {
            if (logits != nullptr) {
                out.logits.emplace_back(logits + i * n_vocab, logits + (i + 1) * n_vocab);
            }
            if (embd != nullptr) {
                out.embd.emplace_back(embd + i * n_embd_out, embd + (i + 1) * n_embd_out);
            }
        }
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    return out;
}

} // namespace

TEST(Lfm2, AnEmbeddingsContextKeepsItsLogits) {
    const lfm2_model m(false);
    ASSERT_NE(m.model, nullptr);
    const outputs plain = decode_all(m, false);
    const outputs embd = decode_all(m, true);
    ASSERT_TRUE(plain.decoded);
    ASSERT_TRUE(embd.decoded);
    ASSERT_EQ(plain.logits.size(), TOKENS.size());
    ASSERT_EQ(embd.embd.size(), TOKENS.size()) << "an embeddings context without pooling has a row per token";
    ASSERT_EQ(embd.logits.size(), TOKENS.size()) << "the embeddings context keeps no logits";
    EXPECT_LT(max_abs_diff(embd.logits, plain.logits), 1e-4)
        << "the logits of the embeddings context are not the model's";
}

TEST(Lfm2, ADenseEmbeddingModelOutputsItsProjectedRowsAndNoLogits) {
    const lfm2_model plain(false);
    const lfm2_model dense(true);
    ASSERT_NE(plain.model, nullptr);
    ASSERT_NE(dense.model, nullptr);
    EXPECT_EQ(llama_model_n_embd_out(dense.model), jllama_test::LFM2_EMBD_OUT);

    const outputs rows = decode_all(plain, true);
    const outputs projected = decode_all(dense, true);
    ASSERT_TRUE(rows.decoded);
    ASSERT_TRUE(projected.decoded);
    EXPECT_TRUE(projected.logits.empty()) << "a dense embedding model computes its LM head in embeddings mode";
    ASSERT_EQ(rows.embd.size(), TOKENS.size());
    ASSERT_EQ(projected.embd.size(), TOKENS.size());

    // the dense model's rows are dense_2 * (the plain model's rows) + bias: the two files share every other weight
    const jllama_test::gguf_reader file(dense.path);
    const std::vector<float> w = file.f32("dense_2.weight");
    const std::vector<float> b = file.f32("dense_2.bias");
    constexpr int N_IN = jllama_test::LFM2_EMBD, N_OUT = jllama_test::LFM2_EMBD_OUT;
    ASSERT_EQ(w.size(), static_cast<size_t>(N_IN * N_OUT));
    ASSERT_EQ(b.size(), static_cast<size_t>(N_OUT));
    double worst = 0.0;
    for (size_t t = 0; t < TOKENS.size(); ++t) {
        ASSERT_EQ(rows.embd[t].size(), static_cast<size_t>(N_IN));
        ASSERT_EQ(projected.embd[t].size(), static_cast<size_t>(N_OUT));
        for (int o = 0; o < N_OUT; ++o) {
            double want = b[o];
            for (int i = 0; i < N_IN; ++i) {
                want += static_cast<double>(w[o * N_IN + i]) * rows.embd[t][i];
            }
            worst = std::max(worst, std::fabs(want - projected.embd[t][o]));
        }
    }
    EXPECT_LT(worst, 1e-4) << "the dense model's rows are not the projection of the hidden states";

    // outside embeddings mode the dense module is not read: the two models generate alike (coverage)
    const outputs plain_logits = decode_all(plain, false);
    const outputs dense_logits = decode_all(dense, false);
    ASSERT_EQ(plain_logits.logits.size(), TOKENS.size());
    ASSERT_EQ(dense_logits.logits.size(), TOKENS.size());
    EXPECT_EQ(max_abs_diff(plain_logits.logits, dense_logits.logits), 0.0);
}
