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

#include "tiny_llama_gguf.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

void quiet_log(ggml_log_level, const char *, void *) {}

struct lfm2_model {
    std::string path;
    llama_model *model = nullptr;

    explicit lfm2_model(bool dense_out) {
        path = jllama_test::write_tiny_lfm2_gguf(dense_out ? "jllama-lfm2-dense" : "jllama-lfm2", dense_out);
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
    ~lfm2_model() {
        if (model != nullptr) {
            llama_model_free(model);
        }
        if (!path.empty()) {
            std::remove(path.c_str());
        }
    }
    lfm2_model(const lfm2_model &) = delete;
    lfm2_model &operator=(const lfm2_model &) = delete;

    llama_context *context(bool embeddings) const {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 256;
        cp.n_batch = 64;
        cp.n_ubatch = 64;
        cp.n_seq_max = 1;
        cp.n_threads = 2;
        cp.n_threads_batch = 2;
        cp.embeddings = embeddings;
        cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.op_offload = false;
        llama_log_set(quiet_log, nullptr);
        llama_context *ctx = llama_init_from_model(model, cp);
        llama_log_set(nullptr, nullptr);
        return ctx;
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
    bool ok = batch != nullptr;
    for (size_t i = 0; ok && i < TOKENS.size(); ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, TOKENS[i]);
        const llama_pos pos = static_cast<llama_pos>(i);
        ok = idx == static_cast<int32_t>(i) && llama_batch_ext_set_pos(batch, idx, &pos) &&
             llama_batch_ext_set_output_logits(batch, idx, true);
    }
    llama_log_set(quiet_log, nullptr);
    out.decoded = ok && llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0;
    if (out.decoded) {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(m.model));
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
    llama_log_set(nullptr, nullptr);
    return out;
}

double max_abs_diff(const std::vector<std::vector<float>> &a, const std::vector<std::vector<float>> &b) {
    double d = 0.0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        for (size_t j = 0; j < a[i].size() && j < b[i].size(); ++j) {
            d = std::max(d, std::fabs(static_cast<double>(a[i][j]) - b[i][j]));
        }
    }
    return d;
}

// The F32 values of a tensor of a GGUF file.
std::vector<float> tensor_values(const std::string &path, const char *name) {
    ggml_context *data = nullptr;
    gguf_init_params params = {false, &data};
    gguf_context *g = gguf_init_from_file(path.c_str(), params);
    std::vector<float> values;
    if (g != nullptr && data != nullptr) {
        const ggml_tensor *t = ggml_get_tensor(data, name);
        if (t != nullptr && t->type == GGML_TYPE_F32) {
            const float *v = static_cast<const float *>(t->data);
            values.assign(v, v + ggml_nelements(t));
        }
    }
    if (g != nullptr) {
        gguf_free(g);
    }
    if (data != nullptr) {
        ggml_free(data);
    }
    return values;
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
    const std::vector<float> w = tensor_values(dense.path, "dense_2.weight");
    const std::vector<float> b = tensor_values(dense.path, "dense_2.bias");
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
