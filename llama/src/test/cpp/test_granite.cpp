// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
//
// Granite and Granite Switch over llama.h and the generator's models (tiny_model_spec::granite, granite_moe and
// granite_switch), held to equivalences rather than to numbers: a scale is the same as weights multiplied by it, a
// Granite whose scales are 1 is the llama decoder, and an adapter of Granite Switch that a control token turned on is
// the same as weights the adapter was merged into. b13722 (#35790) leaves the embedding's and the residual's scale
// out of the graph when it is 1; the first test counts the graph's SCALE nodes and is red without it.

#include "../src/llama-ext.h"
#include "llama.h"

#include "llama_direct_support.hpp"
#include "tiny_llama_gguf.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace {

using jllama_test::context_ptr;
using jllama_test::cpu_model;
using jllama_test::decode_outputs;
using jllama_test::last_output;
using jllama_test::max_abs_diff;
using jllama_test::name_ends_with;
using jllama_test::tiny_model_spec;
using jllama_test::tokens_of;
using jllama_test::write_tiny_llama_gguf;
using rows = std::vector<std::vector<float>>;

constexpr int N_PROMPT = 24;

context_ptr context_of(const cpu_model &m, uint32_t n_seq = 1) {
    return context_ptr(jllama_test::init_quietly(
        m.model, jllama_test::with_f32_cache(jllama_test::cpu_context_params(64 * n_seq, 64, 64, n_seq))));
}

// the logits of every token of one sequence, the whole of it in one batch; nothing when the model did not load
rows logits_of(const std::string &path, const std::vector<llama_token> &tokens) {
    const cpu_model m(path);
    const context_ptr ctx = context_of(m);
    return ctx == nullptr ? rows() : jllama_test::logits_of_every_token(ctx.get(), tokens, m.n_vocab());
}

rows logits_of(const tiny_model_spec &spec, const std::vector<llama_token> &tokens = tokens_of(1, N_PROMPT)) {
    return logits_of(write_tiny_llama_gguf(spec), tokens);
}

// every scale 1, the attention's at the default 1/sqrt(head_dim)
tiny_model_spec with_unit_scales(tiny_model_spec spec) {
    spec.logit_scale = spec.residual_scale = spec.embedding_scale = 1.0f;
    spec.attention_scale = 0.0f;
    return spec;
}

// the SCALE nodes of the graph the model computes a batch with, or -1 when it did not load
int scale_nodes(const tiny_model_spec &spec) {
    const cpu_model m(write_tiny_llama_gguf(spec));
    const context_ptr ctx = context_of(m);
    if (ctx == nullptr) {
        return -1;
    }
    const jllama_test::quiet_llama_log quiet;
    ggml_cgraph *gf = llama_graph_reserve(ctx.get(), 8, 1, 8);
    int n = gf == nullptr ? -1 : 0;
    for (int i = 0; gf != nullptr && i < ggml_graph_n_nodes(gf); ++i) {
        n += ggml_graph_node(gf, i)->op == GGML_OP_SCALE ? 1 : 0;
    }
    return n;
}

TEST(Granite, AScaleOfOneAddsNoNodeToTheGraph) {
    // The logits are always scaled. Beyond that: the embedding once and the residual twice per layer, and with
    // factors of 1 nothing (b13722, #35790: until then the same nodes, each multiplying by 1).
    for (const tiny_model_spec &spec :
         {tiny_model_spec::granite("jllama-granite-graph"), tiny_model_spec::granite_moe("jllama-granite-moe-graph"),
          tiny_model_spec::granite_switch("jllama-granite-switch-graph")}) {
        SCOPED_TRACE(spec.arch);
        EXPECT_EQ(scale_nodes(spec), 1 + 1 + 2 * spec.n_layer);
        EXPECT_EQ(scale_nodes(with_unit_scales(spec)), 1) << "a scale of 1 is computed";
    }
}

TEST(Granite, WithoutItsScalesItIsTheLlamaDecoder) {
    // the same weights under both architectures, the optional scales written as 1 and not written at all
    tiny_model_spec llama = tiny_model_spec::llama("jllama-granite-as-llama");
    llama.n_head_kv = 2;
    const rows want = logits_of(llama);
    ASSERT_EQ(want.size(), static_cast<size_t>(N_PROMPT));
    tiny_model_spec unit = with_unit_scales(tiny_model_spec::granite("jllama-granite-unit"));
    EXPECT_EQ(logits_of(unit), want);
    unit.residual_scale = unit.embedding_scale = 0.0f;
    EXPECT_EQ(logits_of(unit), want);
}

TEST(Granite, EachScaleIsTheSameAsWeightsMultipliedByIt) {
    for (const bool moe : {false, true}) {
        const tiny_model_spec unit = with_unit_scales(moe ? tiny_model_spec::granite_moe("jllama-granite-moe-folded")
                                                          : tiny_model_spec::granite("jllama-granite-folded"));
        const float attention = 0.5f;
        const struct {
            const char *name;
            float tiny_model_spec::*scale;
            float value;
            // the weights that take the factor, and the factor
            std::vector<std::pair<std::string, float>> folded;
        } cases[] = {
            {"logit_scale", &tiny_model_spec::logit_scale, 0.5f, {{"output.weight", 2.0f}}},
            {"embedding_scale", &tiny_model_spec::embedding_scale, 4.0f, {{"token_embd.weight", 4.0f}}},
            // the output of the attention and of the feed-forward, the shared expert's included
            {"residual_scale",
             &tiny_model_spec::residual_scale,
             0.5f,
             {{"attn_output.weight", 0.5f},
              {"ffn_down.weight", 0.5f},
              {"ffn_down_exps.weight", 0.5f},
              {"ffn_down_shexp.weight", 0.5f}}},
            // instead of 1/sqrt(head_dim)
            {"attention_scale",
             &tiny_model_spec::attention_scale,
             attention,
             {{"attn_q.weight", attention * std::sqrt(static_cast<float>(unit.head_dim))}}},
        };
        const std::vector<llama_token> tokens = tokens_of(1, N_PROMPT);
        const rows plain = logits_of(unit, tokens);
        ASSERT_EQ(plain.size(), static_cast<size_t>(N_PROMPT));
        for (const auto &c : cases) {
            SCOPED_TRACE(std::string(unit.arch) + ", " + c.name);
            tiny_model_spec spec = unit;
            spec.*c.scale = c.value;
            const rows scaled = logits_of(spec, tokens);
            ASSERT_EQ(scaled.size(), static_cast<size_t>(N_PROMPT));
            const cpu_model source(write_tiny_llama_gguf(unit)); // the file is removed with it
            const auto fold = [&c](const std::string &name, ggml_tensor *t) {
                for (const auto &[weight, factor] : c.folded) {
                    if (name == weight || name_ends_with(name, "." + weight)) {
                        float *data = jllama_test::f32_data(t);
                        std::transform(data, data + ggml_nelements(t), data, [f = factor](float x) { return x * f; });
                    }
                }
            };
            const rows folded = logits_of(
                jllama_test::with_tensors_rewritten(source.path, "jllama-granite-folded-weights", fold), tokens);
            ASSERT_EQ(folded.size(), static_cast<size_t>(N_PROMPT));
            EXPECT_LT(max_abs_diff(scaled, folded), 1e-4);
            EXPECT_GT(max_abs_diff(scaled, plain), 1e-2) << "the scale is not read";
        }
    }
}

// A copy of the Granite Switch file at path whose weights have the adapter of `slot` merged into them (0: none) and
// whose adapters are all zero.
std::string with_adapter_merged(const std::string &path, int slot) {
    const jllama_test::gguf_reader file(path);
    // adds B * A of the projection to the rows of w from first_row on
    const auto merge = [&](ggml_tensor *w, int64_t first_row, const std::string &projection) {
        const ggml_tensor *a = file.tensor(projection + ".lora_a"), *b = file.tensor(projection + ".lora_b");
        const int64_t in = a->ne[0], rank = a->ne[1], out = b->ne[1];
        const float *va = static_cast<const float *>(a->data) + slot * in * rank;
        const float *vb = static_cast<const float *>(b->data) + slot * rank * out;
        float *vw = jllama_test::f32_data(w) + first_row * in;
        for (int64_t o = 0; o < out; ++o) {
            for (int64_t r = 0; r < rank; ++r) {
                for (int64_t i = 0; i < in; ++i) {
                    vw[o * in + i] += vb[o * rank + r] * va[r * in + i];
                }
            }
        }
        return first_row + out;
    };
    return jllama_test::with_tensors_rewritten(
        path, "jllama-granite-switch-merged", [&](const std::string &name, ggml_tensor *t) {
            const std::string p = name.substr(0, name.rfind('.'));
            if (name_ends_with(name, ".lora_a") || name_ends_with(name, ".lora_b")) {
                std::fill_n(jllama_test::f32_data(t), ggml_nelements(t), 0.0f);
            } else if (name_ends_with(name, "attn_qkv.weight")) {
                const std::string block = p.substr(0, p.size() - std::string("attn_qkv").size());
                int64_t row = 0;
                for (const char *projection : {"attn_q", "attn_k", "attn_v"}) {
                    row = merge(t, row, block + projection);
                }
            } else if (file.tensor(p + ".lora_a") != nullptr) {
                merge(t, 0, p);
            }
        });
}

// Granite Switch's model with its control tokens' ids
struct switch_model : cpu_model {
    std::vector<llama_token> control;
    explicit switch_model(const tiny_model_spec &spec) : cpu_model(write_tiny_llama_gguf(spec)) {
        for (size_t i = 0; model != nullptr && i < spec.switch_tokens.size(); ++i) {
            control.push_back(n_vocab() - static_cast<int>(spec.switch_tokens.size() - i));
        }
    }
};

std::vector<llama_token> joined(std::vector<llama_token> a, const std::vector<llama_token> &b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

TEST(GraniteSwitch, AnAdapterIsTheSameAsItsWeightsMergedIntoTheModel) {
    // A prompt that starts with an adapter's control token runs under that adapter from its first token on: it answers
    // as the model with the adapter merged into its weights answers the prompt that starts with the token embedded in
    // the control token's place. Without a control token the model is the Granite of its weights.
    const tiny_model_spec spec = tiny_model_spec::granite_switch("jllama-granite-switch-merge");
    const switch_model m(spec);
    const context_ptr ctx = context_of(m);
    ASSERT_NE(ctx, nullptr);
    const int n_vocab = m.n_vocab();
    const std::vector<llama_token> text = tokens_of(1, N_PROMPT);
    const auto whole = [&](const std::vector<llama_token> &tokens) {
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        return jllama_test::logits_of_every_token(ctx.get(), tokens, n_vocab);
    };

    const rows base = whole(text);
    ASSERT_EQ(base.size(), text.size());
    tiny_model_spec granite = tiny_model_spec::granite("jllama-granite-switch-base");
    granite.fused_qkv = true;
    granite.special = spec.special; // the same vocabulary, so the same weights
    const rows want_base = logits_of(granite, text);
    ASSERT_EQ(want_base.size(), text.size());
    EXPECT_LT(max_abs_diff(base, want_base), 1e-4) << "without a control token an adapter is on";

    rows previous = whole(joined({spec.switch_substitutes[0]}, text));
    for (int slot = 1; slot <= 2; ++slot) {
        SCOPED_TRACE("adapter " + std::to_string(slot));
        const std::vector<llama_token> tokens = joined({m.control[slot - 1]}, text);
        const rows adapted = whole(tokens);
        ASSERT_EQ(adapted.size(), tokens.size());
        const rows merged =
            logits_of(with_adapter_merged(m.path, slot), joined({spec.switch_substitutes[slot - 1]}, text));
        ASSERT_EQ(merged.size(), tokens.size());
        EXPECT_LT(max_abs_diff(adapted, merged), 1e-3);
        EXPECT_GT(max_abs_diff(adapted, previous), 1e-1) << "the adapter changes nothing";
        // through the KV cache, which holds the control token for the tokens after it
        const rows stepwise = jllama_test::logits_token_by_token(ctx.get(), tokens, n_vocab);
        ASSERT_EQ(stepwise.size(), tokens.size());
        EXPECT_LT(max_abs_diff(stepwise, adapted), 1e-3) << "one token at a time";
        previous = adapted;
    }
}

TEST(GraniteSwitch, AnAdapterStartsAtItsTokenAndIsTheSequencesOwn) {
    // In the middle of a sequence the control token leaves the tokens before it as they were, and in a batch of three
    // sequences each has the adapter its own tokens name, also for the next token, which finds it in the KV cache.
    const switch_model m(tiny_model_spec::granite_switch("jllama-granite-switch-sequences"));
    const int n_vocab = m.model == nullptr ? 0 : m.n_vocab();
    const context_ptr ctx = context_of(m, 3);
    ASSERT_NE(ctx, nullptr);
    const std::vector<llama_token> head = tokens_of(1, 8), tail = tokens_of(2, 8);
    const std::vector<std::vector<llama_token>> prompts = {
        joined(joined(head, {m.control[0]}), tail),
        joined(joined(head, {m.control[1]}), tail),
        joined(joined(head, {'#'}), tail),
    };
    const auto next = [&](llama_seq_id seq) {
        return jllama_test::batch_part{seq, {65}, {true}, static_cast<llama_pos>(prompts[seq].size())};
    };
    std::vector<rows> alone;
    for (llama_seq_id seq = 0; seq < 3; ++seq) {
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        rows r =
            decode_outputs(ctx.get(), {{seq, prompts[seq], jllama_test::all_outputs(prompts[seq].size())}}, n_vocab);
        ASSERT_EQ(r.size(), prompts[seq].size());
        rows n = decode_outputs(ctx.get(), {next(seq)}, n_vocab);
        ASSERT_EQ(n.size(), 1u);
        r.push_back(n[0]);
        alone.push_back(std::move(r));
    }
    const auto before = [&](const rows &r) { return rows(r.begin(), r.begin() + head.size()); };
    const auto after = [&](const rows &r) { return rows(r.begin() + head.size(), r.end()); };
    for (const int seq : {0, 1}) {
        EXPECT_LT(max_abs_diff(before(alone[seq]), before(alone[2])), 1e-4) << "an adapter reaches back";
        EXPECT_GT(max_abs_diff(alone[seq].back(), alone[2].back()), 1e-1) << "adapter " << seq + 1 << " is not on";
    }
    EXPECT_GT(max_abs_diff(after(alone[0]), after(alone[1])), 1e-1) << "the two adapters are one";

    llama_memory_clear(llama_get_memory(ctx.get()), true);
    std::vector<jllama_test::batch_part> parts, nexts;
    for (llama_seq_id seq = 0; seq < 3; ++seq) {
        parts.push_back({seq, prompts[seq], last_output(prompts[seq].size())});
        nexts.push_back(next(seq));
    }
    const rows together = decode_outputs(ctx.get(), parts, n_vocab);
    const rows next_together = decode_outputs(ctx.get(), nexts, n_vocab);
    ASSERT_EQ(together.size(), 3u);
    ASSERT_EQ(next_together.size(), 3u);
    for (size_t seq = 0; seq < 3; ++seq) {
        EXPECT_LT(max_abs_diff(together[seq], alone[seq][prompts[seq].size() - 1]), 1e-3) << "sequence " << seq;
        EXPECT_LT(max_abs_diff(next_together[seq], alone[seq].back()), 1e-3) << "the next token of " << seq;
    }
}

} // namespace
