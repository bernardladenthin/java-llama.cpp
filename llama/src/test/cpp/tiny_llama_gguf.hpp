// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

// A tiny random llama-architecture GGUF written with the public gguf API, shared by the tests that
// drive a real model without downloading one (test_c_api.cpp, test_lora_cache.cpp). The output of
// such a model is noise; it is deterministic for a given seed, which is all a contract test needs.

#pragma once

#include "ggml.h"
#include "gguf.h"
#include "test_temp_dir.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <random>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace jllama_test {

// std::normal_distribution, std::uniform_real_distribution and std::hash are not specified to the bit: libstdc++,
// libc++ and the MSVC STL draw other numbers from one seed, so every platform tested another random model, and a
// result of one could not be reproduced on another (ZAYA1's last router saturated on the Windows model only, which
// no Linux run could show). These draw from std::mt19937's raw output, which the standard fixes, with exact
// arithmetic, and round once to float: the same numbers on every platform.
inline double portable_unit(std::mt19937 &rng) { return static_cast<double>(rng()) / 4294967296.0; } // [0, 1)

// A normal-shaped sample: the sum of twelve uniforms in [0, 1) less 6 has mean 0 and variance 1 (Irwin-Hall),
// within 6 of the mean. Every term is a multiple of 2^-32 below 1, so the sum is exact in a double.
struct portable_normal {
    float mean;
    float stddev;
    portable_normal(float m, float s) : mean(m), stddev(s) {}
    float operator()(std::mt19937 &rng) const {
        double sum = 0.0;
        for (int i = 0; i < 12; ++i) {
            sum += portable_unit(rng);
        }
        return static_cast<float>(static_cast<double>(mean) + static_cast<double>(stddev) * (sum - 6.0));
    }
};

// Uniform in [a, b).
struct portable_uniform {
    float a;
    float b;
    portable_uniform(float lo, float hi) : a(lo), b(hi) {}
    float operator()(std::mt19937 &rng) const {
        return static_cast<float>(static_cast<double>(a) + (static_cast<double>(b) - a) * portable_unit(rng));
    }
};

// An integer in [lo, hi].
inline int portable_int(std::mt19937 &rng, int lo, int hi) {
    return lo + static_cast<int>(portable_unit(rng) * static_cast<double>(hi - lo + 1));
}

// FNV-1a over the bytes of a string: a seed derived from a name, the same on every platform.
inline uint32_t portable_hash(const std::string &text) {
    uint32_t h = 2166136261u;
    for (const unsigned char c : text) {
        h = (h ^ c) * 16777619u;
    }
    return h;
}

constexpr int N_VOCAB = 256; // one GPT-2 byte token per byte
constexpr int N_EMBD = 32;
constexpr int N_HEAD = 4;
constexpr int N_HEAD_KV = 4;
constexpr int HEAD_DIM = 8;
constexpr int N_FF = 64;
constexpr int N_LAYER = 2;
constexpr int N_CTX_TRAIN = 128;

// The 256 printable code points GPT-2's byte-level BPE maps the bytes to, as UTF-8.
inline std::vector<std::string> byte_tokens() {
    std::vector<int> bs;
    for (int b = '!'; b <= '~'; ++b)
        bs.push_back(b);
    for (int b = 0xA1; b <= 0xAC; ++b)
        bs.push_back(b);
    for (int b = 0xAE; b <= 0xFF; ++b)
        bs.push_back(b);
    std::vector<int> cs = bs;
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b);
            cs.push_back(256 + extra++);
        }
    }
    std::vector<std::string> tokens(256);
    for (size_t i = 0; i < bs.size(); ++i) {
        const int cp = cs[i];
        std::string s;
        if (cp < 0x80) {
            s += (char)cp;
        } else {
            s += (char)(0xC0 | (cp >> 6));
            s += (char)(0x80 | (cp & 0x3F));
        }
        tokens[bs[i]] = s;
    }
    return tokens;
}

inline ggml_tensor *add_random_tensor(gguf_context *g, ggml_context *ctx, std::mt19937 &rng, const std::string &name,
                                      std::initializer_list<int64_t> ne, float scale) {
    const std::vector<int64_t> d(ne);
    ggml_tensor *t = ggml_new_tensor(ctx, GGML_TYPE_F32, static_cast<int>(d.size()), d.data());
    portable_normal dist(0.0f, scale);
    auto *data = (float *)t->data;
    for (int64_t i = 0; i < ggml_nelements(t); ++i) {
        data[i] = d.size() == 1 ? 1.0f : dist(rng); // norms are ones, weights small noise
    }
    ggml_set_name(t, name.c_str());
    gguf_add_tensor(g, t);
    return t;
}

// Keep the generated tokens printable ASCII (never BOS/EOS): the output rows of every other
// byte are scaled to almost nothing, so greedy sampling over random logits lands on an ASCII
// byte with overwhelming probability. That matters for the streaming test -- a byte >= 0x80 is
// an incomplete UTF-8 sequence, which the server holds back instead of sending as a partial
// result, and a random model that happens to emit only those streams no partial chunk at all.
inline void confine_output_to_ascii(ggml_tensor *output) {
    auto *data = (float *)output->data;
    for (int64_t tok = 0; tok < output->ne[1]; ++tok) {
        const bool printable = tok >= ' ' && tok < 0x7F && tok != '<' && tok != '>';
        if (!printable) {
            for (int64_t i = 0; i < output->ne[0]; ++i) {
                data[tok * output->ne[0] + i] *= 1e-3f;
            }
        }
    }
}

// A two-layer llama with random weights and the GPT-2 byte tokenizer: enough for the server to
// load it, apply its fallback chat template and generate tokens. With fim, the byte tokens 1, 2 and
// 3 are declared its fill-in-the-middle prefix, suffix and middle tokens, which is all llama.cpp needs
// to format an infill prompt (the bytes never occur in the tests' text). The end-of-generation token
// is the byte eos, '>' unless a test needs to generate that character as text. Each string of special
// is appended to the vocabulary as one control token (ids 256, 257, ...), the way a model's vocabulary
// holds its chat-template tags; their output rows are scaled down like every non-printable byte's, so
// they are generated only when a sampler forces them. With shard_path, the tensors of the last layer
// are written to a second GGUF in a directory of its own instead -- an extra shard as --shard takes
// it (llama.cpp b12233): tensors only, no metadata, a name the split numbering does not know. The
// weights are the ones the unsplit model gets (same seed, same order), so both answer alike.
// The shape of one random model. The defaults are the model every test used before the struct
// existed, and a default spec writes exactly that file (same seed, same tensor order), so a test
// that compares answers across models keeps its meaning. A test that needs another shape names only
// what differs: wider rows for a quantization type with a block size (Q1_0 wants row lengths
// divisible by 128), a pooling type declared by the model itself, more layers.
struct tiny_model_spec {
    std::string prefix = "jllama-c-api";
    bool fim = false;
    // With fim, the bytes 4 and 5 are declared the repo-level FIM tokens too (FIM_REP, FIM_SEP), which
    // llama.cpp's infill prompt puts before the project name and before every extra file.
    bool fim_repo = false;
    uint32_t eos = '>';
    // Declares the end token a control token, as a real model's is: its piece is then not part of
    // the text (a normal token's is, so an answer of the default fixture ends with the byte).
    bool eos_is_control = false;
    std::vector<std::string> special = {};
    int n_embd = N_EMBD;
    int n_head = N_HEAD;
    int n_head_kv = N_HEAD_KV;
    int head_dim = HEAD_DIM;
    int n_ff = N_FF;
    int n_layer = N_LAYER;
    int n_ctx_train = N_CTX_TRAIN;
    int pooling_type = -1; // llama_pooling_type written as <arch>.pooling_type; -1 writes none
    // A mixture of experts when n_expert > 0: every layer's feed-forward is a router
    // (ffn_gate_inp) over n_expert experts, of which n_expert_used answer each token.
    int n_expert = 0;
    int n_expert_used = 0;
    // The architecture. "llama" is the plain decoder; "hy_v3" (dense, no experts) is the smallest
    // one llama.cpp has a multi-token-prediction graph for: the same decoder with a norm on the
    // query and key heads, and after the n_layer trunk layers n_layer_nextn MTP blocks -- a decoder
    // block each, plus the projection that joins a token embedding with the trunk's hidden state.
    std::string arch = "llama";
    int n_layer_nextn = 0;
    // With n_layer_nextn: only the MTP blocks, the token embedding and the output -- the sidecar file a
    // draft-mtp draft model is (-md), whose trunk layers llama.cpp does not require. With draft_vocab
    // (qwen35, b13009) the output has one row per entry, and the I64 tensor d2t maps those rows to token
    // ids: the MTP head's logits of every other token are -inf.
    bool mtp_only = false;
    std::vector<int64_t> draft_vocab = {};
    // The RMS norm's epsilon under <arch>.attention.layer_norm_epsilon, the key of a LayerNorm, instead of
    // layer_norm_rms_epsilon: what some converted Qwen (v1) and EXAONE files carry (b12990 reads it there).
    bool rms_eps_under_layer_norm_key = false;
    // qwen3vl: deepstack layers (<arch>.n_deepstack_layers). The model then takes input embeddings of
    // n_embd * (1 + n_deepstack) values, whose slices 1..n_deepstack are added to the outputs of the
    // first n_deepstack layers; a text token's are zero. No tensor changes, so the weights are the
    // same as without.
    int n_deepstack = 0;
    // A sliding attention window of n_swa positions, with arch "cohere2": the llama decoder without
    // the norm before the feed-forward and with the output tied to the token embedding, every layer
    // attending to the last n_swa positions only. Such a model cannot roll its memory back to an
    // earlier position, so the server keeps context checkpoints for it and appends them to a slot
    // file -- the one path the plain decoder never takes.
    int n_swa = 0;
    // false writes <arch>.attention.causal = false: a decoder whose tokens see the whole batch (as
    // the diffusion models' do), which llama.cpp must evaluate one ubatch per call
    bool causal = true;
    // Non-empty: the model is written as a gguf-split pair into this directory, as llama-gguf-split
    // writes one -- <prefix>-00001-of-00002.gguf with the metadata and every layer but the last,
    // -00002-of-00002.gguf with the last layer, both numbered by split.no / split.count /
    // split.tensors.count -- and the path returned is the first file's. The weights are the unsplit
    // model's (same seed, same order), so both answer alike.
    std::string split_dir = {};
    // > 0: a Mamba state that grows by exp(dt * ssm_a_growth) with every token instead of decaying,
    // so a long enough prompt overflows it to inf
    float ssm_a_growth = 0.0f;
    // arch "mamba" is a recurrent model: no attention and no KV cache, a state per layer that is
    // overwritten with every token (a convolution window and the state-space model's hidden state).
    // The server can only checkpoint such a model, and a slot file holds its state instead of rows.
    // A decision model, as /v1/systemone asks for: <arch>.decision.type names how the answers are
    // read, and the model carries a "systemone" chat template that renders one question. "openjev"
    // is the type a plain decoder can be: the answer is the distribution over the label tokens A, B,
    // ... at the end of the prompt, one single-byte token each in this vocabulary.
    std::string decision_type = {};
    // the "systemone" template of a decision model; empty is the openjev one below
    std::string systemone_template = {};
    // a token of `special` declared the vocabulary's mask token (tokenizer.ggml.mask_token_id), which
    // the decision type lfm2-d1-omni reads its answers at
    std::string mask_token = {};
    // <arch>.decision.labels: the tokens a decision is read at, one per option (h2o-lightning,
    // nvidia-nemotron-decision); each must be a single token of the vocabulary
    std::vector<std::string> decision_labels = {};
    // a token of `special` the vocabulary's ids name as <arch>.decision.state_end_token_id (nvidia-nemotron-decision:
    // the token between the state part and the question part of the prompt)
    std::string decision_state_end = {};
    // KV cache scales: one F32 scalar per layer and side (blk.N.attn_k.k_scale, attn_v.v_scale), which
    // an 8-bit float cache (--cache-type-k/-v f8_e4m3) divides K and V by before it stores them and
    // multiplies back in the attention, so the stored values fit the format's range. No other cache
    // type reads them. A scale that is zero or not finite fails the context with such a cache.
    bool cache_scales = false;
    float k_cache_scale = 1.0f;
    float v_cache_scale = 1.0f;
    // Weight scales (NVFP4's second scale, an FP8 checkpoint's per-tensor scale): an F32 tensor
    // <matrix>.scale next to a weight matrix, one value ({1}) or one per expert ({n_expert}), by which
    // llama.cpp multiplies the matrix's product (build_lora_mm). Written next to every matrix that has
    // one in llama.cpp's generic loader -- attention, feed-forward, experts, shared experts, the
    // recurrent in/out projections, the MTP block's projection, the output unless it is the token
    // embedding -- when weight_scale is not 0. With
    // weight_scale_folded the matrices hold their weights times the scale instead and no scale tensor
    // is written: the same random draws, so the two files are one model written two ways.
    float weight_scale = 0.0f;
    bool weight_scale_folded = false;
    // qwen3next only: the legacy layout of the delta net, one ssm_in for the queries, keys, values and
    // the gate, where a current conversion writes attn_qkv and attn_gate
    bool qwen3next_legacy = false;
    // The attention projections as one attn_qkv weight (the query, key and value rows one after the other),
    // which llama.cpp's loader accepts for every architecture that goes through create_tensor_qkv; its value
    // heads are then a view of the QKV product instead of a reshape of their own
    bool fused_qkv = false;
    // The vocabulary. BYTES is one GPT-2 byte token per byte and no merge that ever applies, so a
    // text is as many tokens as bytes. BPE_MERGES adds the merges that make "hello" and " world" one
    // token each (ids 256 + 3 and 256 + 8), the way a real BPE vocabulary works. SENTENCEPIECE is the
    // other tokenizer family ("llama"): scored pieces with U+2581 for a space, <unk>/<s>/</s> as
    // ids 0/1/2, every printable ASCII character as a piece and the pieces that build "hello" and
    // "world" as words.
    // SENTENCEPIECE_BYTES adds the 256 byte pieces (<0x00> .. <0xFF>) a real SentencePiece vocabulary
    // falls back to for a character it has no piece for. UNIGRAM is T5's tokenizer ("t5": the best
    // scoring segmentation, <pad> </s> <unk> first), RWKV the greedy longest match over byte strings
    // ("rwkv": escaped tokens, no special ones of its own). UNIGRAM_BYTES is UNIGRAM with the 256 byte pieces,
    // which a Unigram vocabulary falls back to since b13461.
    enum class tokenizer_kind { BYTES, BPE_MERGES, SENTENCEPIECE, SENTENCEPIECE_BYTES, UNIGRAM, RWKV, UNIGRAM_BYTES };
    tokenizer_kind tokenizer = tokenizer_kind::BYTES;
    // More pieces of the SentencePiece kinds (normal, scored -0.5, above every piece they are built
    // from), e.g. "\xE2\x96\x81<": a real Llama vocabulary joins the space prefix of a text with its
    // first character into one piece, which a text starting with "<|im_start|>" then begins with.
    std::vector<std::string> extra_pieces = {};
    // tokenizer.ggml.metaspace.prepend_scheme ("always", "first", "never"), written when not empty: since
    // b12747 an SPM vocabulary with "first" puts its space piece before the first text only, not after a
    // special token, and takes it off the first piece it detokenizes; since b12751 a BPE vocabulary with
    // "always" starts every word with U+2581.
    std::string metaspace_prepend_scheme = {};
    // The BPE kinds (BYTES, BPE_MERGES): tokenizer.ggml.pre, which selects llama.cpp's pre-tokenizer
    // and its flags ("inkling2": GPT-4o's regex, no BOS, ignore_merges since b12641), and normal tokens
    // after the bytes and the merged ones that no merge builds -- in byte-level form, "Ġworld" for
    // " world" -- which only a vocabulary with ignore_merges takes as a whole word.
    std::string pre_tokenizer = "default";
    std::vector<std::string> unmerged_tokens = {};
    // The BPE kinds: more merges, "a b" in rank order after the others, each adding the token "ab" when
    // the vocabulary lacks it -- e.g. digit merges that show where a pre-tokenizer splits a number.
    std::vector<std::string> extra_merges = {};
    // arch "domynedge" (Domyn Edge, b12568): per layer, 1 in swa_pattern is a sliding-window layer with
    // RoPE and heads of head_dim_swa, 0 a full-attention layer without RoPE (NoPE) and heads of head_dim;
    // n_rot_swa (-1: head_dim_swa) is how many dimensions of a sliding-window head RoPE rotates.
    std::vector<uint32_t> swa_pattern = {};
    // arch "llama4": <arch>.attention.sliding_window when 0 or above (0: every layer rotates, b13219; absent: the
    // chunked attention of the real models, every fourth layer without RoPE and with temperature tuning), and
    // <arch>.attention.rope_pattern when not empty (1 rotates the layer).
    int llama4_sliding_window = -1;
    std::vector<uint32_t> rope_pattern = {};
    // arch "apertus": the output layer's rows, <arch>.vocab_size_out (Apertus v1.5, b12898), when above 0
    // and below the vocabulary; llama.cpp pads the logits of the tokens past it with -FLT_MAX.
    int n_vocab_out = 0;
    int head_dim_swa = 0;
    int n_rot_swa = -1;
    // arch "gemma4": the last n_kv_shared layers keep no KV of their own and read the KV of the last
    // layer before them with the same attention type (a sliding-window one or a full one).
    int n_kv_shared = 0;
    // arch "gemma4": how many frequency pairs of a full-attention head RoPE rotates; rope_freqs holds 1 for
    // them and 1e30 for the rest, as the converter writes it for a partial rotation (-1: every pair, all ones).
    int rope_freqs_rotated = -1;

    // Qwen3-VL's text decoder (arch "qwen3vl"): the llama decoder with a norm on the query and key
    // heads, as hy_v3 has, and interleaved M-RoPE over rope.dimension_sections, where a token of a
    // text-only prompt has the position [p, p, p, 0]. Without the vision tower and without deepstack
    // layers, as a GGUF of the text model is.
    static tiny_model_spec qwen3vl(const std::string &prefix = "jllama-qwen3vl") {
        tiny_model_spec spec;
        spec.prefix = prefix;
        spec.arch = "qwen3vl";
        return spec;
    }

    // Qwen2-VL's text decoder (arch "qwen2vl"): the llama decoder with M-RoPE over rope.dimension_sections,
    // without the query and key norms of Qwen3-VL.
    static tiny_model_spec qwen2vl(const std::string &prefix = "jllama-qwen2vl") {
        tiny_model_spec spec;
        spec.prefix = prefix;
        spec.arch = "qwen2vl";
        return spec;
    }

    // Apertus: the llama decoder with a norm on the query and key heads and a feed-forward without a
    // gate, whose activation is xIELU with its four parameters per layer (written as arrays). With
    // vocab_out above 0 the output layer covers the first vocab_out tokens only, as Apertus v1.5's.
    static tiny_model_spec apertus(int vocab_out = 0, const std::string &prefix = "jllama-apertus") {
        tiny_model_spec spec;
        spec.prefix = prefix;
        spec.arch = "apertus";
        spec.n_vocab_out = vocab_out;
        return spec;
    }

    // A decoder with one MTP block, which --spec-type draft-mtp drafts with.
    static tiny_model_spec mtp(const std::string &prefix = "jllama-mtp") {
        tiny_model_spec spec;
        spec.prefix = prefix;
        spec.arch = "hy_v3";
        spec.n_layer_nextn = 1;
        return spec;
    }

    // The selection bias of a sigmoid router (exp_probs_b, MiniCPM5 MoE and Ergo), one value per expert -- for ZAYA1
    // one more, the skip class last; empty: ones, like every 1-D tensor, which bias every expert alike and so choose
    // nothing (TODO GN1).
    std::vector<float> expert_selection_bias = {};
    // deepseek2: every weight of attn_q_b multiplied by this factor after its draw, which multiplies every
    // attention logit by it (the query's nope and rope parts both come out of attn_q_b, and RoPE is linear)
    float query_factor = 1.0f;
    // deepseek2: the leading dense blocks (leading_dense_block_count); the rest are experts. n_layer makes every
    // block dense, the layout the converter writes for a DeepSeek-V2 without routed experts.
    int n_dense_lead = 1;
    // grovemoe: the experts in groups of experts_per_group, each group with one adjugate expert (ffn_*_chexps)
    // whose output, weighted by the routing weights of the chosen experts of its group, is added times
    // expert_group_scale. With grove_mirror every expert of a group is a copy of the group's first and the
    // group's adjugate expert a copy of it too; then the experts' down projections are multiplied by
    // grove_experts_factor and the adjugate experts' by grove_chunk_factor.
    int experts_per_group = 2;
    float expert_group_scale = 0.5f;
    bool grove_mirror = false;
    float grove_experts_factor = 1.0f;
    float grove_chunk_factor = 1.0f;
    // nemochonk: how many keys the lightning indexer keeps per query (attention.indexer.top_k); it engages only
    // where the context's cells (128 here) outnumber them, so 1 << 20 is a model whose indexer never engages.
    // router_bias_space is where the selection bias is added: to the router's logits ("logit") or to its sigmoid
    // scores ("score"). ssm_decay_min < 0 bounds the gated delta product's log decay below (ssm.decay_min).
    uint32_t indexer_top_k = 4;
    std::string router_bias_space = "logit";
    float ssm_decay_min = 0.0f;

    // Further metadata of the architecture, written as <arch>.<key>: a number (F32) or a string.
    std::vector<std::pair<std::string, float>> extra_f32 = {};
    std::vector<std::pair<std::string, std::string>> extra_str = {};
    std::vector<std::pair<std::string, uint32_t>> extra_u32 = {};
    // Metadata written under its own key, without the architecture's prefix (general.sampling.*): INT32.
    std::vector<std::pair<std::string, int32_t>> general_i32 = {};

    // A sliding-window decoder, for which the server writes context checkpoints.
    static tiny_model_spec swa(int window = 16, const std::string &prefix = "jllama-swa") {
        tiny_model_spec spec;
        spec.prefix = prefix;
        spec.arch = "cohere2";
        spec.n_swa = window;
        // a sliding-window layer and a full-attention one: Cohere2's own pattern of 4 makes both layers of a
        // two-layer model sliding, and the full-attention path (its iSWA cache's non-SWA half, the layer
        // without RoPE) ran in no test (TODO GN8)
        spec.swa_pattern = {1, 0};
        return spec;
    }

    // Domyn Edge (b12568, #32559): a sliding-window layer, a full-attention one, another sliding-window
    // one, the sliding-window heads half as wide and rotated by RoPE, the full-attention ones without
    // positions; a norm on the keys with a weight and one on the queries without, and a norm after the
    // attention and after the feed-forward (sandwich).
    static tiny_model_spec domyn_edge(int window = 8, const std::string &prefix = "jllama-domyn-edge") {
        tiny_model_spec spec;
        spec.prefix = prefix;
        spec.arch = "domynedge";
        spec.n_layer = 3;
        spec.n_swa = window;
        spec.swa_pattern = {1, 0, 1};
        spec.head_dim_swa = spec.head_dim / 2;
        return spec;
    }

    // Qwen (v1, arch "qwen"): the decoder with one QKV matrix and its bias, NeoX RoPE and a feed-forward whose
    // matrices are n_ff / 2 wide, as its loader reads them; every head its own key and value head.
    static tiny_model_spec qwen1(const std::string &prefix = "jllama-qwen1") {
        tiny_model_spec spec;
        spec.prefix = prefix;
        spec.arch = "qwen";
        spec.n_head_kv = spec.n_head;
        return spec;
    }

    // OLMo 2: no norm before the attention or the feed-forward, a norm after each (post_attention_norm,
    // post_ffw_norm, added to the residual), and norms on the queries and keys over their whole width
    // (n_head * head_dim, n_head_kv * head_dim) instead of per head.
    static tiny_model_spec olmo2(const std::string &prefix = "jllama-olmo2") {
        tiny_model_spec spec;
        spec.prefix = prefix;
        spec.arch = "olmo2";
        return spec;
    }

    // Gemma 4, dense and without per-layer embeddings: sliding, full, sliding, full layer, the last two
    // sharing the KV of the first two (layer 2 reads layer 0's, layer 3 layer 1's), the sliding-window
    // heads half as wide; norms on the queries and keys, sandwich norms, a GELU feed-forward, the
    // output tied to the token embedding.
    static tiny_model_spec gemma4(int window = 8, const std::string &prefix = "jllama-gemma4") {
        tiny_model_spec spec;
        spec.prefix = prefix;
        spec.arch = "gemma4";
        spec.n_layer = 4;
        spec.n_swa = window;
        spec.swa_pattern = {1, 0, 1, 0};
        spec.head_dim_swa = spec.head_dim / 2;
        spec.n_kv_shared = 2;
        return spec;
    }

    // RWKV7: no attention and no KV cache; every layer keeps a WKV state of head_dim x n_embd and the
    // token-shift rows of its time mix and channel mix (token_shift_count 2), and the value of the first
    // layer is mixed into every later one. LayerNorms with biases, the low-rank decay, in-context learning
    // rate, value-residual and gate projections of rank 4.
    // The WKV head is 64 wide, as in every real RWKV7: the CPU kernel's SIMD path steps through a head in
    // blocks of GGML_F32_STEP floats (32 with AVX2, 64 with AVX-512) without a remainder, so a narrower head
    // writes past the op's output (measured with valgrind at 8).
    static tiny_model_spec rwkv7(const std::string &prefix = "jllama-rwkv7") {
        tiny_model_spec spec;
        spec.prefix = prefix;
        spec.arch = "rwkv7";
        spec.n_embd = 128;
        spec.n_head = 2;
        spec.head_dim = 64;
        return spec;
    }

    // RWKV6: the same state as RWKV7 (a WKV state of head_dim x n_embd, two token-shift rows per layer and
    // sequence), with RWKV6's data-dependent token shift (time_mix_w1/w2 over five mixes, rank 4), a
    // data-dependent decay of rank 4, a bonus for the current token (time_mix_first) and a gated output;
    // the channel mix has a receptance. Heads of 64 wide, as in every real RWKV6.
    static tiny_model_spec rwkv6(const std::string &prefix = "jllama-rwkv6") {
        tiny_model_spec spec = rwkv7(prefix);
        spec.arch = "rwkv6";
        // as many key/value heads as WKV heads (n_embd / head_dim): RWKV6's graph repeats k and v to another
        // count (QRWKV6), and refuses one that does not divide it
        spec.n_head_kv = spec.n_head;
        return spec;
    }

    // A recurrent model (Mamba).
    static tiny_model_spec recurrent(const std::string &prefix = "jllama-mamba") {
        tiny_model_spec spec;
        spec.prefix = prefix;
        spec.arch = "mamba";
        return spec;
    }

    // Qwen3-Next: a gated delta net (layer 0) and gated attention (layer 1), both with a mixture of
    // experts and a shared expert behind them; the delta net reads its projections from attn_qkv and
    // attn_gate (the converter's layout, not the legacy ssm_in).
    static tiny_model_spec qwen3next(const std::string &prefix = "jllama-qwen3next") {
        tiny_model_spec spec;
        spec.prefix = prefix;
        spec.arch = "qwen3next";
        spec.n_head_kv = 2;
        spec.n_expert = 2;
        spec.n_expert_used = 1;
        return spec;
    }

    // Qwen3.5: the delta net (layer 0) and the gated attention (layer 1) of Qwen3-Next, but a dense
    // feed-forward, separate beta and alpha projections and RoPE in sections, and with n_layer_nextn
    // MTP blocks after them (a gated attention block each, plus the projection that joins a token
    // embedding with the trunk's hidden state). It is one of the architectures llama.cpp rolls a
    // recurrent state back for (llm_arch_supports_rs_rollback): a draft that needs it (draft-mtp,
    // n_rs_seq > 0) has the delta net replay the kept tokens since b12676 (rs_replay).
    static tiny_model_spec qwen35(const std::string &prefix = "jllama-qwen35", int n_layer_nextn = 0) {
        tiny_model_spec spec;
        spec.prefix = prefix;
        spec.arch = "qwen35";
        spec.n_head_kv = 2;
        spec.n_layer_nextn = n_layer_nextn;
        return spec;
    }

    // ZAYA1 (Zyphra, b12517): every layer a CCA attention -- the queries and keys of the last two
    // positions convolved (kernel 2, a recurrent state), the second of the two value heads the previous
    // token's -- and a mixture of experts behind a router MLP that can also skip the experts (one class
    // more than experts), with learned residual scales around both. Top-1 routing, 2 kv heads.
    static tiny_model_spec zaya1(const std::string &prefix = "jllama-zaya1") {
        tiny_model_spec spec;
        spec.prefix = prefix;
        spec.arch = "zaya1";
        spec.n_head_kv = 2;
        spec.n_expert = 2;
        spec.n_expert_used = 1;
        return spec;
    }

    // ZAYA1 four times as wide (rows of 128, heads of 32): every matrix a Q8_0 block fits, so the
    // quantizer decides by name which ones it keeps in F32.
    static tiny_model_spec zaya1_wide(const std::string &prefix = "jllama-zaya1-wide") {
        tiny_model_spec spec = zaya1(prefix);
        spec.n_embd = 128;
        spec.head_dim = 32;
        spec.n_ff = 256;
        return spec;
    }

    // MiniCPM5 MoE (b12847): llama attention whose output is gated by sigmoid(attn_gate x) before the output
    // projection, a leading dense block (layer 0) and a mixture of four experts behind a sigmoid router with a
    // selection bias (exp_probs_b) and a shared expert (layer 1). Top-2 routing, 2 kv heads.
    static tiny_model_spec minicpm5_moe(const std::string &prefix = "jllama-minicpm5-moe") {
        tiny_model_spec spec;
        spec.prefix = prefix;
        spec.arch = "minicpm5_moe";
        spec.n_head_kv = 2;
        spec.n_expert = 4;
        spec.n_expert_used = 2;
        return spec;
    }

    // Ergo (Amazon-FMR, b12938, #33485): a sliding-window layer with RoPE, a full-attention one without
    // positions (NoPE), another sliding-window one; norms on the query and key heads, a norm after the attention
    // and after the feed-forward (sandwich), each residual branch's input multiplied by a learned scale per
    // channel (attn_resid_scale, ffn_resid_scale); a leading dense block (layer 0, up and down with ReLU^2, no
    // gate) and behind it four experts with a norm on each expert's output (ffn_post_exp_norm) behind a sigmoid
    // router with a selection bias, plus a shared expert with a norm of its own. Top-2 routing, 2 kv heads.
    static tiny_model_spec ergo(int window = 8, const std::string &prefix = "jllama-ergo") {
        tiny_model_spec spec;
        spec.prefix = prefix;
        spec.arch = "ergo";
        spec.n_layer = 3;
        spec.n_head_kv = 2;
        spec.n_expert = 4;
        spec.n_expert_used = 2;
        spec.n_swa = window;
        spec.swa_pattern = {1, 0, 1};
        return spec;
    }

    // DeepSeek-V2/V3's decoder (arch "deepseek2", the layout of DeepSeek V3, Kimi K2 and GLM 4.7 Flash too):
    // multi-head latent attention -- the query through a low-rank projection (attn_q_a, a norm, attn_q_b), the
    // keys and values compressed into one latent row per token (attn_kv_a_mqa, a norm) that the KV cache keeps
    // as a single head, with the nope part of each head's query absorbed into the latent through attn_k_b and the
    // output decompressed through attn_v_b --, RoPE over the last head_dim dimensions of each head only; a
    // leading dense block, then four experts behind a sigmoid router with a selection bias, plus a shared expert.
    // Top-2 routing.
    static tiny_model_spec deepseek2(const std::string &prefix = "jllama-deepseek2") {
        tiny_model_spec spec;
        spec.prefix = prefix;
        spec.arch = "deepseek2";
        spec.n_layer = 3;
        spec.n_head_kv = 1; // the latent is one head (the converter writes num_key_value_heads 1)
        spec.n_expert = 4;
        spec.n_expert_used = 2;
        return spec;
    }

    // GroveMoE (arch "grovemoe"): the decoder with norms on the query and key heads and NeoX RoPE, and a mixture
    // of four experts in two groups of two, each group with an adjugate expert (see experts_per_group). Top-2.
    static tiny_model_spec grovemoe(const std::string &prefix = "jllama-grovemoe") {
        tiny_model_spec spec;
        spec.prefix = prefix;
        spec.arch = "grovemoe";
        spec.n_head_kv = 2;
        spec.n_expert = 4;
        spec.n_expert_used = 2;
        return spec;
    }

    // NemoChonk (arch "nemochonk", b13444 #35028; its MTP block in the same file since b13448 #35052; the recurrent
    // rollback of a rejected draft since b13518 #35206), in the layout of upstream's converter (conversion/
    // nemochonk.py) with small widths: three residual streams (hyper-connections: every sublayer reads a weighted
    // sum of them and writes its output into them through a mixing matrix), a gated delta product (three
    // Householder updates per token over a state of 128 x 128 per group, the only state size llama.cpp loads; two
    // groups) in layers 0 and 2, and in layer 1 attention of one key head without positions behind a lightning
    // indexer that keeps the indexer_top_k best keys, followed by a latent mixture of experts (the routed input
    // projected to 16, four experts of which two answer, a sigmoid router with a selection bias, one shared
    // expert); layer 0 has a dense ReLU^2 feed-forward, layer 2 none. With n_layer_nextn 1 an MTP block (attention
    // and the latent experts) follows, drawn after the trunk, so a file with and without it share every trunk weight.
    static tiny_model_spec nemochonk(const std::string &prefix = "jllama-nemochonk", int n_layer_nextn = 0) {
        tiny_model_spec spec;
        spec.prefix = prefix;
        spec.arch = "nemochonk";
        spec.n_layer = 3;
        spec.n_head_kv = 1;
        spec.n_expert = 4;
        spec.n_expert_used = 2;
        spec.n_layer_nextn = n_layer_nextn;
        return spec;
    }

    // Llama 4 (arch "llama4"): the llama decoder with every second layer a mixture of four experts behind a
    // sigmoid router (top-1, as the real models) plus a shared expert, the others dense (interleave_moe_layer_step
    // 2); four layers, so that the real models' pattern leaves the last one without RoPE.
    static tiny_model_spec llama4(const std::string &prefix = "jllama-llama4") {
        tiny_model_spec spec;
        spec.prefix = prefix;
        spec.arch = "llama4";
        spec.n_layer = 4;
        spec.n_head_kv = 2;
        spec.n_expert = 4;
        spec.n_expert_used = 1;
        return spec;
    }

    // GPT-NeoX (arch "gptneox", the Pythia models): LayerNorms with biases, one QKV matrix with its bias, RoPE, a
    // feed-forward of up and down with biases and no gate, attention and feed-forward in parallel on the same input.
    // Its activation is <arch>.hidden_activation when the file names one (extra_str), else exact GELU (b13549).
    static tiny_model_spec gptneox(const std::string &prefix = "jllama-gptneox") {
        tiny_model_spec spec;
        spec.prefix = prefix;
        spec.arch = "gptneox";
        return spec;
    }

    // A decision model of type "openjev" (see decision_type).
    static tiny_model_spec decision(const std::string &prefix = "jllama-decision") {
        tiny_model_spec spec;
        spec.prefix = prefix;
        spec.decision_type = "openjev";
        spec.n_ctx_train = 1024; // a question, its options and the state are one prompt
        return spec;
    }

    // Nemotron 3.5 Decision (decision type "nvidia-nemotron-decision", b13205, #33620): the decoder without causal
    // attention, read at its mask token "<mask>" (a control token) over the logits of the label tokens A to D, after a
    // prompt the "systemone" template renders from the request as a JSON-like text (decision_content), the mask after
    // the question part (or the whole prompt, decision_part "full").
    static tiny_model_spec nemotron_decision(const std::string &prefix = "jllama-nemotron-decision") {
        tiny_model_spec spec = decision(prefix);
        spec.decision_type = "nvidia-nemotron-decision";
        spec.causal = false;
        spec.special = {"<mask>"};
        spec.mask_token = "<mask>";
        spec.decision_labels = {"A", "B", "C", "D"};
        spec.systemone_template = "{{ decision_content }}{% if decision_part != 'state' %}<mask>{% endif %}";
        return spec;
    }

    // A model whose every weight row is `width` long (width must be a multiple of the head count).
    static tiny_model_spec wide(int width, const std::string &prefix = "jllama-wide") {
        tiny_model_spec spec;
        spec.prefix = prefix;
        spec.n_embd = width;
        spec.head_dim = width / spec.n_head;
        spec.n_ff = 2 * width;
        return spec;
    }
};

// Writes a generated GGUF and, when the write fails part way (a full disk), removes what it left: a cut
// file under a name a test loads would be read as a model.
inline bool write_gguf_whole(const gguf_context *g, const std::string &path) {
    if (gguf_write_to_file(g, path.c_str(), false)) {
        return true;
    }
    std::error_code ec;
    std::filesystem::remove(std::filesystem::u8path(path), ec);
    return false;
}

// The spec's selection bias into the router's exp_probs_b, when it names one.
inline void set_expert_selection_bias(ggml_tensor *bias, const tiny_model_spec &spec) {
    if (spec.expert_selection_bias.empty()) {
        return;
    }
    GGML_ASSERT(static_cast<int64_t>(spec.expert_selection_bias.size()) == ggml_nelements(bias));
    std::copy(spec.expert_selection_bias.begin(), spec.expert_selection_bias.end(), static_cast<float *>(bias->data));
}

inline std::string write_tiny_llama_gguf(const tiny_model_spec &spec, std::string *shard_path = nullptr) {
    static std::atomic<int> counter{0};
    static const unsigned run_id = std::random_device{}();
    const std::string path = (jllama_test::test_temp_directory() /
                              (spec.prefix + "-" + std::to_string(run_id) + "-" + std::to_string(counter++) + ".gguf"))
                                 .string();
    std::mt19937 rng(42);
    gguf_context *g = gguf_init_empty();
    const std::string a = spec.arch;
    const bool hy_v3 = spec.arch == "hy_v3";
    const bool qwen3vl = spec.arch == "qwen3vl";
    const bool qwen2vl = spec.arch == "qwen2vl";
    const bool cohere2 = spec.arch == "cohere2";
    const bool mamba = spec.arch == "mamba";
    const bool rwkv7 = spec.arch == "rwkv7";
    const bool rwkv6 = spec.arch == "rwkv6";
    constexpr int RWKV_LORA = 4;
    const bool qwen3next = spec.arch == "qwen3next";
    const bool qwen35 = spec.arch == "qwen35";
    const bool zaya1 = spec.arch == "zaya1";
    const bool domyn = spec.arch == "domynedge";
    const bool gemma4 = spec.arch == "gemma4";
    const bool minicpm5 = spec.arch == "minicpm5_moe";
    const bool apertus = spec.arch == "apertus";
    const bool ergo = spec.arch == "ergo";
    const bool olmo2 = spec.arch == "olmo2";
    const bool deepseek2 = spec.arch == "deepseek2";
    const bool grovemoe = spec.arch == "grovemoe";
    const bool qwen1 = spec.arch == "qwen";
    const bool nemochonk = spec.arch == "nemochonk";
    const bool gptneox = spec.arch == "gptneox";
    const bool llama4 = spec.arch == "llama4";
    // deepseek2's latent attention: the query's and the latent's low ranks, the nope part of a head's key and
    // its value width; the rope part is head_dim (rope.dimension_count, 8). Apart from each other and from the
    // sizes made of them -- the cached key row kv_lora + rope (24), a head's query and key nope + rope (20) --,
    // except nope == v as in the real models (DeepSeek-V3: 1536, 512, 128, 64, 128), so that a size taken for
    // another one fails the load or the reference of test_deepseek2.cpp: the query's rank against the latent's or
    // the cached key row, the nope part against the rope part, kq_scale's 1/sqrt(nope + rope) against
    // 1/sqrt(kv_lora + rope), and n_head * v against n_embd.
    constexpr int DS_Q_LORA = 28, DS_KV_LORA = 16, DS_NOPE = 12, DS_V = 12;
    constexpr int SSM_CONV = 4, SSM_STATE = 8, SSM_DT_RANK = 4;
    constexpr int ZAYA_CONV = 2;         // the only kernel llama.cpp's CCA takes
    const int ZAYA_ROUTER = spec.n_embd; // the router's hidden width, as upstream's own arch test has it
    // the gated delta net has fewer key heads than value heads, as Qwen3-Next and Qwen3.5 do (16 and 32), so
    // that every value head shares its key head with another one
    constexpr int GDN_K_HEADS = 2, GDN_V_HEADS = 4, GDN_HEAD_DIM = 8;
    constexpr int GDN_KEY = GDN_K_HEADS * GDN_HEAD_DIM, GDN_INNER = GDN_V_HEADS * GDN_HEAD_DIM;
    const int ssm_inner = 2 * spec.n_embd; // the only expansion factor llama.cpp loads
    // nemochonk: the gated delta product's two groups of a 128-wide state and a 64-wide value each, three
    // Householder updates per token (fixed in llama.cpp), a convolution of four taps over its q, k and v; three
    // residual streams; the latent experts' width 16 and their (and the shared expert's) width 32; an indexer of
    // two heads of 8. Layers 0 and 2 are the delta product, layer 1 and the MTP block attention; layer 0 has the
    // dense feed-forward, layer 1 and the MTP block the experts.
    constexpr int NC_GROUPS = 2, NC_STATE = 128, NC_VHEAD = 64, NC_UPDATES = 3, NC_CONV = 4, NC_STREAMS = 3;
    constexpr int NC_LATENT = 16, NC_FF_EXP = 32, NC_IDX_HEADS = 2, NC_IDX_DIM = 8;
    const auto nc_recurrent = [&](int il) { return il < spec.n_layer && il % 2 == 0; };
    const auto nc_dense = [&](int il) { return il == 0; };
    const auto nc_experts = [&](int il) { return il % 2 == 1; };
    const int n_layer_all = spec.n_layer + spec.n_layer_nextn;
    gguf_set_val_str(g, "general.architecture", a.c_str());
    if (hy_v3) {
        gguf_set_val_u32(g, (a + ".expert_feed_forward_length").c_str(), static_cast<uint32_t>(spec.n_ff));
    }
    if (spec.n_layer_nextn > 0) {
        gguf_set_val_u32(g, (a + ".nextn_predict_layers").c_str(), static_cast<uint32_t>(spec.n_layer_nextn));
    }
    gguf_set_val_u32(g, (a + ".context_length").c_str(), spec.n_ctx_train);
    gguf_set_val_u32(g, (a + ".embedding_length").c_str(), spec.n_embd);
    gguf_set_val_u32(g, (a + ".block_count").c_str(), n_layer_all);
    gguf_set_val_u32(g, (a + ".feed_forward_length").c_str(), spec.n_ff);
    gguf_set_val_u32(g, (a + ".attention.head_count").c_str(), spec.n_head);
    gguf_set_val_u32(g, (a + ".attention.head_count_kv").c_str(), spec.n_head_kv);
    gguf_set_val_f32(g,
                     (a + (spec.rms_eps_under_layer_norm_key ? ".attention.layer_norm_epsilon"
                                                             : ".attention.layer_norm_rms_epsilon"))
                         .c_str(),
                     1e-5f);
    gguf_set_val_u32(g, (a + ".rope.dimension_count").c_str(), spec.head_dim);
    for (const auto &kv : spec.extra_f32) {
        gguf_set_val_f32(g, (a + "." + kv.first).c_str(), kv.second);
    }
    for (const auto &kv : spec.extra_str) {
        gguf_set_val_str(g, (a + "." + kv.first).c_str(), kv.second.c_str());
    }
    for (const auto &kv : spec.extra_u32) {
        gguf_set_val_u32(g, (a + "." + kv.first).c_str(), kv.second);
    }
    for (const auto &kv : spec.general_i32) {
        gguf_set_val_i32(g, kv.first.c_str(), kv.second);
    }
    if (spec.n_deepstack > 0) {
        gguf_set_val_u32(g, (a + ".n_deepstack_layers").c_str(), static_cast<uint32_t>(spec.n_deepstack));
    }
    if (qwen3vl || qwen2vl || qwen35) {
        // half the head in four sections, as the real 24/20/20/0 of a head of 128
        const int32_t sections[4] = {spec.head_dim / 4, spec.head_dim / 8, spec.head_dim / 8, 0};
        gguf_set_arr_data(g, (a + ".rope.dimension_sections").c_str(), GGUF_TYPE_INT32, sections, 4);
    }
    if (rwkv7) {
        gguf_set_val_u32(g, (a + ".wkv.head_size").c_str(), static_cast<uint32_t>(spec.head_dim));
        gguf_set_val_f32(g, (a + ".attention.layer_norm_epsilon").c_str(), 1e-5f);
        for (const char *rank : {"decay", "iclr", "value_residual_mix", "gate"}) {
            gguf_set_val_u32(g, (a + ".attention." + rank + "_lora_rank").c_str(), RWKV_LORA);
        }
        gguf_set_val_u32(g, (a + ".token_shift_count").c_str(), 2);
    }
    if (rwkv6) {
        gguf_set_val_u32(g, (a + ".wkv.head_size").c_str(), static_cast<uint32_t>(spec.head_dim));
        gguf_set_val_f32(g, (a + ".attention.layer_norm_epsilon").c_str(), 1e-5f);
        gguf_set_val_u32(g, (a + ".time_mix_extra_dim").c_str(), RWKV_LORA);
        gguf_set_val_u32(g, (a + ".time_decay_extra_dim").c_str(), RWKV_LORA);
        gguf_set_val_u32(g, (a + ".token_shift_count").c_str(), 2);
    }
    if (mamba) {
        gguf_set_val_u32(g, (a + ".ssm.conv_kernel").c_str(), SSM_CONV);
        gguf_set_val_u32(g, (a + ".ssm.inner_size").c_str(), static_cast<uint32_t>(ssm_inner));
        gguf_set_val_u32(g, (a + ".ssm.state_size").c_str(), SSM_STATE);
        gguf_set_val_u32(g, (a + ".ssm.time_step_rank").c_str(), SSM_DT_RANK);
    }
    if (qwen3next || qwen35) {
        if (qwen3next) {
            gguf_set_val_u32(g, (a + ".expert_feed_forward_length").c_str(), static_cast<uint32_t>(spec.n_ff));
            gguf_set_val_u32(g, (a + ".expert_shared_feed_forward_length").c_str(), static_cast<uint32_t>(spec.n_ff));
        }
        gguf_set_val_u32(g, (a + ".ssm.conv_kernel").c_str(), SSM_CONV);
        gguf_set_val_u32(g, (a + ".ssm.inner_size").c_str(), GDN_INNER);
        gguf_set_val_u32(g, (a + ".ssm.state_size").c_str(), GDN_HEAD_DIM);
        gguf_set_val_u32(g, (a + ".ssm.time_step_rank").c_str(), GDN_V_HEADS);
        gguf_set_val_u32(g, (a + ".ssm.group_count").c_str(), GDN_K_HEADS);
        gguf_set_val_u32(g, (a + ".full_attention_interval").c_str(), 2);
    }
    if (gptneox) {
        gguf_set_val_f32(g, (a + ".attention.layer_norm_epsilon").c_str(), 1e-5f);
        gguf_set_val_bool(g, (a + ".use_parallel_residual").c_str(), true);
    }
    if (nemochonk) {
        // per layer: no key head marks the delta product, a dense feed-forward width, an expert width
        std::vector<uint32_t> kv, ff, ff_exp;
        for (int il = 0; il < n_layer_all; ++il) {
            kv.push_back(nc_recurrent(il) ? 0 : 1);
            ff.push_back(nc_dense(il) ? static_cast<uint32_t>(spec.n_ff) : 0);
            ff_exp.push_back(nc_experts(il) ? NC_FF_EXP : 0);
        }
        gguf_set_arr_data(g, (a + ".attention.head_count_kv").c_str(), GGUF_TYPE_UINT32, kv.data(), kv.size());
        gguf_set_arr_data(g, (a + ".feed_forward_length").c_str(), GGUF_TYPE_UINT32, ff.data(), ff.size());
        gguf_set_arr_data(g, (a + ".expert_feed_forward_length").c_str(), GGUF_TYPE_UINT32, ff_exp.data(),
                          ff_exp.size());
        gguf_set_val_f32(g, (a + ".attention.layer_norm_epsilon").c_str(), 1e-5f); // the indexer's LayerNorms
        gguf_set_val_u32(g, (a + ".attention.indexer.head_count").c_str(), NC_IDX_HEADS);
        gguf_set_val_u32(g, (a + ".attention.indexer.key_length").c_str(), NC_IDX_DIM);
        gguf_set_val_u32(g, (a + ".attention.indexer.top_k").c_str(), spec.indexer_top_k);
        gguf_set_val_u32(g, (a + ".ssm.conv_kernel").c_str(), NC_CONV);
        gguf_set_val_u32(g, (a + ".ssm.state_size").c_str(), NC_STATE);
        gguf_set_val_u32(g, (a + ".ssm.group_count").c_str(), NC_GROUPS);
        gguf_set_val_u32(g, (a + ".ssm.time_step_rank").c_str(), NC_GROUPS);
        gguf_set_val_u32(g, (a + ".ssm.inner_size").c_str(), NC_GROUPS * NC_VHEAD);
        if (spec.ssm_decay_min < 0.0f) {
            gguf_set_val_f32(g, (a + ".ssm.decay_min").c_str(), spec.ssm_decay_min);
        }
        gguf_set_val_u32(g, (a + ".hyper_connection.count").c_str(), NC_STREAMS);
        gguf_set_val_u32(g, (a + ".moe_latent_size").c_str(), NC_LATENT);
        gguf_set_val_u32(g, (a + ".expert_shared_count").c_str(), 1);
        gguf_set_val_f32(g, (a + ".expert_weights_scale").c_str(), 2.0f);
        gguf_set_val_bool(g, (a + ".expert_weights_norm").c_str(), true);
        gguf_set_val_u32(g, (a + ".expert_gating_func").c_str(), 2); // sigmoid
        gguf_set_val_str(g, (a + ".router_bias_space").c_str(), spec.router_bias_space.c_str());
    }
    if (minicpm5) {
        gguf_set_val_u32(g, (a + ".leading_dense_block_count").c_str(), 1);
        gguf_set_val_u32(g, (a + ".expert_feed_forward_length").c_str(), static_cast<uint32_t>(spec.n_ff));
        gguf_set_val_u32(g, (a + ".expert_shared_count").c_str(), 1);
        gguf_set_val_f32(g, (a + ".expert_weights_scale").c_str(), 2.0f);
        gguf_set_val_bool(g, (a + ".expert_weights_norm").c_str(), true);
    }
    if (deepseek2) {
        gguf_set_val_u32(g, (a + ".leading_dense_block_count").c_str(), static_cast<uint32_t>(spec.n_dense_lead));
        gguf_set_val_u32(g, (a + ".attention.q_lora_rank").c_str(), DS_Q_LORA);
        gguf_set_val_u32(g, (a + ".attention.kv_lora_rank").c_str(), DS_KV_LORA);
        // the KV cache keeps the latent and the rope part as one head; the heads after decompression are wider
        gguf_set_val_u32(g, (a + ".attention.key_length").c_str(), static_cast<uint32_t>(DS_KV_LORA + spec.head_dim));
        gguf_set_val_u32(g, (a + ".attention.value_length").c_str(), DS_KV_LORA);
        gguf_set_val_u32(g, (a + ".attention.key_length_mla").c_str(), static_cast<uint32_t>(DS_NOPE + spec.head_dim));
        gguf_set_val_u32(g, (a + ".attention.value_length_mla").c_str(), DS_V);
        gguf_set_val_u32(g, (a + ".expert_feed_forward_length").c_str(), static_cast<uint32_t>(spec.n_ff));
        gguf_set_val_u32(g, (a + ".expert_shared_count").c_str(), 1);
        gguf_set_val_f32(g, (a + ".expert_weights_scale").c_str(), 2.0f);
        gguf_set_val_bool(g, (a + ".expert_weights_norm").c_str(), true);
        gguf_set_val_u32(g, (a + ".expert_gating_func").c_str(), 2); // sigmoid, as DeepSeek V3 and Kimi K2
    }
    if (grovemoe) {
        gguf_set_val_u32(g, (a + ".expert_feed_forward_length").c_str(), static_cast<uint32_t>(spec.n_ff));
        gguf_set_val_u32(g, (a + ".expert_chunk_feed_forward_length").c_str(), static_cast<uint32_t>(spec.n_ff));
        gguf_set_val_u32(g, (a + ".experts_per_group").c_str(), static_cast<uint32_t>(spec.experts_per_group));
        gguf_set_val_f32(g, (a + ".expert_group_scale").c_str(), spec.expert_group_scale);
    }
    if (ergo) {
        gguf_set_val_u32(g, (a + ".leading_dense_block_count").c_str(), 1);
        gguf_set_val_u32(g, (a + ".expert_feed_forward_length").c_str(), static_cast<uint32_t>(spec.n_ff));
        gguf_set_val_u32(g, (a + ".expert_shared_feed_forward_length").c_str(), static_cast<uint32_t>(spec.n_ff));
        gguf_set_val_f32(g, (a + ".expert_weights_scale").c_str(), 2.0f);
        gguf_set_val_bool(g, (a + ".expert_weights_norm").c_str(), true);
        gguf_set_val_u32(g, (a + ".attention.sliding_window").c_str(), static_cast<uint32_t>(spec.n_swa));
        // the full-attention layers are the ones without RoPE (rope_pattern = the sliding-window pattern)
        gguf_set_arr_data(g, (a + ".attention.sliding_window_pattern").c_str(), GGUF_TYPE_UINT32,
                          spec.swa_pattern.data(), spec.swa_pattern.size());
    }
    if (llama4) {
        gguf_set_val_u32(g, (a + ".expert_feed_forward_length").c_str(), static_cast<uint32_t>(spec.n_ff));
        gguf_set_val_u32(g, (a + ".interleave_moe_layer_step").c_str(), 2);
        if (spec.llama4_sliding_window >= 0) {
            gguf_set_val_u32(g, (a + ".attention.sliding_window").c_str(),
                             static_cast<uint32_t>(spec.llama4_sliding_window));
        }
        if (!spec.rope_pattern.empty()) {
            gguf_set_arr_data(g, (a + ".attention.rope_pattern").c_str(), GGUF_TYPE_UINT32, spec.rope_pattern.data(),
                              spec.rope_pattern.size());
        }
    }
    if (zaya1) {
        gguf_set_val_u32(g, (a + ".ssm.conv_kernel").c_str(), ZAYA_CONV);
        gguf_set_val_u32(g, (a + ".router_hidden_size").c_str(), ZAYA_ROUTER);
        gguf_set_val_u32(g, (a + ".expert_feed_forward_length").c_str(), static_cast<uint32_t>(spec.n_ff));
    }
    if (cohere2) {
        gguf_set_val_u32(g, (a + ".attention.sliding_window").c_str(), static_cast<uint32_t>(spec.n_swa));
        if (!spec.swa_pattern.empty()) {
            gguf_set_arr_data(g, (a + ".attention.sliding_window_pattern").c_str(), GGUF_TYPE_UINT32,
                              spec.swa_pattern.data(), spec.swa_pattern.size());
        }
        gguf_set_val_f32(g, (a + ".attention.layer_norm_epsilon").c_str(), 1e-5f);
        gguf_set_val_f32(g, (a + ".logit_scale").c_str(), 1.0f);
    }
    if (domyn) {
        gguf_set_val_u32(g, (a + ".attention.sliding_window").c_str(), static_cast<uint32_t>(spec.n_swa));
        // the same list for both: the sliding-window layers are the ones with RoPE
        gguf_set_arr_data(g, (a + ".attention.sliding_window_pattern").c_str(), GGUF_TYPE_UINT32,
                          spec.swa_pattern.data(), spec.swa_pattern.size());
        gguf_set_arr_data(g, (a + ".attention.rope_pattern").c_str(), GGUF_TYPE_UINT32, spec.swa_pattern.data(),
                          spec.swa_pattern.size());
        gguf_set_val_u32(g, (a + ".attention.key_length_swa").c_str(), static_cast<uint32_t>(spec.head_dim_swa));
        gguf_set_val_u32(g, (a + ".attention.value_length_swa").c_str(), static_cast<uint32_t>(spec.head_dim_swa));
        gguf_set_val_u32(g, (a + ".rope.dimension_count_swa").c_str(),
                         static_cast<uint32_t>(spec.n_rot_swa >= 0 ? spec.n_rot_swa : spec.head_dim_swa));
    }
    if (gemma4) {
        gguf_set_val_u32(g, (a + ".attention.sliding_window").c_str(), static_cast<uint32_t>(spec.n_swa));
        gguf_set_arr_data(g, (a + ".attention.sliding_window_pattern").c_str(), GGUF_TYPE_UINT32,
                          spec.swa_pattern.data(), spec.swa_pattern.size());
        gguf_set_val_u32(g, (a + ".attention.shared_kv_layers").c_str(), static_cast<uint32_t>(spec.n_kv_shared));
        gguf_set_val_u32(g, (a + ".attention.key_length_swa").c_str(), static_cast<uint32_t>(spec.head_dim_swa));
        gguf_set_val_u32(g, (a + ".attention.value_length_swa").c_str(), static_cast<uint32_t>(spec.head_dim_swa));
        gguf_set_val_u32(g, (a + ".rope.dimension_count_swa").c_str(), static_cast<uint32_t>(spec.head_dim_swa));
        gguf_set_val_u32(g, (a + ".embedding_length_per_layer_input").c_str(), 0); // no per-layer embeddings
    }
    if (apertus) {
        // xIELU's parameters per layer, from the ranges the real checkpoints have
        const std::vector<float> alpha_n(n_layer_all, 0.8f), alpha_p(n_layer_all, 0.8f);
        const std::vector<float> beta(n_layer_all, 0.5f), eps(n_layer_all, -1e-6f);
        gguf_set_arr_data(g, "xielu.alpha_n", GGUF_TYPE_FLOAT32, alpha_n.data(), alpha_n.size());
        gguf_set_arr_data(g, "xielu.alpha_p", GGUF_TYPE_FLOAT32, alpha_p.data(), alpha_p.size());
        gguf_set_arr_data(g, "xielu.beta", GGUF_TYPE_FLOAT32, beta.data(), beta.size());
        gguf_set_arr_data(g, "xielu.eps", GGUF_TYPE_FLOAT32, eps.data(), eps.size());
        if (spec.n_vocab_out > 0) {
            gguf_set_val_u32(g, (a + ".vocab_size_out").c_str(), static_cast<uint32_t>(spec.n_vocab_out));
        }
    }
    if (spec.n_expert > 0) {
        gguf_set_val_u32(g, (a + ".expert_count").c_str(), static_cast<uint32_t>(spec.n_expert));
        gguf_set_val_u32(g, (a + ".expert_used_count").c_str(), static_cast<uint32_t>(spec.n_expert_used));
    }
    if (!spec.decision_type.empty()) {
        gguf_set_val_str(g, (a + ".decision.type").c_str(), spec.decision_type.c_str());
        // the template gets the raw values of the request; what is no text is written as JSON
        gguf_set_val_str(g, "tokenizer.chat_template.systemone",
                         !spec.systemone_template.empty()
                             ? spec.systemone_template.c_str()
                             : "Question: {{ instructions | tojson }}\nState: {{ state | tojson }}\n"
                               "Options: {{ options | tojson }}\nAnswer: ");
    }
    if (!spec.decision_labels.empty()) {
        std::vector<const char *> labels;
        for (const std::string &label : spec.decision_labels) {
            labels.push_back(label.c_str());
        }
        gguf_set_arr_str(g, (a + ".decision.labels").c_str(), labels.data(), labels.size());
    }
    if (!spec.causal) {
        gguf_set_val_bool(g, (a + ".attention.causal").c_str(), false);
    }
    if (spec.pooling_type >= 0) {
        gguf_set_val_u32(g, (a + ".pooling_type").c_str(), static_cast<uint32_t>(spec.pooling_type));
    }

    using kind = tiny_model_spec::tokenizer_kind;
    const bool unigram = spec.tokenizer == kind::UNIGRAM || spec.tokenizer == kind::UNIGRAM_BYTES;
    const bool rwkv = spec.tokenizer == kind::RWKV;
    // the two SentencePiece kinds and the Unigram one are scored pieces over U+2581
    const bool sentencepiece =
        spec.tokenizer == kind::SENTENCEPIECE || spec.tokenizer == kind::SENTENCEPIECE_BYTES || unigram;
    std::vector<std::string> tokens;
    std::vector<int32_t> token_types; // 1 normal, 2 unknown, 3 control (llama_token_type)
    std::vector<float> scores;
    std::vector<std::string> merges = {"Ġ Ġ"}; // never applies: two spaces are two tokens
    if (sentencepiece) {
        const std::string sp = "\xE2\x96\x81"; // U+2581, SentencePiece's space
        const auto piece = [&](const std::string &text, float score, int32_t type = 1) {
            tokens.push_back(text);
            scores.push_back(score);
            token_types.push_back(type);
        };
        if (unigram) {
            piece("<pad>", 0.0f, 3);
            piece("</s>", 0.0f, 3);
            piece("<unk>", 0.0f, 2);
        } else {
            piece("<unk>", 0.0f, 2);
            piece("<s>", 0.0f, 3);
            piece("</s>", 0.0f, 3);
        }
        piece(sp, -2.0f);
        for (char c = '!'; c <= '~'; ++c) {
            piece(std::string(1, c), -10.0f);
        }
        // a word is reached pair by pair, the longer piece always scoring higher
        for (const std::string word : {"hello", "world"}) {
            for (size_t n = 1; n <= word.size(); ++n) {
                piece(sp + word.substr(0, n), -1.0f + 0.1f * static_cast<float>(n));
            }
        }
        for (const std::string &extra : spec.extra_pieces) {
            piece(extra, -0.5f);
        }
        if (spec.tokenizer == kind::SENTENCEPIECE_BYTES || spec.tokenizer == kind::UNIGRAM_BYTES) {
            for (int byte = 0; byte < 256; ++byte) {
                char name[8];
                std::snprintf(name, sizeof(name), "<0x%02X>", byte);
                piece(name, 0.0f, 6); // LLAMA_TOKEN_TYPE_BYTE
            }
        }
    } else if (rwkv) {
        // one token per byte, written the way the RWKV vocabulary escapes them, then two words
        for (int byte = 0; byte < 256; ++byte) {
            char name[8];
            if (byte == '\\') {
                std::snprintf(name, sizeof(name), "\\\\");
            } else if (byte >= 0x20 && byte < 0x7F) {
                std::snprintf(name, sizeof(name), "%c", byte);
            } else {
                std::snprintf(name, sizeof(name), "\\x%02x", byte);
            }
            tokens.push_back(name);
        }
        tokens.push_back("hello");
        tokens.push_back(" world");
        token_types.assign(tokens.size(), 1);
    } else {
        tokens = byte_tokens();
        token_types.assign(tokens.size(), 1);
        if (spec.tokenizer == tiny_model_spec::tokenizer_kind::BPE_MERGES) {
            merges = {"h e", "l l", "he ll", "hell o", "Ġ w", "o r", "Ġw or", "l d", "Ġwor ld"};
            for (const char *merged : {"he", "ll", "hell", "hello", "Ġw", "or", "Ġwor", "ld", "Ġworld"}) {
                tokens.push_back(merged);
                token_types.push_back(1);
            }
        }
        for (const std::string &unmerged : spec.unmerged_tokens) {
            tokens.push_back(unmerged);
            token_types.push_back(1);
        }
        for (const std::string &merge : spec.extra_merges) {
            const size_t space = merge.find(' ');
            const std::string merged = merge.substr(0, space) + merge.substr(space + 1);
            merges.push_back(merge);
            if (std::find(tokens.begin(), tokens.end(), merged) == tokens.end()) {
                tokens.push_back(merged);
                token_types.push_back(1);
            }
        }
    }
    tokens.insert(tokens.end(), spec.special.begin(), spec.special.end());
    const int n_vocab = static_cast<int>(tokens.size());
    if (!spec.mask_token.empty()) {
        const auto mask = std::find(tokens.begin(), tokens.end(), spec.mask_token);
        if (mask != tokens.end()) {
            gguf_set_val_u32(g, "tokenizer.ggml.mask_token_id", static_cast<uint32_t>(mask - tokens.begin()));
        }
    }
    if (!spec.decision_state_end.empty()) {
        const auto end = std::find(tokens.begin(), tokens.end(), spec.decision_state_end);
        if (end != tokens.end()) {
            gguf_set_val_u32(g, (spec.arch + ".decision.state_end_token_id").c_str(),
                             static_cast<uint32_t>(end - tokens.begin()));
        }
    }
    token_types.resize(n_vocab, 3);
    if (spec.eos_is_control && !sentencepiece) {
        token_types[spec.eos] = 3;
    }
    scores.resize(sentencepiece ? n_vocab : 0, 0.0f);
    std::vector<const char *> token_ptrs;
    for (const std::string &t : tokens) {
        token_ptrs.push_back(t.c_str());
    }
    std::vector<const char *> merge_ptrs;
    for (const std::string &m : merges) {
        merge_ptrs.push_back(m.c_str());
    }
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", token_ptrs.data(), token_ptrs.size());
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types.data(), token_types.size());
    if (unigram) {
        gguf_set_val_str(g, "tokenizer.ggml.model", "t5");
        gguf_set_arr_data(g, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
        // what the converter writes for a SentencePiece model with add_dummy_prefix, as T5's has;
        // llama.cpp's own default for this tokenizer is no space in front of the text
        gguf_set_val_bool(g, "tokenizer.ggml.add_space_prefix", true);
        gguf_set_val_u32(g, "tokenizer.ggml.padding_token_id", 0);
        gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", 1);
        gguf_set_val_u32(g, "tokenizer.ggml.unknown_token_id", 2);
    } else if (sentencepiece) {
        gguf_set_val_str(g, "tokenizer.ggml.model", "llama");
        if (!spec.metaspace_prepend_scheme.empty()) {
            gguf_set_val_str(g, "tokenizer.ggml.metaspace.prepend_scheme", spec.metaspace_prepend_scheme.c_str());
        }
        gguf_set_arr_data(g, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
        gguf_set_val_u32(g, "tokenizer.ggml.unknown_token_id", 0);
        gguf_set_val_u32(g, "tokenizer.ggml.bos_token_id", 1);
        gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", 2);
    } else if (rwkv) {
        gguf_set_val_str(g, "tokenizer.ggml.model", "rwkv");
        gguf_set_val_u32(g, "tokenizer.ggml.bos_token_id", '<');
        gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", spec.eos);
    } else {
        gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
        gguf_set_val_str(g, "tokenizer.ggml.pre", spec.pre_tokenizer.c_str());
        if (!spec.metaspace_prepend_scheme.empty()) {
            gguf_set_val_str(g, "tokenizer.ggml.metaspace.prepend_scheme", spec.metaspace_prepend_scheme.c_str());
        }
        gguf_set_arr_str(g, "tokenizer.ggml.merges", merge_ptrs.data(), merge_ptrs.size());
        gguf_set_val_u32(g, "tokenizer.ggml.bos_token_id", '<');
        gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", spec.eos);
    }
    if (spec.fim) {
        gguf_set_val_u32(g, "tokenizer.ggml.fim_pre_token_id", 1);
        gguf_set_val_u32(g, "tokenizer.ggml.fim_suf_token_id", 2);
        gguf_set_val_u32(g, "tokenizer.ggml.fim_mid_token_id", 3);
        if (spec.fim_repo) {
            gguf_set_val_u32(g, "tokenizer.ggml.fim_rep_token_id", 4);
            gguf_set_val_u32(g, "tokenizer.ggml.fim_sep_token_id", 5);
        }
    }

    // the tensors are written from one context: 64 MB holds every small model, and a wide one gets twice its
    // matrices besides -- per layer and MTP block five n_embd^2 of attention (a doubled query for qwen3next and
    // qwen35) and three n_embd x n_ff of feed-forward per expert, and an MTP block's 2 n_embd x n_embd projection
    const size_t n_embd = static_cast<size_t>(spec.n_embd);
    const size_t wide_weights =
        sizeof(float) * (static_cast<size_t>(spec.n_layer + spec.n_layer_nextn) *
                             (5 * n_embd * n_embd + 3 * n_embd * spec.n_ff * std::max(1, spec.n_expert)) +
                         static_cast<size_t>(spec.n_layer_nextn) * 2 * n_embd * n_embd);
    ggml_init_params ip = {2 * wide_weights + (64u << 20), nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    // a weight matrix with the scale llama.cpp's generic loader reads next to it (see weight_scale)
    const auto matrix = [&](gguf_context *to, const std::string &name, std::initializer_list<int64_t> ne) {
        ggml_tensor *t = add_random_tensor(to, ctx, rng, name, ne, 0.1f);
        if (spec.weight_scale == 0.0f) {
            return t;
        }
        const bool per_expert = name.find("_exps.") != std::string::npos;
        if (spec.weight_scale_folded) {
            auto *data = static_cast<float *>(t->data);
            for (int64_t i = 0; i < ggml_nelements(t); ++i) {
                data[i] *= spec.weight_scale;
            }
            return t;
        }
        ggml_tensor *s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, per_expert ? spec.n_expert : 1);
        for (int64_t i = 0; i < ggml_nelements(s); ++i) {
            static_cast<float *>(s->data)[i] = spec.weight_scale;
        }
        ggml_set_name(s, (name.substr(0, name.size() - std::string("weight").size()) + "scale").c_str());
        gguf_add_tensor(to, s);
        return t;
    };
    // a tensor of fixed values, which draws nothing
    const auto fixed = [&](gguf_context *to, const std::string &name, std::initializer_list<int64_t> ne,
                           const std::vector<float> &values) {
        const std::vector<int64_t> d(ne);
        ggml_tensor *t = ggml_new_tensor(ctx, GGML_TYPE_F32, static_cast<int>(d.size()), d.data());
        GGML_ASSERT(static_cast<int64_t>(values.size()) == ggml_nelements(t));
        std::copy(values.begin(), values.end(), static_cast<float *>(t->data));
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(to, t);
        return t;
    };
    // nemochonk: how much of each stream a sublayer reads, how much of its output each stream takes, and how each
    // stream keeps itself (a diagonal retention, as the converter writes it: a random mix would erase the streams)
    const std::vector<float> nc_read = {0.5f, 0.3f, 0.2f}, nc_write = {1.0f, 0.8f, 0.6f};
    const std::vector<float> nc_mix = {0.9f, 0.0f, 0.0f, 0.0f, 0.8f, 0.0f, 0.0f, 0.0f, 0.7f};
    ggml_tensor *token_embd = add_random_tensor(g, ctx, rng, "token_embd.weight", {spec.n_embd, n_vocab}, 0.1f);
    if (!(nemochonk && spec.mtp_only)) { // an MTP sidecar has no output norm of the trunk
        add_random_tensor(g, ctx, rng, "output_norm.weight", {spec.n_embd}, 1.0f);
    }
    if (rwkv7 || rwkv6) {
        // LayerNorms with a bias: before the first layer (the token embedding's) and before the output
        add_random_tensor(g, ctx, rng, "output_norm.bias", {spec.n_embd}, 0.1f);
        add_random_tensor(g, ctx, rng, "token_embd_norm.weight", {spec.n_embd}, 1.0f);
        add_random_tensor(g, ctx, rng, "token_embd_norm.bias", {spec.n_embd}, 0.1f);
    }
    // cohere2 and gemma4 have no output layer of their own: the token embedding is the output
    const int n_output_rows = apertus && spec.n_vocab_out > 0 ? spec.n_vocab_out
                              : !spec.draft_vocab.empty()     ? static_cast<int>(spec.draft_vocab.size())
                                                              : n_vocab;
    ggml_tensor *output = cohere2 || gemma4
                              ? token_embd
                              : add_random_tensor(g, ctx, rng, "output.weight", {spec.n_embd, n_output_rows}, 0.1f);
    if (gemma4) {
        // the frequency factors of the full-attention layers' RoPE, one tensor for all: plain RoPE, or the
        // pairs past rope_freqs_rotated left unrotated
        ggml_tensor *freqs = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, spec.head_dim / 2);
        for (int64_t i = 0; i < ggml_nelements(freqs); ++i) {
            const bool rotated = spec.rope_freqs_rotated < 0 || i < spec.rope_freqs_rotated;
            static_cast<float *>(freqs->data)[i] = rotated ? 1.0f : 1e30f;
        }
        ggml_set_name(freqs, "rope_freqs.weight");
        gguf_add_tensor(g, freqs);
    }
    if (!sentencepiece && spec.draft_vocab.empty()) {
        confine_output_to_ascii(output); // token ids are bytes there; every SentencePiece piece is printable
    }
    if (!spec.draft_vocab.empty()) {
        ggml_tensor *d2t = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, static_cast<int64_t>(spec.draft_vocab.size()));
        std::copy(spec.draft_vocab.begin(), spec.draft_vocab.end(), static_cast<int64_t *>(d2t->data));
        ggml_set_name(d2t, "d2t");
        gguf_add_tensor(g, d2t);
    }
    // llama.cpp refuses an output scale on a tied output ("output scales require a separate output weight")
    if (!cohere2 && !gemma4 && spec.weight_scale != 0.0f) {
        if (spec.weight_scale_folded) {
            for (int64_t i = 0; i < ggml_nelements(output); ++i) {
                static_cast<float *>(output->data)[i] *= spec.weight_scale;
            }
        } else {
            ggml_tensor *s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
            *static_cast<float *>(s->data) = spec.weight_scale;
            ggml_set_name(s, "output.scale");
            gguf_add_tensor(g, s);
        }
    }
    if (nemochonk && !spec.mtp_only) {
        fixed(g, "hc_head_read.weight", {NC_STREAMS}, nc_read); // the streams the output norm reads
    }
    if (gptneox) {
        add_random_tensor(g, ctx, rng, "output_norm.bias", {spec.n_embd}, 0.1f);
    }
    if (zaya1) {
        // the token embedding is shifted and scaled before the first layer
        add_random_tensor(g, ctx, rng, "res_scale_in.weight", {spec.n_embd}, 1.0f);
        add_random_tensor(g, ctx, rng, "res_scale_in.bias", {spec.n_embd}, 0.1f);
    }
    const bool split = !spec.split_dir.empty();
    gguf_context *shard = shard_path != nullptr || split ? gguf_init_empty() : nullptr;
    for (int il = 0; il < n_layer_all; ++il) {
        if (spec.mtp_only && il < spec.n_layer) {
            continue;
        }
        const std::string p = "blk." + std::to_string(il) + ".";
        gguf_context *to = shard != nullptr && il == spec.n_layer - 1 ? shard : g;
        if (rwkv7) {
            const int n = spec.n_embd;
            for (const char *norm : {"attn_norm", "attn_norm_2", "time_mix_ln"}) {
                add_random_tensor(to, ctx, rng, p + norm + ".weight", {n}, 1.0f);
                add_random_tensor(to, ctx, rng, p + norm + ".bias", {n}, 0.1f);
            }
            for (const char *lora : {"w", "a", "v", "g"}) {
                const std::string l = p + "time_mix_" + lora;
                if (std::string(lora) != "g") {
                    add_random_tensor(to, ctx, rng, l + "0.weight", {n}, 1.0f);
                }
                matrix(to, l + "1.weight", {n, RWKV_LORA});
                matrix(to, l + "2.weight", {RWKV_LORA, n});
            }
            // the six token-shift mixes of the time mix (r, w, k, v, a, g), the one of the channel mix
            add_random_tensor(to, ctx, rng, p + "time_mix_lerp_fused.weight", {n, 1, 1, 6}, 0.1f);
            add_random_tensor(to, ctx, rng, p + "channel_mix_lerp_k.weight", {n, 1, 1}, 0.1f);
            for (const char *vec : {"time_mix_k_k", "time_mix_k_a", "time_mix_r_k"}) {
                add_random_tensor(to, ctx, rng, p + vec + ".weight", {n}, 1.0f);
            }
            for (const char *proj : {"time_mix_key", "time_mix_value", "time_mix_receptance", "time_mix_output"}) {
                matrix(to, p + proj + ".weight", {n, n});
            }
            matrix(to, p + "channel_mix_key.weight", {n, spec.n_ff});
            matrix(to, p + "channel_mix_value.weight", {spec.n_ff, n});
            continue;
        }
        if (rwkv6) {
            const int n = spec.n_embd;
            for (const char *norm : {"attn_norm", "attn_norm_2", "time_mix_ln"}) {
                add_random_tensor(to, ctx, rng, p + norm + ".weight", {n}, 1.0f);
                add_random_tensor(to, ctx, rng, p + norm + ".bias", {n}, 0.1f);
            }
            // the data-dependent token shift: one mix for x, five more (w, k, v, r, g) through a rank-4 projection
            matrix(to, p + "time_mix_w1.weight", {n, RWKV_LORA * 5});
            add_random_tensor(to, ctx, rng, p + "time_mix_w2.weight", {RWKV_LORA, n, 5}, 0.1f);
            add_random_tensor(to, ctx, rng, p + "time_mix_lerp_x.weight", {n, 1, 1}, 0.1f);
            add_random_tensor(to, ctx, rng, p + "time_mix_lerp_fused.weight", {n, 1, 1, 5}, 0.1f);
            // the bonus of the current token per head, and the decay: exp(-exp(decay + its rank-4 projection))
            add_random_tensor(to, ctx, rng, p + "time_mix_first.weight", {spec.head_dim, n / spec.head_dim}, 0.1f);
            add_random_tensor(to, ctx, rng, p + "time_mix_decay.weight", {n}, 1.0f);
            matrix(to, p + "time_mix_decay_w1.weight", {n, RWKV_LORA});
            matrix(to, p + "time_mix_decay_w2.weight", {RWKV_LORA, n});
            for (const char *proj :
                 {"time_mix_key", "time_mix_value", "time_mix_receptance", "time_mix_gate", "time_mix_output"}) {
                matrix(to, p + proj + ".weight", {n, n});
            }
            add_random_tensor(to, ctx, rng, p + "channel_mix_lerp_k.weight", {n, 1, 1}, 0.1f);
            add_random_tensor(to, ctx, rng, p + "channel_mix_lerp_r.weight", {n, 1, 1}, 0.1f);
            matrix(to, p + "channel_mix_key.weight", {n, spec.n_ff});
            matrix(to, p + "channel_mix_value.weight", {spec.n_ff, n});
            matrix(to, p + "channel_mix_receptance.weight", {n, n});
            continue;
        }
        if (mamba) {
            add_random_tensor(to, ctx, rng, p + "attn_norm.weight", {spec.n_embd}, 1.0f);
            matrix(to, p + "ssm_in.weight", {spec.n_embd, 2 * ssm_inner});
            add_random_tensor(to, ctx, rng, p + "ssm_conv1d.weight", {SSM_CONV, ssm_inner}, 0.1f);
            add_random_tensor(to, ctx, rng, p + "ssm_conv1d.bias", {ssm_inner}, 1.0f);
            add_random_tensor(to, ctx, rng, p + "ssm_x.weight", {ssm_inner, SSM_DT_RANK + 2 * SSM_STATE}, 0.1f);
            add_random_tensor(to, ctx, rng, p + "ssm_dt.weight", {SSM_DT_RANK, ssm_inner}, 0.1f);
            add_random_tensor(to, ctx, rng, p + "ssm_dt.bias", {ssm_inner}, 1.0f);
            // the state decays with exp(dt * A): a positive entry would let it grow with every token
            ggml_tensor *ssm_a = add_random_tensor(to, ctx, rng, p + "ssm_a", {SSM_STATE, ssm_inner}, 0.1f);
            auto *decay = (float *)ssm_a->data;
            for (int64_t i = 0; i < ggml_nelements(ssm_a); ++i) {
                decay[i] = spec.ssm_a_growth > 0.0f ? spec.ssm_a_growth : -std::fabs(decay[i]) - 0.1f;
            }
            add_random_tensor(to, ctx, rng, p + "ssm_d", {ssm_inner}, 1.0f);
            matrix(to, p + "ssm_out.weight", {ssm_inner, spec.n_embd});
            continue;
        }
        if (gptneox) {
            const int n = spec.n_embd;
            for (const char *norm : {"attn_norm", "ffn_norm"}) {
                add_random_tensor(to, ctx, rng, p + norm + ".weight", {n}, 1.0f);
                add_random_tensor(to, ctx, rng, p + norm + ".bias", {n}, 0.1f);
            }
            matrix(to, p + "attn_qkv.weight", {n, 3 * n});
            add_random_tensor(to, ctx, rng, p + "attn_qkv.bias", {3 * n}, 0.1f);
            matrix(to, p + "attn_output.weight", {n, n});
            add_random_tensor(to, ctx, rng, p + "attn_output.bias", {n}, 0.1f);
            // drawn larger than the other matrices, so that the activation decides something
            add_random_tensor(to, ctx, rng, p + "ffn_up.weight", {n, spec.n_ff}, 1.0f);
            add_random_tensor(to, ctx, rng, p + "ffn_up.bias", {spec.n_ff}, 0.1f);
            add_random_tensor(to, ctx, rng, p + "ffn_down.weight", {spec.n_ff, n}, 1.0f);
            add_random_tensor(to, ctx, rng, p + "ffn_down.bias", {n}, 0.1f);
            continue;
        }
        if (nemochonk) {
            const int n = spec.n_embd;
            const bool trunk = il < spec.n_layer;
            add_random_tensor(to, ctx, rng, p + "attn_norm.weight", {n}, 1.0f);
            if (trunk) {
                fixed(to, p + "hc_attn_read.weight", {NC_STREAMS}, nc_read);
                fixed(to, p + "hc_attn_write.weight", {NC_STREAMS}, nc_write);
                fixed(to, p + "hc_attn_mix.weight", {NC_STREAMS, NC_STREAMS}, nc_mix);
            } else {
                matrix(to, p + "nextn.eh_proj.weight", {2 * n, n});
                add_random_tensor(to, ctx, rng, p + "nextn.enorm.weight", {n}, 1.0f);
                add_random_tensor(to, ctx, rng, p + "nextn.hnorm.weight", {n}, 1.0f);
                add_random_tensor(to, ctx, rng, p + "nextn.shared_head_norm.weight", {n}, 1.0f);
            }
            if (nc_recurrent(il)) {
                const int d = NC_STATE * NC_GROUPS, v = NC_VHEAD * NC_GROUPS;
                matrix(to, p + "attn_q.weight", {n, d});
                matrix(to, p + "attn_k.weight", {n, d * NC_UPDATES});
                matrix(to, p + "attn_v.weight", {n, v * NC_UPDATES});
                matrix(to, p + "attn_output.weight", {v, n});
                matrix(to, p + "attn_gate.weight", {n, v});
                add_random_tensor(to, ctx, rng, p + "ssm_conv1d.weight", {NC_CONV, d + NC_UPDATES * (d + v)}, 0.1f);
                add_random_tensor(to, ctx, rng, p + "ssm_alpha.weight", {n, NC_GROUPS}, 0.1f);
                add_random_tensor(to, ctx, rng, p + "ssm_beta.weight", {n, NC_GROUPS * NC_UPDATES}, 0.1f);
                // -A_log.exp(), a decay per group (a positive one would let the state grow), and a time-step bias
                fixed(to, p + "ssm_a.weight", {NC_GROUPS}, {-0.3f, -0.5f});
                fixed(to, p + "ssm_dt.bias", {NC_GROUPS}, {0.5f, 1.0f});
                add_random_tensor(to, ctx, rng, p + "ssm_norm.weight", {v}, 1.0f);
            } else {
                // drawn larger than the other matrices, as for ZAYA1: attention without positions over random
                // weights at 0.1 hardly depends on which keys it sees, and the indexer's choice would not show
                add_random_tensor(to, ctx, rng, p + "attn_q.weight", {n, spec.n_head * spec.head_dim}, 0.5f);
                add_random_tensor(to, ctx, rng, p + "attn_k.weight", {n, spec.head_dim}, 0.5f);
                add_random_tensor(to, ctx, rng, p + "attn_v.weight", {n, spec.head_dim}, 1.0f);
                add_random_tensor(to, ctx, rng, p + "attn_output.weight", {spec.n_head * spec.head_dim, n}, 1.0f);
                add_random_tensor(to, ctx, rng, p + "indexer.q_norm.weight", {n}, 1.0f);
                add_random_tensor(to, ctx, rng, p + "indexer.q_norm.bias", {n}, 1.0f);
                add_random_tensor(to, ctx, rng, p + "indexer.k_norm.weight", {NC_IDX_DIM}, 1.0f);
                add_random_tensor(to, ctx, rng, p + "indexer.k_norm.bias", {NC_IDX_DIM}, 1.0f);
                add_random_tensor(to, ctx, rng, p + "indexer.attn_q_b.weight", {n, NC_IDX_DIM * NC_IDX_HEADS}, 0.5f);
                add_random_tensor(to, ctx, rng, p + "indexer.attn_k.weight", {n, NC_IDX_DIM}, 0.5f);
                add_random_tensor(to, ctx, rng, p + "indexer.proj.weight", {n, NC_IDX_HEADS}, 0.5f);
            }
            if (!nc_dense(il) && !nc_experts(il)) {
                continue;
            }
            add_random_tensor(to, ctx, rng, p + "ffn_norm.weight", {n}, 1.0f);
            if (trunk) {
                fixed(to, p + "hc_ffn_read.weight", {NC_STREAMS}, nc_read);
                fixed(to, p + "hc_ffn_write.weight", {NC_STREAMS}, nc_write);
                fixed(to, p + "hc_ffn_mix.weight", {NC_STREAMS, NC_STREAMS}, nc_mix);
            }
            if (nc_dense(il)) {
                matrix(to, p + "ffn_up.weight", {n, spec.n_ff});
                matrix(to, p + "ffn_down.weight", {spec.n_ff, n});
                continue;
            }
            if (trunk) {
                fixed(to, p + "hc_moe_read.weight", {NC_STREAMS}, nc_read);
            }
            add_random_tensor(to, ctx, rng, p + "ffn_pre_exp_norm.weight", {n}, 1.0f);
            add_random_tensor(to, ctx, rng, p + "ffn_gate_inp.weight", {n, spec.n_expert}, 1.0f);
            set_expert_selection_bias(add_random_tensor(to, ctx, rng, p + "exp_probs_b.bias", {spec.n_expert}, 0.1f),
                                      spec);
            matrix(to, p + "ffn_latent_down.weight", {n, NC_LATENT});
            matrix(to, p + "ffn_latent_up.weight", {NC_LATENT, n});
            add_random_tensor(to, ctx, rng, p + "ffn_routed_norm.weight", {NC_LATENT}, 1.0f);
            matrix(to, p + "ffn_up_exps.weight", {NC_LATENT, NC_FF_EXP, spec.n_expert});
            matrix(to, p + "ffn_down_exps.weight", {NC_FF_EXP, NC_LATENT, spec.n_expert});
            matrix(to, p + "ffn_up_shexp.weight", {n, NC_FF_EXP});
            matrix(to, p + "ffn_down_shexp.weight", {NC_FF_EXP, n});
            continue;
        }
        if (zaya1) {
            const int n_group = spec.n_head + spec.n_head_kv;
            const int n_qk = n_group * spec.head_dim;
            // the attention and its value heads drawn larger than the other matrices: at 0.1 the
            // earlier tokens moved the logits by 1e-4, and a test of the state saw only the last token
            add_random_tensor(to, ctx, rng, p + "attn_norm.weight", {spec.n_embd}, 1.0f);
            add_random_tensor(to, ctx, rng, p + "attn_q.weight", {spec.n_embd, spec.n_head * spec.head_dim}, 0.5f);
            add_random_tensor(to, ctx, rng, p + "attn_k.weight", {spec.n_embd, spec.n_head_kv * spec.head_dim}, 0.5f);
            add_random_tensor(to, ctx, rng, p + "attn_v.weight", {spec.n_embd, spec.n_head_kv * spec.head_dim}, 1.0f);
            add_random_tensor(to, ctx, rng, p + "ssm_conv1d.weight", {ZAYA_CONV, n_qk}, 0.5f);
            add_random_tensor(to, ctx, rng, p + "ssm_conv1d.bias", {n_qk}, 0.1f);
            add_random_tensor(to, ctx, rng, p + "cca_conv_grp.weight",
                              {spec.head_dim, spec.head_dim, n_group, ZAYA_CONV}, 0.3f);
            add_random_tensor(to, ctx, rng, p + "cca_conv_grp.bias", {n_qk}, 0.1f);
            add_random_tensor(to, ctx, rng, p + "cca_temp.weight", {spec.n_head_kv}, 1.0f);
            add_random_tensor(to, ctx, rng, p + "attn_output.weight", {spec.n_head * spec.head_dim, spec.n_embd}, 1.0f);
            add_random_tensor(to, ctx, rng, p + "attn_res_scale_hs.weight", {spec.n_embd}, 1.0f);
            add_random_tensor(to, ctx, rng, p + "attn_resid_scale.weight", {spec.n_embd}, 1.0f);
            add_random_tensor(to, ctx, rng, p + "attn_resid_scale.bias", {spec.n_embd}, 0.1f);
            add_random_tensor(to, ctx, rng, p + "ffn_norm.weight", {spec.n_embd}, 1.0f);
            // the router: a projection, the previous layer's state mixed in, an MLP, one class more
            add_random_tensor(to, ctx, rng, p + "ffn_gate_inp.weight", {spec.n_embd, ZAYA_ROUTER}, 1.0f);
            add_random_tensor(to, ctx, rng, p + "ffn_gate_inp.bias", {ZAYA_ROUTER}, 0.1f);
            if (il > 0) {
                add_random_tensor(to, ctx, rng, p + "ffn_router_eda.weight", {ZAYA_ROUTER}, 1.0f);
            }
            add_random_tensor(to, ctx, rng, p + "ffn_router_norm.weight", {ZAYA_ROUTER}, 1.0f);
            add_random_tensor(to, ctx, rng, p + "ffn_router_fc1.weight", {ZAYA_ROUTER, ZAYA_ROUTER}, 0.5f);
            add_random_tensor(to, ctx, rng, p + "ffn_router_fc1.bias", {ZAYA_ROUTER}, 0.1f);
            add_random_tensor(to, ctx, rng, p + "ffn_router_fc2.weight", {ZAYA_ROUTER, ZAYA_ROUTER}, 0.5f);
            add_random_tensor(to, ctx, rng, p + "ffn_router_fc2.bias", {ZAYA_ROUTER}, 0.1f);
            add_random_tensor(to, ctx, rng, p + "ffn_router_out.weight", {ZAYA_ROUTER, spec.n_expert + 1}, 1.0f);
            set_expert_selection_bias(
                add_random_tensor(to, ctx, rng, p + "exp_probs_b.bias", {spec.n_expert + 1}, 0.1f), spec);
            matrix(to, p + "ffn_gate_up_exps.weight", {spec.n_embd, 2 * spec.n_ff, spec.n_expert});
            matrix(to, p + "ffn_down_exps.weight", {spec.n_ff, spec.n_embd, spec.n_expert});
            add_random_tensor(to, ctx, rng, p + "ffn_res_scale_hs.weight", {spec.n_embd}, 1.0f);
            add_random_tensor(to, ctx, rng, p + "ffn_resid_scale.weight", {spec.n_embd}, 1.0f);
            add_random_tensor(to, ctx, rng, p + "ffn_resid_scale.bias", {spec.n_embd}, 0.1f);
            continue;
        }
        if (gemma4) {
            const int hd = spec.swa_pattern.at(il) != 0 ? spec.head_dim_swa : spec.head_dim;
            const bool has_kv = il < spec.n_layer - spec.n_kv_shared;
            add_random_tensor(to, ctx, rng, p + "attn_norm.weight", {spec.n_embd}, 1.0f);
            matrix(to, p + "attn_q.weight", {spec.n_embd, spec.n_head * hd});
            if (has_kv) {
                matrix(to, p + "attn_k.weight", {spec.n_embd, spec.n_head_kv * hd});
                matrix(to, p + "attn_v.weight", {spec.n_embd, spec.n_head_kv * hd});
                add_random_tensor(to, ctx, rng, p + "attn_k_norm.weight", {hd}, 1.0f);
            }
            matrix(to, p + "attn_output.weight", {spec.n_head * hd, spec.n_embd});
            add_random_tensor(to, ctx, rng, p + "attn_q_norm.weight", {hd}, 1.0f);
            add_random_tensor(to, ctx, rng, p + "post_attention_norm.weight", {spec.n_embd}, 1.0f);
            add_random_tensor(to, ctx, rng, p + "ffn_norm.weight", {spec.n_embd}, 1.0f);
            matrix(to, p + "ffn_gate.weight", {spec.n_embd, spec.n_ff});
            matrix(to, p + "ffn_up.weight", {spec.n_embd, spec.n_ff});
            matrix(to, p + "ffn_down.weight", {spec.n_ff, spec.n_embd});
            add_random_tensor(to, ctx, rng, p + "post_ffw_norm.weight", {spec.n_embd}, 1.0f);
            continue;
        }
        if (qwen1) { // Qwen (v1): one QKV matrix with a bias, a feed-forward of n_ff / 2 (the loader's halves)
            add_random_tensor(to, ctx, rng, p + "attn_norm.weight", {spec.n_embd}, 1.0f);
            matrix(to, p + "attn_qkv.weight", {spec.n_embd, 3 * spec.n_embd});
            add_random_tensor(to, ctx, rng, p + "attn_qkv.bias", {3 * spec.n_embd}, 0.1f);
            matrix(to, p + "attn_output.weight", {spec.n_embd, spec.n_embd});
            add_random_tensor(to, ctx, rng, p + "ffn_norm.weight", {spec.n_embd}, 1.0f);
            matrix(to, p + "ffn_gate.weight", {spec.n_embd, spec.n_ff / 2});
            matrix(to, p + "ffn_up.weight", {spec.n_embd, spec.n_ff / 2});
            matrix(to, p + "ffn_down.weight", {spec.n_ff / 2, spec.n_embd});
            continue;
        }
        if (olmo2) {
            matrix(to, p + "attn_q.weight", {spec.n_embd, spec.n_head * spec.head_dim});
            matrix(to, p + "attn_k.weight", {spec.n_embd, spec.n_head_kv * spec.head_dim});
            matrix(to, p + "attn_v.weight", {spec.n_embd, spec.n_head_kv * spec.head_dim});
            matrix(to, p + "attn_output.weight", {spec.n_head * spec.head_dim, spec.n_embd});
            add_random_tensor(to, ctx, rng, p + "attn_q_norm.weight", {spec.n_head * spec.head_dim}, 1.0f);
            add_random_tensor(to, ctx, rng, p + "attn_k_norm.weight", {spec.n_head_kv * spec.head_dim}, 1.0f);
            add_random_tensor(to, ctx, rng, p + "post_attention_norm.weight", {spec.n_embd}, 1.0f);
            matrix(to, p + "ffn_gate.weight", {spec.n_embd, spec.n_ff});
            matrix(to, p + "ffn_up.weight", {spec.n_embd, spec.n_ff});
            matrix(to, p + "ffn_down.weight", {spec.n_ff, spec.n_embd});
            add_random_tensor(to, ctx, rng, p + "post_ffw_norm.weight", {spec.n_embd}, 1.0f);
            continue;
        }
        if (domyn) {
            const int hd = spec.swa_pattern.at(il) != 0 ? spec.head_dim_swa : spec.head_dim;
            add_random_tensor(to, ctx, rng, p + "attn_norm.weight", {spec.n_embd}, 1.0f);
            matrix(to, p + "attn_q.weight", {spec.n_embd, spec.n_head * hd});
            matrix(to, p + "attn_k.weight", {spec.n_embd, spec.n_head_kv * hd});
            matrix(to, p + "attn_v.weight", {spec.n_embd, spec.n_head_kv * hd});
            matrix(to, p + "attn_output.weight", {spec.n_head * hd, spec.n_embd});
            add_random_tensor(to, ctx, rng, p + "attn_k_norm.weight", {hd}, 1.0f); // the query's has no weight
            add_random_tensor(to, ctx, rng, p + "post_attention_norm.weight", {spec.n_embd}, 1.0f);
            add_random_tensor(to, ctx, rng, p + "ffn_norm.weight", {spec.n_embd}, 1.0f);
            matrix(to, p + "ffn_gate.weight", {spec.n_embd, spec.n_ff});
            matrix(to, p + "ffn_up.weight", {spec.n_embd, spec.n_ff});
            matrix(to, p + "ffn_down.weight", {spec.n_ff, spec.n_embd});
            add_random_tensor(to, ctx, rng, p + "post_ffw_norm.weight", {spec.n_embd}, 1.0f);
            continue;
        }
        if (ergo) {
            add_random_tensor(to, ctx, rng, p + "attn_norm.weight", {spec.n_embd}, 1.0f);
            add_random_tensor(to, ctx, rng, p + "post_attention_norm.weight", {spec.n_embd}, 1.0f);
            add_random_tensor(to, ctx, rng, p + "attn_resid_scale.weight", {spec.n_embd}, 1.0f);
            matrix(to, p + "attn_q.weight", {spec.n_embd, spec.n_head * spec.head_dim});
            matrix(to, p + "attn_k.weight", {spec.n_embd, spec.n_head_kv * spec.head_dim});
            matrix(to, p + "attn_v.weight", {spec.n_embd, spec.n_head_kv * spec.head_dim});
            matrix(to, p + "attn_output.weight", {spec.n_head * spec.head_dim, spec.n_embd});
            add_random_tensor(to, ctx, rng, p + "attn_q_norm.weight", {spec.head_dim}, 1.0f);
            add_random_tensor(to, ctx, rng, p + "attn_k_norm.weight", {spec.head_dim}, 1.0f);
            add_random_tensor(to, ctx, rng, p + "ffn_norm.weight", {spec.n_embd}, 1.0f);
            add_random_tensor(to, ctx, rng, p + "post_ffw_norm.weight", {spec.n_embd}, 1.0f);
            add_random_tensor(to, ctx, rng, p + "ffn_resid_scale.weight", {spec.n_embd}, 1.0f);
            if (il == 0) { // the leading dense block
                matrix(to, p + "ffn_up.weight", {spec.n_embd, spec.n_ff});
                matrix(to, p + "ffn_down.weight", {spec.n_ff, spec.n_embd});
                continue;
            }
            add_random_tensor(to, ctx, rng, p + "ffn_gate_inp.weight", {spec.n_embd, spec.n_expert}, 1.0f);
            set_expert_selection_bias(add_random_tensor(to, ctx, rng, p + "exp_probs_b.bias", {spec.n_expert}, 0.1f),
                                      spec);
            matrix(to, p + "ffn_up_exps.weight", {spec.n_embd, spec.n_ff, spec.n_expert});
            matrix(to, p + "ffn_down_exps.weight", {spec.n_ff, spec.n_embd, spec.n_expert});
            // one norm weight per expert, ones like every other norm
            ggml_tensor *post_exp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, spec.n_embd, spec.n_expert);
            for (int64_t i = 0; i < ggml_nelements(post_exp); ++i) {
                static_cast<float *>(post_exp->data)[i] = 1.0f;
            }
            ggml_set_name(post_exp, (p + "ffn_post_exp_norm.weight").c_str());
            gguf_add_tensor(to, post_exp);
            matrix(to, p + "ffn_up_shexp.weight", {spec.n_embd, spec.n_ff});
            matrix(to, p + "ffn_down_shexp.weight", {spec.n_ff, spec.n_embd});
            add_random_tensor(to, ctx, rng, p + "ffn_post_shexp_norm.weight", {spec.n_embd}, 1.0f);
            continue;
        }
        if (grovemoe) {
            add_random_tensor(to, ctx, rng, p + "attn_norm.weight", {spec.n_embd}, 1.0f);
            matrix(to, p + "attn_q.weight", {spec.n_embd, spec.n_head * spec.head_dim});
            matrix(to, p + "attn_k.weight", {spec.n_embd, spec.n_head_kv * spec.head_dim});
            matrix(to, p + "attn_v.weight", {spec.n_embd, spec.n_head_kv * spec.head_dim});
            matrix(to, p + "attn_output.weight", {spec.n_head * spec.head_dim, spec.n_embd});
            add_random_tensor(to, ctx, rng, p + "attn_q_norm.weight", {spec.head_dim}, 1.0f);
            add_random_tensor(to, ctx, rng, p + "attn_k_norm.weight", {spec.head_dim}, 1.0f);
            add_random_tensor(to, ctx, rng, p + "ffn_norm.weight", {spec.n_embd}, 1.0f);
            add_random_tensor(to, ctx, rng, p + "ffn_gate_inp.weight", {spec.n_embd, spec.n_expert}, 1.0f);
            const int group = spec.experts_per_group > 0 ? spec.experts_per_group : 1;
            const int n_chunk = spec.n_expert / group;
            const int64_t per_expert = static_cast<int64_t>(spec.n_embd) * spec.n_ff;
            for (const char *proj : {"gate", "down", "up"}) {
                const bool down = std::string(proj) == "down";
                const int64_t rows = down ? spec.n_ff : spec.n_embd, cols = down ? spec.n_embd : spec.n_ff;
                ggml_tensor *exps = matrix(to, p + "ffn_" + proj + "_exps.weight", {rows, cols, spec.n_expert});
                ggml_tensor *chexps = matrix(to, p + "ffn_" + proj + "_chexps.weight", {rows, cols, n_chunk});
                auto *e = static_cast<float *>(exps->data);
                auto *c = static_cast<float *>(chexps->data);
                if (spec.grove_mirror) {
                    for (int x = 0; x < spec.n_expert; ++x) {
                        const int first = (x / group) * group;
                        std::copy(e + first * per_expert, e + (first + 1) * per_expert, e + x * per_expert);
                    }
                    for (int ch = 0; ch < n_chunk; ++ch) {
                        std::copy(e + ch * group * per_expert, e + (ch * group + 1) * per_expert, c + ch * per_expert);
                    }
                }
                if (down) {
                    for (int64_t i = 0; i < ggml_nelements(exps); ++i) {
                        e[i] *= spec.grove_experts_factor;
                    }
                    for (int64_t i = 0; i < ggml_nelements(chexps); ++i) {
                        c[i] *= spec.grove_chunk_factor;
                    }
                }
            }
            continue;
        }
        if (deepseek2) {
            const int n_rope = spec.head_dim;
            add_random_tensor(to, ctx, rng, p + "attn_norm.weight", {spec.n_embd}, 1.0f);
            add_random_tensor(to, ctx, rng, p + "attn_q_a_norm.weight", {DS_Q_LORA}, 1.0f);
            add_random_tensor(to, ctx, rng, p + "attn_kv_a_norm.weight", {DS_KV_LORA}, 1.0f);
            matrix(to, p + "attn_q_a.weight", {spec.n_embd, DS_Q_LORA});
            ggml_tensor *q_b = matrix(to, p + "attn_q_b.weight", {DS_Q_LORA, spec.n_head * (DS_NOPE + n_rope)});
            for (int64_t i = 0; i < ggml_nelements(q_b); ++i) {
                static_cast<float *>(q_b->data)[i] *= spec.query_factor;
            }
            matrix(to, p + "attn_kv_a_mqa.weight", {spec.n_embd, DS_KV_LORA + n_rope});
            // the split form of attn_kv_b the converter writes: per head, the nope key rows and the value rows
            matrix(to, p + "attn_k_b.weight", {DS_NOPE, DS_KV_LORA, spec.n_head});
            matrix(to, p + "attn_v_b.weight", {DS_KV_LORA, DS_V, spec.n_head});
            matrix(to, p + "attn_output.weight", {spec.n_head * DS_V, spec.n_embd});
            add_random_tensor(to, ctx, rng, p + "ffn_norm.weight", {spec.n_embd}, 1.0f);
            if (il < spec.n_dense_lead) { // the leading dense blocks
                matrix(to, p + "ffn_gate.weight", {spec.n_embd, spec.n_ff});
                matrix(to, p + "ffn_up.weight", {spec.n_embd, spec.n_ff});
                matrix(to, p + "ffn_down.weight", {spec.n_ff, spec.n_embd});
                continue;
            }
            add_random_tensor(to, ctx, rng, p + "ffn_gate_inp.weight", {spec.n_embd, spec.n_expert}, 1.0f);
            set_expert_selection_bias(add_random_tensor(to, ctx, rng, p + "exp_probs_b.bias", {spec.n_expert}, 0.1f),
                                      spec);
            matrix(to, p + "ffn_gate_exps.weight", {spec.n_embd, spec.n_ff, spec.n_expert});
            matrix(to, p + "ffn_down_exps.weight", {spec.n_ff, spec.n_embd, spec.n_expert});
            matrix(to, p + "ffn_up_exps.weight", {spec.n_embd, spec.n_ff, spec.n_expert});
            matrix(to, p + "ffn_gate_shexp.weight", {spec.n_embd, spec.n_ff});
            matrix(to, p + "ffn_up_shexp.weight", {spec.n_embd, spec.n_ff});
            matrix(to, p + "ffn_down_shexp.weight", {spec.n_ff, spec.n_embd});
            continue;
        }
        if (qwen3next || qwen35) {
            add_random_tensor(to, ctx, rng, p + "attn_norm.weight", {spec.n_embd}, 1.0f);
            add_random_tensor(to, ctx, rng, p + "post_attention_norm.weight", {spec.n_embd}, 1.0f);
            if (il < spec.n_layer && il % 2 == 0) { // the gated delta net (an MTP block is attention)
                if (spec.qwen3next_legacy) {
                    matrix(to, p + "ssm_in.weight", {spec.n_embd, 2 * GDN_KEY + 2 * GDN_INNER});
                } else {
                    matrix(to, p + "attn_qkv.weight", {spec.n_embd, 2 * GDN_KEY + GDN_INNER});
                    matrix(to, p + "attn_gate.weight", {spec.n_embd, GDN_INNER});
                }
                add_random_tensor(to, ctx, rng, p + "ssm_conv1d.weight", {SSM_CONV, 2 * GDN_KEY + GDN_INNER}, 0.1f);
                // a time-step bias and a decay of each value head's own
                ggml_tensor *dt_bias = add_random_tensor(to, ctx, rng, p + "ssm_dt.bias", {GDN_V_HEADS}, 1.0f);
                ggml_tensor *ssm_a = add_random_tensor(to, ctx, rng, p + "ssm_a", {GDN_V_HEADS}, 1.0f);
                for (int64_t i = 0; i < GDN_V_HEADS; ++i) {
                    static_cast<float *>(dt_bias->data)[i] = 0.5f * static_cast<float>(i + 1);
                    // -A_log.exp(): the state decays
                    static_cast<float *>(ssm_a->data)[i] = -0.3f - 0.2f * static_cast<float>(i);
                }
                if (qwen35) {
                    add_random_tensor(to, ctx, rng, p + "ssm_beta.weight", {spec.n_embd, GDN_V_HEADS}, 0.1f);
                    add_random_tensor(to, ctx, rng, p + "ssm_alpha.weight", {spec.n_embd, GDN_V_HEADS}, 0.1f);
                } else {
                    add_random_tensor(to, ctx, rng, p + "ssm_ba.weight", {spec.n_embd, 2 * GDN_V_HEADS}, 0.1f);
                }
                add_random_tensor(to, ctx, rng, p + "ssm_norm.weight", {GDN_HEAD_DIM}, 1.0f);
                matrix(to, p + "ssm_out.weight", {GDN_INNER, spec.n_embd});
            } else { // attention, the query carrying its output gate
                matrix(to, p + "attn_q.weight", {spec.n_embd, 2 * spec.n_head * spec.head_dim});
                matrix(to, p + "attn_k.weight", {spec.n_embd, spec.n_head_kv * spec.head_dim});
                matrix(to, p + "attn_v.weight", {spec.n_embd, spec.n_head_kv * spec.head_dim});
                matrix(to, p + "attn_output.weight", {spec.n_head * spec.head_dim, spec.n_embd});
                add_random_tensor(to, ctx, rng, p + "attn_q_norm.weight", {spec.head_dim}, 1.0f);
                add_random_tensor(to, ctx, rng, p + "attn_k_norm.weight", {spec.head_dim}, 1.0f);
            }
            if (qwen35) {
                if (il >= spec.n_layer) {
                    matrix(to, p + "nextn.eh_proj.weight", {2 * spec.n_embd, spec.n_embd});
                    add_random_tensor(to, ctx, rng, p + "nextn.enorm.weight", {spec.n_embd}, 1.0f);
                    add_random_tensor(to, ctx, rng, p + "nextn.hnorm.weight", {spec.n_embd}, 1.0f);
                }
                matrix(to, p + "ffn_gate.weight", {spec.n_embd, spec.n_ff});
                matrix(to, p + "ffn_up.weight", {spec.n_embd, spec.n_ff});
                matrix(to, p + "ffn_down.weight", {spec.n_ff, spec.n_embd});
                continue;
            }
            add_random_tensor(to, ctx, rng, p + "ffn_gate_inp.weight", {spec.n_embd, spec.n_expert}, 1.0f);
            matrix(to, p + "ffn_gate_exps.weight", {spec.n_embd, spec.n_ff, spec.n_expert});
            matrix(to, p + "ffn_down_exps.weight", {spec.n_ff, spec.n_embd, spec.n_expert});
            matrix(to, p + "ffn_up_exps.weight", {spec.n_embd, spec.n_ff, spec.n_expert});
            add_random_tensor(to, ctx, rng, p + "ffn_gate_inp_shexp.weight", {spec.n_embd}, 1.0f);
            matrix(to, p + "ffn_gate_shexp.weight", {spec.n_embd, spec.n_ff});
            matrix(to, p + "ffn_up_shexp.weight", {spec.n_embd, spec.n_ff});
            matrix(to, p + "ffn_down_shexp.weight", {spec.n_ff, spec.n_embd});
            continue;
        }
        if (hy_v3 || qwen3vl || apertus) {
            add_random_tensor(to, ctx, rng, p + "attn_q_norm.weight", {spec.head_dim}, 1.0f);
            add_random_tensor(to, ctx, rng, p + "attn_k_norm.weight", {spec.head_dim}, 1.0f);
        }
        if (il >= spec.n_layer) {
            matrix(to, p + "nextn.eh_proj.weight", {2 * spec.n_embd, spec.n_embd});
            add_random_tensor(to, ctx, rng, p + "nextn.enorm.weight", {spec.n_embd}, 1.0f);
            add_random_tensor(to, ctx, rng, p + "nextn.hnorm.weight", {spec.n_embd}, 1.0f);
        }
        add_random_tensor(to, ctx, rng, p + "attn_norm.weight", {spec.n_embd}, 1.0f);
        if (spec.fused_qkv) {
            matrix(to, p + "attn_qkv.weight", {spec.n_embd, (spec.n_head + 2 * spec.n_head_kv) * spec.head_dim});
        } else {
            matrix(to, p + "attn_q.weight", {spec.n_embd, spec.n_head * spec.head_dim});
            matrix(to, p + "attn_k.weight", {spec.n_embd, spec.n_head_kv * spec.head_dim});
            matrix(to, p + "attn_v.weight", {spec.n_embd, spec.n_head_kv * spec.head_dim});
        }
        matrix(to, p + "attn_output.weight", {spec.n_head * spec.head_dim, spec.n_embd});
        if (minicpm5) {
            // the attention output's gate, sigmoid(attn_gate x), applied before the output projection
            matrix(to, p + "attn_gate.weight", {spec.n_embd, spec.n_head * spec.head_dim});
        }
        if (spec.cache_scales) {
            // constants, so the random weights are those of the same model without scales
            for (const auto &scale : {std::pair<const char *, float>{"attn_k.k_scale", spec.k_cache_scale},
                                      std::pair<const char *, float>{"attn_v.v_scale", spec.v_cache_scale}}) {
                ggml_tensor *t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                *static_cast<float *>(t->data) = scale.second;
                ggml_set_name(t, (p + scale.first).c_str());
                gguf_add_tensor(to, t);
            }
        }
        if (!cohere2) {
            add_random_tensor(to, ctx, rng, p + "ffn_norm.weight", {spec.n_embd}, 1.0f);
        }
        // minicpm5_moe's layer 0 is its leading dense block; llama4's experts are in every second layer
        if (spec.n_expert > 0 && !(minicpm5 && il == 0) && !(llama4 && (il + 1) % 2 != 0)) {
            // the router needs spread-out logits, or every token takes the same experts
            add_random_tensor(to, ctx, rng, p + "ffn_gate_inp.weight", {spec.n_embd, spec.n_expert}, 1.0f);
            matrix(to, p + "ffn_gate_exps.weight", {spec.n_embd, spec.n_ff, spec.n_expert});
            matrix(to, p + "ffn_down_exps.weight", {spec.n_ff, spec.n_embd, spec.n_expert});
            matrix(to, p + "ffn_up_exps.weight", {spec.n_embd, spec.n_ff, spec.n_expert});
            if (llama4) {
                // the shared expert, as wide as an expert
                matrix(to, p + "ffn_gate_shexp.weight", {spec.n_embd, spec.n_ff});
                matrix(to, p + "ffn_up_shexp.weight", {spec.n_embd, spec.n_ff});
                matrix(to, p + "ffn_down_shexp.weight", {spec.n_ff, spec.n_embd});
            }
            if (minicpm5) {
                // the selection bias of the sigmoid router, and one shared expert (expert_shared_count)
                set_expert_selection_bias(
                    add_random_tensor(to, ctx, rng, p + "exp_probs_b.bias", {spec.n_expert}, 0.1f), spec);
                matrix(to, p + "ffn_gate_shexp.weight", {spec.n_embd, spec.n_ff});
                matrix(to, p + "ffn_up_shexp.weight", {spec.n_embd, spec.n_ff});
                matrix(to, p + "ffn_down_shexp.weight", {spec.n_ff, spec.n_embd});
            }
            continue;
        }
        if (!apertus) { // Apertus's feed-forward has no gate: down(xielu(up x))
            matrix(to, p + "ffn_gate.weight", {spec.n_embd, spec.n_ff});
        }
        matrix(to, p + "ffn_up.weight", {spec.n_embd, spec.n_ff});
        matrix(to, p + "ffn_down.weight", {spec.n_ff, spec.n_embd});
    }
    if (split) {
        const int32_t n_tensors = static_cast<int32_t>(gguf_get_n_tensors(g) + gguf_get_n_tensors(shard));
        gguf_context *parts[] = {g, shard};
        for (uint16_t no = 0; no < 2; ++no) {
            gguf_set_val_u16(parts[no], "split.no", no);
            gguf_set_val_u16(parts[no], "split.count", 2);
            gguf_set_val_i32(parts[no], "split.tensors.count", n_tensors);
        }
        const std::filesystem::path dir = std::filesystem::u8path(spec.split_dir);
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        const auto utf8 = [](const std::filesystem::path &p) {
            const auto u8 = p.u8string(); // std::u8string from C++20 on
            return std::string(u8.begin(), u8.end());
        };
        const std::string first = utf8(dir / std::filesystem::u8path(spec.prefix + "-00001-of-00002.gguf"));
        const std::string second = utf8(dir / std::filesystem::u8path(spec.prefix + "-00002-of-00002.gguf"));
        // gguf_write_to_file opens through ggml_fopen, which reads the path as UTF-8 on Windows
        const bool written = !ec && write_gguf_whole(g, first) && write_gguf_whole(shard, second);
        gguf_free(shard);
        gguf_free(g);
        ggml_free(ctx);
        if (!written) {
            std::filesystem::remove(std::filesystem::u8path(first), ec);
            std::filesystem::remove(std::filesystem::u8path(second), ec);
            return std::string();
        }
        return first;
    }
    bool ok = write_gguf_whole(g, path);
    if (shard != nullptr) {
        // another directory than the model's, which is what --shard is for
        const std::filesystem::path dir = std::filesystem::path(path).replace_extension(".shards");
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        *shard_path = (dir / "last-layer.gguf").string();
        ok = ok && !ec && write_gguf_whole(shard, *shard_path);
        gguf_free(shard);
    }
    gguf_free(g);
    ggml_free(ctx);
    if (!ok) {
        // a write that failed part way (a full disk) leaves no partial file behind
        std::error_code ec;
        std::filesystem::remove(path, ec);
        if (shard_path != nullptr && !shard_path->empty()) {
            std::filesystem::remove_all(std::filesystem::path(*shard_path).parent_path(), ec);
        }
        return std::string();
    }
    return path;
}

// Inkling 2 (arch "inkling2", b12406, #32217): a hybrid of sliding-window and full attention without RoPE --
// a learned relative-position bias carries the positions --, short causal convolutions over K, V, the
// attention output and the feed-forward output whose last inputs live in a recurrent state per
// sequence, attention over the depth (each layer mixes the outputs of the earlier blocks with learned
// queries), and a mixture of experts with a sigmoid router. The hyperparameters are those of
// upstream's own architecture test (tests/test-llama-archs.cpp) with the widths made small: three
// layers, sliding / full / sliding, a window of n_swa positions, blocks of two layers, a convolution
// of four taps, four experts of which two answer. The vocabulary is the GPT-2 byte tokens, and the
// embedding and output carry two padding rows past it, as the converter writes them. embd is the hidden
// size; the heads stay 4 x 8 wide (key_length), and a DSpark draft (write_tiny_inkling2_dspark_gguf)
// needs at least 130: its Markov head packs 2 + 2 * 64 values of every draw into a row of the hidden size.
inline std::string write_tiny_inkling2_gguf(const std::string &prefix = "jllama-inkling2", int n_swa = 8,
                                            int embd = 32) {
    const int EMBD = embd;
    constexpr int N_HEAD_A = 4, N_HEAD_KV_A = 2, HEAD = 8, FF_EXP = 16, N_LAYER_A = 3;
    constexpr int N_EXPERT_A = 4, N_EXPERT_USED_A = 2, N_REL = 4, REL_EXTENT = 16, N_CONV = 4, VOCAB_PAD = 2;
    static std::atomic<int> counter{0};
    static const unsigned run_id = std::random_device{}();
    const std::string path = (jllama_test::test_temp_directory() /
                              (prefix + "-" + std::to_string(run_id) + "-" + std::to_string(counter++) + ".gguf"))
                                 .string();
    std::mt19937 rng(29);
    gguf_context *g = gguf_init_empty();
    const std::string a = "inkling2";
    const bool swa[N_LAYER_A] = {true, false, true};
    gguf_set_val_str(g, "general.architecture", a.c_str());
    gguf_set_val_u32(g, (a + ".context_length").c_str(), 2048);
    gguf_set_val_u32(g, (a + ".embedding_length").c_str(), EMBD);
    gguf_set_val_u32(g, (a + ".block_count").c_str(), N_LAYER_A);
    gguf_set_val_u32(g, (a + ".feed_forward_length").c_str(), FF_EXP);
    gguf_set_val_u32(g, (a + ".expert_feed_forward_length").c_str(), FF_EXP);
    gguf_set_val_u32(g, (a + ".attention.head_count").c_str(), N_HEAD_A);
    gguf_set_val_u32(g, (a + ".attention.head_count_kv").c_str(), N_HEAD_KV_A);
    gguf_set_val_u32(g, (a + ".attention.key_length").c_str(), HEAD);
    gguf_set_val_u32(g, (a + ".attention.value_length").c_str(), HEAD);
    gguf_set_val_f32(g, (a + ".attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
    gguf_set_val_f32(g, (a + ".attention.qk_clip").c_str(), 0.25f);
    gguf_set_val_u32(g, (a + ".attention.relative_length").c_str(), N_REL);
    gguf_set_val_u32(g, (a + ".attention.relative_extent").c_str(), REL_EXTENT);
    gguf_set_val_f32(g, (a + ".attention.relative_clip").c_str(), 0.1f);
    gguf_set_val_u32(g, (a + ".attention.log_scale_floor").c_str(), 4);
    gguf_set_val_f32(g, (a + ".attention.log_scale_alpha").c_str(), 0.1f);
    gguf_set_val_u32(g, (a + ".attention.sliding_window").c_str(), static_cast<uint32_t>(n_swa));
    gguf_set_arr_data(g, (a + ".attention.sliding_window_pattern").c_str(), GGUF_TYPE_BOOL, swa, N_LAYER_A);
    gguf_set_val_u32(g, (a + ".attn_res.block_size").c_str(), 2);
    gguf_set_val_u32(g, (a + ".shortconv.l_cache").c_str(), N_CONV);
    gguf_set_val_f32(g, (a + ".activation.situ_beta").c_str(), 0.2f);
    gguf_set_val_f32(g, (a + ".activation.situ_linear_beta").c_str(), 0.3f);
    gguf_set_val_f32(g, (a + ".expert_weights_scale").c_str(), 8.0f);
    gguf_set_val_f32(g, (a + ".final_logit_softcapping").c_str(), 30.0f);
    gguf_set_val_u32(g, (a + ".expert_count").c_str(), N_EXPERT_A);
    gguf_set_val_u32(g, (a + ".expert_used_count").c_str(), N_EXPERT_USED_A);

    std::vector<std::string> tokens = byte_tokens();
    std::vector<int32_t> token_types(tokens.size(), 1);
    const int n_vocab = static_cast<int>(tokens.size());
    gguf_set_val_u32(g, (a + ".vocab_size").c_str(), static_cast<uint32_t>(n_vocab + VOCAB_PAD));
    gguf_set_val_u32(g, (a + ".vocab_size_unpadded").c_str(), static_cast<uint32_t>(n_vocab));
    std::vector<const char *> token_ptrs;
    for (const std::string &t : tokens) {
        token_ptrs.push_back(t.c_str());
    }
    const char *merges[] = {"Ġ Ġ"}; // never applies
    gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(g, "tokenizer.ggml.pre", "default");
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", token_ptrs.data(), token_ptrs.size());
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types.data(), token_types.size());
    gguf_set_arr_str(g, "tokenizer.ggml.merges", merges, 1);
    gguf_set_val_u32(g, "tokenizer.ggml.bos_token_id", '<');
    gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", '>');

    ggml_init_params ip = {16u * 1024 * 1024, nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    // a per-channel scale near one: the clips and the norms multiply by these
    auto near_one = [&](const std::string &name, std::initializer_list<int64_t> ne) {
        ggml_tensor *t = add_random_tensor(g, ctx, rng, name, ne, 0.1f);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            static_cast<float *>(t->data)[i] += 1.0f;
        }
    };
    const int n_vocab_padded = n_vocab + VOCAB_PAD;
    add_random_tensor(g, ctx, rng, "token_embd.weight", {EMBD, n_vocab_padded}, 0.1f);
    add_random_tensor(g, ctx, rng, "token_embd_norm.weight", {EMBD}, 1.0f);
    ggml_tensor *output = add_random_tensor(g, ctx, rng, "output.weight", {EMBD, n_vocab_padded}, 0.1f);
    confine_output_to_ascii(output);
    add_random_tensor(g, ctx, rng, "output_norm.weight", {EMBD}, 1.0f);
    add_random_tensor(g, ctx, rng, "output_res_query.weight", {EMBD}, 1.0f);
    for (int il = 0; il < N_LAYER_A; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const int extent = swa[il] ? n_swa : REL_EXTENT;
        add_random_tensor(g, ctx, rng, p + "attn_q.weight", {EMBD, HEAD * N_HEAD_A}, 0.1f);
        add_random_tensor(g, ctx, rng, p + "attn_k.weight", {EMBD, HEAD * N_HEAD_KV_A}, 0.1f);
        add_random_tensor(g, ctx, rng, p + "attn_v.weight", {EMBD, HEAD * N_HEAD_KV_A}, 0.1f);
        add_random_tensor(g, ctx, rng, p + "attn_output.weight", {HEAD * N_HEAD_A, EMBD}, 0.1f);
        add_random_tensor(g, ctx, rng, p + "attn_gate.weight", {EMBD, HEAD * N_HEAD_A}, 0.1f);
        near_one(p + "attn_q_clip.weight", {HEAD, N_HEAD_A});
        add_random_tensor(g, ctx, rng, p + "attn_sink_proj.weight", {EMBD, N_HEAD_A}, 0.1f);
        add_random_tensor(g, ctx, rng, p + "attn_rel.weight", {EMBD, N_REL * N_HEAD_A}, 0.1f);
        add_random_tensor(g, ctx, rng, p + "attn_rel_bias.weight", {N_REL, extent}, 0.5f);
        near_one(p + "attn_rel_clip.weight", {N_REL, N_HEAD_A});
        add_random_tensor(g, ctx, rng, p + "attn_k_conv.weight", {N_CONV, HEAD * N_HEAD_KV_A}, 0.1f);
        add_random_tensor(g, ctx, rng, p + "attn_v_conv.weight", {N_CONV, HEAD * N_HEAD_KV_A}, 0.1f);
        add_random_tensor(g, ctx, rng, p + "attn_post_conv.weight", {N_CONV, EMBD}, 0.1f);
        add_random_tensor(g, ctx, rng, p + "ffn_post_conv.weight", {N_CONV, EMBD}, 0.1f);
        if (swa[il]) {
            add_random_tensor(g, ctx, rng, p + "attn_norm.weight", {EMBD}, 1.0f);
        } else {
            add_random_tensor(g, ctx, rng, p + "attn_q_inp_norm.weight", {EMBD}, 1.0f);
            add_random_tensor(g, ctx, rng, p + "attn_k_inp_norm.weight", {EMBD}, 1.0f);
            add_random_tensor(g, ctx, rng, p + "attn_v_inp_norm.weight", {EMBD}, 1.0f);
            add_random_tensor(g, ctx, rng, p + "attn_k_conv_proj.weight", {EMBD, N_CONV * N_HEAD_KV_A}, 0.1f);
            add_random_tensor(g, ctx, rng, p + "attn_v_conv_proj.weight", {EMBD, N_CONV * N_HEAD_KV_A}, 0.1f);
        }
        if (il > 0) {
            add_random_tensor(g, ctx, rng, p + "attn_res_query.weight", {EMBD, swa[il] ? 1 : 3}, 0.5f);
        }
        add_random_tensor(g, ctx, rng, p + "ffn_res_query.weight", {EMBD}, 1.0f);
        add_random_tensor(g, ctx, rng, p + "ffn_norm.weight", {EMBD}, 1.0f);
        add_random_tensor(g, ctx, rng, p + "ffn_gate_inp.weight", {EMBD, N_EXPERT_A}, 0.1f);
        add_random_tensor(g, ctx, rng, p + "ffn_gate_up_exps.weight", {EMBD, 2 * FF_EXP, N_EXPERT_A}, 0.1f);
        add_random_tensor(g, ctx, rng, p + "ffn_down_exps.weight", {FF_EXP, EMBD, N_EXPERT_A}, 0.1f);
    }
    const bool ok = write_gguf_whole(g, path);
    gguf_free(g);
    ggml_free(ctx);
    return ok ? path : std::string();
}

// An Inkling 2 DSpark draft (llama.cpp's dflash architecture with the DSpark Markov head, b12720, #32218)
// for the target write_tiny_inkling2_gguf(prefix, n_swa, embd) writes, in the layout of upstream's
// converter (conversion/inkling2.py, --dspark): a block of block_size tokens, the anchor and
// block_size - 1 mask rows (one learned mask embedding), runs through two decoder layers, sliding and
// full, whose context K and V are each layer's own mix of the target features (ctx_mix, no shared fc);
// the Markov head is the rnn_hidden kind, a gated state carried across the block that also reads the
// same mix of the target features of the last committed token (f_rnn, has_markov_context), and biases
// the block's logits through markov_w2 (the converter's fold of the target unembed and hidden_out).
// target_layers [1, 3]: the input of the target's second layer and, as the last id, its final norm
// output. The draft has no token embedding and no head of its own: it takes the target's through the
// paired context. Slot 0 is the anchor, which predicts nothing (sample_from_anchor false), and there is
// no confidence head. embd must be the target's, and at least 130 (see write_tiny_inkling2_gguf).
// With markov_context false, has_markov_context is written false and the rnn and f_rnn tensors are left
// out: the plain Markov head, a chain of markov_w1 rows through markov_w2 from the argmax of each
// position. With stale_markov_norm, markov_ctx_norm is written anyway, which the loader refuses.
// With dflash2, the draft is a DFlash2 one instead (Inkling-2-Mini's, b12785, #33073): no Markov head and no
// mask embedding (the masked positions take the target's embedding of the mask token), but per layer a
// dynamic convolution after the attention and after the feed-forward (kernel 3 over groups of 8 channels,
// attn/ffn_conv_base and _proj), and a selector that scores the top-4 candidates of every block position
// with the transitions from the candidates before (selector_predecessor / successor, rank 8, gated by
// selector_hidden of the hidden state); softcap_post writes selector_softcap_after_correction, which
// moves the final logit softcapping from the logits onto those scores. last_target_layer replaces the 3 of
// target_layers: a draft built for a target of more layers. final_softcap is final_logit_softcapping (30
// leaves the random logits almost as they are; a small one bends them, which DFlash2 does before or after
// the selector's correction), and with tok_norm false token_embd_norm.weight is left out (DFlash2 normalises
// the target's embeddings of the block with it; DSpark, whose block is its mask embeddings, does not).
// selector_scale is the spread of DFlash2's three selector matrices: at 0.1 a transition score is a few
// hundredths, at 1 a few units. hyper_connection_key writes dflash.hyper_connection.count = 0: the plain
// backbone, which the DFlash driver nevertheless bounds by its sliding window (it reads the key's presence).
inline std::string write_tiny_inkling2_dspark_gguf(
    const std::string &prefix = "jllama-inkling2-dspark", int embd = 160, int n_swa = 8, bool markov_context = true,
    bool stale_markov_norm = false, bool dflash2 = false, bool softcap_post = false, int32_t last_target_layer = 3,
    float final_softcap = 30.0f, bool tok_norm = true, float selector_scale = 0.1f, float attn_bias = 0.0f,
    float attn_output_bias = 0.0f, const char *target_feature_tap = nullptr, bool hyper_connection_key = false) {
    constexpr int N_HEAD_D = 4, N_HEAD_KV_D = 2, HEAD = 8, FF_D = 32, N_LAYER_D = 2, BLOCK = 4, RANK = 8;
    static std::atomic<int> counter{0};
    static const unsigned run_id = std::random_device{}();
    const std::string path = (jllama_test::test_temp_directory() /
                              (prefix + "-" + std::to_string(run_id) + "-" + std::to_string(counter++) + ".gguf"))
                                 .string();
    std::mt19937 rng(31);
    std::mt19937 bias_rng(47);
    gguf_context *g = gguf_init_empty();
    const std::string a = "dflash";
    const bool swa[N_LAYER_D] = {true, false};
    const int32_t target_layers[2] = {1, last_target_layer};
    gguf_set_val_str(g, "general.architecture", a.c_str());
    gguf_set_val_u32(g, (a + ".context_length").c_str(), 2048);
    gguf_set_val_u32(g, (a + ".embedding_length").c_str(), static_cast<uint32_t>(embd));
    gguf_set_val_u32(g, (a + ".block_count").c_str(), N_LAYER_D);
    gguf_set_val_u32(g, (a + ".feed_forward_length").c_str(), FF_D);
    gguf_set_val_u32(g, (a + ".attention.head_count").c_str(), N_HEAD_D);
    gguf_set_val_u32(g, (a + ".attention.head_count_kv").c_str(), N_HEAD_KV_D);
    gguf_set_val_u32(g, (a + ".attention.key_length").c_str(), HEAD);
    gguf_set_val_u32(g, (a + ".attention.value_length").c_str(), HEAD);
    gguf_set_val_u32(g, (a + ".rope.dimension_count").c_str(), HEAD);
    gguf_set_val_f32(g, (a + ".rope.freq_base").c_str(), 10000.0f);
    gguf_set_val_f32(g, (a + ".attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
    // the block sees W positions before the anchor, llama.cpp's sliding window n_swa - 1
    gguf_set_val_u32(g, (a + ".attention.sliding_window").c_str(), static_cast<uint32_t>(n_swa + 1));
    gguf_set_arr_data(g, (a + ".attention.sliding_window_pattern").c_str(), GGUF_TYPE_BOOL, swa, N_LAYER_D);
    gguf_set_val_f32(g, (a + ".final_logit_softcapping").c_str(), final_softcap);
    gguf_set_val_u32(g, (a + ".block_size").c_str(), BLOCK);
    gguf_set_arr_data(g, (a + ".target_layers").c_str(), GGUF_TYPE_INT32, target_layers, 2);
    if (target_feature_tap != nullptr) {
        // the hidden state the draft was trained on (b13382): "layer_input" (the default) or "attn_input"
        gguf_set_val_str(g, (a + ".target_feature_tap").c_str(), target_feature_tap);
    }
    if (hyper_connection_key) {
        // dflash.hyper_connection.count (DeepSeek-V4.1's DSpark, b13145): with 0 the backbone stays the plain one,
        // but the DFlash driver reads the key's presence as a draft whose window it bounds
        gguf_set_val_u32(g, (a + ".hyper_connection.count").c_str(), 0);
    }
    gguf_set_val_bool(g, (a + ".sample_from_anchor").c_str(), false);
    gguf_set_val_bool(g, (a + ".has_confidence_head").c_str(), false);
    gguf_set_val_bool(g, (a + ".has_markov_context").c_str(), markov_context && !dflash2);
    constexpr int CONV_KERNEL = 3, CONV_GROUP = 8, SELECTOR_TOP_K = 4;
    if (dflash2) {
        gguf_set_val_u32(g, (a + ".conv_kernel_size").c_str(), CONV_KERNEL);
        gguf_set_val_u32(g, (a + ".conv_group_size").c_str(), CONV_GROUP);
        gguf_set_val_u32(g, (a + ".selector_rank").c_str(), RANK);
        gguf_set_val_u32(g, (a + ".selector_top_k").c_str(), SELECTOR_TOP_K);
        if (softcap_post) {
            gguf_set_val_bool(g, (a + ".selector_softcap_after_correction").c_str(), true);
        }
    }

    std::vector<std::string> tokens = byte_tokens();
    std::vector<int32_t> token_types(tokens.size(), 1);
    const int n_vocab = static_cast<int>(tokens.size());
    std::vector<const char *> token_ptrs;
    for (const std::string &t : tokens) {
        token_ptrs.push_back(t.c_str());
    }
    const char *merges[] = {"Ġ Ġ"}; // never applies, as in the target
    gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(g, "tokenizer.ggml.pre", "default");
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", token_ptrs.data(), token_ptrs.size());
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types.data(), token_types.size());
    gguf_set_arr_str(g, "tokenizer.ggml.merges", merges, 1);
    gguf_set_val_u32(g, "tokenizer.ggml.bos_token_id", '<');
    gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", '>');
    // the block uses mask_embd, the mask token id is not used
    gguf_set_val_u32(g, "tokenizer.ggml.mask_token_id", 0);

    ggml_init_params ip = {16u * 1024 * 1024, nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    if (tok_norm) {
        add_random_tensor(g, ctx, rng, "token_embd_norm.weight", {embd}, 1.0f);
    }
    add_random_tensor(g, ctx, rng, "output_norm.weight", {embd}, 1.0f);
    if (dflash2) {
        add_random_tensor(g, ctx, rng, "selector_predecessor.weight", {RANK, n_vocab}, selector_scale);
        add_random_tensor(g, ctx, rng, "selector_successor.weight", {RANK, n_vocab}, selector_scale);
        add_random_tensor(g, ctx, rng, "selector_hidden.weight", {embd, RANK}, selector_scale);
    } else {
        add_random_tensor(g, ctx, rng, "mask_embd.weight", {embd, BLOCK - 1}, 0.1f);
        add_random_tensor(g, ctx, rng, "markov_w1.weight", {RANK, n_vocab}, 0.1f);
        add_random_tensor(g, ctx, rng, "markov_w2.weight", {RANK, n_vocab}, 0.1f);
        add_random_tensor(g, ctx, rng, "markov_w2.bias", {n_vocab}, 1.0f);
    }
    if (markov_context && !dflash2) {
        // the rnn head reads [state | markov_w1[prev] | hidden | f_rnn] and answers gate, candidate and output
        add_random_tensor(g, ctx, rng, "joint_proj.weight", {2 * embd + 2 * RANK, 3 * RANK}, 0.1f);
        add_random_tensor(g, ctx, rng, "joint_proj.bias", {3 * RANK}, 1.0f);
        add_random_tensor(g, ctx, rng, "markov_ctx_mix.weight", {2}, 1.0f);
    }
    if (markov_context || stale_markov_norm) {
        add_random_tensor(g, ctx, rng, "markov_ctx_norm.weight", {embd}, 1.0f);
    }
    for (int il = 0; il < N_LAYER_D; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add_random_tensor(g, ctx, rng, p + "attn_norm.weight", {embd}, 1.0f);
        add_random_tensor(g, ctx, rng, p + "attn_q.weight", {embd, HEAD * N_HEAD_D}, 0.1f);
        add_random_tensor(g, ctx, rng, p + "attn_k.weight", {embd, HEAD * N_HEAD_KV_D}, 0.1f);
        add_random_tensor(g, ctx, rng, p + "attn_v.weight", {embd, HEAD * N_HEAD_KV_D}, 0.1f);
        add_random_tensor(g, ctx, rng, p + "attn_output.weight", {HEAD * N_HEAD_D, embd}, 0.1f);
        add_random_tensor(g, ctx, rng, p + "attn_q_norm.weight", {HEAD}, 1.0f);
        add_random_tensor(g, ctx, rng, p + "attn_k_norm.weight", {HEAD}, 1.0f);
        // the optional attention biases of a DFlash draft (b13174, #34254: gpt-oss drafters), from a generator
        // of their own, so that every other tensor is the one of the file without them
        if (attn_bias != 0.0f) {
            add_random_tensor(g, ctx, bias_rng, p + "attn_q.bias", {HEAD * N_HEAD_D}, attn_bias);
            add_random_tensor(g, ctx, bias_rng, p + "attn_k.bias", {HEAD * N_HEAD_KV_D}, attn_bias);
            add_random_tensor(g, ctx, bias_rng, p + "attn_v.bias", {HEAD * N_HEAD_KV_D}, attn_bias);
        }
        if (attn_output_bias != 0.0f) {
            add_random_tensor(g, ctx, bias_rng, p + "attn_output.bias", {embd}, attn_output_bias);
        }
        add_random_tensor(g, ctx, rng, p + "ffn_norm.weight", {embd}, 1.0f);
        add_random_tensor(g, ctx, rng, p + "ffn_gate.weight", {embd, FF_D}, 0.1f);
        add_random_tensor(g, ctx, rng, p + "ffn_up.weight", {embd, FF_D}, 0.1f);
        add_random_tensor(g, ctx, rng, p + "ffn_down.weight", {FF_D, embd}, 0.1f);
        // the context K and V of this layer, from its own mix of the two target features
        add_random_tensor(g, ctx, rng, p + "ctx_mix.weight", {2}, 1.0f);
        add_random_tensor(g, ctx, rng, p + "ctx_norm.weight", {embd}, 1.0f);
        add_random_tensor(g, ctx, rng, p + "attn_k_ctx.weight", {embd, HEAD * N_HEAD_KV_D}, 0.1f);
        add_random_tensor(g, ctx, rng, p + "attn_v_ctx.weight", {embd, HEAD * N_HEAD_KV_D}, 0.1f);
        add_random_tensor(g, ctx, rng, p + "attn_k_ctx_norm.weight", {HEAD}, 1.0f);
        if (dflash2) {
            const int projected = 2 * CONV_KERNEL * (embd / CONV_GROUP);
            add_random_tensor(g, ctx, rng, p + "attn_conv_base", {embd, CONV_KERNEL, 2}, 0.1f);
            add_random_tensor(g, ctx, rng, p + "attn_conv_proj.weight", {embd, projected}, 0.1f);
            add_random_tensor(g, ctx, rng, p + "ffn_conv_base", {embd, CONV_KERNEL, 2}, 0.1f);
            add_random_tensor(g, ctx, rng, p + "ffn_conv_proj.weight", {embd, projected}, 0.1f);
        }
    }
    const bool ok = write_gguf_whole(g, path);
    gguf_free(g);
    ggml_free(ctx);
    return ok ? path : std::string();
}

// A control vector for write_tiny_llama_gguf()'s default model, in the format llama.cpp's
// cvector-generator writes (general.architecture "controlvector", one F32 direction.<layer> of n_embd
// per layer, layers counted from 1). llama.cpp adds direction.<il> times the scale to the output of
// layer il, for the layers of --control-vector-layer-range. The values are large, so that a vector
// changes a greedy answer of the random model.
inline std::string write_tiny_control_vector_gguf(const std::string &prefix = "jllama-control-vector",
                                                  int n_layer = N_LAYER, int n_embd = N_EMBD) {
    static std::atomic<int> counter{0};
    const std::string path =
        (jllama_test::test_temp_directory() /
         (prefix + "-" + std::to_string(std::random_device{}()) + "-" + std::to_string(counter++) + ".gguf"))
            .string();
    std::mt19937 rng(11);
    gguf_context *g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "controlvector");
    ggml_init_params ip = {static_cast<size_t>(n_layer) * n_embd * sizeof(float) + 1024 * 1024, nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    portable_normal dist(0.0f, 8.0f);
    for (int il = 1; il <= n_layer; ++il) {
        // add_random_tensor writes a 1-D tensor as ones (a norm); a direction is noise
        ggml_tensor *t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_embd);
        auto *data = static_cast<float *>(t->data);
        for (int i = 0; i < n_embd; ++i) {
            data[i] = dist(rng);
        }
        ggml_set_name(t, ("direction." + std::to_string(il)).c_str());
        gguf_add_tensor(g, t);
    }
    const bool ok = write_gguf_whole(g, path);
    gguf_free(g);
    ggml_free(ctx);
    return ok ? path : std::string();
}

inline std::string write_tiny_llama_gguf(const std::string &prefix = "jllama-c-api", bool fim = false,
                                         uint32_t eos = '>', const std::vector<std::string> &special = {},
                                         std::string *shard_path = nullptr) {
    tiny_model_spec spec;
    spec.prefix = prefix;
    spec.fim = fim;
    spec.eos = eos;
    spec.special = special;
    return write_tiny_llama_gguf(spec, shard_path);
}

// The printable ASCII bytes but '<' and '>' (the BOS and the default EOS of the byte vocabulary):
// the vocabulary of an EAGLE-3 draft head that is smaller than its target's, mapped by d2t.
inline std::vector<int64_t> tiny_eagle3_draft_vocabulary() {
    std::vector<int64_t> ids;
    for (int64_t tok = ' '; tok < 0x7F; ++tok) {
        if (tok != '<' && tok != '>') {
            ids.push_back(tok);
        }
    }
    return ids;
}

// An EAGLE-3 draft (llama.cpp's eagle3) for the model write_tiny_llama_gguf(target) writes, in the
// layout upstream's converter writes one (conversion/llama.py): one decoder layer whose attention
// reads the draft token's embedding next to g, the projection (fc) of the inputs of three target
// layers, through two norms (attn_norm, attn_norm_2), and eagle3.target_layers naming those layers --
// [2, n/2, n-3], the converter's default, which for a target of three layers is [2, 1, 0] and needs at
// least three. The draft has the target's hidden size, as the converter's target_hidden_size says, and
// carries the target's vocabulary (the converter copies the target's tokenizer). It has no token
// embedding of its own: the decoder takes the target's (cparams.ctx_other). With own_head it has the
// head of the Llama 3.1 EAGLE-3 checkpoints, over a draft vocabulary smaller than the target's whose
// ids d2t maps to the target's (tiny_eagle3_draft_vocabulary, absolute ids as the converter writes
// them); without it the decoder takes the target's head too. Only the byte vocabulary is written.
inline std::string write_tiny_eagle3_gguf(const tiny_model_spec &target, bool own_head,
                                          const std::string &prefix = "jllama-eagle3") {
    if (target.tokenizer != tiny_model_spec::tokenizer_kind::BYTES || target.n_layer < 3) {
        return std::string();
    }
    static std::atomic<int> counter{0};
    static const unsigned run_id = std::random_device{}();
    const std::string path = (jllama_test::test_temp_directory() /
                              (prefix + "-" + std::to_string(run_id) + "-" + std::to_string(counter++) + ".gguf"))
                                 .string();
    std::mt19937 rng(43);
    gguf_context *g = gguf_init_empty();
    const std::string a = "eagle3";
    gguf_set_val_str(g, "general.architecture", a.c_str());
    gguf_set_val_u32(g, (a + ".context_length").c_str(), target.n_ctx_train);
    gguf_set_val_u32(g, (a + ".embedding_length").c_str(), target.n_embd);
    gguf_set_val_u32(g, (a + ".block_count").c_str(), 1);
    gguf_set_val_u32(g, (a + ".feed_forward_length").c_str(), target.n_ff);
    gguf_set_val_u32(g, (a + ".attention.head_count").c_str(), target.n_head);
    gguf_set_val_u32(g, (a + ".attention.head_count_kv").c_str(), target.n_head_kv);
    gguf_set_val_f32(g, (a + ".attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
    gguf_set_val_u32(g, (a + ".rope.dimension_count").c_str(), target.head_dim);
    const int32_t target_layers[3] = {2, target.n_layer / 2, target.n_layer - 3};
    gguf_set_arr_data(g, (a + ".target_layers").c_str(), GGUF_TYPE_INT32, target_layers, 3);
    gguf_set_val_u32(g, (a + ".target_hidden_size").c_str(), static_cast<uint32_t>(target.n_embd));
    gguf_set_val_bool(g, (a + ".norm_before_residual").c_str(), false);
    gguf_set_val_bool(g, (a + ".norm_before_fc").c_str(), false);

    std::vector<std::string> tokens = byte_tokens();
    tokens.insert(tokens.end(), target.special.begin(), target.special.end());
    std::vector<int32_t> token_types(256, 1);
    token_types.resize(tokens.size(), 3);
    if (target.eos_is_control) {
        token_types[target.eos] = 3;
    }
    std::vector<const char *> token_ptrs;
    for (const std::string &t : tokens) {
        token_ptrs.push_back(t.c_str());
    }
    const char *merge = "Ġ Ġ"; // never applies, as in the target
    gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(g, "tokenizer.ggml.pre", "default");
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", token_ptrs.data(), token_ptrs.size());
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types.data(), token_types.size());
    gguf_set_arr_str(g, "tokenizer.ggml.merges", &merge, 1);
    gguf_set_val_u32(g, "tokenizer.ggml.bos_token_id", '<');
    gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", target.eos);

    const int n = target.n_embd;
    ggml_init_params ip = {16u * 1024 * 1024, nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    add_random_tensor(g, ctx, rng, "fc.weight", {3 * n, n}, 0.1f);
    add_random_tensor(g, ctx, rng, "output_norm.weight", {n}, 1.0f);
    if (own_head) {
        const std::vector<int64_t> d2t = tiny_eagle3_draft_vocabulary();
        add_random_tensor(g, ctx, rng, "output.weight", {n, static_cast<int64_t>(d2t.size())}, 0.1f);
        ggml_tensor *map = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, static_cast<int64_t>(d2t.size()));
        std::copy(d2t.begin(), d2t.end(), static_cast<int64_t *>(map->data));
        ggml_set_name(map, "d2t");
        gguf_add_tensor(g, map);
    }
    const std::string p = "blk.0.";
    add_random_tensor(g, ctx, rng, p + "attn_norm.weight", {n}, 1.0f);
    add_random_tensor(g, ctx, rng, p + "attn_norm_2.weight", {n}, 1.0f);
    // the attention reads the token embedding and g side by side
    add_random_tensor(g, ctx, rng, p + "attn_q.weight", {2 * n, target.n_head * target.head_dim}, 0.1f);
    add_random_tensor(g, ctx, rng, p + "attn_k.weight", {2 * n, target.n_head_kv * target.head_dim}, 0.1f);
    add_random_tensor(g, ctx, rng, p + "attn_v.weight", {2 * n, target.n_head_kv * target.head_dim}, 0.1f);
    add_random_tensor(g, ctx, rng, p + "attn_output.weight", {target.n_head * target.head_dim, n}, 0.1f);
    add_random_tensor(g, ctx, rng, p + "ffn_norm.weight", {n}, 1.0f);
    add_random_tensor(g, ctx, rng, p + "ffn_gate.weight", {n, target.n_ff}, 0.1f);
    add_random_tensor(g, ctx, rng, p + "ffn_up.weight", {n, target.n_ff}, 0.1f);
    add_random_tensor(g, ctx, rng, p + "ffn_down.weight", {target.n_ff, n}, 0.1f);
    const bool ok = write_gguf_whole(g, path);
    gguf_free(g);
    ggml_free(ctx);
    return ok ? path : std::string();
}

// A random BERT: an encoder with learned positions, a WordPiece vocabulary of a few words and,
// with classifier, the pooler and a one-label classification head, which is what makes a model a
// reranker (--reranking, pooling type rank). The second architecture next to the llama decoder: it
// has no causal attention, a [CLS] token for cls pooling and no output layer to generate with. Its
// answers are noise like the decoder's; what a test asserts is that the path runs and the shapes fit.
// pooling_type is written as bert.pooling_type (llama_pooling_type; -1 writes none).
// With shard_path, the tensors of the last layer -- and the classification head, when there is one --
// are written to a second GGUF in a directory of its own, as --shard takes it. The weights are the
// same either way, so the split model answers what the whole one answers.
// dense_out: above 0, a Sentence Transformers dense projection (dense_2.weight, {32, dense_out}, no bias)
// after the pooling, and bert.embedding_length_out = dense_out (b12863, #33280). It is written last, so the
// other weights are those of the same call without it.
inline std::string write_tiny_bert_gguf(bool classifier = false, int pooling_type = 2,
                                        const std::string &prefix = "jllama-bert", std::string *shard_path = nullptr,
                                        int dense_out = 0) {
    constexpr int B_EMBD = 32, B_HEAD = 4, B_FF = 64, B_LAYER = 2, B_CTX = 64;
    static std::atomic<int> counter{0};
    static const unsigned run_id = std::random_device{}();
    const std::string path = (jllama_test::test_temp_directory() /
                              (prefix + "-" + std::to_string(run_id) + "-" + std::to_string(counter++) + ".gguf"))
                                 .string();
    std::mt19937 rng(1234);
    gguf_context *g = gguf_init_empty();
    const std::string a = "bert";
    gguf_set_val_str(g, "general.architecture", a.c_str());
    gguf_set_val_u32(g, (a + ".context_length").c_str(), B_CTX);
    gguf_set_val_u32(g, (a + ".embedding_length").c_str(), B_EMBD);
    gguf_set_val_u32(g, (a + ".block_count").c_str(), B_LAYER);
    gguf_set_val_u32(g, (a + ".feed_forward_length").c_str(), B_FF);
    gguf_set_val_u32(g, (a + ".attention.head_count").c_str(), B_HEAD);
    gguf_set_val_f32(g, (a + ".attention.layer_norm_epsilon").c_str(), 1e-12f);
    gguf_set_val_bool(g, (a + ".attention.causal").c_str(), false);
    if (pooling_type >= 0) {
        gguf_set_val_u32(g, (a + ".pooling_type").c_str(), static_cast<uint32_t>(pooling_type));
    }
    if (dense_out > 0) {
        gguf_set_val_u32(g, (a + ".embedding_length_out").c_str(), static_cast<uint32_t>(dense_out));
    }

    // WordPiece as the converter stores it: a word start carries U+2581, a continuation nothing
    const std::string w = "\xE2\x96\x81";
    std::vector<std::string> tokens = {"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"};
    for (const char *word : {"hello", "there", "world",   "the", "cat",    "dog",    "sat",     "on", "mat", "is",
                             "what",  "paris", "capital", "of",  "france", "berlin", "germany", ".",  "?",   ","}) {
        tokens.push_back(w + word);
    }
    for (char c = 'a'; c <= 'z'; ++c) {
        tokens.push_back(w + std::string(1, c));
        tokens.push_back(std::string(1, c));
    }
    const int n_vocab = static_cast<int>(tokens.size());
    std::vector<const char *> token_ptrs;
    for (const std::string &t : tokens) {
        token_ptrs.push_back(t.c_str());
    }
    std::vector<int32_t> token_types(n_vocab, 1); // LLAMA_TOKEN_TYPE_NORMAL
    for (int special = 0; special < 5; ++special) {
        token_types[special] = 3; // LLAMA_TOKEN_TYPE_CONTROL
    }
    gguf_set_val_str(g, "tokenizer.ggml.model", "bert");
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", token_ptrs.data(), token_ptrs.size());
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types.data(), token_types.size());
    gguf_set_val_u32(g, "tokenizer.ggml.token_type_count", 2);
    gguf_set_val_u32(g, "tokenizer.ggml.padding_token_id", 0);
    gguf_set_val_u32(g, "tokenizer.ggml.unknown_token_id", 1);
    gguf_set_val_u32(g, "tokenizer.ggml.bos_token_id", 2);
    gguf_set_val_u32(g, "tokenizer.ggml.cls_token_id", 2);
    gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", 3);
    gguf_set_val_u32(g, "tokenizer.ggml.seperator_token_id", 3);
    gguf_set_val_u32(g, "tokenizer.ggml.mask_token_id", 4);

    ggml_init_params ip = {8u * 1024 * 1024, nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    gguf_context *shard = shard_path != nullptr ? gguf_init_empty() : nullptr;
    gguf_context *to = g; // where the next tensors go
    const auto bias = [&](const std::string &name, int n) {
        ggml_tensor *t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        portable_normal dist(0.0f, 0.02f);
        for (int i = 0; i < n; ++i) {
            ((float *)t->data)[i] = dist(rng);
        }
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(to, t);
    };
    add_random_tensor(g, ctx, rng, "token_embd.weight", {B_EMBD, n_vocab}, 0.1f);
    add_random_tensor(g, ctx, rng, "token_types.weight", {B_EMBD, 2}, 0.1f);
    add_random_tensor(g, ctx, rng, "position_embd.weight", {B_EMBD, B_CTX}, 0.1f);
    add_random_tensor(g, ctx, rng, "token_embd_norm.weight", {B_EMBD}, 1.0f);
    bias("token_embd_norm.bias", B_EMBD);
    for (int il = 0; il < B_LAYER; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        if (shard != nullptr && il == B_LAYER - 1) {
            to = shard; // the last layer and everything after it
        }
        for (const char *t : {"attn_q", "attn_k", "attn_v", "attn_output"}) {
            add_random_tensor(to, ctx, rng, p + t + ".weight", {B_EMBD, B_EMBD}, 0.1f);
            bias(p + t + ".bias", B_EMBD);
        }
        add_random_tensor(to, ctx, rng, p + "attn_output_norm.weight", {B_EMBD}, 1.0f);
        bias(p + "attn_output_norm.bias", B_EMBD);
        add_random_tensor(to, ctx, rng, p + "ffn_up.weight", {B_EMBD, B_FF}, 0.1f);
        bias(p + "ffn_up.bias", B_FF);
        add_random_tensor(to, ctx, rng, p + "ffn_down.weight", {B_FF, B_EMBD}, 0.1f);
        bias(p + "ffn_down.bias", B_EMBD);
        add_random_tensor(to, ctx, rng, p + "layer_output_norm.weight", {B_EMBD}, 1.0f);
        bias(p + "layer_output_norm.bias", B_EMBD);
    }
    if (classifier) {
        add_random_tensor(to, ctx, rng, "cls.weight", {B_EMBD, B_EMBD}, 0.3f);
        bias("cls.bias", B_EMBD);
        add_random_tensor(to, ctx, rng, "cls.output.weight", {B_EMBD, 1}, 0.5f);
        bias("cls.output.bias", 1);
    }
    if (dense_out > 0) {
        add_random_tensor(to, ctx, rng, "dense_2.weight", {B_EMBD, dense_out}, 0.3f);
    }
    bool ok = write_gguf_whole(g, path);
    if (shard != nullptr) {
        const std::filesystem::path dir = std::filesystem::path(path).replace_extension(".shards");
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        *shard_path = (dir / "last-layer.gguf").string();
        ok = ok && !ec && write_gguf_whole(shard, *shard_path);
        gguf_free(shard);
        if (!ok) {
            std::filesystem::remove_all(dir, ec);
        }
    }
    gguf_free(g);
    ggml_free(ctx);
    if (!ok) {
        std::error_code ec;
        std::filesystem::remove(path, ec);
        return std::string();
    }
    return path;
}

// An importance matrix for the model of spec, in the GGUF format llama-imatrix writes: for every
// weight matrix a tensor <name>.in_sum2 with one value per column and <name>.counts with the number
// of tokens they were summed over, plus the imatrix.* metadata. The values are random and positive;
// what matters to a test is that the quantizer finds an entry of the right size for every tensor.
// chunk_count: what the matrix says it stands for (0: a matrix that does not say, which llama-quantize then
// does not record)
inline std::string write_tiny_imatrix_gguf(const tiny_model_spec &spec = tiny_model_spec(),
                                           const std::string &prefix = "jllama-imatrix", uint32_t chunk_count = 3) {
    static std::atomic<int> counter{0};
    static const unsigned run_id = std::random_device{}();
    const std::string path = (jllama_test::test_temp_directory() /
                              (prefix + "-" + std::to_string(run_id) + "-" + std::to_string(counter++) + ".gguf"))
                                 .string();
    std::mt19937 rng(7);
    portable_uniform dist(0.5f, 2.0f);
    gguf_context *g = gguf_init_empty();
    const char *datasets[] = {"random.txt"};
    gguf_set_val_str(g, "general.type", "imatrix");
    gguf_set_arr_str(g, "imatrix.datasets", datasets, 1);
    gguf_set_val_u32(g, "imatrix.chunk_count", chunk_count);
    gguf_set_val_u32(g, "imatrix.chunk_size", 16);
    ggml_init_params ip = {8u * 1024 * 1024, nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    const auto add = [&](const std::string &name, int n_columns) {
        ggml_tensor *sums = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_columns);
        for (int i = 0; i < n_columns; ++i) {
            ((float *)sums->data)[i] = 48.0f * dist(rng); // the sum over 48 tokens
        }
        ggml_set_name(sums, (name + ".in_sum2").c_str());
        gguf_add_tensor(g, sums);
        ggml_tensor *counts = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        ((float *)counts->data)[0] = 48.0f;
        ggml_set_name(counts, (name + ".counts").c_str());
        gguf_add_tensor(g, counts);
    };
    for (int il = 0; il < spec.n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        for (const char *t : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "ffn_gate.weight", "ffn_up.weight"}) {
            add(p + t, spec.n_embd);
        }
        add(p + "attn_output.weight", spec.n_head * spec.head_dim);
        add(p + "ffn_down.weight", spec.n_ff);
    }
    const bool ok = write_gguf_whole(g, path);
    gguf_free(g);
    ggml_free(ctx);
    return ok ? path : std::string();
}

// A random llava-style (MLP) vision projector for the model above: 32x32 images in 16x16 patches,
// an encoder of two layers and width 16 -- of which llava's graph runs the first, its features being the
// second-to-last layer's (TODO GN5) -- and a projection to the model's N_EMBD. Loaded with --mmproj it
// makes the server multimodal, so the image paths run end to end without a download; like the
// model, its answers are noise. llava's preprocessing resizes every image to 32x32, so any image
// stb_image decodes will do.
//
// With gemma3 it is a Gemma 3 projector instead (TODO B8): a SigLIP encoder over 64x64 images in 8x8 patches,
// pooled 2x2 into 16 embeddings -- a fixed count, whatever --image-max-tokens says -- with the soft embedding norm
// and the input projection; mtmd decodes its images with non-causal attention, every embedding of an image in
// one ubatch.
inline std::string write_tiny_mmproj_gguf(const std::string &prefix = "jllama-mmproj", bool gemma3 = false) {
    const int IMG = gemma3 ? 64 : 32, PATCH = gemma3 ? 8 : 16;
    constexpr int V_EMBD = 16, V_HEAD = 2, V_FF = 32, V_LAYER = 2, PROJ = 32;
    const int N_PATCHES = (IMG / PATCH) * (IMG / PATCH);
    static std::atomic<int> counter{0};
    static const unsigned run_id = std::random_device{}();
    const std::string path = (jllama_test::test_temp_directory() /
                              (prefix + "-" + std::to_string(run_id) + "-" + std::to_string(counter++) + ".gguf"))
                                 .string();
    std::mt19937 rng(7);
    gguf_context *g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "clip");
    gguf_set_val_str(g, "clip.projector_type", gemma3 ? "gemma3" : "mlp");
    gguf_set_val_bool(g, "clip.has_vision_encoder", true);
    gguf_set_val_bool(g, "clip.use_gelu", true);
    if (gemma3) {
        gguf_set_val_u32(g, "clip.vision.projector.scale_factor", 2);
    }
    gguf_set_val_u32(g, "clip.vision.image_size", IMG);
    gguf_set_val_u32(g, "clip.vision.patch_size", PATCH);
    gguf_set_val_u32(g, "clip.vision.embedding_length", V_EMBD);
    gguf_set_val_u32(g, "clip.vision.feed_forward_length", V_FF);
    gguf_set_val_u32(g, "clip.vision.block_count", V_LAYER);
    gguf_set_val_u32(g, "clip.vision.projection_dim", PROJ);
    gguf_set_val_u32(g, "clip.vision.attention.head_count", V_HEAD);
    gguf_set_val_f32(g, "clip.vision.attention.layer_norm_epsilon", 1e-5f);
    const float mean_std[] = {0.5f, 0.5f, 0.5f};
    gguf_set_arr_data(g, "clip.vision.image_mean", GGUF_TYPE_FLOAT32, mean_std, 3);
    gguf_set_arr_data(g, "clip.vision.image_std", GGUF_TYPE_FLOAT32, mean_std, 3);

    ggml_init_params ip = {4u * 1024 * 1024, nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    // value < 0: small noise (weights, biases); otherwise every element is value (norms).
    auto add = [&](const std::string &name, std::vector<int64_t> ne, float value) {
        ggml_tensor *t = ggml_new_tensor(ctx, GGML_TYPE_F32, static_cast<int>(ne.size()), ne.data());
        portable_normal dist(0.0f, 0.1f);
        auto *data = (float *)t->data;
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            data[i] = value < 0 ? dist(rng) : value;
        }
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(g, t);
    };
    add("v.patch_embd.weight", {PATCH, PATCH, 3, V_EMBD}, -1);
    add("v.patch_embd.bias", {V_EMBD}, -1);
    add("v.position_embd.weight", {V_EMBD, N_PATCHES}, -1);
    for (int il = 0; il < V_LAYER; ++il) {
        const std::string p = "v.blk." + std::to_string(il) + ".";
        for (const char *n : {"attn_q", "attn_k", "attn_v", "attn_out"}) {
            add(p + n + ".weight", {V_EMBD, V_EMBD}, -1);
            add(p + n + ".bias", {V_EMBD}, -1);
        }
        for (const char *n : {"ln1", "ln2"}) {
            add(p + n + ".weight", {V_EMBD}, 1.0f);
            add(p + n + ".bias", {V_EMBD}, 0.0f);
        }
        add(p + "ffn_up.weight", {V_EMBD, V_FF}, -1);
        add(p + "ffn_up.bias", {V_FF}, -1);
        add(p + "ffn_down.weight", {V_FF, V_EMBD}, -1);
        add(p + "ffn_down.bias", {V_EMBD}, -1);
    }
    if (gemma3) {
        add("mm.soft_emb_norm.weight", {V_EMBD}, 1.0f);
        add("mm.input_projection.weight", {N_EMBD, V_EMBD}, -1);
    } else {
        add("mm.0.weight", {V_EMBD, PROJ}, -1);
        add("mm.0.bias", {PROJ}, -1);
        add("mm.2.weight", {PROJ, N_EMBD}, -1);
        add("mm.2.bias", {N_EMBD}, -1);
    }
    const bool ok = write_gguf_whole(g, path);
    gguf_free(g);
    ggml_free(ctx);
    return ok ? path : std::string();
}

// A random Muse Glimmer vision projector (tools/mtmd/models/muse-glimmer.cpp) for the model above, in the layout of
// upstream's converter (conversion/muse_glimmer.py) with small widths: patches of 8 x 8, a ViT of two layers 16 wide
// with 2D RoPE, layer 0 attending inside windows of 4 x 4 patches (the side of the position table) and layer 1 to
// every patch, a 2 x 2 pixel shuffle and three adapter matrices into the model's N_EMBD. version15 writes
// "muse-glimmer-1.5" (b13489, #35153: the position table interpolated row-major, a video pooled 2 x 2 before the
// shuffle), otherwise "muse-glimmer" (1.0: the table's width and height swapped). kernels is the patch embedding of
// the temporal Conv3d of two frames: 2 its two slabs, as the converter writes them since b13489 (v.patch_embd.weight
// and .weight.1; a still image goes through both, a pair of video frames each through its own), 1 a legacy file with
// the two slabs summed (a video pair averaged first), 0 the first slab alone, 3 the two slabs with the second all
// zeros, 4 with the first all zeros (the first frame of a pair goes through v.patch_embd.weight, the second through
// .weight.1, so a pair is then seen by one of its frames only). The random numbers are drawn the same way whatever the
// flags, so files that differ in a flag hold the same weights. No patch bias and no adapter bias: the graph of a file
// with two slabs reads none, and the adapter has none.
inline std::string write_tiny_muse_glimmer_mmproj_gguf(const std::string &prefix = "jllama-mmproj-muse-glimmer",
                                                       bool version15 = true, int kernels = 2) {
    constexpr int PATCH = 8, V_EMBD = 16, V_HEAD = 2, V_FF = 32, V_LAYER = 2, SIDE = 4, MID = 32;
    static std::atomic<int> counter{0};
    static const unsigned run_id = std::random_device{}();
    const std::string path = (jllama_test::test_temp_directory() /
                              (prefix + "-" + std::to_string(run_id) + "-" + std::to_string(counter++) + ".gguf"))
                                 .string();
    std::mt19937 rng(11);
    gguf_context *g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "clip");
    gguf_set_val_str(g, "clip.projector_type", version15 ? "muse-glimmer-1.5" : "muse-glimmer");
    gguf_set_val_bool(g, "clip.has_vision_encoder", true);
    gguf_set_val_u32(g, "clip.vision.image_size", SIDE * PATCH * 2); // the converter's pos side x patch x merge
    gguf_set_val_u32(g, "clip.vision.patch_size", PATCH);
    gguf_set_val_u32(g, "clip.vision.spatial_merge_size", 2);
    gguf_set_val_u32(g, "clip.vision.embedding_length", V_EMBD);
    gguf_set_val_u32(g, "clip.vision.feed_forward_length", V_FF);
    gguf_set_val_u32(g, "clip.vision.block_count", V_LAYER);
    gguf_set_val_u32(g, "clip.vision.projection_dim", N_EMBD);
    gguf_set_val_u32(g, "clip.vision.attention.head_count", V_HEAD);
    gguf_set_val_f32(g, "clip.vision.attention.layer_norm_epsilon", 1e-5f);
    const float mean_std[] = {0.5f, 0.5f, 0.5f};
    gguf_set_arr_data(g, "clip.vision.image_mean", GGUF_TYPE_FLOAT32, mean_std, 3);
    gguf_set_arr_data(g, "clip.vision.image_std", GGUF_TYPE_FLOAT32, mean_std, 3);

    ggml_init_params ip = {4u * 1024 * 1024, nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    portable_normal dist(0.0f, 0.1f);
    const auto draw = [&](int64_t n) {
        std::vector<float> v(static_cast<size_t>(n));
        for (float &x : v) {
            x = dist(rng);
        }
        return v;
    };
    const auto add_values = [&](const std::string &name, std::vector<int64_t> ne, const std::vector<float> &values) {
        ggml_tensor *t = ggml_new_tensor(ctx, GGML_TYPE_F32, static_cast<int>(ne.size()), ne.data());
        GGML_ASSERT(static_cast<int64_t>(values.size()) == ggml_nelements(t));
        std::copy(values.begin(), values.end(), static_cast<float *>(t->data));
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(g, t);
    };
    // value < 0: small noise (weights, biases); otherwise every element is value (norms)
    const auto add = [&](const std::string &name, std::vector<int64_t> ne, float value) {
        int64_t n = 1;
        for (const int64_t d : ne) {
            n *= d;
        }
        add_values(name, ne, value < 0 ? draw(n) : std::vector<float>(static_cast<size_t>(n), value));
    };
    // the two slabs first, whatever is written of them
    const std::vector<float> slab0 = draw(PATCH * PATCH * 3 * V_EMBD), slab1 = draw(PATCH * PATCH * 3 * V_EMBD);
    if (kernels == 2) {
        add_values("v.patch_embd.weight", {PATCH, PATCH, 3, V_EMBD}, slab0);
        add_values("v.patch_embd.weight.1", {PATCH, PATCH, 3, V_EMBD}, slab1);
    } else if (kernels == 1) {
        std::vector<float> folded(slab0.size());
        for (size_t i = 0; i < folded.size(); ++i) {
            folded[i] = slab0[i] + slab1[i];
        }
        add_values("v.patch_embd.weight", {PATCH, PATCH, 3, V_EMBD}, folded);
    } else if (kernels == 3 || kernels == 4) {
        const std::vector<float> zeros(slab0.size(), 0.0f);
        add_values("v.patch_embd.weight", {PATCH, PATCH, 3, V_EMBD}, kernels == 3 ? slab0 : zeros);
        add_values("v.patch_embd.weight.1", {PATCH, PATCH, 3, V_EMBD}, kernels == 3 ? zeros : slab1);
    } else {
        add_values("v.patch_embd.weight", {PATCH, PATCH, 3, V_EMBD}, slab0);
    }
    add("v.position_embd.weight", {V_EMBD, SIDE * SIDE}, -1);
    add("v.pre_ln.weight", {V_EMBD}, 1.0f);
    add("v.pre_ln.bias", {V_EMBD}, 0.0f);
    for (int il = 0; il < V_LAYER; ++il) {
        const std::string p = "v.blk." + std::to_string(il) + ".";
        for (const char *n : {"attn_q", "attn_k", "attn_v", "attn_out"}) {
            add(p + n + ".weight", {V_EMBD, V_EMBD}, -1);
            add(p + n + ".bias", {V_EMBD}, -1);
        }
        for (const char *n : {"ln1", "ln2"}) {
            add(p + n + ".weight", {V_EMBD}, 1.0f);
            add(p + n + ".bias", {V_EMBD}, 0.0f);
        }
        add(p + "ffn_up.weight", {V_EMBD, V_FF}, -1);
        add(p + "ffn_up.bias", {V_FF}, -1);
        add(p + "ffn_down.weight", {V_FF, V_EMBD}, -1);
        add(p + "ffn_down.bias", {V_EMBD}, -1);
    }
    add("v.post_ln.weight", {V_EMBD}, 1.0f);
    add("v.post_ln.bias", {V_EMBD}, 0.0f);
    add("mm.0.weight", {4 * V_EMBD, MID}, -1); // the 2 x 2 neighbours of the shuffle, channel-outer
    add("mm.1.weight", {MID, MID}, -1);
    add("mm.2.weight", {MID, N_EMBD}, -1);
    const bool ok = write_gguf_whole(g, path);
    gguf_free(g);
    ggml_free(ctx);
    return ok ? path : std::string();
}

// A random ultravox-style audio projector for the model above: a Whisper encoder (two
// convolutions over a 16-bin mel spectrogram, one transformer layer of width 16 over the 1500
// positions of a 30 s chunk), four frames stacked into one, and the projection to the model's
// N_EMBD. Loaded with --mmproj it lets the server hear: a clip of up to 30 s is one chunk and 375
// embeddings, so the model needs a context that holds them. llama.cpp computes the mel filter
// bank itself; like the model, what the encoder hears is noise.
//
// a_embd and stack are the two shapes that decide how llama.cpp stacks the 1500 encoder frames of a
// chunk (measured at b12493, see CApiAudio): with a stack factor that divides 1500 every shape
// agrees. With one that does not, llama.cpp counts align(3000, stack) / stack / 2 embeddings before
// it builds the graph, and the graph pads with GGML_PAD, which rounds by bit mask and is right only
// for a power of two: a stride a_embd * stack whose masked rounding stays inside the last row
// (Ultravox v0.5: 1280 * 8, and 20 * 8 or 40 * 8 here) keeps the count, another (16 * 8, also 24 * 8)
// pads a whole row more and aborts the process.
inline std::string write_tiny_audio_mmproj_gguf(const std::string &prefix = "jllama-mmproj-audio", int a_embd = 16,
                                                int stack = 4) {
    const int A_EMBD = a_embd, STACK = stack;
    constexpr int A_HEAD = 2, A_FF = 32, A_LAYER = 1, A_MEL = 16, A_POS = 1500, HIDDEN = 32;
    static std::atomic<int> counter{0};
    static const unsigned run_id = std::random_device{}();
    const std::string path = (jllama_test::test_temp_directory() /
                              (prefix + "-" + std::to_string(run_id) + "-" + std::to_string(counter++) + ".gguf"))
                                 .string();
    std::mt19937 rng(11);
    gguf_context *g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "clip");
    gguf_set_val_str(g, "clip.projector_type", "ultravox");
    gguf_set_val_bool(g, "clip.has_audio_encoder", true);
    gguf_set_val_u32(g, "clip.audio.num_mel_bins", A_MEL);
    gguf_set_val_u32(g, "clip.audio.embedding_length", A_EMBD);
    gguf_set_val_u32(g, "clip.audio.feed_forward_length", A_FF);
    gguf_set_val_u32(g, "clip.audio.block_count", A_LAYER);
    gguf_set_val_u32(g, "clip.audio.projection_dim", N_EMBD);
    gguf_set_val_u32(g, "clip.audio.attention.head_count", A_HEAD);
    gguf_set_val_f32(g, "clip.audio.attention.layer_norm_epsilon", 1e-5f);
    gguf_set_val_u32(g, "clip.audio.projector.stack_factor", STACK);

    ggml_init_params ip = {4u * 1024 * 1024, nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    // value < 0: small noise (weights, biases); otherwise every element is value (norms).
    auto add = [&](const std::string &name, std::vector<int64_t> ne, float value) {
        ggml_tensor *t = ggml_new_tensor(ctx, GGML_TYPE_F32, static_cast<int>(ne.size()), ne.data());
        portable_normal dist(0.0f, 0.1f);
        auto *data = (float *)t->data;
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            data[i] = value < 0 ? dist(rng) : value;
        }
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(g, t);
    };
    add("a.conv1d.1.weight", {3, A_MEL, A_EMBD}, -1);
    add("a.conv1d.1.bias", {1, A_EMBD}, -1);
    add("a.conv1d.2.weight", {3, A_EMBD, A_EMBD}, -1);
    add("a.conv1d.2.bias", {1, A_EMBD}, -1);
    add("a.position_embd.weight", {A_EMBD, A_POS}, -1);
    for (int il = 0; il < A_LAYER; ++il) {
        const std::string p = "a.blk." + std::to_string(il) + ".";
        for (const char *n : {"attn_q", "attn_k", "attn_v", "attn_out"}) {
            add(p + n + ".weight", {A_EMBD, A_EMBD}, -1);
            if (std::string(n) != "attn_k") { // Whisper's key projection has no bias
                add(p + n + ".bias", {A_EMBD}, -1);
            }
        }
        for (const char *n : {"ln1", "ln2"}) {
            add(p + n + ".weight", {A_EMBD}, 1.0f);
            add(p + n + ".bias", {A_EMBD}, 0.0f);
        }
        add(p + "ffn_up.weight", {A_EMBD, A_FF}, -1);
        add(p + "ffn_up.bias", {A_FF}, -1);
        add(p + "ffn_down.weight", {A_FF, A_EMBD}, -1);
        add(p + "ffn_down.bias", {A_EMBD}, -1);
    }
    add("a.post_ln.weight", {A_EMBD}, 1.0f);
    add("a.post_ln.bias", {A_EMBD}, 0.0f);
    add("mm.a.norm_pre.weight", {A_EMBD * STACK}, 1.0f);
    add("mm.a.mlp.1.weight", {A_EMBD * STACK, HIDDEN}, -1);
    add("mm.a.norm_mid.weight", {HIDDEN / 2}, 1.0f); // the gated activation halves the width
    add("mm.a.mlp.2.weight", {HIDDEN / 2, N_EMBD}, -1);
    const bool ok = write_gguf_whole(g, path);
    gguf_free(g);
    ggml_free(ctx);
    return ok ? path : std::string();
}

// A random Qwen3-Omni / Qwen3-ASR audio projector (projector type qwen3a) for the model above, in
// the layout llama.cpp loads: three stride-2 convolutions over every 100-frame chunk of a 16-bin mel
// spectrogram (100 -> 50 -> 25 -> 13 frames, 16 -> 8 -> 4 -> 2 bins), the projection of the flattened
// channels and bins to the encoder width, per-chunk position embeddings, one transformer layer and the
// two-layer projector to the model's N_EMBD. The mel spectrogram is llama.cpp's own, at 16 kHz with a
// hop of 160 samples: a clip of n samples is n / 160 frames (at least one), cut into windows of 800.
//
// with_vision makes it a Qwen3-Omni projector: the same audio encoder (the same keys and tensors, in the
// same order and from the same random numbers) and, after it, a Qwen3-VL vision encoder (qwen3vl_merger)
// in one file, the two projector types under clip.audio.projector_type and clip.vision.projector_type.
// The vision encoder: 16x16 patches merged 2x2, two layers of width 16 with a fused QKV, M-RoPE and a
// learned position grid of 4x4, its first layer a deepstack layer. Its rows are the projection's N_EMBD
// values plus N_EMBD per deepstack layer -- twice the audio rows, which mtmd pads with zeros since b12851
// (#33041) and refused as a "mismatch between vision and audio mmproj" before. The text model needs
// n_deepstack 1 (tiny_model_spec::n_deepstack) to take them.
inline std::string write_tiny_qwen3a_mmproj_gguf(const std::string &prefix = "jllama-mmproj-qwen3a",
                                                 bool with_vision = false) {
    constexpr int A_EMBD = 16, A_HEAD = 2, A_FF = 32, A_LAYER = 1, A_MEL = 16, CONV = 4, A_POS = 100;
    constexpr int OUT_BINS = 2; // 16 mel bins after three stride-2 convolutions
    constexpr int HIDDEN = 32;
    static std::atomic<int> counter{0};
    static const unsigned run_id = std::random_device{}();
    const std::string path = (jllama_test::test_temp_directory() /
                              (prefix + "-" + std::to_string(run_id) + "-" + std::to_string(counter++) + ".gguf"))
                                 .string();
    std::mt19937 rng(13);
    gguf_context *g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "clip");
    gguf_set_val_str(g, with_vision ? "clip.audio.projector_type" : "clip.projector_type", "qwen3a");
    gguf_set_val_bool(g, "clip.has_audio_encoder", true);
    gguf_set_val_u32(g, "clip.audio.num_mel_bins", A_MEL);
    gguf_set_val_u32(g, "clip.audio.embedding_length", A_EMBD);
    gguf_set_val_u32(g, "clip.audio.feed_forward_length", A_FF);
    gguf_set_val_u32(g, "clip.audio.block_count", A_LAYER);
    gguf_set_val_u32(g, "clip.audio.projection_dim", N_EMBD);
    gguf_set_val_u32(g, "clip.audio.attention.head_count", A_HEAD);
    gguf_set_val_f32(g, "clip.audio.attention.layer_norm_epsilon", 1e-5f);

    ggml_init_params ip = {4u * 1024 * 1024, nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    // value < 0: small noise (weights, biases); otherwise every element is value (norms).
    auto add = [&](const std::string &name, std::vector<int64_t> ne, float value) {
        ggml_tensor *t = ggml_new_tensor(ctx, GGML_TYPE_F32, static_cast<int>(ne.size()), ne.data());
        portable_normal dist(0.0f, 0.1f);
        auto *data = (float *)t->data;
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            data[i] = value < 0 ? dist(rng) : value;
        }
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(g, t);
    };
    add("a.conv2d.1.weight", {3, 3, 1, CONV}, -1);
    add("a.conv2d.1.bias", {CONV}, -1);
    add("a.conv2d.2.weight", {3, 3, CONV, CONV}, -1);
    add("a.conv2d.2.bias", {CONV}, -1);
    add("a.conv2d.3.weight", {3, 3, CONV, CONV}, -1);
    add("a.conv2d.3.bias", {CONV}, -1);
    add("a.conv_out.weight", {OUT_BINS * CONV, A_EMBD}, -1);
    add("a.position_embd.weight", {A_EMBD, A_POS}, -1);
    for (int il = 0; il < A_LAYER; ++il) {
        const std::string p = "a.blk." + std::to_string(il) + ".";
        for (const char *n : {"attn_q", "attn_k", "attn_v", "attn_out"}) {
            add(p + n + ".weight", {A_EMBD, A_EMBD}, -1);
            add(p + n + ".bias", {A_EMBD}, -1);
        }
        for (const char *n : {"ln1", "ln2"}) {
            add(p + n + ".weight", {A_EMBD}, 1.0f);
            add(p + n + ".bias", {A_EMBD}, 0.0f);
        }
        add(p + "ffn_up.weight", {A_EMBD, A_FF}, -1);
        add(p + "ffn_up.bias", {A_FF}, -1);
        add(p + "ffn_down.weight", {A_FF, A_EMBD}, -1);
        add(p + "ffn_down.bias", {A_EMBD}, -1);
    }
    add("a.post_ln.weight", {A_EMBD}, 1.0f);
    add("a.post_ln.bias", {A_EMBD}, 0.0f);
    add("mm.a.mlp.1.weight", {A_EMBD, HIDDEN}, -1);
    add("mm.a.mlp.1.bias", {HIDDEN}, -1);
    add("mm.a.mlp.2.weight", {HIDDEN, N_EMBD}, -1);
    add("mm.a.mlp.2.bias", {N_EMBD}, -1);
    if (with_vision) {
        constexpr int IMG = 64, PATCH = 16, V_EMBD = 16, V_HEAD = 2, V_FF = 32, V_LAYER = 2, MERGED = 4 * V_EMBD;
        constexpr int GRID = (IMG / PATCH) * (IMG / PATCH);
        rng.seed(17);
        gguf_set_val_bool(g, "clip.has_vision_encoder", true);
        gguf_set_val_str(g, "clip.vision.projector_type", "qwen3vl_merger");
        gguf_set_val_bool(g, "clip.use_gelu", true);
        gguf_set_val_u32(g, "clip.vision.image_size", IMG);
        gguf_set_val_u32(g, "clip.vision.patch_size", PATCH);
        gguf_set_val_u32(g, "clip.vision.embedding_length", V_EMBD);
        gguf_set_val_u32(g, "clip.vision.feed_forward_length", V_FF);
        gguf_set_val_u32(g, "clip.vision.block_count", V_LAYER);
        gguf_set_val_u32(g, "clip.vision.projection_dim", N_EMBD);
        gguf_set_val_u32(g, "clip.vision.attention.head_count", V_HEAD);
        gguf_set_val_f32(g, "clip.vision.attention.layer_norm_epsilon", 1e-6f);
        const float mean_std[] = {0.5f, 0.5f, 0.5f};
        gguf_set_arr_data(g, "clip.vision.image_mean", GGUF_TYPE_FLOAT32, mean_std, 3);
        gguf_set_arr_data(g, "clip.vision.image_std", GGUF_TYPE_FLOAT32, mean_std, 3);
        // the two frames of the temporal merge, a still image taken twice
        add("v.patch_embd.weight", {PATCH, PATCH, 3, V_EMBD}, -1);
        add("v.patch_embd.weight.1", {PATCH, PATCH, 3, V_EMBD}, -1);
        add("v.patch_embd.bias", {V_EMBD}, -1);
        add("v.position_embd.weight", {V_EMBD, GRID}, -1);
        for (int il = 0; il < V_LAYER; ++il) {
            const std::string p = "v.blk." + std::to_string(il) + ".";
            add(p + "attn_qkv.weight", {V_EMBD, 3 * V_EMBD}, -1);
            add(p + "attn_qkv.bias", {3 * V_EMBD}, -1);
            add(p + "attn_out.weight", {V_EMBD, V_EMBD}, -1);
            add(p + "attn_out.bias", {V_EMBD}, -1);
            for (const char *n : {"ln1", "ln2"}) {
                add(p + n + ".weight", {V_EMBD}, 1.0f);
                add(p + n + ".bias", {V_EMBD}, 0.0f);
            }
            add(p + "ffn_up.weight", {V_EMBD, V_FF}, -1);
            add(p + "ffn_up.bias", {V_FF}, -1);
            add(p + "ffn_down.weight", {V_FF, V_EMBD}, -1);
            add(p + "ffn_down.bias", {V_EMBD}, -1);
        }
        // the deepstack merger of layer 0: its output, merged 2x2, normed and projected to N_EMBD
        add("v.deepstack.0.norm.weight", {MERGED}, 1.0f);
        add("v.deepstack.0.norm.bias", {MERGED}, 0.0f);
        add("v.deepstack.0.fc1.weight", {MERGED, HIDDEN}, -1);
        add("v.deepstack.0.fc1.bias", {HIDDEN}, -1);
        add("v.deepstack.0.fc2.weight", {HIDDEN, N_EMBD}, -1);
        add("v.deepstack.0.fc2.bias", {N_EMBD}, -1);
        add("mm.0.weight", {MERGED, HIDDEN}, -1);
        add("mm.0.bias", {HIDDEN}, -1);
        add("mm.2.weight", {HIDDEN, N_EMBD}, -1);
        add("mm.2.bias", {N_EMBD}, -1);
    }
    const bool ok = write_gguf_whole(g, path);
    gguf_free(g);
    ggml_free(ctx);
    return ok ? path : std::string();
}

// The pair of a random ZONOS3 (llama.cpp b12431, #32020): the one speech pipeline with delivery
// control, whose prompt carries a loudness and a speaking-rate condition token picked by the
// request's loudness and speed. Small enough to synthesize in a unit test, written in the layout
// upstream's converter writes (conversion/zonos3.py).
//
// The backbone: two layers, a gated delta net (GDN) and an attention layer (full_attention_interval
// 2), both dense (leading_dense_block_count = block_count, so no expert tensors), with the routed
// residuals of the architecture (attn_res_score, ffn_res_score, output_res_score). The vocabulary is
// the GPT-2 byte tokens behind <|unused_0|> <|unused_1|> <|bos|> <|eos|> (ids 0-3, BOS 2, EOS 3, both
// added to every tokenization), and the condition tokens the pipeline looks up by name.
// A dictionary of a speech model for the tts template's tts_dict(name, key) (llama.cpp b12480, #32397):
// written as tokenizer.tts_dict.<name>.keys / .values, both string arrays, the keys sorted by their
// bytes and each value a JSON document. More values than keys or fewer make the dictionary malformed,
// which llama.cpp ignores (the template then names an unknown dictionary).
struct tiny_tts_dict {
    std::string name;
    std::vector<std::string> keys;
    std::vector<std::string> values;
};

// tts_template: a "tts" chat template (tokenizer.chat_template.tts), empty for none; dicts: the
// dictionaries it may look up, listed by name in tokenizer.tts_dicts.
inline std::string write_tiny_zonos3_gguf(const std::string &prefix = "jllama-zonos3",
                                          const std::string &tts_template = "",
                                          const std::vector<tiny_tts_dict> &dicts = {},
                                          const std::string &chat_template = "") {
    constexpr int EMBD = 32, N_HEAD_A = 2, HEAD = 16, FF = 64, GDN_HEADS = 2, GDN_HEAD_DIM = 8, GDN_KERNEL = 4;
    constexpr int D_INNER = GDN_HEADS * GDN_HEAD_DIM;
    static std::atomic<int> counter{0};
    static const unsigned run_id = std::random_device{}();
    const std::string path = (jllama_test::test_temp_directory() /
                              (prefix + "-" + std::to_string(run_id) + "-" + std::to_string(counter++) + ".gguf"))
                                 .string();
    std::mt19937 rng(23);
    gguf_context *g = gguf_init_empty();
    const std::string a = "zonos3";
    gguf_set_val_str(g, "general.architecture", a.c_str());
    gguf_set_val_u32(g, (a + ".context_length").c_str(), 8192);
    gguf_set_val_u32(g, (a + ".embedding_length").c_str(), EMBD);
    gguf_set_val_u32(g, (a + ".block_count").c_str(), 2);
    gguf_set_val_u32(g, (a + ".feed_forward_length").c_str(), FF);
    gguf_set_val_u32(g, (a + ".attention.head_count").c_str(), N_HEAD_A);
    gguf_set_val_u32(g, (a + ".attention.head_count_kv").c_str(), N_HEAD_A);
    gguf_set_val_u32(g, (a + ".attention.key_length").c_str(), HEAD);
    gguf_set_val_u32(g, (a + ".attention.value_length").c_str(), HEAD);
    gguf_set_val_u32(g, (a + ".rope.dimension_count").c_str(), HEAD);
    gguf_set_val_f32(g, (a + ".rope.freq_base").c_str(), 10000.0f);
    gguf_set_val_f32(g, (a + ".attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
    gguf_set_val_u32(g, (a + ".full_attention_interval").c_str(), 2);
    gguf_set_val_u32(g, (a + ".ssm.conv_kernel").c_str(), GDN_KERNEL);
    gguf_set_val_u32(g, (a + ".ssm.inner_size").c_str(), D_INNER);
    gguf_set_val_u32(g, (a + ".ssm.state_size").c_str(), GDN_HEAD_DIM);
    gguf_set_val_u32(g, (a + ".ssm.time_step_rank").c_str(), GDN_HEADS);
    gguf_set_val_u32(g, (a + ".ssm.group_count").c_str(), GDN_HEADS);
    gguf_set_val_u32(g, (a + ".leading_dense_block_count").c_str(), 2);
    gguf_set_val_u32(g, (a + ".expert_feed_forward_length").c_str(), FF);
    gguf_set_val_u32(g, (a + ".moe_latent_size").c_str(), 16);

    std::vector<std::string> tokens = {"<|unused_0|>", "<|unused_1|>", "<|bos|>", "<|eos|>"};
    std::vector<int32_t> token_types(tokens.size(), 3);
    for (const std::string &t : byte_tokens()) {
        tokens.push_back(t);
        token_types.push_back(1);
    }
    std::vector<std::string> conditions = {"<|text_pad|>"};
    for (int i = 0; i < 10; ++i) { // nine loudness edges, ten buckets
        conditions.push_back("<|loudness_" + std::to_string(i) + "|>");
    }
    conditions.push_back("<|loudness_unk|>");
    conditions.push_back("<|fmax_unk|>");
    for (int i = 0; i < 30; ++i) { // 29 speaking-rate edges
        conditions.push_back("<|speaking_rate_" + std::to_string(i) + "|>");
    }
    conditions.push_back("<|speaking_rate_unk|>");
    tokens.insert(tokens.end(), conditions.begin(), conditions.end());
    token_types.resize(tokens.size(), 3);
    const int n_vocab = static_cast<int>(tokens.size());
    std::vector<const char *> token_ptrs;
    for (const std::string &t : tokens) {
        token_ptrs.push_back(t.c_str());
    }
    const char *merges[] = {"Ġ Ġ"}; // never applies
    gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(g, "tokenizer.ggml.pre", "zonos3");
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", token_ptrs.data(), token_ptrs.size());
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types.data(), token_types.size());
    gguf_set_arr_str(g, "tokenizer.ggml.merges", merges, 1);
    gguf_set_val_u32(g, "tokenizer.ggml.bos_token_id", 2);
    gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", 3);
    gguf_set_val_bool(g, "tokenizer.ggml.add_bos_token", true);
    gguf_set_val_bool(g, "tokenizer.ggml.add_eos_token", true);
    if (!chat_template.empty()) { // the default chat template, which llama.cpp parses at every load
        gguf_set_val_str(g, "tokenizer.chat_template", chat_template.c_str());
    }
    if (!tts_template.empty()) {
        gguf_set_val_str(g, "tokenizer.chat_template.tts", tts_template.c_str());
    }
    if (!dicts.empty()) {
        std::vector<const char *> names;
        for (const tiny_tts_dict &d : dicts) {
            names.push_back(d.name.c_str());
            std::vector<const char *> keys;
            std::vector<const char *> values;
            for (const std::string &k : d.keys) {
                keys.push_back(k.c_str());
            }
            for (const std::string &v : d.values) {
                values.push_back(v.c_str());
            }
            gguf_set_arr_str(g, ("tokenizer.tts_dict." + d.name + ".keys").c_str(), keys.data(), keys.size());
            gguf_set_arr_str(g, ("tokenizer.tts_dict." + d.name + ".values").c_str(), values.data(), values.size());
        }
        gguf_set_arr_str(g, "tokenizer.tts_dicts", names.data(), names.size());
    }

    ggml_init_params ip = {16u * 1024 * 1024, nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    auto ones = [&](const std::string &name, std::initializer_list<int64_t> ne) {
        const std::vector<int64_t> d(ne);
        ggml_tensor *t = ggml_new_tensor(ctx, GGML_TYPE_F32, static_cast<int>(d.size()), d.data());
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            ((float *)t->data)[i] = 1.0f;
        }
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(g, t);
        return t;
    };
    add_random_tensor(g, ctx, rng, "token_embd.weight", {EMBD, n_vocab}, 0.1f);
    add_random_tensor(g, ctx, rng, "output_norm.weight", {EMBD}, 1.0f);
    add_random_tensor(g, ctx, rng, "output_res_score.weight", {EMBD}, 1.0f);
    for (int il = 0; il < 2; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add_random_tensor(g, ctx, rng, p + "attn_norm.weight", {EMBD}, 1.0f);
        add_random_tensor(g, ctx, rng, p + "ffn_norm.weight", {EMBD}, 1.0f);
        add_random_tensor(g, ctx, rng, p + "attn_res_score.weight", {EMBD}, 1.0f);
        add_random_tensor(g, ctx, rng, p + "ffn_res_score.weight", {EMBD}, 1.0f);
        if (il == 0) { // the gated delta net
            add_random_tensor(g, ctx, rng, p + "attn_qkv.weight", {EMBD, 3 * D_INNER}, 0.1f);
            add_random_tensor(g, ctx, rng, p + "attn_gate.weight", {EMBD, D_INNER}, 0.1f);
            add_random_tensor(g, ctx, rng, p + "ssm_conv1d.weight", {GDN_KERNEL, 3 * D_INNER}, 0.1f);
            add_random_tensor(g, ctx, rng, p + "ssm_dt.bias", {GDN_HEADS}, 1.0f);
            // -A_log.exp(): negative, so the state decays
            ggml_tensor *ssm_a = add_random_tensor(g, ctx, rng, p + "ssm_a", {GDN_HEADS}, 1.0f);
            for (int64_t i = 0; i < ggml_nelements(ssm_a); ++i) {
                ((float *)ssm_a->data)[i] = -0.5f;
            }
            add_random_tensor(g, ctx, rng, p + "ssm_alpha.weight", {EMBD, GDN_HEADS}, 0.1f);
            add_random_tensor(g, ctx, rng, p + "ssm_beta.weight", {EMBD, GDN_HEADS}, 0.1f);
            add_random_tensor(g, ctx, rng, p + "ssm_norm.weight", {GDN_HEAD_DIM}, 1.0f);
            add_random_tensor(g, ctx, rng, p + "ssm_out.weight", {D_INNER, EMBD}, 0.1f);
        } else { // attention with a per-head output gate and a weighted QK norm on Q
            add_random_tensor(g, ctx, rng, p + "attn_q.weight", {EMBD, N_HEAD_A * HEAD}, 0.1f);
            add_random_tensor(g, ctx, rng, p + "attn_k.weight", {EMBD, N_HEAD_A * HEAD}, 0.1f);
            add_random_tensor(g, ctx, rng, p + "attn_v.weight", {EMBD, N_HEAD_A * HEAD}, 0.1f);
            add_random_tensor(g, ctx, rng, p + "attn_output.weight", {N_HEAD_A * HEAD, EMBD}, 0.1f);
            ones(p + "attn_q_norm.weight", {HEAD, N_HEAD_A});
            add_random_tensor(g, ctx, rng, p + "attn_gate.weight", {EMBD, N_HEAD_A}, 0.1f);
        }
        add_random_tensor(g, ctx, rng, p + "ffn_gate.weight", {EMBD, FF}, 0.1f);
        add_random_tensor(g, ctx, rng, p + "ffn_up.weight", {EMBD, FF}, 0.1f);
        add_random_tensor(g, ctx, rng, p + "ffn_down.weight", {FF, EMBD}, 0.1f);
    }
    const bool ok = write_gguf_whole(g, path);
    gguf_free(g);
    ggml_free(ctx);
    return ok ? path : std::string();
}

// The mmproj of the backbone above: the ten codebook heads and the summed code embedding
// (a.gen.code.*, 4098 rows per codebook: the codes, the end of audio and the pad), one predefined
// voice ("test", three rows) and the ZAC codec decoder (a.gen.wav.*) at the shapes llama.cpp fixes --
// five stages, the patch-up between them, the 2948 rows of the two iSTFT branches, the 736 x 735
// resampler -- with every free width made small and no transformer layer in a stage (the loader
// takes a stage without one). No speaker encoder, so the pair clones no voice. The weights are
// small, so the log magnitudes the iSTFT exponentiates stay near zero.
inline std::string write_tiny_zonos3_mmproj_gguf(const std::string &prefix = "jllama-zonos3-mmproj") {
    constexpr int EMBD = 32, N_CB = 10, N_CB_ROWS = 4098, N_CODES = 4096, SEM = 8, LATENT = 8, STAGE = 8, K = 3,
                  PW = 16;
    constexpr int SPEC_ROWS = 736 + 2 + 2208 + 2;
    static std::atomic<int> counter{0};
    static const unsigned run_id = std::random_device{}();
    const std::string path = (jllama_test::test_temp_directory() /
                              (prefix + "-" + std::to_string(run_id) + "-" + std::to_string(counter++) + ".gguf"))
                                 .string();
    std::mt19937 rng(29);
    gguf_context *g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "clip");
    gguf_set_val_bool(g, "clip.has_gen_audio_encoder", true);
    gguf_set_val_str(g, "clip.gen.audio.projector_type", "zonos3_gen");
    gguf_set_val_u32(g, "clip.gen.audio.projection_dim", EMBD);
    gguf_set_val_u32(g, "clip.gen.audio.embedding_length", EMBD);
    gguf_set_val_u32(g, "clip.gen.audio.feed_forward_length", 0);
    gguf_set_val_u32(g, "clip.gen.audio.block_count", 0);
    gguf_set_val_u32(g, "clip.gen.audio.attention.head_count", 0);
    gguf_set_val_f32(g, "clip.gen.audio.attention.layer_norm_epsilon", 1e-5f);

    ggml_init_params ip = {64u * 1024 * 1024, nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    // value < 0: noise of that magnitude (weights); otherwise every element is value (norms, biases)
    auto add = [&](const std::string &name, std::vector<int64_t> ne, float value) {
        ggml_tensor *t = ggml_new_tensor(ctx, GGML_TYPE_F32, static_cast<int>(ne.size()), ne.data());
        portable_normal dist(0.0f, value < 0 ? -value : 0.0f);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            ((float *)t->data)[i] = value < 0 ? dist(rng) : value;
        }
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(g, t);
    };
    add("a.gen.code.head.weight", {EMBD, N_CB * N_CB_ROWS}, -0.1f);
    add("a.gen.code.out_embd.weight", {EMBD, N_CB * N_CB_ROWS}, -0.05f);
    add("voice.test", {EMBD, 3}, -0.1f);

    const std::string w = "a.gen.wav";
    auto convnext = [&](const std::string &q, int c) {
        add(q + ".dw.weight", {K, c}, -0.1f);
        add(q + ".dw.bias", {c}, 0.0f);
        add(q + ".norm.weight", {c}, 1.0f);
        add(q + ".norm.bias", {c}, 0.0f);
        add(q + ".pw1.weight", {c, PW}, -0.1f);
        add(q + ".pw1.bias", {PW}, 0.0f);
        add(q + ".pw2.weight", {PW, c}, -0.1f);
        add(q + ".pw2.bias", {c}, 0.0f);
    };
    add(w + ".sem.table", {SEM, N_CODES}, -0.1f);
    add(w + ".sem.bias", {SEM}, 0.0f);
    convnext(w + ".sem.0", SEM);
    add(w + ".sem.out.weight", {SEM, LATENT}, -0.1f);
    add(w + ".sem.out.bias", {LATENT}, 0.0f);
    add(w + ".res.table", {LATENT, (N_CB - 1) * N_CODES}, -0.1f);
    add(w + ".res.bias", {LATENT, N_CB - 1}, 0.0f);
    // each stage projects to STAGE channels; between two stages the patch-up halves them
    int channels = LATENT;
    for (int s = 0; s < 5; ++s) {
        add(w + ".stage." + std::to_string(s) + ".in.weight", {channels, STAGE}, -0.1f);
        channels = s < 4 ? STAGE / 2 : STAGE;
    }
    convnext(w + ".head.0", STAGE);
    add(w + ".head.norm.weight", {STAGE}, 1.0f);
    add(w + ".head.norm.bias", {STAGE}, 0.0f);
    add(w + ".head.out.weight", {STAGE, SPEC_ROWS}, -0.01f);
    add(w + ".head.out.bias", {SPEC_ROWS}, 0.0f);
    add(w + ".mixer.weight", {3, 2}, -0.1f);
    add(w + ".resample.weight", {736, 735}, -0.01f);
    const bool ok = write_gguf_whole(g, path);
    gguf_free(g);
    ggml_free(ctx);
    return ok ? path : std::string();
}

// The pair of a random MiniMax Music 3 (llama.cpp b12480, #32435): songs from a caption and lyrics,
// stereo at 44.1 kHz. In the layout upstream's converter writes (conversion/minimax_music3.py), with
// every free width made small; what llama.cpp fixes stays (the token ids, 128 latent channels in two
// halves of 64, a vocoder stride of 512, DiT heads of 64).
//
// The backbone is a qwen3 with classifier-free guidance (the uncond prompt runs as a second sequence,
// so common_init doubles the sequences), tied output, and the checkpoint's vocabulary length: the
// pipeline reads the logits of <|audio_end|> (151670) and of the 16384 semantic codes from 151675 on,
// and looks for <|im_start|> (151644), <|audio_cfg|> (151654) and <|audio_start|> (151669) by id. The
// GPT-2 byte tokens are ids 0-255, every other id a placeholder. Its "tts" template renders
// <|im_start|> text <|audio_start|>, the frame of upstream's template without the caption and lyrics
// cleanup, which needs a "[Tags]\n...\n[Lyrics]\n..." text.
inline std::string write_tiny_music3_gguf(const std::string &prefix = "jllama-music3") {
    constexpr int EMBD = 32, N_HEAD = 2, HEAD = 16, FF = 64, N_VOCAB = 151675 + 16384;
    static std::atomic<int> counter{0};
    static const unsigned run_id = std::random_device{}();
    const std::string path = (jllama_test::test_temp_directory() /
                              (prefix + "-" + std::to_string(run_id) + "-" + std::to_string(counter++) + ".gguf"))
                                 .string();
    std::mt19937 rng(31);
    gguf_context *g = gguf_init_empty();
    const std::string a = "qwen3";
    gguf_set_val_str(g, "general.architecture", a.c_str());
    gguf_set_val_u32(g, (a + ".context_length").c_str(), 8192);
    gguf_set_val_u32(g, (a + ".embedding_length").c_str(), EMBD);
    gguf_set_val_u32(g, (a + ".block_count").c_str(), 1);
    gguf_set_val_u32(g, (a + ".feed_forward_length").c_str(), FF);
    gguf_set_val_u32(g, (a + ".attention.head_count").c_str(), N_HEAD);
    gguf_set_val_u32(g, (a + ".attention.head_count_kv").c_str(), N_HEAD);
    gguf_set_val_u32(g, (a + ".attention.key_length").c_str(), HEAD);
    gguf_set_val_u32(g, (a + ".attention.value_length").c_str(), HEAD);
    gguf_set_val_f32(g, (a + ".rope.freq_base").c_str(), 10000.0f);
    gguf_set_val_f32(g, (a + ".attention.layer_norm_rms_epsilon").c_str(), 1e-6f);
    gguf_set_val_bool(g, (a + ".classifier_free_guidance").c_str(), true);

    std::vector<std::string> tokens = byte_tokens();
    std::vector<int32_t> token_types(tokens.size(), 1);
    tokens.reserve(N_VOCAB);
    for (int id = static_cast<int>(tokens.size()); id < N_VOCAB; ++id) {
        std::string name;
        int32_t type = 3;
        if (id == 151644) {
            name = "<|im_start|>";
        } else if (id == 151654) {
            name = "<|audio_cfg|>";
        } else if (id == 151669) {
            name = "<|audio_start|>";
        } else if (id == 151670) {
            name = "<|audio_end|>";
        } else if (id >= 151675) {
            name = "<|audio_code_" + std::to_string(id - 151675) + "|>";
        } else {
            name = "<|unused_" + std::to_string(id) + "|>";
            type = 1;
        }
        tokens.push_back(name);
        token_types.push_back(type);
    }
    std::vector<const char *> token_ptrs;
    token_ptrs.reserve(tokens.size());
    for (const std::string &t : tokens) {
        token_ptrs.push_back(t.c_str());
    }
    const char *merges[] = {"Ġ Ġ"}; // never applies
    gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(g, "tokenizer.ggml.pre", "qwen2");
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", token_ptrs.data(), token_ptrs.size());
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types.data(), token_types.size());
    gguf_set_arr_str(g, "tokenizer.ggml.merges", merges, 1);
    gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", 151670);
    gguf_set_val_bool(g, "tokenizer.ggml.add_bos_token", false);
    gguf_set_val_str(g, "tokenizer.chat_template.tts",
                     "{{- '<|im_start|>' ~ messages[0]['content'] ~ '<|audio_start|>' -}}");

    ggml_init_params ip = {32u * 1024 * 1024, nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    add_random_tensor(g, ctx, rng, "token_embd.weight", {EMBD, N_VOCAB}, 0.1f);
    add_random_tensor(g, ctx, rng, "output_norm.weight", {EMBD}, 1.0f);
    const std::string p = "blk.0.";
    add_random_tensor(g, ctx, rng, p + "attn_norm.weight", {EMBD}, 1.0f);
    add_random_tensor(g, ctx, rng, p + "attn_q.weight", {EMBD, N_HEAD * HEAD}, 0.1f);
    add_random_tensor(g, ctx, rng, p + "attn_k.weight", {EMBD, N_HEAD * HEAD}, 0.1f);
    add_random_tensor(g, ctx, rng, p + "attn_v.weight", {EMBD, N_HEAD * HEAD}, 0.1f);
    add_random_tensor(g, ctx, rng, p + "attn_output.weight", {N_HEAD * HEAD, EMBD}, 0.1f);
    add_random_tensor(g, ctx, rng, p + "attn_q_norm.weight", {HEAD}, 1.0f);
    add_random_tensor(g, ctx, rng, p + "attn_k_norm.weight", {HEAD}, 1.0f);
    add_random_tensor(g, ctx, rng, p + "ffn_norm.weight", {EMBD}, 1.0f);
    add_random_tensor(g, ctx, rng, p + "ffn_gate.weight", {EMBD, FF}, 0.1f);
    add_random_tensor(g, ctx, rng, p + "ffn_up.weight", {EMBD, FF}, 0.1f);
    add_random_tensor(g, ctx, rng, p + "ffn_down.weight", {FF, EMBD}, 0.1f);
    const bool ok = write_gguf_whole(g, path);
    gguf_free(g);
    ggml_free(ctx);
    return ok ? path : std::string();
}

// The mmproj of the backbone above: the RVQ depth decoder (a.gen.code.*: one layer over the backbone
// hidden and a row per residual code, two residual codebooks of 16 codes, the embeddings of the 16384
// semantic codes), the condition encoder (a.gen.cond.*: the mix of the depth decoder's three hidden
// states and a k = 3 conv), the flow-matching DiT (a.gen.flow.*: one layer of one 64-wide head) and the
// DAC vocoder (a.gen.vae.*: a k = 1 projection from the 64 latent channels of one stereo side, three
// blocks of stride 8, four channels). The vocoder ends in tanh, so the samples stay in [-1, 1].
inline std::string write_tiny_music3_mmproj_gguf(const std::string &prefix = "jllama-music3-mmproj") {
    constexpr int EMBD = 32, N_HEAD = 2, FF = 64, N_CB = 2, N_CODES = 16, N_SEMANTIC = 16384;
    constexpr int N_COND = 8, N_LATENT = 128, N_IN = 2 * N_LATENT + N_COND, DIT = 64, DIT_FF = 64, FREQ = 8, TIME = 16,
                  VAE = 4;
    static std::atomic<int> counter{0};
    static const unsigned run_id = std::random_device{}();
    const std::string path = (jllama_test::test_temp_directory() /
                              (prefix + "-" + std::to_string(run_id) + "-" + std::to_string(counter++) + ".gguf"))
                                 .string();
    std::mt19937 rng(37);
    gguf_context *g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "clip");
    gguf_set_val_bool(g, "clip.has_gen_audio_encoder", true);
    gguf_set_val_str(g, "clip.gen.audio.projector_type", "minimax_music3_gen");
    gguf_set_val_u32(g, "clip.gen.audio.projection_dim", EMBD);
    gguf_set_val_u32(g, "clip.gen.audio.embedding_length", EMBD);
    gguf_set_val_u32(g, "clip.gen.audio.feed_forward_length", FF);
    gguf_set_val_u32(g, "clip.gen.audio.block_count", 1);
    gguf_set_val_u32(g, "clip.gen.audio.attention.head_count", N_HEAD);
    gguf_set_val_f32(g, "clip.gen.audio.attention.layer_norm_epsilon", 1e-6f);

    ggml_init_params ip = {16u * 1024 * 1024, nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    // value < 0: noise of that magnitude (weights); otherwise every element is value (norms, biases)
    auto add = [&](const std::string &name, std::vector<int64_t> ne, float value) {
        ggml_tensor *t = ggml_new_tensor(ctx, GGML_TYPE_F32, static_cast<int>(ne.size()), ne.data());
        portable_normal dist(0.0f, value < 0 ? -value : 0.0f);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            ((float *)t->data)[i] = value < 0 ? dist(rng) : value;
        }
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(g, t);
    };
    const std::string c = "a.gen.code";
    add(c + ".blk.0.ln1.weight", {EMBD}, 1.0f);
    add(c + ".blk.0.attn_q.weight", {EMBD, EMBD}, -0.1f);
    add(c + ".blk.0.attn_k.weight", {EMBD, EMBD}, -0.1f);
    add(c + ".blk.0.attn_v.weight", {EMBD, EMBD}, -0.1f);
    add(c + ".blk.0.attn_out.weight", {EMBD, EMBD}, -0.1f);
    add(c + ".blk.0.ln2.weight", {EMBD}, 1.0f);
    add(c + ".blk.0.ffn_gate.weight", {EMBD, FF}, -0.1f);
    add(c + ".blk.0.ffn_up.weight", {EMBD, FF}, -0.1f);
    add(c + ".blk.0.ffn_down.weight", {FF, EMBD}, -0.1f);
    add(c + ".position_embd.weight", {EMBD, N_CB + 1}, -0.1f);
    add(c + ".post_ln.weight", {EMBD}, 1.0f);
    add(c + ".proj_in.weight", {EMBD, EMBD}, -0.1f);
    add(c + ".embd.weight", {EMBD, N_CODES, N_CB}, -0.1f);
    add(c + ".head.weight", {EMBD, N_CODES, N_CB}, -0.1f);
    add(c + ".out_embd.weight", {EMBD, N_SEMANTIC}, -0.1f);

    add("a.gen.cond.layer_w", {N_CB + 1}, 1.0f / (N_CB + 1));
    add("a.gen.cond.proj.weight", {3, EMBD, N_COND}, -0.1f);
    add("a.gen.cond.proj.bias", {N_COND}, 0.0f);

    const std::string f = "a.gen.flow";
    add(f + ".time_freq", {FREQ}, -1.0f);
    add(f + ".time_in.weight", {2 * FREQ, TIME}, -0.1f);
    add(f + ".time_in.bias", {TIME}, 0.0f);
    add(f + ".time_out.weight", {TIME, DIT}, -0.1f);
    add(f + ".time_out.bias", {DIT}, 0.0f);
    add(f + ".pre.weight", {N_IN, N_IN}, -0.01f);
    add(f + ".proj_in.weight", {N_IN, DIT}, -0.05f);
    add(f + ".proj_out.weight", {DIT, N_LATENT}, -0.05f);
    add(f + ".post.weight", {N_LATENT, N_LATENT}, -0.01f);
    add(f + ".blk.0.ln1.weight", {DIT}, 1.0f);
    add(f + ".blk.0.ln1.bias", {DIT}, 0.0f);
    add(f + ".blk.0.attn_q.weight", {DIT, DIT}, -0.1f);
    add(f + ".blk.0.attn_k.weight", {DIT, DIT}, -0.1f);
    add(f + ".blk.0.attn_v.weight", {DIT, DIT}, -0.1f);
    add(f + ".blk.0.attn_out.weight", {DIT, DIT}, -0.1f);
    add(f + ".blk.0.ln2.weight", {DIT}, 1.0f);
    add(f + ".blk.0.ln2.bias", {DIT}, 0.0f);
    add(f + ".blk.0.ffn_up.weight", {DIT, DIT_FF}, -0.1f);
    add(f + ".blk.0.ffn_up.bias", {DIT_FF}, 0.0f);
    add(f + ".blk.0.ffn_gate.weight", {DIT, DIT_FF}, -0.1f);
    add(f + ".blk.0.ffn_gate.bias", {DIT_FF}, 0.0f);
    add(f + ".blk.0.ffn_down.weight", {DIT_FF, DIT}, -0.1f);
    add(f + ".blk.0.ffn_down.bias", {DIT}, 0.0f);

    const std::string v = "a.gen.vae";
    const auto snake = [&](const std::string &q) {
        add(q + ".alpha", {VAE}, 1.0f);
        add(q + ".beta", {VAE}, 0.5f);
    };
    add(v + ".in_proj.weight", {1, N_LATENT / 2, VAE}, -0.1f);
    add(v + ".in_proj.bias", {VAE}, 0.0f);
    add(v + ".conv_in.weight", {3, VAE, VAE}, -0.3f);
    add(v + ".conv_in.bias", {VAE}, 0.0f);
    for (int b = 0; b < 3; ++b) { // strides 8 * 8 * 8 = 512 samples per latent frame
        const std::string q = v + ".blk." + std::to_string(b);
        snake(q + ".snake");
        add(q + ".up.weight", {16, VAE, VAE}, -0.3f);
        add(q + ".up.bias", {VAE}, 0.0f);
        for (int r = 0; r < 3; ++r) {
            const std::string rq = q + ".res." + std::to_string(r);
            snake(rq + ".snake1");
            add(rq + ".conv1.weight", {7, VAE, VAE}, -0.1f);
            add(rq + ".conv1.bias", {VAE}, 0.0f);
            snake(rq + ".snake2");
            add(rq + ".conv2.weight", {1, VAE, VAE}, -0.1f);
            add(rq + ".conv2.bias", {VAE}, 0.0f);
        }
    }
    snake(v + ".post_snake");
    add(v + ".conv_out.weight", {7, VAE, 1}, -0.3f);
    add(v + ".conv_out.bias", {1}, 0.0f);
    const bool ok = write_gguf_whole(g, path);
    gguf_free(g);
    ggml_free(ctx);
    return ok ? path : std::string();
}

// The pair of a random YuE2 (m-a-p's YuE2-3B, llama.cpp b12459, #32369): songs from tags and lyrics,
// stereo at 48 kHz. In the layout upstream's converter writes (conversion/yue2.py), with every free
// width made small; what llama.cpp fixes stays (the token ids of the yue2_infer protocol, 64 latent
// channels, 1920 samples per latent frame, two output channels).
//
// The backbone is a qwen3 with classifier-free guidance (the uncond prompt runs as a second sequence)
// and the checkpoint's vocabulary layout: the GPT-2 byte tokens at ids 0-255 and placeholders up to
// <|endoftext|> (151643), then the control tokens the converter names -- <abc> 151847, </abc> 151848,
// <|music_start|> 151851, <|music_end|> 151852, the 32768 codec tokens from 151853, the three latent
// tokens -- and upstream's "tts" template, which picks the mode from the voice: "off" renders
// <abc></abc><|music_start|> and the codes come at once, a text with "\n[ABC]\n" brings its own score
// (cover mode), and otherwise the prompt ends with <abc> and the backbone writes the score first. The
// output is tied, and every token embedding carries a constant 5 in its first element, </abc> one of
// 50: the final norm keeps that element positive, so </abc> outscores every other token by far as soon
// as the pipeline lets the score end -- after its minimum of 32 tokens (protocol.py) -- and a score is
// exactly 32 tokens long, which makes the frames of a song countable.
// context_length is the backbone's training context, which llama.cpp's YuE2 driver asks of the context's
// sequence (check_context).
inline std::string write_tiny_yue2_gguf(const std::string &prefix = "jllama-yue2", uint32_t context_length = 8192) {
    constexpr int EMBD = 32, N_HEAD = 2, HEAD = 16, FF = 64;
    constexpr int EOD = 151643, ABC_START = 151847, ABC_END = 151848, MUSIC_START = 151851, MUSIC_END = 151852,
                  CODEC0 = 151853, N_CODEC = 32768, LATENT0 = CODEC0 + N_CODEC, N_VOCAB = LATENT0 + 3;
    static std::atomic<int> counter{0};
    static const unsigned run_id = std::random_device{}();
    const std::string path = (jllama_test::test_temp_directory() /
                              (prefix + "-" + std::to_string(run_id) + "-" + std::to_string(counter++) + ".gguf"))
                                 .string();
    std::mt19937 rng(41);
    gguf_context *g = gguf_init_empty();
    const std::string a = "qwen3";
    gguf_set_val_str(g, "general.architecture", a.c_str());
    gguf_set_val_u32(g, (a + ".context_length").c_str(), context_length);
    gguf_set_val_u32(g, (a + ".embedding_length").c_str(), EMBD);
    gguf_set_val_u32(g, (a + ".block_count").c_str(), 1);
    gguf_set_val_u32(g, (a + ".feed_forward_length").c_str(), FF);
    gguf_set_val_u32(g, (a + ".attention.head_count").c_str(), N_HEAD);
    gguf_set_val_u32(g, (a + ".attention.head_count_kv").c_str(), N_HEAD);
    gguf_set_val_u32(g, (a + ".attention.key_length").c_str(), HEAD);
    gguf_set_val_u32(g, (a + ".attention.value_length").c_str(), HEAD);
    gguf_set_val_f32(g, (a + ".rope.freq_base").c_str(), 1000000.0f);
    gguf_set_val_f32(g, (a + ".attention.layer_norm_rms_epsilon").c_str(), 1e-6f);
    gguf_set_val_bool(g, (a + ".classifier_free_guidance").c_str(), true);

    // the specials the converter numbers from <|endoftext|> on, <abc> and </abc> among the extras
    std::vector<std::string> specials = {"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<R>",
                                         "<S>",           "<X>",          "<mask>",     "<sep>"};
    for (int i = 0; i < 200; ++i) {
        specials.push_back("<extra_" + std::to_string(i) + ">");
    }
    specials[ABC_START - EOD] = "<abc>";
    specials[ABC_END - EOD] = "</abc>";
    std::vector<std::string> tokens = byte_tokens();
    std::vector<int32_t> token_types(tokens.size(), 1);
    tokens.reserve(N_VOCAB);
    for (int id = static_cast<int>(tokens.size()); id < N_VOCAB; ++id) {
        std::string name;
        int32_t type = 3;
        if (id < EOD) {
            name = "<|unused_" + std::to_string(id) + "|>";
            type = 1;
        } else if (id - EOD < static_cast<int>(specials.size())) {
            name = specials[id - EOD];
        } else if (id == MUSIC_START) {
            name = "<|music_start|>";
        } else if (id == MUSIC_END) {
            name = "<|music_end|>";
        } else if (id >= CODEC0 && id < LATENT0) {
            name = "<|codec_" + std::to_string(id - CODEC0) + "|>";
        } else if (id >= LATENT0) {
            const char *latent[] = {"<|latent_start|>", "<|latent_end|>", "<|latent_pad|>"};
            name = latent[id - LATENT0];
        } else {
            name = "[PAD" + std::to_string(id) + "]";
            type = 5;
        }
        tokens.push_back(name);
        token_types.push_back(type);
    }
    std::vector<const char *> token_ptrs;
    token_ptrs.reserve(tokens.size());
    for (const std::string &t : tokens) {
        token_ptrs.push_back(t.c_str());
    }
    const char *merges[] = {"Ġ Ġ"}; // never applies
    gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(g, "tokenizer.ggml.pre", "qwen2");
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", token_ptrs.data(), token_ptrs.size());
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types.data(), token_types.size());
    gguf_set_arr_str(g, "tokenizer.ggml.merges", merges, 1);
    gguf_set_val_u32(g, "tokenizer.ggml.bos_token_id", EOD);
    gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", MUSIC_END);
    gguf_set_val_u32(g, "tokenizer.ggml.padding_token_id", EOD);
    gguf_set_val_bool(g, "tokenizer.ggml.add_bos_token", false);
    // upstream's TTS_TEMPLATE (conversion/yue2.py), verbatim
    gguf_set_val_str(
        g, "tokenizer.chat_template.tts",
        R"({%- set text = messages[0]['content'] -%})"
        R"({%- set mode = (voice | lower) if voice is defined and voice and (voice | lower) in ['full', 'melody', 'off'] else 'full' -%})"
        R"({%- set parts = text.split('\n[ABC]\n') -%})"
        R"({%- set instructions = {'off': 'Generate music with codec tokens from the given conditions.', )"
        R"('melody': 'Generate a melody-only ABC transcription without chord symbols, then generate music with codec tokens from the given conditions.', )"
        R"('full': 'Generate a chord-annotated ABC transcription, then generate music with codec tokens from the given conditions.'} -%})"
        R"({{- '<|endoftext|>' + instructions[mode] + '\n' + parts[0].rstrip() + '\n' -}})"
        R"({%- if mode == 'off' -%}{{- '<abc></abc><|music_start|>' -}})"
        R"({%- elif parts | length > 1 -%}{{- '<abc>' + parts[1] + '</abc><|music_start|>' -}})"
        R"({%- else -%}{{- '<abc>' -}}{%- endif -%})");

    ggml_init_params ip = {32u * 1024 * 1024, nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    ggml_tensor *embd = add_random_tensor(g, ctx, rng, "token_embd.weight", {EMBD, N_VOCAB}, 0.1f);
    auto *e = static_cast<float *>(embd->data);
    for (int64_t t = 0; t < N_VOCAB; ++t) {
        e[t * EMBD] = t == ABC_END ? 50.0f : 5.0f;
    }
    add_random_tensor(g, ctx, rng, "output_norm.weight", {EMBD}, 1.0f);
    const std::string p = "blk.0.";
    add_random_tensor(g, ctx, rng, p + "attn_norm.weight", {EMBD}, 1.0f);
    add_random_tensor(g, ctx, rng, p + "attn_q.weight", {EMBD, N_HEAD * HEAD}, 0.1f);
    add_random_tensor(g, ctx, rng, p + "attn_k.weight", {EMBD, N_HEAD * HEAD}, 0.1f);
    add_random_tensor(g, ctx, rng, p + "attn_v.weight", {EMBD, N_HEAD * HEAD}, 0.1f);
    add_random_tensor(g, ctx, rng, p + "attn_output.weight", {N_HEAD * HEAD, EMBD}, 0.1f);
    add_random_tensor(g, ctx, rng, p + "attn_q_norm.weight", {HEAD}, 1.0f);
    add_random_tensor(g, ctx, rng, p + "attn_k_norm.weight", {HEAD}, 1.0f);
    add_random_tensor(g, ctx, rng, p + "ffn_norm.weight", {EMBD}, 1.0f);
    add_random_tensor(g, ctx, rng, p + "ffn_gate.weight", {EMBD, FF}, 0.1f);
    add_random_tensor(g, ctx, rng, p + "ffn_up.weight", {EMBD, FF}, 0.1f);
    add_random_tensor(g, ctx, rng, p + "ffn_down.weight", {FF, EMBD}, 0.1f);
    const bool ok = write_gguf_whole(g, path);
    gguf_free(g);
    ggml_free(ctx);
    return ok ? path : std::string();
}

// The mmproj of the backbone above, in the converter's layout: the projections of the flow-matching
// NAR (a.gen.nar.inp / out: 64 latent channels to the backbone width and back; the timestep MLP over
// 256 frequencies, which mtmd reads on the host), the NAR layer itself -- a qwen3 layer of the
// backbone's shape under a.gen.nar.blk.0 and its final norm, which mtmd loads as a llama model of its
// own and runs on the backbone's keys and values, so the shapes must be the backbone's -- and the
// Oobleck VAE (a.gen.vae.*: a k = 7 conv from the 64 latent channels, three blocks of strides 8, 12 and
// 20, 1920 samples per latent frame as llama.cpp requires, four channels, a k = 7 conv to two).
// No cls.output.weight, as the converter writes none: the Qwen3 reranking head that the NAR model,
// built from metadata, asks for. Before b12553 (#32606) its absence failed the load.
inline std::string write_tiny_yue2_mmproj_gguf(const std::string &prefix = "jllama-yue2-mmproj") {
    constexpr int EMBD = 32, N_HEAD = 2, HEAD = 16, FF = 64, N_LATENT = 64, N_FREQ = 256, VAE = 4;
    static std::atomic<int> counter{0};
    static const unsigned run_id = std::random_device{}();
    const std::string path = (jllama_test::test_temp_directory() /
                              (prefix + "-" + std::to_string(run_id) + "-" + std::to_string(counter++) + ".gguf"))
                                 .string();
    std::mt19937 rng(43);
    gguf_context *g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "clip");
    gguf_set_val_bool(g, "clip.has_gen_audio_encoder", true);
    gguf_set_val_str(g, "clip.gen.audio.projector_type", "yue2_gen");
    gguf_set_val_u32(g, "clip.gen.audio.projection_dim", EMBD);
    gguf_set_val_u32(g, "clip.gen.audio.embedding_length", EMBD);
    gguf_set_val_u32(g, "clip.gen.audio.feed_forward_length", FF);
    gguf_set_val_u32(g, "clip.gen.audio.block_count", 1);
    gguf_set_val_u32(g, "clip.gen.audio.attention.head_count", N_HEAD);
    gguf_set_val_u32(g, "clip.gen.audio.attention.head_count_kv", N_HEAD);
    gguf_set_val_f32(g, "clip.gen.audio.attention.layer_norm_epsilon", 1e-6f);

    ggml_init_params ip = {8u * 1024 * 1024, nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    // value < 0: noise of that magnitude (weights); otherwise every element is value (norms, biases)
    auto add = [&](const std::string &name, std::vector<int64_t> ne, float value) {
        ggml_tensor *t = ggml_new_tensor(ctx, GGML_TYPE_F32, static_cast<int>(ne.size()), ne.data());
        portable_normal dist(0.0f, value < 0 ? -value : 0.0f);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            ((float *)t->data)[i] = value < 0 ? dist(rng) : value;
        }
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(g, t);
    };
    const std::string n = "a.gen.nar";
    add(n + ".inp.weight", {N_LATENT, EMBD}, -0.1f);
    add(n + ".inp.bias", {EMBD}, 0.0f);
    add(n + ".out.weight", {EMBD, N_LATENT}, -0.1f);
    add(n + ".out.bias", {N_LATENT}, 0.0f);
    add(n + ".time.0.weight", {N_FREQ, EMBD}, -0.05f);
    add(n + ".time.0.bias", {EMBD}, 0.0f);
    add(n + ".time.2.weight", {EMBD, EMBD}, -0.1f);
    add(n + ".time.2.bias", {EMBD}, 0.0f);
    const std::string b = n + ".blk.0.";
    add(b + "attn_norm.weight", {EMBD}, 1.0f);
    add(b + "attn_q.weight", {EMBD, N_HEAD * HEAD}, -0.1f);
    add(b + "attn_k.weight", {EMBD, N_HEAD * HEAD}, -0.1f);
    add(b + "attn_v.weight", {EMBD, N_HEAD * HEAD}, -0.1f);
    add(b + "attn_output.weight", {N_HEAD * HEAD, EMBD}, -0.1f);
    add(b + "attn_q_norm.weight", {HEAD}, 1.0f);
    add(b + "attn_k_norm.weight", {HEAD}, 1.0f);
    add(b + "ffn_norm.weight", {EMBD}, 1.0f);
    add(b + "ffn_gate.weight", {EMBD, FF}, -0.1f);
    add(b + "ffn_up.weight", {EMBD, FF}, -0.1f);
    add(b + "ffn_down.weight", {FF, EMBD}, -0.1f);
    add(n + ".output_norm.weight", {EMBD}, 1.0f);

    const std::string v = "a.gen.vae";
    const auto snake = [&](const std::string &q) {
        add(q + ".alpha", {VAE}, 1.0f);
        add(q + ".beta", {VAE}, 0.5f);
    };
    add(v + ".conv_in.weight", {7, N_LATENT, VAE}, -0.1f);
    add(v + ".conv_in.bias", {VAE}, 0.0f);
    const int strides[] = {8, 12, 20}; // 1920 samples per latent frame
    for (int i = 0; i < 3; ++i) {
        const std::string q = v + ".blk." + std::to_string(i);
        snake(q + ".snake");
        add(q + ".up.weight", {2 * strides[i], VAE, VAE}, -0.3f);
        add(q + ".up.bias", {VAE}, 0.0f);
        for (int r = 0; r < 3; ++r) {
            const std::string rq = q + ".res." + std::to_string(r);
            snake(rq + ".snake1");
            add(rq + ".conv1.weight", {7, VAE, VAE}, -0.1f);
            add(rq + ".conv1.bias", {VAE}, 0.0f);
            snake(rq + ".snake2");
            add(rq + ".conv2.weight", {1, VAE, VAE}, -0.1f);
            add(rq + ".conv2.bias", {VAE}, 0.0f);
        }
    }
    snake(v + ".post_snake");
    add(v + ".conv_out.weight", {7, VAE, 2}, -0.1f);
    const bool ok = write_gguf_whole(g, path);
    gguf_free(g);
    ggml_free(ctx);
    return ok ? path : std::string();
}

// The pair of a random Pocket TTS (kyutai, llama.cpp's pockettts / pockettts_gen), in the layout of
// CI's real english_2026-04 pair, read from its GGUFs: the backbone is a pre-norm transformer with
// LayerNorm and a GELU feed-forward, no output head (llama.cpp reuses the token embedding), and the
// T5 Unigram vocabulary of the checkpoint's shape -- <unk>, <s>, </s>, <pad>, 256 byte pieces, the
// pieces, and the three control tokens the pipeline looks up by text (<|pad|>, <|bos_before_voice|>,
// <|audio_bos|>), no BOS or EOS added. The pipeline feeds no token back: the flow net in the mmproj
// turns each hidden state into a latent, the Mimi decoder the latents into 24 kHz audio.
inline std::string write_tiny_pockettts_gguf(const std::string &prefix = "jllama-pockettts") {
    constexpr int EMBD = 32, N_HEAD = 2, FF = 64, N_LAYER = 2;
    static std::atomic<int> counter{0};
    static const unsigned run_id = std::random_device{}();
    const std::string path = (jllama_test::test_temp_directory() /
                              (prefix + "-" + std::to_string(run_id) + "-" + std::to_string(counter++) + ".gguf"))
                                 .string();
    std::mt19937 rng(41);
    gguf_context *g = gguf_init_empty();
    const std::string a = "pockettts";
    gguf_set_val_str(g, "general.architecture", a.c_str());
    gguf_set_val_u32(g, (a + ".block_count").c_str(), N_LAYER);
    gguf_set_val_u32(g, (a + ".context_length").c_str(), 4096);
    gguf_set_val_u32(g, (a + ".embedding_length").c_str(), EMBD);
    gguf_set_val_u32(g, (a + ".feed_forward_length").c_str(), FF);
    gguf_set_val_u32(g, (a + ".attention.head_count").c_str(), N_HEAD);
    gguf_set_val_f32(g, (a + ".rope.freq_base").c_str(), 10000.0f);
    gguf_set_val_f32(g, (a + ".attention.layer_norm_epsilon").c_str(), 1e-5f);

    std::vector<std::string> tokens;
    std::vector<int32_t> types; // 1 normal, 2 unknown, 3 control, 6 byte
    std::vector<float> scores;
    const auto piece = [&](const std::string &text, float score, int32_t type) {
        tokens.push_back(text);
        scores.push_back(score);
        types.push_back(type);
    };
    piece("<unk>", 0.0f, 2);
    piece("<s>", 0.0f, 3);
    piece("</s>", 0.0f, 3);
    piece("<pad>", 0.0f, 3);
    for (int byte = 0; byte < 256; ++byte) {
        char name[8];
        std::snprintf(name, sizeof(name), "<0x%02X>", byte);
        piece(name, 0.0f, 6);
    }
    const std::string sp = "\xE2\x96\x81"; // U+2581
    piece(sp, -2.0f, 1);
    for (char c = '!'; c <= '~'; ++c) {
        piece(std::string(1, c), -10.0f, 1);
    }
    for (const std::string word : {"hello", "world"}) {
        for (size_t n = 1; n <= word.size(); ++n) {
            piece(sp + word.substr(0, n), -1.0f + 0.1f * static_cast<float>(n), 1);
        }
    }
    piece("<|pad|>", 0.0f, 3);
    piece("<|bos_before_voice|>", 0.0f, 3);
    piece("<|audio_bos|>", 0.0f, 3);
    const int n_vocab = static_cast<int>(tokens.size());
    std::vector<const char *> token_ptrs;
    for (const std::string &t : tokens) {
        token_ptrs.push_back(t.c_str());
    }
    gguf_set_val_str(g, "tokenizer.ggml.model", "t5");
    gguf_set_val_str(g, "tokenizer.ggml.pre", "default");
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", token_ptrs.data(), token_ptrs.size());
    gguf_set_arr_data(g, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_val_bool(g, "tokenizer.ggml.add_space_prefix", true);
    gguf_set_val_bool(g, "tokenizer.ggml.remove_extra_whitespaces", false);
    gguf_set_val_bool(g, "tokenizer.ggml.add_bos_token", false);
    gguf_set_val_bool(g, "tokenizer.ggml.add_eos_token", false);

    ggml_init_params ip = {16u * 1024 * 1024, nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    add_random_tensor(g, ctx, rng, "token_embd.weight", {EMBD, n_vocab}, 0.1f);
    add_random_tensor(g, ctx, rng, "output_norm.weight", {EMBD}, 1.0f);
    add_random_tensor(g, ctx, rng, "output_norm.bias", {EMBD}, 0.0f);
    for (int il = 0; il < N_LAYER; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add_random_tensor(g, ctx, rng, p + "attn_norm.weight", {EMBD}, 1.0f);
        add_random_tensor(g, ctx, rng, p + "attn_norm.bias", {EMBD}, 0.0f);
        add_random_tensor(g, ctx, rng, p + "ffn_norm.weight", {EMBD}, 1.0f);
        add_random_tensor(g, ctx, rng, p + "ffn_norm.bias", {EMBD}, 0.0f);
        for (const char *m : {"attn_q", "attn_k", "attn_v", "attn_output"}) {
            add_random_tensor(g, ctx, rng, p + m + ".weight", {EMBD, EMBD}, 0.1f);
        }
        add_random_tensor(g, ctx, rng, p + "ffn_up.weight", {EMBD, FF}, 0.1f);
        add_random_tensor(g, ctx, rng, p + "ffn_down.weight", {FF, EMBD}, 0.1f);
    }
    const bool ok = write_gguf_whole(g, path);
    gguf_free(g);
    ggml_free(ctx);
    return ok ? path : std::string();
}

// The mmproj of the backbone above (pockettts_gen), every free width made small, what llama.cpp
// fixes kept: the Mimi decoder's three SEANet stages of strides 6, 5 and 4 (kernels 12, 10, 8), the
// depthwise upsampling by 16 (kernel 32), 24 kHz. The flow net has two AdaLN blocks and the two time
// embeddings, the end-of-speech head a bias the caller picks: llama.cpp ends a chunk once its score
// passes -4 (and a few frames after), else at the budget of the chunk's text, so a large bias ends
// every chunk at once and a very negative one never. voices: predefined voices, one row of backbone
// width per position (the real pack has 25, 73 to 154 rows each); none for a model without them.
inline std::string write_tiny_pockettts_mmproj_gguf(const std::string &prefix = "jllama-pockettts-mmproj",
                                                    float eos_bias = -100.0f,
                                                    const std::vector<std::string> &voices = {"alba", "marius"},
                                                    const std::string &variant = "english_2026-04") {
    constexpr int EMBD = 32, LAT = 8, FC = 16, TF = 8, WE = 16, WFF = 32, C0 = 16;
    static std::atomic<int> counter{0};
    static const unsigned run_id = std::random_device{}();
    const std::string path = (jllama_test::test_temp_directory() /
                              (prefix + "-" + std::to_string(run_id) + "-" + std::to_string(counter++) + ".gguf"))
                                 .string();
    std::mt19937 rng(43);
    gguf_context *g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "clip");
    gguf_set_val_bool(g, "clip.has_gen_audio_encoder", true);
    gguf_set_val_str(g, "clip.gen.audio.projector_type", "pockettts_gen");
    gguf_set_val_u32(g, "clip.gen.audio.projection_dim", EMBD);
    gguf_set_val_u32(g, "clip.gen.audio.embedding_length", WE);
    gguf_set_val_u32(g, "clip.gen.audio.feed_forward_length", WFF);
    gguf_set_val_u32(g, "clip.gen.audio.block_count", 1);
    gguf_set_val_u32(g, "clip.gen.audio.attention.head_count", 2);
    gguf_set_val_f32(g, "clip.gen.audio.attention.layer_norm_epsilon", 1e-5f);
    gguf_set_val_str(g, "clip.gen.audio.model_variant", variant.c_str());

    ggml_init_params ip = {16u * 1024 * 1024, nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    // value < 0: noise of that magnitude (weights); otherwise every element is value (norms, biases)
    auto add = [&](const std::string &name, std::vector<int64_t> ne, float value) {
        ggml_tensor *t = ggml_new_tensor(ctx, GGML_TYPE_F32, static_cast<int>(ne.size()), ne.data());
        portable_normal dist(0.0f, value < 0 ? -value : 0.0f);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            ((float *)t->data)[i] = value < 0 ? dist(rng) : value;
        }
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(g, t);
    };
    int rows = 3;
    for (const std::string &v : voices) {
        add("voice." + v, {EMBD, rows++}, -0.1f);
    }
    const std::string f = "a.gen.flow";
    add("a.gen.emb_mean", {LAT}, 0.0f);
    add("a.gen.emb_std", {LAT}, 1.0f);
    add(f + ".cond_embd.weight", {EMBD, FC}, -0.1f);
    add(f + ".cond_embd.bias", {FC}, 0.0f);
    add(f + ".final.ada.weight", {FC, 2 * FC}, -0.1f);
    add(f + ".final.ada.bias", {2 * FC}, 0.0f);
    add(f + ".final.proj.weight", {FC, LAT}, -0.1f);
    add(f + ".final.proj.bias", {LAT}, 0.0f);
    add(f + ".input_proj.weight", {LAT, FC}, -0.1f);
    add(f + ".input_proj.bias", {FC}, 0.0f);
    for (int b = 0; b < 2; ++b) {
        const std::string q = f + ".blk." + std::to_string(b);
        add(q + ".ada.weight", {FC, 3 * FC}, -0.1f);
        add(q + ".ada.bias", {3 * FC}, 0.0f);
        add(q + ".norm.weight", {FC}, 1.0f);
        add(q + ".norm.bias", {FC}, 0.0f);
        add(q + ".up.weight", {FC, FC}, -0.1f);
        add(q + ".up.bias", {FC}, 0.0f);
        add(q + ".down.weight", {FC, FC}, -0.1f);
        add(q + ".down.bias", {FC}, 0.0f);
    }
    for (int i = 0; i < 2; ++i) {
        const std::string q = f + ".time." + std::to_string(i);
        add(q + ".freqs", {TF}, 0.5f);
        add(q + ".up.weight", {2 * TF, FC}, -0.1f);
        add(q + ".up.bias", {FC}, 0.0f);
        add(q + ".down.weight", {FC, FC}, -0.1f);
        add(q + ".down.bias", {FC}, 0.0f);
        add(q + ".norm", {FC}, 1.0f);
    }
    add("a.gen.input_linear.weight", {LAT, EMBD}, -0.1f);
    add("a.gen.out_eos.weight", {EMBD, 1}, -0.01f);
    // the bias as given: through add() a negative bias was noise of that size (value < 0 means noise), so the stop
    // score of "-100" was one draw of N(0, 100), negative with the standard libraries' numbers by chance
    // (2026-12-07, found when the generator's numbers changed)
    add("a.gen.out_eos.bias", {1}, 0.0f);
    {
        ggml_tensor *bias = ggml_get_tensor(ctx, "a.gen.out_eos.bias");
        ((float *)bias->data)[0] = eos_bias;
    }

    const std::string w = "a.gen.wav";
    add(w + ".quant_out.weight", {LAT, WE}, -0.1f);
    add(w + ".upsample.weight", {32, 1, WE}, -0.1f);
    add(w + ".seanet.conv_in.weight", {7, WE, C0}, -0.1f);
    add(w + ".seanet.conv_in.bias", {C0}, 0.0f);
    const int ratios[] = {6, 5, 4};
    int c = C0;
    for (int i = 0; i < 3; ++i) {
        const std::string q = w + ".seanet.blk." + std::to_string(i);
        add(q + ".scale_conv.weight", {2 * ratios[i], c / 2, c}, -0.1f);
        add(q + ".scale_conv.bias", {c / 2}, 0.0f);
        c /= 2;
        add(q + ".res_conv1.weight", {3, c, c / 2}, -0.1f);
        add(q + ".res_conv1.bias", {c / 2}, 0.0f);
        add(q + ".res_conv2.weight", {1, c / 2, c}, -0.1f);
        add(q + ".res_conv2.bias", {c}, 0.0f);
    }
    add(w + ".seanet.conv_out.weight", {3, c, 1}, -0.1f);
    add(w + ".seanet.conv_out.bias", {1}, 0.0f);
    const std::string t = w + ".tfm.blk.0";
    add(t + ".ls1.weight", {WE}, 0.1f);
    add(t + ".ls2.weight", {WE}, 0.1f);
    add(t + ".ln1.weight", {WE}, 1.0f);
    add(t + ".ln1.bias", {WE}, 0.0f);
    add(t + ".ln2.weight", {WE}, 1.0f);
    add(t + ".ln2.bias", {WE}, 0.0f);
    add(t + ".ffn_up.weight", {WE, WFF}, -0.1f);
    add(t + ".ffn_down.weight", {WFF, WE}, -0.1f);
    for (const char *m : {"attn_q", "attn_k", "attn_v", "attn_out"}) {
        add(t + "." + m + ".weight", {WE, WE}, -0.1f);
    }
    const bool ok = write_gguf_whole(g, path);
    gguf_free(g);
    ggml_free(ctx);
    return ok ? path : std::string();
}

// The pair of a random Qwen3-TTS (llama.cpp's qwen3tts / qwen3tts_gen), in the layout of CI's real
// 12Hz-1.7B-Base pair, read from its GGUFs. The backbone is a qwen3vl (q/k norm, interleaved M-RoPE)
// whose output head covers only the codec range at the end of the vocabulary: llama.cpp pads the
// logits of every id before it with -inf. The vocabulary keeps the checkpoint's order -- the GPT-2
// bytes with a merge chain for "assistant" (the pipeline slices "<|im_start|>assistant\n" as three
// tokens), the chat and <tts_*> control tokens, then CODEC codec tokens whose first CODEBOOK are the
// codes of the first codebook and whose rest holds what the pipeline looks up by text (languages,
// pad, bos, eos, think). suppress_tokens names the codec ids above the codebook but the end of
// speech, as the real file does, so the backbone samples a code or ends. With ends false the end of
// speech is suppressed as well and every synthesis runs to its frame cap: the end scores 0 against
// random codes, so whether a long synthesis samples it depends on the platform's rounding (86 of 150
// frames on Windows arm64 and macOS, none on x86-64 and Linux aarch64).
inline constexpr int TINY_QWEN3TTS_CODEC = 32;
inline constexpr int TINY_QWEN3TTS_CODEBOOK = 16;
inline std::string write_tiny_qwen3tts_gguf(const std::string &prefix = "jllama-qwen3tts", bool ends = true) {
    constexpr int EMBD = 32, N_HEAD = 2, N_HEAD_KV = 1, HEAD = 16, FF = 64, N_LAYER = 2;
    static std::atomic<int> counter{0};
    static const unsigned run_id = std::random_device{}();
    const std::string path = (jllama_test::test_temp_directory() /
                              (prefix + "-" + std::to_string(run_id) + "-" + std::to_string(counter++) + ".gguf"))
                                 .string();
    std::mt19937 rng(47);
    gguf_context *g = gguf_init_empty();
    const std::string a = "qwen3tts";
    gguf_set_val_str(g, "general.architecture", a.c_str());
    gguf_set_val_u32(g, (a + ".block_count").c_str(), N_LAYER);
    gguf_set_val_u32(g, (a + ".context_length").c_str(), 4096);
    gguf_set_val_u32(g, (a + ".embedding_length").c_str(), EMBD);
    gguf_set_val_u32(g, (a + ".feed_forward_length").c_str(), FF);
    gguf_set_val_u32(g, (a + ".attention.head_count").c_str(), N_HEAD);
    gguf_set_val_u32(g, (a + ".attention.head_count_kv").c_str(), N_HEAD_KV);
    gguf_set_val_u32(g, (a + ".attention.key_length").c_str(), HEAD);
    gguf_set_val_u32(g, (a + ".attention.value_length").c_str(), HEAD);
    const int32_t sections[4] = {4, 2, 2, 0}; // half the head, as the real 24/20/20 of 128
    gguf_set_arr_data(g, (a + ".rope.dimension_sections").c_str(), GGUF_TYPE_INT32, sections, 4);
    gguf_set_val_f32(g, (a + ".rope.freq_base").c_str(), 1000000.0f);
    gguf_set_val_f32(g, (a + ".attention.layer_norm_rms_epsilon").c_str(), 1e-6f);

    std::vector<std::string> tokens = byte_tokens();
    std::vector<int32_t> types(tokens.size(), 1);
    std::vector<std::string> merges;
    const std::string word = "assistant";
    for (size_t n = 2; n <= word.size(); ++n) {
        merges.push_back(word.substr(0, n - 1) + " " + word.substr(n - 1, 1));
        tokens.push_back(word.substr(0, n));
        types.push_back(1);
    }
    for (const char *t : {"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<tts_pad>", "<tts_text_bos>",
                          "<tts_text_eod>", "<tts_text_bos_single>"}) {
        tokens.push_back(t);
        types.push_back(3);
    }
    const int codec_0 = static_cast<int>(tokens.size());
    const std::vector<std::string> codec_specials = {
        "<|codec_language_english|>", "<|codec_language_german|>", "<|codec_pad|>",     "<|codec_bos|>",
        "<|codec_eos_token|>",        "<|codec_think|>",           "<|codec_nothink|>", "<|codec_think_bos|>",
        "<|codec_think_eos|>"};
    for (int i = 0; i < TINY_QWEN3TTS_CODEC; ++i) {
        const int special = i - TINY_QWEN3TTS_CODEBOOK - 2;
        tokens.push_back(special >= 0 && special < static_cast<int>(codec_specials.size())
                             ? codec_specials[static_cast<size_t>(special)]
                             : "<|codec_" + std::to_string(i) + "|>");
        types.push_back(3);
    }
    const int n_vocab = static_cast<int>(tokens.size());
    const int codec_eos = codec_0 + TINY_QWEN3TTS_CODEBOOK + 2 + 4;
    std::vector<int32_t> suppress;
    for (int id = codec_0 + TINY_QWEN3TTS_CODEBOOK; id < n_vocab; ++id) {
        if (id != codec_eos || !ends) {
            suppress.push_back(id);
        }
    }
    std::vector<const char *> token_ptrs;
    for (const std::string &t : tokens) {
        token_ptrs.push_back(t.c_str());
    }
    std::vector<const char *> merge_ptrs;
    for (const std::string &m : merges) {
        merge_ptrs.push_back(m.c_str());
    }
    gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(g, "tokenizer.ggml.pre", "qwen2");
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", token_ptrs.data(), token_ptrs.size());
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_arr_str(g, "tokenizer.ggml.merges", merge_ptrs.data(), merge_ptrs.size());
    gguf_set_arr_data(g, "tokenizer.ggml.suppress_tokens", GGUF_TYPE_INT32, suppress.data(), suppress.size());
    gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", static_cast<uint32_t>(codec_eos));
    gguf_set_val_bool(g, "tokenizer.ggml.add_bos_token", false);
    gguf_set_val_bool(g, "tokenizer.ggml.add_eos_token", false);

    ggml_init_params ip = {16u * 1024 * 1024, nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    add_random_tensor(g, ctx, rng, "token_embd.weight", {EMBD, n_vocab}, 0.1f);
    add_random_tensor(g, ctx, rng, "output_norm.weight", {EMBD}, 1.0f);
    // the codec head; the end of speech scores low, so a synthesis speaks until its frame cap
    ggml_tensor *head = add_random_tensor(g, ctx, rng, "output.weight", {EMBD, TINY_QWEN3TTS_CODEC}, 0.1f);
    for (int i = 0; i < EMBD; ++i) {
        ((float *)head->data)[(codec_eos - codec_0) * EMBD + i] = 0.0f;
    }
    for (int il = 0; il < N_LAYER; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add_random_tensor(g, ctx, rng, p + "attn_norm.weight", {EMBD}, 1.0f);
        add_random_tensor(g, ctx, rng, p + "ffn_norm.weight", {EMBD}, 1.0f);
        add_random_tensor(g, ctx, rng, p + "attn_q.weight", {EMBD, N_HEAD * HEAD}, 0.1f);
        add_random_tensor(g, ctx, rng, p + "attn_k.weight", {EMBD, N_HEAD_KV * HEAD}, 0.1f);
        add_random_tensor(g, ctx, rng, p + "attn_v.weight", {EMBD, N_HEAD_KV * HEAD}, 0.1f);
        add_random_tensor(g, ctx, rng, p + "attn_output.weight", {N_HEAD * HEAD, EMBD}, 0.1f);
        add_random_tensor(g, ctx, rng, p + "attn_q_norm.weight", {HEAD}, 1.0f);
        add_random_tensor(g, ctx, rng, p + "attn_k_norm.weight", {HEAD}, 1.0f);
        add_random_tensor(g, ctx, rng, p + "ffn_gate.weight", {EMBD, FF}, 0.1f);
        add_random_tensor(g, ctx, rng, p + "ffn_up.weight", {EMBD, FF}, 0.1f);
        add_random_tensor(g, ctx, rng, p + "ffn_down.weight", {FF, EMBD}, 0.1f);
    }
    const bool ok = write_gguf_whole(g, path);
    gguf_free(g);
    ggml_free(ctx);
    return ok ? path : std::string();
}

// The mmproj of the backbone above (qwen3tts_gen, no speaker encoder): the code predictor (one
// layer, three acoustic codebooks after the first, so four codes a frame) and code2wav at what
// llama.cpp fixes -- 8 transformer layers of 16 heads, a sliding window of 72 frames, two
// upsampling blocks by 2 and the DAC decoder of four blocks -- with every free width small. The DAC
// keeps the real strides 8, 5, 4, 3 (kernels 16, 10, 8, 6), so a frame stays 1920 samples at 24 kHz.
// speaker_encoder: also the ECAPA-TDNN speaker encoder of the real pair (qwen3tts_spkenc: a stem TDNN,
// three SE-Res2Net blocks at llama.cpp's fixed scale 8 and dilations 2, 3, 4, attentive statistics
// pooling, the projection to one backbone row), which makes the pair clone a voice from a clip.
// reference_encoder: also the speech tokenizer's encoder (llama.cpp b12491, #32438: a.seanet.*, a.gen.enc.*,
// a.downsample.conv): mimi's SEANet with the ratios 4, 5, 6, 8 llama.cpp fixes (channels doubling from 4), a
// transformer of one layer at 8 heads, the downsample by 2 and the RVQ into the code predictor's tables -- one
// frame of codes per 1920 samples. With the speaker encoder and a transcript, a clip is then continued (ICL).
inline std::string write_tiny_qwen3tts_mmproj_gguf(const std::string &prefix = "jllama-qwen3tts-mmproj",
                                                   bool speaker_encoder = false, bool reference_encoder = false) {
    // W_HEAD is code2wav's head size over llama.cpp's fixed 16 heads: 4 floats at least, since flash attention
    // asserts that the query's rows are a multiple of 16 bytes (b12946, #33172)
    constexpr int EMBD = 32, CP = 16, CP_HEAD = 8, CP_FF = 32, N_AC = 3, QD = 8, H0 = 16, C1 = 16, W2 = 16, W_HEAD = 4,
                  W_FF = 32, D0 = 32;
    static std::atomic<int> counter{0};
    static const unsigned run_id = std::random_device{}();
    const std::string path = (jllama_test::test_temp_directory() /
                              (prefix + "-" + std::to_string(run_id) + "-" + std::to_string(counter++) + ".gguf"))
                                 .string();
    std::mt19937 rng(53);
    gguf_context *g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "clip");
    gguf_set_val_bool(g, "clip.has_gen_audio_encoder", true);
    gguf_set_val_str(g, "clip.gen.audio.projector_type", "qwen3tts_gen");
    gguf_set_val_u32(g, "clip.gen.audio.projection_dim", EMBD);
    gguf_set_val_u32(g, "clip.gen.audio.embedding_length", CP);
    gguf_set_val_u32(g, "clip.gen.audio.feed_forward_length", CP_FF);
    gguf_set_val_u32(g, "clip.gen.audio.block_count", 1);
    gguf_set_val_u32(g, "clip.gen.audio.attention.head_count", 2);
    gguf_set_val_u32(g, "clip.gen.audio.attention.head_count_kv", 1);
    gguf_set_val_f32(g, "clip.gen.audio.attention.layer_norm_epsilon", 1e-6f);

    ggml_init_params ip = {16u * 1024 * 1024, nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    // value < 0: noise of that magnitude (weights); otherwise every element is value (norms, biases)
    auto add = [&](const std::string &name, std::vector<int64_t> ne, float value) {
        ggml_tensor *t = ggml_new_tensor(ctx, GGML_TYPE_F32, static_cast<int>(ne.size()), ne.data());
        portable_normal dist(0.0f, value < 0 ? -value : 0.0f);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            ((float *)t->data)[i] = value < 0 ? dist(rng) : value;
        }
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(g, t);
    };
    const int K = TINY_QWEN3TTS_CODEBOOK;
    // the code predictor
    add("a.gen.code.proj_in.weight", {EMBD, CP}, -0.1f);
    add("a.gen.code.proj_in.bias", {CP}, 0.0f);
    add("a.gen.code.head.weight", {CP, K, N_AC}, -0.1f);
    add("a.gen.code.embd.weight", {EMBD, K, N_AC}, -0.1f);
    add("a.gen.code.out_embd.weight", {EMBD, TINY_QWEN3TTS_CODEC}, -0.1f);
    add("a.gen.code.output_norm.weight", {CP}, 1.0f);
    const std::string c = "a.gen.code.blk.0";
    add(c + ".ln1.weight", {CP}, 1.0f);
    add(c + ".ln2.weight", {CP}, 1.0f);
    add(c + ".attn_q.weight", {CP, 2 * CP_HEAD}, -0.1f);
    add(c + ".attn_k.weight", {CP, CP_HEAD}, -0.1f);
    add(c + ".attn_v.weight", {CP, CP_HEAD}, -0.1f);
    add(c + ".attn_out.weight", {2 * CP_HEAD, CP}, -0.1f);
    add(c + ".attn_q_norm.weight", {CP_HEAD}, 1.0f);
    add(c + ".attn_k_norm.weight", {CP_HEAD}, 1.0f);
    add(c + ".ffn_gate.weight", {CP, CP_FF}, -0.1f);
    add(c + ".ffn_up.weight", {CP, CP_FF}, -0.1f);
    add(c + ".ffn_down.weight", {CP_FF, CP}, -0.1f);

    // code2wav
    const std::string w = "a.gen.wav";
    add(w + ".quant.first.in_proj.weight", {H0, QD}, -0.1f);
    add(w + ".quant.first.out_proj.weight", {QD, H0}, -0.1f);
    add(w + ".quant.first.codebook.weight", {QD, K}, -0.5f);
    add(w + ".quant.rest.in_proj.weight", {H0, QD}, -0.1f);
    add(w + ".quant.rest.out_proj.weight", {QD, H0}, -0.1f);
    add(w + ".quant.rest.codebook.weight", {QD, K, N_AC}, -0.5f);
    add(w + ".pre_conv.weight", {3, H0, C1}, -0.1f);
    add(w + ".pre_conv.bias", {C1}, 0.0f);
    add(w + ".tfm.in_proj.weight", {C1, W2}, -0.1f);
    add(w + ".tfm.in_proj.bias", {W2}, 0.0f);
    add(w + ".tfm.out_proj.weight", {W2, C1}, -0.1f);
    add(w + ".tfm.out_proj.bias", {C1}, 0.0f);
    add(w + ".tfm.output_norm.weight", {W2}, 1.0f);
    for (int il = 0; il < 8; ++il) {
        const std::string t = w + ".tfm.blk." + std::to_string(il);
        add(t + ".ln1.weight", {W2}, 1.0f);
        add(t + ".ln2.weight", {W2}, 1.0f);
        add(t + ".ls1.weight", {W2}, 0.1f);
        add(t + ".ls2.weight", {W2}, 0.1f);
        add(t + ".attn_q.weight", {W2, 16 * W_HEAD}, -0.1f);
        add(t + ".attn_k.weight", {W2, 16 * W_HEAD}, -0.1f);
        add(t + ".attn_v.weight", {W2, 16 * W_HEAD}, -0.1f);
        add(t + ".attn_out.weight", {16 * W_HEAD, W2}, -0.1f);
        add(t + ".ffn_gate.weight", {W2, W_FF}, -0.1f);
        add(t + ".ffn_up.weight", {W2, W_FF}, -0.1f);
        add(t + ".ffn_down.weight", {W_FF, W2}, -0.1f);
    }
    for (int il = 0; il < 2; ++il) {
        const std::string u = w + ".up.blk." + std::to_string(il);
        add(u + ".conv.weight", {2, C1, C1}, -0.1f);
        add(u + ".conv.bias", {C1}, 0.0f);
        add(u + ".dwconv.weight", {7, 1, C1}, -0.1f);
        add(u + ".dwconv.bias", {C1}, 0.0f);
        add(u + ".norm.weight", {C1}, 1.0f);
        add(u + ".norm.bias", {C1}, 0.0f);
        add(u + ".pw1.weight", {C1, 4 * C1}, -0.1f);
        add(u + ".pw1.bias", {4 * C1}, 0.0f);
        add(u + ".pw2.weight", {4 * C1, C1}, -0.1f);
        add(u + ".pw2.bias", {C1}, 0.0f);
        add(u + ".gamma", {C1}, 0.1f);
    }
    add(w + ".dac.entry.weight", {7, C1, D0}, -0.1f);
    add(w + ".dac.entry.bias", {D0}, 0.0f);
    const int strides[] = {8, 5, 4, 3};
    int d = D0;
    for (int il = 0; il < 4; ++il) {
        const std::string b = w + ".dac.blk." + std::to_string(il);
        add(b + ".snake.alpha", {d}, 1.0f);
        add(b + ".snake.beta", {d}, 1.0f);
        add(b + ".conv.weight", {2 * strides[il], d / 2, d}, -0.1f);
        add(b + ".conv.bias", {d / 2}, 0.0f);
        d /= 2;
        for (int ir = 0; ir < 3; ++ir) {
            const std::string r = b + ".res." + std::to_string(ir);
            add(r + ".act1.alpha", {d}, 1.0f);
            add(r + ".act1.beta", {d}, 1.0f);
            add(r + ".conv1.weight", {7, d, d}, -0.1f);
            add(r + ".conv1.bias", {d}, 0.0f);
            add(r + ".act2.alpha", {d}, 1.0f);
            add(r + ".act2.beta", {d}, 1.0f);
            add(r + ".conv2.weight", {1, d, d}, -0.1f);
            add(r + ".conv2.bias", {d}, 0.0f);
        }
    }
    add(w + ".dac.post_snake.alpha", {d}, 1.0f);
    add(w + ".dac.post_snake.beta", {d}, 1.0f);
    add(w + ".dac.post_conv.weight", {7, d, 1}, -0.1f);
    add(w + ".dac.post_conv.bias", {1}, 0.0f);
    if (speaker_encoder) {
        constexpr int MEL = 16, SC = 16, ATT = 8;
        gguf_set_val_bool(g, "clip.has_audio_encoder", true);
        gguf_set_val_str(g, "clip.audio.projector_type", "qwen3tts_spkenc");
        gguf_set_val_u32(g, "clip.audio.projection_dim", EMBD);
        gguf_set_val_u32(g, "clip.audio.num_mel_bins", MEL);
        gguf_set_val_u32(g, "clip.audio.block_count", 3);
        gguf_set_val_u32(g, "clip.audio.embedding_length", 3 * SC);
        gguf_set_val_u32(g, "clip.audio.attention.head_count", 1);
        gguf_set_val_u32(g, "clip.audio.feed_forward_length", 3 * SC);
        gguf_set_val_f32(g, "clip.audio.attention.layer_norm_epsilon", 1e-5f);
        add("a.conv1d.0.weight", {5, MEL, SC}, -0.1f);
        add("a.conv1d.0.bias", {SC}, 0.0f);
        for (int b = 1; b <= 3; ++b) {
            const std::string q = "a.blk." + std::to_string(b);
            for (int x = 0; x < 7; ++x) {
                add(q + ".res2." + std::to_string(x) + ".weight", {3, SC / 8, SC / 8}, -0.1f);
                add(q + ".res2." + std::to_string(x) + ".bias", {SC / 8}, 0.0f);
            }
            add(q + ".se_conv1.weight", {1, SC, SC / 2}, -0.1f);
            add(q + ".se_conv1.bias", {SC / 2}, 0.0f);
            add(q + ".se_conv2.weight", {1, SC / 2, SC}, -0.1f);
            add(q + ".se_conv2.bias", {SC}, 0.0f);
            add(q + ".conv_pw1.weight", {1, SC, SC}, -0.1f);
            add(q + ".conv_pw1.bias", {SC}, 0.0f);
            add(q + ".conv_pw2.weight", {1, SC, SC}, -0.1f);
            add(q + ".conv_pw2.bias", {SC}, 0.0f);
        }
        add("a.conv_out.weight", {1, 3 * SC, 3 * SC}, -0.1f);
        add("a.conv_out.bias", {3 * SC}, 0.0f);
        add("a.asp_tdnn.weight", {1, 9 * SC, ATT}, -0.1f);
        add("a.asp_tdnn.bias", {ATT}, 0.0f);
        add("a.asp_attn.weight", {1, ATT, 3 * SC}, -0.1f);
        add("a.asp_attn.bias", {3 * SC}, 0.0f);
        add("mm.a.fc.weight", {1, 6 * SC, EMBD}, -0.1f);
        add("mm.a.fc.bias", {EMBD}, 0.0f);
    }
    if (reference_encoder) {
        constexpr int C0 = 4, RD = 32, RQ = 8, R_FF = 64;
        // the waveform's convolutions as ggml lays them out: [kernel, in, out]
        add("a.seanet.conv_in.weight", {7, 1, C0}, -0.3f);
        add("a.seanet.conv_in.bias", {C0}, 0.0f);
        const int ratios[] = {4, 5, 6, 8};
        int c = C0;
        for (int s = 0; s < 4; ++s) {
            const std::string q = "a.seanet.blk." + std::to_string(s);
            add(q + ".res_conv1.weight", {3, c, c / 2}, -0.3f);
            add(q + ".res_conv1.bias", {c / 2}, 0.0f);
            add(q + ".res_conv2.weight", {1, c / 2, c}, -0.3f);
            add(q + ".res_conv2.bias", {c}, 0.0f);
            add(q + ".scale_conv.weight", {2 * ratios[s], c, 2 * c}, -0.3f);
            add(q + ".scale_conv.bias", {2 * c}, 0.0f);
            c *= 2;
        }
        add("a.seanet.conv_out.weight", {3, c, RD}, -0.3f);
        add("a.seanet.conv_out.bias", {RD}, 0.0f);
        const std::string e = "a.gen.enc.tfm.blk.0";
        add(e + ".ln1.weight", {RD}, 1.0f);
        add(e + ".ln1.bias", {RD}, 0.0f);
        add(e + ".attn_q.weight", {RD, RD}, -0.1f);
        add(e + ".attn_k.weight", {RD, RD}, -0.1f);
        add(e + ".attn_v.weight", {RD, RD}, -0.1f);
        add(e + ".attn_out.weight", {RD, RD}, -0.1f);
        add(e + ".ls1.weight", {RD}, 0.1f);
        add(e + ".ln2.weight", {RD}, 1.0f);
        add(e + ".ln2.bias", {RD}, 0.0f);
        add(e + ".ffn_up.weight", {RD, R_FF}, -0.1f);
        add(e + ".ffn_down.weight", {R_FF, RD}, -0.1f);
        add(e + ".ls2.weight", {RD}, 0.1f);
        add("a.downsample.conv.weight", {4, RD, RD}, -0.3f);
        // the RVQ: codes index the backbone's codec rows (codebook 0) and the code predictor's tables
        add("a.gen.enc.quant.first.in_proj.weight", {RD, RQ}, -0.3f);
        add("a.gen.enc.quant.first.codebook.weight", {RQ, K}, -1.0f);
        add("a.gen.enc.quant.rest.in_proj.weight", {RD, RQ}, -0.3f);
        add("a.gen.enc.quant.rest.codebook.weight", {RQ, K, N_AC}, -1.0f);
    }
    const bool ok = write_gguf_whole(g, path);
    gguf_free(g);
    ggml_free(ctx);
    return ok ? path : std::string();
}

// The pair of a random LFM3-Audio (llama.cpp's lfm3 / lfm3a_gen), in the layout of CI's real 2B pair,
// read from its GGUFs. The backbone mixes LFM3's three layer kinds -- a short convolution, a sliding
// window attention and a full attention layer, each attention with a per-head sigmoid gate, q/k norm
// and sandwich norms -- over the GPT-2 bytes and the control tokens the pipeline looks up by text. Its
// "tts" template is this project's own, in the shape of the real one: a system turn naming the
// language and the voice (female or male, the only two llama.cpp knows for this model), the text as
// the user turn, and the assistant turn opened with <|audio_start|>, which puts the pipeline in audio.
// chat_templates: the default chat template and the "asr" one as well, as the real file has them. The
// default is a plain ChatML one marked with <additional_tools> in a comment, the text llama.cpp
// recognises an LFM3 template by (is_lfm3_template: it then builds the transcription prompt as
// "Perform ASR[ in <language>]." in the system turn); the "asr" one is the real one's, the prompt of
// live transcription.
//
// With `d1_decision` it is a decision model of type lfm3-d1 instead, without causal masking (llama.cpp gives such an
// LFM3 no memory and evaluates the prompt in one batch, the only case in which the attention scopes of a packed
// decision set reach the mask), and a "systemone" template in D1's layout -- the head
// "<|startoftext|><|im_start|>user\n", the state and "QUESTION:\n" when there is one, the question and its options
// -- which upstream splits into the shared head and one span per question. Two layers: a sliding-window one, which
// LFM3 requires and keeps causal (LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY), then a full-attention one, the scoped one. The
// full one is the last: the state's tokens see every question there, and through a later layer a question would
// see another one in them.
inline std::string write_tiny_lfm3_gguf(const std::string &prefix = "jllama-lfm3", bool tts_template = true,
                                        bool chat_templates = false, bool d1_decision = false) {
    constexpr int EMBD = 32, N_HEAD = 2, HEAD = 16, FF = 64, L_CACHE = 3;
    const int n_layer = d1_decision ? 2 : 3;
    static std::atomic<int> counter{0};
    static const unsigned run_id = std::random_device{}();
    const std::string path = (jllama_test::test_temp_directory() /
                              (prefix + "-" + std::to_string(run_id) + "-" + std::to_string(counter++) + ".gguf"))
                                 .string();
    std::mt19937 rng(59);
    gguf_context *g = gguf_init_empty();
    const std::string a = "lfm3";
    gguf_set_val_str(g, "general.architecture", a.c_str());
    gguf_set_val_u32(g, (a + ".block_count").c_str(), static_cast<uint32_t>(n_layer));
    gguf_set_val_u32(g, (a + ".context_length").c_str(), 4096);
    gguf_set_val_u32(g, (a + ".embedding_length").c_str(), EMBD);
    gguf_set_val_u32(g, (a + ".feed_forward_length").c_str(), FF);
    gguf_set_val_u32(g, (a + ".attention.head_count").c_str(), N_HEAD);
    const int32_t kv3[3] = {0, 1, 1}; // 0: the short convolution
    const int32_t kv2[2] = {1, 1};
    const int32_t *kv = d1_decision ? kv2 : kv3;
    gguf_set_arr_data(g, (a + ".attention.head_count_kv").c_str(), GGUF_TYPE_INT32, kv, n_layer);
    const bool swa3[3] = {false, true, false};
    const bool swa2[2] = {true, false};
    gguf_set_arr_data(g, (a + ".attention.sliding_window_pattern").c_str(), GGUF_TYPE_BOOL, d1_decision ? swa2 : swa3,
                      n_layer);
    gguf_set_val_u32(g, (a + ".attention.sliding_window").c_str(), 64);
    gguf_set_val_f32(g, (a + ".rope.freq_base").c_str(), 1000000.0f);
    gguf_set_val_f32(g, (a + ".rope.freq_base_swa").c_str(), 10000.0f);
    gguf_set_val_f32(g, (a + ".attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
    gguf_set_val_u32(g, (a + ".attention.key_length").c_str(), HEAD);
    gguf_set_val_u32(g, (a + ".attention.value_length").c_str(), HEAD);
    gguf_set_val_u32(g, (a + ".rope.dimension_count").c_str(), HEAD);
    gguf_set_val_u32(g, (a + ".shortconv.l_cache").c_str(), L_CACHE);

    std::vector<std::string> tokens = byte_tokens();
    std::vector<int32_t> types(tokens.size(), 1);
    const std::vector<std::string> control = {"<|pad|>",         "<|startoftext|>", "<|endoftext|>",
                                              "<|im_start|>",    "<|im_end|>",      "<|text_end|>",
                                              "<|audio_start|>", "<|mixed_start|>", "<|mixed_end|>"};
    const int first_control = static_cast<int>(tokens.size());
    for (const std::string &t : control) {
        tokens.push_back(t);
        types.push_back(3);
    }
    std::vector<const char *> merges = {"Ġ Ġ"};
    if (d1_decision) {
        // since b13376 (#33987) the decision context reads the labels of its yes/no questions at load and refuses a
        // model whose "yes" or "no" is no single token
        for (const char *t : {"ye", "yes", "no"}) {
            tokens.push_back(t);
            types.push_back(1);
        }
        for (const char *m : {"y e", "ye s", "n o"}) {
            merges.push_back(m);
        }
    }
    const int n_vocab = static_cast<int>(tokens.size());
    std::vector<const char *> token_ptrs;
    for (const std::string &t : tokens) {
        token_ptrs.push_back(t.c_str());
    }
    gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(g, "tokenizer.ggml.pre", "lfm2");
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", token_ptrs.data(), token_ptrs.size());
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_arr_str(g, "tokenizer.ggml.merges", merges.data(), merges.size());
    gguf_set_val_u32(g, "tokenizer.ggml.padding_token_id", static_cast<uint32_t>(first_control));
    gguf_set_val_u32(g, "tokenizer.ggml.bos_token_id", static_cast<uint32_t>(first_control + 1));
    gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", static_cast<uint32_t>(first_control + 4));
    gguf_set_val_bool(g, "tokenizer.ggml.add_bos_token", false);
    gguf_set_val_bool(g, "tokenizer.ggml.add_eos_token", false);
    if (d1_decision) {
        gguf_set_val_bool(g, (a + ".attention.causal").c_str(), false);
        gguf_set_val_str(g, (a + ".decision.type").c_str(), "lfm3-d1");
        gguf_set_val_str(g, "tokenizer.chat_template.systemone",
                         "<|startoftext|><|im_start|>user\n"
                         "{% if state is not none %}{{ state }}\nQUESTION:\n{% endif %}"
                         "{{ instructions }}\n"
                         "{% for o in options %}{{ o.label }}: {{ o.key }}\n{% endfor %}"
                         // a newline as an expression: Jinja drops the one the template ends with, and the
                         // decision context finds the assistant header with its newline at load (b13376)
                         "<|im_end|>\n<|im_start|>assistant{{ '\\n' }}");
    }
    if (tts_template) {
        gguf_set_val_str(
            g, "tokenizer.chat_template.tts",
            "{%- set names = {'en': 'English', 'de': 'German'} -%}"
            "{%- set code = (language | lower) if language else 'en' -%}"
            "{%- set lang = names[code] if code in names else language -%}"
            "{%- set v = (voice | lower) if voice and (voice | lower) in ['female', 'male'] else 'female' -%}"
            "{{- bos_token -}}"
            "{{- '<|im_start|>system\\nSpeak ' + lang + ' with a ' + v + ' voice.<|im_end|>\\n' -}}"
            "{{- '<|im_start|>user\\n' + messages[0]['content'] + '<|im_end|>\\n' -}}"
            "{{- '<|im_start|>assistant\\n<|audio_start|>' -}}");
        if (!chat_templates) {
            const char *template_names[] = {"tts"};
            gguf_set_arr_str(g, "tokenizer.chat_templates", template_names, 1);
        }
    }
    if (chat_templates) {
        gguf_set_val_str(g, "tokenizer.chat_template",
                         "{#- an LFM3 template: <additional_tools> -#}{{- bos_token -}}"
                         "{%- for m in messages -%}"
                         "{{- '<|im_start|>' + m['role'] + '\\n' + m['content'] + '<|im_end|>\\n' -}}"
                         "{%- endfor -%}"
                         "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' -}}{%- endif -%}");
        gguf_set_val_str(g, "tokenizer.chat_template.asr",
                         "{{- bos_token -}}{{- '<|im_start|>system\\nPerform live ASR.<|im_end|>\\n' -}}"
                         "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' -}}{%- endif -%}");
        if (tts_template) {
            const char *template_names[] = {"tts", "asr"};
            gguf_set_arr_str(g, "tokenizer.chat_templates", template_names, 2);
        } else {
            const char *template_names[] = {"asr"};
            gguf_set_arr_str(g, "tokenizer.chat_templates", template_names, 1);
        }
    }

    ggml_init_params ip = {16u * 1024 * 1024, nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    add_random_tensor(g, ctx, rng, "token_embd.weight", {EMBD, n_vocab}, 0.1f);
    add_random_tensor(g, ctx, rng, "output_norm.weight", {EMBD}, 1.0f);
    add_random_tensor(g, ctx, rng, "rope_freqs.weight", {HEAD / 2}, 1.0f);
    for (int il = 0; il < n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        for (const char *n : {"attn_norm", "ffn_norm", "post_attention_norm", "post_ffw_norm"}) {
            add_random_tensor(g, ctx, rng, p + n + ".weight", {EMBD}, 1.0f);
        }
        add_random_tensor(g, ctx, rng, p + "ffn_gate.weight", {EMBD, FF}, 0.1f);
        add_random_tensor(g, ctx, rng, p + "ffn_up.weight", {EMBD, FF}, 0.1f);
        add_random_tensor(g, ctx, rng, p + "ffn_down.weight", {FF, EMBD}, 0.1f);
        if (kv[il] == 0) {
            add_random_tensor(g, ctx, rng, p + "shortconv.conv.weight", {L_CACHE, EMBD}, 0.1f);
            add_random_tensor(g, ctx, rng, p + "shortconv.in_proj.weight", {EMBD, 3 * EMBD}, 0.1f);
            add_random_tensor(g, ctx, rng, p + "shortconv.out_proj.weight", {EMBD, EMBD}, 0.1f);
        } else {
            add_random_tensor(g, ctx, rng, p + "attn_q.weight", {EMBD, N_HEAD * HEAD}, 0.1f);
            add_random_tensor(g, ctx, rng, p + "attn_k.weight", {EMBD, HEAD}, 0.1f);
            add_random_tensor(g, ctx, rng, p + "attn_v.weight", {EMBD, HEAD}, 0.1f);
            add_random_tensor(g, ctx, rng, p + "attn_output.weight", {N_HEAD * HEAD, EMBD}, 0.1f);
            add_random_tensor(g, ctx, rng, p + "attn_q_norm.weight", {HEAD}, 1.0f);
            add_random_tensor(g, ctx, rng, p + "attn_k_norm.weight", {HEAD}, 1.0f);
            add_random_tensor(g, ctx, rng, p + "attn_gate.weight", {EMBD, N_HEAD}, 0.1f);
        }
    }
    const bool ok = write_gguf_whole(g, path);
    gguf_free(g);
    ggml_free(ctx);
    return ok ? path : std::string();
}

// The mmproj of the backbone above (lfm3a_gen): the depthformer (one gated attention layer over the 12
// codebook positions llama.cpp fixes, a code vocabulary of 16 codes plus the end of audio) and the
// codec decoder at what llama.cpp fixes -- 8 layers, the 30-frame window, six STFT frames a codec frame
// and 1282 polar rows for its 1280-point STFT, so 1920 samples a frame at 24 kHz. The decoder is 512
// wide: llama.cpp sizes the state of its convolution layers from that constant, not from the tensors.
// Its layers alternate the short convolution and the gated attention, as both kinds occur in the
// real one. eos_scale: the end-of-audio row of the tied code head (see below).
//
// audio_encoder: the audio input half as well (lfm3a, the real file holds both): a downsampler of
// three stride-2 convolutions over time and mel bins (8x each way) with LFM3A_CH channels, a stack of
// two layers -- a short convolution and an attention layer with q/k norms and a sliding window of
// LFM3A_WINDOW positions, the two kinds the real 17 layers mix -- and the LayerNorm-GELU projector
// to the backbone's width. 16 mel bins (the real 128), from 16 kHz audio with a 160-sample hop.
constexpr int LFM3A_MEL = 16, LFM3A_CH = 4, LFM3A_EMBD = 16, LFM3A_WINDOW = 4;
// audio_temp: the projector's default temperature of the audio codes (clip.gen.audio.sampling.temp, the
// real one's 1.0), which a caller that names none -- the realtime conversation -- samples with.
//
// vision_encoder: the vision half as well (lfm3vl, LFM3-Omni's): the patchifier of two kernels (a still
// image fills both temporal slices, video frames are merged in pairs), the embedding norm, a short 2D
// convolution layer and an attention layer with q/k norms and fewer key heads (the two kinds the real
// encoder mixes), the projector's input LayerNorm and the GELU MLP over 2x2 merged patches. Patches of
// LFM3VL_PATCH pixels, so an image of 32x32 is 16 patches and 4 embeddings; images between
// LFM3VL_MIN_PIXELS and LFM3VL_MAX_PIXELS. With audio_encoder too, a video's soundtrack is heard
// (llama.cpp's LFM3-Omni video template, MTMD_VIDEO_TEMPLATE_LFM3_OMNI). speech_generator false leaves the
// speech half out (a projector that only sees or hears, for the tensor sweep).
constexpr int LFM3VL_PATCH = 8, LFM3VL_MIN_PIXELS = 4 * 256, LFM3VL_MAX_PIXELS = 16 * 256;
inline std::string write_tiny_lfm3_mmproj_gguf(const std::string &prefix = "jllama-lfm3-mmproj", float eos_scale = 0.0f,
                                               bool audio_encoder = false, float audio_temp = 1.0f,
                                               bool vision_encoder = false, bool speech_generator = true) {
    constexpr int EMBD = 32, CP = 16, CP_HEAD = 8, N_CB = 12, V = 17, QO = 16, DEC = 512, D_HEAD = 8, DEC_FF = 32;
    static std::atomic<int> counter{0};
    static const unsigned run_id = std::random_device{}();
    const std::string path = (jllama_test::test_temp_directory() /
                              (prefix + "-" + std::to_string(run_id) + "-" + std::to_string(counter++) + ".gguf"))
                                 .string();
    std::mt19937 rng(61);
    gguf_context *g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "clip");
    if (speech_generator) {
        gguf_set_val_bool(g, "clip.has_gen_audio_encoder", true);
        gguf_set_val_str(g, "clip.gen.audio.projector_type", "lfm3a_gen");
        gguf_set_val_u32(g, "clip.gen.audio.projection_dim", EMBD);
        gguf_set_val_u32(g, "clip.gen.audio.embedding_length", CP);
        gguf_set_val_u32(g, "clip.gen.audio.feed_forward_length", 32);
        gguf_set_val_u32(g, "clip.gen.audio.block_count", 1);
        gguf_set_val_u32(g, "clip.gen.audio.attention.head_count", 2);
        gguf_set_val_u32(g, "clip.gen.audio.attention.head_count_kv", 1);
        gguf_set_val_f32(g, "clip.gen.audio.attention.layer_norm_epsilon", 1e-5f);
        gguf_set_val_f32(g, "clip.gen.audio.sampling.temp", audio_temp);
        gguf_set_val_i32(g, "clip.gen.audio.sampling.top_k", 128);
        gguf_set_val_f32(g, "clip.gen.audio.sampling.penalty_repeat", 1.1f);
        gguf_set_val_i32(g, "clip.gen.audio.sampling.penalty_last_n", 4096);
    }
    if (audio_encoder) {
        gguf_set_val_bool(g, "clip.has_audio_encoder", true);
        gguf_set_val_str(g, "clip.audio.projector_type", "lfm3a");
        gguf_set_val_u32(g, "clip.audio.projection_dim", EMBD);
        gguf_set_val_u32(g, "clip.audio.embedding_length", LFM3A_EMBD);
        gguf_set_val_u32(g, "clip.audio.feed_forward_length", 32);
        gguf_set_val_u32(g, "clip.audio.block_count", 2);
        gguf_set_val_u32(g, "clip.audio.attention.head_count", 2);
        gguf_set_val_u32(g, "clip.audio.attention.head_count_kv", 1);
        gguf_set_val_f32(g, "clip.audio.attention.layer_norm_epsilon", 1e-5f);
        gguf_set_val_u32(g, "clip.audio.num_mel_bins", LFM3A_MEL);
        gguf_set_val_u32(g, "clip.audio.window_size", LFM3A_WINDOW);
    }

    ggml_init_params ip = {64u * 1024 * 1024, nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    // value < 0: noise of that magnitude (weights); otherwise every element is value (norms, biases)
    auto add = [&](const std::string &name, std::vector<int64_t> ne, float value) {
        ggml_tensor *t = ggml_new_tensor(ctx, GGML_TYPE_F32, static_cast<int>(ne.size()), ne.data());
        portable_normal dist(0.0f, value < 0 ? -value : 0.0f);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            ((float *)t->data)[i] = value < 0 ? dist(rng) : value;
        }
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(g, t);
        return t;
    };
    if (speech_generator) {
        // the depthformer; its head is tied to the code embedding
        ggml_tensor *embd = add("a.gen.code.embd.weight", {CP, V, N_CB}, -0.1f);
        // the end-of-audio row of every codebook is eos_scale in every element: 0 gives it the logit 0,
        // which greedy decoding never picks over 16 random codes; a large value wins in every codebook
        // whose normed hidden state sums positive, which with 12 codebooks is all but certain
        for (int cb = 0; cb < N_CB; ++cb) {
            for (int i = 0; i < CP; ++i) {
                // eos_scale < 0: the row is eos_scale in the first element only, which the input bias below
                // keeps positive after every norm, so the end of audio never wins (a sign the random weights
                // cannot flip, unlike a row of one value over a normed random vector)
                ((float *)embd->data)[(static_cast<int64_t>(cb) * V + (V - 1)) * CP + i] =
                    eos_scale < 0 && i > 0 ? 0.0f : eos_scale;
            }
        }
        add("a.gen.code.head_norm.weight", {CP, N_CB}, 1.0f);
        add("a.gen.code.mask_embd", {CP}, 0.0f);
        add("a.gen.code.out_embd.weight", {EMBD, N_CB * V}, -0.1f);
        add("a.gen.code.output_norm.weight", {CP}, 1.0f);
        add("a.gen.code.proj_in.weight", {EMBD, N_CB * CP}, -0.1f);
        ggml_tensor *proj_in_bias = add("a.gen.code.proj_in.bias", {N_CB * CP}, 0.0f);
        if (eos_scale < 0) {
            for (int cb = 0; cb < N_CB; ++cb) {
                ((float *)proj_in_bias->data)[cb * CP] = 50.0f; // dominates the first element of every codebook input
            }
        }
        const std::string c = "a.gen.code.blk.0";
        add(c + ".ln1.weight", {CP}, 1.0f);
        add(c + ".ln2.weight", {CP}, 1.0f);
        add(c + ".attn_q.weight", {CP, 2 * CP_HEAD}, -0.1f);
        add(c + ".attn_k.weight", {CP, CP_HEAD}, -0.1f);
        add(c + ".attn_v.weight", {CP, CP_HEAD}, -0.1f);
        add(c + ".attn_out.weight", {2 * CP_HEAD, CP}, -0.1f);
        add(c + ".attn_q_norm.weight", {CP_HEAD}, 1.0f);
        add(c + ".attn_k_norm.weight", {CP_HEAD}, 1.0f);
        add(c + ".attn_gate.weight", {CP, 2}, -0.1f);
        add(c + ".ffn_gate.weight", {CP, 32}, -0.1f);
        add(c + ".ffn_up.weight", {CP, 32}, -0.1f);
        add(c + ".ffn_down.weight", {32, CP}, -0.1f);

        // the codec decoder: FSQ levels (4 per code), one projection over all codebooks, the LFM layers
        const std::string w = "a.gen.wav";
        add(w + ".quant.first.codebook.weight", {4, V - 1}, -0.5f);
        add(w + ".quant.first.out_proj.weight", {4 * N_CB, QO}, -0.1f);
        add(w + ".quant.first.out_proj.bias", {QO}, 0.0f);
        add(w + ".tfm.in_proj.weight", {QO, DEC}, -0.1f);
        add(w + ".tfm.in_proj.bias", {DEC}, 0.0f);
        add(w + ".tfm.out_proj.weight", {DEC, 1282}, -0.01f);
        add(w + ".tfm.out_proj.bias", {1282}, 0.0f);
        add(w + ".tfm.output_norm.weight", {DEC}, 1.0f);
        for (int il = 0; il < 8; ++il) {
            const std::string t = w + ".tfm.blk." + std::to_string(il);
            for (const char *n : {"ln1", "attn_post_norm", "ln2", "ffn_post_norm"}) {
                add(t + "." + n + ".weight", {DEC}, 1.0f);
            }
            add(t + ".ffn_gate.weight", {DEC, DEC_FF}, -0.05f);
            add(t + ".ffn_up.weight", {DEC, DEC_FF}, -0.05f);
            add(t + ".ffn_down.weight", {DEC_FF, DEC}, -0.05f);
            if (il % 2 == 0) {
                add(t + ".conv_pw1.weight", {DEC, 3 * DEC}, -0.05f);
                add(t + ".conv_dw.weight", {7, DEC}, -0.1f);
                add(t + ".conv_pw2.weight", {DEC, DEC}, -0.05f);
            } else {
                add(t + ".attn_q.weight", {DEC, 2 * D_HEAD}, -0.05f);
                add(t + ".attn_k.weight", {DEC, D_HEAD}, -0.05f);
                add(t + ".attn_v.weight", {DEC, D_HEAD}, -0.05f);
                add(t + ".attn_out.weight", {2 * D_HEAD, DEC}, -0.05f);
                add(t + ".attn_q_norm.weight", {D_HEAD}, 1.0f);
                add(t + ".attn_k_norm.weight", {D_HEAD}, 1.0f);
                add(t + ".attn_gate.weight", {DEC, 2}, -0.05f);
            }
        }
    }
    if (audio_encoder) {
        constexpr int E = LFM3A_EMBD, D_A = 8, FF_A = 32;
        // the downsampler: a full 3x3 convolution from the one input channel, then twice a depthwise
        // 3x3 and a pointwise 1x1 (tensor indices 0, 2+3, 5+6 as the converter writes them)
        add("a.conv1d.0.weight", {3, 3, 1, LFM3A_CH}, -0.3f);
        add("a.conv1d.0.bias", {1, 1, LFM3A_CH}, 0.0f);
        for (int i : {2, 5}) {
            add("a.conv1d." + std::to_string(i) + ".weight", {3, 3, 1, LFM3A_CH}, -0.3f);
            add("a.conv1d." + std::to_string(i) + ".bias", {1, 1, LFM3A_CH}, 0.0f);
            add("a.conv1d." + std::to_string(i + 1) + ".weight", {1, 1, LFM3A_CH, LFM3A_CH}, -0.3f);
            add("a.conv1d." + std::to_string(i + 1) + ".bias", {1, 1, LFM3A_CH}, 0.0f);
        }
        add("a.pre_encode.out.weight", {LFM3A_CH * LFM3A_MEL / 8, E}, -0.3f);
        add("a.pre_encode.out.bias", {E}, 0.0f);
        for (int il = 0; il < 2; ++il) {
            const std::string b = "a.blk." + std::to_string(il);
            add(b + ".ln1.weight", {E}, 1.0f);
            add(b + ".ln2.weight", {E}, 1.0f);
            add(b + ".ffn_gate.weight", {E, FF_A}, -0.2f);
            add(b + ".ffn_up.weight", {E, FF_A}, -0.2f);
            add(b + ".ffn_down.weight", {FF_A, E}, -0.2f);
            if (il == 0) {
                add(b + ".conv_pw1.weight", {E, 3 * E}, -0.2f);
                add(b + ".conv_dw.weight", {3, E}, -0.3f);
                add(b + ".conv_pw2.weight", {E, E}, -0.2f);
            } else {
                add(b + ".attn_q.weight", {E, E}, -0.2f);
                add(b + ".attn_k.weight", {E, D_A}, -0.2f);
                add(b + ".attn_v.weight", {E, D_A}, -0.2f);
                add(b + ".attn_out.weight", {E, E}, -0.2f);
                add(b + ".attn_q_norm.weight", {D_A}, 1.0f);
                add(b + ".attn_k_norm.weight", {D_A}, 1.0f);
            }
        }
        add("a.post_ln.weight", {E}, 1.0f);
        add("mm.a.mlp.0.weight", {E}, 1.0f);
        add("mm.a.mlp.0.bias", {E}, 0.0f);
        add("mm.a.mlp.1.weight", {E, EMBD}, -0.3f);
        add("mm.a.mlp.1.bias", {EMBD}, 0.0f);
        add("mm.a.mlp.3.weight", {EMBD, EMBD}, -0.3f);
        add("mm.a.mlp.3.bias", {EMBD}, 0.0f);
    }
    if (vision_encoder) {
        constexpr int V_EMBD = 16, V_HEAD = 2, V_HEAD_KV = 1, V_D_HEAD = V_EMBD / V_HEAD, V_FF = 32, HIDDEN = 32;
        gguf_set_val_bool(g, "clip.has_vision_encoder", true);
        gguf_set_val_str(g, "clip.vision.projector_type", "lfm3vl");
        gguf_set_val_bool(g, "clip.use_silu", true);
        gguf_set_val_u32(g, "clip.vision.image_size", 32);
        gguf_set_val_u32(g, "clip.vision.patch_size", LFM3VL_PATCH);
        gguf_set_val_u32(g, "clip.vision.embedding_length", V_EMBD);
        gguf_set_val_u32(g, "clip.vision.feed_forward_length", V_FF);
        gguf_set_val_u32(g, "clip.vision.block_count", 2);
        gguf_set_val_u32(g, "clip.vision.projection_dim", EMBD);
        gguf_set_val_u32(g, "clip.vision.attention.head_count", V_HEAD);
        gguf_set_val_u32(g, "clip.vision.attention.head_count_kv", V_HEAD_KV);
        gguf_set_val_f32(g, "clip.vision.attention.layer_norm_epsilon", 1e-6f);
        gguf_set_val_str(g, "clip.vision.image_resize_algo", "bilinear");
        gguf_set_val_u32(g, "clip.vision.spatial_merge_size", 2);
        gguf_set_val_u32(g, "clip.vision.image_min_pixels", LFM3VL_MIN_PIXELS);
        gguf_set_val_u32(g, "clip.vision.image_max_pixels", LFM3VL_MAX_PIXELS);
        const float mean_std[] = {0.5f, 0.5f, 0.5f};
        gguf_set_arr_data(g, "clip.vision.image_mean", GGUF_TYPE_FLOAT32, mean_std, 3);
        gguf_set_arr_data(g, "clip.vision.image_std", GGUF_TYPE_FLOAT32, mean_std, 3);
        add("v.patch_embd.weight", {LFM3VL_PATCH, LFM3VL_PATCH, 3, V_EMBD}, -0.1f);
        add("v.patch_embd.weight.1", {LFM3VL_PATCH, LFM3VL_PATCH, 3, V_EMBD}, -0.1f);
        add("v.embedding_norm.weight", {V_EMBD}, 1.0f);
        for (int il = 0; il < 2; ++il) {
            const std::string b = "v.blk." + std::to_string(il) + ".";
            add(b + "ln1.weight", {V_EMBD}, 1.0f);
            add(b + "ln2.weight", {V_EMBD}, 1.0f);
            add(b + "ffn_gate.weight", {V_EMBD, V_FF}, -0.2f);
            add(b + "ffn_up.weight", {V_EMBD, V_FF}, -0.2f);
            add(b + "ffn_down.weight", {V_FF, V_EMBD}, -0.2f);
            if (il == 0) {
                add(b + "conv2d_in_proj.weight", {V_EMBD, 3 * V_EMBD}, -0.2f);
                add(b + "conv2d_spatial.weight", {3, 3, 1, V_EMBD}, -0.3f);
                add(b + "conv2d_out_proj.weight", {V_EMBD, V_EMBD}, -0.2f);
            } else {
                add(b + "attn_q.weight", {V_EMBD, V_HEAD * V_D_HEAD}, -0.2f);
                add(b + "attn_k.weight", {V_EMBD, V_HEAD_KV * V_D_HEAD}, -0.2f);
                add(b + "attn_v.weight", {V_EMBD, V_HEAD_KV * V_D_HEAD}, -0.2f);
                add(b + "attn_out.weight", {V_HEAD * V_D_HEAD, V_EMBD}, -0.2f);
                add(b + "attn_q_norm.weight", {V_D_HEAD}, 1.0f);
                add(b + "attn_k_norm.weight", {V_D_HEAD}, 1.0f);
            }
        }
        add("mm.input_norm.weight", {V_EMBD}, 1.0f);
        add("mm.input_norm.bias", {V_EMBD}, 0.0f);
        add("mm.0.weight", {4 * V_EMBD, HIDDEN}, -0.2f);
        add("mm.0.bias", {HIDDEN}, 0.0f);
        add("mm.2.weight", {HIDDEN, EMBD}, -0.2f);
        add("mm.2.bias", {EMBD}, 0.0f);
    }
    const bool ok = write_gguf_whole(g, path);
    gguf_free(g);
    ggml_free(ctx);
    return ok ? path : std::string();
}

// tiny-voca's 76 symbols, in the order of the real vocabulary: four specials, <unk>, punctuation, the IPA
// consonants and vowels of the model.
inline std::vector<std::string> tiny_voca_tokens() {
    return {"<pad>",
            "<bos>",
            "<eos>",
            "<sp>",
            "<unk>",
            ",",
            ".",
            "?",
            "!",
            ";",
            ":",
            "\"",
            "'",
            "(",
            ")",
            "\xE2\x80\x94",
            "\xE2\x80\xA6",
            "p",
            "b",
            "t",
            "d",
            "k",
            "\xC9\xA1",
            "f",
            "v",
            "\xCE\xB8",
            "\xC3\xB0",
            "s",
            "z",
            "\xCA\x83",
            "\xCA\x92",
            "h",
            "m",
            "n",
            "\xC5\x8B",
            "l",
            "\xC9\xB9",
            "j",
            "w",
            "t\xCA\x83",
            "d\xCA\x92",
            "\xC9\xBE",
            "\xCA\x94",
            "\xC9\x99",
            "\xC9\x90",
            "\xC9\x9A",
            "\xE1\xB5\xBB",
            "\xC9\xAA",
            "i",
            "i\xCB\x90",
            "\xC9\x9B",
            "\xC3\xA6",
            "\xCA\x8C",
            "\xC9\x91\xCB\x90",
            "\xC9\x94",
            "\xC9\x94\xCB\x90",
            "\xCA\x8A",
            "u\xCB\x90",
            "\xC9\x9C\xCB\x90",
            "e\xC9\xAA",
            "a\xC9\xAA",
            "\xC9\x94\xC9\xAA",
            "o\xCA\x8A",
            "a\xCA\x8A",
            "i\xC9\x99",
            "o\xCB\x90",
            "\xC9\x91\xCB\x90\xC9\xB9",
            "\xC9\x94\xCB\x90\xC9\xB9",
            "o\xCB\x90\xC9\xB9",
            "\xC9\xAA\xC9\xB9",
            "\xC9\x9B\xC9\xB9",
            "\xCA\x8A\xC9\xB9",
            "a\xC9\xAA\xC9\x9A",
            "a\xC9\xAA\xC9\x99",
            "\xC9\x99l",
            "n\xCC\xA9"};
}

// The class of each symbol, as the real a.gen.token_class: 0 for the specials and punctuation (a pause,
// whose presence the duration head decides), 1 for <unk> and the consonants, 2 for the vowels (always
// voiced).
inline float tiny_voca_token_class(int id) { return id == 4 ? 1.0f : id < 17 ? 0.0f : id < 43 ? 1.0f : 2.0f; }

// One stack of tiny-voca's layer kind under a prefix ("" is the backbone), plus its output norm.
inline void tiny_voca_stack(gguf_context *g, ggml_context *ctx, std::mt19937 &rng, const std::string &prefix,
                            int n_layer, int64_t embd, int64_t ff) {
    auto norm = [&](const std::string &name) {
        add_random_tensor(g, ctx, rng, name + ".weight", {embd}, 1.0f); // ones
        ggml_tensor *b = add_random_tensor(g, ctx, rng, name + ".bias", {embd}, 1.0f);
        std::fill((float *)b->data, (float *)b->data + embd, 0.0f);
    };
    auto bias = [&](const std::string &name, int64_t n) {
        ggml_tensor *b = add_random_tensor(g, ctx, rng, name, {n}, 1.0f);
        std::fill((float *)b->data, (float *)b->data + n, 0.0f);
    };
    for (int il = 0; il < n_layer; ++il) {
        const std::string p = prefix + "blk." + std::to_string(il) + ".";
        norm(p + "attn_norm");
        for (const char *n : {"attn_q", "attn_k", "attn_v", "attn_output"}) {
            add_random_tensor(g, ctx, rng, p + n + ".weight", {embd, embd}, 0.2f);
            bias(p + n + ".bias", embd);
        }
        norm(p + "ffn_norm");
        add_random_tensor(g, ctx, rng, p + "ssm_conv1d.weight", {7, embd}, 0.2f);
        bias(p + "ssm_conv1d.bias", embd);
        add_random_tensor(g, ctx, rng, p + "ffn_up.weight", {embd, ff}, 0.2f);
        bias(p + "ffn_up.bias", ff);
        add_random_tensor(g, ctx, rng, p + "ffn_down.weight", {ff, embd}, 0.2f);
        bias(p + "ffn_down.bias", embd);
    }
    norm(prefix + "output_norm");
}

// The pair of a random tiny-voca (llama.cpp b12497, #32427), in the layout of ggml-org's real pair, read
// from its GGUFs: the backbone is the phoneme encoder (arch tiny-voca: a non-causal stack whose layers
// carry attention, a depthwise convolution of 7 and a feed-forward, each with biases and LayerNorms),
// over the real 76-symbol vocabulary -- IPA phonemes and punctuation, which the pipeline looks up by text
// (<pad>, <bos>, <eos>, <sp>, <unk> and "."). No tts template unless one is given: the prompt is then
// the phonemes, separated by spaces.
inline std::string write_tiny_voca_gguf(const std::string &prefix = "jllama-tiny-voca",
                                        const std::string &tts_template = "") {
    constexpr int EMBD = 16, N_HEAD = 2, FF = 32, N_LAYER = 2;
    static std::atomic<int> counter{0};
    static const unsigned run_id = std::random_device{}();
    const std::string path = (jllama_test::test_temp_directory() /
                              (prefix + "-" + std::to_string(run_id) + "-" + std::to_string(counter++) + ".gguf"))
                                 .string();
    std::mt19937 rng(71);
    gguf_context *g = gguf_init_empty();
    const std::string a = "tiny-voca";
    gguf_set_val_str(g, "general.architecture", a.c_str());
    gguf_set_val_u32(g, (a + ".block_count").c_str(), N_LAYER);
    gguf_set_val_u32(g, (a + ".context_length").c_str(), 512);
    gguf_set_val_u32(g, (a + ".embedding_length").c_str(), EMBD);
    gguf_set_val_u32(g, (a + ".feed_forward_length").c_str(), FF);
    gguf_set_val_u32(g, (a + ".attention.head_count").c_str(), N_HEAD);
    gguf_set_val_u32(g, (a + ".attention.head_count_kv").c_str(), N_HEAD);
    gguf_set_val_f32(g, (a + ".rope.freq_base").c_str(), 10000.0f);
    gguf_set_val_f32(g, (a + ".attention.layer_norm_epsilon").c_str(), 1e-5f);
    gguf_set_val_bool(g, (a + ".attention.causal").c_str(), false);
    gguf_set_val_u32(g, (a + ".pooling_type").c_str(), 0);

    const std::vector<std::string> tokens = tiny_voca_tokens();
    std::vector<const char *> token_ptrs;
    std::vector<int32_t> types;
    for (size_t i = 0; i < tokens.size(); ++i) {
        token_ptrs.push_back(tokens[i].c_str());
        types.push_back(i < 4 ? 3 : 1); // the four specials are control tokens, <unk> a normal one, as in the real file
    }
    const std::vector<float> scores(tokens.size(), 0.0f);
    gguf_set_val_str(g, "tokenizer.ggml.model", "llama");
    gguf_set_val_str(g, "tokenizer.ggml.pre", "default");
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", token_ptrs.data(), token_ptrs.size());
    gguf_set_arr_data(g, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_val_u32(g, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", 2);
    gguf_set_val_u32(g, "tokenizer.ggml.padding_token_id", 0);
    gguf_set_val_u32(g, "tokenizer.ggml.unknown_token_id", 4);
    gguf_set_val_bool(g, "tokenizer.ggml.add_bos_token", false);
    gguf_set_val_bool(g, "tokenizer.ggml.add_eos_token", false);
    if (!tts_template.empty()) {
        gguf_set_val_str(g, "tokenizer.chat_template.tts", tts_template.c_str());
        const char *template_names[] = {"tts"};
        gguf_set_arr_str(g, "tokenizer.chat_templates", template_names, 1);
    }

    ggml_init_params ip = {16u * 1024 * 1024, nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    add_random_tensor(g, ctx, rng, "token_embd.weight", {EMBD, static_cast<int64_t>(tokens.size())}, 0.1f);
    tiny_voca_stack(g, ctx, rng, "", N_LAYER, EMBD, FF);
    const bool ok = write_gguf_whole(g, path);
    gguf_free(g);
    ggml_free(ctx);
    return ok ? path : std::string();
}

// The mmproj of the backbone above (tiny_voca): the duration predictor (two convolutions of 3 with
// LayerNorms, then a head of two outputs per token), the prosody (2 layers) and acoustic (5 layers)
// stacks llama.cpp fixes, run as models of the backbone's architecture, the pitch / voicing / energy
// head and its projection, and the source-filter heads at the sizes llama.cpp fixes (80 + 16 causal and
// anti-causal cepstra + 2 harmonic steps, 32 noise cepstra + 4 noise steps, so a frame is 256 samples at
// 24 kHz). Two voices, F2 and M2 (the default, as the real pack). Every width is small.
//
// The duration head's weight is zero, so every token gets the same outputs, its bias: frames is the
// number of frames of a phone (log1p(frames), which the pipeline rounds back), and presence the logit
// that decides whether a token of class 0 (punctuation, <bos>, <eos>) lasts as long (> 0) or no frame at
// all (< 0). g2p_symbol (1 to 69): a letter-to-sound model whose output bias makes every slot of every
// word that symbol of CMUdict (llama.cpp's list, "AA0" is 1), so tts_g2p() answers it for any word;
// 0 writes none.
inline std::string write_tiny_voca_mmproj_gguf(const std::string &prefix = "jllama-tiny-voca-mmproj", int frames = 3,
                                               float presence = 1.0f, int g2p_symbol = 0) {
    constexpr int EMBD = 16, N_HEAD = 2, FF = 32, DUR = 8, G2P_W = 4, G2P_H = 4;
    static std::atomic<int> counter{0};
    static const unsigned run_id = std::random_device{}();
    const std::string path = (jllama_test::test_temp_directory() /
                              (prefix + "-" + std::to_string(run_id) + "-" + std::to_string(counter++) + ".gguf"))
                                 .string();
    std::mt19937 rng(73);
    gguf_context *g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "clip");
    gguf_set_val_bool(g, "clip.has_gen_audio_encoder", true);
    gguf_set_val_str(g, "clip.gen.audio.projector_type", "tiny_voca");
    gguf_set_val_u32(g, "clip.gen.audio.projection_dim", EMBD);
    gguf_set_val_u32(g, "clip.gen.audio.embedding_length", EMBD);
    gguf_set_val_u32(g, "clip.gen.audio.feed_forward_length", FF);
    gguf_set_val_u32(g, "clip.gen.audio.block_count", 5);
    gguf_set_val_u32(g, "clip.gen.audio.attention.head_count", N_HEAD);
    gguf_set_val_f32(g, "clip.gen.audio.attention.layer_norm_epsilon", 1e-5f);
    gguf_set_val_str(g, "clip.gen.audio.default_voice", "M2");

    ggml_init_params ip = {16u * 1024 * 1024, nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    // value < 0: noise of that magnitude; otherwise every element is value
    auto add = [&](const std::string &name, std::vector<int64_t> ne, float value) {
        ggml_tensor *t = ggml_new_tensor(ctx, GGML_TYPE_F32, static_cast<int>(ne.size()), ne.data());
        portable_normal dist(0.0f, value < 0 ? -value : 0.0f);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            ((float *)t->data)[i] = value < 0 ? dist(rng) : value;
        }
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(g, t);
        return t;
    };
    const std::vector<std::string> tokens = tiny_voca_tokens();
    const int64_t n_vocab = static_cast<int64_t>(tokens.size());
    if (g2p_symbol > 0) {
        add("a.gen.g2p.slot", {G2P_W, 2}, -0.3f);
        add("a.gen.g2p.embed.weight", {G2P_W, 28}, -0.3f);
        for (const char *dir : {"", "_reverse"}) {
            const std::string sfx = std::string("_l0") + dir;
            add("a.gen.g2p.gru.weight_ih" + sfx, {G2P_W, 3 * G2P_H}, -0.3f);
            add("a.gen.g2p.gru.weight_hh" + sfx, {G2P_H, 3 * G2P_H}, -0.3f);
            add("a.gen.g2p.gru.bias_ih" + sfx, {3 * G2P_H}, 0.0f);
            add("a.gen.g2p.gru.bias_hh" + sfx, {3 * G2P_H}, 0.0f);
        }
        add("a.gen.g2p.out.weight", {2 * G2P_H, 70}, 0.0f);
        ggml_tensor *bias = add("a.gen.g2p.out.bias", {70}, 0.0f);
        ((float *)bias->data)[g2p_symbol] = 10.0f; // the blank (0) and every other symbol stay at 0
    }
    add("voice.F2", {2 * EMBD}, -0.5f);
    add("voice.M2", {2 * EMBD}, -0.5f);
    ggml_tensor *token_class = add("a.gen.token_class", {n_vocab}, 0.0f);
    for (int64_t i = 0; i < n_vocab; ++i) {
        ((float *)token_class->data)[i] = tiny_voca_token_class(static_cast<int>(i));
    }
    add("a.gen.tok_embd.weight", {EMBD, n_vocab}, -0.3f);
    add("a.gen.stress_embd.weight", {EMBD, 3}, -0.3f);
    add("a.gen.dur.conv1.weight", {3, EMBD, DUR}, -0.3f);
    add("a.gen.dur.conv1.bias", {DUR}, 0.0f);
    add("a.gen.dur.conv2.weight", {3, DUR, DUR}, -0.3f);
    add("a.gen.dur.conv2.bias", {DUR}, 0.0f);
    add("a.gen.dur.norm1.weight", {DUR}, 1.0f);
    add("a.gen.dur.norm1.bias", {DUR}, 0.0f);
    add("a.gen.dur.norm2.weight", {DUR}, 1.0f);
    add("a.gen.dur.norm2.bias", {DUR}, 0.0f);
    add("a.gen.dur.out.weight", {DUR, 2}, 0.0f);
    ggml_tensor *dur_bias = add("a.gen.dur.out.bias", {2}, 0.0f);
    ((float *)dur_bias->data)[0] = std::log1p(static_cast<float>(frames));
    ((float *)dur_bias->data)[1] = presence;
    add("a.gen.frame_pos.weight", {3, EMBD}, -0.3f);
    add("a.gen.frame_pos.bias", {EMBD}, 0.0f);
    tiny_voca_stack(g, ctx, rng, "a.gen.prosody.", 2, EMBD, FF);
    add("a.gen.prosody_head.weight", {EMBD, 3}, -0.3f);
    add("a.gen.prosody_head.bias", {3}, 0.0f);
    add("a.gen.prosody_proj.weight", {3, EMBD}, -0.3f);
    add("a.gen.prosody_proj.bias", {EMBD}, 0.0f);
    tiny_voca_stack(g, ctx, rng, "a.gen.acoustic.", 5, EMBD, FF);
    add("a.gen.voc.harmonic.weight", {EMBD, 98}, -0.1f);
    add("a.gen.voc.harmonic.bias", {98}, 0.0f);
    add("a.gen.voc.noise.weight", {EMBD, 36}, -0.1f);
    add("a.gen.voc.noise.bias", {36}, 0.0f);
    const bool ok = write_gguf_whole(g, path);
    gguf_free(g);
    ggml_free(ctx);
    return ok ? path : std::string();
}

// The pair of a random VoxCPM2 (openbmb, llama.cpp's minicpm + voxcpm2_gen / voxcpm2_spkenc, b12531,
// #32443), in the layout conversion/voxcpm.py writes. The backbone is a plain MiniCPM with every
// muP scale at 1 (embedding, residual and logit scale, as the converter writes for use_mup = false),
// no output head (llama.cpp ties it to the token embedding) and the SentencePiece vocabulary of the
// checkpoint's kind: <unk>, <s>, </s>, the 256 byte pieces of its byte fallback, the space piece, one
// piece per printable ASCII character, the CJK pieces 你, 好 and the merged 你好 (which the pipeline
// splits back into its two characters, VoxCPM's mask_multichar_chinese_tokens), and the three control
// tokens the pipeline looks up by text (<|audio_start|>, <|audio_prompt_start|>,
// <|audio_prompt_end|>). It emits no audio token: the mmproj turns each hidden state into a patch of
// latents, and the sampled token is never read. Without multi-character pieces besides 你好, a text
// of n characters without spaces is n + 1 tokens (the space prefix, then one piece per character).
inline std::string write_tiny_voxcpm2_gguf(const std::string &prefix = "jllama-voxcpm2") {
    constexpr int EMBD = 32, N_HEAD = 2, FF = 64, N_LAYER = 2;
    static std::atomic<int> counter{0};
    static const unsigned run_id = std::random_device{}();
    const std::string path = (jllama_test::test_temp_directory() /
                              (prefix + "-" + std::to_string(run_id) + "-" + std::to_string(counter++) + ".gguf"))
                                 .string();
    std::mt19937 rng(79);
    gguf_context *g = gguf_init_empty();
    const std::string a = "minicpm";
    gguf_set_val_str(g, "general.architecture", a.c_str());
    gguf_set_val_u32(g, (a + ".block_count").c_str(), N_LAYER);
    gguf_set_val_u32(g, (a + ".context_length").c_str(), 8192);
    gguf_set_val_u32(g, (a + ".embedding_length").c_str(), EMBD);
    gguf_set_val_u32(g, (a + ".feed_forward_length").c_str(), FF);
    gguf_set_val_u32(g, (a + ".attention.head_count").c_str(), N_HEAD);
    gguf_set_val_u32(g, (a + ".attention.head_count_kv").c_str(), N_HEAD);
    gguf_set_val_f32(g, (a + ".rope.freq_base").c_str(), 10000.0f);
    gguf_set_val_f32(g, (a + ".attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
    gguf_set_val_f32(g, (a + ".embedding_scale").c_str(), 1.0f);
    gguf_set_val_f32(g, (a + ".residual_scale").c_str(), 1.0f);
    gguf_set_val_f32(g, (a + ".logit_scale").c_str(), 1.0f);

    std::vector<std::string> tokens;
    std::vector<int32_t> types; // 1 normal, 2 unknown, 3 control, 6 byte
    std::vector<float> scores;
    const auto piece = [&](const std::string &text, float score, int32_t type) {
        tokens.push_back(text);
        scores.push_back(score);
        types.push_back(type);
    };
    piece("<unk>", 0.0f, 2);
    piece("<s>", 0.0f, 3);
    piece("</s>", 0.0f, 3);
    for (int byte = 0; byte < 256; ++byte) {
        char name[8];
        std::snprintf(name, sizeof(name), "<0x%02X>", byte);
        piece(name, 0.0f, 6);
    }
    piece("\xE2\x96\x81", -2.0f, 1); // U+2581, the space
    for (char c = '!'; c <= '~'; ++c) {
        piece(std::string(1, c), -10.0f, 1);
    }
    piece("\xE4\xBD\xA0", -10.0f, 1);            // 你
    piece("\xE5\xA5\xBD", -10.0f, 1);            // 好
    piece("\xE4\xBD\xA0\xE5\xA5\xBD", -1.0f, 1); // 你好, one piece of the vocabulary
    piece("<|audio_start|>", 0.0f, 3);
    piece("<|audio_prompt_start|>", 0.0f, 3);
    piece("<|audio_prompt_end|>", 0.0f, 3);
    const int n_vocab = static_cast<int>(tokens.size());
    std::vector<const char *> token_ptrs;
    for (const std::string &t : tokens) {
        token_ptrs.push_back(t.c_str());
    }
    gguf_set_val_str(g, "tokenizer.ggml.model", "llama");
    gguf_set_val_str(g, "tokenizer.ggml.pre", "default");
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", token_ptrs.data(), token_ptrs.size());
    gguf_set_arr_data(g, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_val_u32(g, "tokenizer.ggml.unknown_token_id", 0);
    gguf_set_val_u32(g, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", 2);

    ggml_init_params ip = {16u * 1024 * 1024, nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    add_random_tensor(g, ctx, rng, "token_embd.weight", {EMBD, n_vocab}, 0.1f);
    add_random_tensor(g, ctx, rng, "output_norm.weight", {EMBD}, 1.0f);
    for (int il = 0; il < N_LAYER; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add_random_tensor(g, ctx, rng, p + "attn_norm.weight", {EMBD}, 1.0f);
        for (const char *m : {"attn_q", "attn_k", "attn_v", "attn_output"}) {
            add_random_tensor(g, ctx, rng, p + m + ".weight", {EMBD, EMBD}, 0.1f);
        }
        add_random_tensor(g, ctx, rng, p + "ffn_norm.weight", {EMBD}, 1.0f);
        add_random_tensor(g, ctx, rng, p + "ffn_gate.weight", {EMBD, FF}, 0.1f);
        add_random_tensor(g, ctx, rng, p + "ffn_up.weight", {EMBD, FF}, 0.1f);
        add_random_tensor(g, ctx, rng, p + "ffn_down.weight", {FF, EMBD}, 0.1f);
    }
    const bool ok = write_gguf_whole(g, path);
    gguf_free(g);
    ggml_free(ctx);
    return ok ? path : std::string();
}

// The mmproj of the backbone above (voxcpm2_gen), what llama.cpp fixes kept and every free width
// made small. Fixed by tools/mtmd (mtmd_graph_voxcpm2_gen, checked at load): heads of 128 in LocEnc,
// LocDiT and the residual LM, the 64 LongRoPE factors of a 128-wide head (here all 1), 64 latent
// channels, 4 latents per frame and 1920 decoder samples per latent, so a frame is 7680 samples at
// 48 kHz. Shrunk: LocEnc and LocDiT one layer of one head and one key/value head at width 32 (their
// head count and width are free, only the head size is fixed), the residual LM (a.gen.res.*, which
// llama.cpp loads as a granite text model with RoPE off, its sizes read from the tensor shapes; the
// real one has 8 layers) one layer of one head, FSQ 8 wide, the stop head
// 8 wide. The causal AudioVAE decoder keeps the real layout -- a depthwise k = 7 conv, a k = 1 conv,
// upsampling blocks (sample-rate scale and bias, Snake, a transposed conv of kernel 2 * stride, three
// residual units of dilation 1, 3, 9), Snake, conv -- with strides 8, 8, 6, 5 (llama.cpp only checks
// their product, 1920) and 32 channels halved per block, its weights scaled to the fan-in of each conv
// and its residual units small, so the samples stay inside the final tanh (unscaled, the 16-bit output
// was a square wave at the clamp, on which other latents can give the same samples).
// eos_bias: the stop score (logit(stop) - logit(continue)) of every frame. The stop head reads one
// channel of the stop projection that its weight row leaves at a constant silu(10), so the score is
// exactly eos_bias whatever the hidden state is: llama.cpp stops on a score > 0 once 4 frames are
// out, so a positive bias gives exactly 4 frames and a negative one runs to the frame cap of the text.
// speaker_encoder: also the AudioVAE encoder (voxcpm2_spkenc: a k = 7 conv, four downsampling blocks of
// the strides llama.cpp hard-codes, 2, 5, 8, 8 at 16 kHz, each three residual units, Snake and a conv of
// kernel 2 * stride, then fc_mu to the 64 latent channels), which turns a reference clip into one
// backbone row per 2560 samples (160 ms) through LocEnc.
inline std::string write_tiny_voxcpm2_mmproj_gguf(const std::string &prefix = "jllama-voxcpm2-mmproj",
                                                  float eos_bias = -100.0f, bool speaker_encoder = false) {
    constexpr int TEXT = 32, E = 32, FF = 64, HEAD = 128, LATENT = 64, FSQ = 8, STOP = 8, RES_FF = 64, D0 = 32;
    static std::atomic<int> counter{0};
    static const unsigned run_id = std::random_device{}();
    const std::string path = (jllama_test::test_temp_directory() /
                              (prefix + "-" + std::to_string(run_id) + "-" + std::to_string(counter++) + ".gguf"))
                                 .string();
    std::mt19937 rng(83);
    gguf_context *g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "clip");
    gguf_set_val_bool(g, "clip.has_gen_audio_encoder", true);
    gguf_set_val_str(g, "clip.gen.audio.projector_type", "voxcpm2_gen");
    gguf_set_val_u32(g, "clip.gen.audio.projection_dim", TEXT);
    gguf_set_val_u32(g, "clip.gen.audio.embedding_length", E);
    gguf_set_val_u32(g, "clip.gen.audio.feed_forward_length", FF);
    gguf_set_val_u32(g, "clip.gen.audio.block_count", 1);
    gguf_set_val_u32(g, "clip.gen.audio.attention.head_count", 1);
    gguf_set_val_u32(g, "clip.gen.audio.attention.head_count_kv", 1);
    gguf_set_val_f32(g, "clip.gen.audio.attention.layer_norm_epsilon", 1e-5f);

    ggml_init_params ip = {16u * 1024 * 1024, nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    // value < 0: noise of that magnitude (weights); otherwise every element is value (norms, biases)
    auto add = [&](const std::string &name, std::vector<int64_t> ne, float value) {
        ggml_tensor *t = ggml_new_tensor(ctx, GGML_TYPE_F32, static_cast<int>(ne.size()), ne.data());
        portable_normal dist(0.0f, value < 0 ? -value : 0.0f);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            ((float *)t->data)[i] = value < 0 ? dist(rng) : value;
        }
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(g, t);
        return t;
    };
    // LocDiT (the generic a.gen.code.* layers) and LocEnc: bidirectional MiniCPM layers, RMS norms
    const auto layer = [&](const std::string &q) {
        add(q + ".ln1.weight", {E}, 1.0f);
        add(q + ".attn_q.weight", {E, HEAD}, -0.1f);
        add(q + ".attn_k.weight", {E, HEAD}, -0.1f);
        add(q + ".attn_v.weight", {E, HEAD}, -0.1f);
        add(q + ".attn_out.weight", {HEAD, E}, -0.1f);
        add(q + ".ln2.weight", {E}, 1.0f);
        add(q + ".ffn_gate.weight", {E, FF}, -0.1f);
        add(q + ".ffn_up.weight", {E, FF}, -0.1f);
        add(q + ".ffn_down.weight", {FF, E}, -0.1f);
    };
    add("a.gen.rope_factors", {HEAD / 2}, 1.0f);
    layer("a.gen.code.blk.0");
    add("a.gen.code.post_ln.weight", {E}, 1.0f);
    layer("a.gen.enc.blk.0");
    add("a.gen.enc.special_token", {E}, -0.5f);
    add("a.gen.enc.in_proj.weight", {LATENT, E}, -0.1f);
    add("a.gen.enc.in_proj.bias", {E}, 0.0f);
    add("a.gen.enc.post_ln.weight", {E}, 1.0f);
    add("a.gen.enc_to_lm.weight", {E, TEXT}, -0.2f);
    add("a.gen.enc_to_lm.bias", {TEXT}, 0.0f);
    add("a.gen.dit.in_proj.weight", {LATENT, E}, -0.1f);
    add("a.gen.dit.in_proj.bias", {E}, 0.0f);
    add("a.gen.dit.cond_proj.weight", {LATENT, E}, -0.1f);
    add("a.gen.dit.cond_proj.bias", {E}, 0.0f);
    add("a.gen.dit.out_proj.weight", {E, LATENT}, -0.2f);
    add("a.gen.dit.out_proj.bias", {LATENT}, 0.0f);
    add("a.gen.dit.time_mlp.0.weight", {E, E}, -0.1f);
    add("a.gen.dit.time_mlp.0.bias", {E}, 0.0f);
    add("a.gen.dit.time_mlp.1.weight", {E, E}, -0.1f);
    add("a.gen.dit.time_mlp.1.bias", {E}, 0.0f);
    add("a.gen.lm_to_dit.weight", {TEXT, E}, -0.2f);
    add("a.gen.lm_to_dit.bias", {E}, 0.0f);
    add("a.gen.res_to_dit.weight", {TEXT, E}, -0.2f);
    add("a.gen.res_to_dit.bias", {E}, 0.0f);
    // FSQ rounds tanh(in(h)) to steps of 1/9: weights large enough that several steps are reached
    add("a.gen.fsq.in.weight", {TEXT, FSQ}, -0.3f);
    add("a.gen.fsq.in.bias", {FSQ}, 0.0f);
    add("a.gen.fsq.out.weight", {FSQ, TEXT}, -0.3f);
    add("a.gen.fsq.out.bias", {TEXT}, 0.0f);
    add("a.gen.fusion.weight", {2 * TEXT, TEXT}, -0.2f);
    add("a.gen.fusion.bias", {TEXT}, 0.0f);
    ggml_tensor *stop_proj = add("a.gen.stop_proj.weight", {TEXT, STOP}, -0.1f);
    ggml_tensor *stop_proj_b = add("a.gen.stop_proj.bias", {STOP}, 0.0f);
    ggml_tensor *stop_head = add("a.gen.stop_head.weight", {STOP, 2}, 0.0f);
    for (int i = 0; i < TEXT; ++i) {
        ((float *)stop_proj->data)[i] = 0.0f; // output channel 0 ignores the hidden state ...
    }
    ((float *)stop_proj_b->data)[0] = 10.0f; // ... and sits at silu(10)
    const float silu10 = 10.0f / (1.0f + std::exp(-10.0f));
    ((float *)stop_head->data)[STOP] = eos_bias / silu10; // logit(stop) from channel 0, logit(continue) 0

    // the residual LM, under libllama's names
    const std::string r = "a.gen.res.blk.0";
    add(r + ".attn_norm.weight", {TEXT}, 1.0f);
    add(r + ".attn_q.weight", {TEXT, HEAD}, -0.1f);
    add(r + ".attn_k.weight", {TEXT, HEAD}, -0.1f);
    add(r + ".attn_v.weight", {TEXT, HEAD}, -0.1f);
    add(r + ".attn_output.weight", {HEAD, TEXT}, -0.1f);
    add(r + ".ffn_norm.weight", {TEXT}, 1.0f);
    add(r + ".ffn_gate.weight", {TEXT, RES_FF}, -0.1f);
    add(r + ".ffn_up.weight", {TEXT, RES_FF}, -0.1f);
    add(r + ".ffn_down.weight", {RES_FF, TEXT}, -0.1f);
    add("a.gen.res.output_norm.weight", {TEXT}, 1.0f);

    const auto snake = [&](const std::string &q, int c) {
        add(q + ".alpha", {c}, 1.0f);
        add(q + ".beta", {c}, 0.5f);
    };
    const auto res_units = [&](const std::string &q, int c) {
        for (int u = 0; u < 3; ++u) { // dilation 1, 3, 9: Snake, depthwise conv k = 7, Snake, conv k = 1
            const std::string ru = q + ".res." + std::to_string(u);
            snake(ru + ".snake1", c);
            add(ru + ".conv1.weight", {7, 1, c}, -0.1f);
            add(ru + ".conv1.bias", {c}, 0.0f);
            snake(ru + ".snake2", c);
            add(ru + ".conv2.weight", {1, c, c}, -0.1f);
            add(ru + ".conv2.bias", {c}, 0.0f);
        }
    };
    const std::string v = "a.gen.vae";
    add(v + ".conv_in_dw.weight", {7, 1, LATENT}, -0.3f);
    add(v + ".conv_in_dw.bias", {LATENT}, 0.0f);
    add(v + ".conv_in.weight", {1, LATENT, D0}, -0.125f);
    add(v + ".conv_in.bias", {D0}, 0.0f);
    const int up[] = {8, 8, 6, 5};
    int c = D0;
    for (int b = 0; b < 4; ++b) {
        const std::string q = v + ".blk." + std::to_string(b);
        add(q + ".sr_scale", {c}, 1.0f);
        add(q + ".sr_bias", {c}, 0.0f);
        snake(q + ".snake", c);
        // a transposed conv of kernel 2 * stride: each output sample sums two input frames of c channels
        add(q + ".up.weight", {2 * up[b], c / 2, c}, -1.0f / std::sqrt(2.0f * static_cast<float>(c)));
        add(q + ".up.bias", {c / 2}, 0.0f);
        c /= 2;
        res_units(q, c);
    }
    snake(v + ".post_snake", c);
    add(v + ".conv_out.weight", {7, c, 1}, -0.04f);
    add(v + ".conv_out.bias", {1}, 0.0f);

    if (speaker_encoder) {
        constexpr int C0 = 2;
        gguf_set_val_bool(g, "clip.has_audio_encoder", true);
        gguf_set_val_str(g, "clip.audio.projector_type", "voxcpm2_spkenc");
        gguf_set_val_u32(g, "clip.audio.projection_dim", TEXT);
        gguf_set_val_u32(g, "clip.audio.num_mel_bins", 1);
        gguf_set_val_u32(g, "clip.audio.block_count", 0);
        gguf_set_val_u32(g, "clip.audio.embedding_length", 16 * C0);
        gguf_set_val_u32(g, "clip.audio.feed_forward_length", 16 * C0);
        gguf_set_val_u32(g, "clip.audio.attention.head_count", 1);
        gguf_set_val_f32(g, "clip.audio.attention.layer_norm_epsilon", 1e-5f);
        const std::string e = "a.vae.enc";
        add(e + ".conv_in.weight", {7, 1, C0}, -0.5f);
        add(e + ".conv_in.bias", {C0}, 0.0f);
        const int down[] = {2, 5, 8, 8};
        int ce = C0;
        for (int b = 0; b < 4; ++b) {
            const std::string q = e + ".blk." + std::to_string(b);
            res_units(q, ce);
            snake(q + ".snake", ce);
            add(q + ".down.weight", {2 * down[b], ce, 2 * ce}, -0.3f);
            add(q + ".down.bias", {2 * ce}, 0.0f);
            ce *= 2;
        }
        add(e + ".fc_mu.weight", {3, ce, LATENT}, -0.3f);
        add(e + ".fc_mu.bias", {LATENT}, 0.0f);
    }
    const bool ok = write_gguf_whole(g, path);
    gguf_free(g);
    ggml_free(ctx);
    return ok ? path : std::string();
}

// A 2x2 red PNG, base64: an image stb_image decodes, small enough to inline, for the projector above.
constexpr const char *TINY_PNG_BASE64 =
    "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAEElEQVR4nGP4z8AARAwQCgAf7gP9i18U1AAAAABJRU5ErkJggg==";

// A copy of the GGUF at src with every tensor handed to rewrite first (its name and its data, which may be
// changed in place), written under a new name of prefix; empty when src cannot be read or the copy written.
inline std::string with_tensors_rewritten(const std::string &src, const std::string &prefix,
                                          const std::function<void(const std::string &, ggml_tensor *)> &rewrite) {
    ggml_context *data = nullptr;
    gguf_init_params params = {false, &data};
    gguf_context *in = gguf_init_from_file(src.c_str(), params);
    if (in == nullptr) {
        return std::string();
    }
    gguf_context *out = gguf_init_empty();
    gguf_set_kv(out, in);
    for (int64_t i = 0; i < gguf_get_n_tensors(in); ++i) {
        const std::string name = gguf_get_tensor_name(in, i);
        ggml_tensor *t = ggml_get_tensor(data, name.c_str());
        rewrite(name, t);
        gguf_add_tensor(out, t);
    }
    static std::atomic<int> counter{0};
    const std::string path =
        (jllama_test::test_temp_directory() /
         (prefix + "-" + std::to_string(std::random_device{}()) + "-" + std::to_string(counter++) + ".gguf"))
            .string();
    const bool ok = gguf_write_to_file(out, path.c_str(), false);
    gguf_free(out);
    gguf_free(in);
    ggml_free(data);
    return ok ? path : std::string();
}

// Drama-3 (llama.cpp b12116, #31613) and Fish Audio S2 Pro (b12406, #32330): a backbone samples the main
// token of every frame -- <|im_end|>, or one of the 4096 <|semantic:N|> tokens --, the projector predicts the
// frame's 9 other codes (Drama-3: a codebook tower of one layer per residual codebook after its shared
// layers, sampled; Fish S2: a fast AR of its own, greedy) and the backbone row of the next step, and the
// Fish DAC decodes the frames (2048 samples each at 44.1 kHz). The layouts follow conversion/drama3.py and
// conversion/fish_s2.py with every free width small.
constexpr int TINY_FISH_SEMANTIC = 4096; // <|semantic:0..4095|>, n_cb_vocab of both pipelines
constexpr int TINY_FISH_CODEBOOKS = 10;  // codes of a frame (the pipelines' n_cb)
constexpr int TINY_FISH_RESIDUAL = 64;   // codes of a residual codebook (the heads' rows; real: 1024)
constexpr int TINY_FISH_FRAME = 2048;    // samples of a frame: upsampling 2 x 2, the DAC 8 x 8 x 4 x 2
// The backbone's hidden state carries this constant in its first element: every token embedding, and every
// row the projector hands back (whose tables share the constant out), starts with it. The final norm keeps
// that element large and positive, so the end-of-speech row of the output (eos_scale in its first element
// only) decides alone: positive, a synthesis ends at its first frame; negative, it never does.
constexpr float TINY_FISH_LEAD = 8.0f;

// The control tokens of both vocabularies after the 256 byte tokens: the chat tags, two speaker tags and
// the semantic band.
inline std::vector<std::string> tiny_fish_special_tokens() {
    std::vector<std::string> special = {"<|im_start|>", "<|im_end|>", "<|voice|>", "<|speaker:0|>", "<|speaker:1|>"};
    for (int i = 0; i < TINY_FISH_SEMANTIC; ++i) {
        special.push_back("<|semantic:" + std::to_string(i) + "|>");
    }
    return special;
}

// The backbone: Drama-3's is a Qwen3.5 (the real one a Qwen3.5-MoE: imrope, so the pipeline hands it its
// speech rows with M-RoPE positions), Fish S2's a plain decoder (normal positions). eos_scale: see
// TINY_FISH_LEAD. The semantic rows of the output read every element but the first, as noise of unit size.
inline std::string write_tiny_fish_backbone_gguf(const std::string &prefix, bool drama3, float eos_scale = -10.0f) {
    tiny_model_spec spec = drama3 ? tiny_model_spec::qwen35(prefix + "-raw") : tiny_model_spec();
    spec.prefix = prefix + "-raw";
    spec.special = tiny_fish_special_tokens();
    spec.n_ctx_train = 4096;
    const std::string raw = write_tiny_llama_gguf(spec);
    if (raw.empty()) {
        return raw;
    }
    // the special tokens follow the 256 byte tokens in the order above
    const int64_t im_end = 256 + 1;
    const int64_t sem_begin = 256 + 5;
    std::mt19937 rng(71);
    const std::string path = with_tensors_rewritten(raw, prefix, [&](const std::string &name, ggml_tensor *t) {
        auto *data = (float *)t->data;
        const int64_t n = t->ne[0];
        if (name == "token_embd.weight") {
            // the other elements ten times the generator's noise, so that the text weighs against the constant
            for (int64_t row = 0; row < t->ne[1]; ++row) {
                data[row * n] = TINY_FISH_LEAD;
                for (int64_t i = 1; i < n; ++i) {
                    data[row * n + i] *= 10.0f;
                }
            }
        } else if (name == "output.weight") {
            portable_normal noise(0.0f, 1.0f);
            for (int64_t row = sem_begin; row < sem_begin + TINY_FISH_SEMANTIC; ++row) {
                data[row * n] = 0.0f;
                for (int64_t i = 1; i < n; ++i) {
                    data[row * n + i] = noise(rng);
                }
            }
            for (int64_t i = 0; i < n; ++i) {
                data[im_end * n + i] = i == 0 ? eos_scale : 0.0f;
            }
        }
    });
    std::error_code ec;
    std::filesystem::remove(std::filesystem::u8path(raw), ec);
    return path;
}

// The Fish DAC decoder both projectors carry (a.gen.wav.*, no quantizer or transformer projections:
// drama3-gen.cpp's build_codec): the codebook tables, 8 transformer layers of 16 heads (llama.cpp fixes both),
// two upsampling blocks by 2 and the DAC of four blocks with Fish's strides 8, 8, 4, 2 (kernels twice the
// stride), so a frame is 2048 samples.
template <typename Add> inline void add_tiny_fish_dac(Add &add) {
    constexpr int D = 16, W_HEAD = 4, W_FF = 32, D0 = 32;
    const std::string w = "a.gen.wav";
    add(w + ".quant.first.codebook.weight", {D, TINY_FISH_SEMANTIC}, -0.5f);
    add(w + ".quant.rest.codebook.weight", {D, TINY_FISH_RESIDUAL, TINY_FISH_CODEBOOKS - 1}, -0.5f);
    add(w + ".tfm.output_norm.weight", {D}, 1.0f);
    for (int il = 0; il < 8; ++il) {
        const std::string t = w + ".tfm.blk." + std::to_string(il);
        add(t + ".ln1.weight", {D}, 1.0f);
        add(t + ".ln2.weight", {D}, 1.0f);
        add(t + ".ls1.weight", {D}, 0.1f);
        add(t + ".ls2.weight", {D}, 0.1f);
        add(t + ".attn_q.weight", {D, 16 * W_HEAD}, -0.1f);
        add(t + ".attn_k.weight", {D, 16 * W_HEAD}, -0.1f);
        add(t + ".attn_v.weight", {D, 16 * W_HEAD}, -0.1f);
        add(t + ".attn_out.weight", {16 * W_HEAD, D}, -0.1f);
        add(t + ".ffn_gate.weight", {D, W_FF}, -0.1f);
        add(t + ".ffn_up.weight", {D, W_FF}, -0.1f);
        add(t + ".ffn_down.weight", {W_FF, D}, -0.1f);
    }
    for (int il = 0; il < 2; ++il) {
        const std::string u = w + ".up.blk." + std::to_string(il);
        add(u + ".conv.weight", {2, D, D}, -0.1f);
        add(u + ".conv.bias", {D}, 0.0f);
        add(u + ".dwconv.weight", {7, 1, D}, -0.1f);
        add(u + ".dwconv.bias", {D}, 0.0f);
        add(u + ".norm.weight", {D}, 1.0f);
        add(u + ".norm.bias", {D}, 0.0f);
        add(u + ".pw1.weight", {D, 4 * D}, -0.1f);
        add(u + ".pw1.bias", {4 * D}, 0.0f);
        add(u + ".pw2.weight", {4 * D, D}, -0.1f);
        add(u + ".pw2.bias", {D}, 0.0f);
        add(u + ".gamma", {D}, 0.1f);
    }
    add(w + ".dac.entry.weight", {7, D, D0}, -0.1f);
    add(w + ".dac.entry.bias", {D0}, 0.0f);
    const int strides[] = {8, 8, 4, 2};
    int d = D0;
    for (int il = 0; il < 4; ++il) {
        const std::string b = w + ".dac.blk." + std::to_string(il);
        add(b + ".snake.alpha", {d}, 1.0f);
        add(b + ".snake.beta", {d}, 1.0f);
        add(b + ".conv.weight", {2 * strides[il], d / 2, d}, -0.1f);
        add(b + ".conv.bias", {d / 2}, 0.0f);
        d /= 2;
        for (int ir = 0; ir < 3; ++ir) {
            const std::string r = b + ".res." + std::to_string(ir);
            add(r + ".act1.alpha", {d}, 1.0f);
            add(r + ".act1.beta", {d}, 1.0f);
            add(r + ".conv1.weight", {7, d, d}, -0.1f);
            add(r + ".conv1.bias", {d}, 0.0f);
            add(r + ".act2.alpha", {d}, 1.0f);
            add(r + ".act2.beta", {d}, 1.0f);
            add(r + ".conv2.weight", {1, d, d}, -0.1f);
            add(r + ".conv2.bias", {d}, 0.0f);
        }
    }
    add(w + ".dac.post_snake.alpha", {d}, 1.0f);
    add(w + ".dac.post_snake.beta", {d}, 1.0f);
    add(w + ".dac.post_conv.weight", {7, d, 1}, -0.1f);
    add(w + ".dac.post_conv.bias", {1}, 0.0f);
}

// The projector of the backbone above. Drama-3 (drama3_gen): the codebook tower, one shared layer and one
// layer per residual codebook (each with its embedding of the frame's code, the norms around it and the
// projection that joins it with the hidden state, then a gated attention with heads of 64 -- the graph
// rotates 64 dimensions -- and its out norm), sampling the residual codes from its 9 heads. Fish S2
// (fish_s2_gen): a fast AR of two layers over the frame's codes, greedy, with its own token embedding and
// head. Both: the backbone's semantic band (out_embd) and one table per codebook for the backbone row of
// the next step, and the Fish DAC. codec_encoder: also the encoder half of the codec (fish_s2_spkenc, both
// pipelines clone a voice with it): the DAC encoder with Fish's strides 2, 4, 8, 8 and channels doubling
// from 2, its windowed transformer (4 layers), the quantizer's two downsampling blocks by 2 and its
// transformer (8 layers; llama.cpp fixes 12 in all and 16 heads), and the residual VQ whose tables are the
// decoder's -- one backbone row and ten codes per 2048 samples of the clip.
inline std::string write_tiny_fish_mmproj_gguf(const std::string &prefix, bool drama3, bool codec_encoder = false) {
    constexpr int B = N_EMBD, FF = 64;
    static std::atomic<int> counter{0};
    static const unsigned run_id = std::random_device{}();
    const std::string path = (jllama_test::test_temp_directory() /
                              (prefix + "-" + std::to_string(run_id) + "-" + std::to_string(counter++) + ".gguf"))
                                 .string();
    std::mt19937 rng(drama3 ? 73 : 79);
    gguf_context *g = gguf_init_empty();
    const int n_shared = 1;
    const int n_layer = drama3 ? n_shared + TINY_FISH_CODEBOOKS - 1 : 2;
    const int n_head = drama3 ? 1 : 2;
    const int head = drama3 ? 64 : 8;
    gguf_set_val_str(g, "general.architecture", "clip");
    gguf_set_val_bool(g, "clip.has_gen_audio_encoder", true);
    gguf_set_val_str(g, "clip.gen.audio.projector_type", drama3 ? "drama3_gen" : "fish_s2_gen");
    gguf_set_val_u32(g, "clip.gen.audio.projection_dim", B);
    gguf_set_val_u32(g, "clip.gen.audio.embedding_length", B);
    gguf_set_val_u32(g, "clip.gen.audio.feed_forward_length", FF);
    gguf_set_val_u32(g, "clip.gen.audio.block_count", n_layer);
    gguf_set_val_u32(g, "clip.gen.audio.attention.head_count", n_head);
    gguf_set_val_u32(g, "clip.gen.audio.attention.head_count_kv", 1);
    gguf_set_val_f32(g, "clip.gen.audio.attention.layer_norm_epsilon", 1e-6f);

    ggml_init_params ip = {64u * 1024 * 1024, nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    // value < 0: noise of that magnitude (weights); otherwise every element is value (norms, biases)
    auto add = [&](const std::string &name, std::vector<int64_t> ne, float value) {
        ggml_tensor *t = ggml_new_tensor(ctx, GGML_TYPE_F32, static_cast<int>(ne.size()), ne.data());
        portable_normal dist(0.0f, value < 0 ? -value : 0.0f);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            ((float *)t->data)[i] = value < 0 ? dist(rng) : value;
        }
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(g, t);
        return t;
    };
    // The backbone row of a step is a mean over these tables (Drama-3: the semantic band and the table of the
    // first residual code, over sqrt 2; Fish S2: the band and all ten tables, over sqrt 11): their first
    // elements share TINY_FISH_LEAD out, so that the row starts with it as a token embedding does.
    const float lead = drama3 ? TINY_FISH_LEAD / std::sqrt(2.0f) : TINY_FISH_LEAD / std::sqrt(11.0f);
    ggml_tensor *out_embd = add("a.gen.code.out_embd.weight", {B, TINY_FISH_SEMANTIC}, -0.5f);
    ggml_tensor *tables = add("a.gen.code.embd.weight", {B, TINY_FISH_SEMANTIC, TINY_FISH_CODEBOOKS}, -0.5f);
    for (int64_t row = 0; row < TINY_FISH_SEMANTIC; ++row) {
        ((float *)out_embd->data)[row * B] = lead;
        for (int64_t g_ = 0; g_ < TINY_FISH_CODEBOOKS; ++g_) {
            if (!drama3 || g_ == 1) {
                ((float *)tables->data)[(g_ * TINY_FISH_SEMANTIC + row) * B] = lead;
            }
        }
    }
    for (int il = 0; il < n_layer; ++il) {
        const std::string c = "a.gen.code.blk." + std::to_string(il);
        add(c + ".ln1.weight", {B}, 1.0f);
        add(c + ".ln2.weight", {B}, 1.0f);
        add(c + ".attn_q.weight", {B, n_head * head}, -0.1f);
        add(c + ".attn_k.weight", {B, head}, -0.1f);
        add(c + ".attn_v.weight", {B, head}, -0.1f);
        add(c + ".attn_out.weight", {n_head * head, B}, -0.1f);
        if (drama3) { // Fish's fast AR has no norms on its queries and keys
            add(c + ".attn_q_norm.weight", {head}, 1.0f);
            add(c + ".attn_k_norm.weight", {head}, 1.0f);
        }
        add(c + ".ffn_gate.weight", {B, FF}, -0.1f);
        add(c + ".ffn_up.weight", {B, FF}, -0.1f);
        add(c + ".ffn_down.weight", {FF, B}, -0.1f);
        if (drama3) {
            add(c + ".attn_gate.weight", {B, n_head * head}, -0.1f);
            add(c + ".enorm.weight", {B}, 1.0f);
            add(c + ".hnorm.weight", {B}, 1.0f);
            add(c + ".eh_proj.weight", {2 * B, B}, -0.1f);
            // the shared layers read the main code, the others the residual code the layer before sampled
            add(c + ".embd.weight", {B, il <= n_shared ? TINY_FISH_SEMANTIC : TINY_FISH_RESIDUAL}, -0.5f);
            add(c + ".out_norm.weight", {B}, 1.0f);
        }
    }
    if (drama3) {
        add("a.gen.code.head.weight", {B, TINY_FISH_RESIDUAL, TINY_FISH_CODEBOOKS - 1}, -0.5f);
    } else {
        // the fast AR reads the semantic code first, then the residual codes it picks
        add("a.gen.code.tok_embd.weight", {B, TINY_FISH_SEMANTIC}, -0.5f);
        add("a.gen.code.head.weight", {B, TINY_FISH_RESIDUAL}, -0.5f);
        add("a.gen.code.output_norm.weight", {B}, 1.0f);
    }
    add_tiny_fish_dac(add);
    if (codec_encoder) {
        constexpr int C0 = 2, DL = 16, DQ = 8, E_FF = 64;
        gguf_set_val_bool(g, "clip.has_audio_encoder", true);
        gguf_set_val_str(g, "clip.audio.projector_type", "fish_s2_spkenc");
        gguf_set_val_u32(g, "clip.audio.projection_dim", B);
        gguf_set_val_u32(g, "clip.audio.num_mel_bins", 1);
        gguf_set_val_u32(g, "clip.audio.block_count", 12);
        gguf_set_val_u32(g, "clip.audio.embedding_length", 16 * C0);
        gguf_set_val_u32(g, "clip.audio.feed_forward_length", E_FF);
        gguf_set_val_u32(g, "clip.audio.attention.head_count", 16);
        gguf_set_val_f32(g, "clip.audio.attention.layer_norm_epsilon", 1e-5f);
        // convolutions taps-major: [stride * in, out, kernel / stride] (conversion/drama3.py, conv_wb)
        add("a.codec.enc.entry.weight", {1, C0, 7}, -0.3f);
        add("a.codec.enc.entry.bias", {C0}, 0.0f);
        const int strides[] = {2, 4, 8, 8};
        int c = C0;
        for (int b = 0; b < 4; ++b) {
            const std::string q = "a.codec.enc.blk." + std::to_string(b);
            for (int r = 0; r < 3; ++r) {
                const std::string u = q + ".res." + std::to_string(r);
                add(u + ".act1.alpha", {c}, 1.0f);
                add(u + ".act1.beta", {c}, 1.0f);
                add(u + ".conv1.weight", {c, c, 7}, -0.3f);
                add(u + ".conv1.bias", {c}, 0.0f);
                add(u + ".act2.alpha", {c}, 1.0f);
                add(u + ".act2.beta", {c}, 1.0f);
                add(u + ".conv2.weight", {c, c, 1}, -0.3f);
                add(u + ".conv2.bias", {c}, 0.0f);
            }
            add(q + ".snake.alpha", {c}, 1.0f);
            add(q + ".snake.beta", {c}, 1.0f);
            add(q + ".conv.weight", {strides[b] * c, 2 * c, 2}, -0.3f);
            add(q + ".conv.bias", {2 * c}, 0.0f);
            c *= 2;
        }
        // the transformers: the encoder's at the encoder's width, the quantizer's at the latent width
        for (int il = 0; il < 12; ++il) {
            const int width = il < 4 ? c : DL;
            const std::string q = "a.blk." + std::to_string(il);
            add(q + ".ln1.weight", {width}, 1.0f);
            add(q + ".ln2.weight", {width}, 1.0f);
            add(q + ".ls1.weight", {width}, 0.1f);
            add(q + ".ls2.weight", {width}, 0.1f);
            add(q + ".attn_q.weight", {width, 64}, -0.1f);
            add(q + ".attn_k.weight", {width, 64}, -0.1f);
            add(q + ".attn_v.weight", {width, 64}, -0.1f);
            add(q + ".attn_out.weight", {64, width}, -0.1f);
            add(q + ".ffn_gate.weight", {width, E_FF}, -0.1f);
            add(q + ".ffn_up.weight", {width, E_FF}, -0.1f);
            add(q + ".ffn_down.weight", {E_FF, width}, -0.1f);
        }
        add("a.post_ln.weight", {c}, 1.0f);
        add("a.codec.enc.post_snake.alpha", {c}, 1.0f);
        add("a.codec.enc.post_snake.beta", {c}, 1.0f);
        add("a.codec.enc.post_conv.weight", {c, DL, 3}, -0.3f);
        add("a.codec.enc.post_conv.bias", {DL}, 0.0f);
        for (int b = 0; b < 2; ++b) {
            const std::string q = "a.codec.down.blk." + std::to_string(b);
            add(q + ".conv.weight", {2 * DL, DL, 1}, -0.3f);
            add(q + ".conv.bias", {DL}, 0.0f);
            add(q + ".dwconv.weight", {DL, 7}, -0.3f);
            add(q + ".dwconv.bias", {DL}, 0.0f);
            add(q + ".norm.weight", {DL}, 1.0f);
            add(q + ".norm.bias", {DL}, 0.0f);
            add(q + ".pw1.weight", {DL, 4 * DL}, -0.1f);
            add(q + ".pw1.bias", {4 * DL}, 0.0f);
            add(q + ".pw2.weight", {4 * DL, DL}, -0.1f);
            add(q + ".pw2.bias", {DL}, 0.0f);
            add(q + ".gamma", {DL}, 0.1f);
        }
        add("a.codec.pre_norm.weight", {DL}, 1.0f);
        // the VQ searches with normalized codebooks (the converter normalizes them); random rows of unit noise
        // are close enough to the sphere for the argmax
        add("a.codec.vq.first.in_proj.weight", {DL, DQ}, -0.3f);
        add("a.codec.vq.first.in_proj.bias", {DQ}, 0.0f);
        add("a.codec.vq.first.codebook.weight", {DQ, TINY_FISH_SEMANTIC}, -1.0f);
        add("a.codec.vq.rest.in_proj.weight", {DL, DQ, TINY_FISH_CODEBOOKS - 1}, -0.3f);
        add("a.codec.vq.rest.in_proj.bias", {DQ, TINY_FISH_CODEBOOKS - 1}, 0.0f);
        add("a.codec.vq.rest.codebook.weight", {DQ, TINY_FISH_RESIDUAL, TINY_FISH_CODEBOOKS - 1}, -1.0f);
    }
    const bool ok = write_gguf_whole(g, path);
    gguf_free(g);
    ggml_free(ctx);
    return ok ? path : std::string();
}

} // namespace jllama_test
