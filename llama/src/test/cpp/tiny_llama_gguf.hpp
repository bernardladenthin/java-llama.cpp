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
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <memory>
#include <random>
#include <cstdio>
#include <cstring>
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

constexpr size_t MIB = 1024 * 1024;

// llama_token_type, as tokenizer.ggml.token_type holds it
enum token_type : int32_t { PIECE_NORMAL = 1, PIECE_UNKNOWN = 2, PIECE_CONTROL = 3, PIECE_BYTE = 6 };
constexpr const char *SPACE_PIECE = "\xE2\x96\x81"; // U+2581, the space of SentencePiece, Unigram and WordPiece
// the BOS and the default EOS of the byte vocabulary, whose token ids are the bytes
constexpr uint32_t BYTE_BOS = '<', BYTE_EOS = '>';

constexpr float WEIGHT_SIGMA = 0.1f;   // the spread of a weight matrix
constexpr float NOISE = -WEIGHT_SIGMA; // the same as the value of noise_or(), whose negative values are a spread
constexpr float LAYER_SCALE = 0.1f;    // the layer scales and ConvNeXt gammas of the codecs
constexpr float NORM_EPS = 1e-5f;      // the epsilon of the norms

// the prefix of a layer's tensors
inline std::string block(int il) { return "blk." + std::to_string(il) + "."; }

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

// The F32 values of a tensor the generator made.
inline float *f32_data(ggml_tensor *t) { return static_cast<float *>(t->data); }
inline void scale_values(ggml_tensor *t, float factor) {
    float *data = f32_data(t);
    for (int64_t i = 0; i < ggml_nelements(t); ++i) {
        data[i] *= factor;
    }
}

// Keep the generated tokens printable ASCII (never BOS/EOS): the output rows of every other
// byte are scaled to almost nothing, so greedy sampling over random logits lands on an ASCII
// byte with overwhelming probability. That matters for the streaming test -- a byte >= 0x80 is
// an incomplete UTF-8 sequence, which the server holds back instead of sending as a partial
// result, and a random model that happens to emit only those streams no partial chunk at all.
inline void confine_output_to_ascii(ggml_tensor *output) {
    auto *data = f32_data(output);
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
    // The alignment of the tensor data, a power of two, which every file of the model names (general.alignment);
    // 0: ggml's default of 32, and no key.
    uint32_t alignment = 0;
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
    // arch "quark": the key and value heads of the sliding-window layers (0: n_head_kv), which the converter writes
    // per layer next to the global layers' n_head_kv (num_local_key_value_heads, num_key_value_heads)
    int n_head_kv_swa = 0;
    // arch "gemma4": the last n_kv_shared layers keep no KV of their own and read the KV of the last
    // layer before them with the same attention type (a sliding-window one or a full one).
    int n_kv_shared = 0;
    // arch "gemma4": how many frequency pairs of a full-attention head RoPE rotates; rope_freqs holds 1 for
    // them and 1e30 for the rest, as the converter writes it for a partial rotation (-1: every pair, all ones).
    int rope_freqs_rotated = -1;
    // arch "gemma4": the width of the per-layer embeddings (0: none), as the small models have them (E2B, E4B): an
    // embedding table with a row of n_layer slices per token, a projection of the token embedding to the same shape,
    // and in every layer a gate, a projection back and a norm.
    int n_embd_per_layer = 0;

  private:
    // the spec a factory starts from: the defaults with its architecture and prefix
    static tiny_model_spec of(const std::string &arch, const std::string &prefix) {
        tiny_model_spec spec;
        spec.prefix = prefix;
        spec.arch = arch;
        return spec;
    }
    // an attention window of `window` positions in the layers pattern marks with 1
    void sliding(int window, std::vector<uint32_t> pattern) {
        n_swa = window;
        swa_pattern = std::move(pattern);
    }

  public:
    // a mixture of n experts, `used` of which answer each token
    void experts(int n, int used) {
        n_expert = n;
        n_expert_used = used;
    }

    // The plain decoder, and the same as a mixture of four experts, two of which answer each token.
    static tiny_model_spec llama(const std::string &prefix) { return of("llama", prefix); }
    static tiny_model_spec llama_moe(const std::string &prefix) {
        tiny_model_spec spec = llama(prefix);
        spec.experts(4, 2);
        return spec;
    }

    // Qwen3-VL's text decoder (arch "qwen3vl"): the llama decoder with a norm on the query and key
    // heads, as hy_v3 has, and interleaved M-RoPE over rope.dimension_sections, where a token of a
    // text-only prompt has the position [p, p, p, 0]. Without the vision tower and without deepstack
    // layers, as a GGUF of the text model is.
    static tiny_model_spec qwen3vl(const std::string &prefix = "jllama-qwen3vl") { return of("qwen3vl", prefix); }

    // Qwen2-VL's text decoder (arch "qwen2vl"): the llama decoder with M-RoPE over rope.dimension_sections,
    // without the query and key norms of Qwen3-VL.
    static tiny_model_spec qwen2vl(const std::string &prefix = "jllama-qwen2vl") { return of("qwen2vl", prefix); }

    // Apertus: the llama decoder with a norm on the query and key heads and a feed-forward without a
    // gate, whose activation is xIELU with its four parameters per layer (written as arrays). With
    // vocab_out above 0 the output layer covers the first vocab_out tokens only, as Apertus v1.5's.
    static tiny_model_spec apertus(int vocab_out = 0, const std::string &prefix = "jllama-apertus") {
        tiny_model_spec spec = of("apertus", prefix);
        spec.n_vocab_out = vocab_out;
        return spec;
    }

    // A decoder with one MTP block, which --spec-type draft-mtp drafts with.
    static tiny_model_spec mtp(const std::string &prefix = "jllama-mtp") {
        tiny_model_spec spec = of("hy_v3", prefix);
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
    // bitnet: the factor of the feed-forward's gate matrices
    float ffn_gate_factor = 1.0f;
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
    // Granite (archs "granite", "granitemoe" and "graniteswitch"): the logits divided by logit_scale, the output of
    // every sublayer multiplied by residual_scale, the token embedding by embedding_scale, and the attention's scores
    // by attention_scale instead of 1/sqrt(head_dim). 0 writes no key (logit_scale is one llama.cpp requires).
    float logit_scale = 0.0f;
    float residual_scale = 0.0f;
    float embedding_scale = 0.0f;
    float attention_scale = 0.0f;
    // graniteswitch: the control tokens that turn on the embedded LoRA adapters, one adapter of rank switch_rank
    // each, and the tokens the model embeds in their place.
    std::vector<std::string> switch_tokens = {};
    std::vector<int32_t> switch_substitutes = {};
    int switch_rank = 4;
    // rope.dimension_count when above 0, else head_dim (plamo2: none, as its converter writes it)
    uint32_t rope_dimension_count = 0;
    // glm-dsa and glm-loop: per trunk layer, 1 scores the keys with an indexer of its own ("full"), 0 reads the keys
    // the last full layer kept ("shared"). minimax-m3: 1 is a sparse layer with an indexer, 0 a dense one without.
    std::vector<uint32_t> indexer_types = {};
    // whether the file says so (attention.indexer.types); a MiniMax M3 file may lack the key
    bool indexer_types_key = true;
    // The width of the indexer's heads. For glm-dsa and glm-loop 64 is the narrowest llama.cpp runs, the size of the
    // smallest Hadamard matrix it rotates the indexer's queries and keys with; the released models have 128.
    int indexer_key_length = 64;
    // minimax-m3: the indexer ranks blocks of indexer_block_size positions and keeps indexer_top_k of them per query,
    // the last indexer_local_blocks always among them
    uint32_t indexer_block_size = 4;
    uint32_t indexer_local_blocks = 1;
    // minimax-m3: the query heads of the indexer; 0 is one per key head, the only number llama.cpp runs
    int indexer_n_head = 0;
    // glm-loop: the layers [loop_start, loop_end) run twice. Each pass is gated: the pass's output is its input plus
    // beta times what the pass changed, beta = sigmoid(gate . rms_norm(input) + bias), one gate and bias per pass.
    // The gates are alternating +-loop_gate_weight and draw no random numbers, so a glm-dsa of the same shape has the
    // same weights; with loop_gate_weight 0 and the biases {40, -200} beta is exactly 1 and 0.
    int loop_start = 0;
    int loop_end = 0;
    float loop_gate_weight = 0.0f;
    std::vector<float> loop_gate_bias = {0.0f, 0.0f};
    // glm-dsa, glm-loop and nemochonk: how many keys the lightning indexer keeps per query, minimax-m3: how many
    // blocks (attention.indexer.top_k). For nemochonk it engages only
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
        tiny_model_spec spec = of("cohere2", prefix);
        // a sliding-window layer and a full-attention one: Cohere2's own pattern of 4 makes both layers of a
        // two-layer model sliding, and the full-attention path (its iSWA cache's non-SWA half, the layer
        // without RoPE) ran in no test (TODO GN8)
        spec.sliding(window, {1, 0});
        return spec;
    }

    // Domyn Edge (b12568, #32559): a sliding-window layer, a full-attention one, another sliding-window
    // one, the sliding-window heads half as wide and rotated by RoPE, the full-attention ones without
    // positions; a norm on the keys with a weight and one on the queries without, and a norm after the
    // attention and after the feed-forward (sandwich).
    static tiny_model_spec domyn_edge(int window = 8, const std::string &prefix = "jllama-domyn-edge") {
        tiny_model_spec spec = of("domynedge", prefix);
        spec.n_layer = 3;
        spec.sliding(window, {1, 0, 1});
        spec.head_dim_swa = spec.head_dim / 2;
        return spec;
    }

    // Quark (b13559, #34041) in the converter's layout (conversion/quark.py) and the pattern of upstream's
    // test-llama-archs.cpp: three local layers and a global one. A local layer runs a sliding-window attention with
    // a sink per head and plain RoPE (rope.freq_base_swa) next to LFM2's gated short convolution, blended by
    // local_mix (the share of the attention); the global layer a full attention whose RoPE takes rope.freq_base and
    // the frequency factors of rope_freqs. Every layer after the first mixes layer 0's values into its own (the
    // value residual: attn_value_res_z and attn_value_res_lambda), norms its queries and keys per head, and has
    // sandwich norms and a gated ReLU^2 feed-forward; an input norm after the token embedding, the output tied to
    // it. The local layers keep two key and value heads, the global one one, so the value residual's shapes differ
    // between them.
    static tiny_model_spec quark(int window = 8, const std::string &prefix = "jllama-quark") {
        tiny_model_spec spec = of("quark", prefix);
        spec.n_layer = 4;
        spec.sliding(window, {1, 1, 1, 0});
        spec.n_head_kv = 1;
        spec.n_head_kv_swa = 2;
        return spec;
    }

    // Qwen (v1, arch "qwen"): the decoder with one QKV matrix and its bias, NeoX RoPE and a feed-forward whose
    // matrices are n_ff / 2 wide, as its loader reads them; every head its own key and value head.
    static tiny_model_spec qwen1(const std::string &prefix = "jllama-qwen1") {
        tiny_model_spec spec = of("qwen", prefix);
        spec.n_head_kv = spec.n_head;
        return spec;
    }

    // OLMo 2: no norm before the attention or the feed-forward, a norm after each (post_attention_norm,
    // post_ffw_norm, added to the residual), and norms on the queries and keys over their whole width
    // (n_head * head_dim, n_head_kv * head_dim) instead of per head.
    static tiny_model_spec olmo2(const std::string &prefix = "jllama-olmo2") { return of("olmo2", prefix); }

    // Gemma 4, dense and without per-layer embeddings (gemma4_ple has them): sliding, full, sliding, full layer, the
    // last two sharing the KV of the first two (layer 2 reads layer 0's, layer 3 layer 1's), the sliding-window heads
    // half as wide; norms on the queries and keys, sandwich norms, a GELU feed-forward, the output tied to the token
    // embedding.
    static tiny_model_spec gemma4(int window = 8, const std::string &prefix = "jllama-gemma4") {
        tiny_model_spec spec = of("gemma4", prefix);
        spec.n_layer = 4;
        spec.sliding(window, {1, 0, 1, 0});
        spec.head_dim_swa = spec.head_dim / 2;
        spec.n_kv_shared = 2;
        return spec;
    }

    // Gemma 4 with per-layer embeddings, the shape of the E2B and E4B models: gemma4() plus a slice of 8 values per
    // token and layer. The matrices they add are drawn after the others of a layer, so it is another model.
    static tiny_model_spec gemma4_ple(int window = 8, const std::string &prefix = "jllama-gemma4-ple") {
        tiny_model_spec spec = gemma4(window, prefix);
        spec.n_embd_per_layer = 8;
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
        tiny_model_spec spec = of("rwkv7", prefix);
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
    static tiny_model_spec recurrent(const std::string &prefix = "jllama-mamba") { return of("mamba", prefix); }

    // Qwen3-Next: a gated delta net (layer 0) and gated attention (layer 1), both with a mixture of
    // experts and a shared expert behind them; the delta net reads its projections from attn_qkv and
    // attn_gate (the converter's layout, not the legacy ssm_in).
    static tiny_model_spec qwen3next(const std::string &prefix = "jllama-qwen3next") {
        tiny_model_spec spec = of("qwen3next", prefix);
        spec.n_head_kv = 2;
        spec.experts(2, 1);
        return spec;
    }

    // Qwen3.5: the delta net (layer 0) and the gated attention (layer 1) of Qwen3-Next, but a dense
    // feed-forward, separate beta and alpha projections and RoPE in sections, and with n_layer_nextn
    // MTP blocks after them (a gated attention block each, plus the projection that joins a token
    // embedding with the trunk's hidden state). It is one of the architectures llama.cpp rolls a
    // recurrent state back for (llm_arch_supports_rs_rollback): a draft that needs it (draft-mtp,
    // n_rs_seq > 0) has the delta net replay the kept tokens since b12676 (rs_replay).
    static tiny_model_spec qwen35(const std::string &prefix = "jllama-qwen35", int n_layer_nextn = 0) {
        tiny_model_spec spec = of("qwen35", prefix);
        spec.n_head_kv = 2;
        spec.n_layer_nextn = n_layer_nextn;
        return spec;
    }

    // Qwen3.5 as a mixture of experts (arch "qwen35moe"): the layers of qwen35() with the experts of qwen3next(),
    // their gated shared expert included, in the trunk and in the MTP block.
    static tiny_model_spec qwen35moe(const std::string &prefix = "jllama-qwen35moe", int n_layer_nextn = 0) {
        tiny_model_spec spec = qwen35(prefix, n_layer_nextn);
        spec.arch = "qwen35moe";
        spec.experts(4, 2);
        return spec;
    }

    // The text model of MiniCPM-o 5.5 (b13762) and MiniCPM-V 4.7: a Qwen3.5 mixture of experts whose rope.section_order
    // is zyxt, since mtmd puts the time of a tiled picture into slot z and keeps slot t for the KV cache, with the
    // control tokens mtmd looks up for the picture and its tiles.
    static tiny_model_spec minicpm_o55(const std::string &prefix = "jllama-minicpm-o55") {
        tiny_model_spec spec = qwen35moe(prefix);
        spec.special = {"<image>", "</image>", "<slice>", "</slice>"};
        spec.extra_str = {{"rope.section_order", "zyxt"}};
        return spec;
    }

    // ZAYA1 (Zyphra, b12517): every layer a CCA attention -- the queries and keys of the last two
    // positions convolved (kernel 2, a recurrent state), the second of the two value heads the previous
    // token's -- and a mixture of experts behind a router MLP that can also skip the experts (one class
    // more than experts), with learned residual scales around both. Top-1 routing, 2 kv heads.
    static tiny_model_spec zaya1(const std::string &prefix = "jllama-zaya1") {
        tiny_model_spec spec = of("zaya1", prefix);
        spec.n_head_kv = 2;
        spec.experts(2, 1);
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
        tiny_model_spec spec = of("minicpm5_moe", prefix);
        spec.n_head_kv = 2;
        spec.experts(4, 2);
        return spec;
    }

    // Ergo (Amazon-FMR, b12938, #33485): a sliding-window layer with RoPE, a full-attention one without
    // positions (NoPE), another sliding-window one; norms on the query and key heads, a norm after the attention
    // and after the feed-forward (sandwich), each residual branch's input multiplied by a learned scale per
    // channel (attn_resid_scale, ffn_resid_scale); a leading dense block (layer 0, up and down with ReLU^2, no
    // gate) and behind it four experts with a norm on each expert's output (ffn_post_exp_norm) behind a sigmoid
    // router with a selection bias, plus a shared expert with a norm of its own. Top-2 routing, 2 kv heads.
    static tiny_model_spec ergo(int window = 8, const std::string &prefix = "jllama-ergo") {
        tiny_model_spec spec = of("ergo", prefix);
        spec.n_layer = 3;
        spec.n_head_kv = 2;
        spec.experts(4, 2);
        spec.sliding(window, {1, 0, 1});
        return spec;
    }

    // Spark-X2.5 and X2.6 (arch "spark2_5"), in the layout of upstream's converter (Spark2_5Model in
    // conversion/spark2_5.py): one QKV matrix, sliding-window layers (0 and 2) next to a full-attention one (1), each
    // type rotating with a base of its own (rope.freq_base_swa, rope.freq_base), a sigmoid gate per head on the
    // attention's output and an exact GELU in the gated feed-forward. 2 kv heads.
    static tiny_model_spec spark2_5(int window = 8, const std::string &prefix = "jllama-spark2-5") {
        tiny_model_spec spec = of("spark2_5", prefix);
        spec.n_layer = 3;
        spec.n_head_kv = 2;
        spec.fused_qkv = true;
        spec.sliding(window, {1, 0, 1});
        return spec;
    }

    // K-EXAONE (arch "exaone-moe"), in the layout of upstream's converter (ExaoneMoEModel in conversion/exaone.py):
    // sliding-window layers with RoPE (0 and 2) next to a full-attention one without positions (1), a norm on the query
    // and key heads, a leading dense block, then four experts behind a sigmoid router with a selection bias, plus a
    // shared expert. The MTP blocks that follow (b13799, #36005) are dense, have an output norm of their own, and
    // rotate although they attend to every position. Top-2 routing, 2 kv heads.
    static tiny_model_spec exaone_moe(int window = 8, const std::string &prefix = "jllama-exaone-moe",
                                      int n_layer_nextn = 0) {
        tiny_model_spec spec = of("exaone-moe", prefix);
        spec.n_layer = 3;
        spec.n_head_kv = 2;
        spec.experts(4, 2);
        spec.sliding(window, {1, 0, 1});
        spec.n_layer_nextn = n_layer_nextn;
        spec.swa_pattern.resize(spec.n_layer + n_layer_nextn, 0); // full attention in the MTP blocks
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
        tiny_model_spec spec = of("deepseek2", prefix);
        spec.n_layer = 3;
        spec.n_head_kv = 1; // the latent is one head (the converter writes num_key_value_heads 1)
        spec.experts(4, 2);
        return spec;
    }

    // MiniMax M3 (arch "minimax-m3"), in the layout of upstream's converter (MiniMaxM3Model in conversion/minimax.py):
    // two key and value heads for four query heads with a norm each, of whose eight dimensions RoPE rotates four, a
    // leading dense block, then four experts behind a sigmoid router with a selection bias, plus a shared expert. The
    // layers with an indexer of their own (one query head per key head, one key per position) attend to indexer_top_k
    // blocks of positions: the current one and the best of the others. In M3 the leading dense layer has none; M3.1 has
    // one in every layer (indexer_types {1, 1, 1}). Top-2 routing.
    static tiny_model_spec minimax_m3(const std::string &prefix = "jllama-minimax-m3") {
        tiny_model_spec spec = of("minimax-m3", prefix);
        spec.n_layer = 3;
        spec.n_head_kv = 2;
        spec.experts(4, 2);
        spec.rope_dimension_count = 4;
        spec.indexer_types = {0, 1, 1};
        spec.indexer_key_length = 12; // apart from a head's 8 and the 4 rotated dimensions
        spec.indexer_top_k = 2;
        return spec;
    }

    // GLM-5.2 (arch "glm-dsa"), in the layout of upstream's converter (GlmMoeDsaModel in conversion/glm.py): the
    // decoder of deepseek2 behind DeepSeek's sparse attention -- a lightning indexer of its own small query and key
    // heads (indexer.attn_q_b, attn_k, a LayerNorm, a weight per head from indexer.proj) scores the cached keys, and
    // the attention sees the indexer_top_k best only. Layers 0 and 2 have an indexer ("full"), 1, 3 and 4 share the
    // keys the last full layer kept. With n_layer_nextn 1 an MTP block without an indexer follows.
    static tiny_model_spec glm_dsa(const std::string &prefix = "jllama-glm-dsa", int n_layer_nextn = 0) {
        tiny_model_spec spec = of("glm-dsa", prefix);
        spec.n_layer = 5;
        spec.n_head_kv = 1;
        spec.experts(4, 2);
        spec.indexer_types = {1, 0, 1, 0, 0};
        spec.n_layer_nextn = n_layer_nextn;
        return spec;
    }

    // GLM-5.4 (arch "glm-loop", b13688 #35707; GlmLoopModel in conversion/glm.py): glm_dsa whose layers 2 and 3 run
    // twice. The second pass reads the keys its layer kept in the first one and a window of `window` positions of its
    // own keys in one softmax, and each pass is gated (loop_gate_weight).
    static tiny_model_spec glm_loop(int window = 8, const std::string &prefix = "jllama-glm-loop") {
        tiny_model_spec spec = glm_dsa(prefix);
        spec.arch = "glm-loop";
        spec.n_swa = window;
        spec.loop_start = 2;
        spec.loop_end = 4;
        spec.loop_gate_weight = 0.1f;
        spec.loop_gate_bias = {0.5f, 1.0f};
        return spec;
    }

    // PLaMo 2 (arch "plamo2"), in the layout of upstream's converter (Plamo2Model in conversion/plamo.py): Mamba
    // layers (0 and 2) with a scalar decay per head and norms on dt, B and C next to an attention layer (1) with one
    // QKV matrix and a norm per query and key head, sandwich norms, a SwiGLU from one matrix. The head counts are per
    // layer, 0 for the Mamba layers -- the first one as in the released models --, and the file names the head's size
    // (attention.key_length) but no rope.dimension_count.
    static tiny_model_spec plamo2(const std::string &prefix = "jllama-plamo2") {
        tiny_model_spec spec = of("plamo2", prefix);
        spec.n_layer = 3;
        spec.n_head_kv = 2;
        return spec;
    }

    // GroveMoE (arch "grovemoe"): the decoder with norms on the query and key heads and NeoX RoPE, and a mixture
    // of four experts in two groups of two, each group with an adjugate expert (see experts_per_group). Top-2.
    static tiny_model_spec grovemoe(const std::string &prefix = "jllama-grovemoe") {
        tiny_model_spec spec = of("grovemoe", prefix);
        spec.n_head_kv = 2;
        spec.experts(4, 2);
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
        tiny_model_spec spec = of("nemochonk", prefix);
        spec.n_layer = 3;
        spec.n_head_kv = 1;
        spec.experts(4, 2);
        spec.n_layer_nextn = n_layer_nextn;
        return spec;
    }

    // Llama 4 (arch "llama4"): the llama decoder with every second layer a mixture of four experts behind a
    // sigmoid router (top-1, as the real models) plus a shared expert, the others dense (interleave_moe_layer_step
    // 2); four layers, so that the real models' pattern leaves the last one without RoPE.
    static tiny_model_spec llama4(const std::string &prefix = "jllama-llama4") {
        tiny_model_spec spec = of("llama4", prefix);
        spec.n_layer = 4;
        spec.n_head_kv = 2;
        spec.experts(4, 1);
        return spec;
    }

    // Granite (arch "granite"): the llama decoder with four scales, here powers of two, so that a scale folded into
    // the weights is the same number.
    static tiny_model_spec granite(const std::string &prefix = "jllama-granite") {
        tiny_model_spec spec = of("granite", prefix);
        spec.n_head_kv = 2;
        spec.logit_scale = 0.5f;
        spec.residual_scale = 0.5f;
        spec.embedding_scale = 2.0f;
        spec.attention_scale = 0.5f;
        return spec;
    }

    // Granite with a mixture of four experts behind a softmax router and a shared expert (arch "granitemoe"). Top-2.
    static tiny_model_spec granite_moe(const std::string &prefix = "jllama-granite-moe") {
        tiny_model_spec spec = granite(prefix);
        spec.arch = "granitemoe";
        spec.experts(4, 2);
        return spec;
    }

    // Granite Switch (arch "graniteswitch"), in the layout of upstream's converter (GraniteSwitchModel in conversion/
    // granite.py): Granite with one QKV matrix and two LoRA adapters inside the model, stacked behind a zero adapter
    // at slot 0. A control token turns its adapter on for itself and every token after it (an attention head without
    // weights finds it in the KV cache), and another token is embedded in its place. The adapters are drawn after
    // every other tensor, so granite() with fused_qkv has the same weights.
    static tiny_model_spec granite_switch(const std::string &prefix = "jllama-granite-switch") {
        tiny_model_spec spec = granite(prefix);
        spec.arch = "graniteswitch";
        spec.fused_qkv = true;
        spec.switch_tokens = {"<|adapter_a|>", "<|adapter_b|>"};
        spec.switch_substitutes = {'#', '@'};
        spec.special = spec.switch_tokens;
        return spec;
    }

    // GPT-NeoX (arch "gptneox", the Pythia models): LayerNorms with biases, one QKV matrix with its bias, RoPE, a
    // feed-forward of up and down with biases and no gate, attention and feed-forward in parallel on the same input.
    // Its activation is <arch>.hidden_activation when the file names one (extra_str), else exact GELU (b13549).
    static tiny_model_spec gptneox(const std::string &prefix = "jllama-gptneox") { return of("gptneox", prefix); }

    // BitNet (arch "bitnet"): the llama decoder with a norm in front of the attention's output projection and one in
    // front of the feed-forward's down projection, the output tied to the token embedding. Its feed-forward gate runs
    // the activation the file names (<arch>.hidden_activation, "relu2" for Microsoft's b1.58 2B4T since b13795), or
    // SiLU without the key.
    static tiny_model_spec bitnet(const std::string &prefix = "jllama-bitnet", const std::string &activation = "") {
        tiny_model_spec spec = of("bitnet", prefix);
        if (!activation.empty()) {
            spec.extra_str = {{"hidden_activation", activation}};
        }
        return spec;
    }

    // A decision model of type "openjev" (see decision_type).
    static tiny_model_spec decision(const std::string &prefix = "jllama-decision") {
        tiny_model_spec spec = of("llama", prefix);
        spec.decision_type = "openjev";
        spec.n_ctx_train = 1024; // a question, its options and the state are one prompt
        return spec;
    }

    // vllm-sr's Decision 3.0 (decision type "vllm-d3"): a Qwen3.5 without causal attention, read at the last token over
    // the logits of the option codes A, B, ...; its "systemone" template is upstream's (conversion/pplx_decider.py) in
    // short: the media, the state, the question, the options. With a Qwen3-VL projector it takes images and, since
    // b13707 (#35240), videos.
    static tiny_model_spec vllm_d3(const std::string &prefix = "jllama-vllm-d3") {
        tiny_model_spec spec = qwen35(prefix);
        spec.decision_type = "vllm-d3";
        spec.causal = false;
        spec.n_ctx_train = 4096;
        spec.systemone_template =
            "{% for image in images %}{{ image }}{% endfor %}State: {{ state | tojson }}\n"
            "Question: {{ instructions | tojson }}\nOptions:{% for o in options %}\n{{ o.label }}: "
            "{{ o.key }}{% endfor %}\nAnswer: ";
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
        tiny_model_spec spec = of("llama", prefix);
        spec.n_embd = width;
        spec.head_dim = width / spec.n_head;
        spec.n_ff = 2 * width;
        return spec;
    }
};

// Writes a generated GGUF and, when the write fails part way (a full disk), removes what it left: a cut
// file under a name a test loads would be read as a model.
// A path in the test directory for a generated file: <prefix>-<run id>-<n>.gguf. The run id keeps the files of two
// test processes apart, the counter those of one; the name says nothing about the contents.
inline std::string unique_gguf_path(const std::string &prefix) {
    static std::atomic<int> counter{0};
    static const unsigned run_id = std::random_device{}();
    return (jllama_test::test_temp_directory() /
            (prefix + "-" + std::to_string(run_id) + "-" + std::to_string(counter++) + ".gguf"))
        .string();
}

inline bool write_gguf_whole(const gguf_context *g, const std::string &path) {
    if (gguf_write_to_file(g, path.c_str(), false)) {
        return true;
    }
    std::error_code ec;
    std::filesystem::remove(std::filesystem::u8path(path), ec);
    return false;
}

// An empty GGUF whose tensors will lie `alignment` bytes apart (tiny_model_spec::alignment), nullptr when it cannot be
// made. ggml takes the alignment from a file it reads only -- setting general.alignment on a context leaves its padding
// at 32 --, so an empty file with the key is written and read back.
inline gguf_context *init_empty_gguf(uint32_t alignment = 0) {
    gguf_context *g = gguf_init_empty();
    if (alignment == 0) {
        return g;
    }
    gguf_set_val_u32(g, "general.alignment", alignment);
    const std::string path = unique_gguf_path("jllama-aligned");
    const bool written = write_gguf_whole(g, path);
    gguf_free(g);
    if (!written) {
        return nullptr;
    }
    g = gguf_init_from_file(path.c_str(), {/*no_alloc*/ true, /*ctx*/ nullptr});
    std::error_code ec;
    std::filesystem::remove(path, ec);
    return g;
}

// Writes g to path and, with a shard, the shard into a directory of its own next to it (<path without .gguf>.shards/
// last-layer.gguf, an extra shard as --shard takes it), freeing the shard: path, or "" with neither file left behind
// when a write fails part way (a full disk).
inline std::string write_model_and_shard(gguf_context *g, gguf_context *shard, const std::string &path,
                                         std::string *shard_path) {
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
    if (!ok) {
        std::error_code ec;
        std::filesystem::remove(path, ec);
        if (shard_path != nullptr && !shard_path->empty()) {
            std::filesystem::remove_all(std::filesystem::path(*shard_path).parent_path(), ec);
        }
        return std::string();
    }
    return path;
}

// The spec's selection bias into the router's exp_probs_b, when it names one.
inline void set_expert_selection_bias(ggml_tensor *bias, const tiny_model_spec &spec) {
    if (spec.expert_selection_bias.empty()) {
        return;
    }
    GGML_ASSERT(static_cast<int64_t>(spec.expert_selection_bias.size()) == ggml_nelements(bias));
    std::copy(spec.expert_selection_bias.begin(), spec.expert_selection_bias.end(), static_cast<float *>(bias->data));
}

// The GGUF a generator writes: its key-value store, the ggml context its tensors live in, and the random numbers they
// are drawn from. Every tensor is F32 and
// drawn in the order it is added, so a generator that adds its tensors in one order writes the same file every time and
// on every platform (portable_normal). The three ways of filling a tensor are the three the generators always used,
// kept apart because a file depends on which one draws numbers:
//   random()   noise of `scale`, except a 1-D tensor, which is all ones and draws nothing;
//   noise_or() value < 0: noise of -value; otherwise every element is value and nothing is drawn;
//   sigma_or() value < 0: noise of `sigma`; otherwise every element is value and nothing is drawn.
// ones() and noise() are the two halves of these spelled out, fixed() a tensor of given values. A tensor goes to `to`,
// the main file unless a generator points it at a shard of its own.
class gguf_file {
  public:
    gguf_file(const std::string &arch, unsigned seed, size_t ctx_bytes = 16 * MIB, uint32_t alignment = 0)
        : gguf_file(arch, seed, ctx_bytes, alignment, true) {}
    // a file without general.architecture (an importance matrix has none)
    struct no_architecture {};
    gguf_file(no_architecture, unsigned seed, size_t ctx_bytes = 16 * MIB)
        : gguf_file(std::string(), seed, ctx_bytes, 0, false) {}
    ~gguf_file() {
        gguf_free(g);
        ggml_free(ctx);
    }
    gguf_file(const gguf_file &) = delete;
    gguf_file &operator=(const gguf_file &) = delete;

    // a key of the architecture: "<arch>.<suffix>"
    std::string key(const std::string &suffix) const { return arch_ + "." + suffix; }
    void u32(const std::string &k, uint32_t v) { gguf_set_val_u32(g, k.c_str(), v); }
    void i32(const std::string &k, int32_t v) { gguf_set_val_i32(g, k.c_str(), v); }
    void f32(const std::string &k, float v) { gguf_set_val_f32(g, k.c_str(), v); }
    void str(const std::string &k, const std::string &v) { gguf_set_val_str(g, k.c_str(), v.c_str()); }
    void flag(const std::string &k, bool v) { gguf_set_val_bool(g, k.c_str(), v); }

    // the arrays of a key
    void u32s(const std::string &k, const std::vector<uint32_t> &v) { array(k, GGUF_TYPE_UINT32, v); }
    void i32s(const std::string &k, const std::vector<int32_t> &v) { array(k, GGUF_TYPE_INT32, v); }
    void f32s(const std::string &k, const std::vector<float> &v) { array(k, GGUF_TYPE_FLOAT32, v); }
    void flags(const std::string &k, const std::vector<bool> &v) {
        array(k, GGUF_TYPE_BOOL, std::vector<int8_t>(v.begin(), v.end()));
    }
    void strs(const std::string &k, const std::vector<std::string> &v) {
        std::vector<const char *> ptrs;
        ptrs.reserve(v.size());
        for (const std::string &text : v) {
            ptrs.push_back(text.c_str());
        }
        gguf_set_arr_str(g, k.c_str(), ptrs.data(), ptrs.size());
    }
    // the epsilon of the architecture's norms: RMS norms, or LayerNorms
    void rms_norm_epsilon() { f32(key("attention.layer_norm_rms_epsilon"), NORM_EPS); }
    void layer_norm_epsilon() { f32(key("attention.layer_norm_epsilon"), NORM_EPS); }
    void bos_eos(uint32_t bos = BYTE_BOS, uint32_t eos = BYTE_EOS) {
        u32("tokenizer.ggml.bos_token_id", bos);
        u32("tokenizer.ggml.eos_token_id", eos);
    }

    // norms are ones, weights small noise
    ggml_tensor *random(const std::string &name, std::initializer_list<int64_t> ne, float sigma = WEIGHT_SIGMA) {
        return ne.size() == 1 ? fill(name, ne, 1.0f, 0.0f) : noise(name, ne, sigma);
    }
    // a norm's weight, and every other 1-D tensor random() makes: all ones, nothing drawn
    ggml_tensor *ones(const std::string &name, int64_t n) { return random(name, {n}); }
    // noise of sigma in every element, also of a 1-D tensor
    ggml_tensor *noise(const std::string &name, std::vector<int64_t> ne, float sigma) {
        return fill(name, ne, -1.0f, sigma);
    }
    ggml_tensor *fixed(const std::string &name, std::initializer_list<int64_t> ne, const std::vector<float> &values) {
        ggml_tensor *t = tensor(GGML_TYPE_F32, name, ne);
        GGML_ASSERT(static_cast<int64_t>(values.size()) == ggml_nelements(t));
        std::copy(values.begin(), values.end(), f32_data(t));
        return t;
    }
    // an I64 tensor of the given values, which draws nothing (a draft head's map d2t from its rows to token ids)
    ggml_tensor *i64_tensor(const std::string &name, const std::vector<int64_t> &values) {
        ggml_tensor *t = tensor(GGML_TYPE_I64, name, {static_cast<int64_t>(values.size())});
        std::copy(values.begin(), values.end(), static_cast<int64_t *>(t->data));
        return t;
    }
    // a tensor of any type whose bytes are all zero, for a caller to fill
    ggml_tensor *zeros(ggml_type type, const std::string &name, std::initializer_list<int64_t> ne) {
        ggml_tensor *t = tensor(type, name, ne);
        std::memset(t->data, 0, ggml_nbytes(t));
        return t;
    }
    ggml_tensor *noise_or(const std::string &name, std::vector<int64_t> ne, float value) {
        return fill(name, ne, value, value < 0 ? -value : 0.0f);
    }
    ggml_tensor *sigma_or(const std::string &name, std::vector<int64_t> ne, float value, float sigma) {
        return fill(name, ne, value, sigma);
    }
    // The add(name, ne, value) of a writer over noise_or or over sigma_or with `sigma`.
    auto noise_or_adder() {
        return [this](const std::string &name, std::vector<int64_t> ne, float value) {
            return noise_or(name, std::move(ne), value);
        };
    }
    auto sigma_or_adder(float sigma = WEIGHT_SIGMA) {
        return [this, sigma](const std::string &name, std::vector<int64_t> ne, float value) {
            return sigma_or(name, std::move(ne), value, sigma);
        };
    }
    // A SwiGLU feed-forward under the prefix p (with its trailing dot): ffn_gate and ffn_up, in x ff, and ffn_down,
    // ff x in, each noise of sigma, in that order.
    void swiglu_ffn(const std::string &p, int64_t in, int64_t ff, float sigma = WEIGHT_SIGMA) {
        noise(p + "ffn_gate.weight", {in, ff}, sigma);
        noise(p + "ffn_up.weight", {in, ff}, sigma);
        noise(p + "ffn_down.weight", {ff, in}, sigma);
    }

    // A decoder's dimensions under its architecture: context_length, embedding_length, block_count,
    // feed_forward_length, attention.head_count and attention.head_count_kv (only when n_head_kv >= 0) -- with
    // block_first, block_count first, the order of the TTS backbones' converters.
    void decoder_dims(uint32_t n_ctx, uint32_t embd, uint32_t blocks, uint32_t ff, uint32_t n_head, int n_head_kv = -1,
                      bool block_first = false) {
        if (block_first) {
            u32(key("block_count"), blocks);
        }
        u32(key("context_length"), n_ctx);
        u32(key("embedding_length"), embd);
        if (!block_first) {
            u32(key("block_count"), blocks);
        }
        u32(key("feed_forward_length"), ff);
        u32(key("attention.head_count"), n_head);
        if (n_head_kv >= 0) {
            u32(key("attention.head_count_kv"), static_cast<uint32_t>(n_head_kv));
        }
    }
    // attention.key_length<suffix> and attention.value_length<suffix>, both n (suffix "_swa": the sliding-window
    // layers')
    void head_length(uint32_t n, const std::string &suffix = "") {
        u32(key("attention.key_length" + suffix), n);
        u32(key("attention.value_length" + suffix), n);
    }

    // The projections of an attention under the prefix p (with its trailing dot): attn_q, attn_k, attn_v from `in` to
    // q_rows and kv_rows values, attn_output from q_rows to out, in that order.
    void attention(const std::string &p, int64_t in, int64_t q_rows, int64_t kv_rows, int64_t out) {
        random(p + "attn_q.weight", {in, q_rows});
        random(p + "attn_k.weight", {in, kv_rows});
        random(p + "attn_v.weight", {in, kv_rows});
        random(p + "attn_output.weight", {q_rows, out});
    }
    // the norms of the query and key heads
    void qk_norms(const std::string &p, int64_t head) {
        ones(p + "attn_q_norm.weight", head);
        ones(p + "attn_k_norm.weight", head);
    }

    // A qwen3 decoder layer under the prefix p ("blk.0."): the attention norm, the query, key, value and output
    // projections of n_head and n_kv heads of `head` values (noise 0.1), the query and key norms, the feed-forward
    // norm and the gated feed-forward of ff. Norms are ones and draw nothing.
    void qwen3_layer(const std::string &p, int64_t embd, int64_t n_head, int64_t n_kv, int64_t head, int64_t ff) {
        ones(p + "attn_norm.weight", embd);
        attention(p, embd, n_head * head, n_kv * head, embd);
        qk_norms(p, head);
        ones(p + "ffn_norm.weight", embd);
        swiglu_ffn(p, embd, ff);
    }

    // writes the file under unique_gguf_path(prefix): its path, or "" when it could not be written
    std::string write(const std::string &prefix) { return write_to(unique_gguf_path(prefix)); }
    // writes the file to path: path, or "" when it could not be written
    std::string write_to(const std::string &path) { return write_gguf_whole(g, path) ? path : std::string(); }

  private:
    gguf_file(const std::string &arch, unsigned seed, size_t ctx_bytes, uint32_t alignment, bool with_architecture)
        : arch_(arch), rng(seed), g(init_empty_gguf(alignment)), to(g) {
        GGML_ASSERT(g != nullptr);
        ggml_init_params ip = {ctx_bytes, nullptr, false};
        ctx = ggml_init(ip);
        if (with_architecture) {
            gguf_set_val_str(g, "general.architecture", arch.c_str());
        }
    }
    ggml_tensor *fill(const std::string &name, const std::vector<int64_t> &ne, float value, float sigma) {
        ggml_tensor *t = tensor(GGML_TYPE_F32, name, ne);
        const portable_normal dist(0.0f, sigma);
        float *data = f32_data(t);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            data[i] = value < 0 ? dist(rng) : value;
        }
        return t;
    }
    // a tensor of the file, its data not yet written
    ggml_tensor *tensor(ggml_type type, const std::string &name, const std::vector<int64_t> &ne) {
        ggml_tensor *t = ggml_new_tensor(ctx, type, static_cast<int>(ne.size()), ne.data());
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(to, t);
        return t;
    }
    template <class T> void array(const std::string &k, gguf_type type, const std::vector<T> &v) {
        gguf_set_arr_data(g, k.c_str(), type, v.data(), v.size());
    }

    std::string arch_;

  public:
    std::mt19937 rng;
    gguf_context *g;
    gguf_context *to; // the file the next tensor goes to
    ggml_context *ctx = nullptr;
};

// The keys of a clip projector's section ("clip.vision", "clip.audio", "clip.gen.audio"), in the orders the generators
// write them. The flag clip.has_<section>_encoder before it: "clip.gen.audio" is clip.has_gen_audio_encoder.
inline void clip_encoder_flag(gguf_file &f, const std::string &section) {
    std::string name = section.substr(std::string("clip.").size());
    std::replace(name.begin(), name.end(), '.', '_');
    f.flag("clip.has_" + name + "_encoder", true);
}
// A generator's (and lfm3a's) section: the flag, the projector type, then projection_dim, embedding_length,
// feed_forward_length, block_count, head_count, head_count_kv (only when heads_kv >= 0) and layer_norm_epsilon.
inline void clip_generator_keys(gguf_file &f, const std::string &section, const std::string &projector_type,
                                uint32_t proj, uint32_t embd, uint32_t ff, uint32_t blocks, uint32_t heads, float eps,
                                int heads_kv = -1) {
    clip_encoder_flag(f, section);
    f.str(section + ".projector_type", projector_type);
    f.u32(section + ".projection_dim", proj);
    f.u32(section + ".embedding_length", embd);
    f.u32(section + ".feed_forward_length", ff);
    f.u32(section + ".block_count", blocks);
    f.u32(section + ".attention.head_count", heads);
    if (heads_kv >= 0) {
        f.u32(section + ".attention.head_count_kv", static_cast<uint32_t>(heads_kv));
    }
    f.f32(section + ".attention.layer_norm_epsilon", eps);
}
// An encoder's dimensions: embedding_length, feed_forward_length, block_count, projection_dim, head_count,
// head_count_kv (only when heads_kv >= 0) and layer_norm_epsilon.
inline void clip_encoder_dims(gguf_file &f, const std::string &section, uint32_t embd, uint32_t ff, uint32_t blocks,
                              uint32_t proj, uint32_t heads, float eps, int heads_kv = -1) {
    f.u32(section + ".embedding_length", embd);
    f.u32(section + ".feed_forward_length", ff);
    f.u32(section + ".block_count", blocks);
    f.u32(section + ".projection_dim", proj);
    f.u32(section + ".attention.head_count", heads);
    if (heads_kv >= 0) {
        f.u32(section + ".attention.head_count_kv", static_cast<uint32_t>(heads_kv));
    }
    f.f32(section + ".attention.layer_norm_epsilon", eps);
}
// The image normalization of the vision encoders: mean and standard deviation 0.5 per channel.
inline void clip_image_mean_std(gguf_file &f) {
    const std::vector<float> mean_std(3, 0.5f);
    f.f32s("clip.vision.image_mean", mean_std);
    f.f32s("clip.vision.image_std", mean_std);
}
// The audio section of a speaker encoder that reads the waveform (VoxCPM2's AudioVAE encoder, Fish's codec encoder):
// the flag, the type, projection_dim, one mel bin, block_count, embedding_length, feed_forward_length, head_count and
// the epsilon 1e-5.
inline void clip_speaker_encoder_keys(gguf_file &f, const std::string &projector_type, uint32_t proj, uint32_t blocks,
                                      uint32_t embd, uint32_t ff, uint32_t heads) {
    f.flag("clip.has_audio_encoder", true);
    f.str("clip.audio.projector_type", projector_type);
    f.u32("clip.audio.projection_dim", proj);
    f.u32("clip.audio.num_mel_bins", 1);
    f.u32("clip.audio.block_count", blocks);
    f.u32("clip.audio.embedding_length", embd);
    f.u32("clip.audio.feed_forward_length", ff);
    f.u32("clip.audio.attention.head_count", heads);
    f.f32("clip.audio.attention.layer_norm_epsilon", NORM_EPS);
}

// A generator's vocabulary: the tokens with their token_type and the BPE merges. bytes() is the GPT-2 byte vocabulary
// most generators start from -- any leading control tokens, the 256 byte tokens of byte_tokens(), and one merge that
// never applies (two spaces are two tokens) --, to which a generator adds its own tokens; write_gpt2() writes it as
// they all do: the model, the pre-tokenizer, the tokens, their types and the merges. The token ids and flags after them
// are each generator's.
struct tiny_vocabulary {
    std::vector<std::string> tokens;
    std::vector<int32_t> types;
    std::vector<std::string> merges;
    std::vector<float> scores; // one per token, 0 unless piece() gave one; written by write_scored() only

    static tiny_vocabulary bytes(const std::vector<std::string> &leading_control = {}) {
        tiny_vocabulary v;
        for (const std::string &t : leading_control) {
            v.control(t);
        }
        for (const std::string &t : byte_tokens()) {
            v.add(t, PIECE_NORMAL);
        }
        v.merges = {"Ġ Ġ"};
        return v;
    }
    int size() const { return static_cast<int>(tokens.size()); }
    // the id of the token added
    int add(const std::string &token, int32_t type) {
        tokens.push_back(token);
        types.push_back(type);
        scores.push_back(0.0f);
        return size() - 1;
    }
    // a scored piece of a SentencePiece or Unigram vocabulary: its id
    int piece(const std::string &text, float score, int32_t type = PIECE_NORMAL) {
        const int id = add(text, type);
        scores.back() = score;
        return id;
    }
    // the 256 byte pieces <0x00> .. <0xFF> such a vocabulary falls back to (LLAMA_TOKEN_TYPE_BYTE, score 0)
    void byte_pieces() {
        for (int byte = 0; byte < 256; ++byte) {
            char name[8];
            std::snprintf(name, sizeof(name), "<0x%02X>", byte);
            piece(name, 0.0f, PIECE_BYTE);
        }
    }
    // every printable ASCII character '!' .. '~' as a piece of `score`
    void printable_ascii(float score) {
        for (char c = '!'; c <= '~'; ++c) {
            piece(std::string(1, c), score);
        }
    }
    // the pieces that reach each word from U+2581, character by character, the longer always scoring higher
    void sentencepiece_words(std::initializer_list<const char *> words) {
        for (const std::string word : words) {
            for (size_t n = 1; n <= word.size(); ++n) {
                piece(SPACE_PIECE + word.substr(0, n), -1.0f + 0.1f * static_cast<float>(n));
            }
        }
    }
    int control(const std::string &token) { return add(token, PIECE_CONTROL); }
    // the merge of left and right, and the token it builds
    int merge(const std::string &left, const std::string &right) {
        merges.push_back(left + " " + right);
        return add(left + right, PIECE_NORMAL);
    }
    int id(const std::string &token) const {
        const auto it = std::find(tokens.begin(), tokens.end(), token);
        return it == tokens.end() ? -1 : static_cast<int>(it - tokens.begin());
    }

    void write_tokens(gguf_file &f) const {
        f.strs("tokenizer.ggml.tokens", tokens);
        f.i32s("tokenizer.ggml.token_type", types);
    }
    void write_scores(gguf_file &f) const { f.f32s("tokenizer.ggml.scores", scores); }
    void write_merges(gguf_file &f) const { f.strs("tokenizer.ggml.merges", merges); }
    // a scored vocabulary as the SentencePiece and Unigram generators write one: the model, the pre-tokenizer, the
    // tokens, their scores and their types
    void write_scored(gguf_file &f, const std::string &model, const std::string &pre) const {
        f.str("tokenizer.ggml.model", model);
        f.str("tokenizer.ggml.pre", pre);
        f.strs("tokenizer.ggml.tokens", tokens);
        write_scores(f);
        f.i32s("tokenizer.ggml.token_type", types);
    }
    void write_gpt2(gguf_file &f, const std::string &pre) const {
        f.str("tokenizer.ggml.model", "gpt2");
        f.str("tokenizer.ggml.pre", pre);
        write_tokens(f);
        write_merges(f);
    }
};

// A LoRA adapter for a model of `arch`, as llama.cpp's convert_lora_to_gguf.py writes one: general.type "adapter", the
// architecture, adapter.type "lora" and the alpha, then per adapted weight its two matrices (adapt()), drawn with unit
// spread in the order they are adapted. llama-adapter.cpp wants lora_a {in, rank} and lora_b {rank, out} in ggml order,
// with a third dimension of the expert count for the experts' weights, and the model's architecture.
class tiny_lora : public gguf_file {
  public:
    tiny_lora(const std::string &arch, unsigned seed, float alpha, size_t ctx_bytes = 8 * MIB)
        : gguf_file(no_architecture(), seed, ctx_bytes) {
        str("general.type", "adapter");
        str("general.architecture", arch);
        str("adapter.type", "lora");
        f32("adapter.lora.alpha", alpha);
    }
    void adapt(const std::string &weight, std::initializer_list<int64_t> a, std::initializer_list<int64_t> b) {
        random(weight + ".lora_a", a, 1.0f);
        random(weight + ".lora_b", b, 1.0f);
    }
    // Adapts K, V and the feed-forward's output of every block of write_tiny_llama_gguf()'s model with rank RANK.
    // lora_a is {in, rank}, lora_b {rank, out} in ggml order (llama-adapter.cpp validates exactly that); an alpha of
    // RANK keeps the scale at 1.
    static constexpr int RANK = 4;
    void adapt_every_block() {
        for (int il = 0; il < N_LAYER; ++il) {
            const std::string p = block(il);
            for (const char *name : {"attn_k", "attn_v"}) {
                adapt(p + name + ".weight", {N_EMBD, RANK}, {RANK, N_HEAD_KV * HEAD_DIM});
            }
            adapt(p + "ffn_down.weight", {N_FF, RANK}, {RANK, N_EMBD});
        }
    }
};

// The snake VAE decoder of the audio generators (a.gen.vae.*, llama.cpp's mtmd_snake_vae): conv_in from `latent`
// channels, a block per stride -- snake, the transposed convolution of kernel 2 * stride, three residual units of
// two snakes and two convolutions (dilations 1, 3, 9) --, the last snake and conv_out to `out_channels`. Every
// convolution has `channels` channels. add(name, shape, value) adds a tensor: value < 0 is noise of -value, any
// other value fills it (gguf_file::noise_or, and the local helpers of the older generators). An in_proj before
// conv_in is the caller's. The product of the strides is the samples of one latent frame.
struct snake_vae_shape {
    int latent;
    int channels;
    std::vector<int> strides;
    int conv_in_kernel = 3;
    float conv_in_scale = -0.3f;
    float beta = 0.5f;
    float conv_out_scale = -0.3f;
    int out_channels = 1;
    bool out_bias = true;
};
template <class Add> void add_snake_vae(Add &&add, const snake_vae_shape &shape) {
    const std::string v = "a.gen.vae";
    const int c = shape.channels;
    const auto snake = [&](const std::string &q) {
        add(q + ".alpha", {c}, 1.0f);
        add(q + ".beta", {c}, shape.beta);
    };
    add(v + ".conv_in.weight", {shape.conv_in_kernel, shape.latent, c}, shape.conv_in_scale);
    add(v + ".conv_in.bias", {c}, 0.0f);
    for (size_t b = 0; b < shape.strides.size(); ++b) {
        const std::string q = v + ".blk." + std::to_string(b);
        snake(q + ".snake");
        add(q + ".up.weight", {2 * shape.strides[b], c, c}, -0.3f);
        add(q + ".up.bias", {c}, 0.0f);
        for (int r = 0; r < 3; ++r) {
            const std::string rq = q + ".res." + std::to_string(r);
            snake(rq + ".snake1");
            add(rq + ".conv1.weight", {7, c, c}, NOISE);
            add(rq + ".conv1.bias", {c}, 0.0f);
            snake(rq + ".snake2");
            add(rq + ".conv2.weight", {1, c, c}, NOISE);
            add(rq + ".conv2.bias", {c}, 0.0f);
        }
    }
    snake(v + ".post_snake");
    add(v + ".conv_out.weight", {7, c, shape.out_channels}, shape.conv_out_scale);
    if (shape.out_bias) {
        add(v + ".conv_out.bias", {shape.out_channels}, 0.0f);
    }
}

// The blocks of the codec decoders (code2wav of Qwen3-TTS, the Fish DAC) and of the Fish codec encoder, over an
// add(name, shape, value) as add_snake_vae's: value < 0 is noise of -value, any other value fills the tensor.
// The projections of an attention under the prefix p (with its trailing dot), as gguf_file::attention() but in the
// projectors' names (attn_out): the query, key and value projections of `in` values and the output, of `value`.
template <class Add>
void add_attention(Add &add, const std::string &p, int64_t in, int64_t q_rows, int64_t kv_rows, int64_t out,
                   float value = NOISE) {
    add(p + "attn_q.weight", {in, q_rows}, value);
    add(p + "attn_k.weight", {in, kv_rows}, value);
    add(p + "attn_v.weight", {in, kv_rows}, value);
    add(p + "attn_out.weight", {q_rows, out}, value);
}
// A transformer layer with layer scales: the two norms, the scales 0.1, the attention of `attn_rows` query, key and
// value rows and its output, and the gated feed-forward of `ff`.
template <class Add> void add_scaled_layer(Add &add, const std::string &t, int width, int attn_rows, int ff) {
    add(t + ".ln1.weight", {width}, 1.0f);
    add(t + ".ln2.weight", {width}, 1.0f);
    add(t + ".ls1.weight", {width}, LAYER_SCALE);
    add(t + ".ls2.weight", {width}, LAYER_SCALE);
    add_attention(add, t + ".", width, attn_rows, attn_rows, width);
    add(t + ".ffn_gate.weight", {width, ff}, NOISE);
    add(t + ".ffn_up.weight", {width, ff}, NOISE);
    add(t + ".ffn_down.weight", {ff, width}, NOISE);
}
// A ConvNeXt block of `c` channels: the convolution and the depthwise one (their shapes and `conv_value` the
// caller's), the norm, the two pointwise layers of 4 * c and the scale gamma 0.1.
template <class Add>
void add_convnext_block(Add &add, const std::string &u, int c, const std::vector<int64_t> &conv_ne,
                        const std::vector<int64_t> &dwconv_ne, float conv_value) {
    add(u + ".conv.weight", conv_ne, conv_value);
    add(u + ".conv.bias", {c}, 0.0f);
    add(u + ".dwconv.weight", dwconv_ne, conv_value);
    add(u + ".dwconv.bias", {c}, 0.0f);
    add(u + ".norm.weight", {c}, 1.0f);
    add(u + ".norm.bias", {c}, 0.0f);
    add(u + ".pw1.weight", {c, 4 * c}, NOISE);
    add(u + ".pw1.bias", {4 * c}, 0.0f);
    add(u + ".pw2.weight", {4 * c, c}, NOISE);
    add(u + ".pw2.bias", {c}, 0.0f);
    add(u + ".gamma", {c}, LAYER_SCALE);
}
// The DAC decoder below `w` (<w>.dac.*): the entry convolution from `c_in` to `d0` channels, a block per stride --
// the snake, the transposed convolution of kernel twice the stride that halves the channels, three residual units
// --, the last snake and the convolution to one channel.
template <class Add>
void add_dac_decoder(Add &add, const std::string &w, int c_in, int d0, const std::vector<int> &strides) {
    add(w + ".dac.entry.weight", {7, c_in, d0}, NOISE);
    add(w + ".dac.entry.bias", {d0}, 0.0f);
    int d = d0;
    for (size_t il = 0; il < strides.size(); ++il) {
        const std::string b = w + ".dac.blk." + std::to_string(il);
        add(b + ".snake.alpha", {d}, 1.0f);
        add(b + ".snake.beta", {d}, 1.0f);
        add(b + ".conv.weight", {2 * strides[il], d / 2, d}, NOISE);
        add(b + ".conv.bias", {d / 2}, 0.0f);
        d /= 2;
        for (int ir = 0; ir < 3; ++ir) {
            const std::string r = b + ".res." + std::to_string(ir);
            add(r + ".act1.alpha", {d}, 1.0f);
            add(r + ".act1.beta", {d}, 1.0f);
            add(r + ".conv1.weight", {7, d, d}, NOISE);
            add(r + ".conv1.bias", {d}, 0.0f);
            add(r + ".act2.alpha", {d}, 1.0f);
            add(r + ".act2.beta", {d}, 1.0f);
            add(r + ".conv2.weight", {1, d, d}, NOISE);
            add(r + ".conv2.bias", {d}, 0.0f);
        }
    }
    add(w + ".dac.post_snake.alpha", {d}, 1.0f);
    add(w + ".dac.post_snake.beta", {d}, 1.0f);
    add(w + ".dac.post_conv.weight", {7, d, 1}, NOISE);
    add(w + ".dac.post_conv.bias", {1}, 0.0f);
}

// The writers behind write_tiny_llama_gguf(), one per architecture the generator knows. decoder_writer writes what
// they share, in the order the file holds it -- the keys, the vocabulary, the global tensors, then the layers -- and
// is itself the plain llama decoder; an architecture overrides the steps it changes. Every tensor is drawn from one
// random stream in the order it is added, so the order of the calls is the model: a writer that adds a tensor
// earlier, or draws one the base would not, writes other weights, and the tests compare answers across these files.
// A 1-D tensor is all ones and draws nothing (add_random_tensor), which is what ones() says.
class decoder_writer {
  public:
    explicit decoder_writer(const tiny_model_spec &model)
        : spec(model), f(model.arch, 42, context_bytes(model), model.alignment),
          n_layer_all(model.n_layer + model.n_layer_nextn) {}
    virtual ~decoder_writer() = default;
    decoder_writer(const decoder_writer &) = delete;
    decoder_writer &operator=(const decoder_writer &) = delete;

    // writes the model: its path (the first file of a split one), or "" when it could not be written
    std::string write(std::string *shard_path) {
        const std::string path = unique_gguf_path(spec.prefix);
        keys();
        vocabulary();
        globals();
        const bool split = !spec.split_dir.empty();
        shard_ = shard_path != nullptr || split ? init_empty_gguf(spec.alignment) : nullptr;
        for (int il = 0; il < n_layer_all; ++il) {
            if (spec.mtp_only && il < spec.n_layer) {
                continue;
            }
            f.to = shard_ != nullptr && il == spec.n_layer - 1 ? shard_ : f.g;
            layer(il, block(il));
        }
        f.to = f.g;
        before_write();
        if (split) {
            return write_split();
        }
        gguf_context *shard = shard_;
        shard_ = nullptr;
        return write_model_and_shard(f.g, shard, path, shard_path);
    }

  protected:
    const tiny_model_spec &spec;
    gguf_file f;
    const int n_layer_all; // the trunk and the MTP blocks
    int n_vocab = 0;
    bool sentencepiece = false; // the vocabulary is scored pieces over U+2581 (SentencePiece or Unigram)

    // --- the steps an architecture overrides, in the order of the file ---

    // the keys before nextn_predict_layers
    virtual void leading_keys() {}
    // the keys of the architecture, after the shared ones and before the expert count
    virtual void arch_keys() {}
    // the trunk's output norm (an MTP sidecar has none)
    virtual bool has_output_norm() const { return true; }
    // tensors right after output_norm.weight
    virtual void output_norm_extras() {}
    // the token embedding is the output layer
    virtual bool tied_output() const { return false; }
    virtual int output_rows() const {
        return !spec.draft_vocab.empty() ? static_cast<int>(spec.draft_vocab.size()) : n_vocab;
    }
    // tensors right after the output layer
    virtual void output_extras() {}
    // tensors after the output layer's draft vocabulary and scale, before the first layer
    virtual void global_extras() {}

    // after the last layer, before the file is written: a writer may still change the values of its tensors
    virtual void before_write() {}
    // a tensor the writer added, by its name
    ggml_tensor *tensor(const std::string &name) const { return ggml_get_tensor(f.ctx, name.c_str()); }

    // one layer: the plain decoder's, whose steps are virtual again
    virtual void layer(int il, const std::string &p) {
        before_attention(p);
        if (il >= spec.n_layer) {
            nextn(p);
        }
        ones(p + "attn_norm.weight", spec.n_embd);
        if (spec.fused_qkv) {
            matrix(p + "attn_qkv.weight", {spec.n_embd, (spec.n_head + 2 * spec.n_head_kv) * spec.head_dim});
        } else {
            qkv(p, spec.head_dim);
        }
        attn_output(p, spec.head_dim);
        after_attention(p);
        if (spec.cache_scales) {
            // constants, so the random weights are those of the same model without scales
            fixed(p + "attn_k.k_scale", {1}, {spec.k_cache_scale});
            fixed(p + "attn_v.v_scale", {1}, {spec.v_cache_scale});
        }
        if (has_ffn_norm()) {
            ones(p + "ffn_norm.weight", spec.n_embd);
        }
        if (spec.n_expert > 0 && moe_layer(il)) {
            moe(p);
            return;
        }
        feed_forward(p);
    }
    virtual void before_attention(const std::string &) {}
    virtual void after_attention(const std::string &) {}
    virtual bool has_ffn_norm() const { return true; }
    virtual bool moe_layer(int) const { return true; }
    // the experts: the router needs spread-out logits, or every token takes the same experts
    virtual void moe(const std::string &p) {
        router(p, spec.n_expert);
        experts(p);
    }
    virtual void feed_forward(const std::string &p) { gated_ffn(p, spec.n_ff); }

    // --- tensors: added to the file of the current layer (the shard's for the last trunk layer) ---

    ggml_tensor *random(const std::string &name, std::initializer_list<int64_t> ne, float sigma = WEIGHT_SIGMA) {
        return f.random(name, ne, sigma);
    }
    ggml_tensor *ones(const std::string &name, int64_t n) { return f.ones(name, n); }
    ggml_tensor *fixed(const std::string &name, std::initializer_list<int64_t> ne, const std::vector<float> &values) {
        return f.fixed(name, ne, values);
    }
    // a weight matrix with the scale llama.cpp's generic loader reads next to it (see weight_scale)
    ggml_tensor *matrix(const std::string &name, std::initializer_list<int64_t> ne) {
        ggml_tensor *t = random(name, ne);
        if (spec.weight_scale == 0.0f) {
            return t;
        }
        if (spec.weight_scale_folded) {
            scale_values(t, spec.weight_scale);
            return t;
        }
        const bool per_expert = name.find("_exps.") != std::string::npos;
        const std::string base = name.substr(0, name.size() - std::string("weight").size());
        fixed(base + "scale", {per_expert ? spec.n_expert : 1},
              std::vector<float>(per_expert ? spec.n_expert : 1, spec.weight_scale));
        return t;
    }

    // the blocks the architectures share
    void qkv(const std::string &p, int head_dim) {
        matrix(p + "attn_q.weight", {spec.n_embd, spec.n_head * head_dim});
        matrix(p + "attn_k.weight", {spec.n_embd, spec.n_head_kv * head_dim});
        matrix(p + "attn_v.weight", {spec.n_embd, spec.n_head_kv * head_dim});
    }
    void attn_output(const std::string &p, int head_dim) {
        matrix(p + "attn_output.weight", {spec.n_head * head_dim, spec.n_embd});
    }
    // the frequency factors of RoPE, one tensor for every layer that reads them: plain RoPE, or the pairs past
    // spec.rope_freqs_rotated left unrotated (the converter's form of a partial rotation)
    void rope_freqs() {
        std::vector<float> freqs(spec.head_dim / 2);
        for (size_t i = 0; i < freqs.size(); ++i) {
            const bool rotated = spec.rope_freqs_rotated < 0 || static_cast<int>(i) < spec.rope_freqs_rotated;
            freqs[i] = rotated ? 1.0f : 1e30f;
        }
        fixed("rope_freqs.weight", {spec.head_dim / 2}, freqs);
    }
    void qk_norms(const std::string &p, int width) { f.qk_norms(p, width); }
    // An attention's value and output matrices, already added, drawn larger than the other matrices: at 0.1 the answer
    // hardly depends on which keys the attention sees, and neither an indexer's choice nor a window would show.
    void amplify_attention(const std::string &value, const std::string &output) {
        for (const std::string &name : {value, output}) {
            scale_values(tensor(name), 5.0f);
        }
    }
    // an MTP block's projection, which joins a token embedding with the trunk's hidden state, and its two norms
    void nextn(const std::string &p) {
        matrix(p + "nextn.eh_proj.weight", {2 * spec.n_embd, spec.n_embd});
        ones(p + "nextn.enorm.weight", spec.n_embd);
        ones(p + "nextn.hnorm.weight", spec.n_embd);
        if (nextn_head_norm()) {
            ones(p + "nextn.shared_head_norm.weight", spec.n_embd);
        }
    }
    // the MTP block normalises its output itself; without, the trunk's output norm serves both
    virtual bool nextn_head_norm() const { return false; }
    void gated_ffn(const std::string &p, int n_ff) {
        matrix(p + "ffn_gate.weight", {spec.n_embd, n_ff});
        up_down(p, spec.n_embd, n_ff);
    }
    // the up and down projections of a feed-forward from n_in to n_ff and back; suffix "_shexp": a shared expert's
    void up_down(const std::string &p, int64_t n_in, int64_t n_ff, const std::string &suffix = "") {
        matrix(p + "ffn_up" + suffix + ".weight", {n_in, n_ff});
        matrix(p + "ffn_down" + suffix + ".weight", {n_ff, n_in});
    }
    void router(const std::string &p, int n_class) { random(p + "ffn_gate_inp.weight", {spec.n_embd, n_class}, 1.0f); }
    // the router's selection bias (exp_probs_b): ones, or the spec's
    void selection_bias(const std::string &p, int n_class) {
        set_expert_selection_bias(ones(p + "exp_probs_b.bias", n_class), spec);
    }
    // the routed experts, gate, down and up
    void experts(const std::string &p) {
        matrix(p + "ffn_gate_exps.weight", {spec.n_embd, spec.n_ff, spec.n_expert});
        matrix(p + "ffn_down_exps.weight", {spec.n_ff, spec.n_embd, spec.n_expert});
        matrix(p + "ffn_up_exps.weight", {spec.n_embd, spec.n_ff, spec.n_expert});
    }
    // one shared expert as wide as a routed one, gate, up and down
    void shared_expert(const std::string &p) {
        matrix(p + "ffn_gate_shexp.weight", {spec.n_embd, spec.n_ff});
        up_down(p, spec.n_embd, spec.n_ff, "_shexp");
    }

    // --- keys ---

    // M-RoPE: half the head in four sections, as the real 24/20/20/0 of a head of 128
    void rope_sections() {
        const std::vector<int32_t> sections = {spec.head_dim / 4, spec.head_dim / 8, spec.head_dim / 8, 0};
        f.i32s(f.key("rope.dimension_sections"), sections);
    }
    void sliding_window(uint32_t n_swa) { f.u32(f.key("attention.sliding_window"), n_swa); }
    // the window and which layers have it (spec.sliding())
    void sliding_window_layers() {
        sliding_window(static_cast<uint32_t>(spec.n_swa));
        f.u32s(f.key("attention.sliding_window_pattern"), spec.swa_pattern);
    }
    // the expert widths and gating most mixtures of experts share
    void expert_ff_length() { f.u32(f.key("expert_feed_forward_length"), static_cast<uint32_t>(spec.n_ff)); }
    void normalized_expert_weights() {
        f.f32(f.key("expert_weights_scale"), 2.0f);
        f.flag(f.key("expert_weights_norm"), true);
    }
    void sigmoid_router() { f.u32(f.key("expert_gating_func"), 2); }
    // a sparse attention's indexer: its heads, their width and how much it keeps
    void indexer_keys(int heads, int key_length) {
        f.u32(f.key("attention.indexer.head_count"), static_cast<uint32_t>(heads));
        f.u32(f.key("attention.indexer.key_length"), static_cast<uint32_t>(key_length));
        f.u32(f.key("attention.indexer.top_k"), spec.indexer_top_k);
    }
    // which layers have an indexer; the converters write booleans, which the loader reads into the same array
    void indexer_types() {
        f.flags(f.key("attention.indexer.types"), {spec.indexer_types.begin(), spec.indexer_types.end()});
    }

  private:
    // the tensors are written from one context: 64 MB holds every small model, and a wide one gets twice its
    // matrices besides -- per layer and MTP block five n_embd^2 of attention (a doubled query for qwen3next and
    // qwen35) and three n_embd x n_ff of feed-forward per expert, and an MTP block's 2 n_embd x n_embd projection
    static size_t context_bytes(const tiny_model_spec &spec) {
        const size_t n_embd = static_cast<size_t>(spec.n_embd);
        const size_t wide_weights =
            sizeof(float) * (static_cast<size_t>(spec.n_layer + spec.n_layer_nextn) *
                                 (5 * n_embd * n_embd + 3 * n_embd * spec.n_ff * std::max(1, spec.n_expert)) +
                             static_cast<size_t>(spec.n_layer_nextn) * 2 * n_embd * n_embd);
        return 2 * wide_weights + 64 * MIB;
    }

    void keys() {
        leading_keys();
        if (spec.n_layer_nextn > 0) {
            f.u32(f.key("nextn_predict_layers"), static_cast<uint32_t>(spec.n_layer_nextn));
        }
        f.decoder_dims(spec.n_ctx_train, spec.n_embd, n_layer_all, spec.n_ff, spec.n_head, spec.n_head_kv);
        f.f32(f.key(spec.rms_eps_under_layer_norm_key ? "attention.layer_norm_epsilon"
                                                      : "attention.layer_norm_rms_epsilon"),
              NORM_EPS);
        f.u32(f.key("rope.dimension_count"), spec.rope_dimension_count > 0 ? spec.rope_dimension_count : spec.head_dim);
        for (const auto &kv : spec.extra_f32) {
            f.f32(f.key(kv.first), kv.second);
        }
        for (const auto &kv : spec.extra_str) {
            f.str(f.key(kv.first), kv.second);
        }
        for (const auto &kv : spec.extra_u32) {
            f.u32(f.key(kv.first), kv.second);
        }
        for (const auto &kv : spec.general_i32) {
            f.i32(kv.first, kv.second);
        }
        if (spec.n_deepstack > 0) {
            f.u32(f.key("n_deepstack_layers"), static_cast<uint32_t>(spec.n_deepstack));
        }
        arch_keys();
        if (spec.n_expert > 0) {
            f.u32(f.key("expert_count"), static_cast<uint32_t>(spec.n_expert));
            f.u32(f.key("expert_used_count"), static_cast<uint32_t>(spec.n_expert_used));
        }
        if (!spec.decision_type.empty()) {
            f.str(f.key("decision.type"), spec.decision_type);
            // the template gets the raw values of the request; what is no text is written as JSON
            f.str("tokenizer.chat_template.systemone", !spec.systemone_template.empty()
                                                           ? spec.systemone_template
                                                           : "Question: {{ instructions | tojson }}\nState: {{ state | "
                                                             "tojson }}\nOptions: {{ options | tojson }}\nAnswer: ");
        }
        if (!spec.decision_labels.empty()) {
            f.strs(f.key("decision.labels"), spec.decision_labels);
        }
        if (!spec.causal) {
            f.flag(f.key("attention.causal"), false);
        }
        if (spec.pooling_type >= 0) {
            f.u32(f.key("pooling_type"), static_cast<uint32_t>(spec.pooling_type));
        }
    }

    void vocabulary() {
        using kind = tiny_model_spec::tokenizer_kind;
        const bool unigram = spec.tokenizer == kind::UNIGRAM || spec.tokenizer == kind::UNIGRAM_BYTES;
        const bool rwkv = spec.tokenizer == kind::RWKV;
        sentencepiece = spec.tokenizer == kind::SENTENCEPIECE || spec.tokenizer == kind::SENTENCEPIECE_BYTES || unigram;
        tiny_vocabulary v;
        if (sentencepiece) {
            if (unigram) {
                v.piece("<pad>", 0.0f, PIECE_CONTROL);
                v.piece("</s>", 0.0f, PIECE_CONTROL);
                v.piece("<unk>", 0.0f, PIECE_UNKNOWN);
            } else {
                v.piece("<unk>", 0.0f, PIECE_UNKNOWN);
                v.piece("<s>", 0.0f, PIECE_CONTROL);
                v.piece("</s>", 0.0f, PIECE_CONTROL);
            }
            v.piece(SPACE_PIECE, -2.0f); // U+2581, SentencePiece's space
            v.printable_ascii(-10.0f);
            // a word is reached pair by pair, the longer piece always scoring higher
            v.sentencepiece_words({"hello", "world"});
            for (const std::string &extra : spec.extra_pieces) {
                v.piece(extra, -0.5f);
            }
            if (spec.tokenizer == kind::SENTENCEPIECE_BYTES || spec.tokenizer == kind::UNIGRAM_BYTES) {
                v.byte_pieces();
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
                v.add(name, PIECE_NORMAL);
            }
            v.add("hello", PIECE_NORMAL);
            v.add(" world", PIECE_NORMAL);
        } else {
            v = tiny_vocabulary::bytes();
            if (spec.tokenizer == kind::BPE_MERGES) {
                // the merges replace the one that never applies
                v.merges.clear();
                for (const auto &m : std::vector<std::pair<const char *, const char *>>{{"h", "e"},
                                                                                        {"l", "l"},
                                                                                        {"he", "ll"},
                                                                                        {"hell", "o"},
                                                                                        {"Ġ", "w"},
                                                                                        {"o", "r"},
                                                                                        {"Ġw", "or"},
                                                                                        {"l", "d"},
                                                                                        {"Ġwor", "ld"}}) {
                    v.merge(m.first, m.second);
                }
            }
            for (const std::string &unmerged : spec.unmerged_tokens) {
                v.add(unmerged, PIECE_NORMAL);
            }
            for (const std::string &merge : spec.extra_merges) {
                const size_t space = merge.find(' ');
                const std::string merged = merge.substr(0, space) + merge.substr(space + 1);
                v.merges.push_back(merge);
                if (v.id(merged) < 0) {
                    v.add(merged, PIECE_NORMAL);
                }
            }
        }
        for (const std::string &special : spec.special) {
            v.control(special);
        }
        n_vocab = v.size();
        if (!spec.mask_token.empty() && v.id(spec.mask_token) >= 0) {
            f.u32("tokenizer.ggml.mask_token_id", static_cast<uint32_t>(v.id(spec.mask_token)));
        }
        if (!spec.decision_state_end.empty() && v.id(spec.decision_state_end) >= 0) {
            f.u32(f.key("decision.state_end_token_id"), static_cast<uint32_t>(v.id(spec.decision_state_end)));
        }
        if (spec.eos_is_control && !sentencepiece) {
            v.types[spec.eos] = PIECE_CONTROL;
        }
        v.write_tokens(f);
        if (unigram) {
            f.str("tokenizer.ggml.model", "t5");
            v.write_scores(f);
            // what the converter writes for a SentencePiece model with add_dummy_prefix, as T5's has;
            // llama.cpp's own default for this tokenizer is no space in front of the text
            f.flag("tokenizer.ggml.add_space_prefix", true);
            f.u32("tokenizer.ggml.padding_token_id", 0);
            f.u32("tokenizer.ggml.eos_token_id", 1);
            f.u32("tokenizer.ggml.unknown_token_id", 2);
        } else if (sentencepiece) {
            f.str("tokenizer.ggml.model", "llama");
            if (!spec.metaspace_prepend_scheme.empty()) {
                f.str("tokenizer.ggml.metaspace.prepend_scheme", spec.metaspace_prepend_scheme);
            }
            v.write_scores(f);
            f.u32("tokenizer.ggml.unknown_token_id", 0);
            f.bos_eos(1, 2);
        } else if (rwkv) {
            f.str("tokenizer.ggml.model", "rwkv");
            f.bos_eos(BYTE_BOS, spec.eos);
        } else {
            f.str("tokenizer.ggml.model", "gpt2");
            f.str("tokenizer.ggml.pre", spec.pre_tokenizer);
            if (!spec.metaspace_prepend_scheme.empty()) {
                f.str("tokenizer.ggml.metaspace.prepend_scheme", spec.metaspace_prepend_scheme);
            }
            v.write_merges(f);
            f.bos_eos(BYTE_BOS, spec.eos);
        }
        if (spec.fim) {
            f.u32("tokenizer.ggml.fim_pre_token_id", 1);
            f.u32("tokenizer.ggml.fim_suf_token_id", 2);
            f.u32("tokenizer.ggml.fim_mid_token_id", 3);
            if (spec.fim_repo) {
                f.u32("tokenizer.ggml.fim_rep_token_id", 4);
                f.u32("tokenizer.ggml.fim_sep_token_id", 5);
            }
        }
    }

    void globals() {
        ggml_tensor *token_embd = random("token_embd.weight", {spec.n_embd, n_vocab});
        if (has_output_norm()) {
            ones("output_norm.weight", spec.n_embd);
        }
        output_norm_extras();
        ggml_tensor *output = tied_output() ? token_embd : random("output.weight", {spec.n_embd, output_rows()});
        output_extras();
        if (!sentencepiece && spec.draft_vocab.empty()) {
            confine_output_to_ascii(output); // token ids are bytes there; every SentencePiece piece is printable
        }
        if (!spec.draft_vocab.empty()) {
            f.i64_tensor("d2t", spec.draft_vocab);
        }
        // llama.cpp refuses an output scale on a tied output ("output scales require a separate output weight")
        if (!tied_output() && spec.weight_scale != 0.0f) {
            if (spec.weight_scale_folded) {
                scale_values(output, spec.weight_scale);
            } else {
                fixed("output.scale", {1}, {spec.weight_scale});
            }
        }
        global_extras();
    }

    std::string write_split() {
        const int32_t n_tensors = static_cast<int32_t>(gguf_get_n_tensors(f.g) + gguf_get_n_tensors(shard_));
        gguf_context *parts[] = {f.g, shard_};
        for (uint16_t no = 0; no < 2; ++no) {
            gguf_set_val_u16(parts[no], "split.no", no);
            gguf_set_val_u16(parts[no], "split.count", 2);
            gguf_set_val_i32(parts[no], "split.tensors.count", n_tensors);
        }
        const std::filesystem::path dir = std::filesystem::u8path(spec.split_dir);
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        const std::string first = utf8_string(dir / std::filesystem::u8path(spec.prefix + "-00001-of-00002.gguf"));
        const std::string second = utf8_string(dir / std::filesystem::u8path(spec.prefix + "-00002-of-00002.gguf"));
        // gguf_write_to_file opens through ggml_fopen, which reads the path as UTF-8 on Windows
        const bool written = !ec && write_gguf_whole(f.g, first) && write_gguf_whole(shard_, second);
        gguf_free(shard_);
        shard_ = nullptr;
        if (!written) {
            std::filesystem::remove(std::filesystem::u8path(first), ec);
            std::filesystem::remove(std::filesystem::u8path(second), ec);
            return std::string();
        }
        return first;
    }

    gguf_context *shard_ = nullptr; // the last trunk layer's file, for --shard and a split model
};

// --- the plain decoder with a variation ---

// HY-V3 (dense, no experts), the smallest architecture llama.cpp has a multi-token-prediction graph for: the plain
// decoder with a norm on the query and key heads; its MTP blocks follow the trunk (spec.n_layer_nextn).
class hy_v3_writer : public decoder_writer {
  public:
    using decoder_writer::decoder_writer;

  protected:
    void leading_keys() override { expert_ff_length(); }
    void before_attention(const std::string &p) override { qk_norms(p, spec.head_dim); }
};

// Qwen2-VL: the plain decoder with M-RoPE sections.
class qwen2vl_writer : public decoder_writer {
  public:
    using decoder_writer::decoder_writer;

  protected:
    void arch_keys() override { rope_sections(); }
};

// Qwen3-VL: Qwen2-VL's sections and a norm on the query and key heads.
class qwen3vl_writer : public qwen2vl_writer {
  public:
    using qwen2vl_writer::qwen2vl_writer;

  protected:
    void before_attention(const std::string &p) override { qk_norms(p, spec.head_dim); }
};

// Cohere2: sliding-window layers, no feed-forward norm, the token embedding as the output layer.
class cohere2_writer : public decoder_writer {
  public:
    using decoder_writer::decoder_writer;

  protected:
    void arch_keys() override {
        sliding_window(static_cast<uint32_t>(spec.n_swa));
        if (!spec.swa_pattern.empty()) {
            f.u32s(f.key("attention.sliding_window_pattern"), spec.swa_pattern);
        }
        f.layer_norm_epsilon();
        f.f32(f.key("logit_scale"), 1.0f);
    }
    bool tied_output() const override { return true; }
    bool has_ffn_norm() const override { return false; }
};

// Leading dense blocks, then experts behind a router with a selection bias and one shared expert.
class shared_expert_moe_writer : public decoder_writer {
  public:
    using decoder_writer::decoder_writer;

  protected:
    void arch_keys() override {
        f.u32(f.key("leading_dense_block_count"), static_cast<uint32_t>(spec.n_dense_lead));
        expert_ff_length();
        f.u32(f.key("expert_shared_count"), 1);
        normalized_expert_weights();
    }
    bool moe_layer(int il) const override { return il >= spec.n_dense_lead; }
    void moe(const std::string &p) override {
        decoder_writer::moe(p);
        selection_bias(p, spec.n_expert);
        shared_expert(p);
    }
};

// MiniCPM5 MoE: the attention output gated by sigmoid(attn_gate x) before the output projection.
class minicpm5_moe_writer : public shared_expert_moe_writer {
  public:
    using shared_expert_moe_writer::shared_expert_moe_writer;

  protected:
    void after_attention(const std::string &p) override {
        matrix(p + "attn_gate.weight", {spec.n_embd, spec.n_head * spec.head_dim});
    }
};

// Spark-X2.5 and X2.6: each head's output multiplied by a sigmoid gate of its own before the output projection.
class spark2_5_writer : public decoder_writer {
  public:
    using decoder_writer::decoder_writer;

  protected:
    void arch_keys() override { sliding_window_layers(); }
    void after_attention(const std::string &p) override {
        matrix(p + "attn_gate.weight", {spec.n_embd, spec.n_head});
        amplify_attention(p + "attn_qkv.weight", p + "attn_output.weight");
    }
};

// K-EXAONE: a norm on the query and key heads, sliding-window layers with RoPE next to full-attention ones without
// positions, and an MTP block with a dense feed-forward and a norm of its own.
class exaone_moe_writer : public shared_expert_moe_writer {
  public:
    using shared_expert_moe_writer::shared_expert_moe_writer;

  protected:
    void arch_keys() override {
        shared_expert_moe_writer::arch_keys();
        sigmoid_router();
        sliding_window_layers();
    }
    bool nextn_head_norm() const override { return true; }
    bool moe_layer(int il) const override { return il < spec.n_layer && shared_expert_moe_writer::moe_layer(il); }
    void before_attention(const std::string &p) override { qk_norms(p, spec.head_dim); }
    void layer(int il, const std::string &p) override {
        shared_expert_moe_writer::layer(il, p);
        amplify_attention(p + "attn_v.weight", p + "attn_output.weight");
    }
};

// MiniMax M3: a norm on the query and key heads, and an indexer in the layers with a sparse attention.
class minimax_m3_writer : public shared_expert_moe_writer {
  public:
    using shared_expert_moe_writer::shared_expert_moe_writer;

  protected:
    void arch_keys() override {
        shared_expert_moe_writer::arch_keys();
        sigmoid_router();
        indexer_keys(indexer_heads(), spec.indexer_key_length);
        f.u32(f.key("attention.indexer.block_size"), spec.indexer_block_size);
        f.u32(f.key("attention.indexer.local_blocks"), spec.indexer_local_blocks);
        if (spec.indexer_types_key) {
            indexer_types();
        }
    }
    int indexer_heads() const { return spec.indexer_n_head > 0 ? spec.indexer_n_head : spec.n_head_kv; }
    void before_attention(const std::string &p) override { qk_norms(p, spec.head_dim); }
    void layer(int il, const std::string &p) override {
        shared_expert_moe_writer::layer(il, p);
        amplify_attention(p + "attn_v.weight", p + "attn_output.weight");
        if (spec.indexer_types[il] != 0) {
            random(p + "indexer.q_proj.weight", {spec.n_embd, indexer_heads() * spec.indexer_key_length}, 0.5f);
            random(p + "indexer.k_proj.weight", {spec.n_embd, spec.indexer_key_length}, 0.5f);
            ones(p + "indexer.q_norm.weight", spec.indexer_key_length);
            ones(p + "indexer.k_norm.weight", spec.indexer_key_length);
        }
    }
};

// Apertus: a norm on the query and key heads, an ungated feed-forward down(xielu(up x)) with xIELU's parameters
// per layer, and an output layer that may be smaller than the vocabulary.
class apertus_writer : public decoder_writer {
  public:
    using decoder_writer::decoder_writer;

  protected:
    void arch_keys() override {
        // xIELU's parameters per layer, from the ranges the real checkpoints have
        const std::vector<float> alpha_n(n_layer_all, 0.8f), alpha_p(n_layer_all, 0.8f);
        const std::vector<float> beta(n_layer_all, 0.5f), eps(n_layer_all, -1e-6f);
        f.f32s("xielu.alpha_n", alpha_n);
        f.f32s("xielu.alpha_p", alpha_p);
        f.f32s("xielu.beta", beta);
        f.f32s("xielu.eps", eps);
        if (spec.n_vocab_out > 0) {
            f.u32(f.key("vocab_size_out"), static_cast<uint32_t>(spec.n_vocab_out));
        }
    }
    int output_rows() const override { return spec.n_vocab_out > 0 ? spec.n_vocab_out : decoder_writer::output_rows(); }
    void before_attention(const std::string &p) override { qk_norms(p, spec.head_dim); }
    void feed_forward(const std::string &p) override { up_down(p, spec.n_embd, spec.n_ff); }
};

// Llama 4: experts in every second layer, each with a shared expert as wide as a routed one.
class llama4_writer : public decoder_writer {
  public:
    using decoder_writer::decoder_writer;

  protected:
    void arch_keys() override {
        expert_ff_length();
        f.u32(f.key("interleave_moe_layer_step"), 2);
        if (spec.llama4_sliding_window >= 0) {
            sliding_window(static_cast<uint32_t>(spec.llama4_sliding_window));
        }
        if (!spec.rope_pattern.empty()) {
            f.u32s(f.key("attention.rope_pattern"), spec.rope_pattern);
        }
    }
    bool moe_layer(int il) const override { return (il + 1) % 2 == 0; }
    void moe(const std::string &p) override {
        decoder_writer::moe(p);
        shared_expert(p);
    }
};

// Granite: the four scales, and a shared expert next to the routed ones.
class granite_writer : public decoder_writer {
  public:
    using decoder_writer::decoder_writer;

  protected:
    void arch_keys() override {
        for (const auto &[name, value] :
             std::initializer_list<std::pair<const char *, float>>{{"logit_scale", spec.logit_scale},
                                                                   {"residual_scale", spec.residual_scale},
                                                                   {"embedding_scale", spec.embedding_scale},
                                                                   {"attention.scale", spec.attention_scale}}) {
            if (value != 0.0f) {
                f.f32(f.key(name), value);
            }
        }
        if (spec.n_expert > 0) {
            f.u32(f.key("expert_shared_feed_forward_length"), static_cast<uint32_t>(spec.n_ff));
        }
    }
    void moe(const std::string &p) override {
        decoder_writer::moe(p);
        shared_expert(p);
    }
};

// Granite Switch: the stacked LoRA adapters of every projection, <projection>.lora_a {in, rank, slots} and lora_b
// {rank, out, slots}, slot 0 all zero.
class granite_switch_writer : public granite_writer {
  public:
    using granite_writer::granite_writer;

  protected:
    void arch_keys() override {
        granite_writer::arch_keys();
        f.u32(f.key("adapters.count"), static_cast<uint32_t>(spec.switch_tokens.size()));
        f.u32(f.key("adapters.lora_rank"), static_cast<uint32_t>(spec.switch_rank));
        f.f32(f.key("adapters.router_gain"), 15.0f); // the converter's default
    }
    void before_write() override {
        // the special tokens are the vocabulary's last
        std::vector<int32_t> activate;
        for (const std::string &token : spec.switch_tokens) {
            const auto at = std::find(spec.special.begin(), spec.special.end(), token);
            activate.push_back(static_cast<int32_t>(n_vocab - std::distance(at, spec.special.end())));
        }
        f.i32s(f.key("adapters.token_ids_activate"), activate);
        f.i32s(f.key("adapters.token_ids_substitute"), spec.switch_substitutes);
        const int64_t n = spec.n_embd, ff = spec.n_ff;
        const int64_t q = spec.n_head * spec.head_dim, kv = spec.n_head_kv * spec.head_dim;
        for (int il = 0; il < spec.n_layer; ++il) {
            const std::string p = block(il);
            adapters(p + "attn_q", n, q);
            adapters(p + "attn_k", n, kv);
            adapters(p + "attn_v", n, kv);
            adapters(p + "attn_output", q, n);
            adapters(p + "ffn_gate", n, ff);
            adapters(p + "ffn_up", n, ff);
            adapters(p + "ffn_down", ff, n);
        }
    }

  private:
    void adapters(const std::string &projection, int64_t in, int64_t out) {
        const int64_t slots = static_cast<int64_t>(spec.switch_tokens.size()) + 1;
        for (ggml_tensor *t : {random(projection + ".lora_a", {in, spec.switch_rank, slots}, 0.3f),
                               random(projection + ".lora_b", {spec.switch_rank, out, slots}, 0.3f)}) {
            std::fill_n(f32_data(t), t->ne[0] * t->ne[1], 0.0f);
        }
    }
};

// --- attention decoders with layers of their own ---

// Qwen (v1): one QKV matrix with a bias, a feed-forward of n_ff / 2 (the loader's halves).
class qwen1_writer : public decoder_writer {
  public:
    using decoder_writer::decoder_writer;

  protected:
    void layer(int, const std::string &p) override {
        const int n = spec.n_embd;
        ones(p + "attn_norm.weight", n);
        matrix(p + "attn_qkv.weight", {n, 3 * n});
        ones(p + "attn_qkv.bias", 3 * n);
        matrix(p + "attn_output.weight", {n, n});
        ones(p + "ffn_norm.weight", n);
        gated_ffn(p, spec.n_ff / 2);
    }
};

// BitNet: a norm before each projection back to the width of the model, the output tied.
class bitnet_writer : public decoder_writer {
  public:
    using decoder_writer::decoder_writer;

  protected:
    bool tied_output() const override { return true; }
    void after_attention(const std::string &p) override { ones(p + "attn_sub_norm.weight", spec.n_embd); }
    void feed_forward(const std::string &p) override {
        ones(p + "ffn_sub_norm.weight", spec.n_ff);
        decoder_writer::feed_forward(p);
        scale_values(tensor(p + "ffn_gate.weight"), spec.ffn_gate_factor);
    }
};

// GPT-NeoX: LayerNorms with a bias, one QKV matrix, a parallel residual and an ungated feed-forward with biases.
class gptneox_writer : public decoder_writer {
  public:
    using decoder_writer::decoder_writer;

  protected:
    void arch_keys() override {
        f.layer_norm_epsilon();
        f.flag(f.key("use_parallel_residual"), true);
    }
    void global_extras() override { ones("output_norm.bias", spec.n_embd); }
    void layer(int, const std::string &p) override {
        const int n = spec.n_embd;
        for (const char *norm : {"attn_norm", "ffn_norm"}) {
            ones(p + norm + ".weight", n);
            ones(p + norm + ".bias", n);
        }
        matrix(p + "attn_qkv.weight", {n, 3 * n});
        ones(p + "attn_qkv.bias", 3 * n);
        matrix(p + "attn_output.weight", {n, n});
        ones(p + "attn_output.bias", n);
        // drawn larger than the other matrices, so that the activation decides something
        random(p + "ffn_up.weight", {n, spec.n_ff}, 1.0f);
        ones(p + "ffn_up.bias", spec.n_ff);
        random(p + "ffn_down.weight", {spec.n_ff, n}, 1.0f);
        ones(p + "ffn_down.bias", n);
    }
};

// OLMo 2: norms after the attention and the feed-forward instead of before, and norms on the query and key over
// the whole width.
class olmo2_writer : public decoder_writer {
  public:
    using decoder_writer::decoder_writer;

  protected:
    void layer(int, const std::string &p) override {
        qkv(p, spec.head_dim);
        attn_output(p, spec.head_dim);
        ones(p + "attn_q_norm.weight", spec.n_head * spec.head_dim);
        ones(p + "attn_k_norm.weight", spec.n_head_kv * spec.head_dim);
        ones(p + "post_attention_norm.weight", spec.n_embd);
        gated_ffn(p, spec.n_ff);
        ones(p + "post_ffw_norm.weight", spec.n_embd);
    }
};

// Gemma 4: sliding-window layers with heads of their own width, the last layers reading the KV of earlier ones,
// sandwich norms, the token embedding as the output layer, RoPE frequency factors for the full-attention layers, and
// the per-layer embeddings of the small models.
class gemma4_writer : public decoder_writer {
  public:
    using decoder_writer::decoder_writer;

  protected:
    void arch_keys() override {
        sliding_window_layers();
        f.u32(f.key("attention.shared_kv_layers"), static_cast<uint32_t>(spec.n_kv_shared));
        f.head_length(static_cast<uint32_t>(spec.head_dim_swa), "_swa");
        f.u32(f.key("rope.dimension_count_swa"), static_cast<uint32_t>(spec.head_dim_swa));
        f.u32(f.key("embedding_length_per_layer_input"), static_cast<uint32_t>(spec.n_embd_per_layer));
    }
    bool tied_output() const override { return true; }
    // the frequency factors of the full-attention layers' RoPE, and the model's half of the per-layer embeddings
    void output_extras() override {
        rope_freqs();
        if (spec.n_embd_per_layer > 0) {
            const int all_layers = spec.n_embd_per_layer * spec.n_layer;
            random("per_layer_token_embd.weight", {all_layers, n_vocab});
            matrix("per_layer_model_proj.weight", {spec.n_embd, all_layers});
            ones("per_layer_proj_norm.weight", spec.n_embd_per_layer);
        }
    }
    void layer(int il, const std::string &p) override {
        const int hd = spec.swa_pattern.at(il) != 0 ? spec.head_dim_swa : spec.head_dim;
        const bool has_kv = il < spec.n_layer - spec.n_kv_shared;
        ones(p + "attn_norm.weight", spec.n_embd);
        matrix(p + "attn_q.weight", {spec.n_embd, spec.n_head * hd});
        if (has_kv) {
            matrix(p + "attn_k.weight", {spec.n_embd, spec.n_head_kv * hd});
            matrix(p + "attn_v.weight", {spec.n_embd, spec.n_head_kv * hd});
            ones(p + "attn_k_norm.weight", hd);
        }
        attn_output(p, hd);
        ones(p + "attn_q_norm.weight", hd);
        ones(p + "post_attention_norm.weight", spec.n_embd);
        ones(p + "ffn_norm.weight", spec.n_embd);
        gated_ffn(p, spec.n_ff);
        ones(p + "post_ffw_norm.weight", spec.n_embd);
        if (spec.n_embd_per_layer > 0) {
            matrix(p + "inp_gate.weight", {spec.n_embd, spec.n_embd_per_layer});
            matrix(p + "proj.weight", {spec.n_embd_per_layer, spec.n_embd});
            ones(p + "post_norm.weight", spec.n_embd);
        }
    }
};

// Domyn Edge: sliding-window layers with heads of their own width and RoPE, full-attention ones without positions,
// a norm on the key (the query's has no weight), sandwich norms.
class domyn_edge_writer : public decoder_writer {
  public:
    using decoder_writer::decoder_writer;

  protected:
    void arch_keys() override {
        sliding_window_layers();
        // the same list: the sliding-window layers are the ones with RoPE
        f.u32s(f.key("attention.rope_pattern"), spec.swa_pattern);
        f.head_length(static_cast<uint32_t>(spec.head_dim_swa), "_swa");
        f.u32(f.key("rope.dimension_count_swa"),
              static_cast<uint32_t>(spec.n_rot_swa >= 0 ? spec.n_rot_swa : spec.head_dim_swa));
    }
    void layer(int il, const std::string &p) override {
        const int hd = spec.swa_pattern.at(il) != 0 ? spec.head_dim_swa : spec.head_dim;
        ones(p + "attn_norm.weight", spec.n_embd);
        qkv(p, hd);
        attn_output(p, hd);
        ones(p + "attn_k_norm.weight", hd); // the query's has no weight
        ones(p + "post_attention_norm.weight", spec.n_embd);
        ones(p + "ffn_norm.weight", spec.n_embd);
        gated_ffn(p, spec.n_ff);
        ones(p + "post_ffw_norm.weight", spec.n_embd);
    }
};

// Quark: local layers (a sliding-window attention with sinks next to a gated short convolution, blended by
// local_mix) and global ones (a full attention with the frequency factors), a value residual from layer 0 into
// every later layer, q/k norms per head, sandwich norms, an input norm, a tied output.
class quark_writer : public decoder_writer {
  public:
    using decoder_writer::decoder_writer;

  protected:
    static constexpr int CONV = 3; // shortconv.l_cache: the convolution's taps
    bool local(int il) const { return spec.swa_pattern.at(il) != 0; }
    int kv(int il) const { return local(il) && spec.n_head_kv_swa > 0 ? spec.n_head_kv_swa : spec.n_head_kv; }
    int head(int il) const { return local(il) && spec.head_dim_swa > 0 ? spec.head_dim_swa : spec.head_dim; }

    void arch_keys() override {
        std::vector<uint32_t> kvs;
        for (int il = 0; il < spec.n_layer; ++il) {
            kvs.push_back(static_cast<uint32_t>(kv(il)));
        }
        f.u32s(f.key("attention.head_count_kv"), kvs);
        sliding_window_layers();
        f.u32(f.key("shortconv.l_cache"), CONV);
        // required; a test that names it in extra_f32 has written it already
        const bool named =
            std::any_of(spec.extra_f32.begin(), spec.extra_f32.end(),
                        [](const std::pair<std::string, float> &entry) { return entry.first == "rope.freq_base_swa"; });
        if (!named) {
            f.f32(f.key("rope.freq_base_swa"), 1e4f);
        }
        if (spec.head_dim_swa > 0) {
            f.head_length(static_cast<uint32_t>(spec.head_dim_swa), "_swa");
        }
    }
    bool tied_output() const override { return true; } // the converter drops lm_head.weight
    void output_norm_extras() override { ones("token_embd_norm.weight", spec.n_embd); } // the input norm
    void global_extras() override { rope_freqs(); }                                     // the global layers' factors
    void layer(int il, const std::string &p) override {
        const int n = spec.n_embd, hd = head(il);
        ones(p + "attn_norm.weight", n);
        matrix(p + "attn_q.weight", {n, spec.n_head * hd});
        matrix(p + "attn_k.weight", {n, kv(il) * hd});
        matrix(p + "attn_v.weight", {n, kv(il) * hd});
        attn_output(p, hd);
        qk_norms(p, hd);
        if (il > 0) {
            // the gate logits of the layer's value heads, then their mixing logits over layer 0's heads
            matrix(p + "attn_value_res_z.weight", {n, kv(il) * (1 + kv(0))});
            random(p + "attn_value_res_lambda.weight", {kv(0), kv(il)}, 0.5f);
        }
        if (local(il)) {
            // distinct sinks: a constant would raise every head's normalisation alike
            std::vector<float> sinks(spec.n_head);
            for (int h = 0; h < spec.n_head; ++h) {
                sinks[h] = -1.0f + 0.75f * static_cast<float>(h);
            }
            fixed(p + "attn_sinks.weight", {spec.n_head}, sinks);
            random(p + "shortconv.conv.weight", {CONV, n});
            matrix(p + "shortconv.in_proj.weight", {n, 3 * n});
            matrix(p + "shortconv.out_proj.weight", {n, n});
            // half attention, half convolution: a 1-D tensor of random() would be ones, which leaves the
            // convolution out
            fixed(p + "local_mix.weight", {n}, std::vector<float>(n, 0.5f));
        }
        ones(p + "post_attention_norm.weight", n);
        ones(p + "ffn_norm.weight", n);
        gated_ffn(p, spec.n_ff);
        ones(p + "post_ffw_norm.weight", n);
    }
};

// --- mixtures of experts with layers of their own ---

// Ergo: a sliding-window layer with RoPE between full-attention ones without positions, q/k norms, sandwich norms,
// learned residual scales, a leading dense ReLU^2 block, then experts with a norm per expert output behind a
// sigmoid router with a selection bias, and a shared expert with its own norm.
class ergo_writer : public decoder_writer {
  public:
    using decoder_writer::decoder_writer;

  protected:
    void arch_keys() override {
        f.u32(f.key("leading_dense_block_count"), 1);
        expert_ff_length();
        f.u32(f.key("expert_shared_feed_forward_length"), static_cast<uint32_t>(spec.n_ff));
        normalized_expert_weights();
        // the full-attention layers are the ones without RoPE (rope_pattern = the sliding-window pattern)
        sliding_window_layers();
    }
    void layer(int il, const std::string &p) override {
        const int n = spec.n_embd;
        ones(p + "attn_norm.weight", n);
        ones(p + "post_attention_norm.weight", n);
        ones(p + "attn_resid_scale.weight", n);
        qkv(p, spec.head_dim);
        attn_output(p, spec.head_dim);
        qk_norms(p, spec.head_dim);
        ones(p + "ffn_norm.weight", n);
        ones(p + "post_ffw_norm.weight", n);
        ones(p + "ffn_resid_scale.weight", n);
        if (il == 0) { // the leading dense block
            up_down(p, n, spec.n_ff);
            return;
        }
        router(p, spec.n_expert);
        selection_bias(p, spec.n_expert);
        matrix(p + "ffn_up_exps.weight", {n, spec.n_ff, spec.n_expert});
        matrix(p + "ffn_down_exps.weight", {spec.n_ff, n, spec.n_expert});
        // one norm weight per expert, ones like every other norm
        fixed(p + "ffn_post_exp_norm.weight", {n, spec.n_expert}, std::vector<float>(n * spec.n_expert, 1.0f));
        up_down(p, n, spec.n_ff, "_shexp");
        ones(p + "ffn_post_shexp_norm.weight", n);
    }
};

// GroveMoE: q/k norms, and experts in groups (experts_per_group), each group with an adjugate expert
// (ffn_*_chexps) whose output for the chosen experts of its group is added times expert_group_scale.
class grovemoe_writer : public decoder_writer {
  public:
    using decoder_writer::decoder_writer;

  protected:
    void arch_keys() override {
        expert_ff_length();
        f.u32(f.key("expert_chunk_feed_forward_length"), static_cast<uint32_t>(spec.n_ff));
        f.u32(f.key("experts_per_group"), static_cast<uint32_t>(spec.experts_per_group));
        f.f32(f.key("expert_group_scale"), spec.expert_group_scale);
    }
    void layer(int, const std::string &p) override {
        ones(p + "attn_norm.weight", spec.n_embd);
        qkv(p, spec.head_dim);
        attn_output(p, spec.head_dim);
        qk_norms(p, spec.head_dim);
        ones(p + "ffn_norm.weight", spec.n_embd);
        router(p, spec.n_expert);
        const int group = spec.experts_per_group > 0 ? spec.experts_per_group : 1;
        const int n_chunk = spec.n_expert / group;
        const int64_t per_expert = static_cast<int64_t>(spec.n_embd) * spec.n_ff;
        for (const char *proj : {"gate", "down", "up"}) {
            const bool down = std::string(proj) == "down";
            const int64_t rows = down ? spec.n_ff : spec.n_embd, cols = down ? spec.n_embd : spec.n_ff;
            ggml_tensor *exps = matrix(p + "ffn_" + proj + "_exps.weight", {rows, cols, spec.n_expert});
            ggml_tensor *chexps = matrix(p + "ffn_" + proj + "_chexps.weight", {rows, cols, n_chunk});
            float *e = f32_data(exps);
            float *c = f32_data(chexps);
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
                scale_values(exps, spec.grove_experts_factor);
                scale_values(chexps, spec.grove_chunk_factor);
            }
        }
    }
};

// DeepSeek-V2/V3: multi-head latent attention -- a low-rank query, one latent row per token, which the KV cache
// keeps as a single head, and its split decompression --, RoPE over the last head_dim dimensions of each head,
// leading dense blocks, then experts behind a sigmoid router with a selection bias and a shared expert.
class deepseek2_writer : public decoder_writer {
  public:
    using decoder_writer::decoder_writer;

  protected:
    // the query's and the latent's low ranks, the nope part of a head's key and its value width; the rope part is
    // head_dim (rope.dimension_count, 8). Apart from each other and from the sizes made of them -- the cached key
    // row kv_lora + rope (24), a head's query and key nope + rope (20) --, except nope == v as in the real models
    // (DeepSeek-V3: 1536, 512, 128, 64, 128), so that a size taken for another one fails the load or the reference
    // of test_deepseek2.cpp: the query's rank against the latent's or the cached key row, the nope part against the
    // rope part, kq_scale's 1/sqrt(nope + rope) against 1/sqrt(kv_lora + rope), and n_head * v against n_embd.
    static constexpr int Q_LORA = 28, KV_LORA = 16, NOPE = 12, V = 12;

    void arch_keys() override {
        f.u32(f.key("leading_dense_block_count"), static_cast<uint32_t>(spec.n_dense_lead));
        f.u32(f.key("attention.q_lora_rank"), Q_LORA);
        f.u32(f.key("attention.kv_lora_rank"), KV_LORA);
        // the KV cache keeps the latent and the rope part as one head; the heads after decompression are wider
        f.u32(f.key("attention.key_length"), static_cast<uint32_t>(KV_LORA + spec.head_dim));
        f.u32(f.key("attention.value_length"), KV_LORA);
        f.u32(f.key("attention.key_length_mla"), static_cast<uint32_t>(NOPE + spec.head_dim));
        f.u32(f.key("attention.value_length_mla"), V);
        expert_ff_length();
        f.u32(f.key("expert_shared_count"), 1);
        normalized_expert_weights();
        sigmoid_router(); // as DeepSeek V3 and Kimi K2
    }
    void layer(int il, const std::string &p) override {
        const int n_rope = spec.head_dim;
        ones(p + "attn_norm.weight", spec.n_embd);
        ones(p + "attn_q_a_norm.weight", Q_LORA);
        ones(p + "attn_kv_a_norm.weight", KV_LORA);
        matrix(p + "attn_q_a.weight", {spec.n_embd, Q_LORA});
        scale_values(matrix(p + "attn_q_b.weight", {Q_LORA, spec.n_head * (NOPE + n_rope)}), spec.query_factor);
        matrix(p + "attn_kv_a_mqa.weight", {spec.n_embd, KV_LORA + n_rope});
        // the split form of attn_kv_b the converter writes: per head, the nope key rows and the value rows
        matrix(p + "attn_k_b.weight", {NOPE, KV_LORA, spec.n_head});
        matrix(p + "attn_v_b.weight", {KV_LORA, V, spec.n_head});
        matrix(p + "attn_output.weight", {spec.n_head * V, spec.n_embd});
        ones(p + "ffn_norm.weight", spec.n_embd);
        if (il < spec.n_dense_lead) { // the leading dense blocks
            gated_ffn(p, spec.n_ff);
            return;
        }
        router(p, spec.n_expert);
        selection_bias(p, spec.n_expert);
        experts(p);
        shared_expert(p);
    }
};

// GLM-5.2 (glm-dsa) and GLM-5.4 (glm-loop): the decoder of deepseek2 behind a lightning indexer, which every "full"
// layer has and the "shared" ones after it read; glm-loop adds the gates of the two passes over its loop.
class glm_dsa_writer : public deepseek2_writer {
  public:
    using deepseek2_writer::deepseek2_writer;

  protected:
    // 16 indexer heads, because a score is a weighted sum of ReLUs: with two heads a quarter of the keys scored
    // exactly 0, and which of the tied keys the top_k kept depended on their cells, so the second sequence of a
    // unified cache was answered otherwise than alone
    static constexpr int IDX_HEADS = 16;

    bool loop() const { return spec.loop_end > 0; }
    bool nextn_head_norm() const override { return true; }

    void arch_keys() override {
        deepseek2_writer::arch_keys();
        indexer_keys(IDX_HEADS, spec.indexer_key_length);
        indexer_types();
        if (loop()) {
            f.u32(f.key("loop.start"), static_cast<uint32_t>(spec.loop_start));
            f.u32(f.key("loop.end"), static_cast<uint32_t>(spec.loop_end));
            f.u32(f.key("loop.count"), 2);
            sliding_window(static_cast<uint32_t>(spec.n_swa));
        }
    }
    void global_extras() override {
        for (int pass = 0; loop() && pass < 2; ++pass) {
            const std::string gate = "loop_gate_" + std::to_string(pass);
            std::vector<float> weight(spec.n_embd);
            for (int i = 0; i < spec.n_embd; ++i) {
                weight[i] = (i + pass) % 2 == 0 ? spec.loop_gate_weight : -spec.loop_gate_weight;
            }
            fixed(gate + ".weight", {spec.n_embd, 1}, weight);
            fixed(gate + ".bias", {1}, {spec.loop_gate_bias[pass]});
        }
    }
    void layer(int il, const std::string &p) override {
        const bool trunk = il < spec.n_layer;
        if (!trunk) {
            nextn(p);
        }
        deepseek2_writer::layer(il, p);
        amplify_attention(p + "attn_v_b.weight", p + "attn_output.weight");
        if (trunk && spec.indexer_types[il] != 0) {
            ones(p + "indexer.k_norm.weight", spec.indexer_key_length);
            ones(p + "indexer.k_norm.bias", spec.indexer_key_length);
            random(p + "indexer.proj.weight", {spec.n_embd, IDX_HEADS}, 0.5f);
            random(p + "indexer.attn_k.weight", {spec.n_embd, spec.indexer_key_length}, 0.5f);
            random(p + "indexer.attn_q_b.weight", {Q_LORA, IDX_HEADS * spec.indexer_key_length}, 0.5f);
        }
    }
};

// ZAYA1: CCA attention -- the queries and keys of two positions convolved, and the previous token's value as the
// second value head, both a recurrent state --, a router MLP with one class more than experts (the skip), and
// learned residual scales.
class zaya1_writer : public decoder_writer {
  public:
    using decoder_writer::decoder_writer;

  protected:
    static constexpr int CONV = 2; // the only kernel llama.cpp's CCA takes
    // the router's hidden width, as upstream's own arch test has it
    int router_width() const { return spec.n_embd; }

    void arch_keys() override {
        f.u32(f.key("ssm.conv_kernel"), CONV);
        f.u32(f.key("router_hidden_size"), router_width());
        expert_ff_length();
    }
    void global_extras() override {
        // the token embedding is shifted and scaled before the first layer
        ones("res_scale_in.weight", spec.n_embd);
        ones("res_scale_in.bias", spec.n_embd);
    }
    void layer(int il, const std::string &p) override {
        const int n = spec.n_embd, r = router_width();
        const int n_group = spec.n_head + spec.n_head_kv;
        const int n_qk = n_group * spec.head_dim;
        // the attention and its value heads drawn larger than the other matrices: at 0.1 the
        // earlier tokens moved the logits by 1e-4, and a test of the state saw only the last token
        ones(p + "attn_norm.weight", n);
        random(p + "attn_q.weight", {n, spec.n_head * spec.head_dim}, 0.5f);
        random(p + "attn_k.weight", {n, spec.n_head_kv * spec.head_dim}, 0.5f);
        random(p + "attn_v.weight", {n, spec.n_head_kv * spec.head_dim}, 1.0f);
        random(p + "ssm_conv1d.weight", {CONV, n_qk}, 0.5f);
        ones(p + "ssm_conv1d.bias", n_qk);
        random(p + "cca_conv_grp.weight", {spec.head_dim, spec.head_dim, n_group, CONV}, 0.3f);
        ones(p + "cca_conv_grp.bias", n_qk);
        ones(p + "cca_temp.weight", spec.n_head_kv);
        random(p + "attn_output.weight", {spec.n_head * spec.head_dim, n}, 1.0f);
        ones(p + "attn_res_scale_hs.weight", n);
        ones(p + "attn_resid_scale.weight", n);
        ones(p + "attn_resid_scale.bias", n);
        ones(p + "ffn_norm.weight", n);
        // the router: a projection, the previous layer's state mixed in, an MLP, one class more
        random(p + "ffn_gate_inp.weight", {n, r}, 1.0f);
        ones(p + "ffn_gate_inp.bias", r);
        if (il > 0) {
            ones(p + "ffn_router_eda.weight", r);
        }
        ones(p + "ffn_router_norm.weight", r);
        random(p + "ffn_router_fc1.weight", {r, r}, 0.5f);
        ones(p + "ffn_router_fc1.bias", r);
        random(p + "ffn_router_fc2.weight", {r, r}, 0.5f);
        ones(p + "ffn_router_fc2.bias", r);
        random(p + "ffn_router_out.weight", {r, spec.n_expert + 1}, 1.0f);
        selection_bias(p, spec.n_expert + 1);
        matrix(p + "ffn_gate_up_exps.weight", {n, 2 * spec.n_ff, spec.n_expert});
        matrix(p + "ffn_down_exps.weight", {spec.n_ff, n, spec.n_expert});
        ones(p + "ffn_res_scale_hs.weight", n);
        ones(p + "ffn_resid_scale.weight", n);
        ones(p + "ffn_resid_scale.bias", n);
    }
};

// --- recurrent models ---

// Mamba: no KV cache, a state per layer.
class mamba_writer : public decoder_writer {
  public:
    using decoder_writer::decoder_writer;

  protected:
    static constexpr int CONV = 4, STATE = 8, DT_RANK = 4;
    int inner() const { return 2 * spec.n_embd; } // the only expansion factor llama.cpp loads

    void arch_keys() override {
        f.u32(f.key("ssm.conv_kernel"), CONV);
        f.u32(f.key("ssm.inner_size"), static_cast<uint32_t>(inner()));
        f.u32(f.key("ssm.state_size"), STATE);
        f.u32(f.key("ssm.time_step_rank"), DT_RANK);
    }
    void layer(int, const std::string &p) override {
        const int n = spec.n_embd, d = inner();
        ones(p + "attn_norm.weight", n);
        matrix(p + "ssm_in.weight", {n, 2 * d});
        random(p + "ssm_conv1d.weight", {CONV, d});
        ones(p + "ssm_conv1d.bias", d);
        random(p + "ssm_x.weight", {d, DT_RANK + 2 * STATE});
        random(p + "ssm_dt.weight", {DT_RANK, d});
        ones(p + "ssm_dt.bias", d);
        // the state decays with exp(dt * A): a positive entry would let it grow with every token
        ggml_tensor *ssm_a = random(p + "ssm_a", {STATE, d});
        float *decay = f32_data(ssm_a);
        for (int64_t i = 0; i < ggml_nelements(ssm_a); ++i) {
            decay[i] = spec.ssm_a_growth > 0.0f ? spec.ssm_a_growth : -std::fabs(decay[i]) - 0.1f;
        }
        ones(p + "ssm_d", d);
        matrix(p + "ssm_out.weight", {d, n});
    }
};

// PLaMo 2: Mamba layers and an attention layer in turn, every layer with norms around the mixer and the feed-forward.
class plamo2_writer : public decoder_writer {
  public:
    using decoder_writer::decoder_writer;

  protected:
    // the Mamba mixer: heads of head_dim, a state of 8 per channel, a convolution of four taps; llama.cpp derives
    // the width dt is projected from (max(64, n_embd / 16))
    static constexpr int M_HEADS = 4, STATE = 8, CONV = 4, DT_DIM = 64;
    static bool recurrent(int il) { return il % 2 == 0; }

    void arch_keys() override {
        if (spec.rope_dimension_count == 0) {
            gguf_remove_key(f.g, f.key("rope.dimension_count").c_str());
        }
        std::vector<uint32_t> heads, heads_kv;
        for (int il = 0; il < n_layer_all; ++il) {
            heads.push_back(recurrent(il) ? 0 : spec.n_head);
            heads_kv.push_back(recurrent(il) ? 0 : spec.n_head_kv);
        }
        f.u32s(f.key("attention.head_count"), heads);
        f.u32s(f.key("attention.head_count_kv"), heads_kv);
        f.u32(f.key("attention.key_length"), static_cast<uint32_t>(spec.head_dim));
        f.u32(f.key("attention.value_length"), static_cast<uint32_t>(spec.head_dim));
        f.u32(f.key("ssm.state_size"), STATE);
        f.u32(f.key("ssm.conv_kernel"), CONV);
        f.u32(f.key("ssm.time_step_rank"), M_HEADS);
        f.u32(f.key("ssm.inner_size"), static_cast<uint32_t>(M_HEADS * spec.head_dim));
        f.u32(f.key("ssm.group_count"), 0);
    }
    void layer(int il, const std::string &p) override {
        const int n = spec.n_embd, d = M_HEADS * spec.head_dim;
        // the mixers drawn larger than the other matrices, as ZAYA1's: at 0.1 only the last token shows in the answer
        ones(p + "attn_norm.weight", n);
        if (recurrent(il)) {
            random(p + "ssm_in.weight", {n, 2 * d}, 0.5f);
            random(p + "ssm_conv1d.weight", {CONV, d}, 0.5f);
            random(p + "ssm_x.weight", {d, DT_DIM + 2 * STATE}, 0.5f);
            random(p + "ssm_dt.weight", {DT_DIM, M_HEADS});
            ones(p + "ssm_dt.bias", M_HEADS);
            fixed(p + "ssm_a", {M_HEADS}, {-0.2f, -0.4f, -0.6f, -0.8f}); // -exp(A_log): the state decays
            ones(p + "ssm_d", M_HEADS);
            random(p + "ssm_out.weight", {d, n}, 0.5f);
            ones(p + "ssm_dt_norm", DT_DIM);
            ones(p + "ssm_b_norm", STATE);
            ones(p + "ssm_c_norm", STATE);
        } else {
            random(p + "attn_qkv.weight", {n, (spec.n_head + 2 * spec.n_head_kv) * spec.head_dim}, 0.5f);
            fixed(p + "attn_q_norm.weight", {spec.head_dim, spec.n_head},
                  std::vector<float>(spec.head_dim * spec.n_head, 1.0f));
            fixed(p + "attn_k_norm.weight", {spec.head_dim, spec.n_head_kv},
                  std::vector<float>(spec.head_dim * spec.n_head_kv, 1.0f));
            random(p + "attn_output.weight", {spec.n_head * spec.head_dim, n}, 0.5f);
        }
        ones(p + "post_attention_norm", n);
        ones(p + "ffn_norm.weight", n);
        matrix(p + "ffn_down.weight", {spec.n_ff, n});
        matrix(p + "ffn_up.weight", {n, 2 * spec.n_ff});
        ones(p + "post_ffw_norm", n);
    }
};

// RWKV6 and RWKV7: a WKV state and two token-shift rows per layer, LayerNorms with a bias, the token embedding's
// before the first layer.
class rwkv_writer : public decoder_writer {
  public:
    using decoder_writer::decoder_writer;

  protected:
    static constexpr int LORA = 4;

    void output_norm_extras() override {
        // LayerNorms with a bias: before the first layer (the token embedding's) and before the output
        ones("output_norm.bias", spec.n_embd);
        ones("token_embd_norm.weight", spec.n_embd);
        ones("token_embd_norm.bias", spec.n_embd);
    }
    // the common keys of both, before and after the ones of each
    void wkv_head_keys() {
        f.u32(f.key("wkv.head_size"), static_cast<uint32_t>(spec.head_dim));
        f.layer_norm_epsilon();
    }
    void layer_norms(const std::string &p) {
        for (const char *norm : {"attn_norm", "attn_norm_2", "time_mix_ln"}) {
            ones(p + norm + ".weight", spec.n_embd);
            ones(p + norm + ".bias", spec.n_embd);
        }
    }
};

class rwkv7_writer : public rwkv_writer {
  public:
    using rwkv_writer::rwkv_writer;

  protected:
    void arch_keys() override {
        wkv_head_keys();
        for (const char *rank : {"decay", "iclr", "value_residual_mix", "gate"}) {
            f.u32(f.key(std::string("attention.") + rank + "_lora_rank"), LORA);
        }
        f.u32(f.key("token_shift_count"), 2);
    }
    void layer(int, const std::string &p) override {
        const int n = spec.n_embd;
        layer_norms(p);
        for (const char *lora : {"w", "a", "v", "g"}) {
            const std::string l = p + "time_mix_" + lora;
            if (std::string(lora) != "g") {
                ones(l + "0.weight", n);
            }
            matrix(l + "1.weight", {n, LORA});
            matrix(l + "2.weight", {LORA, n});
        }
        // the six token-shift mixes of the time mix (r, w, k, v, a, g), the one of the channel mix
        random(p + "time_mix_lerp_fused.weight", {n, 1, 1, 6});
        random(p + "channel_mix_lerp_k.weight", {n, 1, 1});
        for (const char *vec : {"time_mix_k_k", "time_mix_k_a", "time_mix_r_k"}) {
            ones(p + vec + ".weight", n);
        }
        for (const char *proj : {"time_mix_key", "time_mix_value", "time_mix_receptance", "time_mix_output"}) {
            matrix(p + proj + ".weight", {n, n});
        }
        matrix(p + "channel_mix_key.weight", {n, spec.n_ff});
        matrix(p + "channel_mix_value.weight", {spec.n_ff, n});
    }
};

class rwkv6_writer : public rwkv_writer {
  public:
    using rwkv_writer::rwkv_writer;

  protected:
    void arch_keys() override {
        wkv_head_keys();
        f.u32(f.key("time_mix_extra_dim"), LORA);
        f.u32(f.key("time_decay_extra_dim"), LORA);
        f.u32(f.key("token_shift_count"), 2);
    }
    void layer(int, const std::string &p) override {
        const int n = spec.n_embd;
        layer_norms(p);
        // the data-dependent token shift: one mix for x, five more (w, k, v, r, g) through a rank-4 projection
        matrix(p + "time_mix_w1.weight", {n, LORA * 5});
        random(p + "time_mix_w2.weight", {LORA, n, 5});
        random(p + "time_mix_lerp_x.weight", {n, 1, 1});
        random(p + "time_mix_lerp_fused.weight", {n, 1, 1, 5});
        // the bonus of the current token per head, and the decay: exp(-exp(decay + its rank-4 projection))
        random(p + "time_mix_first.weight", {spec.head_dim, n / spec.head_dim});
        ones(p + "time_mix_decay.weight", n);
        matrix(p + "time_mix_decay_w1.weight", {n, LORA});
        matrix(p + "time_mix_decay_w2.weight", {LORA, n});
        for (const char *proj :
             {"time_mix_key", "time_mix_value", "time_mix_receptance", "time_mix_gate", "time_mix_output"}) {
            matrix(p + proj + ".weight", {n, n});
        }
        random(p + "channel_mix_lerp_k.weight", {n, 1, 1});
        random(p + "channel_mix_lerp_r.weight", {n, 1, 1});
        matrix(p + "channel_mix_key.weight", {n, spec.n_ff});
        matrix(p + "channel_mix_value.weight", {spec.n_ff, n});
        matrix(p + "channel_mix_receptance.weight", {n, n});
    }
};

// --- hybrids of a recurrent layer and attention ---

// Qwen3-Next: the gated delta net (every second trunk layer) and gated attention, the query carrying its output
// gate; experts with a gated shared expert. The delta net has fewer key heads than value heads, as Qwen3-Next and
// Qwen3.5 do (16 and 32), so that every value head shares its key head with another one.
class qwen3next_writer : public decoder_writer {
  public:
    using decoder_writer::decoder_writer;

  protected:
    static constexpr int CONV = 4, K_HEADS = 2, V_HEADS = 4, HEAD_DIM = 8;
    static constexpr int KEY = K_HEADS * HEAD_DIM, INNER = V_HEADS * HEAD_DIM;

    void arch_keys() override {
        gated_experts_keys();
        delta_net_keys();
    }
    void gated_experts_keys() {
        expert_ff_length();
        f.u32(f.key("expert_shared_feed_forward_length"), static_cast<uint32_t>(spec.n_ff));
    }
    void delta_net_keys() {
        f.u32(f.key("ssm.conv_kernel"), CONV);
        f.u32(f.key("ssm.inner_size"), INNER);
        f.u32(f.key("ssm.state_size"), HEAD_DIM);
        f.u32(f.key("ssm.time_step_rank"), V_HEADS);
        f.u32(f.key("ssm.group_count"), K_HEADS);
        f.u32(f.key("full_attention_interval"), 2);
    }
    void layer(int il, const std::string &p) override {
        ones(p + "attn_norm.weight", spec.n_embd);
        ones(p + "post_attention_norm.weight", spec.n_embd);
        if (il < spec.n_layer && il % 2 == 0) { // the gated delta net (an MTP block is attention)
            delta_net(p);
        } else { // attention, the query carrying its output gate
            matrix(p + "attn_q.weight", {spec.n_embd, 2 * spec.n_head * spec.head_dim});
            matrix(p + "attn_k.weight", {spec.n_embd, spec.n_head_kv * spec.head_dim});
            matrix(p + "attn_v.weight", {spec.n_embd, spec.n_head_kv * spec.head_dim});
            attn_output(p, spec.head_dim);
            qk_norms(p, spec.head_dim);
        }
        feed_forward_of(il, p);
    }
    void delta_net(const std::string &p) {
        if (spec.qwen3next_legacy) {
            matrix(p + "ssm_in.weight", {spec.n_embd, 2 * KEY + 2 * INNER});
        } else {
            matrix(p + "attn_qkv.weight", {spec.n_embd, 2 * KEY + INNER});
            matrix(p + "attn_gate.weight", {spec.n_embd, INNER});
        }
        random(p + "ssm_conv1d.weight", {CONV, 2 * KEY + INNER});
        // a time-step bias and a decay of each value head's own
        float *dt_bias = f32_data(ones(p + "ssm_dt.bias", V_HEADS));
        float *ssm_a = f32_data(ones(p + "ssm_a", V_HEADS));
        for (int i = 0; i < V_HEADS; ++i) {
            dt_bias[i] = 0.5f * static_cast<float>(i + 1);
            ssm_a[i] = -0.3f - 0.2f * static_cast<float>(i); // -A_log.exp(): the state decays
        }
        beta_alpha(p);
        ones(p + "ssm_norm.weight", HEAD_DIM);
        matrix(p + "ssm_out.weight", {INNER, spec.n_embd});
    }
    virtual void beta_alpha(const std::string &p) { random(p + "ssm_ba.weight", {spec.n_embd, 2 * V_HEADS}); }
    virtual void feed_forward_of(int, const std::string &p) { gated_experts(p); }
    void gated_experts(const std::string &p) {
        router(p, spec.n_expert);
        experts(p);
        ones(p + "ffn_gate_inp_shexp.weight", spec.n_embd);
        shared_expert(p);
    }
};

// Qwen3.5: Qwen3-Next's layers with separate beta and alpha projections, a dense feed-forward, RoPE in sections,
// and MTP blocks.
class qwen35_writer : public qwen3next_writer {
  public:
    using qwen3next_writer::qwen3next_writer;

  protected:
    void arch_keys() override {
        rope_sections();
        delta_net_keys();
    }
    void beta_alpha(const std::string &p) override {
        random(p + "ssm_beta.weight", {spec.n_embd, V_HEADS});
        random(p + "ssm_alpha.weight", {spec.n_embd, V_HEADS});
    }
    void feed_forward_of(int il, const std::string &p) override {
        if (il >= spec.n_layer) {
            nextn(p);
        }
        block_ffn(p);
    }
    virtual void block_ffn(const std::string &p) { gated_ffn(p, spec.n_ff); }
};

// Qwen3.5 with experts: its layers and MTP blocks with Qwen3-Next's experts and gated shared expert.
class qwen35moe_writer : public qwen35_writer {
  public:
    using qwen35_writer::qwen35_writer;

  protected:
    void arch_keys() override {
        gated_experts_keys();
        qwen35_writer::arch_keys();
    }
    void block_ffn(const std::string &p) override { gated_experts(p); }
};

// NemoChonk: three residual streams joined by hyper-connections, a gated delta product of three Householder updates
// per token, attention of one key head without positions behind a lightning indexer, a latent mixture of experts
// with a shared expert, and an MTP block after the trunk.
class nemochonk_writer : public decoder_writer {
  public:
    using decoder_writer::decoder_writer;

  protected:
    // the gated delta product's two groups of a 128-wide state and a 64-wide value each, three Householder updates
    // per token (fixed in llama.cpp), a convolution of four taps over its q, k and v; three residual streams; the
    // latent experts' width 16 and their (and the shared expert's) width 32; an indexer of two heads of 8. Layers 0
    // and 2 are the delta product, layer 1 and the MTP block attention; layer 0 has the dense feed-forward, layer 1
    // and the MTP block the experts.
    static constexpr int GROUPS = 2, STATE = 128, VHEAD = 64, UPDATES = 3, CONV = 4, STREAMS = 3;
    static constexpr int LATENT = 16, FF_EXP = 32, IDX_HEADS = 2, IDX_DIM = 8;
    bool recurrent(int il) const { return il < spec.n_layer && il % 2 == 0; }
    static bool dense(int il) { return il == 0; }
    static bool with_experts(int il) { return il % 2 == 1; }
    // how much of each stream a sublayer reads, how much of its output each stream takes, and how each stream keeps
    // itself (a diagonal retention, as the converter writes it: a random mix would erase the streams)
    const std::vector<float> hc_read = {0.5f, 0.3f, 0.2f}, hc_write = {1.0f, 0.8f, 0.6f};
    const std::vector<float> hc_mix = {0.9f, 0.0f, 0.0f, 0.0f, 0.8f, 0.0f, 0.0f, 0.0f, 0.7f};

    void arch_keys() override {
        // per layer: no key head marks the delta product, a dense feed-forward width, an expert width
        std::vector<uint32_t> kv, ff, ff_exp;
        for (int il = 0; il < n_layer_all; ++il) {
            kv.push_back(recurrent(il) ? 0 : 1);
            ff.push_back(dense(il) ? static_cast<uint32_t>(spec.n_ff) : 0);
            ff_exp.push_back(with_experts(il) ? FF_EXP : 0);
        }
        f.u32s(f.key("attention.head_count_kv"), kv);
        f.u32s(f.key("feed_forward_length"), ff);
        f.u32s(f.key("expert_feed_forward_length"), ff_exp);
        f.layer_norm_epsilon(); // the indexer's LayerNorms
        indexer_keys(IDX_HEADS, IDX_DIM);
        f.u32(f.key("ssm.conv_kernel"), CONV);
        f.u32(f.key("ssm.state_size"), STATE);
        f.u32(f.key("ssm.group_count"), GROUPS);
        f.u32(f.key("ssm.time_step_rank"), GROUPS);
        f.u32(f.key("ssm.inner_size"), GROUPS * VHEAD);
        if (spec.ssm_decay_min < 0.0f) {
            f.f32(f.key("ssm.decay_min"), spec.ssm_decay_min);
        }
        f.u32(f.key("hyper_connection.count"), STREAMS);
        f.u32(f.key("moe_latent_size"), LATENT);
        f.u32(f.key("expert_shared_count"), 1);
        normalized_expert_weights();
        sigmoid_router();
        f.str(f.key("router_bias_space"), spec.router_bias_space);
    }
    bool has_output_norm() const override { return !spec.mtp_only; } // an MTP sidecar has no output norm of the trunk
    bool nextn_head_norm() const override { return true; }
    void global_extras() override {
        if (!spec.mtp_only) {
            fixed("hc_head_read.weight", {STREAMS}, hc_read); // the streams the output norm reads
        }
    }
    // a sublayer's hyper-connections: which streams it reads, which take its output, how each keeps itself
    void hyper_connections(const std::string &p, const std::string &sublayer) {
        fixed(p + "hc_" + sublayer + "_read.weight", {STREAMS}, hc_read);
        fixed(p + "hc_" + sublayer + "_write.weight", {STREAMS}, hc_write);
        fixed(p + "hc_" + sublayer + "_mix.weight", {STREAMS, STREAMS}, hc_mix);
    }
    void layer(int il, const std::string &p) override {
        const int n = spec.n_embd;
        const bool trunk = il < spec.n_layer;
        ones(p + "attn_norm.weight", n);
        if (trunk) {
            hyper_connections(p, "attn");
        } else {
            nextn(p);
        }
        if (recurrent(il)) {
            const int d = STATE * GROUPS, v = VHEAD * GROUPS;
            matrix(p + "attn_q.weight", {n, d});
            matrix(p + "attn_k.weight", {n, d * UPDATES});
            matrix(p + "attn_v.weight", {n, v * UPDATES});
            matrix(p + "attn_output.weight", {v, n});
            matrix(p + "attn_gate.weight", {n, v});
            random(p + "ssm_conv1d.weight", {CONV, d + UPDATES * (d + v)});
            random(p + "ssm_alpha.weight", {n, GROUPS});
            random(p + "ssm_beta.weight", {n, GROUPS * UPDATES});
            // -A_log.exp(), a decay per group (a positive one would let the state grow), and a time-step bias
            fixed(p + "ssm_a.weight", {GROUPS}, {-0.3f, -0.5f});
            fixed(p + "ssm_dt.bias", {GROUPS}, {0.5f, 1.0f});
            ones(p + "ssm_norm.weight", v);
        } else {
            // drawn larger than the other matrices, as for ZAYA1: attention without positions over random
            // weights at 0.1 hardly depends on which keys it sees, and the indexer's choice would not show
            random(p + "attn_q.weight", {n, spec.n_head * spec.head_dim}, 0.5f);
            random(p + "attn_k.weight", {n, spec.head_dim}, 0.5f);
            random(p + "attn_v.weight", {n, spec.head_dim}, 1.0f);
            random(p + "attn_output.weight", {spec.n_head * spec.head_dim, n}, 1.0f);
            ones(p + "indexer.q_norm.weight", n);
            ones(p + "indexer.q_norm.bias", n);
            ones(p + "indexer.k_norm.weight", IDX_DIM);
            ones(p + "indexer.k_norm.bias", IDX_DIM);
            random(p + "indexer.attn_q_b.weight", {n, IDX_DIM * IDX_HEADS}, 0.5f);
            random(p + "indexer.attn_k.weight", {n, IDX_DIM}, 0.5f);
            random(p + "indexer.proj.weight", {n, IDX_HEADS}, 0.5f);
        }
        if (!dense(il) && !with_experts(il)) {
            return;
        }
        ones(p + "ffn_norm.weight", n);
        if (trunk) {
            hyper_connections(p, "ffn");
        }
        if (dense(il)) {
            up_down(p, n, spec.n_ff);
            return;
        }
        if (trunk) {
            fixed(p + "hc_moe_read.weight", {STREAMS}, hc_read);
        }
        ones(p + "ffn_pre_exp_norm.weight", n);
        router(p, spec.n_expert);
        selection_bias(p, spec.n_expert);
        matrix(p + "ffn_latent_down.weight", {n, LATENT});
        matrix(p + "ffn_latent_up.weight", {LATENT, n});
        ones(p + "ffn_routed_norm.weight", LATENT);
        matrix(p + "ffn_up_exps.weight", {LATENT, FF_EXP, spec.n_expert});
        matrix(p + "ffn_down_exps.weight", {FF_EXP, LATENT, spec.n_expert});
        up_down(p, n, FF_EXP, "_shexp");
    }
};

// The writer of spec.arch; the plain decoder for every architecture without one of its own.
template <class Writer> std::unique_ptr<decoder_writer> make_writer(const tiny_model_spec &spec) {
    return std::make_unique<Writer>(spec);
}
inline std::unique_ptr<decoder_writer> make_decoder_writer(const tiny_model_spec &spec) {
    using factory = std::unique_ptr<decoder_writer> (*)(const tiny_model_spec &);
    static const std::pair<const char *, factory> writers[] = {
        {"hy_v3", &make_writer<hy_v3_writer>},
        {"qwen2vl", &make_writer<qwen2vl_writer>},
        {"qwen3vl", &make_writer<qwen3vl_writer>},
        {"cohere2", &make_writer<cohere2_writer>},
        {"minicpm5_moe", &make_writer<minicpm5_moe_writer>},
        {"minimax-m3", &make_writer<minimax_m3_writer>},
        {"apertus", &make_writer<apertus_writer>},
        {"llama4", &make_writer<llama4_writer>},
        {"granite", &make_writer<granite_writer>},
        {"granitemoe", &make_writer<granite_writer>},
        {"graniteswitch", &make_writer<granite_switch_writer>},
        {"qwen", &make_writer<qwen1_writer>},
        {"gptneox", &make_writer<gptneox_writer>},
        {"bitnet", &make_writer<bitnet_writer>},
        {"olmo2", &make_writer<olmo2_writer>},
        {"gemma4", &make_writer<gemma4_writer>},
        {"domynedge", &make_writer<domyn_edge_writer>},
        {"quark", &make_writer<quark_writer>},
        {"ergo", &make_writer<ergo_writer>},
        {"exaone-moe", &make_writer<exaone_moe_writer>},
        {"spark2_5", &make_writer<spark2_5_writer>},
        {"grovemoe", &make_writer<grovemoe_writer>},
        {"deepseek2", &make_writer<deepseek2_writer>},
        {"glm-dsa", &make_writer<glm_dsa_writer>},
        {"glm-loop", &make_writer<glm_dsa_writer>},
        {"zaya1", &make_writer<zaya1_writer>},
        {"mamba", &make_writer<mamba_writer>},
        {"plamo2", &make_writer<plamo2_writer>},
        {"rwkv7", &make_writer<rwkv7_writer>},
        {"rwkv6", &make_writer<rwkv6_writer>},
        {"qwen3next", &make_writer<qwen3next_writer>},
        {"qwen35", &make_writer<qwen35_writer>},
        {"qwen35moe", &make_writer<qwen35moe_writer>},
        {"nemochonk", &make_writer<nemochonk_writer>},
    };
    for (const auto &writer : writers) {
        if (spec.arch == writer.first) {
            return writer.second(spec);
        }
    }
    return std::make_unique<decoder_writer>(spec);
}

inline std::string write_tiny_llama_gguf(const tiny_model_spec &spec, std::string *shard_path = nullptr) {
    return make_decoder_writer(spec)->write(shard_path);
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
struct tiny_inkling2_spec {
    std::string prefix = "jllama-inkling2";
    int n_swa = 8;
    int embd = 32;
    std::vector<bool> swa = {true, false, true}; // a layer each: sliding window or full attention
    int block_size = 2;                          // attn_res.block_size, the layers of a depth block
    // Inkling 2 with a loop (arch "inkling2_loop", Inkling2LoopModel in conversion/inkling2.py): the layers
    // [loop_start, loop_end) run loop_count times over the same weights, each pass from the input of the first one and
    // with KV rows and convolution states of its own. From the second pass on, four controllers per layer (on the
    // inputs of Q, K, V and the experts) forget a share of their input and add a share of a message, a depth mix of the
    // blocks the pass before left. loop_end 0 writes the plain decoder: the weights of both are the same, since the
    // loop's tensors are drawn after every other one.
    int loop_start = 0, loop_end = 0;
    uint32_t loop_count = 2;
    bool loop_varying = false;                  // a loop whose passes the host may change; a single one is allowed
    float loop_gain = 0.5f, loop_forget = 0.5f; // the spread of the controllers' two outputs, 0: they do nothing
    static constexpr int LOOP_RANK = 6, LOOP_CTRL = 4; // LOOP_CTRL: the controllers of a layer

    // a block before the loop, a loop of two blocks with both attention types, and a layer after it
    static tiny_inkling2_spec loop(const std::string &prefix) {
        tiny_inkling2_spec spec;
        spec.prefix = prefix;
        spec.swa = {true, false, true, false, true, true, false};
        spec.loop_start = 2;
        spec.loop_end = 6;
        return spec;
    }
    int n_layer() const { return static_cast<int>(swa.size()); }
    bool loops() const { return loop_end > 0; }
    // how often a layer runs: the layers a DSpark draft counts (its last target layer is the final norm output)
    int n_visits() const {
        return n_layer() + (loops() ? static_cast<int>(loop_count - 1) * (loop_end - loop_start) : 0);
    }
};

inline std::string write_tiny_inkling2_gguf(const tiny_inkling2_spec &spec) {
    const int EMBD = spec.embd, n_swa = spec.n_swa, N_LAYER_A = spec.n_layer();
    constexpr int N_HEAD_A = 4, N_HEAD_KV_A = 2, HEAD = 8, FF_EXP = 16;
    constexpr int N_EXPERT_A = 4, N_EXPERT_USED_A = 2, N_REL = 4, REL_EXTENT = 16, N_CONV = 4, VOCAB_PAD = 2;
    gguf_file f(spec.loops() ? "inkling2_loop" : "inkling2", 29);
    const std::vector<bool> &swa = spec.swa;
    f.u32(f.key("context_length"), 2048);
    f.u32(f.key("embedding_length"), EMBD);
    f.u32(f.key("block_count"), N_LAYER_A);
    f.u32(f.key("feed_forward_length"), FF_EXP);
    f.u32(f.key("expert_feed_forward_length"), FF_EXP);
    f.u32(f.key("attention.head_count"), N_HEAD_A);
    f.u32(f.key("attention.head_count_kv"), N_HEAD_KV_A);
    f.head_length(HEAD);
    f.rms_norm_epsilon();
    f.f32(f.key("attention.qk_clip"), 0.25f);
    f.u32(f.key("attention.relative_length"), N_REL);
    f.u32(f.key("attention.relative_extent"), REL_EXTENT);
    f.f32(f.key("attention.relative_clip"), 0.1f);
    f.u32(f.key("attention.log_scale_floor"), 4);
    f.f32(f.key("attention.log_scale_alpha"), 0.1f);
    f.u32(f.key("attention.sliding_window"), static_cast<uint32_t>(n_swa));
    f.flags(f.key("attention.sliding_window_pattern"), swa);
    f.u32(f.key("attn_res.block_size"), static_cast<uint32_t>(spec.block_size));
    if (spec.loops()) {
        f.u32(f.key("loop.start"), static_cast<uint32_t>(spec.loop_start));
        f.u32(f.key("loop.end"), static_cast<uint32_t>(spec.loop_end));
        f.u32(f.key("loop.count"), spec.loop_count);
        f.u32(f.key("loop.gate_rank"), tiny_inkling2_spec::LOOP_RANK);
        f.flag(f.key("loop.varying"), spec.loop_varying);
    }
    f.u32(f.key("shortconv.l_cache"), N_CONV);
    f.f32(f.key("activation.situ_beta"), 0.2f);
    f.f32(f.key("activation.situ_linear_beta"), 0.3f);
    f.f32(f.key("expert_weights_scale"), 8.0f);
    f.f32(f.key("final_logit_softcapping"), 30.0f);
    f.u32(f.key("expert_count"), N_EXPERT_A);
    f.u32(f.key("expert_used_count"), N_EXPERT_USED_A);

    const tiny_vocabulary vocab = tiny_vocabulary::bytes();
    const int n_vocab = vocab.size();
    f.u32(f.key("vocab_size"), static_cast<uint32_t>(n_vocab + VOCAB_PAD));
    f.u32(f.key("vocab_size_unpadded"), static_cast<uint32_t>(n_vocab));
    vocab.write_gpt2(f, "default");
    f.bos_eos();

    // a per-channel scale near one: the clips and the norms multiply by these
    auto near_one = [&](const std::string &name, std::initializer_list<int64_t> ne) {
        ggml_tensor *t = f.random(name, ne);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            f32_data(t)[i] += 1.0f;
        }
    };
    const int n_vocab_padded = n_vocab + VOCAB_PAD;
    f.random("token_embd.weight", {EMBD, n_vocab_padded});
    f.ones("token_embd_norm.weight", EMBD);
    confine_output_to_ascii(f.random("output.weight", {EMBD, n_vocab_padded}));
    f.ones("output_norm.weight", EMBD);
    f.ones("output_res_query.weight", EMBD);
    for (int il = 0; il < N_LAYER_A; ++il) {
        const std::string p = block(il);
        const int extent = swa[il] ? n_swa : REL_EXTENT;
        f.attention(p, EMBD, HEAD * N_HEAD_A, HEAD * N_HEAD_KV_A, EMBD);
        f.random(p + "attn_gate.weight", {EMBD, HEAD * N_HEAD_A});
        near_one(p + "attn_q_clip.weight", {HEAD, N_HEAD_A});
        f.random(p + "attn_sink_proj.weight", {EMBD, N_HEAD_A});
        f.random(p + "attn_rel.weight", {EMBD, N_REL * N_HEAD_A});
        f.random(p + "attn_rel_bias.weight", {N_REL, extent}, 0.5f);
        near_one(p + "attn_rel_clip.weight", {N_REL, N_HEAD_A});
        f.random(p + "attn_k_conv.weight", {N_CONV, HEAD * N_HEAD_KV_A});
        f.random(p + "attn_v_conv.weight", {N_CONV, HEAD * N_HEAD_KV_A});
        f.random(p + "attn_post_conv.weight", {N_CONV, EMBD});
        f.random(p + "ffn_post_conv.weight", {N_CONV, EMBD});
        if (swa[il]) {
            f.ones(p + "attn_norm.weight", EMBD);
        } else {
            f.ones(p + "attn_q_inp_norm.weight", EMBD);
            f.ones(p + "attn_k_inp_norm.weight", EMBD);
            f.ones(p + "attn_v_inp_norm.weight", EMBD);
            f.random(p + "attn_k_conv_proj.weight", {EMBD, N_CONV * N_HEAD_KV_A});
            f.random(p + "attn_v_conv_proj.weight", {EMBD, N_CONV * N_HEAD_KV_A});
        }
        if (il > 0) {
            f.random(p + "attn_res_query.weight", {EMBD, swa[il] ? 1 : 3}, 0.5f);
        }
        f.ones(p + "ffn_res_query.weight", EMBD);
        f.ones(p + "ffn_norm.weight", EMBD);
        f.random(p + "ffn_gate_inp.weight", {EMBD, N_EXPERT_A});
        f.random(p + "ffn_gate_up_exps.weight", {EMBD, 2 * FF_EXP, N_EXPERT_A});
        f.random(p + "ffn_down_exps.weight", {FF_EXP, EMBD, N_EXPERT_A});
    }
    for (int il = spec.loop_start; il < spec.loop_end; ++il) {
        const std::string p = block(il) + "loop_";
        f.random(p + "msg_query.weight", {EMBD, tiny_inkling2_spec::LOOP_CTRL}, 0.5f);
        for (const char *input : {"q", "k", "v", "ffn"}) {
            const std::string ctrl = p + input + "_ctrl_";
            f.random(ctrl + "down.weight", {2 * EMBD, tiny_inkling2_spec::LOOP_RANK});
            f.random(ctrl + "gain.weight", {tiny_inkling2_spec::LOOP_RANK, EMBD}, spec.loop_gain);
            f.random(ctrl + "forget.weight", {tiny_inkling2_spec::LOOP_RANK, EMBD}, spec.loop_forget);
        }
    }
    return f.write(spec.prefix);
}

inline std::string write_tiny_inkling2_gguf(const std::string &prefix = "jllama-inkling2", int n_swa = 8,
                                            int embd = 32) {
    tiny_inkling2_spec spec;
    spec.prefix = prefix;
    spec.n_swa = n_swa;
    spec.embd = embd;
    return write_tiny_inkling2_gguf(spec);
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
    gguf_file f("dflash", 31);
    const std::vector<bool> swa = {true, false};
    const std::vector<int32_t> target_layers = {1, last_target_layer};
    f.decoder_dims(2048, static_cast<uint32_t>(embd), N_LAYER_D, FF_D, N_HEAD_D, N_HEAD_KV_D);
    f.head_length(HEAD);
    f.u32(f.key("rope.dimension_count"), HEAD);
    f.f32(f.key("rope.freq_base"), 10000.0f);
    f.rms_norm_epsilon();
    // the block sees W positions before the anchor, llama.cpp's sliding window n_swa - 1
    f.u32(f.key("attention.sliding_window"), static_cast<uint32_t>(n_swa + 1));
    f.flags(f.key("attention.sliding_window_pattern"), swa);
    f.f32(f.key("final_logit_softcapping"), final_softcap);
    f.u32(f.key("block_size"), BLOCK);
    f.i32s(f.key("target_layers"), target_layers);
    if (target_feature_tap != nullptr) {
        // the hidden state the draft was trained on (b13382): "layer_input" (the default) or "attn_input"
        f.str(f.key("target_feature_tap"), target_feature_tap);
    }
    if (hyper_connection_key) {
        // dflash.hyper_connection.count (DeepSeek-V4.1's DSpark, b13145): with 0 the backbone stays the plain one,
        // but the DFlash driver reads the key's presence as a draft whose window it bounds
        f.u32(f.key("hyper_connection.count"), 0);
    }
    f.flag(f.key("sample_from_anchor"), false);
    f.flag(f.key("has_confidence_head"), false);
    f.flag(f.key("has_markov_context"), markov_context && !dflash2);
    constexpr int CONV_KERNEL = 3, CONV_GROUP = 8, SELECTOR_TOP_K = 4;
    if (dflash2) {
        f.u32(f.key("conv_kernel_size"), CONV_KERNEL);
        f.u32(f.key("conv_group_size"), CONV_GROUP);
        f.u32(f.key("selector_rank"), RANK);
        f.u32(f.key("selector_top_k"), SELECTOR_TOP_K);
        if (softcap_post) {
            f.flag(f.key("selector_softcap_after_correction"), true);
        }
    }

    const tiny_vocabulary vocab = tiny_vocabulary::bytes(); // as the target's
    const int n_vocab = vocab.size();
    vocab.write_gpt2(f, "default");
    f.bos_eos();
    // the block uses mask_embd, the mask token id is not used
    f.u32("tokenizer.ggml.mask_token_id", 0);

    if (tok_norm) {
        f.ones("token_embd_norm.weight", embd);
    }
    f.ones("output_norm.weight", embd);
    if (dflash2) {
        f.random("selector_predecessor.weight", {RANK, n_vocab}, selector_scale);
        f.random("selector_successor.weight", {RANK, n_vocab}, selector_scale);
        f.random("selector_hidden.weight", {embd, RANK}, selector_scale);
    } else {
        f.random("mask_embd.weight", {embd, BLOCK - 1});
        f.random("markov_w1.weight", {RANK, n_vocab});
        f.random("markov_w2.weight", {RANK, n_vocab});
        f.ones("markov_w2.bias", n_vocab);
    }
    if (markov_context && !dflash2) {
        // the rnn head reads [state | markov_w1[prev] | hidden | f_rnn] and answers gate, candidate and output
        f.random("joint_proj.weight", {2 * embd + 2 * RANK, 3 * RANK});
        f.ones("joint_proj.bias", 3 * RANK);
        f.ones("markov_ctx_mix.weight", 2);
    }
    if (markov_context || stale_markov_norm) {
        f.ones("markov_ctx_norm.weight", embd);
    }
    // the optional attention biases of a DFlash draft (b13174, #34254: gpt-oss drafters): a 1-D tensor is all ones
    // and draws nothing, so every other tensor is the one of the file without them; attn_bias and attn_output_bias
    // only switch them on (their values were meant as the spread of noise, which add_random_tensor never draws)
    const auto bias = [&](const std::string &name, int64_t n) { f.ones(name, n); };
    for (int il = 0; il < N_LAYER_D; ++il) {
        const std::string p = block(il);
        f.ones(p + "attn_norm.weight", embd);
        f.attention(p, embd, HEAD * N_HEAD_D, HEAD * N_HEAD_KV_D, embd);
        f.qk_norms(p, HEAD);
        if (attn_bias != 0.0f) {
            bias(p + "attn_q.bias", HEAD * N_HEAD_D);
            bias(p + "attn_k.bias", HEAD * N_HEAD_KV_D);
            bias(p + "attn_v.bias", HEAD * N_HEAD_KV_D);
        }
        if (attn_output_bias != 0.0f) {
            bias(p + "attn_output.bias", embd);
        }
        f.ones(p + "ffn_norm.weight", embd);
        f.swiglu_ffn(p, embd, FF_D);
        // the context K and V of this layer, from its own mix of the two target features
        f.ones(p + "ctx_mix.weight", 2);
        f.ones(p + "ctx_norm.weight", embd);
        f.random(p + "attn_k_ctx.weight", {embd, HEAD * N_HEAD_KV_D});
        f.random(p + "attn_v_ctx.weight", {embd, HEAD * N_HEAD_KV_D});
        f.ones(p + "attn_k_ctx_norm.weight", HEAD);
        if (dflash2) {
            const int projected = 2 * CONV_KERNEL * (embd / CONV_GROUP);
            f.random(p + "attn_conv_base", {embd, CONV_KERNEL, 2});
            f.random(p + "attn_conv_proj.weight", {embd, projected});
            f.random(p + "ffn_conv_base", {embd, CONV_KERNEL, 2});
            f.random(p + "ffn_conv_proj.weight", {embd, projected});
        }
    }
    return f.write(prefix);
}

// A control vector for write_tiny_llama_gguf()'s default model, in the format llama.cpp's
// cvector-generator writes (general.architecture "controlvector", one F32 direction.<layer> of n_embd
// per layer, layers counted from 1). llama.cpp adds direction.<il> times the scale to the output of
// layer il, for the layers of --control-vector-layer-range. The values are large, so that a vector
// changes a greedy answer of the random model.
inline std::string write_tiny_control_vector_gguf(const std::string &prefix = "jllama-control-vector",
                                                  int n_layer = N_LAYER, int n_embd = N_EMBD) {
    gguf_file f("controlvector", 11, static_cast<size_t>(n_layer) * n_embd * sizeof(float) + MIB);
    for (int il = 1; il <= n_layer; ++il) {
        // random() writes a 1-D tensor as ones (a norm); a direction is noise
        f.noise("direction." + std::to_string(il), {n_embd}, 8.0f);
    }
    return f.write(prefix);
}

inline std::string write_tiny_llama_gguf(const std::string &prefix = "jllama-c-api", bool fim = false,
                                         uint32_t eos = '>', const std::vector<std::string> &special = {},
                                         std::string *shard_path = nullptr) {
    tiny_model_spec spec = tiny_model_spec::llama(prefix);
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
    gguf_file f("eagle3", 43);
    f.decoder_dims(target.n_ctx_train, target.n_embd, 1, target.n_ff, target.n_head, target.n_head_kv);
    f.rms_norm_epsilon();
    f.u32(f.key("rope.dimension_count"), target.head_dim);
    const std::vector<int32_t> target_layers = {2, target.n_layer / 2, target.n_layer - 3};
    f.i32s(f.key("target_layers"), target_layers);
    f.u32(f.key("target_hidden_size"), static_cast<uint32_t>(target.n_embd));
    f.flag(f.key("norm_before_residual"), false);
    f.flag(f.key("norm_before_fc"), false);

    tiny_vocabulary vocab = tiny_vocabulary::bytes(); // the target's
    for (const std::string &special : target.special) {
        vocab.control(special);
    }
    if (target.eos_is_control) {
        vocab.types[target.eos] = PIECE_CONTROL;
    }
    vocab.write_gpt2(f, "default");
    f.bos_eos(BYTE_BOS, target.eos);

    const int n = target.n_embd;
    f.random("fc.weight", {3 * n, n});
    f.ones("output_norm.weight", n);
    if (own_head) {
        const std::vector<int64_t> d2t = tiny_eagle3_draft_vocabulary();
        f.random("output.weight", {n, static_cast<int64_t>(d2t.size())});
        f.i64_tensor("d2t", d2t);
    }
    const std::string p = block(0);
    f.ones(p + "attn_norm.weight", n);
    f.ones(p + "attn_norm_2.weight", n);
    // the attention reads the token embedding and g side by side
    f.attention(p, 2 * n, target.n_head * target.head_dim, target.n_head_kv * target.head_dim, n);
    f.ones(p + "ffn_norm.weight", n);
    f.swiglu_ffn(p, n, target.n_ff);
    return f.write(prefix);
}

// The classification head beyond its random weights: the activation between its two layers when not empty
// (bert.classifier.activation, by its transformers name; llama.cpp's default is tanh), and two factors on the weights
// and the bias of its first layer and on the weights of its second.
struct tiny_bert_head {
    std::string activation = {};
    float first_factor = 1.0f;
    float second_factor = 1.0f;
};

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
                                        int dense_out = 0, const tiny_bert_head &head = {}) {
    constexpr int B_EMBD = 32, B_HEAD = 4, B_FF = 64, B_LAYER = 2, B_CTX = 64;
    gguf_file f("bert", 1234, 8 * MIB);
    f.decoder_dims(B_CTX, B_EMBD, B_LAYER, B_FF, B_HEAD);
    f.f32(f.key("attention.layer_norm_epsilon"), 1e-12f);
    f.flag(f.key("attention.causal"), false);
    if (pooling_type >= 0) {
        f.u32(f.key("pooling_type"), static_cast<uint32_t>(pooling_type));
    }
    if (dense_out > 0) {
        f.u32(f.key("embedding_length_out"), static_cast<uint32_t>(dense_out));
    }
    if (!head.activation.empty()) {
        f.str(f.key("classifier.activation"), head.activation);
    }

    // WordPiece as the converter stores it: a word start carries U+2581, a continuation nothing
    const std::string w = SPACE_PIECE;
    tiny_vocabulary vocab;
    for (const char *special : {"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"}) {
        vocab.control(special);
    }
    for (const char *word : {"hello", "there", "world",   "the", "cat",    "dog",    "sat",     "on", "mat", "is",
                             "what",  "paris", "capital", "of",  "france", "berlin", "germany", ".",  "?",   ","}) {
        vocab.add(w + word, PIECE_NORMAL);
    }
    for (char c = 'a'; c <= 'z'; ++c) {
        vocab.add(w + std::string(1, c), PIECE_NORMAL);
        vocab.add(std::string(1, c), PIECE_NORMAL);
    }
    const int n_vocab = vocab.size();
    f.str("tokenizer.ggml.model", "bert");
    vocab.write_tokens(f);
    f.u32("tokenizer.ggml.token_type_count", 2);
    f.u32("tokenizer.ggml.padding_token_id", 0);
    f.u32("tokenizer.ggml.unknown_token_id", 1);
    f.u32("tokenizer.ggml.bos_token_id", 2);
    f.u32("tokenizer.ggml.cls_token_id", 2);
    f.u32("tokenizer.ggml.eos_token_id", 3);
    f.u32("tokenizer.ggml.seperator_token_id", 3);
    f.u32("tokenizer.ggml.mask_token_id", 4);

    gguf_context *shard = shard_path != nullptr ? gguf_init_empty() : nullptr;
    // a LayerNorm's or a matrix's bias: noise, unlike the ones random() makes of a 1-D tensor
    const auto bias = [&](const std::string &name, int64_t n) { return f.noise(name, {n}, 0.02f); };
    f.random("token_embd.weight", {B_EMBD, n_vocab});
    f.random("token_types.weight", {B_EMBD, 2});
    f.random("position_embd.weight", {B_EMBD, B_CTX});
    f.ones("token_embd_norm.weight", B_EMBD);
    bias("token_embd_norm.bias", B_EMBD);
    for (int il = 0; il < B_LAYER; ++il) {
        const std::string p = block(il);
        if (shard != nullptr && il == B_LAYER - 1) {
            f.to = shard; // the last layer and everything after it
        }
        for (const char *t : {"attn_q", "attn_k", "attn_v", "attn_output"}) {
            f.random(p + t + ".weight", {B_EMBD, B_EMBD});
            bias(p + t + ".bias", B_EMBD);
        }
        f.ones(p + "attn_output_norm.weight", B_EMBD);
        bias(p + "attn_output_norm.bias", B_EMBD);
        f.random(p + "ffn_up.weight", {B_EMBD, B_FF});
        bias(p + "ffn_up.bias", B_FF);
        f.random(p + "ffn_down.weight", {B_FF, B_EMBD});
        bias(p + "ffn_down.bias", B_EMBD);
        f.ones(p + "layer_output_norm.weight", B_EMBD);
        bias(p + "layer_output_norm.bias", B_EMBD);
    }
    if (classifier) {
        scale_values(f.random("cls.weight", {B_EMBD, B_EMBD}, 0.3f), head.first_factor);
        scale_values(bias("cls.bias", B_EMBD), head.first_factor);
        scale_values(f.random("cls.output.weight", {B_EMBD, 1}, 0.5f), head.second_factor);
        bias("cls.output.bias", 1);
    }
    if (dense_out > 0) {
        f.random("dense_2.weight", {B_EMBD, dense_out}, 0.3f);
    }
    f.to = f.g;
    return write_model_and_shard(f.g, shard, unique_gguf_path(prefix), shard_path);
}

// An importance matrix for the model of spec, in the GGUF format llama-imatrix writes: for every
// weight matrix a tensor <name>.in_sum2 with one value per column and <name>.counts with the number
// of tokens they were summed over, plus the imatrix.* metadata. The values are random and positive;
// what matters to a test is that the quantizer finds an entry of the right size for every tensor.
// chunk_count: what the matrix says it stands for (0: a matrix that does not say, which llama-quantize then
// does not record)
inline std::string write_tiny_imatrix_gguf(const tiny_model_spec &spec = tiny_model_spec(),
                                           const std::string &prefix = "jllama-imatrix", uint32_t chunk_count = 3) {
    gguf_file f(gguf_file::no_architecture(), 7, 8 * MIB);
    portable_uniform dist(0.5f, 2.0f);
    f.str("general.type", "imatrix");
    f.strs("imatrix.datasets", {"random.txt"});
    f.u32("imatrix.chunk_count", chunk_count);
    f.u32("imatrix.chunk_size", 16);
    const auto add = [&](const std::string &name, int n_columns) {
        std::vector<float> sums(n_columns);
        for (float &sum : sums) {
            sum = 48.0f * dist(f.rng); // the sum over 48 tokens
        }
        f.fixed(name + ".in_sum2", {n_columns}, sums);
        f.fixed(name + ".counts", {1}, {48.0f});
    };
    for (int il = 0; il < spec.n_layer; ++il) {
        const std::string p = block(il);
        for (const char *t : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "ffn_gate.weight", "ffn_up.weight"}) {
            add(p + t, spec.n_embd);
        }
        add(p + "attn_output.weight", spec.n_head * spec.head_dim);
        add(p + "ffn_down.weight", spec.n_ff);
    }
    return f.write(prefix);
}

// A transformer layer of the ViT and Whisper encoders (v.blk.N., a.blk.N.), over an add(name, shape, value) whose
// value < 0 is noise: the query, key, value and output projections with their biases (Whisper's key has none,
// key_bias false; fused_qkv: one attn_qkv for the first three), the two LayerNorms (weight 1, bias 0) and the
// feed-forward up and down with biases.
template <class Add>
void add_vit_layer(Add &add, const std::string &p, int width, int ff, bool key_bias = true, bool fused_qkv = false) {
    if (fused_qkv) {
        add(p + "attn_qkv.weight", {width, 3 * width}, -1.0f);
        add(p + "attn_qkv.bias", {3 * width}, -1.0f);
        add(p + "attn_out.weight", {width, width}, -1.0f);
        add(p + "attn_out.bias", {width}, -1.0f);
    } else {
        for (const char *n : {"attn_q", "attn_k", "attn_v", "attn_out"}) {
            add(p + n + ".weight", {width, width}, -1.0f);
            if (key_bias || std::string(n) != "attn_k") {
                add(p + n + ".bias", {width}, -1.0f);
            }
        }
    }
    for (const char *n : {"ln1", "ln2"}) {
        add(p + n + ".weight", {width}, 1.0f);
        add(p + n + ".bias", {width}, 0.0f);
    }
    add(p + "ffn_up.weight", {width, ff}, -1.0f);
    add(p + "ffn_up.bias", {ff}, -1.0f);
    add(p + "ffn_down.weight", {ff, width}, -1.0f);
    add(p + "ffn_down.bias", {width}, -1.0f);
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
    gguf_file f("clip", 7, 4 * MIB);
    f.str("clip.projector_type", gemma3 ? "gemma3" : "mlp");
    f.flag("clip.has_vision_encoder", true);
    f.flag("clip.use_gelu", true);
    if (gemma3) {
        f.u32("clip.vision.projector.scale_factor", 2);
    }
    f.u32("clip.vision.image_size", IMG);
    f.u32("clip.vision.patch_size", PATCH);
    clip_encoder_dims(f, "clip.vision", V_EMBD, V_FF, V_LAYER, PROJ, V_HEAD, NORM_EPS);
    clip_image_mean_std(f);

    // value < 0: small noise (weights, biases); otherwise every element is value (norms).
    const auto add = f.sigma_or_adder();
    add("v.patch_embd.weight", {PATCH, PATCH, 3, V_EMBD}, -1);
    add("v.patch_embd.bias", {V_EMBD}, -1);
    add("v.position_embd.weight", {V_EMBD, N_PATCHES}, -1);
    for (int il = 0; il < V_LAYER; ++il) {
        add_vit_layer(add, "v.blk." + std::to_string(il) + ".", V_EMBD, V_FF);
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
    return f.write(prefix);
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
    gguf_file f("clip", 11, 4 * MIB);
    f.str("clip.projector_type", version15 ? "muse-glimmer-1.5" : "muse-glimmer");
    f.flag("clip.has_vision_encoder", true);
    f.u32("clip.vision.image_size", SIDE * PATCH * 2); // the converter's pos side x patch x merge
    f.u32("clip.vision.patch_size", PATCH);
    f.u32("clip.vision.spatial_merge_size", 2);
    clip_encoder_dims(f, "clip.vision", V_EMBD, V_FF, V_LAYER, N_EMBD, V_HEAD, NORM_EPS);
    clip_image_mean_std(f);

    portable_normal dist(0.0f, 0.1f);
    const auto draw = [&](int64_t n) {
        std::vector<float> v(static_cast<size_t>(n));
        for (float &x : v) {
            x = dist(f.rng);
        }
        return v;
    };
    // value < 0: small noise (weights, biases); otherwise every element is value (norms)
    const auto add = f.sigma_or_adder();
    // the two slabs first, whatever is written of them
    const std::vector<float> slab0 = draw(PATCH * PATCH * 3 * V_EMBD), slab1 = draw(PATCH * PATCH * 3 * V_EMBD);
    if (kernels == 2) {
        f.fixed("v.patch_embd.weight", {PATCH, PATCH, 3, V_EMBD}, slab0);
        f.fixed("v.patch_embd.weight.1", {PATCH, PATCH, 3, V_EMBD}, slab1);
    } else if (kernels == 1) {
        std::vector<float> folded(slab0.size());
        for (size_t i = 0; i < folded.size(); ++i) {
            folded[i] = slab0[i] + slab1[i];
        }
        f.fixed("v.patch_embd.weight", {PATCH, PATCH, 3, V_EMBD}, folded);
    } else if (kernels == 3 || kernels == 4) {
        const std::vector<float> zeros(slab0.size(), 0.0f);
        f.fixed("v.patch_embd.weight", {PATCH, PATCH, 3, V_EMBD}, kernels == 3 ? slab0 : zeros);
        f.fixed("v.patch_embd.weight.1", {PATCH, PATCH, 3, V_EMBD}, kernels == 3 ? zeros : slab1);
    } else {
        f.fixed("v.patch_embd.weight", {PATCH, PATCH, 3, V_EMBD}, slab0);
    }
    add("v.position_embd.weight", {V_EMBD, SIDE * SIDE}, -1);
    add("v.pre_ln.weight", {V_EMBD}, 1.0f);
    add("v.pre_ln.bias", {V_EMBD}, 0.0f);
    for (int il = 0; il < V_LAYER; ++il) {
        add_vit_layer(add, "v.blk." + std::to_string(il) + ".", V_EMBD, V_FF);
    }
    add("v.post_ln.weight", {V_EMBD}, 1.0f);
    add("v.post_ln.bias", {V_EMBD}, 0.0f);
    add("mm.0.weight", {4 * V_EMBD, MID}, -1); // the 2 x 2 neighbours of the shuffle, channel-outer
    add("mm.1.weight", {MID, MID}, -1);
    add("mm.2.weight", {MID, N_EMBD}, -1);
    return f.write(prefix);
}

// A random Pixtral vision projector (tools/mtmd/models/pixtral.cpp) for the model above, in the shape of Mistral Small
// 3.1's: patches of 8 x 8, a ViT of two layers 16 wide with RMS norms, 2D RoPE (heads of 8), a gated SiLU feed-forward
// and no biases, then the merger -- an RMS norm, the 2 x 2 neighbours of the patch grid side by side (an im2col), a
// matrix back to the width --, two adapter matrices into the model's N_EMBD, and the [IMG_BREAK] row that ends every
// row of the picture but the last. A picture of w x h pixels is (w / 16) * (h / 16) + h / 16 - 1 rows. merge false
// writes the original Pixtral: no merger, a row per patch.
inline std::string write_tiny_pixtral_mmproj_gguf(const std::string &prefix = "jllama-mmproj-pixtral",
                                                  bool merge = true) {
    constexpr int PATCH = 8, V_EMBD = 16, V_HEAD = 2, V_FF = 32, V_LAYER = 2, MID = 32;
    gguf_file f("clip", 17, 4 * MIB);
    f.str("clip.projector_type", "pixtral");
    f.flag("clip.has_vision_encoder", true);
    f.flag("clip.use_silu", true);
    f.u32("clip.vision.image_size", 128); // the longest side the converter takes
    f.u32("clip.vision.patch_size", PATCH);
    if (merge) {
        f.u32("clip.vision.spatial_merge_size", 2);
    }
    clip_encoder_dims(f, "clip.vision", V_EMBD, V_FF, V_LAYER, N_EMBD, V_HEAD, NORM_EPS);
    clip_image_mean_std(f);
    // value < 0: small noise; otherwise every element is value (norms)
    const auto add = f.sigma_or_adder();
    add("v.patch_embd.weight", {PATCH, PATCH, 3, V_EMBD}, -1);
    add("v.pre_ln.weight", {V_EMBD}, 1.0f);
    for (int il = 0; il < V_LAYER; ++il) {
        const std::string p = "v.blk." + std::to_string(il) + ".";
        for (const char *n : {"attn_q", "attn_k", "attn_v", "attn_out"}) {
            add(p + n + ".weight", {V_EMBD, V_EMBD}, -1);
        }
        add(p + "ln1.weight", {V_EMBD}, 1.0f);
        add(p + "ln2.weight", {V_EMBD}, 1.0f);
        add(p + "ffn_gate.weight", {V_EMBD, V_FF}, -1);
        add(p + "ffn_up.weight", {V_EMBD, V_FF}, -1);
        add(p + "ffn_down.weight", {V_FF, V_EMBD}, -1);
    }
    if (merge) {
        add("mm.input_norm.weight", {V_EMBD}, 1.0f);
        add("mm.patch_merger.weight", {4 * V_EMBD, V_EMBD}, -1);
    }
    add("mm.1.weight", {V_EMBD, MID}, -1);
    add("mm.2.weight", {MID, N_EMBD}, -1);
    add("v.token_embd.img_break", {N_EMBD}, -1);
    return f.write(prefix);
}

// What a MiniCPM vision projector file is written as (write_tiny_minicpm_mmproj_gguf). Files that differ in
// projector_type or separator_factors alone hold the same random numbers.
struct tiny_minicpm_vision {
    // minicpmo5_5 (MiniCPM-o 5.5, b13762) and minicpmv4_7 are one graph and one layout: a tiled picture is one chunk
    // whose separators are rows of the file. minicpmv4_6 writes no such rows, its separators are text tokens.
    std::string projector_type = "minicpmo5_5";
    // The converter's downsample_mode: "16x" (a token per 4 x 4 patches) or "4x" (per 2 x 2, no ViT merger).
    bool keep_4x = false;
    // A factor per row of v.tok_embd_sep: </image>, <slice>, </slice>, the line break.
    std::array<float, 4> separator_factors = {1.0f, 1.0f, 1.0f, 1.0f};
};

// The pictures of write_tiny_minicpm_mmproj_gguf: a tile is TINY_MINICPM_TILE pixels a side, and a picture of at most
// that area is seen as its overview alone.
constexpr int TINY_MINICPM_TILE = 32;

// A random MiniCPM-V 4.6 / 4.7 or MiniCPM-o 5.5 vision projector (tools/mtmd/models/minicpmv.cpp,
// mtmd_graph_minicpmv4_6) for the model above, in the layout of upstream's converter (conversion/minicpm.py) with small
// widths: tiles of 32 x 32 pixels in 4 x 4 patches, a SigLIP encoder of two layers 16 wide with a position table of
// 70 x 70 buckets, the ViT merger behind layer 0 (attention inside windows of 2 x 2 patches, then those four side by
// side through an MLP), a second 2 x 2 merger into the model's N_EMBD, and the rows of the tile separators. A tile is
// 2 x 2 tokens (4 x 4 with keep_4x). The text model is tiny_model_spec::minicpm_o55().
inline std::string write_tiny_minicpm_mmproj_gguf(const std::string &prefix = "jllama-mmproj-minicpm",
                                                  const tiny_minicpm_vision &vision = {}) {
    constexpr int PATCH = 4, V_EMBD = 16, V_HEAD = 2, V_FF = 32, V_LAYER = 2, BUCKETS = 70, MERGED = 4 * V_EMBD;
    gguf_file f("clip", 19, 4 * MIB);
    f.str("clip.projector_type", vision.projector_type);
    f.flag("clip.has_vision_encoder", true);
    f.flag("clip.use_gelu", true);
    f.u32("clip.vision.image_size", TINY_MINICPM_TILE);
    f.u32("clip.vision.patch_size", PATCH);
    f.u32("clip.vision.projector.scale_factor", vision.keep_4x ? 2 : 4);
    f.u32("clip.vision.max_slice_nums", 9);
    f.i32s("clip.vision.wa_layer_indexes", {0}); // the layer the ViT merger follows
    clip_encoder_dims(f, "clip.vision", V_EMBD, V_FF, V_LAYER, N_EMBD, V_HEAD, NORM_EPS);
    clip_image_mean_std(f);

    // value < 0: small noise (weights, biases); otherwise every element is value (norms)
    const auto add = f.sigma_or_adder();
    const auto norm = [&add](const std::string &name, int width) {
        add(name + ".weight", {width}, 1.0f);
        add(name + ".bias", {width}, 0.0f);
    };
    const auto linear = [&add](const std::string &name, int in, int out) {
        add(name + ".weight", {in, out}, -1);
        add(name + ".bias", {out}, -1);
    };
    add("v.patch_embd.weight", {PATCH, PATCH, 3, V_EMBD}, -1);
    add("v.patch_embd.bias", {V_EMBD}, -1);
    add("v.position_embd.weight", {V_EMBD, BUCKETS * BUCKETS}, -1);
    for (int il = 0; il < V_LAYER; ++il) {
        add_vit_layer(add, "v.blk." + std::to_string(il) + ".", V_EMBD, V_FF);
    }
    norm("v.post_ln", V_EMBD);
    norm("mm.input_norm", MERGED);
    linear("mm.up", MERGED, V_FF);
    linear("mm.down", V_FF, N_EMBD);
    if (!vision.keep_4x) {
        norm("v.vit_merger.ln1", V_EMBD);
        for (const char *n : {"attn_q", "attn_k", "attn_v", "attn_out"}) {
            linear(std::string("v.vit_merger.") + n, V_EMBD, V_EMBD);
        }
        norm("v.vit_merger.ds_ln", MERGED);
        linear("v.vit_merger.ds_ffn_up", MERGED, V_FF);
        linear("v.vit_merger.ds_ffn_down", V_FF, V_EMBD);
    }
    if (vision.projector_type != "minicpmv4_6") {
        const int64_t n_separators = static_cast<int64_t>(vision.separator_factors.size());
        float *rows = f32_data(f.noise("v.tok_embd_sep", {N_EMBD, n_separators}, 1.0f));
        for (size_t i = 0; i < vision.separator_factors.size() * N_EMBD; ++i) {
            rows[i] *= vision.separator_factors[i / N_EMBD];
        }
    }
    return f.write(prefix);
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
    gguf_file f("clip", 11, 4 * MIB);
    f.str("clip.projector_type", "ultravox");
    f.flag("clip.has_audio_encoder", true);
    f.u32("clip.audio.num_mel_bins", A_MEL);
    clip_encoder_dims(f, "clip.audio", A_EMBD, A_FF, A_LAYER, N_EMBD, A_HEAD, NORM_EPS);
    f.u32("clip.audio.projector.stack_factor", STACK);

    // value < 0: small noise (weights, biases); otherwise every element is value (norms).
    const auto add = f.sigma_or_adder();
    add("a.conv1d.1.weight", {3, A_MEL, A_EMBD}, -1);
    add("a.conv1d.1.bias", {1, A_EMBD}, -1);
    add("a.conv1d.2.weight", {3, A_EMBD, A_EMBD}, -1);
    add("a.conv1d.2.bias", {1, A_EMBD}, -1);
    add("a.position_embd.weight", {A_EMBD, A_POS}, -1);
    for (int il = 0; il < A_LAYER; ++il) { // Whisper's key projection has no bias
        add_vit_layer(add, "a.blk." + std::to_string(il) + ".", A_EMBD, A_FF, false);
    }
    add("a.post_ln.weight", {A_EMBD}, 1.0f);
    add("a.post_ln.bias", {A_EMBD}, 0.0f);
    add("mm.a.norm_pre.weight", {A_EMBD * STACK}, 1.0f);
    add("mm.a.mlp.1.weight", {A_EMBD * STACK, HIDDEN}, -1);
    add("mm.a.norm_mid.weight", {HIDDEN / 2}, 1.0f); // the gated activation halves the width
    add("mm.a.mlp.2.weight", {HIDDEN / 2, N_EMBD}, -1);
    return f.write(prefix);
}

// The Qwen3-VL vision encoder of write_tiny_qwen3a_mmproj_gguf and write_tiny_qwen3vl_mmproj_gguf: 16x16 patches merged
// 2x2, two layers of width 16 with a fused QKV, M-RoPE and a learned position grid of 4x4; with `deepstack` its first
// layer is a deepstack layer, whose rows go to the text model's first layer.
template <typename Add> void add_tiny_qwen3vl_vision(gguf_file &f, const Add &add, bool deepstack) {
    constexpr int IMG = 64, PATCH = 16, V_EMBD = 16, V_HEAD = 2, V_FF = 32, V_LAYER = 2, MERGED = 4 * V_EMBD;
    constexpr int GRID = (IMG / PATCH) * (IMG / PATCH), HIDDEN = 32;
    f.flag("clip.use_gelu", true);
    f.u32("clip.vision.image_size", IMG);
    f.u32("clip.vision.patch_size", PATCH);
    clip_encoder_dims(f, "clip.vision", V_EMBD, V_FF, V_LAYER, N_EMBD, V_HEAD, 1e-6f);
    clip_image_mean_std(f);
    // the two frames of the temporal merge, a still image taken twice
    add("v.patch_embd.weight", {PATCH, PATCH, 3, V_EMBD}, -1);
    add("v.patch_embd.weight.1", {PATCH, PATCH, 3, V_EMBD}, -1);
    add("v.patch_embd.bias", {V_EMBD}, -1);
    add("v.position_embd.weight", {V_EMBD, GRID}, -1);
    for (int il = 0; il < V_LAYER; ++il) {
        add_vit_layer(add, "v.blk." + std::to_string(il) + ".", V_EMBD, V_FF, true, true);
    }
    if (deepstack) {
        // the deepstack merger of layer 0: its output, merged 2x2, normed and projected to N_EMBD
        add("v.deepstack.0.norm.weight", {MERGED}, 1.0f);
        add("v.deepstack.0.norm.bias", {MERGED}, 0.0f);
        add("v.deepstack.0.fc1.weight", {MERGED, HIDDEN}, -1);
        add("v.deepstack.0.fc1.bias", {HIDDEN}, -1);
        add("v.deepstack.0.fc2.weight", {HIDDEN, N_EMBD}, -1);
        add("v.deepstack.0.fc2.bias", {N_EMBD}, -1);
    }
    add("mm.0.weight", {MERGED, HIDDEN}, -1);
    add("mm.0.bias", {HIDDEN}, -1);
    add("mm.2.weight", {HIDDEN, N_EMBD}, -1);
    add("mm.2.bias", {N_EMBD}, -1);
}

// A random Qwen3.5 vision projector: Qwen3-VL's encoder alone and without a deepstack layer, so its rows are as wide as
// the text model's (tiny_model_spec::qwen35, vllm_d3).
inline std::string write_tiny_qwen3vl_mmproj_gguf(const std::string &prefix = "jllama-mmproj-qwen3vl") {
    gguf_file f("clip", 17, 4 * MIB);
    f.str("clip.projector_type", "qwen3vl_merger");
    f.flag("clip.has_vision_encoder", true);
    const auto add = f.sigma_or_adder();
    add_tiny_qwen3vl_vision(f, add, false);
    return f.write(prefix);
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
// The vision encoder is add_tiny_qwen3vl_vision's with its deepstack layer. Its rows are the projection's N_EMBD
// values plus N_EMBD per deepstack layer -- twice the audio rows, which mtmd pads with zeros since b12851
// (#33041) and refused as a "mismatch between vision and audio mmproj" before. The text model needs
// n_deepstack 1 (tiny_model_spec::n_deepstack) to take them.
inline std::string write_tiny_qwen3a_mmproj_gguf(const std::string &prefix = "jllama-mmproj-qwen3a",
                                                 bool with_vision = false) {
    constexpr int A_EMBD = 16, A_HEAD = 2, A_FF = 32, A_LAYER = 1, A_MEL = 16, CONV = 4, A_POS = 100;
    constexpr int OUT_BINS = 2; // 16 mel bins after three stride-2 convolutions
    constexpr int HIDDEN = 32;
    gguf_file f("clip", 13, 4 * MIB);
    f.str(with_vision ? "clip.audio.projector_type" : "clip.projector_type", "qwen3a");
    f.flag("clip.has_audio_encoder", true);
    f.u32("clip.audio.num_mel_bins", A_MEL);
    clip_encoder_dims(f, "clip.audio", A_EMBD, A_FF, A_LAYER, N_EMBD, A_HEAD, NORM_EPS);

    // value < 0: small noise (weights, biases); otherwise every element is value (norms).
    const auto add = f.sigma_or_adder();
    add("a.conv2d.1.weight", {3, 3, 1, CONV}, -1);
    add("a.conv2d.1.bias", {CONV}, -1);
    add("a.conv2d.2.weight", {3, 3, CONV, CONV}, -1);
    add("a.conv2d.2.bias", {CONV}, -1);
    add("a.conv2d.3.weight", {3, 3, CONV, CONV}, -1);
    add("a.conv2d.3.bias", {CONV}, -1);
    add("a.conv_out.weight", {OUT_BINS * CONV, A_EMBD}, -1);
    add("a.position_embd.weight", {A_EMBD, A_POS}, -1);
    for (int il = 0; il < A_LAYER; ++il) {
        add_vit_layer(add, "a.blk." + std::to_string(il) + ".", A_EMBD, A_FF);
    }
    add("a.post_ln.weight", {A_EMBD}, 1.0f);
    add("a.post_ln.bias", {A_EMBD}, 0.0f);
    add("mm.a.mlp.1.weight", {A_EMBD, HIDDEN}, -1);
    add("mm.a.mlp.1.bias", {HIDDEN}, -1);
    add("mm.a.mlp.2.weight", {HIDDEN, N_EMBD}, -1);
    add("mm.a.mlp.2.bias", {N_EMBD}, -1);
    if (with_vision) {
        f.rng.seed(17);
        f.flag("clip.has_vision_encoder", true);
        f.str("clip.vision.projector_type", "qwen3vl_merger");
        add_tiny_qwen3vl_vision(f, add, true);
    }
    return f.write(prefix);
}

// Cohere Transcribe 2.0 (b13189, #34034): the decoder (arch cohere_asr_v2) and its audio projector, in the layout
// of upstream's converter (conversion/cohere_asr.py). The decoder is an encoder-decoder model whose encoder is the
// identity over the projector's rows: llama_encode keeps them for the cross attention, the text prompt is decoded
// after them. Every layer: self attention with RMS norms on queries and keys and NeoX RoPE (grouped, one key head),
// cross attention over the encoder rows (no RoPE, RMS norms on queries and keys, a key head per query head), a SwiGLU
// feed-forward; the output is tied to the token embedding (an output.weight fails the load). The vocabulary is
// SentencePiece (llama) with the 256 byte pieces, the task tags the chat template and the transcription preset use
// as control tokens, and the lowercase letters; the template is the converter's. COHERE_ASR_DEC_START is the decoder
// start token llama.cpp puts before the text of an encoder-decoder prompt.
constexpr int COHERE_ASR_EMBD = 32, COHERE_ASR_DEC_START = 1;
inline const char *cohere_asr_chat_template() {
    return "{%- set ns = namespace(task='<|verbatim|><|unklang|>') -%}"
           "{%- for message in messages -%}"
           "{%- if message['role'] == 'system' -%}{%- set ns.task = message['content'] -%}"
           "{%- elif message['role'] == 'user' -%}{{- message['content'] -}}"
           "{%- endif -%}"
           "{%- endfor -%}"
           "{{- '<|startofcontext|><|startoftranscript|><|pnc|>' ~ ns.task -}}";
}
inline std::string write_tiny_cohere_asr_gguf(const std::string &prefix = "jllama-cohere-asr") {
    constexpr int N_HEAD = 2, N_HEAD_KV = 1, HEAD = 16, FF = 64, N_LAYER = 2;
    gguf_file f("cohere_asr_v2", 67);
    f.decoder_dims(1024, COHERE_ASR_EMBD, N_LAYER, FF, N_HEAD, N_HEAD_KV);
    f.rms_norm_epsilon();
    f.u32(f.key("decoder_start_token_id"), COHERE_ASR_DEC_START);

    tiny_vocabulary vocab;
    vocab.add("<unk>", PIECE_UNKNOWN);
    for (const char *t : {"<s>", "<|endoftext|>", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|nopnc|>",
                          "<|verbatim|>", "<|unklang|>", "<|en|>", "<|de|>", "<|fr|>"}) {
        vocab.control(t);
    }
    vocab.byte_pieces();
    vocab.add(SPACE_PIECE, PIECE_NORMAL); // the word start
    for (char c = 'a'; c <= 'z'; ++c) {
        vocab.add(std::string(1, c), PIECE_NORMAL);
    }
    const int n_vocab = vocab.size();
    vocab.write_scored(f, "llama", "default");
    f.flag("tokenizer.ggml.add_space_prefix", true);
    f.flag("tokenizer.ggml.add_bos_token", false);
    f.flag("tokenizer.ggml.add_eos_token", false);
    f.bos_eos(1, 2);
    f.str("tokenizer.chat_template", cohere_asr_chat_template());

    f.random("token_embd.weight", {COHERE_ASR_EMBD, n_vocab});
    f.ones("output_norm.weight", COHERE_ASR_EMBD);
    for (int il = 0; il < N_LAYER; ++il) {
        const std::string p = block(il);
        const std::string c = "dec.blk." + std::to_string(il) + ".";
        f.ones(p + "attn_norm.weight", COHERE_ASR_EMBD);
        f.attention(p, COHERE_ASR_EMBD, N_HEAD * HEAD, N_HEAD_KV * HEAD, COHERE_ASR_EMBD);
        f.qk_norms(p, HEAD);
        f.ones(c + "cross_attn_norm.weight", COHERE_ASR_EMBD);
        f.random(c + "cross_attn_q.weight", {COHERE_ASR_EMBD, N_HEAD * HEAD});
        // the encoder rows are strong enough to move the answer: the projector's rows are small next to a token
        f.random(c + "cross_attn_k.weight", {COHERE_ASR_EMBD, N_HEAD * HEAD}, 1.0f);
        f.random(c + "cross_attn_v.weight", {COHERE_ASR_EMBD, N_HEAD * HEAD}, 1.0f);
        f.random(c + "cross_attn_o.weight", {N_HEAD * HEAD, COHERE_ASR_EMBD});
        f.ones(c + "cross_attn_q_norm.weight", HEAD);
        f.ones(c + "cross_attn_k_norm.weight", HEAD);
        f.ones(p + "ffn_norm.weight", COHERE_ASR_EMBD);
        f.swiglu_ffn(p, COHERE_ASR_EMBD, FF);
    }
    return f.write(prefix);
}

// The projector of the decoder above (projector type cohere_asr_v2): the conv subsampling (a convolution, then a
// depthwise and a pointwise convolution twice, each stride 2 over time and mel bins, CA_CH channels), its output
// projection, one macaron conformer layer (half a SwiGLU feed-forward, attention with RMS norms on queries and keys
// and NeoX RoPE, the convolution module of a GLU, a depthwise convolution of CA_KERNEL taps, a folded batch norm and
// a pointwise convolution, the other half feed-forward), the final RMS norm and the bridge to the decoder's width.
// 16 mel bins (the real 128) from a filter bank of rectangles, a Hann window of 400; llama.cpp fixes 16 kHz, a hop of
// 160 and the subsampling by 8, so a clip of n samples is ceil(floor(n / 160) / 8) rows.
constexpr int CA_MEL = 16, CA_EMBD = 16, CA_CH = 4, CA_KERNEL = 3;
inline std::string write_tiny_cohere_asr_mmproj_gguf(const std::string &prefix = "jllama-cohere-asr-mmproj") {
    constexpr int A_HEAD = 2, A_FF = 32, A_LAYER = 1, N_FFT_BINS = 257, WINDOW = 400;
    constexpr int OUT_BINS = 2; // 16 mel bins after three stride-2 convolutions
    gguf_file f("clip", 71);
    f.str("clip.projector_type", "cohere_asr_v2");
    f.flag("clip.has_audio_encoder", true);
    f.u32("clip.audio.num_mel_bins", CA_MEL);
    clip_encoder_dims(f, "clip.audio", CA_EMBD, A_FF, A_LAYER, COHERE_ASR_EMBD, A_HEAD, NORM_EPS);
    f.u32("clip.audio.subsampling_factor", 8);
    f.u32("clip.audio.conv_kernel_size", CA_KERNEL);

    // value < 0: small noise (weights, biases); otherwise every element is value (norms).
    const auto add = f.sigma_or_adder(0.3f);
    // a rectangle of 16 frequency bins per mel bin, and a symmetric Hann window (the converter's periodic=False)
    float *filters = f32_data(add("a.mel_filters", {N_FFT_BINS, CA_MEL}, 0.0f));
    for (int m = 0; m < CA_MEL; ++m) {
        for (int k = 1 + 16 * m; k < 1 + 16 * (m + 1); ++k) {
            filters[m * N_FFT_BINS + k] = 1.0f / 16.0f;
        }
    }
    float *window = f32_data(add("a.window", {WINDOW}, 0.0f));
    for (int i = 0; i < WINDOW; ++i) {
        window[i] = 0.5f - 0.5f * std::cos(2.0f * 3.14159265f * static_cast<float>(i) / (WINDOW - 1));
    }
    add("a.conv1d.0.weight", {3, 3, 1, CA_CH}, -1);
    add("a.conv1d.0.bias", {1, 1, CA_CH, 1}, -1);
    for (int i : {2, 5}) {
        add("a.conv1d." + std::to_string(i) + ".weight", {3, 3, 1, CA_CH}, -1);
        add("a.conv1d." + std::to_string(i) + ".bias", {1, 1, CA_CH, 1}, -1);
        add("a.conv1d." + std::to_string(i + 1) + ".weight", {1, 1, CA_CH, CA_CH}, -1);
        add("a.conv1d." + std::to_string(i + 1) + ".bias", {1, 1, CA_CH, 1}, -1);
    }
    add("a.pre_encode.out.weight", {OUT_BINS * CA_CH, CA_EMBD}, -1);
    add("a.pre_encode.out.bias", {CA_EMBD}, -1);
    for (int il = 0; il < A_LAYER; ++il) {
        const std::string p = "a.blk." + std::to_string(il) + ".";
        for (const char *n : {"ffn_norm", "ffn_norm_1", "ln1", "norm_conv"}) {
            add(p + n + ".weight", {CA_EMBD}, 1.0f);
        }
        for (const char *ffn : {"", "_1"}) {
            add(p + "ffn_up" + ffn + ".weight", {CA_EMBD, A_FF}, -1);
            add(p + "ffn_up" + ffn + ".bias", {A_FF}, -1);
            add(p + "ffn_gate" + ffn + ".weight", {CA_EMBD, A_FF}, -1);
            add(p + "ffn_gate" + ffn + ".bias", {A_FF}, -1);
            add(p + "ffn_down" + ffn + ".weight", {A_FF, CA_EMBD}, -1);
            add(p + "ffn_down" + ffn + ".bias", {CA_EMBD}, -1);
        }
        for (const char *n : {"attn_q", "attn_k", "attn_v", "attn_out"}) {
            add(p + n + ".weight", {CA_EMBD, CA_EMBD}, -1);
        }
        add(p + "attn_q_norm.weight", {CA_EMBD / A_HEAD}, 1.0f);
        add(p + "attn_k_norm.weight", {CA_EMBD / A_HEAD}, 1.0f);
        add(p + "conv_pw1.weight", {CA_EMBD, 2 * CA_EMBD}, -1);
        add(p + "conv_pw1.bias", {2 * CA_EMBD}, -1);
        add(p + "conv_dw.weight", {CA_KERNEL, CA_EMBD}, -1);
        add(p + "conv_dw.bias", {CA_EMBD}, -1);
        add(p + "conv_norm.weight", {CA_EMBD}, 1.0f);
        add(p + "conv_norm.bias", {CA_EMBD}, -1);
        add(p + "conv_pw2.weight", {CA_EMBD, CA_EMBD}, -1);
        add(p + "conv_pw2.bias", {CA_EMBD}, -1);
    }
    add("a.post_ln.weight", {CA_EMBD}, 1.0f);
    add("mm.a.fc.weight", {CA_EMBD, COHERE_ASR_EMBD}, -1);
    return f.write(prefix);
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
// The pair of a random Reverb-TTS (llama.cpp b13289, #34638): masked diffusion over 8 codebooks of 1024 codes plus
// the mask with a non-causal Qwen3 backbone, in the layout of upstream's converter (conversion/reverb.py). Every
// width llama.cpp leaves free is small; what it fixes stays: 8 codebooks, 1025 codes, 960 samples a frame at 24 kHz.
//
// The backbone: one qwen3 layer without causal attention (the pipeline refuses a causal context), the GPT-2 byte
// tokens (a letter's id is its byte) and the seven tags of the prompt the driver builds as control tokens:
// <|denoise|><|lang_start|>xx<|lang_end|><|instruct_start|>None<|instruct_end|><|text_start|>, the transcript of the
// reference, the text, <|text_end|> and the reference's frames.
constexpr int REVERB_EMBD = 32;
inline std::string write_tiny_reverb_gguf(const std::string &prefix = "jllama-reverb") {
    constexpr int N_HEAD = 2, N_HEAD_KV = 1, HEAD = 16, FF = 64, N_LAYER = 1;
    gguf_file f("qwen3", 73);
    f.decoder_dims(8192, REVERB_EMBD, N_LAYER, FF, N_HEAD, N_HEAD_KV);
    f.head_length(HEAD);
    f.f32(f.key("attention.layer_norm_rms_epsilon"), 1e-6f);
    f.f32(f.key("rope.freq_base"), 1000000.0f);
    f.flag(f.key("attention.causal"), false);

    tiny_vocabulary vocab = tiny_vocabulary::bytes();
    for (const char *t : {"<|endoftext|>", "<|denoise|>", "<|lang_start|>", "<|lang_end|>", "<|instruct_start|>",
                          "<|instruct_end|>", "<|text_start|>", "<|text_end|>"}) {
        vocab.control(t);
    }
    const int n_vocab = vocab.size();
    vocab.write_gpt2(f, "qwen2");
    f.u32("tokenizer.ggml.eos_token_id", 256);
    f.flag("tokenizer.ggml.add_bos_token", false);

    f.random("token_embd.weight", {REVERB_EMBD, n_vocab});
    f.ones("output_norm.weight", REVERB_EMBD);
    for (int il = 0; il < N_LAYER; ++il) {
        f.qwen3_layer(block(il), REVERB_EMBD, N_HEAD, N_HEAD_KV, HEAD, FF);
    }
    return f.write(prefix);
}

// The projector of the backbone above (reverb_gen): the code tables (a row of the backbone's width per code of each
// codebook, and the head of the same shape the logits come from), the residual VQ folded to REVERB_LATENT latent
// channels, and the snake VAE decoder of four blocks of strides 8, 5, 4 and 6 (960 samples a frame) with
// REVERB_VAE channels. Two predefined voices, REVERB_VOICE first (the default): REVERB_VOICE_FRAMES rows each, the
// transcript REVERB_VOICE_TEXT as the backbone's token ids and a speaking time of REVERB_VOICE_FRAMES frames. No
// speaker encoder: the pair speaks the predefined voices only.
constexpr int REVERB_LATENT = 4, REVERB_VAE = 4, REVERB_VOICE_FRAMES = 20;
constexpr const char *REVERB_VOICE = "en_male_narrator_1";
constexpr const char *REVERB_VOICE_2 = "de_female_1";
constexpr const char *REVERB_VOICE_TEXT = "abcdefghij"; // a text weight of 10, half a letter a frame
inline std::string write_tiny_reverb_mmproj_gguf(const std::string &prefix = "jllama-reverb-mmproj") {
    constexpr int N_CB = 8, N_CODES = 1025, N_ENTRIES = 1024;
    gguf_file f("clip", 79);
    clip_generator_keys(f, "clip.gen.audio", "reverb_gen", REVERB_EMBD, REVERB_EMBD, REVERB_EMBD, 0, 1, NORM_EPS);
    f.str("clip.gen.audio.default_voice", REVERB_VOICE);

    // value < 0: noise of that magnitude (weights); otherwise every element is value (norms, biases)
    const auto add = f.noise_or_adder();
    add("a.gen.code.embd.weight", {REVERB_EMBD, N_CODES, N_CB}, -0.3f);
    add("a.gen.code.head.weight", {REVERB_EMBD, N_CODES, N_CB}, -0.3f);
    add("a.gen.rvq.weight", {REVERB_LATENT, N_CB * N_ENTRIES}, -0.3f);
    add("a.gen.rvq.bias", {REVERB_LATENT}, 0.0f);

    // 960 samples a frame, snakes with a beta of one
    add_snake_vae(add, {REVERB_LATENT, REVERB_VAE, {8, 5, 4, 6}, 3, -0.3f, 1.0f, -0.5f});

    // the voices: their frames as rows of the backbone's width, the transcript's token ids, the speaking time
    for (const char *voice : {REVERB_VOICE, REVERB_VOICE_2}) {
        const std::string name = std::string("voice.") + voice;
        add(name, {REVERB_EMBD, REVERB_VOICE_FRAMES}, -0.3f);
        const std::string text = REVERB_VOICE_TEXT;
        float *ids = f32_data(add(name + ".text", {static_cast<int64_t>(text.size())}, 0.0f));
        for (size_t i = 0; i < text.size(); ++i) {
            ids[i] = static_cast<float>(static_cast<unsigned char>(text[i]));
        }
        add(name + ".speech", {1}, static_cast<float>(REVERB_VOICE_FRAMES));
    }
    return f.write(prefix);
}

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
    gguf_file f("zonos3", 23);
    f.decoder_dims(8192, EMBD, 2, FF, N_HEAD_A, N_HEAD_A);
    f.head_length(HEAD);
    f.u32(f.key("rope.dimension_count"), HEAD);
    f.f32(f.key("rope.freq_base"), 10000.0f);
    f.rms_norm_epsilon();
    f.u32(f.key("full_attention_interval"), 2);
    f.u32(f.key("ssm.conv_kernel"), GDN_KERNEL);
    f.u32(f.key("ssm.inner_size"), D_INNER);
    f.u32(f.key("ssm.state_size"), GDN_HEAD_DIM);
    f.u32(f.key("ssm.time_step_rank"), GDN_HEADS);
    f.u32(f.key("ssm.group_count"), GDN_HEADS);
    f.u32(f.key("leading_dense_block_count"), 2);
    f.u32(f.key("expert_feed_forward_length"), FF);
    f.u32(f.key("moe_latent_size"), 16);

    tiny_vocabulary vocab = tiny_vocabulary::bytes({"<|unused_0|>", "<|unused_1|>", "<|bos|>", "<|eos|>"});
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
    for (const std::string &condition : conditions) {
        vocab.control(condition);
    }
    const int n_vocab = vocab.size();
    vocab.write_gpt2(f, "zonos3");
    f.bos_eos(2, 3);
    f.flag("tokenizer.ggml.add_bos_token", true);
    f.flag("tokenizer.ggml.add_eos_token", true);
    if (!chat_template.empty()) { // the default chat template, which llama.cpp parses at every load
        f.str("tokenizer.chat_template", chat_template);
    }
    if (!tts_template.empty()) {
        f.str("tokenizer.chat_template.tts", tts_template);
    }
    if (!dicts.empty()) {
        std::vector<std::string> names;
        for (const tiny_tts_dict &d : dicts) {
            names.push_back(d.name);
            f.strs("tokenizer.tts_dict." + d.name + ".keys", d.keys);
            f.strs("tokenizer.tts_dict." + d.name + ".values", d.values);
        }
        f.strs("tokenizer.tts_dicts", names);
    }

    f.random("token_embd.weight", {EMBD, n_vocab});
    f.ones("output_norm.weight", EMBD);
    f.ones("output_res_score.weight", EMBD);
    for (int il = 0; il < 2; ++il) {
        const std::string p = block(il);
        f.ones(p + "attn_norm.weight", EMBD);
        f.ones(p + "ffn_norm.weight", EMBD);
        f.ones(p + "attn_res_score.weight", EMBD);
        f.ones(p + "ffn_res_score.weight", EMBD);
        if (il == 0) { // the gated delta net
            f.random(p + "attn_qkv.weight", {EMBD, 3 * D_INNER});
            f.random(p + "attn_gate.weight", {EMBD, D_INNER});
            f.random(p + "ssm_conv1d.weight", {GDN_KERNEL, 3 * D_INNER});
            f.ones(p + "ssm_dt.bias", GDN_HEADS);
            // -A_log.exp(): negative, so the state decays
            f.fixed(p + "ssm_a", {GDN_HEADS}, std::vector<float>(GDN_HEADS, -0.5f));
            f.random(p + "ssm_alpha.weight", {EMBD, GDN_HEADS});
            f.random(p + "ssm_beta.weight", {EMBD, GDN_HEADS});
            f.ones(p + "ssm_norm.weight", GDN_HEAD_DIM);
            f.random(p + "ssm_out.weight", {D_INNER, EMBD});
        } else { // attention with a per-head output gate and a weighted QK norm on Q
            f.attention(p, EMBD, N_HEAD_A * HEAD, N_HEAD_A * HEAD, EMBD);
            f.noise_or(p + "attn_q_norm.weight", {HEAD, N_HEAD_A}, 1.0f);
            f.random(p + "attn_gate.weight", {EMBD, N_HEAD_A});
        }
        f.swiglu_ffn(p, EMBD, FF);
    }
    return f.write(prefix);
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
    gguf_file f("clip", 29, 64 * MIB);
    clip_generator_keys(f, "clip.gen.audio", "zonos3_gen", EMBD, EMBD, 0, 0, 0, NORM_EPS);

    // value < 0: noise of that magnitude (weights); otherwise every element is value (norms, biases)
    const auto add = f.noise_or_adder();
    add("a.gen.code.head.weight", {EMBD, N_CB * N_CB_ROWS}, NOISE);
    add("a.gen.code.out_embd.weight", {EMBD, N_CB * N_CB_ROWS}, -0.05f);
    add("voice.test", {EMBD, 3}, NOISE);

    const std::string w = "a.gen.wav";
    auto convnext = [&](const std::string &q, int c) {
        add(q + ".dw.weight", {K, c}, NOISE);
        add(q + ".dw.bias", {c}, 0.0f);
        add(q + ".norm.weight", {c}, 1.0f);
        add(q + ".norm.bias", {c}, 0.0f);
        add(q + ".pw1.weight", {c, PW}, NOISE);
        add(q + ".pw1.bias", {PW}, 0.0f);
        add(q + ".pw2.weight", {PW, c}, NOISE);
        add(q + ".pw2.bias", {c}, 0.0f);
    };
    add(w + ".sem.table", {SEM, N_CODES}, NOISE);
    add(w + ".sem.bias", {SEM}, 0.0f);
    convnext(w + ".sem.0", SEM);
    add(w + ".sem.out.weight", {SEM, LATENT}, NOISE);
    add(w + ".sem.out.bias", {LATENT}, 0.0f);
    add(w + ".res.table", {LATENT, (N_CB - 1) * N_CODES}, NOISE);
    add(w + ".res.bias", {LATENT, N_CB - 1}, 0.0f);
    // each stage projects to STAGE channels; between two stages the patch-up halves them
    int channels = LATENT;
    for (int s = 0; s < 5; ++s) {
        add(w + ".stage." + std::to_string(s) + ".in.weight", {channels, STAGE}, NOISE);
        channels = s < 4 ? STAGE / 2 : STAGE;
    }
    convnext(w + ".head.0", STAGE);
    add(w + ".head.norm.weight", {STAGE}, 1.0f);
    add(w + ".head.norm.bias", {STAGE}, 0.0f);
    add(w + ".head.out.weight", {STAGE, SPEC_ROWS}, -0.01f);
    add(w + ".head.out.bias", {SPEC_ROWS}, 0.0f);
    add(w + ".mixer.weight", {3, 2}, NOISE);
    add(w + ".resample.weight", {736, 735}, -0.01f);
    return f.write(prefix);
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
    gguf_file f("qwen3", 31, 32 * MIB);
    f.decoder_dims(8192, EMBD, 1, FF, N_HEAD, N_HEAD);
    f.head_length(HEAD);
    f.f32(f.key("rope.freq_base"), 10000.0f);
    f.f32(f.key("attention.layer_norm_rms_epsilon"), 1e-6f);
    f.flag(f.key("classifier_free_guidance"), true);

    tiny_vocabulary vocab = tiny_vocabulary::bytes();
    for (int id = vocab.size(); id < N_VOCAB; ++id) {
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
        vocab.add(name, type);
    }
    vocab.write_gpt2(f, "qwen2");
    f.u32("tokenizer.ggml.eos_token_id", 151670);
    f.flag("tokenizer.ggml.add_bos_token", false);
    f.str("tokenizer.chat_template.tts", "{{- '<|im_start|>' ~ messages[0]['content'] ~ '<|audio_start|>' -}}");

    f.random("token_embd.weight", {EMBD, N_VOCAB});
    f.ones("output_norm.weight", EMBD);
    f.qwen3_layer(block(0), EMBD, N_HEAD, N_HEAD, HEAD, FF);
    return f.write(prefix);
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
    gguf_file f("clip", 37);
    clip_generator_keys(f, "clip.gen.audio", "minimax_music3_gen", EMBD, EMBD, FF, 1, N_HEAD, 1e-6f);

    // value < 0: noise of that magnitude (weights); otherwise every element is value (norms, biases)
    const auto add = f.noise_or_adder();
    const std::string c = "a.gen.code";
    add(c + ".blk.0.ln1.weight", {EMBD}, 1.0f);
    add_attention(add, c + ".blk.0.", EMBD, EMBD, EMBD, EMBD);
    add(c + ".blk.0.ln2.weight", {EMBD}, 1.0f);
    f.swiglu_ffn(c + ".blk.0.", EMBD, FF);
    add(c + ".position_embd.weight", {EMBD, N_CB + 1}, NOISE);
    add(c + ".post_ln.weight", {EMBD}, 1.0f);
    add(c + ".proj_in.weight", {EMBD, EMBD}, NOISE);
    add(c + ".embd.weight", {EMBD, N_CODES, N_CB}, NOISE);
    add(c + ".head.weight", {EMBD, N_CODES, N_CB}, NOISE);
    add(c + ".out_embd.weight", {EMBD, N_SEMANTIC}, NOISE);

    add("a.gen.cond.layer_w", {N_CB + 1}, 1.0f / (N_CB + 1));
    add("a.gen.cond.proj.weight", {3, EMBD, N_COND}, NOISE);
    add("a.gen.cond.proj.bias", {N_COND}, 0.0f);

    const std::string flow = "a.gen.flow";
    add(flow + ".time_freq", {FREQ}, -1.0f);
    add(flow + ".time_in.weight", {2 * FREQ, TIME}, NOISE);
    add(flow + ".time_in.bias", {TIME}, 0.0f);
    add(flow + ".time_out.weight", {TIME, DIT}, NOISE);
    add(flow + ".time_out.bias", {DIT}, 0.0f);
    add(flow + ".pre.weight", {N_IN, N_IN}, -0.01f);
    add(flow + ".proj_in.weight", {N_IN, DIT}, -0.05f);
    add(flow + ".proj_out.weight", {DIT, N_LATENT}, -0.05f);
    add(flow + ".post.weight", {N_LATENT, N_LATENT}, -0.01f);
    add(flow + ".blk.0.ln1.weight", {DIT}, 1.0f);
    add(flow + ".blk.0.ln1.bias", {DIT}, 0.0f);
    add_attention(add, flow + ".blk.0.", DIT, DIT, DIT, DIT);
    add(flow + ".blk.0.ln2.weight", {DIT}, 1.0f);
    add(flow + ".blk.0.ln2.bias", {DIT}, 0.0f);
    add(flow + ".blk.0.ffn_up.weight", {DIT, DIT_FF}, NOISE);
    add(flow + ".blk.0.ffn_up.bias", {DIT_FF}, 0.0f);
    add(flow + ".blk.0.ffn_gate.weight", {DIT, DIT_FF}, NOISE);
    add(flow + ".blk.0.ffn_gate.bias", {DIT_FF}, 0.0f);
    add(flow + ".blk.0.ffn_down.weight", {DIT_FF, DIT}, NOISE);
    add(flow + ".blk.0.ffn_down.bias", {DIT}, 0.0f);

    add("a.gen.vae.in_proj.weight", {1, N_LATENT / 2, VAE}, NOISE);
    add("a.gen.vae.in_proj.bias", {VAE}, 0.0f);
    add_snake_vae(add, {VAE, VAE, {8, 8, 8}}); // 512 samples per latent frame
    return f.write(prefix);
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
    gguf_file f("qwen3", 41, 32 * MIB);
    f.decoder_dims(context_length, EMBD, 1, FF, N_HEAD, N_HEAD);
    f.head_length(HEAD);
    f.f32(f.key("rope.freq_base"), 1000000.0f);
    f.f32(f.key("attention.layer_norm_rms_epsilon"), 1e-6f);
    f.flag(f.key("classifier_free_guidance"), true);

    // the specials the converter numbers from <|endoftext|> on, <abc> and </abc> among the extras
    std::vector<std::string> specials = {"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<R>",
                                         "<S>",           "<X>",          "<mask>",     "<sep>"};
    for (int i = 0; i < 200; ++i) {
        specials.push_back("<extra_" + std::to_string(i) + ">");
    }
    specials[ABC_START - EOD] = "<abc>";
    specials[ABC_END - EOD] = "</abc>";
    tiny_vocabulary vocab = tiny_vocabulary::bytes();
    for (int id = vocab.size(); id < N_VOCAB; ++id) {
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
        vocab.add(name, type);
    }
    vocab.write_gpt2(f, "qwen2");
    f.bos_eos(EOD, MUSIC_END);
    f.u32("tokenizer.ggml.padding_token_id", EOD);
    f.flag("tokenizer.ggml.add_bos_token", false);
    // upstream's TTS_TEMPLATE (conversion/yue2.py), verbatim
    f.str(
        "tokenizer.chat_template.tts",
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

    ggml_tensor *embd = f.random("token_embd.weight", {EMBD, N_VOCAB});
    auto *e = f32_data(embd);
    for (int64_t t = 0; t < N_VOCAB; ++t) {
        e[t * EMBD] = t == ABC_END ? 50.0f : 5.0f;
    }
    f.ones("output_norm.weight", EMBD);
    f.qwen3_layer(block(0), EMBD, N_HEAD, N_HEAD, HEAD, FF);
    return f.write(prefix);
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
    gguf_file f("clip", 43, 8 * MIB);
    clip_generator_keys(f, "clip.gen.audio", "yue2_gen", EMBD, EMBD, FF, 1, N_HEAD, 1e-6f, N_HEAD);

    // value < 0: noise of that magnitude (weights); otherwise every element is value (norms, biases)
    const auto add = f.noise_or_adder();
    const std::string n = "a.gen.nar";
    add(n + ".inp.weight", {N_LATENT, EMBD}, NOISE);
    add(n + ".inp.bias", {EMBD}, 0.0f);
    add(n + ".out.weight", {EMBD, N_LATENT}, NOISE);
    add(n + ".out.bias", {N_LATENT}, 0.0f);
    add(n + ".time.0.weight", {N_FREQ, EMBD}, -0.05f);
    add(n + ".time.0.bias", {EMBD}, 0.0f);
    add(n + ".time.2.weight", {EMBD, EMBD}, NOISE);
    add(n + ".time.2.bias", {EMBD}, 0.0f);
    f.qwen3_layer(n + ".blk.0.", EMBD, N_HEAD, N_HEAD, HEAD, FF);
    add(n + ".output_norm.weight", {EMBD}, 1.0f);

    // 1920 samples per latent frame, two output channels without a bias
    add_snake_vae(add, {N_LATENT, VAE, {8, 12, 20}, 7, NOISE, 0.5f, NOISE, 2, false});
    return f.write(prefix);
}

// The pair of a random Pocket TTS (kyutai, llama.cpp's pockettts / pockettts_gen), in the layout of
// CI's real english_2026-04 pair, read from its GGUFs: the backbone is a pre-norm transformer with
// LayerNorm and a GELU feed-forward, no output head (llama.cpp reuses the token embedding), and the
// T5 Unigram vocabulary of the checkpoint's shape -- <unk>, <s>, </s>, <pad>, 256 byte pieces, the
// pieces, and the three control tokens the pipeline looks up by text (<|pad|>, <|bos_before_voice|>,
// <|audio_bos|>), no BOS or EOS added. The pipeline feeds no token back: the flow net in the mmproj
// turns each hidden state into a latent, the Mimi decoder the latents into 24 kHz audio.
// extra_pieces: further text pieces, after the words (the sentence marks a text is split at must be pieces);
// tts_template: tokenizer.chat_template.tts, which prepares the text (Phonon's converter writes one).
inline std::string write_tiny_pockettts_gguf(const std::string &prefix = "jllama-pockettts",
                                             const std::vector<std::string> &extra_pieces = {},
                                             const std::string &tts_template = "") {
    constexpr int EMBD = 32, N_HEAD = 2, FF = 64, N_LAYER = 2;
    gguf_file f("pockettts", 41);
    f.decoder_dims(4096, EMBD, N_LAYER, FF, N_HEAD, -1, true);
    f.f32(f.key("rope.freq_base"), 10000.0f);
    f.layer_norm_epsilon();

    tiny_vocabulary vocab;
    vocab.piece("<unk>", 0.0f, PIECE_UNKNOWN);
    vocab.piece("<s>", 0.0f, PIECE_CONTROL);
    vocab.piece("</s>", 0.0f, PIECE_CONTROL);
    vocab.piece("<pad>", 0.0f, PIECE_CONTROL);
    vocab.byte_pieces();
    vocab.piece(SPACE_PIECE, -2.0f); // U+2581
    vocab.printable_ascii(-10.0f);
    vocab.sentencepiece_words({"hello", "world"});
    for (const std::string &piece : extra_pieces) {
        vocab.piece(piece, -2.0f);
    }
    vocab.piece("<|pad|>", 0.0f, PIECE_CONTROL);
    vocab.piece("<|bos_before_voice|>", 0.0f, PIECE_CONTROL);
    vocab.piece("<|audio_bos|>", 0.0f, PIECE_CONTROL);
    const int n_vocab = vocab.size();
    vocab.write_scored(f, "t5", "default");
    f.flag("tokenizer.ggml.add_space_prefix", true);
    f.flag("tokenizer.ggml.remove_extra_whitespaces", false);
    f.flag("tokenizer.ggml.add_bos_token", false);
    f.flag("tokenizer.ggml.add_eos_token", false);

    if (!tts_template.empty()) {
        f.str("tokenizer.chat_template.tts", tts_template);
    }

    f.random("token_embd.weight", {EMBD, n_vocab});
    f.ones("output_norm.weight", EMBD);
    f.random("output_norm.bias", {EMBD}, 0.0f);
    for (int il = 0; il < N_LAYER; ++il) {
        const std::string p = block(il);
        f.ones(p + "attn_norm.weight", EMBD);
        f.random(p + "attn_norm.bias", {EMBD}, 0.0f);
        f.ones(p + "ffn_norm.weight", EMBD);
        f.random(p + "ffn_norm.bias", {EMBD}, 0.0f);
        for (const char *m : {"attn_q", "attn_k", "attn_v", "attn_output"}) {
            f.random(p + m + ".weight", {EMBD, EMBD});
        }
        f.random(p + "ffn_up.weight", {EMBD, FF});
        f.random(p + "ffn_down.weight", {FF, EMBD});
    }
    return f.write(prefix);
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
    gguf_file f("clip", 43);
    clip_generator_keys(f, "clip.gen.audio", "pockettts_gen", EMBD, WE, WFF, 1, 2, NORM_EPS);
    f.str("clip.gen.audio.model_variant", variant.c_str());

    // value < 0: noise of that magnitude (weights); otherwise every element is value (norms, biases)
    const auto add = f.noise_or_adder();
    int rows = 3;
    for (const std::string &v : voices) {
        add("voice." + v, {EMBD, rows++}, NOISE);
    }
    const std::string flow = "a.gen.flow";
    add("a.gen.emb_mean", {LAT}, 0.0f);
    add("a.gen.emb_std", {LAT}, 1.0f);
    add(flow + ".cond_embd.weight", {EMBD, FC}, NOISE);
    add(flow + ".cond_embd.bias", {FC}, 0.0f);
    add(flow + ".final.ada.weight", {FC, 2 * FC}, NOISE);
    add(flow + ".final.ada.bias", {2 * FC}, 0.0f);
    add(flow + ".final.proj.weight", {FC, LAT}, NOISE);
    add(flow + ".final.proj.bias", {LAT}, 0.0f);
    add(flow + ".input_proj.weight", {LAT, FC}, NOISE);
    add(flow + ".input_proj.bias", {FC}, 0.0f);
    for (int b = 0; b < 2; ++b) {
        const std::string q = flow + ".blk." + std::to_string(b);
        add(q + ".ada.weight", {FC, 3 * FC}, NOISE);
        add(q + ".ada.bias", {3 * FC}, 0.0f);
        add(q + ".norm.weight", {FC}, 1.0f);
        add(q + ".norm.bias", {FC}, 0.0f);
        add(q + ".up.weight", {FC, FC}, NOISE);
        add(q + ".up.bias", {FC}, 0.0f);
        add(q + ".down.weight", {FC, FC}, NOISE);
        add(q + ".down.bias", {FC}, 0.0f);
    }
    for (int i = 0; i < 2; ++i) {
        const std::string q = flow + ".time." + std::to_string(i);
        add(q + ".freqs", {TF}, 0.5f);
        add(q + ".up.weight", {2 * TF, FC}, NOISE);
        add(q + ".up.bias", {FC}, 0.0f);
        add(q + ".down.weight", {FC, FC}, NOISE);
        add(q + ".down.bias", {FC}, 0.0f);
        add(q + ".norm", {FC}, 1.0f);
    }
    add("a.gen.input_linear.weight", {LAT, EMBD}, NOISE);
    add("a.gen.out_eos.weight", {EMBD, 1}, -0.01f);
    // the bias as given: through add() a negative bias was noise of that size (value < 0 means noise), so the stop
    // score of "-100" was one draw of N(0, 100), negative with the standard libraries' numbers by chance
    // (2026-12-07, found when the generator's numbers changed)
    f32_data(add("a.gen.out_eos.bias", {1}, 0.0f))[0] = eos_bias;

    const std::string w = "a.gen.wav";
    add(w + ".quant_out.weight", {LAT, WE}, NOISE);
    add(w + ".upsample.weight", {32, 1, WE}, NOISE);
    add(w + ".seanet.conv_in.weight", {7, WE, C0}, NOISE);
    add(w + ".seanet.conv_in.bias", {C0}, 0.0f);
    const int ratios[] = {6, 5, 4};
    int c = C0;
    for (int i = 0; i < 3; ++i) {
        const std::string q = w + ".seanet.blk." + std::to_string(i);
        add(q + ".scale_conv.weight", {2 * ratios[i], c / 2, c}, NOISE);
        add(q + ".scale_conv.bias", {c / 2}, 0.0f);
        c /= 2;
        add(q + ".res_conv1.weight", {3, c, c / 2}, NOISE);
        add(q + ".res_conv1.bias", {c / 2}, 0.0f);
        add(q + ".res_conv2.weight", {1, c / 2, c}, NOISE);
        add(q + ".res_conv2.bias", {c}, 0.0f);
    }
    add(w + ".seanet.conv_out.weight", {3, c, 1}, NOISE);
    add(w + ".seanet.conv_out.bias", {1}, 0.0f);
    const std::string t = w + ".tfm.blk.0";
    add(t + ".ls1.weight", {WE}, LAYER_SCALE);
    add(t + ".ls2.weight", {WE}, LAYER_SCALE);
    add(t + ".ln1.weight", {WE}, 1.0f);
    add(t + ".ln1.bias", {WE}, 0.0f);
    add(t + ".ln2.weight", {WE}, 1.0f);
    add(t + ".ln2.bias", {WE}, 0.0f);
    add(t + ".ffn_up.weight", {WE, WFF}, NOISE);
    add(t + ".ffn_down.weight", {WFF, WE}, NOISE);
    for (const char *m : {"attn_q", "attn_k", "attn_v", "attn_out"}) {
        add(t + "." + m + ".weight", {WE, WE}, NOISE);
    }
    return f.write(prefix);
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
    gguf_file f("qwen3tts", 47);
    f.decoder_dims(4096, EMBD, N_LAYER, FF, N_HEAD, N_HEAD_KV, true);
    f.head_length(HEAD);
    const std::vector<int32_t> sections = {4, 2, 2, 0}; // half the head, as the real 24/20/20 of 128
    f.i32s(f.key("rope.dimension_sections"), sections);
    f.f32(f.key("rope.freq_base"), 1000000.0f);
    f.f32(f.key("attention.layer_norm_rms_epsilon"), 1e-6f);

    // "assistant" merged letter by letter, and no merge that never applies
    tiny_vocabulary vocab = tiny_vocabulary::bytes();
    vocab.merges.clear();
    const std::string word = "assistant";
    for (size_t n = 2; n <= word.size(); ++n) {
        vocab.merge(word.substr(0, n - 1), word.substr(n - 1, 1));
    }
    for (const char *t : {"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<tts_pad>", "<tts_text_bos>",
                          "<tts_text_eod>", "<tts_text_bos_single>"}) {
        vocab.control(t);
    }
    const int codec_0 = vocab.size();
    const std::vector<std::string> codec_specials = {
        "<|codec_language_english|>", "<|codec_language_german|>", "<|codec_pad|>",     "<|codec_bos|>",
        "<|codec_eos_token|>",        "<|codec_think|>",           "<|codec_nothink|>", "<|codec_think_bos|>",
        "<|codec_think_eos|>"};
    for (int i = 0; i < TINY_QWEN3TTS_CODEC; ++i) {
        const int special = i - TINY_QWEN3TTS_CODEBOOK - 2;
        vocab.control(special >= 0 && special < static_cast<int>(codec_specials.size())
                          ? codec_specials[static_cast<size_t>(special)]
                          : "<|codec_" + std::to_string(i) + "|>");
    }
    const int n_vocab = vocab.size();
    const int codec_eos = codec_0 + TINY_QWEN3TTS_CODEBOOK + 2 + 4;
    std::vector<int32_t> suppress;
    for (int id = codec_0 + TINY_QWEN3TTS_CODEBOOK; id < n_vocab; ++id) {
        if (id != codec_eos || !ends) {
            suppress.push_back(id);
        }
    }
    vocab.write_gpt2(f, "qwen2");
    f.i32s("tokenizer.ggml.suppress_tokens", suppress);
    f.u32("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(codec_eos));
    f.flag("tokenizer.ggml.add_bos_token", false);
    f.flag("tokenizer.ggml.add_eos_token", false);

    f.random("token_embd.weight", {EMBD, n_vocab});
    f.ones("output_norm.weight", EMBD);
    // the codec head; the end of speech scores low, so a synthesis speaks until its frame cap
    ggml_tensor *head = f.random("output.weight", {EMBD, TINY_QWEN3TTS_CODEC});
    for (int i = 0; i < EMBD; ++i) {
        f32_data(head)[(codec_eos - codec_0) * EMBD + i] = 0.0f;
    }
    for (int il = 0; il < N_LAYER; ++il) {
        const std::string p = block(il);
        f.ones(p + "attn_norm.weight", EMBD);
        f.ones(p + "ffn_norm.weight", EMBD);
        f.attention(p, EMBD, N_HEAD * HEAD, N_HEAD_KV * HEAD, EMBD);
        f.qk_norms(p, HEAD);
        f.swiglu_ffn(p, EMBD, FF);
    }
    return f.write(prefix);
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
    gguf_file f("clip", 53);
    clip_generator_keys(f, "clip.gen.audio", "qwen3tts_gen", EMBD, CP, CP_FF, 1, 2, 1e-6f, 1);

    // value < 0: noise of that magnitude (weights); otherwise every element is value (norms, biases)
    const auto add = f.noise_or_adder();
    const int K = TINY_QWEN3TTS_CODEBOOK;
    // the code predictor
    add("a.gen.code.proj_in.weight", {EMBD, CP}, NOISE);
    add("a.gen.code.proj_in.bias", {CP}, 0.0f);
    add("a.gen.code.head.weight", {CP, K, N_AC}, NOISE);
    add("a.gen.code.embd.weight", {EMBD, K, N_AC}, NOISE);
    add("a.gen.code.out_embd.weight", {EMBD, TINY_QWEN3TTS_CODEC}, NOISE);
    add("a.gen.code.output_norm.weight", {CP}, 1.0f);
    const std::string c = "a.gen.code.blk.0";
    add(c + ".ln1.weight", {CP}, 1.0f);
    add(c + ".ln2.weight", {CP}, 1.0f);
    add_attention(add, c + ".", CP, 2 * CP_HEAD, CP_HEAD, CP);
    add(c + ".attn_q_norm.weight", {CP_HEAD}, 1.0f);
    add(c + ".attn_k_norm.weight", {CP_HEAD}, 1.0f);
    f.swiglu_ffn(c + ".", CP, CP_FF);

    // code2wav
    const std::string w = "a.gen.wav";
    add(w + ".quant.first.in_proj.weight", {H0, QD}, NOISE);
    add(w + ".quant.first.out_proj.weight", {QD, H0}, NOISE);
    add(w + ".quant.first.codebook.weight", {QD, K}, -0.5f);
    add(w + ".quant.rest.in_proj.weight", {H0, QD}, NOISE);
    add(w + ".quant.rest.out_proj.weight", {QD, H0}, NOISE);
    add(w + ".quant.rest.codebook.weight", {QD, K, N_AC}, -0.5f);
    add(w + ".pre_conv.weight", {3, H0, C1}, NOISE);
    add(w + ".pre_conv.bias", {C1}, 0.0f);
    add(w + ".tfm.in_proj.weight", {C1, W2}, NOISE);
    add(w + ".tfm.in_proj.bias", {W2}, 0.0f);
    add(w + ".tfm.out_proj.weight", {W2, C1}, NOISE);
    add(w + ".tfm.out_proj.bias", {C1}, 0.0f);
    add(w + ".tfm.output_norm.weight", {W2}, 1.0f);
    for (int il = 0; il < 8; ++il) {
        add_scaled_layer(add, w + ".tfm.blk." + std::to_string(il), W2, 16 * W_HEAD, W_FF);
    }
    for (int il = 0; il < 2; ++il) {
        add_convnext_block(add, w + ".up.blk." + std::to_string(il), C1, {2, C1, C1}, {7, 1, C1}, NOISE);
    }
    add_dac_decoder(add, w, C1, D0, {8, 5, 4, 3});
    if (speaker_encoder) {
        constexpr int MEL = 16, SC = 16, ATT = 8;
        f.flag("clip.has_audio_encoder", true);
        f.str("clip.audio.projector_type", "qwen3tts_spkenc");
        f.u32("clip.audio.projection_dim", EMBD);
        f.u32("clip.audio.num_mel_bins", MEL);
        f.u32("clip.audio.block_count", 3);
        f.u32("clip.audio.embedding_length", 3 * SC);
        f.u32("clip.audio.attention.head_count", 1);
        f.u32("clip.audio.feed_forward_length", 3 * SC);
        f.f32("clip.audio.attention.layer_norm_epsilon", NORM_EPS);
        add("a.conv1d.0.weight", {5, MEL, SC}, NOISE);
        add("a.conv1d.0.bias", {SC}, 0.0f);
        for (int b = 1; b <= 3; ++b) {
            const std::string q = "a.blk." + std::to_string(b);
            for (int x = 0; x < 7; ++x) {
                add(q + ".res2." + std::to_string(x) + ".weight", {3, SC / 8, SC / 8}, NOISE);
                add(q + ".res2." + std::to_string(x) + ".bias", {SC / 8}, 0.0f);
            }
            add(q + ".se_conv1.weight", {1, SC, SC / 2}, NOISE);
            add(q + ".se_conv1.bias", {SC / 2}, 0.0f);
            add(q + ".se_conv2.weight", {1, SC / 2, SC}, NOISE);
            add(q + ".se_conv2.bias", {SC}, 0.0f);
            add(q + ".conv_pw1.weight", {1, SC, SC}, NOISE);
            add(q + ".conv_pw1.bias", {SC}, 0.0f);
            add(q + ".conv_pw2.weight", {1, SC, SC}, NOISE);
            add(q + ".conv_pw2.bias", {SC}, 0.0f);
        }
        add("a.conv_out.weight", {1, 3 * SC, 3 * SC}, NOISE);
        add("a.conv_out.bias", {3 * SC}, 0.0f);
        add("a.asp_tdnn.weight", {1, 9 * SC, ATT}, NOISE);
        add("a.asp_tdnn.bias", {ATT}, 0.0f);
        add("a.asp_attn.weight", {1, ATT, 3 * SC}, NOISE);
        add("a.asp_attn.bias", {3 * SC}, 0.0f);
        add("mm.a.fc.weight", {1, 6 * SC, EMBD}, NOISE);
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
        add_attention(add, e + ".", RD, RD, RD, RD);
        add(e + ".ls1.weight", {RD}, LAYER_SCALE);
        add(e + ".ln2.weight", {RD}, 1.0f);
        add(e + ".ln2.bias", {RD}, 0.0f);
        add(e + ".ffn_up.weight", {RD, R_FF}, NOISE);
        add(e + ".ffn_down.weight", {R_FF, RD}, NOISE);
        add(e + ".ls2.weight", {RD}, LAYER_SCALE);
        add("a.downsample.conv.weight", {4, RD, RD}, -0.3f);
        // the RVQ: codes index the backbone's codec rows (codebook 0) and the code predictor's tables
        add("a.gen.enc.quant.first.in_proj.weight", {RD, RQ}, -0.3f);
        add("a.gen.enc.quant.first.codebook.weight", {RQ, K}, -1.0f);
        add("a.gen.enc.quant.rest.in_proj.weight", {RD, RQ}, -0.3f);
        add("a.gen.enc.quant.rest.codebook.weight", {RQ, K, N_AC}, -1.0f);
    }
    return f.write(prefix);
}

// The vocabulary of the LFM models: the GPT-2 bytes, then the first n_controls of LFM3's control tokens, from <|pad|>
// on (LFM2 has the first five).
inline tiny_vocabulary lfm_vocabulary(size_t n_controls) {
    tiny_vocabulary vocab = tiny_vocabulary::bytes();
    const char *controls[] = {"<|pad|>",      "<|startoftext|>", "<|endoftext|>",   "<|im_start|>", "<|im_end|>",
                              "<|text_end|>", "<|audio_start|>", "<|mixed_start|>", "<|mixed_end|>"};
    for (size_t i = 0; i < n_controls; ++i) {
        vocab.control(controls[i]);
    }
    return vocab;
}
// Writes an LFM vocabulary: LFM2's pre-tokenizer, <|pad|> the padding, <|startoftext|> the BOS and <|im_end|> the EOS
// token, neither added.
inline void write_lfm_vocabulary(gguf_file &f, const tiny_vocabulary &vocab) {
    const int first_control = vocab.id("<|pad|>");
    vocab.write_gpt2(f, "lfm2");
    f.u32("tokenizer.ggml.padding_token_id", static_cast<uint32_t>(first_control));
    f.bos_eos(static_cast<uint32_t>(first_control + 1), static_cast<uint32_t>(first_control + 4));
    f.flag("tokenizer.ggml.add_bos_token", false);
    f.flag("tokenizer.ggml.add_eos_token", false);
}
// A layer of the LFM models under the prefix p: the norms (LFM3's sandwich norms too, post_norms), the SwiGLU
// feed-forward, then the short convolution of l_cache (conv) or the attention with one key head and q/k norms (LFM3's
// with its per-head output gate, gate).
inline void lfm_layer(gguf_file &f, const std::string &p, int64_t embd, int64_t n_head, int64_t head, int64_t ff,
                      int64_t l_cache, bool conv, bool post_norms, bool gate) {
    f.ones(p + "attn_norm.weight", embd);
    f.ones(p + "ffn_norm.weight", embd);
    if (post_norms) {
        f.ones(p + "post_attention_norm.weight", embd);
        f.ones(p + "post_ffw_norm.weight", embd);
    }
    f.swiglu_ffn(p, embd, ff);
    if (conv) {
        f.random(p + "shortconv.conv.weight", {l_cache, embd});
        f.random(p + "shortconv.in_proj.weight", {embd, 3 * embd});
        f.random(p + "shortconv.out_proj.weight", {embd, embd});
    } else {
        f.attention(p, embd, n_head * head, head, embd);
        f.qk_norms(p, head);
        if (gate) {
            f.random(p + "attn_gate.weight", {embd, n_head});
        }
    }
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
    gguf_file f("lfm3", 59);
    f.decoder_dims(4096, EMBD, static_cast<uint32_t>(n_layer), FF, N_HEAD, -1, true);
    // 0: the short convolution
    const std::vector<int32_t> kv = d1_decision ? std::vector<int32_t>{1, 1} : std::vector<int32_t>{0, 1, 1};
    const std::vector<bool> swa = d1_decision ? std::vector<bool>{true, false} : std::vector<bool>{false, true, false};
    f.i32s(f.key("attention.head_count_kv"), kv);
    f.flags(f.key("attention.sliding_window_pattern"), swa);
    f.u32(f.key("attention.sliding_window"), 64);
    f.f32(f.key("rope.freq_base"), 1000000.0f);
    f.f32(f.key("rope.freq_base_swa"), 10000.0f);
    f.rms_norm_epsilon();
    f.head_length(HEAD);
    f.u32(f.key("rope.dimension_count"), HEAD);
    f.u32(f.key("shortconv.l_cache"), L_CACHE);

    tiny_vocabulary vocab = lfm_vocabulary(9);
    if (d1_decision) {
        // since b13376 (#33987) the decision context reads the labels of its yes/no questions at load and refuses a
        // model whose "yes" or "no" is no single token
        vocab.merge("y", "e");
        vocab.merge("ye", "s");
        vocab.merge("n", "o");
    }
    const int n_vocab = vocab.size();
    write_lfm_vocabulary(f, vocab);
    if (d1_decision) {
        f.flag(f.key("attention.causal"), false);
        f.str(f.key("decision.type"), "lfm3-d1");
        f.str("tokenizer.chat_template.systemone",
              "<|startoftext|><|im_start|>user\n"
              "{% if state is not none %}{{ state }}\nQUESTION:\n{% endif %}"
              "{{ instructions }}\n"
              "{% for o in options %}{{ o.label }}: {{ o.key }}\n{% endfor %}"
              // a newline as an expression: Jinja drops the one the template ends with, and the
              // decision context finds the assistant header with its newline at load (b13376)
              "<|im_end|>\n<|im_start|>assistant{{ '\\n' }}");
    }
    if (tts_template) {
        f.str("tokenizer.chat_template.tts",
              "{%- set names = {'en': 'English', 'de': 'German'} -%}"
              "{%- set code = (language | lower) if language else 'en' -%}"
              "{%- set lang = names[code] if code in names else language -%}"
              "{%- set v = (voice | lower) if voice and (voice | lower) in ['female', 'male'] else 'female' -%}"
              "{{- bos_token -}}"
              "{{- '<|im_start|>system\\nSpeak ' + lang + ' with a ' + v + ' voice.<|im_end|>\\n' -}}"
              "{{- '<|im_start|>user\\n' + messages[0]['content'] + '<|im_end|>\\n' -}}"
              "{{- '<|im_start|>assistant\\n<|audio_start|>' -}}");
        if (!chat_templates) {
            f.strs("tokenizer.chat_templates", {"tts"});
        }
    }
    if (chat_templates) {
        f.str("tokenizer.chat_template",
              "{#- an LFM3 template: <additional_tools> -#}{{- bos_token -}}"
              "{%- for m in messages -%}"
              "{{- '<|im_start|>' + m['role'] + '\\n' + m['content'] + '<|im_end|>\\n' -}}"
              "{%- endfor -%}"
              "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' -}}{%- endif -%}");
        f.str("tokenizer.chat_template.asr",
              "{{- bos_token -}}{{- '<|im_start|>system\\nPerform live ASR.<|im_end|>\\n' -}}"
              "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' -}}{%- endif -%}");
        if (tts_template) {
            f.strs("tokenizer.chat_templates", {"tts", "asr"});
        } else {
            f.strs("tokenizer.chat_templates", {"asr"});
        }
    }

    f.random("token_embd.weight", {EMBD, n_vocab});
    f.ones("output_norm.weight", EMBD);
    f.ones("rope_freqs.weight", HEAD / 2);
    for (int il = 0; il < n_layer; ++il) {
        lfm_layer(f, block(il), EMBD, N_HEAD, HEAD, FF, L_CACHE, kv[il] == 0, true, true);
    }
    return f.write(prefix);
}

// An LFM2 model (arch lfm2): the short convolution and grouped-query attention with q/k norms in turn -- a
// convolution, an attention and a convolution layer, the kinds the real models interleave --, each with a SwiGLU
// feed-forward, the output norm under its historical name token_embd_norm and an output head of its own. With
// dense_out, LFM2-ColBERT's dense module too (dense_2, weight and bias, to LFM2_EMBD_OUT values a row, declared by
// lfm2.embedding_length_out): an embedding model whose outputs in embeddings mode are the projected rows (b13193,
// #34407). The dense tensors come last in the file and draw from the generator after every other tensor, so the
// model with them and the one without share every other weight.
constexpr int LFM2_EMBD = 32, LFM2_HEAD = 16, LFM2_EMBD_OUT = 24;
inline std::string write_tiny_lfm2_gguf(const std::string &prefix = "jllama-lfm2", bool dense_out = false) {
    constexpr int N_HEAD = 2, FF = 64, L_CACHE = 3, N_LAYER = 3;
    gguf_file f("lfm2", 61);
    f.decoder_dims(4096, LFM2_EMBD, N_LAYER, FF, N_HEAD, -1, true);
    const std::vector<int32_t> kv = {0, 1, 0}; // 0: the short convolution
    f.i32s(f.key("attention.head_count_kv"), kv);
    f.f32(f.key("rope.freq_base"), 1000000.0f);
    f.rms_norm_epsilon();
    f.u32(f.key("shortconv.l_cache"), L_CACHE);
    if (dense_out) {
        f.u32(f.key("embedding_length_out"), LFM2_EMBD_OUT);
    }

    const tiny_vocabulary vocab = lfm_vocabulary(5);
    const int n_vocab = vocab.size();
    write_lfm_vocabulary(f, vocab);

    f.random("token_embd.weight", {LFM2_EMBD, n_vocab});
    f.ones("token_embd_norm.weight", LFM2_EMBD);
    confine_output_to_ascii(f.random("output.weight", {LFM2_EMBD, n_vocab}));
    for (int il = 0; il < N_LAYER; ++il) {
        lfm_layer(f, block(il), LFM2_EMBD, N_HEAD, LFM2_HEAD, FF, L_CACHE, kv[il] == 0, false, false);
    }
    if (dense_out) {
        f.random("dense_2.weight", {LFM2_EMBD, LFM2_EMBD_OUT}, 0.2f);
        // a bias that is no constant: add_random_tensor writes ones into every 1-D tensor
        ggml_tensor *bias = f.ones("dense_2.bias", LFM2_EMBD_OUT);
        for (int i = 0; i < LFM2_EMBD_OUT; ++i) {
            f32_data(bias)[i] = 0.05f * static_cast<float>(i - LFM2_EMBD_OUT / 2);
        }
    }
    return f.write(prefix);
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
    gguf_file f("clip", 61, 64 * MIB);
    if (speech_generator) {
        clip_generator_keys(f, "clip.gen.audio", "lfm3a_gen", EMBD, CP, 32, 1, 2, NORM_EPS, 1);
        f.f32("clip.gen.audio.sampling.temp", audio_temp);
        f.i32("clip.gen.audio.sampling.top_k", 128);
        f.f32("clip.gen.audio.sampling.penalty_repeat", 1.1f);
        f.i32("clip.gen.audio.sampling.penalty_last_n", 4096);
    }
    if (audio_encoder) {
        clip_generator_keys(f, "clip.audio", "lfm3a", EMBD, LFM3A_EMBD, 32, 2, 2, NORM_EPS, 1);
        f.u32("clip.audio.num_mel_bins", LFM3A_MEL);
        f.u32("clip.audio.window_size", LFM3A_WINDOW);
    }

    // value < 0: noise of that magnitude (weights); otherwise every element is value (norms, biases)
    const auto add = f.noise_or_adder();
    if (speech_generator) {
        // the depthformer; its head is tied to the code embedding
        ggml_tensor *embd = add("a.gen.code.embd.weight", {CP, V, N_CB}, NOISE);
        // the end-of-audio row of every codebook is eos_scale in every element: 0 gives it the logit 0,
        // which greedy decoding never picks over 16 random codes; a large value wins in every codebook
        // whose normed hidden state sums positive, which with 12 codebooks is all but certain
        for (int cb = 0; cb < N_CB; ++cb) {
            for (int i = 0; i < CP; ++i) {
                // eos_scale < 0: the row is eos_scale in the first element only, which the input bias below
                // keeps positive after every norm, so the end of audio never wins (a sign the random weights
                // cannot flip, unlike a row of one value over a normed random vector)
                f32_data(embd)[(static_cast<int64_t>(cb) * V + (V - 1)) * CP + i] =
                    eos_scale < 0 && i > 0 ? 0.0f : eos_scale;
            }
        }
        add("a.gen.code.head_norm.weight", {CP, N_CB}, 1.0f);
        add("a.gen.code.mask_embd", {CP}, 0.0f);
        add("a.gen.code.out_embd.weight", {EMBD, N_CB * V}, NOISE);
        add("a.gen.code.output_norm.weight", {CP}, 1.0f);
        add("a.gen.code.proj_in.weight", {EMBD, N_CB * CP}, NOISE);
        ggml_tensor *proj_in_bias = add("a.gen.code.proj_in.bias", {N_CB * CP}, 0.0f);
        if (eos_scale < 0) {
            for (int cb = 0; cb < N_CB; ++cb) {
                f32_data(proj_in_bias)[cb * CP] = 50.0f; // dominates the first element of every codebook input
            }
        }
        const std::string c = "a.gen.code.blk.0";
        add(c + ".ln1.weight", {CP}, 1.0f);
        add(c + ".ln2.weight", {CP}, 1.0f);
        add_attention(add, c + ".", CP, 2 * CP_HEAD, CP_HEAD, CP);
        add(c + ".attn_q_norm.weight", {CP_HEAD}, 1.0f);
        add(c + ".attn_k_norm.weight", {CP_HEAD}, 1.0f);
        add(c + ".attn_gate.weight", {CP, 2}, NOISE);
        f.swiglu_ffn(c + ".", CP, 32);

        // the codec decoder: FSQ levels (4 per code), one projection over all codebooks, the LFM layers
        const std::string w = "a.gen.wav";
        add(w + ".quant.first.codebook.weight", {4, V - 1}, -0.5f);
        add(w + ".quant.first.out_proj.weight", {4 * N_CB, QO}, NOISE);
        add(w + ".quant.first.out_proj.bias", {QO}, 0.0f);
        add(w + ".tfm.in_proj.weight", {QO, DEC}, NOISE);
        add(w + ".tfm.in_proj.bias", {DEC}, 0.0f);
        add(w + ".tfm.out_proj.weight", {DEC, 1282}, -0.01f);
        add(w + ".tfm.out_proj.bias", {1282}, 0.0f);
        add(w + ".tfm.output_norm.weight", {DEC}, 1.0f);
        for (int il = 0; il < 8; ++il) {
            const std::string t = w + ".tfm.blk." + std::to_string(il);
            for (const char *n : {"ln1", "attn_post_norm", "ln2", "ffn_post_norm"}) {
                add(t + "." + n + ".weight", {DEC}, 1.0f);
            }
            f.swiglu_ffn(t + ".", DEC, DEC_FF, 0.05f);
            if (il % 2 == 0) {
                add(t + ".conv_pw1.weight", {DEC, 3 * DEC}, -0.05f);
                add(t + ".conv_dw.weight", {7, DEC}, NOISE);
                add(t + ".conv_pw2.weight", {DEC, DEC}, -0.05f);
            } else {
                add_attention(add, t + ".", DEC, 2 * D_HEAD, D_HEAD, DEC, -0.05f);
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
            f.swiglu_ffn(b + ".", E, FF_A, 0.2f);
            if (il == 0) {
                add(b + ".conv_pw1.weight", {E, 3 * E}, -0.2f);
                add(b + ".conv_dw.weight", {3, E}, -0.3f);
                add(b + ".conv_pw2.weight", {E, E}, -0.2f);
            } else {
                add_attention(add, b + ".", E, E, D_A, E, -0.2f);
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
        f.flag("clip.has_vision_encoder", true);
        f.str("clip.vision.projector_type", "lfm3vl");
        f.flag("clip.use_silu", true);
        f.u32("clip.vision.image_size", 32);
        f.u32("clip.vision.patch_size", LFM3VL_PATCH);
        clip_encoder_dims(f, "clip.vision", V_EMBD, V_FF, 2, EMBD, V_HEAD, 1e-6f, V_HEAD_KV);
        f.str("clip.vision.image_resize_algo", "bilinear");
        f.u32("clip.vision.spatial_merge_size", 2);
        f.u32("clip.vision.image_min_pixels", LFM3VL_MIN_PIXELS);
        f.u32("clip.vision.image_max_pixels", LFM3VL_MAX_PIXELS);
        clip_image_mean_std(f);
        add("v.patch_embd.weight", {LFM3VL_PATCH, LFM3VL_PATCH, 3, V_EMBD}, NOISE);
        add("v.patch_embd.weight.1", {LFM3VL_PATCH, LFM3VL_PATCH, 3, V_EMBD}, NOISE);
        add("v.embedding_norm.weight", {V_EMBD}, 1.0f);
        for (int il = 0; il < 2; ++il) {
            const std::string b = "v.blk." + std::to_string(il) + ".";
            add(b + "ln1.weight", {V_EMBD}, 1.0f);
            add(b + "ln2.weight", {V_EMBD}, 1.0f);
            f.swiglu_ffn(b, V_EMBD, V_FF, 0.2f);
            if (il == 0) {
                add(b + "conv2d_in_proj.weight", {V_EMBD, 3 * V_EMBD}, -0.2f);
                add(b + "conv2d_spatial.weight", {3, 3, 1, V_EMBD}, -0.3f);
                add(b + "conv2d_out_proj.weight", {V_EMBD, V_EMBD}, -0.2f);
            } else {
                add_attention(add, b, V_EMBD, V_HEAD * V_D_HEAD, V_HEAD_KV * V_D_HEAD, V_EMBD, -0.2f);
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
    return f.write(prefix);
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
inline void tiny_voca_stack(gguf_file &f, const std::string &prefix, int n_layer, int64_t embd, int64_t ff) {
    auto norm = [&](const std::string &name) {
        f.ones(name + ".weight", embd);
        f.noise_or(name + ".bias", {embd}, 0.0f);
    };
    auto bias = [&](const std::string &name, int64_t n) { f.noise_or(name, {n}, 0.0f); };
    for (int il = 0; il < n_layer; ++il) {
        const std::string p = prefix + block(il);
        norm(p + "attn_norm");
        for (const char *n : {"attn_q", "attn_k", "attn_v", "attn_output"}) {
            f.random(p + n + ".weight", {embd, embd}, 0.2f);
            bias(p + n + ".bias", embd);
        }
        norm(p + "ffn_norm");
        f.random(p + "ssm_conv1d.weight", {7, embd}, 0.2f);
        bias(p + "ssm_conv1d.bias", embd);
        f.random(p + "ffn_up.weight", {embd, ff}, 0.2f);
        bias(p + "ffn_up.bias", ff);
        f.random(p + "ffn_down.weight", {ff, embd}, 0.2f);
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
    gguf_file f("tiny-voca", 71);
    f.decoder_dims(512, EMBD, N_LAYER, FF, N_HEAD, N_HEAD, true);
    f.f32(f.key("rope.freq_base"), 10000.0f);
    f.layer_norm_epsilon();
    f.flag(f.key("attention.causal"), false);
    f.u32(f.key("pooling_type"), 0);

    const std::vector<std::string> tokens = tiny_voca_tokens();
    tiny_vocabulary vocab;
    for (size_t i = 0; i < tokens.size(); ++i) {
        vocab.add(tokens[i],
                  i < 4 ? 3 : 1); // the four specials are control tokens, <unk> a normal one, as in the real file
    }
    vocab.write_scored(f, "llama", "default");
    f.bos_eos(1, 2);
    f.u32("tokenizer.ggml.padding_token_id", 0);
    f.u32("tokenizer.ggml.unknown_token_id", 4);
    f.flag("tokenizer.ggml.add_bos_token", false);
    f.flag("tokenizer.ggml.add_eos_token", false);
    if (!tts_template.empty()) {
        f.str("tokenizer.chat_template.tts", tts_template);
        f.strs("tokenizer.chat_templates", {"tts"});
    }

    f.random("token_embd.weight", {EMBD, static_cast<int64_t>(tokens.size())});
    tiny_voca_stack(f, "", N_LAYER, EMBD, FF);
    return f.write(prefix);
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
    gguf_file f("clip", 73);
    clip_generator_keys(f, "clip.gen.audio", "tiny_voca", EMBD, EMBD, FF, 5, N_HEAD, NORM_EPS);
    f.str("clip.gen.audio.default_voice", "M2");

    // value < 0: noise of that magnitude; otherwise every element is value
    const auto add = f.noise_or_adder();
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
        f32_data(bias)[g2p_symbol] = 10.0f; // the blank (0) and every other symbol stay at 0
    }
    add("voice.F2", {2 * EMBD}, -0.5f);
    add("voice.M2", {2 * EMBD}, -0.5f);
    ggml_tensor *token_class = add("a.gen.token_class", {n_vocab}, 0.0f);
    for (int64_t i = 0; i < n_vocab; ++i) {
        f32_data(token_class)[i] = tiny_voca_token_class(static_cast<int>(i));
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
    f32_data(dur_bias)[0] = std::log1p(static_cast<float>(frames));
    f32_data(dur_bias)[1] = presence;
    add("a.gen.frame_pos.weight", {3, EMBD}, -0.3f);
    add("a.gen.frame_pos.bias", {EMBD}, 0.0f);
    tiny_voca_stack(f, "a.gen.prosody.", 2, EMBD, FF);
    add("a.gen.prosody_head.weight", {EMBD, 3}, -0.3f);
    add("a.gen.prosody_head.bias", {3}, 0.0f);
    add("a.gen.prosody_proj.weight", {3, EMBD}, -0.3f);
    add("a.gen.prosody_proj.bias", {EMBD}, 0.0f);
    tiny_voca_stack(f, "a.gen.acoustic.", 5, EMBD, FF);
    add("a.gen.voc.harmonic.weight", {EMBD, 98}, NOISE);
    add("a.gen.voc.harmonic.bias", {98}, 0.0f);
    add("a.gen.voc.noise.weight", {EMBD, 36}, NOISE);
    add("a.gen.voc.noise.bias", {36}, 0.0f);
    return f.write(prefix);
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
    gguf_file f("minicpm", 79);
    f.decoder_dims(8192, EMBD, N_LAYER, FF, N_HEAD, N_HEAD, true);
    f.f32(f.key("rope.freq_base"), 10000.0f);
    f.rms_norm_epsilon();
    f.f32(f.key("embedding_scale"), 1.0f);
    f.f32(f.key("residual_scale"), 1.0f);
    f.f32(f.key("logit_scale"), 1.0f);

    tiny_vocabulary vocab;
    vocab.piece("<unk>", 0.0f, PIECE_UNKNOWN);
    vocab.piece("<s>", 0.0f, PIECE_CONTROL);
    vocab.piece("</s>", 0.0f, PIECE_CONTROL);
    vocab.byte_pieces();
    vocab.piece(SPACE_PIECE, -2.0f); // U+2581, the space
    vocab.printable_ascii(-10.0f);
    vocab.piece("\xE4\xBD\xA0", -10.0f, 1);            // 你
    vocab.piece("\xE5\xA5\xBD", -10.0f, 1);            // 好
    vocab.piece("\xE4\xBD\xA0\xE5\xA5\xBD", -1.0f, 1); // 你好, one piece of the vocabulary
    vocab.piece("<|audio_start|>", 0.0f, PIECE_CONTROL);
    vocab.piece("<|audio_prompt_start|>", 0.0f, PIECE_CONTROL);
    vocab.piece("<|audio_prompt_end|>", 0.0f, PIECE_CONTROL);
    const int n_vocab = vocab.size();
    vocab.write_scored(f, "llama", "default");
    f.u32("tokenizer.ggml.unknown_token_id", 0);
    f.bos_eos(1, 2);

    f.random("token_embd.weight", {EMBD, n_vocab});
    f.ones("output_norm.weight", EMBD);
    for (int il = 0; il < N_LAYER; ++il) {
        const std::string p = block(il);
        f.ones(p + "attn_norm.weight", EMBD);
        for (const char *m : {"attn_q", "attn_k", "attn_v", "attn_output"}) {
            f.random(p + m + ".weight", {EMBD, EMBD});
        }
        f.ones(p + "ffn_norm.weight", EMBD);
        f.swiglu_ffn(p, EMBD, FF);
    }
    return f.write(prefix);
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
    gguf_file f("clip", 83);
    clip_generator_keys(f, "clip.gen.audio", "voxcpm2_gen", TEXT, E, FF, 1, 1, NORM_EPS, 1);

    // value < 0: noise of that magnitude (weights); otherwise every element is value (norms, biases)
    const auto add = f.noise_or_adder();
    // LocDiT (the generic a.gen.code.* layers) and LocEnc: bidirectional MiniCPM layers, RMS norms
    const auto layer = [&](const std::string &q) {
        add(q + ".ln1.weight", {E}, 1.0f);
        add_attention(add, q + ".", E, HEAD, HEAD, E);
        add(q + ".ln2.weight", {E}, 1.0f);
        f.swiglu_ffn(q + ".", E, FF);
    };
    add("a.gen.rope_factors", {HEAD / 2}, 1.0f);
    layer("a.gen.code.blk.0");
    add("a.gen.code.post_ln.weight", {E}, 1.0f);
    layer("a.gen.enc.blk.0");
    add("a.gen.enc.special_token", {E}, -0.5f);
    add("a.gen.enc.in_proj.weight", {LATENT, E}, NOISE);
    add("a.gen.enc.in_proj.bias", {E}, 0.0f);
    add("a.gen.enc.post_ln.weight", {E}, 1.0f);
    add("a.gen.enc_to_lm.weight", {E, TEXT}, -0.2f);
    add("a.gen.enc_to_lm.bias", {TEXT}, 0.0f);
    add("a.gen.dit.in_proj.weight", {LATENT, E}, NOISE);
    add("a.gen.dit.in_proj.bias", {E}, 0.0f);
    add("a.gen.dit.cond_proj.weight", {LATENT, E}, NOISE);
    add("a.gen.dit.cond_proj.bias", {E}, 0.0f);
    add("a.gen.dit.out_proj.weight", {E, LATENT}, -0.2f);
    add("a.gen.dit.out_proj.bias", {LATENT}, 0.0f);
    add("a.gen.dit.time_mlp.0.weight", {E, E}, NOISE);
    add("a.gen.dit.time_mlp.0.bias", {E}, 0.0f);
    add("a.gen.dit.time_mlp.1.weight", {E, E}, NOISE);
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
    ggml_tensor *stop_proj = add("a.gen.stop_proj.weight", {TEXT, STOP}, NOISE);
    ggml_tensor *stop_proj_b = add("a.gen.stop_proj.bias", {STOP}, 0.0f);
    ggml_tensor *stop_head = add("a.gen.stop_head.weight", {STOP, 2}, 0.0f);
    for (int i = 0; i < TEXT; ++i) {
        f32_data(stop_proj)[i] = 0.0f; // output channel 0 ignores the hidden state ...
    }
    f32_data(stop_proj_b)[0] = 10.0f; // ... and sits at silu(10)
    const float silu10 = 10.0f / (1.0f + std::exp(-10.0f));
    f32_data(stop_head)[STOP] = eos_bias / silu10; // logit(stop) from channel 0, logit(continue) 0

    // the residual LM, under libllama's names
    const std::string r = "a.gen.res.blk.0";
    add(r + ".attn_norm.weight", {TEXT}, 1.0f);
    add(r + ".attn_q.weight", {TEXT, HEAD}, NOISE);
    add(r + ".attn_k.weight", {TEXT, HEAD}, NOISE);
    add(r + ".attn_v.weight", {TEXT, HEAD}, NOISE);
    add(r + ".attn_output.weight", {HEAD, TEXT}, NOISE);
    add(r + ".ffn_norm.weight", {TEXT}, 1.0f);
    f.swiglu_ffn(r + ".", TEXT, RES_FF);
    add("a.gen.res.output_norm.weight", {TEXT}, 1.0f);

    const auto snake = [&](const std::string &q, int c) {
        add(q + ".alpha", {c}, 1.0f);
        add(q + ".beta", {c}, 0.5f);
    };
    const auto res_units = [&](const std::string &q, int c) {
        for (int u = 0; u < 3; ++u) { // dilation 1, 3, 9: Snake, depthwise conv k = 7, Snake, conv k = 1
            const std::string ru = q + ".res." + std::to_string(u);
            snake(ru + ".snake1", c);
            add(ru + ".conv1.weight", {7, 1, c}, NOISE);
            add(ru + ".conv1.bias", {c}, 0.0f);
            snake(ru + ".snake2", c);
            add(ru + ".conv2.weight", {1, c, c}, NOISE);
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
        clip_speaker_encoder_keys(f, "voxcpm2_spkenc", TEXT, 0, 16 * C0, 16 * C0, 1);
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
    return f.write(prefix);
}

// A 2x2 red PNG, base64: an image stb_image decodes, small enough to inline, for the projector above.
constexpr const char *TINY_PNG_BASE64 =
    "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAEElEQVR4nGP4z8AARAwQCgAf7gP9i18U1AAAAABJRU5ErkJggg==";

// whether a tensor's name ends with suffix
inline bool name_ends_with(const std::string &name, const std::string &suffix) {
    return name.size() >= suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// A GGUF read: its key-value store and its tensors, with their data (with_data) or their metadata alone.
class gguf_reader {
  public:
    explicit gguf_reader(const std::string &path, bool with_data = true) {
        gguf_init_params params = {!with_data, &data};
        in = gguf_init_from_file(path.c_str(), params);
    }
    ~gguf_reader() {
        if (in != nullptr) {
            gguf_free(in);
        }
        if (data != nullptr) {
            ggml_free(data);
        }
    }
    gguf_reader(const gguf_reader &) = delete;
    gguf_reader &operator=(const gguf_reader &) = delete;

    // false when the file could not be read
    bool ok() const { return in != nullptr; }
    // the id of a key, or -1
    int64_t key_id(const std::string &key) const { return ok() ? gguf_find_key(in, key.c_str()) : -1; }
    // the value of a key the file must have (gguf asserts on a missing key, or one of another type)
    uint32_t u32(const std::string &key) const { return gguf_get_val_u32(in, key_id(key)); }
    std::string str(const std::string &key) const { return gguf_get_val_str(in, key_id(key)); }
    size_t arr_n(const std::string &key) const { return gguf_get_arr_n(in, key_id(key)); }
    size_t alignment() const { return gguf_get_alignment(in); }
    // the strings of an array key, nothing when the file has no such key
    std::vector<std::string> strings(const std::string &key) const {
        std::vector<std::string> values;
        const int64_t id = key_id(key);
        for (size_t i = 0; id >= 0 && i < gguf_get_arr_n(in, id); ++i) {
            values.emplace_back(gguf_get_arr_str(in, id, i));
        }
        return values;
    }
    // the tensors in file order: their number, and the name, type and size in bytes of each
    int64_t n_tensors() const { return gguf_get_n_tensors(in); }
    std::string tensor_name(int64_t i) const { return gguf_get_tensor_name(in, i); }
    ggml_type tensor_type(int64_t i) const { return gguf_get_tensor_type(in, i); }
    size_t tensor_size(int64_t i) const { return gguf_get_tensor_size(in, i); }
    // the index of a tensor in the file, or -1
    int64_t tensor_id(const std::string &name) const { return gguf_find_tensor(in, name.c_str()); }
    // a tensor by its name, or nullptr
    ggml_tensor *tensor(const std::string &name) const {
        return data == nullptr ? nullptr : ggml_get_tensor(data, name.c_str());
    }
    // the values of an F32 tensor, or nothing when there is no such tensor or it is of another type
    std::vector<float> f32(const std::string &name) const {
        const ggml_tensor *t = tensor(name);
        if (t == nullptr || t->type != GGML_TYPE_F32) {
            return std::vector<float>();
        }
        const float *v = static_cast<const float *>(t->data);
        return std::vector<float>(v, v + ggml_nelements(t));
    }

    gguf_context *in = nullptr;
    ggml_context *data = nullptr; // the tensors (without their data for a reader without it)
};

// A GGUF read whole, to be written again under a new name with its keys or tensors changed. Its keys are copied onto
// `out`, where a rewriter may change them; its tensors come in file order (tensors()), and the rewriter adds each to
// the copy as it is or changed in place, a tensor of its own in its place (new_tensor), or more tensors after it.
// The copy holds what was added, in the order it was added.
class gguf_copy : public gguf_reader {
  public:
    explicit gguf_copy(const std::string &src, size_t extra_bytes = 64 * MIB)
        : gguf_reader(src), extra_bytes_(extra_bytes) {
        if (in != nullptr) {
            out = gguf_init_empty();
            gguf_set_kv(out, in);
        }
    }
    ~gguf_copy() {
        if (out != nullptr) {
            gguf_free(out);
        }
        if (extra_ != nullptr) {
            ggml_free(extra_);
        }
    }
    gguf_copy(const gguf_copy &) = delete;
    gguf_copy &operator=(const gguf_copy &) = delete;

    // the source's tensors in file order
    std::vector<ggml_tensor *> tensors() const {
        std::vector<ggml_tensor *> all;
        for (int64_t i = 0; ok() && i < gguf_get_n_tensors(in); ++i) {
            all.push_back(tensor(gguf_get_tensor_name(in, i)));
        }
        return all;
    }
    // a tensor of the copy's own, named and not yet added
    ggml_tensor *new_tensor(ggml_type type, const std::string &name, std::initializer_list<int64_t> ne) {
        if (extra_ == nullptr) {
            ggml_init_params ip = {extra_bytes_, nullptr, false};
            extra_ = ggml_init(ip);
        }
        const std::vector<int64_t> d(ne);
        ggml_tensor *t = ggml_new_tensor(extra_, type, static_cast<int>(d.size()), d.data());
        ggml_set_name(t, name.c_str());
        return t;
    }
    // an F32 tensor under its name in another type
    ggml_tensor *converted(const ggml_tensor *t, ggml_type type) {
        ggml_tensor *q = new_tensor(type, ggml_get_name(t), {t->ne[0], t->ne[1], t->ne[2]});
        ggml_quantize_chunk(type, static_cast<const float *>(t->data), q->data, 0, ggml_nrows(t), t->ne[0], nullptr);
        return q;
    }
    void add(ggml_tensor *t) { gguf_add_tensor(out, t); }
    // writes the copy under unique_gguf_path(prefix), or to path: its path, or "" when it could not be written
    std::string write(const std::string &prefix) { return write_to(unique_gguf_path(prefix)); }
    std::string write_to(const std::string &path) { return ok() && write_gguf_whole(out, path) ? path : std::string(); }

    gguf_context *out = nullptr;

  private:
    size_t extra_bytes_;
    ggml_context *extra_ = nullptr;
};

// A copy of the GGUF at src with every tensor handed to rewrite first (its name and its data, which may be
// changed in place), written under a new name of prefix; empty when src cannot be read or the copy written.
inline std::string with_tensors_rewritten(const std::string &src, const std::string &prefix,
                                          const std::function<void(const std::string &, ggml_tensor *)> &rewrite) {
    gguf_copy copy(src);
    if (!copy.ok()) {
        return std::string();
    }
    for (ggml_tensor *t : copy.tensors()) {
        rewrite(ggml_get_name(t), t);
        copy.add(t);
    }
    return copy.write(prefix);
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
// The writer of the decoder (Decoder), with the token embedding and the output rows rewritten after the last layer,
// from a random stream of their own.
template <class Decoder> class fish_backbone_writer : public Decoder {
  public:
    fish_backbone_writer(const tiny_model_spec &model, float eos_scale) : Decoder(model), eos_scale_(eos_scale) {}

  protected:
    void before_write() override {
        // the special tokens follow the 256 byte tokens in the order of tiny_fish_special_tokens()
        const int64_t im_end = 256 + 1;
        const int64_t sem_begin = 256 + 5;
        std::mt19937 rng(71);
        // the other elements ten times the generator's noise, so that the text weighs against the constant
        ggml_tensor *embd = this->tensor("token_embd.weight");
        float *data = f32_data(embd);
        int64_t n = embd->ne[0];
        for (int64_t row = 0; row < embd->ne[1]; ++row) {
            data[row * n] = TINY_FISH_LEAD;
            for (int64_t i = 1; i < n; ++i) {
                data[row * n + i] *= 10.0f;
            }
        }
        ggml_tensor *output = this->tensor("output.weight");
        data = f32_data(output);
        n = output->ne[0];
        portable_normal noise(0.0f, 1.0f);
        for (int64_t row = sem_begin; row < sem_begin + TINY_FISH_SEMANTIC; ++row) {
            data[row * n] = 0.0f;
            for (int64_t i = 1; i < n; ++i) {
                data[row * n + i] = noise(rng);
            }
        }
        for (int64_t i = 0; i < n; ++i) {
            data[im_end * n + i] = i == 0 ? eos_scale_ : 0.0f;
        }
    }

  private:
    float eos_scale_;
};
inline std::string write_tiny_fish_backbone_gguf(const std::string &prefix, bool drama3, float eos_scale = -10.0f) {
    tiny_model_spec spec = drama3 ? tiny_model_spec::qwen35(prefix) : tiny_model_spec();
    spec.prefix = prefix;
    spec.special = tiny_fish_special_tokens();
    spec.n_ctx_train = 4096;
    if (drama3) {
        return fish_backbone_writer<qwen35_writer>(spec, eos_scale).write(nullptr);
    }
    return fish_backbone_writer<decoder_writer>(spec, eos_scale).write(nullptr);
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
        add_scaled_layer(add, w + ".tfm.blk." + std::to_string(il), D, 16 * W_HEAD, W_FF);
    }
    for (int il = 0; il < 2; ++il) {
        add_convnext_block(add, w + ".up.blk." + std::to_string(il), D, {2, D, D}, {7, 1, D}, NOISE);
    }
    add_dac_decoder(add, w, D, D0, {8, 8, 4, 2});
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
    const int n_shared = 1;
    const int n_layer = drama3 ? n_shared + TINY_FISH_CODEBOOKS - 1 : 2;
    const int n_head = drama3 ? 1 : 2;
    const int head = drama3 ? 64 : 8;
    gguf_file f("clip", drama3 ? 73 : 79, 64 * MIB);
    clip_generator_keys(f, "clip.gen.audio", drama3 ? "drama3_gen" : "fish_s2_gen", B, B, FF, n_layer, n_head, 1e-6f,
                        1);

    // value < 0: noise of that magnitude (weights); otherwise every element is value (norms, biases)
    const auto add = f.noise_or_adder();
    // The backbone row of a step is a mean over these tables (Drama-3: the semantic band and the table of the
    // first residual code, over sqrt 2; Fish S2: the band and all ten tables, over sqrt 11): their first
    // elements share TINY_FISH_LEAD out, so that the row starts with it as a token embedding does.
    const float lead = drama3 ? TINY_FISH_LEAD / std::sqrt(2.0f) : TINY_FISH_LEAD / std::sqrt(11.0f);
    ggml_tensor *out_embd = add("a.gen.code.out_embd.weight", {B, TINY_FISH_SEMANTIC}, -0.5f);
    ggml_tensor *tables = add("a.gen.code.embd.weight", {B, TINY_FISH_SEMANTIC, TINY_FISH_CODEBOOKS}, -0.5f);
    for (int64_t row = 0; row < TINY_FISH_SEMANTIC; ++row) {
        f32_data(out_embd)[row * B] = lead;
        for (int64_t g_ = 0; g_ < TINY_FISH_CODEBOOKS; ++g_) {
            if (!drama3 || g_ == 1) {
                f32_data(tables)[(g_ * TINY_FISH_SEMANTIC + row) * B] = lead;
            }
        }
    }
    for (int il = 0; il < n_layer; ++il) {
        const std::string c = "a.gen.code.blk." + std::to_string(il);
        add(c + ".ln1.weight", {B}, 1.0f);
        add(c + ".ln2.weight", {B}, 1.0f);
        add_attention(add, c + ".", B, n_head * head, head, B);
        if (drama3) { // Fish's fast AR has no norms on its queries and keys
            add(c + ".attn_q_norm.weight", {head}, 1.0f);
            add(c + ".attn_k_norm.weight", {head}, 1.0f);
        }
        f.swiglu_ffn(c + ".", B, FF);
        if (drama3) {
            add(c + ".attn_gate.weight", {B, n_head * head}, NOISE);
            add(c + ".enorm.weight", {B}, 1.0f);
            add(c + ".hnorm.weight", {B}, 1.0f);
            add(c + ".eh_proj.weight", {2 * B, B}, NOISE);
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
        clip_speaker_encoder_keys(f, "fish_s2_spkenc", B, 12, 16 * C0, E_FF, 16);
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
            add_scaled_layer(add, "a.blk." + std::to_string(il), il < 4 ? c : DL, 64, E_FF);
        }
        add("a.post_ln.weight", {c}, 1.0f);
        add("a.codec.enc.post_snake.alpha", {c}, 1.0f);
        add("a.codec.enc.post_snake.beta", {c}, 1.0f);
        add("a.codec.enc.post_conv.weight", {c, DL, 3}, -0.3f);
        add("a.codec.enc.post_conv.bias", {DL}, 0.0f);
        for (int b = 0; b < 2; ++b) {
            add_convnext_block(add, "a.codec.down.blk." + std::to_string(b), DL, {2 * DL, DL, 1}, {DL, 7}, -0.3f);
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
    return f.write(prefix);
}

} // namespace jllama_test
