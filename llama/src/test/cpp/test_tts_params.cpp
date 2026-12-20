// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
//
// Guards the TTS common_params builder. Model-free, JVM-free, runs in the ordinary C++ suite on
// every platform.
//
// Why this exists even though TtsIntegrationTest already covers it: that test does cover it, but
// only by loading a 1.7B GGUF plus an mmproj, and it reports the defect as a native SIGSEGV that
// kills the whole surefire fork and takes ~1300 unrelated tests down with it. Turning that into a
// one-line assertion is the entire point -- the failure it pins cost a full debugging cycle
// (hs_err retrieval, cross-platform frame comparison, disassembly) to identify.

#include "cpu_params.hpp"
#include "imatrix_engine.h"
#include "train_params.hpp"
#include "tts_params.hpp"

#include <gtest/gtest.h>

#include <limits>

#include <functional>

namespace {

// ---------------------------------------------------------------------------
// The regression guard. It fails if anyone drops the postprocess_cpu_params calls from
// build_tts_params, because the builder -- not a copy of it -- is what is exercised here.
// ---------------------------------------------------------------------------
TEST(TtsParams, ResolvesBothCpuThreadCounts) {
    const common_params params = jllama_tts::build_tts_params("model.gguf", 0, 4, 2048);

    EXPECT_EQ(params.cpuparams.n_threads, 4);
    // The one that actually crashed: left at -1, common_threadpools::init creates a second,
    // broken threadpool because tpp and tpp_batch no longer match.
    EXPECT_GT(params.cpuparams_batch.n_threads, 0);
    EXPECT_EQ(params.cpuparams_batch.n_threads, params.cpuparams.n_threads);
}

// A non-positive thread count must fall back, and the batch pool must still inherit it.
TEST(TtsParams, NonPositiveThreadCountFallsBackAndStillInherits) {
    for (const int requested : {0, -1, -8}) {
        const common_params params = jllama_tts::build_tts_params("model.gguf", 0, requested, 2048);

        EXPECT_EQ(params.cpuparams.n_threads, jllama_tts::TTS_DEFAULT_THREADS) << "requested=" << requested;
        EXPECT_EQ(params.cpuparams_batch.n_threads, params.cpuparams.n_threads) << "requested=" << requested;
    }
}

// The remaining fields the engine depends on, so a future edit to the builder cannot silently
// drop one of them.
TEST(TtsParams, CarriesTheEngineSettings) {
    const common_params params = jllama_tts::build_tts_params("some/model.gguf", 33, 6, 1024);

    EXPECT_EQ(params.model.path, "some/model.gguf");
    EXPECT_EQ(params.n_gpu_layers, 33);
    EXPECT_EQ(params.n_batch, 1024u);
    EXPECT_EQ(params.n_ctx, jllama_tts::TTS_N_CTX);
    // gen_audio hands the backbone's hidden state back between frames; without embd it is absent.
    EXPECT_TRUE(params.embedding);
}

// A backbone with classifier-free guidance (YuE2, MiniMax Music 3) gets the context it was trained with:
// YuE2's driver refuses a shorter sequence, Music 3 sings until the context is full.
TEST(TtsParams, ABackboneThatAsksForItsTrainingContextGetsIt) {
    EXPECT_EQ(jllama_tts::build_tts_params("some/model.gguf", 0, 2, 512, true).n_ctx, 0);
    EXPECT_EQ(jllama_tts::build_tts_params("some/model.gguf", 0, 2, 512, false).n_ctx, jllama_tts::TTS_N_CTX);
}

// Only the music pipelines take the training context: YuE2 refuses less, MiniMax Music 3 sings until it is
// full. Chatterbox's backbone declares classifier-free guidance too, with 131072 positions, and the engine
// gave it all of them for a few hours (from c47f1141): out of memory on a 16 GB machine, silence on the
// Windows CI runner. The decision is the projector's, not the backbone's flag.
TEST(TtsParams, OnlyTheMusicPipelinesTakeTheirTrainingContext) {
    EXPECT_TRUE(jllama_tts::projector_needs_training_context("yue2_gen"));
    EXPECT_TRUE(jllama_tts::projector_needs_training_context("minimax_music3_gen"));
    for (const char *other :
         {"chatterbox", "qwen3tts_gen", "pockettts_gen", "zonos3_gen", "voxcpm2_gen", "lfm3a_gen", "tiny_voca", ""}) {
        EXPECT_FALSE(jllama_tts::projector_needs_training_context(other)) << other;
    }
}

// ---------------------------------------------------------------------------
// The speaker-reference rule engine_synthesize applies before it touches the model: a pair that does
// not clone (pair_takes_speaker_reference false) refuses a reference by name; no reference,
// or a pair that clones voices, goes on. The pair itself needs a TTS GGUF, which TtsIntegrationTest
// loads; this pins the rule and the message without one.
// ---------------------------------------------------------------------------
TEST(TtsParams, TheProjectorComputesWithTheEngineThreadCount) {
    // mtmd_context_params_default() says 4, so 1 and 7 are the counts that show whether the engine's
    // reached the projector (red when build_tts_mtmd_params leaves the default).
    ASSERT_EQ(mtmd_context_params_default().n_threads, 4);
    const common_params one = jllama_tts::build_tts_params("m.gguf", 0, 1, 64);
    const mtmd_context_params cpu = jllama_tts::build_tts_mtmd_params(0, one.cpuparams.n_threads);
    EXPECT_EQ(cpu.n_threads, 1);
    EXPECT_FALSE(cpu.use_gpu);
    const common_params seven = jllama_tts::build_tts_params("m.gguf", 99, 7, 64);
    const mtmd_context_params gpu = jllama_tts::build_tts_mtmd_params(99, seven.cpuparams.n_threads);
    EXPECT_EQ(gpu.n_threads, 7);
    EXPECT_TRUE(gpu.use_gpu);
    // without a count the engine's default reaches the projector too
    const common_params fallback = jllama_tts::build_tts_params("m.gguf", 0, 0, 64);
    EXPECT_EQ(jllama_tts::build_tts_mtmd_params(0, fallback.cpuparams.n_threads).n_threads,
              jllama_tts::TTS_DEFAULT_THREADS);
}

TEST(TtsSpeakerReference, NoReferenceIsAlwaysAccepted) {
    EXPECT_EQ(jllama_tts::speaker_reference_refusal(false, ""), "");
    EXPECT_EQ(jllama_tts::speaker_reference_refusal(true, ""), "");
}

TEST(TtsSpeakerReference, APairThatClonesVoicesAcceptsAReference) {
    EXPECT_EQ(jllama_tts::speaker_reference_refusal(true, "voice.wav"), "");
}

TEST(TtsSpeakerReference, APairWithoutAVoiceEncoderRefusesTheReferenceByName) {
    const std::string refusal = jllama_tts::speaker_reference_refusal(false, "clips/voice.wav");
    EXPECT_NE(refusal.find("does not accept a speaker reference"), std::string::npos) << refusal;
    EXPECT_NE(refusal.find("clips/voice.wav"), std::string::npos) << refusal;
}

// Which pipelines clone a voice from a clip (read from mtmd-helper-gen.cpp at b12541): the six that
// call encode_speaker on a reference, and none of the others. llama.cpp's audio_gen_spk_ref names
// only Qwen3-TTS and Pocket TTS, so the rule must not depend on it for the other four.
TEST(TtsSpeakerReference, TheEightPipelinesThatEncodeAClipCloneAVoice) {
    // Drama-3 since b12590 (#32586), Reverb-TTS since b13289 (#34638: its reverb_spkenc encodes the clip)
    for (const mtmd_gen_audio_type type :
         {MTMD_GEN_AUDIO_TYPE_QWEN3TTS, MTMD_GEN_AUDIO_TYPE_POCKETTTS, MTMD_GEN_AUDIO_TYPE_CHATTERBOX,
          MTMD_GEN_AUDIO_TYPE_FISH_S2, MTMD_GEN_AUDIO_TYPE_ZONOS3, MTMD_GEN_AUDIO_TYPE_VOXCPM2,
          MTMD_GEN_AUDIO_TYPE_DRAMA3, MTMD_GEN_AUDIO_TYPE_REVERB}) {
        EXPECT_TRUE(jllama_tts::pipeline_clones_voice_from_clip(type)) << type;
        EXPECT_TRUE(jllama_tts::pair_takes_speaker_reference(false, type, true)) << type;
    }
}

// Reverb-TTS (b13289) clones from a clip together with its transcript, and its set_input refuses a clip
// without one -- reported as a server error; the engine refuses it first, as the caller's mistake.
TEST(TtsSpeakerReference, ReverbNeedsTheTranscriptOfItsReferenceClip) {
    EXPECT_FALSE(jllama_tts::reference_transcript_refusal(MTMD_GEN_AUDIO_TYPE_REVERB, true, "").empty());
    EXPECT_FALSE(jllama_tts::reference_transcript_refusal(MTMD_GEN_AUDIO_TYPE_REVERB, true, " \n").empty());
    EXPECT_TRUE(jllama_tts::reference_transcript_refusal(MTMD_GEN_AUDIO_TYPE_REVERB, true, "hello").empty());
    // a predefined voice has its own transcript, and no reference needs none
    EXPECT_TRUE(jllama_tts::reference_transcript_refusal(MTMD_GEN_AUDIO_TYPE_REVERB, false, "").empty());
    // the other pipelines take the transcript as an option, if at all
    for (const mtmd_gen_audio_type type :
         {MTMD_GEN_AUDIO_TYPE_QWEN3TTS, MTMD_GEN_AUDIO_TYPE_FISH_S2, MTMD_GEN_AUDIO_TYPE_DRAMA3}) {
        EXPECT_TRUE(jllama_tts::reference_transcript_refusal(type, true, "").empty()) << type;
    }
}

TEST(TtsSpeakerReference, ThePipelinesWithoutAClipEncoderDoNotClone) {
    for (const mtmd_gen_audio_type type :
         {MTMD_GEN_AUDIO_TYPE_NONE, MTMD_GEN_AUDIO_TYPE_SOPRANO, MTMD_GEN_AUDIO_TYPE_LFM3A, MTMD_GEN_AUDIO_TYPE_YUE2,
          MTMD_GEN_AUDIO_TYPE_MINIMAX_MUSIC3, MTMD_GEN_AUDIO_TYPE_KOKORO, MTMD_GEN_AUDIO_TYPE_TINY_VOCA}) {
        EXPECT_FALSE(jllama_tts::pipeline_clones_voice_from_clip(type)) << type;
        EXPECT_FALSE(jllama_tts::pair_takes_speaker_reference(false, type, true)) << type;
    }
}

TEST(TtsSpeakerReference, AProjectorWithoutAudioInTakesNoReferenceWhateverThePipeline) {
    EXPECT_FALSE(jllama_tts::pair_takes_speaker_reference(true, MTMD_GEN_AUDIO_TYPE_QWEN3TTS, false));
    EXPECT_FALSE(jllama_tts::pair_takes_speaker_reference(false, MTMD_GEN_AUDIO_TYPE_ZONOS3, false));
    // a pipeline llama.cpp's capability names (a future one) is taken as it says
    EXPECT_TRUE(jllama_tts::pair_takes_speaker_reference(true, MTMD_GEN_AUDIO_TYPE_NONE, true));
}

// The language handed to the pipeline (b11941, #31257): a prompt rendered from a "tts" chat template
// (LFM3-Audio) leaves an empty language empty, so the template's own default ("en") applies; the
// pipelines without such a template (Qwen3-TTS) keep this library's "english".
TEST(TtsPipelineLang, AnExplicitLanguageIsPassedAsGiven) {
    EXPECT_EQ(jllama_tts::tts_pipeline_lang(false, "chinese"), "chinese");
    EXPECT_EQ(jllama_tts::tts_pipeline_lang(true, "de"), "de");
}

// Without a template an empty language stays empty too: llama.cpp takes "english" for Qwen3-TTS itself
// (mtmd-helper-gen.cpp), and Chatterbox Multilingual puts a language into its text only when one is
// given -- this library's "english" became the prefix "[english]", which is no language code (TODO S2).
TEST(TtsPipelineLang, WithoutATtsTemplateAnEmptyLanguageStaysEmptyForTheModelToChoose) {
    EXPECT_EQ(jllama_tts::tts_pipeline_lang(false, ""), "");
}

TEST(TtsPipelineLang, WithATtsTemplateAnEmptyLanguageStaysEmpty) {
    EXPECT_EQ(jllama_tts::tts_pipeline_lang(true, ""), "");
}

// ---------------------------------------------------------------------------
// Pins the upstream trap the builder works around, in the same spirit as the CommonJsonEnumTrap
// pair in test_json_helpers.cpp. If upstream ever gives common_cpu_params a sane default, this
// test flips to red and tells us the workaround can be dropped -- which no other signal would.
// ---------------------------------------------------------------------------
TEST(CommonParamsCpuTrap, RawDefaultsAreUnresolved) {
    common_params raw; // default-init on purpose: {} would value-initialise and hide the defaults

    EXPECT_LT(raw.cpuparams.n_threads, 0) << "upstream default changed -- re-check build_tts_params";
    EXPECT_LT(raw.cpuparams_batch.n_threads, 0) << "upstream default changed -- re-check build_tts_params";
}

// postprocess_cpu_params' role_model argument is what makes the batch pool inherit rather than
// resolve independently; passing nullptr twice would leave the two pools mismatched.
TEST(CommonParamsCpuTrap, RoleModelMakesBatchInheritTheMainCount) {
    common_params params;
    params.cpuparams.n_threads = 3;

    postprocess_cpu_params(params.cpuparams, nullptr);
    postprocess_cpu_params(params.cpuparams_batch, &params.cpuparams);

    EXPECT_EQ(params.cpuparams_batch.n_threads, 3);
}

} // namespace

// ============================================================
// jllama::resolve_cpu_params — the shared guard for every hand-built common_params
//
//   tts_params.hpp and train_params.hpp both assemble a common_params by hand and both must route
//   it through this one resolver. Delete either call site's resolve_cpu_params() and the JVM dies
//   on memset(NULL, 0, huge) with no hs_err_pid log; these tests are the cheap, model-free way to
//   notice. Each builder has its own guard above/below, because testing the resolver alone does
//   NOT cover the call sites; the trainer's run is covered too (train_engine.cpp is in jllama_test,
//   whose CApi finetune tests drive it, and LlamaTrainerIntegrationTest runs stories260K in CI), but
//   a model-free test of the builder is the cheapest place to see the call go.
// ============================================================

TEST(ResolveCpuParams, LeavesBothThreadCountsUsable) {
    common_params params;
    // The raw defaults are the crash input: -1 reaches ggml_threadpool_new as a huge size_t.
    ASSERT_LE(params.cpuparams.n_threads, 0);

    jllama::resolve_cpu_params(params);

    EXPECT_GT(params.cpuparams.n_threads, 0);
    EXPECT_GT(params.cpuparams_batch.n_threads, 0);
}

TEST(ResolveCpuParams, BatchInheritsTheMainCountRatherThanResolvingAlone) {
    // The role_model argument on the second postprocess_cpu_params call is the whole point: the
    // batch pool must inherit, or common_threadpools::init sees a mismatch and builds a second pool.
    //
    // The requested count is derived from the host rather than hardcoded: dropping role_model makes
    // the batch pool resolve to the host's own core count, so a fixture that happened to equal that
    // count (a 3-core runner, a 3-CPU container) would pass with the bug present.
    common_params probe;
    jllama::resolve_cpu_params(probe);
    const int host_default = probe.cpuparams.n_threads;
    ASSERT_GT(host_default, 0);
    const int requested = host_default + 1;

    common_params params;
    params.cpuparams.n_threads = requested;

    jllama::resolve_cpu_params(params);

    EXPECT_EQ(params.cpuparams.n_threads, requested);
    EXPECT_EQ(params.cpuparams_batch.n_threads, requested);
    EXPECT_NE(params.cpuparams_batch.n_threads, host_default) << "batch pool resolved alone instead of inheriting";
}

// ============================================================
// build_train_params — the trainer's builder
//
//   The sibling of the TtsParams block: the trainer's resolve_cpu_params() call, its context and
//   batch sizes (the K and V projections are trained only when one ubatch is the whole context)
//   and the batch refusal opt_init's assertions call for. The runs are CApi's finetune tests.
// ============================================================

namespace {

jllama_train::finetune_config minimal_train_config() {
    jllama_train::finetune_config cfg{};
    cfg.model_path = "base.gguf";
    cfg.output_path = "tuned.gguf";
    cfg.epochs = 2;
    cfg.learning_rate = 1e-5f;
    cfg.lr_min = -1.0f;
    cfg.decay_epochs = 0.0f;
    cfg.weight_decay = 0.0f;
    cfg.optimizer = 0;
    cfg.n_ctx = 512;
    cfg.n_gpu_layers = 0;
    cfg.val_split = 0.0f;
    return cfg;
}

} // namespace

TEST(TrainParams, ResolvesBothCpuThreadCounts) {
    const common_params params = jllama_train::build_train_params(minimal_train_config());

    // The one that crashed the JVM: left at -1, ggml_threadpool_new memsets NULL.
    EXPECT_GT(params.cpuparams.n_threads, 0);
    EXPECT_GT(params.cpuparams_batch.n_threads, 0);
    EXPECT_EQ(params.cpuparams_batch.n_threads, params.cpuparams.n_threads);
}

TEST(TrainParams, ForcesTheSettingsTrainingRequires) {
    const common_params params = jllama_train::build_train_params(minimal_train_config());

    // Weights must stay writable (mmap yields read-only pointers) and the KV cache must be f32
    // (OUT_PROD has no f16 support). Losing either turns into a runtime failure deep in ggml-opt.
    EXPECT_EQ(params.load_mode, LLAMA_LOAD_MODE_NONE);
    EXPECT_EQ(params.cache_type_k, GGML_TYPE_F32);
    EXPECT_EQ(params.cache_type_v, GGML_TYPE_F32);
    EXPECT_FALSE(params.escape);
}

TEST(TrainParams, MapsTheConfigOntoTheOptimizerFields) {
    jllama_train::finetune_config cfg = minimal_train_config();
    cfg.optimizer = 1;
    cfg.epochs = 7;
    cfg.n_batch = 64;
    cfg.n_ubatch = 16;

    const common_params params = jllama_train::build_train_params(cfg);

    EXPECT_EQ(params.optimizer, GGML_OPT_OPTIMIZER_TYPE_SGD);
    EXPECT_EQ(params.lr.epochs, 7u);
    EXPECT_EQ(params.n_batch, 64);
    EXPECT_EQ(params.n_ubatch, 16);
    EXPECT_EQ(params.model.path, "base.gguf");
    EXPECT_EQ(params.out_file, "tuned.gguf");
}

// Since upstream #28520 the K and V projections get a gradient only when one ubatch is the whole
// context, and llama_context caps the batch at the context it is asked for before it rounds the
// context up to a multiple of 256: the builder passes the rounded context and makes it the batch and
// the ubatch the caller left unset (CApi.FinetuneTrainsTheKeyAndValueProjections is the run).
TEST(TrainParams, UnsetBatchSizesAreTheContextRoundedUpToAMultipleOf256) {
    jllama_train::finetune_config cfg = minimal_train_config();
    cfg.n_batch = 0;
    cfg.n_ubatch = -3; // non-positive is unset

    for (const int asked : {1, 64, 256, 257, 512}) {
        SCOPED_TRACE(asked);
        cfg.n_ctx = asked;
        const common_params params = jllama_train::build_train_params(cfg);
        const int rounded = (asked + 255) / 256 * 256;
        EXPECT_EQ(params.n_ctx, rounded);
        EXPECT_EQ(params.n_batch, rounded);
        EXPECT_EQ(params.n_ubatch, rounded);
    }
}

TEST(TrainParams, AnUnsetContextIsTheModelsTrainedContextWhenItIsKnown) {
    const common_params defaults{};
    jllama_train::finetune_config cfg = minimal_train_config();
    cfg.n_ctx = 0;

    const common_params known = jllama_train::build_train_params(cfg, 128);
    EXPECT_EQ(known.n_ctx, 256);
    EXPECT_EQ(known.n_batch, 256);
    EXPECT_EQ(known.n_ubatch, 256);
    // an n_ctx the caller gave wins over the model's
    cfg.n_ctx = 512;
    EXPECT_EQ(jllama_train::build_train_params(cfg, 128).n_ctx, 512);
    // not known: the model's context and llama.cpp's defaults, as before
    cfg.n_ctx = 0;
    const common_params unknown = jllama_train::build_train_params(cfg, 0);
    EXPECT_EQ(unknown.n_ctx, 0);
    EXPECT_EQ(unknown.n_batch, defaults.n_batch);
    EXPECT_EQ(unknown.n_ubatch, defaults.n_ubatch);
}

TEST(TrainParams, ABatchTheCallerSetIsKeptAndTheUbatchDefaultsToIt) {
    jllama_train::finetune_config cfg = minimal_train_config(); // n_ctx 512
    cfg.n_batch = 128;
    cfg.n_ubatch = 0;
    const common_params params = jllama_train::build_train_params(cfg);
    EXPECT_EQ(params.n_ctx, 512);
    EXPECT_EQ(params.n_batch, 128);
    EXPECT_EQ(params.n_ubatch, 128);
}

TEST(TrainParams, BatchSizesThatWouldEndTheProcessAreRefusedByName) {
    // llama_context::opt_init asserts n_ctx % n_batch == 0 and n_batch % n_ubatch == 0, with the batch capped at
    // the context and the ubatch at the batch; the values are the loaded context's
    using jllama_train::training_batch_refusal;
    EXPECT_EQ(training_batch_refusal(512, 512, 512), "");
    EXPECT_EQ(training_batch_refusal(512, 256, 64), "");
    EXPECT_EQ(training_batch_refusal(256, 4096, 1024), ""); // both capped at the context
    EXPECT_EQ(training_batch_refusal(768, 192, 192), "");   // a non-causal context's batch is its ubatch
    EXPECT_EQ(training_batch_refusal(512, 100, 100), "n_batch 100 must divide the training context of 512 tokens");
    EXPECT_EQ(training_batch_refusal(512, 512, 200), "n_ubatch 200 must divide n_batch 512");
    EXPECT_EQ(training_batch_refusal(0, 512, 512),
              "the training context, batch and ubatch must be positive, were 0, 512 and 512");
}

TEST(TrainParams, AConfigurationTheTrainerCannotRunIsRefusedByName) {
    // what TrainingParameters refuses, refused natively too (a C or FFM caller reaches it unchecked): a learning
    // rate of 0 or below and a weight decay outside [0, 1] ended the process at the first optimizer step, a
    // negative batch size counted as unset, both corpora set read the file and dropped the text
    using jllama_train::training_config_refusal;
    jllama_train::finetune_config cfg = minimal_train_config();
    cfg.training_text = "a corpus";
    EXPECT_EQ(training_config_refusal(cfg), "");
    const auto refused = [&cfg](const std::function<void(jllama_train::finetune_config &)> &change) {
        jllama_train::finetune_config changed = cfg;
        change(changed);
        return training_config_refusal(changed);
    };
    const auto starts = [](const std::string &reason, const std::string &prefix) {
        return reason.rfind(prefix, 0) == 0;
    };
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    for (const float rate : {0.0f, -1e-4f, nan, inf}) {
        EXPECT_TRUE(starts(refused([rate](auto &c) { c.learning_rate = rate; }), "learning_rate must be")) << rate;
    }
    for (const float decay : {-0.1f, 1.5f, nan}) {
        EXPECT_TRUE(starts(refused([decay](auto &c) { c.weight_decay = decay; }), "weight_decay must be")) << decay;
    }
    EXPECT_TRUE(starts(refused([nan](auto &c) { c.lr_min = nan; }), "lr_min must be finite"));
    EXPECT_TRUE(starts(refused([inf](auto &c) { c.decay_epochs = -inf; }), "decay_epochs must be finite"));
    EXPECT_TRUE(starts(refused([](auto &c) { c.n_ctx = -1; }), "n_ctx must be in"));
    EXPECT_TRUE(starts(refused([](auto &c) { c.n_ctx = std::numeric_limits<int>::max(); }), "n_ctx must be in"));
    EXPECT_TRUE(starts(refused([](auto &c) { c.n_batch = -5; }), "n_batch must not be negative"));
    EXPECT_TRUE(starts(refused([](auto &c) { c.n_ubatch = -7; }), "n_ubatch must not be negative"));
    EXPECT_TRUE(starts(refused([](auto &c) { c.epochs = 0; }), "epochs must be at least 1"));
    EXPECT_TRUE(starts(refused([](auto &c) { c.optimizer = 2; }), "optimizer must be 0"));
    EXPECT_TRUE(starts(refused([](auto &c) { c.val_split = 1.0f; }), "val_split must be in"));
    EXPECT_EQ(refused([](auto &c) { c.training_file = "corpus.txt"; }),
              "give the corpus as training_text or as training_file, not both");
    EXPECT_EQ(refused([](auto &c) { c.training_text.clear(); }),
              "no training corpus: training_text and training_file are both empty");
    // the bounds train: the largest context the rounding keeps in an int, a weight decay of 0 and 1, lr_min and
    // decay_epochs below 0 (no decay), every size 0 (the defaults)
    EXPECT_EQ(refused([](auto &c) { c.n_ctx = static_cast<int>(jllama_train::MAX_TRAINING_CONTEXT); }), "");
    EXPECT_EQ(jllama_train::MAX_TRAINING_CONTEXT, 2147483392);
    EXPECT_EQ(jllama_train::padded_training_context(jllama_train::MAX_TRAINING_CONTEXT), 2147483392);
    EXPECT_EQ(refused([](auto &c) { c.weight_decay = 1.0f; }), "");
    EXPECT_EQ(refused([](auto &c) {
                  c.lr_min = -1.0f;
                  c.decay_epochs = -1.0f;
                  c.n_ctx = 0;
                  c.n_batch = 0;
                  c.n_ubatch = 0;
              }),
              "");
}

TEST(TrainParams, EpochsBelowOneAreClampedSoTheOptimizerRunsAtLeastOnce) {
    jllama_train::finetune_config cfg = minimal_train_config();
    cfg.epochs = 0;

    EXPECT_EQ(jllama_train::build_train_params(cfg).lr.epochs, 1u);
}

namespace {

// Every value differs from the matching common_params / lr_opt default (n_ctx 0, n_gpu_layers -1,
// val_split 0.05f, lr0 1e-5, lr_min -1, decay_epochs -1, wd 0), so a deleted assignment is
// observable. minimal_train_config()'s lr fields are byte-identical to the lr_opt defaults, which is
// why it cannot guard them itself.
//
// epochs (4) MUST stay above decay_epochs (2.5): lr_opt::init() overwrites decay_epochs with epochs
// unless 0 < decay_epochs < epochs, which would both break the decay_epochs assertion and make a
// deleted decay_epochs assignment unobservable.
jllama_train::finetune_config distinctive_train_config() {
    jllama_train::finetune_config cfg = minimal_train_config();
    cfg.epochs = 4;
    cfg.learning_rate = 3e-4f;
    cfg.lr_min = 7e-6f; // > 0 and < lr0 -- the only case in which lr_opt::init() does anything
    cfg.decay_epochs = 2.5f;
    cfg.weight_decay = 0.125f;
    cfg.n_ctx = 1024;
    cfg.n_gpu_layers = 5;
    cfg.val_split = 0.25f;
    return cfg;
}

} // namespace

// The seven cfg fields the other TrainParams tests never look at. Deleting any one of the matching
// assignments in build_train_params leaves every other test in this file green.
TEST(TrainParams, MapsTheContextAndScheduleFields) {
    const common_params params = jllama_train::build_train_params(distinctive_train_config());

    EXPECT_EQ(params.n_ctx, 1024);
    EXPECT_EQ(params.n_gpu_layers, 5);
    EXPECT_FLOAT_EQ(params.val_split, 0.25f);
    EXPECT_FLOAT_EQ(params.lr.lr0, 3e-4f);
    EXPECT_FLOAT_EQ(params.lr.lr_min, 7e-6f);
    EXPECT_FLOAT_EQ(params.lr.wd, 0.125f);
    // Survives init() only because epochs (4) > decay_epochs (2.5) -- see the fixture comment.
    EXPECT_FLOAT_EQ(params.lr.decay_epochs, 2.5f);
}

// The predefined voices of a model (b12061, #31429): upstream's rule of llama-tts and the /tts route,
// which engine_synthesize applies before it builds the input. A model without predefined voices
// never gets a voice bitmap, whatever the caller names (its template takes the name); one with them
// takes the named voice, falls back to its first voice when the caller gave neither a voice nor a
// speaker reference, keeps a speaker reference given alone, and refuses both at once.
TEST(TtsPredefinedVoice, AModelWithoutPredefinedVoicesNeverGetsOne) {
    using jllama_tts::choose_predefined_voice;
    using jllama_tts::predefined_voice;
    EXPECT_EQ(choose_predefined_voice(0, false, false), predefined_voice::NOT_USED);
    EXPECT_EQ(choose_predefined_voice(0, true, false), predefined_voice::NOT_USED);
    EXPECT_EQ(choose_predefined_voice(0, false, true), predefined_voice::NOT_USED);
    EXPECT_EQ(choose_predefined_voice(0, true, true), predefined_voice::NOT_USED);
    EXPECT_EQ(choose_predefined_voice(-1, true, false), predefined_voice::NOT_USED);
}

TEST(TtsPredefinedVoice, AModelWithPredefinedVoicesTakesTheNamedOneOrItsFirst) {
    using jllama_tts::choose_predefined_voice;
    using jllama_tts::predefined_voice;
    EXPECT_EQ(choose_predefined_voice(1, true, false), predefined_voice::NAMED);
    EXPECT_EQ(choose_predefined_voice(5, true, false), predefined_voice::NAMED);
    EXPECT_EQ(choose_predefined_voice(5, false, false), predefined_voice::FIRST);
}

TEST(TtsPredefinedVoice, ASpeakerReferenceIsKeptAloneAndRefusedNextToAVoice) {
    using jllama_tts::choose_predefined_voice;
    using jllama_tts::predefined_voice;
    EXPECT_EQ(choose_predefined_voice(5, false, true), predefined_voice::NOT_USED);
    EXPECT_EQ(choose_predefined_voice(5, true, true), predefined_voice::CONFLICT);
}

// The options of one synthesis (b12431, #32020): every default leaves the choice to the engine or the
// model, and a value no model can take is refused before engine_synthesize touches the model. The
// ranges are upstream's: speed > 0 and loudness < 0 LUFS (mtmd_helper_gen_audio_set_input), top_p in
// [0, 1] (the /tts schema); a repetition penalty must be > 0, as the sampler divides by it.
TEST(TtsSynthesisOptions, TheDefaultsAreAcceptedAndLeaveTheDeliveryToTheModel) {
    const jllama_tts::synthesis_options defaults;
    EXPECT_EQ(jllama_tts::synthesis_options_refusal(defaults), "");
    EXPECT_FALSE(jllama_tts::synthesis_uses_delivery(defaults));
    EXPECT_FLOAT_EQ(jllama_tts::synthesis_top_p(defaults), 1.0f);
    EXPECT_LT(defaults.temperature, 0.0f);
    EXPECT_FLOAT_EQ(defaults.speed, 1.0f);
    EXPECT_FLOAT_EQ(defaults.loudness, 0.0f);
    EXPECT_FLOAT_EQ(defaults.repeat_penalty, 1.0f);
}

TEST(TtsSynthesisOptions, ValuesInRangeAreAcceptedAndAskForDelivery) {
    jllama_tts::synthesis_options options;
    options.speed = 1.25f;
    options.loudness = -20.0f;
    options.top_p = 0.9f;
    options.repeat_penalty = 1.1f;
    options.temperature = 0.0f;
    EXPECT_EQ(jllama_tts::synthesis_options_refusal(options), "");
    EXPECT_TRUE(jllama_tts::synthesis_uses_delivery(options));
    EXPECT_FLOAT_EQ(jllama_tts::synthesis_top_p(options), 0.9f);
    options.speed = 1.0f;
    EXPECT_TRUE(jllama_tts::synthesis_uses_delivery(options)) << "a loudness alone asks for delivery";
    options.loudness = 0.0f;
    options.speed = 0.5f;
    EXPECT_TRUE(jllama_tts::synthesis_uses_delivery(options)) << "a speed alone asks for delivery";
}

TEST(TtsSynthesisOptions, TopPOfZeroOrOneIsOff) {
    jllama_tts::synthesis_options options;
    options.top_p = 0.0f;
    EXPECT_EQ(jllama_tts::synthesis_options_refusal(options), "");
    EXPECT_FLOAT_EQ(jllama_tts::synthesis_top_p(options), 1.0f);
    options.top_p = 1.0f;
    EXPECT_FLOAT_EQ(jllama_tts::synthesis_top_p(options), 1.0f);
}

TEST(TtsSynthesisOptions, ValuesNoModelCanTakeAreRefusedByName) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    struct refused {
        void (*set)(jllama_tts::synthesis_options &, float);
        float value;
        const char *names;
    };
    const refused cases[] = {
        {[](jllama_tts::synthesis_options &o, float v) { o.speed = v; }, 0.0f, "speed"},
        {[](jllama_tts::synthesis_options &o, float v) { o.speed = v; }, -1.0f, "speed"},
        {[](jllama_tts::synthesis_options &o, float v) { o.speed = v; }, nan, "speed"},
        {[](jllama_tts::synthesis_options &o, float v) { o.speed = v; }, inf, "speed"},
        {[](jllama_tts::synthesis_options &o, float v) { o.loudness = v; }, 0.5f, "loudness"},
        {[](jllama_tts::synthesis_options &o, float v) { o.loudness = v; }, nan, "loudness"},
        {[](jllama_tts::synthesis_options &o, float v) { o.loudness = v; }, -inf, "loudness"},
        {[](jllama_tts::synthesis_options &o, float v) { o.top_p = v; }, 1.5f, "top_p"},
        {[](jllama_tts::synthesis_options &o, float v) { o.top_p = v; }, -0.1f, "top_p"},
        {[](jllama_tts::synthesis_options &o, float v) { o.top_p = v; }, nan, "top_p"},
        {[](jllama_tts::synthesis_options &o, float v) { o.repeat_penalty = v; }, 0.0f, "repeat_penalty"},
        {[](jllama_tts::synthesis_options &o, float v) { o.repeat_penalty = v; }, nan, "repeat_penalty"},
        {[](jllama_tts::synthesis_options &o, float v) { o.temperature = v; }, nan, "temperature"},
        // an infinite temperature reached the sampler (2026-11-29): only a finite one is a temperature
        {[](jllama_tts::synthesis_options &o, float v) { o.temperature = v; }, inf, "temperature"},
        {[](jllama_tts::synthesis_options &o, float v) { o.temperature = v; }, -inf, "temperature"},
        {[](jllama_tts::synthesis_options &o, float v) { o.cfg_scale = v; }, -0.5f, "cfg_scale"},
        {[](jllama_tts::synthesis_options &o, float v) { o.cfg_scale = v; }, nan, "cfg_scale"},
        {[](jllama_tts::synthesis_options &o, float v) { o.cfg_scale = v; }, inf, "cfg_scale"},
        {[](jllama_tts::synthesis_options &o, float v) { o.flow_steps = static_cast<int>(v); }, -1.0f, "flow_steps"},
        {[](jllama_tts::synthesis_options &o, float v) { o.flow_steps = static_cast<int>(v); }, 1025.0f, "flow_steps"},
    };
    for (const refused &c : cases) {
        jllama_tts::synthesis_options options;
        c.set(options, c.value);
        const std::string refusal = jllama_tts::synthesis_options_refusal(options);
        EXPECT_NE(refusal.find(c.names), std::string::npos) << c.names << " = " << c.value << ": " << refusal;
    }
}

// b12459 (#32369): guidance and solver steps start at the model's own and, set, ask for a model that
// supports them (YuE2); the range ends are upstream's. The frame cap is the model's without the
// caller's, but the repetition-penalty window stays 512 then: a model that stops by itself names no cap.
TEST(TtsSynthesisOptions, GuidanceAndSolverStepsAreTheModelsUntilSet) {
    jllama_tts::synthesis_options options;
    EXPECT_FLOAT_EQ(options.cfg_scale, 0.0f);
    EXPECT_EQ(options.flow_steps, 0);
    EXPECT_FALSE(jllama_tts::synthesis_uses_generation_control(options));
    options.cfg_scale = 1.0f;
    EXPECT_EQ(jllama_tts::synthesis_options_refusal(options), "");
    EXPECT_TRUE(jllama_tts::synthesis_uses_generation_control(options)) << "1 is no guidance, but not the default";
    options.cfg_scale = 0.0f;
    options.flow_steps = 1;
    EXPECT_EQ(jllama_tts::synthesis_options_refusal(options), "");
    EXPECT_TRUE(jllama_tts::synthesis_uses_generation_control(options));
    options.flow_steps = 1024;
    EXPECT_EQ(jllama_tts::synthesis_options_refusal(options), "");
    EXPECT_FALSE(jllama_tts::synthesis_uses_delivery(options)) << "the two kinds are refused with their own names";

    EXPECT_EQ(jllama_tts::synthesis_penalty_window(0), 512);
    EXPECT_EQ(jllama_tts::synthesis_penalty_window(-1), 512);
    EXPECT_EQ(jllama_tts::synthesis_penalty_window(40), 40);
}

// An importance matrix computed without a thread count ran on a context's default of 4 threads on any
// machine (TODO Q8); llama.cpp's own imatrix tool takes the physical cores.
TEST(ImatrixThreads, WithoutACountTheRunTakesThePhysicalCores) {
    EXPECT_EQ(jllama::imatrix::thread_count(0, 32), 32);
    EXPECT_EQ(jllama::imatrix::thread_count(-1, 32), 32);
    EXPECT_EQ(jllama::imatrix::thread_count(0, 1), 1);
    EXPECT_EQ(jllama::imatrix::thread_count(3, 32), 3);
    EXPECT_EQ(jllama::imatrix::thread_count(64, 8), 64);
}

// The backbone sampler takes the request's temperature, as upstream's /tts does since b12218
// (`task.params.sampling.temp` when the request gives one): until 2026-12-06 the sampler had no
// temperature step at all, and the temperature reached only the pipelines that sample audio frames
// (TODO S3). Without a temperature the sampler is as before: top-k, and the penalty and top-p when asked.
TEST(TtsSampling, TheBackboneTakesTheRequestsTemperature) {
    jllama_tts::synthesis_options options;
    options.temperature = 0.25f;
    const common_params_sampling given = jllama_tts::build_tts_sampling(options, 7);
    EXPECT_EQ(given.top_k, 7);
    EXPECT_FLOAT_EQ(given.temp, 0.25f);
    ASSERT_FALSE(given.samplers.empty());
    EXPECT_EQ(given.samplers.back(), COMMON_SAMPLER_TYPE_TEMPERATURE);

    options.temperature = -1.0f; // the model's default: no step of its own
    const common_params_sampling fallback = jllama_tts::build_tts_sampling(options, 0);
    EXPECT_EQ(fallback.top_k, 4);
    ASSERT_EQ(fallback.samplers.size(), 1u);
    EXPECT_EQ(fallback.samplers.front(), COMMON_SAMPLER_TYPE_TOP_K);
}

// A projector whose pipeline cannot speak a text is refused at load (TODO S4): the Moshi pipeline
// (Moshi, Hibiki: speech to speech, b12880) answers an audio stream and refuses a prompt in set_input
// with 2, so a pair of it loaded as text to speech and refused every synthesis as the caller's fault.
// The other pipelines load, and so does a projector of a type this list does not know yet.
TEST(TtsLoad, APipelineThatTakesNoTextIsRefusedAtLoad) {
    const std::string none = jllama_tts::pipeline_load_refusal(MTMD_GEN_AUDIO_TYPE_NONE, "p.gguf");
    EXPECT_NE(none.find("does not support audio generation"), std::string::npos) << none;
    EXPECT_NE(none.find("p.gguf"), std::string::npos) << none;
    const std::string moshi = jllama_tts::pipeline_load_refusal(MTMD_GEN_AUDIO_TYPE_MOSHI, "m.gguf");
    EXPECT_NE(moshi.find("speech to speech"), std::string::npos) << moshi;
    EXPECT_NE(moshi.find("m.gguf"), std::string::npos) << moshi;
    for (const mtmd_gen_audio_type type :
         {MTMD_GEN_AUDIO_TYPE_QWEN3TTS, MTMD_GEN_AUDIO_TYPE_POCKETTTS, MTMD_GEN_AUDIO_TYPE_SOPRANO,
          MTMD_GEN_AUDIO_TYPE_LFM3A, MTMD_GEN_AUDIO_TYPE_CHATTERBOX, MTMD_GEN_AUDIO_TYPE_DRAMA3,
          MTMD_GEN_AUDIO_TYPE_ZONOS3, MTMD_GEN_AUDIO_TYPE_YUE2, MTMD_GEN_AUDIO_TYPE_MINIMAX_MUSIC3,
          MTMD_GEN_AUDIO_TYPE_FISH_S2, MTMD_GEN_AUDIO_TYPE_KOKORO, MTMD_GEN_AUDIO_TYPE_TINY_VOCA,
          MTMD_GEN_AUDIO_TYPE_VOXCPM2}) {
        EXPECT_EQ(jllama_tts::pipeline_load_refusal(type, "t.gguf"), "") << static_cast<int>(type);
    }
}

// The signatures mtmd's helper reads as audio (is_audio_file), checked before a speaker reference reaches it
// (TODO S11): WAV, MP3 with an ID3 tag or a frame sync, FLAC; a picture, a text, a container mtmd hands to
// ffmpeg, and fewer than twelve bytes are no audio.
TEST(TtsParams, ASpeakerReferenceStartsLikeAudioOnlyWithTheSignaturesMtmdDecodes) {
    const auto starts = [](const std::string &bytes) {
        return jllama_tts::starts_like_audio(reinterpret_cast<const unsigned char *>(bytes.data()), bytes.size());
    };
    EXPECT_TRUE(starts(std::string("RIFF\x24\x08\x00\x00WAVEfmt ", 16)));
    EXPECT_TRUE(starts(std::string("ID3\x04\x00\x00\x00\x00\x00\x0f\x00\x00", 12)));
    EXPECT_TRUE(starts(std::string("\xff\xfb\x90\x64\x00\x00\x00\x00\x00\x00\x00\x00", 12)));
    EXPECT_TRUE(starts(std::string("fLaC\x00\x00\x00\x22\x10\x00\x10\x00", 12)));
    EXPECT_FALSE(starts(std::string("RIFF\x24\x08\x00\x00AVI LIST", 16))) << "an AVI is a RIFF too";
    EXPECT_FALSE(starts(std::string("\x89PNG\r\n\x1a\n\x00\x00\x00\x0d", 12)));
    EXPECT_FALSE(starts(std::string("\x00\x00\x00\x20"
                                    "ftypisom\x00\x00",
                                    14)))
        << "an MP4";
    EXPECT_FALSE(starts("this is a text and no audio"));
    EXPECT_FALSE(starts("RIFF"));
    EXPECT_FALSE(jllama_tts::starts_like_audio(nullptr, 12));
}
