// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
//
// Native text-to-speech engine: a thin orchestration over llama.cpp's upstream Qwen3-TTS
// audio-generation pipeline (tools/mtmd/mtmd-helper.h's mtmd_helper::gen_audio), single-stream
// (n_parallel = 1). Kept out of jllama.cpp so the JNI layer stays thin.
//
// Loads a backbone text model plus an mmproj (speaker encoder + code predictor + code2wav
// decoder, all in one GGUF) and drives mtmd_helper::gen_audio's streaming API: set_input() ->
// step_prompt() -> a step_gen() loop (we own the semantic-token sampling, same pattern upstream's
// own tools/tts/tts.cpp main() uses) -> get_output(). Upstream owns the DSP/prompt-building/code2wav
// internals entirely — there is nothing left here to extract or hand-copy from llama.cpp source,
// unlike the OuteTTS pipeline this replaced (see docs/history/llama-cpp-breaking-changes.md for the
// b10269->b10270 upstream architecture replacement this followed). The in-memory WAV writer is ours
// (tts_wav.hpp): the engine asks upstream for raw PCM and encodes it locally, keeping that already
// -tested code in the loop rather than trusting upstream's own WAV framing.

#ifndef JLLAMA_TTS_ENGINE_H
#define JLLAMA_TTS_ENGINE_H

#include "tts_params.hpp" // synthesis_options

#include <cstdint>
#include <string>
#include <vector>

namespace jllama_tts {

// Opaque handle owning the loaded backbone model/context and the mmproj mtmd context. Created by
// engine_init, freed by engine_free.
struct tts_engine;

// Load the backbone (text) model and the mmproj (speaker encoder + code predictor + code2wav)
// GGUF. Returns nullptr and sets `err` on failure, including when the mmproj does not support
// audio generation (e.g. a vision/audio-input mmproj passed by mistake).
tts_engine *engine_init(const std::string &model_path, const std::string &mmproj_path, int n_gpu_layers, int n_threads,
                        std::string &err);

// Whether the loaded pair clones a voice from a speaker reference (tts_params.hpp's
// pair_takes_speaker_reference, read once at load). False on nullptr.
bool engine_supports_speaker_reference(const tts_engine *engine);

// The names of the predefined voices the loaded pair ships in its projector (llama.cpp b12061,
// mtmd_gen_audio_info::n_voices: Pocket TTS without voice cloning, LFM3-Audio), read once at load.
// Empty for a model without them, and on nullptr.
const std::vector<std::string> &engine_voices(const tts_engine *engine);

// Synthesize `text` to a 16-bit WAV byte stream in `out_wav`, at the pipeline's sample rate and channel
// count (24 kHz mono for most; ZONOS3 and MiniMax Music 3 44.1 kHz, YuE2 and VoxCPM2 48 kHz, YuE2 and
// MiniMax Music 3 stereo). `speaker_reference_path`
// may be empty (uses the model's default voice) and is refused for a pair that does not support one
// (engine_supports_speaker_reference). A model with a "tts" chat template (LFM3-Audio) speaks the
// prompt rendered from it with `text`, `lang` and `voice`, as upstream's /tts route and llama-tts do;
// the others speak `text` itself. `lang` is the model's language (Qwen3-TTS: "english", "chinese", ...,
// empty = llama.cpp's "english"; LFM3-Audio: "en", "de", ..., empty = the template's default, see
// upstream tools/tts/README.md; Chatterbox Multilingual: "fr", ..., empty = no language tag) and `voice` a
// model-dependent preset (LFM3-Audio: "female", "male"), empty for the model's default. `temperature` is the audio
// frame temperature of a pipeline that samples its frames (Pocket TTS, llama.cpp b12233) and the last step of the
// backbone sampler, as upstream's /tts: negative = the model's default (no such step), 0 = greedy. `top_p` and `repeat_penalty` shape the backbone sampler (top-p
// also the code predictor), `speed` and `loudness` the delivery of a model that supports it (Zonos3, b12431) -- another
// model refuses values other than 1 and 0. Returns false and sets `err` on failure; `request_fault` (may be null) is
// then set when the request is what was refused -- a voice the model does not have, a voice next to a speaker
// reference, a reference the pair cannot use or that cannot be read -- and cleared for a failure of the synthesis
// itself. Thread-compatible but not re-entrant on the same engine instance.
bool engine_synthesize(tts_engine *engine, const std::string &text, const synthesis_options &options,
                       std::vector<uint8_t> &out_wav, std::string &err, bool *request_fault = nullptr);

// Release the loaded model/context. Safe on nullptr.
void engine_free(tts_engine *engine);

// Points libmtmd's logger (mtmd_helper_log_set, process-wide) at common_log, keeping the error lines of a
// running synthesis on its thread for the engine's message. engine_init calls it, and engine_synthesize
// again before every synthesis: llama.cpp's server_context sets the logger to common_log_default_callback
// (the same target, without the capture) whenever one is constructed -- every LlamaModel load, vocab-only
// and failed ones included, and every NativeServer -- and mtmd_get_memory_usage() swaps in a stub for the
// length of a server's load. A model loaded on another thread while a synthesis runs can therefore take
// the reason of that synthesis' refusal away (its message is then the engine's own); see TODO.md.
void install_mtmd_logger();

} // namespace jllama_tts

#endif // JLLAMA_TTS_ENGINE_H
