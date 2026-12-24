/*
 * SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * jllama_api.h -- the C API of libjllama (layer B of the delivery roadmap, TODO.md item 7).
 *
 * Everything LlamaModel can do, callable without a JVM: from C, C++, Rust, Python (ctypes/cffi),
 * or Java 22+ through the FFM API. One implementation serves both call paths -- the Java_* JNI
 * entry points of this library are a thin shell over these functions -- so a behaviour tested here
 * is the behaviour Java sees. The library next to this header is the natives directory
 * (CLAUDE.md "Natives jars"): `jllama` imports upstream's own `llama`, `mtmd` and `ggml` shared
 * libraries from the same directory, whose headers (llama.h, mtmd.h, ggml.h) are upstream's layer A
 * and stay unchanged; this header is the project's own layer on top (chat completions over
 * llama.cpp's server core, streaming, the log sink, and -- slice by slice -- the rest).
 *
 * Conventions:
 *   - Opaque handle: jllama_model, created by jllama_model_load, released by jllama_model_free.
 *   - Requests and responses are JSON text, the same bodies llama.cpp's own HTTP server reads and
 *     writes (an OpenAI chat-completion request in, an OpenAI chat-completion object out).
 *   - Every string the library returns through an out-parameter is owned by the caller and is
 *     released with jllama_string_free. Strings the caller passes are read during the call only.
 *   - Every string is UTF-8, in both directions: text, JSON, argv and file paths alike. A Windows
 *     host converts its UTF-16 names (WideCharToMultiByte with CP_UTF8); the library opens files
 *     by their UTF-16 form, except the few paths README.md names as read in the ANSI code page.
 *   - Every function that can fail returns a jllama_status (the free functions, the version and the
 *     getters of plain values do not); on anything but JLLAMA_STATUS_OK, jllama_last_error() holds
 *     the message of the failure (thread-local; valid until the next call on this thread).
 *   - An out-parameter is set to "nothing" (null, a length of 0, a task id of -1) once the call has
 *     checked that it is not null, so after a failure there is nothing to free. The jllama_tts_*
 *     functions are the exception: they leave their out-parameters as they were when they fail
 *     (their results are written only on success).
 *   - A model handle may be used from several threads; jllama_model_free waits for the calls in
 *     flight on it and must not race a new call (the caller owns the handle's lifetime).
 *   - The surface grows per release and is versioned with the library: jllama_api_version() is
 *     the net.ladenthin:llama version this library was built as (x.y.z or x.y.z-SNAPSHOT); a
 *     function present in version x.y.z stays, with its semantics, in every later x.y.*.
 */

#ifndef JLLAMA_API_H
#define JLLAMA_API_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* On Windows every toolchain exports by dllexport, MinGW included: GNU ld exports every symbol
 * only while none is marked, and the JNI entry points are (JNIEXPORT), so a visibility attribute
 * left the C API unexported there. */
#if defined(_WIN32)
#if defined(JLLAMA_BUILD)
#define JLLAMA_API __declspec(dllexport)
#else
#define JLLAMA_API __declspec(dllimport)
#endif
#elif defined(__GNUC__) || defined(__clang__)
#define JLLAMA_API __attribute__((visibility("default")))
#else
#define JLLAMA_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/** A loaded model with its inference loop; opaque. */
typedef struct jllama_model jllama_model;

/** The outcome of every call. */
typedef enum jllama_status {
    /** Done. */
    JLLAMA_STATUS_OK = 0,
    /** A server-side failure (a model that does not load, a failed task, ...): jllama_last_error(). */
    JLLAMA_STATUS_ERROR = 1,
    /** The request is the caller's fault: what llama.cpp's HTTP server answers with 400. */
    JLLAMA_STATUS_INVALID_REQUEST = 2,
    /**
     * An argument the call cannot take, whatever the model: a null handle or out-parameter where one
     * is required, an argv without a program name, an unknown slot action, an RPC port outside
     * 1..65535, a struct_size of no version of this header, a quantization target out of range.
     */
    JLLAMA_STATUS_INVALID_ARGUMENT = 3,
    /**
     * The model is being stopped (jllama_model_interrupt, jllama_model_free): a wait in flight was cut
     * short, or the call was refused before it began -- every call on the handle after the interrupt,
     * including one that would have woken a sleeping model. A receive also returns it when another
     * thread released its task (jllama_task_release) while it waited.
     */
    JLLAMA_STATUS_INTERRUPTED = 4
} jllama_status;

/** Log levels, the values of ggml_log_level (so a level can be passed on to ggml's own callback). */
typedef enum jllama_log_level {
    JLLAMA_LOG_LEVEL_NONE = 0,
    JLLAMA_LOG_LEVEL_DEBUG = 1,
    JLLAMA_LOG_LEVEL_INFO = 2,
    JLLAMA_LOG_LEVEL_WARN = 3,
    JLLAMA_LOG_LEVEL_ERROR = 4,
    /** A continuation of the previous line. */
    JLLAMA_LOG_LEVEL_CONT = 5
} jllama_log_level;

/**
 * Load progress, 0.0 to 1.0, called on the loading thread; return false to abort the load (the
 * load then fails with JLLAMA_STATUS_ERROR). It reports the model's weights only: a multimodal
 * projector and a draft model load after them without it, and a reload after the idle sleep does
 * not call it again. The loading thread runs under the "C" numeric locale (the library reads and
 * writes numbers with a decimal point), so a callback that formats a number with the C library gets a
 * point whatever the host's locale is; the imatrix run calls it the same way.
 */
typedef bool (*jllama_load_progress_fn)(float progress, void *user_data);

/**
 * A log line: `level` is a jllama_log_level, `text` the formatted message (no prefix, no
 * timestamp, no colours; the final newline included where the source wrote one). Called on the
 * logger's own worker thread, never on the thread that logged. That thread drains every line, so a
 * callback must not stop it or log more than it can hold: jllama_set_log_callback, the model loads,
 * the quantizer, imatrix, trainer and TTS loads, the embedded and RPC servers answer
 * JLLAMA_STATUS_ERROR when called from a callback, and jllama_model_free frees the model on a thread
 * of its own (it closes the model's log file, which stops the logger) and returns at once.
 */
typedef void (*jllama_log_fn)(int level, const char *text, void *user_data);

/** The net.ladenthin:llama version this library was built as, e.g. "6.0.0" (static string). */
JLLAMA_API const char *jllama_api_version(void);

/** The llama.cpp build inside, "b<number>-<commit>" (static string), as LlamaModel.getLlamaCppBuildInfo(). */
JLLAMA_API const char *jllama_build_info(void);

/**
 * What this project's build wrote next to the library as jllama-build.txt, compiled into it: key=value lines
 * with LF endings (llama.cpp, llama.cpp.commit, backend, kind, classifier, jllama.version, jllama.commit,
 * patches, patches.sha256, compiler, toolkit), as LlamaModel.getJllamaBuildInfo() reads them -- without
 * `signed`, which the signing after the build decides. For a library loaded without its directory: Android
 * loads it by soname, and a natives directory a host put together may lack the file (static string).
 */
JLLAMA_API const char *jllama_build_record(void);

/** The message of the last failed call on this thread, or "" (thread-local; do not free). */
JLLAMA_API const char *jllama_last_error(void);

/** Releases a string the library returned through an out-parameter; null is ignored. */
JLLAMA_API void jllama_string_free(char *s);

/**
 * Loads a model from llama-server's command line: argv[0] is a program name (any), the rest the
 * flags llama-server accepts (`-m <gguf>`, `-c`, `-ngl`, ...; `--vocab-only` loads the tokenizer
 * only). `progress` may be null. On JLLAMA_STATUS_OK, *out holds the handle. A vocab-only model
 * answers jllama_model_meta, jllama_tokenize, jllama_tokenize_json, jllama_tokenize_request,
 * jllama_detokenize and jllama_detokenize_json; every other call on it is JLLAMA_STATUS_ERROR with "<function> is not
 * available in vocab-only mode ..." as jllama_last_error().
 */
JLLAMA_API jllama_status jllama_model_load(int argc, const char *const *argv, jllama_load_progress_fn progress,
                                           void *progress_user_data, jllama_model **out);

/** What a video decoder reports about a stream it opened. */
typedef struct jllama_video_info {
    unsigned int width; /* as displayed: rotation and pixel aspect ratio applied */
    unsigned int height;
    float fps;      /* of the source; must be > 0 */
    int n_frames;   /* -1 if unknown */
    float duration; /* in seconds, -1 if unknown */
} jllama_video_info;

/**
 * A video decoder of the application, for jllama_model_load_video. Without one a video in a
 * request is decoded by the `ffmpeg` / `ffprobe` programs found on PATH (or in `--video-ffmpeg-dir`),
 * which a desktop build runs as child processes and an Android build cannot. The functions are
 * called in this order: open, start, read_audio, read_frame..., close -- on the thread that made the
 * request, which reads the media before the model's inference thread gets the request, as
 * llama-server's routes read them; a request to an attached server on the thread of its HTTP route.
 * One state is used by one thread; open may be called while another state is still open, also from
 * another thread.
 */
typedef struct jllama_video_decoder {
    /**
     * sizeof(jllama_video_decoder) of the header the caller was compiled with. The library reads no
     * byte beyond it, so a field appended later reaches only a caller that knows it; a size that does
     * not cover the fields of this first version is JLLAMA_STATUS_INVALID_ARGUMENT, and then not even
     * `release` is called (the library cannot know where it lies).
     */
    size_t struct_size;
    /**
     * Opens a video: `data` holds `size` bytes of the file as the request carried it (valid during
     * the call only); `path` is null today. Fills *info and returns the state the other functions
     * get, or null when these bytes are no video this decoder reads -- the request is then refused.
     */
    void *(*open)(void *user_data, const char *path, const unsigned char *data, size_t size, jllama_video_info *info);
    /**
     * Optional (may be null). Called once with the frame size read_frame will be asked for and the
     * frame rate the model wants (0: every frame). A decoder that resamples to `fps` itself sets
     * *fps_picked; otherwise the library picks frames by index and skips the others. False fails
     * the request.
     */
    bool (*start)(void *state, unsigned int width, unsigned int height, float fps, bool *fps_picked);
    /**
     * The next frame in presentation order as RGB24 (3 bytes per pixel, rows top to bottom, no
     * padding), scaled to width x height, written to `rgb`; a null `rgb` skips the frame. Returns
     * false at the end of the stream or on an error.
     */
    bool (*read_frame)(void *state, unsigned char *rgb, unsigned int width, unsigned int height);
    /**
     * Optional (may be null). The soundtrack as mono 32-bit float PCM at `sample_rate`, starting at
     * the first video frame; the samples stay valid until the next call on this state. Null when
     * there is none. Only a model that hears a video's soundtrack asks for it.
     */
    const float *(*read_audio)(void *state, int sample_rate, size_t *n_samples);
    /** Releases a state open returned. */
    void (*close)(void *state);
    /**
     * Optional (may be null). Called exactly once with `user_data` when the library no longer uses
     * the decoder: from jllama_model_free, or from jllama_model_load_video itself when the load fails.
     */
    void (*release)(void *user_data);
    void *user_data;
} jllama_video_decoder;

/**
 * jllama_model_load with a video decoder of the application: a model loaded with a vision projector
 * (`--mmproj`) then takes video (`modalities.video` of jllama_model_meta) through `decoder` instead
 * of ffmpeg -- an `input_video` / `video_url` part of a chat message, or a video among the
 * `multimodal_data` of a raw prompt. The struct is copied, as far as its `struct_size` reaches; its
 * functions and `user_data` are used until `release` is called. `open`, `read_frame` and `close` are
 * required (JLLAMA_STATUS_INVALID_REQUEST without them). A null `decoder` is jllama_model_load.
 */
JLLAMA_API jllama_status jllama_model_load_video(int argc, const char *const *argv, jllama_load_progress_fn progress,
                                                 void *progress_user_data, const jllama_video_decoder *decoder,
                                                 jllama_model **out);

/**
 * Frees a model: cancels its streaming tasks, waits for the calls in flight on it, stops its
 * inference loop and releases the weights. Null is ignored. It returns nothing: a failure of the
 * platform's threads or mutexes while it frees leaves its message in jllama_last_error(), which a
 * caller that cares clears with a successful call before. Called from the log callback, it frees on a
 * thread of its own and returns at once.
 */
JLLAMA_API void jllama_model_free(jllama_model *model);

/**
 * The first half of jllama_model_free, which it runs itself: cancels the model's streaming tasks and
 * makes every call that waits for its inference loop -- in flight or later -- return within about a
 * second with JLLAMA_STATUS_INTERRUPTED, unless its answer arrives first -- a stream's receive
 * included, and a stream asked for afterwards is refused with it; calls that do not wait (metadata,
 * tokenization) still answer. Nothing is released, and there is no way back: the model must still be
 * freed. For a host whose own lock keeps a call from reaching a freed handle and therefore waits for
 * the calls in flight before it frees (llama-ffm): interrupt first, so that the wait ends. Null is
 * ignored.
 */
JLLAMA_API void jllama_model_interrupt(jllama_model *model);

/**
 * An OpenAI chat completion, blocking: `request_json` is the request body
 * (`{"messages":[...], "max_tokens": ..., ...}`), *response_json the chat.completion object
 * (jllama_string_free). JLLAMA_STATUS_INVALID_REQUEST for a body the server refuses, including
 * "n" > 1: a request takes one completion (send separate requests).
 */
JLLAMA_API jllama_status jllama_chat_completions(jllama_model *model, const char *request_json, char **response_json);

/**
 * A transcription of an audio clip (WAV, MP3 or FLAC bytes), blocking: upstream's /v1/audio/transcriptions
 * without HTTP. `request_json` (null for none) is the route's form fields as a JSON object -- `language`,
 * `prompt` (context such as names), `response_format` (only "json"), `temperature`, `max_tokens` and any chat
 * field; numbers may be JSON numbers or strings. The model's template decides the prompt (its ASR preset).
 * *response_json is {"type": "transcript.text.done", "text": ..., "usage": {...}} (jllama_string_free).
 * JLLAMA_STATUS_ERROR for a model without audio input; JLLAMA_STATUS_INVALID_REQUEST for a request the route
 * refuses, and for empty audio.
 */
JLLAMA_API jllama_status jllama_transcriptions(jllama_model *model, const unsigned char *audio, size_t audio_len,
                                               const char *request_json, char **response_json);

/**
 * The same transcription streamed, as upstream's route streams it with "stream": true: returns the task id in
 * *task_id (-1 on a failure). Receive with jllama_chat_completions_stream_receive until it reports stop: the
 * envelope's "data" is an array of {"type": "transcript.text.delta", "delta": ...} events (empty for a result that
 * adds no text, e.g. reasoning) and, last, the {"type": "transcript.text.done", ...} object jllama_transcriptions
 * answers. A task not received to its end is released with jllama_task_release. The refusals are
 * jllama_transcriptions'.
 */
JLLAMA_API jllama_status jllama_transcriptions_stream_request(jllama_model *model, const unsigned char *audio,
                                                              size_t audio_len, const char *request_json, int *task_id);

/**
 * Starts a streaming OpenAI chat completion (chat.completion.chunk deltas, whatever the body's
 * `"stream"` says) and returns its task id in *task_id (-1 when the call fails, as for
 * every function below that returns a task id; ids start at 0). Receive with
 * jllama_chat_completions_stream_receive until it reports stop; a task not received to its end is
 * released with jllama_task_release. "n" > 1 is JLLAMA_STATUS_INVALID_REQUEST, as for
 * jllama_chat_completions.
 */
JLLAMA_API jllama_status jllama_chat_completions_stream_request(jllama_model *model, const char *request_json,
                                                                int *task_id);

/**
 * The next event of a streaming task (a chat one, or one from jllama_completions_oai_stream_request),
 * blocking until one is available: *envelope_json is `{"data": <array of chunks>, "stop": <bool>}`
 * (jllama_string_free), *stop is the same flag. A chat task's array may be empty (a token that adds
 * nothing to the message yet, such as the first byte of a character of several); its first array
 * opens the assistant message, its last carries finish_reason and usage. After stop the task is
 * released. JLLAMA_STATUS_ERROR with "Task not found" for an unknown or already released id. A task
 * is received on one thread at a time: a receive of a task another thread is receiving is
 * JLLAMA_STATUS_ERROR.
 */
JLLAMA_API jllama_status jllama_chat_completions_stream_receive(jllama_model *model, int task_id, char **envelope_json,
                                                                bool *stop);

/**
 * Cancels or releases a streaming task; an unknown id is ignored. Called while another thread receives
 * the task, it ends that receive with JLLAMA_STATUS_INTERRUPTED at the receive's next poll of the result
 * queue (about a second), also before the task's first result -- a task queued for a slot, a long prompt
 * being evaluated. A host cancels a stream whose client went away this way.
 */
JLLAMA_API jllama_status jllama_task_release(jllama_model *model, int task_id);

/**
 * Routes every log line of the library (llama.cpp, ggml, the server) to `callback` instead of the
 * console; null restores the console and first flushes the lines queued for the previous callback
 * (synchronously, so a callback's user_data may be released after this returns). Process-wide.
 */
JLLAMA_API jllama_status jllama_set_log_callback(jllama_log_fn callback, void *user_data);

/**
 * Whether ggml's CPU backend runs the expert matmuls of a MoE model over repacked weights batched --
 * each expert's tokens through one gemm, the work handed out dynamically across the threads (true,
 * the default) -- or as upstream llama.cpp does, one gemv per token over a static split of the rows
 * (false); llama/patches/0022. Process-wide, from the next graph computed on; the environment
 * variable GGML_CPU_REPACK_MMID_BATCHED set to 0, false, off or no (in any case) makes false the
 * initial value, any other value leaves it true. It needs the CPU backend, whose module a
 * GGML_BACKEND_DL build loads here when no call has loaded it yet (as every function of this header
 * that needs a backend does); JLLAMA_STATUS_ERROR when no CPU backend can be found next to the
 * library.
 */
JLLAMA_API jllama_status jllama_set_cpu_moe_batched(bool batched);

/** Reads the switch of jllama_set_cpu_moe_batched into `*batched`. */
JLLAMA_API jllama_status jllama_get_cpu_moe_batched(bool *batched);

/* ------------------------------------------------------------------------------------------------
 * The rest of LlamaModel. Request and response bodies are the ones llama.cpp's HTTP server reads
 * and writes for the route of the same name; every out-string is released with jllama_string_free,
 * every out-array with the free function named next to it.
 * ---------------------------------------------------------------------------------------------- */

/** Releases a float array the library returned (jllama_embed); null is ignored. */
JLLAMA_API void jllama_floats_free(float *values);

/** Releases a token array the library returned (jllama_tokenize); null is ignored. */
JLLAMA_API void jllama_tokens_free(int *tokens);

/**
 * The model's metadata object (LlamaModel.getModelMeta()): vocab type and size, context length,
 * embedding size (`n_embd`) and the width of an embedding row (`n_embd_out`: n_embd, or the output of
 * a dense projection after the pooling), parameter count, file size, modalities, name, architecture,
 * chat template, the special tokens and the full GGUF key/value map.
 */
JLLAMA_API jllama_status jllama_model_meta(jllama_model *model, char **response_json);

/**
 * A raw completion (llama.cpp's /completion body: `{"prompt": ..., "n_predict": ..., ...}`),
 * blocking; *response_json is the result object. A request takes one prompt and one completion:
 * several prompts or "n" > 1 are JLLAMA_STATUS_INVALID_REQUEST (send separate requests). A body with
 * `input_prefix`/`input_suffix` is an infill one, prepared as for jllama_infill (both fields required,
 * JLLAMA_STATUS_ERROR when the model has no FIM tokens). One with `messages` completes the prompt the
 * chat template renders from them (as jllama_apply_template), stopping also at the stop strings the
 * template adds of its own, as the chat paths do; a template with thinking tags gives
 * `reasoning_budget_tokens` its tags and the generation prompt, as the chat paths do (without tags the
 * budget has nothing to act on, there as here), and the tokens the template preserves (its thinking
 * tags, say) are rendered as text even where the vocabulary holds them as special tokens, beside the
 * request's own `preserved_tokens`. A body without `messages` names the budget's tags itself
 * (`reasoning_budget_start_tag`, `reasoning_budget_end_tags`); without `reasoning_budget_message`
 * the server's default message is forced before the end tag, as on the chat paths. A non-empty `prompt`, the infill
 * fields or a chat field this path cannot apply (`response_format`, `tools`, `tool_choice`, `parallel_tool_calls`,
 * `top_logprobs`, `thinking_budget_tokens`) beside them are JLLAMA_STATUS_INVALID_REQUEST, the
 * message naming the field: send those as a chat completion.
 */
JLLAMA_API jllama_status jllama_completions(jllama_model *model, const char *request_json, char **response_json);

/**
 * An OpenAI /v1/completions request, blocking; *response_json the text_completion object. One prompt
 * and one choice, as for jllama_completions. `suffix`, `best_of` other than 1 and `echo` true are
 * JLLAMA_STATUS_INVALID_REQUEST, as llama.cpp's own parser of this shape refuses them
 * (oaicompat_completion_params_parse); llama-server's /v1/completions route -- and a NativeServer's --
 * no longer calls that parser since b7090 (#17216) and ignores them.
 */
JLLAMA_API jllama_status jllama_completions_oai(jllama_model *model, const char *request_json, char **response_json);

/**
 * Starts a streaming OpenAI /v1/completions request (the body as for jllama_completions_oai) and
 * returns its task id in *task_id. Receive with jllama_chat_completions_stream_receive, whose
 * envelopes then carry text_completion chunks, the last with usage; release an unfinished task with
 * jllama_task_release. One prompt and one choice, as for jllama_completions.
 */
JLLAMA_API jllama_status jllama_completions_oai_stream_request(jllama_model *model, const char *request_json,
                                                               int *task_id);

/**
 * A fill-in-the-middle request (`input_prefix`, `input_suffix`, optional `input_extra` and
 * `prompt`), blocking. JLLAMA_STATUS_ERROR when the model has no FIM tokens; "n" > 1 is
 * JLLAMA_STATUS_INVALID_REQUEST, as for jllama_completions.
 */
JLLAMA_API jllama_status jllama_infill(jllama_model *model, const char *request_json, char **response_json);

/**
 * Starts a raw completion and returns its task id, without waiting for it: it streams when the body's
 * `"stream"` is true, and otherwise its one result holds the whole answer (receive once). An infill
 * one when the body carries `input_prefix`/`input_suffix`, a templated one when it carries
 * `messages`, both prepared as for jllama_completions; receive with jllama_completions_stream_receive.
 * One prompt and one completion, as for jllama_completions.
 */
JLLAMA_API jllama_status jllama_completions_stream_request(jllama_model *model, const char *request_json, int *task_id);

/**
 * Starts a streaming chat completion whose results are llama.cpp's raw result objects (the chat
 * template applied, no OpenAI chunk formatting); receive with jllama_completions_stream_receive.
 * "n" > 1 is JLLAMA_STATUS_INVALID_REQUEST, as for jllama_chat_completions.
 */
JLLAMA_API jllama_status jllama_chat_completions_request(jllama_model *model, const char *request_json, int *task_id);

/**
 * The next result of a raw streaming task, blocking until one is available: the result object
 * with a `"stop"` key added; *stop is the same flag, after which the task is released.
 * JLLAMA_STATUS_ERROR with "Task not found" for an unknown or already released id, and for a task
 * another thread is receiving (one thread at a time).
 */
JLLAMA_API jllama_status jllama_completions_stream_receive(jllama_model *model, int task_id, char **response_json,
                                                           bool *stop);

/** The chat template applied to an OpenAI chat body (`{"messages": [...]}`): the prompt text. */
JLLAMA_API jllama_status jllama_apply_template(jllama_model *model, const char *request_json, char **prompt);

/**
 * The embedding of one prompt (a model loaded with `--embedding`): *values holds *count floats
 * (jllama_floats_free). A model loaded with `--pooling none` has one vector per token, of which this
 * is the first; jllama_embeddings answers all of them.
 */
JLLAMA_API jllama_status jllama_embed(jllama_model *model, const char *prompt, float **values, size_t *count);

/**
 * An /embeddings request (`{"content": ...}` or `{"input": ...}`), blocking; with oai_compat the
 * OpenAI /v1/embeddings response shape (`encoding_format` honoured), else the raw result array. An
 * input is a string, token ids, a raw multimodal prompt object or typed content
 * (`{"content": [{"type": "text" | "image_url" | "input_audio" | "input_video", ...}]}`), as for
 * llama-server; media need the model's projector (`--mmproj`). `pool_groups` (llama.cpp b13699)
 * answers one pooled row per group of `[start, end)` ranges of the one text input, in tokens or, with
 * `"pool_unit": "byte"`, in bytes: mean, cls or last pooling, at most 64 pieces, oai_compat false.
 */
JLLAMA_API jllama_status jllama_embeddings(jllama_model *model, const char *request_json, bool oai_compat,
                                           char **response_json);

/**
 * Reranks `n_documents` documents against `query` (a model loaded with `--reranking`); the result
 * array, one entry per document with `document` (its text), `index` (its position in `documents`),
 * `score` and `tokens_evaluated` (the tokens the model evaluated for it, 0 if not reported; an
 * OpenAI-shaped `usage` sums them).
 */
JLLAMA_API jllama_status jllama_rerank(jllama_model *model, const char *query, int n_documents,
                                       const char *const *documents, char **response_json);

/** Tokenises `text`: *tokens holds *count ids (jllama_tokens_free). */
JLLAMA_API jllama_status jllama_tokenize(jllama_model *model, const char *text, bool add_special, int **tokens,
                                         size_t *count);

/** The /tokenize response for `text` (`{"tokens": [...]}`, ids or `{id, piece}` objects). */
JLLAMA_API jllama_status jllama_tokenize_json(jllama_model *model, const char *text, bool add_special, bool with_pieces,
                                              char **response_json);

/**
 * The /tokenize response for the body of llama-server's POST /tokenize: `content` (a string, or an
 * array of strings and token ids), `add_special` (default false), `parse_special` (default true: the
 * text of a control token is that token, as jllama_tokenize and jllama_tokenize_json read it; false
 * tokenizes untrusted text as text) and `with_pieces` (default false). No `content` is no tokens. A
 * body that is no JSON object or content of another shape is JLLAMA_STATUS_INVALID_REQUEST.
 */
JLLAMA_API jllama_status jllama_tokenize_request(jllama_model *model, const char *request_json, char **response_json);

/**
 * Detokenises `count` ids: *text holds the UTF-8 bytes with *length (jllama_string_free; the bytes
 * may include NUL, which is why the length is returned).
 */
JLLAMA_API jllama_status jllama_detokenize(jllama_model *model, const int *tokens, size_t count, char **text,
                                           size_t *length);

/** The /detokenize response for `count` ids (`{"content": "..."}`). */
JLLAMA_API jllama_status jllama_detokenize_json(jllama_model *model, const int *tokens, size_t count,
                                                char **response_json);

/** The server metrics object (LlamaModel.getMetrics()): the counters plus the `slots` array. */
JLLAMA_API jllama_status jllama_metrics(jllama_model *model, char **response_json);

typedef enum jllama_slot_op {
    /** Saves a slot's KV cache to the file `filename` inside the `--slot-save-path` directory. */
    JLLAMA_SLOT_SAVE = 1,
    /** Restores a slot's KV cache from the file `filename` inside the `--slot-save-path` directory. */
    JLLAMA_SLOT_RESTORE = 2,
    /** Erases a slot's KV cache (`filename` ignored; needs no `--slot-save-path`). */
    JLLAMA_SLOT_ERASE = 3
} jllama_slot_op;

/**
 * A slot save/restore/erase; *response_json is the server's result object. As upstream's
 * `POST /slots/:id?action=save|restore`, `filename` is a file name, not a path: one with a directory
 * part (`/` or `\`), with `..`, or an empty one is JLLAMA_STATUS_INVALID_REQUEST, and saving or
 * restoring on a model loaded without `--slot-save-path` is JLLAMA_STATUS_ERROR. A `slot_id`
 * that is negative or not below the slot count (`--parallel`) is JLLAMA_STATUS_INVALID_REQUEST, as
 * upstream's slots route answers it. A file the restore refuses (no slot
 * file, one of a model of another shape, vocabulary or longer context, cut, saved under a LoRA adapter
 * this model has not loaded) is JLLAMA_STATUS_INVALID_REQUEST and leaves the slot empty. A slot file
 * names no model: one of another model of the same shape is restored, and its state is then wrong for
 * this one, so a slot directory belongs to one model.
 */
JLLAMA_API jllama_status jllama_slot_action(jllama_model *model, jllama_slot_op action, int slot_id,
                                            const char *filename, char **response_json);

/** The LoRA adapters of the model (the GET /lora-adapters array). */
JLLAMA_API jllama_status jllama_lora_adapters(jllama_model *model, char **response_json);

/**
 * Sets the LoRA adapter scales from a JSON array of `{"id": n, "scale": f}` (an adapter the array does
 * not name gets scale 0, as upstream's POST /lora-adapters); *response_json is `{"success": true}`,
 * and jllama_lora_adapters() reads the scales back.
 */
JLLAMA_API jllama_status jllama_set_lora_adapters(jllama_model *model, const char *adapters_json, char **response_json);

/**
 * Runtime tuning from a JSON object with any of `n_threads`, `n_threads_batch` (positive
 * integers) and `slot_prompt_similarity` (0.0 to 1.0).
 */
JLLAMA_API jllama_status jllama_configure(jllama_model *model, const char *config_json);

/** A /v1/systemone request (a decision model); *response_json is the handler's answer body. */
JLLAMA_API jllama_status jllama_systemone(jllama_model *model, const char *request_json, char **response_json);

/**
 * A JSON schema converted to a GBNF grammar (needs no model), as the raw path's `json_schema` is: `{}` and
 * `true` admit any JSON value, `false` is refused. A chat request reads an empty schema and `true` as any
 * object instead (upstream's reading on that path).
 */
JLLAMA_API jllama_status jllama_json_schema_to_grammar(const char *schema_json, char **grammar);

/**
 * Quantises a GGUF file to `ftype` (a llama_ftype value) with `nthread` threads (0 = all);
 * `allow_requantize` permits a non-f32/f16 input. Needs no model; initialises the backend.
 *
 * The files the library writes for its caller -- a quantized model here and in the two functions
 * below, an importance matrix (jllama_imatrix(), jllama_imatrix_merge()), a trained model
 * (jllama_finetune()) -- are written under a name of their own next to the output and renamed over
 * it once they are whole: a run that fails leaves no partial file and keeps a file of that name that
 * was there before. A symbolic link as the output is written through (the file it names is
 * replaced, the link stays), the replaced file keeps its permission bits, and an output that is no
 * regular file (/dev/null) is written in place. An output that is the same file as one the run reads
 * (the input model, the importance matrix, the calibration text, the training corpus) is refused.
 */
JLLAMA_API jllama_status jllama_quantize(const char *input_path, const char *output_path, int ftype, int nthread,
                                         bool allow_requantize);

/**
 * jllama_quantize() with an importance matrix: `imatrix_path` names the file llama-imatrix wrote
 * for this model (GGUF or the legacy format), null or "" for none. The file types IQ2_XXS (19),
 * IQ2_XS (20), Q2_K_S (21), IQ3_XS (22), IQ3_XXS (23), IQ1_S (24), IQ2_S (28), IQ2_M (29) and
 * IQ1_M (31) cannot be written
 * without one; the output records the file under quantize.imatrix.*, as llama-quantize does.
 */
JLLAMA_API jllama_status jllama_quantize_imatrix(const char *input_path, const char *output_path, int ftype,
                                                 int nthread, bool allow_requantize, const char *imatrix_path);

/**
 * Quantises a GGUF file to a target instead of a file type (llama.cpp b12669): `target_bpw` the
 * average bits per weight (above 0, at most 16), or `target_size` the file size in bytes (above 0);
 * the other one is negative. llama.cpp then picks the type of every tensor so that the file reaches
 * the target at the lowest error it estimates from the importance matrix at `imatrix_path`, which is
 * required, and the output names the file type llama-quantize starts from (the first one whose bits
 * per weight are not below the target, F16 for a size). The search runs on the CPU and takes longer
 * than a quantization to a file type. A target that is refused is JLLAMA_STATUS_INVALID_ARGUMENT
 * with the reason; a target the tensors of a fixed type leave no room for fails the quantization.
 */
JLLAMA_API jllama_status jllama_quantize_target(const char *input_path, const char *output_path, int nthread,
                                                bool allow_requantize, const char *imatrix_path, double target_bpw,
                                                int64_t target_size);

/**
 * jllama_quantize_imatrix() with a report and a way to stop it: `progress` (may be null) is called on
 * the calling thread, first with 0, then at least every 100 ms with the fraction of the input's tensors
 * the quantizer has started, and with 1 once the file is complete, before it replaces the output. It
 * returning false stops the run -- llama.cpp checks before every tensor -- which then answers
 * JLLAMA_STATUS_INTERRUPTED, leaves no file and keeps the output that was there before. The
 * quantization itself runs on a thread of its own meanwhile.
 */
JLLAMA_API jllama_status jllama_quantize_watched(const char *input_path, const char *output_path, int ftype,
                                                 int nthread, bool allow_requantize, const char *imatrix_path,
                                                 jllama_load_progress_fn progress, void *progress_user_data);

/**
 * jllama_quantize_target() with the report of jllama_quantize_watched(). While llama.cpp searches the
 * types of the tensors, which takes most of the run, the fraction stays at 0 and the callback is still
 * called every 100 ms; returning false stops the search too.
 */
JLLAMA_API jllama_status jllama_quantize_target_watched(const char *input_path, const char *output_path, int nthread,
                                                        bool allow_requantize, const char *imatrix_path,
                                                        double target_bpw, int64_t target_size,
                                                        jllama_load_progress_fn progress, void *progress_user_data);

/**
 * Computes the importance matrix jllama_quantize_imatrix() takes, as llama-imatrix does: the model at
 * `model_path` (best the unquantized one) reads the calibration text of the file `text_path` in
 * chunks of `chunk_size` tokens (0 = 512; at least 16), at most `max_chunks` of them (0 = all whole
 * chunks), and the result is written to `output_path` as GGUF, with the squared and the plain column
 * sums of the activations (`.in_sum2`, `.in_sum`) as llama-imatrix writes them. `nthread` <= 0 takes
 * the physical cores, as llama-imatrix does; `n_gpu_layers` the layers to offload. `progress` (may be null) is called
 * on the calling thread after every chunk with the fraction done; returning false cancels the run, which is then an
 * error with nothing written. `*n_chunks` (may be null) receives the number of chunks used. Needs no loaded model;
 * loads its own and frees it.
 */
JLLAMA_API jllama_status jllama_imatrix(const char *model_path, const char *text_path, const char *output_path,
                                        int chunk_size, int max_chunks, int nthread, int n_gpu_layers,
                                        jllama_load_progress_fn progress, void *progress_user_data, int *n_chunks);

/**
 * Adds up `n_inputs` importance matrices of one model, computed over different texts, into the one
 * at `output_path`, as llama-imatrix does with several --in-file and no text. The inputs are GGUF or
 * the legacy binary format; they must come from the same model and the same chunk size (a legacy
 * file records none and takes that of the others, 512 without any). The result is GGUF, or with
 * `legacy_format` the legacy binary format -- so one input converts a file between the two. The
 * activation sums (`.in_sum`) add up as long as every input carries them; the legacy format has none.
 * `*n_chunks` (may be null) receives the number of chunks the result stands for. Since 6.1.0.
 */
JLLAMA_API jllama_status jllama_imatrix_merge(const char *const *input_paths, size_t n_inputs, const char *output_path,
                                              bool legacy_format, int *n_chunks);

/* ------------------------------------------------------------------------------------------------
 * The embedded HTTP server (NativeServer): upstream's full llama-server, WebUI included, on a
 * worker thread inside this library. Not available on Android (server.cpp does not build there);
 * these functions are absent from the Android library. ONE server per process: a start while another
 * server runs (classic or attached) is JLLAMA_STATUS_ERROR; a server that returned (stopped, or its
 * model failed to load) gives the slot back. The server sets the "C" numeric locale for the process.
 * ---------------------------------------------------------------------------------------------- */

/** A running embedded server; opaque. */
typedef struct jllama_server jllama_server;

/**
 * Starts the server from llama-server's command line (argv[0] is a program name, any; the rest
 * every llama-server flag, including router mode with `--models-dir`). It loads its own model and
 * returns once the server listens -- the HTTP server binds before the model downloads and loads -- or
 * fails with JLLAMA_STATUS_ERROR naming the address it could not listen on (a port another program
 * holds); a model that fails to load later ends the worker, which jllama_server_is_running reports. A
 * worker a router started in a role that never listens (LLAMA_SERVER_CHILD_ROLE download or measure: it
 * reports to the router on stdout) returns once it runs, and jllama_server_exit_code is the role's result.
 * The requests of llama-server's command line (--help, --version, --list-devices, ...) print and end the
 * process there, so they are refused (JLLAMA_STATUS_ERROR) -- unless argv[1] is "--jllama-command-line": a
 * program that IS the server's command line (NativeServer.main) asks with it for llama-server's behaviour, and
 * the argument is taken out before the parse.
 */
JLLAMA_API jllama_status jllama_server_start(int argc, const char *const *argv, jllama_server **out);

/**
 * Starts the HTTP frontend over an already-loaded model (attach mode): one copy of the weights,
 * the model's own inference loop serves the routes; the argv configures the HTTP side (`--host`,
 * `--port`, `--api-key`, ...). The server holds the model until it is stopped: stop the server
 * before freeing the model. JLLAMA_STATUS_ERROR for a vocab-only model.
 */
JLLAMA_API jllama_status jllama_server_start_attached(jllama_model *model, int argc, const char *const *argv,
                                                      jllama_server **out);

/**
 * Stops the server (blocks until its worker returned) and releases the handle; null is ignored. Call
 * it once per handle, from one thread: the handle is gone when it returns, so a second or concurrent
 * call is a use after free.
 */
JLLAMA_API jllama_status jllama_server_stop(jllama_server *server);

/** True while the server's worker runs; false for null and after it returned on its own. */
JLLAMA_API bool jllama_server_is_running(const jllama_server *server);

/**
 * Where the server listens, as a JSON array of strings in *addresses_json (jllama_string_free), one per
 * address of --host, as llama-server prints them: "http://<host>:<port>" ("https://" behind TLS) or
 * "unix://<path>"; a server bound to 127.0.0.1 or ::1 names itself "localhost" when that name resolves to
 * its address (since b13406). A server started with --port 0 lists the port the system picked. Known from the start
 * on (jllama_server_start returns once the server listens) and unchanged after; a null server or out
 * is JLLAMA_STATUS_INVALID_ARGUMENT.
 */
JLLAMA_API jllama_status jllama_server_listening_addresses(const jllama_server *server, char **addresses_json);

/**
 * What the server's worker returned once it has (llama-server's exit code: 0 for a stop, non-zero when
 * it failed -- a model that does not load, a port it cannot bind); -1 while it runs and for null.
 */
JLLAMA_API int jllama_server_exit_code(const jllama_server *server);

/**
 * The command router mode spawns its model workers with (patches/0008): its tokens replace the
 * router's own binary path, the router's worker arguments follow. Each token is passed as it is,
 * spaces included (a JDK under "Program Files"); argc 0 clears it. Kept in the library under a lock,
 * not in the environment, and process-wide; a router reads it when it spawns a worker. A negative
 * argc, no array for a positive argc, or a null or empty token is JLLAMA_STATUS_INVALID_ARGUMENT.
 */
JLLAMA_API jllama_status jllama_server_set_worker_argv(int argc, const char *const *argv);

/**
 * jllama_server_set_worker_argv with the tokens of `command` split at whitespace, e.g. `java -cp
 * app.jar net.ladenthin.llama.server.NativeServer`; "" clears it. A token cannot contain a space here.
 */
JLLAMA_API jllama_status jllama_server_set_worker_command(const char *command);

/* ------------------------------------------------------------------------------------------------
 * The RPC server (RpcServer): this process's devices served to llama.cpp RPC clients, ggml's own
 * loop (patches/0015 makes it stoppable). ONE server per process; no authentication, no
 * encryption -- bind to loopback unless you mean it.
 * ---------------------------------------------------------------------------------------------- */

/** Releases an array of strings the library returned (jllama_rpc_server_devices); null is ignored. */
JLLAMA_API void jllama_strings_free(char **strings, size_t count);

/**
 * Serves `devices` (comma-separated device names such as "CPU" or "CUDA0"; "" = every accelerator,
 * else the CPU, never an RPC device) on host:port, blocking until jllama_rpc_server_stop() is
 * called from another thread -- or returning at once with JLLAMA_STATUS_ERROR when the server never
 * listened (the socket cannot be bound, an address that is no address of this machine). `host` is a
 * dotted IPv4 literal of four decimal parts (a host name is refused), `port` 0..65535 (0: a port the
 * system picks, which jllama_rpc_server_port() names once the server listens), `threads`
 * the CPU threads of a served CPU device, at least 1 (upstream's rpc-server takes half the hardware
 * threads); anything else is JLLAMA_STATUS_INVALID_ARGUMENT. `cache_dir` (may be null or "") is the
 * directory the server caches the large tensors a client uploads in, created when it does not exist
 * (JLLAMA_STATUS_ERROR when it cannot be). JLLAMA_STATUS_ERROR for an unknown device name or no
 * device to serve, and while another
 * serve runs that no stop is for (one server per process); a serve that starts while a stop ends the
 * running one (a restart) waits until that one has returned.
 */
JLLAMA_API jllama_status jllama_rpc_server_serve(const char *host, int port, int threads, const char *cache_dir,
                                                 const char *devices);

/**
 * Stops the RPC server and returns once jllama_rpc_server_serve() has returned -- also for a stop
 * that arrives before the socket is bound (device initialization), which ggml alone would lose.
 * JLLAMA_STATUS_ERROR when serve has not returned 30 s after the request. Called on the serving
 * thread itself (from a callback that runs there before the server starts), it returns at once and
 * serve returns without starting the server.
 *
 * A no-op when no serve call is in progress, and it is for the serve calls in progress when it is
 * made: one that starts while the stop still waits (a restart from another thread) is not stopped.
 * A stop issued before the serving thread has entered jllama_rpc_server_serve() is lost, so a
 * caller that stops a server that may not have come up yet repeats the stop until serve has
 * returned, the way the Java RpcServer does.
 */
JLLAMA_API jllama_status jllama_rpc_server_stop(void);

/** True while the RPC server listens. */
JLLAMA_API bool jllama_rpc_server_listening(void);

/**
 * The port the RPC server listens on -- for a serve with port 0 the one the system picked --, 0 while it does
 * not listen. A caller that serves on port 0 waits for jllama_rpc_server_listening() and reads the port here,
 * instead of probing for a free port, which another program can take before the server binds it.
 */
JLLAMA_API int jllama_rpc_server_port(void);

/**
 * The names of the devices `devices` selects (the same rule as jllama_rpc_server_serve), as
 * *count strings in *names (jllama_strings_free). JLLAMA_STATUS_ERROR for an unknown name, with
 * the available ones in the message.
 */
JLLAMA_API jllama_status jllama_rpc_server_devices(const char *devices, char ***names, size_t *count);

/* ------------------------------------------------------------------------------------------------
 * Text to speech (TextToSpeech): llama.cpp's Qwen3-TTS pipeline over a backbone GGUF and an mmproj
 * GGUF (speaker encoder, code predictor, code2wav decoder).
 * ---------------------------------------------------------------------------------------------- */

/** A loaded text-to-speech model pair; opaque. */
typedef struct jllama_tts_model jllama_tts_model;

/** Releases a byte buffer the library returned (jllama_tts_synthesize); null is ignored. */
JLLAMA_API void jllama_bytes_free(unsigned char *bytes);

/** Loads the backbone and the mmproj (`n_gpu_layers` -1 = auto, `n_threads` <= 0 = default). */
JLLAMA_API jllama_status jllama_tts_load(const char *model_path, const char *mmproj_path, int n_gpu_layers,
                                         int n_threads, jllama_tts_model **out);

/**
 * Synthesises `text` to a 16-bit WAV at the pipeline's sample rate and channel count in *wav (*length
 * bytes, jllama_bytes_free): 24 kHz mono for most pipelines; ZONOS3 and MiniMax Music 3 at 44.1 kHz,
 * YuE2 and VoxCPM2 at 48 kHz, YuE2 and MiniMax Music 3 stereo.
 * `speaker_reference_path` (a WAV to clone the voice from, see
 * jllama_tts_supports_speaker_reference) and `lang` ("english", "chinese", ...) may be null;
 * `max_frames` bounds the generation, `top_k` and `seed` the sampling. Syntheses on one handle run
 * one after another: the engine serialises them.
 */
JLLAMA_API jllama_status jllama_tts_synthesize(jllama_tts_model *tts, const char *text,
                                               const char *speaker_reference_path, const char *lang, int max_frames,
                                               int top_k, unsigned int seed, unsigned char **wav, size_t *length);

/**
 * jllama_tts_synthesize with a `voice` (may be null): a model-dependent preset, e.g. "female" or
 * "male" for LFM3-Audio. A model with a "tts" chat template (LFM3-Audio) speaks the prompt rendered
 * from it with `text`, `lang` and `voice`, the others `text` itself; for such a model `lang` is its
 * own code ("en", "de", ...) and null leaves the template's default. jllama_tts_synthesize is this
 * function with a null voice. A model with predefined voices in its projector (Pocket TTS without
 * voice cloning, llama.cpp b12061) speaks with the named one, or its first when `voice` and the
 * speaker reference are both null; an unknown name fails naming the model's voices, and a voice next
 * to a speaker reference is refused. What the request asked for and the model cannot do -- such a
 * voice, a speaker reference the pair cannot use or that cannot be read -- is
 * JLLAMA_STATUS_INVALID_REQUEST, a failed synthesis JLLAMA_STATUS_ERROR. Since 6.1.0.
 */
JLLAMA_API jllama_status jllama_tts_synthesize_voice(jllama_tts_model *tts, const char *text,
                                                     const char *speaker_reference_path, const char *lang,
                                                     const char *voice, int max_frames, int top_k, unsigned int seed,
                                                     unsigned char **wav, size_t *length);

/**
 * jllama_tts_synthesize_voice with a temperature (llama.cpp b12233): a pipeline that samples its
 * audio frames (Pocket TTS, LFM3-Audio, ZONOS3, YuE2, MiniMax Music 3, VoxCPM2) does so at
 * `temperature`, and the backbone's token sampler takes it as its last step, as upstream's /tts does;
 * 0 is greedy and a negative value the model's default (no temperature step in the backbone sampler).
 * jllama_tts_synthesize_voice is this function with -1. Since 6.1.0.
 */
JLLAMA_API jllama_status jllama_tts_synthesize_temperature(jllama_tts_model *tts, const char *text,
                                                           const char *speaker_reference_path, const char *lang,
                                                           const char *voice, int max_frames, int top_k,
                                                           unsigned int seed, float temperature, unsigned char **wav,
                                                           size_t *length);

/**
 * The options of one synthesis (jllama_tts_synthesize_options), filled by
 * jllama_tts_options_init with the values that leave every choice to the engine or the model.
 * `struct_size` is sizeof(jllama_tts_options) of the caller's header: a later version of this
 * library appends fields and reads only the bytes a caller declared, so set it through
 * jllama_tts_options_init rather than by hand. The strings may be null and are not kept after the
 * call. Since 6.1.0.
 */
typedef struct jllama_tts_options {
    size_t struct_size;                 /**< sizeof(jllama_tts_options), set by jllama_tts_options_init */
    const char *speaker_reference_path; /**< a WAV to clone the voice from, or null */
    const char *lang;                   /**< the model's language, or null for its default */
    const char *voice;                  /**< a predefined or template voice, or null */
    int max_frames;                     /**< cap on the generated frames, <= 0 = the model's own (512 for most) */
    int top_k;                          /**< top-k of the sampling, <= 0 = the engine's default */
    unsigned int seed;                  /**< sampler and codec seed (default 0) */
    float temperature;                  /**< audio frame temperature, < 0 = the model's default, 0 = greedy */
    float top_p;                        /**< top-p of the backbone and the code predictor, 0 or 1 = off */
    float repeat_penalty;               /**< repetition penalty of the backbone over the generation, 1 = off */
    float speed;    /**< speaking speed relative to the model's pace, > 0 (1 = its own; ZONOS3, Kokoro, tiny-voca) */
    float loudness; /**< target loudness in LUFS, < 0 (0 = the model's own; ZONOS3 only) */
    /** the transcript of the speaker reference, or null: Fish Audio S2 (b12453) and Qwen3-TTS (b12491,
     *  with an mmproj that carries the reference encoder) speak with the reference's voice more
     *  closely; the others ignore it */
    const char *speaker_reference_text;
    /** classifier-free guidance scale of the audio codes, > 0 (1 = no guidance); 0 = the model's own.
     *  Only a model that supports it (YuE2, b12459; MiniMax Music 3, b12480; VoxCPM2, b12531); another
     *  refuses any other value */
    float cfg_scale;
    /** steps of the flow-matching ODE solver, 1 to 1024 (fewer is faster, less accurate); 0 = the
     *  model's own. Only a model that supports it (YuE2, b12459; MiniMax Music 3, b12480; VoxCPM2,
     *  b12531, which takes 2 to 32 only); another refuses any other value */
    int flow_steps;
    /** nonzero: the text goes to the model as it is (phonemes, a whole prompt), the model's "tts" chat
     *  template is skipped -- llama.cpp b12494's raw_prompt; 0: a model with such a template speaks
     *  the prompt rendered from it. Since b12494 */
    int raw_prompt;
} jllama_tts_options;

/**
 * Fills the first `size` bytes of *options with the defaults -- at most the library's own
 * sizeof(jllama_tts_options) -- and sets struct_size to the bytes written; null, or a size that does
 * not hold struct_size, is ignored. Call it through jllama_tts_options_init(), which passes the
 * size of the caller's header: a later library never writes past an older caller's struct.
 * Since 6.1.0.
 */
JLLAMA_API void jllama_tts_options_init_size(jllama_tts_options *options, size_t size);

/** Fills *options with the defaults (struct_size included) for this header's struct; null is ignored. */
static inline void jllama_tts_options_init(jllama_tts_options *options) {
    jllama_tts_options_init_size(options, sizeof(jllama_tts_options));
}

/**
 * jllama_tts_synthesize_temperature with every option of llama.cpp's /tts route (b12431): top-p and
 * the repetition penalty of the backbone sampler, and the delivery: `speed` (ZONOS3, and Kokoro and
 * tiny-voca, whose durations it divides) and `loudness` (ZONOS3 only). A model that does not take one
 * refuses a speed other than 1 or a loudness other than 0, naming the one asked for, and values
 * out of range (top_p outside [0, 1], a repetition penalty, speed or temperature that is not a
 * number, a speed <= 0, a loudness > 0) are refused before the model is touched; both are
 * JLLAMA_STATUS_INVALID_REQUEST. A null `options` is the defaults. The other jllama_tts_synthesize*
 * functions are this one with their arguments and the defaults. Since 6.1.0.
 */
JLLAMA_API jllama_status jllama_tts_synthesize_options(jllama_tts_model *tts, const char *text,
                                                       const jllama_tts_options *options, unsigned char **wav,
                                                       size_t *length);

/**
 * Whether the loaded pair clones a voice from a speaker reference (*supported): a pipeline that
 * encodes a reference clip (Qwen3-TTS, Pocket TTS, Chatterbox, Fish Audio S2, ZONOS3, VoxCPM2, Drama-3) with a
 * projector that takes audio in -- one converted without its voice encoder does not, and reports
 * false. jllama_tts_synthesize refuses a `speaker_reference_path` for a pair that does not.
 */
JLLAMA_API jllama_status jllama_tts_supports_speaker_reference(const jllama_tts_model *tts, bool *supported);

/**
 * The predefined voices of the loaded pair: *count names in *names (jllama_strings_free), to pass
 * as `voice` to jllama_tts_synthesize_voice. llama.cpp b12061: a model that ships voices in its
 * projector (Pocket TTS without voice cloning, LFM3-Audio) only speaks with one of them. *count is 0
 * for a model without predefined voices. Since 6.1.0.
 */
JLLAMA_API jllama_status jllama_tts_voices(const jllama_tts_model *tts, char ***names, size_t *count);

/**
 * Frees the model pair at once; null is ignored. Unlike jllama_model_free it does not wait for a call
 * in flight: the caller must not free a handle while a call on it runs, start one after it, or free it
 * twice (the caller owns the handle's lifetime). TextToSpeech and FfmTextToSpeech hold a lock for that.
 */
JLLAMA_API void jllama_tts_free(jllama_tts_model *tts);

/* ------------------------------------------------------------------------------------------------
 * Fine-tuning (LlamaTrainer): llama.cpp's ggml-opt training path over a GGUF and a text corpus.
 * ---------------------------------------------------------------------------------------------- */

/**
 * Runs one fine-tuning job from its JSON configuration (`model_path`, `training_text` or
 * `training_file`, `output_path`, `epochs`, `learning_rate`, `lr_min`, `decay_epochs`,
 * `weight_decay`, `optimizer`, `n_ctx`, `n_gpu_layers`, `val_split`, `n_batch`, `n_ubatch`; the
 * keys of LlamaTrainer's TrainingParameters) and writes the fine-tuned GGUF. Blocks for the whole
 * run; needs no model handle. A null configuration, one that does not parse and one the first two
 * points below refuse are JLLAMA_STATUS_INVALID_ARGUMENT (as the quantizer's target), every other
 * failure is JLLAMA_STATUS_ERROR, each with the reason in jllama_last_error():
 * - a configuration that does not parse is "invalid training config";
 * - before anything is read or loaded, a configuration the trainer cannot run is refused by name:
 *   a value of another JSON type than its key's or out of its range, named by its key (an integer
 *   key takes a JSON integer of int's range, a float key any number a float holds; null is unset),
 *   both corpora or neither, `epochs` below 1, `optimizer` other than 0 (AdamW) and 1 (SGD),
 *   `learning_rate` not above 0 or not finite, `weight_decay` outside [0, 1], `lr_min` or
 *   `decay_epochs` not finite, `val_split` outside [0, 1), a negative `n_ctx`, `n_batch` or
 *   `n_ubatch`, an `n_ctx` the rounding to 256 would overflow;
 * - `n_ctx` 0 is the model's trained context; the context is rounded up to a multiple of 256, and an
 *   unset (0) `n_batch` is that context and an unset `n_ubatch` the batch, so that the key and value
 *   projections are trained, at memory that grows with the context squared; a batch that does not
 *   divide the context, or a ubatch that does not divide the batch, is refused once the context is
 *   made, a larger batch is capped at the context;
 * - a corpus shorter than the windows the split needs to leave one to train on (windows of n_ctx + 1
 *   tokens, one every n_ctx / 2; two under the default `val_split` 0.05), a `val_split` that leaves no window,
 *   an output that cannot be written are refused before training;
 * - a model whose graph holds an op ggml has no backward pass for (MUL_MAT_ID, SSM_SCAN, NORM, GEGLU,
 *   ...) is "cannot train this model: ggml has no backward pass for <op> (tensor '<name>')", before
 *   the first training step and without an output; so is a model with weight scales
 *   ("<matrix>.scale" tensors), whose gradients ggml would compute as if every scale were 1, and an
 *   encoder ("it keeps no KV cache");
 * - memory that does not suffice is named where the allocator reports it: the training context, the
 *   training graph, the gradients and the optimizer state, a step's compute buffers. On Linux the
 *   kernel may also grant memory it cannot back later (overcommit), which ends the process.
 */
JLLAMA_API jllama_status jllama_finetune(const char *config_json);

#ifdef __cplusplus
}
#endif

#endif /* JLLAMA_API_H */
