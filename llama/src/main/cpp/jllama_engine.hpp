// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

#pragma once

// jllama_engine.hpp — the one implementation behind both call paths into this library.
//
// Layer B of the delivery roadmap (TODO.md, item 7): everything a LlamaModel can do is C++ over
// llama.cpp's server_context, and until 5.2.x that C++ lived inside the JNI entry points of
// jllama.cpp, callable only from a JVM. This header is that logic with the JNI taken out: it takes
// and returns C++ values, it reports failure by throwing, and it never sees a JNIEnv. Two thin
// shells sit on top of it -- jllama_api.h (extern "C", status codes, the surface a C, Rust or
// Python caller and a future Panama binding use) and the Java_* entry points of jllama.cpp, which
// call the C API for the operations it already covers and these functions directly for the rest.
//
// Error contract, which both shells map: jllama_invalid_request is "the request's fault" (what
// upstream's HTTP server answers with 400 -- InvalidRequestException in Java,
// JLLAMA_STATUS_INVALID_REQUEST in C); jllama_interrupted is a wait that close()/free cut short;
// every other std::exception is a server-side error (LlamaException, JLLAMA_STATUS_ERROR).
//
// Include order: upstream server headers (server-context.h, server-queue.h, server-task.h,
// server-common.h, server-chat.h) must be included by the translation unit BEFORE this header.

#include "jllama_context.hpp"
#include "log.h"

#include <cstddef>
#include <array>
#include <cstdint>
#include <functional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

/** The request is invalid: what llama.cpp's own server answers with 400. */
struct jllama_invalid_request : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

/** A wait on the model's queue was cut short because the model is being freed. */
struct jllama_interrupted : std::runtime_error {
    using std::runtime_error::runtime_error;
};

namespace jllama::engine {

/**
 * A video decoder of the host, the engine's form of jllama_video_decoder (jllama_api.h, where the
 * contract of every function is written down). `open`, `read_frame` and `close` are required.
 */
struct video_decoder {
    void *(*open)(void *user_data, const char *path, const unsigned char *data, size_t size, uint32_t *width,
                  uint32_t *height, float *fps, int32_t *n_frames, float *duration) = nullptr;
    bool (*start)(void *state, uint32_t width, uint32_t height, float fps, bool *fps_picked) = nullptr;
    bool (*read_frame)(void *state, unsigned char *rgb, uint32_t width, uint32_t height) = nullptr;
    const float *(*read_audio)(void *state, int sample_rate, size_t *n_samples) = nullptr;
    void (*close)(void *state) = nullptr;
    void (*release)(void *user_data) = nullptr;
    void *user_data = nullptr;
};

/**
 * Loads a model from a llama-server argv (argv[0] is the program name, as common_params_parse
 * expects; `--vocab-only` is this library's own flag and is stripped first). `progress` is
 * llama.cpp's load-progress callback (return false to abort the load) or null. Throws
 * std::invalid_argument for an unreachable `--rpc` server, std::runtime_error for everything else
 * (argv the server parser refuses, a model that does not load). The returned handle is owned by
 * the caller and released with free(). `decoder`, when given, is copied and decodes the videos of
 * the model's requests instead of ffmpeg; its release callback runs exactly once, when the handle
 * is freed or when this function throws.
 */
[[nodiscard]] jllama_context *load(const std::vector<std::string> &argv, llama_progress_callback progress,
                                   void *progress_user_data, const video_decoder *decoder = nullptr);

/**
 * Tears a handle down: marks it closing so every parked reader unwinds, waits until no call is in
 * flight (the user references of jllama_context_guard), stops the worker, frees the model, deletes
 * the handle. The caller must already have made the handle unreachable for new calls (the JNI
 * side nulls the Java field first; a C caller simply stops using the pointer).
 */
void free(jllama_context *jctx);

/**
 * free()'s first step on its own (jllama_model_interrupt): marks the handle closing, so every parked
 * reader unwinds within one poll, and cancels the streaming readers. Idempotent; frees nothing.
 */
void interrupt(jllama_context *jctx) noexcept;

/**
 * Refuses an operation on a model loaded with --vocab-only, which has the tokenizer but no server
 * context and no inference loop: throws std::runtime_error naming `operation` ("<operation> is not
 * available in vocab-only mode ..."). Such a model answers the model meta, tokenize and detokenize
 * only. The C API runs this before every other operation on a model (jllama_api.cpp), so the JNI,
 * FFM and C callers get the same refusal.
 */
void require_server(const jllama_context *jctx, const char *operation);

/** Leaves the idle-sleep state (if any) and re-reads what a sleep/resume cycle replaces. */
void wake_server(jllama_context *jctx);

/** wake_server(), then the server's metadata. */
[[nodiscard]] server_context_meta wake_and_get_meta(jllama_context *jctx);

/**
 * Parses an OpenAI chat-completion body into the completion request upstream's
 * oaicompat_chat_params_parse produces, keeping decoded media in `files` and the chat session
 * (prompt, parser state) in `session`. Throws jllama_invalid_request.
 */
[[nodiscard]] json parse_oai_chat_params(jllama_context *jctx, json &body, std::vector<raw_buffer> &files,
                                         common_chat_session &session);

/** Tokenises the prompt of `data` and fills task.tokens and task.params. May throw (the schema). */
void populate_completion_task(server_task &task, jllama_context *jctx,
                              const std::vector<llama_logit_bias> &logit_bias_eog, const json &data, bool has_mtmd,
                              std::vector<raw_buffer> files = {}, const common_chat_session *session = nullptr);

/** Wakes the queue, then posts (see the comment in the .cpp for why the wake is not optional). */
void wake_and_post(jllama_context *jctx, server_response_reader &rd, server_task &&task, bool front = false);
void wake_and_post(jllama_context *jctx, server_response_reader &rd, std::vector<server_task> &&tasks,
                   const common_chat_session &session = {});

/**
 * What a raw completion with "messages" takes over from the chat session for its sampler, which
 * apply_chat_session gives a chat task: the template's generation prompt, which primes the reasoning
 * budget (set when the template has thinking tags), and the tokens the template preserves -- control
 * tokens such as its thinking tags, rendered as text rather than as empty pieces.
 */
struct raw_chat_sampling {
    std::string generation_prompt;
    std::set<llama_token> preserved_tokens;
    // the session the prompt was rendered by: the media are its marked parts, and its user-input parts are
    // parsed for special tokens only with chat_input_special (tokenize_chat_prompt)
    std::shared_ptr<const common_chat_session> session;
};

/**
 * One completion task, posted and waited for; every result of it. Throws jllama_invalid_request
 * when the request does not parse, jllama_interrupted when free() cut the wait, std::runtime_error
 * for a failed result (jllama_invalid_request when the server reports it as 400). raw_chat applies
 * to a task without a session what apply_chat_session applies to one with (a raw completion with
 * "messages"); the preserved tokens join the request's own.
 */
[[nodiscard]] std::vector<server_task_result_ptr>
blocking_completion(jllama_context *jctx, const json &data, server_task_type task_type, task_response_type res_type,
                    std::vector<raw_buffer> files = {}, const common_chat_session &session = {},
                    const raw_chat_sampling &raw_chat = {});

/**
 * One streaming completion task, posted; its id, under which stream_next() yields the results and
 * task_release() drops it. Throws jllama_invalid_request when the request does not parse.
 * raw_chat as for blocking_completion.
 */
[[nodiscard]] int streaming_request(jllama_context *jctx, const json &data, server_task_type task_type,
                                    task_response_type res_type, std::vector<raw_buffer> files = {},
                                    const common_chat_session &session = {}, const raw_chat_sampling &raw_chat = {});

/**
 * The next result of a streaming task as JSON (header-only sentinels skipped), with `stop` set on
 * the last one, after which the task is released. A failed result or an unknown task id throws
 * (the task is released on failure too).
 */
[[nodiscard]] json stream_next(jllama_context *jctx, int id_task, bool &stop);

/** Drops a streaming task (cancel / release); unknown ids are ignored. */
void task_release(jllama_context *jctx, int id_task);

/**
 * The three chat operations end to end, over JSON text -- what the C API and the JNI chat entry
 * points call. The stream variant returns the {"data": <chunk>, "stop": <bool>} envelope the Java
 * iterator consumes (wrap_stream_chunk), so neither shell parses a chunk only to wrap it.
 */
[[nodiscard]] std::string chat_completions(jllama_context *jctx, const std::string &body);
[[nodiscard]] int chat_completions_stream_request(jllama_context *jctx, const std::string &body, bool oai_chunks);
[[nodiscard]] std::string chat_completions_stream_receive(jllama_context *jctx, int id_task, bool &stop);

/**
 * A transcription of `audio` (upstream's /v1/audio/transcriptions without HTTP, TODO AB8): the chat request of the
 * template's ASR preset, answered as upstream's transcript object ({"type": "transcript.text.done", "text", "usage"}).
 * `body` is the route's form fields as a JSON object (prompt, language, response_format, temperature, max_tokens, and
 * any chat field); numbers and booleans may be JSON values or the strings a form sends.
 */
[[nodiscard]] std::string transcriptions(jllama_context *jctx, const unsigned char *audio, size_t audio_len,
                                         const std::string &body);

// The same request streamed (TODO AB8): the task's results are upstream's transcript.text.delta events (an array
// per result, empty when it carries no content) and transcript.text.done last; receive them with
// chat_completions_stream_receive.
int transcriptions_stream_request(jllama_context *jctx, const unsigned char *audio, size_t audio_len,
                                  const std::string &body_text);

/**
 * Installs (or, with null, removes) the log sink of common_log (patches/0014), the sink
 * LlamaModel.setLogger and jllama_set_log_callback share. Swaps are serialised with every other
 * change of common_log this layer makes (the --log-file a load opens or a free closes, a parse with
 * --log-disable or --log-colors): each pauses and resumes common_log's worker thread, and two of them
 * interleaved raced on that std::thread (std::terminate, measured by LlamaLoggerTest before the lock
 * existed). A log callback must therefore not set the sink, load or free a model itself: the
 * thread doing so waits for the worker the callback runs on. Removing the sink first
 * drains every queued entry to the previous callback, which is what makes "set null" a
 * synchronous flush. With a sink installed, llama/ggml lines are routed into common_log as well,
 * so they reach it before the first model load installs the engine's llama logger.
 */
void set_log_sink(common_log_callback callback, void *user_data);

/**
 * The process-wide switch of patches/0022: whether ggml's CPU backend runs MUL_MAT_ID over repacked
 * weights (the expert matmuls of a MoE model) batched -- each expert's tokens through gemm, the work
 * handed out dynamically across threads -- or as upstream does, one gemv per token over a static row
 * split. It lives in the CPU backend, a module of its own in a GGML_BACKEND_DL build, so it is
 * resolved through the backend's proc-address table like rpc_proc<>; throws when the CPU backend is
 * not loaded yet or lacks the entry points (a library built without the patch).
 */
void set_cpu_moe_batched(bool batched);
[[nodiscard]] bool cpu_moe_batched();

// ---------------------------------------------------------------------------
// The rest of LlamaModel, operation by operation (TODO.md item 7, B.3). Every function takes and
// returns JSON text or plain C++ values, wakes the server from idle sleep where it touches the
// model, and reports failure by throwing under the contract above.
// ---------------------------------------------------------------------------

/** The model's metadata object (LlamaModel.getModelMeta()): vocab, context, modalities, template. */
[[nodiscard]] std::string model_meta(jllama_context *jctx);

/** A raw completion (llama.cpp's /completion body), blocking; the array of result objects. */
[[nodiscard]] std::string completions(jllama_context *jctx, const std::string &body);

/** An OpenAI /v1/completions request, blocking; the text_completion object(s). */
[[nodiscard]] std::string completions_oai(jllama_context *jctx, const std::string &body);

/** A fill-in-the-middle request (`input_prefix`, `input_suffix`, optional `input_extra`), blocking. */
[[nodiscard]] std::string infill(jllama_context *jctx, const std::string &body);

/**
 * A raw streaming completion (an infill one when the body carries the infill fields); its task id,
 * received with completions_stream_receive(): each result as JSON with a "stop" key added.
 */
[[nodiscard]] int completions_stream_request(jllama_context *jctx, const std::string &body);

/**
 * A streaming OpenAI /v1/completions request, parsed as the blocking one is; its task id, received
 * with chat_completions_stream_receive(): text_completion chunks, the last with usage.
 */
[[nodiscard]] int completions_oai_stream_request(jllama_context *jctx, const std::string &body);
[[nodiscard]] std::string completions_stream_receive(jllama_context *jctx, int id_task, bool &stop);

/** The chat template applied to an OpenAI chat body: the prompt text the model would see. */
[[nodiscard]] std::string apply_template(jllama_context *jctx, const std::string &body);

/** The embedding vector of one prompt (needs `--embedding`). */
[[nodiscard]] std::vector<float> embed(jllama_context *jctx, const std::string &prompt);

/** An /embeddings (or, with oai_compat, /v1/embeddings) request, blocking; the response body. */
[[nodiscard]] std::string embeddings(jllama_context *jctx, const std::string &body, bool oai_compat);

/** Reranks documents against a query (needs `--reranking`); the result array. */
[[nodiscard]] std::string rerank(jllama_context *jctx, const std::string &query,
                                 const std::vector<std::string> &documents);

/**
 * Why llama.cpp would abort the process loading a model with these parameters, or empty: a
 * --batch-size of 0 gives a context whose batch holds no token, and the first decode aborts; a
 * negative --ubatch-size becomes a huge unsigned one (and the batch of an embedding context).
 */
[[nodiscard]] std::string batch_refusal(const common_params &params);

/**
 * Why llama.cpp would abort the process at the first generated token, or empty: a decoder that drafts
 * (a draft model, an MTP head, an EAGLE-3 or DFlash family draft) with --spec-draft-n-max 0.
 * `infers_a_draft_type`: the caller uses a draft model without --spec-type as a draft (the model load).
 */
[[nodiscard]] std::string draft_length_refusal(const common_params &params, bool infers_a_draft_type);

/**
 * Test seam: called by a model's worker thread after it reported ready and before the task loop starts,
 * the window in which a free()'s terminate() used to be lost. nullptr (the default) for none. Not
 * exported; only the C++ tests set it.
 */
void set_worker_start_hook_for_testing(void (*hook)());

/**
 * Test seam: the directory a give-back reopens a pinned log file through on Linux ("/proc/self/fd/", the default
 * with nullptr) -- a directory that does not exist plays a process without /proc. Not exported; only the C++ tests
 * set it.
 */
void set_proc_self_fd_for_testing(const char *prefix);

/**
 * Test seam: called by a stream request after its task is posted and before its reader is kept, the
 * window in which an interrupt used to leave the reader of a stream nobody would receive. nullptr (the
 * default) for none. Not exported; only the C++ tests set it.
 */
void set_stream_keep_hook_for_testing(void (*hook)());

/**
 * Test seam: called by a stream receive after it claimed its task and before it waits for the next
 * result. nullptr (the default) for none. Not exported; only the C++ tests set it.
 */
void set_stream_receive_hook_for_testing(void (*hook)());

/**
 * Test seam: called by set_log_sink() before it swaps the sink; a hook that throws stands for a swap that
 * fails (a log worker that cannot start, an allocation). nullptr (the default) for none. Not exported; only
 * the C++ tests set it.
 */
void set_log_sink_hook_for_testing(void (*hook)());

/**
 * Test seam: called right after a log-file probe closed its descriptor -- after the log has opened the file, since a
 * probe is held until then (LF23). A hook that waits there makes a probe closed too early visible at once: a reader
 * of a FIFO sees its end in the wait, and the log's own open then waits for a reader for ever (LF48: without it the
 * red check depended on the reader being scheduled between the two). nullptr (the default) for none. Not exported;
 * only the C++ tests set it.
 */
void set_log_probe_close_hook_for_testing(void (*hook)());

/**
 * The parts of the process-wide common_log a model load or an embedded server's start sets, put back when the load
 * or start fails -- the parse, a refusal after it, a model that does not load, a server that does not listen, an
 * exception -- unless the start hands it over (hand_over()). The log options of an argv act on the process-wide log
 * while it is read (--log-disable, --log-jsonl, --log-colors, --log-prefix, --log-timestamps, -v, -lv), and a failed
 * start left every later line of the process disabled or JSONL. A part is put back only while it is still this
 * start's: set by it last and changed by nobody since; a part another start set later goes to that start, together
 * with what this one found there (inherit_locked), and one setLogger changed is the host's. The log file is not one
 * of the parts (see release_log_file_of_server).
 */
class log_start_scope {
  public:
    static constexpr int PARTS = 6;

    /** `turn_on_prefix_and_timestamps`: what llama_server()'s common_init() does before its parse (a load and a
     * classic server start; not an attached server, whose model's load did it). */
    explicit log_start_scope(bool turn_on_prefix_and_timestamps) noexcept : init_(turn_on_prefix_and_timestamps) {}
    ~log_start_scope();
    log_start_scope(const log_start_scope &) = delete;
    log_start_scope &operator=(const log_start_scope &) = delete;
    /** The load or start succeeded: what it set on the log stays. */
    void hand_over() noexcept { handed_ = true; }
    /** Reads the log and turns the prefix and timestamps on; the caller holds the engine's log lock, right before
     * the parse. */
    void begin_locked();
    /** Parts the start sets whatever they held (its argv names them, a bit per part of the engine's order); set
     * before end_locked(). */
    void name_parts(unsigned mask) noexcept { named_ |= mask; }
    /** Records the parts the start set; the caller holds the engine's log lock, right after the parse. */
    void end_locked();
    /** Another start that set `part` before this one failed: this one puts back what that one found. */
    void inherit_locked(int part, std::uint64_t from, int before, std::uint64_t previous_writer);

  private:
    bool init_;
    bool begun_ = false;
    bool ended_ = false;
    bool handed_ = false;
    unsigned named_ = 0;
    std::uint64_t token_ = 0;
    std::array<int, PARTS> before_{};
    std::array<int, PARTS> mine_{};
    std::array<std::uint64_t, PARTS> previous_writer_{};
    std::array<bool, PARTS> claimed_{};
};

/**
 * Parses an embedded server's argv into `params` before its worker starts -- the only parse: the
 * worker runs llama_server_parsed() / llama_server_attach_parsed() (patches/0006, 0007) on them, so a
 * file option is read once. A refused argv or batch (batch_refusal) throws std::runtime_error with
 * the reason, synchronously and before any log file is opened. Then the server's half of the log-file
 * holding: takes "--log-file <path>" out of `argv` (else takes LLAMA_ARG_LOG_FILE, which the parse leaves
 * alone, patches/0109), opens the file, and returns the holder id (0: no log file). The release gives up the
 * hold; the last holder of the file closes it. `log_scope`, made by the caller before this call
 * (log_start_scope(!attached): an attached server serves a loaded model, whose load set common_log's prefix
 * and timestamps already -- setting them again turned those of the model's --no-log-prefix /
 * --no-log-timestamps back on, process-wide), records what the parse set on the log; the caller hands it over
 * once the server listens.
 */
[[nodiscard]] std::uint64_t prepare_server_argv(std::vector<std::string> &argv, common_params &params, bool attached,
                                                log_start_scope &log_scope);
void release_log_file_of_server(std::uint64_t owner);
/** The server started (it listens, or runs a role that never does): what its log file took over stays taken; a
 * release before this gives the file back to the holders it took it from. */
void confirm_log_file_of_server(std::uint64_t owner);

/** Tokenisation: the ids, or the /tokenize response (optionally with pieces). */
[[nodiscard]] std::vector<llama_token> tokenize(jllama_context *jctx, const std::string &text, bool add_special);
[[nodiscard]] std::string tokenize_json(jllama_context *jctx, const std::string &text, bool add_special,
                                        bool with_pieces);
/**
 * The body of upstream's POST /tokenize (content: a string or an array of strings and token ids;
 * add_special, parse_special, with_pieces) to its response. A body that is no JSON object, or content
 * of another shape, is jllama_invalid_request; no content is no tokens, upstream's answer.
 */
[[nodiscard]] std::string tokenize_request(jllama_context *jctx, const std::string &request);

/** Detokenisation: the UTF-8 bytes (may hold any byte), or the /detokenize response. */
[[nodiscard]] std::string detokenize(jllama_context *jctx, const std::vector<llama_token> &tokens);
[[nodiscard]] std::string detokenize_json(jllama_context *jctx, const std::vector<llama_token> &tokens);

/** The server metrics object (LlamaModel.getMetrics()): counters plus the slots array. */
[[nodiscard]] std::string metrics(jllama_context *jctx);

enum class slot_op { save, restore, erase };
/**
 * Saves, restores or erases a slot's KV cache; the result object. For save/restore, filename names a
 * file inside the --slot-save-path directory (jllama_invalid_request for a name with a directory part
 * or "..", std::runtime_error when the model was loaded without the directory), as upstream's route.
 */
[[nodiscard]] std::string slot_action(jllama_context *jctx, slot_op op, int id_slot, const std::string &filename);

/** The LoRA adapter list, and setting the scales from a JSON array of {id, scale}. */
[[nodiscard]] std::string lora_adapters(jllama_context *jctx);
[[nodiscard]] std::string set_lora_adapters(jllama_context *jctx, const std::string &adapters_json);

/** Runtime tuning: `n_threads`, `n_threads_batch`, `slot_prompt_similarity` (each optional). */
void configure(jllama_context *jctx, const std::string &config_json);

/** A /v1/systemone request (a decision model), forwarded to upstream's route handler. */
[[nodiscard]] std::string systemone(jllama_context *jctx, const std::string &body);

/** A JSON schema as a GBNF grammar; needs no model. */
[[nodiscard]] std::string json_schema_to_grammar_text(const std::string &schema_json);

/**
 * Quantises a GGUF file (llama_model_quantize); `ftype` is a llama_ftype. Needs no model. A
 * non-empty `imatrix_path` names an importance matrix (llama-imatrix's output), which the IQ1, IQ2,
 * IQ3_XS, IQ3_XXS and Q2_K_S file types need and every other type below Q8 gains from.
 */
/**
 * The report of a quantization (jllama_quantize_watched()): called on the calling thread, first with
 * 0, then at least every 100 ms with the fraction of the input's tensors the quantizer has started,
 * and with 1 once the file is complete and before it replaces the output. False stops the run, which
 * then throws jllama_interrupted and leaves the output as it was. Null `fn`: no report, and the
 * quantization runs on the calling thread.
 */
struct quantize_progress {
    bool (*fn)(float fraction, void *user_data) = nullptr;
    void *user_data = nullptr;
};

void quantize(const std::string &input_path, const std::string &output_path, int ftype, int nthread,
              bool allow_requantize, const std::string &imatrix_path = std::string(),
              const quantize_progress &progress = {});

/**
 * What quantize_to_target() aims at (b12669, llama_model_quantize_params::target_bpw / target_size):
 * an average number of bits per weight, or a file size in bytes. Exactly one is set, the other is
 * negative.
 */
struct quantize_target {
    double bits_per_weight = -1.0;
    int64_t size_bytes = -1;
};

/**
 * Why `target` with the importance matrix `imatrix_path` cannot be quantized to, or "" when it can:
 * exactly one of the two is set, bits per weight above 0 and at most 16 (llama-quantize's range), a
 * size above 0 bytes, and an importance matrix named, without which llama.cpp refuses a target.
 */
[[nodiscard]] std::string quantize_target_refusal(const quantize_target &target, const std::string &imatrix_path);

/**
 * The llama_ftype the quantizer starts from for `target`, as upstream's llama-quantize picks it: for
 * bits per weight the first type whose own is not below the target (get_ftype in
 * tools/quantize/quantize.cpp), for a size F16. llama.cpp chooses the type of every quantizable
 * tensor itself; the file type is what the output's metadata names and the tensors it keeps.
 */
[[nodiscard]] int quantize_target_ftype(const quantize_target &target);

/**
 * Quantises a GGUF file to `target`: llama.cpp picks the type of every tensor so that the file
 * reaches the target at the lowest error it estimates from the importance matrix at
 * `imatrix_path`, which is required. Throws std::invalid_argument for a target
 * quantize_target_refusal() refuses, std::runtime_error when the quantization fails.
 */
void quantize_to_target(const std::string &input_path, const std::string &output_path, int nthread,
                        bool allow_requantize, const std::string &imatrix_path, const quantize_target &target,
                        const quantize_progress &progress = {});

} // namespace jllama::engine

// ===========================================================================
// Task helpers shared by the engine and the not-yet-migrated JNI entry points (formerly layer B of
// jni_helpers.hpp; JNI-free, so they live with the engine).
// ===========================================================================

// ---------------------------------------------------------------------------
// configure_multimodal_task_impl
//
// Upstream keeps mtmd_context private inside server_context; patches/0094 gives it
// tokenize_media_prompt(), which tokenizes a prompt with media on the calling thread as the HTTP
// routes do, so the inference thread never decodes media (TODO MM3) and a chat task's message spans
// are computed from its tokens (CT2). This checks the prompt and hands it to `tokenize` (the server's
// function, or a test's), which sets the task's tokens. Returns false for a text-only request so
// callers can retain their normal tokenization path.
// ---------------------------------------------------------------------------
using media_tokenizer = std::function<server_tokens(const std::string &prompt, const std::vector<raw_buffer> &files,
                                                    const common_chat_session *session)>;

[[nodiscard]] inline bool configure_multimodal_task_impl(server_task &task, bool has_mtmd, const json &data,
                                                         const std::vector<raw_buffer> &files,
                                                         const common_chat_session *session,
                                                         const media_tokenizer &tokenize, bool media_may_end = false) {
    if (files.empty()) {
        return false;
    }
    if (!has_mtmd) {
        throw std::invalid_argument("Image input requires a loaded multimodal projector (--mmproj)");
    }
    const auto &prompt = data.at("prompt");
    if (!prompt.is_string()) {
        throw std::invalid_argument("Multimodal chat prompt must be a string");
    }
    // A prompt that ends with its media leaves the slot no text token to take the logits from, and the server
    // ends the process on it (GGML_ASSERT(batch.size() > 0) in update_slots): a template without text after
    // the last message (a base model's, a user's own) rendered one from a chat whose last part is an image.
    // Every path that tokenizes media comes through here. `media_may_end` is for the inputs the server takes
    // whole into one batch, media and text alike (jllama_context::embeds_media_in_one_batch).
    // A prompt rendered from a chat marks its media with a marker of the request's own (b13000), which
    // tokenize_chat_prompt finds in the session's media parts; a raw prompt carries the process-wide one.
    if (session != nullptr && !session->has_template()) {
        session = nullptr;
    }
    const std::string marker = session != nullptr ? session->media_marker() : get_media_marker();
    const std::string rendered = prompt.get<std::string>();
    if (!media_may_end && string_ends_with(rendered, marker)) {
        throw std::invalid_argument("a multimodal prompt must have text after its last media marker (the chat "
                                    "template renders none after the last message)");
    }
    task.tokens = tokenize(rendered, files, session);
    return true;
}

// Match server_routes::handle_completions_impl(): slot selection is task
// metadata, not part of task_params, so eval_llama_cmpl_schema() does not set it.
inline void configure_task_slot_impl(server_task &task, const json &data) {
    task.id_slot = json_value(data, "id_slot", -1);
}
