// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

// The C API (jllama_api.h) over the engine (jllama_engine.hpp): status codes and a thread-local
// error message instead of exceptions, malloc'd strings instead of std::string, the user-reference
// guard around every call so jllama_model_free can wait for the calls in flight.

#include "build-info.h"
#include "llama.h"
#include "server-context.h"
#include "server-queue.h"
#include "server-task.h"
#include "server-common.h"
#include "server-chat.h"
#include "jllama_engine.hpp"
#include "jllama_api.h"
#include "backend_modules.hpp"
#include "numeric_locale.hpp"
#include "rpc_support.hpp"
#include "tts_engine.h"
#include "imatrix_engine.h"
#include "train_engine.h"
#ifdef JLLAMA_HAS_NATIVE_SERVER
#include "native_server_engine.hpp"
#endif

#include <algorithm>
#include <cstdint>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <new>
#include <vector>

#ifndef JLLAMA_VERSION_STRING
#error "JLLAMA_VERSION_STRING must be defined by the build (llama/CMakeLists.txt sets it from the pom)"
#endif

namespace {

thread_local std::string t_last_error;

jllama_status fail(jllama_status status, const char *what) {
    t_last_error = what != nullptr ? what : "";
    return status;
}

// Runs `fn` inside the user-reference guard and maps what it throws to a status. `operation` is the
// C entry point (__func__); a model loaded with --vocab-only has no server context, so an operation
// that needs one is refused here, before `fn` reaches the never-loaded server_context (a SIGSEGV in
// llama_vocab::token_bos(), or a wait for a result no inference loop produces, before F266). The
// refusal is the default: only the operations guarded_tokenizer() runs answer a vocab-only model.
template <typename Fn>
jllama_status run_guarded(jllama_model *model, const char *operation, bool needs_server, Fn &&fn) {
    auto *jctx = reinterpret_cast<jllama_context *>(model);
    if (jctx == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "model is null");
    }
    // a request renders the chat template on the calling thread (numeric_locale.hpp)
    const jllama::c_numeric_locale numbers;
    jllama_context_guard guard{acquire_jllama_context(jctx)};
    try {
        if (needs_server) {
            jllama::engine::require_server(jctx, operation);
        }
        fn(jctx);
        t_last_error.clear();
        return JLLAMA_STATUS_OK;
    } catch (const jllama_invalid_request &e) {
        return fail(JLLAMA_STATUS_INVALID_REQUEST, e.what());
    } catch (const jllama_interrupted &e) {
        return fail(JLLAMA_STATUS_INTERRUPTED, e.what());
    } catch (const std::exception &e) {
        return fail(JLLAMA_STATUS_ERROR, e.what());
    } catch (...) {
        return fail(JLLAMA_STATUS_ERROR, "unknown C++ exception");
    }
}

// An operation that needs the server context (and therefore a model loaded without --vocab-only).
template <typename Fn> jllama_status guarded(jllama_model *model, const char *operation, Fn &&fn) {
    return run_guarded(model, operation, true, std::forward<Fn>(fn));
}

// An operation the tokenizer alone answers: the model meta, tokenize and detokenize.
template <typename Fn> jllama_status guarded_tokenizer(jllama_model *model, Fn &&fn) {
    return run_guarded(model, nullptr, false, std::forward<Fn>(fn));
}

// A C argv as strings (a null element is "").
std::vector<std::string> to_strings(int argc, const char *const *argv) {
    std::vector<std::string> args;
    args.reserve(static_cast<size_t>(argc));
    for (int i = 0; i < argc; ++i) {
        args.emplace_back(argv[i] != nullptr ? argv[i] : "");
    }
    return args;
}

// A caller-owned array of caller-owned copies (jllama_strings_free releases it), or a std::bad_alloc that
// leaves nothing allocated: a copy that failed part way left the copies before it (TODO ME5).
char **copy_out_all(const std::vector<std::string> &values);

// A caller-owned copy of a string (jllama_string_free releases it).
char *copy_out(const std::string &s) {
    auto *out = static_cast<char *>(std::malloc(s.size() + 1));
    if (out == nullptr) {
        throw std::bad_alloc();
    }
    std::memcpy(out, s.data(), s.size());
    out[s.size()] = '\0';
    return out;
}

char **copy_out_all(const std::vector<std::string> &values) {
    auto **out = static_cast<char **>(std::calloc(std::max<size_t>(values.size(), 1), sizeof(char *)));
    if (out == nullptr) {
        throw std::bad_alloc();
    }
    for (size_t i = 0; i < values.size(); ++i) {
        auto *copy = static_cast<char *>(std::malloc(values[i].size() + 1));
        if (copy == nullptr) {
            for (size_t j = 0; j < i; ++j) {
                std::free(out[j]);
            }
            std::free(out);
            throw std::bad_alloc();
        }
        std::memcpy(copy, values[i].data(), values[i].size());
        copy[values[i].size()] = '\0';
        out[i] = copy;
    }
    return out;
}

// The one adapter between the C callback and common_log's sink: the user's function and data travel
// together as the sink's user data, so common_log's swap (patches/0081) hands a line queued before
// jllama_set_log_callback() to the previous pair and every later line to the new one. The pair of the
// callback in force; the previous one is freed once the swap returned, when common_log calls it no more.
struct log_target {
    jllama_log_fn fn;
    void *user_data;
};
log_target *g_log_target = nullptr;
// Serialises jllama_set_log_callback callers: LlamaModel.setLogger (JNI, its own mutex) and the FFM
// Jllama.setLogCallback (synchronized) both call it, and two swaps interleaved could hand one
// caller's function the other's user data.
std::mutex g_set_log_callback_mutex;

// Whether this thread is running the log callback: common_log's worker, inside log_adapter. A call that
// stops that worker -- every change of the log (the callback, a log file a load opens or a free closes) --
// would join it from itself, which failed with EDEADLK and left its std::thread joinable, so that the
// next start of the worker ended the process (std::terminate); and the worker drains the queue every
// line is logged into (512 entries), so a call that logs more than that from the callback waits for
// itself. Those calls are refused from a log callback (refused_in_log_callback), and a free is handed to
// a thread of its own.
thread_local bool t_in_log_callback = false;

void log_adapter(enum ggml_log_level level, const char *text, void *user_data) {
    const auto *target = static_cast<const log_target *>(user_data);
    if (target != nullptr && text != nullptr) {
        struct callback_scope {
            callback_scope() { t_in_log_callback = true; }
            ~callback_scope() { t_in_log_callback = false; }
        } scope;
        target->fn(static_cast<int>(level), text, target->user_data);
    }
}

// JLLAMA_STATUS_ERROR naming `function` when this thread runs the log callback (t_in_log_callback), else
// JLLAMA_STATUS_OK.
jllama_status refused_in_log_callback(const char *function) {
    if (!t_in_log_callback) {
        return JLLAMA_STATUS_OK;
    }
    return fail(JLLAMA_STATUS_ERROR,
                (std::string(function) +
                 " cannot be called from a log callback: the callback runs on the logger's own thread, which "
                 "this call would have to stop or wait for")
                    .c_str());
}

// jllama::rpc::set_serve_hook_for_testing().
std::atomic<void (*)()> g_rpc_serve_hook{nullptr};
// jllama::rpc::set_stop_hook_for_testing().
std::atomic<void (*)()> g_rpc_stop_hook{nullptr};
// jllama::rpc::set_start_hook_for_testing().
std::atomic<void (*)()> g_rpc_start_hook{nullptr};

// The serves in progress, for jllama_rpc_server_stop(). ggml clears its stop flag when it binds the
// socket (patches/0015), so a stop of ggml's alone is lost when it lands before the bind (device
// initialization, transport start) and the server goes on listening. A stop while a serve is in
// progress is therefore kept here: serve does not start ggml's server once it is set, and the
// stopping thread repeats ggml's stop until serve has returned. A stop while none is in progress
// stays a no-op, and a stop is for the serves in progress when it is called: every serve call gets
// an id, the stop records the newest one as its target and waits for the serves up to it, so a
// serve that starts while the stop still waits (a restart from another thread) is neither told to
// stop nor reached by the repeated ggml stop -- that one is issued under the mutex the new serve's
// registration takes first, and ggml clears its flag when the new serve binds. Before, the stop
// waited for the count of serves to reach zero and the request was reset only then, so a serve
// that took over right after the targeted one had ended was ended too.
struct rpc_serve_state {
    std::mutex mutex;
    std::condition_variable ended;
    std::uint64_t next_id = 1;
    std::vector<std::uint64_t> active; // the ids of the serves in progress, oldest first
    std::uint64_t stop_up_to = 0;      // the serves with an id up to this one were asked to stop
};

// Whether a serve with an id up to `target` is still in progress.
bool serving_up_to(const rpc_serve_state &state, std::uint64_t target) {
    return !state.active.empty() && state.active.front() <= target;
}

rpc_serve_state &rpc_serve() {
    static rpc_serve_state state;
    return state;
}

// Whether this thread is inside jllama_rpc_server_serve(): a stop from there cannot wait for it.
thread_local bool t_in_rpc_serve = false;

constexpr auto RPC_STOP_RETRY = std::chrono::milliseconds(50);
constexpr auto RPC_STOP_TIMEOUT = std::chrono::seconds(30);

// Marks one jllama_rpc_server_serve() call in progress, for its whole duration, under an id of its own.
class rpc_serving_scope {
  public:
    rpc_serving_scope() {
        rpc_serve_state &state = rpc_serve();
        std::lock_guard<std::mutex> lock(state.mutex);
        id_ = state.next_id++;
        state.active.push_back(id_);
        t_in_rpc_serve = true;
    }
    ~rpc_serving_scope() {
        t_in_rpc_serve = false;
        rpc_serve_state &state = rpc_serve();
        std::lock_guard<std::mutex> lock(state.mutex);
        state.active.erase(std::remove(state.active.begin(), state.active.end(), id_), state.active.end());
        state.ended.notify_all();
    }
    rpc_serving_scope(const rpc_serving_scope &) = delete;
    rpc_serving_scope &operator=(const rpc_serving_scope &) = delete;

    // ggml keeps one RPC server per process in globals, and a second one took over the first's client slot and
    // cleared its stop flag when it bound (TODO C4). False when an older serve runs that no stop is for (this
    // one is refused); otherwise waits until the older serves -- being stopped, a restart's predecessors --
    // have returned.
    bool wait_for_older_serves() const {
        rpc_serve_state &state = rpc_serve();
        std::unique_lock<std::mutex> lock(state.mutex);
        for (;;) {
            bool older = false;
            for (const std::uint64_t id : state.active) {
                if (id < id_) {
                    if (id > state.stop_up_to) {
                        return false;
                    }
                    older = true;
                }
            }
            if (!older) {
                return true;
            }
            state.ended.wait(lock);
        }
    }

    // Whether a stop was issued for this serve (not for one that started after the stop).
    bool stop_requested() const {
        rpc_serve_state &state = rpc_serve();
        std::lock_guard<std::mutex> lock(state.mutex);
        return id_ <= state.stop_up_to;
    }

  private:
    std::uint64_t id_ = 0;
};

} // namespace

void jllama::rpc::set_serve_hook_for_testing(void (*hook)()) { g_rpc_serve_hook.store(hook); }
void jllama::rpc::set_stop_hook_for_testing(void (*hook)()) { g_rpc_stop_hook.store(hook); }
void jllama::rpc::set_start_hook_for_testing(void (*hook)()) { g_rpc_start_hook.store(hook); }

extern "C" {

const char *jllama_api_version(void) { return JLLAMA_VERSION_STRING; }

const char *jllama_build_info(void) { return llama_build_info(); }

const char *jllama_last_error(void) { return t_last_error.c_str(); }

void jllama_string_free(char *s) { std::free(s); }

jllama_status jllama_model_load(int argc, const char *const *argv, jllama_load_progress_fn progress,
                                void *progress_user_data, jllama_model **out) {
    if (const jllama_status refused = refused_in_log_callback("jllama_model_load"); refused != JLLAMA_STATUS_OK) {
        return refused;
    }
    return jllama_model_load_video(argc, argv, progress, progress_user_data, nullptr, out);
}

namespace {

// jllama_video_decoder as the engine's video_decoder. The engine reports the stream through plain
// out-parameters (it has no jllama_api.h type), so `open` goes through this one adapter; the other
// functions have the engine's signatures and are passed on as they are.
struct api_video_decoder {
    jllama_video_decoder fns;

    static void *open(void *user_data, const char *path, const unsigned char *data, size_t size, uint32_t *width,
                      uint32_t *height, float *fps, int32_t *n_frames, float *duration) {
        const auto *self = static_cast<const api_video_decoder *>(user_data);
        jllama_video_info info = {0, 0, 0.0f, -1, -1.0f};
        void *state = self->fns.open(self->fns.user_data, path, data, size, &info);
        *width = info.width;
        *height = info.height;
        *fps = info.fps;
        *n_frames = info.n_frames;
        *duration = info.duration;
        return state;
    }
    static void release(void *user_data) {
        const auto *self = static_cast<const api_video_decoder *>(user_data);
        if (self->fns.release != nullptr) {
            self->fns.release(self->fns.user_data);
        }
        delete self;
    }
};

} // namespace

jllama_status jllama_model_load_video(int argc, const char *const *argv, jllama_load_progress_fn progress,
                                      void *progress_user_data, const jllama_video_decoder *decoder,
                                      jllama_model **out) {
    if (const jllama_status refused = refused_in_log_callback("jllama_model_load_video"); refused != JLLAMA_STATUS_OK) {
        return refused;
    }
    jllama::load_backend_modules(); // backend_modules.hpp: a host without a JVM
    // A field appended to the struct later is read only from a caller whose struct_size covers it; one
    // that does not cover this version's fields says nothing the library could rely on, release
    // included (TODO C13).
    jllama_video_decoder copied = {};
    if (decoder != nullptr) {
        if (decoder->struct_size < sizeof(jllama_video_decoder)) {
            if (out != nullptr) {
                *out = nullptr;
            }
            return fail(JLLAMA_STATUS_INVALID_ARGUMENT,
                        ("jllama_video_decoder.struct_size is " + std::to_string(decoder->struct_size) +
                         ", less than the " + std::to_string(sizeof(jllama_video_decoder)) +
                         " bytes of its fields: set it to sizeof(jllama_video_decoder)")
                            .c_str());
        }
        std::memcpy(&copied, decoder, sizeof(jllama_video_decoder));
        copied.struct_size = sizeof(jllama_video_decoder);
        decoder = &copied;
    }
    // The decoder's release callback is owed from here on, whatever fails below.
    jllama::engine::video_decoder engine_decoder;
    if (decoder != nullptr) {
        // nothrow: the host's release is owed from here on, and a std::bad_alloc left it uncalled (TODO ME5)
        engine_decoder.user_data = new (std::nothrow) api_video_decoder{*decoder};
        if (engine_decoder.user_data == nullptr) {
            if (decoder->release != nullptr) {
                decoder->release(decoder->user_data);
            }
            if (out != nullptr) {
                *out = nullptr;
            }
            return fail(JLLAMA_STATUS_ERROR, "out of memory");
        }
        engine_decoder.open = decoder->open != nullptr ? &api_video_decoder::open : nullptr;
        engine_decoder.start = decoder->start;
        engine_decoder.read_frame = decoder->read_frame;
        engine_decoder.read_audio = decoder->read_audio;
        engine_decoder.close = decoder->close;
        engine_decoder.release = &api_video_decoder::release;
    }
    const auto release_unused = [&]() {
        if (decoder != nullptr) {
            api_video_decoder::release(engine_decoder.user_data);
        }
    };
    if (out == nullptr) {
        release_unused();
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "out is null");
    }
    *out = nullptr;
    if (argc < 1 || argv == nullptr) {
        release_unused();
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "argv must hold at least the program name");
    }
    if (decoder != nullptr &&
        (decoder->open == nullptr || decoder->read_frame == nullptr || decoder->close == nullptr)) {
        // the documented status of an incomplete decoder; checked here so that the other refusals of
        // the load (an unreachable --rpc server is a std::invalid_argument too) stay errors below
        release_unused();
        return fail(JLLAMA_STATUS_INVALID_REQUEST, "a video decoder needs open, read_frame and close");
    }
    try {
        // llama_progress_callback and jllama_load_progress_fn have the same shape on purpose.
        *out = reinterpret_cast<jllama_model *>(jllama::engine::load(
            to_strings(argc, argv), progress, progress_user_data, decoder != nullptr ? &engine_decoder : nullptr));
        t_last_error.clear();
        return JLLAMA_STATUS_OK;
    } catch (const std::exception &e) {
        // a load that fails is no request the caller could correct by its body: JLLAMA_STATUS_ERROR, as
        // for jllama_server_start (an unreachable --rpc server, a model that does not load)
        return fail(JLLAMA_STATUS_ERROR, e.what());
    } catch (...) {
        return fail(JLLAMA_STATUS_ERROR, "unknown C++ exception");
    }
}

void jllama_model_free(jllama_model *model) {
    // Nothing may unwind into a C caller; free() fails only on a mutex or thread error of the platform.
    try {
        if (t_in_log_callback && model != nullptr) {
            // the free closes the model's log file, which stops the logger's thread this callback runs on
            std::thread([model]() { jllama_model_free(model); }).detach();
            return;
        }
        jllama::engine::free(reinterpret_cast<jllama_context *>(model));
    } catch (const std::exception &e) {
        fail(JLLAMA_STATUS_ERROR, e.what());
    } catch (...) {
        fail(JLLAMA_STATUS_ERROR, "jllama_model_free: an exception that is no std::exception");
    }
}

void jllama_model_interrupt(jllama_model *model) {
    jllama::engine::interrupt(reinterpret_cast<jllama_context *>(model));
}

jllama_status jllama_chat_completions(jllama_model *model, const char *request_json, char **response_json) {
    if (request_json == nullptr || response_json == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "request_json and response_json must not be null");
    }
    *response_json = nullptr;
    return guarded(model, __func__, [&](jllama_context *jctx) {
        *response_json = copy_out(jllama::engine::chat_completions(jctx, request_json));
    });
}

jllama_status jllama_transcriptions(jllama_model *model, const unsigned char *audio, size_t audio_len,
                                    const char *request_json, char **response_json) {
    if (audio == nullptr || response_json == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "audio and response_json must not be null");
    }
    *response_json = nullptr;
    return guarded(model, __func__, [&](jllama_context *jctx) {
        *response_json = copy_out(
            jllama::engine::transcriptions(jctx, audio, audio_len, request_json == nullptr ? "{}" : request_json));
    });
}

jllama_status jllama_transcriptions_stream_request(jllama_model *model, const unsigned char *audio, size_t audio_len,
                                                   const char *request_json, int *task_id) {
    if (audio == nullptr || task_id == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "audio and task_id must not be null");
    }
    *task_id = -1; // no task: 0 is a valid id
    return guarded(model, __func__, [&](jllama_context *jctx) {
        *task_id = jllama::engine::transcriptions_stream_request(jctx, audio, audio_len,
                                                                 request_json == nullptr ? "{}" : request_json);
    });
}

jllama_status jllama_chat_completions_stream_request(jllama_model *model, const char *request_json, int *task_id) {
    if (request_json == nullptr || task_id == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "request_json and task_id must not be null");
    }
    *task_id = -1; // no task: 0 is a valid id, which a caller releasing it after a failure took from another stream
    return guarded(model, __func__, [&](jllama_context *jctx) {
        *task_id = jllama::engine::chat_completions_stream_request(jctx, request_json, true);
    });
}

jllama_status jllama_chat_completions_stream_receive(jllama_model *model, int task_id, char **envelope_json,
                                                     bool *stop) {
    if (envelope_json == nullptr || stop == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "envelope_json and stop must not be null");
    }
    *envelope_json = nullptr;
    *stop = false;
    return guarded(model, __func__, [&](jllama_context *jctx) {
        bool s = false;
        std::string envelope = jllama::engine::chat_completions_stream_receive(jctx, task_id, s);
        *envelope_json = copy_out(envelope);
        *stop = s;
    });
}

jllama_status jllama_task_release(jllama_model *model, int task_id) {
    return guarded(model, __func__, [&](jllama_context *jctx) { jllama::engine::task_release(jctx, task_id); });
}

// ------------------------------------------------------------------------------------------------
// The rest of LlamaModel.
// ------------------------------------------------------------------------------------------------

void jllama_floats_free(float *values) { std::free(values); }

void jllama_tokens_free(int *tokens) { std::free(tokens); }

jllama_status jllama_model_meta(jllama_model *model, char **response_json) {
    if (response_json == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "response_json must not be null");
    }
    *response_json = nullptr;
    return guarded_tokenizer(
        model, [&](jllama_context *jctx) { *response_json = copy_out(jllama::engine::model_meta(jctx)); });
}

jllama_status jllama_completions(jllama_model *model, const char *request_json, char **response_json) {
    if (request_json == nullptr || response_json == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "request_json and response_json must not be null");
    }
    *response_json = nullptr;
    return guarded(model, __func__, [&](jllama_context *jctx) {
        *response_json = copy_out(jllama::engine::completions(jctx, request_json));
    });
}

jllama_status jllama_completions_oai(jllama_model *model, const char *request_json, char **response_json) {
    if (request_json == nullptr || response_json == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "request_json and response_json must not be null");
    }
    *response_json = nullptr;
    return guarded(model, __func__, [&](jllama_context *jctx) {
        *response_json = copy_out(jllama::engine::completions_oai(jctx, request_json));
    });
}

jllama_status jllama_infill(jllama_model *model, const char *request_json, char **response_json) {
    if (request_json == nullptr || response_json == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "request_json and response_json must not be null");
    }
    *response_json = nullptr;
    return guarded(model, __func__, [&](jllama_context *jctx) {
        *response_json = copy_out(jllama::engine::infill(jctx, request_json));
    });
}

jllama_status jllama_completions_stream_request(jllama_model *model, const char *request_json, int *task_id) {
    if (request_json == nullptr || task_id == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "request_json and task_id must not be null");
    }
    *task_id = -1; // no task: 0 is a valid id, which a caller releasing it after a failure took from another stream
    return guarded(model, __func__, [&](jllama_context *jctx) {
        *task_id = jllama::engine::completions_stream_request(jctx, request_json);
    });
}

jllama_status jllama_completions_oai_stream_request(jllama_model *model, const char *request_json, int *task_id) {
    if (request_json == nullptr || task_id == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "request_json and task_id must not be null");
    }
    *task_id = -1; // no task: 0 is a valid id, which a caller releasing it after a failure took from another stream
    return guarded(model, __func__, [&](jllama_context *jctx) {
        *task_id = jllama::engine::completions_oai_stream_request(jctx, request_json);
    });
}

jllama_status jllama_chat_completions_request(jllama_model *model, const char *request_json, int *task_id) {
    if (request_json == nullptr || task_id == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "request_json and task_id must not be null");
    }
    *task_id = -1; // no task: 0 is a valid id, which a caller releasing it after a failure took from another stream
    return guarded(model, __func__, [&](jllama_context *jctx) {
        *task_id = jllama::engine::chat_completions_stream_request(jctx, request_json, false);
    });
}

jllama_status jllama_completions_stream_receive(jllama_model *model, int task_id, char **response_json, bool *stop) {
    if (response_json == nullptr || stop == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "response_json and stop must not be null");
    }
    *response_json = nullptr;
    *stop = false;
    return guarded(model, __func__, [&](jllama_context *jctx) {
        bool s = false;
        std::string response = jllama::engine::completions_stream_receive(jctx, task_id, s);
        *response_json = copy_out(response);
        *stop = s;
    });
}

jllama_status jllama_apply_template(jllama_model *model, const char *request_json, char **prompt) {
    if (request_json == nullptr || prompt == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "request_json and prompt must not be null");
    }
    *prompt = nullptr;
    return guarded(model, __func__, [&](jllama_context *jctx) {
        *prompt = copy_out(jllama::engine::apply_template(jctx, request_json));
    });
}

jllama_status jllama_embed(jllama_model *model, const char *prompt, float **values, size_t *count) {
    if (prompt == nullptr || values == nullptr || count == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "prompt, values and count must not be null");
    }
    *values = nullptr;
    *count = 0;
    return guarded(model, __func__, [&](jllama_context *jctx) {
        const std::vector<float> embedding = jllama::engine::embed(jctx, prompt);
        auto *out = static_cast<float *>(std::malloc(std::max<size_t>(embedding.size(), 1) * sizeof(float)));
        if (out == nullptr) {
            throw std::bad_alloc();
        }
        std::memcpy(out, embedding.data(), embedding.size() * sizeof(float));
        *values = out;
        *count = embedding.size();
    });
}

jllama_status jllama_embeddings(jllama_model *model, const char *request_json, bool oai_compat, char **response_json) {
    if (request_json == nullptr || response_json == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "request_json and response_json must not be null");
    }
    *response_json = nullptr;
    return guarded(model, __func__, [&](jllama_context *jctx) {
        *response_json = copy_out(jllama::engine::embeddings(jctx, request_json, oai_compat));
    });
}

jllama_status jllama_rerank(jllama_model *model, const char *query, int n_documents, const char *const *documents,
                            char **response_json) {
    if (query == nullptr || response_json == nullptr || (n_documents > 0 && documents == nullptr) || n_documents < 0) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "query, documents and response_json must not be null");
    }
    *response_json = nullptr;
    return guarded(model, __func__, [&](jllama_context *jctx) {
        std::vector<std::string> docs;
        docs.reserve(static_cast<size_t>(n_documents));
        for (int i = 0; i < n_documents; ++i) {
            docs.emplace_back(documents[i] != nullptr ? documents[i] : "");
        }
        *response_json = copy_out(jllama::engine::rerank(jctx, query, docs));
    });
}

jllama_status jllama_tokenize(jllama_model *model, const char *text, bool add_special, int **tokens, size_t *count) {
    if (text == nullptr || tokens == nullptr || count == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "text, tokens and count must not be null");
    }
    *tokens = nullptr;
    *count = 0;
    return guarded_tokenizer(model, [&](jllama_context *jctx) {
        const std::vector<llama_token> ids = jllama::engine::tokenize(jctx, text, add_special);
        auto *out = static_cast<int *>(std::malloc(std::max<size_t>(ids.size(), 1) * sizeof(int)));
        if (out == nullptr) {
            throw std::bad_alloc();
        }
        std::memcpy(out, ids.data(), ids.size() * sizeof(int));
        *tokens = out;
        *count = ids.size();
    });
}

jllama_status jllama_tokenize_json(jllama_model *model, const char *text, bool add_special, bool with_pieces,
                                   char **response_json) {
    if (text == nullptr || response_json == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "text and response_json must not be null");
    }
    *response_json = nullptr;
    return guarded_tokenizer(model, [&](jllama_context *jctx) {
        *response_json = copy_out(jllama::engine::tokenize_json(jctx, text, add_special, with_pieces));
    });
}

jllama_status jllama_tokenize_request(jllama_model *model, const char *request_json, char **response_json) {
    if (request_json == nullptr || response_json == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "request_json and response_json must not be null");
    }
    *response_json = nullptr;
    return guarded_tokenizer(model, [&](jllama_context *jctx) {
        *response_json = copy_out(jllama::engine::tokenize_request(jctx, request_json));
    });
}

jllama_status jllama_detokenize(jllama_model *model, const int *tokens, size_t count, char **text, size_t *length) {
    if ((tokens == nullptr && count > 0) || text == nullptr || length == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "tokens, text and length must not be null");
    }
    *text = nullptr;
    *length = 0;
    return guarded_tokenizer(model, [&](jllama_context *jctx) {
        const std::vector<llama_token> ids(tokens, tokens + count);
        const std::string bytes = jllama::engine::detokenize(jctx, ids);
        *text = copy_out(bytes);
        *length = bytes.size();
    });
}

jllama_status jllama_detokenize_json(jllama_model *model, const int *tokens, size_t count, char **response_json) {
    if ((tokens == nullptr && count > 0) || response_json == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "tokens and response_json must not be null");
    }
    *response_json = nullptr;
    return guarded_tokenizer(model, [&](jllama_context *jctx) {
        const std::vector<llama_token> ids(tokens, tokens + count);
        *response_json = copy_out(jllama::engine::detokenize_json(jctx, ids));
    });
}

jllama_status jllama_metrics(jllama_model *model, char **response_json) {
    if (response_json == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "response_json must not be null");
    }
    *response_json = nullptr;
    return guarded(model, __func__,
                   [&](jllama_context *jctx) { *response_json = copy_out(jllama::engine::metrics(jctx)); });
}

jllama_status jllama_slot_action(jllama_model *model, jllama_slot_op action, int slot_id, const char *filename,
                                 char **response_json) {
    if (response_json == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "response_json must not be null");
    }
    *response_json = nullptr;
    jllama::engine::slot_op op;
    switch (action) {
    case JLLAMA_SLOT_SAVE:
        op = jllama::engine::slot_op::save;
        break;
    case JLLAMA_SLOT_RESTORE:
        op = jllama::engine::slot_op::restore;
        break;
    case JLLAMA_SLOT_ERASE:
        op = jllama::engine::slot_op::erase;
        break;
    default:
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "Invalid slot action");
    }
    return guarded(model, __func__, [&](jllama_context *jctx) {
        *response_json = copy_out(jllama::engine::slot_action(jctx, op, slot_id, filename != nullptr ? filename : ""));
    });
}

jllama_status jllama_lora_adapters(jllama_model *model, char **response_json) {
    if (response_json == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "response_json must not be null");
    }
    *response_json = nullptr;
    return guarded(model, __func__,
                   [&](jllama_context *jctx) { *response_json = copy_out(jllama::engine::lora_adapters(jctx)); });
}

jllama_status jllama_set_lora_adapters(jllama_model *model, const char *adapters_json, char **response_json) {
    if (adapters_json == nullptr || response_json == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "adapters_json and response_json must not be null");
    }
    *response_json = nullptr;
    return guarded(model, __func__, [&](jllama_context *jctx) {
        *response_json = copy_out(jllama::engine::set_lora_adapters(jctx, adapters_json));
    });
}

jllama_status jllama_configure(jllama_model *model, const char *config_json) {
    if (config_json == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "config_json must not be null");
    }
    return guarded(model, __func__, [&](jllama_context *jctx) { jllama::engine::configure(jctx, config_json); });
}

jllama_status jllama_systemone(jllama_model *model, const char *request_json, char **response_json) {
    if (request_json == nullptr || response_json == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "request_json and response_json must not be null");
    }
    *response_json = nullptr;
    return guarded(model, __func__, [&](jllama_context *jctx) {
        *response_json = copy_out(jllama::engine::systemone(jctx, request_json));
    });
}

jllama_status jllama_json_schema_to_grammar(const char *schema_json, char **grammar) {
    const jllama::c_numeric_locale numbers; // numeric_locale.hpp
    if (schema_json == nullptr || grammar == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "schema_json and grammar must not be null");
    }
    *grammar = nullptr;
    try {
        *grammar = copy_out(jllama::engine::json_schema_to_grammar_text(schema_json));
        t_last_error.clear();
        return JLLAMA_STATUS_OK;
    } catch (const std::exception &e) {
        return fail(JLLAMA_STATUS_ERROR, e.what());
    } catch (...) {
        return fail(JLLAMA_STATUS_ERROR, "unknown C++ exception");
    }
}

jllama_status jllama_quantize(const char *input_path, const char *output_path, int ftype, int nthread,
                              bool allow_requantize) {
    return jllama_quantize_imatrix(input_path, output_path, ftype, nthread, allow_requantize, nullptr);
}

namespace {

// jllama_quantize_imatrix() and jllama_quantize_watched(), under the name of the function the caller called
jllama_status quantize_api(const char *function, const char *input_path, const char *output_path, int ftype,
                           int nthread, bool allow_requantize, const char *imatrix_path,
                           jllama_load_progress_fn progress, void *progress_user_data) {
    if (const jllama_status refused = refused_in_log_callback(function); refused != JLLAMA_STATUS_OK) {
        return refused;
    }
    jllama::load_backend_modules();         // backend_modules.hpp: a host without a JVM
    const jllama::c_numeric_locale numbers; // numeric_locale.hpp
    if (input_path == nullptr || output_path == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "input_path and output_path must not be null");
    }
    try {
        jllama::engine::quantize(input_path, output_path, ftype, nthread, allow_requantize,
                                 imatrix_path != nullptr ? imatrix_path : "", {progress, progress_user_data});
        t_last_error.clear();
        return JLLAMA_STATUS_OK;
    } catch (const jllama_interrupted &e) {
        return fail(JLLAMA_STATUS_INTERRUPTED, e.what());
    } catch (const std::exception &e) {
        return fail(JLLAMA_STATUS_ERROR, e.what());
    } catch (...) {
        return fail(JLLAMA_STATUS_ERROR, "Unknown C++ exception during quantization");
    }
}

// jllama_quantize_target() and jllama_quantize_target_watched()
jllama_status quantize_target_api(const char *function, const char *input_path, const char *output_path, int nthread,
                                  bool allow_requantize, const char *imatrix_path, double target_bpw,
                                  int64_t target_size, jllama_load_progress_fn progress, void *progress_user_data) {
    if (const jllama_status refused = refused_in_log_callback(function); refused != JLLAMA_STATUS_OK) {
        return refused;
    }
    jllama::load_backend_modules();         // backend_modules.hpp: a host without a JVM
    const jllama::c_numeric_locale numbers; // numeric_locale.hpp
    if (input_path == nullptr || output_path == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "input_path and output_path must not be null");
    }
    jllama::engine::quantize_target target;
    target.bits_per_weight = target_bpw;
    target.size_bytes = target_size;
    const std::string imatrix = imatrix_path != nullptr ? imatrix_path : "";
    const std::string refusal = jllama::engine::quantize_target_refusal(target, imatrix);
    if (!refusal.empty()) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, refusal.c_str());
    }
    try {
        jllama::engine::quantize_to_target(input_path, output_path, nthread, allow_requantize, imatrix, target,
                                           {progress, progress_user_data});
        t_last_error.clear();
        return JLLAMA_STATUS_OK;
    } catch (const jllama_interrupted &e) {
        return fail(JLLAMA_STATUS_INTERRUPTED, e.what());
    } catch (const std::exception &e) {
        return fail(JLLAMA_STATUS_ERROR, e.what());
    } catch (...) {
        return fail(JLLAMA_STATUS_ERROR, "Unknown C++ exception during quantization");
    }
}

} // namespace

jllama_status jllama_quantize_imatrix(const char *input_path, const char *output_path, int ftype, int nthread,
                                      bool allow_requantize, const char *imatrix_path) {
    return quantize_api("jllama_quantize_imatrix", input_path, output_path, ftype, nthread, allow_requantize,
                        imatrix_path, nullptr, nullptr);
}

jllama_status jllama_quantize_watched(const char *input_path, const char *output_path, int ftype, int nthread,
                                      bool allow_requantize, const char *imatrix_path, jllama_load_progress_fn progress,
                                      void *progress_user_data) {
    return quantize_api("jllama_quantize_watched", input_path, output_path, ftype, nthread, allow_requantize,
                        imatrix_path, progress, progress_user_data);
}

jllama_status jllama_quantize_target(const char *input_path, const char *output_path, int nthread,
                                     bool allow_requantize, const char *imatrix_path, double target_bpw,
                                     int64_t target_size) {
    return quantize_target_api("jllama_quantize_target", input_path, output_path, nthread, allow_requantize,
                               imatrix_path, target_bpw, target_size, nullptr, nullptr);
}

jllama_status jllama_quantize_target_watched(const char *input_path, const char *output_path, int nthread,
                                             bool allow_requantize, const char *imatrix_path, double target_bpw,
                                             int64_t target_size, jllama_load_progress_fn progress,
                                             void *progress_user_data) {
    return quantize_target_api("jllama_quantize_target_watched", input_path, output_path, nthread, allow_requantize,
                               imatrix_path, target_bpw, target_size, progress, progress_user_data);
}

jllama_status jllama_imatrix(const char *model_path, const char *text_path, const char *output_path, int chunk_size,
                             int max_chunks, int nthread, int n_gpu_layers, jllama_load_progress_fn progress,
                             void *progress_user_data, int *n_chunks) {
    if (const jllama_status refused = refused_in_log_callback("jllama_imatrix"); refused != JLLAMA_STATUS_OK) {
        return refused;
    }
    jllama::load_backend_modules();         // backend_modules.hpp: a host without a JVM
    const jllama::c_numeric_locale numbers; // numeric_locale.hpp
    if (model_path == nullptr || text_path == nullptr || output_path == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "model_path, text_path and output_path must not be null");
    }
    try {
        jllama::imatrix::options opts;
        if (chunk_size != 0) {
            opts.chunk_size = chunk_size;
        }
        opts.max_chunks = max_chunks;
        opts.n_threads = nthread;
        opts.n_gpu_layers = n_gpu_layers;
        opts.progress = progress;
        opts.progress_user_data = progress_user_data;
        const int chunks = jllama::imatrix::compute(model_path, text_path, output_path, opts);
        if (n_chunks != nullptr) {
            *n_chunks = chunks;
        }
        t_last_error.clear();
        return JLLAMA_STATUS_OK;
    } catch (const std::exception &e) {
        return fail(JLLAMA_STATUS_ERROR, e.what());
    } catch (...) {
        return fail(JLLAMA_STATUS_ERROR, "Unknown C++ exception while computing the importance matrix");
    }
}

jllama_status jllama_imatrix_merge(const char *const *input_paths, size_t n_inputs, const char *output_path,
                                   bool legacy_format, int *n_chunks) {
    if (const jllama_status refused = refused_in_log_callback("jllama_imatrix_merge"); refused != JLLAMA_STATUS_OK) {
        return refused;
    }
    const jllama::c_numeric_locale numbers; // numeric_locale.hpp
    if (input_paths == nullptr || n_inputs == 0 || output_path == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "input_paths and output_path must not be null or empty");
    }
    try {
        std::vector<std::string> inputs;
        for (size_t i = 0; i < n_inputs; ++i) {
            if (input_paths[i] == nullptr) {
                return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "an input path is null");
            }
            inputs.emplace_back(input_paths[i]);
        }
        const int chunks = jllama::imatrix::merge(inputs, output_path, legacy_format);
        if (n_chunks != nullptr) {
            *n_chunks = chunks;
        }
        t_last_error.clear();
        return JLLAMA_STATUS_OK;
    } catch (const std::exception &e) {
        return fail(JLLAMA_STATUS_ERROR, e.what());
    } catch (...) {
        return fail(JLLAMA_STATUS_ERROR, "Unknown C++ exception while merging importance matrices");
    }
}

// ------------------------------------------------------------------------------------------------
// The embedded HTTP server (native_server_engine.hpp; not on Android).
// ------------------------------------------------------------------------------------------------

#ifdef JLLAMA_HAS_NATIVE_SERVER

jllama_status jllama_server_start(int argc, const char *const *argv, jllama_server **out) {
    if (const jllama_status refused = refused_in_log_callback("jllama_server_start"); refused != JLLAMA_STATUS_OK) {
        return refused;
    }
    jllama::load_backend_modules();         // backend_modules.hpp: a host without a JVM
    const jllama::c_numeric_locale numbers; // numeric_locale.hpp
    if (out == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "out is null");
    }
    *out = nullptr;
    if (argc < 1 || argv == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "argv must hold at least the program name");
    }
    try {
        *out = reinterpret_cast<jllama_server *>(jllama::server_engine::start(to_strings(argc, argv)));
        t_last_error.clear();
        return JLLAMA_STATUS_OK;
    } catch (const std::exception &e) {
        return fail(JLLAMA_STATUS_ERROR, e.what());
    } catch (...) {
        return fail(JLLAMA_STATUS_ERROR, "unknown C++ exception");
    }
}

jllama_status jllama_server_start_attached(jllama_model *model, int argc, const char *const *argv,
                                           jllama_server **out) {
    if (const jllama_status refused = refused_in_log_callback("jllama_server_start_attached");
        refused != JLLAMA_STATUS_OK) {
        return refused;
    }
    const jllama::c_numeric_locale numbers; // numeric_locale.hpp
    if (out == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "out is null");
    }
    *out = nullptr;
    if (argc < 1 || argv == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "argv must hold at least the program name");
    }
    return guarded(model, __func__, [&](jllama_context *jctx) {
        *out = reinterpret_cast<jllama_server *>(jllama::server_engine::start_attached(jctx, to_strings(argc, argv)));
    });
}

jllama_status jllama_server_stop(jllama_server *server) {
    if (const jllama_status refused = refused_in_log_callback("jllama_server_stop"); refused != JLLAMA_STATUS_OK) {
        return refused;
    }
    try {
        jllama::server_engine::stop(reinterpret_cast<jllama::server_engine::native_server *>(server));
        t_last_error.clear();
        return JLLAMA_STATUS_OK;
    } catch (const std::exception &e) {
        return fail(JLLAMA_STATUS_ERROR, e.what());
    } catch (...) {
        return fail(JLLAMA_STATUS_ERROR, "jllama_server_stop: an exception that is no std::exception");
    }
}

bool jllama_server_is_running(const jllama_server *server) {
    return jllama::server_engine::running(reinterpret_cast<const jllama::server_engine::native_server *>(server));
}

jllama_status jllama_server_listening_addresses(const jllama_server *server, char **addresses_json) {
    if (addresses_json != nullptr) {
        *addresses_json = nullptr;
    }
    if (server == nullptr || addresses_json == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "server and addresses_json must not be null");
    }
    try {
        json listed = json::array();
        for (const std::string &address : jllama::server_engine::listening_addresses(
                 reinterpret_cast<const jllama::server_engine::native_server *>(server))) {
            listed.push_back(address);
        }
        *addresses_json = copy_out(safe_json_to_str(listed));
        t_last_error.clear();
        return JLLAMA_STATUS_OK;
    } catch (const std::exception &e) {
        return fail(JLLAMA_STATUS_ERROR, e.what());
    }
}

int jllama_server_exit_code(const jllama_server *server) {
    return jllama::server_engine::returned_code(reinterpret_cast<const jllama::server_engine::native_server *>(server));
}

jllama_status jllama_server_set_worker_argv(int argc, const char *const *argv) {
    if (argc < 0 || (argc > 0 && argv == nullptr)) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT,
                    "argc must not be negative, and argv must not be null for argc > 0");
    }
    for (int i = 0; i < argc; ++i) {
        if (argv[i] == nullptr || argv[i][0] == '\0') {
            return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "a worker command token must not be null or empty");
        }
    }
    try {
        // the copies can throw std::bad_alloc, which may not unwind into a C caller (TODO C13)
        std::vector<std::string> tokens(argv, argv + argc);
        jllama::server_engine::set_worker_command(std::move(tokens));
    } catch (const std::exception &e) {
        return fail(JLLAMA_STATUS_ERROR, e.what());
    }
    t_last_error.clear();
    return JLLAMA_STATUS_OK;
}

jllama_status jllama_server_set_worker_command(const char *command) {
    if (command == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "command must not be null (\"\" clears it)");
    }
    try {
        std::vector<std::string> tokens;
        std::istringstream words{std::string(command)};
        for (std::string token; words >> token;) {
            tokens.push_back(token);
        }
        jllama::server_engine::set_worker_command(std::move(tokens));
    } catch (const std::exception &e) {
        return fail(JLLAMA_STATUS_ERROR, e.what());
    }
    t_last_error.clear();
    return JLLAMA_STATUS_OK;
}

#endif // JLLAMA_HAS_NATIVE_SERVER

// ------------------------------------------------------------------------------------------------
// The RPC server (rpc_support.hpp over ggml's own server; patches/0015).
// ------------------------------------------------------------------------------------------------

void jllama_strings_free(char **strings, size_t count) {
    if (strings == nullptr) {
        return;
    }
    for (size_t i = 0; i < count; ++i) {
        std::free(strings[i]);
    }
    std::free(strings);
}

jllama_status jllama_rpc_server_serve(const char *host, int port, int threads, const char *cache_dir,
                                      const char *devices) {
    if (const jllama_status refused = refused_in_log_callback("jllama_rpc_server_serve"); refused != JLLAMA_STATUS_OK) {
        return refused;
    }
    jllama::load_backend_modules(); // backend_modules.hpp: a host without a JVM
    if (host == nullptr || devices == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "host and devices must not be null");
    }
    if (!jllama::rpc::is_ipv4_literal(host)) {
        // ggml-rpc binds with inet_addr: a host name returned at once, as a server that never listened (TODO R9)
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT,
                    (std::string("host '") + host + "' is not an IPv4 literal such as 127.0.0.1 or 0.0.0.0").c_str());
    }
    if (port < 0 || port > 65535) {
        // ggml-rpc writes the port into a 16-bit field: 112659 bound 47123 (TODO C3). 0 is the system's pick,
        // which jllama_rpc_server_port() names (TODO X1-13)
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT,
                    ("port must be between 0 and 65535, got " + std::to_string(port)).c_str());
    }
    if (threads < 1) {
        // ggml-rpc takes a size_t: 0 and -1 were 0 and SIZE_MAX threads of the served CPU device (TODO C13)
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT,
                    ("threads must be at least 1, got " + std::to_string(threads)).c_str());
    }
    try {
        // inside the try: its bookkeeping allocates, and a std::bad_alloc must not leave this C function
        rpc_serving_scope serving;
        const bool has_cache = cache_dir != nullptr && cache_dir[0] != '\0';
        if (has_cache) {
            // ggml-rpc writes into the directory and creates nothing; upstream's rpc-server creates it before
            // the server starts (TODO W6). The name is UTF-8, as every path of this API.
            std::error_code ec;
            const std::filesystem::path dir = std::filesystem::u8path(cache_dir);
            std::filesystem::create_directories(dir, ec);
            if (!std::filesystem::is_directory(dir)) {
                return fail(JLLAMA_STATUS_ERROR, (std::string("the RPC tensor cache directory cannot be created: ") +
                                                  cache_dir + (ec ? " (" + ec.message() + ")" : std::string()))
                                                     .c_str());
            }
        }
        const std::string endpoint = std::string(host) + ":" + std::to_string(port);
        auto selected = jllama::rpc::server_devices(jllama::rpc::split_endpoints(devices));
        if (selected.empty()) {
            throw std::runtime_error("no device to serve over RPC");
        }
        if (auto *hook = g_rpc_serve_hook.load()) {
            hook();
        }
        if (!serving.wait_for_older_serves()) {
            return fail(JLLAMA_STATUS_ERROR,
                        "an RPC server already runs in this process (one per process): stop it first");
        }
        if (serving.stop_requested()) {
            t_last_error.clear();
            return JLLAMA_STATUS_OK; // stopped before the server started
        }
        if (auto *hook = g_rpc_start_hook.load()) {
            hook();
        }
        // Blocks until jllama_rpc_server_stop(), or returns at once when the socket cannot be bound -- which
        // ggml's void function does not say, and a caller on one thread could not tell from a stop: a server
        // that never ran returned OK (TODO C2). A watcher notes whether it ever listened.
        std::atomic<bool> listened{false};
        std::atomic<bool> returned{false};
        std::thread watcher([&listened, &returned]() {
            while (!returned.load()) {
                if (jllama_rpc_server_listening()) {
                    listened.store(true);
                    return;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        });
        struct watcher_join {
            std::thread &thread;
            std::atomic<bool> &done;
            ~watcher_join() {
                done.store(true);
                thread.join();
            }
        };
        {
            watcher_join join{watcher, returned};
            jllama::rpc::rpc_proc<decltype(&ggml_backend_rpc_start_server)>("ggml_backend_rpc_start_server")(
                endpoint.c_str(), has_cache ? cache_dir : nullptr, static_cast<size_t>(threads), selected.size(),
                selected.data());
        }
        if (!listened.load() && !serving.stop_requested()) {
            const std::string message = "the RPC server did not listen on " + endpoint +
                                        " (is the port in use, or the host not an IPv4 address of this machine?)";
            return fail(JLLAMA_STATUS_ERROR, message.c_str());
        }
        t_last_error.clear();
        return JLLAMA_STATUS_OK;
    } catch (const std::exception &e) {
        return fail(JLLAMA_STATUS_ERROR, e.what());
    } catch (...) {
        return fail(JLLAMA_STATUS_ERROR, "unknown C++ exception");
    }
}

jllama_status jllama_rpc_server_stop(void) {
    // a C host's first RPC call may be this one: without the modules the RPC proc cannot be resolved,
    // and a stop without a serve, which the header calls a no-op, failed in a modular build
    jllama::load_backend_modules(); // backend_modules.hpp: a host without a JVM
    try {
        auto *stop_server =
            jllama::rpc::rpc_proc<decltype(&ggml_backend_rpc_stop_server)>("ggml_backend_rpc_stop_server");
        rpc_serve_state &state = rpc_serve();
        std::unique_lock<std::mutex> lock(state.mutex);
        // The serves in progress now; one that starts later gets a greater id and is not meant.
        const std::uint64_t target = state.next_id - 1;
        if (!state.active.empty()) {
            state.stop_up_to = std::max(state.stop_up_to, target);
        }
        if (state.active.empty() || t_in_rpc_serve) {
            // Nothing to wait for: none runs, or this is the serving thread itself, before ggml's
            // server started (serve sees the request and does not start it).
            stop_server();
            t_last_error.clear();
            return JLLAMA_STATUS_OK;
        }
        if (auto *hook = g_rpc_stop_hook.load()) {
            lock.unlock();
            hook();
            lock.lock();
        }
        const auto deadline = std::chrono::steady_clock::now() + RPC_STOP_TIMEOUT;
        for (;;) {
            if (!serving_up_to(state, target)) {
                t_last_error.clear();
                return JLLAMA_STATUS_OK;
            }
            // Under the mutex, so a serve that starts now registers only afterwards and then binds,
            // which clears ggml's flag: the stop reaches the serves it is for. Repeated, because it is
            // lost while their socket is not bound yet.
            stop_server();
            const auto next = std::min(std::chrono::steady_clock::now() + RPC_STOP_RETRY, deadline);
            if (state.ended.wait_until(lock, next, [&state, target]() { return !serving_up_to(state, target); })) {
                t_last_error.clear();
                return JLLAMA_STATUS_OK;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                return fail(JLLAMA_STATUS_ERROR, "the RPC server did not stop within 30 s of the stop request");
            }
        }
    } catch (const std::exception &e) {
        return fail(JLLAMA_STATUS_ERROR, e.what());
    } catch (...) {
        return fail(JLLAMA_STATUS_ERROR, "jllama_rpc_server_stop: an exception that is no std::exception");
    }
}

bool jllama_rpc_server_listening(void) {
    try {
        return jllama::rpc::rpc_proc<decltype(&ggml_backend_rpc_server_listening)>(
            "ggml_backend_rpc_server_listening")();
    } catch (...) {
        return false;
    }
}

int jllama_rpc_server_port(void) {
    try {
        return jllama::rpc::rpc_proc<decltype(&ggml_backend_rpc_server_port)>("ggml_backend_rpc_server_port")();
    } catch (...) {
        return 0;
    }
}

jllama_status jllama_rpc_server_devices(const char *devices, char ***names, size_t *count) {
    jllama::load_backend_modules(); // backend_modules.hpp: a host without a JVM
    if (devices == nullptr || names == nullptr || count == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "devices, names and count must not be null");
    }
    *names = nullptr;
    *count = 0;
    try {
        const auto selected = jllama::rpc::server_devices(jllama::rpc::split_endpoints(devices));
        std::vector<std::string> selected_names;
        selected_names.reserve(selected.size());
        for (ggml_backend_dev_t dev : selected) {
            selected_names.emplace_back(ggml_backend_dev_name(dev));
        }
        *names = copy_out_all(selected_names);
        *count = selected.size();
        t_last_error.clear();
        return JLLAMA_STATUS_OK;
    } catch (const std::exception &e) {
        return fail(JLLAMA_STATUS_ERROR, e.what());
    } catch (...) {
        return fail(JLLAMA_STATUS_ERROR, "unknown C++ exception");
    }
}

// ------------------------------------------------------------------------------------------------
// Text to speech (tts_engine.h).
// ------------------------------------------------------------------------------------------------

void jllama_bytes_free(unsigned char *bytes) { std::free(bytes); }

jllama_status jllama_tts_load(const char *model_path, const char *mmproj_path, int n_gpu_layers, int n_threads,
                              jllama_tts_model **out) {
    if (const jllama_status refused = refused_in_log_callback("jllama_tts_load"); refused != JLLAMA_STATUS_OK) {
        return refused;
    }
    jllama::load_backend_modules();         // backend_modules.hpp: a host without a JVM
    const jllama::c_numeric_locale numbers; // numeric_locale.hpp
    if (model_path == nullptr || mmproj_path == nullptr || out == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "model_path, mmproj_path and out must not be null");
    }
    *out = nullptr;
    try {
        std::string err;
        jllama_tts::tts_engine *engine = jllama_tts::engine_init(model_path, mmproj_path, n_gpu_layers, n_threads, err);
        if (engine == nullptr) {
            return fail(JLLAMA_STATUS_ERROR, err.c_str());
        }
        *out = reinterpret_cast<jllama_tts_model *>(engine);
        t_last_error.clear();
        return JLLAMA_STATUS_OK;
    } catch (const std::exception &e) {
        return fail(JLLAMA_STATUS_ERROR, e.what());
    } catch (...) {
        return fail(JLLAMA_STATUS_ERROR, "unknown C++ exception");
    }
}

jllama_status jllama_tts_synthesize(jllama_tts_model *tts, const char *text, const char *speaker_reference_path,
                                    const char *lang, int max_frames, int top_k, unsigned int seed, unsigned char **wav,
                                    size_t *length) {
    return jllama_tts_synthesize_voice(tts, text, speaker_reference_path, lang, nullptr, max_frames, top_k, seed, wav,
                                       length);
}

jllama_status jllama_tts_synthesize_voice(jllama_tts_model *tts, const char *text, const char *speaker_reference_path,
                                          const char *lang, const char *voice, int max_frames, int top_k,
                                          unsigned int seed, unsigned char **wav, size_t *length) {
    return jllama_tts_synthesize_temperature(tts, text, speaker_reference_path, lang, voice, max_frames, top_k, seed,
                                             -1.0f, wav, length);
}

jllama_status jllama_tts_synthesize_temperature(jllama_tts_model *tts, const char *text,
                                                const char *speaker_reference_path, const char *lang, const char *voice,
                                                int max_frames, int top_k, unsigned int seed, float temperature,
                                                unsigned char **wav, size_t *length) {
    jllama_tts_options options;
    jllama_tts_options_init(&options);
    options.speaker_reference_path = speaker_reference_path;
    options.lang = lang;
    options.voice = voice;
    options.max_frames = max_frames;
    options.top_k = top_k;
    options.seed = seed;
    options.temperature = temperature;
    return jllama_tts_synthesize_options(tts, text, &options, wav, length);
}

void jllama_tts_options_init_size(jllama_tts_options *options, size_t size) {
    if (options == nullptr || size < sizeof(size_t)) {
        return;
    }
    const jllama_tts::synthesis_options defaults;
    jllama_tts_options full;
    full.struct_size = std::min(size, sizeof(jllama_tts_options));
    full.speaker_reference_path = nullptr;
    full.lang = nullptr;
    full.voice = nullptr;
    full.max_frames = defaults.max_frames;
    full.top_k = defaults.top_k;
    full.seed = defaults.seed;
    full.temperature = defaults.temperature;
    full.top_p = defaults.top_p;
    full.repeat_penalty = defaults.repeat_penalty;
    full.speed = defaults.speed;
    full.loudness = defaults.loudness;
    full.speaker_reference_text = nullptr;
    full.cfg_scale = defaults.cfg_scale;
    full.flow_steps = defaults.flow_steps;
    full.raw_prompt = defaults.raw_prompt ? 1 : 0;
    // an older caller's struct is shorter: its bytes only
    std::memcpy(options, &full, full.struct_size);
}

jllama_status jllama_tts_synthesize_options(jllama_tts_model *tts, const char *text, const jllama_tts_options *options,
                                            unsigned char **wav, size_t *length) {
    const jllama::c_numeric_locale numbers; // numeric_locale.hpp
    if (tts == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "TextToSpeech handle is null");
    }
    if (text == nullptr || wav == nullptr || length == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "text, wav and length must not be null");
    }
    // The caller's struct may be one of an older header: only its first struct_size bytes are its
    // own, the rest keeps the defaults. A size that does not even hold the field itself is no struct.
    jllama_tts_options given;
    jllama_tts_options_init(&given);
    if (options != nullptr) {
        // the size of some version of the header: up to loudness (6.1.0's first), speaker_reference_text,
        // cfg_scale and flow_steps, raw_prompt -- or a later, longer one. Another size would cut a field
        // (half a pointer read as one).
        const size_t size = options->struct_size;
        const bool known = size == offsetof(jllama_tts_options, speaker_reference_text) ||
                           size == offsetof(jllama_tts_options, cfg_scale) ||
                           size == offsetof(jllama_tts_options, raw_prompt) || size >= sizeof(jllama_tts_options);
        if (!known) {
            return fail(JLLAMA_STATUS_INVALID_ARGUMENT,
                        "options->struct_size must be sizeof(jllama_tts_options) of some version of jllama_api.h, "
                        "see jllama_tts_options_init");
        }
        std::memcpy(&given, options, std::min(options->struct_size, sizeof(jllama_tts_options)));
    }
    *wav = nullptr;
    *length = 0;
    try {
        jllama_tts::synthesis_options synthesis;
        synthesis.speaker_reference_path = given.speaker_reference_path != nullptr ? given.speaker_reference_path : "";
        synthesis.lang = given.lang != nullptr ? given.lang : "";
        synthesis.voice = given.voice != nullptr ? given.voice : "";
        synthesis.max_frames = given.max_frames;
        synthesis.top_k = given.top_k;
        synthesis.seed = given.seed;
        synthesis.temperature = given.temperature;
        synthesis.top_p = given.top_p;
        synthesis.repeat_penalty = given.repeat_penalty;
        synthesis.speed = given.speed;
        synthesis.loudness = given.loudness;
        synthesis.speaker_reference_text = given.speaker_reference_text != nullptr ? given.speaker_reference_text : "";
        synthesis.cfg_scale = given.cfg_scale;
        synthesis.flow_steps = given.flow_steps;
        synthesis.raw_prompt = given.raw_prompt != 0;
        std::vector<uint8_t> bytes;
        std::string err;
        bool request_fault = false;
        if (!jllama_tts::engine_synthesize(reinterpret_cast<jllama_tts::tts_engine *>(tts), text, synthesis, bytes, err,
                                           &request_fault)) {
            return fail(request_fault ? JLLAMA_STATUS_INVALID_REQUEST : JLLAMA_STATUS_ERROR, err.c_str());
        }
        auto *out = static_cast<unsigned char *>(std::malloc(std::max<size_t>(bytes.size(), 1)));
        if (out == nullptr) {
            throw std::bad_alloc();
        }
        std::memcpy(out, bytes.data(), bytes.size());
        *wav = out;
        *length = bytes.size();
        t_last_error.clear();
        return JLLAMA_STATUS_OK;
    } catch (const std::exception &e) {
        return fail(JLLAMA_STATUS_ERROR, e.what());
    } catch (...) {
        return fail(JLLAMA_STATUS_ERROR, "unknown C++ exception");
    }
}

jllama_status jllama_tts_supports_speaker_reference(const jllama_tts_model *tts, bool *supported) {
    if (tts == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "TextToSpeech handle is null");
    }
    if (supported == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "supported must not be null");
    }
    *supported = jllama_tts::engine_supports_speaker_reference(reinterpret_cast<const jllama_tts::tts_engine *>(tts));
    t_last_error.clear();
    return JLLAMA_STATUS_OK;
}

jllama_status jllama_tts_voices(const jllama_tts_model *tts, char ***names, size_t *count) {
    if (tts == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "TextToSpeech handle is null");
    }
    if (names == nullptr || count == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "names and count must not be null");
    }
    *names = nullptr;
    *count = 0;
    try {
        const auto &voices = jllama_tts::engine_voices(reinterpret_cast<const jllama_tts::tts_engine *>(tts));
        *names = copy_out_all(voices);
        *count = voices.size();
        t_last_error.clear();
        return JLLAMA_STATUS_OK;
    } catch (const std::exception &e) {
        return fail(JLLAMA_STATUS_ERROR, e.what());
    } catch (...) {
        return fail(JLLAMA_STATUS_ERROR, "unknown C++ exception");
    }
}

void jllama_tts_free(jllama_tts_model *tts) {
    jllama_tts::engine_free(reinterpret_cast<jllama_tts::tts_engine *>(tts));
}

// ------------------------------------------------------------------------------------------------
// Fine-tuning (train_engine.h).
// ------------------------------------------------------------------------------------------------

jllama_status jllama_finetune(const char *config_json) {
    if (const jllama_status refused = refused_in_log_callback("jllama_finetune"); refused != JLLAMA_STATUS_OK) {
        return refused;
    }
    jllama::load_backend_modules();         // backend_modules.hpp: a host without a JVM
    const jllama::c_numeric_locale numbers; // numeric_locale.hpp
    if (config_json == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "config_json must not be null");
    }
    try {
        std::string err;
        const auto outcome = jllama_train::finetune_json(config_json, err);
        if (outcome != jllama_train::finetune_outcome::done) {
            return fail(outcome == jllama_train::finetune_outcome::refused ? JLLAMA_STATUS_INVALID_ARGUMENT
                                                                           : JLLAMA_STATUS_ERROR,
                        err.c_str());
        }
        t_last_error.clear();
        return JLLAMA_STATUS_OK;
    } catch (const std::exception &e) {
        return fail(JLLAMA_STATUS_ERROR, e.what());
    } catch (...) {
        return fail(JLLAMA_STATUS_ERROR, "unknown C++ exception during fine-tuning");
    }
}

jllama_status jllama_set_cpu_moe_batched(bool batched) {
    jllama::load_backend_modules(); // backend_modules.hpp: a host without a JVM
    try {
        jllama::engine::set_cpu_moe_batched(batched);
        t_last_error.clear();
        return JLLAMA_STATUS_OK;
    } catch (const std::exception &e) {
        return fail(JLLAMA_STATUS_ERROR, e.what());
    } catch (...) {
        return fail(JLLAMA_STATUS_ERROR, "unknown C++ exception");
    }
}

jllama_status jllama_get_cpu_moe_batched(bool *batched) {
    jllama::load_backend_modules(); // backend_modules.hpp: a host without a JVM
    if (batched == nullptr) {
        return fail(JLLAMA_STATUS_INVALID_ARGUMENT, "batched must not be null");
    }
    try {
        *batched = jllama::engine::cpu_moe_batched();
        t_last_error.clear();
        return JLLAMA_STATUS_OK;
    } catch (const std::exception &e) {
        return fail(JLLAMA_STATUS_ERROR, e.what());
    } catch (...) {
        return fail(JLLAMA_STATUS_ERROR, "unknown C++ exception");
    }
}

jllama_status jllama_set_log_callback(jllama_log_fn callback, void *user_data) {
    if (const jllama_status refused = refused_in_log_callback("jllama_set_log_callback"); refused != JLLAMA_STATUS_OK) {
        return refused;
    }
    try {
        std::lock_guard<std::mutex> lk(g_set_log_callback_mutex);
        // one swap: the lines queued before it reach the previous callback, which is not called again
        // once set_log_sink returned (a null callback drains to it synchronously)
        std::unique_ptr<log_target> next(callback != nullptr ? new log_target{callback, user_data} : nullptr);
        jllama::engine::set_log_sink(next != nullptr ? log_adapter : nullptr, next.get());
        delete g_log_target;
        g_log_target = next.release();
        t_last_error.clear();
        return JLLAMA_STATUS_OK;
    } catch (const std::exception &e) {
        return fail(JLLAMA_STATUS_ERROR, e.what());
    } catch (...) {
        return fail(JLLAMA_STATUS_ERROR, "unknown C++ exception");
    }
}

} // extern "C"
