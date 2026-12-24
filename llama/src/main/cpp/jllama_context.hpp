// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

#pragma once

// jllama_context.hpp — the native model handle, with no JNI in it.
//
// jllama_context is what both call paths into this library hold: the Java side as the `ctx` jlong
// field of LlamaModel, a C consumer as the opaque `jllama_model *` of jllama_api.h. Everything here
// is JNI-free on purpose -- the C API (jllama_api.cpp) and the engine behind both paths
// (jllama_engine.cpp) include this header; jni_helpers.hpp includes it and adds the Java-handle
// half of the user-reference protocol (acquire_jllama_context_impl reads the field).
//
// Include order: upstream server headers (server-context.h, server-queue.h, server-task.h,
// server-common.h, server-chat.h) must be included by the translation unit BEFORE this header.

#include <atomic>
#include <condition_variable>
#include <map>
#include <set>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>

// ---------------------------------------------------------------------------
// jllama_context
//
// Owns a server_context (value member, pimpl inside) and the background
// worker thread.  Stored as the Java-side `ctx` (jlong) pointer, and handed
// to C callers as the opaque jllama_model of jllama_api.h.
// ---------------------------------------------------------------------------
struct jllama_context {
    server_context server; // value member (pimpl inside)
    // The upstream HTTP route handlers over `server`, for endpoints this layer forwards to upstream
    // instead of re-implementing them (`handleSystemOne` -> `post_systemone`). Constructed before
    // `server.load_model()`, as upstream does: its constructor registers a sleeping-state callback,
    // and upstream relies on that callback running before the server's own, which frees the model.
    // Declared after `server`, so it is destroyed first. Null in vocab-only mode.
    std::unique_ptr<server_routes> routes;
    std::thread worker;
    bool vocab_only = false;
    // Whether the server evaluates an embedding input whole in one batch, its media next to its text
    // (use_mixed_batch() and !can_split() of server-context.cpp: no memory, or no causal attention and no
    // last-token pooling): such an input may end with its media, any other may not (patches/0054).
    bool embeds_media_in_one_batch = false;
    std::atomic<bool> worker_ready{false};
    // set by the worker once start_loop() has returned: free() terminates the loop until then (until
    // b13090 a terminate() before start_loop() set its running flag was lost; #33901 keeps it since b13091)
    std::atomic<bool> worker_done{false};

    // Cached after load_model() and set again by every wake (a sleep replaced the model it came from).
    // Atomic: every call wakes the server and writes it, from whichever thread the call is on, while
    // other calls read it (TODO CC6); the value a call reads is the one of the model it holds awake.
    std::atomic<const llama_vocab *> vocab{nullptr};
    // Non-null only in vocab-only mode (bypasses server_context entirely).
    llama_model *vocab_only_model = nullptr;

    // The host's video decoder (jllama::engine::video_decoder_host), when the model was loaded with
    // one: the server keeps a pointer into it for every later load_model() (a wake from the idle
    // sleep runs one), so it lives as long as the context. Destroyed with the context, which runs
    // the host's release callback. Declared after `server` on purpose: nothing decodes during the
    // server's destruction.
    std::shared_ptr<void> video_decoder;

    // The relay of the caller's load-progress callback (jllama_engine.cpp): the server keeps a
    // pointer to it for every later load_model(), so it lives as long as the context.
    std::shared_ptr<void> load_progress;

    // The owner id of the --log-file this load opened (jllama_engine.cpp); 0 when none. Freeing the
    // context closes the file if it still owns it.
    std::uint64_t log_file_owner = 0;

    // configure() was called: wake_server() applies its thread counts and similarity again where a
    // resume from the idle sleep built the context and the slot scheduler from the load-time params.
    // Decided by the values, not by the context's address: a rebuilt context can be allocated where
    // the freed one was. tuning_mutex orders configure()'s writes of params' three values with
    // wake_server()'s reads of them.
    std::atomic<bool> configured{false};
    std::mutex tuning_mutex;

    // Saved copy of common_params used to load the model.
    // Required by server_schema::eval_llama_cmpl_schema which takes common_params&.
    common_params params;

    // Per-streaming-task response readers, keyed by task id.
    // Guarded by readers_mutex.
    std::mutex readers_mutex;
    // shared_ptr (not unique_ptr): the streaming receive paths copy the reader out under
    // readers_mutex and then call next() *without* the lock, so a concurrent close()/erase
    // that removes the map entry must not free a reader still in use — the receiver's copy
    // keeps it alive until next() returns.
    std::map<int, std::shared_ptr<server_response_reader>> readers;
    // The tasks a receive is waiting in next() for, guarded by readers_mutex: a reader is not safe for
    // two threads at once, so a second receive of the same task is refused while one runs (TODO E7).
    std::set<int> receiving;

    // In-flight call reference count (JNI entry points and C API calls alike), for safe teardown. close() waits for
    // this to reach 0 before tearing down the worker/models and deleting the context, so a concurrent inference/receive
    // call can never dereference freed state (close()-vs-inference use-after-free, close()-during-streaming hang).
    // acquire_jllama_context_impl increments it; the jllama_context_guard (set up by REQUIRE_SERVER_CONTEXT) decrements
    // it on scope exit.
    std::atomic<int> users{0};
    // Set by delete() (teardown) so any in-flight reader parked in next()/wait_for_all()
    // observes a stop signal and unwinds instead of polling forever (which would otherwise
    // keep `users` > 0 and hang close()). The streaming/blocking should_stop lambdas read this.
    std::atomic<bool> closing{false};
    // Serializes the "last user released" notification (paired with cv). The users
    // decrement in release_jllama_context_impl happens UNDER this lock so delete()'s
    // cv.wait cannot observe users==0 and free m/cv before the releaser finishes
    // touching them (otherwise a use-after-free on the condvar/mutex themselves).
    std::mutex m;
    std::condition_variable cv;
};

// Removes the streaming reader entry for `id_task` under the readers_mutex.
// No-op if the id is not in the map. Used to release the JNI side of a
// completed, cancelled, or failed streaming task.
inline void erase_reader(jllama_context *jctx, int id_task) {
    std::lock_guard<std::mutex> lk(jctx->readers_mutex);
    jctx->readers.erase(id_task);
}

// The user-reference acquire on a handle that is already known to be live -- what the C API
// does with the pointer its caller holds (a C caller owns the handle's lifetime; jllama_model_free
// still waits for in-flight calls, the way close() does for JNI calls). The JNI entry points go
// through acquire_jllama_context_impl (jni_helpers.hpp), which reads the handle from the Java
// field under g_ctx_mutex so a close() that nulled it is never raced.
[[nodiscard]] inline jllama_context *acquire_jllama_context(jllama_context *jctx) {
    if (jctx != nullptr) {
        jctx->users.fetch_add(1, std::memory_order_relaxed);
    }
    return jctx;
}

inline void release_jllama_context_impl(jllama_context *jctx) {
    if (jctx == nullptr) {
        return;
    }
    // Decrement under jctx->m so delete()'s cv.wait (which holds jctx->m while checking the
    // predicate) cannot observe users==0 and free m/cv before this releaser has finished
    // notifying — that would be a use-after-free on the condvar/mutex themselves.
    std::lock_guard<std::mutex> lk(jctx->m);
    // fetch_sub returns the previous value; when it was 1 we just dropped the last reference.
    if (jctx->users.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        jctx->cv.notify_all();
    }
}

// RAII guard: releases the jllama_context user reference at scope exit, including
// on early return. REQUIRE_SERVER_CONTEXT (JNI) and the C API's calls use it so every
// entry point is covered.
// Keeping the server awake for the length of one call (llama.cpp b12387, upstream #32133).
//
// Since that change server_queue::wait_until_no_sleep() counts its caller as "in flight" and the
// idle timer does not put the server to sleep while the count is positive; the caller gives the
// count back with release_inflight(). Upstream's HTTP handlers do that in the destructor of their
// response generator. Without the release a model loaded with --sleep-idle-seconds never slept
// again after its first request, silently.
//
// An operation here wakes the server more than once (wake_server() before it reads the metadata
// and tokenizes, wake_and_post() before it posts), so the count is held once per call: the first wake
// keeps it, a later wake of the same queue gives its extra count back at once, and the call's
// user-reference guard below releases it when the call returns. That also closes the window upstream
// fixed -- the server cannot go to sleep between the wake and the use of its state.
//
// The hold belongs to the call, not to the thread: calls nest on one thread, since a request decodes its
// media on its own thread (patches/0094) and a host's video decoder may call the library from there (the
// JNI shell's guard around the C API's is another nesting). A hold kept per thread was given back by the
// nested call when it returned -- the request's own, while it still decoded -- and the idle timer then put
// the model to sleep and freed the projector under the running tokenization (a crash). Every guard is a
// frame now; a wake holds its count in the innermost frame, which gives back only what it took.
struct jllama_awake_frame {
    server_queue *queue = nullptr;
    jllama_awake_frame *outer = nullptr;
};

inline thread_local jllama_awake_frame *jllama_awake_current = nullptr;

inline void jllama_hold_server_awake(server_queue &queue) {
    queue.wait_until_no_sleep();
    jllama_awake_frame *frame = jllama_awake_current;
    if (frame == nullptr) {
        // outside every call: nothing would give the count back, and the model would never sleep again
        queue.release_inflight();
        return;
    }
    if (frame->queue == &queue) {
        queue.release_inflight(); // this call already holds its count
        return;
    }
    if (frame->queue != nullptr) {
        frame->queue->release_inflight(); // a call holds the one queue it woke last
    }
    frame->queue = &queue;
}

struct jllama_context_guard {
    jllama_context *ptr;
    jllama_awake_frame frame;

    explicit jllama_context_guard(jllama_context *context) : ptr(context), frame{nullptr, jllama_awake_current} {
        jllama_awake_current = &frame;
    }
    ~jllama_context_guard() {
        // before the user reference goes: the queue belongs to the context it keeps alive
        if (frame.queue != nullptr) {
            frame.queue->release_inflight();
        }
        jllama_awake_current = frame.outer;
        release_jllama_context_impl(ptr);
    }
    jllama_context_guard(const jllama_context_guard &) = delete;
    jllama_context_guard &operator=(const jllama_context_guard &) = delete;
};
