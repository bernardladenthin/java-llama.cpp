// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
// SPDX-FileCopyrightText: 2023-2025 Konstantin Herud
//
// SPDX-License-Identifier: MIT

#include "jllama.h"

#include "llama.h"
#include "log.h"
#include "server-context.h"
#include "server-queue.h"
#include "server-task.h"
#include "server-common.h"
#include "server-chat.h"
#include "utils.hpp"
#include "jni_helpers.hpp"
#include "jllama_engine.hpp"
#include "jllama_api.h"
#include "log_helpers.hpp"
#include "backend_modules.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <ctime>
#include <functional>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

// Guards the Java -> native jllama_context handle so acquire_jllama_context_impl (every entry
// point) and delete() (close) cannot race on the same field. Declared extern in jni_helpers.hpp.
// Defined here at file scope (external linkage) so the header's extern reference resolves.
std::mutex g_ctx_mutex;

// We store some references to Java classes and their fields/methods here to speed up things for later and to fail
// early on if anything can't be found. This happens when the JVM loads the shared library (see `JNI_OnLoad`).
// The references remain valid throughout the whole life of the shared library, on `JNI_OnUnload` they are released.

// Forward-declared here (defined with external linkage below, after the anonymous namespace
// closes) so the in-namespace call sites below can see it before its definition point, and so
// native_server.cpp — which forward-declares it the same way — can link against it.
std::string parse_jstring(JNIEnv *env, jstring java_string);

namespace {

// N_PARALLEL_AUTO / N_PARALLEL_DEFAULT moved to jllama_engine.cpp with the load.

// jllama_context is defined in jllama_context.hpp (via jni_helpers.hpp).

JavaVM *g_vm = nullptr;

// classes
jclass c_standard_charsets = nullptr;
jclass c_string = nullptr;
jclass c_biconsumer = nullptr;
jclass c_llama_error = nullptr;
jclass c_llama_invalid_request = nullptr;
jclass c_log_level = nullptr;
jclass c_log_format = nullptr;
jclass c_error_oom = nullptr;

// constructors
// String(byte[], String charsetName) — the standard-UTF-8-safe way to build a
// Java String from native bytes (NewStringUTF expects Modified UTF-8 and is
// spec-invalid for supplementary-plane characters such as 4-byte emoji).
jmethodID cc_string_bytes_charset = nullptr;

// methods
jmethodID m_get_bytes = nullptr;
jmethodID m_biconsumer_accept = nullptr;

// fields
// LlamaModel.ctx, looked up at the first native call of a LlamaModel and not in JNI_OnLoad: FindClass and
// GetFieldID both initialize the class on HotSpot, and JNI_OnLoad initializing LlamaModel deadlocked a load
// another class started (TextToSpeech, RpcServer, LlamaQuantizer, ...) against a `new LlamaModel` on a
// second thread -- the first held the loader's lock inside System.load and waited for LlamaModel's static
// block, which waited for that lock (LoaderClassInitDeadlockTest). Racing first calls store the same id.
std::atomic<jfieldID> g_model_pointer{nullptr};
jfieldID f_utf_8 = nullptr;
jfieldID f_log_level_debug = nullptr;
jfieldID f_log_level_info = nullptr;
jfieldID f_log_level_warn = nullptr;
jfieldID f_log_level_error = nullptr;
jfieldID f_log_format_json = nullptr;
jfieldID f_log_format_text = nullptr;

// objects
jobject o_utf_8 = nullptr;
jobject o_log_level_debug = nullptr;
jobject o_log_level_info = nullptr;
jobject o_log_level_warn = nullptr;
jobject o_log_level_error = nullptr;
jobject o_log_format_json = nullptr;
jobject o_log_format_text = nullptr;

// ---------------------------------------------------------------------------
// JNI global-ref lifecycle tables
//
// Every entry here is promoted to a JNI global ref in JNI_OnLoad and released
// in JNI_OnUnload. Keep these in sync with the declarations above; ordering
// within each table only matters for the human reader.
// ---------------------------------------------------------------------------
static jclass *const g_global_class_refs[] = {
    &c_string, &c_biconsumer, &c_llama_error, &c_llama_invalid_request, &c_log_level, &c_log_format, &c_error_oom,
};

static jobject *const g_global_object_refs[] = {
    &o_utf_8,           &o_log_level_debug, &o_log_level_info,  &o_log_level_warn,
    &o_log_level_error, &o_log_format_json, &o_log_format_text,
};

// Maps every object that is fetched from a Java static field on load to the
// (class, field) pair it should be looked up from.
struct static_object_binding {
    jobject *target;
    jclass *cls;
    jfieldID *field;
};

static const static_object_binding g_static_object_bindings[] = {
    {&o_log_level_debug, &c_log_level, &f_log_level_debug},  {&o_log_level_info, &c_log_level, &f_log_level_info},
    {&o_log_level_warn, &c_log_level, &f_log_level_warn},    {&o_log_level_error, &c_log_level, &f_log_level_error},
    {&o_log_format_json, &c_log_format, &f_log_format_json}, {&o_log_format_text, &c_log_format, &f_log_format_text},
};

/**
 * Returns the jllama_context wrapper for the Java LlamaModel object.
 * Used by the delete path and any method that needs jctx directly.
 * Returns nullptr silently on a null handle (valid no-op for a destructor).
 */
/**
 * The id of LlamaModel.ctx, from the class of the LlamaModel a native method was called on (initialized,
 * since an instance exists). Throws jni_pending_exception with NoSuchFieldError pending when the classes
 * jar and the library disagree about the field.
 */
[[nodiscard]] static jfieldID model_pointer_field(JNIEnv *env, jobject obj) {
    jfieldID field = g_model_pointer.load(std::memory_order_acquire);
    if (field != nullptr) {
        return field;
    }
    jclass model_class = env->GetObjectClass(obj);
    field = env->GetFieldID(model_class, "ctx", "J");
    env->DeleteLocalRef(model_class);
    if (field == nullptr) {
        throw jni_pending_exception();
    }
    g_model_pointer.store(field, std::memory_order_release);
    return field;
}

[[nodiscard]] static jllama_context *get_jllama_context(JNIEnv *env, jobject obj) {
    return get_jllama_context_impl(env, obj, model_pointer_field(env, obj));
}

/**
 * Builds a Java String from raw standard-UTF-8 bytes via the cached
 * String(byte[], "UTF-8") constructor (see utf8_to_jstring_impl for why
 * NewStringUTF must not be used for payload text).
 */
[[nodiscard]] static jstring utf8_to_jstring(JNIEnv *env, const std::string &s) {
    return utf8_to_jstring_impl(env, s, c_string, cc_string_bytes_charset, o_utf_8);
}

/**
 * Serialises a json value to a Java String (UTF-8-safe on both the dump and
 * the JNI crossing; see json_to_jstring_impl).
 */
[[nodiscard]] static jstring json_to_jstring(JNIEnv *env, const json &j) {
    return json_to_jstring_impl(env, j, c_string, cc_string_bytes_charset, o_utf_8);
}

// Every model operation of LlamaModel is a shell over the C API (jllama_api.h): the Java arguments
// cross as C strings and arrays, the status comes back as a Java exception (throw_api_status), the
// out-strings as Java strings (api_string). The engine (jllama_engine.hpp) behind the C API is the
// one implementation; nothing in this file reads the server any more.

/**
 * Throws the Java exception a failed C API call maps to (jllama_last_error() carries the message).
 */
static void throw_api_status(JNIEnv *env, jllama_status status) {
    throw_utf8_impl(env, status == JLLAMA_STATUS_INVALID_REQUEST ? c_llama_invalid_request : c_llama_error,
                    jllama_last_error());
}

/** The handle a Java field holds, as the C API's opaque model. */
[[nodiscard]] static jllama_model *api(jllama_context *jctx) { return reinterpret_cast<jllama_model *>(jctx); }

/**
 * The Java string of a C API out-string (released here), or the Java exception of a failed call
 * and nullptr. Every string-returning shell ends in this.
 */
[[nodiscard]] static jstring api_string(JNIEnv *env, jllama_status status, char *response) {
    if (status != JLLAMA_STATUS_OK) {
        jllama_string_free(response);
        throw_api_status(env, status);
        return nullptr;
    }
    jstring result = utf8_to_jstring(env, response);
    jllama_string_free(response);
    return result;
}

/** The task id of a C API stream request, or the Java exception of a failed call and 0. */
[[nodiscard]] static jint api_task(JNIEnv *env, jllama_status status, int task_id) {
    if (status != JLLAMA_STATUS_OK) {
        throw_api_status(env, status);
        return 0;
    }
    return static_cast<jint>(task_id);
}

char **parse_string_array(JNIEnv *env, const jobjectArray string_array, const jsize length) {
    auto *const result = static_cast<char **>(malloc(length * sizeof(char *)));

    if (result == nullptr) {
        return nullptr;
    }

    for (jsize i = 0; i < length; i++) {
        // Default to a null slot so an OOM/early-exit path below (e.g. GetByteArrayElements
        // returning nullptr) cannot leave result[i] as uninitialized malloc garbage that
        // free_string_array would later free().
        result[i] = nullptr;
        auto *const javaString = static_cast<jstring>(env->GetObjectArrayElement(string_array, i));
        // A null array element (legal from a Java String[]) must not reach the getBytes call.
        if (javaString == nullptr) {
            result[i] = strdup("");
            continue;
        }
        // Use the standard-UTF-8 byte path (String.getBytes("UTF-8")), NOT GetStringUTFChars
        // which yields Modified-UTF8 (CESU-8) and would mangle non-BMP chars (emoji, many CJK
        // extensions) in model paths and rerank documents.
        jbyteArray bytes = (jbyteArray)env->CallObjectMethod(javaString, m_get_bytes, o_utf_8);
        // Clear any pending exception from the call (e.g. OOM) before making further JNI calls
        // in this loop — the JNI spec forbids most calls while an exception is pending. The
        // element degrades to "" like the other failure paths.
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            if (bytes != nullptr) {
                env->DeleteLocalRef(bytes);
                bytes = nullptr;
            }
        }
        if (bytes == nullptr) {
            result[i] = strdup("");
        } else {
            const jsize blen = env->GetArrayLength(bytes);
            jbyte *bytesElems = env->GetByteArrayElements(bytes, nullptr);
            if (bytesElems == nullptr) {
                // its OutOfMemoryError is pending: cleared, as the failed getBytes above, so the next element's
                // GetObjectArrayElement is no JNI call with an exception pending (TODO J6)
                env->ExceptionClear();
            }
            if (bytesElems != nullptr) {
                result[i] = static_cast<char *>(malloc(static_cast<size_t>(blen) + 1));
                if (result[i] != nullptr) {
                    memcpy(result[i], bytesElems, static_cast<size_t>(blen));
                    result[i][blen] = '\0';
                }
                env->ReleaseByteArrayElements(bytes, bytesElems, JNI_ABORT);
            }
            if (result[i] == nullptr) {
                result[i] = strdup("");
            }
        }
        // Each GetObjectArrayElement returns a fresh local ref; release it so a large
        // array (e.g. a rerank with many documents) cannot overflow the local-ref table.
        env->DeleteLocalRef(javaString);
        if (bytes != nullptr) {
            env->DeleteLocalRef(bytes);
        }
    }

    return result;
}

void free_string_array(char **array, jsize length) {
    if (array != nullptr) {
        for (jsize i = 0; i < length; i++) {
            free(array[i]);
        }
        free(array);
    }
}

/**
 * Since Java expects utf16 but std::strings are utf8, we can't directly use `env->NewString` or `env-NewString`,
 * but we directly send the bytes and do the conversion in Java. Unfortunately, there isn't a nice/standardized way to
 * do this conversion in C++
 */
jbyteArray parse_jbytes(JNIEnv *env, const std::string &string) {
    jsize length = string.size(); // NOLINT(*-narrowing-conversions)
    jbyteArray bytes = env->NewByteArray(length);
    env->SetByteArrayRegion(bytes, 0, length, reinterpret_cast<const jbyte *>(string.c_str()));
    return bytes;
}

/**
 * Map a llama.cpp log level to its Java enumeration option.
 */
jobject log_level_to_jobject(ggml_log_level level) {
    switch (level) {
    case GGML_LOG_LEVEL_ERROR:
        return o_log_level_error;
    case GGML_LOG_LEVEL_WARN:
        return o_log_level_warn;
    default:
    case GGML_LOG_LEVEL_INFO:
        return o_log_level_info;
    case GGML_LOG_LEVEL_DEBUG:
        return o_log_level_debug;
    }
}

/**
 * Returns the JNIEnv of the current thread.
 */
JNIEnv *get_jni_env() {
    JNIEnv *env = nullptr;
    if (g_vm == nullptr || g_vm->GetEnv(reinterpret_cast<void **>(&env), JNI_VERSION_1_6) != JNI_OK) {
        throw std::runtime_error("Thread is not attached to the JVM");
    }
    return env;
}

/**
 * Like get_jni_env() but returns nullptr instead of throwing when the calling
 * thread is not attached to the JVM. Used from the log callback, which can fire
 * on internal ggml/llama worker threads that were never AttachCurrentThread-ed —
 * throwing there would unwind through C call frames (undefined behavior).
 */
JNIEnv *get_jni_env_or_null() noexcept {
    JNIEnv *env = nullptr;
    if (g_vm == nullptr || g_vm->GetEnv(reinterpret_cast<void **>(&env), JNI_VERSION_1_6) != JNI_OK) {
        return nullptr;
    }
    return env;
}

/**
 * A JNIEnv for the current thread, attaching the thread to the JVM once if it is not attached yet.
 *
 * The log sink runs on common_log's worker thread, a plain std::thread that llama.cpp creates (and
 * re-creates on every pause/resume) and that has never seen the JVM. Until 5.2.x the trampoline
 * attached and detached per log line -- leak-free, but every attach creates a java.lang.Thread
 * object and fires the JVMTI thread events (measured: 13 lines of a failed load, 13 Thread objects),
 * which is noticeable at --verbose volumes. Now the attach lasts for the life of the thread: a
 * thread_local guard records it, and common_log's worker detaches right before it ends, through the
 * hook of patches/0100 (jni_detach_log_worker) -- in ordinary code, since a thread-local destructor runs
 * under the loader lock on Windows, where DetachCurrentThread runs Java code (TODO WN7). Every pause ends
 * the worker (--log-disable, --log-colors, a flush). The guard's destructor stays the fallback for a
 * thread the hook does not reach (a video decoder's, "jllama-video").
 * Attached as a daemon, so DestroyJavaVM never waits for the singleton
 * logger's worker; should the worker outlive the VM (llama.cpp leaks the common_log singleton on
 * purpose, common_log_main(), so its worker runs until the process ends, after DestroyJavaVM),
 * HotSpot's DetachCurrentThread returns as soon as it sees the VM has exited. A thread the JVM already owns (GetEnv ==
 * JNI_OK) is used as it is and never detached. Returns nullptr (nothing to log through) when the JVM is gone or refuses
 * the attach.
 */
namespace {
struct jni_thread_attachment {
    bool attached = false;
    ~jni_thread_attachment() {
        if (attached && g_vm != nullptr) {
            g_vm->DetachCurrentThread();
        }
    }
};
thread_local jni_thread_attachment t_jni_attachment;
} // namespace

JNIEnv *get_jni_env_attaching(const char *thread_name = "jllama-log-worker") noexcept {
    JNIEnv *env = nullptr;
    if (g_vm == nullptr) {
        return nullptr;
    }
    const jint res = g_vm->GetEnv(reinterpret_cast<void **>(&env), JNI_VERSION_1_6);
    if (res == JNI_OK) {
        return env;
    }
    if (res != JNI_EDETACHED) {
        return nullptr;
    }
    // the JVM copies the name; it shows in thread dumps instead of Thread-N
    JavaVMAttachArgs args = {JNI_VERSION_1_6, const_cast<char *>(thread_name), nullptr};
    if (g_vm->AttachCurrentThreadAsDaemon(reinterpret_cast<void **>(&env), &args) != JNI_OK) {
        return nullptr;
    }
    t_jni_attachment.attached = true;
    return env;
}

// common_log's worker calls this on its own thread right before it ends (patches/0100), after the last line
// it delivered: the thread leaves the JVM here, in ordinary code, and the guard's destructor has nothing
// left to do.
void jni_detach_this_thread() noexcept {
    if (t_jni_attachment.attached && g_vm != nullptr) {
        g_vm->DetachCurrentThread();
    }
    t_jni_attachment.attached = false;
}

void jni_detach_log_worker(void * /*user_data*/) noexcept { jni_detach_this_thread(); }

// The Java logger in force: the BiConsumer's global reference and the format, handed to the C API as
// the log callback's user data. common_log's swap (patches/0081) gives a line queued before setLogger to
// the previous state and every later line to the new one, and returns once the previous state is called
// no more, so setLogger releases it right after the swap -- no lock, no count of callbacks in flight.
struct java_logger {
    jobject callback; // a global reference
    bool json;
};
java_logger *g_java_logger = nullptr;
// Serializes setLogger callers against each other: each releases the state the swap replaced.
static std::mutex g_set_logger_mutex;

// Whether this thread is running the Java logger (jni_log_sink): setLogger from there would wait for the
// log worker it runs on, so it is refused.
thread_local bool t_in_java_logger = false;

// The C API's log callback over the Java logger (jllama_set_log_callback takes an int level; the values
// are ggml_log_level's). It runs on common_log's worker thread, where an exception ends the process
// (std::terminate): nothing leaves this function.
void jni_log_sink(int level_value, const char *text, void *user_data) {
    const auto *logger = static_cast<const java_logger *>(user_data);
    if (logger == nullptr || text == nullptr) {
        return;
    }
    const auto level = static_cast<ggml_log_level>(level_value);
    struct logger_scope {
        logger_scope() { t_in_java_logger = true; }
        ~logger_scope() { t_in_java_logger = false; }
    } scope;
    try {
        // common_log delivers from its own worker thread, which is not attached to the JVM; it is
        // attached once per worker thread and detached when that thread exits (see get_jni_env_attaching).
        JNIEnv *env = get_jni_env_attaching();
        if (env == nullptr) {
            return;
        }
        // The thread stays attached and has no Java frame, so local references would accumulate until it
        // exits: scope every call's references to a local frame.
        if (env->PushLocalFrame(4) != JNI_OK) {
            env->ExceptionClear(); // out of memory; drop this log line
            return;
        }
        // Log lines can embed payload text (prompts, model metadata), so the message must cross as
        // standard UTF-8, not Modified UTF-8.
        const std::string json_text = logger->json ? format_log_as_json(level, text, std::time(nullptr)) : "";
        jstring message = utf8_to_jstring(env, logger->json ? json_text.c_str() : text);
        if (message == nullptr) {
            env->ExceptionClear(); // allocation failed; drop this log line
        } else {
            jobject log_level = log_level_to_jobject(level);
            env->CallVoidMethod(logger->callback, m_biconsumer_accept, log_level, message);
            if (env->ExceptionCheck()) {
                env->ExceptionClear(); // a throwing logger must not poison the worker
            }
        }
        env->PopLocalFrame(nullptr);
    } catch (...) {
        // the line is lost, the process goes on
    }
}
} // namespace

/**
 * Convert a Java string to a std::string
 *
 * External linkage on purpose: native_server.cpp forward-declares this and calls it, so it
 * must live outside the anonymous namespace above (whose members have internal linkage and
 * are invisible to other translation units).
 */
std::string parse_jstring(JNIEnv *env, jstring java_string) {
    // A null receiver would make CallObjectMethod raise a pending JNI exception; bail out
    // cleanly so callers (e.g. parse_json_params) can surface their own error instead of
    // invoking ThrowNew under an already-pending exception.
    if (java_string == nullptr) {
        return std::string();
    }

    auto *const string_bytes = (jbyteArray)env->CallObjectMethod(java_string, m_get_bytes, o_utf_8);

    // CallObjectMethod may have raised a pending exception (e.g. OOM) leaving string_bytes
    // null; dereferencing it via GetArrayLength would be undefined behaviour. Clear the pending
    // exception (calling arbitrary JNI functions — including the caller's ThrowNew — with one
    // pending is not allowed by the JNI spec) and bail out so the caller (parse_json_params)
    // surfaces a parse error as a LlamaException instead of crashing.
    if (env->ExceptionCheck() || string_bytes == nullptr) {
        env->ExceptionClear();
        return std::string();
    }

    auto length = (size_t)env->GetArrayLength(string_bytes);
    jbyte *byte_elements = env->GetByteArrayElements(string_bytes, nullptr);
    if (byte_elements == nullptr) {
        // the JVM could not hand out the bytes (its OutOfMemoryError is pending): a string built from the null
        // pointer was undefined behaviour (TODO J6); handled like the failed getBytes above
        env->ExceptionClear();
        env->DeleteLocalRef(string_bytes);
        return std::string();
    }

    std::string string = std::string((char *)byte_elements, length);

    env->ReleaseByteArrayElements(string_bytes, byte_elements, JNI_ABORT);
    env->DeleteLocalRef(string_bytes);

    return string;
}

// Validates the jllama_context at every JNI entry point.  Declares both
// `jctx` and `ctx_server` in the caller's scope; returns the given sentinel
// (omit for void functions) if the model is not loaded.
#define REQUIRE_SERVER_CONTEXT(...)                                                                                    \
    jllama_context_guard _jctx_guard{acquire_jllama_context_impl(env, obj, model_pointer_field(env, obj))};            \
    if (!_jctx_guard.ptr) {                                                                                            \
        env->ThrowNew(c_llama_error, "Model is not loaded");                                                           \
        return __VA_ARGS__;                                                                                            \
    }                                                                                                                  \
    auto *jctx = _jctx_guard.ptr;                                                                                      \
    server_context *ctx_server = &jctx->server

/**
 * The VM calls JNI_OnLoad when the native library is loaded (for example, through `System.loadLibrary`).
 * `JNI_OnLoad` must return the JNI version needed by the native library.
 * In order to use any of the new JNI functions, a native library must export a `JNI_OnLoad` function that returns
 * `JNI_VERSION_1_2`. If the native library does not export a JNI_OnLoad function, the VM assumes that the library
 * only requires JNI version `JNI_VERSION_1_1`. If the VM does not recognize the version number returned by
 `JNI_OnLoad`, the VM will unload the library and act as if the library was never loaded.
 */
JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM *vm, void *reserved) try {
    g_vm = vm;
    JNIEnv *env = nullptr;

    if (JNI_OK != vm->GetEnv((void **)&env, JNI_VERSION_1_1)) {
        goto error;
    }

    // also done by the first C API call that needs a backend, for a host without a JVM (backend_modules.hpp)
    jllama::load_backend_modules();

    // find classes
    c_standard_charsets = env->FindClass("java/nio/charset/StandardCharsets");
    c_string = env->FindClass("java/lang/String");
    c_biconsumer = env->FindClass("java/util/function/BiConsumer");
    c_llama_error = env->FindClass("net/ladenthin/llama/exception/LlamaException");
    c_llama_invalid_request = env->FindClass("net/ladenthin/llama/exception/InvalidRequestException");
    c_log_level = env->FindClass("net/ladenthin/llama/value/LogLevel");
    c_log_format = env->FindClass("net/ladenthin/llama/args/LogFormat");
    c_error_oom = env->FindClass("java/lang/OutOfMemoryError");

    if (!(c_standard_charsets && c_string && c_biconsumer && c_llama_error && c_llama_invalid_request && c_log_level &&
          c_log_format && c_error_oom)) {
        goto error;
    }

    // Promote local class refs (from FindClass) to global refs in one pass.
    // c_standard_charsets is intentionally omitted: only used to look up
    // f_utf_8 in this function and never referenced again.
    for (jclass *p : g_global_class_refs) {
        *p = (jclass)env->NewGlobalRef(*p);
    }

    // find constructors
    cc_string_bytes_charset = env->GetMethodID(c_string, "<init>", "([BLjava/lang/String;)V");

    if (!cc_string_bytes_charset) {
        goto error;
    }

    // find methods
    m_get_bytes = env->GetMethodID(c_string, "getBytes", "(Ljava/lang/String;)[B");
    m_biconsumer_accept = env->GetMethodID(c_biconsumer, "accept", "(Ljava/lang/Object;Ljava/lang/Object;)V");

    if (!(m_get_bytes && m_biconsumer_accept)) {
        goto error;
    }

    // find fields
    f_utf_8 = env->GetStaticFieldID(c_standard_charsets, "UTF_8", "Ljava/nio/charset/Charset;");
    f_log_level_debug = env->GetStaticFieldID(c_log_level, "DEBUG", "Lnet/ladenthin/llama/value/LogLevel;");
    f_log_level_info = env->GetStaticFieldID(c_log_level, "INFO", "Lnet/ladenthin/llama/value/LogLevel;");
    f_log_level_warn = env->GetStaticFieldID(c_log_level, "WARN", "Lnet/ladenthin/llama/value/LogLevel;");
    f_log_level_error = env->GetStaticFieldID(c_log_level, "ERROR", "Lnet/ladenthin/llama/value/LogLevel;");
    f_log_format_json = env->GetStaticFieldID(c_log_format, "JSON", "Lnet/ladenthin/llama/args/LogFormat;");
    f_log_format_text = env->GetStaticFieldID(c_log_format, "TEXT", "Lnet/ladenthin/llama/args/LogFormat;");

    if (!(f_utf_8 && f_log_level_debug && f_log_level_info && f_log_level_warn && f_log_level_error &&
          f_log_format_json && f_log_format_text)) {
        goto error;
    }

    o_utf_8 = env->NewStringUTF("UTF-8");
    for (const auto &b : g_static_object_bindings) {
        *b.target = env->GetStaticObjectField(*b.cls, *b.field);
    }

    if (!(o_utf_8 && o_log_level_debug && o_log_level_info && o_log_level_warn && o_log_level_error &&
          o_log_format_json && o_log_format_text)) {
        goto error;
    }

    for (jobject *p : g_global_object_refs) {
        *p = env->NewGlobalRef(*p);
    }

    if (env->ExceptionCheck()) {
        env->ExceptionDescribe();
        goto error;
    }

    llama_backend_init();
    // the log worker leaves the JVM before it ends, not in a thread-local destructor (TODO WN7)
    common_log_set_worker_exit(common_log_main(), jni_detach_log_worker, nullptr);

    goto success;

error:
    return JNI_ERR;

success:
    return JNI_VERSION_1_6;
} catch (...) {
    // A function-try-block, not jni_guard_impl: this runs BEFORE c_llama_error is cached, so there
    // is no class to throw into Java with. Refusing to load is the only correct outcome — the JVM
    // surfaces it to the caller as an UnsatisfiedLinkError. (It is also the one shape that leaves
    // the goto/label flow above untouched.)
    return JNI_ERR;
}

/**
 * The VM calls `JNI_OnUnload` when the class loader containing the native library is garbage collected.
 * This function can be used to perform cleanup operations. Because this function is called in an unknown context
 * (such as from a finalizer), the programmer should be conservative on using Java VM services, and refrain from
 * arbitrary Java call-backs.
 * Note that `JNI_OnLoad` and `JNI_OnUnload` are two functions optionally supplied by JNI libraries, not exported from
 * the VM.
 */
JNIEXPORT void JNICALL JNI_OnUnload(JavaVM *vm, void *reserved) try {
    JNIEnv *env = nullptr;

    if (JNI_OK != vm->GetEnv((void **)&env, JNI_VERSION_1_6)) {
        return;
    }

    // Detach the sink first: this drains the queue through it, and the trampoline calls into Java with
    // the cached classes and the logger's reference, which are released only after it (until 2026-12-06
    // the classes went first, TODO J5). Every reference is nulled, so nothing can use a freed one.
    jllama_set_log_callback(nullptr, nullptr);
    common_log_set_worker_exit(common_log_main(), nullptr, nullptr);
    if (g_java_logger != nullptr) {
        env->DeleteGlobalRef(g_java_logger->callback);
        delete g_java_logger;
        g_java_logger = nullptr;
    }
    for (jclass *p : g_global_class_refs) {
        env->DeleteGlobalRef(*p);
        *p = nullptr;
    }
    for (jobject *p : g_global_object_refs) {
        env->DeleteGlobalRef(*p);
        *p = nullptr;
    }

    llama_backend_free();
} catch (...) {
    // Mirrors JNI_OnLoad: the cached class references are being released here, so there is nothing
    // to throw into Java. Unload is best-effort by definition — swallow rather than abort the JVM.
}

// Trampoline state for llama.cpp's load_progress_callback. The native loader runs
// on the calling JNI thread so we can capture JNIEnv directly. Lifetime is bounded
// by the single load_model_impl call.
namespace {
struct load_progress_ud {
    JNIEnv *env;
    jobject callback;
    jmethodID on_progress;
};

bool jni_load_progress_trampoline(float progress, void *user_data) {
    auto *ud = static_cast<load_progress_ud *>(user_data);
    const jboolean go_on = ud->env->CallBooleanMethod(ud->callback, ud->on_progress, progress);
    // checked after every call (CheckJNI warned once per report without it); a callback that threw
    // aborts the load, and its exception stays pending for the shell to leave in place
    if (ud->env->ExceptionCheck() == JNI_TRUE) {
        return false;
    }
    return go_on == JNI_TRUE;
}
} // namespace

namespace {

// A Java VideoDecoder behind jllama_video_decoder. The callbacks run on the Java thread that made the
// request (the engine reads a request's media there, patches/0094), or for an attached server on the
// thread of its HTTP route, which the open attaches to the JVM and the close of its last stream detaches again
// (t_video_streams_attached; a thread the JVM owns, or one attached before, is used as it is, and the thread-local
// guard of get_jni_env_attaching detaches only a thread left attached otherwise). Every call runs in a local frame of
// its own, and a Java exception is described on stderr, cleared and turned into the failure value: nothing may unwind
// into llama.cpp. The classes are looked up when the model is loaded, on the Java thread, because FindClass on an
// attached native thread only sees the system class loader.
struct jni_video_decoder {
    jobject decoder = nullptr; // global
    jmethodID m_open = nullptr;
    jmethodID m_width = nullptr;
    jmethodID m_height = nullptr;
    jmethodID m_fps = nullptr;
    jmethodID m_frame_count = nullptr;
    jmethodID m_duration = nullptr;
    jmethodID m_start = nullptr;
    jmethodID m_read_frame = nullptr;
    jmethodID m_close = nullptr;
};

struct jni_video_stream {
    const jni_video_decoder *owner;
    jobject stream;        // global
    bool detaches = false; // holds the attachment of the thread that opened it (opener)
    std::thread::id opener;
};

// The streams open on this thread that hold the attachment their open made (jni_video_open). The last one closed on
// it detaches the thread, in ordinary code: a thread of the library (an attached server's HTTP route) stayed attached
// until it ended and left the JVM in a thread-local destructor, which on Windows runs under the loader lock (TODO
// WN7). A thread the JVM owns, or one attached before, is never detached here.
thread_local int t_video_streams_attached = 0;

// True when a Java exception was pending; it is printed and cleared.
bool jni_video_failed(JNIEnv *env) {
    if (!env->ExceptionCheck()) {
        return false;
    }
    env->ExceptionDescribe();
    env->ExceptionClear();
    return true;
}

// Closes the Java stream and drops its reference.
void jni_video_close_stream(JNIEnv *env, jni_video_stream *stream) {
    env->CallVoidMethod(stream->stream, stream->owner->m_close);
    jni_video_failed(env);
    env->DeleteGlobalRef(stream->stream);
    delete stream;
}

// Leaves the JVM when this thread's last stream that holds an attachment is gone.
void jni_video_release_attachment(bool detaches) {
    if (detaches && --t_video_streams_attached == 0) {
        jni_detach_this_thread();
    }
}

void *jni_video_open(void *user_data, const char * /*path*/, const unsigned char *data, size_t size,
                     jllama_video_info *info) {
    const auto *owner = static_cast<const jni_video_decoder *>(user_data);
    const bool was_attached = t_jni_attachment.attached;
    JNIEnv *env = get_jni_env_attaching("jllama-video");
    // the open attached this thread, or a stream open on it holds the attachment: the stream holds it too
    const bool detaches =
        env != nullptr && t_jni_attachment.attached && (!was_attached || t_video_streams_attached > 0);
    if (detaches) {
        ++t_video_streams_attached;
    }
    // every return without a stream gives the attachment back: a frame that could not be pushed kept it, and the
    // thread stayed attached until it ended (the review of 2026-12-08)
    struct attachment_of_the_open {
        bool detaches;
        bool kept = false;
        ~attachment_of_the_open() {
            if (!kept) {
                jni_video_release_attachment(detaches);
            }
        }
    } attachment{detaches};
    // a Java array holds at most 2^31 - 1 bytes
    if (env == nullptr || data == nullptr || size > static_cast<size_t>(INT32_MAX)) {
        return nullptr;
    }
    if (env->PushLocalFrame(8) != JNI_OK) {
        env->ExceptionClear();
        return nullptr;
    }
    jni_video_stream *result = nullptr;
    jbyteArray bytes = env->NewByteArray(static_cast<jsize>(size));
    if (bytes != nullptr) {
        env->SetByteArrayRegion(bytes, 0, static_cast<jsize>(size), reinterpret_cast<const jbyte *>(data));
        jobject stream = env->CallObjectMethod(owner->decoder, owner->m_open, bytes);
        if (!jni_video_failed(env) && stream != nullptr) {
            jobject global = env->NewGlobalRef(stream);
            if (global != nullptr) {
                result = new jni_video_stream{owner, global, detaches, std::this_thread::get_id()};
                // one getter at a time: a JNI call with an exception pending is undefined (CheckJNI,
                // Android's included, aborts on it), so a getter that threw ends the questions
                jint width = 0;
                jint height = 0;
                jfloat fps = 0.0f;
                jint frames = 0;
                jfloat duration = 0.0f;
                bool failed = false;
                const auto asked = [&]() { return !(failed = failed || jni_video_failed(env)); };
                width = env->CallIntMethod(global, owner->m_width);
                if (asked()) {
                    height = env->CallIntMethod(global, owner->m_height);
                }
                if (asked()) {
                    fps = env->CallFloatMethod(global, owner->m_fps);
                }
                if (asked()) {
                    frames = env->CallIntMethod(global, owner->m_frame_count);
                }
                if (asked()) {
                    duration = env->CallFloatMethod(global, owner->m_duration);
                }
                if (!asked() || width <= 0 || height <= 0 || !(fps > 0.0f)) {
                    // a stream that cannot say what it is: closed here, the request is refused
                    jni_video_close_stream(env, result);
                    result = nullptr;
                } else {
                    info->width = static_cast<unsigned int>(width);
                    info->height = static_cast<unsigned int>(height);
                    info->fps = fps;
                    info->n_frames = frames;
                    info->duration = duration;
                }
            }
        }
    }
    jni_video_failed(env); // an allocation that failed
    env->PopLocalFrame(nullptr);
    attachment.kept = result != nullptr; // the stream holds it now, and its close gives it back
    return result;
}

bool jni_video_start(void *state, unsigned int width, unsigned int height, float fps, bool *fps_picked) {
    auto *stream = static_cast<jni_video_stream *>(state);
    JNIEnv *env = get_jni_env_attaching("jllama-video");
    if (env == nullptr) {
        return false;
    }
    const jboolean picked = env->CallBooleanMethod(stream->stream, stream->owner->m_start, static_cast<jint>(width),
                                                   static_cast<jint>(height), static_cast<jfloat>(fps));
    if (jni_video_failed(env)) {
        return false;
    }
    *fps_picked = picked == JNI_TRUE;
    return true;
}

bool jni_video_read_frame(void *state, unsigned char *rgb, unsigned int width, unsigned int height) {
    auto *stream = static_cast<jni_video_stream *>(state);
    JNIEnv *env = get_jni_env_attaching("jllama-video");
    if (env == nullptr) {
        return false;
    }
    if (env->PushLocalFrame(4) != JNI_OK) {
        env->ExceptionClear();
        return false;
    }
    bool more = false;
    jobject buffer = nullptr;
    if (rgb != nullptr) {
        buffer = env->NewDirectByteBuffer(rgb, static_cast<jlong>(width) * static_cast<jlong>(height) * 3);
    }
    if (rgb == nullptr || buffer != nullptr) {
        more = env->CallBooleanMethod(stream->stream, stream->owner->m_read_frame, buffer, static_cast<jint>(width),
                                      static_cast<jint>(height)) == JNI_TRUE;
    }
    if (jni_video_failed(env)) {
        more = false;
    }
    env->PopLocalFrame(nullptr);
    return more;
}

void jni_video_close(void *state) {
    auto *stream = static_cast<jni_video_stream *>(state);
    // a close on another thread than the open's leaves both threads as they are
    const bool detaches = stream->detaches && stream->opener == std::this_thread::get_id();
    JNIEnv *env = get_jni_env_attaching("jllama-video");
    if (env == nullptr) {
        delete stream; // no JVM to release the reference in
        return;
    }
    jni_video_close_stream(env, stream);
    jni_video_release_attachment(detaches);
}

// Called once by the C API when the model no longer uses the decoder (jllama_video_decoder::release).
void jni_video_release(void *user_data) {
    auto *owner = static_cast<jni_video_decoder *>(user_data);
    const bool was_attached = t_jni_attachment.attached;
    JNIEnv *env = get_jni_env_attaching("jllama-video");
    if (env != nullptr) {
        env->DeleteGlobalRef(owner->decoder);
        if (!was_attached && t_video_streams_attached == 0) {
            jni_detach_this_thread(); // attached for this call only
        }
    }
    delete owner;
}

// The C decoder for a Java VideoDecoder, or false with a Java exception pending. On success the
// C API owns `out->user_data` and frees it through `release`.
bool make_jni_video_decoder(JNIEnv *env, jobject decoder, jllama_video_decoder *out) {
    jclass decoder_cls = env->FindClass("net/ladenthin/llama/callback/VideoDecoder");
    jclass stream_cls = decoder_cls != nullptr ? env->FindClass("net/ladenthin/llama/callback/VideoStream") : nullptr;
    if (decoder_cls == nullptr || stream_cls == nullptr) {
        return false; // NoClassDefFoundError is pending
    }
    auto owner = std::make_unique<jni_video_decoder>();
    owner->m_open = env->GetMethodID(decoder_cls, "open", "([B)Lnet/ladenthin/llama/callback/VideoStream;");
    owner->m_width = env->GetMethodID(stream_cls, "getWidth", "()I");
    owner->m_height = env->GetMethodID(stream_cls, "getHeight", "()I");
    owner->m_fps = env->GetMethodID(stream_cls, "getFramesPerSecond", "()F");
    owner->m_frame_count = env->GetMethodID(stream_cls, "getFrameCount", "()I");
    owner->m_duration = env->GetMethodID(stream_cls, "getDurationSeconds", "()F");
    owner->m_start = env->GetMethodID(stream_cls, "start", "(IIF)Z");
    owner->m_read_frame = env->GetMethodID(stream_cls, "readFrame", "(Ljava/nio/ByteBuffer;II)Z");
    owner->m_close = env->GetMethodID(stream_cls, "close", "()V");
    if (env->ExceptionCheck()) {
        return false; // NoSuchMethodError is pending
    }
    owner->decoder = env->NewGlobalRef(decoder);
    if (owner->decoder == nullptr) {
        env->ThrowNew(c_error_oom, "Failed to reference the video decoder");
        return false;
    }
    *out = {};
    out->struct_size = sizeof(jllama_video_decoder);
    out->open = jni_video_open;
    out->start = jni_video_start;
    out->read_frame = jni_video_read_frame;
    out->close = jni_video_close;
    out->release = jni_video_release;
    out->user_data = owner.release();
    return true;
}

} // namespace

// Shared implementation of loadModel and loadModelWithProgress: the argv crosses into the C API
// (jllama_model_load), which runs the load the engine owns; a Java LoadProgressCallback becomes the
// C progress callback through jni_load_progress_trampoline. The handle the C API returns is the
// jllama_context the Java field holds.
static void load_model_impl(JNIEnv *env, jobject obj, jobjectArray jparams, jobject progress,
                            jobject video_decoder = nullptr) {
    // Before anything is loaded, so that a field the library does not find leaks nothing.
    const jfieldID model_pointer = model_pointer_field(env, obj);
    // First: once it exists, the C API owns the decoder and releases it on every way out of the load.
    jllama_video_decoder decoder = {};
    if (video_decoder != nullptr && !make_jni_video_decoder(env, video_decoder, &decoder)) {
        return;
    }
    const auto release_decoder = [&]() {
        if (video_decoder != nullptr) {
            jni_video_release(decoder.user_data);
        }
    };
    const jsize argc = env->GetArrayLength(jparams);
    char **argv = parse_string_array(env, jparams, argc);
    if (argv == nullptr) {
        release_decoder();
        env->ThrowNew(c_error_oom, "Failed to allocate memory for parameters");
        return;
    }

    load_progress_ud progress_ud{};
    jllama_load_progress_fn progress_fn = nullptr;
    if (progress != nullptr) {
        jclass cb_cls = env->GetObjectClass(progress);
        progress_ud.env = env;
        progress_ud.callback = progress;
        progress_ud.on_progress = env->GetMethodID(cb_cls, "onProgress", "(F)Z");
        if (progress_ud.on_progress == nullptr) {
            free_string_array(argv, argc);
            release_decoder();
            env->ThrowNew(c_llama_error, "LoadProgressCallback.onProgress(float) not found");
            return;
        }
        progress_fn = jni_load_progress_trampoline;
    }

    jllama_model *model = nullptr;
    const jllama_status status =
        jllama_model_load_video(static_cast<int>(argc), argv, progress_fn, progress != nullptr ? &progress_ud : nullptr,
                                video_decoder != nullptr ? &decoder : nullptr, &model);
    free_string_array(argv, argc);
    if (status != JLLAMA_STATUS_OK) {
        // An unreachable --rpc server and a refused argv are both LlamaException here, as before.
        throw_utf8_impl(env, c_llama_error, jllama_last_error());
        return;
    }
    env->SetLongField(obj, model_pointer, reinterpret_cast<jlong>(model));
}

JNIEXPORT void JNICALL Java_net_ladenthin_llama_LlamaModel_loadModel(JNIEnv *env, jobject obj, jobjectArray jparams) {
    return jni_guard_impl(env, c_llama_error, [&]() -> void { load_model_impl(env, obj, jparams, nullptr); });
}

JNIEXPORT void JNICALL Java_net_ladenthin_llama_LlamaModel_loadModelWithProgress(JNIEnv *env, jobject obj,
                                                                                 jobjectArray jparams,
                                                                                 jobject callback) {
    return jni_guard_impl(env, c_llama_error, [&]() -> void { load_model_impl(env, obj, jparams, callback); });
}

JNIEXPORT void JNICALL Java_net_ladenthin_llama_LlamaModel_loadModelWithVideoDecoder(JNIEnv *env, jobject obj,
                                                                                     jobjectArray jparams,
                                                                                     jobject callback,
                                                                                     jobject video_decoder) {
    return jni_guard_impl(env, c_llama_error,
                          [&]() -> void { load_model_impl(env, obj, jparams, callback, video_decoder); });
}

// Build the special-token id map (a token is -1 / LLAMA_TOKEN_NULL when the model defines none).
static json special_tokens_json(const llama_vocab *vocab) {
    return {
        {"bos", llama_vocab_bos(vocab)}, {"eos", llama_vocab_eos(vocab)}, {"eot", llama_vocab_eot(vocab)},
        {"sep", llama_vocab_sep(vocab)}, {"nl", llama_vocab_nl(vocab)},   {"pad", llama_vocab_pad(vocab)},
    };
}

JNIEXPORT jstring JNICALL Java_net_ladenthin_llama_LlamaModel_getModelMetaJson(JNIEnv *env, jobject obj) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jstring {
        REQUIRE_SERVER_CONTEXT(nullptr);
        char *response = nullptr;
        const jllama_status status = jllama_model_meta(api(jctx), &response);
        return api_string(env, status, response);
    });
}

JNIEXPORT jint JNICALL Java_net_ladenthin_llama_LlamaModel_requestCompletion(JNIEnv *env, jobject obj,
                                                                             jstring jparams) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jint {
        REQUIRE_SERVER_CONTEXT(0);
        const std::string body = parse_jstring(env, jparams);
        int task_id = 0;
        const jllama_status status = jllama_completions_stream_request(api(jctx), body.c_str(), &task_id);
        return api_task(env, status, task_id);
    });
}

JNIEXPORT void JNICALL Java_net_ladenthin_llama_LlamaModel_releaseTask(JNIEnv *env, jobject obj, jint id_task) {
    return jni_guard_impl(env, c_llama_error, [&]() -> void {
        // a closed model took its tasks with it: nothing to release, and no "Model is not loaded" for
        // an iterator's cancel() or a stream's clean-up after the model was closed
        jllama_context_guard guard{acquire_jllama_context_impl(env, obj, model_pointer_field(env, obj))};
        if (guard.ptr == nullptr) {
            return;
        }
        jllama_task_release(reinterpret_cast<jllama_model *>(guard.ptr), static_cast<int>(id_task));
    });
}

JNIEXPORT jstring JNICALL Java_net_ladenthin_llama_LlamaModel_receiveCompletionJson(JNIEnv *env, jobject obj,
                                                                                    jint id_task) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jstring {
        REQUIRE_SERVER_CONTEXT(nullptr);
        char *response = nullptr;
        bool stop = false;
        const jllama_status status =
            jllama_completions_stream_receive(api(jctx), static_cast<int>(id_task), &response, &stop);
        return api_string(env, status, response);
    });
}

// Streaming OpenAI chat: poll one step of a chat.completion.chunk stream through the C API.
// Returns {"data": <chunk-object-or-array>, "stop": <bool>} -- `data` is exactly what the streaming
// result's to_json() produced (a single chunk object for a partial token, or a JSON array of chunks
// for the final delta + usage). The uniform envelope avoids injecting a "stop" key into an array.
// Header-only sentinels (upstream b9437+) are skipped and the reader released on stop, inside.
JNIEXPORT jstring JNICALL Java_net_ladenthin_llama_LlamaModel_receiveChatCompletionChunk(JNIEnv *env, jobject obj,
                                                                                         jint id_task) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jstring {
        REQUIRE_SERVER_CONTEXT(nullptr);
        char *envelope = nullptr;
        bool stop = false;
        const jllama_status status = jllama_chat_completions_stream_receive(
            reinterpret_cast<jllama_model *>(jctx), static_cast<int>(id_task), &envelope, &stop);
        if (status != JLLAMA_STATUS_OK) {
            throw_api_status(env, status);
            return nullptr;
        }
        jstring result = utf8_to_jstring(env, envelope);
        jllama_string_free(envelope);
        return result;
    });
}

JNIEXPORT jfloatArray JNICALL Java_net_ladenthin_llama_LlamaModel_embed(JNIEnv *env, jobject obj, jstring jprompt) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jfloatArray {
        REQUIRE_SERVER_CONTEXT(nullptr);
        const std::string prompt = parse_jstring(env, jprompt);
        float *values = nullptr;
        size_t count = 0;
        const jllama_status status = jllama_embed(api(jctx), prompt.c_str(), &values, &count);
        if (status != JLLAMA_STATUS_OK) {
            throw_api_status(env, status);
            return nullptr;
        }
        const std::vector<float> row(values, values + count);
        jllama_floats_free(values);
        return embedding_to_jfloat_array_impl(env, row, c_error_oom);
    });
}

JNIEXPORT jstring JNICALL Java_net_ladenthin_llama_LlamaModel_handleRerank(JNIEnv *env, jobject obj, jstring jprompt,
                                                                           jobjectArray documents) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jstring {
        REQUIRE_SERVER_CONTEXT(nullptr);
        const std::string query = parse_jstring(env, jprompt);
        if (documents == nullptr) {
            throw_null_pointer_impl(env, "documents must not be null");
        }
        const jsize amount_documents = env->GetArrayLength(documents);
        char **document_array = parse_string_array(env, documents, amount_documents);
        if (document_array == nullptr) {
            env->ThrowNew(c_error_oom, "Failed to allocate memory for documents");
            return nullptr;
        }
        char *response = nullptr;
        const jllama_status status =
            jllama_rerank(api(jctx), query.c_str(), static_cast<int>(amount_documents), document_array, &response);
        free_string_array(document_array, amount_documents);
        return api_string(env, status, response);
    });
}

/**
 * `POST /v1/systemone` (llama.cpp b11361, #29818): answers typed questions about a state with a
 * decision model. Forwarded to the upstream route handler rather than re-implemented -- the request
 * parsing, the per-model prompt layout, the shared-prefix grouping and the answer formatting all live
 * in upstream's `server_decision_context`, which is private to `server_context_impl` and reachable
 * only through `server_routes`. The handler waits for the server to leave sleep itself
 * (`create_response()`), and every failure it reports as an error body becomes a LlamaException
 * carrying upstream's message ("This model is not a decision model", a malformed question, ...).
 */
JNIEXPORT jstring JNICALL Java_net_ladenthin_llama_LlamaModel_handleSystemOne(JNIEnv *env, jobject obj,
                                                                              jstring jrequest) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jstring {
        REQUIRE_SERVER_CONTEXT(nullptr);
        const std::string body = parse_jstring(env, jrequest);
        char *response = nullptr;
        const jllama_status status = jllama_systemone(api(jctx), body.c_str(), &response);
        return api_string(env, status, response);
    });
}

JNIEXPORT jstring JNICALL Java_net_ladenthin_llama_LlamaModel_applyTemplate(JNIEnv *env, jobject obj, jstring jparams) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jstring {
        REQUIRE_SERVER_CONTEXT(nullptr);
        const std::string body = parse_jstring(env, jparams);
        char *prompt = nullptr;
        const jllama_status status = jllama_apply_template(api(jctx), body.c_str(), &prompt);
        return api_string(env, status, prompt);
    });
}

JNIEXPORT jstring JNICALL Java_net_ladenthin_llama_LlamaModel_handleChatCompletions(JNIEnv *env, jobject obj,
                                                                                    jstring jparams) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jstring {
        REQUIRE_SERVER_CONTEXT(nullptr);
        const std::string body = parse_jstring(env, jparams);
        char *response = nullptr;
        const jllama_status status =
            jllama_chat_completions(reinterpret_cast<jllama_model *>(jctx), body.c_str(), &response);
        if (status != JLLAMA_STATUS_OK) {
            throw_api_status(env, status);
            return nullptr;
        }
        jstring result = utf8_to_jstring(env, response);
        jllama_string_free(response);
        return result;
    });
}

namespace {
// The clip of a transcription as bytes; false with the JVM's exception pending. The Java side refuses a null
// clip before it calls in.
bool copy_audio(JNIEnv *env, jbyteArray jaudio, std::vector<unsigned char> &audio) {
    const jsize length = env->GetArrayLength(jaudio);
    audio.resize(static_cast<size_t>(length));
    if (length > 0) {
        env->GetByteArrayRegion(jaudio, 0, length, reinterpret_cast<jbyte *>(audio.data()));
        if (env->ExceptionCheck()) {
            return false;
        }
    }
    return true;
}

// an empty clip still needs a pointer the C API accepts; it refuses the empty clip itself
const unsigned char *audio_pointer(const std::vector<unsigned char> &audio) {
    static const unsigned char no_audio = 0;
    return audio.empty() ? &no_audio : audio.data();
}
} // namespace

JNIEXPORT jstring JNICALL Java_net_ladenthin_llama_LlamaModel_transcriptionsNative(JNIEnv *env, jobject obj,
                                                                                   jbyteArray jaudio,
                                                                                   jstring jrequest) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jstring {
        REQUIRE_SERVER_CONTEXT(nullptr);
        std::vector<unsigned char> audio;
        if (!copy_audio(env, jaudio, audio)) {
            return nullptr;
        }
        const std::string request = jrequest == nullptr ? std::string("{}") : parse_jstring(env, jrequest);
        char *response = nullptr;
        const jllama_status status = jllama_transcriptions(reinterpret_cast<jllama_model *>(jctx), audio_pointer(audio),
                                                           audio.size(), request.c_str(), &response);
        if (status != JLLAMA_STATUS_OK) {
            throw_api_status(env, status);
            return nullptr;
        }
        jstring result = utf8_to_jstring(env, response);
        jllama_string_free(response);
        return result;
    });
}

JNIEXPORT jint JNICALL Java_net_ladenthin_llama_LlamaModel_requestTranscriptionsStream(JNIEnv *env, jobject obj,
                                                                                       jbyteArray jaudio,
                                                                                       jstring jrequest) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jint {
        REQUIRE_SERVER_CONTEXT(0);
        std::vector<unsigned char> audio;
        if (!copy_audio(env, jaudio, audio)) {
            return 0;
        }
        const std::string request = jrequest == nullptr ? std::string("{}") : parse_jstring(env, jrequest);
        int task_id = 0;
        const jllama_status status = jllama_transcriptions_stream_request(api(jctx), audio_pointer(audio), audio.size(),
                                                                          request.c_str(), &task_id);
        return api_task(env, status, task_id);
    });
}

JNIEXPORT jint JNICALL Java_net_ladenthin_llama_LlamaModel_requestChatCompletion(JNIEnv *env, jobject obj,
                                                                                 jstring jparams) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jint {
        REQUIRE_SERVER_CONTEXT(0);
        // The chat template is applied inside; the results are raw (no OAI chunk formatting), polled
        // with receiveCompletionJson.
        const std::string body = parse_jstring(env, jparams);
        int task_id = 0;
        const jllama_status status = jllama_chat_completions_request(api(jctx), body.c_str(), &task_id);
        return api_task(env, status, task_id);
    });
}

// Streaming OpenAI chat with OAI-formatted chunks, through the C API: each polled result formats as
// an OpenAI chat.completion.chunk (including streamed delta.tool_calls). The params must carry
// "stream": true so the upstream formatter emits chunk deltas; poll the returned task id with
// receiveChatCompletionChunk.
JNIEXPORT jint JNICALL Java_net_ladenthin_llama_LlamaModel_requestChatCompletionStream(JNIEnv *env, jobject obj,
                                                                                       jstring jparams) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jint {
        REQUIRE_SERVER_CONTEXT(0);
        const std::string body = parse_jstring(env, jparams);
        int task_id = 0;
        const jllama_status status =
            jllama_chat_completions_stream_request(reinterpret_cast<jllama_model *>(jctx), body.c_str(), &task_id);
        if (status != JLLAMA_STATUS_OK) {
            throw_api_status(env, status);
            return 0;
        }
        return static_cast<jint>(task_id);
    });
}

// Streaming OpenAI /v1/completions: the body parsed as handleCompletionsOai parses it; poll the
// returned task id with receiveChatCompletionChunk, whose envelopes then carry text_completion
// chunks, the last with usage.
JNIEXPORT jint JNICALL Java_net_ladenthin_llama_LlamaModel_requestCompletionOaiStream(JNIEnv *env, jobject obj,
                                                                                      jstring jparams) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jint {
        REQUIRE_SERVER_CONTEXT(0);
        const std::string body = parse_jstring(env, jparams);
        int task_id = 0;
        const jllama_status status = jllama_completions_oai_stream_request(api(jctx), body.c_str(), &task_id);
        return api_task(env, status, task_id);
    });
}

JNIEXPORT jintArray JNICALL Java_net_ladenthin_llama_LlamaModel_encode(JNIEnv *env, jobject obj, jstring jprompt) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jintArray {
        REQUIRE_SERVER_CONTEXT(nullptr);
        const std::string text = parse_jstring(env, jprompt);
        int *tokens = nullptr;
        size_t count = 0;
        const jllama_status status = jllama_tokenize(api(jctx), text.c_str(), false, &tokens, &count);
        if (status != JLLAMA_STATUS_OK) {
            throw_api_status(env, status);
            return nullptr;
        }
        const std::vector<int32_t> ids(tokens, tokens + count);
        jllama_tokens_free(tokens);
        return tokens_to_jint_array_impl(env, ids, c_error_oom);
    });
}

JNIEXPORT jbyteArray JNICALL Java_net_ladenthin_llama_LlamaModel_decodeBytes(JNIEnv *env, jobject obj,
                                                                             jintArray java_tokens) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jbyteArray {
        REQUIRE_SERVER_CONTEXT(nullptr);
        const std::vector<int32_t> tokens = jint_array_to_tokens_impl(env, java_tokens);
        char *text = nullptr;
        size_t length = 0;
        const jllama_status status = jllama_detokenize(api(jctx), tokens.data(), tokens.size(), &text, &length);
        if (status != JLLAMA_STATUS_OK) {
            throw_api_status(env, status);
            return nullptr;
        }
        const std::string bytes(text, length);
        jllama_string_free(text);
        return parse_jbytes(env, bytes);
    });
}

JNIEXPORT void JNICALL Java_net_ladenthin_llama_LlamaModel_delete(JNIEnv *env, jobject obj) {
    return jni_guard_impl(env, c_llama_error, [&]() -> void {
        auto *jctx = get_jllama_context(env, obj);
        if (!jctx)
            return;

        // Null the Java handle under g_ctx_mutex so no NEW entry point can acquire this context
        // (acquire_jllama_context_impl will see 0 and return null). In-flight calls that already
        // hold a user reference keep running until they release on their own scope exit.
        {
            std::lock_guard<std::mutex> lk(g_ctx_mutex);
            env->SetLongField(obj, model_pointer_field(env, obj), 0);
        }

        // The rest -- closing flag, cancelling the readers, waiting for every in-flight call to
        // release its user reference, stopping the worker, freeing the model -- is the C API's
        // jllama_model_free, the same teardown a C caller gets.
        jllama_model_free(reinterpret_cast<jllama_model *>(jctx));
    });
}

JNIEXPORT void JNICALL Java_net_ladenthin_llama_LlamaModel_cancelCompletion(JNIEnv *env, jobject obj, jint id_task) {
    return jni_guard_impl(env, c_llama_error, [&]() -> void {
        // a closed model took its tasks with it: nothing to release, and no "Model is not loaded" for
        // an iterator's cancel() or a stream's clean-up after the model was closed
        jllama_context_guard guard{acquire_jllama_context_impl(env, obj, model_pointer_field(env, obj))};
        if (guard.ptr == nullptr) {
            return;
        }
        jllama_task_release(reinterpret_cast<jllama_model *>(guard.ptr), static_cast<int>(id_task));
    });
}

JNIEXPORT void JNICALL Java_net_ladenthin_llama_LlamaModel_setLogger(JNIEnv *env, jclass clazz, jobject log_format,
                                                                     jobject jcallback) {
    return jni_guard_impl(env, c_llama_error, [&]() -> void {
        if (t_in_java_logger) {
            throw std::runtime_error("setLogger cannot be called from a log callback: the callback runs on the "
                                     "logger's own thread, which this call would have to stop or wait for");
        }
        // One swap at a time: each releases the state its swap replaced.
        std::lock_guard<std::mutex> swap_lock(g_set_logger_mutex);

        // The Java logger is a sink on common_log (patches/0014), not a llama_log_set() callback.
        // Every line reaches common_log -- the server's SRV_*/SLT_* macros write into it directly
        // and llama/ggml lines arrive through the engine's llama logger, which forwards to
        // common_log_default_callback and which a model load installs without touching the sink. So the logger survives
        // the load whichever order the caller chose, and it sees the slot/srv lines llama_log_set() never carried.
        //
        // One swap through the C API (patches/0081): every line queued before it reaches the previous
        // logger before jllama_set_log_callback returns -- a synchronous flush for the caller that sets
        // null --, every later one the new logger, and none logged meanwhile is lost. A null logger leaves
        // the sink detached: common_log prints to the console again.
        std::unique_ptr<java_logger> next;
        if (jcallback != nullptr) {
            next.reset(new java_logger{env->NewGlobalRef(jcallback),
                                       env->IsSameObject(log_format, o_log_format_json) == JNI_TRUE});
        }
        const jllama_status status = jllama_set_log_callback(next != nullptr ? jni_log_sink : nullptr, next.get());
        if (status != JLLAMA_STATUS_OK) {
            if (next != nullptr) {
                env->DeleteGlobalRef(next->callback);
            }
            throw_api_status(env, status);
            return;
        }
        if (g_java_logger != nullptr) {
            env->DeleteGlobalRef(g_java_logger->callback);
            delete g_java_logger;
        }
        g_java_logger = next.release();
    });
}

// Reach LlamaModel.setCpuMoeBatched / isCpuMoeBatched (patches/0022's switch, process-wide).
JNIEXPORT void JNICALL Java_net_ladenthin_llama_LlamaModel_setCpuMoeBatched(JNIEnv *env, jclass clazz,
                                                                            jboolean batched) {
    return jni_guard_impl(env, c_llama_error, [&]() -> void {
        (void)clazz;
        const jllama_status status = jllama_set_cpu_moe_batched(batched == JNI_TRUE);
        if (status != JLLAMA_STATUS_OK) {
            throw_api_status(env, status);
        }
    });
}

JNIEXPORT jboolean JNICALL Java_net_ladenthin_llama_LlamaModel_isCpuMoeBatched(JNIEnv *env, jclass clazz) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jboolean {
        (void)clazz;
        bool batched = false;
        const jllama_status status = jllama_get_cpu_moe_batched(&batched);
        if (status != JLLAMA_STATUS_OK) {
            throw_api_status(env, status);
            return JNI_FALSE;
        }
        return batched ? JNI_TRUE : JNI_FALSE;
    });
}

JNIEXPORT jbyteArray JNICALL Java_net_ladenthin_llama_LlamaModel_jsonSchemaToGrammarBytes(JNIEnv *env, jclass clazz,
                                                                                          jstring j_schema) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jbyteArray {
        (void)clazz;
        const std::string schema = parse_jstring(env, j_schema);
        char *grammar = nullptr;
        const jllama_status status = jllama_json_schema_to_grammar(schema.c_str(), &grammar);
        if (status != JLLAMA_STATUS_OK) {
            throw_api_status(env, status);
            return nullptr;
        }
        const std::string text(grammar);
        jllama_string_free(grammar);
        return parse_jbytes(env, text);
    });
}

// Returns llama.cpp's own build identifier ("b<number>-<commit>") from the linked-in build-info
// symbols. Pure-ASCII, so NewStringUTF is safe here (the modified-UTF-8 caveat only applies to
// model-generated payload text).
JNIEXPORT jstring JNICALL Java_net_ladenthin_llama_LlamaModel_nativeLlamaCppBuildInfo(JNIEnv *env, jclass clazz) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jstring { return env->NewStringUTF(jllama_build_info()); });
}

// The net.ladenthin:llama version this library was built as (jllama_api_version): ASCII, like the build info.
JNIEXPORT jstring JNICALL Java_net_ladenthin_llama_LlamaModel_nativeJllamaApiVersion(JNIEnv *env, jclass clazz) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jstring { return env->NewStringUTF(jllama_api_version()); });
}

JNIEXPORT jstring JNICALL Java_net_ladenthin_llama_LlamaModel_nativeJllamaBuildRecord(JNIEnv *env, jclass clazz) {
    // the compiler and toolkit lines are the build machine's text: standard UTF-8, not Modified UTF-8
    return jni_guard_impl(env, c_llama_error, [&]() -> jstring { return utf8_to_jstring(env, jllama_build_record()); });
}

JNIEXPORT jstring JNICALL Java_net_ladenthin_llama_LlamaModel_handleCompletions(JNIEnv *env, jobject obj,
                                                                                jstring jparams) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jstring {
        REQUIRE_SERVER_CONTEXT(nullptr);
        const std::string body = parse_jstring(env, jparams);
        char *response = nullptr;
        const jllama_status status = jllama_completions(api(jctx), body.c_str(), &response);
        return api_string(env, status, response);
    });
}

JNIEXPORT jstring JNICALL Java_net_ladenthin_llama_LlamaModel_handleCompletionsOai(JNIEnv *env, jobject obj,
                                                                                   jstring jparams) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jstring {
        REQUIRE_SERVER_CONTEXT(nullptr);
        const std::string body = parse_jstring(env, jparams);
        char *response = nullptr;
        const jllama_status status = jllama_completions_oai(api(jctx), body.c_str(), &response);
        return api_string(env, status, response);
    });
}

JNIEXPORT jstring JNICALL Java_net_ladenthin_llama_LlamaModel_handleInfill(JNIEnv *env, jobject obj, jstring jparams) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jstring {
        REQUIRE_SERVER_CONTEXT(nullptr);
        const std::string body = parse_jstring(env, jparams);
        char *response = nullptr;
        const jllama_status status = jllama_infill(api(jctx), body.c_str(), &response);
        return api_string(env, status, response);
    });
}

JNIEXPORT jstring JNICALL Java_net_ladenthin_llama_LlamaModel_handleEmbeddings(JNIEnv *env, jobject obj,
                                                                               jstring jparams, jboolean joaiCompat) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jstring {
        REQUIRE_SERVER_CONTEXT(nullptr);
        const std::string body = parse_jstring(env, jparams);
        char *response = nullptr;
        const jllama_status status = jllama_embeddings(api(jctx), body.c_str(), joaiCompat == JNI_TRUE, &response);
        return api_string(env, status, response);
    });
}

JNIEXPORT jstring JNICALL Java_net_ladenthin_llama_LlamaModel_handleTokenize(JNIEnv *env, jobject obj, jstring jcontent,
                                                                             jboolean jaddSpecial,
                                                                             jboolean jwithPieces) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jstring {
        REQUIRE_SERVER_CONTEXT(nullptr);
        const std::string content = parse_jstring(env, jcontent);
        char *response = nullptr;
        const jllama_status status = jllama_tokenize_json(api(jctx), content.c_str(), jaddSpecial == JNI_TRUE,
                                                          jwithPieces == JNI_TRUE, &response);
        return api_string(env, status, response);
    });
}

JNIEXPORT jstring JNICALL Java_net_ladenthin_llama_LlamaModel_handleTokenizeRequest(JNIEnv *env, jobject obj,
                                                                                    jstring jrequest) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jstring {
        REQUIRE_SERVER_CONTEXT(nullptr);
        const std::string request = parse_jstring(env, jrequest);
        char *response = nullptr;
        const jllama_status status = jllama_tokenize_request(api(jctx), request.c_str(), &response);
        return api_string(env, status, response);
    });
}

JNIEXPORT jstring JNICALL Java_net_ladenthin_llama_LlamaModel_handleDetokenize(JNIEnv *env, jobject obj,
                                                                               jintArray jtokens) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jstring {
        REQUIRE_SERVER_CONTEXT(nullptr);
        const std::vector<int32_t> tokens = jint_array_to_tokens_impl(env, jtokens);
        char *response = nullptr;
        const jllama_status status = jllama_detokenize_json(api(jctx), tokens.data(), tokens.size(), &response);
        return api_string(env, status, response);
    });
}

JNIEXPORT jstring JNICALL Java_net_ladenthin_llama_LlamaModel_handleSlotAction(JNIEnv *env, jobject obj, jint action,
                                                                               jint slotId, jstring jfilename) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jstring {
        REQUIRE_SERVER_CONTEXT(nullptr);
        char *response = nullptr;
        if (action == 0) { // LIST: the full server-introspection payload (getMetrics)
            const jllama_status status = jllama_metrics(api(jctx), &response);
            return api_string(env, status, response);
        }
        // 1 SAVE, 2 RESTORE, 3 ERASE: the values of jllama_slot_op; anything else is refused by
        // the C API ("Invalid slot action").
        const std::string filename = jfilename != nullptr ? parse_jstring(env, jfilename) : "";
        const jllama_status status = jllama_slot_action(api(jctx), static_cast<jllama_slot_op>(action),
                                                        static_cast<int>(slotId), filename.c_str(), &response);
        return api_string(env, status, response);
    });
}

JNIEXPORT jstring JNICALL Java_net_ladenthin_llama_LlamaModel_getLoraAdaptersJson(JNIEnv *env, jobject obj) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jstring {
        REQUIRE_SERVER_CONTEXT(nullptr);
        char *response = nullptr;
        const jllama_status status = jllama_lora_adapters(api(jctx), &response);
        return api_string(env, status, response);
    });
}

JNIEXPORT jstring JNICALL Java_net_ladenthin_llama_LlamaModel_setLoraAdaptersJson(JNIEnv *env, jobject obj,
                                                                                  jstring jadapters) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jstring {
        REQUIRE_SERVER_CONTEXT(nullptr);
        const std::string adapters = parse_jstring(env, jadapters);
        char *response = nullptr;
        const jllama_status status = jllama_set_lora_adapters(api(jctx), adapters.c_str(), &response);
        return api_string(env, status, response);
    });
}

// LlamaQuantizer is not part of the hand-maintained jllama.h (that header only covers LlamaModel),
// so nothing else gives this definition C linkage and it would be exported under its C++-mangled
// name -- which the JVM cannot resolve, failing every call with UnsatisfiedLinkError on every
// platform. Same reason train_engine.cpp marks LlamaTrainer_finetuneNative and native_server.cpp
// wraps the NativeServer entry points in an extern "C" block.
// The report of a quantization (jllama_quantize_watched()): the C API calls it on this thread, so the
// load-progress trampoline fits. False when the callback object has no onProgress (NoSuchMethodError pending).
static bool quantize_progress_ud(JNIEnv *env, jobject progress, load_progress_ud &ud) {
    ud.env = env;
    ud.callback = progress;
    ud.on_progress = env->GetMethodID(env->GetObjectClass(progress), "onProgress", "(F)Z");
    return ud.on_progress != nullptr;
}

extern "C" JNIEXPORT void JNICALL Java_net_ladenthin_llama_LlamaQuantizer_quantizeNative(
    JNIEnv *env, jclass, jstring jinput, jstring joutput, jint ftype, jint nthread, jboolean allowRequantize,
    jstring jimatrix, jobject progress) {
    return jni_guard_impl(env, c_llama_error, [&]() -> void {
        const std::string input_path = parse_jstring(env, jinput);
        const std::string output_path = parse_jstring(env, joutput);
        const std::string imatrix_path = jimatrix != nullptr ? parse_jstring(env, jimatrix) : std::string();
        load_progress_ud progress_ud{};
        if (progress != nullptr && !quantize_progress_ud(env, progress, progress_ud)) {
            return;
        }
        const jllama_status status = jllama_quantize_watched(
            input_path.c_str(), output_path.c_str(), static_cast<int>(ftype), static_cast<int>(nthread),
            allowRequantize == JNI_TRUE, imatrix_path.c_str(),
            progress != nullptr ? jni_load_progress_trampoline : nullptr, progress != nullptr ? &progress_ud : nullptr);
        if (env->ExceptionCheck()) {
            return; // what the callback threw is the error
        }
        if (status != JLLAMA_STATUS_OK) {
            throw_api_status(env, status);
        }
    });
}

// Like quantizeNative above: LlamaQuantizer is not in jllama.h, so the C linkage is said here.
extern "C" JNIEXPORT void JNICALL Java_net_ladenthin_llama_LlamaQuantizer_quantizeTargetNative(
    JNIEnv *env, jclass, jstring jinput, jstring joutput, jint nthread, jboolean allowRequantize, jstring jimatrix,
    jdouble targetBpw, jlong targetSize, jobject progress) {
    return jni_guard_impl(env, c_llama_error, [&]() -> void {
        const std::string input_path = parse_jstring(env, jinput);
        const std::string output_path = parse_jstring(env, joutput);
        const std::string imatrix_path = parse_jstring(env, jimatrix);
        load_progress_ud progress_ud{};
        if (progress != nullptr && !quantize_progress_ud(env, progress, progress_ud)) {
            return;
        }
        const jllama_status status = jllama_quantize_target_watched(
            input_path.c_str(), output_path.c_str(), static_cast<int>(nthread), allowRequantize == JNI_TRUE,
            imatrix_path.c_str(), static_cast<double>(targetBpw), static_cast<int64_t>(targetSize),
            progress != nullptr ? jni_load_progress_trampoline : nullptr, progress != nullptr ? &progress_ud : nullptr);
        if (env->ExceptionCheck()) {
            return; // what the callback threw is the error
        }
        if (status != JLLAMA_STATUS_OK) {
            throw_api_status(env, status);
        }
    });
}

// Like quantizeNative above: LlamaQuantizer is not in jllama.h, so the C linkage is said here.
extern "C" JNIEXPORT jint JNICALL Java_net_ladenthin_llama_LlamaQuantizer_computeImportanceMatrixNative(
    JNIEnv *env, jclass, jstring jmodel, jstring jtext, jstring joutput, jint chunkSize, jint maxChunks, jint nthread,
    jint gpuLayers, jobject progress) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jint {
        const std::string model_path = parse_jstring(env, jmodel);
        const std::string text_path = parse_jstring(env, jtext);
        const std::string output_path = parse_jstring(env, joutput);
        // the callback runs on this thread, between two chunks: the load-progress trampoline fits
        load_progress_ud progress_ud{};
        jllama_load_progress_fn progress_fn = nullptr;
        if (progress != nullptr) {
            progress_ud.env = env;
            progress_ud.callback = progress;
            progress_ud.on_progress = env->GetMethodID(env->GetObjectClass(progress), "onProgress", "(F)Z");
            if (progress_ud.on_progress == nullptr) {
                return 0; // NoSuchMethodError is pending
            }
            progress_fn = jni_load_progress_trampoline;
        }
        int chunks = 0;
        const jllama_status status =
            jllama_imatrix(model_path.c_str(), text_path.c_str(), output_path.c_str(), static_cast<int>(chunkSize),
                           static_cast<int>(maxChunks), static_cast<int>(nthread), static_cast<int>(gpuLayers),
                           progress_fn, progress != nullptr ? &progress_ud : nullptr, &chunks);
        if (env->ExceptionCheck()) {
            return 0; // what the callback threw is the error
        }
        if (status != JLLAMA_STATUS_OK) {
            throw_api_status(env, status);
            return 0;
        }
        return static_cast<jint>(chunks);
    });
}

extern "C" JNIEXPORT jint JNICALL Java_net_ladenthin_llama_LlamaQuantizer_mergeImportanceMatricesNative(
    JNIEnv *env, jclass, jobjectArray jinputs, jstring joutput, jboolean legacy) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jint {
        const jsize n = env->GetArrayLength(jinputs);
        std::vector<std::string> inputs;
        for (jsize i = 0; i < n; ++i) {
            auto element = static_cast<jstring>(env->GetObjectArrayElement(jinputs, i));
            inputs.push_back(parse_jstring(env, element));
            env->DeleteLocalRef(element);
        }
        std::vector<const char *> paths;
        for (const std::string &input : inputs) {
            paths.push_back(input.c_str());
        }
        const std::string output_path = parse_jstring(env, joutput);
        int chunks = 0;
        const jllama_status status =
            jllama_imatrix_merge(paths.data(), paths.size(), output_path.c_str(), legacy == JNI_TRUE, &chunks);
        if (status != JLLAMA_STATUS_OK) {
            throw_api_status(env, status);
            return 0;
        }
        return static_cast<jint>(chunks);
    });
}

JNIEXPORT jboolean JNICALL Java_net_ladenthin_llama_LlamaModel_configureParallelInference(JNIEnv *env, jobject obj,
                                                                                          jstring jconfig) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jboolean {
        REQUIRE_SERVER_CONTEXT(JNI_FALSE);
        const std::string config = parse_jstring(env, jconfig);
        const jllama_status status = jllama_configure(api(jctx), config.c_str());
        if (status != JLLAMA_STATUS_OK) {
            throw_api_status(env, status);
            return JNI_FALSE;
        }
        return JNI_TRUE;
    });
}

// ---------------------------------------------------------------------------
// TextToSpeech (upstream Qwen3-TTS via mtmd_helper::gen_audio) — native methods for the
// backbone+mmproj TTS pipeline. Separate Java type (net.ladenthin.llama.TextToSpeech);
// implemented here so it can reuse parse_jstring / c_llama_error / c_error_oom from this TU.
// ---------------------------------------------------------------------------
extern "C" {

JNIEXPORT jlong JNICALL Java_net_ladenthin_llama_TextToSpeech_loadNative(JNIEnv *env, jclass clazz, jstring jmodel,
                                                                         jstring jmmproj, jint gpu_layers,
                                                                         jint threads) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jlong {
        (void)clazz;
        const std::string model = parse_jstring(env, jmodel);
        const std::string mmproj = parse_jstring(env, jmmproj);
        jllama_tts_model *tts = nullptr;
        const jllama_status status = jllama_tts_load(model.c_str(), mmproj.c_str(), static_cast<int>(gpu_layers),
                                                     static_cast<int>(threads), &tts);
        if (status != JLLAMA_STATUS_OK) {
            throw_api_status(env, status);
            return 0;
        }
        return reinterpret_cast<jlong>(tts);
    });
}

JNIEXPORT jbyteArray JNICALL Java_net_ladenthin_llama_TextToSpeech_synthesizeNative(
    JNIEnv *env, jclass clazz, jlong handle, jstring jtext, jstring jspeaker_reference_path, jstring jlang,
    jstring jvoice, jint max_frames, jint top_k, jint seed, jfloat temperature, jfloat top_p, jfloat repeat_penalty,
    jfloat speed, jfloat loudness, jstring jspeaker_reference_text, jfloat cfg_scale, jint flow_steps,
    jboolean raw_prompt) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jbyteArray {
        (void)clazz;
        const std::string text = parse_jstring(env, jtext);
        const std::string speaker_reference_path =
            jspeaker_reference_path == nullptr ? std::string() : parse_jstring(env, jspeaker_reference_path);
        const std::string lang = jlang == nullptr ? std::string() : parse_jstring(env, jlang);
        const std::string voice = jvoice == nullptr ? std::string() : parse_jstring(env, jvoice);
        const std::string speaker_reference_text =
            jspeaker_reference_text == nullptr ? std::string() : parse_jstring(env, jspeaker_reference_text);
        unsigned char *wav = nullptr;
        size_t length = 0;
        jllama_tts_options options;
        jllama_tts_options_init(&options);
        options.speaker_reference_path = speaker_reference_path.c_str();
        options.lang = lang.c_str();
        options.voice = voice.c_str();
        options.max_frames = static_cast<int>(max_frames);
        options.top_k = static_cast<int>(top_k);
        options.seed = static_cast<unsigned int>(seed);
        options.temperature = static_cast<float>(temperature);
        options.top_p = static_cast<float>(top_p);
        options.repeat_penalty = static_cast<float>(repeat_penalty);
        options.speed = static_cast<float>(speed);
        options.loudness = static_cast<float>(loudness);
        options.speaker_reference_text = speaker_reference_text.c_str();
        options.cfg_scale = static_cast<float>(cfg_scale);
        options.flow_steps = static_cast<int>(flow_steps);
        options.raw_prompt = raw_prompt == JNI_TRUE ? 1 : 0;
        const jllama_status status = jllama_tts_synthesize_options(reinterpret_cast<jllama_tts_model *>(handle),
                                                                   text.c_str(), &options, &wav, &length);
        if (status != JLLAMA_STATUS_OK) {
            throw_api_status(env, status);
            return nullptr;
        }
        jbyteArray out = env->NewByteArray(static_cast<jsize>(length));
        if (out == nullptr) {
            jllama_bytes_free(wav);
            // the JVM's OutOfMemoryError is pending already; no JNI call over it (TODO J6)
            if (!env->ExceptionCheck()) {
                env->ThrowNew(c_error_oom, "could not allocate WAV byte array");
            }
            return nullptr;
        }
        env->SetByteArrayRegion(out, 0, static_cast<jsize>(length), reinterpret_cast<const jbyte *>(wav));
        jllama_bytes_free(wav);
        return out;
    });
}

JNIEXPORT jboolean JNICALL Java_net_ladenthin_llama_TextToSpeech_supportsSpeakerReferenceNative(JNIEnv *env,
                                                                                                jclass clazz,
                                                                                                jlong handle) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jboolean {
        (void)clazz;
        bool supported = false;
        const jllama_status status =
            jllama_tts_supports_speaker_reference(reinterpret_cast<const jllama_tts_model *>(handle), &supported);
        if (status != JLLAMA_STATUS_OK) {
            throw_api_status(env, status);
            return JNI_FALSE;
        }
        return supported ? JNI_TRUE : JNI_FALSE;
    });
}

JNIEXPORT jobjectArray JNICALL Java_net_ladenthin_llama_TextToSpeech_voicesNative(JNIEnv *env, jclass clazz,
                                                                                  jlong handle) {
    return jni_guard_impl(env, c_llama_error, [&]() -> jobjectArray {
        (void)clazz;
        char **names = nullptr;
        size_t count = 0;
        const jllama_status status =
            jllama_tts_voices(reinterpret_cast<const jllama_tts_model *>(handle), &names, &count);
        if (status != JLLAMA_STATUS_OK) {
            throw_api_status(env, status);
            return nullptr;
        }
        jclass string_class = env->FindClass("java/lang/String");
        jobjectArray out =
            string_class != nullptr ? env->NewObjectArray(static_cast<jsize>(count), string_class, nullptr) : nullptr;
        if (out != nullptr) {
            for (size_t i = 0; i < count; ++i) {
                // a voice name comes out of the GGUF, so it crosses as UTF-8 bytes, not Modified UTF-8
                jstring name = utf8_to_jstring(env, names[i]);
                if (name == nullptr || env->ExceptionCheck()) {
                    // the string could not be made (its exception is pending): no further JNI call over it
                    // (TODO J6)
                    jllama_strings_free(names, count);
                    return nullptr;
                }
                env->SetObjectArrayElement(out, static_cast<jsize>(i), name);
                env->DeleteLocalRef(name);
            }
        }
        jllama_strings_free(names, count);
        return out;
    });
}

JNIEXPORT void JNICALL Java_net_ladenthin_llama_TextToSpeech_deleteNative(JNIEnv *env, jclass clazz, jlong handle) {
    return jni_guard_impl(env, c_llama_error, [&]() -> void {
        (void)env;
        (void)clazz;
        jllama_tts_free(reinterpret_cast<jllama_tts_model *>(handle));
    });
}

} // extern "C"
