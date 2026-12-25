// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

#include "arg.h"
#include "llama.h"
#include "gguf.h"
#include "log.h"
#include "server-context.h"
#include "server-queue.h"
#include "server-task.h"
#include "server-schema.h"
#include "server-common.h"
#include "server-chat.h"
#include "server-http.h"
#include "mtmd-helper.h"
#include "base64.hpp"
#include "json-schema-to-grammar.h"
#include "imatrix-loader.h"
#include "../src/llama-ext.h" // LLAMA_MAX_POOL_SPANS
#include "imatrix_engine.h"   // file_refusal
#include "utils.hpp"
#include "jllama_engine.hpp"
#include "json_helpers.hpp"
#include "rpc_support.hpp"
#include "argv_options.hpp"
#include "env_utf8.hpp"
#include "numeric_locale.hpp"
#include "output_file.hpp"
#include "load_error_scope.hpp"

#include <deque>
#include <algorithm>
#include <cctype>
#include <atomic>
#include <chrono>
#include <clocale>
#include <condition_variable>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <set>
#include <optional>
#ifndef _WIN32
#include <cerrno>
#include <climits>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <thread>

namespace jllama::engine {

namespace {
// The downloader's errors name the URL they fetched, as it was given: with the user part of a URL
// (user:password@) and its query and fragment, which carry the credentials of a signed or tokenised
// URL. The load's error is shown and logged by its host, so every URL in the text keeps its scheme,
// host, port and path, and the rest is "***" (TODO SEC3).
std::string mask_url_secrets(const std::string &text) {
    std::string out;
    out.reserve(text.size());
    size_t pos = 0;
    while (true) {
        const size_t sep = text.find("://", pos);
        if (sep == std::string::npos) {
            out.append(text, pos, std::string::npos);
            return out;
        }
        const size_t authority = sep + 3;
        size_t end = authority;
        while (end < text.size() && !std::isspace(static_cast<unsigned char>(text[end])) && text[end] != '\'' &&
               text[end] != '"' && text[end] != '>' && text[end] != '<') {
            ++end;
        }
        out.append(text, pos, authority - pos);
        const size_t path = std::min(text.find_first_of("/?#", authority), end);
        const size_t at = text.rfind('@', path);
        size_t host = authority;
        if (at != std::string::npos && at >= authority && at < path) {
            out += "***@";
            host = at + 1;
        }
        const size_t tail = std::min(text.find_first_of("?#", authority), end);
        out.append(text, host, tail - host);
        if (tail < end) {
            out += text[tail];
            out += "***";
        }
        pos = end;
    }
}

// The reason a model failed to load. llama_model_load() catches the loader's exception and only logs it
// ("llama_model_load: error loading model: <reason>"), so the engine's own error could only say that the
// file did not load. While this thread loads a model, the llama/ggml log callback below keeps the last
// such reason -- the load that failed, not a probe of the fit before it, whose reason is the same in the
// common case; it forwards every line to common_log as common_log_default_callback does. Per thread,
// since a load runs on the caller's thread and the callback is called there, synchronously.
//
// The callback is the process's llama logger for good (init_common_for_load(), set_log_sink()): another
// thread's load must not take it away while this one is in its scope. common_init() pointed the logger at
// common_log_default_callback on every load, so a load on one thread dropped the reason of a load on
// another (769 of 1000 reasons lost with a second thread loading in a loop, measured 2026-11-27), and the
// fit's log scope (common/fit.cpp) saves and restores whatever logger is set, which is this one now.
//
// The same callback keeps the reason of a failed quantization ("llama_model_quantize: failed to quantize:
// <reason>"), which llama_model_quantize() catches and logs the same way: the scope names the marker.
thread_local kept_log_error *t_kept_error = nullptr;

constexpr const char *LOAD_ERROR_MARKER = "error loading model: ";
// A load whose model loaded and whose context did not: llama_init_from_model() catches the constructor's
// exception and logs it the same way (a ubatch too small for a draft's rollback, llama/patches/0069).
constexpr const char *CONTEXT_ERROR_MARKER = "failed to initialize the context: ";
// The refusals llama_init_from_model() makes before it builds a context, each an ERROR line of its own
// that starts with the function's name: a quantized V cache without flash attention, a ubatch of no tokens
// for an embedding context, cache types the model does not support, ... (TODO B5). The load reported
// "could not load model from given file path" alone for them.
constexpr const char *CONTEXT_REFUSAL_PREFIX = "llama_init_from_model: ";
constexpr const char *QUANTIZE_ERROR_MARKER = "failed to quantize: ";

// Where the callback forwards every line: common_log (common_log_default_callback), which a load and a
// log sink want, or the logger a host had set before a quantization installed the callback
// (keep_llama_log_errors()). A target is never freed: a line in flight on another thread may still read it;
// keep_llama_log_errors() keeps one per logger it wraps (g_llama_log_targets()).
//
// The logger a quantization finds may forward back to this callback: while a load on another thread is in
// the fit's log scope (patches/0041), llama's logger is the fit's, which forwards to the logger the fit
// saved -- this one. Wrapped as the target, it made the two call each other for good (a loop where both
// calls are tail calls, else a stack overflow), also after the fit restored this callback. So each target
// remembers the one before it, and a line that comes back to this callback on the same thread goes one
// target further back: to where the fit's logger would have sent it had this callback not been wrapped
// around it (CApiConcurrency.AQuantizationWhileAnotherThreadLoadsLeavesTheLlamaLoggerWorking).
struct llama_log_target {
    ggml_log_callback callback;
    void *user_data;
    const llama_log_target *previous;
};
const llama_log_target COMMON_LOG_TARGET{common_log_default_callback, nullptr, nullptr};
std::atomic<const llama_log_target *> g_llama_log_target{&COMMON_LOG_TARGET};
thread_local int t_llama_log_depth = 0; // how often this thread is inside the callback below

void llama_log_keeping_the_load_error(enum ggml_log_level level, const char *text, void *) {
    if (t_llama_log_depth == 0 && t_kept_error != nullptr && level == GGML_LOG_LEVEL_ERROR && text != nullptr) {
        const char *marker = t_kept_error->marker;
        const char *reason = std::strstr(text, marker);
        if (reason == nullptr && marker == LOAD_ERROR_MARKER) {
            marker = CONTEXT_ERROR_MARKER;
            reason = std::strstr(text, marker);
            if (reason == nullptr &&
                std::strncmp(text, CONTEXT_REFUSAL_PREFIX, std::strlen(CONTEXT_REFUSAL_PREFIX)) == 0) {
                marker = CONTEXT_REFUSAL_PREFIX;
                reason = text;
            }
        }
        if (reason != nullptr) {
            std::string kept(reason + std::strlen(marker));
            while (!kept.empty() && (kept.back() == '\n' || kept.back() == '\r')) {
                kept.pop_back();
            }
            t_kept_error->text = kept;
        }
    }
    const llama_log_target *target = g_llama_log_target.load(std::memory_order_acquire);
    for (int back = 0; back < t_llama_log_depth && target != nullptr; ++back) {
        target = target->previous;
    }
    if (target == nullptr) {
        target = &COMMON_LOG_TARGET;
    }
    if (target->callback != nullptr) {
        ++t_llama_log_depth;
        target->callback(level, text, target->user_data);
        --t_llama_log_depth;
    }
}

// Both ways of installing the callback below take it (TODO DL10): keep_llama_log_errors() reads the logger
// that is set and stores it as the target, and a first load on another thread between its read and its store
// was overwritten by the stderr default it had read -- llama's lines bypassed common_log until the next
// set_log_sink.
std::mutex g_llama_logger_install_mutex;
// Every target keep_llama_log_errors() made, under the mutex above. Never destroyed (a line on another thread
// may read a target at exit), and a deque, so a target keeps its address.
std::deque<llama_log_target> &g_llama_log_targets() {
    static auto *targets = new std::deque<llama_log_target>();
    return *targets;
}

// The callback above as llama's logger, forwarding to common_log (a load, a log sink).
void install_llama_logger_to_common_log() {
    std::lock_guard<std::mutex> lock(g_llama_logger_install_mutex);
    g_llama_log_target.store(&COMMON_LOG_TARGET, std::memory_order_release);
    llama_log_set(llama_log_keeping_the_load_error, nullptr);
}

// What common_init() does at the start of every load and server start, except two things: the llama logger
// stays the one that keeps the load's reason (see above), and the console's code pages stay what the host set.
// common_init() set both to UTF-8 on Windows (SetConsoleOutputCP, SetConsoleCP), a property of the console that
// outlived the JVM while Java went on writing in the code page it started with (TODO WN3); it is not called.
// Every call sets what common_init() sets on common_log -- the prefix and the timestamps, which
// --no-log-prefix / --no-log-timestamps of the argv then turn off again. llama/cmake/check-common-init.cmake
// holds common_init()'s body to exactly that, so a statement upstream adds there fails the configure instead of
// being skipped here.
void init_common_for_load() {
    static std::once_flag once;
    std::call_once(once, [] { install_llama_logger_to_common_log(); });
    common_log_set_prefix(common_log_main(), true);
    common_log_set_timestamps(common_log_main(), true);
}
} // namespace

// The callback above as llama's logger, forwarding to the logger that was set (llama's own stderr logger
// in a process that never loaded a model, or a host's): what a quantization, text to speech, the trainer
// and the importance matrix do, so that their reason is kept and their lines still go where they went.
void keep_llama_log_errors() {
    std::lock_guard<std::mutex> lock(g_llama_logger_install_mutex);
    ggml_log_callback callback = nullptr;
    void *user_data = nullptr;
    llama_log_get(&callback, &user_data);
    if (callback == llama_log_keeping_the_load_error) {
        return;
    }
    const llama_log_target *current = g_llama_log_target.load(std::memory_order_acquire);
    // A target is never freed, so one is made per logger and kept: the current target when it forwards to the
    // logger found already (a host that set its logger again, a quantization after every load), else an equal
    // one made before. Each call made a new one, which the next install of the common_log target left
    // unreachable (LeakSanitizer, TODO ME4) and which grew with every call.
    if (current->callback != callback || current->user_data != user_data) {
        const llama_log_target *target = nullptr;
        for (const llama_log_target &made : g_llama_log_targets()) {
            if (made.callback == callback && made.user_data == user_data && made.previous == current) {
                target = &made;
                break;
            }
        }
        if (target == nullptr) {
            target = &g_llama_log_targets().emplace_back(llama_log_target{callback, user_data, current});
        }
        g_llama_log_target.store(target, std::memory_order_release);
    }
    llama_log_set(llama_log_keeping_the_load_error, nullptr);
}

std::size_t llama_log_target_count_for_testing() {
    std::lock_guard<std::mutex> lock(g_llama_logger_install_mutex);
    return g_llama_log_targets().size();
}

load_error_scope::load_error_scope(const char *marker)
    : previous_(t_kept_error), kept_{marker != nullptr ? marker : LOAD_ERROR_MARKER, {}} {
    t_kept_error = &kept_;
}

load_error_scope::~load_error_scope() { t_kept_error = previous_; }

namespace {

// The ERROR lines the server logs on this thread while it loads a model, joined: server_context::load_model()
// returns false and only logs why (SRV_ERR, a line of common_log and none of llama's logger, so load_error_scope
// does not see it) -- a decision model it cannot use, an encoder-decoder with two slots, a projector or a draft
// that does not load. common_log hands each line over on the thread that logs it (llama/patches/0119).
thread_local std::string *t_server_errors = nullptr;

constexpr const char *SERVER_LINE_PREFIX = "srv "; // SRV_ERR: "srv  <function, right-aligned>: <text>"

void keep_server_error(const char *line) {
    if (t_server_errors == nullptr || std::strncmp(line, SERVER_LINE_PREFIX, std::strlen(SERVER_LINE_PREFIX)) != 0) {
        return;
    }
    std::string text(line);
    const size_t end_of_prefix = text.find(": ");
    if (end_of_prefix == std::string::npos) {
        return;
    }
    const size_t function = text.find_first_not_of(' ', std::strlen(SERVER_LINE_PREFIX));
    const std::string named = text.substr(function, end_of_prefix + 2 - function); // "load_model: "
    text.erase(0, end_of_prefix + 2);
    if (text.compare(0, named.size(), named) == 0) {
        text.erase(0, named.size()); // some lines name their function themselves as well
    }
    text.erase(text.find_last_not_of("\r\n") + 1);
    // the file that did not load: what the engine's own message says
    if (text.empty() || text.compare(0, std::strlen("failed to load model, '"), "failed to load model, '") == 0) {
        return;
    }
    *t_server_errors += (t_server_errors->empty() ? "" : "; ") + text;
}

class server_error_scope {
  public:
    server_error_scope() : previous_(t_server_errors) {
        common_log_set_error_observer(&keep_server_error);
        t_server_errors = &text_;
    }
    ~server_error_scope() { t_server_errors = previous_; }
    server_error_scope(const server_error_scope &) = delete;
    server_error_scope &operator=(const server_error_scope &) = delete;
    const std::string &text() const { return text_; }

  private:
    std::string *previous_;
    std::string text_;
};

// Sentinel value used by llama.cpp (since b7433) to indicate that n_parallel should be resolved
// automatically by the host application (common_params_parser_init() for LLAMA_EXAMPLE_SERVER).
constexpr int N_PARALLEL_AUTO = -1;

// Default n_parallel for the embedded library. Unlike the standalone llama.cpp server (which
// resolves auto to 4 for multi-client throughput), this library runs in-process with a single
// caller, so 1 slot is the appropriate default and preserves pre-b7433 behaviour.
constexpr int N_PARALLEL_DEFAULT = 1;

// Serialises every change this layer makes to common_log that pauses and resumes its worker thread
// (the sink, the log file, a parse with a log option that pauses it): two of them interleaved race
// on that std::thread -- a resume assigns a fresh thread over one another pause still joins, which is
// std::terminate -- and a pause that finds the worker already stopping returns before it is joined,
// so a fclose() could run under a flush. See set_log_sink in the header.
std::mutex g_common_log_mutex;

// Throws the exception a failed task result maps to: an error the server reports with code 400
// (ERROR_TYPE_INVALID_REQUEST, ERROR_TYPE_EXCEED_CONTEXT_SIZE) is the request's fault.
[[noreturn]] void throw_result_error(const server_task_result_ptr &result) {
    const std::string message = get_result_error_message(result);
    if (get_result_error_code(result) == 400) {
        throw jllama_invalid_request(message);
    }
    throw std::runtime_error(message);
}

void require_result_ok(const server_task_result_ptr &result) {
    if (!result) {
        throw std::runtime_error("No result");
    }
    if (result->is_error()) {
        throw_result_error(result);
    }
}

// A JSON request body; a body that does not parse is the request's fault.
json parse_json_body(const std::string &body_text) {
    try {
        return json::parse(body_text);
    } catch (const std::exception &e) {
        throw jllama_invalid_request(e.what());
    }
}

// Rethrows `e` under the rule of upstream's ex_wrapper (tools/server/server.cpp): a
// std::invalid_argument or a common_json_error out of tokenization, prompt formatting or a route
// handler is the request's fault, anything else a server error.
[[noreturn]] void rethrow_by_type(const std::exception &e) {
    if (dynamic_cast<const std::invalid_argument *>(&e) != nullptr ||
        dynamic_cast<const common_json_error *>(&e) != nullptr) {
        throw jllama_invalid_request(e.what());
    }
    throw std::runtime_error(e.what());
}

// llama.cpp spells a character its vocabulary has no token for with byte tokens
// (llama_vocab::byte_to_token, a token_to_id.at): a vocabulary without them throws the map's bare
// std::out_of_range ("unordered_map::at"), which names neither the cause nor the text. Runs a
// tokenization and names the cause instead.
template <typename F> auto naming_vocabulary_gaps(F &&tokenization) -> decltype(tokenization()) {
    try {
        return tokenization();
    } catch (const std::out_of_range &e) {
        throw std::runtime_error(
            std::string("the text has a character the model's vocabulary has no token for, and the vocabulary has "
                        "no byte tokens to spell it with (") +
            e.what() + ")");
    }
}

// The completion schema tokenizes some of the request's text itself -- a logit bias by text (both forms), the
// reasoning budget's tags and message, the preserved tokens and the words of grammar triggers -- and wraps what
// that throws into "Field '<name>': <what>", for a vocabulary gap the map's bare "unordered_map::at" (libstdc++'s
// words; libc++ and MSVC word it otherwise). The texts are tokenized here first, as the schema tokenizes them, so
// that a gap is named; a value of another type is left to the schema, which names it.
void name_vocabulary_gaps_of_schema_texts(const llama_vocab *vocab, const json &data) {
    const auto check = [vocab](const char *field, const std::string &text, bool parse_special) {
        try {
            static_cast<void>(
                naming_vocabulary_gaps([&]() { return common_tokenize(vocab, text, false, parse_special); }));
        } catch (const std::runtime_error &e) {
            throw jllama_invalid_request(std::string("Field '") + field + "': " + e.what());
        }
    };
    const auto string_of = [&data](const char *key) -> std::optional<std::string> {
        if (data.contains(key) && data.at(key).is_string()) {
            return data.at(key).get<std::string>();
        }
        return std::nullopt;
    };
    if (const auto tag = string_of("reasoning_budget_start_tag")) {
        check("reasoning_budget_start_tag", *tag, true);
    }
    bool has_end_tag = false;
    if (data.contains("reasoning_budget_end_tags") && data.at("reasoning_budget_end_tags").is_array()) {
        for (const auto &tag : data.at("reasoning_budget_end_tags")) {
            if (tag.is_string() && !tag.get<std::string>().empty()) {
                check("reasoning_budget_end_tags", tag.get<std::string>(), true);
                has_end_tag = true;
            }
        }
    } else if (const auto tag = string_of("reasoning_budget_end_tag")) {
        if (!tag->empty()) {
            check("reasoning_budget_end_tag", *tag, true);
            has_end_tag = true;
        }
    }
    if (const auto message = string_of("reasoning_budget_message")) {
        if (has_end_tag && !message->empty()) {
            check("reasoning_budget_message", *message, true);
        }
    }
    if (data.contains("preserved_tokens") && data.at("preserved_tokens").is_array()) {
        for (const auto &token : data.at("preserved_tokens")) {
            if (token.is_string()) {
                check("preserved_tokens", token.get<std::string>(), true);
            }
        }
    }
    if (data.contains("grammar_triggers") && data.at("grammar_triggers").is_array()) {
        for (const auto &trigger : data.at("grammar_triggers")) {
            if (trigger.is_object() && trigger.contains("type") && trigger.at("type").is_number_integer() &&
                trigger.at("type").get<int>() == COMMON_GRAMMAR_TRIGGER_TYPE_WORD && trigger.contains("value") &&
                trigger.at("value").is_string()) {
                check("grammar_triggers", trigger.at("value").get<std::string>(), true);
            }
        }
    }
    if (!data.contains("logit_bias")) {
        return;
    }
    const json &logit_bias = data.at("logit_bias");
    // the schema skips an entry whose bias is neither a number nor false before it tokenizes the text
    const auto takes_bias = [](const json &v) { return v.is_number() || (v.is_boolean() && !v.get<bool>()); };
    if (logit_bias.is_array()) {
        for (const auto &el : logit_bias) {
            if (el.is_array() && el.size() == 2 && el[0].is_string() && takes_bias(el[1])) {
                check("logit_bias", el[0].get<std::string>(), false);
            }
        }
    } else if (logit_bias.is_object()) {
        for (const auto &el : logit_bias.items()) {
            char *end = nullptr;
            static_cast<void>(std::strtol(el.key().c_str(), &end, 10));
            if (*end != 0 && takes_bias(el.value())) { // a key that is no token id is text
                check("logit_bias", el.key(), false);
            }
        }
    }
}

// server_response_reader::wait_for_all, cut at the next result once free() or jllama_model_interrupt
// set closing: upstream's asks its should_stop only after a poll without a result, so a batch whose
// results kept coming (embeddings or rerank over many inputs) ran to its end after an interrupt and
// answered OK (TODO E2). The reader's destructor cancels what is left.
server_response_reader::batch_response wait_for_all_results(jllama_context *jctx, server_response_reader &rd) {
    server_response_reader::batch_response br;
    br.results.resize(rd.id_tasks.size());
    const auto closing = [jctx] { return jctx->closing.load(); };
    while (rd.has_next()) {
        if (closing()) {
            br.is_terminated = true;
            return br;
        }
        server_task_result_ptr res = rd.next(closing);
        if (res == nullptr) {
            br.is_terminated = true;
            return br;
        }
        if (res->is_error()) {
            br.error = std::move(res);
            return br;
        }
        const size_t idx = res->index;
        if (idx >= br.results.size() || br.results[idx] != nullptr) {
            throw std::runtime_error("the server answered a result twice or out of range (index " +
                                     std::to_string(idx) + ")");
        }
        br.results[idx] = std::move(res);
    }
    return br;
}

// The batch completed without a task-level error, or this throws.
void require_batch_ok(const server_response_reader::batch_response &br) {
    if (br.error) {
        throw_result_error(br.error);
    }
    if (br.is_terminated) {
        // wait_for_all_results was cut short because free() set closing: the results vector is only
        // partially filled (null entries), so don't dereference it -- unwind cleanly instead.
        throw jllama_interrupted("inference interrupted by close()");
    }
}

// One indexed token task for batch submission (rerank and embeddings).
server_task indexed_token_task(server_response_reader &rd, server_task_type type, server_tokens &&tokens, int index,
                               task_response_type res_type) {
    server_task task(type);
    task.id = rd.get_new_id();
    task.tokens = std::move(tokens);
    task.index = index;
    task.params.res_type = res_type;
    return task;
}

// Posts one pre-built task at the front of the queue (as upstream does for its own introspection
// endpoints) and waits for its result; the task's id is assigned here.
//
// wake_and_post() has already left any idle-sleep state, so the task is guaranteed to be seen by a
// running loop. The is_sleeping() disjunct is only a backstop for the narrow window in which the
// queue could fall asleep again between the wake and this wait -- it takes a full idle period
// (>= 1s) of quiet to re-enter. Should it ever happen, the result is a thrown "No result" rather
// than a block until free(); upstream's /metrics handler adds the same guard for the same reason.
server_task_result_ptr post_and_wait(jllama_context *jctx, server_task task) {
    auto rd = jctx->server.get_response_reader();
    task.id = rd.get_new_id();
    wake_and_post(jctx, rd, std::move(task), true);
    auto result = rd.next([jctx, &rd] { return jctx->closing.load() || rd.queue_tasks.is_sleeping(); });
    if (!result && jctx->closing.load()) {
        throw jllama_interrupted("inference interrupted by close()");
    }
    require_result_ok(result);
    return result;
}

std::string one_shot(jllama_context *jctx, server_task task) {
    return safe_json_to_str(post_and_wait(jctx, std::move(task))->to_json());
}

// The special-token id map (a token is -1 / LLAMA_TOKEN_NULL when the model defines none).
json special_tokens_json(const llama_vocab *vocab) {
    return {
        {"bos", llama_vocab_bos(vocab)}, {"eos", llama_vocab_eos(vocab)}, {"eot", llama_vocab_eot(vocab)},
        {"sep", llama_vocab_sep(vocab)}, {"nl", llama_vocab_nl(vocab)},   {"pad", llama_vocab_pad(vocab)},
    };
}

// The streaming reader of a task, copied out under the lock so it stays alive across next(),
// which runs without the lock and may race a concurrent task_release()/free(). The caller claims the
// task (jllama_context::receiving) until its receive returns: a second receive while one waits would
// call next() on the same reader from two threads.
std::shared_ptr<server_response_reader> reader_of(jllama_context *jctx, int id_task) {
    std::lock_guard<std::mutex> lk(jctx->readers_mutex);
    if (jctx->closing.load()) {
        // jllama_model_interrupt cleared the readers (under this lock): the task was cut, not unknown
        throw jllama_interrupted("inference interrupted by close()");
    }
    auto it = jctx->readers.find(id_task);
    if (it == jctx->readers.end()) {
        throw std::runtime_error("Task not found");
    }
    if (!jctx->receiving.insert(id_task).second) {
        throw std::runtime_error("task " + std::to_string(id_task) +
                                 " is being received on another thread: receive a task on one thread at a time");
    }
    return it->second;
}

// Ends the claim reader_of() made.
struct receiving_claim {
    jllama_context *jctx;
    int id_task;
    ~receiving_claim() {
        std::lock_guard<std::mutex> lk(jctx->readers_mutex);
        jctx->receiving.erase(id_task);
    }
};

} // namespace

namespace {

// Whether the GGUF at path is known to have no classification head. False when it has one, and
// also when that cannot be told from this file alone: unreadable, or one shard of a split model
// (the head may be in another one).
bool gguf_lacks_classification_head(const std::string &path) {
    if (path.empty()) {
        return false;
    }
    gguf_init_params no_data = {true, nullptr};
    gguf_context *g = gguf_init_from_file(path.c_str(), no_data);
    if (g == nullptr) {
        return false;
    }
    // cls.weight, cls.bias, cls.output.weight, cls.norm.weight: any of them is a head
    bool lacks = true;
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
        if (std::strncmp(gguf_get_tensor_name(g, i), "cls.", 4) == 0) {
            lacks = false;
            break;
        }
    }
    const int64_t split_count = gguf_find_key(g, "split.count");
    if (split_count >= 0 && gguf_get_kv_type(g, split_count) == GGUF_TYPE_UINT16 &&
        gguf_get_val_u16(g, split_count) > 1) {
        lacks = false;
    }
    gguf_free(g);
    return lacks;
}

// The architecture the GGUF at path names (general.architecture), or "" when it cannot be read.
std::string gguf_architecture(const std::string &path) {
    if (path.empty()) {
        return std::string();
    }
    gguf_init_params no_data = {true, nullptr};
    gguf_context *g = gguf_init_from_file(path.c_str(), no_data);
    if (g == nullptr) {
        return std::string();
    }
    const int64_t key = gguf_find_key(g, "general.architecture");
    std::string arch =
        key >= 0 && gguf_get_kv_type(g, key) == GGUF_TYPE_STRING ? gguf_get_val_str(g, key) : std::string();
    gguf_free(g);
    return arch;
}

} // namespace

namespace {

// The host's decoder behind mtmd's interface. mtmd hands its functions only the state open()
// returned, so that state is wrapped with the decoder it belongs to; and it reports the stream
// through its own struct, which the host does not see (jllama_api.h has no mtmd type).
struct video_decoder_host {
    video_decoder fns;
    mtmd_helper_video_decoder mtmd = {};
    // The frames a stream may hand over, 0 for no limit; set once the context exists (TODO MM7). mtmd
    // keeps every frame until the prompt is tokenized, and only then does the server compare the tokens
    // with the context: every frame costs at least one token, two frames at most share theirs (a model
    // with temporal patches), so the frames after twice the context cannot turn the refusal into an
    // answer, and the stream ends there.
    std::atomic<int64_t> max_frames{0};

    explicit video_decoder_host(const video_decoder &decoder) : fns(decoder) {
        mtmd.user_data = this;
        mtmd.open = [](void *user_data, const char *path, const unsigned char *buf, size_t len,
                       mtmd_helper_video_stream_info *info) -> void * {
            const auto *host = static_cast<const video_decoder_host *>(user_data);
            uint32_t width = 0;
            uint32_t height = 0;
            float fps = 0.0f;
            int32_t n_frames = -1;
            float duration = -1.0f;
            void *state =
                host->fns.open(host->fns.user_data, path, buf, len, &width, &height, &fps, &n_frames, &duration);
            if (state == nullptr) {
                return nullptr;
            }
            info->width = width;
            info->height = height;
            info->fps = fps;
            info->n_frames = n_frames;
            info->duration = duration;
            // nothrow: the stream is the host's to close, and a std::bad_alloc would unwind through mtmd
            // with it open (TODO ME5)
            auto *wrapped = new (std::nothrow) opened{host, state, 0};
            if (wrapped == nullptr) {
                host->fns.close(state);
            }
            return wrapped;
        };
        if (fns.start != nullptr) {
            mtmd.start = [](void *state, uint32_t width, uint32_t height, float fps, bool *fps_picked) -> bool {
                const auto *o = static_cast<const opened *>(state);
                return o->host->fns.start(o->state, width, height, fps, fps_picked);
            };
        }
        mtmd.read_frame = [](void *state, unsigned char *rgb, uint32_t width, uint32_t height) -> bool {
            auto *o = static_cast<opened *>(state);
            const int64_t limit = o->host->max_frames.load();
            if (rgb != nullptr && limit > 0 && o->frames_kept >= limit) {
                if (o->frames_kept == limit) {
                    LOG_WRN("video_decoder_host: the video ends after %lld frames here, more than the context can "
                            "hold\n",
                            static_cast<long long>(limit));
                    o->frames_kept++; // warned once
                }
                return false;
            }
            const bool read = o->host->fns.read_frame(o->state, rgb, width, height);
            if (read && rgb != nullptr) {
                o->frames_kept++;
            }
            return read;
        };
        if (fns.read_audio != nullptr) {
            mtmd.read_audio = [](void *state, int sample_rate, size_t *n_samples) -> const float * {
                const auto *o = static_cast<const opened *>(state);
                return o->host->fns.read_audio(o->state, sample_rate, n_samples);
            };
        }
        mtmd.close = [](void *state) {
            const auto *o = static_cast<const opened *>(state);
            o->host->fns.close(o->state);
            delete o;
        };
    }
    video_decoder_host(const video_decoder_host &) = delete;
    video_decoder_host &operator=(const video_decoder_host &) = delete;
    ~video_decoder_host() {
        if (fns.release != nullptr) {
            fns.release(fns.user_data);
        }
    }

  private:
    struct opened {
        const video_decoder_host *host;
        void *state;
        int64_t frames_kept; // the frames read into mtmd's buffer (a skipped frame is not kept)
    };
};

// --log-file (and its variable LLAMA_ARG_LOG_FILE) opens a file of the process-wide common_log
// while the argv is parsed; common_params keeps no record of it. Without an owner the file stayed
// open after the model was freed, later models of the process kept writing into it, and Windows
// cannot delete it while the JVM runs. So the option is taken out of the argv, the variable out of
// the parse (patches/0109: the parse opened its file before the argv, which emptied it, also for a
// refused load and for a file the log writes already -- TODO Lg3), and the file opened here, after the
// parse accepted the rest: a refused parse opens nothing and closes nothing. The argv's option wins over
// the variable, as in the parse. Every load (later its model, or an embedded server) that names the current
// file holds it, under an id that is never reused, and the last holder that goes closes it: freeing a model,
// a load or start that fails (a failed one gave up the file another model of the same file writes -- with
// LLAMA_ARG_LOG_FILE every load of the process names it, the review of 2026-12-08). A load naming another
// file takes the file over from all of them, as it takes it in common_log, which writes one file. Guarded by
// g_common_log_mutex.
std::set<std::uint64_t> g_log_file_holders; // empty: no file of this layer's open
// The path each holder named (open_log_file_locked): a holder follows the path it named, not a name another holder
// used for the same file (follows_to), and a give-back can reopen a file by any name a holder gave it
// (live_names_of_record_file). Guarded by g_common_log_mutex.
std::map<std::uint64_t, std::string> g_log_file_named;
std::uint64_t g_next_log_file_owner = 1;
// The path of the file the holders hold (empty with none): a later load naming the same file keeps it
// open, since common_log opens a file for writing, which empties it -- the lines of the model still
// writing to it were gone (TODO Lg3).
std::string g_log_file_path;
// The file the log writes as the file system named it when it was opened (device and inode; POSIX only): a log
// rotation renames or removes the open file, and its path then names another file or none -- compared by path, a
// start naming it joined the rotated file, and the new file at the path stayed empty (the review of 264d9c88).
using log_file_id = std::optional<std::pair<unsigned long long, unsigned long long>>;
log_file_id g_log_file_identity;
struct log_file_pin;
using log_file_pin_ptr = std::shared_ptr<const log_file_pin>;
log_file_pin_ptr g_log_file_pin; // the file the log writes, pinned (log_file_pin); none without a file
// Whether the file the log writes was a regular file when the log opened it (log_file_is_regular): a give-back creates
// a file only where one was (release_log_file).
bool g_log_file_regular = true;

// The identity of the file at `path` now; none on Windows (an open file cannot be renamed or removed there, the path
// names it) and when nothing is at the path.
log_file_id log_file_identity(const std::string &path) {
#ifdef _WIN32
    (void)path;
    return std::nullopt;
#else
    struct stat status{};
    if (path.empty() || ::stat(path.c_str(), &status) != 0) {
        return std::nullopt;
    }
    return std::make_pair(static_cast<unsigned long long>(status.st_dev),
                          static_cast<unsigned long long>(status.st_ino));
#endif
}

// Whether two paths name the same file: on POSIX by the identity of the files at them (std::filesystem::equivalent
// answers false for a FIFO, a character device or /dev/stdout, which a log can be), else as std::filesystem does.
bool same_log_file(const std::string &a, const std::string &b) {
    if (a.empty() || b.empty()) {
        return false;
    }
#ifndef _WIN32
    const auto identity_a = log_file_identity(a);
    const auto identity_b = log_file_identity(b);
    if (identity_a.has_value() && identity_b.has_value()) {
        return *identity_a == *identity_b;
    }
#endif
    return jllama::same_file(a, b);
}

// The path `member` named (open_log_file_locked); `fallback` (its record's path) when it is not known.
const std::string &named_path(std::uint64_t member, const std::string &fallback) {
    const auto found = g_log_file_named.find(member);
    return found != g_log_file_named.end() ? found->second : fallback;
}

// Whether `member`, a holder of a record's file (`record_path`, `record_id`: the record's path and its identity, which
// a pin keeps the file's own), is a holder of the file at `path` (`id`, its identity): the record's own file, by
// identity (POSIX) -- a rotation renames or removes a file and its path then names another one or none, which
// compared by path made a record of the file "another file" and a start naming it by a name it still has empty it
// (the review of 2ced1d2f, LF24) --, or a file at the path the member itself named: holders follow the path they
// named to the new file a rotation leaves there (ALoadNamingARotatedLogFileOpensTheNewFileAtThePath), and only that
// path -- one path per file made them follow a name another holder used (the reviews of ef7e6fd and 5c96100).
bool follows_to(std::uint64_t member, const std::string &record_path, const log_file_id &record_id,
                const std::string &path, const log_file_id &id) {
    if (path.empty()) {
        return false;
    }
#ifndef _WIN32
    if (id.has_value() && record_id.has_value() && *id == *record_id) {
        return true;
    }
#endif
    return same_log_file(named_path(member, record_path), path);
}

// Whether `path` names the file the log writes (caller holds g_common_log_mutex): on POSIX the file at the path must
// be the one that was opened -- whatever the path it was opened under: a hard link to it, with that name renamed away,
// is the same file, and a new file at the old path after a rotation is not; on Windows, where an open file cannot be
// renamed or removed, the paths decide.
bool is_current_log_file(const std::string &path) {
    if (path.empty() || g_log_file_holders.empty()) {
        return false;
    }
#ifdef _WIN32
    return jllama::same_file(path, g_log_file_path);
#else
    const auto now = log_file_identity(path);
    return now.has_value() && g_log_file_identity.has_value() && *now == *g_log_file_identity;
#endif
}

using jllama::long_option_name;
using jllama::option_positions;

// The variables a parse of this layer leaves to it (patches/0109), for the length of a scope.
const std::vector<std::string> SKIPPED_PARSE_VARIABLES = {"LLAMA_ARG_LOG_FILE"};
struct skipped_env_scope {
    skipped_env_scope() { common_params_set_skipped_env(&SKIPPED_PARSE_VARIABLES); }
    ~skipped_env_scope() { common_params_set_skipped_env(nullptr); }
    skipped_env_scope(const skipped_env_scope &) = delete;
    skipped_env_scope &operator=(const skipped_env_scope &) = delete;
};

// Removes every "--log-file <path>" (index 0 is the program name) and returns the last path, as the
// parse would keep it; none when there is none, and an empty path for --log-file "" (no log file:
// llama.cpp's parse closes the file then). An option without a value stays, for the parse to
// refuse ("expected value for argument"). The argv is read by position, as the parse reads it: a value of
// another option that reads "--log-file" is that option's value.
std::optional<std::string> take_log_file_option(std::vector<std::string> &argv) {
    std::optional<std::string> path;
    std::vector<bool> taken(argv.size(), false);
    for (const size_t i : option_positions(argv)) {
        if (i + 1 < argv.size() && long_option_name(argv[i]) == "--log-file") {
            path = argv[i + 1];
            taken[i] = true;
            taken[i + 1] = true;
        }
    }
    std::vector<std::string> kept;
    kept.reserve(argv.size());
    for (size_t i = 0; i < argv.size(); i++) {
        if (!taken[i]) {
            kept.push_back(argv[i]);
        }
    }
    argv = std::move(kept);
    return path;
}

// The log file a load asks for: the argv's --log-file (taken out of it), else LLAMA_ARG_LOG_FILE -- set, also
// when empty: llama.cpp's parse applies a variable that is set and empty (an empty LLAMA_ARG_LOG_FILE closes the
// log's file, TODO B6). Read as UTF-8, as the parse reads it (patches/0030).
std::optional<std::string> take_log_file(std::vector<std::string> &argv) {
    std::optional<std::string> path = take_log_file_option(argv);
    return path.has_value() ? path : env_utf8("LLAMA_ARG_LOG_FILE");
}

// Removes every --vocab-only (index 0 is the program name) and says whether there was one. It is no option of
// llama.cpp's parse, so the option table does not know it and option_positions counts it as a name of its own; read
// by position, as the parse reads the argv: a value of another option that reads "--vocab-only" is that option's
// value (it was taken by name, which made the model vocab-only and left the option without its value).
bool take_vocab_only_flag(std::vector<std::string> &argv) {
    std::vector<bool> taken(argv.size(), false);
    bool found = false;
    for (const size_t i : option_positions(argv)) {
        if (long_option_name(argv[i]) == "--vocab-only") {
            taken[i] = true;
            found = true;
        }
    }
    std::vector<std::string> kept;
    kept.reserve(argv.size());
    for (size_t i = 0; i < argv.size(); i++) {
        if (!taken[i]) {
            kept.push_back(argv[i]);
        }
    }
    argv = std::move(kept);
    return found;
}

// Whether the argv names the long option `name` (index 0 is the program name), read by position as the parse
// reads it.
bool has_long_option(const std::vector<std::string> &argv, const char *name) {
    for (const size_t i : option_positions(argv)) {
        if (long_option_name(argv[i]) == name) {
            return true;
        }
    }
    return false;
}

// The files the server's parse reads (patches/0093), read here before the parse's locks are taken: a pipe, an
// open standard input or a file on a slow mount held the registry and the log lock, and with them every other
// load, server start and logger swap, for as long as its reader waited (TODO CC1). Read as the parse reads them
// (text mode, the name as UTF-8); a file that cannot be opened is left to the parse, which names it. The argv
// is read by position, as in take_log_file_option.
const char *const PARSE_FILE_OPTIONS[] = {
    "--grammar-file",      "-jf",           "--json-schema-file", "--chat-template-file", "--ui-config-file",
    "--webui-config-file", "--api-key-file"};
const char *const PARSE_FILE_VARIABLES[] = {"LLAMA_ARG_CHAT_TEMPLATE_FILE", "LLAMA_ARG_UI_CONFIG_FILE",
                                            "LLAMA_ARG_API_KEY_FILE"};

void read_parse_file(const std::string &path, std::map<std::string, std::string> &files) {
    if (files.count(path) != 0) {
        return;
    }
    try {
        std::ifstream file(std::filesystem::u8path(path));
        if (!file) {
            return;
        }
        files[path] = std::string((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    } catch (const std::exception &) {
        // a name that is no UTF-8 (u8path throws on Windows): left to the parse, which names the file
    }
}

std::map<std::string, std::string> read_parse_files(const std::vector<std::string> &argv) {
    std::map<std::string, std::string> files;
    for (const char *name : PARSE_FILE_VARIABLES) {
        if (const std::optional<std::string> path = env_utf8(name)) {
            read_parse_file(*path, files);
        }
    }
    for (const size_t i : option_positions(argv)) {
        if (i + 1 >= argv.size()) {
            continue;
        }
        const std::string name = long_option_name(argv[i]);
        for (const char *option : PARSE_FILE_OPTIONS) {
            if (name == option) {
                read_parse_file(argv[i + 1], files);
                break;
            }
        }
    }
    return files;
}

// Hands the parses of this thread the files read before them, for the length of a scope.
struct parse_files_scope {
    explicit parse_files_scope(const std::map<std::string, std::string> &files) {
        common_params_set_read_files(&files);
    }
    ~parse_files_scope() { common_params_set_read_files(nullptr); }
    parse_files_scope(const parse_files_scope &) = delete;
    parse_files_scope &operator=(const parse_files_scope &) = delete;
};

// What the log options of an argv change in the process-wide common_log while it is read: --log-disable pauses
// the worker, --log-jsonl, --log-colors, --log-prefix, --log-timestamps, -v and -lv set it (and every load or
// classic server start turns the prefix and timestamps on before it, init_common_for_load). A load or start puts
// back the parts it set when it fails, whatever made it fail -- the parse, a refusal after it, a model that does not
// load, a server that does not listen, an exception --, so that a failed one leaves the log of the process as it
// was (it left it disabled or JSONL for good, the review of 2026-11-18; patches/0107 for the getters). Another start
// or setLogger may change the log while a load downloads or loads, so each part records the start that set it last
// (g_log_part_writer): a failed start puts back only the parts it set last and nobody changed since, and a part a
// later start set too goes to that start -- what the failed one found there becomes what the later one puts back
// if it fails (inherit_locked). Value comparison alone undid a later start that set the same value, and a state
// read before the parse lock blamed a start for what another did before its parse (the review of 50dd3f41). The
// log file is the holders' (open_log_file_locked, release_log_file).
} // namespace

namespace {
// The parts, in the order a failed start puts them back (the worker last, after its settings)
enum log_part : int { PART_JSONL, PART_VERBOSITY, PART_PREFIX, PART_TIMESTAMPS, PART_COLORS, PART_RUNNING };

int read_log_part(int part) {
    common_log *log = common_log_main();
    switch (part) {
    case PART_JSONL:
        return common_log_get_jsonl() ? 1 : 0;
    case PART_VERBOSITY:
        return common_log_get_verbosity_thold();
    case PART_PREFIX:
        return common_log_get_prefix(log) ? 1 : 0;
    case PART_TIMESTAMPS:
        return common_log_get_timestamps(log) ? 1 : 0;
    case PART_COLORS:
        return common_log_get_colors(log) ? 1 : 0;
    default:
        return common_log_get_running(log) ? 1 : 0;
    }
}

void write_log_part(int part, int value) {
    common_log *log = common_log_main();
    switch (part) {
    case PART_JSONL:
        common_log_set_jsonl(value != 0);
        break;
    case PART_VERBOSITY:
        common_log_set_verbosity_thold(value);
        break;
    case PART_PREFIX:
        common_log_set_prefix(log, value != 0);
        break;
    case PART_TIMESTAMPS:
        common_log_set_timestamps(log, value != 0);
        break;
    case PART_COLORS:
        common_log_set_colors(log, value != 0 ? LOG_COLORS_ENABLED : LOG_COLORS_DISABLED);
        break;
    default:
        if (value != 0) {
            common_log_resume(log);
        } else {
            common_log_pause(log);
        }
        break;
    }
}

// Guarded by g_common_log_mutex: the start that set each part last (0: none of the starts of this layer), the next
// start's token, and the starts that have begun and not ended.
std::array<std::uint64_t, log_start_scope::PARTS> g_log_part_writer{};
std::uint64_t g_next_log_start = 1;
std::vector<log_start_scope *> g_live_log_starts;
} // namespace

void log_start_scope::begin_locked() {
    if (begun_) {
        return;
    }
    begun_ = true;
    token_ = g_next_log_start++;
    for (int part = 0; part < PARTS; part++) {
        before_[part] = read_log_part(part);
        previous_writer_[part] = g_log_part_writer[part];
    }
    if (init_) {
        init_common_for_load();
    }
    g_live_log_starts.push_back(this);
}

void log_start_scope::end_locked() {
    if (!begun_ || ended_) {
        return;
    }
    ended_ = true;
    for (int part = 0; part < PARTS; part++) {
        const int now = read_log_part(part);
        // the parse sets the threshold every time (common_params_parse_ex), a load or classic start the prefix
        // and timestamps (init_common_for_load); the other parts are the start's when it changed them
        const bool always = part == PART_VERBOSITY || (init_ && (part == PART_PREFIX || part == PART_TIMESTAMPS)) ||
                            (named_ & (1u << part)) != 0;
        claimed_[part] = always || now != before_[part];
        if (claimed_[part]) {
            mine_[part] = now;
            g_log_part_writer[part] = token_;
        }
    }
}

void log_start_scope::inherit_locked(int part, std::uint64_t from, int before, std::uint64_t previous_writer) {
    if (claimed_[part] && previous_writer_[part] == from) {
        before_[part] = before;
        previous_writer_[part] = previous_writer;
    }
}

log_start_scope::~log_start_scope() {
    if (!begun_) {
        return;
    }
    try {
        std::lock_guard<std::mutex> lock(g_common_log_mutex);
        g_live_log_starts.erase(std::remove(g_live_log_starts.begin(), g_live_log_starts.end(), this),
                                g_live_log_starts.end());
        if (handed_) {
            return;
        }
        for (int part = 0; part < PARTS; part++) {
            if (!claimed_[part]) {
                continue;
            }
            if (g_log_part_writer[part] == token_) {
                // still this start's: put back, unless something outside the starts changed it since
                const bool unchanged = read_log_part(part) == mine_[part];
                if (unchanged && before_[part] != mine_[part]) {
                    write_log_part(part, before_[part]);
                }
                g_log_part_writer[part] = unchanged ? previous_writer_[part] : 0;
            } else {
                // a later start set it too: what this one found there is what that one puts back
                for (log_start_scope *live : g_live_log_starts) {
                    live->inherit_locked(part, token_, before_[part], previous_writer_[part]);
                }
            }
        }
    } catch (...) {
        // a worker that cannot be restarted (std::system_error from std::thread): the log stays as it is
    }
}

namespace {
// Records what a start has set on the log when the scope of the log lock it is declared in ends -- declared after
// the lock, so it runs while the lock is held, also when the scope is left by an exception.
struct record_log_state_on_exit {
    log_start_scope &scope;
    ~record_log_state_on_exit() { scope.end_locked(); }
};

// The parts the argv (and the variables of its parse) set whatever they held: a start that sets the value a part has
// sets it all the same, and owns it as the last one that did. The threshold is set by every parse anyway; a log file
// the start names sets the worker running, which open_log_file_locked names (it resumes the worker for the file
// already open too).
unsigned log_parts_named(const std::vector<std::string> &argv) {
    unsigned mask = 0;
    for (const size_t i : option_positions(argv)) {
        const std::string name = long_option_name(argv[i]);
        if (name == "--log-disable") {
            mask |= 1u << PART_RUNNING;
        } else if (name == "--log-jsonl" || name == "--no-log-jsonl") {
            mask |= 1u << PART_JSONL;
        } else if (name == "--log-colors") {
            mask |= 1u << PART_COLORS;
        } else if (name == "--log-prefix" || name == "--no-log-prefix") {
            mask |= 1u << PART_PREFIX;
        } else if (name == "--log-timestamps" || name == "--no-log-timestamps") {
            mask |= 1u << PART_TIMESTAMPS;
        }
    }
    // an option with a negative form is also set by LLAMA_ARG_NO_<name>, which the parse reads as <name>=0
    // (common_arg::get_value_from_env)
    const std::pair<const char *, log_part> variables[] = {{"LLAMA_ARG_LOG_JSONL", PART_JSONL},
                                                           {"LLAMA_ARG_NO_LOG_JSONL", PART_JSONL},
                                                           {"LLAMA_ARG_LOG_COLORS", PART_COLORS},
                                                           {"LLAMA_ARG_LOG_PREFIX", PART_PREFIX},
                                                           {"LLAMA_ARG_NO_LOG_PREFIX", PART_PREFIX},
                                                           {"LLAMA_ARG_LOG_TIMESTAMPS", PART_TIMESTAMPS},
                                                           {"LLAMA_ARG_NO_LOG_TIMESTAMPS", PART_TIMESTAMPS}};
    for (const auto &[variable, part] : variables) {
        if (std::getenv(variable) != nullptr) {
            mask |= 1u << part;
        }
    }
    return mask;
}

// A descriptor that keeps the inode of a file the log opened allocated while the log or a takeover record names it
// (POSIX): the identity a record compares is then the file's own. A record's file is closed (the takeover closed it),
// and once it was deleted ext4 gave its inode to the next file created -- a new log file a start named was taken for
// the record's and the record's holders were merged into it (the review of 0691abf). It also reopens the file for a
// give-back under whatever name it has now (live_names_of_record_file). Linux: O_PATH, which neither reads nor writes
// (a FIFO's reader counts no reader in it); elsewhere a regular file only, read-only -- a FIFO opened for reading would
// make the process a reader of its own log. None on Windows, where a path names an open file.
struct log_file_pin {
    explicit log_file_pin(int descriptor) : fd(descriptor) {}
    ~log_file_pin() {
#ifndef _WIN32
        if (fd >= 0) {
            ::close(fd);
        }
#endif
    }
    log_file_pin(const log_file_pin &) = delete;
    log_file_pin &operator=(const log_file_pin &) = delete;
    int fd;
};

log_file_pin_ptr pin_log_file(const std::string &path) {
#ifdef _WIN32
    (void)path;
    return nullptr;
#else
    if (path.empty()) {
        return nullptr;
    }
#ifdef O_PATH
    const int fd = ::open(path.c_str(), O_PATH | O_CLOEXEC);
#else
    struct stat status{};
    if (::stat(path.c_str(), &status) != 0 || !S_ISREG(status.st_mode)) {
        return nullptr;
    }
    const int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
#endif
    if (fd < 0) {
        return nullptr;
    }
    auto pin = std::make_shared<const log_file_pin>(fd);
#ifndef O_PATH
    struct stat opened{};
    if (::fstat(fd, &opened) != 0 || !S_ISREG(opened.st_mode)) {
        return nullptr;
    }
#endif
    return pin;
#endif
}

log_file_id pinned_identity(const log_file_pin &pin) {
#ifdef _WIN32
    (void)pin;
    return std::nullopt;
#else
    struct stat status{};
    if (::fstat(pin.fd, &status) != 0) {
        return std::nullopt;
    }
    return std::make_pair(static_cast<unsigned long long>(status.st_dev),
                          static_cast<unsigned long long>(status.st_ino));
#endif
}

// Whether the file the log opened at `path` is a regular file, read from its pin when it has one; true when that cannot
// be told, and on Windows. A FIFO is pinned on Linux only (log_file_pin), so a give-back cannot find one that was
// renamed elsewhere, and falling back to its path created a regular file where it had been (macOS, run 49096171215).
bool log_file_is_regular(const std::string &path, const log_file_pin *pin) {
#ifdef _WIN32
    (void)path;
    (void)pin;
    return true;
#else
    struct stat status{};
    const int result = pin != nullptr ? ::fstat(pin->fd, &status) : ::stat(path.c_str(), &status);
    return result != 0 || S_ISREG(status.st_mode);
#endif
}

// the directory /proc/self/fd/<pin> is looked up in (set_proc_self_fd_for_testing)
std::atomic<const char *> g_proc_self_fd{nullptr};

// Whether a name is one an NFS client gives a file deleted while a descriptor holds it (a "silly rename", removed
// when the last descriptor closes): such a file counts as deleted.
bool nfs_silly_renamed(const std::string &name) {
    const size_t slash = name.find_last_of('/');
    return name.compare(slash == std::string::npos ? 0 : slash + 1, 4, ".nfs") == 0;
}

// A holder whose hold on a file waits for starts (confirm_log_file): it holds the file once, from each of its
// groups, one start succeeded, and loses the hold when every start of one group is gone without succeeding. A group
// is the starts that named the file while a takeover of the holder's file was pending -- only they bring the
// holder back (a start that named the file after that takeover stood does not, TODO LF28) -- and a holder deferred
// twice (its file replaced again before it was back) waits for one start of each group (LF27); merged into the
// file's own holders, it keeps waiting (LF26: the merge made it a holder at once).
struct deferred_log_file_holder {
    std::uint64_t holder = 0;
    std::vector<std::set<std::uint64_t>> groups;
};
using deferred_log_file_holders = std::vector<deferred_log_file_holder>;

// The files the log wrote before the starts that are still pending took it over, oldest first, each with the
// holders it had then: what is given back when every holder of the file that replaced it is gone without a start
// that succeeded (release_log_file). Guarded by g_common_log_mutex. A start that succeeds (confirm_log_file) makes
// its takeover stand, and with it every one before it.
struct taken_log_file {
    std::string path;
    log_file_id identity; // what the file was when the log opened it (follows_to); none without a pin
    log_file_pin_ptr pin; // keeps the identity the file's own, and reopens it (log_file_pin)
    std::set<std::uint64_t> holders;
    // holders of this file whose own record a takeover that succeeded dropped while a start holding this one was
    // pending: they hold the file again when the starts they wait for succeed
    deferred_log_file_holders deferred;
    bool regular = true; // the file was a regular file (g_log_file_regular): only then is one created at its path
};
std::vector<taken_log_file> g_log_files_taken;
// the deferred holders of the current file (see taken_log_file)
deferred_log_file_holders g_log_file_deferred;

// The holders of a record's file and the holders deferred to it (live_names_of_record_file, the scan of
// open_log_file_locked).
std::vector<std::uint64_t> members_of(const taken_log_file &taken) {
    std::vector<std::uint64_t> members(taken.holders.begin(), taken.holders.end());
    for (const deferred_log_file_holder &deferred : taken.deferred) {
        members.push_back(deferred.holder);
    }
    return members;
}

// The names a give-back can reopen a record's file itself by, each naming the pinned file now (caller holds
// g_common_log_mutex): the record's path and the paths its holders named -- no /proc needed (reopened only through
// /proc, a process without one, a chroot or a sandbox, lost the file and the next start emptied it, the review of
// ef7e6fd; a joiner's name is how a file that left the opener's path is found there, the review of 5c96100) --, else
// the file under the name it has now: through /proc/self/fd on Linux, by the name the system gives it on macOS. None
// without a pin, for a deleted file (writing it would be lost, also when an NFS client keeps it under a hidden .nfs
// name, which it removes with the last descriptor), and for a file no name reaches.
std::vector<std::string> live_names_of_record_file(const taken_log_file &taken) {
    std::vector<std::string> names;
#ifndef _WIN32
    struct stat status{};
    if (taken.pin == nullptr || ::fstat(taken.pin->fd, &status) != 0 || status.st_nlink == 0) {
        return names;
    }
    const log_file_id pinned = pinned_identity(*taken.pin);
    std::vector<std::string> candidates = {taken.path};
    for (const std::uint64_t member : members_of(taken)) {
        candidates.push_back(named_path(member, taken.path));
    }
    for (const std::string &candidate : candidates) {
        if (!candidate.empty() && log_file_identity(candidate) == pinned &&
            std::find(names.begin(), names.end(), candidate) == names.end()) {
            names.push_back(candidate);
        }
    }
    if (!names.empty()) {
        return names;
    }
#if defined(__linux__)
    const char *prefix = g_proc_self_fd.load();
    const std::string link = std::string(prefix != nullptr ? prefix : "/proc/self/fd/") + std::to_string(taken.pin->fd);
    char target[PATH_MAX];
    const ssize_t length = ::readlink(link.c_str(), target, sizeof(target) - 1);
    if (length > 0 && !nfs_silly_renamed(std::string(target, static_cast<size_t>(length)))) {
        names.push_back(link);
    }
#elif defined(__APPLE__)
    char name[PATH_MAX];
    if (::fcntl(taken.pin->fd, F_GETPATH, name) != -1 && !nfs_silly_renamed(name)) {
        names.push_back(name);
    }
#endif
#else
    (void)taken;
#endif
    return names;
}

// Opens `path` for the log -- appending when `append` -- and records what it is (caller holds g_common_log_mutex):
// pinned (`pin` when the caller has the file's pin already, as a give-back does), its identity read from the pin.
void open_log_file_path(common_log *log, const std::string &path, bool append, log_file_pin_ptr pin = nullptr) {
    if (path.empty()) {
        common_log_set_file(log, nullptr);
    } else if (append) {
        common_log_set_file_append(log, path.c_str());
    } else {
        common_log_set_file(log, path.c_str());
    }
    g_log_file_pin = path.empty() ? nullptr : (pin != nullptr ? std::move(pin) : pin_log_file(path));
    g_log_file_identity = g_log_file_pin != nullptr ? pinned_identity(*g_log_file_pin) : log_file_identity(path);
    g_log_file_regular = path.empty() || log_file_is_regular(path, g_log_file_pin.get());
}

// Opens `path` as the log file (if any) and makes a new holder of it; 0 when the start names none. Caller holds
// g_common_log_mutex. `disabled`: the argv has --log-disable, which the parse applied by pausing the log worker --
// and opening a file resumes it, so it is paused again, as upstream's order (the file first, the option after it)
// leaves it. Naming a file turns the log on as llama.cpp's --log-file does (common_log_set_file resumes the
// worker), also when it is the file already open, and `scope` records the running state as a part the start set:
// a start that joined the file without resuming claimed a pause another start made, and one that claimed nothing
// lost its log when the start that opened the file failed (the reviews of dc101fb4 and 5db82e2b). Another file, or
// none (--log-file ""), takes the log over from every holder of the current one: recorded, so that a start that
// fails gives it back. The file a pending takeover replaced is reopened for appending (its holders still write it,
// and get it back when the takeover fails), and its holders hold it again once the start that names it succeeds
// (confirm_log_file) -- merged at once, a failure of that start left the log on it (the review of 264d9c88). The path
// of a log file that was rotated (renamed or removed while open) names a new file: a start naming it takes the log
// over to that file, and gives back the rotated file itself when it fails (live_names_of_record_file; by the path only
// once the file was deleted, or without a pin, and a new file there only where a regular file was). A common_log call
// that throws (std::system_error from std::thread) leaves the records as they were.
std::uint64_t open_log_file_locked(const std::optional<std::string> &option, bool disabled, log_start_scope &scope) {
    if (!option.has_value()) {
        return 0;
    }
    const std::string &path = *option;
    common_log *log = common_log_main();
    const std::uint64_t holder = g_next_log_file_owner++;
    const std::vector<taken_log_file> taken_before = g_log_files_taken;
    const std::set<std::uint64_t> holders_before = g_log_file_holders;
    const deferred_log_file_holders deferred_before = g_log_file_deferred;
    const std::string path_before = g_log_file_path;
    const auto identity_before = g_log_file_identity;
    const log_file_pin_ptr pin_before = g_log_file_pin;
    const bool regular_before = g_log_file_regular;
    const std::map<std::uint64_t, std::string> named_before = g_log_file_named;
    try {
        if (is_current_log_file(path)) {
            // the file the log writes already: kept open, not emptied, one holder more
            g_log_file_holders.insert(holder);
#ifndef _WIN32
            if (g_log_file_pin == nullptr && log_file_identity(g_log_file_path) != g_log_file_identity) {
                // its recorded path names it no more (a rotation renamed or removed it): the name this start used
                // does, and a give-back reopens the file by it -- by the dead path, it created a new file there (the
                // review of 2ced1d2f, LF24)
                g_log_file_path = path;
            }
#endif
            common_log_resume(log);
        } else {
            const log_file_id named = log_file_identity(path);
            bool replaced = false;
            for (const taken_log_file &taken : g_log_files_taken) {
                for (const std::uint64_t member : members_of(taken)) {
                    replaced = replaced || follows_to(member, taken.path, taken.identity, path, named);
                }
            }
            if (!g_log_file_holders.empty()) {
                g_log_files_taken.push_back(
                    {g_log_file_path, g_log_file_pin != nullptr ? g_log_file_identity : std::nullopt, g_log_file_pin,
                     g_log_file_holders, g_log_file_deferred, g_log_file_regular});
            }
            g_log_file_holders = {holder};
            g_log_file_deferred.clear();
            g_log_file_path = path;
            // --log-file "": no log file, as llama.cpp's parse makes of it -- the file closed for every holder (a
            // later load naming the file opens it again, TODO B6)
            open_log_file_path(log, path, replaced);
        }
        g_log_file_named[holder] = path;
        if (disabled) {
            common_log_pause(log);
        }
    } catch (...) {
        g_log_files_taken = taken_before;
        g_log_file_holders = holders_before;
        g_log_file_deferred = deferred_before;
        g_log_file_path = path_before;
        g_log_file_identity = identity_before;
        g_log_file_pin = pin_before;
        g_log_file_regular = regular_before;
        g_log_file_named = named_before;
        throw;
    }
    if (!path.empty()) {
        scope.name_parts(1u << PART_RUNNING);
    }
    return holder;
}

// The start of `holder` succeeded: its takeover stands, and so does every one before it -- the files those took over
// are not given back any more. A deferred holder counts it in every group that names it, and holds its file once
// every group has a start that succeeded. The holders of the files below that write the file it holds (a file named
// again while a takeover of it was pending) hold it again, and their deferred holders keep waiting for their starts
// -- merged at once, they held the file without them (TODO LF26); the holders of a file a pending start above names
// again are deferred to the holders of that level, the starts that named it while this takeover was pending (they
// hold the file again when one of them succeeds: dropped here, they lost it when the takeover succeeded before that
// start, and kept it in the other order -- the review of the record stack, round four; a start that names the file
// later brings nobody back, LF28), a deferred holder to them as well as to its own starts (LF27); the others lose
// their file, which the takeover took.
void confirm_log_file(std::uint64_t holder) noexcept {
    if (holder == 0) {
        return;
    }
    try {
        std::lock_guard<std::mutex> lk(g_common_log_mutex);
        const size_t current = g_log_files_taken.size();
        const auto holders_of = [current](size_t at) -> std::set<std::uint64_t> & {
            return at == current ? g_log_file_holders : g_log_files_taken[at].holders;
        };
        const auto deferred_of = [current](size_t at) -> deferred_log_file_holders & {
            return at == current ? g_log_file_deferred : g_log_files_taken[at].deferred;
        };
        // every group that names the start is met first (moves only, nothing that allocates), and the holds with no
        // group left are promoted after: a std::bad_alloc in a promotion leaves an entry without groups, which the next
        // confirm promotes, not entries still waiting for a start that succeeded and never confirms again
        for (size_t at = 0; at <= current; at++) {
            for (deferred_log_file_holder &entry : deferred_of(at)) {
                entry.groups.erase(
                    std::remove_if(entry.groups.begin(), entry.groups.end(),
                                   [holder](const std::set<std::uint64_t> &group) { return group.count(holder) != 0; }),
                    entry.groups.end());
            }
        }
        for (size_t at = 0; at <= current; at++) {
            deferred_log_file_holders &deferred = deferred_of(at);
            for (auto entry = deferred.begin(); entry != deferred.end();) {
                if (entry->groups.empty()) {
                    holders_of(at).insert(entry->holder);
                    entry = deferred.erase(entry);
                } else {
                    ++entry;
                }
            }
        }
        size_t level = current;
        if (g_log_file_holders.count(holder) == 0) {
            level = current + 1;
            for (size_t candidate = current; candidate-- > 0;) {
                if (g_log_files_taken[candidate].holders.count(holder) != 0) {
                    level = candidate;
                    break;
                }
            }
            if (level > current) {
                return;
            }
        }
        const auto path_of = [current](size_t at) -> const std::string & {
            return at == current ? g_log_file_path : g_log_files_taken[at].path;
        };
        const auto identity_of = [current](size_t at) -> const log_file_id & {
            return at == current ? g_log_file_identity : g_log_files_taken[at].identity;
        };
        for (size_t below = 0; below < level; below++) {
            const taken_log_file &taken = g_log_files_taken[below];
            const auto carry = [&](std::uint64_t member, const std::vector<std::set<std::uint64_t>> &groups) {
                if (follows_to(member, taken.path, taken.identity, path_of(level), identity_of(level))) {
                    if (groups.empty()) {
                        holders_of(level).insert(member);
                    } else {
                        deferred_of(level).push_back({member, groups});
                    }
                    return;
                }
                for (size_t above = level + 1; above <= current; above++) {
                    if (!holders_of(above).empty() &&
                        follows_to(member, taken.path, taken.identity, path_of(above), identity_of(above))) {
                        deferred_log_file_holder deferred{member, groups};
                        deferred.groups.push_back(holders_of(above));
                        deferred_of(above).push_back(std::move(deferred));
                    }
                }
            };
            for (const std::uint64_t member : taken.holders) {
                carry(member, {});
            }
            for (const deferred_log_file_holder &deferred : taken.deferred) {
                carry(deferred.holder, deferred.groups);
            }
        }
        g_log_files_taken.erase(g_log_files_taken.begin(), g_log_files_taken.begin() + level);
    } catch (...) {
        // a teardown keeps the records; a later failure would give a file back
    }
}

// A log file opened before the log opens it, to know that it can be (common_log opens it without a word when that
// fails, and the model ran without the log asked for, TODO Lg3), and held open until the log has: closed at once, it
// ended a reader of a FIFO that stops at the FIFO's end (cat), and the log's own open then waited for a reader for
// ever -- under g_common_log_mutex, which every load, server start and logger swap waits for (the review of 2ced1d2f,
// LF23). On POSIX it opens without waiting, so a FIFO nobody reads is refused instead of waited for. One per start
// (or give-back), declared before the open it guards. Caller holds g_common_log_mutex.
// set_log_probe_close_hook_for_testing(): run right after a probe closed its descriptor.
std::atomic<void (*)()> g_log_probe_close_hook{nullptr};

class log_file_probe {
  public:
    log_file_probe() = default;
    log_file_probe(const log_file_probe &) = delete;
    log_file_probe &operator=(const log_file_probe &) = delete;
    ~log_file_probe() {
#ifdef _WIN32
        if (file == nullptr) {
            return;
        }
        fclose(file);
#else
        if (fd < 0) {
            return;
        }
        ::close(fd);
#endif
        if (void (*hook)() = g_log_probe_close_hook.load()) {
            hook();
        }
    }
    // Opens `path` for appending (appends nothing; the log's open empties it unless it appends), creating it when
    // `create`: why it cannot be used, empty when it can.
    std::string open(const std::string &path, bool create = true) {
#ifdef _WIN32
        (void)create; // every log file is a regular file there (log_file_is_regular)
        file = ggml_fopen(path.c_str(), "a");
        if (file == nullptr) {
            return "cannot open the log file '" + path + "' for writing";
        }
#else
        const int creates = create ? O_CREAT : 0;
        fd = ::open(path.c_str(), O_WRONLY | O_APPEND | creates | O_NONBLOCK | O_CLOEXEC, 0666);
        if (fd < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            // a regular file under a lease (an NFS delegation, F_SETLEASE): without waiting the open is refused,
            // waiting it breaks the lease and succeeds, as fopen's did (the review of 0691abf); a FIFO never says so
            fd = ::open(path.c_str(), O_WRONLY | O_APPEND | creates | O_CLOEXEC, 0666);
        }
        if (fd < 0) {
            const int error = errno;
            struct stat status{};
            if (error == ENXIO && ::stat(path.c_str(), &status) == 0 && S_ISFIFO(status.st_mode)) {
                return "the log file '" + path + "' is a FIFO no process reads: the log would wait for one for ever";
            }
            return "cannot open the log file '" + path + "' for writing: " + std::strerror(error);
        }
#endif
        return std::string();
    }

  private:
#ifdef _WIN32
    FILE *file = nullptr;
#else
    int fd = -1;
#endif
};

// Why the log file `option` asks for cannot be used, empty when it can (or none is asked for); `probe` holds it open
// until the log has opened it. The file the log writes already needs no second open. Caller holds
// g_common_log_mutex.
std::string log_file_refusal(const std::optional<std::string> &option, log_file_probe &probe) {
    const std::string path = option.value_or(std::string());
    if (path.empty() || is_current_log_file(path)) {
        return std::string();
    }
    return probe.open(path);
}

// `owner` is gone: its deferred holds go with it, and so does every hold that waited for a group of which it was the
// last start that could still succeed (a start that succeeded left every group that named it, confirm_log_file).
void drop_deferred_log_file_holder(deferred_log_file_holders &deferred, std::uint64_t owner) {
    for (auto entry = deferred.begin(); entry != deferred.end();) {
        bool unreachable = entry->holder == owner;
        for (std::set<std::uint64_t> &group : entry->groups) {
            group.erase(owner);
            unreachable = unreachable || group.empty();
        }
        entry = unreachable ? deferred.erase(entry) : entry + 1;
    }
}

// Gives up the hold `owner` has on the log file; the last holder closes it -- or, when the file was a takeover by
// starts that did not succeed (confirm_log_file), gives the file it replaced back to the holders it had: reopened
// for appending (patches/0107), the worker paused as it was. A load or start that named another file, or none, and
// failed left the models writing the old one without a file (the review of 50dd3f41), also when another pending
// start joined the new file and failed after it (the review of dc101fb4). A holder of a file taken over is gone from
// that record too, and a record nobody holds any more is passed over. Called from destructors and from free(): a
// failure to restart common_log's worker (std::system_error from std::thread) must not end the process -- the
// records are written first, so that they name the file the log was to write and the holders who hold it.
void release_log_file(std::uint64_t owner) noexcept {
    if (owner == 0) {
        return;
    }
    try {
        std::lock_guard<std::mutex> lk(g_common_log_mutex);
        for (auto &taken : g_log_files_taken) {
            taken.holders.erase(owner);
            drop_deferred_log_file_holder(taken.deferred, owner);
        }
        drop_deferred_log_file_holder(g_log_file_deferred, owner);
        g_log_file_named.erase(owner);
        g_log_files_taken.erase(std::remove_if(g_log_files_taken.begin(), g_log_files_taken.end(),
                                               [](const taken_log_file &taken) { return taken.holders.empty(); }),
                                g_log_files_taken.end());
        if (g_log_file_holders.erase(owner) == 0 || !g_log_file_holders.empty()) {
            return;
        }
        common_log *log = common_log_main();
        if (!g_log_files_taken.empty()) {
            const taken_log_file taken = std::move(g_log_files_taken.back());
            g_log_files_taken.pop_back();
            g_log_file_holders = taken.holders;
            g_log_file_deferred = taken.deferred;
            g_log_file_path = taken.path;
            const bool running = common_log_get_running(log);
            std::string refusal;
            bool reopened = taken.path.empty(); // "no file" (--log-file "") is given back as no file
            if (reopened) {
                open_log_file_path(log, std::string(), false);
            } else {
                const std::vector<std::string> names = live_names_of_record_file(taken);
                // the file itself while a name reaches it: one that refuses the open (a FIFO whose reader ended, a
                // file made read-only) is given back as no file -- falling through to the record's path made a new
                // regular file of a renamed FIFO (the review of 5c96100); else the record's path, a new file there
                // only where a regular file was: a FIFO is not pinned on macOS, and a renamed one was replaced by a
                // regular file at its old path (run 49096171215); a name that reaches the file creates none either
                for (const std::string &name : names.empty() ? std::vector<std::string>{taken.path} : names) {
                    log_file_probe probe;
                    refusal = probe.open(name, names.empty() && taken.regular);
                    if (refusal.empty()) {
                        open_log_file_path(log, name, true, names.empty() ? nullptr : taken.pin);
                        reopened = true;
                        break;
                    }
                }
            }
            if (!reopened) {
                // it cannot be reopened -- a FIFO whose reader ended when the takeover closed it, which the open
                // waited for for ever (the review of 2ced1d2f, LF23): given back without a file, and a later start
                // naming it opens it again
                open_log_file_path(log, std::string(), false);
                // the path still names the record's file, which a later takeover records again: what it was goes with
                // it (open_log_file_path described "no file", a regular one, and a second failed takeover created a
                // regular file at a FIFO's path, the review of d2a35c6)
                g_log_file_regular = taken.regular;
                LOG_WRN("the log file '%s' is given back without a file: %s\n", taken.path.c_str(), refusal.c_str());
            }
            if (!running) {
                common_log_pause(log);
            }
            return;
        }
        g_log_file_path.clear();
        g_log_file_deferred.clear();
        open_log_file_path(log, std::string(), false);
    } catch (...) {
        // the file stays open; nothing else to do in a teardown
    }
}

// Rank pooling without a classification head: llama.cpp then takes the first value of the pooled
// embedding as the score (measured: 0.40 for a document of a random BERT without one), a number
// that looks like a relevance and is none. Refused by the model file's tensor list -- and by the
// lists of its --shard files, any of which may carry the head (b12233). Empty when it can rerank.
std::string rank_pooling_refusal(const common_params &params) {
    if (params.embedding && params.pooling_type == LLAMA_POOLING_TYPE_RANK &&
        gguf_lacks_classification_head(params.model.path) &&
        std::all_of(params.model.shards.begin(), params.model.shards.end(),
                    [](const std::string &shard) { return gguf_lacks_classification_head(shard); })) {
        return "'" + params.model.path +
               "' has no classification head (cls / cls.output tensors), so it cannot rerank: rank pooling needs a "
               "reranker model";
    }
    return std::string();
}

// `what` with the reason the last refused parse on this thread gave (patches/0031), without the
// usage text upstream appends after a blank line.
std::string parse_refusal(const char *what) {
    std::string reason = common_params_parse_error();
    reason = reason.substr(0, reason.find("\n\n"));
    while (!reason.empty() && (reason.back() == '\n' || reason.back() == ' ')) {
        reason.pop_back();
    }
    return reason.empty() ? std::string(what) : std::string(what) + ": " + reason;
}

// Closes the file a load opened unless the load handed it to its model.
struct log_file_claim {
    std::uint64_t owner = 0;
    bool handed = false;
    // the load succeeded: its model holds the file, and what it took over stays taken
    void hand_to_model() {
        handed = true;
        confirm_log_file(owner);
    }
    ~log_file_claim() {
        if (!handed) {
            release_log_file(owner);
        }
    }
};

// The caller's load-progress callback, for the first load only. The server keeps the callback in
// its params and calls it from every later load_model() as well -- a wake from the idle sleep runs
// one on the worker thread, long after the caller's user data is gone (patches/0002 keeps a callback
// that is not the server's own). The relay forwards while the first load runs and answers true
// without the host afterwards.
struct load_progress_relay {
    llama_progress_callback callback = nullptr;
    void *user_data = nullptr;
    std::atomic<bool> active{true};

    static bool forward(float progress, void *self) {
        auto *relay = static_cast<load_progress_relay *>(self);
        return !relay->active.load() || relay->callback(progress, relay->user_data);
    }
};

} // namespace

// A control vector llama.cpp cannot apply: common_init_from_params() logs it and returns the context
// without the vector -- and without the steps after it, the LoRA adapters and the warmup among them --
// so the model ran unsteered and the caller never heard. Decided before the load from the files: the
// vectors' width against the model's (<arch>.embedding_length) and their layers against its block
// count, as common_control_vector_load() reads them. Empty when every vector applies, or when the model
// file cannot be read here (the load reports that).
std::string control_vector_refusal(const common_params &params) {
    if (params.control_vectors.empty() || params.model.path.empty()) {
        return std::string();
    }
    gguf_init_params no_data = {true, nullptr};
    gguf_context *g = gguf_init_from_file(params.model.path.c_str(), no_data);
    if (g == nullptr) {
        return std::string();
    }
    // -1 for a key that is missing or of another type -- as int64_t: in a ternary with the uint32_t of
    // gguf_get_val_u32 the -1 became 4294967295, and a missing nextn_predict_layers made the layer
    // count negative, which skipped every check below
    const auto u32 = [g](const std::string &key) -> int64_t {
        const int64_t id = gguf_find_key(g, key.c_str());
        return id >= 0 && gguf_get_kv_type(g, id) == GGUF_TYPE_UINT32 ? static_cast<int64_t>(gguf_get_val_u32(g, id))
                                                                      : int64_t{-1};
    };
    const int64_t arch_id = gguf_find_key(g, "general.architecture");
    const std::string arch =
        arch_id >= 0 && gguf_get_kv_type(g, arch_id) == GGUF_TYPE_STRING ? gguf_get_val_str(g, arch_id) : "";
    const int64_t n_embd = u32(arch + ".embedding_length");
    // the layers llama_model_n_layer() counts, which upstream loads the vector for: the blocks
    // without the multi-token-prediction ones after them (a direction on an MTP block passed this
    // check against the block count and was then dropped by the load)
    const int64_t n_layer = u32(arch + ".block_count") - std::max<int64_t>(0, u32(arch + ".nextn_predict_layers"));
    gguf_free(g);
    if (n_embd < 0 || n_layer < 0) {
        return std::string();
    }
    std::string names;
    for (const auto &cvec : params.control_vectors) {
        names += (names.empty() ? "" : ", ") + cvec.fname;
    }
    const common_control_vector_data data = common_control_vector_load(params.control_vectors, n_layer);
    if (data.n_embd == -1) {
        return "a control vector cannot be applied to this model (" + names +
               "): a file that cannot be read, a direction tensor that is not 1-D F32, or a layer past the model's " +
               std::to_string(n_layer) + " (llama.cpp's log names which)";
    }
    if (data.n_embd != n_embd) {
        return "a control vector has " + std::to_string(data.n_embd) + " values per layer and the model " +
               std::to_string(n_embd) + " (" + names + ")";
    }
    return std::string();
}

std::string batch_refusal(const common_params &params) {
    // A batch of no tokens: llama_context takes n_ubatch from it too, and every decode -- the warmup,
    // the server's memory probe -- aborts the process adding its first token (GGML_ABORT "failed to
    // add token") -- the JVM, for a Java caller. A batch of one token works since patches/0032, which
    // makes the warmup and the probe decode no more than the context's batch in one call.
    if (params.n_batch < 1) {
        return "--batch-size must be at least 1 (got " + std::to_string(params.n_batch) +
               "): a batch of no tokens cannot evaluate anything";
    }
    // A negative ubatch reaches llama_context as a huge unsigned one, and an embedding context takes
    // its batch from the ubatch (common_init_result) -- a batch of four billion tokens to allocate.
    // 0 is upstream's "the batch size".
    if (params.n_ubatch < 0) {
        return "--ubatch-size must not be negative (got " + std::to_string(params.n_ubatch) + ")";
    }
    return std::string();
}

namespace {
// set_worker_start_hook_for_testing(): run by the worker between worker_ready and start_loop().
std::atomic<void (*)()> g_worker_start_hook{nullptr};
} // namespace

void set_worker_start_hook_for_testing(void (*hook)()) { g_worker_start_hook.store(hook); }

void set_proc_self_fd_for_testing(const char *prefix) { g_proc_self_fd.store(prefix); }

namespace {
// set_stream_keep_hook_for_testing(): run by a stream request between its post and keeping its reader.
std::atomic<void (*)()> g_stream_keep_hook{nullptr};
} // namespace

void set_stream_keep_hook_for_testing(void (*hook)()) { g_stream_keep_hook.store(hook); }

namespace {
// set_stream_receive_hook_for_testing(): run by a stream receive between its claim and next().
std::atomic<void (*)()> g_stream_receive_hook{nullptr};
} // namespace

void set_stream_receive_hook_for_testing(void (*hook)()) { g_stream_receive_hook.store(hook); }

std::string draft_length_refusal(const common_params &params, bool infers_a_draft_type) {
    // A decoder that drafts (a draft model, an MTP head, an EAGLE-3 or DFlash family draft) asked for
    // drafts of no token: the server sizes its outputs for n_parallel * (1 + n_max) and the draft pushes a
    // token before it looks at n_max, so the first generated token ended the process (GGML_ASSERT in
    // llama_context::output_reserve) -- upstream's own server too. The n-gram types have limits of their
    // own (--spec-ngram-*-n-max). infers_a_draft_type: the model load uses a draft model without
    // --spec-type as draft-simple (or draft-eagle3) further down.
    if (params.speculative.draft.n_max > 0) {
        return std::string();
    }
    bool drafts = infers_a_draft_type && params.speculative.has_dft() &&
                  params.speculative.types == std::vector<enum common_speculative_type>{COMMON_SPECULATIVE_TYPE_NONE};
    for (const auto type : params.speculative.types) {
        drafts =
            drafts || (type >= COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE && type <= COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR);
    }
    return drafts ? "--spec-draft-n-max 0 drafts no token: leave the draft out (--spec-type none), or let it draft "
                    "at least one"
                  : std::string();
}

std::uint64_t prepare_server_argv(std::vector<std::string> &argv, common_params &params, bool attached,
                                  log_start_scope &log_scope) {
    // The only parse of the server's argv: llama_server_parsed() (patches/0006) runs on these
    // params, so a file option is read once -- a second parse read one from a pipe empty (an
    // --api-key-file /dev/stdin, a server without its key). The log file (--log-file, else
    // LLAMA_ARG_LOG_FILE) is opened after it.
    const std::optional<std::string> path = take_log_file(argv);
    // the `--rpc` servers are registered (rpc::register_requested_servers, before this): the parse under
    // the log lock connects to none of them
    const std::optional<std::string> rpc_env = env_utf8("LLAMA_ARG_RPC");
    const std::vector<std::string> requested_rpc =
        jllama::rpc::requested_endpoints(argv, rpc_env ? rpc_env->c_str() : nullptr);
    std::vector<std::string> parse_args = jllama::rpc::without_rpc_options(argv);
    std::vector<char *> parse_argv;
    parse_argv.reserve(parse_args.size());
    for (auto &arg : parse_args) {
        parse_argv.push_back(const_cast<char *>(arg.c_str()));
    }
    // the caller's log_scope turns common_log's prefix and timestamps on under the parse's lock, as llama_server()
    // calls common_init() before its parse, unless the server is attached (see the declaration)
    // before the locks (patches/0093, TODO CC1)
    const std::map<std::string, std::string> files = read_parse_files(parse_args);
    log_file_claim log_file;
    bool parsed = false;
    std::string refusal;
    {
        // the registry before the log lock (see load())
        std::lock_guard<std::recursive_mutex> registry(jllama::rpc::registry_mutex());
        std::lock_guard<std::mutex> lk(g_common_log_mutex);
        log_scope.begin_locked();
        log_scope.name_parts(log_parts_named(argv));
        const record_log_state_on_exit record{log_scope};
        {
            const jllama::c_numeric_locale numbers;
            const parse_files_scope read_files(files);
            const skipped_env_scope skipped;
            parsed = common_params_parse(static_cast<int>(parse_argv.size()), parse_argv.data(), params,
                                         LLAMA_EXAMPLE_SERVER);
        }
        if (parsed && !attached) {
            // the devices of the classic server's model (rpc_support.hpp); a router loads none
            jllama::rpc::pin_devices(params.devices, params.split_mode == LLAMA_SPLIT_MODE_TENSOR,
                                     params.mmproj_use_gpu, params.mmproj_device, requested_rpc);
        }
        refusal = parsed ? batch_refusal(params) : parse_refusal("Failed to parse server parameters");
        if (refusal.empty()) {
            refusal = draft_length_refusal(params, false);
        }
        log_file_probe probe;
        if (refusal.empty()) {
            refusal = log_file_refusal(path, probe);
        }
        log_file.owner = open_log_file_locked(refusal.empty() ? path : std::nullopt,
                                              has_long_option(argv, "--log-disable"), log_scope);
    }
    if (!refusal.empty()) {
        throw std::runtime_error(refusal);
    }
    log_file.handed = true;
    return log_file.owner;
}

void release_log_file_of_server(std::uint64_t owner) { release_log_file(owner); }

void confirm_log_file_of_server(std::uint64_t owner) { confirm_log_file(owner); }

void apply_configured_tuning(jllama_context *jctx); // defined with wake_server

jllama_context *load(const std::vector<std::string> &argv_in, llama_progress_callback progress,
                     void *progress_user_data, const video_decoder *decoder) {
    // The load parses the chat templates (and the argv, under its own guard as well).
    const jllama::c_numeric_locale numbers;
    // First, so that the host's release callback runs on every way out of this function.
    std::shared_ptr<video_decoder_host> video_host;
    if (decoder != nullptr) {
        video_host = std::make_shared<video_decoder_host>(*decoder);
        if (decoder->open == nullptr || decoder->read_frame == nullptr || decoder->close == nullptr) {
            throw std::invalid_argument("a video decoder needs open, read_frame and close");
        }
    }
    common_params params;
    // before anything connects, opens or parses: the parse would end the process for these
    const std::string ending = jllama::process_ending_option_refusal(argv_in);
    if (!ending.empty()) {
        throw std::runtime_error("Failed to parse model parameters: " + ending);
    }

    // --vocab-only is no option of llama.cpp's parse: taken out before it
    std::vector<std::string> rpc_argv = argv_in;
    const bool vocab_only = take_vocab_only_flag(rpc_argv);
    // Register the `--rpc` servers up front (a clear error for an unreachable one, as
    // std::invalid_argument); the RPC devices another model registered in this process are kept out
    // of this load after the parse (pin_devices) -- see rpc_support.hpp.
    const std::vector<std::string> requested_rpc = jllama::rpc::register_requested_servers(rpc_argv);
    const std::optional<std::string> log_file_path = take_log_file(rpc_argv);
    // the parse below holds the log lock, and its `--rpc` handler would register -- connect to -- the
    // servers register_requested_servers has registered already
    std::vector<std::string> parse_args = jllama::rpc::without_rpc_options(rpc_argv);
    std::vector<char *> parse_argv;
    parse_argv.reserve(parse_args.size());
    for (auto &arg : parse_args) {
        parse_argv.push_back(const_cast<char *>(arg.c_str()));
    }
    // The scope turns common_log's prefix and timestamps on before the parse, as llama_server() calls common_init():
    // after the parse it turned off what --no-log-prefix / --no-log-timestamps had just set (init_common_for_load
    // does what common_init() does there, without the console's code pages); and it puts back what the load set on
    // the log on every way out of a load that fails.
    log_start_scope log_scope(true);
    // before the locks (patches/0093, TODO CC1)
    const std::map<std::string, std::string> files = read_parse_files(parse_args);
    log_file_claim log_file;
    bool parsed = false;
    std::string refusal;
    {
        // Every parse holds the lock: --log-disable and --log-colors pause the log
        // worker inside it, and the server example's parse downloads nothing (common_params_parse_ex
        // leaves that to the load), reads no file of a file option (read before, patches/0093) and connects to
        // no RPC server (see above), so it is short. It
        // registers LLAMA_ARG_RPC's servers again (answered from ggml-rpc's cache), so it holds the RPC
        // registry's mutex too -- taken first, before the log lock. No load connects to a server while it
        // holds that mutex (rpc::register_server, TODO R2).
        std::lock_guard<std::recursive_mutex> registry(jllama::rpc::registry_mutex());
        std::lock_guard<std::mutex> log_lock(g_common_log_mutex);
        log_scope.begin_locked();
        log_scope.name_parts(log_parts_named(rpc_argv));
        const record_log_state_on_exit record{log_scope};
        {
            const jllama::c_numeric_locale numbers;
            const parse_files_scope read_files(files);
            const skipped_env_scope skipped;
            parsed = common_params_parse(static_cast<int>(parse_argv.size()), parse_argv.data(), params,
                                         LLAMA_EXAMPLE_SERVER);
        }
        // A refused load parameter, like a refused parse: JLLAMA_STATUS_ERROR / LlamaException. Decided
        // before the argv's --log-file is opened: opening it closes the file another model logs into.
        if (!parsed) {
            refusal = parse_refusal("Failed to parse model parameters");
        } else if (!vocab_only) {
            jllama::rpc::pin_devices(params.devices, params.split_mode == LLAMA_SPLIT_MODE_TENSOR,
                                     params.mmproj_use_gpu, params.mmproj_device, requested_rpc);
            refusal = batch_refusal(params);
            if (refusal.empty()) {
                refusal = rank_pooling_refusal(params);
            }
            if (refusal.empty()) {
                refusal = draft_length_refusal(params, true);
            }
            if (refusal.empty() && !params.chat_input_special && !params.use_jinja) {
                // as upstream's server_setup_features (b13229): the legacy template engine does not mark the
                // user's input, so the option would change nothing
                refusal = "--no-chat-input-special is not compatible with --no-jinja";
            }
        }
        log_file_probe probe;
        if (refusal.empty()) {
            refusal = log_file_refusal(log_file_path, probe);
        }
        log_file.owner = open_log_file_locked(refusal.empty() ? log_file_path : std::nullopt,
                                              has_long_option(rpc_argv, "--log-disable"), log_scope);
    }
    if (!refusal.empty()) {
        throw std::runtime_error(refusal);
    }

    // The server example's parse leaves the model files to the server: common_params_parse_ex skips
    // common_models_handler_apply for LLAMA_EXAMPLE_SERVER, which llama_server() runs itself, and this
    // load is no llama_server(). Without it --model-url, -hf and the draft and projector repositories
    // were never downloaded (the load failed on a model path nobody had written), and a draft's type was
    // never read from its file or its repository's sidecars. Outside the log lock: it may download.
    try {
        common_models_handler models = common_models_handler_init(params, LLAMA_EXAMPLE_SERVER);
        common_models_handler_apply(models, params);
    } catch (const std::exception &e) {
        throw std::runtime_error(std::string("failed to fetch the model files: ") + mask_url_secrets(e.what()));
    }
    // A repository of presets (a preset.ini at its root) is a set of models: the handler clears the
    // model path so that llama_server() starts in router mode, and the load then failed with "could not
    // load model from given file path", which named the wrong cause.
    if (!params.models_preset.empty() && params.model.path.empty()) {
        throw std::runtime_error("'" + params.model.hf_repo +
                                 "' is a repository of model presets, not a model: a model load takes one model "
                                 "file (-m, --model-url), and the embedded server serves presets in router mode");
    }
    // The refusal of the parse block read the file before the handler wrote it: a reranker without a
    // head downloaded by --model-url or -hf was never refused (a file that is not there has no tensor
    // list to read). Read again once the files are there; a refusal in the parse block has thrown already.
    if (!vocab_only) {
        const std::string pooling = rank_pooling_refusal(params);
        if (!pooling.empty()) {
            throw std::runtime_error(pooling);
        }
    }
    // --lora-init-without-apply: upstream's common_init_from_params leaves the adapters unapplied to the
    // context, but the server applies params' adapters at their scales to every batch, so the option did
    // nothing (b12541) -- ModelParameters.setLoraInitWithoutApply was a no-op. Scale 0 is "loaded, not
    // applied", which jllama_set_lora_adapters (the server's POST /lora-adapters) later changes.
    if (params.lora_init_without_apply) {
        for (auto &adapter : params.lora_adapters) {
            adapter.scale = 0.0f;
        }
    }
    if (!vocab_only) {
        const std::string vectors = control_vector_refusal(params);
        if (!vectors.empty()) {
            throw std::runtime_error(vectors);
        }
    }

    // A draft model nobody asks: upstream's speculative types default to none, and the models handler
    // above infers one only for an MTP head or a DFlash family draft (from the file) and for a
    // repository's sidecars (MTP, DSpark, DFlash, EAGLE-3). A plain draft model
    // would then be loaded and never used (measured: 0 drafted tokens against 35 of 48 with the
    // type), so it is used as what it is. An EAGLE-3 draft is no plain draft: its decoder reads the
    // target's layer inputs, which only draft-eagle3 hands it -- as draft-simple it read a compute
    // buffer nobody had written and proposed noise (found with the generator's EAGLE-3 draft). An
    // explicit --spec-type, "none" included, is not the default list (the option appends to it) and
    // stays as given.
    if (params.speculative.has_dft() &&
        params.speculative.types == std::vector<enum common_speculative_type>{COMMON_SPECULATIVE_TYPE_NONE}) {
        const bool eagle3 = gguf_architecture(params.speculative.draft.mparams.path) == "eagle3";
        params.speculative.types = {eagle3 ? COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3
                                           : COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE};
        SRV_INF("a draft model without --spec-type: using it as %s\n", eagle3 ? "draft-eagle3" : "draft-simple");
    }

    std::unique_ptr<jllama_context> jctx(new jllama_context());
    jctx->vocab_only = vocab_only;
    jctx->params = params;
    jctx->video_decoder = video_host;

    // Vocab-only mode: load just the model vocab, skip inference setup.
    if (vocab_only) {
        SRV_INF("loading tokenizer from '%s'\n", params.model.path.c_str());
        llama_model_params mparams = llama_model_default_params();
        mparams.vocab_only = true;
        load_error_scope load_error;
        jctx->vocab_only_model = llama_model_load_from_file(params.model.path.c_str(), mparams);
        if (!jctx->vocab_only_model) {
            throw std::runtime_error("could not load tokenizer from given file path" + load_error.suffix());
        }
        jctx->vocab = llama_model_get_vocab(jctx->vocab_only_model);
        jctx->log_file_owner = log_file.owner;
        log_file.hand_to_model();
        log_scope.hand_over();
        return jctx.release();
    }

    SRV_INF("loading model '%s'\n", params.model.path.c_str());

    llama_numa_init(params.numa);

    common_params_print_info(params);

    // Resolve the auto sentinel before loading the model.
    if (params.n_parallel <= N_PARALLEL_AUTO) {
        params.n_parallel = N_PARALLEL_DEFAULT;
        jctx->params.n_parallel = N_PARALLEL_DEFAULT;
    }

    LOG_INF("%s: loading model\n", __func__);

    std::shared_ptr<load_progress_relay> progress_relay;
    if (progress != nullptr) {
        progress_relay = std::make_shared<load_progress_relay>();
        progress_relay->callback = progress;
        progress_relay->user_data = progress_user_data;
        params.load_progress_callback = &load_progress_relay::forward;
        params.load_progress_callback_user_data = progress_relay.get();
        jctx->load_progress = progress_relay;
    }

    // What configure() set, applied again at every wake from the idle sleep: the reload built the
    // context from the load-time params, and the slot scheduler took its similarity from them too.
    // Registered before server_routes and load_model(), whose callbacks run in the reverse order at a
    // wake, so this one runs last, after the reload, on the inference thread -- also for a wake no
    // engine call made (an HTTP request to an attached server; TODO P5: wake_server applied the values
    // only at the next engine call, from the caller's thread while the worker could be decoding).
    jctx->server.get_response_reader().queue_tasks.on_sleeping_state([ctx = jctx.get()](bool sleeping) {
        if (!sleeping) {
            apply_configured_tuning(ctx);
        }
    });

    // Before load_model(), as upstream's llama_server() does -- see jllama_context::routes. It keeps
    // a reference to jctx->params, which lives as long as it does.
    jctx->routes = std::make_unique<server_routes>(jctx->params, jctx->server);

    // Before load_model(): the server decides there whether the model takes video, and a custom
    // decoder counts for a model with a vision projector (b12387).
    if (video_host != nullptr) {
        jctx->server.set_video_decoder(&video_host->mtmd);
    }

    bool loaded = false;
    std::string load_error_suffix;
    {
        load_error_scope load_error;
        server_error_scope server_errors;
        loaded = jctx->server.load_model(params);
        load_error_suffix = load_error.suffix();
        if (!server_errors.text().empty()) {
            load_error_suffix += (load_error_suffix.empty() ? ": " : "; ") + server_errors.text();
        }
    }
    if (progress_relay != nullptr) {
        progress_relay->active.store(false);
    }
    if (!loaded) {
        // The failed load may have left a vocab-only model? No: that is the other branch. Nothing
        // to free besides the context (the server owns what it loaded and frees it in its
        // destructor). The loader's reason and the server's, when they logged one, follow the message.
        throw std::runtime_error("could not load model from given file path" + load_error_suffix);
    }

    // load_model() assigned what the load computed back to `params` (upstream ends it with params =
    // params_base): the sampling defaults the file recommends (general.sampling.*), the -inf biases on the
    // end-of-generation tokens --ignore-eos asks for, n_batch = n_ubatch for --embedding. Every request of
    // the engine and the routes of an attached server read jctx->params (the routes by reference), which
    // held the values from before the load: the file's defaults never applied and --ignore-eos did nothing.
    // The load-progress relay is the first load's and stays out of it.
    params.load_progress_callback = nullptr;
    params.load_progress_callback_user_data = nullptr;
    jctx->params = params;

    llama_context *const lctx = jctx->server.get_llama_context();
    jctx->vocab = llama_model_get_vocab(llama_get_model(lctx));
    // Read here and not per request: the inference thread turns causal attention off while it decodes the images
    // of some projectors, and a wake from the idle sleep builds the context from the same parameters.
    jctx->embeds_media_in_one_batch =
        llama_get_memory(lctx) == nullptr ||
        (!llama_get_causal_attn(lctx) && llama_pooling_type(lctx) != LLAMA_POOLING_TYPE_LAST);
    // The load's --reasoning-budget-message: the chat paths put it into the body of every request with a
    // thinking template, where the completion schema tokenizes it, so a character the vocabulary cannot spell
    // failed each such request as the request's fault. It is the load's, refused here by the option's name.
    if (!jctx->params.sampling.reasoning_budget_message.empty()) {
        try {
            static_cast<void>(naming_vocabulary_gaps([&]() {
                return common_tokenize(jctx->vocab, jctx->params.sampling.reasoning_budget_message, false, true);
            }));
        } catch (const std::runtime_error &e) {
            throw std::runtime_error(std::string("--reasoning-budget-message: ") + e.what());
        }
    }
    if (video_host != nullptr) {
        // the context of a slot: what one prompt may hold (the context is padded, and a slot is capped at
        // the training context)
        video_host->max_frames.store(2 * static_cast<int64_t>(jctx->server.get_meta().slot_n_ctx) + 2);
    }
    // The handlers read the model's metadata from this copy; taken once, as upstream does after a load.
    jctx->routes->update_meta(jctx->server);

    LOG_INF("%s: model loaded\n", __func__);

    {
        // Direct get_meta() is correct here and must NOT go through wake_and_get_meta(): this runs on
        // the load path, where the model is freshly loaded and the server cannot be asleep.
        auto meta = jctx->server.get_meta();
        LOG_INF("%s: chat template, chat_template: %s, example_format: '%s'\n", __func__,
                common_chat_templates_source(meta.chat_params.tmpls.get()).c_str(),
                common_chat_format_example(meta.chat_params.tmpls.get(), jctx->params.use_jinja,
                                           jctx->params.default_template_kwargs)
                    .c_str());
    }

    // The worker runs the server's task loop. It is a plain thread: nothing it runs calls back
    // into a host (the log sink attaches itself to the JVM when there is one, on its own thread),
    // which is also what lets the same loop serve a C caller without a JVM at all.
    jllama_context *raw_ctx = jctx.get();
    jctx->worker = std::thread([raw_ctx]() {
        // for the thread's life: the worker renders what the server does on its own thread
        const jllama::c_numeric_locale numbers;
        raw_ctx->worker_ready.store(true);
        if (void (*hook)() = g_worker_start_hook.load()) {
            hook();
        }
        raw_ctx->server.start_loop();
        raw_ctx->worker_done.store(true);
    });

    while (!jctx->worker_ready.load()) {
        std::this_thread::yield();
    }

    jctx->log_file_owner = log_file.owner;
    log_file.hand_to_model();
    log_scope.hand_over();
    return jctx.release();
}

void interrupt(jllama_context *jctx) noexcept {
    if (jctx == nullptr) {
        return;
    }
    // Signal teardown to any in-flight reader. The streaming / blocking should_stop lambdas observe
    // this and make next() return within one poll (~1s; a batch at its next result), so the in-flight call
    // unwinds and releases its user reference -- otherwise the reader would poll forever (the
    // worker only stops the task queue, not the results queue) and free() would hang.
    jctx->closing.store(true, std::memory_order_release);
    if (!jctx->vocab_only) {
        // Cancel any pending streaming readers before stopping the server.
        try {
            std::lock_guard<std::mutex> lk(jctx->readers_mutex);
            jctx->readers.clear();
        } catch (...) {
            // the lock, or a reader's stop() (it posts its cancel tasks), that throws: the flag above
            // already ends every wait, and the readers left go with the context
        }
    }
}

void free(jllama_context *jctx) {
    if (jctx == nullptr) {
        return;
    }
    interrupt(jctx);

    // Wait for every in-flight call (an entry point still inside its jllama_context_guard) to
    // release its user reference BEFORE tearing anything down -- a concurrent call could otherwise
    // still be using the worker, the server_context, or the vocab-only model while they are being
    // stopped/freed (use-after-free). New calls cannot start (the caller made the handle
    // unreachable), and the closing flag bounds this wait to ~1s.
    {
        std::unique_lock<std::mutex> lk(jctx->m);
        jctx->cv.wait(lk, [&] { return jctx->users.load() == 0; });
    }

    if (!jctx->vocab_only) {
        while (!jctx->worker_ready.load()) {
            std::this_thread::yield();
        }
        // Stop the task loop. Until b13090 start_loop() set its running flag without looking at it, so a
        // terminate() that landed between worker_ready and that store was lost and the loop ran for ever
        // (free() then hung in the join). Since b13091 (#33901) the flag starts true and a terminate()
        // before the loop is kept; terminating until the worker reports that start_loop() returned stays
        // as the guard that does not depend on it.
        while (!jctx->worker_done.load()) {
            jctx->server.terminate();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (jctx->worker.joinable()) {
            jctx->worker.join();
        }
    }

    if (jctx->vocab_only_model) {
        llama_model_free(jctx->vocab_only_model);
    }

    // After the context and the model are destroyed, so that their teardown lines (the MoE cache's
    // hit rate among them) still reach the file.
    const std::uint64_t log_file_owner = jctx->log_file_owner;
    delete jctx;
    release_log_file(log_file_owner);
}

void require_server(const jllama_context *jctx, const char *operation) {
    if (jctx->vocab_only) {
        throw std::runtime_error(std::string(operation != nullptr ? operation : "This operation") +
                                 " is not available in vocab-only mode: the model was loaded with --vocab-only, "
                                 "which loads the tokenizer only (model meta, tokenize, detokenize)");
    }
}

// Wake the server from the idle-sleep state and re-sync the state this layer caches from the model.
//
// Upstream's `handle_sleeping_state(true)` calls `destroy()`, which frees the model and context and
// sets `ctx_tgt`/`model_tgt` to nullptr; resuming calls `load_model()` again, producing a *new*
// model. Two consequences for this layer, and both crashed or corrupted before this helper existed:
//
//  1. `server_context::get_meta()` dereferences `ctx_tgt`/`model_tgt`, so calling it while asleep is
//     a null dereference (SIGSEGV at `llama_context::get_model()` on all six CI platforms the first
//     time a request followed an idle window).
//  2. `jctx->vocab` is captured once after the initial load. The reload replaces the model, so the
//     cached pointer dangles -- use-after-free on every tokenize/detokenize/rerank path.
//
// `wake_and_post()` is NOT sufficient for either: every dispatch site reads `get_meta()` and
// tokenizes *before* it posts, so the wake has to happen earlier than the post. Call this at the
// top of every operation that touches the model. A no-op when sleeping is off (the default, `-1`),
// and in vocab-only mode, which owns its own model and never has a server.
//
// Teardown ordering: a caller parked in `wait_until_no_sleep()` when the queue terminates is never
// released. That is safe only because every caller runs inside a `jllama_context_guard`, and free()
// waits for `users == 0` before `terminate()`. Do not call this from the teardown path.
// The files a wake from the idle sleep loads again (server_context_impl::load_model() over the
// load's params), the first one that is gone, or "". Upstream ends the process when that reload fails
// (GGML_ABORT "failed to reload model after sleeping"), so a model whose file was moved or deleted
// while it slept took its host with it on the next request; refused here before the wake, the model
// stays asleep and answers again once the file is back.
static std::string missing_file_for_wake(const common_params &params) {
    std::vector<std::string> paths = {params.model.path};
    paths.insert(paths.end(), params.model.shards.begin(), params.model.shards.end());
    paths.push_back(params.mmproj.path);
    paths.push_back(params.speculative.draft.mparams.path);
    for (const auto &adapter : params.lora_adapters) {
        paths.push_back(adapter.path);
    }
    for (const auto &vector : params.control_vectors) {
        paths.push_back(vector.fname);
    }
    for (const auto &path : paths) {
        std::error_code ec;
        if (!path.empty() && !std::filesystem::exists(std::filesystem::u8path(path), ec)) {
            return path;
        }
    }
    return std::string();
}

// jllama_hold_server_awake, refused while the model sleeps and a file of it is gone (see above). A
// file that disappears between this check and the reload still ends the process -- upstream's reload
// has no way back -- but that is a window of one wake, not every request after the file went.
static void hold_awake(jllama_context *jctx, server_queue &queue) {
    if (queue.is_sleeping()) {
        if (jctx->closing.load()) {
            // an interrupted model is about to be freed: loading it again would only delay that (TODO E3)
            throw jllama_interrupted("inference interrupted by close(): the sleeping model is not woken");
        }
        const std::string missing = missing_file_for_wake(jctx->params);
        if (!missing.empty()) {
            throw std::runtime_error("the model is asleep (--sleep-idle-seconds) and cannot be woken: '" + missing +
                                     "', which the wake loads again, is gone");
        }
        // the RPC servers the load pinned (rpc::pin_devices), which the wake loads it onto again
        std::vector<ggml_backend_dev_t> pinned = jctx->params.devices;
        pinned.insert(pinned.end(), jctx->params.speculative.draft.devices.begin(),
                      jctx->params.speculative.draft.devices.end());
        pinned.push_back(jctx->params.mmproj_device);
        const std::string gone = jllama::rpc::unreachable_server(pinned);
        if (!gone.empty()) {
            throw std::runtime_error("the model is asleep (--sleep-idle-seconds) and cannot be woken: the RPC server " +
                                     gone + ", which the wake loads it onto again, does not answer");
        }
    }
    jllama_hold_server_awake(queue);
}

// configure()'s values on the context a wake built from the load-time params, where they differ.
// Runs on the inference thread at every wake (the sleep callback load() registers).
void apply_configured_tuning(jllama_context *jctx) {
    llama_context *lctx = jctx->server.get_llama_context();
    if (!jctx->configured.load() || lctx == nullptr) {
        return; // nothing configured, or a wake that failed (patches/0071)
    }
    std::lock_guard<std::mutex> tuning(jctx->tuning_mutex);
    const int n = jctx->params.cpuparams.n_threads;
    const int nb = jctx->params.cpuparams_batch.n_threads;
    if (llama_n_threads(lctx) != n || llama_n_threads_batch(lctx) != nb) {
        llama_set_n_threads(lctx, n, nb);
    }
    if (jctx->server.get_slot_prompt_similarity() != jctx->params.slot_prompt_similarity) {
        jctx->server.set_slot_prompt_similarity(jctx->params.slot_prompt_similarity);
    }
}

void wake_server(jllama_context *jctx) {
    if (jctx->vocab_only) {
        return; // no server_context in vocab-only mode; the model is owned directly and never sleeps
    }
    server_response_reader rd = jctx->server.get_response_reader();
    hold_awake(jctx, rd.queue_tasks);
    llama_context *lctx = jctx->server.get_llama_context();
    // Re-read the vocab: a sleep/resume cycle replaced the model this pointer came from. What
    // configure() set the wake applied again itself (apply_configured_tuning, on the worker).
    jctx->vocab = llama_model_get_vocab(llama_get_model(lctx));
}

server_context_meta wake_and_get_meta(jllama_context *jctx) {
    wake_server(jctx);
    return jctx->server.get_meta();
}

json parse_oai_chat_params(jllama_context *jctx, json &body, std::vector<raw_buffer> &files,
                           common_chat_session &session) {
    // outside the try: a model that cannot be woken (its file is gone, its RPC server does not answer) is
    // no fault of the request (CApiSleep.ASleepingModelWhoseFileIsGoneIsNotWokenAndAnswersWhenItIsBack)
    auto meta = wake_and_get_meta(jctx);
    try {
        return oaicompat_chat_params_parse(jctx->vocab, body, meta.chat_params, files, session);
    } catch (const jllama_invalid_request &) {
        throw;
    } catch (const std::exception &e) {
        // An invalid request whatever the parser threw: upstream's parsers mix std::invalid_argument
        // and std::runtime_error for the same kind of defect.
        throw jllama_invalid_request(e.what());
    }
}

// The server's tokenizer of prompts with media, run on the calling thread (patches/0094). The caller holds
// the server awake: the projector is freed while the model sleeps.
static media_tokenizer media_tokenizer_of(jllama_context *jctx) {
    return [jctx](const std::string &prompt, const std::vector<raw_buffer> &files, const common_chat_session *session) {
        return jctx->server.tokenize_media_prompt(prompt, files, session);
    };
}

void populate_completion_task(server_task &task, jllama_context *jctx,
                              const std::vector<llama_logit_bias> &logit_bias_eog, const json &data, bool has_mtmd,
                              std::vector<raw_buffer> files, const common_chat_session *session) {
    // upstream's raw multimodal prompt, {"prompt_string": "...<marker>...", "multimodal_data": [base64]},
    // is tokenized by its HTTP handler with the projector; the engine tokenizes it with the projector
    // through server_context::tokenize_media_prompt (patches/0094), as the chat paths. Tokenized
    // without one, it was refused as if the model had no projector.
    const json *prompt_field = data.contains("prompt") ? &data.at("prompt") : nullptr;
    // "prompt" may be an array of prompts (upstream's tokenize_input_prompts): an array of one multimodal
    // object is that object's prompt, and several are refused below as every request of several prompts
    // is; tokenized without the projector, an array of one was refused as if the model had none (TODO MM5)
    if (prompt_field != nullptr && prompt_field->is_array()) {
        size_t multimodal_prompts = 0;
        for (const auto &entry : *prompt_field) {
            if (entry.is_object() && entry.contains("prompt_string") && entry.contains("multimodal_data")) {
                ++multimodal_prompts;
            }
        }
        if (multimodal_prompts > 0 && prompt_field->size() > 1) {
            throw jllama_invalid_request("a request takes one prompt, this one has " +
                                         std::to_string(prompt_field->size()) +
                                         " prompts; send them as separate requests");
        }
        if (multimodal_prompts == 1) {
            prompt_field = &prompt_field->at(static_cast<size_t>(0));
        }
    }
    if (files.empty() && prompt_field != nullptr && prompt_field->is_object() &&
        prompt_field->contains("prompt_string") && prompt_field->contains("multimodal_data")) {
        const json &prompt = *prompt_field;
        if (!has_mtmd) {
            throw std::invalid_argument("Multimodal data provided, but model does not support multimodal requests.");
        }
        const json &media = prompt.at("multimodal_data");
        if (!media.is_array() || media.empty()) {
            throw std::invalid_argument("\"multimodal_data\" must be a non-empty array of base64 strings");
        }
        for (const auto &entry : media) {
            if (!entry.is_string()) {
                throw std::invalid_argument("\"multimodal_data\" must be a non-empty array of base64 strings");
            }
            const std::string bytes = base64::decode(entry.get<std::string>());
            files.emplace_back(bytes.begin(), bytes.end());
        }
        // A prompt that ends with its media leaves the slot no text token to take the logits from, and
        // the server aborts the process on it (GGML_ASSERT(batch.size() > 0) in update_slots); upstream's
        // chat paths never get there because the template puts text after the last image.
        const json &prompt_string = prompt.at("prompt_string");
        if (prompt_string.is_string() && string_ends_with(prompt_string.get<std::string>(), get_media_marker())) {
            throw std::invalid_argument("a multimodal prompt must have text after its last media marker");
        }
        json multimodal = data;
        multimodal["prompt"] = prompt.at("prompt_string");
        if (!configure_multimodal_task_impl(task, has_mtmd, multimodal, files, nullptr, media_tokenizer_of(jctx))) {
            throw std::logic_error("a multimodal prompt carried no media");
        }
    } else if (!configure_multimodal_task_impl(task, has_mtmd, data, files, session, media_tokenizer_of(jctx))) {
        if (session != nullptr && session->has_template()) {
            // as upstream's chat route since b13229 (#32033): the session's template and user-input parts, the
            // user's special tokens parsed only with chat_input_special (--no-chat-input-special makes them
            // text); the prompt is the session's, which oaicompat_chat_params_parse wrote into "prompt"
            task.tokens = naming_vocabulary_gaps([&]() {
                return tokenize_chat_prompt(jctx->vocab, nullptr, *session, {}, jctx->params.chat_input_special,
                                            mtmd_helper_init_opt_default());
            });
        } else {
            auto tokenized_prompts = naming_vocabulary_gaps([&]() {
                return tokenize_input_prompts(jctx->vocab, nullptr, data.at("prompt"), true, true,
                                              mtmd_helper_init_opt_default());
            });
            // A task carries one prompt. Upstream answers several prompts with one choice each; taking the
            // first here dropped the others without a word, so they are refused instead.
            if (tokenized_prompts.size() > 1) {
                throw jllama_invalid_request("a request takes one prompt, this one has " +
                                             std::to_string(tokenized_prompts.size()) +
                                             " prompts; send them as separate requests");
            }
            if (!tokenized_prompts.empty()) {
                task.tokens = std::move(tokenized_prompts[0]);
            }
        }
    }
    name_vocabulary_gaps_of_schema_texts(jctx->vocab, data);
    task.params = server_schema::eval_llama_cmpl_schema(jctx->vocab, jctx->params, logit_bias_eog, data);
    // The completion schema sets the sequence the reasoning budget forces only in the handler of
    // reasoning_budget_message, so a request naming the end tags without a message armed a budget that
    // forced nothing when it ran out. The chat paths always pass the message (the server's default,
    // --reasoning-budget-message, empty unless set); a request without one gets the same default here.
    common_params_sampling &sampling = task.params.sampling;
    if (!sampling.reasoning_budget_end.empty() && sampling.reasoning_budget_forced.empty()) {
        llama_tokens forced = sampling.reasoning_budget_end.front();
        const std::string &message = jctx->params.sampling.reasoning_budget_message;
        if (!message.empty()) {
            const llama_tokens message_tokens =
                naming_vocabulary_gaps([&]() { return common_tokenize(jctx->vocab, message, false, true); });
            forced.insert(forced.begin(), message_tokens.begin(), message_tokens.end());
        }
        sampling.reasoning_budget_forced = std::move(forced);
    }
    // Several completions of one prompt ("n", upstream's n_cmpl): upstream answers them in child tasks
    // the server creates, the engine posts this one task alone, so the others were dropped without a
    // word. Refused like several prompts.
    if (task.params.n_cmpl > 1) {
        throw jllama_invalid_request("a request takes one completion, this one asks for 'n' = " +
                                     std::to_string(task.params.n_cmpl) + "; send separate requests");
    }
    configure_task_slot_impl(task, data);
}

// The id and the model name every OpenAI answer and chunk carries, set as upstream's
// handle_completions_impl sets them: a fresh completion id, and the name the server answers to (the
// alias, else the model's name). Left unset, they were "" in every answer.
static void name_completion_task(server_task &task, const server_context_meta &meta) {
    task.params.oaicompat_cmpl_id = gen_chatcmplid();
    task.params.oaicompat_model = meta.model_name;
}

// Wake the queue before posting, then post.
//
// With ModelParameters.setSleepIdleSeconds(> 0) the queue enters a sleeping state after the
// configured idle period, and server_queue::post() does NOT leave it: post() only calls
// condition_tasks.notify_one(), while the sleeping wait predicate is `(!running ||
// req_stop_sleeping)`. The loop wakes, re-tests, and goes straight back to sleep with the task still
// queued. Only wait_until_no_sleep() sets req_stop_sleeping. Upstream does this wake for the caller
// in server_res_generator's constructor; this layer builds its readers with
// server_context::get_response_reader(), the CLI-facing accessor, which performs no wake.
//
// Ordering invariant this depends on: wait_until_no_sleep() blocks until the worker loop clears
// `sleeping`, and upstream's loop leaves that flag SET when it exits on !running. So a caller parked
// here when the queue is terminated is never released. It is safe only because every caller holds a
// jllama_context_guard user reference and free() waits for users == 0 BEFORE calling terminate().
void wake_and_post(jllama_context *jctx, server_response_reader &rd, server_task &&task, bool front) {
    hold_awake(jctx, rd.queue_tasks);
    rd.post_task(std::move(task), front);
}

// The chat session (if any) is what the reader builds its task_result_state from -- the parser that
// turns generated text into content, reasoning and tool calls. A default session is the non-chat
// case (content only).
void wake_and_post(jllama_context *jctx, server_response_reader &rd, std::vector<server_task> &&tasks,
                   const common_chat_session &session) {
    hold_awake(jctx, rd.queue_tasks);
    rd.post_tasks(std::move(tasks), session);
}

// A raw task posts no session, so what apply_chat_session gives a chat task is applied here for a raw
// completion with "messages". The generation prompt is what the sampler of a chat task is primed with
// (common_sampler_init feeds it to the reasoning budget), so a template that opens the thinking block
// in the generation prompt starts the budget counting at the first generated token. An output-format
// grammar (json_schema) is primed with the same prompt, which it cannot accept; beside one the prompt
// is left unset, and the budget then counts only from a start tag the model writes itself. The
// template's preserved tokens join the request's own (the schema has put those in already): the chat
// path drops a request's preserved_tokens because the session owns them, but on a raw completion the
// field is a completion field of its own, so both are kept.
static void apply_raw_chat_sampling(server_task &task, const raw_chat_sampling &raw_chat) {
    if (!raw_chat.generation_prompt.empty() && !common_grammar_needs_prefill(task.params.sampling.grammar)) {
        task.params.sampling.generation_prompt = raw_chat.generation_prompt;
    }
    task.params.sampling.preserved_tokens.insert(raw_chat.preserved_tokens.begin(), raw_chat.preserved_tokens.end());
}

// The session a prompt was rendered by: the chat's, or the one a raw completion with "messages" was rendered
// by. Its media parts are media and its user-input parts are parsed for special tokens only with
// chat_input_special (tokenize_chat_prompt, b13229); a raw prompt of the caller's has none.
static const common_chat_session *prompt_session(const common_chat_session &session,
                                                 const raw_chat_sampling &raw_chat) {
    if (session.has_template()) {
        return &session;
    }
    return raw_chat.session.get();
}

// llama-server answers its completion and chat routes with 501 for a model that does not chat: a backbone
// whose projector generates speech and nothing else (mtmd's capability "chat" false). The engine's paths
// generated with it, from whatever the backbone gives the sampler -- a backbone without an LM head of its
// own gives it no logits (TODO CT1).
namespace {
void require_chat_capability(const server_context_meta &meta) {
    if (!meta.has_cap_chat) {
        throw std::runtime_error(
            "this model does not support chat/completions: its projector generates audio and does not chat");
    }
}
} // namespace

std::vector<server_task_result_ptr> blocking_completion(jllama_context *jctx, const json &data,
                                                        server_task_type task_type, task_response_type res_type,
                                                        std::vector<raw_buffer> files,
                                                        const common_chat_session &session,
                                                        const raw_chat_sampling &raw_chat) {
    auto meta = wake_and_get_meta(jctx);
    require_chat_capability(meta);
    auto rd = jctx->server.get_response_reader();
    server_task task(task_type);
    task.id = rd.get_new_id();
    try {
        const common_chat_session *rendered_by = prompt_session(session, raw_chat);
        populate_completion_task(task, jctx, meta.logit_bias_eog, data, meta.has_mtmd, std::move(files), rendered_by);
    } catch (const std::exception &e) {
        throw jllama_invalid_request(e.what());
    }
    task.apply_chat_session(session);
    apply_raw_chat_sampling(task, raw_chat);
    task.params.res_type = res_type;
    // A blocking call answers the whole result. With the body's "stream": true the server sends it
    // in chunks, all with index 0, and upstream's wait_for_all ended the process at the second one
    // (GGML_ASSERT "duplicate result received") -- a raw JSON body reaches this path as it is.
    task.params.stream = false;
    name_completion_task(task, meta);
    std::vector<server_task> tasks;
    tasks.push_back(std::move(task));
    wake_and_post(jctx, rd, std::move(tasks), session);
    auto br = wait_for_all_results(jctx, rd);
    require_batch_ok(br);
    return std::move(br.results);
}

int streaming_request(jllama_context *jctx, const json &data, server_task_type task_type, task_response_type res_type,
                      std::vector<raw_buffer> files, const common_chat_session &session,
                      const raw_chat_sampling &raw_chat) {
    if (jctx->closing.load()) {
        throw jllama_interrupted("inference interrupted by close()");
    }
    auto meta = wake_and_get_meta(jctx);
    require_chat_capability(meta);
    auto rd = std::make_shared<server_response_reader>(jctx->server.get_response_reader());
    const int tid = rd->get_new_id();
    try {
        server_task task(task_type);
        task.id = tid;
        const common_chat_session *rendered_by = prompt_session(session, raw_chat);
        populate_completion_task(task, jctx, meta.logit_bias_eog, data, meta.has_mtmd, std::move(files), rendered_by);
        task.apply_chat_session(session);
        apply_raw_chat_sampling(task, raw_chat);
        task.params.res_type = res_type;
        name_completion_task(task, meta);
        std::vector<server_task> tasks;
        tasks.push_back(std::move(task));
        wake_and_post(jctx, *rd, std::move(tasks), session);
    } catch (const std::exception &e) {
        throw jllama_invalid_request(e.what());
    }
    if (auto hook = g_stream_keep_hook.load()) {
        hook();
    }
    // closing is checked under the lock interrupt() clears the readers under: a reader kept after that
    // clear would be one nobody receives, its task generating until free() (TODO E3). Refused, the
    // reader's destructor cancels the task.
    std::lock_guard<std::mutex> lk(jctx->readers_mutex);
    if (jctx->closing.load()) {
        throw jllama_interrupted("inference interrupted by close()");
    }
    jctx->readers[tid] = std::move(rd);
    return tid;
}

json stream_next(jllama_context *jctx, int id_task, bool &stop) {
    std::shared_ptr<server_response_reader> rd = reader_of(jctx, id_task);
    const receiving_claim claim{jctx, id_task};
    if (auto hook = g_stream_receive_hook.load()) {
        hook();
    }
    try {
        // Upstream b9437 added is_begin partial results whose to_json() returns a nullptr sentinel
        // meaning "HTTP-headers-only, no body". Loop past those so a consumer only ever sees real
        // events.
        // Another thread released the task while this one waits for its result (jllama_task_release: a
        // host cancelling a stream whose client went away). The wait held its own reference to the
        // reader and went on until the task's next result -- for a task waiting for a slot, or evaluating
        // a long prompt, a long time or never (TODO O3). It stops at its next poll of the result queue
        // now, and the reader's destructor cancels the task.
        const server_response_reader *const own = rd.get();
        const auto released = [jctx, id_task, own] {
            std::lock_guard<std::mutex> lk(jctx->readers_mutex);
            const auto it = jctx->readers.find(id_task);
            return it == jctx->readers.end() || it->second.get() != own;
        };
        while (true) {
            server_task_result_ptr result = rd->next([jctx, &released] { return jctx->closing.load() || released(); });
            if (!result && jctx->closing.load()) {
                throw jllama_interrupted("inference interrupted by close()");
            }
            if (!result && released()) {
                throw jllama_interrupted("task " + std::to_string(id_task) +
                                         " was released by another thread while it was received");
            }
            require_result_ok(result);
            json payload = result->to_json();
            if (payload.is_null()) {
                continue;
            }
            stop = result->is_stop();
            if (stop) {
                erase_reader(jctx, id_task);
            }
            return payload;
        }
    } catch (...) {
        // The task is over for the caller whatever failed (a failed result, a throwing to_json()):
        // release its reader entry like every other error path.
        erase_reader(jctx, id_task);
        throw;
    }
}

void task_release(jllama_context *jctx, int id_task) { erase_reader(jctx, id_task); }

std::string chat_completions(jllama_context *jctx, const std::string &body_text) {
    json body = parse_json_body(body_text);
    std::vector<raw_buffer> files;
    common_chat_session session;
    json data = parse_oai_chat_params(jctx, body, files, session);
    auto results = blocking_completion(jctx, data, SERVER_TASK_TYPE_COMPLETION, TASK_RESPONSE_TYPE_OAI_CHAT,
                                       std::move(files), session);
    // Serialisation goes through upstream safe_json_to_str (dump with error_handler_t::replace) so
    // content ending in an incomplete UTF-8 sequence yields U+FFFD instead of throwing.
    return safe_json_to_str(results_to_json(results));
}

// upstream's /v1/audio/transcriptions before it posts: the form fields and the clip converted to the chat request
// of the template's ASR preset (convert_transcriptions_to_chatcmpl) and parsed as a chat request
static json prepare_transcription(jllama_context *jctx, const unsigned char *audio, size_t audio_len,
                                  const std::string &body_text, std::vector<raw_buffer> &files,
                                  common_chat_session &session) {
    json body = parse_json_body(body_text);
    if (!body.is_object()) {
        throw jllama_invalid_request("a transcription request is a JSON object of the route's form fields");
    }
    if (audio_len == 0) {
        throw jllama_invalid_request("the audio to transcribe is empty");
    }
    // upstream reads these fields as the strings of a form (convert_transcriptions_to_chatcmpl); a JSON number or
    // boolean is taken as its text
    for (const char *field : {"stream", "max_tokens", "temperature"}) {
        if (body.contains(field) && !body.at(field).is_string()) {
            const json value = body.at(field);
            body[field] = value.is_boolean() ? (value.get<bool>() ? "true" : "false") : value.dump();
        }
    }
    // outside the try: a model that cannot be woken is no fault of the request
    auto meta = wake_and_get_meta(jctx);
    if (!meta.has_mtmd || !meta.chat_params.allow_audio) {
        throw std::runtime_error("The current model does not support audio input.");
    }
    std::map<std::string, uploaded_file> in_files;
    in_files["file"] = uploaded_file{raw_buffer(audio, audio + audio_len), "audio", ""};
    json data;
    try {
        json chat = convert_transcriptions_to_chatcmpl(body, meta.chat_params.tmpls.get(), in_files, files,
                                                       meta.chat_params.force_pure_content);
        data = oaicompat_chat_params_parse(jctx->vocab, chat, meta.chat_params, files, session,
                                           /* allow_media_marker_parts */ true);
    } catch (const jllama_invalid_request &) {
        throw;
    } catch (const std::exception &e) {
        // the route's conversion and parse: what they refuse is the request's fault (a field that is no number
        // is std::invalid_argument from std::stoul / std::stof)
        throw jllama_invalid_request(std::string(e.what()) + " (a field of the transcription request: "
                                                             "max_tokens and temperature are numbers)");
    }
    return data;
}

std::string transcriptions(jllama_context *jctx, const unsigned char *audio, size_t audio_len,
                           const std::string &body_text) {
    std::vector<raw_buffer> files;
    common_chat_session session;
    json data = prepare_transcription(jctx, audio, audio_len, body_text, files, session);
    auto results = blocking_completion(jctx, data, SERVER_TASK_TYPE_COMPLETION, TASK_RESPONSE_TYPE_OAI_ASR,
                                       std::move(files), session);
    return safe_json_to_str(results_to_json(results));
}

int transcriptions_stream_request(jllama_context *jctx, const unsigned char *audio, size_t audio_len,
                                  const std::string &body_text) {
    std::vector<raw_buffer> files;
    common_chat_session session;
    json data = prepare_transcription(jctx, audio, audio_len, body_text, files, session);
    // a stream request streams whatever the form says about "stream", as the chat stream requests (TODO CT6)
    data["stream"] = true;
    return streaming_request(jctx, data, SERVER_TASK_TYPE_COMPLETION, TASK_RESPONSE_TYPE_OAI_ASR, std::move(files),
                             session);
}

int chat_completions_stream_request(jllama_context *jctx, const std::string &body_text, bool oai_chunks) {
    json body = parse_json_body(body_text);
    std::vector<raw_buffer> files;
    common_chat_session session;
    json data = parse_oai_chat_params(jctx, body, files, session);
    // A stream request streams whatever the body says about "stream" (TODO CT6): the server sends partial
    // results only for a task whose params say so, and without it the one envelope held the whole answer.
    data["stream"] = true;
    return streaming_request(jctx, data, SERVER_TASK_TYPE_COMPLETION,
                             oai_chunks ? TASK_RESPONSE_TYPE_OAI_CHAT : TASK_RESPONSE_TYPE_NONE, std::move(files),
                             session);
}

std::string chat_completions_stream_receive(jllama_context *jctx, int id_task, bool &stop) {
    stop = false;
    json payload = stream_next(jctx, id_task, stop);
    return safe_json_to_str(wrap_stream_chunk(std::move(payload), stop));
}

namespace {
// set_log_sink_hook_for_testing()
std::atomic<void (*)()> g_log_sink_hook{nullptr};
} // namespace

void set_log_sink_hook_for_testing(void (*hook)()) { g_log_sink_hook.store(hook); }

void set_log_probe_close_hook_for_testing(void (*hook)()) { g_log_probe_close_hook.store(hook); }

void set_log_sink(common_log_callback callback, void *user_data) {
    std::lock_guard<std::mutex> swap_lock(g_common_log_mutex);
    if (void (*hook)() = g_log_sink_hook.load()) {
        hook();
    }
    // One swap through a mark in common_log's queue (patches/0081): every entry queued before it reaches
    // the OLD sink before this returns (a synchronous flush for the caller that sets null), every later
    // one the new sink, and a line another thread logs meanwhile is kept. Until 2026-12-06 this detached
    // first and attached then, two pauses of the worker, during which common_log discarded what other
    // threads logged and between which a line went to the console (TODO Lg2).
    const bool was_running = common_log_get_running(common_log_main());
    common_log_set_callback(common_log_main(), callback, user_data);
    if (common_log_get_running(common_log_main()) != was_running) {
        g_log_part_writer[PART_RUNNING] = 0; // the host's: no failed start puts it back
    }
    if (callback != nullptr) {
        // llama/ggml lines feed common_log even before the first model load (the callback forwards to
        // common_log_default_callback and keeps a load's reason, see init_common_for_load())
        install_llama_logger_to_common_log();
    }
}

namespace {
// patches/0022's switch; decltype ties the expected signature to ggml-cpu.h's declaration
// read under registry_mutex, as rpc_proc<> reads: an RPC registration extends ggml's list of regs (TODO CC2)
template <typename Fn> Fn cpu_proc(const char *name) {
    ggml_backend_reg_t reg = nullptr;
    void *fn = nullptr;
    {
        std::lock_guard<std::recursive_mutex> lock(jllama::rpc::registry_mutex());
        reg = ggml_backend_reg_by_name("CPU");
        fn = reg != nullptr ? ggml_backend_reg_get_proc_address(reg, name) : nullptr;
    }
    if (fn == nullptr) {
        throw std::runtime_error(reg == nullptr ? std::string("no CPU backend is loaded yet")
                                                : std::string("the CPU backend does not provide ") + name +
                                                      " (a library built without llama/patches/0022)");
    }
    return reinterpret_cast<Fn>(fn);
}
} // namespace

void set_cpu_moe_batched(bool batched) {
    cpu_proc<decltype(&ggml_backend_cpu_set_repack_mmid_batched)>("ggml_backend_cpu_set_repack_mmid_batched")(batched);
}

bool cpu_moe_batched() {
    return cpu_proc<decltype(&ggml_backend_cpu_get_repack_mmid_batched)>("ggml_backend_cpu_get_repack_mmid_batched")();
}

// ---------------------------------------------------------------------------
// The rest of LlamaModel (B.3).
// ---------------------------------------------------------------------------

std::string model_meta(jllama_context *jctx) {
    if (jctx->vocab_only) {
        json meta = {
            // static_cast: an unscoped enum binds to common_json_value(bool) and would serialise as
            // true/false -- see the "vocab_type" note in docs/history/llama-cpp-breaking-changes.md
            {"vocab_type", static_cast<int>(llama_vocab_type(jctx->vocab))},
            {"n_vocab", llama_vocab_n_tokens(jctx->vocab)},
            {"special_tokens", special_tokens_json(jctx->vocab)},
        };
        return safe_json_to_str(meta);
    }
    auto m = wake_and_get_meta(jctx);
    // general.architecture from the GGUF metadata. Sized dynamically: llama_model_meta_val_str
    // returns the required length for a null buffer, so a long name is never truncated; a char
    // vector keeps the API's terminating '\0' off a std::string's internal terminator slot.
    std::string arch;
    const llama_model *mdl = llama_get_model(jctx->server.get_llama_context());
    if (mdl != nullptr) {
        const int need = llama_model_meta_val_str(mdl, "general.architecture", nullptr, 0);
        if (need > 0) {
            std::vector<char> buf(static_cast<size_t>(need) + 1, '\0');
            llama_model_meta_val_str(mdl, "general.architecture", buf.data(), buf.size());
            arch.assign(buf.data());
        }
    }
    json j = {
        // static_cast: see the vocab_only branch above
        {"vocab_type", static_cast<int>(m.model_vocab_type)},
        {"n_vocab", m.model_vocab_n_tokens},
        {"n_ctx_train", m.model_n_ctx_train},
        {"n_embd", m.model_n_embd_inp},
        // The width of an embedding: n_embd, or the output of a dense projection after the pooling
        // (a Sentence Transformers BERT since b12863, EmbeddingGemma). jllama_embeddings answers rows
        // of this width.
        {"n_embd_out", mdl != nullptr ? llama_model_n_embd_out(mdl) : m.model_n_embd_inp},
        {"n_params", m.model_n_params},
        {"size", m.model_size},
        // All three modalities upstream tracks, as its own /props emits them.
        {"modalities", {{"vision", m.has_inp_image}, {"audio", m.has_inp_audio}, {"video", m.has_inp_video}}},
        {"name", m.model_name},
        {"architecture", arch},
        {"ftype", m.model_ftype},
        // The placeholder a raw multimodal prompt puts where each image goes ({"prompt_string": ...,
        // "multimodal_data": [...]}). Random per process unless LLAMA_MEDIA_MARKER pins it, so a caller
        // reads it here, as upstream's /props publishes it.
        {"media_marker", get_media_marker()},
        // What the loaded pair can do beyond reading the modalities above, as upstream's server
        // decides it from mtmd_helper_get_capabilities() (b11901, #31183): chat is false only for a
        // TTS-only model (an audio-generating projector and no chat template), audio_gen is speech
        // output (the embedded server's POST /tts), audio_stream realtime transcription (/v1/realtime).
        {"capabilities",
         {{"chat", m.has_cap_chat}, {"audio_gen", m.has_cap_tts}, {"audio_stream", m.has_audio_stream}}},
    };
    // The predefined voices of an audio-generating projector (b12061), as upstream's /props lists them
    // under the same key; an empty array for a model without any.
    j["voices"] = m.tts_voices;
    // The input/output modalities of upstream's GET /models `architecture` object (b11429, #29987),
    // flattened to the top level because "architecture" above already names the GGUF architecture
    // string. A native decision model reports ["decisions"].
    {
        const json modalities = server_model_architecture_json(m.has_inp_image, m.has_inp_audio, m.has_inp_video,
                                                               m.model_output_modalities);
        j["input_modalities"] = modalities.at("input_modalities");
        j["output_modalities"] = modalities.at("output_modalities");
    }
    // What the chat template supports, as upstream's /props reports it: supports_tools,
    // supports_reasoning_effort, ... and since b11944 (#31271) reasoning_effort_levels, the levels the
    // template renders differently (an alias of a higher level, or one it ignores, is left out).
    j["chat_template_caps"] = m.chat_template_caps;
    // Resolved default chat template (Jinja); empty when the model ships none.
    const char *chat_tmpl = mdl != nullptr ? llama_model_chat_template(mdl, /*name*/ nullptr) : nullptr;
    j["chat_template"] = chat_tmpl != nullptr ? std::string(chat_tmpl) : std::string();
    j["special_tokens"] = special_tokens_json(jctx->vocab);
    // Full GGUF metadata key/value map.
    if (mdl != nullptr) {
        json meta_map = json::object();
        const int meta_count = llama_model_meta_count(mdl);
        for (int i = 0; i < meta_count; i++) {
            char key_buf[256] = {};
            // 2 KB/value cap: scalar metadata fits; huge array values (tokenizer tokens/merges)
            // truncate rather than bloating the JSON.
            char val_buf[2048] = {};
            if (llama_model_meta_key_by_index(mdl, i, key_buf, sizeof(key_buf)) >= 0 &&
                llama_model_meta_val_str_by_index(mdl, i, val_buf, sizeof(val_buf)) >= 0) {
                meta_map[std::string(key_buf)] = std::string(val_buf);
            }
        }
        j["metadata"] = std::move(meta_map);
    }
    return safe_json_to_str(j);
}

std::string completions_oai(jllama_context *jctx, const std::string &body_text) {
    const json body = parse_json_body(body_text);
    json data;
    try {
        data = oaicompat_completion_params_parse(body);
    } catch (const std::exception &e) {
        throw jllama_invalid_request(e.what());
    }
    return safe_json_to_str(
        results_to_json(blocking_completion(jctx, data, SERVER_TASK_TYPE_COMPLETION, TASK_RESPONSE_TYPE_OAI_CMPL)));
}

// The FIM check of llama.cpp's /infill handler (handle_infill). Upstream answers 501 here, a
// server-side error. The tokens come from server_context_meta (populated from the same
// llama_vocab_fim_* calls inside server-context).
static void require_fim_tokens(const server_context_meta &meta) {
    if (meta.fim_pre_token == LLAMA_TOKEN_NULL || meta.fim_sub_token == LLAMA_TOKEN_NULL ||
        meta.fim_mid_token == LLAMA_TOKEN_NULL) {
        throw std::runtime_error("Model does not support fill-in-the-middle infill");
    }
}

// The rest of handle_infill's preparation: both fields required, input_extra defaulted, and the
// prompt formatted around the FIM tokens into data["prompt"] (an optional "prompt" of the request is
// the text after the middle token). Shared by the infill endpoint and the raw completion paths,
// which take input_prefix/input_suffix as an infill request -- upstream formats the infill prompt in
// its HTTP handler alone and runs an infill task in the slot like a completion, so a completion
// request carrying the fields used to complete its (mostly empty) prompt and drop both.
static void prepare_infill_prompt(jllama_context *jctx, const server_context_meta &meta, json &data) {
    for (const char *field : {"input_prefix", "input_suffix"}) {
        if (!data.contains(field)) {
            throw jllama_invalid_request(std::string("\"") + field + "\" is required");
        }
    }
    // upstream's /infill validation (server-context.cpp, post_infill): json_value() turned a value of
    // another type into its default, so a prompt that was no string was dropped, a chunk without text
    // made the prompt builder throw a type error, and a filename of another type became "tmp"
    if (data.contains("prompt") && !data.at("prompt").is_string()) {
        throw jllama_invalid_request("\"prompt\" must be a string");
    }
    if (data.contains("input_extra") && !data.at("input_extra").is_array()) {
        throw jllama_invalid_request("\"input_extra\" must be an array of {\"filename\": string, \"text\": string}");
    }
    const json input_extra = json_value(data, "input_extra", json::array());
    for (const auto &chunk : input_extra) {
        if (!chunk.is_object() || !chunk.contains("text") || !chunk.at("text").is_string()) {
            throw jllama_invalid_request("extra_context chunk must contain a \"text\" field with a string value");
        }
        if (chunk.contains("filename") && !chunk.at("filename").is_string()) {
            throw jllama_invalid_request("extra_context chunk's \"filename\" field must be a string");
        }
    }
    data["input_extra"] = input_extra;
    const std::string prompt = json_value(data, "prompt", std::string());
    try {
        std::vector<server_tokens> tokenized_prompts = naming_vocabulary_gaps([&]() {
            return tokenize_input_prompts(jctx->vocab, nullptr, prompt, false, true, mtmd_helper_init_opt_default());
        });
        data["prompt"] =
            format_prompt_infill(jctx->vocab, data.at("input_prefix"), data.at("input_suffix"), data.at("input_extra"),
                                 jctx->params.n_batch, jctx->params.n_predict, meta.slot_n_ctx, jctx->params.spm_infill,
                                 tokenized_prompts.empty() ? llama_tokens() : tokenized_prompts[0].get_tokens());
    } catch (const std::exception &e) {
        rethrow_by_type(e);
    }
}

// The request fields oaicompat_chat_params_parse consumes that have no effect on a raw completion:
// response_format becomes the session's grammar, tools/tool_choice/parallel_tool_calls its tool-call
// grammar with its triggers and preserved tokens, top_logprobs the n_probs of a chat answer and
// thinking_budget_tokens an alias of reasoning_budget_tokens, which the raw paths take under its own
// name. The completion schema reads none of them, and the raw paths take from the parser only the
// rendered prompt, the template's stops and its reasoning budget, so each used to be dropped without
// a word. The fields that act while rendering (chat_template_kwargs, reasoning_effort,
// add_generation_prompt, continue_final_message) and the completion fields the schema reads itself
// (json_schema, grammar, logprobs as n_probs, reasoning_budget_tokens, stop) stay allowed.
// reasoning_format and echo are read by the chat path's output parser, which the raw paths do not run (TODO CT5)
static constexpr const char *CHAT_ONLY_FIELDS[] = {"response_format",     "tools",        "tool_choice",
                                                   "parallel_tool_calls", "top_logprobs", "thinking_budget_tokens",
                                                   "reasoning_format"};

// The stop strings a chat template adds of its own (upstream's Laguna workaround adds "</assistant>",
// which the model can spell out as text), which the chat paths append to the request's stops in
// server_task::apply_chat_session. The raw paths post no session, so they are written into "stop"
// here, after the stops the completion schema would take: the request's (a string or an array), or
// the CLI defaults when it names none -- the schema falls back to those only when "stop" holds no
// word. An array element that is no string is left for the schema to refuse.
static void add_template_stops(jllama_context *jctx, json &data, const std::vector<std::string> &template_stops) {
    if (template_stops.empty()) {
        return;
    }
    json stops = json::array();
    const json requested = data.contains("stop") ? data.at("stop") : json();
    // an empty word is no stop (upstream #32093 drops it), in a string as in an array, and the CLI
    // defaults then apply as the schema applies them
    if (requested.is_string() && !requested.get<std::string>().empty()) {
        stops.push_back(requested);
    } else if (requested.is_array()) {
        for (const auto &word : requested) {
            if (!word.is_string() || !word.get<std::string>().empty()) {
                stops.push_back(word);
            }
        }
    }
    if (stops.empty()) {
        for (const std::string &word : jctx->params.antiprompt) {
            stops.push_back(word);
        }
    }
    for (const std::string &word : template_stops) {
        bool present = false;
        for (const auto &existing : stops) {
            present = present || (existing.is_string() && existing.get<std::string>() == word);
        }
        if (!present) {
            stops.push_back(word);
        }
    }
    data["stop"] = std::move(stops);
}

// The reasoning-budget fields oaicompat_chat_params_parse derives from a template that declares
// thinking tags: the budget (the request's reasoning_budget_tokens, else the server's default), the
// template's start and end tags, the message forced before the end tag and reasoning_control. The
// completion schema reads each of them, so a raw completion with "messages" takes them as the chat
// paths do -- the parser's values win over the request's, as in the parser's own copy of the request.
// A template without thinking tags yields none of them, and the budget then has nothing to act on,
// on the chat paths as here.
static constexpr const char *REASONING_BUDGET_FIELDS[] = {"reasoning_budget_tokens", "reasoning_budget_start_tag",
                                                          "reasoning_budget_end_tags", "reasoning_budget_message",
                                                          "reasoning_control"};

// A raw completion request with "messages" completes the prompt the chat template renders from them,
// as applyTemplate renders it; the other fields stay completion fields. The field used to be read on
// the chat paths alone (oaicompat_chat_params_parse), so a raw completion ignored it and completed
// the prompt next to it, mostly the empty one. A non-empty prompt, the infill fields or one of
// CHAT_ONLY_FIELDS beside the messages are refused rather than dropped; an empty prompt is no prompt
// (InferenceParameters("") writes one). The media files of array-form content come back in files.
// The template's stop strings and its reasoning budget are carried over (add_template_stops,
// REASONING_BUDGET_FIELDS), and what the chat paths hand to the sampler is returned for the raw paths to
// apply (see apply_raw_chat_sampling): the template's preserved tokens, and its generation prompt when
// the budget is carried over.
static raw_chat_sampling render_messages_into_prompt(jllama_context *jctx, json &data, std::vector<raw_buffer> &files) {
    for (const char *field : CHAT_ONLY_FIELDS) {
        if (data.contains(field) && !data.at(field).is_null()) {
            throw jllama_invalid_request(std::string("'") + field +
                                         "' is a chat field and has no effect on a raw completion with 'messages': "
                                         "send the request as a chat completion");
        }
    }
    if (data.contains("echo") && data.at("echo").is_boolean() && data.at("echo").get<bool>()) {
        throw jllama_invalid_request("'echo' is a chat field and has no effect on a raw completion with 'messages': "
                                     "send the request as a chat completion");
    }
    if (is_infill_request(data)) {
        throw jllama_invalid_request(
            "'messages' cannot be combined with 'input_prefix'/'input_suffix': send an infill request or a chat");
    }
    if (data.contains("prompt") && !(data.at("prompt").is_string() && data.at("prompt").get<std::string>().empty())) {
        throw jllama_invalid_request(
            "'messages' and 'prompt' cannot both be set: the messages are rendered into the prompt");
    }
    json body = data;
    common_chat_session session; // the raw path parses no chat output; the prompt and the stops are used
    const json chat = parse_oai_chat_params(jctx, body, files, session);
    if (!chat.contains("prompt") || !chat.at("prompt").is_string()) {
        throw std::runtime_error("the chat template did not produce a string prompt");
    }
    data["prompt"] = chat.at("prompt");
    // "logprobs": true asks for the chat path's candidates (top_logprobs, refused above, or 20), which the
    // chat parser wrote as n_probs; left to the completion schema, it is the alias of n_probs and true reads
    // as 1 (TODO CT5). An n_probs of the request's own still says how many.
    if (chat.contains("n_probs") && !data.contains("n_probs")) {
        data["n_probs"] = chat.at("n_probs");
    }
    add_template_stops(jctx, data, session.additional_stops());
    raw_chat_sampling raw_chat;
    // the prompt's template and user-input parts, as the chat path tokenizes them (prompt_session)
    raw_chat.session = std::make_shared<const common_chat_session>(session);
    common_params_sampling applied; // the session's sampler fields, as apply_chat_session takes them
    session.apply_sampling(applied);
    raw_chat.preserved_tokens = std::move(applied.preserved_tokens);
    if (!chat.contains("reasoning_budget_end_tags")) {
        return raw_chat;
    }
    for (const char *field : REASONING_BUDGET_FIELDS) {
        if (chat.contains(field)) {
            data[field] = chat.at(field);
        }
    }
    raw_chat.generation_prompt = session.generation_prompt();
    return raw_chat;
}

// A raw completion request with input_prefix/input_suffix is an infill one: refused like the infill
// endpoint refuses it (no FIM tokens, a field missing), otherwise its prompt formatted the same way.
// One with "messages" completes their templated prompt, and raw_chat receives what
// render_messages_into_prompt returns. Returns the task type to post.
static server_task_type prepare_raw_completion(jllama_context *jctx, json &data, std::vector<raw_buffer> &files,
                                               raw_chat_sampling &raw_chat) {
    if (data.contains("messages")) {
        raw_chat = render_messages_into_prompt(jctx, data, files);
        return SERVER_TASK_TYPE_COMPLETION;
    }
    if (!is_infill_request(data)) {
        return SERVER_TASK_TYPE_COMPLETION;
    }
    const auto meta = wake_and_get_meta(jctx);
    require_fim_tokens(meta);
    prepare_infill_prompt(jctx, meta, data);
    return SERVER_TASK_TYPE_INFILL;
}

std::string infill(jllama_context *jctx, const std::string &body_text) {
    const auto meta = wake_and_get_meta(jctx);
    require_fim_tokens(meta);
    json data = parse_json_body(body_text);
    prepare_infill_prompt(jctx, meta, data);
    return safe_json_to_str(
        results_to_json(blocking_completion(jctx, data, SERVER_TASK_TYPE_INFILL, TASK_RESPONSE_TYPE_NONE)));
}

std::string completions(jllama_context *jctx, const std::string &body_text) {
    json data = parse_json_body(body_text);
    std::vector<raw_buffer> files;
    raw_chat_sampling raw_chat;
    const server_task_type type = prepare_raw_completion(jctx, data, files, raw_chat);
    return safe_json_to_str(results_to_json(
        blocking_completion(jctx, data, type, TASK_RESPONSE_TYPE_NONE, std::move(files), {}, raw_chat)));
}

int completions_stream_request(jllama_context *jctx, const std::string &body_text) {
    json data = parse_json_body(body_text);
    std::vector<raw_buffer> files;
    raw_chat_sampling raw_chat;
    const server_task_type type = prepare_raw_completion(jctx, data, files, raw_chat);
    // The body's "stream" decides, unlike the chat stream requests: false (or none) is a task that is not
    // streamed, posted now and received later as its one whole result -- how LlamaModel.complete,
    // completeWithStats and the batch forms run requests without blocking the caller per request. Forcing
    // it (2026-12-06) handed those the answer's first chunk.
    return streaming_request(jctx, data, type, TASK_RESPONSE_TYPE_NONE, std::move(files), {}, raw_chat);
}

int completions_oai_stream_request(jllama_context *jctx, const std::string &body_text) {
    const json body = parse_json_body(body_text);
    json data;
    try {
        data = oaicompat_completion_params_parse(body);
    } catch (const std::exception &e) {
        throw jllama_invalid_request(e.what());
    }
    data["stream"] = true;
    return streaming_request(jctx, data, SERVER_TASK_TYPE_COMPLETION, TASK_RESPONSE_TYPE_OAI_CMPL);
}

std::string completions_stream_receive(jllama_context *jctx, int id_task, bool &stop) {
    stop = false;
    json payload = stream_next(jctx, id_task, stop);
    payload["stop"] = stop;
    return safe_json_to_str(payload);
}

std::string apply_template(jllama_context *jctx, const std::string &body_text) {
    json body = parse_json_body(body_text);
    std::vector<raw_buffer> files;
    common_chat_session session; // built with the prompt, not needed afterwards
    const json data = parse_oai_chat_params(jctx, body, files, session);
    if (!data.contains("prompt") || !data.at("prompt").is_string()) {
        throw std::runtime_error("applyTemplate did not produce a string prompt");
    }
    if (files.empty() || !session.has_template()) {
        return data.at("prompt").get<std::string>();
    }
    // Since b13000 the media parts carry a marker of the request's own, which nothing outside this request
    // knows. The rendered prompt names them with the model's media_marker (the model meta), so it is still
    // a raw multimodal prompt ({"prompt_string", "multimodal_data"}); a marker typed into the text stays as
    // it was. The marker is looked for in the whole text, as the server's tokenizer looks for it since
    // b13041 (#33933): a template that runs a string operation over the content (replace(), join()) drops the
    // media mark of the part and keeps the marker, which the rendered prompt carried as it was.
    std::string prompt = session.prompt().str();
    const std::string &own = session.media_marker();
    if (!own.empty()) {
        string_replace_all(prompt, own, get_media_marker());
    }
    return prompt;
}

// The normalisation of a pooled embedding as upstream's handle_embeddings_impl sets it: the load's
// --embd-normalize, else the request's embd_normalize. Both engine paths left the task's own default (2,
// Euclidean), so a model loaded with another normalisation, or a request naming one, got the Euclidean one
// (found with TODO K11).
int embedding_normalisation(const jllama_context *jctx, const json &body) {
    int norm = jctx->params.embd_normalize;
    if (body.count("embd_normalize") != 0) {
        try {
            norm = body.at("embd_normalize").get<int>();
        } catch (const std::exception &e) {
            throw jllama_invalid_request(std::string("embd_normalize must be an integer: ") + e.what());
        }
    }
    return norm;
}

// upstream's message of b13200 (#30068), which its /embeddings route answers with 400
static const char *const RANK_POOLING_HAS_NO_EMBEDDINGS =
    "Pooling type 'rank' does not produce embeddings. Please use the /rerank endpoint instead";

std::vector<float> embed(jllama_context *jctx, const std::string &prompt) {
    // refused before the wake: a model without the capability was woken (a whole load) only to refuse
    if (!jctx->params.embedding) {
        throw std::runtime_error(
            "Model was not loaded with embedding support (--embedding, ModelParameters#enableEmbedding())");
    }
    // Idle sleep frees the model and invalidates the cached vocab; wake and re-sync first.
    if (wake_and_get_meta(jctx).pooling_type == LLAMA_POOLING_TYPE_RANK) {
        throw jllama_invalid_request(RANK_POOLING_HAS_NO_EMBEDDINGS);
    }
    // no text of the input in the log: the default verbosity passes INFO lines to every log sink
    SRV_DBG("Calling embedding (%zu bytes)\n", prompt.size());
    llama_tokens tokens;
    try {
        tokens = naming_vocabulary_gaps([&]() { return tokenize_mixed(jctx->vocab, prompt, true, true); });
    } catch (const std::exception &e) {
        rethrow_by_type(e);
    }
    // as embeddings() and upstream's handler refuse it: an empty input is the caller's mistake (a
    // vocabulary that adds no BOS sent an empty task, which the server answered as a completion, and
    // this call reported "embedding result is empty", a server error)
    if (tokens.empty()) {
        throw jllama_invalid_request("Input content cannot be empty");
    }
    auto rd = jctx->server.get_response_reader();
    server_task task(SERVER_TASK_TYPE_EMBEDDING);
    task.id = rd.get_new_id();
    task.tokens = server_tokens(tokens, false);
    task.index = 0;
    task.params.embd_normalize = jctx->params.embd_normalize;
    wake_and_post(jctx, rd, std::move(task));
    auto br = wait_for_all_results(jctx, rd);
    require_batch_ok(br);
    if (br.results.empty()) {
        throw std::runtime_error("embedding result is empty");
    }
    auto *embd_result = dynamic_cast<server_task_result_embd *>(br.results[0].get());
    if (embd_result == nullptr || embd_result->embedding.empty() || embd_result->embedding[0].empty()) {
        throw std::runtime_error("embedding result is empty");
    }
    SRV_INF("Embedding has %d columns\n", static_cast<int>(embd_result->embedding[0].size()));
    return embd_result->embedding[0];
}

// The "pool_groups" of an embeddings request (b13699, #34451): one pooled row per group of token or byte ranges
// of the one text input, instead of one per input. The checks and their messages are those of upstream's
// handle_embeddings_impl, whose helpers cut the ranges into spans (parse_pool_groups). tokens is null when the
// request holds several inputs or media.
static void read_pool_groups(const jllama_context *jctx, const json &body, const json &prompt,
                             task_response_type res_type, enum llama_pooling_type pooling, const llama_tokens *tokens,
                             std::vector<int32_t> &span, std::vector<std::vector<int32_t>> &groups) {
    if (res_type != TASK_RESPONSE_TYPE_NONE) {
        throw jllama_invalid_request("\"pool_groups\" is only supported by the /embedding endpoint");
    }
    if (pooling != LLAMA_POOLING_TYPE_MEAN && pooling != LLAMA_POOLING_TYPE_CLS && pooling != LLAMA_POOLING_TYPE_LAST) {
        throw jllama_invalid_request("\"pool_groups\" needs the server to be started with --pooling mean, cls or last");
    }
    if (tokens == nullptr) {
        throw jllama_invalid_request("\"pool_groups\" needs exactly one text input");
    }
    const std::string unit = json_value(body, "pool_unit", std::string("token"));
    if (unit != "token" && unit != "byte") {
        throw jllama_invalid_request("\"pool_unit\" must be \"token\" or \"byte\"");
    }
    const bool bytes = unit == "byte";
    if (bytes && !prompt.is_string()) {
        throw jllama_invalid_request("\"pool_unit\": \"byte\" needs the input to be a string");
    }
    try {
        std::vector<size_t> byte_offsets;
        if (bytes) {
            byte_offsets = tokens_byte_offsets(jctx->vocab, *tokens, prompt.get<std::string>());
        }
        parse_pool_groups(body.at("pool_groups"), tokens->size(), bytes ? &byte_offsets : nullptr, LLAMA_MAX_POOL_SPANS,
                          span, groups);
    } catch (const std::invalid_argument &e) {
        throw jllama_invalid_request(e.what());
    }
}

std::string embeddings(jllama_context *jctx, const std::string &body_text, bool oai_compat) {
    if (!jctx->params.embedding) {
        throw std::runtime_error(
            "Model was not loaded with embedding support (--embedding, ModelParameters#enableEmbedding())");
    }
    task_response_type res_type = oai_compat ? TASK_RESPONSE_TYPE_OAI_EMBD : TASK_RESPONSE_TYPE_NONE;
    // The name an OpenAI answer carries when the request names none: the server's (the alias, else
    // the model's name), as upstream's handle_embeddings_impl passes it. It was "gpt-3.5-turbo".
    std::string model_name;
    auto meta = wake_and_get_meta(jctx);
    if (res_type != TASK_RESPONSE_TYPE_NONE && meta.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        throw jllama_invalid_request("Pooling type 'none' is not OAI compatible. Please use a different pooling type");
    }
    // as upstream's handle_embeddings_impl since b13200 (#30068): rank pooling gives a score per document,
    // no embedding; this call answered the scores as one before
    if (meta.pooling_type == LLAMA_POOLING_TYPE_RANK) {
        throw jllama_invalid_request(RANK_POOLING_HAS_NO_EMBEDDINGS);
    }
    model_name = meta.model_name;
    const json body = parse_json_body(body_text);
    bool force_no_oaicompat = false;
    json prompt;
    bool use_base64 = false;
    try {
        prompt = extract_embedding_prompt(body, force_no_oaicompat);
        use_base64 = parse_encoding_format(body);
    } catch (const std::exception &e) {
        throw jllama_invalid_request(e.what());
    }
    if (force_no_oaicompat) {
        res_type = TASK_RESPONSE_TYPE_NONE;
    }
    const int embd_normalize = embedding_normalisation(jctx, body);
    // The shapes of upstream's handle_embeddings_impl: an array that holds no token id is one input per
    // element, anything else one input. An input is typed content ({"content": [{"type": "text" |
    // "image_url" | "input_audio" | "input_video", ...}]}, #29556), a raw multimodal prompt object, or a
    // prompt tokenize_input_subprompt reads. Upstream tokenizes media with the projector, which this engine
    // cannot reach: an input with media goes to the worker as the completion paths send it (the task's CLI
    // fields). Before, every input was tokenized without a projector, so typed content was refused as no
    // prompt and a multimodal object as if the model had none (TODO AB2).
    struct embedding_input {
        server_tokens tokens;
        json media_prompt; // {"prompt": <text with the process-wide marker>} for an input with media
        std::vector<raw_buffer> files;
    };
    std::vector<embedding_input> inputs;
    try {
        const auto read_input = [&](const json &entry) {
            embedding_input input;
            if (entry.is_object() && entry.contains("content")) {
                json content = entry.at("content");
                if (!content.is_array()) {
                    throw std::invalid_argument("\"content\" must be an array");
                }
                try {
                    oaicompat_content_load_media(content, meta.chat_params, input.files, get_media_marker());
                } catch (const std::exception &e) {
                    // a kind of media the model does not take, a file or URL that cannot be read: the
                    // caller's, as on the chat path, which reads the same parts
                    throw std::invalid_argument(e.what());
                }
                std::string text;
                for (const auto &part : content) {
                    text += json_value(part, "text", std::string());
                }
                if (input.files.empty()) {
                    input.tokens = server_tokens(common_tokenize(jctx->vocab, text, true, true), false);
                } else {
                    input.media_prompt = json{{"prompt", text}};
                }
            } else if (entry.is_object() && entry.contains("prompt_string") && entry.contains("multimodal_data")) {
                const json &media = entry.at("multimodal_data");
                if (!media.is_array() || media.empty()) {
                    throw std::invalid_argument("\"multimodal_data\" must be a non-empty array of base64 strings");
                }
                for (const auto &data : media) {
                    if (!data.is_string()) {
                        throw std::invalid_argument("\"multimodal_data\" must be a non-empty array of base64 strings");
                    }
                    const std::string bytes = base64::decode(data.get<std::string>());
                    input.files.emplace_back(bytes.begin(), bytes.end());
                }
                input.media_prompt = json{{"prompt", entry.at("prompt_string")}};
            } else {
                input.tokens =
                    tokenize_input_subprompt(jctx->vocab, nullptr, entry, true, true, mtmd_helper_init_opt_default());
            }
            return input;
        };
        naming_vocabulary_gaps([&]() {
            if (prompt.is_array() && !json_is_array_and_contains_numbers(prompt)) {
                for (const auto &entry : prompt) {
                    inputs.push_back(read_input(entry));
                }
            } else {
                inputs.push_back(read_input(prompt));
            }
            return 0;
        });
    } catch (const std::exception &e) {
        // `"prompt" must not be empty` is a std::invalid_argument, as upstream throws it
        rethrow_by_type(e);
    }
    if (inputs.empty()) {
        throw jllama_invalid_request("\"input\" must not be empty");
    }
    for (const auto &input : inputs) {
        if (input.files.empty() && input.tokens.get_tokens().empty()) {
            throw jllama_invalid_request("Input content cannot be empty");
        }
    }
    std::vector<int32_t> pool_span;
    std::vector<std::vector<int32_t>> pool_groups;
    if (body.contains("pool_groups")) {
        const bool one_text = inputs.size() == 1 && inputs.front().files.empty();
        read_pool_groups(jctx, body, prompt, res_type, meta.pooling_type,
                         one_text ? &inputs.front().tokens.get_tokens() : nullptr, pool_span, pool_groups);
    }
    auto rd = jctx->server.get_response_reader();
    std::vector<server_task> tasks;
    tasks.reserve(inputs.size());
    for (size_t i = 0; i < inputs.size(); i++) {
        tasks.push_back(indexed_token_task(rd, SERVER_TASK_TYPE_EMBEDDING,
                                           server_tokens(inputs[i].tokens.get_tokens(), false), static_cast<int>(i),
                                           res_type));
        tasks.back().params.embd_normalize = embd_normalize;
        tasks.back().pool.span = pool_span;
        tasks.back().pool.groups = pool_groups;
        if (!inputs[i].files.empty()) {
            bool tokenized = false;
            try {
                tokenized =
                    configure_multimodal_task_impl(tasks.back(), meta.has_mtmd, inputs[i].media_prompt, inputs[i].files,
                                                   nullptr, media_tokenizer_of(jctx), jctx->embeds_media_in_one_batch);
            } catch (const std::exception &e) {
                // the projector refused the media (a file it cannot read, markers that do not match), on the
                // caller's thread now: the caller's mistake, as the worker answered it
                throw jllama_invalid_request(e.what());
            }
            if (!tokenized) {
                throw std::logic_error("an embedding input with media carried none");
            }
        }
    }
    wake_and_post(jctx, rd, std::move(tasks));
    auto br = wait_for_all_results(jctx, rd);
    require_batch_ok(br);
    json responses = json::array();
    for (const auto &result : br.results) {
        responses.push_back(result->to_json());
    }
    const json out = (res_type == TASK_RESPONSE_TYPE_OAI_EMBD)
                         ? format_embeddings_response_oaicompat(body, model_name, responses, use_base64)
                         : responses;
    return safe_json_to_str(out);
}

std::string rerank(jllama_context *jctx, const std::string &query, const std::vector<std::string> &documents) {
    // a model loaded without --reranking or --embedding is refused before the wake (a whole load); the
    // pooling type of the model needs the model
    if (!jctx->params.embedding) {
        throw std::runtime_error(
            "This server does not support reranking. Start it with `--reranking` and without `--embedding`");
    }
    {
        auto meta = wake_and_get_meta(jctx);
        if (meta.pooling_type != LLAMA_POOLING_TYPE_RANK) {
            throw std::runtime_error(
                "This server does not support reranking. Start it with `--reranking` and without `--embedding`");
        }
    }
    const llama_model *model = llama_get_model(jctx->server.get_llama_context());
    auto rd = jctx->server.get_response_reader();
    std::vector<server_task> tasks;
    tasks.reserve(documents.size());
    for (size_t i = 0; i < documents.size(); i++) {
        tasks.push_back(indexed_token_task(rd, SERVER_TASK_TYPE_RERANK, naming_vocabulary_gaps([&]() {
                                               return format_prompt_rerank(model, jctx->vocab, nullptr, query,
                                                                           documents[i], {}, {},
                                                                           mtmd_helper_init_opt_default());
                                           }),
                                           static_cast<int>(i), TASK_RESPONSE_TYPE_NONE));
    }
    wake_and_post(jctx, rd, std::move(tasks));
    auto br = wait_for_all_results(jctx, rd);
    require_batch_ok(br);
    // rerank_results_to_json throws std::invalid_argument on a malformed/out-of-range result index:
    // a broken result, not the caller's fault.
    try {
        return safe_json_to_str(rerank_results_to_json(br.results, documents));
    } catch (const std::exception &e) {
        throw std::runtime_error(e.what());
    }
}

std::vector<llama_token> tokenize(jllama_context *jctx, const std::string &text, bool add_special) {
    // Idle sleep frees the model and invalidates the cached vocab; wake and re-sync first.
    wake_server(jctx);
    return naming_vocabulary_gaps([&]() { return tokenize_mixed(jctx->vocab, text, add_special, true); });
}

namespace {

// The /tokenize response for `tokens`: the ids, or {id, piece} objects.
std::string tokens_response(jllama_context *jctx, const llama_tokens &tokens, bool with_pieces) {
    json tokens_response = json::array();
    if (with_pieces) {
        llama_context *lctx = jctx->vocab_only ? nullptr : jctx->server.get_llama_context();
        for (const auto &token : tokens) {
            std::string piece;
            // the same piece either way: with the special tokens rendered and no length limit (a
            // vocab-only model rendered "<s>" as "" and cut a piece at 256 bytes)
            piece = lctx != nullptr ? common_token_to_piece(lctx, token) : common_token_to_piece(jctx->vocab, token);
            tokens_response.push_back({{"id", token}, {"piece", token_piece_value(piece)}});
        }
    } else {
        tokens_response = tokens;
    }
    return safe_json_to_str(format_tokenizer_response(tokens_response));
}

} // namespace

std::string tokenize_json(jllama_context *jctx, const std::string &text, bool add_special, bool with_pieces) {
    return tokens_response(jctx, tokenize(jctx, text, add_special), with_pieces);
}

std::string tokenize_request(jllama_context *jctx, const std::string &request) {
    json body;
    try {
        body = json::parse(request);
    } catch (const std::exception &e) {
        throw jllama_invalid_request(std::string("the tokenize request is no JSON: ") + e.what());
    }
    if (!body.is_object()) {
        throw jllama_invalid_request("the tokenize request is no JSON object");
    }
    if (body.count("content") == 0) {
        return safe_json_to_str(format_tokenizer_response(json::array()));
    }
    // upstream's tokenize_mixed reads a string, or an array of strings and token ids; anything else made
    // it throw a JSON type error, a server error there
    const json &content = body.at("content");
    bool valid = content.is_string() || content.is_array();
    if (content.is_array()) {
        for (const auto &part : content) {
            valid = valid && (part.is_string() || part.is_number_integer());
        }
    }
    if (!valid) {
        throw jllama_invalid_request("content must be a string or an array of strings and token ids");
    }
    const bool add_special = json_value(body, "add_special", false);
    const bool parse_special = json_value(body, "parse_special", true);
    const bool with_pieces = json_value(body, "with_pieces", false);
    // Idle sleep frees the model and invalidates the cached vocab; wake and re-sync first.
    wake_server(jctx);
    const llama_tokens tokens =
        naming_vocabulary_gaps([&]() { return tokenize_mixed(jctx->vocab, content, add_special, parse_special); });
    return tokens_response(jctx, tokens, with_pieces);
}

std::string detokenize(jllama_context *jctx, const std::vector<llama_token> &tokens) {
    wake_server(jctx);
    // An id the vocabulary does not have is the caller's mistake. llama.cpp reads the piece of one
    // with an at() (llama_vocab::token_get_attr), whose std::out_of_range reached the caller as a
    // server error with the C++ library's message, naming neither the id nor the vocabulary.
    const int32_t n_vocab = llama_vocab_n_tokens(jctx->vocab);
    for (const llama_token token : tokens) {
        if (token < 0 || token >= n_vocab) {
            throw jllama_invalid_request("token id " + std::to_string(token) + " is outside the vocabulary of " +
                                         std::to_string(n_vocab) + " tokens");
        }
    }
    if (jctx->vocab_only) {
        return tokens_to_str(jctx->vocab, tokens);
    }
    return tokens_to_str(jctx->server.get_llama_context(), tokens);
}

std::string detokenize_json(jllama_context *jctx, const std::vector<llama_token> &tokens) {
    return safe_json_to_str(format_detokenized_response(detokenize(jctx, tokens)));
}

std::string metrics(jllama_context *jctx) {
    // b10408 (upstream #26920) reduced server_task_result_metrics::to_json() to the slot array and
    // b10519 (#27376) split the task in two: METRICS keeps only the counters (its to_json() is unused
    // and returns JSON null; to_metrics() renders them as Prometheus text) and SLOT_GET carries the
    // slot array plus the idle-slot count. Post both and merge them so getMetrics() keeps returning
    // the single documented object.
    auto metrics_result = post_and_wait(jctx, server_task(SERVER_TASK_TYPE_METRICS));
    auto slots_result = post_and_wait(jctx, server_task(SERVER_TASK_TYPE_SLOT_GET));
    const auto *counters = dynamic_cast<const server_task_result_metrics *>(metrics_result.get());
    const auto *slots = dynamic_cast<const server_task_result_slots *>(slots_result.get());
    if (counters == nullptr || slots == nullptr) {
        throw std::runtime_error("Unexpected result type for server metrics");
    }
    return safe_json_to_str(server_metrics_to_json(*counters, *slots));
}

// Saving and restoring follow upstream's slots route (handle_slots_save/handle_slots_restore): the
// file is a name, validated by fs_validate_filename (no directory part, no ".."), inside the
// --slot-save-path directory, and without that directory the actions are not offered (upstream
// answers 501 there, before the name is looked at). The C API used to take the name as the path, so
// the directory had no effect and a file could be written anywhere the process may write. Erasing
// needs no file and stays available.
std::string slot_action(jllama_context *jctx, slot_op op, int id_slot, const std::string &filename) {
    // The server's loop refuses an id at or above the slot count ("Invalid slot ID"); a negative one is
    // refused here, before the call looks at the file or wakes a sleeping model.
    if (id_slot < 0) {
        throw jllama_invalid_request("Invalid slot ID " + std::to_string(id_slot) + ": a slot id is not negative");
    }
    if (op == slot_op::erase) {
        server_task task(SERVER_TASK_TYPE_SLOT_ERASE);
        task.slot_action.id_slot = id_slot;
        return one_shot(jctx, std::move(task));
    }
    const std::string &directory = jctx->params.slot_save_path; // the parser ends it with a separator
    if (directory.empty()) {
        throw std::runtime_error("Saving or restoring a slot needs a slot directory: load the model with "
                                 "--slot-save-path <dir> (ModelParameters.setSlotSavePath)");
    }
    if (!fs_validate_filename(filename)) {
        throw jllama_invalid_request("Invalid slot file name '" + filename +
                                     "': name a file inside the --slot-save-path directory, without a directory part");
    }
    server_task task(op == slot_op::save ? SERVER_TASK_TYPE_SLOT_SAVE : SERVER_TASK_TYPE_SLOT_RESTORE);
    task.slot_action.id_slot = id_slot;
    task.slot_action.filename = filename;
    task.slot_action.filepath = directory + filename;
    return one_shot(jctx, std::move(task));
}

std::string lora_adapters(jllama_context *jctx) { return one_shot(jctx, server_task(SERVER_TASK_TYPE_GET_LORA)); }

std::string set_lora_adapters(jllama_context *jctx, const std::string &adapters_json) {
    const json data = parse_json_body(adapters_json);
    if (!data.is_array()) {
        // Same contract as the upstream POST /lora-adapters route body, and the same verdict: upstream
        // answers it 400 (ERROR_TYPE_INVALID_REQUEST), the caller's mistake.
        throw jllama_invalid_request("LoRA adapter list must be a JSON array of {id, scale} objects");
    }
    server_task task(SERVER_TASK_TYPE_SET_LORA);
    task.set_lora = parse_lora_request(data);
    return one_shot(jctx, std::move(task));
}

void configure(jllama_context *jctx, const std::string &config_json) {
    const json config = parse_json_body(config_json);
    std::optional<float> slot_sim_opt;
    std::optional<int> n_threads_opt;
    std::optional<int> n_threads_batch_opt;
    try {
        slot_sim_opt = parse_slot_prompt_similarity(config);
        n_threads_opt = parse_positive_int_config(config, "n_threads");
        n_threads_batch_opt = parse_positive_int_config(config, "n_threads_batch");
    } catch (const std::exception &e) {
        throw std::runtime_error(e.what());
    }
    // n_threads / n_threads_batch (llama_set_n_threads) and slot_prompt_similarity (validated above,
    // [0.0, 1.0]). A value the call does not name is the one in force, from the cached common_params,
    // and the cache is kept in sync so a follow-up call reads back what was applied. The inference
    // thread applies them between two of its steps (patches/0106): llama_set_n_threads on this thread
    // raced with its llama_decode, the similarity with its slot selection. Woken first: a sleeping
    // model has no context to set, and a resume would rebuild it from the load-time params
    // (wake_server applies these values again after every later resume).
    wake_server(jctx);
    std::lock_guard<std::mutex> tuning(jctx->tuning_mutex);
    if (jctx->server.get_llama_context() == nullptr) {
        throw std::runtime_error("configureParallelInference: llama_context not available "
                                 "(model sleeping or not loaded)");
    }
    const int n = n_threads_opt.value_or(jctx->params.cpuparams.n_threads);
    const int nb = n_threads_batch_opt.value_or(jctx->params.cpuparams_batch.n_threads);
    const float similarity = slot_sim_opt.value_or(jctx->params.slot_prompt_similarity);
    // Waits for the loop while holding tuning_mutex, which the loop takes only in its wake callback
    // (apply_configured_tuning): no wake runs meanwhile, since the call holds the server awake (the
    // loop does not sleep while a call is in flight).
    jctx->server.set_runtime_tuning(n, nb, similarity);
    jctx->params.cpuparams.n_threads = n;
    jctx->params.cpuparams_batch.n_threads = nb;
    jctx->params.slot_prompt_similarity = similarity;
    jctx->configured.store(true);
}

std::string systemone(jllama_context *jctx, const std::string &body) {
    // Forwarded to upstream's route handler (b11361, #29818) rather than re-implemented: the request
    // parsing, the per-model prompt layout, the shared-prefix grouping and the answer formatting live
    // in server_decision_context, private to server_context_impl and reachable only through
    // server_routes. The handler waits for the server to leave sleep itself (create_response()), past the
    // check of the files a wake loads again (hold_awake): a model whose file was gone while it slept ended
    // the process in upstream's reload. The engine wakes it first; the call's user reference gives the wake
    // back (jllama_hold_server_awake).
    require_server(jctx, "systemone");
    wake_server(jctx);
    const std::function<bool()> should_stop = [jctx] { return jctx->closing.load(); };
    const server_http_req req{{}, {}, "/v1/systemone", "", body, {}, should_stop};
    server_http_res_ptr res;
    try {
        res = jctx->routes->post_systemone(req);
    } catch (const std::exception &e) {
        rethrow_by_type(e);
    }
    if (res->status != 200) {
        // the handler's own verdict: server_res_generator::error() sets the status from the error code
        const std::string message = route_error_message(res->data);
        if (res->status == 400) {
            throw jllama_invalid_request(message);
        }
        throw std::runtime_error(message);
    }
    // A wait cut by free() / jllama_model_interrupt: upstream's handler returns its response untouched
    // when the results are terminated, i.e. status 200 and no body -- reported as an empty answer
    // before. Checked by the answer, not by the flag alone: one that completed before the interrupt
    // is given out.
    if (res->data.empty()) {
        if (jctx->closing.load()) {
            throw jllama_interrupted("inference interrupted by close()");
        }
        throw std::runtime_error("the decision request returned no answer");
    }
    return res->data;
}

std::string json_schema_to_grammar_text(const std::string &schema_json) {
    const json schema = json::parse(schema_json);
    return json_schema_to_grammar(schema);
}

namespace {

// What an importance matrix gives the quantizer besides the importance itself: the mean activation
// of every column (.in_sum, which llama-imatrix and jllama_imatrix write) and the per-tensor statistics with their
// schema (.stats, b12669). llama.cpp's target search reads both when they are there.
struct imatrix_side_data {
    std::map<std::string, std::vector<float>> activations;
    std::map<std::string, std::vector<float>> statistics;
    std::vector<std::string> schema;
};

// The importance of every weight column, per tensor, from an imatrix file (llama-imatrix's GGUF
// format or the legacy binary one): what upstream's tools/quantize computes from the same loader
// before it calls llama_model_quantize, and with `side` the rest of what it passes. Throws when the
// file cannot be used.
std::map<std::string, std::vector<float>> load_importance_matrix(const std::string &path, int32_t &chunk_count,
                                                                 std::string &dataset,
                                                                 imatrix_side_data *side = nullptr) {
    // what the loader reads unchecked (a metadata number of another type ends the process, column means of
    // another type are read past their end): refused before it reads
    if (const std::string refusal = jllama::imatrix::file_refusal(path); !refusal.empty()) {
        throw std::runtime_error(refusal);
    }
    common_imatrix loaded;
    if (!common_imatrix_load(path, loaded)) {
        throw std::runtime_error("failed to load the importance matrix '" + path + "'");
    }
    if (!loaded.is_legacy && !loaded.has_metadata) {
        throw std::runtime_error("the importance matrix '" + path + "' lacks its imatrix.* metadata");
    }
    std::map<std::string, std::vector<float>> data;
    for (const auto &[name, entry] : loaded.entries) {
        std::vector<float> &values = data[name];
        values.resize(entry.sums.size());
        if (!loaded.is_legacy) {
            // GGUF: one count per expert (one for an ordinary tensor), the sums are divided by it
            const int64_t n_counts = static_cast<int64_t>(entry.counts.size());
            if (n_counts == 0 || entry.sums.size() % static_cast<size_t>(n_counts) != 0) {
                throw std::runtime_error("the importance matrix '" + path + "' has mismatched sums and counts for " +
                                         name);
            }
            const int64_t per_count = static_cast<int64_t>(entry.sums.size()) / n_counts;
            for (int64_t j = 0; j < n_counts; ++j) {
                const float count = static_cast<float>(entry.counts[j]);
                for (int64_t i = 0; i < per_count; ++i) {
                    values[j * per_count + i] = count > 0.0f ? entry.sums[j * per_count + i] / count : 1.0f;
                }
            }
        } else {
            // legacy: the sums were multiplied by the number of calls
            const int64_t n_call = entry.counts.empty() ? 0 : entry.counts[0];
            for (size_t i = 0; i < entry.sums.size(); ++i) {
                values[i] = n_call > 0 ? entry.sums[i] / static_cast<float>(n_call) : entry.sums[i];
            }
        }
        if (side != nullptr && !entry.activations.empty() && entry.activations.size() == entry.sums.size()) {
            // divided by the counts as the sums are (load_imatrix in upstream's tools/quantize)
            std::vector<float> &mean = side->activations[name];
            mean.resize(entry.activations.size());
            const int64_t n_counts = static_cast<int64_t>(entry.counts.size());
            const int64_t per_count = loaded.is_legacy || n_counts == 0 ? static_cast<int64_t>(mean.size())
                                                                        : static_cast<int64_t>(mean.size()) / n_counts;
            for (size_t i = 0; i < mean.size(); ++i) {
                const int64_t j = loaded.is_legacy ? 0 : static_cast<int64_t>(i) / per_count;
                const float count = entry.counts.empty() ? 0.0f : static_cast<float>(entry.counts[j]);
                mean[i] =
                    count > 0.0f ? entry.activations[i] / count : (loaded.is_legacy ? entry.activations[i] : 0.0f);
            }
        }
        if (side != nullptr && !entry.stats.empty()) {
            side->statistics[name] = entry.stats;
        }
    }
    if (side != nullptr) {
        side->schema = loaded.stats_schema;
    }
    if (data.empty()) {
        throw std::runtime_error("the importance matrix '" + path + "' holds no entries");
    }
    chunk_count = loaded.chunk_count;
    dataset = loaded.datasets.empty() ? std::string() : loaded.datasets.front();
    return data;
}

llama_model_kv_override string_override(const char *key, const std::string &value) {
    llama_model_kv_override kvo{};
    std::snprintf(kvo.key, sizeof(kvo.key), "%s", key);
    kvo.tag = LLAMA_KV_OVERRIDE_TYPE_STR;
    // val_str holds 127 bytes: a longer value is cut, and cut at a character boundary -- inside a
    // multi-byte character it wrote invalid UTF-8 into the GGUF (a file name of 43 CJK characters
    // already is one). A continuation byte is 10xxxxxx.
    size_t n = std::min(value.size(), sizeof(kvo.val_str) - 1);
    if (n < value.size()) {
        while (n > 0 && (static_cast<unsigned char>(value[n]) & 0xC0) == 0x80) {
            --n;
        }
    }
    std::memcpy(kvo.val_str, value.data(), n);
    kvo.val_str[n] = '\0';
    return kvo;
}

llama_model_kv_override int_override(const char *key, int64_t value) {
    llama_model_kv_override kvo{};
    std::snprintf(kvo.key, sizeof(kvo.key), "%s", key);
    kvo.tag = LLAMA_KV_OVERRIDE_TYPE_INT;
    kvo.val_i64 = value;
    return kvo;
}

} // namespace

namespace {

// The number of tensors llama-quant walks for the input: every tensor of the model, of all its files for a
// split one (split.tensors.count, which gguf-split writes into each file). 0 when the file cannot be read,
// which the quantization then reports itself.
int64_t quantize_tensor_count(const std::string &input_path) {
    gguf_init_params params = {true, nullptr};
    gguf_context *g = gguf_init_from_file(input_path.c_str(), params);
    if (g == nullptr) {
        return 0;
    }
    int64_t count = gguf_get_n_tensors(g);
    const int64_t key = gguf_find_key(g, "split.tensors.count");
    if (key >= 0) {
        switch (gguf_get_kv_type(g, key)) {
        case GGUF_TYPE_UINT16:
            count = gguf_get_val_u16(g, key);
            break;
        case GGUF_TYPE_INT32:
            count = gguf_get_val_i32(g, key);
            break;
        case GGUF_TYPE_UINT32:
            count = gguf_get_val_u32(g, key);
            break;
        default:
            break;
        }
    }
    gguf_free(g);
    return count;
}

// What the quantizing thread and the reporting one share (quantize_progress).
struct quantize_watch {
    std::mutex mutex;
    std::condition_variable done_cv;
    bool done = false;
    std::atomic<bool> cancel{false};
    std::atomic<int64_t> started{0};
    std::thread::id writer; // set by the quantizing thread before llama-quant starts any other
};

// llama-quant's abort callback: asked before every tensor of its writing loop, on the thread that called it,
// and throughout a target's search, on the search's own threads (one at a time) -- only the first count.
bool quantize_watch_abort(void *user_data) {
    auto *watch = static_cast<quantize_watch *>(user_data);
    if (std::this_thread::get_id() == watch->writer) {
        watch->started.fetch_add(1, std::memory_order_relaxed);
    }
    return watch->cancel.load();
}

constexpr const char *QUANTIZE_CANCELLED = "the quantization was cancelled";

// llama_model_quantize on a thread of its own while this one reports every 100 ms (quantize_progress).
// Returns llama.cpp's code and the reason it logged; throws jllama_interrupted when the report said stop.
uint32_t quantize_watched(const std::string &input_path, const std::string &write_path,
                          llama_model_quantize_params qparams, const quantize_progress &progress, std::string &reason) {
    const int64_t total = quantize_tensor_count(input_path);
    if (!progress.fn(0.0f, progress.user_data)) {
        throw jllama_interrupted(QUANTIZE_CANCELLED);
    }
    quantize_watch watch;
    qparams.abort_callback = quantize_watch_abort;
    qparams.abort_callback_data = &watch;
    uint32_t rc = 1;
    std::exception_ptr error;
    std::thread worker([&] {
        watch.writer = std::this_thread::get_id();
        try {
            const jllama::c_numeric_locale numbers; // as the calling thread has it (numeric_locale.hpp)
            load_error_scope scope(QUANTIZE_ERROR_MARKER);
            rc = llama_model_quantize(input_path.c_str(), write_path.c_str(), &qparams);
            reason = scope.suffix();
        } catch (...) {
            error = std::current_exception();
        }
        {
            std::lock_guard<std::mutex> lock(watch.mutex);
            watch.done = true;
        }
        watch.done_cv.notify_all();
    });
    {
        std::unique_lock<std::mutex> lock(watch.mutex);
        while (!watch.done) {
            watch.done_cv.wait_for(lock, std::chrono::milliseconds(100));
            if (watch.done || watch.cancel.load()) {
                continue; // no report after a false: only wait for the quantizer to stop
            }
            // started counts the tensor in work too: the report is of those before it
            const int64_t before = std::max<int64_t>(watch.started.load(std::memory_order_relaxed) - 1, 0);
            const float fraction = total > 0 ? std::min(0.99f, static_cast<float>(before) / total) : 0.0f;
            lock.unlock();
            const bool go_on = progress.fn(fraction, progress.user_data);
            lock.lock();
            if (!go_on) {
                watch.cancel.store(true);
            }
        }
    }
    worker.join();
    if (watch.cancel.load()) {
        throw jllama_interrupted(QUANTIZE_CANCELLED);
    }
    if (error) {
        std::rethrow_exception(error);
    }
    return rc;
}

void quantize_impl(const std::string &input_path, const std::string &output_path, int ftype, int nthread,
                   bool allow_requantize, const std::string &imatrix_path, const quantize_target *target,
                   const quantize_progress &progress) {
    // llama-quant opens its output with an ofstream before it reads the input: the same file truncated the
    // model it was reading (SIGBUS, the input lost). Refused as upstream's llama-quantize refuses it; an
    // importance matrix as the output would be lost the same way, after it was read.
    if (jllama::same_file(input_path, output_path)) {
        throw std::runtime_error("The output '" + output_path + "' is its input: quantize into another file");
    }
    if (jllama::same_file(imatrix_path, output_path)) {
        throw std::runtime_error("The output '" + output_path +
                                 "' is its importance matrix: quantize into another file");
    }
    // Idempotent; intentionally never paired with llama_backend_free here -- a model loaded in the
    // same process shares the backend and must not have it freed underneath it.
    llama_backend_init();
    llama_model_quantize_params qparams = llama_model_quantize_default_params();
    qparams.ftype = static_cast<llama_ftype>(ftype);
    qparams.nthread = nthread;
    qparams.allow_requantize = allow_requantize;
    if (target != nullptr) {
        qparams.target_bpw = target->bits_per_weight > 0.0 ? static_cast<float>(target->bits_per_weight) : -1.0f;
        qparams.target_size = target->size_bytes > 0 ? target->size_bytes : -1;
        // no state_file: llama.cpp then keeps no .bpw_state file of the search (a file next to the
        // working directory, under the model's name) -- a library call has no Ctrl-C to resume from
    }

    // all of them outlive the call below, which reads them through qparams
    std::map<std::string, std::vector<float>> importance;
    std::vector<llama_model_imatrix_data> imatrix;
    imatrix_side_data side;
    std::vector<llama_model_imatrix_data> activations;
    std::vector<llama_model_imatrix_data> statistics;
    std::vector<const char *> schema;
    std::vector<llama_model_kv_override> overrides;
    if (!imatrix_path.empty()) {
        int32_t chunk_count = 0;
        std::string dataset;
        importance = load_importance_matrix(imatrix_path, chunk_count, dataset, &side);
        for (const auto &[name, values] : importance) {
            imatrix.push_back({name.c_str(), values.data(), values.size()});
        }
        imatrix.push_back({nullptr, nullptr, 0}); // the terminator llama_model_quantize reads up to
        qparams.imatrix = imatrix.data();
        // the side data as upstream's llama-quantize passes it (b12669); only a target reads it
        if (!side.activations.empty()) {
            for (const auto &[name, values] : side.activations) {
                activations.push_back({name.c_str(), values.data(), values.size()});
            }
            activations.push_back({nullptr, nullptr, 0});
            qparams.activations = activations.data();
        }
        if (!side.statistics.empty()) {
            for (const auto &[name, values] : side.statistics) {
                statistics.push_back({name.c_str(), values.data(), values.size()});
            }
            statistics.push_back({nullptr, nullptr, 0});
            qparams.statistics = statistics.data();
            for (const auto &name : side.schema) {
                schema.push_back(name.c_str());
            }
            schema.push_back(nullptr);
            qparams.stats_schema = schema.data();
        }
        // The metadata upstream's llama-quantize records in the output, under the same keys -- the
        // file names, not the paths (upstream since #32000): the output is a file people publish,
        // and a path names the directories of the machine it was made on. A matrix another tool
        // wrote may carry its dataset as a path, written on any system: cut at either separator. The
        // matrix's own path is one of this machine (a backslash is part of a POSIX file name).
        const auto foreign_file_name = [](const std::string &name) {
            const size_t slash = name.find_last_of("/\\");
            return slash == std::string::npos ? name : name.substr(slash + 1);
        };
        overrides.push_back(
            string_override("quantize.imatrix.file", std::filesystem::u8path(imatrix_path).filename().u8string()));
        if (!dataset.empty()) {
            overrides.push_back(string_override("quantize.imatrix.dataset", foreign_file_name(dataset)));
        }
        overrides.push_back(int_override("quantize.imatrix.entries_count", static_cast<int64_t>(importance.size())));
        if (chunk_count > 0) { // as upstream's llama-quantize: a matrix that does not say how many it has
            overrides.push_back(int_override("quantize.imatrix.chunks_count", chunk_count));
        }
        overrides.emplace_back();
        overrides.back().key[0] = 0; // terminator
        qparams.kv_overrides = overrides.data();
    }
    // written next to the output and renamed over it once llama-quant succeeded (output_file.hpp): a
    // refusal inside its tensor loop left a half-written file, and the output may be the file of a model
    // this process has mapped
    jllama::staged_output staged(output_path);
    keep_llama_log_errors();
    uint32_t rc = 0;
    std::string reason;
    if (progress.fn == nullptr) {
        load_error_scope scope(QUANTIZE_ERROR_MARKER);
        rc = llama_model_quantize(input_path.c_str(), staged.path().c_str(), &qparams);
        reason = scope.suffix();
    } else {
        rc = quantize_watched(input_path, staged.path(), qparams, progress, reason);
    }
    if (rc == 0) {
        // a write the file system refused is no success: llama-quant's stream throws on it (exceptions on
        // failbit since llama.cpp #10902), which is the branch below
        if (progress.fn != nullptr && !progress.fn(1.0f, progress.user_data)) {
            throw jllama_interrupted(QUANTIZE_CANCELLED);
        }
        staged.commit();
    } else {
        // The hint only where it can be the cause: llama.cpp reports every failure with one code, a
        // missing input file as much as a file type that needs a matrix.
        bool needs_imatrix = false;
        switch (static_cast<llama_ftype>(ftype)) {
        case LLAMA_FTYPE_MOSTLY_IQ2_XXS:
        case LLAMA_FTYPE_MOSTLY_IQ2_XS:
        case LLAMA_FTYPE_MOSTLY_Q2_K_S:
        case LLAMA_FTYPE_MOSTLY_IQ3_XS:
        case LLAMA_FTYPE_MOSTLY_IQ3_XXS:
        case LLAMA_FTYPE_MOSTLY_IQ1_S:
        case LLAMA_FTYPE_MOSTLY_IQ2_S:
        case LLAMA_FTYPE_MOSTLY_IQ2_M:
        case LLAMA_FTYPE_MOSTLY_IQ1_M:
            needs_imatrix = true;
            break;
        default:
            break;
        }
        // llama-quant writes with exceptions on, and the stream's own message says nothing of the file
        // ("basic_ios::clear: iostream error" with libstdc++, "iostream stream error" with MSVC's, libc++'s
        // "iostream_category error"): a full disk or a file size limit (TODO DL4)
        if (reason.find("iostream") != std::string::npos) {
            throw std::runtime_error("Quantization of '" + input_path + "' could not write '" + output_path +
                                     "' (a full disk or a file size limit?)" + reason);
        }
        throw std::runtime_error(
            "Quantization of '" + input_path + "' failed" +
            (reason.empty() ? " with code " + std::to_string(rc) : reason) +
            (target != nullptr ? " (for a target, the size the tensors with a fixed type take may leave too little "
                                 "for the others; see the log)"
             : imatrix_path.empty() && needs_imatrix
                 ? " (the IQ1, IQ2, IQ3_XS, IQ3_XXS and Q2_K_S file types need an importance matrix)"
                 : ""));
    }
}

} // namespace

void quantize(const std::string &input_path, const std::string &output_path, int ftype, int nthread,
              bool allow_requantize, const std::string &imatrix_path, const quantize_progress &progress) {
    quantize_impl(input_path, output_path, ftype, nthread, allow_requantize, imatrix_path, nullptr, progress);
}

std::string quantize_target_refusal(const quantize_target &target, const std::string &imatrix_path) {
    const bool has_bpw = !(target.bits_per_weight < 0.0); // a NaN counts as given, and is refused below
    const bool has_size = target.size_bytes >= 0;
    if (has_bpw == has_size) {
        return "exactly one target is needed: bits per weight or a file size";
    }
    if (has_bpw &&
        !(std::isfinite(target.bits_per_weight) && target.bits_per_weight > 0.0 && target.bits_per_weight <= 16.0)) {
        return "the target bits per weight must be above 0 and at most 16, not " +
               std::to_string(target.bits_per_weight);
    }
    if (has_size && target.size_bytes == 0) {
        return "the target file size must be above 0 bytes";
    }
    if (imatrix_path.empty()) {
        return "a quantization to a target needs an importance matrix";
    }
    return "";
}

int quantize_target_ftype(const quantize_target &target) {
    if (target.bits_per_weight <= 0.0) {
        return LLAMA_FTYPE_MOSTLY_F16;
    }
    // upstream's get_ftype: std::map::lower_bound, the first type whose bits per weight are not below
    static const std::pair<double, llama_ftype> by_bpw[] = {
        {1.5625, LLAMA_FTYPE_MOSTLY_IQ1_S},   {1.7500, LLAMA_FTYPE_MOSTLY_IQ1_M},  {2.0625, LLAMA_FTYPE_MOSTLY_IQ2_XXS},
        {2.3125, LLAMA_FTYPE_MOSTLY_IQ2_XS},  {2.5625, LLAMA_FTYPE_MOSTLY_IQ2_S},  {2.6250, LLAMA_FTYPE_MOSTLY_Q2_K},
        {3.0625, LLAMA_FTYPE_MOSTLY_IQ3_XXS}, {3.4375, LLAMA_FTYPE_MOSTLY_Q3_K_M}, {4.2500, LLAMA_FTYPE_MOSTLY_IQ4_XS},
        {4.5000, LLAMA_FTYPE_MOSTLY_Q4_K_M},  {5.5000, LLAMA_FTYPE_MOSTLY_Q5_K_M}, {6.5625, LLAMA_FTYPE_MOSTLY_Q6_K},
        {8.5000, LLAMA_FTYPE_MOSTLY_Q8_0},    {16.0000, LLAMA_FTYPE_MOSTLY_F16},
    };
    for (const auto &[bpw, ftype] : by_bpw) {
        if (static_cast<float>(bpw) >= static_cast<float>(target.bits_per_weight)) {
            return ftype;
        }
    }
    return LLAMA_FTYPE_MOSTLY_F16;
}

void quantize_to_target(const std::string &input_path, const std::string &output_path, int nthread,
                        bool allow_requantize, const std::string &imatrix_path, const quantize_target &target,
                        const quantize_progress &progress) {
    const std::string refusal = quantize_target_refusal(target, imatrix_path);
    if (!refusal.empty()) {
        throw std::invalid_argument(refusal);
    }
    quantize_impl(input_path, output_path, quantize_target_ftype(target), nthread, allow_requantize, imatrix_path,
                  &target, progress);
}

} // namespace jllama::engine
