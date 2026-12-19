// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

// Upstream server headers first (include order rule, see CLAUDE.md): they provide server_context
// for jllama_context, whose server the attach path drives.
#include "server-context.h"
#include "server-queue.h"
#include "server-task.h"
#include "server-common.h"
#include "server-chat.h"
#include "native_server_engine.hpp"
#include "argv_options.hpp"
#include "jllama_engine.hpp"
#include "native_server_bridge.h"
#include "rpc_support.hpp"
#include "server-stream.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <stdexcept>

namespace jllama::server_engine {

namespace {

// Points srv->argv into srv->args. Called once, after the last change to srv->args: the pointers
// reference the std::string storage, which is never mutated afterwards.
void bind_argv(native_server *srv) {
    srv->argv.clear();
    srv->argv.reserve(srv->args.size());
    for (auto &arg : srv->args) {
        srv->argv.push_back(const_cast<char *>(arg.c_str()));
    }
}

// The embedded server that runs, if any. llama.cpp keeps the shutdown state of an embedded server in
// globals (patches/0006, 0007): a second server replaced the first one's shutdown handler, so the
// first one's stop() signalled the second, and its own loop then waited for a server that never ended.
// One server at a time, as the C API documents and NativeServer enforces: a start while another runs
// is refused, and a server that returned (stopped, or failed to start its model) gives the slot back.
std::atomic<native_server *> g_live_server{nullptr};

// Claims the slot for `srv`, or throws; given back by the destructor unless handed to the worker.
class live_server_claim {
  public:
    explicit live_server_claim(native_server *srv) : srv_(srv) {
        native_server *expected = nullptr;
        if (!g_live_server.compare_exchange_strong(expected, srv)) {
            throw std::runtime_error("an embedded server is already running in this process; stop it before "
                                     "starting another one (llama.cpp keeps an embedded server's state in globals)");
        }
    }
    live_server_claim(const live_server_claim &) = delete;
    live_server_claim &operator=(const live_server_claim &) = delete;
    ~live_server_claim() {
        if (!handed_) {
            release(srv_);
        }
    }
    void hand_to_worker() { handed_ = true; }
    static void release(native_server *srv) {
        native_server *expected = srv;
        g_live_server.compare_exchange_strong(expected, nullptr);
    }

  private:
    native_server *srv_;
    bool handed_ = false;
};

// Whether a starting server listens (patches/0075) or its role function returned first -- a port it
// could not bind. The start waits for one of the two: it returned OK before the worker had bound anything,
// and a server whose port another program held had ended a moment later (TODO N4).
struct listen_wait {
    std::mutex mutex;
    std::condition_variable changed;
    bool listening = false;
    bool ended = false;
    std::vector<std::string> addresses;

    void listened(const std::vector<std::string> &where) {
        std::lock_guard<std::mutex> lock(mutex);
        listening = true;
        addresses = where;
        changed.notify_all();
    }
    void end() {
        std::lock_guard<std::mutex> lock(mutex);
        ended = true;
        changed.notify_all();
    }
    // true when the server listens
    bool wait() {
        std::unique_lock<std::mutex> lock(mutex);
        changed.wait(lock, [this]() { return listening || ended; });
        return listening;
    }
};

// set_listened_hook_for_testing(): run by the server's thread after it reported that it listens.
std::atomic<void (*)()> g_listened_hook{nullptr};
// set_started_hook_for_testing(): run by the starting thread once the server listens or ended (or, for a role that
// never listens, once its thread runs), before the start returns.
std::atomic<void (*)(const native_server *)> g_started_hook{nullptr};
// set_worker_begin_hook_for_testing(): run by the server's thread before its role function.
std::atomic<void (*)()> g_worker_begin_hook{nullptr};

// The server listens: the start succeeds, so what its log file took over stays taken (confirm_log_file) -- confirmed
// here, on the server's thread, before the role function goes on: confirmed by the starting thread after the wait,
// a server that ended right after it listened (a model that does not load) released its hold first, and the old file
// was given back or not depending on which thread came first (the review of 5db82e2b).
std::shared_ptr<listen_wait> expect_listening(std::uint64_t log_file) {
    auto wait = std::make_shared<listen_wait>();
    llama_server_set_listening_callback([wait, log_file](const std::vector<std::string> &addresses) {
        jllama::engine::confirm_log_file_of_server(log_file);
        wait->listened(addresses);
        if (auto hook = g_listened_hook.load()) {
            hook();
        }
    });
    return wait;
}

// After the worker started: returns once the server listens; otherwise joins the worker (its role function
// returned already) and throws with the address it could not listen on.
// Runs the server on its thread. An exception that escapes llama_server would end the process there
// (std::terminate): upstream throws past its role functions -- a route of the Vertex AI compat that is taken or
// that the HTTP library cannot compile, an AIP_HTTP_PORT that is no port (patches/0105), for some. It is the
// server's failure instead, exit code 1: logged, and named by the start that waits for the server when it comes
// before the server listens.
template <typename Run> int run_catching(native_server *srv, Run run) {
    try {
        return run();
    } catch (const std::exception &e) {
        srv->failure = e.what();
    } catch (...) {
        srv->failure = "an exception of an unknown type";
    }
    SRV_ERR("the server ended on an exception: %s\n", srv->failure.c_str());
    // as the server's own failures after it started the stream session GC do (the attach's)
    server_stream_session_manager_stop();
    return 1;
}

void await_listening(native_server *srv, listen_wait &wait) {
    const bool listening = wait.wait();
    if (auto hook = g_started_hook.load()) {
        hook(srv);
    }
    // the listening callback is cleared by the server's thread before it gives the server's slot up: cleared here,
    // after a server that ended had given the slot up, it was the callback another start had installed meanwhile,
    // which then never learnt that its server listens and waited for ever (the review of 264d9c88)
    if (listening) {
        std::lock_guard<std::mutex> lock(wait.mutex);
        srv->addresses = wait.addresses;
        return;
    }
    if (srv->worker.joinable()) {
        srv->worker.join();
    }
    if (!srv->failure.empty()) {
        throw std::runtime_error("the server could not start: " + srv->failure);
    }
    // with AIP_MODE=PREDICTION (Vertex AI) the server listens on AIP_HTTP_PORT instead of --port
    const char *aip_mode = std::getenv("AIP_MODE");
    const char *aip_port = std::getenv("AIP_HTTP_PORT");
    const bool vertex = aip_mode != nullptr && std::string(aip_mode) == "PREDICTION";
    const std::string port = vertex ? (aip_port != nullptr && aip_port[0] != '\0' ? std::string(aip_port) : "8080")
                                    : std::to_string(srv->params->port);
    std::string hosts;
    for (const std::string &host : srv->params->hostnames) {
        hosts += (hosts.empty() ? "" : ", ") + host + ":" + port;
    }
    throw std::runtime_error("the server could not listen on " + hosts + " (exit code " +
                             std::to_string(srv->exit_code.load()) +
                             "): another program may hold the port, or the host is no address of this machine");
}

// A router's download and measure workers never listen: server_run_download and server_run_measure report to
// the router on stdout and return. The role is what llama_server() reads (server_role_detect): a process a router
// spawned (LLAMA_SERVER_ROUTER_PORT) in the role LLAMA_SERVER_CHILD_ROLE names.
// The hold a start has on its log file until the server's thread takes it over (and gives it up when it returns): a
// start that throws before -- the argv's storage, the wait, the thread that cannot be created -- gives it back, as a
// failed start does (an exception there left a holder nobody released).
struct server_log_file_hold {
    std::uint64_t owner = 0;
    bool handed = false;
    server_log_file_hold(const server_log_file_hold &) = delete;
    server_log_file_hold &operator=(const server_log_file_hold &) = delete;
    explicit server_log_file_hold(std::uint64_t holder) : owner(holder) {}
    ~server_log_file_hold() {
        if (!handed) {
            jllama::engine::release_log_file_of_server(owner);
        }
    }
};

bool role_listens() {
    if (std::getenv(SERVER_ENV_ROUTER_PORT) == nullptr) {
        return true;
    }
    const char *role = std::getenv(SERVER_ENV_CHILD_ROLE);
    const server_role_type type = server_role_type_from_str(role != nullptr ? role : "");
    return type != SERVER_ROLE_DOWNLOAD && type != SERVER_ROLE_MEASURE;
}

} // namespace

native_server *start(const std::vector<std::string> &argv_in) {
    std::vector<std::string> argv = argv_in;
    // before anything connects, opens or parses: the parse would end the process for these -- unless the host runs
    // the server as its command line (NativeServer.main), where they print their answer and end it as llama-server's do
    const bool command_line = jllama::take_command_line_marker(argv);
    const std::string ending = jllama::process_ending_option_refusal(argv);
    if (!command_line && !ending.empty()) {
        throw std::runtime_error("Failed to parse server parameters: " + ending);
    }
    std::unique_ptr<native_server> owned(new native_server());
    live_server_claim claim(owned.get());
    // Same RPC preparation as a model load (rpc_support.hpp): an unreachable `--rpc` server fails
    // here with a clear message (std::invalid_argument), and RPC devices another model registered
    // in this process stay out of this server's model.
    (void)jllama::rpc::register_requested_servers(argv);
    owned->args = argv;
    // The argv is parsed here, once, and the worker runs on these params (llama_server_parsed): a
    // refused argv, or a batch llama.cpp would abort the process on, fails this call -- before the
    // argv's log file is opened. A --log-file is opened here too; the server holds the file until it
    // returns, then gives up its hold (the last holder closes the file; a start that fails gives a file it took
    // over back to its holders).
    owned->params = std::make_shared<common_params>();
    // puts the log back when the start fails, also after the parse: a server that does not listen
    jllama::engine::log_start_scope log_scope(true);
    const std::uint64_t log_file = jllama::engine::prepare_server_argv(owned->args, *owned->params, false, log_scope);
    server_log_file_hold hold(log_file);
    bind_argv(owned.get());

    // Embedded mode: no process signal handlers, the host's log and backend left alone (patches/0006,
    // 0053); the worker runs on the parameters parsed above, so the argv is parsed once.
    llama_server_set_embedded(true);
    native_server *srv = owned.get();
    // a worker in a role that never listens is started and left to its role: jllama_server_exit_code is its result
    const std::shared_ptr<listen_wait> wait = role_listens() ? expect_listening(log_file) : nullptr;
    try {
        srv->worker = std::thread([srv, log_file, wait]() {
            if (auto hook = g_worker_begin_hook.load()) {
                hook();
            }
            if (!wait) {
                // a role that never listens has started: it succeeded -- confirmed here, before the role can end and
                // give its hold up, as a server that listens confirms in its callback (the review of 264d9c88)
                jllama::engine::confirm_log_file_of_server(log_file);
            }
            srv->exit_code = run_catching(srv, [srv]() {
                return llama_server_parsed(*srv->params, static_cast<int>(srv->argv.size()), srv->argv.data());
            });
            if (wait) {
                llama_server_set_listening_callback(nullptr);
                wait->end();
            }
            jllama::engine::release_log_file_of_server(log_file);
            srv->finished.store(true);
            live_server_claim::release(srv);
        });
    } catch (...) {
        if (wait) {
            llama_server_set_listening_callback(nullptr);
        }
        throw;
    }
    hold.handed = true;
    claim.hand_to_worker();
    if (wait) {
        await_listening(srv, *wait); // a server that did not listen has returned: `owned` deletes it
    } else if (auto hook = g_started_hook.load()) {
        hook(srv);
    }
    log_scope.hand_over();
    return owned.release();
}

native_server *start_attached(jllama_context *jctx, const std::vector<std::string> &argv) {
    // Contract of the attach path: llama_server_attach drives the HTTP frontend on a NEW worker
    // thread but must NOT start a second task-processing loop on the shared server_context -- the
    // model's own worker already runs start_loop(). Likewise, stop()'s llama_server_request_shutdown()
    // terminates only the HTTP frontend, not the attached model's worker, so the model remains
    // usable after the server closes. The routes are the model's own (jllama_context::routes, built
    // before its load as upstream does), never a second server_routes: its constructor registers a
    // sleeping-state callback on the model's task queue, which has no unregister, so a server_routes
    // that died with the attach left a callback into freed memory that the model's next idle sleep
    // ran. Consequently the endpoint toggles and every other route-level setting come from the
    // model's parameters; the attach argv configures the HTTP side.
    if (!jctx->routes) {
        throw std::runtime_error("a vocab-only model has no server context to attach to");
    }
    if (jctx->closing.load()) {
        // the server would hold a user reference the free() that follows the interrupt waits for
        throw jllama_interrupted("the model was interrupted (jllama_model_interrupt): no server attaches to it");
    }
    const std::string ending = jllama::process_ending_option_refusal(argv);
    if (!ending.empty()) {
        throw std::runtime_error("Failed to parse server parameters: " + ending);
    }
    std::unique_ptr<native_server> owned(new native_server());
    live_server_claim claim(owned.get());
    // The parse below sees the argv without its --rpc pairs, so their servers are registered (and an
    // unreachable one refused) here, before it takes the log lock -- as for start().
    (void)jllama::rpc::register_requested_servers(argv);
    owned->args = argv;
    owned->params = std::make_shared<common_params>();
    jllama::engine::log_start_scope log_scope(false);
    const std::uint64_t log_file = jllama::engine::prepare_server_argv(owned->args, *owned->params, true, log_scope);
    server_log_file_hold hold(log_file);
    bind_argv(owned.get());

    // The attach entry always parses the forwarded argv; set the embedded flag anyway so any shared
    // embedded-mode behaviour in server.cpp stays consistent with start().
    llama_server_set_embedded(true);
    server_context *ctx_server = &jctx->server;
    server_routes *routes = jctx->routes.get();
    native_server *srv = owned.get();
    // The user reference held for the worker's lifetime: the model's free() waits for users == 0,
    // so a model is never freed under a running attach (close the server before the model). Taken
    // last: a start that fails before the worker runs gives it and the log file back.
    jllama_context *held = acquire_jllama_context(jctx);
    if (jctx->closing.load()) {
        // an interrupt between the check above and the reference: give it back, as a failed start does
        release_jllama_context_impl(held);
        throw jllama_interrupted("the model was interrupted (jllama_model_interrupt): no server attaches to it");
    }
    const std::shared_ptr<listen_wait> wait = expect_listening(log_file);
    try {
        srv->worker = std::thread([srv, ctx_server, routes, held, log_file, wait]() {
            if (auto hook = g_worker_begin_hook.load()) {
                hook();
            }
            srv->exit_code = run_catching(srv, [srv, ctx_server, routes]() {
                return llama_server_attach_parsed(*srv->params, *ctx_server, *routes);
            });
            llama_server_set_listening_callback(nullptr);
            wait->end();
            jllama::engine::release_log_file_of_server(log_file);
            srv->finished.store(true);
            live_server_claim::release(srv);
            release_jllama_context_impl(held);
        });
    } catch (...) {
        llama_server_set_listening_callback(nullptr);
        release_jllama_context_impl(held);
        throw;
    }
    hold.handed = true;
    claim.hand_to_worker();
    await_listening(srv, *wait);
    log_scope.hand_over();
    return owned.release();
}

void stop(native_server *srv) {
    if (srv == nullptr) {
        return;
    }
    // Signal shutdown, retrying until the worker actually returns: a stop issued before the server
    // finished starting (shutdown_handler not yet installed by llama_server) would otherwise be
    // lost. Once the handler is installed the first signal takes effect; if the model failed to
    // load, llama_server has already returned and `finished` is set.
    while (!srv->finished.load()) {
        llama_server_request_shutdown();
        if (srv->finished.load()) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (srv->worker.joinable()) {
        srv->worker.join();
    }
    delete srv;
}

bool running(const native_server *srv) { return srv != nullptr && !srv->finished.load(); }

std::vector<std::string> listening_addresses(const native_server *srv) {
    return srv != nullptr ? srv->addresses : std::vector<std::string>();
}

int returned_code(const native_server *srv) {
    // the worker stores the code before it sets `finished`
    return srv != nullptr && srv->finished.load() ? srv->exit_code.load() : -1;
}

void set_worker_command(std::vector<std::string> tokens) { llama_server_set_worker_command(std::move(tokens)); }

void set_listened_hook_for_testing(void (*hook)()) { g_listened_hook.store(hook); }

void set_started_hook_for_testing(void (*hook)(const native_server *)) { g_started_hook.store(hook); }

void set_worker_begin_hook_for_testing(void (*hook)()) { g_worker_begin_hook.store(hook); }

} // namespace jllama::server_engine
