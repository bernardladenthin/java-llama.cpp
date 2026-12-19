// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

#pragma once

#include <functional>
#include <string>
#include <vector>

// Declarations for the upstream server entry point (llama.cpp tools/server/server.cpp) that
// jllama's NativeServer JNI bridge (native_server.cpp) calls to run the full llama.cpp HTTP
// server — WebUI included — inside libjllama, with no separate llama-server executable.
//
//  - llama_server: upstream's renamed main (b9859 already exposes `int llama_server(int, char**)`
//    as a non-static, externally linkable function). Runs the server and blocks until shutdown,
//    returning its process-style exit code (0 = clean).
//  - llama_server_set_embedded / llama_server_request_shutdown: added by
//    patches/0006-server-embed-native-server-jni.patch so the server can run embedded in the JVM
//    (does not install process-wide signal handlers, and leaves the host's log and backend alone
//    when it stops) and can be stopped out-of-band (the SIGTERM
//    path) since its server_context is local to llama_server(). Safe to call from any thread at
//    any time, including before the server started and after it returned (a no-op then): the
//    handler it invokes is guarded by a mutex and cleared before the locals it captures are gone.

//  - llama_server_attach: added by patches/0007-server-attach-http-frontend.patch. Attaches the
//    upstream HTTP frontend (route table + WebUI + resumable streaming) to an ALREADY-LOADED
//    server_context owned by a LlamaModel — no second model load, no start_loop; the LlamaModel's
//    worker keeps driving the context and the HTTP routes post tasks to its queue. Blocks until
//    llama_server_request_shutdown() (shared shutdown path with llama_server, so the
//    single-instance-per-process rule covers both entry points).

struct server_context;
struct server_routes;
struct common_params;

int llama_server(int argc, char **argv);
// llama_server() over params the caller parsed from argv already (patches/0006): one parse, so a file
// option such as --api-key-file is read once; argv is still what router mode hands its workers
int llama_server_parsed(common_params &params, int argc, char **argv);
int llama_server_attach(int argc, char **argv, server_context &ctx_server, server_routes &routes);
// llama_server_attach() over params the caller parsed already (patches/0007)
int llama_server_attach_parsed(common_params &params, server_context &ctx_server, server_routes &routes);
void llama_server_set_embedded(bool embedded);
void llama_server_request_shutdown();
// Called with the listening addresses once the HTTP server of llama_server() / llama_server_attach() listens
// (patches/0075); null clears it. One server per process; the engine clears it on the server's thread before
// that thread gives the server slot up.
void llama_server_set_listening_callback(std::function<void(const std::vector<std::string> &)> callback);
// The command router mode spawns its model workers with, each token as it is; empty clears it
// (patches/0008). Kept under a lock, not in the environment.
void llama_server_set_worker_command(std::vector<std::string> tokens);
std::vector<std::string> llama_server_worker_command();
