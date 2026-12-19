// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
//
// A llama-server over the C API (jllama_api.h), in C: the worker program a host hands a router with
// jllama_server_set_worker_argv, which NativeServer.main is for a JVM. The router spawns it for each of
// its roles -- a model to download, the memory a model needs, a model to serve -- with llama-server's
// arguments and the role in its environment; it runs the server until the role is done and exits with the
// role's exit code. test_c_api.cpp runs a router over it (JLLAMA_SERVER_MAIN), so the roles that run in a
// process of their own are tested as a router runs them.
//
#define _POSIX_C_SOURCE 200809L

#include "jllama_api.h"

#include <stdio.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <time.h>
#endif

static void pause_briefly(void) {
#ifdef _WIN32
    Sleep(20);
#else
    const struct timespec interval = {0, 20 * 1000 * 1000};
    nanosleep(&interval, NULL);
#endif
}

int main(int argc, char **argv) {
    jllama_server *server = NULL;
    if (jllama_server_start(argc, (const char *const *)argv, &server) != JLLAMA_STATUS_OK) {
        fprintf(stderr, "jllama_server_main: %s\n", jllama_last_error());
        return 1;
    }
    while (jllama_server_is_running(server)) {
        pause_briefly();
    }
    const int code = jllama_server_exit_code(server);
    jllama_server_stop(server);
    return code;
}
