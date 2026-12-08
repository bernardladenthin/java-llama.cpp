# SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
#
# SPDX-License-Identifier: MIT OR Apache-2.0
#
# common_init() (common/common.cpp) does nothing but what jllama_engine.cpp's init_common_for_load() does
# itself or leaves out on purpose -- checked at configure time, on every platform, in every build. Repeated:
# common_log's prefix and timestamps, on every load. Left out: the Windows console code pages (TODO WN3) and
# llama_log_set(common_log_default_callback) (the engine installs its own logger, which forwards to it).
#
# Why: the engine does not call common_init(); it sets common_log's prefix and timestamps itself on every
# load, because common_init() also points the process-wide llama logger at common_log_default_callback, which
# took the logger that keeps a load's reason away from every load on another thread (a failed load named no
# reason in 769 of 1000 tries, measured 2026-11-27), and on Windows sets the console's code pages to UTF-8,
# which outlived the JVM (TODO WN3). A statement upstream adds to common_init() would not run at all, unseen;
# this fails the configure instead, so the engine is changed with it.

function(jllama_check_common_init root)
    set(source "${root}/common/common.cpp")
    if(NOT EXISTS "${source}")
        message(STATUS "common_init: ${source} not found, nothing to check")
        return()
    endif()
    file(READ "${source}" text)
    string(FIND "${text}" "\nvoid common_init() {\n" start)
    if(start EQUAL -1)
        message(FATAL_ERROR "common_init: no 'void common_init() {' in common/common.cpp. "
            "Read what replaced it and update init_common_for_load() in src/main/cpp/jllama_engine.cpp and "
            "llama/cmake/check-common-init.cmake.")
    endif()
    string(SUBSTRING "${text}" ${start} -1 rest)
    string(FIND "${rest}" "\n}\n" end)
    string(SUBSTRING "${rest}" 0 ${end} body)
    # compare without whitespace, so that a reformat alone does not fail the configure
    string(REGEX REPLACE "[ \t\r\n]+" "" body "${body}")
    # one bracket argument: its semicolons would split a quoted list into elements
    set(expected [[voidcommon_init(){#ifdefined(_WIN32)SetConsoleOutputCP(CP_UTF8);SetConsoleCP(CP_UTF8);#endifcommon_log_set_prefix(common_log_main(),true);common_log_set_timestamps(common_log_main(),true);llama_log_set(common_log_default_callback,NULL);]])
    if(NOT body STREQUAL expected)
        message(FATAL_ERROR
            "common_init() in common/common.cpp changed. jllama_engine.cpp's init_common_for_load() never "
            "calls it: it sets common_log's prefix and timestamps itself on every load, installs its own llama "
            "logger (the one that remembers a load's reason) and leaves the Windows console's code pages alone "
            "(TODO WN3), so a statement upstream added does not run in libjllama at all.\n"
            "  found:    ${body}\n  expected: ${expected}\n"
            "Decide for each new statement: repeat it in init_common_for_load() or leave it out on purpose "
            "(and say why there), then update the expected body here. See llama/cmake/check-common-init.cmake.")
    endif()
    message(STATUS "common_init: its body is what init_common_for_load() repeats or leaves out on purpose")
endfunction()
