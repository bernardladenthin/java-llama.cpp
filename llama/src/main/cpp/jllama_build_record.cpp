// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

// jllama_build_record() (jllama_api.h): the record cmake/jllama-build-info.cmake writes as jllama-build.txt,
// compiled into the library. A translation unit of its own: the record names this repository's commit, so it
// changes with every commit, and no other code is compiled again for it.

#include "jllama_api.h"
#include "jllama_build_record.h"

extern "C" const char *jllama_build_record(void) { return JLLAMA_BUILD_RECORD; }
