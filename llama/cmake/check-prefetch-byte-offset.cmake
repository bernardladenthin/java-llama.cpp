# SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
#
# SPDX-License-Identifier: MIT OR Apache-2.0
#
# Every _mm_prefetch call of ggml's x86 quants.c takes its address from ggml_prefetch_at() -- checked
# at configure time, on every platform, in every build.
#
# Why a check of its own and not only src/test/cpp/test_prefetch.cpp: that test includes the header
# patches/0017 adds (prefetch.h) and holds its arithmetic, but it cannot see the call sites. Since
# b12525 upstream's own form of the four calls, `_mm_prefetch((const char *) (&x[ib] + sizeof(...)))`,
# compiles everywhere -- the cast around the whole expression silences clang 22 and keeps an address
# 18x/34x too far, because sizeof() is added in elements. A refresh of 0017 that kept the header and
# lost the quants.c hunks would therefore pass the test, the build and check-patches.py, and ship the
# wrong address again. This reads the patched file instead.

# The x86 kernels hold exactly this many _mm_prefetch calls (b11639 to b13019: the four of
# ggml_vec_dot_q4_0_q8_0's SSSE3 branch). A tree with fewer -- quants.c moved or renamed, the calls gone --
# passed this check without looking at anything until 2026-12-06 (TODO CM5); a tree with more holds a call
# 0017 does not know. Either way the drop-check in 0017's header is due.
set(JLLAMA_PREFETCH_EXPECTED_CALLS 4)

function(jllama_check_prefetch_byte_offset root)
    set(dir "${root}/ggml/src/ggml-cpu/arch/x86")
    set(quants "${dir}/quants.c")
    if(NOT EXISTS "${quants}")
        message(FATAL_ERROR
            "prefetch byte offset: ${quants} not found. The four _mm_prefetch calls patches/0017 routes through "
            "ggml_prefetch_at() are in that file; find where upstream moved them and point this check there. "
            "See llama/cmake/check-prefetch-byte-offset.cmake.")
    endif()
    # every source of the x86 kernels: a call is a call wherever it is. Not the headers -- 0017's
    # prefetch.h names the intrinsic in its comments and calls it nowhere.
    file(GLOB sources "${dir}/*.c" "${dir}/*.cpp")
    list(SORT sources)
    set(n_calls 0)
    set(offenders "")
    foreach(source IN LISTS sources)
        file(READ "${source}" text)
        # `_mm_prefetch (` is the same call as `_mm_prefetch(`
        string(REGEX MATCHALL "_mm_prefetch[ \t]*\\([^;]*" calls "${text}")
        file(RELATIVE_PATH shown "${root}" "${source}")
        foreach(call IN LISTS calls)
            math(EXPR n_calls "${n_calls} + 1")
            if(NOT call MATCHES "^_mm_prefetch[ \t]*\\([ \t]*ggml_prefetch_at[ \t]*\\(")
                list(APPEND offenders "${shown}: ${call}")
            endif()
        endforeach()
    endforeach()
    if(offenders)
        string(REPLACE ";" "\n  - " shown "${offenders}")
        message(FATAL_ERROR
            "_mm_prefetch in ggml/src/ggml-cpu/arch/x86 without ggml_prefetch_at():\n  - ${shown}\n"
            "&x[ib] + sizeof(block) adds sizeof() elements, not bytes; ggml_prefetch_at() (patches/0017) "
            "casts to a byte pointer first. Check whether 0017's quants.c hunks still apply -- the drop-check "
            "in its header says when upstream's own form would make the patch unnecessary. "
            "See llama/cmake/check-prefetch-byte-offset.cmake.")
    endif()
    if(NOT n_calls EQUAL JLLAMA_PREFETCH_EXPECTED_CALLS)
        message(FATAL_ERROR
            "prefetch byte offset: ${n_calls} _mm_prefetch call(s) in ggml/src/ggml-cpu/arch/x86, expected "
            "${JLLAMA_PREFETCH_EXPECTED_CALLS}. Upstream moved, removed or added prefetches: read them, run "
            "0017's drop-check and set JLLAMA_PREFETCH_EXPECTED_CALLS to what the patched tree holds. "
            "See llama/cmake/check-prefetch-byte-offset.cmake.")
    endif()
    message(STATUS "prefetch byte offset: ${n_calls} _mm_prefetch call(s) in ggml/src/ggml-cpu/arch/x86, "
                   "all through ggml_prefetch_at()")
endfunction()
