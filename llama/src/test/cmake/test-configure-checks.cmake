# SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# The configure-time checks of llama/cmake/ over trees written here, each with the outcome it must have:
#   cmake -DCHECKS=<llama/cmake> -DWORK=<scratch dir> -P test-configure-checks.cmake
# Registered as the ctest `configure_checks` (BUILD_TESTING). A check that passes a tree it should refuse
# guards nothing: a missing file, a file without the calls it looks for and a spelling its pattern does not
# know all passed the prefetch check before 2026-12-06 (TODO CM5), and the aligned-free check let the AMX
# buffer's free(buffer->context) through as soon as the file called ggml_aligned_free anywhere (TODO CM6).

cmake_minimum_required(VERSION 3.22)

set(RUNNER "${CMAKE_CURRENT_LIST_DIR}/run-configure-check.cmake")
set(failures 0)

# Every git of these cases -- the throwaway repositories and the applier they run -- reads no global or system
# configuration: a commit.gpgsign, a core.hooksPath or a hook there failed the throwaway commits, or signed them
# with the developer's key (the review of 2026-12-08). The commits name their author themselves.
file(MAKE_DIRECTORY "${WORK}")
file(WRITE "${WORK}/empty-gitconfig" "")
set(ENV{GIT_CONFIG_GLOBAL} "${WORK}/empty-gitconfig")
set(ENV{GIT_CONFIG_NOSYSTEM} 1)

# a tree below WORK/<name>: pairs of a path relative to the tree and the name of the variable holding its
# text (a C source holds semicolons, which a list argument would split)
function(write_tree name)
    set(root "${WORK}/${name}")
    file(REMOVE_RECURSE "${root}")
    file(MAKE_DIRECTORY "${root}")
    set(args ${ARGN})
    list(LENGTH args n)
    set(i 0)
    while(i LESS n)
        list(GET args ${i} path)
        math(EXPR j "${i} + 1")
        list(GET args ${j} var)
        file(WRITE "${root}/${path}" "${${var}}")
        math(EXPR i "${i} + 2")
    endwhile()
endfunction()

# expect(<name> <check file> <function> PASS|FAIL <text the output must hold> [-D<var>=<value>...]);
# the output is left in EXPECT_OUTPUT
function(expect name check func outcome needle)
    execute_process(
        COMMAND "${CMAKE_COMMAND}" "-DCHECK=${CHECKS}/${check}" "-DFUNC=${func}" "-DROOT=${WORK}/${name}" ${ARGN}
                -P "${RUNNER}"
        RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err)
    set(all "${out}${err}")
    set(EXPECT_OUTPUT "${all}" PARENT_SCOPE)
    set(ok TRUE)
    if(outcome STREQUAL "PASS" AND NOT rc EQUAL 0)
        set(ok FALSE)
    elseif(outcome STREQUAL "FAIL" AND rc EQUAL 0)
        set(ok FALSE)
    endif()
    string(FIND "${all}" "${needle}" at)
    if(at EQUAL -1)
        set(ok FALSE)
    endif()
    if(ok)
        message(STATUS "ok   ${name}: ${outcome}")
    else()
        message(STATUS "FAIL ${name}: expected ${outcome} with \"${needle}\", exit code ${rc}:\n${all}")
        math(EXPR f "${failures} + 1")
        set(failures ${f} PARENT_SCOPE)
    endif()
endfunction()

# --- prefetch byte offset (patches/0017) -------------------------------------------------------------------
set(QUANTS "ggml/src/ggml-cpu/arch/x86/quants.c")
set(HELPER "ggml/src/ggml-cpu/arch/x86/prefetch.h")
set(GOOD_CALLS
    "        _mm_prefetch(ggml_prefetch_at(&x[ib], sizeof(block_q4_0)), _MM_HINT_T0);
        _mm_prefetch(ggml_prefetch_at(&y[ib], sizeof(block_q8_0)), _MM_HINT_T0);
        _mm_prefetch(ggml_prefetch_at(&x[ib], 2 * sizeof(block_q4_0)), _MM_HINT_T0);
        _mm_prefetch(ggml_prefetch_at(&y[ib], 2 * sizeof(block_q8_0)), _MM_HINT_T0);
")
# the helper's header names the intrinsic in a comment, which is no call
set(HELPER_TEXT "// MSVC declares the intrinsic as `void _mm_prefetch(char const *, int)`\n")

write_tree(prefetch_good "${QUANTS}" GOOD_CALLS "${HELPER}" HELPER_TEXT)
expect(prefetch_good check-prefetch-byte-offset.cmake jllama_check_prefetch_byte_offset PASS
       "4 _mm_prefetch call(s)")

write_tree(prefetch_missing "${HELPER}" HELPER_TEXT)
expect(prefetch_missing check-prefetch-byte-offset.cmake jllama_check_prefetch_byte_offset FAIL "quants.c")

set(NO_CALLS "// no prefetch here\n")
write_tree(prefetch_none "${QUANTS}" NO_CALLS)
expect(prefetch_none check-prefetch-byte-offset.cmake jllama_check_prefetch_byte_offset FAIL "expected 4")

set(THREE_CALLS
    "        _mm_prefetch(ggml_prefetch_at(&x[ib], sizeof(block_q4_0)), _MM_HINT_T0);
        _mm_prefetch(ggml_prefetch_at(&y[ib], sizeof(block_q8_0)), _MM_HINT_T0);
        _mm_prefetch(ggml_prefetch_at(&x[ib], 2 * sizeof(block_q4_0)), _MM_HINT_T0);
")
write_tree(prefetch_three "${QUANTS}" THREE_CALLS)
expect(prefetch_three check-prefetch-byte-offset.cmake jllama_check_prefetch_byte_offset FAIL "expected 4")

# a space before the parenthesis is the same call
set(SPACED_CALLS
    "        _mm_prefetch(ggml_prefetch_at(&x[ib], sizeof(block_q4_0)), _MM_HINT_T0);
        _mm_prefetch(ggml_prefetch_at(&y[ib], sizeof(block_q8_0)), _MM_HINT_T0);
        _mm_prefetch(ggml_prefetch_at(&x[ib], 2 * sizeof(block_q4_0)), _MM_HINT_T0);
        _mm_prefetch ((const char *) (&y[ib] + 2 * sizeof(block_q8_0)), _MM_HINT_T0);
")
write_tree(prefetch_spaced "${QUANTS}" SPACED_CALLS)
expect(prefetch_spaced check-prefetch-byte-offset.cmake jllama_check_prefetch_byte_offset FAIL
       "without ggml_prefetch_at")

# so is a helper call with spaces
set(SPACED_HELPER_CALLS
    "        _mm_prefetch(ggml_prefetch_at(&x[ib], sizeof(block_q4_0)), _MM_HINT_T0);
        _mm_prefetch(ggml_prefetch_at(&y[ib], sizeof(block_q8_0)), _MM_HINT_T0);
        _mm_prefetch(ggml_prefetch_at(&x[ib], 2 * sizeof(block_q4_0)), _MM_HINT_T0);
        _mm_prefetch ( ggml_prefetch_at (&y[ib], 2 * sizeof(block_q8_0)), _MM_HINT_T0);
")
write_tree(prefetch_spaced_helper "${QUANTS}" SPACED_HELPER_CALLS)
expect(prefetch_spaced_helper check-prefetch-byte-offset.cmake jllama_check_prefetch_byte_offset PASS
       "4 _mm_prefetch call(s)")

# a call in another source of the x86 kernels counts too
set(BARE_CALL "    _mm_prefetch((const char *) (&b[i] + sizeof(block_q4_0)), _MM_HINT_T0);\n")
write_tree(prefetch_elsewhere "${QUANTS}" GOOD_CALLS "${HELPER}" HELPER_TEXT
    "ggml/src/ggml-cpu/arch/x86/repack.cpp" BARE_CALL)
expect(prefetch_elsewhere check-prefetch-byte-offset.cmake jllama_check_prefetch_byte_offset FAIL "repack.cpp")

# --- aligned-free pairing (llama.cpp #34909) -------------------------------------------------------------------
set(PAIRED "void *p = ggml_aligned_malloc(64);\nggml_aligned_free(p, 64);\n")
# another allocator's free of a buffer context is no concern of the check
set(HBW "hbw_free(buffer->context);\n")
set(FOUR
    "ggml/src/ggml.c" PAIRED
    "ggml/src/ggml-impl.h" PAIRED
    "ggml/src/ggml-backend.cpp" PAIRED
    "ggml/src/ggml-cpu/ggml-cpu.c" PAIRED
    "ggml/src/ggml-cpu/hbm.cpp" HBW)

write_tree(aligned_good ${FOUR})
expect(aligned_good check-aligned-free-pairing.cmake jllama_check_aligned_free_pairing PASS "all paired")

set(UNPAIRED "void *d = ggml_aligned_malloc(size);\nfree(buffer->context);\n")
write_tree(aligned_unpaired ${FOUR} "ggml/src/ggml-cpu/amx/amx.cpp" UNPAIRED)
expect(aligned_unpaired check-aligned-free-pairing.cmake jllama_check_aligned_free_pairing FAIL "amx.cpp")

# the AMX shape with ggml_aligned_free elsewhere in the file
set(AMX_SHAPE
    "void *d = ggml_aligned_malloc(size);\nstatic void f(ggml_backend_buffer_t buffer) {\n    free(buffer->context);\n}\nggml_aligned_free(q, size);\n")
write_tree(aligned_amx ${FOUR} "ggml/src/ggml-cpu/amx/amx.cpp" AMX_SHAPE)
expect(aligned_amx check-aligned-free-pairing.cmake jllama_check_aligned_free_pairing FAIL "amx.cpp")

write_tree(aligned_few "ggml/src/ggml.c" PAIRED "ggml/src/ggml-backend.cpp" PAIRED)
expect(aligned_few check-aligned-free-pairing.cmake jllama_check_aligned_free_pairing FAIL "at least 4")

# --- backward ops (patches/0044) ---------------------------------------------------------------------------
# ggml_compute_backward with twenty ops and the asserts inside their cases, and the walk's lists of 0044
set(OPS "")
set(CASES "")
foreach(i RANGE 0 19)
    list(APPEND OPS "GGML_OP_X${i}")
    string(APPEND CASES "        case GGML_OP_X${i}: {\n            GGML_ASSERT(ggml_are_same_shape(src0, src1)) /* ${i} */;\n        } break;\n")
endforeach()
set(EXPAND
    "void ggml_build_backward_expand(struct ggml_context * ctx, struct ggml_cgraph * cgraph) {\n    GGML_ASSERT(cgraph->n_nodes > 0);\n}\n")
set(GGML_C
    "${EXPAND}static void ggml_compute_backward(struct ggml_context * ctx, struct ggml_cgraph * cgraph, int i) {\n    switch (tensor->op) {\n${CASES}        default: GGML_ABORT(\"unsupported\");\n    }\n}\n")
set(CONTEXT_CPP "")
foreach(op IN LISTS OPS)
    string(APPEND CONTEXT_CPP "        case ${op}:\n")
endforeach()
set(CONTEXT_CPP
    "// jllama-backward-ops-begin\n${CONTEXT_CPP}// jllama-backward-ops-end\n// jllama-backward-unary-ops-begin\n// jllama-backward-unary-ops-end\n// jllama-backward-glu-ops-begin\n// jllama-backward-glu-ops-end\n")

# the asserts of a tree whose hash the check does not know: its walk mirrors asserts nobody compared it with
write_tree(backward_changed "ggml/src/ggml.c" GGML_C "src/llama-context.cpp" CONTEXT_CPP)
expect(backward_changed check-backward-ops.cmake jllama_check_backward_ops FAIL "asserts of the backward pass")
# (CMake wraps a long message, so the hash may stand on the next line)
string(REGEX MATCH "JLLAMA_BACKWARD_ASSERTS_SHA256[ \t\r\n]+([0-9a-f]+)" pinned "${EXPECT_OUTPUT}")
set(PINNED_HASH "${CMAKE_MATCH_1}") # before the if(), whose MATCHES sets CMAKE_MATCH_1 again
if(NOT PINNED_HASH MATCHES "^[0-9a-f]+$")
    message(FATAL_ERROR "the backward ops check named no hash:\n${EXPECT_OUTPUT}")
endif()
# the same tree with the hash pinned, which the failure names
expect(backward_changed check-backward-ops.cmake jllama_check_backward_ops PASS "backward ops: patches/0044 accepts"
       "-DJLLAMA_BACKWARD_ASSERTS_SHA256=${PINNED_HASH}")
# an assert upstream adds inside a case is a change too, and so is one that only moved its operands
string(REPLACE "/* 7 */;" "/* 7 */;\n            GGML_ASSERT(ggml_is_contiguous(src0));" GGML_C_ADDED "${GGML_C}")
write_tree(backward_added "ggml/src/ggml.c" GGML_C_ADDED "src/llama-context.cpp" CONTEXT_CPP)
expect(backward_added check-backward-ops.cmake jllama_check_backward_ops FAIL "ggml_is_contiguous(src0)"
       "-DJLLAMA_BACKWARD_ASSERTS_SHA256=${PINNED_HASH}")
string(REPLACE "cgraph->n_nodes > 0" "cgraph->n_nodes > 1" GGML_C_EXPAND "${GGML_C}")
write_tree(backward_expand "ggml/src/ggml.c" GGML_C_EXPAND "src/llama-context.cpp" CONTEXT_CPP)
expect(backward_expand check-backward-ops.cmake jllama_check_backward_ops FAIL "cgraph->n_nodes > 1"
       "-DJLLAMA_BACKWARD_ASSERTS_SHA256=${PINNED_HASH}")
# whitespace alone is no change
string(REPLACE "GGML_ASSERT(ggml_are_same_shape(src0, src1))" "GGML_ASSERT( ggml_are_same_shape(src0,\n                src1))"
       GGML_C_REFLOWED "${GGML_C}")
write_tree(backward_reflowed "ggml/src/ggml.c" GGML_C_REFLOWED "src/llama-context.cpp" CONTEXT_CPP)
expect(backward_reflowed check-backward-ops.cmake jllama_check_backward_ops PASS "backward ops: patches/0044 accepts"
       "-DJLLAMA_BACKWARD_ASSERTS_SHA256=${PINNED_HASH}")
# and so are CRLF line ends (git's autocrlf on Windows; coverage: CMake's file(READ) gives the check the same
# statements, measured on the real ggml.c converted to CRLF, too)
string(REPLACE "\n" "\r\n" GGML_C_CRLF "${GGML_C}")
write_tree(backward_crlf "ggml/src/ggml.c" GGML_C_CRLF "src/llama-context.cpp" CONTEXT_CPP)
expect(backward_crlf check-backward-ops.cmake jllama_check_backward_ops PASS "backward ops: patches/0044 accepts"
       "-DJLLAMA_BACKWARD_ASSERTS_SHA256=${PINNED_HASH}")

# --- common_init (check-common-init.cmake) ------------------------------------------------------------------
set(COMMON_INIT "#include \"common.h\"

void common_init() {
#if defined(_WIN32)
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
    common_log_set_prefix(common_log_main(), true);
    common_log_set_timestamps(common_log_main(), true);
    llama_log_set(common_log_default_callback, NULL);
}

std::string common_other() {
    return {};
}
")
write_tree(common_init_lf "common/common.cpp" COMMON_INIT)
expect(common_init_lf check-common-init.cmake jllama_check_common_init PASS "its body is what")
# CRLF line ends (git's autocrlf on Windows) are the same body: file(READ) drops the carriage returns
# (measured with CMake 3.22.6 and 3.28.3; TODO WN8 assumed the check saw them)
string(REPLACE "\n" "\r\n" COMMON_INIT_CRLF "${COMMON_INIT}")
write_tree(common_init_crlf "common/common.cpp" COMMON_INIT_CRLF)
expect(common_init_crlf check-common-init.cmake jllama_check_common_init PASS "its body is what")
string(REPLACE "llama_log_set(common_log_default_callback, NULL);"
       "llama_log_set(common_log_default_callback, NULL);\n    common_log_set_colors(common_log_main(), true);"
       COMMON_INIT_CHANGED "${COMMON_INIT}")
write_tree(common_init_changed "common/common.cpp" COMMON_INIT_CHANGED)
expect(common_init_changed check-common-init.cmake jllama_check_common_init FAIL "common_init() in common/common.cpp changed")

# --- the patch applier (cmake/apply-llama-patches.cmake) ----------------------------------------------------
find_program(GIT git)
if(NOT GIT)
    message(STATUS "skip the applier cases: no git")
else()
    set(GITC "${GIT}" -c user.name=t -c user.email=t@t -c init.defaultBranch=main -c commit.gpgsign=false)
    # run the applier over src with the patches of patches; leaves APPLY_RC and APPLY_OUTPUT
    function(run_applier src patches)
        execute_process(
            COMMAND "${CMAKE_COMMAND}" "-DPATCH_DIR=${patches}" "-DLLAMA_SRC=${src}" -P "${CHECKS}/apply-llama-patches.cmake"
            RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err)
        set(APPLY_RC "${rc}" PARENT_SCOPE)
        set(APPLY_OUTPUT "${out}${err}" PARENT_SCOPE)
    endfunction()
    function(expect_applier name outcome needle)
        set(ok TRUE)
        if(outcome STREQUAL "PASS" AND NOT APPLY_RC EQUAL 0)
            set(ok FALSE)
        elseif(outcome STREQUAL "FAIL" AND APPLY_RC EQUAL 0)
            set(ok FALSE)
        endif()
        string(FIND "${APPLY_OUTPUT}" "${needle}" at)
        if(at EQUAL -1)
            set(ok FALSE)
        endif()
        if(ok)
            message(STATUS "ok   ${name}: ${outcome}")
        else()
            message(STATUS "FAIL ${name}: expected ${outcome} with \"${needle}\", exit code ${APPLY_RC}:\n${APPLY_OUTPUT}")
            math(EXPR f "${failures} + 1")
            set(failures ${f} PARENT_SCOPE)
        endif()
    endfunction()
    function(expect_file name path text)
        file(READ "${path}" got)
        if(got STREQUAL text)
            message(STATUS "ok   ${name}: ${path} patched")
        else()
            message(STATUS "FAIL ${name}: ${path} holds \"${got}\", expected \"${text}\"")
            math(EXPR f "${failures} + 1")
            set(failures ${f} PARENT_SCOPE)
        endif()
    endfunction()

    # two patches: one changes a tracked file, one adds a file (untracked in the work tree afterwards)
    set(PATCHES "${WORK}/applier-patches")
    file(REMOVE_RECURSE "${PATCHES}")
    file(WRITE "${PATCHES}/0001-change.patch"
         "diff --git a/a.txt b/a.txt\n--- a/a.txt\n+++ b/a.txt\n@@ -1,3 +1,3 @@\n one\n-old\n+new\n three\n")
    file(WRITE "${PATCHES}/0002-add.patch"
         "diff --git a/b.txt b/b.txt\nnew file mode 100644\n--- /dev/null\n+++ b/b.txt\n@@ -0,0 +1 @@\n+added\n")

    # a llama.cpp checkout of its own: applied, then a reconfigure finds it applied
    set(REPO "${WORK}/applier-git")
    file(REMOVE_RECURSE "${REPO}")
    file(WRITE "${REPO}/a.txt" "one\nold\nthree\n")
    execute_process(COMMAND ${GITC} -C "${REPO}" init -q)
    execute_process(COMMAND ${GITC} -C "${REPO}" add a.txt)
    execute_process(COMMAND ${GITC} -C "${REPO}" commit -q -m base)
    run_applier("${REPO}" "${PATCHES}")
    expect_applier(applier_git PASS "applied 0002-add.patch")
    expect_file(applier_git "${REPO}/a.txt" "one\nnew\nthree\n")
    run_applier("${REPO}" "${PATCHES}")
    expect_applier(applier_git_again PASS "already applied")
    # a stamp an applier before 2026-12-06 wrote: its tree line hashed `git status --porcelain` (the stamp's
    # own line dropped) and `git diff --no-color` as the configuration printed them. A reconfigure of such a
    # build directory is no change of the tree and rewrites the stamp in the current form.
    file(READ "${REPO}/.jllama-patches-applied" current_stamp)
    execute_process(COMMAND "${GIT}" -C "${REPO}" status --porcelain OUTPUT_VARIABLE legacy_status
                    OUTPUT_STRIP_TRAILING_WHITESPACE)
    set(legacy_filtered "")
    string(REPLACE "\n" ";" legacy_lines "${legacy_status}")
    foreach(line IN LISTS legacy_lines)
        string(STRIP "${line}" line)
        if(NOT line STREQUAL "" AND NOT line MATCHES "\\.jllama-patches-applied$")
            string(APPEND legacy_filtered "${line}\n")
        endif()
    endforeach()
    execute_process(COMMAND "${GIT}" -C "${REPO}" diff --no-color OUTPUT_VARIABLE legacy_diff)
    string(SHA256 legacy_hash "${legacy_filtered}${legacy_diff}")
    string(REGEX REPLACE "tree [0-9a-f]+" "tree ${legacy_hash}" legacy_stamp "${current_stamp}")
    file(WRITE "${REPO}/.jllama-patches-applied" "${legacy_stamp}")
    run_applier("${REPO}" "${PATCHES}")
    expect_applier(applier_git_legacy_stamp PASS "already applied")
    file(READ "${REPO}/.jllama-patches-applied" rewritten_stamp)
    if(NOT rewritten_stamp STREQUAL current_stamp)
        message(STATUS "FAIL applier_git_legacy_stamp: the stamp was not rewritten in the current form:\n${rewritten_stamp}")
        math(EXPR failures "${failures} + 1")
    endif()
    # git configuration that changes what `git diff` and `git status` print is no change of the tree: the
    # reconfigure failed with "local modifications that do not match" before 2026-12-06 (TODO CM4)
    foreach(setting "diff.noprefix true" "diff.mnemonicPrefix true" "core.abbrev 12" "diff.algorithm histogram"
                    "diff.context 5" "status.showUntrackedFiles no")
        separate_arguments(kv UNIX_COMMAND "${setting}")
        execute_process(COMMAND ${GITC} -C "${REPO}" config ${kv})
    endforeach()
    run_applier("${REPO}" "${PATCHES}")
    expect_applier(applier_git_config PASS "already applied")

    # the patch set changed over a tree the applier patched (a patch edited, added or removed in a build
    # directory): the tree is put back to its commit and the current set applied. It failed with "configure
    # into a FRESH build directory" before 2026-12-07 (TODO CM2). Only a tree whose modifications are exactly
    # the stamped ones is reset: a hand edit stays a loud error.
    set(PATCHES_EDITED "${WORK}/applier-patches-edited")
    file(REMOVE_RECURSE "${PATCHES_EDITED}")
    file(COPY "${PATCHES}/0001-change.patch" DESTINATION "${PATCHES_EDITED}")
    file(WRITE "${PATCHES_EDITED}/0002-add.patch"
         "diff --git a/b.txt b/b.txt\nnew file mode 100644\n--- /dev/null\n+++ b/b.txt\n@@ -0,0 +1 @@\n+edited\n")
    run_applier("${REPO}" "${PATCHES_EDITED}")
    expect_applier(applier_git_patch_edited PASS "applied 0002-add.patch")
    expect_file(applier_git_patch_edited "${REPO}/b.txt" "edited\n")
    expect_file(applier_git_patch_edited "${REPO}/a.txt" "one\nnew\nthree\n")
    run_applier("${REPO}" "${PATCHES_EDITED}")
    expect_applier(applier_git_patch_edited_again PASS "already applied")
    set(PATCHES_FEWER "${WORK}/applier-patches-fewer")
    file(REMOVE_RECURSE "${PATCHES_FEWER}")
    file(COPY "${PATCHES}/0001-change.patch" DESTINATION "${PATCHES_FEWER}")
    run_applier("${REPO}" "${PATCHES_FEWER}")
    expect_applier(applier_git_patch_removed PASS "applied 0001-change.patch")
    if(EXISTS "${REPO}/b.txt")
        message(STATUS "FAIL applier_git_patch_removed: b.txt of the removed patch is still there")
        math(EXPR failures "${failures} + 1")
    endif()
    file(WRITE "${REPO}/a.txt" "one\nnew\nthree\nby hand\n")
    run_applier("${REPO}" "${PATCHES}")
    expect_applier(applier_git_hand_edit FAIL "do not match the current patch set")
    expect_file(applier_git_hand_edit "${REPO}/a.txt" "one\nnew\nthree\nby hand\n")

    # a tree that is no git checkout, below a git work tree that ignores it (an unpacked tree handed in with
    # FETCHCONTENT_SOURCE_DIR_LLAMA.CPP inside a project's build directory): rev-parse answered for the outer
    # repository, `git apply` skipped every path outside the directory it ran in, and the stamp said applied
    # (TODO CM3)
    set(OUTER "${WORK}/applier-outer")
    file(REMOVE_RECURSE "${OUTER}")
    file(WRITE "${OUTER}/.gitignore" "inner/\n")
    execute_process(COMMAND ${GITC} -C "${OUTER}" init -q)
    execute_process(COMMAND ${GITC} -C "${OUTER}" add .gitignore)
    execute_process(COMMAND ${GITC} -C "${OUTER}" commit -q -m outer)
    file(WRITE "${OUTER}/inner/a.txt" "one\nold\nthree\n")
    run_applier("${OUTER}/inner" "${PATCHES}")
    expect_applier(applier_nested PASS "applied 0002-add.patch")
    expect_file(applier_nested "${OUTER}/inner/a.txt" "one\nnew\nthree\n")
    if(NOT EXISTS "${OUTER}/inner/b.txt")
        message(STATUS "FAIL applier_nested: b.txt was not added")
        math(EXPR failures "${failures} + 1")
    endif()
endif()

# --- jllama-natives-dir.cmake: a second build tree of the checkout writes into a natives root of its own; on the
# source tree's src/main/natives its configure rewrote the main tree's jllama-build.txt and jllama-sbom.json, and
# its build the main tree's libraries.
include("${CHECKS}/jllama-natives-dir.cmake")
set(JLLAMA_NATIVES_DIR "")
jllama_natives_dir(default_dir "/checkout/llama" "Linux" "x86_64" "cpu")
set(JLLAMA_NATIVES_DIR "${WORK}/natives-of-another-tree")
jllama_natives_dir(own_dir "/checkout/llama" "Windows" "aarch64" "vulkan")
# a relative root is the build directory's (the cache entry is a STRING, so CMake leaves it relative)
set(JLLAMA_NATIVES_DIR "natives-relative")
jllama_natives_dir(relative_dir "/checkout/llama" "Linux" "s390x" "cpu")
unset(JLLAMA_NATIVES_DIR)
if(default_dir STREQUAL "/checkout/llama/src/main/natives/net/ladenthin/llama/Linux/x86_64/cpu"
   AND own_dir STREQUAL "${WORK}/natives-of-another-tree/net/ladenthin/llama/Windows/aarch64/vulkan"
   AND relative_dir STREQUAL "${CMAKE_BINARY_DIR}/natives-relative/net/ladenthin/llama/Linux/s390x/cpu")
    message(STATUS "ok   natives_dir_of_another_tree")
else()
    message(STATUS "FAIL natives_dir_of_another_tree: default ${default_dir}, own root ${own_dir}, relative ${relative_dir}")
    math(EXPR failures "${failures} + 1")
endif()

# --- jllama-build-info.cmake: a commit after the configure reconfigures the build. The commit it reads (and the
# record compiled into the library, TODO A12) was read once at configure time, so a `git commit` and a
# `cmake --build` kept the commit before it (review of 2026-12-07).
find_package(Git QUIET)
if(GIT_EXECUTABLE)
    set(REPO "${WORK}/build-info-repo")
    set(REPO_BUILD "${WORK}/build-info-build")
    file(REMOVE_RECURSE "${REPO}" "${REPO_BUILD}")
    file(MAKE_DIRECTORY "${REPO}")
    file(WRITE "${REPO}/CMakeLists.txt" "cmake_minimum_required(VERSION 3.22)
project(build_info NONE)
find_package(Git QUIET)
include(\"${CHECKS}/jllama-build-info.cmake\")
jllama_git_commit(commit \"\${CMAKE_SOURCE_DIR}\")
file(WRITE \"\${CMAKE_BINARY_DIR}/commit.txt\" \"\${commit}\")
add_custom_target(nothing ALL)
")
    file(WRITE "${REPO}/a.txt" "one\n")
    function(git_in_repo)
        execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${REPO}" -c user.name=t -c user.email=t@example.invalid ${ARGN}
                        RESULT_VARIABLE rc OUTPUT_QUIET ERROR_VARIABLE err)
        if(NOT rc EQUAL 0)
            message(FATAL_ERROR "git ${ARGN}: ${err}")
        endif()
    endfunction()
    function(head_of out)
        execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${REPO}" rev-parse HEAD OUTPUT_VARIABLE h
                        OUTPUT_STRIP_TRAILING_WHITESPACE)
        set(${out} "${h}" PARENT_SCOPE)
    endfunction()
    git_in_repo(init -q)
    git_in_repo(add CMakeLists.txt a.txt)
    git_in_repo(commit -q -m first)
    execute_process(COMMAND "${CMAKE_COMMAND}" -S "${REPO}" -B "${REPO_BUILD}" RESULT_VARIABLE rc OUTPUT_QUIET
                    ERROR_VARIABLE err)
    file(WRITE "${REPO}/a.txt" "two\n")
    git_in_repo(commit -q -am second)
    execute_process(COMMAND "${CMAKE_COMMAND}" --build "${REPO_BUILD}" RESULT_VARIABLE build_rc OUTPUT_QUIET
                    ERROR_VARIABLE build_err)
    head_of(second)
    set(seen "")
    if(EXISTS "${REPO_BUILD}/commit.txt")
        file(READ "${REPO_BUILD}/commit.txt" seen)
    endif()
    if(NOT rc EQUAL 0)
        # no generator this job can use for a project of its own: the case is about the build info, not that
        message(STATUS "skip build_info_follows_a_commit: the project could not be configured here: ${err}")
    elseif(build_rc EQUAL 0 AND seen STREQUAL second)
        message(STATUS "ok   build_info_follows_a_commit: ${seen}")
    else()
        message(STATUS "FAIL build_info_follows_a_commit: the build after a commit read ${seen}, HEAD is ${second} "
                       "(configure ${rc} ${err}, build ${build_rc} ${build_err})")
        math(EXPR failures "${failures} + 1")
    endif()
endif()

if(failures GREATER 0)
    message(FATAL_ERROR "${failures} configure check case(s) failed")
endif()
message(STATUS "every configure check case passed")
