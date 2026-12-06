#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
#
# SPDX-License-Identifier: MIT OR Apache-2.0

# Fails a Java test job when the suite silently stopped running tests.
#
# WHY THIS EXISTS. Surefire's working directory is the module basedir while the shared GGUF cache
# restores to the reactor root, so every model path resolved one directory too deep and EVERY
# model-gated class aborted in its @BeforeAll assumption — on every test-java-* job, for months,
# while the pipeline stayed green. Several stale assertions rode along unnoticed.
#
# The shape is what defeats the obvious guard. Three checks:
#
#   1. Any testsuite reporting tests="0". Surefire 2 reported a class whose @BeforeAll assumption failed
#      that way (no entries at all, invisible to a skip check); surefire 3 (report schema 3.0.2) reports
#      every test of such a class as skipped instead (measured: LlamaModelTest tests="66" skipped="66"
#      without its model), so this check now catches a class file that runs nothing for another reason
#      only, and check 2 carries the model case.
#   2. A floor on the number of tests EXECUTED (run minus skipped). Measured on run 45555863304
#      (b12723): the Windows job runs 2770 tests and skips 34, i.e. executes 2736; the same tree in a
#      checkout WITHOUT the models executes about 2330 (2790 run, 317 skipped locally with six of the
#      models missing, and about 145 more in the classes of the others). The jobs pass --min-executed
#      2600: that catches the model set going missing (or a resolver regression) and tolerates
#      ordinary removals of about 130 tests before someone has to lower it, deliberately. Until
#      2026-11-29 the floor was 1800, set at b11529 when the suite had 1869 tests, and a run without
#      any model passed it.
#   3. A floor on the total (--min-total), the backstop for a whole class file going missing from
#      the run rather than reporting zero. Implied by check 2 when both are given.
#   4. A class skipped whole (every test skipped) that the file of --skipped-classes does not name for
#      this runner's OS (RUNNER_OS, else uname). The floor of check 2 has room for a class of a few
#      tests to go quiet -- a model a single class needs, a library it loads -- and surefire 3 reports
#      a class whose @BeforeAll assumption failed this way (TODO JT2).
#
# Usage: .github/verify-test-counts.sh <surefire-reports-dir> [--min-total N] [--min-executed N]
#        [--skipped-classes FILE]
# Exit codes: 0 all good, 1 a check failed, 2 nothing to scan.

set -euo pipefail

REPORT_DIR="${1:-}"
MIN_TOTAL=0
MIN_EXECUTED=0
SKIPPED_CLASSES=""
shift || true
while [ $# -gt 0 ]; do
    case "$1" in
        --min-total) MIN_TOTAL="$2"; shift 2 ;;
        --min-executed) MIN_EXECUTED="$2"; shift 2 ;;
        --skipped-classes) SKIPPED_CLASSES="$2"; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 1 ;;
    esac
done

[ -n "$REPORT_DIR" ] || { echo "usage: $0 <surefire-reports-dir> [--min-total N] [--min-executed N]" >&2; exit 1; }
[ -d "$REPORT_DIR" ] || { echo "ERROR: no such directory: $REPORT_DIR" >&2; exit 2; }

shopt -s nullglob
reports=("$REPORT_DIR"/TEST-*.xml)
shopt -u nullglob

# An empty input is a failure, never a pass — the same rule the java/verify-bytecode action follows,
# for the same reason: a job that produced no reports at all has not proved anything.
if [ "${#reports[@]}" -eq 0 ]; then
    echo "ERROR: no TEST-*.xml under $REPORT_DIR — the suite did not run" >&2
    exit 2
fi

# An attribute of the <testsuite> element; the first match, so a nested element carrying the same
# attribute name cannot shift the number (<testcase> has neither, a skipped test is a child element).
suite_attr() {
    local n
    n="$(grep -o "$2=\"[0-9]*\"" "$1" | head -1 | grep -o '[0-9]*' || true)"
    echo "${n:-0}"
}

# The runner's OS as GitHub names it (RUNNER_OS), the names --skipped-classes uses.
runner_os() {
    if [ -n "${RUNNER_OS:-}" ]; then
        echo "$RUNNER_OS"
        return
    fi
    case "$(uname -s)" in
        Linux) echo Linux ;;
        Darwin) echo macOS ;;
        MINGW* | MSYS* | CYGWIN*) echo Windows ;;
        *) uname -s ;;
    esac
}

# Whether the file of --skipped-classes names the class for this OS.
skip_allowed() {
    local class="$1" os="$2" name oses
    [ -n "$SKIPPED_CLASSES" ] || return 1
    while read -r name oses _; do
        case "$name" in '' | '#'*) continue ;; esac
        [ "$name" = "$class" ] || continue
        [ "$oses" = "*" ] && return 0
        case "|$oses|" in *"|$os|"*) return 0 ;; esac
    done < "$SKIPPED_CLASSES"
    return 1
}

if [ -n "$SKIPPED_CLASSES" ] && [ ! -f "$SKIPPED_CLASSES" ]; then
    echo "ERROR: no such file: $SKIPPED_CLASSES" >&2
    exit 1
fi
os="$(runner_os)"
total=0
skipped=0
empty_suites=()
skipped_whole=()
for f in "${reports[@]}"; do
    n="$(suite_attr "$f" tests)"
    s="$(suite_attr "$f" skipped)"
    total=$((total + n))
    skipped=$((skipped + s))
    if [ "$n" -eq 0 ]; then
        empty_suites+=("$(basename "$f")")
    elif [ "$s" -eq "$n" ] && [ -n "$SKIPPED_CLASSES" ]; then
        class="$(basename "$f" .xml)"
        class="${class#TEST-}"
        skip_allowed "$class" "$os" || skipped_whole+=("$class")
    fi
done
executed=$((total - skipped))

status=0

if [ "${#empty_suites[@]}" -gt 0 ]; then
    echo "ERROR: ${#empty_suites[@]} test class(es) contributed ZERO test entries:" >&2
    printf '  %s\n' "${empty_suites[@]}" >&2
    echo "  A class-level @BeforeAll assumption that fails looks exactly like this. It is NOT a" >&2
    echo "  skip — the class reports no tests at all, so it is invisible to a skip check. If a" >&2
    echo "  model is missing, fetch-models should have failed the job before this point." >&2
    status=1
fi

if [ "$total" -lt "$MIN_TOTAL" ]; then
    echo "ERROR: only $total test(s) run, below the floor of $MIN_TOTAL" >&2
    status=1
fi

if [ "$executed" -lt "$MIN_EXECUTED" ]; then
    echo "ERROR: only $executed test(s) executed ($total run, $skipped skipped), below the floor of $MIN_EXECUTED" >&2
    echo "  Method-level assumptions skipping in bulk look like this: a model file the tests expect is" >&2
    echo "  missing or resolves to the wrong directory (TestConstants.resolveModelPath), or a native" >&2
    echo "  library failed to load. If the suite legitimately shrank, lower --min-executed in the" >&2
    echo "  workflow deliberately." >&2
    status=1
fi

if [ "${#skipped_whole[@]}" -gt 0 ]; then
    echo "ERROR: ${#skipped_whole[@]} test class(es) skipped every test, which $SKIPPED_CLASSES does not allow on $os:" >&2
    printf '  %s\n' "${skipped_whole[@]}" >&2
    echo "  A model, a library or a fixture the class needs was not found; the class's own skip message says" >&2
    echo "  which. If the skip is a platform condition, add the class with its OSes and the reason." >&2
    status=1
fi

if [ "$status" -eq 0 ]; then
    echo "test counts verified: $total test(s) run, $skipped skipped, $executed executed across ${#reports[@]} class(es), none empty (floors: total $MIN_TOTAL, executed $MIN_EXECUTED)"
fi
exit "$status"
