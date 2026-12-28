#!/bin/bash

# SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
#
# SPDX-License-Identifier: MIT OR Apache-2.0

# The core project (CMakeLists.txt + src/) lives in the `llama/` module of the Maven
# reactor. Re-root here once — every native build delegates to this script (incl. the
# build_cuda_linux.sh / build_opencl_*.sh wrappers that `exec .github/build.sh`) — so
# cmake configures the module regardless of the caller's CWD. Anchored to this script's
# own location (via BASH_SOURCE), so it works from the repo root and inside the dockcross
# container whose workdir is the mounted repo root.
cd "$(dirname "${BASH_SOURCE[0]}")/../llama" || exit 1

mkdir -p build

# Build parallelism. Defaults to all cores; RAM-limited CI runners (notably GitHub's
# ~7 GB macOS arm64) export BUILD_JOBS lower (e.g. 2) so the large httplib.cpp + the 134
# llama.cpp model TUs do not exhaust memory and get the runner OOM-killed mid-compile
# (which surfaces as a SIGTERM / "runner received a shutdown signal", not a clean timeout).
JOBS="${BUILD_JOBS:-}"
if [ -z "$JOBS" ]; then
  JOBS="$( { command -v nproc >/dev/null 2>&1 && nproc; } || sysctl -n hw.ncpu 2>/dev/null || echo 4 )"
fi

# Fetch sccache when caching is requested but the runner/container doesn't ship it — the
# dockcross cross-compile containers (manylinux/Android), the Linux hosts and the macOS runners
# have none. Best-effort and inert-safe: any failure leaves sccache absent, so the build just
# proceeds uncached. A static musl release exists for both Linux arches we build on: x86_64 (the
# dockcross cross-compile hosts) and aarch64 (the native ubuntu-24.04-arm runner), and an
# aarch64-apple-darwin one for the macOS arm64 runners, which took an unpinned `brew install
# sccache` until 2026-12-06 (TODO CI8); any other arch leaves SCCACHE_DL_ARCH empty and is skipped.
#
# SCCACHE_DL_VERSION is overridable per-job, so a container that crashes one sccache build can
# try another without editing this script (the in-container panic that stalled phase 2 was on
# v0.8.2; v0.23.0 is the default). A wrong/unavailable version just fails
# the `curl -f` and falls back to an uncached build, so bumping it can never red a build.
SCCACHE_DL_VERSION="${SCCACHE_DL_VERSION:-0.23.0}"
case "$(uname -m)" in
  x86_64)        SCCACHE_DL_ARCH="x86_64" ;;
  aarch64|arm64) SCCACHE_DL_ARCH="aarch64" ;;
  *)             SCCACHE_DL_ARCH="" ;;
esac
case "$(uname -s)" in
  Linux)  SCCACHE_DL_TARGET="unknown-linux-musl" ;;
  Darwin) SCCACHE_DL_TARGET="apple-darwin" ;;
  *)      SCCACHE_DL_TARGET="" ;;
esac
if [ "${USE_CACHE:-true}" = "true" ] && [ -n "${SCCACHE_WEBDAV_TOKEN:-}${SCCACHE_GHA_ENABLED:-}" ] \
   && ! command -v sccache >/dev/null 2>&1 \
   && [ -n "$SCCACHE_DL_TARGET" ] && [ -n "$SCCACHE_DL_ARCH" ]; then
  SCCACHE_REL="sccache-v${SCCACHE_DL_VERSION}-${SCCACHE_DL_ARCH}-${SCCACHE_DL_TARGET}"
  echo "build.sh: fetching ${SCCACHE_REL} (no sccache on PATH)..."
  # The archive's SHA-256, pinned here for the default version (the values mozilla/sccache
  # publishes next to the release assets); another SCCACHE_DL_VERSION brings its own through
  # SCCACHE_DL_SHA256, and without a known hash the fetch is refused rather than trusted.
  case "${SCCACHE_DL_VERSION}-${SCCACHE_DL_ARCH}-${SCCACHE_DL_TARGET}" in
    0.23.0-x86_64-unknown-linux-musl)  SCCACHE_DL_SHA256="${SCCACHE_DL_SHA256:-14a7dbbc66390341a5107c442d01e2c79b384d9730eaa5e480c7fbb75133fecb}" ;;
    0.23.0-aarch64-unknown-linux-musl) SCCACHE_DL_SHA256="${SCCACHE_DL_SHA256:-1fbb6f1e11cd2ffff123b448c45d4b436f79f308a7134a9f1bfb3f1138109007}" ;;
    0.23.0-aarch64-apple-darwin)       SCCACHE_DL_SHA256="${SCCACHE_DL_SHA256:-7fb58b9f629842d2922912ba81ef27b06c41f32e2b5b44db389b4a98da55753b}" ;;
    0.20.0-x86_64-unknown-linux-musl)  SCCACHE_DL_SHA256="${SCCACHE_DL_SHA256:-c3c5db9cd7e3be12b7bab350d8fe8ae7dcfb7269d5432b269e0dffa1a87c6ed2}" ;;
    0.20.0-aarch64-unknown-linux-musl) SCCACHE_DL_SHA256="${SCCACHE_DL_SHA256:-1bd78037804baeb9655f6baf8791f99c43388fae6d6b16944d3d93542fa5711a}" ;;
    0.20.0-aarch64-apple-darwin)       SCCACHE_DL_SHA256="${SCCACHE_DL_SHA256:-da98c2072d7b62598ef575dde53f6c16ca2aa4c3fce486943ff965350c179b7b}" ;;
    *)                                 SCCACHE_DL_SHA256="${SCCACHE_DL_SHA256:-}" ;;
  esac
  if [ -z "$SCCACHE_DL_SHA256" ]; then
    echo "build.sh: no SHA-256 known for sccache ${SCCACHE_DL_VERSION} on ${SCCACHE_DL_ARCH}-${SCCACHE_DL_TARGET} (set SCCACHE_DL_SHA256); continuing without cache"
  elif curl -fsSL --proto =https --proto-redir =https \
        "https://github.com/mozilla/sccache/releases/download/v${SCCACHE_DL_VERSION}/${SCCACHE_REL}.tar.gz" \
        -o /tmp/sccache.tgz \
     && { if command -v sha256sum >/dev/null 2>&1; then sha256sum /tmp/sccache.tgz; else shasum -a 256 /tmp/sccache.tgz; fi; } \
          | awk '{print $1}' | grep -qx "$SCCACHE_DL_SHA256" \
     && tar -xzf /tmp/sccache.tgz -C /tmp; then
    export PATH="/tmp/${SCCACHE_REL}:$PATH"
    echo "build.sh: sccache -> $(command -v sccache || echo 'still missing')"
  else
    echo "build.sh: sccache fetch failed; continuing without cache"
  fi
fi

# The server the probe below starts should live until the job ends. With sccache's default idle
# timeout (600 s) it stopped during the long stretches of a build and a new one counted only what
# came after, so the stats table showed a fraction of the requests (the Linux ROCm job: 2 of ~160).
# A job (or a developer) that sets SCCACHE_IDLE_TIMEOUT keeps its own value.
export SCCACHE_IDLE_TIMEOUT="${SCCACHE_IDLE_TIMEOUT:-0}"

# Why a cache access failed is written to the log of the sccache server and nowhere else, and a lookup that
# fails compiles the file as a miss does: in Publish run 52010442694 every lookup of three Linux jobs failed
# after a few hits, the ROCm job built for three hours instead of eight minutes, and nothing said why. So the
# server is started here, with a log at level error (warn names every miss); print_sccache_errors below shows it when an access failed.
# The two variables are the server's only: with them in the environment every wrapped compiler would log too.
# A job that sets SCCACHE_ERROR_LOG keeps its file. A server that does not start is left to the probe.
sccache_server_log="${SCCACHE_ERROR_LOG:-$(mktemp 2>/dev/null || echo "/tmp/sccache-server.$$.log")}"
sccache_server_has_log=false
start_sccache_server() {
  if SCCACHE_LOG="${SCCACHE_LOG:-error}" SCCACHE_ERROR_LOG="$sccache_server_log" sccache --start-server >/dev/null 2>&1; then
    sccache_server_has_log=true
  fi
}

# The number a line of `sccache --show-stats` ends in, by its label ("Cache hits", not "Cache hits (C/C++)").
sccache_stat() {
  printf '%s\n' "$sccache_stats" | awk -v label="$1" 'index($0, label) == 1 && substr($0, length(label) + 1) ~ /^[[:space:]]+[0-9]+$/ {print $NF; exit}'
}

# The first lines of the server's log, without the backtraces of the release binary, which name no function.
print_sccache_server_log() {
  if [ -s "$sccache_server_log" ]; then
    echo "build.sh:   --- first lines of the sccache server's log ---"
    grep -vE '^[[:space:]]*([0-9]+: <unknown>|(Stack )?[Bb]acktrace:)?[[:space:]]*$' "$sccache_server_log" | head -n 40 \
      | sed 's/"set-cookie": "[^"]*"/"set-cookie": "..."/g' | cut -c1-1000 | sed 's/^/build.sh:   sccache-srv| /'
  fi
}

# That log and a warning on the run's page, when the cache could not be read or written or did not answer in time.
print_sccache_errors() {
  sccache_read_errors="$(sccache_stat 'Cache read errors')"
  sccache_write_errors="$(sccache_stat 'Cache write errors')"
  sccache_timeouts="$(sccache_stat 'Cache timeouts')"
  if [ "$((${sccache_read_errors:-0} + ${sccache_write_errors:-0} + ${sccache_timeouts:-0}))" -eq 0 ]; then
    return 0
  fi
  echo "::warning title=sccache::cache reads failed: ${sccache_read_errors:-0}, writes failed: ${sccache_write_errors:-0}, timeouts: ${sccache_timeouts:-0}"
  if [ "$sccache_server_has_log" != true ]; then
    echo "build.sh: the sccache server was not started here, so there is no log that names the reason"
  elif [ ! -s "$sccache_server_log" ]; then
    echo "build.sh: the sccache server logged no error (a refused write and a timeout are not logged)"
  else
    print_sccache_server_log
  fi
}

# Health-check before trusting sccache as the compiler launcher. Because sccache *is* the
# launcher (cmake runs `sccache <compiler> ...` for every TU), a present-but-crashing sccache
# fails every compile and reds the whole build — exactly the in-container panic that stalled
# phase 2 (the static-musl binary panicked while wrapping the cross-compiler, failing ggml.c.o).
# The probe runs the real compiler through sccache on a trivial TU; only if that succeeds is the
# launcher enabled. On any failure it logs the captured output (the Rust panic backtrace, plus
# the detached server's log) and the build runs WITHOUT the
# cache — a clean, uncached -O3 build that still goes green. This closes the gap the old
# absent-only guard left: it handled sccache *missing*, not sccache *crashing*.
sccache_can_wrap_compiler() {
  probe_cc="${CC:-}"
  if [ -z "$probe_cc" ]; then
    for c in cc gcc clang; do
      if command -v "$c" >/dev/null 2>&1; then probe_cc="$c"; break; fi
    done
  fi
  if [ -z "$probe_cc" ]; then
    echo "build.sh: sccache probe: no C compiler on PATH to probe; building uncached"
    return 1
  fi
  probe_dir="$(mktemp -d 2>/dev/null || echo "/tmp/sccache-probe.$$")"
  mkdir -p "$probe_dir" || return 1
  printf 'int main(void){return 0;}\n' > "$probe_dir/probe.c"
  start_sccache_server
  probe_out="$(sccache "$probe_cc" -c "$probe_dir/probe.c" -o "$probe_dir/probe.o" 2>&1)"
  probe_rc=$?
  rm -rf "$probe_dir"
  if [ "$probe_rc" -ne 0 ]; then
    echo "build.sh: sccache probe FAILED (rc=${probe_rc}) wrapping '${probe_cc}' — building WITHOUT cache."
    [ -n "$probe_out" ] && printf '%s\n' "$probe_out" | sed 's/^/build.sh:   sccache-probe| /'
    print_sccache_server_log
    return 1
  fi
  echo "build.sh: sccache probe OK (wrapped '${probe_cc}')"
  return 0
}

# Optional shared compiler cache: sccache fronting Depot Cache (WebDAV). Enabled only when
# USE_CACHE is true AND sccache + a cache token are present AND the probe confirms sccache can
# wrap the compiler — so it stays inert before the DEPOT_TOKEN secret is configured, on fork PRs
# (secrets hidden), and when sccache would crash; all of those just compile normally. sccache is
# content-addressed, so a cache hit is the object the same command line compiles (release-safe),
# and it degrades to direct compilation if the cache is unreachable. "The same command line" is
# the precise claim: for HIP TUs clang hashes the command line into the per-TU CUID symbol
# (`__hip_cuid_<hash>`), and sccache runs the compiler with a slightly different one, so a HIP
# object built through sccache differs from one built without it in that name -- code identical,
# measured with a pinned -cuid: byte-identical. Between two sccache builds nothing differs.
LAUNCH=""
if [ "${USE_CACHE:-true}" = "true" ] && command -v sccache >/dev/null 2>&1 \
   && [ -n "${SCCACHE_WEBDAV_TOKEN:-}${SCCACHE_GHA_ENABLED:-}" ] \
   && sccache_can_wrap_compiler; then
  LAUNCH="-DCMAKE_C_COMPILER_LAUNCHER=sccache -DCMAKE_CXX_COMPILER_LAUNCHER=sccache"
  # CUDA builds: nvcc goes through sccache too (SCCACHE_WRAP_NVCC=false opts out). That caches the
  # per-arch .cu device passes, the dominant cost of the full-arch CUDA job (measured: ~51 min cold
  # -> ~15 min warm with CUDA 13.2). It was off from 2026-10-09 to 2026-10-25: with CUDA 13.4 and
  # sccache 0.18.0 every job failed on the first .cu TUs with `Missing "cubin" file output` /
  # `Compiler killed by signal 126`, and the uncached retry rebuilt everything. The cause was ggml's
  # default arch list, whose PTX-only `90-virtual` target makes nvcc run a ptxas check pass without
  # `-o` (mozilla/sccache#2862, fix PR #2809). The list this project passes since 2026-10-11
  # (`build_cuda_linux.sh`: every arch `-real`, only `121-virtual` PTX-only) does not trigger it:
  # measured in nvidia/cuda:13.4.3 with llama.cpp b11815, sccache 0.18.0 builds six ggml-cuda TUs
  # with 108/108 hits warm (19 s vs. 243 s), and ggml's list fails exactly as CI did. The "signal
  # 126" was sccache reporting an exit code as a signal, fixed in 0.19.0 (mozilla/sccache#2932).
  # Scoped to CUDA builds (GGML_CUDA in the cmake args): CMAKE_CUDA_COMPILER_LAUNCHER is inert
  # when CUDA is not an enabled language, but keeping it scoped leaves the CPU/Android jobs'
  # configure output clean. ggml does not wrap nvcc on its own here: its GGML_CCACHE block only
  # fires when neither CMAKE_C_COMPILER_LAUNCHER nor CMAKE_CXX_COMPILER_LAUNCHER is set.
  case " $* " in
    *" -DGGML_CUDA=1 "* | *" -DGGML_CUDA=ON "* | *" -DGGML_CUDA=on "*)
      if [ "${SCCACHE_WRAP_NVCC:-true}" = "true" ]; then
        LAUNCH="$LAUNCH -DCMAKE_CUDA_COMPILER_LAUNCHER=sccache"
        echo "build.sh: sccache will also wrap nvcc (CUDA build detected; SCCACHE_WRAP_NVCC=false opts out)"
      else
        echo "build.sh: nvcc runs uncached (CUDA build detected, SCCACHE_WRAP_NVCC=${SCCACHE_WRAP_NVCC}); sccache wraps the C/C++ TUs only"
      fi ;;
  esac
  # ROCm builds: on Linux ggml compiles its ~150 HIP TUs as the CMake language HIP, which the
  # C/CXX launchers do not reach -- the Linux ROCm job's stats table counted 2 requests (both
  # C/C++) for a 2:50 h build of 27 GPU targets. sccache 0.18.0 caches clang's HIP compiles
  # (measured in Docker with TheRock's clang 23, the job's 10.0.0 wheels and a WebDAV backend:
  # 157/157 hits on the second build, 310 s -> 10 s for one target).
  case " $* " in
    *" -DGGML_HIP=ON "* | *" -DGGML_HIP=1 "* | *" -DGGML_HIP=on "*)
      LAUNCH="$LAUNCH -DCMAKE_HIP_COMPILER_LAUNCHER=sccache"
      echo "build.sh: sccache will also wrap the HIP compiler (HIP build detected)" ;;
  esac
  echo "build.sh: sccache ON (endpoint=${SCCACHE_WEBDAV_ENDPOINT:-default}), building with -j${JOBS}"
else
  echo "build.sh: sccache OFF, building with -j${JOBS}"
fi

# Under GitHub Actions llama.cpp is fetched by commit only (JLLAMA_REQUIRE_COMMIT refuses the
# moving tag name; the retry below passes it too).
REQUIRE_COMMIT=""
[ -n "${GITHUB_ACTIONS:-}" ] && REQUIRE_COMMIT="-DJLLAMA_REQUIRE_COMMIT=ON"
cmake -Bbuild $LAUNCH $REQUIRE_COMMIT $@ || exit 1

# Build. The pre-build probe only proves the cache was reachable at one instant; it cannot
# foresee a cache outage that strikes *during* the build. When sccache is the launcher and its
# backend fails mid-build — e.g. an intermittent Depot 403 on the server-startup .sccache_check,
# or the tokenless 403 a fork PR hits because secrets are withheld — sccache makes every TU fatal
# and reds the whole build. sccache exposes no "ignore backend errors" switch for that startup
# check, so recover by retrying the build once WITHOUT the launcher: a from-scratch uncached -O3
# build is content-identical and release-safe, so the cache can never red the build. The retry is
# gated on the failure output actually showing an sccache cache error, so a genuine compile error
# still fails fast (and is reported) instead of triggering a wasteful uncached rebuild. The
# "Compiler not supported" signature additionally covers the CUDA case: if wrapping nvcc breaks
# (sccache declining/erroring on the nvcc driver), the retry rebuilds the full-arch CUDA job
# without any launcher rather than redding it. "fatbinary fatal" covers a second CUDA failure mode
# seen with CUDA 13.3's nvcc: sccache's nvcc wrapping loses an intermediate .ptx file for a
# "-virtual" architecture target (e.g. 75-virtual), so fatbinary aborts with "Could not open input
# file '*.ptx'" -- an sccache/nvcc incompatibility, not a real compile error, so it gets the same
# uncached-retry treatment. Up to sccache 0.18 that case (and every ordinary nvcc compile error)
# also printed "Compiler killed by signal <n>", an exit code misreported as a signal; 0.19.0 reports
# the exit code (mozilla/sccache#2932), so a genuine CUDA compile error no longer matches here and
# fails fast instead of costing an uncached rebuild. The pattern stays for an older SCCACHE_DL_VERSION.
# 'Missing "cubin"' is sccache's own error when nvcc's ptxas check pass writes no output
# (mozilla/sccache#2862, a PTX-only target such as ggml's default 90-virtual): with 0.18 it came
# with the "killed by signal" line, with 0.19.0 that line is gone, so it is matched by itself.
build_log="$(mktemp 2>/dev/null || echo "/tmp/jllama-build.$$.log")"
cmake --build build --config Release -j"${JOBS}" 2>&1 | tee "$build_log"
build_rc=${PIPESTATUS[0]}
if [ "$build_rc" -ne 0 ]; then
  if [ -n "$LAUNCH" ] && grep -qiE 'sccache: error|Server startup failed|cache storage failed|Compiler not supported|Compiler killed by signal|fatbinary fatal|Missing "cubin"' "$build_log"; then
    print_sccache_server_log
    echo "build.sh: build failed via an sccache cache error — retrying WITHOUT cache (clean reconfigure)."
    rm -f "$build_log"
    rm -rf build && mkdir -p build
    # -DGGML_CCACHE=OFF is required here, not just dropping our own $LAUNCH flags: ggml's own
    # CMakeLists.txt self-enables ccache/sccache (GGML_CCACHE, default ON) whenever it finds one
    # on PATH and CMAKE_C_COMPILER_LAUNCHER/CMAKE_CXX_COMPILER_LAUNCHER are unset — which is exactly
    # this retry's state, since sccache is still on PATH from the failed attempt. It wires itself in
    # via the global RULE_LAUNCH_COMPILE property (wraps nvcc too, not just C/C++), so without this
    # flag the "uncached" retry silently re-enables the very launcher it's trying to avoid and fails
    # identically. Confirmed live: the b10333/CUDA-13.3 retry hit the same fatbinary/.ptx failure
    # because of this (see CLAUDE.md's sccache rollout section for the incident).
    cmake -Bbuild -DGGML_CCACHE=OFF $REQUIRE_COMMIT $@ || exit 1
    cmake --build build --config Release -j"${JOBS}" || exit 1
    LAUNCH=""  # cache disabled for this run; skip the stats query below
  else
    rm -f "$build_log"
    exit 1
  fi
fi
rm -f "$build_log"

# Only query stats when sccache was actually used as the launcher; if the probe rejected a
# crashing sccache (or the mid-build retry disabled it), re-invoking it here would just repeat
# the crash output (harmless but noisy).
if [ -n "$LAUNCH" ] && command -v sccache >/dev/null 2>&1; then
  sccache_stats="$(sccache --show-stats 2>/dev/null || true)"
  printf '%s\n' "$sccache_stats"
  print_sccache_errors
  # KISS per-job cache summary in the GitHub Actions job summary (like upstream llama.cpp's
  # ccache-action table), from the total of the requests and of the hits. Only runs in CI
  # (GITHUB_STEP_SUMMARY set); local runs are untouched. Best-effort — skips silently if the two
  # numbers can't be parsed or there were no requests.
  if [ -n "${GITHUB_STEP_SUMMARY:-}" ] && [ -n "$sccache_stats" ]; then
    sccache_req="$(sccache_stat 'Compile requests')"
    sccache_hits="$(sccache_stat 'Cache hits')"
    if [ -n "$sccache_req" ] && [ -n "$sccache_hits" ] && [ "$sccache_req" -gt 0 ] 2>/dev/null; then
      sccache_rate="$(awk "BEGIN{printf \"%.1f\", ($sccache_hits/$sccache_req)*100}")"
      {
        echo "### sccache statistics"
        echo ""
        echo "| Cache hits | Requests | Hit rate |"
        echo "|------------|----------|----------|"
        echo "| ${sccache_hits} | ${sccache_req} | ${sccache_rate}% |"
      } >> "$GITHUB_STEP_SUMMARY"
    fi
  fi
fi

# The plain-C test of a modular build (ctest `c_abi`, llama/CMakeLists.txt): the shared llama and
# ggml-base libraries next to libjllama, consumed from C11, the CPU modules loaded from the natives
# directory. Registered only by a modular, non-cross build; `--no-tests=ignore` keeps every other
# build (static, module-only, Android) a no-op here. Fails the job when it fails: a modular build
# whose shared upstream libraries cannot be linked and loaded by a plain C program is broken for
# every consumer of layer A, Java included. A library jar built for a machine that can run it (every
# modular build but a module-only one and the Android cross builds) must have registered the test:
# there a lost registration fails the job instead of passing as "no tests".
C_ABI_NO_TESTS=ignore
case " $* " in
*" -DJLLAMA_BACKEND_DL=ON "*)
  case " $* " in
  *" -DJLLAMA_MODULE_ONLY=ON "* | *" -DJLLAMA_C_ABI_TEST=OFF "* | *" -DOS_NAME=Linux-Android "*) ;;
  *) C_ABI_NO_TESTS=error ;;
  esac
  ;;
esac
if [ "$C_ABI_NO_TESTS" = error ] || [ -f build/CTestTestfile.cmake ]; then
  ctest --test-dir build --no-tests="$C_ABI_NO_TESTS" -R '^c_abi(_implicit)?$' --output-on-failure -V || exit 1
fi

# macOS: put the minimum OS each built dylib was linked for into the log. It is set by
# CMAKE_OSX_DEPLOYMENT_TARGET (llama/CMakeLists.txt, default 15.0); without it the linker takes the
# build host's own version, so moving a job to a newer runner image would silently raise the floor
# for every user. smoke-native-macos.sh checks the shipped dylib; this line only reports.
if [ "$(uname -s)" = "Darwin" ]; then
  find src/main/natives -name 'libjllama.dylib' -print0 | while IFS= read -r -d '' lib; do
    echo "== ${lib}: LC_BUILD_VERSION (minos = the oldest macOS it loads on) =="
    otool -l "$lib" | grep -A4 LC_BUILD_VERSION || echo "(no LC_BUILD_VERSION load command found)"
  done
fi
