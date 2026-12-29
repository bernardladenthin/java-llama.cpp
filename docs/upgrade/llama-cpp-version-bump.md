<!--
SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>

SPDX-License-Identifier: MIT
-->

# llama.cpp version-bump runbook

This is the **documentation root** for bumping the pinned llama.cpp version. It links the
mechanical edit steps in [`../../CLAUDE.md`](../../CLAUDE.md#upgradingdowngrading-llamacpp-version)
together with a repeatable **target-selection + chunking** strategy so a bump never lands an
unreviewably large diff in one step.

The current pin lives in `llama/CMakeLists.txt` as `set(JLLAMA_GIT_TAG b<nnnn>)`. llama.cpp tags
**every** master commit as `b<nnnn>`, but only a subset get GitHub *Releases*.

## Pinning a number upstream has not tagged yet (a virtual b-number)

The number is the pin everywhere -- `jllama-build.txt`, `LlamaCppVersion`, the README badge, the
WebUI job -- and it is derivable: upstream's `release.yml` numbers a tag by `git rev-list --count`
of the master commit, so `b<nnnn>` names exactly one commit whether or not the tag has been pushed
yet (the tags trail master by hours to days). When a bump wants a commit that is already on master
but not yet tagged, keep the number and name the commit next to it:

```cmake
set(JLLAMA_GIT_TAG    b11626)
set(JLLAMA_GIT_COMMIT "df18bee11e96557b07aa7b12db0976f3c7ac9165")   # until upstream tags b11626
```

`.github/scripts/llama-next-version.sh --resolve b<nnnn>` prints that hash (from the mirror clone,
walking master for the commit whose count is the number). Only the two fetches read the commit --
`FetchContent` in `llama/CMakeLists.txt` and the `build-webui` checkout -- and the configure then
**asserts** that the fetched commit's count is the number (`llama.cpp pin check` in the CMake
output), so a wrong hash cannot ship as `b<nnnn>`; llama.cpp's own `build-info` derives its number
the same way, which is why `NativeLibraryLoadSmokeTest` passes against a virtual number too. Every
other consumer keeps the number. Keep `JLLAMA_GIT_COMMIT` once upstream publishes the tag: the
commit is the pin for good (a tag name can be re-pointed, and CI refuses to fetch by name --
`JLLAMA_REQUIRE_COMMIT`), the tag is the display name; `llama-next-version.sh --resolve` prints the
commit for every number, published or not. Two limits: the
commit must be on master (a side branch's count is not a tag number), and the README's release link
points at a page that does not exist until the tag does.

---

## TL;DR

```bash
# From the repo root. Prints the next reviewable step (b<cur> -> b<next>) and its compare/.patch URLs.
.github/scripts/llama-next-version.sh                 # target = latest RELEASE (atom feed)
.github/scripts/llama-next-version.sh b9900           # target = an explicit tag
```

Then apply the printed `b<cur> -> b<next>` step per [§ Applying a bump](#applying-a-bump) and re-run
the script to walk the next chunk, until it prints **"reaches the latest release — final chunk"**.

---

## 1. Pick the target (topmost release)

The **target candidate is the topmost release** on
<https://github.com/ggml-org/llama.cpp/releases>. Read it from the release **atom feed**, which is
reachable from restricted sandboxes where the ggml-org REST API is blocked:

```
https://github.com/ggml-org/llama.cpp/releases.atom
```

The first `<entry>`'s `releases/tag/b<nnnn>` is the latest release. `llama-next-version.sh` does this
for you; if the feed is rate-limited (repeated unauthenticated fetches can return empty), open the
releases page in a browser and pass the tag explicitly: `llama-next-version.sh b<nnnn>`.

> **Why releases, not just the newest `b<nnnn>` tag:** releases are the versions upstream deems
> shippable; an arbitrary master commit tag may be mid-refactor. Intermediate **chunk** steps
> (below) are allowed to land on non-release tags — they are transient waypoints, not the target.

## 2. Chunk by diff **byte-size**, not commit count

The step size is governed by the **size of `git diff` between the pinned tag and the target**, not by
how many commits separate them:

- If `git diff b<cur> b<target>` is **< 100 KiB**, bump straight to the target in one step.
- If it is **≥ 100 KiB**, pick an **intermediate** `b<nnnn>` tag whose diff from the current pin is the
  largest still **under** the threshold, bump to that first, then repeat. Each step stays a small,
  reviewable patch.

The threshold is a knob (`LLAMA_BUMP_MAX_DIFF_KB`, default `100`). This is a heuristic: diff size grows
monotonically enough with the tag number that the helper binary-searches the intermediate tags safely.

> **The WebUI (`ui/apps/chat`, `tools/ui` before b12453) dominates the full diff** and is *auto-followed* — CI rebuilds the matching
> Svelte UI from the pinned `GIT_TAG`, so it needs no per-bump source review. To size the diff on the
> code you actually review, set `LLAMA_BUMP_EXCLUDE_WEBUI=1` (the helper prints both figures regardless).

### The helper: `.github/scripts/llama-next-version.sh`

It only **reads** — a cached blobless mirror clone of llama.cpp plus `llama/CMakeLists.txt`; it never
edits the repo. It prints the chosen `b<cur> -> b<next>` step, its full and WebUI-excluded diff size,
the commit count, and the `compare` / `.patch` URLs. Environment:

| Var | Default | Meaning |
|---|---|---|
| `LLAMA_BUMP_MAX_DIFF_KB` | `100` | Per-step diff-size threshold, in KiB. |
| `LLAMA_BUMP_EXCLUDE_WEBUI` | `0` | `1` = size the diff **excluding** the WebUI. |
| `LLAMA_BUMP_CACHE` | `~/.cache/jllama-llamacpp-mirror` | Mirror-clone location (cloned once, then fetched). |

Worked example — pin `b9859`, latest release `b9866` (full diff 133 KiB ≥ 100 KiB, so it chunks):

```
$ .github/scripts/llama-next-version.sh b9866
current pin    : b9859
latest release : b9866
threshold      : 100 KiB per step (full diff)

next step      : b9859 -> b9862
  diff size    : 45 KiB full  /  ...  KiB excluding the WebUI (auto-followed)
  commits      : 3
  progress     : intermediate chunk — re-run this script after the bump for the next one
  review diff  : https://github.com/ggml-org/llama.cpp/compare/b9859...b9862
  raw .patch   : https://github.com/ggml-org/llama.cpp/compare/b9859...b9862.patch
```

## 3. Review the chunk's diff

Fetch the printed `compare/...patch` URL (or open the `compare` page). Walk it against the
**priority-ordered API-compatibility review list** in
[`../../CLAUDE.md`](../../CLAUDE.md#files-to-check-for-api-compatibility) — the 8 header rows that have
historically caused breaks (`common.h`, `chat.h`, `speculative.h`, `mtmd.h`, `llama-cpp.h`, `arg.h`,
`llama.h`, `download.h`), plus the project `CMakeLists.txt` for renamed link targets. Note any new
API surface worth wiring through the Java layer (e.g. a new completion param or model-metadata getter).

Three vendor toolchain settings in the CI follow upstream's own CI rather than a version of their
own, so a bump has to carry them along when upstream moves them -- check the chunk's `.github/` diff
for each:

- **OpenVINO** -- `OPENVINO_VERSION_MAJOR` / `OPENVINO_VERSION_FULL` in upstream's
  `.github/workflows/release.yml`. Both OpenVINO build jobs (Linux archive, Windows zip) use the pair in
  their download URL and in the `KEEP IN SYNC WITH UPSTREAM` comment; ggml-openvino is developed against
  it, so lagging behind is what eventually breaks the compile.
- **CUDA's toolkit and CCCL** -- the CUDA version of upstream's CUDA 13 release jobs and their
  `GGML_CUDA_CCCL_VERSION` (`v3.4.3` since #29792 for a toolkit below 13.5, none from 13.5 on, which
  bundles CCCL 3.5); both CUDA builds here follow, see CLAUDE.md, "Upgrading CUDA Version".
- **ROCm** -- the TheRock wheel version of upstream's `ubuntu-rocm` / `windows-rocm` release jobs (see
  CLAUDE.md, "Additional GPU-backend natives").
- **SYCL (oneAPI)** -- the installer URLs of upstream's `ubuntu-24-sycl` / `windows-sycl` release jobs (Deep
  Learning Essentials, oneDNN, the Level Zero release) and their component lists; both SYCL jobs here carry
  them as `ONEAPI_DLE_URL` / `ONEAPI_ONEDNN_URL` / `LEVEL_ZERO_*` under `KEEP IN SYNC WITH UPSTREAM`. Intel
  publishes no checksum next to the files, so the URL is the pin.

### Compiling a HIP change without ROCm

A change of `ggml/src/ggml-cuda/` reaches the ROCm jars, whose `GPU_TARGETS` go further than upstream's, and the ROCm jobs
are the slowest of the pipeline. Whether a changed `.cu` file compiles for every target can be asked beforehand without a
ROCm install: clang 20 and the headers of `ROCm/HIP`, `ROCm/clr` (hipamd) and hipBLAS, device code to assembly only,

```bash
clang++ -x hip --offload-arch=<target> --cuda-device-only -nogpulib -nogpuinc \
  -include __clang_hip_runtime_wrapper.h -include <llama.cpp>/ggml/src/ggml-cuda/device-pass.h \
  -idirafter <HIP headers> -D__HIP_ROCclr__=1 -D__HIP_PLATFORM_AMD__=1 -DGGML_USE_HIP -DNDEBUG -O2 -std=c++17 \
  -I<llama.cpp>/ggml/include -I<llama.cpp>/ggml/src -I<llama.cpp>/ggml/src/ggml-cuda \
  -S -o /dev/null <llama.cpp>/ggml/src/ggml-cuda/<file>.cu
```

once per target of the job's `GPU_TARGETS`, and first at the old pin, which has to compile. It links nothing and runs nothing.

---

## License texts on a bump

`llama/legal/natives/` holds the license texts of everything compiled into the natives, taken from
the pinned commit. On a bump: regenerate the WebUI's npm texts whenever
`ui/apps/chat/package-lock.json` changed (the `WebUI license texts` workflow fails the pull request
otherwise, and so does `build-webui`; the digest is taken over LF line ends, so a Windows checkout
records the same one as CI),

```bash
python3 .github/webui-licenses.py generate <llama.cpp at the new pin>/ui/apps/chat llama/legal/natives/webui-npm
```

and compare `LICENSE`, `licenses/` and `vendor/` of the new pin with the folders there (a new
vendored library needs its text and a row in `NOTICE.md`).

## Applying a bump

Once you have the `b<cur> -> b<next>` step, apply it exactly as
[`CLAUDE.md § Upgrading/Downgrading`](../../CLAUDE.md#upgradingdowngrading-llamacpp-version) describes.
Concretely:

1. **Edit the pin — four files:**
   - `llama/CMakeLists.txt` — the `set(JLLAMA_GIT_TAG b<cur>)` line (and `JLLAMA_GIT_COMMIT`, see
     "Pinning a number upstream has not tagged yet": set it when the number is not tagged yet, clear
     it when it is). It is the only `b<nnnn>` in this file — the two `GIT_TAG` lines of nlohmann/json
     `v3.12.0` and GoogleTest `v1.18.0` must NOT move with a llama.cpp bump. The
     `-DLLAMA_TAG=b<cur>` that once fed the build-time TTS extraction was removed with the
     Qwen3-TTS rework, and the WebUI auto-follows `JLLAMA_GIT_TAG` in CI.)
   - `README.md` — the llama.cpp badge and link (the tag appears three times, all on one line: the
     badge alt text, the badge URL and the release link).
   - `CLAUDE.md` — the "Current llama.cpp pinned version" line (and any build-example `b<nnnn>`).
   - `llama/src/main/java/net/ladenthin/llama/value/LlamaCppVersion.java` — the `LLAMA_CPP_VERSION`
     constant (the pure-Java pin consumers read for a version badge/log line). It mirrors `JLLAMA_GIT_TAG`;
     if you forget it, `NativeLibraryLoadSmokeTest.nativeBuildInfoMatchesPinnedVersionConstant` fails
     the build (it cross-checks the constant against `LlamaModel.getLlamaCppBuildInfo()`, which reads
     llama.cpp's own linked-in `build-info`).

     > **Local-only gotcha: that guard can report a *false* drift after a bump.**
     > `LLAMA_CPP_VERSION` is a `public static final String`, i.e. a **compile-time constant**, so
     > javac inlines its value into every *referencing* class — including
     > `NativeLibraryLoadSmokeTest`. Recompiling `LlamaCppVersion.java` alone therefore does **not**
     > update the copy baked into the already-compiled test class, and Maven's incremental
     > compilation cannot see the dependency (constant inlining is invisible to its change
     > analysis). The symptom is a failure that looks alarming but is pure staleness, e.g.
     > `Linked build-info "b10639-…" must start with the pinned tag "b10636-"` when both the source
     > and `target/classes` already say `b10639`. Run **`mvn clean test`** (not a bare `mvn test`)
     > when re-running this check locally after a bump. CI is immune — it always builds from a clean
     > checkout.
2. **Re-verify `patches/`** — a clean configure re-runs the fail-loud `PATCH_COMMAND`, so **every
   `*.patch` in `llama/patches/`** must still apply. Do not maintain a list of them here or anywhere
   else: `apply-llama-patches.cmake` `file(GLOB)`s the directory and applies them in filename order,
   so an enumeration can only go stale (it did, one commit after being written). Use a **fresh**
   build dir: the applier's stamp file pins the patch set to the *checked-out llama.cpp commit*, so
   after a pin change an existing build dir is exactly the case it refuses to guess at — it
   aborts and tells you to configure fresh, which is what actually re-runs the patches against the
   new source:
   ```bash
   cd llama && mvn -q compile          # generates the OSInfo class CMake's OS-detection needs
   rm -rf build && cmake -B build       # fail-loud: aborts here if any patch no longer applies
   ```
   If a patch no longer applies, refresh its diff against the new source and recommit it.

   The same configure runs the checks of `llama/cmake/check-*.cmake` over the patched tree, and some of
   them fail on purpose when upstream touched what a patch depends on: `check-prefetch-byte-offset` wants
   exactly the four `_mm_prefetch` calls of `patches/0017` in the x86 kernels, `check-backward-ops` the
   case labels of `ggml_compute_backward` in `patches/0044`'s lists **and** the SHA-256 of the assertions of
   `ggml_compute_backward` and `ggml_build_backward_expand` it pins (`JLLAMA_BACKWARD_ASSERTS_SHA256`; the
   failure prints the assertions and the new hash). Such a failure is a review step, not a defect: read
   what moved against the patch, change the patch where it has to, then the pinned value. The ctest
   `configure_checks` holds the checks themselves to fixture trees.
3. **Check the server contract mechanically when the chunk touches `tools/server/`.** A header diff
   only shows signature changes; it cannot see a *contract* change behind a stable signature. Two
   breaks of that class already shipped — `getMetrics()`'s payload shape (b10408/b10519) and the
   removal of the `-1` = context-size sentinel for `repeat_last_n`/`dry_penalty_last_n` (b10273) —
   and neither was visible to the build. Diff these three sets between the two tags; anything that
   changes has to be traced to the Java layer, not just to the C++ tests:
   ```bash
   # request-field set
   git show b<from>:tools/server/server-schema.cpp | grep -oE 'field_[a-z_]+\("[a-z_0-9]+"' | sort -u
   # request-field bounds
   git show b<from>:tools/server/server-schema.cpp | tr '\n' ' ' \
     | grep -oE 'field_[a-z]+[^(]*\("[a-z_0-9]+"[^;]*?set_(hard_)?limits\([^)]*\)' | sort -u
   # response keys
   # response keys -- BOTH emit forms: brace-init AND res["k"] = ...; the b10585 migration
   # moved `timings`/`prompt_progress` between the two, so a single-form grep reports
   # false removals and would silently miss a new operator[] key.
   git show b<from>:tools/server/server-task.cpp | { grep -oE '\{ *"[A-Za-z_0-9.]+" *,'; \
     git show b<from>:tools/server/server-task.cpp | grep -oE '\[ *"[A-Za-z_0-9.]+" *\] *='; } | sort -u
   ```
   Repeat with `b<to>` and `comm -13` / `comm -23` the two outputs.

4. **Append the history rows** — add a pair of rows to
   [`../history/llama-cpp-breaking-changes.md`](../history/llama-cpp-breaking-changes.md) covering the
   `b<cur> -> b<next>` range (what broke / what was new; "no source change" is a valid row).
5. **Commit + push** on the working branch (do not open a new PR if one already tracks the branch):
   ```bash
   git add llama/CMakeLists.txt README.md CLAUDE.md docs/history/llama-cpp-breaking-changes.md \
           llama/src/main/java/net/ladenthin/llama/value/LlamaCppVersion.java
   git commit -m "Upgrade llama.cpp from b<cur> to b<next>"
   git push -u origin <your-branch>
   ```
6. **Re-run the helper** for the next chunk. Repeat until it reports the **final chunk** (target
   reached).

CI builds every native classifier from the new pin; the full model-backed Java + C++ suites gate the
result. A build failure at the configure step almost always means a patch needs refreshing (step 2).
