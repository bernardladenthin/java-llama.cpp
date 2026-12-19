<!--
SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>

SPDX-License-Identifier: MIT
-->

# Local test plan

**The rule: this plan covers only what CI structurally cannot do.** Re-running what CI already runs
on every push costs hours and proves nothing, so each section below states why CI cannot answer it.

Results go into `docs/local-test-results-<cpu>.md`, one file per machine, so several machines
accumulate side by side rather than overwriting each other. Numbers in tables, command lines as
code blocks, and a measurement that was not taken is written as *unmeasured* -- never as an
expectation phrased like a result.

## What CI already covers -- do not repeat it here

| Covered by CI, every run | Where |
|---|---|
| the full model-backed Java suite | `test-java-windows-x86_64`, `-msvc`, `test-java-linux-x86_64`, three macOS jobs |
| the C++ suite on x86-64, aarch64, s390x (big-endian, under qemu) | `C++ Tests …`, `build-linux-s390x` |
| every native build of the 23 natives jars (8 library, 15 GPU module), plus their dependency allowlists | the build jobs, `package` |
| the published jars launched as a consumer's classpath (library jar + every GPU module jar of the platform, the modules skipped for lack of a runtime) | the `smoke-natives` matrix, `smoke-natives-macos`, `smoke-agent-linux` |
| the three Linux CPU jars loaded on their glibc floor, RHEL 8.10 (glibc 2.28), each on its own architecture (s390x under qemu) | the `smoke-glibc-floor` matrix |
| the agent's `--web` at HTTP level (401, token cookie, console page) and `--acp` at protocol level | `smoke-agent-linux` |

So a green CI run already means: it builds everywhere, the unit suites pass, the jars load, and the
servers answer. What it does **not** mean is covered below.

## Preconditions, per machine

1. **A JDK whose javac supports `-XDaddTypeAnnotationsToSymbol`.** `llama/pom.xml` passes that flag
   because NullAway's JSpecify mode requires it below JDK 22, and **Oracle JDK 21 does not support
   it** -- `mvn compile` then dies in an Error Prone `IllegalStateException` naming exactly that
   (measured on Oracle 21.0.9+7-LTS-338; the same tree compiles cleanly under Temurin 21.0.12.1+1,
   which is what CI uses via `distribution: temurin`). Check with `mvn -version` that Maven's JDK is
   not an Oracle build before blaming anything else.
2. **The CI model set** in `models/` at the repository root, by the exact filenames of
   `.github/models.csv`. Five of the eleven cannot be substituted by another local model because the
   test needs a *capability*, not a model: the reranker, the embedding model, the vision pair, the
   TTS pair, and `stories260K` (which must be **F32** for the trainer). Every model path has a `-D`
   override (README "System Properties Reference"; `MODEL_PATH`, `DRAFT_MODEL_PATH`,
   `REASONING_MODEL_PATH` and `RERANKING_MODEL_PATH` got theirs -- `net.ladenthin.llama.text.model`,
   `.draft.model`, `.reasoning.model`, `.rerank.model` -- after the first run of this plan), so a
   model that is already on the machine can stand in where the test needs no particular capability.
3. **The toolchain** of the thing being tested: MSVC + Ninja for a Windows CPU build, plain clang for
   a variants build (see `CLAUDE.md` "CPU variants"), the vendor runtime for a GPU build.

## Part A -- which CPU module this machine picks, and what it is worth

**Why CI cannot answer it.** The runners are whatever the cloud provides, so CI can only ever
exercise its own runner's choice. The entire point of the 14-variant build is that different CPUs
load different modules, and that is a property of the hardware, not of the commit.

This is the measurement that justifies the variants feature, and so far only its *floor* is known:
on a Zen 3 the plain `x64` baseline module is **10.4x slower at prompt processing** than `haswell`
(313 -> 30 t/s, Qwen3-0.6B Q4_K_M). The gain *upwards* -- `zen4`'s BF16, `sapphirerapids`' AMX -- is
**unmeasured**.

| Machine | Expected module | Why | Measured? |
|---|---|---|---|
| Ryzen 7 5800H (Zen 3) | `haswell` | AVX2, no AVX-512 | **yes** -- from the JVM's mapped modules, b11538 report |
| Xeon Cascade Lake | `cascadelake` | AVX-512 + VNNI, no VBMI/BF16 | **yes** |
| Xeon Platinum 8370C (Ice Lake-SP) | `icelake` | AVX-512 + VBMI + VNNI | **yes**, on a CI runner |
| **Xeon 697xP-C (Granite Rapids)** | **`sapphirerapids`** | the only level asking for `AMX_TILE`/`AMX_INT8` | **yes** -- and it found the bug `patches/0018` fixes |
| **Ryzen AI Max+ 395** (Zen 5) | **`zen4`** | AVX-512 + VNNI + BF16; `sapphirerapids` would need AMX, which Zen 5 lacks | **open -- needs the device** |
| **Core Ultra 7 165U** (Meteor Lake) | **`alderlake`** | AVX2 + AVX-VNNI, no AVX-512 | **open -- needs the device** |

**x86-64 module coverage is complete for *selection*.** On a Granite Rapids machine every one of the
14 modules registers its backend when staged alone, because that CPU carries every feature set below
AMX as well -- so "can this module be selected and used at all" is answered for all 14 in one run,
and the remaining per-family runs would only add *throughput* numbers. Four levels were additionally
measured with real inference there (`sapphirerapids`, `cooperlake`, `icelake`, `haswell`), on Windows
and on Linux.

### aarch64: 6 of the 8 modules measured, and ggml does not pick the fastest

Measured on an AWS Graviton 4 (Neoverse V2, `sve sve2 i8mm bf16`, no SME), the shipped
`cpu-linux-aarch64` library, Qwen3-0.6B Q4_K_M, 4 threads, each module staged alone:

| module | needs (ggml's list) | exit | pp512 | tg128 |
|---|---|---:|---:|---:|
| `armv9.2_2` | DOTPROD FP16 SVE MATMUL_INT8 SVE2 **SME** | 1 | -- | -- |
| `armv9.2_1` | DOTPROD FP16 SVE MATMUL_INT8 **SME** | 1 | -- | -- |
| **`armv8.6_2`** *(ggml's choice)* | DOTPROD FP16 SVE MATMUL_INT8 SVE2 | 0 | 198.0 | 63.6 |
| `armv8.6_1` | DOTPROD FP16 SVE MATMUL_INT8 | 0 | 197.7 | 60.8 |
| `armv8.2_3` | DOTPROD FP16 SVE | 0 | 176.7 | 58.2 |
| **`armv8.2_2`** | DOTPROD FP16 | 0 | **271.4** | 61.6 |
| `armv8.2_1` | DOTPROD | 0 | 270.7 | 54.0 |
| `armv8.0_1` | -- | 0 | 116.6 | 43.3 |

The two `exit 1` rows are **correct behaviour, not a crash**: the CPU has no SME, the module
registers no CPU backend, and the load fails cleanly with
`make_cpu_buft_list: no CPU backend found` and a `LlamaException`. Verify that wording before
reading a 1 as a defect.

**The finding worth following up: ggml's choice is 37 % slower at prompt processing than a lower
level.** It selects `armv8.6_2` (198 t/s) while `armv8.2_2` reaches 271 t/s on the same machine and
model -- i.e. the SVE/SVE2/i8mm paths lose to plain DOTPROD+FP16 here. Generation is within noise
(63.6 against 61.6). That is a scoring question for upstream, not a correctness one, and it is
invisible to anyone who only runs the module the CPU picks.

**`SME` has no AWS instance**, so `armv9.2_1` and `armv9.2_2` stay unmeasured; Apple M4 and some
newer phone SoCs have it.

**What the Granite Rapids run is worth remembering for**, beyond the coverage: staging one module at
a time on a *single* instance, same model each run, is what turned an intermittent CI crash into a
one-line defect. The module was the only variable left.

Steps:

1. Build the variant library (Windows needs plain clang; `clang-cl` and `cl.exe` are refused with a
   reason, because ggml's `if (NOT MSVC)` block drops 5 of the 14 variants):
   ```
   .github\build.bat -G "Ninja Multi-Config" -DJLLAMA_CPU_VARIANTS=ON ^
     -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ ^
     -DGGML_OPENMP=OFF -DOS_NAME=Windows -DOS_ARCH=x86_64
   ```
2. `python .github/verify-native-deps.py llama/src/main/natives` -- expect every library of the
   directory checked and 0 violations.
3. Run the Java suite against that build (`mvn -f llama/pom.xml test`). A load alone proves little:
   in the Windows measurement **every** crash came after a load that reported the right device count.
4. **Which module the JVM actually mapped.** ggml logs module decisions at `GGML_LOG_DEBUG` only, so
   `-lv 4` may not name it; if it does not, list the DLLs the process has mapped (`listdlls`, Process
   Explorer, `tasklist /m`) rather than inferring from the CPU.
5. `pp512` and `tg128` (Qwen3-0.6B Q4_K_M, 8 threads) for that module, and for the baseline forced
   via `GGML_BACKEND_PATH` or by moving the other modules aside. Both numbers, with the spread.

## Part B -- GPU inference

**Why CI cannot answer it.** GitHub-hosted runners have no GPU at all, so every GPU natives jar is
**build-only forever** -- CUDA, ROCm, SYCL, Vulkan, OpenCL and OpenVINO are compiled and their
dependency lists are checked, and nothing more. Correctness of GPU inference has no CI coverage by
construction.

Per GPU present on the machine: load a model with `-ngl 99`, confirm from the load log that layers
went to the device (the `model buffer size` lines name the backend), run one completion, and compare
its throughput with the CPU backend. Note the backend **by name**, never by device index: indices are
not stable across the set of loaded backends -- measured both ways on the 5800H machine, where
`Vulkan0` is the AMD iGPU and `Vulkan1` the NVIDIA GPU with only the Vulkan backend loaded, the
opposite of the assignment `CLAUDE.md` records from a run with CUDA loaded as well.

Two things to expect, both measured at b11538 (see the report):

* `net.ladenthin.llama.backend` has to **force** the backend under test -- the loader takes
  `cuda13` over `vulkan` over `cpu`, so a machine with several GPU jars only ever exercises the first.
* **Vulkan's first call after a cold shader cache is pathologically slow** (pp512 25.9 against
  ~10 100 once warm). Discard round one, and do not report it as the steady state.

**The GPU backend as a module beside the CPU set** (`-DJLLAMA_CPU_VARIANTS=ON` together with
`-DGGML_CUDA=ON` / `-DGGML_VULKAN=ON`) is the harder question behind "one jar with GPU *and* a full
CPU fallback". It builds and runs -- but two defects stand in the way today, and both are only
visible on a machine with that GPU: the GPU module is built and **not copied** into the natives
directory, and CUDA silently loses two thirds of its token generation because the variants path does
not repeat llama.cpp's `GGML_CUDA_GRAPHS_DEFAULT ON`. Vulkan loses nothing. The report has the
numbers and the one-line cause.

## Part C -- the interactive agent

**Why CI cannot answer it.** `smoke-agent-linux` drives the agent through a pipe: a one-shot prompt,
a tool round, `--web` checked over HTTP, `--acp` spoken by a Python client. The **cursor-controlling
console** is the part that cannot be driven that way -- `llama-atmosphere-agent/CLAUDE.md` records
that it needs someone typing *and* permission to move the cursor, and that `JLineTerminal.open`
deliberately refuses when there is no console (inside a Surefire fork it would seize the channel
Surefire talks over). CI has no TTY and nobody at the keyboard.

Run `mvn compile exec:java -Dexec.args="--model <gguf> --allow-shell"` in
`llama-atmosphere-agent/` and check, in a **real** terminal:

| What | What to look for |
|---|---|
| the pinned block | rule, activity row and state row at the bottom, input directly above it, nothing smeared into the scrollback |
| **dragging the window wider and narrower** | the known-hard case. No staircase of rules, no leftover bar above the region, the conversation reprinted and re-flowed after a width change, the prompt back on its row after a height change (a *shrink* is a recorded open defect -- `/cls` repairs it) |
| `/cls` and Ctrl-L | screen blank, cursor and prompt on the row the block leaves free, scrollback still reachable |
| the approval prompt | `[y]es/[n]o/[a]uto` for `run_command` / `write_file` / `edit_file`; a denial must reach the model as `{"status":"cancelled"}` |
| Shift+Tab | switches `⏸ manual` / `⏵⏵ auto` between turns; the startup line advertises the key only when the bind succeeded |
| typing during a turn | stops the turn, and the typed line becomes the next message |
| the startup line | names the terminal and the JLine patch level -- a screenshot does not say which library produced it, and that cost two rounds of testing before |
| `--web` | in a **real browser**: the token link, then approvals rendered as Approve / Deny, `/stop` cancelling a turn |
| `--acp` | in a **real editor**: tool cards, `session/request_permission`, the slash commands arriving as `available_commands_update` |

Note the JLine version in the report. The repository builds against the **released** JLine, where
`ScreenUseCasesTest` skips itself; the seven carried fixes live in a patched build, and the console
behaves measurably differently with and without them (233 tests: released 4.4.6 **26 red**, the
reviewed set **0**).

## Part D -- the models a patch was written for

**Why CI cannot answer it.** A patch that teaches the library a new architecture is guarded by a C++
test over a **synthesized** GGUF. That is the right guard -- it runs on every platform and fails the
build if the patch is dropped -- but it proves the *arithmetic*, not the real file. CI has neither the
disk nor the time for a large real model, so the real-model check is local (or rented) by
construction, and it is the only thing that can tell a correct implementation from one that merely
agrees with its own reference.

**Kolibri-1, the case this part was written for, was answered on the CPU for the patch's
implementation only.** `patches/0016` carried the architecture until upstream added it at b11709; the
patch was dropped at the b11760 bump ([`history/dropped-llama-patches.md`](history/dropped-llama-patches.md)),
and `test_kolibri1.cpp` now holds upstream's graph to Aleph Alpha's reference. The real 78B model ran on
the CPU of a rented high-RAM instance in both community dialects while the patch was carried
([`benchmarks/ec2-harness.md`](benchmarks/ec2-harness.md)). Upstream's loader refuses the Hob-forge
dialect, and no real Kolibri-1 file has been loaded through upstream's implementation here (README,
"Kolibri-1"). What is left: a GGUF converted by upstream's converter at b11709 or later, loaded through
the current library, one short generation in German on the CPU, then a partial GPU offload (`-ngl` well
below the layer count) -- listed in [`../TODO.md`](../TODO.md).

**If a real model disagrees with the synthesized reference, that is a finding about the
implementation, not a test to adjust.** A failing *numerical* comparison means the graph computes
something other than the reference; a failing *format* row means the converter chose another
spelling. Only the second is a test to move.

**The same question for any future patch** that adds an architecture: the guard proves the maths, a
real file proves the loader, and only the second needs a machine with the memory for it.

## When to repeat this

| Trigger | Which part |
|---|---|
| a new machine / CPU generation | Part A, and Part B if it has a GPU |
| the variant set or ggml's scoring function changed | Part A |
| a llama.cpp bump that touches `ggml-cpu` | Part A, step 2 and 3 |
| a JLine bump, or a change to the console / front ends | Part C |
| a new GPU backend, or a vendor runtime bump | Part B |
| a change to the variants path's CMake, or a llama.cpp bump touching ggml's option defaults | Part B's module question (the `GGML_CUDA_GRAPHS` class of defect) |
| a patch that adds a model architecture, or a bump that changes one | Part D |

**Not** per commit, and not per release: CI carries the parts that must hold every time.
