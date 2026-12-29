# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Java bindings for [llama.cpp](https://github.com/ggerganov/llama.cpp) via JNI, providing a high-level API for LLM inference in Java. The Java layer communicates with a native C++ library through JNI.

Current llama.cpp pinned version: **b13795**

## Natives jars: library jars and GPU module jars (`.github/natives.csv`)

`net.ladenthin:llama` is the **Java classes only**. The native code ships as jars of the same
artifact, classifier `<backend>-<os>-<arch>`, each holding exactly one directory
`net/ladenthin/llama/<OS>/<ARCH>/<backend>/` -- 23 today, of two kinds (the `kind` column of
`natives.csv`):

- **8 library jars**, one per platform (`cpu-*` for Linux x86-64 / aarch64 / s390x, Android aarch64 /
  x86-64, Windows x86-64 / aarch64; `metal-macos-aarch64`): `libjllama` with llama-common and the
  server linked in, plus -- on the modular platforms (`JLLAMA_BACKEND_DL`, see "Modular natives") --
  `libllama` and `libmtmd` as shared libraries of their own (upstream's C API, layer A), ggml's
  shared libraries, `ggml-rpc` and the CPU backend modules (on the static platforms llama and mtmd
  are inside `libjllama`). Exactly one is loaded, the one of
  the running platform; `LlamaLoader.LIBRARY_BACKENDS` (`metal`, then `cpu`) names the directory.
- **15 GPU module jars** (`cuda13`, `rocm`, `sycl`, `vulkan`, `opencl`, `openvino` per OS/arch,
  `LlamaLoader.MODULE_BACKENDS`): each holds **one** ggml backend module (`libggml-cuda.so`,
  `ggml-vulkan.dll`, ...) built with `JLLAMA_MODULE_ONLY`, and the two list files, nothing else. They
  are **additive**: the loader extracts the library directory and then every module jar of the
  platform it finds on the classpath into the same extraction directory, and `JNI_OnLoad` has ggml
  load whatever lies there (`ggml_backend_load_all_from_path`). A module whose vendor runtime is
  missing fails to open -- silently inside ggml, which is why `JNI_OnLoad` logs the backend registry
  and the devices at INFO and `LlamaLoader` logs `native backend '<lib>' loaded from <dir> with GPU
  module(s) a, b` -- and the model runs on the CPU modules. **Two measured exceptions, both in
  [`docs/benchmarks/gpu-module-jars.md`](docs/benchmarks/gpu-module-jars.md), and both reached by a
  consumer doing nothing wrong:** OpenVINO's CPU plugin opens fine and contributes a *device*, so on
  a host without an Intel accelerator it is preferred and runs **17x/172x slower** than the CPU
  modules; and a CUDA driver that is present but too old to JIT the module's PTX lets ggml offload
  every layer and then call `abort()`, killing the JVM instead of falling back (a Tesla T4 on driver
  595.91.07 -- Turing, A100 and Hopper ship as PTX only, so they depend on the driver's JIT). Several together are fine: llama.cpp
  dedups the devices by `device_id`, so the same GPU seen through CUDA and Vulkan is one device.
  **`openvino` is opt-in** (`LlamaLoader.OPT_IN_BACKENDS`): its jar on the classpath does nothing
  until `net.ladenthin.llama.backend` names it, and the loader says so on stderr. Every other module
  is additive because the rule above holds for it; OpenVINO breaks it at both ends (measured, see
  [`docs/benchmarks/gpu-module-jars.md`](docs/benchmarks/gpu-module-jars.md)) -- its CPU plugin opens
  and contributes a *device*, so llama.cpp prefers it and a host without an Intel accelerator drops
  from 490.4/34.5 to 29.4/**0.2** tokens per second, while without an OpenCL ICD loader
  (`libOpenCL.so.1`, which the OpenVINO archive does not ship) it does not open at all.
  **The `optin` column of `natives.csv` is where that is declared**, and `check-natives.py` holds
  `LlamaLoader.OPT_IN_BACKENDS` to it in both directions: a backend the list calls opt-in while the
  loader does not would ship a jar that takes over silently, and the reverse would leave a jar inert
  with no row saying why. The two smoke layers read the same column -- the model-backed rows do not
  expect an opt-in module in the loader line, while `smoke-natives-jars.sh` names every module
  through the property, which is the only place in CI that loads one.
  `net.ladenthin.llama.backend=<a>,<b>` is a **filter** over the module jars (`cpu` = none); a name
  that is no module backend, or whose jar is not on the classpath, fails the load with a message
  naming the jar to add. **A module jar needs the library jar of the same build**: every natives
  directory carries `jllama-build.txt` (`llama.cpp=<tag>`, `backend=`, `kind=` plus the provenance keys
  `llama.cpp.commit=`, `classifier=`, `jllama.version=`, `jllama.commit=`, `patches=`, `patches.sha256=`,
  `compiler=`, `toolkit=`, `signed=`, written by `cmake/jllama-build-info.cmake`, which also writes the
  CycloneDX `jllama-sbom.json` next to it; `LlamaModel.getJllamaBuildInfo()` exposes the keys), and
  `requireSameBuild` refuses a module whose tag differs from the library's **before** anything is
  extracted -- ggml checks only the module's exports at load time, so a mismatched ggml ABI would
  surface later and worse; where the library records `jllama.version` and `patches.sha256`, the module
  must record the same (since 2026-12-06, TODO Ld8: the patches change ggml, and two builds of one tag
  passed the tag check). The extraction directory is keyed by the library's jar entry **and** the
  module list (`extractionDirectoryName(backend, library, modules)`: `-m<hash>` over the module URLs
  and their entry keys), so a classpath with other modules gets a directory of its own and the
  reuse-across-starts logic ("Modular natives") never mixes two sets.

`net.ladenthin:llama-platform` is a **pom-packaging** module (a dependency list, no jar, nothing to
upload) naming the classes jar plus the library jars of every desktop platform; consumers use it with
`<type>pom</type>` and add GPU module jars next to it. **There are no fat jars any more** -- not the
default CPU one, not the `all-<os>-<arch>` ones, not the agent's: with modular natives a jar carrying
every backend of every platform is the opposite of the point, and a consumer's classpath is what
Maven resolves. The replacements are `jbang --deps net.ladenthin:llama:<v>:<classifier>
net.ladenthin:llama:<v>` (the classes jar's `Main-Class` is `ServerLauncher`) and
[`examples/server/pom.xml`](examples/server/pom.xml) (`llama-platform` + one profile per GPU module
jar, named after its classifier, and a local `-P assembly` for a machine without Maven; its
`<llama.version>` is held to the README's install snippet by `check-natives.py`). The GitHub Release
attaches the Maven artifacts with the `.asc` maven-gpg wrote for Central, and nothing else.

This replaced two older layouts: up to 5.1.0 the default jar carried the CPU natives of every
platform at `<OS>/<ARCH>/` and each GPU classifier was a complete replacement jar; in the first
5.2.0 snapshots each GPU jar was a complete library with the CPU backend linked in, tried in a fixed
priority order (`BACKEND_PRIORITY`) until one loaded, and the `all-<os>-<arch>` fat jars merged them.
Both are gone: the GPU jars hold a module each, there is no priority order (every module is loaded),
and 32-bit Windows (`cpu-windows-x86`, `msvc-windows-x86`), the MSVC jar (`msvc-windows-x86-64`,
still **built and tested**, see "Windows natives") and the second SYCL precision (`sycl-fp32`) went
with the fat jars (6.0.0, before the release).

**The list is `.github/natives.csv`** (classifier, directory, library, platform yes/no, kind, optin yes/no) — the
one place a natives jar is declared, in the same spirit as `models.csv`. Everything else either reads
it or is checked against it:

| Place | Relation to the list |
|---|---|
| `llama/CMakeLists.txt` | names the backend directory (`JLLAMA_BACKEND`: GGML flag → name; `metal` = Apple + `GGML_METAL`), writes to `src/main/natives/net/ladenthin/llama/<OS>/<ARCH>/<backend>/`, and -- through `cmake/jllama-build-info.cmake` -- writes `jllama-build.txt` and `jllama-sbom.json` there (plus `jllama-files.txt` on the modular platforms and in a module-only build); the build file's `classifier=` is derived from the directory and must equal the row's |
| `llama/pom.xml` `natives` profile | one `maven-jar-plugin` execution per row, **generated**: `python3 .github/check-natives.py pom` prints them; each also includes `META-INF/third-party/natives/**`, the license texts of `llama/legal/natives/` that the `natives-legal` execution copies next to the natives tree (`NOTICE.md` there is the index; the WebUI's npm texts come from `.github/webui-licenses.py`, which `build-webui` checks against the pinned `package-lock.json`) |
| `llama-platform/pom.xml` | depends on the rows with `platform=yes` |
| `publish.yml` build jobs | each uploads its tree as artifact `natives-<classifier>`; `package` waits for every one of them (transitively) but the macOS one, which `package-macos` waits for (see "macOS arm64") |
| `LlamaLoader.LIBRARY_BACKENDS` / `MODULE_BACKENDS` | must name every backend directory of their kind |
| the smoke sets | **derived**: one `llama-smoke-<os>-<arch>` per desktop platform with a library jar (no Android, no s390x: no runner) — `check-natives.py smoke-targets` prints them, `smoke-set <t>` the classifiers of one; `package` assembles each with `package-smoke-sets.sh` (the classes jar, its runtime dependencies, the platform's library jar and every GPU module jar of the platform) and uploads it; every target must be downloaded by a smoke job (`smoke-natives` rows, `smoke-natives-macos`), which `check-natives.py` demands |
| `examples/jbang/Chat.java`, `examples/server/pom.xml` | the JBang `//DEPS` lines name the classes jar and every `platform=yes` jar; the server example's `<llama.version>` and profiles follow the list — both held to the README's install version |
| `.github/check-natives.py` | runs in `code-style` (first minutes of every run); fails when any row of this table disagrees with the list — including CMake's backend names, the dependency allowlists and the README rows |
| `.github/merge-native-artifacts.sh` | reads the list: every listed `natives-*` artifact present, no other, each holding its library (or module) and nothing outside its directory, each with a `jllama-build.txt` naming a tag, the provenance keys and the row's classifier, next to a `jllama-sbom.json` naming the same classifier, a module directory holding nothing but its module, the `jllama-*.txt` lists and the BOM, no path claimed twice; writes `jllama-extras.txt` (sibling files loaded before the library, e.g. OpenVINO's `OpenCL.dll` on Windows -- never the files a build's own `jllama-files.txt` names, which are only extracted; each of those must exist) |
| `.github/package-smoke-sets.sh` | reads the list through `check-natives.py smoke-targets` / `smoke-set`: fails when a natives jar of a set was not built; also writes the glibc-floor set (`floor-set`) |
| the glibc-floor set | **derived**: the library rows whose directory promises a glibc floor (`nativedeps.GLIBC_CEILING`: the three Linux CPU jars) — `check-natives.py floor-set` prints them; `package` uploads them with the classes jar and its dependencies as `llama-glibc-floor`, and `smoke-glibc-floor` loads each on RHEL 8.10 (glibc 2.28, GCC 8's libstdc++) on its own architecture, s390x under qemu (`smoke-glibc-floor.sh`, `NativeLoadSmoke.java` in the UBI 8 OpenJDK 21 runtime image); `check-natives.py` holds the job's matrix rows to the set |
| `.github/verify-native-deps.py` | every library of a directory: exact dependency allowlist per library directory (`cpu`/`metal`) plus the files next to it; **the export set of every `jllama` library** (`JNI_OnLoad`, `JNI_OnUnload`, `Java_*`, `jllama_*` and nothing else -- `cmake/jllama-exports.map` on ELF and `cmake/jllama-exports-macos.txt` on macOS keep the statically linked llama/ggml/mtmd/BoringSSL symbols local, Windows exports only `dllexport`; before the lists the Linux library exported 14,220 symbols, 47 of them JNI), and for the Android OpenCL module (bionic + `libOpenCL.so` + `libggml-base.so`); denylist for the other GPU modules, each of which must import `ggml-base` and, as ELF, reach it only through run path `$ORIGIN` (an Android library carries no run path -- bionic's search path is the app's native-library directory -- and only a build-tree one fails there); the manylinux_2_28 builds (both Linux CPU jars, CUDA) held to `GLIBC_2.28`; every Android library 16 KB page-aligned (Google Play); every typeinfo name (`_ZTS*`) of the s390x libraries at an even address (see "Linux s390x"). Runs in `package` and on the staged AAR libraries |
| `.github/smoke-natives-jars.sh` (`package`, without the macOS jar, and `package-macos`, with all 23) | loads the real jars: classes + the natives jars at once, on the classpath **and** the module path; it passes `net.ladenthin.llama.backend` naming **every** module of the runner's platform, opt-in ones included, and the loader line must then name each -- so a module jar the loader skipped fails here, and this is also the only place in CI that loads an opt-in module at all |
| `.github/smoke-lib.sh` / `smoke-test-natives.ps1` | the model-backed smoke rows expect every module of the set **except** the opt-in ones (`optin` column), because the loader deliberately leaves those out -- it is the same list, read with one more condition |

**Adding a natives jar:** a row in `natives.csv`, the execution `check-natives.py pom` prints, a build
job uploading `natives-<classifier>` (`-DJLLAMA_MODULE_ONLY=ON -DGGML_<X>=ON` for a GPU module), the
backend name in CMake and in `MODULE_BACKENDS` / `LIBRARY_BACKENDS` if new, a README row, a profile in
`examples/server/pom.xml`. `check-natives.py` fails until they agree; nothing else needs touching — the
smoke sets follow by themselves (a new desktop OS/arch also needs its `smoke-natives` row, which
`check-natives.py` then demands). The checks are Python in `.github/buildcheck/` with unit tests (see
"Build checks, shared files and the release gate").

**Why the build jobs are not spawned from the list as one matrix** (considered and rejected): the 23
builds use genuinely different toolchains — dockcross images, the CUDA redist archives, ROCm pip
wheels, oneAPI, OpenVINO, `clang-cl` on arm64, qemu for s390x, three macOS variants — so a single
matrix job would be a web of `if:` conditions; and `needs:` on a matrix waits for every entry, so
each test job would wait for the slowest build (CUDA). The list removes the scattering that matters
(the packaging facts); a build job's only contract is its artifact name, and the merge check
enforces it.

**Module path.** Resources are looked up through the `ClassLoader`, never `Class.getResource`
(which only sees the own module's resources on the module path). Each natives jar declares
`Automatic-Module-Name: net.ladenthin.llama.natives.<classifier with _ for ->`. **Without it every
natives jar derives the module name `llama` from its file name and the JVM does not refuse to start —
it silently keeps the first one and drops the others' natives** (measured; `check-natives.py` holds
the name in every pom execution, and `smoke-natives-jars.sh` launches all 23 on the module path for
that reason). Nothing `requires` a natives module, so a module-path launch needs `--add-modules` (or
the natives jars on the classpath). `module-info.java` `requires` Jackson and SLF4J — it did not
before, so the classes jar never worked on the module path.

**Locally**, CMake writes into `llama/src/main/natives/` (git-ignored) -- a second build tree of the same checkout
(a counter-check build with one patch moved out) passes `-DJLLAMA_NATIVES_DIR=<dir>`, a natives root of its own
(`cmake/jllama-natives-dir.cmake`, the ctest `configure_checks` case `natives_dir_of_another_tree`; on the default its
configure rewrote the main tree's `jllama-build.txt` and `jllama-sbom.json` and its build the main tree's libraries);
surefire adds that directory
to the test classpath (`additionalClasspathElements`), so `mvn test` finds the library. `-P natives`
is CI-only (a local tree holds one directory); a missing directory there is caught by the merge
step, not by Maven.

## Modular natives: `JLLAMA_BACKEND_DL` (library jars) and `JLLAMA_MODULE_ONLY` (GPU module jars)

Every platform a GPU backend can join is built **modular**, the way upstream builds its own release
binaries (`GGML_BACKEND_DL`), and so is s390x, for its CPU variants (see "Linux s390x"): ggml and ggml-base as shared libraries, every backend a module ggml
loads at run time -- the CPU backend as one small `ggml-cpu-<level>` module per instruction-set
level where ggml has a variant list (`GGML_CPU_ALL_VARIANTS`: Linux and Android x86-64 / aarch64,
Windows x86-64), of which `ggml_backend_load_best` loads the best for the running CPU, and as one
`ggml-cpu` module where it has none (Windows arm64). Two CMake options:

- **`-DJLLAMA_BACKEND_DL=ON`** builds a **library jar**: `libjllama` (llama, mtmd, llama-common and the
  server static inside it), `ggml`, `ggml-base`, `ggml-rpc` and the CPU modules, all in one directory.
  The option refuses every other platform (`FATAL_ERROR`) and `BUILD_TESTING` (see "Where C++ tests
  run"), and on Windows x86-64 it refuses `cl.exe`/`clang-cl` with variants, because ggml's
  `if (NOT MSVC)` block drops 5 of the 14 x86 variants for both and `clang-cl` cannot build
  `alderlake` at all -- that jar is built with **plain clang**.
- **`-DJLLAMA_MODULE_ONLY=ON -DGGML_<X>=ON`** (implies the first) builds a **GPU module jar**: exactly
  one of `GGML_CUDA` / `GGML_HIP` / `GGML_SYCL` / `GGML_VULKAN` / `GGML_OPENCL` / `GGML_OPENVINO`, with
  `GGML_CPU OFF` and `GGML_RPC OFF`, and the configure `return()`s before the llama.cpp subdirectory
  and the `jllama` target exist -- the build produces the one module (`ggml-cuda`, `ggml-hip`,
  `ggml-sycl`, `ggml-vulkan`, `ggml-opencl`, `ggml-openvino`) into the backend directory, with
  `$<TARGET_FILE_NAME>` in `jllama-files.txt`, and nothing else. It links the ggml-base the same
  configure built, so its ABI is the library jar's of the same tag (what `jllama-build.txt` pins).
  Upstream's GPU zips do the same (`--target ggml-cuda` etc., Vulkan/OpenCL with `GGML_CPU=OFF`).

**What stays static**: macOS (`metal-macos-aarch64`: Metal is compiled into the library, upstream
ships macOS static too). s390x was static until 6.1.0 (one scalar `libjllama.so`, no GPU can join
it) and is modular now for its IBM Z CPU variants. There the loader extracts and loads a single file (plus `jllama-extras.txt`; the Metal shaders
are embedded, see "macOS arm64").

**Every directory carries `jllama-build.txt`** (`llama.cpp=<tag>`, the `JLLAMA_GIT_TAG` number of this
file's pin, `backend=`, `kind=library|module`), written with `file(GENERATE)`: the loader's build
check and the merge step's completeness check read it (see "Natives jars").

**And since the delivery roadmap (TODO.md) the file is the artefact's provenance record**, written by
`llama/cmake/jllama-build-info.cmake`: `llama.cpp.commit` (the upstream commit actually fetched),
`classifier` (derived from the directory, held to the `natives.csv` row by the merge step),
`jllama.version` (the `<parent>` version of `llama/pom.xml`, or `-DJLLAMA_VERSION=`), `jllama.commit`
(this repository's commit, `-dirty` with local changes, `GITHUB_SHA` as the fallback; a commit reconfigures the
build since 2026-12-07 -- HEAD, the branch, packed-refs and the index are configure dependencies --, so it is not
the value of the last configure, `configure_checks` case `build_info_follows_a_commit`), `patches` (the
ids of `llama/patches/*.patch` in order) and `patches.sha256` (one hash over `<name> <sha256>\n` per
patch, the lines the applier's stamp carries), `compiler`, `toolkit` (the vendor SDK a GPU module was
built against, probed per backend) and `signed` (`no` until the signature step exists). A CycloneDX
1.5 `jllama-sbom.json` next to it carries the same facts, with every patch as the llama.cpp
component's pedigree. `merge-native-artifacts.sh` requires every key and the BOM of every artifact;
`LlamaModel.getJllamaBuildInfo()` returns the map -- for a library loaded without the file (Android loads it by
soname) the same record compiled into the library, `jllama_build_record()` (`src/main/cpp/jllama_build_record.cpp`,
a translation unit of its own since the record changes with every commit; without `signed`, which the signing
after the build decides; since 2026-12-07, TODO A12) --, `Diagnose` prints one line per directory, and
`docs/patches.md` -- generated by `check-patches.py --render` from the patch headers, held current by `code-style`
(see "Local llama.cpp source patches") -- is the page the `patches=` ids point at. The `package` job and `attest-snapshot` / `attest-release` (every
file of the signed publication, see "Signed publication") additionally attest build provenance
through `actions/attest-build-provenance` (Sigstore): `gh attestation verify --owner bernardladenthin
<file>` proves a natives jar, a jar, a pom or an AAR came out of this workflow at a given commit, which
the `.asc` alone cannot (it proves the key, not the build). The reactor's `cyclonedx-maven-plugin`
attaches a `cyclonedx` json classifier to every Maven module for the Java side.

Before 6.0.0 each jar was **one** library for one level -- x86-64 the Haswell baseline (x86-64-v3,
a block that forced `GGML_AVX2` & co.: a CPU without AVX2 died with SIGILL, a JVM crash and not an
exception, at the first matrix multiplication, and AVX-512/VNNI/AMX stayed unused on CPUs that have
them), aarch64 plain ARMv8 -- and the GPU jars were complete libraries with the CPU backend linked
in, tried one after the other (`JLLAMA_CPU_VARIANTS`, the two-stage predecessor of this; the
measurements behind the Windows step are in `docs/handover/local-agent-report-b11538-windows.md`).

- **ggml, llama and mtmd become shared; llama-common stays static.** `FetchContent_MakeAvailable`
  is pointed at a non-existent `SOURCE_SUBDIR`, so it only fetches and patches; ggml is then added
  first with `BUILD_SHARED_LIBS ON` (llama.cpp skips its own `add_subdirectory(ggml)` when a `ggml`
  target exists; a module-only build never adds llama.cpp). **Layer A of the delivery roadmap
  (TODO.md)** then adds llama.cpp's root with `BUILD_SHARED_LIBS ON` and `LLAMA_BUILD_COMMON OFF`
  -- `src/` gives `libllama.so`, upstream's own C API (`llama.h`) from the patched source, exactly
  the file upstream's release zips ship -- and afterwards `vendor/cpp-httplib` plus `common/` with
  it `OFF` again, because upstream's `common/CMakeLists.txt` follows `BUILD_SHARED_LIBS` like
  `src/` does and llama-common is a C++ library (no stable ABI, `WINDOWS_EXPORT_ALL_SYMBOLS` when
  shared) whose only consumer here is the server code compiled into `jllama`. `common/` reads the
  build-info values (`b<number>-<hash>`, compiler, target) and the version pair from the root's
  directory scope, which is not visible from ours, so the configure sets them itself from the
  fetched tree (or from the archived tree's patch stamp, see "Source archive"; a shallow clone takes the
  pin's number, see there too). `mtmd` is added in
  its own block as before, shared in this build (`libmtmd.so`, `mtmd.h`). Both are unversioned like
  ggml and get the `$ORIGIN` run path; the configure refuses a `llama`/`mtmd` that came out static or
  a `llama-common`/`cpp-httplib` that came out shared (one more file to ship). On the static
  platform (macOS) all of it stays inside `libjllama`. **Every ggml default llama.cpp's own
  CMakeLists changes before its `add_subdirectory(ggml)` is repeated** -- `GGML_LLAMAFILE_DEFAULT`
  and `GGML_CUDA_GRAPHS_DEFAULT` at b12431 (unchanged since b11639) -- because adding ggml first skips that block; re-check with
  `grep -n _DEFAULT CMakeLists.txt` at the new tag on every bump. The second one was missing once:
  ggml's own default for CUDA graphs is OFF, and a CUDA module built without it lost two thirds of
  its token generation (265.6 -> 88.8 tg128 on an RTX 3070, prompt processing -20%; Vulkan, which
  has no equivalent, lost nothing). `ggml` and `ggml-base` are built **unversioned** (`VERSION` /
  `SOVERSION` cleared: the loader extracts plain files, so file name, SONAME and `DT_NEEDED` must
  agree).
- **The library directory holds 20 files on Linux, Android and Windows x86-64**: `libjllama.so`,
  `libllama.so`, `libmtmd.so`, `libggml.so`, `libggml-base.so`, 14 `libggml-cpu-<level>.so` (`x64`,
  `sse42`, `sandybridge`, `ivybridge`, `piledriver`, `haswell`, `skylakex`, `cannonlake`,
  `cascadelake`, `cooperlake`, `icelake`, `zen4`, `alderlake`, `sapphirerapids`) and
  `libggml-rpc.so`; **14 on Linux aarch64** (8 modules, `armv8.0_1` to `armv9.2_2`: dotprod, fp16,
  SVE, i8mm, SVE2, SME); **9 on Linux s390x** (3 modules: `z13`, scalar, `z15` with VXE2, `z16` with
  VXE2 + NNPA; see "Linux s390x"); **13 on Android aarch64** (ggml's own Android list of 7, `android_armv8.0_1`
  to `android_armv9.2_2`); **7 on Windows arm64** (one `ggml-cpu.dll`) -- ELF with run path
  `$ORIGIN` only, **except on Android,
  where the libraries carry no run path at all**: CMake's Android platform drops the flag
  (`Modules/Platform/Android.cmake`, "Android reportedly ignores RPATH"; dockcross's toolchain file
  sets `CMAKE_SYSTEM_NAME Android`), so `INSTALL_RPATH "$ORIGIN"` writes nothing there, and none is
  needed -- bionic resolves the siblings through the app's native-library directory, the lookup
  `System.loadLibrary` itself uses, which `test-android-emulator` proves on the device.
  `verify-native-deps.py` therefore accepts an absent run path on Android (a build-tree path still
  fails); the first full run of the modular natives (38065017595) applied the desktop rule there and
  failed 27 libraries that load fine. `jllama-files.txt` lists everything besides
  `libjllama`; `LlamaLoader` extracts them next to it **without loading them** (`BACKEND_FILES_FILE`,
  the counterpart of `jllama-extras.txt`, which loads). `JNI_OnLoad` then calls
  `ggml_backend_load_all_from_path(<its own directory>)` (found via `dladdr`, on Windows
  `GetModuleHandleExW` + `GetModuleFileNameW`, handed over as **UTF-8** -- a path with an umlaut loaded
  nothing as ANSI, and no error was logged): ggml's default searches next to the executable, which
  here is `java`. That call also picks up the GPU modules the loader put there.
- **Windows specifics.** There is no `$ORIGIN`, so the four libraries `jllama.dll` links
  (`ggml-base.dll`, `ggml.dll`, `llama.dll`, `mtmd.dll`, in that dependency order) are left out of
  `jllama-files.txt` and named in `jllama-extras.txt` instead, which
  `LlamaLoader` loads by full path **before** `jllama.dll` (otherwise Windows resolves the import from
  `java.exe`'s directory or `PATH`, where a foreign llama.cpp install can answer); CMake writes that
  file itself, byte-identical to what `merge-native-artifacts.sh` derives, so a local build is
  loadable without the merge step (before, 57 Java tests failed on the load). A GPU module whose
  runtime is missing fails silently (`SEM_FAILCRITICALERRORS`, ggml logs it at `GGML_LOG_DEBUG` only),
  which is why `JNI_OnLoad` logs the backend registry and the devices ggml ends up with at INFO. And
  the plain-clang jobs (this CPU job, the ROCm module) cache through sccache only because
  `llama/cmake/msvc-runtime-gnu-clang.cmake` keeps CMake's `-Xclang` runtime flags off their TUs (see
  "sccache on every Windows Ninja job"); before it every TU was a miss and the ROCm job built for
  3-4 h on every run.
  **And the `windows-2025` runners are a CPU lottery** (an AMD EPYC 7763 and an Intel Xeon
  6973P-C in two consecutive runs), so which CPU module `ggml_backend_load_best` picks in a Windows
  test or smoke job -- `haswell` on the AMD box, `sapphirerapids` with AMX on the Intel one --
  differs per run. That is how `patches/0018` (the AMX buffer freed with `free()` after
  `_aligned_malloc()`) stayed invisible through the first full run and killed the second.
- **Android loads by soname, not by directory.** `System.loadLibrary("jllama")` finds the AAR's
  `jni/<abi>/` through the app's native-library search path, and the directory itself is not
  reliably known (an app's libraries may stay inside the APK, `extractNativeLibs=false`), so
  `ggml_backend_load_all_from_path` cannot be used. CMake generates `jllama_modules.h` with the
  sonames of the build's CPU modules and of `ggml-rpc` (`JLLAMA_CPU_MODULE_SONAMES` /
  `JLLAMA_OTHER_MODULE_SONAMES`) and defines `JLLAMA_MODULES_BY_SONAME`; `JNI_OnLoad` then
  `ggml_backend_score`s every CPU module by name, loads the best, loads the others, and tries the GPU
  candidates `libggml-opencl.so` and `libggml-vulkan.so` by name -- present when the app packages the
  OpenCL AAR (or a future Vulkan one), absent otherwise, logged either way -- to logcat too (tag
  `jllama`, with dlopen's reason; since 2026-12-07, TODO A3), since an app's stdout and stderr go
  nowhere and no Java logger exists before `JNI_OnLoad`. The CPU AAR therefore
  carries every `.so` of the directory under `jni/<abi>/`, and the OpenCL AAR holds the one module
  and depends on the CPU AAR (see "Android AAR + Kotlin façade").
- **The extraction directory is keyed by the build and the module set**
  (`LlamaLoader.extractionDirectoryName`: `jllama-backend-<backend>-<CRC and size of the library's
  jar entry>-b<CRC of the jllama-build.txt next to it>[-m<hash of the module jars>]`; the build file's
  part since 2026-12-06, TODO Ld7: a build that changed only ggml left `libjllama` as it was), because
  it is shared between JVMs and holds many files.
  Keyed by the backend alone, a JVM running another jllama build wrote into the directory of a
  running one; on Windows that replaces exactly the modules the first JVM scored and unloaded again
  (which ones depends on the CPU) and leaves a mixture of two builds for the next start -- measured
  with upstream's DLLs. **And it is reused across starts**: `cleanup()` spares the directories of the
  builds on the classpath (`extractionDirectoriesOfThisClasspath`, computed before anything is
  extracted, module set included), nothing is registered for `deleteOnExit` any more, and
  `extractFile`'s reuse branch -- compare the file with the jar byte for byte, write only what
  differs, atomically -- does the rest, so a second start copies nothing (18 files, ~1 s with an
  on-access scanner on Windows, on every JVM start before; the same for every surefire fork). What
  `cleanup()` removes: the flat files of the pre-6.0.0 layout, and the directory of a build that is
  **not** on this classpath once it is older than `STALE_EXTRACTION_AGE` (10 min) and no JVM holds it
  in use -- a start takes a shared lock on the directory's `jllama-in-use.lock` before its first file
  and keeps it for its life (`holdInUse`), and the sweep deletes only a directory whose lock file it can
  lock exclusively, its entries first and the lock file last (since 2026-12-07, TODO Ld6: the sweep read
  the age, and a JVM of that build that started right after touched the directory and extracted into it
  while the sweep deleted its files; a directory without the file, from a JVM before it, is decided by
  its age as before; a start whose directory a sweep removed after it prepared it makes it again before it
  holds it, `InUseLockAcrossProcessesTest` holds the lock across two JVMs); a start also touches its
  directory's mtime before extracting; every delete is
  best-effort, and a DLL a running JVM holds is locked on Windows and stays
  (the modules ggml scored and unloaded are not, and may go -- that JVM no longer needs them, and
  the next start of its build re-extracts exactly the missing ones). The `<name>.<digits>.tmp` a JVM that died
  mid-copy left in a kept directory goes when a start prepares the directory, once it is
  `STALE_EXTRACTION_AGE` old (since 2026-12-06, TODO Ld10; no sweep reached it before). Isolating the extraction per
  process was considered and rejected for the same reason: a per-build directory shared by every JVM
  of that build, with content-checked reuse, is the cache; a per-process one would copy on every
  start again. **The directory is only used when it can be trusted** (`prepareExtractionDirectory`, since
  2026-11-29, TODO Ld2): its name is computed from the public jars, so on a machine several users share
  another user can create it first -- a link to a directory of theirs (it was followed, and ggml loaded
  a module they had put next to the natives), a directory of theirs (its mtime could not be set, which
  failed every start of everybody else), a file. The loader creates it `rwx------` and uses it only when
  it is no link, a directory, and (POSIX) owned by this user; a directory of this user that others can
  write to is locked (`withoutWriteRightsOfOthers`) and then emptied, so the reuse survives; otherwise it
  extracts into a fresh `createTempDirectory` of this JVM (not reused, swept once stale) and says so on
  stderr. The cleanup sweeps only directories of this user and locks each before it lists it, so nobody
  can swap an entry for a link between the check and the delete. `BackendLoadTest` (a link, a file, a
  group-writable directory with a planted module, and as root another user's directory) and
  `LlamaLoaderTest` (another user's stale directory is not swept), each red before.
- **RPC is a module too** (in the library jar; a module-only build has `GGML_RPC OFF`), so
  `rpc_bridge.cpp`/`rpc_support.hpp` resolve its four entry points through
  `ggml_backend_reg_get_proc_address` (`rpc_proc<>()`, as upstream's `common/arg.cpp` does) in every
  build.
- **Built in manylinux_2_28** (AlmaLinux 8, gcc-toolset-14, glibc 2.28): x86-64 in the dockcross
  image the CUDA job already used, aarch64 natively on `ubuntu-24.04-arm` inside the pypa image
  (`.github/manylinux/manylinux_2_28-aarch64`, see "Linux aarch64"); the s390x libraries are
  cross-compiled against the pypa s390x image as a sysroot (see "Linux s390x"). manylinux2014's GCC 10
  lacked `-mavxvnni` and `-mamx-tile` (`alderlake`, `sapphirerapids`; ggml does not check). The glibc
  floors meet at **2.28**: x86-64 rises from 2.17, aarch64 falls from ~2.39, s390x from 2.38.
  `verify-native-deps.py` reads every library's version-needs table and holds these directories (and
  CUDA) to `GLIBC_2.28`, `GLIBCXX_3.4.25` and `CXXABI_1.3.11` (the system libstdc++ of manylinux_2_28
  is GCC 8's; gcc-toolset links the rest from `libstdc++_nonshared.a`); the modules themselves
  reference `GLIBC_2.27` at most (measured in the image). `smoke-glibc-floor` loads each of the three
  CPU jars on RHEL 8.10.
- **Two `ctest`s in a modular build job, `c_abi` and `c_abi_implicit`, and no `jllama_test`**: `jllama_test` calls the
  CPU/RPC backends directly, so the option refuses `BUILD_TESTING`; what a library-jar build does
  run (`JLLAMA_C_ABI_TEST`, on by default, not when cross-compiling -- s390x excepted, which runs it under its toolchain's qemu) is `src/test/c/test_c_abi.c`
  -- plain C11, linked against `libjllama` and the shared `llama` and `ggml-base`, no JNI, no C++: it calls
  `ggml_backend_load_all_from_path` on the natives directory, `llama_backend_init`, requires at
  least one device (the CPU module must have loaded), prints `llama_print_system_info`, multiplies
  quantized weights through the CPU module ggml chose against a reference from ggml-base's
  dequantization (`src/test/c/kquant_matmul.h`: the K-quants since b12567, Q4_0, Q4_1, Q5_0, Q5_1,
  Q8_0, MXFP4, IQ4_NL and IQ4_XS since b12831 rewrote their s390x kernels, and Q1_0, with activations
  every quantizer reproduces exactly, the same moved off their integers by a quarter or three eighths
  of a step (which holds the activation quantizer's rounding direction: a truncating Q8_0/Q8_1
  quantizer passed the plain grid), random K-quant activations kept away from every rounding boundary,
  an extreme pattern at the 16-bit lanes' limit, one, two, seven and eight columns (eight reach x86's tiled
  kernel of the K-quants and IQ4_XS) and the CPU_REPACK buffer, which a CPU with AVX2, DOTPROD or VXE has to
  use for some type -- over 64 rows for one, seven and 24 columns (24 reach gemm's main loop of 16 columns),
  on three threads and on one, whose call spans several groups of interleaved rows, and MUL_MAT_ID over the repacked experts on both paths of `patches/0022`'s switch (TODO G4: a gather broken in the batched path fails it); `c_abi_implicit` runs
  the same check on the module the C API's own load chose; on
  s390x under qemu the `z15` module, its VXE dot products and llamafile's `tinyBLAS_QK_VXE` /
  `tinyBLAS_Q0_VXE` -- the latter only for even row and column counts, hence six rows --, which
  nothing else in CI reaches, and `build-linux-s390x` sets `JLLAMA_C_ABI_REQUIRE_CPU_FEATURE=VXE`, so
  the check fails should ggml load the scalar module instead), then loads
  and tokenizes a model through upstream's API and answers a completion through `jllama_model_load` /
  `jllama_completions` -- the C++ suite's random llama model (`tiny_llama_gguf.hpp`), which the helper
  `src/test/c/write_c_abi_model.cpp` (linked against the shipped `ggml-base` only) writes as the ctest
  fixture `c_abi_model`, or the file `JLLAMA_C_ABI_MODEL` names at configure time; ctest runs a
  fixture's setup with `-R '^c_abi$'` as well; `c_abi_implicit` is the same program without its own
  module load (see "The C API", `backend_modules.cpp`). `build.sh`/`build.bat` run `ctest -R '^c_abi(_implicit)?$'` after
  every build that registered it (a library-jar build that did not register it fails there, `--no-tests=error`), so the first thing proven about a library jar is that upstream's
  C API in it works without a JVM (layer A). `test-cpp-linux-x86_64`, `test-cpp-linux-aarch64`,
  `test-cpp-windows-x86_64` and `test-cpp-windows-arm64` build the default static library with the
  tests, each with the compiler of the shipped build. The Java suite (`test-java-linux-x86_64`,
  `test-java-windows-x86_64`, the langchain4j integration job through `-Dnet.ladenthin.llama.lib.path`,
  the smoke sets) runs real inference through the modular build -- a load alone proves little: in the
  Windows measurement every crash came after a successful load with a correct device count.
- **The natives-jar checks know directories with many files**: `merge-native-artifacts.sh` requires
  every file `jllama-files.txt` names and keeps them out of `jllama-extras.txt`; `verify-native-deps.py`
  checks every library and allows a sibling as a dependency only through `$ORIGIN`; `package-fatjars`
  is gone with the fat jars.
- **Measured.** Locally (GCC 13, a Xeon with AVX-512 + VNNI, no VBMI/BF16): the x86-64 directory is
  36 MB (13.4 MB zipped), `libjllama.so` 15 MB of it; ggml picked `cascadelake`, and with the AVX-512
  modules removed it fell back to `haswell` (skipping `alderlake`, whose AVX-VNNI the CPU lacks).
  On a Ryzen 7 5800H (Zen 3; upstream's b11476 Windows binaries, Qwen3-0.6B Q4_K_M, 8 threads):
  `haswell` 313 t/s pp512 and 14.3 t/s tg128, the plain `x64` module 30.0 and 8.8 -- a baseline-only
  build would be unusable for prompt processing, and the 14 x86 modules together are ~20 MB. The gain
  on AVX-512/AMX hardware was measured on 2026-10-11 (Granite Rapids, Zen 4, Graviton 4:
  `sapphirerapids` +148 % prompt processing over `haswell`, `zen4` +35 %;
  [`docs/benchmarks/cpu-backend-modules.md`](docs/benchmarks/cpu-backend-modules.md)). The module-only path was verified locally with
  a real `libggml-opencl.so` (OpenCL headers + ICD loader staged in the sandbox): put next to the
  modular CPU library by the loader, ggml registered the OpenCL backend with the ICD loader on
  `LD_LIBRARY_PATH` ("3 backend(s) registered") and silently ran on the CPU without it; with
  `-Dnet.ladenthin.llama.backend=cpu` the module stayed out and a separate extraction directory was
  used. The GPU jobs themselves (12 module-only builds) are proven by the CI run.

## Build checks, the shared CI and the release gate (`.github/buildcheck/`, bernardladenthin/actions)

The pipeline's static checks are **stdlib-only Python** in two places. What the four Java
repositories (java-llama.cpp, BitcoinAddressFinder, srcmorph, streambuffer) share lives once in
[bernardladenthin/actions](https://github.com/bernardladenthin/actions) -- the `actionlib` library,
composite actions for single steps, reusable workflows for whole jobs and templates for the files
every repository must carry -- and this repository pins it by commit (`uses:
bernardladenthin/actions/<common|java>/<action>@<commit> # v1.x.y`; Dependabot moves the pin). Until
2026-10 that code was four byte-identical copies held together by `.github/shared-files.sha256` per
repository. What only this repository needs stays in `.github/buildcheck/`, with unit tests in
`.github/buildcheck/tests/` (`python3 -m unittest discover -s .github/buildcheck/tests -t .github`,
from the repo root; they run in the `repository-checks` job). The `.github/*.py` scripts are thin
command-line wrappers around it, so every check can be driven with literal inputs in a test --
including the ELF/PE/Mach-O parsers (synthesized binaries). `natives.py` reads the job graph with
actionlib's workflow parser: `.github/buildcheck/__init__.py` finds actionlib on `PYTHONPATH`
(`common/setup` in CI), in `ACTIONS_DIR`, or in a checkout next to this repository (`../actions`),
and `natives.py` imports it only in the checks that need it, so `check-natives.py smoke-targets` /
`smoke-set` run without it. Nothing uses PyYAML: the runners do not guarantee it, and the checks only
need the job graph, which the workflow parser reads from the two shapes these workflows use and
rejects anything else loudly.

| Module (here) | CLI | What it checks |
|---|---|---|
| `natives.py` | `check-natives.py` (`code-style`) | everything that names a natives jar agrees with `natives.csv` (see "Natives jars"); and the README's OpenVINO rows name the release (and, for Linux, its versioned soname) both archives of publish.yml are of |
| `models.py` | `check-natives.py` | every `*_MODEL_NAME` of publish.yml's `env:` is a filename of `models.csv` |
| `patches.py` | `check-patches.py` (`code-style`) | every hunk of `llama/patches/*.patch` declares exactly the lines it carries -- the half `git apply --check` does not see (see "Local llama.cpp source patches"); and `docs/patches.md` is what `check-patches.py --render` generates from the patch headers (a stale page fails, as does a patch whose first line names no area) |
| `nativedeps.py` | `verify-native-deps.py` (`package`, `package-android-aar`, `build-linux-s390x`) | dependency allowlists, 16 KB Android alignment, every s390x typeinfo name at an even address |
| `hipoffload.py` | `verify-hip-offload-compressed.py` (the two ROCm jobs) | no uncompressed GPU code bundle |
| `aarpoms.py` | `verify-aar-poms.py` (`package-android-aar`, on the poms in mavenLocal) | both AAR poms carry exactly the core's compile-scope dependencies, at its versions and at `compile` (plus the CPU AAR, `type aar`, in the OpenCL one) |
| `postrelease.py` | `post-release-check.py` (`post-release.yml`, after the release) | the published natives jars against `natives.csv`, their provenance with `patches.sha256` recomputed from the tag, the source archive's stamp and reproducible pack, the AAR invariants and poms, the cache-free tag build (docs/post-release-check.md, checks 3, 8, 9, 13, 14) |
| `webuilicenses.py` | `webui-licenses.py` (`build-webui`, and `webui-licenses.yml` on every pull request and push) | the WebUI's npm license texts cover the pinned lockfile (digest over LF line ends) and its imports, those of Llama UI's sources in `ui/lib/ui` (b12480), Llama Voice's in `ui/lib/voice` (b12587, none yet) and Llama Harness's in `ui/lib/harness` (b12688, none: it has no dependencies) Llama Hugging Face's in `ui/lib/huggingface` (b12811) and Llama MCP's in `ui/lib/mcp` (b13100: the MCP client, whose SDK `@modelcontextprotocol/client` 2.4.0 replaced `@modelcontextprotocol/sdk` 1.x) included; a package npm resolved from a GitHub commit instead of the registry (`llama-brand` from b12316 to b12520: the logo and favicons, CC BY-NC with a `BRAND-USAGE.md` that permits redistribution with software; from npm since b12521) is read from GitHub's archive of that commit, and a branch name or another host is refused; a package whose license joins several with AND brings the license files of its parts below its root too (`llama-brand`'s `css/LICENSE`, MIT, and `fonts/OFL.txt`, OFL-1.1), a package under one license only its root files; `check_reuse` holds `REUSE.toml`'s annotation of `THIRD-PARTY-LICENSES.txt` to the licenses `packages.csv` lists (and each to a text in `LICENSES/`), which `reuse lint` cannot see; it fails every run -- until the release run of v6.0.0 it only warned outside a release tag, and a stale list surfaced there first; `check_reuse` holds the annotation both ways since 2026-11-19 (a license no package has any more, Unlicense after b12541, was declared unseen), and `check_notice` holds `NOTICE.md`'s WebUI npm row (total, the count per license, the packages without a license field or file) to `packages.csv`, which kept the numbers of an older lockfile |

| Action (bernardladenthin/actions) | Job here | What it checks or does |
|---|---|---|
| `common/check-templates` | `repository-checks` | the files this repository carries equal their templates (`.github/actions-config.json`, `templates`) |
| `common/check-release-gate` | `repository-checks` | every job gates **both** publish jobs, unless `.github/release-gate-exemptions.txt` names it with a reason |
| `common/check-run-scripts` | `repository-checks` | every bash `run:` script of the workflows and local actions parses (`bash -n`) |
| `common/check-artifact-timeouts` | `repository-checks` | every `upload-artifact` / `download-artifact` step carries `timeout-minutes: ${{ fromJSON(env.ARTIFACT_TIMEOUT_MINUTES) }}`, and its workflow's top-level `env` reads the repository variable `ARTIFACT_TIMEOUT_MINUTES` with the default 20 ([`../workspace/policies/ci-artifact-timeouts.md`](../workspace/policies/ci-artifact-timeouts.md)): in Publish run 42675444364 an upload hung for hours, with GitHub's 360 minutes the only limit, while the longest transfer measured over two complete runs took 18 s |
| `common/check-dependabot` | `repository-checks` | every entry of `.github/dependabot.yml` runs `weekly` on `day: saturday` and has a group (the groups `maven`, `gradle` and `github-actions`: minor and patch together, a major update stays a pull request of its own), so a week of updates is one merge and one run of this pipeline on `main` |
| `java/check-maven-versions` | `repository-checks` | **warns** where a Maven dependency or plugin is used in another version than in a sibling repo |
| `java/check-publication` | `repository-checks` | the publication jobs are wired as documented; a dry run of `.github/release-assets.json` collects what it promises |
| `java/check-release-ref`, `java/finalize-publication`, `java/publish-central`, `java/publish-github`, `java/attest-publication` | `check-snapshot` / `check-tag`, the publish jobs, the six consumers | the signed publication (see "Signed publication") |
| `java/audit-publication` | `audit` of `post-release.yml` | the published release from the outside: the run and its jobs, the files against the contract, Maven Central (polled), the signatures with the release key from a keyserver, every file's provenance, the bytecode floors, the next version (`post-release` in `.github/actions-config.json`) |

**The post-release check (`post-release.yml`).** Runs after a successful Publish run dispatched on a
`v*` tag, and by hand with a tag: `audit` (the action above, then `post-release-check.py` on the
downloaded files) and `consumer` (per platform: `post-release-consumer.sh` resolves `llama-platform`
from Central into an empty local repository, then the server smoke on Java 8, and on Linux x86-64
`post-release-webui.sh`). Tools from the default branch, the release's facts from a checkout of the
tag in `release/`. It is not in the release gate -- it runs after the publication, on what was
published (docs/post-release-check.md).

**Dependabot pull requests do not run the pipeline.** `startgate` carries `if: github.event_name != 'pull_request' || github.actor != 'dependabot[bot]'`, and every job needs it, so a pull request Dependabot opens or rebases skips every job. Such a run gets none of the repository's secrets -- no Depot cache, no `HF_TOKEN` -- so it built every native jar cold, and Dependabot rebases each of its pull requests on every change of `main`. The merge to `main` runs the pipeline; a push of a person to the branch, or a dispatch on it, runs it too.

**The release gate.** A job nothing waits for can go red while a release still ships — the natives
builds `package` once forgot to wait for, and the aarch64 fat jars that were signed and attached
without any job launching them, were both that shape. So "not gating" is a written decision: a line
`<job>: <reason>` in `.github/release-gate-exemptions.txt`. The check fails both ways — a job neither
gating nor listed, and a listed job that gates after all (a stale exemption hides the next job of that
name). Introducing it found `vmlens` gating nothing in all four repos; it now gates both publish jobs.

**The files every repository carries (templates).** Community files, `LICENSES/{MIT,Apache-2.0}.txt`,
`.editorconfig`, `.gitattributes`, `.java-version`, `.mvn/jvm.config`, `lombok.config` (here
`llama/lombok.config`, the `relocate` entry), `scorecard.yml`, `claude.yml`,
`claude-code-review.yml` and the callers of the reusable workflows (`codeql.yml`,
`dependency-submission.yml`, `reuse.yml`, `osv-scanner.yml`) are templates in bernardladenthin/actions;
`common/check-templates` fails when a copy here differs (up to the repository name and the action
pins, which Dependabot moves per repository). To change one, change the template there and run
`python3 -m actionlib.common.templates --write` here (with its `lib/` on `PYTHONPATH`). This repository
excludes `sonarqube.yml` (its analysis is its own), `.mvn/settings.xml`, `CITATION.cff` and
`dependabot.yml`: the template reads the root POM only, and this repository's own file also names the
standalone Maven projects (`/llama-atmosphere-agent`, `/examples/server`), the Gradle builds
(`/android-llmservice`, `/.github/android-consumer-test`) and the composite actions, and ignores Kotlin
from 2.4.30 on, which CodeQL cannot extract. `GRADLE_VERSION` in `publish.yml`, the native tools' pins and
the models stay unseen by Dependabot.

**Maven versions across the four repos.** They pin the same build tooling and Dependabot bumps each
repo on its own, so the versions drift one pull request at a time; `java/check-maven-versions`
compares every `groupId:artifactId` the POMs use (plugins, dependencies, annotation-processor paths,
and the formatter version Spotless is configured with -- `${...}` resolved) with the default branches
of the `java-maven` family and **warns** per difference. Warnings only, because a bump lands in four
pull requests and the first one merged must not turn the other three red; the repos' own artifacts
(`net.ladenthin:*`, `ignore-groups`) are left out. It compares what is used, not property names: those
differ between repos and include values that must differ (`maven.compiler.release`). **The POM list
of this repository is `maven-versions.poms` in `.github/actions-config.json`** -- a new module's POM
goes there, and only there: a sibling reads it from this repository's configuration (here also
`examples/server/pom.xml`, whose `exec-maven-plugin` sat two patch releases behind the reactor's unseen
until it was listed). It also compares the Kotlin Gradle plugins of every `*.gradle.kts` with the Kotlin
the POMs use (`org.jetbrains.kotlin:*`): Dependabot's maven and gradle
ecosystems propose the two in pull requests of their own (until 2026-12-23 it did not read the Gradle files
at all, which is how the Compose compiler plugin stayed at 2.4.20 while the POMs went to 2.4.21).

**Run scripts parse.** A cleanup once lost the trailing ` \` of six continued lines in `publish.yml`
-- each left a line starting with `||`/`&&`, a syntax error in a step only a native build, the AAR job
or the snapshot release reaches. actionlint did not see it (it parses scripts only with shellcheck
installed), `bash -n` sees every one. So `common/check-run-scripts` runs `bash -n` over every `run:`
script of `.github/workflows/` and `.github/actions/*/action.yml` that runs in bash, deciding the
shell as the runner does (step `shell:`, job then workflow `defaults.run.shell`, else PowerShell on a
`windows` runner and bash elsewhere; a matrix/input runner is Windows only where the step's `if:` says
`runner.os == 'Windows'`). pwsh/powershell/cmd/python are skipped, an unknown shell is an error.

**And the workflows must parse as YAML (`code-style`, first step).** None of the checks above reads the
files as YAML -- the workflow parser and the run-script check read the two-space layout on purpose,
and a run script that parses in bash tells nothing about the document around it. So a step `name:`
with an unquoted `: ` inside it (`(full history: the commit count is checked)`, a plain scalar that
YAML reads as a nested mapping) passed every check, `code-style` included, and failed the **whole**
run of the 6.0.0 merge (38807436221) before a single job started: zero jobs, the run named after the
file path, `gh run view` saying "workflow file issue". The step loads every `.github/workflows/*.yml`
and `.github/actions/*/action.yml` with PyYAML (preinstalled on the Ubuntu runner, `pip install
--user` as the fallback) and fails on the first file that does not parse. It stays out of
`buildcheck/`, which is stdlib-only by design; a colon in a step name is best avoided rather than
quoted.

**License of `.github`:** every file there is `MIT OR Apache-2.0` -- the license of
bernardladenthin/actions, so a file can move between them without a second header -- except the
third-party ones annotated in `REUSE.toml` (the generated dockcross wrappers, the JNI headers).

**Composite actions (`.github/actions/`).** The shared ones are in bernardladenthin/actions (see
above and "Signed publication"); the local ones are this repo's own: `fetch-models` (`.github/fetch-models.sh`: the models of
the features a job names, from Hugging Face with `HF_TOKEN`, SHA-256 checked; the one place a job gets
its models — 9 call sites, plus the reusable `java-tests.yml` and `post-release.yml`) and
`install-sccache-windows` (10 call sites; the caller keeps `if:` and `continue-on-error`),
`build-core` (parent + `llama`, optionally more modules, built without tests/checks/javadoc/signing,
`install` or `package` -- the one copy of that skip-flag list, 9 call sites) and
`publish-cpu-aar-local` (download + stage the Android CPU natives, publish the CPU AAR to mavenLocal;
the emulator test and the two llmservice jobs). Composite actions for steps; for whole jobs, the two
shapes below.

**Reusable workflow for the macOS/Windows Java tests (`.github/workflows/java-tests.yml`).** The
three macOS arm64 test jobs and the two Windows x86-64 ones were five copies of one job differing in
the runner, the natives artifact, one Maven flag and the failure-artifact name. They are now five
**callers** (`uses: ./.github/workflows/java-tests.yml` + four `with:` inputs) that keep their ids,
names and `needs`, so `package`, the release gate and `check-natives.py` see the same graph; the
OS-specific steps (memory report, core dumps vs. WER minidumps) are chosen inside by `runner.os`.
Two constraints shaped it: a called workflow sees **none** of the caller's `env:`, and `with:` cannot
read `env` — which is why the JDK version moved to **`.java-version`** (`setup-java`'s
`java-version-file`, used by every job and by `codeql.yml`/`sonarqube.yml`, so one file names it)
and why the callee needs no model names (the tests default to the CI model set). The Linux x86-64
test job stays inline: it differs in far more than inputs.

**Matrix for the natives smokes (`smoke-natives`).** See "Smoke sets" below. A matrix and not a
reusable workflow, because the rows differ only in data (target, runner).

**Check names changed with both** — a called job shows as `<caller name> / Java tests`, a matrix row
as `Smoke test natives jars (<target>)`. That was measured, not assumed, before doing it:
none of the four repositories has a required status check (each has only a ruleset — no deletion,
no force push, PR required — and classic branch protection is off), so no setting pins a check
name. Should required checks ever be added, name these new forms.

## Where C++ tests run: one build per shipped artifact

**The policy, which was implicit until it was written down here and therefore re-guessed at every
new job:**

> **One build per shipped artifact. The C++ tests ride along in that same job wherever the shipped
> configuration can host them, and get a job of their own only where it cannot. The risks that are
> specific to a configuration the tests cannot run in are covered by the layers that *can* see
> them -- the packaging check and the Java suite against the real artifact.**

Today that means 1 job builds a shipped artifact **and** runs `ctest` (`build-macos-arm64-metal-15`
-- the one static platform; every modular library-jar job additionally runs the one plain-C test
`c_abi` against the shared `llama` it ships, see "Modular natives", the s390x one under qemu) and 9
only test
(`test-cpp-linux-x86_64`, `test-cpp-linux-x86_64-asan` -- the same build under AddressSanitizer,
LeakSanitizer and UndefinedBehaviorSanitizer, see below --, `test-cpp-linux-aarch64`, `test-cpp-linux-s390x`, `test-cpp-windows-x86_64`,
`test-cpp-windows-arm64` -- forced, see below -- plus `build-windows-x86_64-msvc`, the MSVC
toolchain build that ships no jar since the modular natives but still runs `ctest` and the Java
suite, and `build-macos-arm64-metal` and `build-macos-arm64-no-metal`, whose artifacts are not
shipped at all). The 12 GPU module jobs build no tests either: a module-only build has no `jllama`.

**Why riding along is safe, measured rather than assumed:** `-DBUILD_TESTING=ON` does not change
the shipped library. Compared on a Windows MSVC configure with the flag off and on, the `jllama`
target's `DEFINES`, `FLAGS` and `INCLUDES` are byte-identical
(`/DWIN32 /D_WINDOWS /EHsc /O2 /Ob2 /DNDEBUG -std:c++17 -MT /utf-8`) and no gtest/gmock reaches its
link line -- the option only adds the googletest FetchContent and the `jllama_test` target beside
it. So a combined job ships exactly what it tested, which is a property worth having: the test sees
the same compiler, the same flags and the same sccache state as the artifact.

**Why splitting is not better as a default.** It doubles the compilation of llama.cpp for that
platform (134 model TUs plus the 16.6k-line `httplib.cpp` at `-O3`) and buys nothing where the
configuration can host the tests -- it even gives up the property above.

**Where it is forced:** `JLLAMA_BACKEND_DL` (every modular platform, see "Modular natives") turns
the CPU backend and ggml-rpc into loadable modules, so their symbols are not available at link time.
`src/test/cpp/test_rpc.cpp` calls `ggml_backend_cpu_init()` and the four
`ggml_backend_rpc_*` entry points **directly and on purpose** -- that is the runnable guard for
`patches/0015`, built to fail at *link* time if the patch is dropped -- so `jllama_test` cannot
link in that configuration, and `llama/CMakeLists.txt` refuses the combination with a
`FATAL_ERROR` rather than letting it fail obscurely.

**A second "variants + tests" job was considered and rejected, with numbers.** When this was decided,
exactly **one** of the then 14 test files was affected by `GGML_BACKEND_DL` -- `test_rpc.cpp`, which was
also the only one whose behaviour depended on ggml's device registry (populated by loaded modules there
instead of at link time); the other 13 tested pure helpers and patch guards over statically linked llama
code and returned the same result in any configuration. Of the 27 files today, seven call the CPU backend
or ggml-rpc directly and would not link either -- `test_rpc.cpp`, `test_scaled_matmul.cpp`,
`test_moe_repack.cpp`, `test_gallocr_leafs.cpp`, `test_wkv7.cpp`, `test_flash_attn.cpp` and the backward
graphs and work-buffer case of `test_c_api.cpp` (`ggml_backend_cpu_init`, `ggml_graph_compute_with_ctx`) -- and they hold kernels the
static build compiles the same way, not the module layout. So such a job would either exclude them and
re-run configuration-independent tests for the price of a full extra build (no information gained), or
port them to `ggml_backend_reg_get_proc_address` under `#ifdef GGML_BACKEND_DL` -- which duplicates, in
C++, what `RpcIntegrationTest` and `c_abi`'s matrix check (which runs against the CPU module ggml loaded,
see "Modular natives") already prove against the shipped artifact.

**And the decisive check: the two defects the Windows variants work actually had would have been
caught by neither.** Both only appear when the library is loaded out of the jar:

| Defect | `ctest` would catch it | what does |
|---|---|---|
| the 14 module DLLs built into `<dir>/Release/` instead of beside the library | no -- they exist, just in the wrong place for packaging | **`merge-native-artifacts.sh`**, which fails with "`jllama-files.txt` names '<f>', which the build did not produce" |
| `ggml.dll` not pre-loaded, so `jllama.dll`'s import resolves from `java.exe`'s directory or `PATH` | no | the Java test job and the smoke sets -- `System.load` fails |

So the safety of a variants build rests on the packaging check and on the Java suite running real
inference against the **shipped** natives artifact (`test-java-windows-x86_64` takes
`natives-cpu-windows-x86-64`), not on `ctest`. That is the same argument this file already makes
for Linux: a successful load proves little, since in the Windows measurement every crash came
*after* a load that reported the right device count.

**`ctest` runs with `--no-tests=error`, and with `-C Release` on Windows.** The Windows jobs configure
with a multi-config generator (Visual Studio, Ninja Multi-Config), where `gtest_discover_tests`
registers the tests per configuration; a `ctest` without `-C` found none there, printed `No tests
were found!!!` and exited 0. That is how the three Windows C++ jobs passed while running nothing,
until 2026-10-25 (found in the review of PR #559, run 40185148270). `--no-tests=error` turns such
an empty run red in every job.

**The sanitizer job (`test-cpp-linux-x86_64-asan`, since 2026-12-07, TODO ME4).** The static test
build of `test-cpp-linux-x86_64`, llama.cpp included, compiled with `-fsanitize=address,undefined
-fno-sanitize=alignment -fno-sanitize-recover=undefined` (CFLAGS and CXXFLAGS of `build.sh`'s configure; sccache
caches it under its own command line), and `ctest` with `ASAN_OPTIONS=detect_leaks=1`: a memory error, a leak or
undefined behaviour of a test fails it. UndefinedBehaviorSanitizer was added the same day after a local run of the
whole suite found three kinds of report, all fixed: a signed shift overflow in the IQ3_S dot product
(`patches/0098`), a grammar trigger type cast into an enum value no enumerator names (`patches/0099`), and an
`int` overflow in the n-gram lookup draft (`patches/0073`; a death-test child's report shows only when the child
ends, so the run without recovery found it).
Alignment is not checked: ggml reads its quantized blocks through wider pointers at 2-byte offsets, which x86
allows (not counted). Two kinds of exception,
each written down: `.github/lsan-suppressions.txt` names ggml-rpc's two function-local static caches
(`reg_map`, `buft_map`), whose destructors run at exit and leave what they point to -- process-lifetime
by design, ggml's registry has no unregister; and the job's `ctest -E` leaves out the five
address-space-limit cases of `CApiTrainer` (ASan reserves terabytes of shadow memory, so an
`RLIMIT_AS` of a few GB fails the process before the test) and
`CApiTemplate.AChatTemplateMayUseTheJinjaOfB12431` (a reference cycle of llama.cpp's jinja closures for
a template that keeps `caller` past its call block, which no real template does; TODO ME4). A new leak
in a test or in the library is a failure, not a suppression: the measured findings of the first run
(the engine's logger targets, `patches/0095`) were fixed, not suppressed. The router test's workers (`jllama_server_main`,
sanitized builds too, which inherit the options) write their reports into a directory of the test
(`log_path`), which the test reads at its end, and the instance worker's exit code is read from `GET
/models`: a leak in a worker reached the router's log only, as the router keeps no exit code of a
download worker (review of 2026-12-07, red with a leak planted in `jllama_server_main`).

**Consequence for a new job:** if the configuration you ship can build `jllama_test`, run `ctest`
in the same job. If it cannot, add a `test-cpp-<platform>` job that builds the default static
library with `-DBUILD_TESTING=ON`, and make sure the artifact itself is exercised by a
model-backed Java job or a smoke job -- not by the C++ suite alone.

## Upgrading CUDA Version

Current CUDA version: **13.5** (Linux `cuda-toolkit-13-5` from NVIDIA's rhel8 repo; Windows 13.5 redist archives). Moved from 13.4 on 2026-11-10; run 42783058488 built both modules (toolkit 13.5.0, the nvcc passes through sccache without an error on a cold cache). The Windows manifest moved to 13.5.1 on 2026-12-25; the Linux package floats within 13.5. Not measured on a GPU (TODO.md, "Not measured on a GPU or accelerator").

To change the CUDA version, update the following places:

1. **`.github/build_cuda_linux.sh`** — the `sudo dnf install -y cuda-toolkit-13-5` line and the
   `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.5/bin/nvcc` line (plus the header comment).
2. **`.github/workflows/publish.yml`** — the `build-windows-x86_64-cuda` job's
   "Install CUDA Toolkit … (NVIDIA redist archives)" step: the `v13.x` directory, `CUDA_PATH_V13_x`,
   and the per-component archive list. **The explicit `CMAKE_CUDA_ARCHITECTURES`** sits in this job
   and in `build_cuda_linux.sh`, and the two lists must stay equal (`check-natives.py` fails when they differ): ggml's default leaves `75` (T4),
   `80` (A100) and `90` (H100) as PTX, and a driver too old to JIT the toolkit's PTX makes ggml
   `abort()` the JVM after offloading every layer instead of falling back -- `-ngl 0` aborts too, so
   having the jar on the classpath is enough (measured on a Tesla T4, see
   [`docs/benchmarks/gpu-module-jars.md`](docs/benchmarks/gpu-module-jars.md)). Server applications run
   on exactly those GPUs, which is why this deviates from upstream, who ship to RTX owners and say in
   a comment that they rely on the default. On a bump, re-read ggml's list at the new tag and
   **extend** ours rather than dropping it. **The component set follows upstream's
   `.github/actions/windows-setup-cuda/action.yml` at the pinned `GIT_TAG`, the component versions
   follow NVIDIA's redist manifest** (`CUDA_REDIST_MANIFEST`, e.g. `13.4.3` = `redistrib_13.4.3.json`; pinned to `13.5.1`; empty takes the newest manifest of the minor version):
   the step reads each component's `relative_path` and `sha256` from the manifest, so the archive it
   downloads and the hash it checks cannot name two different versions. They did once -- the first
   full run of 6.0.0 (38808518362) paired upstream's hand-written `cuda_crt-…-13.4.59` with the newest
   manifest's hash for another `cuda_crt` and failed on the first archive. Component versions differ
   per component (cuBLAS and CCCL have their own numbering), which is why the manifest and not the
   CUDA version decides them. (This replaced `Jimver/cuda-toolkit`, which never shipped 13.4.)
3. **Only for a major bump:** the backend name `cuda13` — in `llama/CMakeLists.txt`
   (`JLLAMA_BACKEND`), `.github/natives.csv` (the two `cuda13-*` rows), the generated pom executions
   (`check-natives.py pom`), the build jobs' artifact names, `LlamaLoader.MODULE_BACKENDS` and the
   `examples/server/pom.xml` profiles. `check-natives.py` fails until they agree. No change for a
   minor bump.
4. **CCCL** — with 13.5 neither CUDA build passes `-DGGML_CUDA_CCCL_VERSION`: the toolkit bundles
   CCCL 3.5, and ggml's CUB `DeviceTopK` path needs >= 3.4.3 (it falls back to a sort below it).
   With 13.4, which bundles an older 3.4, both builds fetched `v3.4.3`, as upstream's CUDA release
   jobs have done since llama.cpp #29792 and still do for their 12.4 rows; **a toolkit below 13.5
   needs the flag back** (`build_cuda_linux.sh` and the Windows CUDA job).
   **The pin made ggml fetch CCCL, and CCCL calls `include(CTest)` unconditionally**, which creates
   `BUILD_TESTING` as a cache variable defaulting to ON. That is why `llama/CMakeLists.txt` declares
   `option(BUILD_TESTING ... OFF)` before its first `FetchContent_MakeAvailable()`: declared after,
   the option was a no-op, both CUDA jobs built `jllama_test`, and its gtest discovery failed on the
   GPU-less runners (no `libcuda.so.1` / `nvcuda.dll`) -- the first Publish run after the 13.4 bump
   (37550451678). Keep the option there: nothing else guards a dependency that includes CTest.
5. **`CLAUDE.md`** — the "Current CUDA version" line above.

Available CUDA versions for RHEL8/Manylinux_2_28 can be browsed at:
```
https://developer.download.nvidia.com/compute/cuda/repos/rhel8/x86_64/
```
and the Windows redist components at `https://developer.download.nvidia.com/compute/cuda/redist/`.

**Note:** Each CUDA version supports only certain GCC versions. If the dockcross container uses a newer GCC than CUDA supports, the build will fail with `unsupported GNU version`. Check NVIDIA's compatibility table before downgrading CUDA.

### Fast local CUDA builds (`CUDA_FAST_BUILD`) — single-arch speed knob

The CUDA artifact must ship kernels for **every supported GPU generation**, so the default
build — and every CI build — compiles the **full `CMAKE_CUDA_ARCHITECTURES` set** that
ggml/llama.cpp selects. nvcc recompiles each `.cu` kernel once per architecture, which is the
dominant cost of the CUDA job. **nvcc goes through `sccache` again since 2026-10-25** (`build.sh` adds
`-DCMAKE_CUDA_COMPILER_LAUNCHER=sccache` when it detects `GGML_CUDA` in the cmake args;
`SCCACHE_WRAP_NVCC=false` opts out), so the per-arch `.cu` device passes cache over Depot alongside
the gcc C/C++ TUs -- with CUDA 13.2 that was ~51 min cold, ~15 min warm. From 2026-10-09 to 2026-10-25
it was off: with CUDA 13.4 and sccache 0.18.0 every run failed on the first `.cu` TUs (`Missing "cubin"
file output`, `Compiler killed by signal 126`) and the uncached retry rebuilt everything. The trigger
was ggml's default arch list, whose PTX-only `90-virtual` makes nvcc run a ptxas check pass without
`-o` (mozilla/sccache#2862, fix PR #2809); the list this project passes since 2026-10-11 (every arch
`-real`, only `121-virtual` PTX-only) does not hit it -- measured in `nvidia/cuda:13.4.3` with b11815:
108/108 hits warm with sccache 0.18.0, while ggml's list fails as CI did. The "signal 126" was sccache
printing an exit code as a signal, fixed in 0.19.0 (mozilla/sccache#2932); 0.23.0 is the pinned version
now. Either way CI keeps the **full arch set on every run** (release-safe everywhere), never a
reduced arch set; the cache is what makes it affordable.

`CUDA_FAST_BUILD` remains as a **local-dev** single-arch knob (CI no longer sets it).
`build_cuda_linux.sh` honors it — default **off** (full arch set, release-safe):

```bash
# Full release build (default): all archs — slow, runs on every GPU generation.
.github/build_cuda_linux.sh "-DOS_NAME=Linux -DOS_ARCH=x86_64"

# Fast local dev build: one arch only. Defaults to `native` (the build machine's own GPU;
# needs a GPU present at configure time). Override with CUDA_ARCH=<cc>, e.g. CUDA_ARCH=90.
CUDA_FAST_BUILD=1 .github/build_cuda_linux.sh "-DOS_NAME=Linux -DOS_ARCH=x86_64"
CUDA_FAST_BUILD=1 CUDA_ARCH=90 .github/build_cuda_linux.sh "-DOS_NAME=Linux -DOS_ARCH=x86_64"
# Direct-cmake equivalent: cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
```

**Default + CI policy (release-safety is the invariant).** An artifact built with `CUDA_FAST_BUILD`
runs on only the single GPU generation it was compiled for, so the **distributed jar must always be
the full arch set**. The script default is **off** (full) so any *local/manual* build is
release-safe, and **CI no longer sets `CUDA_FAST_BUILD` at all** — the `crosscompile-linux-x86_64-cuda`
job always builds the full set on PR / push / dispatch / publish, so every artifact (not just the ones
that reach Central) runs on every GPU generation. The full-arch CI cost is paid by the job
on a cold cache; warm, the sccache-over-Depot cache covers the nvcc device passes and the gcc TUs
(the launcher is gated behind the same probe, and `build.sh`'s mid-build retry treats an sccache
`Compiler not supported` / `fatbinary fatal` failure like any other cache error and rebuilds the job
without any launcher rather than redding it).
**Measured with CUDA 13.2:** a warm run in the manylinux_2_28 container hit **100%** on CUDA / CUBIN /
device-code (139 CUDA hits, 99.86% overall, 3 misses) and cut the job from **~51 min cold to ~15 min
warm**. `build.sh` prints `sccache --show-stats` at the end of every run so the hit table stays visible.

## Android minimum API level

Current Android minimum API level: **28** (Android 9.0 Pie)

This is enforced through bionic's **weak-symbol** mechanism, *not* by bumping
`__ANDROID_API__` or passing `-DANDROID_PLATFORM`. See "How the API gate is
satisfied" below for why. To change anything here, update:

1. **`llama/CMakeLists.txt`** — the `add_compile_definitions(__ANDROID_UNAVAILABLE_SYMBOLS_ARE_WEAK__)`
   block and its Android-detection guard (`OS_NAME MATCHES "Android"` etc.).
2. **`CLAUDE.md`** (this file) — the "Current Android minimum API level" line above.
3. **`README.md`** — the minimum-API note (the `[!NOTE]` block near the Android
   classifier entries and the "Importing in Android" section).

**Why API 28?** `mtmd-helper.cpp` (part of the upstream llama.cpp `mtmd`
multimodal library) includes `vendor/sheredom/subprocess.h`, which calls
`posix_spawn`, `posix_spawnp`, and `posix_spawn_file_actions_*`. Bionic only
exposes those `<spawn.h>` declarations once the minimum SDK is ≥ 28 (and
`getifaddrs`/`freeifaddrs` in `<ifaddrs.h>`, used by cpp-httplib, at ≥ 24). The
symbols exist in `libc.so` at all API levels; bionic only hides the
*declarations* below the introducing API.

**How the API gate is satisfied (important — the obvious fixes do not work).**
The CI cross-compiler is the `dockcross-android-arm64` image, which is **not**
the Google NDK CMake toolchain — it is a Debian-style cross-clang at
`/usr/aarch64-linux-android/bin/clang`. Consequently:

- Its toolchain file sets `CMAKE_SYSTEM_NAME Android`, so CMake's **own** Android platform is
  active (`ANDROID` is 1 from `Platform/Android-Initialize.cmake`, ggml takes its `android_armv*`
  variant list, and no run path is ever emitted -- see "Modular natives"), but the NDK toolchain
  file's `ANDROID_ABI` / `ANDROID_PLATFORM` variables are never set, so any
  `if(ANDROID_ABI)`-guarded logic silently does nothing.
- It **ignores** `-DANDROID_PLATFORM=android-28` (CMake prints it as a
  "Manually-specified variables were not used by the project" warning).
- `clang` predefines `__ANDROID_API__` from its baked-in target triple, so
  `-D__ANDROID_API__=28` would only clash with the builtin (`-Wmacro-redefined`)
  and would *not* move `__ANDROID_MIN_SDK_VERSION__`, which is what bionic's
  `__BIONIC_AVAILABILITY_GUARD(api)` actually tests.

The working fix is `add_compile_definitions(__ANDROID_UNAVAILABLE_SYMBOLS_ARE_WEAK__)`
for the Android build. That macro forces `__BIONIC_AVAILABILITY_GUARD(api)` to
`1` for every API level (declarations always visible) and makes any symbol newer
than the toolchain's baked-in min-SDK a **weak** reference resolved by the
dynamic linker at load time — present on every API-28+ device the artifact
targets. It is never compiler-predefined, so defining it is clean. The guard
detects Android via `OS_NAME MATCHES "Android"` (CI passes
`-DOS_NAME=Linux-Android`) and the compiler path, not `ANDROID_ABI`.

## OpenCL / Adreno backend on Android

A second Android arm64 build produces the OpenCL backend module with Adreno-tuned kernels
embedded: `libggml-opencl.so` alone (`JLLAMA_MODULE_ONLY`, see "Modular natives"). It ships as the
natives jar `opencl-android-aarch64` (directory `Linux-Android/aarch64/opencl/`) and as the
`llama-android-opencl` AAR, both **additive** to the CPU build (`cpu-android-aarch64` /
`llama-android`, which the AAR depends on): `JNI_OnLoad` loads the module by soname when it is in
the app's native-library directory. The `crosscompile-android-aarch64-opencl` job runs the
dockcross-android-arm64 build with `-DJLLAMA_MODULE_ONLY=ON -DGGML_OPENCL=ON
-DGGML_OPENCL_EMBED_KERNELS=ON -DGGML_OPENCL_USE_ADRENO_KERNELS=ON` and uploads
`natives-opencl-android-aarch64`; the rest is the natives-jar wiring (see "Natives jars" above).

Local sanity build:
```bash
.github/dockcross/dockcross-android-arm64 .github/build_opencl_android.sh \
  "-DOS_NAME=Linux-Android -DOS_ARCH=aarch64 -DJLLAMA_MODULE_ONLY=ON \
   -DGGML_OPENCL=ON -DGGML_OPENCL_EMBED_KERNELS=ON \
   -DGGML_OPENCL_USE_ADRENO_KERNELS=ON"
```
The module lands in `src/main/natives/net/ladenthin/llama/Linux-Android/aarch64/opencl/`.

The dockcross image does not ship OpenCL headers or a stub `libOpenCL.so`, so
`build_opencl_android.sh` first stages Khronos `OpenCL-Headers` and
cross-builds `OpenCL-ICD-Loader` into `/tmp/opencl-stage/` before invoking the
main project cmake with `-DOpenCL_INCLUDE_DIR=...` and `-DOpenCL_LIBRARY=...`.
At runtime the device must provide its own OpenCL ICD (`libOpenCL.so`);
Qualcomm Adreno drivers do. From b13710 (#32269) to b13726 (#35899) it had to be an OpenCL 3.0 one, because the
module referenced `clCreateBufferWithProperties`; since then it looks the function up at run time (decided
2026-12-25: no patch of our own for older drivers, Android follows the newest standard). Android 12 and newer give an app a vendor library only when its manifest names
it, so the OpenCL AAR's manifest declares `<uses-native-library android:name="libOpenCL.so"
android:required="false"/>` (since 2026-12-06, TODO A1; without it the module could not open the ICD in an
app targeting API 31+), which `validate-aar.sh` requires. On a device without one the module fails to load
(logged) and the model runs on the CPU modules of the `llama-android` AAR.

## Windows natives (clang modular CPU + CUDA/Vulkan/OpenCL/ROCm/SYCL/OpenVINO modules + the MSVC build-and-test job)

The Windows x86-64 natives are the library jar `cpu-windows-x86-64` (in `llama-platform`: the
**modular build with plain clang**, Ninja Multi-Config, see "Modular natives") and six GPU module
jars, **`cuda13-windows-x86-64`**, **`vulkan-windows-x86-64`**, **`opencl-windows-x86-64`** (Ninja +
`cl.exe`), `rocm-windows-x86-64`, `sycl-windows-x86-64` and `openvino-windows-x86-64` (see
"Additional GPU-backend natives"). **32-bit Windows is gone** (`cpu-windows-x86` / `msvc-windows-x86`
were never tested by anyone; dropped with the modular natives), and so is the **MSVC jar**: the
Visual Studio generator + `cl.exe` build (`build-windows-x86_64-msvc`) is still built, `ctest`ed and
run through the full model-backed Java suite (`test-java-windows-x86_64-msvc`, artifact
`msvc-windows-x86_64`, outside the `natives-*` glob) as the second, independent toolchain that
proves the sources compile with MSVC -- but nothing ships from it, because a second static CPU
library next to the clang one would only be a second CPU library, and clang's is the faster one.

**Why plain clang.** (LLVM 22.1.8 from Chocolatey, put first on `PATH` by the two plain-clang jobs since 2026-11-23, the toolchain upstream's `windows-cpu` release job builds the same modular CPU-variants configuration with -- KEEP IN SYNC WITH UPSTREAM: the STL of MSVC 14.52 refuses a clang below 22 (`STL1000`), and the image's `C:\Program Files\LLVM` was still 20.1.8 when the image moved to 14.52 -- run 45047172519. From 2026-11-22 to 2026-11-23 the jobs took the clang Visual Studio ships (`VC\Tools\Llvm\x64`, 22.1.3): the static test build passed with it, but the modular build compiled every file and then never linked `ggml.dll` and `ggml-cpu-sapphirerapids.dll` -- it stood still until the job was cancelled, 37 min in run 45052971364 and 5 h 51 min in run 45157679242 -- so `cpu-windows-x86-64` was not built in those days. The build step has a 90-minute timeout since. Under MSVC `jllama_test` compiles with `/bigobj`, since `test_c_api.cpp` holds more sections than a regular COFF object can, `C1128`.) Only plain clang produces all 14 x86 CPU variants (measured in the
`GGML_OPENMP=OFF` table below: clang is +5.6% on prompt processing and equal on generation against `cl.exe`, static
against static), and upstream's own `win-cpu` release uses the same LLVM toolchain. The Visual
Studio generator ignores `CMAKE_{C,CXX}_COMPILER_LAUNCHER`, so only Ninja Multi-Config can front
`cl.exe` with sccache over Depot WebDAV, which is why the GPU module jobs use Ninja + `cl.exe`. All
Windows builds use the same hybrid CRT (`CMAKE_MSVC_RUNTIME_LIBRARY` + the UCRT linker flags, same
Release flags, same runner), so the DLLs are **functionally equivalent with identical runtime
dependencies** across toolchains. (Upstream llama.cpp also builds its Windows artifacts with Ninja
Multi-Config.)

**`GGML_OPENMP=OFF` on every Windows CPU job -- it is faster, not a concession.** Both x86-64 CPU
jobs (clang modular, MSVC build-and-test) pass it, as the arm64 jobs already did for a dependency reason. Measured
on 2026-10-09 (Ryzen 7 5800H, Qwen3-0.6B Q4_0, 8 threads, `GGML_NATIVE=ON`, static builds, runs
interleaved, t/s):

| | pp512 | tg128 |
|---|---:|---:|
| MSVC, OpenMP on | 359.8 | 41.7 |
| MSVC, OpenMP off | 371.0 | **79.9** |
| clang, OpenMP on | 390.6 | 30.2 |
| clang, OpenMP off | 391.6 | **82.3** |

Token generation is **1.9x (MSVC) / 2.7x (clang)** faster without OpenMP and prompt processing is
unchanged within error, so there is nothing to trade away. The cause is visible in the thread
scaling (clang, tg64): OpenMP peaks at 4 threads and *degrades* above it -- 36.0 (t=2), 37.6 (t=4),
29.1 (t=8), 21.5 (t=16) -- while ggml's own `std::thread` pool gives 54.5 / 74.2 / 71.4. Generation
is synchronisation-bound (little work per barrier), so the OpenMP runtime's barrier cost swamps it;
prompt processing has enough work per barrier to hide it. It drops `vcomp140.dll` from the
dependency list as a side effect (MSVC's OpenMP, a third redistributable DLL after `msvcp140` and
`vcruntime140`). **Do not remove the flag as redundant**: without it a *clang* Windows build also
imports `libomp140.x86_64.dll`, which no redistributable carries -- the same `0xc0000135` class the
arm64 job hit.

**Linux passes `GGML_OPENMP=OFF` now, and that is a deployment decision rather than a throughput
one** (`llama/CMakeLists.txt`, forced for `OS_NAME MATCHES "^Linux"` and not Android, and since 2026-12-06 for a configure without `-DOS_NAME` whose `CMAKE_SYSTEM_NAME` is Linux: the local recipe computes `OS_NAME` after this point and built with OpenMP, TODO CM1; every CI job passes `-DOS_NAME`).
`libggml-base.so` -- the first file `LlamaLoader` loads -- declares `libgomp.so.1` whenever ggml
builds with OpenMP, and GCC's `-fopenmp` links it *dynamically*, so it is a runtime requirement of
the shipped jar that a plain Ubuntu server image and a distroless Java image do not satisfy; the
whole jar then fails with `The native library of backend 'cpu' could not be loaded`, which reads like
a packaging defect. It costs nothing: built twice on one 16-vCPU machine and benchmarked with
`llama-bench`, generation is slightly *faster* without OpenMP at 4, 8 and 16 threads and prompt
processing lower by 0.4-2.1%, all inside the error bars
([`docs/benchmarks/cpu-backend-modules.md`](docs/benchmarks/cpu-backend-modules.md)); the ~6% figure
in the paragraph below was a single sample and does not reproduce. **Only OpenMP:**
`libstdc++`/`libgcc_s` stay dynamic, because HotSpot's own `libjvm.so` links them -- every image that
can run this library has them -- and `-static-libstdc++` would give each shared object its own
unwinder for no gain. `verify-native-deps.py` enforces the *absence* (`libgomp.so.1` is out of the
three Linux `cpu` allowlists, with a unit test saying why widening it again defeats the purpose).
The older throughput measurement follows and still stands on its own terms:

**Linux used to keep OpenMP, and that was measured, not an omission.** The Linux CPU jobs passed no
`GGML_OPENMP`, so they shipped with it ON (ggml's default) through **libgomp** -- and libgomp does
*not* show the penalty. Measured the same way in the project's own `manylinux_2_28_x86_64` image
(gcc 14.2.1, the compiler and libgomp the `crosscompile-linux-x86_64` job uses; same model, 8
threads, interleaved): tg128 72.8 with OpenMP against 77.3 without, pp512 357.0 against 358.7 --
roughly 6% on generation with one ON sample at 76.1 +- 0.9, i.e. inside the spread rather than a
result, and nothing like the 1.9x/2.7x the Windows runtimes cost. libgomp evidently keeps its
thread team alive across regions where LLVM's `libomp` and MSVC's `vcomp` do not. So the Windows
numbers must **not** be generalised into a one-line change on Linux on *throughput* grounds.
**The dependency half of that sentence used to read "libgomp is present everywhere", and that is
measured and wrong:** `libggml-base.so` -- the first file `LlamaLoader` loads -- declares
`libgomp.so.1`, and a plain Ubuntu 24.04 server image does not have it; the jar then fails with
`UnsatisfiedLinkError: The native library of backend 'cpu' could not be loaded`, which reads like a
packaging defect and is a missing distro package (measured 2026-10-11 on an EC2 Ubuntu AMI, fixed by
installing `libgomp1`). Every shipped Linux file also needs `libstdc++.so.6` and `libgcc_s.so.1`, so
a distroless or musl image cannot run the jar at all. Of making the Linux jar self-contained the way
the Android build is (`GGML_OPENMP=OFF` plus `-static-libstdc++`), the OpenMP half is done (the
paragraph above) and the C++ runtime half declined, since every JVM that can load the library brings
`libstdc++`/`libgcc_s` itself. Unmeasured: a machine with many more cores than the 8 measured here.

**`/EHs`, not CMake's `/EHsc`, on the MSVC front ends (cl.exe, clang-cl, icx; since 2026-12-08).** The `c` of `/EHsc` lets the compiler assume that a function with C linkage never throws -- clang-cl passes `-fexternc-nounwind` --, while llama.cpp and ggml throw C++ exceptions through their C API: `llama_opt_init` when it cannot reserve the training graph, a CPU graph compute `std::bad_alloc` for a work buffer it cannot allocate (`patches/0051`). Under `/EHsc` a `catch` around such a call is dropped and the frames the exception passes may skip their cleanup; the first Windows run of the trainer's memory-limit tests (run 48060342205, Windows arm64, clang-cl) failed exactly there -- the trainer's message for an unreserved graph became llama.cpp's raw one, and a test's `catch (std::bad_alloc)` around `ggml_backend_graph_compute` never ran. `llama/CMakeLists.txt` replaces `/EHsc` with `/EHs` right after `project()`, so ggml and llama.cpp build that way (googletest's own CMake adds `-EHsc` to its targets, and ggml-cuda's nvcc host compile keeps `/EHsc`; neither catches around a function with C linkage, while `jllama_test`'s own sources, whose catches do, get `/EHs`); the shipped arm64 jar and the MSVC build-and-test job are the ones affected (plain clang, the GNU driver, passes no `/EH` and assumes nothing). `BuildFlags.AnExceptionThroughAFunctionWithCLinkageIsCaughtWhereItIsCalled` (`test_utils.cpp`, the throwing function in `test_log_helpers.cpp`) holds the flag on every platform; measured with clang on Linux and `-Xclang -fexternc-nounwind`, the pattern it tests is not caught (std::terminate there).

**GPU runtime libraries are NOT bundled.** A GPU natives jar ships only its backend module
(`ggml-cuda.dll`, `ggml-vulkan.dll`, ...; see "Modular natives"). The consumer's driver/toolkit must supply the runtime: CUDA needs the
installed CUDA 13 Toolkit (`cudart64_13.dll`/`cublas64_13.dll`/`cublasLt64_13.dll` on `PATH`); Vulkan
needs `vulkan-1.dll` (ships with current GPU drivers); OpenCL needs the vendor ICD
(`System32\OpenCL.dll`). Not bundling = no NVIDIA-EULA redistribution obligation. **GitHub-hosted
Windows runners have NO GPU**, so the GPU jobs **build the artifact only** (no `-DBUILD_TESTING`/`ctest`)
— a GPU-linked `jllama_test.exe` can't even be enumerated on a GPU-less runner (it errors probing for a
device, so `gtest_discover_tests` registers a failing `*_NOT_BUILT` sentinel). The CPU-only C++ unit
suite is fully covered by the `C++ Tests` job + the CPU Windows jobs; model-backed GPU inference is
local / self-hosted.

Windows-specific wiring (the rest is the natives-jar wiring, see "Natives jars" above):

1. **`.github/build.bat`** — the sccache probe guard (mirrors `build.sh`) wraps the **cl.exe** C/C++ TUs,
   and since 2026-12-08 `nvcc` too in a build with `-DGGML_CUDA=ON` (`CMAKE_CUDA_COMPILER_LAUNCHER`,
   `SCCACHE_WRAP_NVCC=false` opts out), as `build.sh` does. Until then it did not: sccache on Windows could
   not parse the nvcc command line (`sccache: error: Could not parse shell line`, mozilla/sccache#2470, fixed
   by #2811 in 0.18.0), and the Windows CUDA job built its device code uncached, 96 min on the pipeline's
   critical path (warm since: 3072 hits and no miss, the build step about 21 min, run 49517421315); should a `.cu` compile fail through sccache again, the unconditional retry without a
   launcher builds it as before (TODO.md, "sccache"). `build.bat` also propagates a `cmake --build`
   failure as a non-zero exit (a prior bug let a failed CUDA build exit 0 → empty artifact → late
   `package` failure); the GPU upload steps additionally use `if-no-files-found: error` as a backstop.
2. **`.github/build_opencl_windows.bat`** — stages Khronos OpenCL-Headers + builds OpenCL-ICD-Loader
   (`OpenCL.lib`), then delegates to `build.bat` with `-DOpenCL_INCLUDE_DIR`/`-DOpenCL_LIBRARY`
   (the Windows analogue of `build_opencl_android.sh`).
3. **`.github/workflows/publish.yml`** — build jobs (all `windows-2025` -- the image with Visual Studio 2026,
   whose own label `windows-2025-vs2026` GitHub deprecated on 2026-12-01 --, `ilammy/msvc-dev-cmd@v1`,
   sccache v0.23.0 zip + Depot WebDAV), each uploading `natives-<classifier>`:
   - `build-windows-x86_64` — **modular CPU, plain clang** (`-DJLLAMA_BACKEND_DL=ON
     -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++`; no `-DBUILD_TESTING` --
     `test-cpp-windows-x86_64` builds the static library with the tests, same compiler).
   - `build-windows-x86_64-msvc` — **MSVC CPU, build + `ctest`, no jar** (artifact `msvc-windows-x86_64`
     for `test-java-windows-x86_64-msvc`).
   - `build-windows-x86_64-cuda` — CUDA `13.5` assembled from NVIDIA's redist archives (upstream's
     `windows-setup-cuda` component list; `Jimver/cuda-toolkit` stops at 13.3.1) + `-DJLLAMA_MODULE_ONLY=ON -DGGML_CUDA=ON`.
   - `build-windows-x86_64-vulkan` — `jakoch/install-vulkan-sdk-action` + `-DJLLAMA_MODULE_ONLY=ON -DGGML_VULKAN=ON`.
   - `build-windows-x86_64-opencl` — `build_opencl_windows.bat -DJLLAMA_MODULE_ONLY=ON -DGGML_OPENCL=ON -DGGML_OPENCL_EMBED_KERNELS=ON`.
   Each GPU job uploads one `ggml-<backend>.dll` (plus `jllama-build.txt` / `jllama-files.txt`).

**First CI run (PR #276, run 28327740376):** the default Ninja CPU flip, the MSVC classifier, and the
**OpenCL** job were green on the first try. Two GPU jobs needed a toolchain fix: **CUDA** failed with
`Version not available: 13.0.0` because the pinned `Jimver/cuda-toolkit@v0.2.24` predated CUDA 13.x →
bumped to `@v0.2.35` + `13.2.0` (matches the Linux pin, classifier stays `cuda13-…`); **Vulkan** failed
`find_package(Vulkan)` because `humbletim/install-vulkan-sdk` set `VULKAN_SDK` but laid the SDK out in a
way CMake's `FindVulkan` couldn't read → switched to `jakoch/install-vulkan-sdk-action` (purpose-built,
FindVulkan-compatible). Because every Windows build job is in the `package`/publish `needs:` graph, a
GPU-toolchain failure blocks packaging — the same release-gating policy every build job follows.

**sccache on every Windows Ninja job.** Every Ninja build job installs sccache (x86_64 or the native
`aarch64` release) through the composite action `.github/actions/install-sccache-windows` (arch from
`RUNNER_ARCH`; its version must equal `SCCACHE_DL_VERSION` in `build.sh`) with the same `USE_CACHE` /
`SCCACHE_WEBDAV_*` env; only the MSVC build-and-test job cannot, because the Visual Studio generator
ignores compiler launchers.

**The plain-clang jobs cache because of `llama/cmake/msvc-runtime-gnu-clang.cmake`.** sccache refuses
any TU carrying an `-Xclang` argument it does not know (`Can't handle UnknownFlag arguments with
-Xclang`; 0.18.0 to 0.23.0), and CMake's `Platform/Windows-Clang.cmake` implements
`CMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded` (the hybrid CRT every Windows job sets) for clang with the
GNU front end as `-Xclang -flto-visibility-public-std -D_MT -Xclang --dependent-lib=libcmt` -- and
`-flto-visibility-public-std` is the one sccache does not know (`--dependent-lib` and llama.cpp's own
`-Xclang -fno-pch-timestamp` it does). So `build-windows-x86_64` (plain clang, modular CPU; measured at
b11538: 719 of 720 requests non-cacheable) ran without sccache, and **the Windows ROCm job** -- TheRock's
clang is a plain clang, and upstream compiles the HIP sources as C++ on Windows (`CXX_IS_HIPCC` on
`WIN32`) -- sent its ~150 HIP TUs, each compiled for the 23 `GPU_TARGETS`, through a launcher that refused
every one: 2:40 h to 4:15 h for its build step, the pipeline's critical path. The override file, loaded
through `CMAKE_USER_MAKE_RULES_OVERRIDE` (set before `project()` in `llama/CMakeLists.txt`, so CMake
reads it after its platform files while enabling each language), maps `MultiThreaded[Debug]` to the
driver flag `-fms-runtime-lib=static[_dbg]`, which `llama/CMakeLists.txt` already passed next to CMake's
sequence: same runtime selection in cc1, no `-Xclang`. **Measured before the change** (locally, MSVC
14.44 as on the `windows-2022` runner, TheRock 10.0.0 clang 23, Ninja Multi-Config, sccache 0.18.0 over
a local WebDAV server, `GPU_TARGETS=gfx1100`): the build as it was, 157 requests all refused, 325 s;
with the override, 0 refused, 377 s cold and **25 s warm**. Nine TUs (C, C++, seven HIP) compiled with
a pinned `-cuid` from the same build directory: every section identical between the two flag sets --
`.text` and the HIP device code included -- except `.drectve`, where CMake's sequence repeated
`/DEFAULTLIB:libcmt.lib`; through sccache and without it identical up to the COFF timestamp clang
writes on every compile. Two things that did **not** work, so nobody tries them again: an empty
`CMAKE_MSVC_RUNTIME_LIBRARY` reaches `try_compile`, whose C compiler check then links `-nostdlib`
without a CRT (`undefined symbol: mainCRTStartup`, configure fails); and `-fuse-cuid=none` to compare
whole DLLs makes every TU define the same `__hip_cuid_` (`duplicate symbol` at link). The CUID is also
why a HIP DLL built through sccache is not byte-identical to one built without it: clang hashes the
command line into `__hip_cuid_<hash>`, sccache's command line differs slightly, and a hash with a
leading zero is one byte shorter and shifts the device code layout -- names and addresses, not code
(see "CI build cache"). It cannot red a build, by
three guards in `build.bat`: the install step is `continue-on-error`; a probe compiles through sccache
before it is trusted; and — because that probe only proves `cl.exe`, while arm64 builds with `clang-cl`,
ROCm with its own `clang` and SYCL with `icx` — **a configure or build that fails with sccache as the
launcher is retried once from a clean build dir without it**. The retry is unconditional (cmd cannot
tee the output to match an error signature the way `build.sh` does), so a genuine compile error costs
one extra uncached attempt before it fails. Every configure also passes `-DGGML_CCACHE=OFF`: without
it ggml self-enables any sccache it finds on `PATH` whenever no launcher is set — exactly the
probe-failed and retry cases — and the "uncached" build silently goes through sccache after all (the
same trap `build.sh`'s retry hit with nvcc). `build.bat` uses no `goto`/labels on purpose:
cmd's label search is unreliable with LF line endings. `.gitattributes` checks batch files out with CRLF,
but a copy made without git may not have them.

**Local sanity builds** (need MSVC + Ninja on PATH; sccache optional; GPU builds also need the matching SDK):
```bat
mvn -q compile
:: the static test build (cl.exe) and the shipped modular CPU build (plain clang)
.github\build.bat -G "Ninja Multi-Config" -DOS_NAME=Windows -DOS_ARCH=x86_64 -DBUILD_TESTING=ON
ctest --test-dir build --output-on-failure
.github\build.bat -G "Ninja Multi-Config" -DJLLAMA_BACKEND_DL=ON -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DOS_NAME=Windows -DOS_ARCH=x86_64
:: GPU module jars (needs the matching SDK installed + on PATH); each writes one ggml-<backend>.dll next to the CPU set
.github\build.bat -G "Ninja Multi-Config" -DJLLAMA_MODULE_ONLY=ON -DGGML_CUDA=ON   -DOS_NAME=Windows -DOS_ARCH=x86_64
.github\build.bat -G "Ninja Multi-Config" -DJLLAMA_MODULE_ONLY=ON -DGGML_VULKAN=ON -DOS_NAME=Windows -DOS_ARCH=x86_64
.github\build_opencl_windows.bat -G "Ninja Multi-Config" -DJLLAMA_MODULE_ONLY=ON -DGGML_OPENCL=ON -DGGML_OPENCL_EMBED_KERNELS=ON -DOS_NAME=Windows -DOS_ARCH=x86_64
```

## Linux Vulkan natives + Windows arm64 CPU and Vulkan

Four natives jars that extend the matrix toward upstream llama.cpp's release set.

**Linux Vulkan (`vulkan-linux-x86-64` + `vulkan-linux-aarch64`).** A vendor-neutral GPU module jar
for Linux (NVIDIA / AMD / Intel) with no CUDA toolkit. The build jobs are `build-linux-x86_64-vulkan`
(native `ubuntu-24.04`, pinned so the module's glibc floor stays 24.04's -- `ubuntu-latest` is 26.04 since 2026-11 --, **not** dockcross — the Vulkan SDK is a trivial apt install and upstream
builds ubuntu-vulkan the same way) and `build-linux-aarch64-vulkan` (`ubuntu-24.04-arm` + GCC 14).
Both `apt-get install libvulkan-dev` (no `glslc` since b13265, #33639: ggml-vulkan embeds its GLSL
sources and compiles each shader on first use with Shaderc, which its CMake builds as an ExternalProject
from four tarballs pinned by SHA-256 in `ggml/src/ggml-vulkan/cmake/shaderc/sources.json`, fetched from
codeload.github.com at configure time, and links statically into the module -- with glslang, SPIRV-Tools
and SPIRV-Headers, whose license texts `llama/legal/natives/` carries), build `-DJLLAMA_MODULE_ONLY=ON
-DGGML_VULKAN=ON -DGGML_NATIVE=OFF` (one `libggml-vulkan.so`; no `mvn compile`, a module-only build
has no JNI), and are **build-only** (no `ctest`: a module-only build has no `jllama_test`, and a
Vulkan-linked one would error enumerating devices on a GPU-less runner anyway — same as the Windows
GPU jobs). The module's glibc floor is the ubuntu baseline; it lands next to a manylinux_2_28
library, which is fine for a GPU artifact (a host with a Vulkan driver is not a RHEL 8 host). GPU
runtime `libvulkan.so.1` is supplied by the consumer's driver — nothing is bundled (same policy as
every GPU backend).

**Windows arm64 Vulkan (`vulkan-windows-aarch64`).** Added at the llama.cpp b11395 bump, when upstream
put a Windows arm64 Vulkan build into its release set (#29954). `build-windows-arm64-vulkan` uses the
arm64 CPU job's toolchain below (`windows-11-arm`, `clang-cl`, `GGML_OPENMP=OFF`) and installs the SDK
exactly as upstream's release job does: LunarG's x64 installer with the `com.lunarg.vulkan.arm64`
component (the arm64 import library; its x64 `glslc` ran under the runner's x64 emulation until b13264, Shaderc compiles the shaders at run time since); the SDK
version is upstream's `VULKAN_VERSION`, not the one the x86-64 Vulkan job pins through
`jakoch/install-vulkan-sdk-action`. Build-only like every GPU job (`-DJLLAMA_MODULE_ONLY=ON`, one
`ggml-vulkan.dll`), and part of the `windows-aarch64` smoke set, so that row of `smoke-natives`
puts it next to the CPU library and sees ggml skip it on the GPU-less runner.

**Windows arm64 CPU (`cpu-windows-aarch64`, in `llama-platform`).** `build-windows-arm64` runs
natively on GitHub's free `windows-11-arm` runner (`ilammy/msvc-dev-cmd` `arch: arm64`, Ninja
Multi-Config, `-DOS_ARCH=aarch64 -DJLLAMA_BACKEND_DL=ON`) and writes `Windows/aarch64/cpu/`: the
modular layout (`jllama.dll`, `ggml.dll`, `ggml-base.dll`, `ggml-rpc.dll` and **one** `ggml-cpu.dll`
-- ggml has no ARM variant list for Windows, so no `GGML_CPU_ALL_VARIANTS`), so the Vulkan and OpenCL
module jars can join it. **That one module is built for `armv8.2-a+dotprod+fp16`** (`GGML_CPU_ARM_ARCH`,
since 2026-12-07, TODO WN1; `test-cpp-windows-arm64` the same): with `GGML_NATIVE` off and no arch, clang-cl
defines NEON only, and the module ran ARMv8.0 kernels -- measured on Graviton's Linux modules, `armv8.0_1`
116.6/43.3 t/s against `armv8.2_2` 271.4/61.6 (prompt/generation). Every Snapdragon Windows 11 supports has
both extensions; upstream's own Windows arm64 CPU build goes further, `-march=armv8.7-a` in its toolchain file. `ctest` moved to **`test-cpp-windows-arm64`** (a static `clang-cl` build with
the tests on the same runner), as on every modular platform. No Java change
was needed: `OSInfo` already maps a Windows-on-ARM JVM (`os.arch=aarch64`)
to `Windows/aarch64` (it isn't in `archMapping`, so it falls through `translateArchNameToFolderName`).
sccache runs here too, from its native `aarch64-pc-windows-msvc` release (it wraps `clang-cl`; see
"sccache on every Windows Ninja job" above). **Compiler: `clang-cl`, not MSVC
`cl.exe`.** ggml's `ggml-cpu/CMakeLists.txt` aborts with *"MSVC is not supported for ARM, use clang"*
via `if (MSVC AND NOT CMAKE_C_COMPILER_ID STREQUAL "Clang")`; `clang-cl` (LLVM's MSVC-compatible driver)
satisfies that guard (compiler id `"Clang"`) while keeping CMake's `MSVC=TRUE`, so the hybrid-CRT
block still applies and the generator stays Ninja Multi-Config. The job passes
`-DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl`; `msvc-dev-cmd` supplies the MSVC
headers/libs/linker **and the bundled clang-cl/lld-link** (`VC\Tools\Llvm\ARM64`), so no separate
LLVM install is needed. It also passes **`-DGGML_OPENMP=OFF`**: with clang-cl, ggml links LLVM's
OpenMP (`libomp.lib` → `libomp140.aarch64.dll` at runtime), which — unlike MSVC's `vcomp140.dll`,
which at least ships in the VC++ redistributable — is in no redistributable at all, so the test exe
(and any consumer) failed to launch with `0xc0000135` (`STATUS_DLL_NOT_FOUND`). Disabling OpenMP
makes ggml use its own `std::thread` threadpool, leaving the arm64 `jllama.dll` self-contained.
**Every** Windows CPU job passes the flag now, arm64 and x86 alike -- for arm64 it was the
dependency, for x86 it is a measured ~2x on token generation (see "`GGML_OPENMP=OFF` on every
Windows CPU job" above), so the two reasons converged on one setting. (Upstream llama.cpp instead cross-compiles arm64 from an
x64 runner with `vcvarsall amd64_arm64` + a `clang`/`clang++` toolchain file and no arm64 tests; the
native-runner + `clang-cl` route here keeps the hybrid CRT and lets `ctest` run on real ARM hardware.)

## Additional GPU-backend natives (ROCm/HIP, SYCL, Win-arm64 OpenCL, OpenVINO)

Seven further GPU module jars extend the matrix toward upstream llama.cpp's full release set, with
the same natives-jar wiring as every other one (see "Natives jars"; each build job is in
`package.needs`, **fail-loud**). All are **build-only** (GitHub runners have no matching GPU),
module-only (`-DJLLAMA_MODULE_ONLY=ON`, one `libggml-<x>.so` / `ggml-<x>.dll`) and bundle **no**
vendor runtime.

| Classifier | GGML flag(s) | Job runner / toolchain | Directory / module |
|---|---|---|---|
| `rocm-linux-x86-64` | `GGML_HIP=ON -DCMAKE_HIP_COMPILER=… -DGPU_TARGETS=…` | `ubuntu-24.04` + ROCm 10 TheRock wheels (pip, `rocm-sdk path`) | `Linux/x86_64/rocm/libggml-hip.so` |
| `rocm-windows-x86-64` | `GGML_HIP=ON` | `windows-2022` + ROCm 10 TheRock wheels (pip) | `Windows/x86_64/rocm/ggml-hip.dll` |
| `sycl-linux-x86-64` | `GGML_SYCL=ON -DGGML_SYCL_F16=ON` (`icx`/`icpx`) | `ubuntu-24.04` + Intel Deep Learning Essentials 2026.2.0 + oneDNN 2026.1.0 (offline installers) + Level Zero 1.34.0 debs, as upstream's `ubuntu-24-sycl` | `Linux/x86_64/sycl/libggml-sycl.so` |
| `sycl-windows-x86-64` | `GGML_SYCL=ON -DGGML_SYCL_F16=ON` (`icx`) | `windows-2025` + Deep Learning Essentials 2026.2.0 + oneDNN 2026.1.0 (offline installers) + the Level Zero SDK 1.34.0 zip, as upstream's `windows-sycl` | `Windows/x86_64/sycl/ggml-sycl.dll` |
| `opencl-windows-aarch64` | `GGML_OPENCL=ON …ADRENO_KERNELS=ON` (clang-cl, `GGML_OPENMP=OFF`) | `windows-11-arm` (arm64 CPU job's toolchain) | `Windows/aarch64/opencl/ggml-opencl.dll` |
| `openvino-linux-x86-64` | `GGML_OPENVINO=ON` | `ubuntu-24.04` + OpenVINO apt | `Linux/x86_64/openvino/libggml-openvino.so` |
| `openvino-windows-x86-64` | `GGML_OPENVINO=ON` | `windows-2025` + OpenVINO archive | `Windows/x86_64/openvino/ggml-openvino.dll` |

**No OpenCL build downloads Qualcomm's Adreno binary kernel library.** Since b12674 (#31759)
ggml-opencl fetches `adreno-opencl-kernels.dll` from the Qualcomm Software Center on every Windows
ARM64 configure and copies it with its license next to the executables
(`GGML_OPENCL_ADRENO_BIN_KERNELS_FETCH`, default ON). `llama/CMakeLists.txt` forces it OFF, as
upstream's own opencl-adreno release job does: the DLL is proprietary, under Qualcomm's license, and
a module directory holds its one module (`merge-native-artifacts.sh` refuses anything else).
`GGML_OPENCL_USE_ADRENO_BIN_KERNELS` stays at upstream's ON, so the three OpenCL modules look for the
library next to themselves first (b13614, #35471), then by name on the search path, and run their builtin kernels otherwise.

**ROCm comes from TheRock, and the version and GPU targets follow upstream.** Since ROCm 7.14 AMD
builds and releases ROCm through [TheRock](https://github.com/ROCm/TheRock); both ROCm jobs install
its Python wheels (`rocm[libraries,devel]` from `stable.repo.amd.com/rocm/whl-next/`) exactly as
llama.cpp's own `ubuntu-rocm` / `windows-rocm` release jobs do, and read the paths back with
`rocm-sdk path`. The ROCm version follows upstream's `release.yml` at the pinned `GIT_TAG` —
**re-check it on every llama.cpp bump**. The `GPU_TARGETS` lists deliberately go **further than
upstream's**: they are every target TheRock builds for that OS (its `SUPPORTED_GPUS.md`). On Linux
that adds gfx900/gfx906/gfx90c/gfx1153 to upstream's list, on Windows only gfx900/gfx906/gfx90c
(upstream's `windows-rocm` list already carries gfx1153, its `ubuntu-rocm` list does not — checked at
b11256). All four are "build passing" in TheRock, not release-ready.
Supporting more rather than fewer is the policy, with one limit: an extra stays only while it builds
without problems and without local patches; the moment one needs a patch or holds back a newer
ROCm/llama.cpp, drop it. The two lists differ **only** by the Instinct parts
(gfx908/gfx90a/gfx942/gfx950), which ROCm supports on Linux alone.

**The ROCm GPU code is compressed (`--offload-compress`), and CI enforces it.** Each HIP
translation unit embeds one code object per GPU target, i.e. the whole kernel set (flash attention,
mmq per quant type, …) once per architecture — stored **uncompressed** by default, which made the
Windows `jllama.dll` ~1 GB for its 23 targets (234 MB zipped, so the jar never showed it) when the
HIP backend was still linked into it; the same code sits in `ggml-hip.dll` now. That size also lands
on disk: `LlamaLoader` extracts every module jar on the classpath next to the library, i.e. on every
machine whose classpath carries the ROCm jar, with or without an AMD GPU. `llama/CMakeLists.txt`
therefore adds `--offload-compress` to the `ggml-hip` target only
(`$<COMPILE_LANGUAGE:HIP,CXX>`: its sources are HIP on Linux and CXX on Windows, where upstream
compiles HIP as C++), so clang stores every bundle zstd-compressed (a `CCOB` bundle) and the HIP
runtime inflates it when the module loads. Upstream llama.cpp does **not** do this (it did from b13465, #35094, and reverted it at b13487, #35140, over a ccache issue of its Ubuntu ROCm release); its
`ggml-hip.dll` carries the same uncompressed code (for 20 targets). `.github/verify-hip-offload-compressed.py` runs after the build in
both ROCm jobs (over `ggml-hip.dll` / `libggml-hip.so`, `hipoffload.NAMES`), prints the module size and bundle counts (also into the job summary), and fails on
any uncompressed bundle (`__CLANG_OFFLOAD_BUNDLE__`) or on none compressed — a toolchain or upstream
change that drops the flag reds the job instead of quietly shipping the 1 GB library again. The
jar barely shrinks (zip already compressed the code); what shrinks is the extracted library.

**SYCL is fp16 on both OSes, one jar each**, as upstream's SYCL release builds (`GGML_SYCL_F16=ON`).
The second Linux precision (`sycl-fp32-linux-x86-64`, fp32 accumulation) was dropped with the modular
natives: nobody had asked for it, and two modules of the same backend on one classpath would both
register the same device. **Both SYCL jobs install upstream's toolchain, pinned by installer URL**
(`KEEP IN SYNC WITH UPSTREAM` in `publish.yml`, read off `release.yml`'s `ubuntu-24-sycl` / `windows-sycl` jobs
at the pinned tag; the bump runbook lists it): Intel's Deep Learning Essentials bundle (DPC++, MKL, TBB) plus
the separate oneDNN installer (b11654, #30131 -- until the b11800 bump the Linux job took the same components
from Intel's apt repository, unpinned, and the Windows job the 2025.3.3 bundle that still carried oneDNN), and
the Level Zero loader/SDK upstream's jobs have had since #21597 / #29273 (`GGML_SYCL_SUPPORT_LEVEL_ZERO_API`,
default ON, links `ze_loader` when found and only warns without it). **The Level Zero half changed the shipped
modules**: the ones built from the apt packages / the 2025.3 bundle never found a loader (run 38870889665's
package job listed none), so both modules import it now -- `libze_loader.so.1` / `ze_loader.dll`, the Intel GPU
driver's -- and the Windows module needs the oneAPI 2026 runtime (`sycl9.dll`, `mkl_sycl_blas.6.dll`) instead of
2025.3's `sycl8.dll` / `mkl_sycl_blas.5.dll`; the README classifier table names both. **oneDNN is required**: since
llama.cpp #29107 (b11636) `GGML_SYCL_DNN` (default ON) fails the configure
when oneDNN is missing or is a CPU-only build, where it used to warn and build a module whose flash attention
runs the slower MKL path -- which is what the Linux module had been until the b11639 bump. The module then
needs `libdnnl.so.3` / `dnnl.dll` at run time, from the same oneAPI environment (`setvars.sh`) as MKL.

The Linux jobs that install a multi-GB vendor toolchain (CUDA, ROCm, SYCL) start with
`ggml-org/free-disk-space` — the same guard upstream llama.cpp's CUDA/ROCm jobs use (ROCm also clears the
tool cache, as upstream does, which is safe only because the step runs before `setup-java`).

The vendor toolchain install steps in `publish.yml` are **first-pass** (apt repos / vendor installers
pinned to a specific version): if a URL/version 404s in CI, the job fails loud and the step is adjusted
— the failure is intentional signal, not a regression to hide behind `continue-on-error`.

## macOS arm64: three build jobs, one shipped dylib

macOS arm64 is the **only** platform built by more than one job; one of them ships, as the natives
jar `metal-macos-aarch64` (directory `Mac/aarch64/metal/`, in `llama-platform`):

| Job | Build flags | Artifact | Role |
|---|---|---|---|
| `build-macos-arm64-metal-15` (macos-15) | `-DGGML_NATIVE=OFF` (Metal and embedded shaders are the defaults) | `natives-metal-macos-aarch64` | **shipped** |
| `build-macos-arm64-metal` (macos-26) | (none) | `macos-26-metal` | test-only |
| `build-macos-arm64-no-metal` (macos-15) | `-DGGML_METAL=OFF -DGGML_NATIVE=OFF` | `macos-15-no-metal` | test-only (writes `Mac/aarch64/cpu/`) |

The shipped variant is the metal-15 build: it was chosen as the only one with Metal and
`GGML_NATIVE=OFF`, and of the two Metal builds it is the one on the older image (macos-15 against
macos-26); the other two exist to prove the no-Metal path and the newest macOS SDK still build and pass
the Java suite. None of the three is host-native: `llama/CMakeLists.txt` forces `GGML_NATIVE` OFF in every build, whatever the job passes, so
the `-DGGML_NATIVE=OFF` of two of them is redundant and the macos-26 job compiles for the same
portable CPU baseline (TODO CM9; it was described as host-native before). Every Metal build embeds its
shaders: `llama/CMakeLists.txt` forces `GGML_METAL_EMBED_LIBRARY` ON on Apple, because a build without
it looks for a compiled `default.metallib` or the `kernels/*.metal` sources at run time, which no jar
ships (the two Metal jobs passed upstream's deprecated `-DLLAMA_METAL_EMBED_LIBRARY=ON` until
2026-12-07, which reaches ggml only where llama.cpp adds ggml itself). The two Metal builds write
the **same** directory, which is why the test-only artifacts are named outside the `natives-*` glob.
The macos-26 Metal build ran on `macos-14`, which GitHub retires by 2026-11-02 (with brownouts in
October 2026 that fail every `macos-14` job); it moved to a **pinned**
`macos-26`, not `macos-latest`, so the image cannot change under it unnoticed, and not to `macos-15`,
which the other two jobs already cover. Its Java test job runs with `-ngl 0`, so it exercises the
Metal-enabled build on the CPU; only `Java Tests macOS 15 arm64 (Metal)` offloads to the GPU.

**Why that naming matters (the incident).** Two artifacts sharing a relative path, downloaded with
one glob and merged, get extracted onto one file — and the survivor can be a **byte-level hybrid** of
both, not either input. All three macOS jobs used to upload under one glob: the published dylib's
ad-hoc linker signature then no longer matched its own `__TEXT` pages and macOS **SIGKILLed every
process that loaded it** (shipped broken in 5.0.6 and several 5.0.7 snapshots; 66/4078 and 1141/4097
code pages failed their stored hashes).

**The guard: `.github/merge-native-artifacts.sh`.** The three consumer jobs download `natives-*`
**unmerged** (`merge-multiple` off → one subdirectory per artifact) and let that script do the merge.
Each artifact must hold exactly the directory its row in `natives.csv` names, and no relative path may
be claimed twice. Note **why the check runs before the merge**: a collision still leaves exactly one
file on the path, so a post-merge assertion cannot see it — it is only observable while the artifacts
are still separate. A future job that reopens the hole reds the pipeline instead of shipping a
corrupt binary.

**macOS holds back the publication, not `package` (since 2026-12-26).** GitHub hands out few macOS
runners, and on 2026-12-26 (run 51940456625) none for a day: the three macOS builds were cancelled ("job was not
acquired by Runner of type hosted"), and `package`, which waited for them, was skipped with every smoke run,
the RHEL 8 load test and the report behind it, while 55 jobs were green. The macOS library cannot come from a
Linux runner (Metal, Security.framework and the linker's ad-hoc signature need Apple's SDK; the other platforms' clang builds do not change
that), so its jar has a packaging job of its own: `package` builds every other jar
(`merge-native-artifacts.sh … without-macos`, `package-smoke-sets.sh … without-macos`), and **`package-macos`**
(an Ubuntu runner, `needs: [package, build-macos-arm64-metal-15]`) adds `metal-macos-aarch64` to the jars `package` uploaded, with
the two executions of the `natives` profile that jar takes, loads all 23 at once and uploads the macOS smoke
set. The publish jobs need the three macOS Java test jobs and `smoke-natives-macos`, and merge every
artifact again with the full list, so nothing is published without the macOS jar or with a red macOS
test. `check-natives.py` fails when `package` waits, transitively, for a job on a macOS runner.
(Tolerating the missing job in `package` with an `if:` was no way: a skip or failure reaches every job
further down the chain, see "Code signing".)

**The end-to-end gate: `smoke-natives-macos`.** The three macOS Java test jobs each test the dylib
*their own job* built, so until now nothing exercised the **packaged** artifact on macOS — Linux and
Windows had smoke jobs downstream of `package`, macOS had none, which is why this bug reached
three releases with a fully green pipeline. The job (`needs: [package-macos]`, `macos-15`, gates both
publish jobs) downloads the `llama-smoke-macos-aarch64` smoke set and runs
`.github/smoke-native-macos.sh`, which extracts `Mac/aarch64/metal/libjllama.dylib` from the
**`metal-macos-aarch64` natives jar** of the set and asserts two things: `codesign --verify
--strict` (re-hashes the code pages against the signature's stored hashes — the direct check for a
dylib assembled from two builds) and a real JVM load via `.github/smoke/NativeLoadSmoke.java`
(compiled with `javac` first and run as `java -cp <classes>:'<set>/*' NativeLoadSmoke` -- not through
the single-file source launcher, which Java 8 lacks and the post-release consumer runs this script
on), which forces
`LlamaLoader.initialize() → System.load() → JNI_OnLoad` and then crosses JNI for
`getLlamaCppBuildInfo()`, checked against the `LlamaCppVersion` pin. A third check comes first:
the dylib's `minos` (`otool -l`, `LC_BUILD_VERSION`) must not exceed **15.0**, the supported floor.

**Minimum macOS: 15.0, pinned, not inherited.** `llama/CMakeLists.txt` sets
`CMAKE_OSX_DEPLOYMENT_TARGET` to `15.0` before `project()` (an explicit `-D` or
`MACOSX_DEPLOYMENT_TARGET` still wins). Without it the linker takes the build host's own macOS
version, so moving the shipped build to a newer runner image would silently drop every user on the
older release, and no test would see it -- they all run on that same newer image. `build.sh` prints
`minos`/`sdk` of every dylib it builds, and the smoke above fails a shipped one above 15.0. Raise
the floor in both places together, deliberately: `JLLAMA_MAX_MINOS` in the smoke and the CMake
default.

Two macOS specifics: its smoke set holds **one** natives jar (macOS has no GPU module jar: Metal is
compiled into the library), and it asserts native loadability plus the code signature rather than a
server round trip, so it does not reuse `smoke-test-natives.sh`. Deliberately cache-free (~1 min, no
GGUF restore; its HTTPS round downloads the 1 MB `stories260K.gguf` itself): a full model-backed
macOS server smoke would be strictly more, but this catches the failure class that actually shipped
and is cheap enough to always run. It is the macOS member of the cross-repo convention in
[`../workspace/policies/fat-jar-release-assets.md`](../workspace/policies/fat-jar-release-assets.md)
("No release asset is attached that CI has not run" -- here: no natives jar is published that CI has
not loaded), which BAF and srcmorph implement with the `java/smoke-fatjar-cli` action of bernardladenthin/actions.

## Smoke sets: the published jars launched before they are published

There are **no fat jars** (see "Natives jars"), so the artifacts CI has to launch are the natives
jars themselves, on the classpath a consumer gets from Maven. The `package` job assembles one
**smoke set** per desktop platform -- `.github/package-smoke-sets.sh <llama/target> <runtime-deps>
<out>`: the classes jar, its runtime dependencies (`mvn dependency:copy-dependencies
-DincludeScope=runtime`), the platform's library jar and every GPU module jar of the platform, the
jar list taken from `check-natives.py smoke-set <target>` -- and uploads each alone as
`llama-smoke-<target>` (`linux-x86-64`, `linux-aarch64`, `windows-x86-64`, `windows-aarch64`,
`macos-aarch64`, this one from `package-macos`), small enough for a matrix row to download. `check-natives.py` holds the uploads
and the rows of `smoke-natives` to the targets `natives.csv` derives, so a new platform cannot ship
unlaunched.

1. **`smoke-natives`** (matrix, `fail-fast: false`; rows `linux-x86-64` on `ubuntu-latest`,
   `linux-aarch64` on `ubuntu-24.04-arm`, `windows-x86-64` on `windows-2025`,
   `windows-aarch64` on `windows-11-arm`; `needs: [package]`). Each row runs
   `java -cp '<set>/*' net.ladenthin.llama.server.ServerLauncher` (`smoke-test-natives.sh`, in
   PowerShell `smoke-test-natives.ps1`) on a GPU-less runner with the draft model: poll
   `/health` to 200, assert a `/v1/chat/completions` choice and the WebUI at `/` (`smoke_assert_webui`: a build
   without the `webui-generated` artifact compiles the empty-asset stub silently, which answers 404), and require the loader line
   `[jllama] native backend '<lib>' loaded ... with GPU module(s) ...` naming **every** module jar of
   the platform (read from `natives.csv`, `smoke-lib.sh` / `Get-SetModules`) -- so every GPU module
   put in place and skipped by ggml for lack of a runtime is exercised on the published jars; then
   the HTTPS round (see "HTTPS: BoringSSL, statically"). The Linux rows re-run the bytecode gate over
   the set and the `linux-x86-64` row the RPC smoke (`smoke-rpc.sh`, two JVMs from the same set).
2. **`smoke-natives-macos`** -- the `macos-aarch64` set, see "macOS arm64".
3. **`smoke-agent-linux`** -- the published agent's thin jar with its dependencies on one classpath
   with the `linux-x86-64` set (see "Local coding agent").

`publish-snapshot` / `publish-release` `need` all three (a matrix job is done when every row is;
fail-loud gating). They stage and sign every Central artifact locally, and `finalize-publication`
collects and freezes the publication (see "Signed publication"): the classes jar, every natives jar,
every module's pom (`llama-parent` and `llama-platform` included: maven-gpg writes
`target/<artifactId>-<version>.pom` next to its `.pom.asc`, also for a pom-only module), each reactor
module's CycloneDX JSON, sources, javadoc, the agent's thin jar, the signed llama.cpp source archive,
and the two AARs with the `.aar.asc` Gradle writes next to them, their poms
(`build/publications/<publication>/pom-default.xml`) and their sources/javadoc jars
(`build/distributions/`). `github-snapshot` / `github-release` attach exactly those files and sign or
assemble nothing (no `sign-fatjars.sh`, no `environment:`). Until 2026-10-12 the collect steps copied
jars and bare AARs only: every pom was missing, `llama-platform` was absent entirely, the AARs went out
unsigned and the `*.jar`-only signature check never noticed. The collection is shared across all
four Java repositories (`java/finalize-publication` of bernardladenthin/actions); the local
`.github/release-assets.json` declares the native/Android extras. It discovers all reactor modules from their POMs and all native classifiers from
`natives.csv`, includes `llama-ffm`, renames each `target/bom.json` to its Central name and reports
missing outputs/signatures. After a complete upload, `github-snapshot` deletes every asset of the
`snapshot` pre-release the run did not upload, each printed by name (`gh release upload --clobber`
never removed anything: 208 assets, 109 of them from 5.0.x). The prune refuses an empty upload,
treats an asset that is already gone as removed and fails only after trying every deletion; a
versioned release (`v<digit>...`) is refused as a rolling tag, so it is never pruned. An incomplete
collection never reaches the job (the gate fails first), and the snapshot update itself refuses one
before any change. The whole snapshot update is serialized; it rejects late older
commits/runs, and updates the source tag and notes to the uploaded commit and run after a complete
upload; the first snapshot of a repository is a draft until then, so a failed first upload leaves
neither a public pre-release nor a tag. Why it prunes asset by asset instead of
deleting and recreating the release -- the job's first form, which failed in every burst of main
pushes in May 2026 -- is recorded in `workspace/policies/fat-jar-release-assets.md`, "The `snapshot`
pre-release holds exactly the current upload".

The common part of the three smoke scripts is `.github/smoke-lib.sh` (`smoke_classpath`,
`smoke_set_modules`, `smoke_assert_loader_line`); the PowerShell script repeats it, since the Windows
rows run without bash.

## WebUI (llama.cpp Svelte UI) embedding

The llama.cpp WebUI is **built once in CI and shared to every native build**, then
compiled into `libjllama` so the embedded server (`server-http.cpp`) can serve it.
This repo commits no build outputs, so the assets are produced per-pipeline, never
checked in (same policy as the native libs).

Pipeline (`.github/workflows/publish.yml`):

1. **`build-webui` job** (ubuntu — the *only* job that runs `npm`): resolves the
   pinned `b<nnnn>` tag from `llama/CMakeLists.txt`'s `JLLAMA_GIT_TAG` (checking out
   `JLLAMA_GIT_COMMIT` instead when that is set, see "Upgrading/Downgrading"), sparse-checks-out
   `ggml-org/llama.cpp@<tag>` `ui/apps/chat` (`tools/ui` until b12453, upstream #32032), `ui/lib/ui` (Llama UI, whose
   sources the app compiles since b12480, #32468), `ui/lib/voice` (Llama Voice, compiled through two vite
   aliases since b12587, #32531 -- without it vite fails with "Could not load ../../lib/voice/src/index.ts")
   `ui/lib/harness` (Llama Harness, the agentic loop, compiled through one vite alias since b12688,
   #32927 -- without it "Could not load ../../lib/harness/src/index.ts", measured), `ui/lib/huggingface`
   (Llama Hugging Face, the sharing of conversations to Hugging Face datasets, compiled through a vite alias
   since b12811, #32608 -- without it "Could not load ../../lib/huggingface/src/index.ts", measured; sharing
   stays off: since b13125, #34178, a build has it unless `VITE_PUBLIC_HUGGING_FACE=false`, which the job sets) and `ui/lib/mcp` (Llama MCP, the
   MCP client of the app's MCP extension, compiled through a vite alias since b13100, #34091 -- without it
   "Could not load ../../lib/mcp/src/index.ts", measured; it imports the MCP SDK from the app's install). Not
   `ui/lib/demo` (the demo
   harness, b12794, #33125): a devDependency `file:../../lib/demo` that npm ci leaves as a dangling link and
   neither the build nor the license texts need,
   runs the upstream Svelte build
   (`npm ci && npm run build`), gzips `dist/` into `dist/_gzip/` (LLAMA_UI_GZIP
   parity), then runs upstream's own **`scripts/ui-assets.cmake`** (a plain `cmake -P`
   script, **no npm and no host executable**) to produce the platform-independent
   **`webui-generated/ui.cpp` + `ui.h`**, uploaded as the `webui-generated` artifact.
   Upstream **#28445** deleted the `tools/ui/embed.cpp` host tool this job used to
   compile and replaced it with that script plus `ui.cpp.in`/`ui.h.in` templates; the
   job passes `BUILD_UI=OFF HF_ENABLED=OFF` so the script takes its priority-1 path
   ("pre-built assets in `<UI_SOURCE_DIR>/dist`") over the tree npm just built — no
   second npm run, no Hugging Face download. `LLAMA_UI_GZIP` is upstream's own knob
   and replaced the job's hand-rolled gzip loop. The sparse checkout therefore needs
   **`scripts` as well as `ui/apps/chat`, `ui/lib/ui`, `ui/lib/voice`, `ui/lib/harness`, `ui/lib/huggingface` and `ui/lib/mcp`**. **The completeness guard cannot be a bare
   `grep LLAMA_UI_HAS_ASSETS`**: `ui.h.in` emits `/* #undef LLAMA_UI_HAS_ASSETS */`
   for an empty table, so that token is present either way and the check passes the
   failure case — the old `embed.cpp` emitted no such line, which is why the naive
   grep used to work. The job asserts the **active** `#define` plus a non-zero count
   parsed out of `std::array<llama_ui_asset, N>`.
2. **Every native build job** (`needs: [startgate, build-webui]`) downloads that
   artifact into `webui-generated/` before building. npm never runs in the dockcross
   cross-compilers (which have no node) or per-platform.
3. **CMake** (the "WebUI assets" block in `CMakeLists.txt`): if
   `webui-generated/ui.cpp` + `ui.h` exist, compiles `ui.cpp` in and adds its dir to
   the include path — the generated `ui.h` `#define`s `LLAMA_UI_HAS_ASSETS`, which
   activates `server-http.cpp`'s static-asset routes. If absent, it falls back to the
   empty-asset stub `src/main/cpp/webui_stub/ui.h` (no embedded UI) so local builds —
   and any job without the artifact — still build and run.

The WebUI version **auto-follows** the pinned `JLLAMA_GIT_TAG`: a llama.cpp version bump
needs no extra step here, `build-webui` re-reads the tag and rebuilds the matching UI.

**Building the WebUI locally** (optional — a plain `cmake` build uses the stub and
ships no UI):
```bash
# needs node/npm + network for the asset build; the embed step is plain cmake -P
# the pinned commit (JLLAMA_GIT_COMMIT): the number may not be tagged yet, a commit always fetches
C=$(sed -n 's/^set(JLLAMA_GIT_COMMIT "\([0-9a-f]*\)").*/\1/p' llama/CMakeLists.txt)
git init -q /tmp/lc && git -C /tmp/lc fetch -q --depth 1 https://github.com/ggml-org/llama.cpp "$C" \
  && git -C /tmp/lc checkout -q FETCH_HEAD
( cd /tmp/lc/ui/apps/chat && npm ci && npm run build )
mkdir -p webui-generated /tmp/ui-gen
cmake -DUI_SOURCE_DIR=/tmp/lc/ui/apps/chat -DUI_BINARY_DIR=/tmp/ui-gen \
      -DLLAMA_SOURCE_DIR=/tmp/lc -DBUILD_UI=OFF -DHF_ENABLED=OFF -DLLAMA_UI_GZIP=ON \
      -P /tmp/lc/scripts/ui-assets.cmake
cp /tmp/ui-gen/ui.cpp /tmp/ui-gen/ui.h webui-generated/
cmake -B build && cmake --build build --target jllama   # now embeds the real UI
```
`webui-generated/` is git-ignored.

## CI build cache & parallelism (sccache + Depot)

The native build dominates CI time (134 llama.cpp model TUs + ggml + the 16.6k-line
`httplib.cpp`, all at `-O3`). Two knobs in **`.github/build.sh`**, both behind the
`use_cache` `workflow_dispatch` input (default **true**), keep it fast and stop the macOS
runners OOM-ing.

**`BUILD_JOBS` — compile parallelism.** `build.sh` builds with `cmake --build -j${BUILD_JOBS}`
(default: all cores, via portable `nproc` → `sysctl -n hw.ncpu` → `4` detection). GitHub's
~7 GB **macOS arm64** runners OOM under full `-j` when `httplib.cpp` co-schedules with the
model TUs; the runner is then killed as **SIGTERM / exit 143** ("received a shutdown
signal"), which *looks* like a timeout but is an out-of-memory kill. The three macOS build
jobs therefore set `BUILD_JOBS: 2` to bound peak memory.

**`sccache` → Depot Cache — shared compiler cache.** When `USE_CACHE=true` **and** `sccache`
plus a cache token are present, `build.sh` adds
`-DCMAKE_C_COMPILER_LAUNCHER=sccache -DCMAKE_CXX_COMPILER_LAUNCHER=sccache` and prints
`sccache --show-stats`. **Per-job cache summary:** when running in CI (`GITHUB_STEP_SUMMARY` set),
`build.sh`/`build.bat` also parse those stats and append a small `### sccache statistics` table
(`Cache hits | Requests | Hit rate`) to the job summary — the sccache/Depot analogue of upstream
llama.cpp's `ccache-action` "CCache Statistics" table, per-job (GitHub does not merge job
summaries). It is best-effort (skipped silently if the numbers can't be parsed) and only emitted
when sccache was actually the launcher; local runs (no `GITHUB_STEP_SUMMARY`) are untouched. The
cache lives in **Depot Cache** over sccache's **WebDAV** backend:

- `SCCACHE_WEBDAV_ENDPOINT: https://cache.depot.dev`
- `SCCACHE_WEBDAV_TOKEN: ${{ secrets.DEPOT_TOKEN }}` — a Depot **organization** token, stored
  as the repo secret **`DEPOT_TOKEN`**.

Because `sccache` is **content-addressed** and llama.cpp is pinned (`JLLAMA_GIT_TAG b13795`), the
~280 upstream object files are byte-identical every run, so a warm cache recompiles only the
*changed* files. Depot's cache is **shared across all branches** (unlike GitHub's
per-branch `actions/cache`), so every branch builds incrementally; a `b<nnnn>` version bump
naturally invalidates the upstream entries (their content changed) with no manual step. It
stays `-O3`, and a hit is the object the same command line compiles (release-safe). That is
**bit-identical** to a clean build for C and C++; for HIP it is identical up to the per-TU CUID symbol
name, which clang derives from the command line sccache slightly changes (measured with a pinned
`-cuid`: byte-identical; see "sccache on every Windows Ninja job").

**HIP on Linux needs its own launcher.** There ggml compiles the HIP TUs as the CMake language HIP,
which `CMAKE_{C,CXX}_COMPILER_LAUNCHER` do not reach, so `build.sh` adds
`-DCMAKE_HIP_COMPILER_LAUNCHER=sccache` when `GGML_HIP` is in the cmake args. Before it the Linux ROCm
job counted 2 requests (both C/C++) for a 2:50 h build. Measured in Docker with the job's toolchain
(TheRock 10.0.0, clang 23, `GPU_TARGETS=gfx1100`, sccache 0.18.0 over a local WebDAV server): 310 s
uncached, 157 of 157 hits and 10 s warm. With sccache's **disk** backend before 0.20.0 (a local build,
never CI) some TUs failed with `Failed to parse included file path`: its preprocessor cache mode read
clang's `-E` output as text, which `--offload-compress` makes a compressed bundle; 0.20.0 and later
recognise the bundle (mozilla/sccache#2788). Both scripts also default `SCCACHE_IDLE_TIMEOUT` to 0: with sccache's 600 s the
server stopped during long builds and the stats table counted only what came after (67 of ~160
requests in the Windows ROCm job, 2 in the Linux one).

**When the cache itself fails** (since 2026-12-27): sccache answers a failed lookup with a compile, like a miss, and
writes the reason only into its server's log. In Publish run 52010442694 (and one s390x part of 51940456625) nearly every
lookup of a job failed after a few hits, `Cache read errors` 175 of 185 requests for Linux ROCm, and the job built
uncached, while the other jobs of the run read the same cache without an error. The cause is not known. `build.sh` starts
the server itself, with `SCCACHE_LOG=error` and a log file for that process only, and prints the log's first lines
(`sccache-srv|`) and a warning annotation when the statistics count read errors, write errors or timeouts. `build.bat` does not: no
Windows job has shown it.

**Safety / transparency.** It is **inert** until `DEPOT_TOKEN` is configured and on **fork
PRs** (secrets are hidden there) — those simply compile normally; the `Install sccache` step
is `continue-on-error`; `use_cache=false` forces a pristine, from-scratch build; and **a `v*` tag
build is always from scratch** (the workflow-level `USE_CACHE` is `false` on a tag ref whatever the
dispatch input says, TODO.md delivery roadmap item 8), so no release object comes out of the shared
cache -- the cache provider stays out of a release's trust chain. Crucially,
`build.sh` runs a **probe-compile health-check** (`sccache_can_wrap_compiler`) before trusting
sccache as the launcher: it compiles a trivial TU *through* sccache, and only sets
`-DCMAKE_{C,CXX}_COMPILER_LAUNCHER=sccache` if that succeeds. So a sccache that is present but
**crashes** (the in-container panic that stalled phase 2) also falls back to an uncached, green
`-O3` build — it logs the Rust panic backtrace (and the detached server's log) for diagnosis but never reds the build. This closes the gap the original
absent-only guard left.

**The fork-PR `.sccache_check` 403 (mac-only symptom) and its two guards.** A fork PR (e.g.
`vaiju1981/java-llama.cpp` → upstream) runs with secrets withheld, so `SCCACHE_WEBDAV_TOKEN`
(`= secrets.DEPOT_TOKEN`) is **empty**. Depot rejects the unauthenticated server-startup
`.sccache_check` with **403 Forbidden** (`PermissionDenied (temporary) … Forbidden`), and
because sccache treats a failed startup check as fatal, *every* TU dies. The symptom looked
**mac-only** purely because of an asymmetry in how sccache reaches `PATH`: the macOS jobs ran
`brew install sccache` **unconditionally** (`if: USE_CACHE == 'true'`), whereas the
Linux/dockcross/aarch64 jobs only **fetch** sccache when a token is present (the `[ -n
"$SCCACHE_WEBDAV_TOKEN…" ]` guard in `build.sh`'s fetch block) — so on a tokenless fork PR
mac was the only platform with sccache on `PATH` to misfire. Two independent guards now prevent
it: **(1)** every `Install sccache` step is gated `if: env.USE_CACHE == 'true' && env.SCCACHE_TOKEN_SET
== 'true'` (`env.SCCACHE_WEBDAV_TOKEN != ''` until the token moved into the build step, TODO CI7), so a tokenless fork PR never even installs sccache (mac now matches Linux; since 2026-12-06 the
macOS jobs have no install step at all -- `build.sh` fetches the `aarch64-apple-darwin` release archive
there too, pinned by SHA-256 like the Linux ones, behind the same token guard, instead of an unpinned
`brew install sccache` on the job that builds the shipped dylib, TODO CI8); and **(2)**
`build.sh`'s build step **retries once without the launcher** when the build fails *and* the
output shows an sccache cache error (`sccache: error` / `Server startup failed` / `cache storage
failed`) — a clean uncached `-O3` rebuild that is content-identical and release-safe. The retry
is gated on that error signature so a genuine compile error still fails fast and is reported
(no wasteful uncached rebuild). Guard (2) also covers an *intermittent* 403 that strikes a
valid-token job mid-build, which the one-shot probe cannot foresee.

**Rollout.** **Phase 1 — DONE & proven: the 3 macOS build jobs** (slowest + OOM-prone) —
sccache (then `brew install sccache`, since 2026-12-06 `build.sh`'s pinned download) + the env above +
`BUILD_JOBS: 2`. macOS build dropped **~40 min → ~6 min**
with a warm cache. **Phase 2 — DONE: all 5 dockcross cross-compile jobs** now have the same
steady-state env (`USE_CACHE` + `SCCACHE_WEBDAV_*` + `DOCKCROSS_ARGS`). The probe makes it safe
to enable them all at once — any container where sccache crashes falls back to an uncached green
build automatically. (The first attempt enabled all four at once without the probe and was
reverted: the static-musl sccache v0.8.2 panicked in-container and redded the build. With
v0.16.0 + the probe this is no longer a risk.) Job-by-job status:
1. `crosscompile-linux-x86_64` — ✅ **verified green** in PR #245, then on manylinux2014: sccache
   **v0.16.0** probe passed in-container (devtoolset-10 gcc), `sccache ON` over Depot WebDAV,
   warm cache 277/278 hits (99.64%), 1m46s build time. Since the CPU variants it runs in the
   manylinux_2_28 image the CUDA job already used (gcc-toolset-14), with the same env.
2. `crosscompile-linux-x86_64-cuda` (via `build_cuda_linux.sh`, which execs `build.sh`) —
   ✅ **green, full-arch always; the gcc TUs cache, and the nvcc device passes do again since
   2026-10-25 (sccache 0.19.0)** -- uncached from 2026-10-09 to 2026-10-25 (the paragraph at the end
   of this item). With CUDA 13.2 `build.sh` also wrapped nvcc
   (`-DCMAKE_CUDA_COMPILER_LAUNCHER=sccache`, scoped to CUDA builds), so both the gcc C/C++ TUs
   (134 model files + ggml + httplib) **and** the per-arch `.cu` device passes cached over Depot.
   CI dropped the single-arch validation shortcut (`CUDA_FAST_BUILD`/`CUDA_ARCH` removed from the
   job) — every run builds the full arch set and leans on the warm cache for speed. A warm run hit
   **100%** on CUDA / CUBIN / device-code (139 CUDA hits, 99.86% overall, 3 misses), cutting the job
   from **~51 min cold to ~15 min warm**. The first-run debug diagnostics (`SCCACHE_LOG` /
   `SCCACHE_ERROR_LOG` / `RUST_BACKTRACE`) were dropped once confirmed; `sccache --show-stats` still
   prints the hit table every run. **CUDA 13.3 regression (caught on the b10333/CUDA-13.3 publish
   dispatch, run 31339594933):** nvcc 13.3's device-compile pipeline broke sccache's nvcc wrapping —
   `fatbinary fatal: Could not open input file 'acc.compute_75.ptx'` immediately followed by
   `sccache: Compiler killed by signal 1`, on the very first `.cu` TU (a cold-cache miss, not a hit
   issue) — an sccache/nvcc incompatibility for `-virtual` architecture targets (e.g. `75-virtual`),
   not a real compile error. **Two fixes were needed, not one.** (1) The existing mid-build
   retry-without-cache mechanism (see below) didn't catch it because its trigger regex didn't include
   this failure's wording; `build.sh`'s regex now also matches `Compiler killed by signal`. (2) That
   alone still wasn't enough — verified live on the very next dispatch (run 31340386884): the retry
   fired but failed **identically**, because ggml's own `ggml/src/CMakeLists.txt` self-enables
   ccache/sccache (`GGML_CCACHE`, default `ON`) whenever it finds one on `PATH` and
   `CMAKE_C_COMPILER_LAUNCHER`/`CMAKE_CXX_COMPILER_LAUNCHER` are unset — exactly the retry's state,
   since sccache is still on `PATH` from the failed attempt (build.sh only clears its own `$LAUNCH`
   flags, not ggml's independent detection). ggml wires itself in via the **global**
   `RULE_LAUNCH_COMPILE` CMake property, which wraps nvcc too, not just C/C++ — so the "uncached"
   retry silently re-enabled the very launcher it was trying to avoid. Fix: the retry's `cmake
   -Bbuild` now also passes `-DGGML_CCACHE=OFF`, so a genuinely uncached build is guaranteed
   regardless of what's left on `PATH`. This fallback now falls back to a real, green `-O3` build
   like every other sccache/nvcc incompatibility instead of redding the job. **CUDA 13.4 with sccache 0.18.0: a third
   failure shape, and why nvcc wrapping was opt-in from 2026-10-09 to 2026-10-25.**
   `sccache: caused by: Missing "cubin" file output` followed by `sccache: Compiler killed by signal
   126`, on the first `.cu` TUs ten seconds into the build, in **every** CUDA job log examined since
   the 13.4 bump of 2026-09-27 -- runs 37643964068 and 37831180985 (2026-10-07/08), 37680715063 (the
   b11476 bump) and 37925157175 (#492, 2026-10-09). Each fell back to the uncached retry, which took
   47 to 80 minutes depending on the runner (job totals of 54 to 93 min; none came near the warm
   ~15 min), so the launcher never paid anything back and the retry threw the gcc cache away with it.
   `build.sh` then wrapped nvcc only with `SCCACHE_WRAP_NVCC=true`. **Resolved 2026-10-25:** the
   failure needs a PTX-only `compute_90`/`compute_120` target (ggml's default list, `90-virtual`; the
   cause is mozilla/sccache#2862, fix PR #2809), which this project's own list (since 2026-10-11, see
   "Upgrading CUDA Version") no longer has -- measured locally: 108/108 hits warm with sccache 0.18.0.
   The "signal 126" was an exit code printed as a signal (mozilla/sccache#2932, fixed in 0.19.0, as is
   the same misreport for every ordinary nvcc compile error, which used to trigger this retry too). So
   nvcc is wrapped by default again with sccache 0.19.0; `SCCACHE_WRAP_NVCC=false` opts out. The first
   warm run's stats table is the check that it pays back.
3. `crosscompile-linux-aarch64` — ✅ **enabled**, a **native `ubuntu-24.04-arm` build** inside the
   pypa manylinux_2_28 aarch64 image (`MANYLINUX_ARGS` forwards the env like `DOCKCROSS_ARGS`):
   `build.sh` self-fetches the aarch64 static-musl sccache in the container (the fetch block in
   `build.sh` maps `uname -m` → `x86_64`/`aarch64`) and the probe guards it. See "Linux aarch64:
   native build in the manylinux_2_28 image" below.
4. `crosscompile-android-aarch64` — ✅ **enabled** (same steady-state env; probe guards it).
5. `crosscompile-android-aarch64-opencl` — ✅ **enabled**. `build_opencl_android.sh` stages the
   OpenCL headers/loader, then delegates the jllama cmake build to `build.sh` via `exec`
   (same pattern as `build_cuda_linux.sh`), so it inherits the probe and launcher automatically.

Per-job recipe: `USE_CACHE` and `SCCACHE_WEBDAV_ENDPOINT` are workflow-level `env:` (every job has
them); a cached job adds `SCCACHE_TOKEN_SET: ${{ secrets.DEPOT_TOKEN != '' }}` to its own `env:` (a
non-secret `true`/`false` that gates its `Install sccache` step) and `SCCACHE_WEBDAV_TOKEN: ${{
secrets.DEPOT_TOKEN }}` to the `env:` of the one step that runs the build -- since 2026-12-06 not to
the job's, where every step saw it, `ilammy/msvc-dev-cmd`, `jakoch/install-vulkan-sdk-action` and
`ggml-org/free-disk-space` included (TODO CI7); the sccache server the build starts keeps the token
for the job's later steps -- and, for dockcross,
`DOCKCROSS_ARGS: "-e SCCACHE_WEBDAV_ENDPOINT -e SCCACHE_WEBDAV_TOKEN -e USE_CACHE"` — the
dockcross wrapper only forwards host env it is explicitly told to via `-e`. The fetched sccache
version is the `SCCACHE_DL_VERSION` knob in `build.sh` (default **0.23.0**; overridable per-job
to try a different build against a container that crashed another). **Windows** is handled
separately (the Visual Studio generator ignores `CMAKE_*_COMPILER_LAUNCHER`): see
"Windows native classifiers" below — the **default** Windows CPU JAR now uses the **Ninja
Multi-Config** generator (so it caches) with a `build.bat` sccache probe and a direct sccache zip
download (not `mozilla-actions/sccache-action`); the uncached MSVC build is build-and-test only
(no jar), and the Windows GPU module jobs (CUDA/Vulkan/OpenCL/ROCm/SYCL/OpenVINO) use the same Ninja
path.

**Cross-repo scope.** This Depot/sccache compiler cache makes sense only for java-llama.cpp —
it is the only sibling repo with a native (C++/JNI) build. It does not apply to the pure-Maven
siblings; why (and why the `DEPOT_TOKEN` org secret and the README "Build cache by Depot" badge
are kept jllama-only) is explained in the cross-repo status under "Deliberate non-parity":
[`../workspace/crossrepostatus.md`](../workspace/crossrepostatus.md).

## Wire-name registries (CLI options, request keys, trainer keys)

Three surfaces leave this library as names on a wire, and each is checked against the code that reads
them. The names are **enum constants**, not string literals, and each declares the contract it must
satisfy:

| Registry | Receiver it is checked against | Contract kinds | Guard |
|---|---|---|---|
| `args.ModelFlag` + `args.ModelOption` | `common_params_parser_init(params, LLAMA_EXAMPLE_SERVER).options` | `SERVER_PARSER`, `PROJECT_PSEUDO` | `src/test/cpp/test_model_flags.cpp` |
| `parameters.RequestField` | `server_schema::make_llama_cmpl_schema(...)` | `SCHEMA`, `OAI_LAYER` | `src/test/cpp/test_wire_contracts.cpp` |
| `parameters.TrainingField` | `jllama_train::config_keys()` (`train_engine.h`) | — | `src/test/cpp/test_wire_contracts.cpp` |

`cmake/extract-java-wire-names.cmake` reads the registry `.java` files at configure time and emits
`{name, contract}` pairs into generated headers; the C++ tests feed them to the receivers. It matches
**enum constant declarations only**, so prose and javadoc cannot contribute a name, and it fails the
configure when a registry declares a name twice or extracts implausibly few. For `OAI_LAYER` keys —
which by definition never reach the schema — it additionally sweeps upstream's own sources
(`tools/server/*.cpp` + `common/*.cpp`, globbed) for a *reader shape* (`json_value(x, "k", …)`,
`.contains("k")`, `.at("k")`) and emits the hit count, because the schema cannot vouch for them.

**Why the failure modes differ, and why all three need a guard.** An unregistered CLI option is a hard
parse error — `loadModel()` throws `"Failed to parse model parameters"`, so the model does not load.
The other two are worse: llama.cpp's request schema discards an unknown key without a word, and
`train_engine.cpp` reads with `j.value(key, default)`, so a dead field simply stops having an effect.
Either way a Java test asserting the string mapping (`hasKey("--mlock")`) passes forever.

**Rules when touching a registry:**

1. **Adding a name** means adding a constant with its contract. There is no `put(String, ...)` to
   bypass — that is the point.
2. **A name with no counterpart is deleted, never deprecated.** A method that writes a key the
   receiver discards reads as configuration and behaves as a no-op.
3. **The exemption checks are inverted on purpose.** A `PROJECT_PSEUDO` / `OAI_LAYER` name cannot go
   stale by outliving its constant. It *can* go stale the other way — upstream may later register a
   name we exempted, hiding a real check — so the tests assert such a name is still unknown to the
   receiver, and that the exempt set is non-empty (a generator that lost the contract column would
   otherwise exempt everything).
4. **An `OAI_LAYER` name must additionally be read by *something* upstream.** Absence from the schema
   is satisfied just as well by a key nothing reads at all, so the inverted check alone left a hole
   the exact size of the problem — `chat_template` sat in it, written by a public builder method and
   read by nobody (upstream's only occurrence of that name is the `/props` payload it *emits*). The
   reader sweep above closes it. It is a source pattern, not the parser: it proves a key is read from
   some body, not that this endpoint reads it. That is enough for the failure that occurred, a count
   of zero.
6. **An enum constant is a wire value too.** Every value of a `CliArg` enum must be one the option's
   parser accepts *and* the model can run with (`JavaCliEnumContract` in `test_model_flags.cpp`,
   `CApiEnumSweep` in `test_c_api.cpp`, both over lists CMake reads from the enum sources). There is
   no constant for "unset": a setter that is not called leaves the model's own choice. A constant
   that cannot work is deleted, like a dead name (rule 2).
5. **`WireNameRegistryTest` checks the other direction**: every declared constant must be reachable
   from some public builder method (driven reflectively), names are unique across both CLI
   registries, and every `OCP_OVERLY_CONCRETE_PARAMETER` suppression still names a real enum-valued
   setter.

`JsonParameters` additionally enforces that **every stored value is exactly one well-formed JSON
value**, checked on write. That is what stops a caller-supplied fragment
(`withJsonSchema`/`withResponseFormat`/`withStreamOptions`/`withMessagesJson`/`withToolsJson`) from
injecting sibling fields into a request body — a demonstrated defect, with duplicate keys resolving
last-wins in the native parser. Note `FAIL_ON_TRAILING_TOKENS` is load-bearing: plain `readTree`
parses the first value and ignores the rest, which would silently truncate such a fragment instead of
rejecting it.

The full record — which names were dead when, the fork-point archaeology, and the injection
reproducer — is in
[`docs/history/parameter-wire-surface.md`](docs/history/parameter-wire-surface.md).

## Local llama.cpp source patches (`patches/`)

The fetched llama.cpp source is patched before it compiles, via a generic mechanism:

- **`llama/patches/`** — drop any number of `*.patch` / `*.diff` files here. They are applied
  in **filename order** (use a numeric prefix, e.g. `0001-`, `0002-`), so keep them independent or
  ordered. Each must be a `git apply`-compatible unified diff with paths relative to the llama.cpp
  source root (`a/common/arg.cpp` / `b/common/arg.cpp`, i.e. `-p1`).
- **`llama/cmake/apply-llama-patches.cmake`** — the applier. Cross-platform (`cmake -P`, so identical on
  Linux/macOS/Windows), **idempotent** and **fail-loud** (a patch that no longer applies aborts the
  configure — a stale patch can't be silently dropped from a release build). Idempotency comes from
  a **stamp file** (`<llama.cpp-src>/.jllama-patches-applied`, recording the checked-out llama.cpp
  commit plus each patch's SHA-256) combined with git's clean/dirty state, not from per-patch
  probing: a **clean** source tree means nothing is applied yet (a fresh fetch) so everything is
  applied forward and the stamp written; a **dirty** tree is already patched, and the reconfigure is
  a no-op when the stamp matches this exact commit + patch set. When only the patch set differs and the
  tree still has the fingerprint the stamp recorded -- it holds exactly the modifications the applier
  wrote, at the stamped commit -- the applier puts it back to the commit (`git reset --hard`, `git clean
  -fd`) and applies the current set (since 2026-12-07, TODO CM2: `patches/*` is a configure dependency of
  `llama/CMakeLists.txt`, so editing, adding or removing a patch reconfigures the build directory and
  rebuilds what it changes; before, the build went on with the old tree and the next reconfigure stopped
  here). Every other mismatch -- a file edited by hand, another commit -- aborts with a "configure into a
  fresh build directory" message. A version bump in an existing build directory is
  the second case, not the first: FetchContent's git update stashes the patched files, checks out
  the new commit and pops them again, so the tree is dirty with the old commit's stamp (TODO CM10).
  The stamp's tree fingerprint is computed with every git setting pinned that changes what `git diff`
  / `git status` print (prefixes, abbreviation, algorithm, context, untracked files; TODO CM4), and git
  looks for a repository no higher than the source tree (`GIT_CEILING_DIRECTORIES`): a tree without a
  `.git` of its own below another work tree was answered for by the outer repository, and `git apply`
  applied nothing there while the stamp said applied (TODO CM3). A stamp whose fingerprint is in the
  form before 2026-12-06 is rewritten, so an existing build directory keeps reconfiguring. The ctest
  `configure_checks` holds all three (`src/test/cmake/test-configure-checks.cmake`).
  A per-patch `git apply --reverse --check` cannot do this — `--check` never mutates the tree, so an
  earlier patch whose region a later one rewrote (`0006` vs `0007` in
  `tools/server/server.cpp`; until b12014 also `0001`) always reverse-checks as "not applied", and the forward re-apply then
  aborted every reconfigure of an existing build dir with a misleading "does not apply cleanly".
  A source tree supplied via `-DFETCHCONTENT_SOURCE_DIR_LLAMA.CPP=<path>` that is not a git work
  tree has neither oracle and falls back to the old per-patch path (same caveat as before).
- **`.github/check-patches.py`** (`buildcheck/patches.py`, the `code-style` job) -- audits every hunk of
  every patch **as text**: its header must declare exactly the lines its body carries. `git apply --check`
  does not see this -- it reads a hunk by its counts and skips what follows as the start of the next
  header -- so a new-file hunk with more `+` lines than its header says applies "cleanly" and writes a
  **truncated file**. That shipped in #489: two comment lines added inside `0017`'s `prefetch.h` without
  recounting, `prefetch.h` cut off inside its one function, run 37922404867 red in 24 jobs, corrected by
  #492. The check costs milliseconds, needs no llama.cpp source, and runs in the first minutes of every
  run; `test_patches.py` pins the exact historic patch text as its negative case. Checking that a patch
  applies is not checking that it applies correctly -- after editing a patch by hand, run it.
- **`llama/CMakeLists.txt`** — wired as the llama.cpp `FetchContent_Declare(... PATCH_COMMAND ...)`, so it
  runs for **every** C++ build (all CI jobs *and* local `cmake -B build`) from one place — no
  per-build-step plumbing.

**`docs/patches.md` is always current** (the rule for every agent, [`AGENTS.md`](AGENTS.md)): a table per area with one
line per patch, llama.cpp's own issue about the problem where one is known, and the changes the header refers to. It is
generated, never edited: every commit that touches a patch runs `python3 .github/check-patches.py --render`, and
`code-style` fails on a stale page. The page reads the patch header: its first line (`<area>: <what the patch does>`),
its `Upstream issue: #<n>` / `Upstream PR: #<n>` lines, and every other `#<n>` of four or five digits. Look for an
upstream issue when writing a patch and again on a bump; `gh api -X GET search/issues -f q='repo:ggml-org/llama.cpp
is:issue <terms>'` finds them (about 30 searches a minute), and its `body` tells whether it is the same problem.

**On a llama.cpp version bump, every patch must still apply** — if a bump shifts the patched code,
the configure fails with an "does not apply cleanly" error; refresh the diff against the new source
and recommit. Treat `patches/` as part of the upgrade checklist below.

Current patches:

| Patch | Fixes |
|-------|-------|
| `0002-server-preserve-caller-load-progress-callback.patch` | Load-progress-callback regression introduced in llama.cpp **b9789**: `server_context::load_model` (`tools/server/server-context.cpp`) now **unconditionally** installs the server's own load-progress reporter on `params_base.load_progress_callback` immediately before `common_init_from_params`, clobbering any callback the embedding caller already set. libjllama's `LoadProgressCallback` feature wires `common_params.load_progress_callback` to a JNI trampoline *before* calling `load_model`, so the bump silently killed it — `LoadProgressCallbackTest` saw zero progress updates and the abort-on-`false` path never threw. The patch guards the assignment with `if (params_base.load_progress_callback == nullptr)`, so the server installs its own reporter **only when the caller hasn't** — a caller-supplied callback survives and fires during load. Standalone `llama-server` (no caller callback, so the field is null) is unaffected. Same JNI-vs-standalone divergence class as `0001`. **The guard is `== nullptr || == load_progress_callback`, and the second disjunct must never be dropped:** `load_progress_text` is a **local** of `load_model()`, and upstream re-assigns both fields on every call so the `user_data` always points at the current frame. `load_model()` runs a **second** time when resuming from the sleeping state (`--sleep-idle-seconds`), and by then `params_base` holds *our own* callback from the first load — a bare nullptr check skips the re-assignment and leaves `user_data` pointing into a **dead stack frame**, which segfaults inside `load_progress_callback()` on the first request after an idle window. That was a latent defect in this patch from the day it was written; only a second `load_model()` can reach it, and nothing exercised sleep until `IdleSleepWakeIntegrationTest` was added. **The same second `load_model()` called the caller's callback too**, with user data that died when the load returned (a stack object of `LlamaModel`'s constructor, a closed FFM upcall arena): the engine therefore hands the server a relay (`load_progress_relay`, owned by `jllama_context`) that forwards to the host during the first load only and answers `true` afterwards (`CApiSleep.AWakeDoesNotCallTheLoadProgressCallbackAgain`, red without it). |
| `0003-pr22393-server-add-slot-prompt-similarity-getter-setter.patch` | **Upstream-PR carry** of [ggml-org/llama.cpp#22393](https://github.com/ggml-org/llama.cpp/pull/22393) ("server : add slot_prompt_similarity getter/setter"). Purely additive: adds `server_context::get_slot_prompt_similarity()` / `set_slot_prompt_similarity(float)` (`tools/server/server-context.{cpp,h}`) so an embedding/JNI caller can query and tune the slot-selection threshold at runtime without reloading the model. Verbatim copy of the PR, which **upstream closed without merging** (rejected as exposing unsafe internal state — see the patch header). Carried permanently; it will not be droppable via a version bump. **Refreshed at the b12387 bump** (upstream's `set_video_decoder()` sits where the declarations did; only context moved) **and at b12416** (#32154 moved slot selection into `server_slot_sched`: the accessors read and write `impl->slot_sched.slot_prompt_similarity`, set from `params_base` at the same place of `load_model()` as before -- the patch applied cleanly and failed to compile, which the applier cannot see). |
| `0007-server-attach-http-frontend.patch` | **Adds `llama_server_attach(argc, argv, server_context &, server_routes &)`** so the `NativeServer` *attach mode* can serve an **already-loaded `LlamaModel`** over the upstream HTTP frontend — no second model load, no `start_loop()`; the LlamaModel's worker keeps driving the shared `server_context` and the HTTP routes post tasks to its queue (the queue is the synchronization point). Since b11881 (upstream #31113) it adds **only** `llama_server_attach`, which parses only the HTTP-side argv via `common_params_parse`, starts the stream-session GC + `server_http_context`, registers **upstream's own** `server_register_routes()` (the route table plus the GCP-compat shim) and `server_register_stream_routes()` with the instance (non-router) handlers -- what `server_run_instance()` registers, so attach mode cannot drift from upstream's endpoint set; since b12637 the instance also serves `GET /models/sse` (registered inline, a report of its download and load), which attach mode, whose model is loaded already, does not -- and **403 "disabled" stubs for `/cors-proxy` + `/tools`** (attach mode does not wire the experimental CORS-proxy / MCP / built-in-tools host — those belong to a full `llama-server`, not an embedded model); since b12700 (#32949) the WebUI reads a 403 from `/tools` as no built-in tools of the server, so an attached server offers none (since b13110, #34107, every chat runs the agentic loop with the tools that run in the browser, and a server's own tools only with `--agent`; since b13226, #34475, the browser's tools are offered only with Enable MCP on or the server's own tools, so an attached server's WebUI offers no tools until the user enables MCP), marks ready immediately (model already loaded), and blocks on the HTTP thread until `llama_server_request_shutdown()` — never calling `common_init()`, backend init, `ctx_server.terminate()` or `llama_backend_free()` (the embedding caller owns those). Applies after `0006` (same file); closes the "NativeServer — reuse an already-loaded LlamaModel" TODO. Upstream-submittable ("server: let embedding callers attach the HTTP frontend to an existing server_context"). **Refreshed at the b10519 bump:** upstream #26347 dropped the API key from the `/models` + `/v1/models` public-endpoint set and deleted the two trailing `// public endpoint (no API key check)` comments on those route registrations. Those two lines sit inside this patch's route-table removal block, so `git apply` failed ("patch does not apply", `server.cpp:258`) at **every** tag from b10519 on; the fix was to drop the now-wrong comment from all four affected lines (2 on the `-` side, 2 in the extracted helper on the `+` side), keeping the helper byte-identical to the block it replaces. (Until b11881 that was **the invariant to re-check on every bump**: the `+` side of the patch's own `llama_server_register_common_routes()` had to stay a verbatim copy of the route table it factored out of `llama_server()`.) **Refreshed at the b11104 bump** (upstream #28690, multi-address `--host`): `server_http_context` lost its single `thread` and `listening_address` members in favour of `join()` and a `listening_addresses` vector, one listener thread per bound address. The patch still *applied* cleanly there — only its own `+` lines named the removed members — so the applier could not see it; `llama_server_attach` now logs every address and blocks in `ctx_http.join()`, exactly as upstream's `llama_server()` does. **Refreshed at the b11361 bump** (#29818 adds `POST /v1/systemone` to the route table: one line, added on both sides so the helper stays verbatim) **and at b11401** (#29895 adds a `server_child &` overload of `llama_server()` beside the declarations and a `server_child child;` at the top of the argv entry point, the context of `0007`'s first two hunks; only context moved, the `+`/`-` lines are unchanged). **Changed in 5.2.x, not a refresh: `llama_server_attach(argc, argv, server_context &, server_routes &)` serves the caller's `server_routes`** (`jllama_context::routes`, the one the model load builds) **instead of constructing one on its own frame.** `server_routes`' constructor registers a sleeping-state callback on the model's task queue, `server_queue::on_sleeping_state` only appends, so the frame-local object left a callback into freed memory behind when the attach returned, and the model's next idle sleep (`--sleep-idle-seconds`) ran it -- undefined behaviour, found at the b11361 bump and pinned by `NativeServerAttachSleepIntegrationTest` (model-backed, CI). Consequence: the route handlers read the **model's** params, so the endpoint toggles (`--metrics`, `--props`, `--slots`), `--slot-save-path`, the slot count and the sampling defaults are `ModelParameters` now (`enableMetricsEndpoint()` & co., added for that), and the attach argv configures the HTTP side only (and, since `0084`, what `/props` tells the WebUI: `--no-ui`, `--ui-config`; `--ui-agent` until b13109). **Refreshed at the b11799 bump:** #26603 (`POST /tts`, b11781) and #30636 (the WebSocket `/v1/realtime`, b11780, registered with `ctx_http.ws()`, no `ex_wrapper`) joined the route table between the transcription and the Anthropic routes, so the removal block and the `+` side of `llama_server_register_common_routes()` both gained the two lines and attach mode serves them too; the helper stays the verbatim copy of the block it replaces, checked by script when the patch was regenerated. **Rewritten at the b11881 bump** (#31113, "server: refactor server entrypoint"): upstream split `llama_server()` into one function per role and factored the route table out itself (`server_register_routes`, which also registers the GCP shim, and `server_register_stream_routes`), so the patch's helper, its removal block and the verbatim-copy invariant are gone; the patch now adds the declaration and `llama_server_attach()` (2 hunks instead of 4), and attach mode serves the same endpoints as before. Since round three of the review of 2026-11-18 it also adds `llama_server_attach_parsed(params, ctx_server, routes)`, the attach after its parse, which the engine calls with the parameters it parsed itself (one parse, as `0006`'s `llama_server_parsed`). **Changed at the b13638 bump** (b13630, #34711): the attached frontend answers `/storage/settings`, the WebUI's settings file in the user's llama config directory, as a server that keeps none does (GET `{"writable": false}`, POST 403), where the WebUI got a 404; the file belongs to a llama-server the user runs, not to an embedded model (`CApiServer.TheWebUiSettingsAreKeptInTheConfigDirectoryWhereTheOriginsAreRestricted`). **Refreshed at the b12901 bump** (#33391, background tasks of the shell tool): upstream registers four `/tools/tasks*` routes, 403 without the tools; attach mode registers the same four stubs next to `/cors-proxy` and `/tools` (red as 404 without them, `CApi.TheAttachedServerKeepsItsApiKeyAndItsCorsOriginsAndAnswersTheDisabledFeaturesWith403`). |
| `0008-server-models-worker-cmd-override.patch` | **Makes router mode usable in-JVM.** The router (`server-models.cpp`) spawns each model worker by re-executing its own binary (`get_server_exec_path()` = `/proc/self/exe` & friends) — inside a JVM that binary is `java`, not a llama-server, so embedded router workers could never start. The patch adds `llama_server_set_worker_command(tokens)` (a token list under a mutex, read in `server_model_meta::update_args`) whose tokens replace only the leading binary-path token of the rendered worker args, letting an embedding host relaunch workers through its own bootstrap — e.g. `java -cp app.jar net.ladenthin.llama.server.NativeServer` (each worker is then a fresh JVM running the classic single-model `NativeServer`). Exposed as `NativeServer.setWorkerCommand(String...)`, the C API's `jllama_server_set_worker_argv` (and `jllama_server_set_worker_command`, whitespace-split) and `FfmNativeServer.setWorkerCommand(List)`; exercised by `RouterModeIntegrationTest` (Linux CI). **Since 2026-12-06 the tokens are not an environment variable**: `LLAMA_SERVER_WORKER_CMD` was whitespace-split, so a JDK under `Program Files` was cut in two (TODO N8), and its `setenv` raced with the `getenv` of an argv parse on another thread (N9); the variable is only the fallback without a host command now, never set by the library (`CApiServer.AWorkerCommandIsAListOfArgumentsAndLeavesTheEnvironmentAlone`: a worker script under a directory with spaces gets an argument with a space; red before). The subcommand llama.cpp's unified binary inserts after its own path (`LLAMA_APP_CMD`, `serve`) goes with that path since 2026-12-06: a host's program got it as its first argument (TODO DC7, `CApiServer.AWorkerCommandOfTheHostGetsNoSubcommandOfLlamasUnifiedBinary`, red before). Upstream-submittable (also useful for containerized/wrapped deployments). **Refreshed at the b11429 bump:** #29987 (untagged `4d60b4d08`, the commit before b11429) moved `server_model_meta::update_args` and changed the function after it (`update_caps(const common_params &)`), the hunk's trailing context; the `+` lines are unchanged. Since b11401 (#29895) a worker is a router *child* whose stdout carries the state commands, which is why `LlamaLoader` prints its two diagnostic lines to stderr (a JVM worker's early `System.out` line tripped the router until 2026-10-09, `e9758054`). |
| `0006-server-embed-native-server-jni.patch` | **Makes `server.cpp`'s `llama_server` embeddable in the JVM** so the `NativeServer` JNI bridge can run the full upstream HTTP server (WebUI included) inside `libjllama` — see "Two server modes" below. b9870 already exposes `int llama_server(int, char**)` (non-static; no `main` in the file), so the patch only adds embedded-mode support: (1) a `g_llama_server_embedded` flag + `llama_server_set_embedded()` / `llama_server_request_shutdown()` (declared in the committed `src/main/cpp/native_server_bridge.h`); (2) skips installing the process-wide SIGINT/SIGTERM handlers when embedded (they would hijack the JVM's); (3) until b12014, parsing the **forwarded** argv via `common_params_parse` instead of `common_params_parse_main` -- gone with `0001`, see the refresh note at the end of this row. `llama_server_request_shutdown()` mirrors the SIGTERM path (invokes the installed `shutdown_handler` → `ctx_server.terminate()` unblocks `start_loop()`), giving JNI an out-of-band stop since `ctx_server` is loop-local. **The handler is guarded, and both guards are load-bearing:** upstream's `shutdown_handler` lambdas capture `llama_server()`'s locals (`ctx_http`, `models_routes`, `mcp_mgr`, `ctx_server`) by reference and are never cleared, while `native_server.cpp` signals *repeatedly* until the worker reports it finished (a stop issued before the handler is installed, or before `start_loop()` begins, would otherwise be lost). A request landing after `llama_server()` returned therefore ran the lambda over destroyed objects — a `SIGSEGV` in `server_http_context::stop()` in `RouterModeIntegrationTest.tearDown` (run 36485159455), with router mode's `clean_up()` (unloading workers) making the window wide. The patch (1) takes `g_shutdown_handler_mutex` for every read, write and invocation of the handler (the caller is on another thread) and (2) declares a `llama_server_shutdown_handler_reset` **after** the captured locals, so the handler is cleared before any of them is destroyed; because invocation holds the same lock, that reset waits for an invocation in progress. `0007`'s `llama_server_attach` carries the same guard. Runnable guard: `src/test/cpp/test_native_server_shutdown.cpp`. Only touches `tools/server/server.cpp`. **Refreshed at the b11881 bump** (#31113): `llama_server()` now dispatches through `server_run()` to `server_run_router` / `server_run_instance` / `server_run_download`, and upstream added its own `server_run_opts::install_signal_handlers` switch (off for llama-cli). The embedded mode clears that switch instead of guarding the `sigaction` block, and the reset object sits in the two role functions that install a handler, declared after the last local the handler captures -- `models_routes` in the router (declared after `ctx_http` there), `ctx_http` in the instance; the forwarded-argv parse, the mutex and `llama_server_request_shutdown()` are unchanged. **Refreshed at the b12014 bump** (#31417, "common : drop the Windows argv reconstruction"): upstream removed the `GetCommandLineW` substitution from `common_params_parse` itself (the standalone tools get a UTF-8 argv from an app manifest since #31329), which is the defect `0001` carried a fix for; `0001` was dropped and this patch lost its forwarded-argv hunk -- `llama_server()` calls `common_params_parse` for every caller, and it parses the argv it is given. The patch is 7 hunks: the flag, the guarded handler, the two resets, and `opts.install_signal_handlers`. **Refreshed at the b12316 bump** (#31467 made the download progress throttle per file and added `#include <mutex>` to `server.cpp` itself): the hunk that added the include is gone, 6 hunks, the other `+`/`-` lines unchanged (7 since round three of the review of 2026-11-18 added the declaration of `llama_server_parsed`). **Since the review of 2026-11-18 the embedded server skips the `common_log_flush()` at the end of `llama_server()`**: it pauses and resumes `common_log`'s worker without the engine's `g_common_log_mutex`, which `setLogger` and the log-file changes take (round two of the review; the native server engine also parses the argv before the worker starts, `jllama::engine::prepare_server_argv`). **Since round three the patch adds `llama_server_parsed(params, argc, argv)`**, `llama_server()` after its parse, and the native server's worker runs on the engine's parameters: the argv is parsed once, under the log lock and the "C" numeric locale -- a second parse read a file that gives its contents once (`--api-key-file` from a pipe) empty, and the server ran without its key (`CApiServer.AnApiKeyFileThatCanBeReadOnlyOnceProtectsTheServer`). `llama_server_parsed` does not call `common_init()` (since 2026-11-19): the engine sets what it sets on common_log before its parse, as `llama_server()` does (since 2026-12-07 without calling `common_init()` itself, whose Windows half set the console's code pages for good, TODO WN3), because called after the parse it turned common_log's prefix and timestamps on again and `--no-log-prefix` / `--no-log-timestamps` had no effect (`CApiLogFile.TheLogPrefixAndTimestampOptionsOfTheArgvTakeEffect`; the load had the same order and has it the other way round now). **Refreshed at the b12637 bump** (#32398, `/models/sse` on a single-model server): `server_run_instance`'s handler also sets `sse_stopping`, a local declared before `ctx_http` like the others it captures, so the hunk was rewritten over the new lambda; the instance now listens before it downloads and loads, and its handler was still installed after the load, so a stop issued during the download waited for it as before (until `0079`, which cancels the download). **Refreshed at the b13091 bump** (#33901): upstream installs the instance's handler before the download and the load, so a stop during the load is kept; the hunk moved with it. **Changed at the b13178 bump** (#31489, b13177: a router with `--service-sock` also serves its API on a UNIX socket for upstream's `llama service`): the router's shutdown handler stops the service, a `std::optional<server_service>` upstream declares after the reset object, so the patch declares it before the reset (it was destroyed first, and a stop in that window ran the handler over it), and `llama_server_terminate()`, which `/service/stop` calls from a thread of its own 200 ms after its answer, takes the handler's mutex like every other use (`CApiServer.AnEmbeddedRouterServesItsServiceSocketAndStopsThroughIt` covers the service in an embedded router; the two windows are not reachable deterministically). **Refreshed at the b13012 bump** (#33481, b12981: the process signal handlers became `server_signal_handlers`, a thread that waits on a pipe the handler writes to and calls `shutdown_handler` from there, installed only with `opts.install_signal_handlers`): only the context of the first hunk moved; the embedded server still installs none. **Drop-check on every bump:** upstream has an embedded mode of its own (`server_run_opts::install_signal_handlers`, `llama_server_terminate()`, a `llama_server(common_params &, ...)` entry), so "upstream can embed the server" is no reason to drop the patch -- its `shutdown_handler` is still never cleared, and a terminate after `llama_server()` returned runs a lambda over destroyed locals (the SIGSEGV above). Drop it only when `tools/server/server.cpp` resets the handler before the locals it captures are destroyed (or serialises a terminate against the teardown), a caller-parsed entry still resolves `-hf` / `--model-url` models and skips `common_log_flush()` for an embedding caller; then port `native_server_engine.cpp` to it. |
| `0014-common-log-callback-sink.patch` | **Gives `common_log` a callback sink: `common_log_set_callback(log, cb, user_data)` (`common/log.{h,cpp}`).** This is what `LlamaModel.setLogger` hooks. Before it, the Java logger was a `llama_log_set()` callback, which has two holes, both found while chasing `slot print_timing` lines interleaving with the Atmosphere agent's streamed answer: **(a)** every model load runs `common_init()`, which re-points `llama_log_set()` at `common_log_default_callback` (`common.cpp:394`), so `setLogger(…)` *before* `new LlamaModel(…)` silently lost the callback; **(b)** the server's own `SRV_*`/`SLT_*` macros are `LOG_INF` and write straight into `common_log`, which `llama_log_set()` never carried, so the per-request `slot …`/`srv …` lines could not be routed to Java at all (the reason `LlamaModelTest#testLogText/JSON` sat `@Disabled` for years). `common_log` upstream offers file, colors, prefix, timestamps, verbosity and JSONL but no hook. The patch adds one: while a callback is set, the worker thread hands every entry to it **instead of** printing to stdout/stderr (a `--log-file` still receives them); the callback gets the bare formatted message (no prefix/timestamp/colors) with the `ggml_log_callback` signature; entries queued before a swap reach the *previous* sink before the swap returns (which is what makes `setLogger(format, null)` a synchronous drain) -- since 2026-12-06 through a mark in the queue (`patches/0081`), before that by pausing the worker, which lost every line another thread logged meanwhile. With the sink, the ordering problem (a) disappears without any re-install logic -- llama's logger only ever points into `common_log`, i.e. into the sink -- and the `srv`/`slot` lines (b) arrive because they are `common_log` entries. Since 2026-12-07 no load calls `common_init()` at all (TODO WN3): the engine's own llama logger (`llama_log_keeping_the_load_error`, which forwards to `common_log_default_callback` and remembers a load's reason) is installed once, by the first load or by `setLogger`, which sets `common_log_set_callback(common_log_main(), trampoline)` through the C API's `jllama_set_log_callback` (so llama/ggml lines feed `common_log` even before the first load). Two consequences to know: the callback runs on `common_log`'s **worker thread**, a plain `std::thread` llama.cpp re-creates on every pause/resume and never attaches to the JVM — the trampoline attaches it **once per worker thread** as a daemon, named `jllama-log-worker`, and it detaches right before the worker ends, through the exit hook of `patches/0100` (`get_jni_env_attaching`, `jni_detach_log_worker`; a `thread_local` guard's destructor did it until 2026-12-07, which runs under the loader lock on Windows, and stays the fallback). Until 5.2.x it attached and detached per line, which created a `java.lang.Thread` object per log line (13 lines of a failed load, 13 `Thread` objects -- `LlamaLoggerTest` pins the single attach now). Each call runs inside a `PushLocalFrame`/`PopLocalFrame` pair, because a thread that stays attached and has no Java frame would otherwise accumulate local references. The Java logger's state (the global reference, the format) is the C callback's user data (`java_logger`), and the C API's is a pair of function and data (`log_target`): one swap hands the old state the lines queued before it and returns when it is called no more, so `setLogger` releases it right after the call, without a lock in the callback. `setLogger` callers are serialized by `g_set_logger_mutex` (each releases the state its swap replaced; before `patches/0081` two unserialized swaps also raced on the worker's `std::thread`, `std::terminate`, which `LlamaLoggerTest#concurrentSetLoggerCallsDoNotRaceOnTheLogWorker` reproduced). Below it the engine's `set_log_sink` takes `g_common_log_mutex` (`jllama_engine.cpp`), which also serialises every other change of `common_log` the engine makes that pauses the worker: the `--log-file` (or `LLAMA_ARG_LOG_FILE`, `patches/0109`) a load opens (taken out of the argv and the parse and opened after the parse accepted the rest) or a free closes, and a parse with `--log-disable` / `--log-colors` -- so a log callback may not set the logger, load a model or start or stop a server (refused from the callback since 2026-12-06: `jllama_api.cpp`'s `t_in_log_callback`, JNI's `t_in_java_logger` and FFM's `IN_LOG_CALLBACK`, each checked before its lock; a free from a callback runs on a thread of its own). Two caveats the Javadoc carries: a caller must not hold a lock the *previous* callback needs (the drain runs it on the worker while the caller waits), and the verbosity threshold is process-wide and set by **every** load that succeeds (`common_params_parse` ends with `common_log_set_verbosity_thold(params.verbosity)`, default 3), so a load without `-lv` puts it back to 3 — a review assumed the opposite --, while a load or server start that fails puts back the threshold it found (`jllama::engine::log_start_scope`, `patches/0107`; since 2026-12-08); `CApiLogFile.AFailedLoadOrStartLeavesTheLogAsItWasAndColorsKeepItDisabled` pins both halves, `LlamaLoggerTest#verbosityThresholdFiltersTheLinesOfTheLoadThatSetsIt` the filtering of a load's own lines. And the verbosity threshold applies *before* the sink: at the default (`3`) the Java logger sees errors, warnings and the server's INFO lines, while llama/ggml INFO lines (`common_log_get_verbosity` maps them to TRACE = 4) arrive only from `setLogVerbosity(4)` on — the same filtering the console gets, and a behaviour change for consumers who captured the unfiltered `llama_log_set()` stream before. **Runnable guards:** `src/test/cpp/test_common_log_callback.cpp` (11 tests over a private `common_log_init()` instance: delivery, bare text under prefix+timestamps, clear, swap-drains-to-old-sink, file kept, levels pass through, no console gate, and `patches/0081`'s three: no line lost while another thread logs during swaps of the sink or of the log file, and the old sink called no more once a swap returned; and `patches/0100`'s: the worker's exit hook runs on its thread after its last line) links the function on every platform, so a bump that drops the patch reds `C++ Tests` at link time; `LlamaLoggerTest` (model-free, needs only `libjllama`: a logger set before a deliberately failing load on a non-GGUF file sees the `srv … loading model` INFO line and llama's ERROR line, in TEXT and JSON) and the re-enabled `LlamaModelTest#testLogText/testLogJSON` plus `#testLoggerSetBeforeLoadSurvivesTheLoad` (vocab-only load) cover the Java side. Upstream-submittable ("common : add a callback sink to common_log for embedding hosts"); **not yet filed upstream**. Touches only `common/log.{h,cpp}`, which `0027` (`set_file()`), `0040` and `0081` (`set_callback()`, `set_file()`) change after it. **Refreshed at the b11401 bump** (#29895 adds a `colors` member next to the sink's members and a `get_colors()` next to `set_callback()`; only context moved, the `+`/`-` lines are unchanged, and upstream still has no hook -- it added `common_log_get_colors` only). **Refreshed at the b11612 bump** (`common_log_set_stdo()`, a stdout/stderr on-off switch stored as a `stdo` member right where the sink's members sit, and `print_entry()` now prints to the console only `if (stdo)`): three hunks of `common/log.cpp` lost their context and were regenerated; the sink keeps precedence -- `if (callback) { callback(...) } else if (stdo) { e.print(); }` -- so a sink still replaces the console and `set_stdo(false)` without a sink still silences it. Still no hook upstream (`common/log.h` names only `common_log_default_callback`). **On a bump, check whether upstream added a hook of its own -- `grep -n "common_log_set_.*callback\|set_callback" common/log.h` (a plain `grep callback` hits `common_log_default_callback` with or without one; this grep returns nothing on unpatched b12525) -- and, on a hit, DROP this patch and port `setLogger` to theirs rather than refreshing it.** |
| `0015-rpc-embeddable-client-and-stoppable-server.patch` | **Makes ggml-rpc stoppable and its registrations re-checked.** Since b12283 (#30415) upstream itself reports a failed registration or HELLO as an ordinary error and answers the memory query of a gone server with 0/0; what this patch keeps of the client is `ggml_backend_rpc_get_device_count` in the proc-address table, with which `rpc_support.hpp`'s `register_server` re-checks an endpoint registered before (upstream returns the cached entry of a server that went away), and a named abort in `ggml_backend_rpc_init()`. Until 2026-11-19 the patch re-checked the cache hit inside `ggml_backend_rpc_add_server` itself, which connected to the server again on every `--rpc` the parse saw -- under the engine's log lock (see "RPC backend"). A device lost during a computation remains fatal upstream; the host's re-check of an endpoint whose dispatcher a still-open model keeps alive is answered since 2026-12-08 (`patches/0102`). **Stoppable server:** the main listener and COMM_INIT peer listener poll cancellation every 50 ms; outgoing peer connects/retries also observe stop, and the main client plus all live peer sockets are shut down under one mutex before blocked caps I/O can survive stop (on Windows `shutdown()` also calls `CancelIoEx`: shutdown alone does not wake a `recv()` blocked in another thread there, which the first run of the Windows C++ suites found, 40195444689). Peers are tracked weakly so COMM_FREE still releases them immediately. No wake-up TCP connection can fill the main accept backlog. **COMM_INIT keeps the configured bind address:** a loopback server cannot open a wildcard peer listener. TCP errors close descriptors and do not raise SIGPIPE; stop leaves shared Winsock state alive. **Runnable guards:** `src/test/cpp/test_rpc.cpp` (registration, math, stop) and `src/test/cpp/test_rpc_comm.cpp` (protocol-v11 C-API subprocesses: loopback/network binding, absent peer, both stalled caps handshakes, successful setup, port cleanup and restart). No model/GPU/external network; deadlines make regressions fail instead of hang. Touches `common/arg.cpp`, `ggml/include/ggml-rpc.h` and `ggml/src/ggml-rpc/{ggml-rpc.cpp,transport.cpp,transport.h}`. **Refreshed at the b12079 bump** (#28967, NCCL for multi-node tensor parallelism): COMM_INIT takes `world - 1` peers on rank 0 (`comm_state::peers`), each sending its rank after the capability exchange (`comm_caps_handshake()`), and the ranks negotiate the communicator over those sockets (`comm_bootstrap_exchange`) before the answer; every accept and connect of it still observes the stop flag and every peer socket is tracked before its first blocking read, so a stop interrupts the handshake, the rank and the bootstrap exchange alike. A backend communicator's own init (`ggml_backend_comm_init_rank`, CUDA with NCCL) has no cancellation. `test_rpc_comm.cpp`'s fake peer speaks the new sequence. **Refreshed at the b12217 bump** (#29413, protocol **9.0.0**: the HELLO answer carries server feature flags, the client sends a tensor's hash before its data when the server asks for it): `negotiate_hello()` takes the dispatcher's flags, and the hunk that reports a failed handshake instead of aborting is rewritten over that call. A client and a server of different major versions refuse each other at HELLO, so an `RpcServer` of a jar before this bump and a `--rpc` client after it (or the reverse) do not work together -- both ends need the same llama.cpp. **Reduced at the b12283 bump** (#30415): upstream took the client half -- `rpc_dispatcher::start()` returns false, `get_dispatcher()` returns `nullptr` and does not cache a failed attempt, every consumer answers conservatively -- so those hunks and the patch's `try_get_dispatcher()` are gone (24 hunks, was 31); `test_rpc.cpp` passes unchanged against upstream's version of them. **Refreshed at the b12387 bump** ("ggml : prune", protocol **10.0.0**: three ops removed, so the op numbers a graph carries moved, and both ends need this llama.cpp again): upstream reformatted the declaration this patch's two header declarations follow; only context moved. **Refreshed at the b12658 bump** (#32651, typed request helpers and one validation step on the server, wire format and protocol 10.0.2 unchanged): the server's code moved by some 200 lines and one hunk split in two; the `+`/`-` lines are unchanged (25 hunks). What the bump changes on the server -- a request outside its tensor, a graph whose nodes are out of order or a failed allocation of a client-given size is refused or ends the connection instead of the process -- is held by `test_rpc_comm.cpp`. **Refreshed at the b12683 bump** (#32896: the server reuses one context for the tensors of every request, created in its constructor after the vectors this patch's constructor hunk ends on): only that hunk's trailing context moved, the `+`/`-` lines and the wire format are unchanged. **Drop-check on every bump:** inspect registration, COMM_INIT binding, cancellable socket waits and peer tracking; remove hunks only after upstream implements the same contracts. Upstream-submittable; nothing filed before the release. **Unchanged at the b12931 bump** (#32532, protocol **11.0.0**, `RPC_CMD_SUPPORTS_OP` appended after `COMM_FREE`, the client asks the server per op instead of claiming every op): the patch applies as it is; `test_rpc_comm.cpp`'s fixture expects v11. **Unchanged at the b13355 bump** (#34414, b13331, protocol **12.0.0**: a single-op `RPC_CMD_SUPPORTS_OP` with a fixed-size request, the graph-based command renamed `SUPPORTS_OP_BATCH`): the patch applies as it is, the fixture expects v12; an `RpcServer` of an older jar and a `--rpc` client of this one refuse each other at HELLO. **Refreshed at the b13012 bump** (#28494, b13011: an rdma_cm setup path for InfiniBand and iWARP, compiled only with `GGML_RPC_RDMA`, which is off here): the accepted socket's `impl` takes a second argument (`listen_side`), so the last context line of the accept hunk moved; the `+`/`-` lines are unchanged. **Since 2026-12-07 it adds `ggml_backend_rpc_server_port()`** (also in the proc-address table): the port the server listens on, the one the system picked for an endpoint with port 0 (`socket_t::local_port()`, `getsockname`), so a host starts a server without probing for a free port first (TODO X1-13; `CApiRpc.AServerOnPortZeroListensOnAPortTheSystemPickedAndNamesIt`, `RpcServerLifecycleTest`, `FfmRpcServerTest`). |
| `0017-ggml-cpu-x86-prefetch-byte-offset-and-msvc-type.patch` | **Fixes a prefetch address that is wrong everywhere -- and until b12525 also made `GGML_CPU_ALL_VARIANTS=ON` buildable with plain clang on Windows (since #32548 upstream's own cast compiles).** The four `_mm_prefetch` calls in `ggml/src/ggml-cpu/arch/x86/quants.c` (the SSSE3-without-AVX branch of `ggml_vec_dot_q4_0_q8_0`, and the only `_mm_prefetch` calls in the whole ggml tree) carry two independent defects; both are fixed by routing the address through one new `static inline` helper in the new header `ggml/src/ggml-cpu/arch/x86/prefetch.h`, which is included relatively, so **no CMake change is needed**. **(1) Type -- fatal only on a current clang:** MSVC declares the intrinsic as `void _mm_prefetch(char const *, int)`; clang's own `xmmintrin.h` defines a casting macro but only `#ifndef _MSC_VER`, so on a `*-windows-msvc` target clang leaves the declaration to Microsoft and a typed pointer is `-Wincompatible-pointer-types`. **clang 22 promoted that to an error by default** ([llvm-project #157364](https://github.com/llvm/llvm-project/pull/157364); the [22.1.0 release notes](https://releases.llvm.org/22.1.0/tools/clang/docs/ReleaseNotes.html) add that `-Wno-error=incompatible-pointer-types` downgrades it) -- *not* clang 16, which promoted only `-Wincompatible-FUNCTION-pointer-types`; an earlier version of this row said otherwise. Measured on the real file at `-msse4.2`, unpatched → patched: clang **20.1.8** 4 warnings → 0/0, clang **22.1.3** 4 errors → 0/0, clang **23.1.3** 4 errors → 0/0. Plain clang is exactly what `cmake/x64-windows-llvm.cmake` selects -- and plain clang is the only way to get all **14** CPU variants, because `clang-cl` makes CMake's `MSVC` true and the `if (NOT MSVC)` block in `ggml/src/CMakeLists.txt` then drops `zen4`, `cooperlake`, `sapphirerapids`, `ivybridge` and `piledriver`. **(2) Arithmetic:** `&x[ib] + sizeof(block_q4_0)` adds `sizeof()` *elements*, not bytes -- +324 and +1156 instead of +18 and +34 (the sizes `ggml-common.h` pins by `static_assert`), and +648 instead of +36 for the `2 *` pair. That half is wrong on every platform, including where the call compiles. **Measured:** no throughput difference (see the test-table row), so this is a correctness and portability fix, not a performance one. **Upstream-submittable and meant to be submitted.** **At b12525 upstream fixed the type half, the way this row warned against** (#32548, its Windows release moved to LLVM 22.1.8 from Chocolatey): `_mm_prefetch((const char *) (&x[ib] + sizeof(block_q4_0)), ...)` on all four calls -- it compiles with clang 22 and still prefetches 18x/34x too far. The patch was refreshed onto those lines (only the `-` side changed), and **`llama/cmake/check-prefetch-byte-offset.cmake`** now fails the configure on every platform when a `_mm_prefetch` call of the patched `quants.c` does not go through `ggml_prefetch_at()`, and when the sources of the x86 kernels (`arch/x86/*.c`, `*.cpp`) hold other than four calls or `quants.c` is gone (since 2026-12-06, TODO CM5; the ctest `configure_checks` holds both) -- `test_prefetch.cpp` holds the helper only, and upstream's form compiles, so a refresh that lost the `quants.c` hunks would otherwise pass every check (verified red against b12525's file). **Why upstream's own build was green before that is measured, not an open question:** their `windows-cpu` release job builds exactly this with plain clang, `GGML_CPU_ALL_VARIANTS=ON` and no suppressing flag (`CMAKE_ARGS` carries only build-target toggles), and ships `ggml-cpu-sse42.dll` -- because the `windows-2025-vs2026` image has **LLVM 20.1.8** on `PATH`, where these are warnings. That is narrower than it looks: the same image also ships **clang 22.1.3** inside Visual Studio 2026 (`VC/Tools/Llvm/x64`), which *fails* on the unpatched file -- upstream reaches the working compiler only because `C:\Program Files/LLVM/bin` comes first on `PATH`. It is **not** a header difference: all three MSVC toolsets on that image (14.29.30133, 14.44.35207, 14.51.36231) declare it identically as `extern void _mm_prefetch(char const*_A, int _Sel);` -- that was the first hypothesis, and a one-off probe workflow (deleted again once it had answered) disproved it by printing the declaration from each toolset on the image. So this patch is **ahead of** upstream rather than diverging: their build breaks the moment the image ships a clang that makes the diagnostic fatal, and until then they compile four warnings and a prefetch address 18x/34x too far. **Runnable guard: `src/test/cpp/test_prefetch.cpp`.** On a bump, run `git grep -n _mm_prefetch ggml/src/ggml-cpu/arch/x86/quants.c` at the new tag -- a **locator, not a verdict**: it returns **four** hits at every tag, because the calls exist either way (b11639 and b12233: lines 846, 847, 864, 865, the cast still missing; b12525: lines 864, 865, 882, 883, the cast around the whole expression). Read them; the fix is upstream's only when the cast to a byte pointer happens **before** the addition, since `(const char *)(&x[ib] + sizeof(...))` casts the whole expression, silences the compiler and keeps the wrong address. Only then **drop this patch rather than refreshing it**. |
| `0018-ggml-amx-free-the-aligned-buffer.patch` | **The AMX weight buffer is freed with `free()` but allocated with `_aligned_malloc()` on Windows -- `STATUS_HEAP_CORRUPTION` (0xC0000374) the moment a model is unloaded.** `ggml_backend_amx_buffer_type_alloc_buffer()` (`ggml/src/ggml-cpu/amx/amx.cpp`) allocates with `ggml_aligned_malloc()`, which is `_aligned_malloc()` under `_MSC_VER` (plain clang on a `*-windows-msvc` target defines it too); `ggml_backend_amx_buffer_free_buffer()` called `free()` on it. Fine on Linux (`posix_memalign` + `free`), fatal on Windows, and only there. The patch frees with `ggml_aligned_free(buffer->context, buffer->size)`, exactly what `ggml_backend_cpu_buffer_free_buffer()` does; on Linux that is `free()`, so nothing changes there. **Reached by** the `sapphirerapids` CPU module (the only variant built with `AMX_TILE AMX_INT8`, which `ggml_backend_load_best` picks on Sapphire/Emerald/Granite Rapids; `ggml_amx_init()` is `return true` on `_WIN32`) and a model whose weights have AMX kernels (Q4_0, Q4_1, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS -- i.e. every CI model). **Found by the second full run of the modular natives** (38069595101): `Java Tests Windows 2025 x86_64 (clang)` landed on an `Intel(R) Xeon(R) 6973P-C` runner (Granite Rapids), loaded `ggml-cpu-sapphirerapids.dll`, ran `GrammarExample`'s two generations fine and died with exit code -1073740940 at `LlamaModel.close()`; the first run (38065017595) had the same job green on an AMD EPYC 7763 (no AVX-512, `haswell`). **The Windows runners are a CPU lottery**, so which CPU module a Windows job exercises differs per run; before the modular natives the Windows jar was a static Haswell-level build and this code never ran. **Of the callers of `ggml_aligned_malloc` in the tree this was the only mismatched pair** (at b11639 `ggml-backend.cpp`, `ggml-cpu.c` twice, `ggml-openvino.cpp`, `ggml-zdnn.cpp` and `ggml.c` paired correctly; at b12543 OpenVINO no longer calls it, and the files are `ggml.c`, `ggml-backend.cpp`, `ggml-cpu.c`, `ggml-impl.h`, `ggml-zdnn.cpp` and `amx.cpp`), and `ggml_backend_cpu_buffer_free_buffer()` in `ggml-backend.cpp` (line 2920 at b13019) is the line the fix copies. **Reproduced deliberately rather than waiting for the lottery again**: on a rented Granite Rapids machine, one CPU module staged at a time with the same model and the DLLs CI itself built, `sapphirerapids` crashed **6 of 6** runs -- including at **one** thread, which rules out a data race -- while `cooperlake`, `icelake` and `haswell` were clean 6 of 6, and on Linux with the same CPU all six exit 0 with byte-identical output. The crash lands *after* the inference prints its timings, in cleanup: the signature of a heap corrupted earlier and detected at `free`. With the patch applied the same matrix on the same machine is **clean in all twelve runs**. **The guard is a configure-time check, not a `jllama_test` case**: the AMX code exists only in that one variant of a `GGML_CPU_ALL_VARIANTS` build and executes only on AMX hardware, which the static test build, the local agent's Zen 3 and the cloud sandboxes lack -- so **`llama/cmake/check-aligned-free-pairing.cmake`** fails the configure on **every** platform when a ggml source calls `ggml_aligned_malloc` and never `ggml_aligned_free`, or frees a buffer's context with a plain `free()` (the AMX shape even with `ggml_aligned_free` elsewhere in the file, since 2026-12-06, TODO CM6), and when fewer than four sources use the allocator (verified red against the unpatched source, naming `amx.cpp`, and green with this patch; the ctest `configure_checks` holds the check to fixture trees). A run-time test cannot replace it: without an AMX CPU there is nothing to observe, which is exactly how this shipped. What exercises it: the Windows x86-64 Java test job and the `windows-x86-64` smoke row whenever GitHub hands them an Intel AMX runner; the patch itself is held by `check-patches.py`, applies at b11639, and the patched file compiles with the variant's flags (GCC 13, `-mamx-tile -mamx-int8 -mavx512vnni ...`). Upstream master still carried the `free()` on 2026-10-10; **not yet filed upstream** (nothing before the release). **Drop-check on every bump, on positive evidence:** `grep -n "aligned_free(buffer->context" ggml/src/ggml-cpu/amx/amx.cpp` at the new tag must *print* upstream's own aligned free before the patch goes; a hit of `grep -n "free(buffer->context)"` means the bare `free()` is still there, and an empty result of that grep alone proves nothing (a moved file, a free spelled another way). Measured at b11639 (`a0e6dc738`) and again at b12233: the bare `free()` at line 46. |
| `0020-ggml-alloc-validate-leafs-before-reusing-an-allocation.patch` | **An `--embedding` model that is asked to generate crashes the process in `ggml_gallocr_alloc_graph`** (SIGSEGV on Linux, 0xC0000005 with both Windows toolchains), since upstream #30445 (`cb55ffe6e`, "graph: skip the LM head for pooled embeddings", b11574..b11612). `ggml_gallocr_alloc_graph()` assigns every tensor by **position** from the graph it was reserved with, and `ggml_gallocr_needs_realloc()` validates every node and every node's sources but of the **leafs only the count**. Since #30445 the LM head is expanded by `build_logits()` *after* `build_pooling()`, so an embeddings context reserves a graph that expands `t_embd` first and `t_logits` second, while a generation step on it (the server calls `llama_set_embeddings(ctx, false)` for a slot that samples) expands only `t_logits`, whose first source is `output.weight`: same node and leaf counts, every leaf after it shifted by one. An input leaf then lands on the slot of a weight (`buffer_id -1`) and, with the asserts compiled out, `ggml_vbuffer_tensor_alloc()` indexes `galloc->buffers[-1]`; a leaf landing on another input's slot is not size-checked either. The patch validates the leafs exactly as the nodes are validated, so an invalid leaf makes the allocator reserve again (one buffer) or return false, on which `ggml_backend_sched` reserves the graph itself. **Found by** Publish run 38648257387 (2026-10-14, the first full run since b11558): `ErrorHandlingTest` loads its model with `enableEmbedding()` and posts an infill request to it -- its first test in JUnit's order -- and the fork died in all three Java test jobs (`ggml_gallocr_alloc_graph <- ggml_backend_sched_alloc_graph <- llama_context::process_ubatch <- decode <- server_context_impl::update_slots`). **Reproduced locally without a downloaded model** (a random 2-layer llama GGUF with FIM tokens, context 128): infill crashes with `--embedding` and works without; a debug print showed leaf 31 `out_ids` arriving at a slot with no allocation; reverting `cb55ffe6e` makes it pass, and so does this patch -- with greedy sampling the `--embedding` model then returns the same tokens as the model without, run after run. Upstream master (`a0e6dc738`) still lacks the check; **not yet filed upstream**. **Runnable guard: `src/test/cpp/test_gallocr_leafs.cpp`** (two graphs with the same counts and the leafs swapped). **Drop-check on every bump:** read `ggml_gallocr_needs_realloc()` in `ggml/src/ggml-alloc.c` at the new tag -- once it walks `graph->leafs` itself, drop this patch rather than refreshing it. **Since 2026-12-06 the leafs are checked by identity too** (TODO G2): two leafs of the same size that swap places passed the size check and each took the slot planned for the other, with the other's lifetime -- a leaf could share its memory with a node computed in a dead leaf's place before it was read (measured: 6 instead of -24). The slot records the name of the leaf it was planned for (ggml names an unnamed leaf `leaf_<n>`), or the tensor without a name; `GallocrLeafOrder.TwoLeafsOfTheSameSizeThatSwapPlacesAreAllocatedAgain` (red with the size check alone). |
| `0021-server-a-slot-file-carries-the-lora-config-its-state-was-computed-with.patch` | **A restored slot keeps the LoRA config its state was computed with, which the slot file carries.** Since b12498 (upstream #32434) a slot's prompt carries the LoRA config its tokens were computed with (`server_prompt::lora`): `launch_slot_with_task()` compares a task's adapters with it, and the host-memory prompt cache stores it with every state and skips the states of another config. A slot file does not store it (upstream's own TODO), and `SLOT_RESTORE` leaves `prompt.lora` as it was -- empty in a never-used slot, so its first task read the restored state as computed under no adapters and cleared it (F240). The patch appends the config to the slot file, after the checkpoints (`SCKP`) and the draft state (`SDFT`), as a section of its own: `SLRA`, version 1, per adapter its path (length-prefixed, the `ckpt_write_buf` helpers) and its scale. A restore labels the state with it on the adapters loaded at that time (`params_base.lora_adapters`, matched by path -- as written, or another spelling of the same path: relative against absolute, a `.` component, compared as strings without asking the file system, since the path comes from the file the request names (since 2026-12-08, `LoraCacheFiles.AnAdapterUnderAnotherSpellingOfItsPathIsTheSameAdapter`, red before; a symbolic link stays another adapter); an adapter the section does not name gets scale 0), so a wake from the idle sleep, which loads the adapters again under new pointers, and a model loaded again both keep it. A state computed under no adapters writes no section, and a file without one -- upstream's format -- counts as computed under none, as upstream assumes for a never-used slot; llama.cpp's own reader ignores the section. A section that cannot be read, data after the state that no section reads (a checkpoint or draft section that was cut or is of another version, behind which the section cannot be found -- "none" would reuse such a state on a server without adapters), or a section that names an adapter at a scale other than 0 which the model has not loaded, refuses the restore (`JLLAMA_STATUS_INVALID_REQUEST`, naming the adapter by its file name -- printable, at most 80 bytes, since the path is the file's and the request names the file, TODO SEC7, `LoraCacheFiles.ARefusalNamesTheAdapterByAShortPrintableFileName`) and leaves the slot empty. **History:** until 2026-11-19 the patch kept the scales of the files the server saved in a map by path (named `0021-server-a-restored-slot-keeps-the-lora-config-it-was-saved-with.patch`), so a model loaded again or a copy of a file counted as computed under none; in round one of the review of 2026-11-18 it stored the adapter infos (pointers a sleep frees); before it, it labelled a restored state with the adapters at the time of the restore; until b12416 it also carried the cache check for a task without adapters of its own (F67), which upstream #30367 took; until b12497 it was `0021-server-start-every-slot-with-the-server-adapters.patch`. **Runnable guard: `src/test/cpp/test_lora_cache.cpp`** (`LoraCacheFreshSlot`: a restored state is kept, one saved under other scales is not, a copy under another name is, a truncated section is refused; `LoraCacheFiles`: the config survives a model loaded again, a model without the adapter refuses the file by the adapter's path and keeps a state saved at scale 0, a file saved without adapters has no section and is cleared by the first task with adapters, and a file whose draft state was cut (the section behind it lost) is refused with and without the adapter; a file without a section is labelled with the loaded adapters at scale 0 and kept by a server whose adapters are all at scale 0 (`AFileWithoutASectionIsKeptByAServerWhoseAdaptersAreAtScaleZero`, TODO L2: labelled with no adapters, one adapter at scale 0 against none cleared it); `LoraCacheSleep`; the other cases hold upstream's half). **Drop-check on every bump:** read the `SLOT_SAVE` and `SLOT_RESTORE` cases of `tools/server/server-context.cpp` at the new tag -- once the slot file stores the LoRA config and the restore sets `prompt.lora` from it, drop the patch (files this patch wrote are still read, the trailing section ignored). |
| `0022-ggml-cpu-repack-batch-the-tokens-of-an-expert.patch` | **The expert matmuls of a MoE model over repacked CPU weights ran one token at a time on a static thread split.** `forward_mul_mat_id()` (`ggml/src/ggml-cpu/repack.cpp`) -- the path of every MoE model whose experts are repacked at load: MXFP4 (gpt-oss), Q4_0, IQ4_NL and Q4_K on AVX2, their interleaved forms on ARM -- multiplied each token routed to an expert with its own gemv, although the gemm kernel for the type exists, and gave thread `ith` a fixed row range of every expert, so each expert matmul waited for the slowest thread. Measured with a random-weight gpt-oss-20b in ggml-org's MXFP4 layout on the `alderlake` module (the Core Ultra's), 4 threads: 72 % of prompt time was that gemv loop, 13.9 % of generation time the barrier wait after it ([`docs/benchmarks/moe-mxfp4-cpu-alderlake.md`](docs/benchmarks/moe-mxfp4-cpu-alderlake.md)). The patch adds a batched path -- every group of four tokens routed to an expert gathered and quantized interleaved (`ggml_quantize_mat_t`, as `forward_mul_mat` does) **once**, into a buffer shared by all threads, then (expert, column chunk) units handed out through `ggml_threadpool_chunk_add` (statically on a NUMA system, as `forward_mul_mat` there; TODO G10), each multiplying up to 16 shared rows at a time with `gemm`, a rest of fewer than four by gemv -- and **keeps upstream's path behind a process-wide switch**: `ggml_backend_cpu_set/get_repack_mmid_batched` (`ggml-cpu.h`, and in the CPU backend's `get_proc_address` table, which is how libjllama reaches it in a `GGML_BACKEND_DL` build), on by default, `GGML_CPU_REPACK_MMID_BATCHED=0` in the environment starts it off (so do `false`, `off` and `no` in any case since 2026-11-30, before which they left it on silently; `MoeRepackSwitch.TheEnvironmentTurnsItOffWithTheUsualSpellingsOfOff`, threadsafe death tests that read the variable afresh in a child process). Thread 0 reads it once per op and publishes the choice in the work buffer, so a flip during a compute cannot split the threads; `work_size()` reserves the batched path's shared rows (one per routed token slot, 6.3 MB for gpt-oss at a 512-token batch) and per-thread scratch either way. **Quantizing once is load-bearing on ARM:** the first version quantized an expert's rows again in every column chunk, and with no SIMD Q8_K quantizer on ARM that made Q4_K prompt processing on a Neoverse-N1 18 % *slower* than upstream at 32 threads -- found with real weights ([`docs/benchmarks/moe-repack-real-weights.md`](docs/benchmarks/moe-repack-real-weights.md)), where the final patch gains +13 % to +66 % in prompt processing on Zen 3, the N1 and a z16 (Q4_0 only, the one type s390x repacks) for MXFP4, Q4_0 and Q4_K, generation unchanged; KLD 0 for MXFP4/Q4_0, 0.0075 for Q4_K, where gemm and gemv round differently and upstream's own repack path is as far from `--no-repack`. Exposed as `LlamaModel.setCpuMoeBatched` / `isCpuMoeBatched`, `jllama_set/get_cpu_moe_batched` and the FFM `Jllama`: the switch exists so a user can measure both paths on their own hardware -- the P-core/E-core effect the static split suggests is unmeasured (TODO.md). **Measured, one binary, the environment variable flipped:** prompt processing +47 % (42.63 -> 62.76 t/s), token generation +26 % (7.90 -> 9.97), logits equal to rounding (`llama-perplexity --kl-divergence`: mean KLD 0.000000, max 0.000002, same top token 100 %). **Runnable guard: `src/test/cpp/test_moe_repack.cpp`** (both paths against ggml's generic `MUL_MAT_ID` over the same weights; the switch resolved through `get_proc_address`). **Since 2026-12-05 an expert's row map holds `n_ids*ne12` rows** (upstream's and the first form's: `ne12`): a token may name one expert in several slots (b12557, #32505), and the rows past the `ne12`-th landed on the next expert's -- for the last expert past the map, onto this patch's state word and, without the patch, past upstream's work buffer (TODO G1; `duplicates_beyond_one_row_per_token`, red before on both paths). Upstream-shaped without the switch; **not yet filed upstream**. **Drop-check on every bump:** read `forward_mul_mat_id()` in `ggml/src/ggml-cpu/repack.cpp` at the new tag -- once it calls `gemm` for an expert's batched rows and hands its work out through `ggml_threadpool_chunk_add`, drop this patch rather than refreshing it; the switch goes with it, and `setCpuMoeBatched` then throws (`LlamaException`, no entry point), so the Java, C and FFM API needs the decision whether to remove it or keep it as a no-op. |
| `0023-ggml-cpu-s390x-variants-build-with-clang-and-a-z13-baseline.patch` | **The IBM Z CPU variants (`GGML_CPU_ALL_VARIANTS` on s390x) did not build with clang, and had no module below z15.** (1) `ggml-cpu-impl.h` and `llamafile/sgemm.h` both include `<vecintrin.h>` under `__VXE__ \|\| __VXE2__`; clang's header has no include guard (GCC's has `_VECINTRIN_H`), so `ggml-cpu.c`, which includes both, failed with "redefinition of 'vec_extract'". The include in `sgemm.h` came with ggml-org/llama.cpp#14273 and is not needed: the header declares no vector type, and both of its includers include `ggml-cpu-impl.h` -- `sgemm.cpp` after it, where `__VXE__` is not defined yet (`ggml-cpu-impl.h` defines it from `__VEC__`), so it never fired there. The patch removes it. (2) Upstream's list starts at `z15`, so a z13/z14 would have found no CPU backend at all; the patch adds `ggml-cpu-z13` (scalar, `-march=z13`, score 1), so the jar keeps the z13 floor the static library had. Measured on cfarm191 (z16, b11901, Qwen3-0.6B Q4_K_M big-endian, 4 threads): `z13` 19.7 / 13.6 t/s, `z15` 90.0-95.5 / 57.3-58.3, `z16` 82.6-88.3 / 51.9-53.9 (prompt / generation); Q4_K_M against a Q8_0 reference on z13: mean KLD 0.0777 on `z13`, 0.0746 on `z16`. **Guard:** `build-linux-s390x` builds the variants with clang 18 -- without part (1) the build fails -- and checks that `libggml-cpu-z13/z15/z16.so` all exist, which is what fails without part (2). Not yet filed upstream. **Drop-check on every bump:** `grep -n vecintrin ggml/src/ggml-cpu/llamafile/sgemm.h` (a hit: part 1 still needed; no hit is evidence only while the file is there and `build-linux-s390x` builds the variants with clang without the hunk) and the s390x block of `ggml_add_cpu_backend_variant` calls in `ggml/src/CMakeLists.txt` (part 2 goes only once that block names a `z13`/scalar variant -- positive evidence, read it, not an empty grep). Measured at b11901 and at b12233 (where #31866 added BF16 and Q8_0 VXE kernels to `sgemm` and kept the include): both still needed. |
| `0024-common-fs-is-directory-reads-utf8.patch` | **Windows: `--slot-save-path` and `--media-path` refused a directory outside ASCII.** `fs_is_directory()` (`common/common.cpp`) builds its `std::filesystem::path` from the narrow string, which MSVC decodes in the process's active code page since b12131/b12132 dropped `u8path()`; upstream's executables are UTF-8 through an app manifest, a library inside `java.exe` is not. The argument is UTF-8, so on code page 1252 the directory does not exist under the decoded name and the load fails with "not a directory". The patch reads it through `std::filesystem::u8path()`, the identity elsewhere. **Measured on Windows 11, code page 1252** (`docs/handover/local-agent-report-windows-non-ascii-paths.md`): refused without it, a slot round trip without a draft model with it; with a draft model only together with `0025`. **Guard:** `CApiSlotFiles.ASlotDirectoryWithNonAsciiCharactersHoldsTheWholeSlotFile` and `CApiNonAsciiPaths.TheMediaDirectoryIsCheckedAsUtf8`, which can only fail on a Windows job (the paths are UTF-8 elsewhere either way); the Java side of the same paths is `NonAsciiPathIntegrationTest` (model, slot in both shapes, quantizer, imatrix and legacy merge under `d-ä-日`). Not filed upstream. **Drop-check on every bump:** read `fs_is_directory()` -- once it takes its argument as UTF-8 again (`u8path`, a wide conversion), drop the patch. |
| `0025-server-slot-appendix-reads-utf8.patch` | **Windows: the checkpoint / draft-state appendix of a slot file went to a mis-decoded path.** The slot state is written through `ggml_fopen` (UTF-8 to UTF-16), the appendix after it through `std::ofstream(filepath)` and read back through `std::ifstream(filepath)` (`save_slot_checkpoints`, `load_slot_checkpoints`, `save_slot_draft`, `load_slot_draft` in `tools/server/server-context.cpp`), a narrow string MSVC reads in the active code page. Measured on code page 1252: with a non-ASCII **file name** in an ASCII directory the appendix landed in a second file under the mangled name, the save reported the sum of both files as written, the restore reported success and the draft state was gone -- silently, and without any other patch involved; with a non-ASCII directory (once `0024` lets it load) the save failed with "incomplete draft state". The patch opens the four streams on `std::filesystem::u8path(filepath)`. With both patches the two shapes round-trip in one file, written = on disk = read. The checkpoint half shares the sites; since 2026-11-11 the generator's sliding-window model writes checkpoints and `CApiSlotFiles.ASlidingWindowModelsSlotFileCarriesItsContextCheckpoints` holds it. **Guard:** `CApiSlotFiles.ASlotFileNameWithNonAsciiCharactersIsOneFileThatRestoresWhole` and the directory case above, on a Windows job. Not filed upstream. **Drop-check on every bump:** read the four streams -- once none takes the narrow `filepath`, drop the patch. |
| `0026-common-imatrix-legacy-reads-utf8.patch` | **Windows: a legacy importance matrix under a path outside ASCII was not found.** `common_imatrix_load_legacy()` (`common/imatrix-loader.cpp`) opens the file through `std::ifstream(fname)`, a narrow string MSVC reads in the active code page, while the GGUF branch of the same loader goes through `ggml_fopen` (UTF-8 to UTF-16). The patch opens the stream on `std::filesystem::u8path(fname)`, the identity elsewhere. Same class as `0024`/`0025`; **measured on Windows 11, code page 1252 (2026-11-11, [`docs/handover/local-agent-report-windows-non-ascii-paths-b12283.md`](docs/handover/local-agent-report-windows-non-ascii-paths-b12283.md)): red without the patch, green with it**. **Guard:** `CApiNonAsciiPaths.TheImatrixQuantizerAndTrainerReadAndWriteUnderANonAsciiPath` reads the legacy file it wrote under the non-ASCII path back through `jllama_imatrix_merge` and `jllama_quantize_imatrix`, on a Windows job. Not filed upstream. **Drop-check on every bump:** read `common_imatrix_load_legacy()` -- once it no longer opens the narrow `fname`, drop the patch. |
| `0027-common-log-file-reads-utf8.patch` | **Windows: `--log-file` under a path outside ASCII landed under a mangled name.** `common_log::set_file()` (`common/log.cpp`) opens the file with the C runtime's `fopen(path, "w")`, which reads the path in the active code page inside `java.exe`. The patch opens it through `ggml_fopen` (UTF-8 to UTF-16 on Windows, `fopen` elsewhere), as the model files are. Same class as `0024`-`0026`; **measured on Windows 11, code page 1252 (2026-11-11, [`docs/handover/local-agent-report-windows-non-ascii-paths-b12283.md`](docs/handover/local-agent-report-windows-non-ascii-paths-b12283.md)): red without the patch, green with it**. **Guard:** `CApiNonAsciiPaths.TheLogFileIsWrittenUnderItsNonAsciiName` (the model loaded with `--log-file` and freed, which closes the file, then found under the name that was asked for), on a Windows job. Touches `common/log.cpp` like `0014`, in another function. Not filed upstream. **Drop-check on every bump:** read `common_log::set_file()` -- once it no longer calls the narrow `fopen`, drop the patch. |
| `0028-llama-quant-output-reads-utf8.patch` | **Windows: the quantizer could not write its output under a path outside ASCII.** `llama_model_quantize_impl()` (`src/llama-quant.cpp`) opens the output with `std::ofstream(fname, std::ios::binary)`, a narrow string MSVC reads in the active code page, while the input model goes through `ggml_fopen`. The patch opens it on `std::filesystem::u8path(fname)`, the identity elsewhere. **Rewritten at the b12669 bump** (#15550, the quantizer to a target): the output is opened in a lambda of its own (`new_ofstream`), which still takes the narrow name; the patch converts it there and adds `<filesystem>`. The search's `.bpw_state` file, also a narrow `fopen`, is not covered: the engine passes no `state_file`, so none is written. **Measured on Windows 11, code page 1252 (2026-11-11, [`docs/handover/local-agent-report-windows-non-ascii-paths-b12283.md`](docs/handover/local-agent-report-windows-non-ascii-paths-b12283.md)): red without the patch, green with it.** **Guard:** `CApiNonAsciiPaths.TheImatrixQuantizerAndTrainerReadAndWriteUnderANonAsciiPath`, whose quantizer output is under the non-ASCII path since this patch (it was left ASCII before), on a Windows job. Not filed upstream. **Drop-check on every bump:** read the `fout` of `llama_model_quantize_impl()` -- once it no longer takes the narrow `fname`, drop the patch. |
| `0029-server-media-file-reads-utf8.patch` | **Windows: a `file://` media URL below a `--media-path` outside ASCII was not found.** `handle_media()` (`tools/server/server-common.cpp`) opens the file with `std::ifstream(media_path + file_path)`, a narrow string MSVC reads in the active code page, so `0024` let the server accept the directory and every file in it was then "does not exist or cannot be opened". The patch opens the stream on `std::filesystem::u8path()`. Found by the review of PR #612; **measured on Windows 11, code page 1252 (2026-11-11, [`docs/handover/local-agent-report-windows-non-ascii-paths-b12283.md`](docs/handover/local-agent-report-windows-non-ascii-paths-b12283.md)): red without the patch, green with it.** **Guard:** `CApiNonAsciiPaths.TheMediaDirectoryIsCheckedAsUtf8`, which writes a PNG under a non-ASCII name into the non-ASCII directory and sends it as `image_url` `file://...` to the model with the generator's vision projector (a file that is not there is `JLLAMA_STATUS_INVALID_REQUEST`), on a Windows job. Not filed upstream. **Drop-check on every bump:** read the `file://` branch of `handle_media()` -- once it no longer opens the narrow string, drop the patch. |
| `0030-common-arg-env-reads-utf8.patch` | **Windows: an option taken from its environment variable was read in the active code page.** `common_arg::get_value_from_env()` (`common/arg.cpp`) takes the value from `std::getenv()`, ANSI on Windows, while every handler reads UTF-8 (the same handler serves the command line) and the file sites behind them are UTF-8 since `0024`-`0029`. A `LLAMA_ARG_SLOT_SAVE_PATH`, `LLAMA_ARG_LOG_FILE` or `LLAMA_ARG_MODEL` outside ASCII therefore failed the load -- also when an argument would have overridden it, because the environment is applied first. The patch reads the variable with `_wgetenv()` and converts through `std::filesystem::path(...).u8string()` (no `<windows.h>` in that file); elsewhere `std::getenv()` as before. It covers every option with a variable, not only paths. Found by the review of PR #612; **measured on Windows 11, code page 1252 (2026-11-11, [`docs/handover/local-agent-report-windows-non-ascii-paths-b12283.md`](docs/handover/local-agent-report-windows-non-ascii-paths-b12283.md)): red without the patch, green with it.** `arg.cpp` is also touched by `0015`, in another place. **Guard:** `CApiNonAsciiPaths.AnOptionFromTheEnvironmentIsReadAsUtf8` (the variable set as UTF-16 with `_wputenv_s` on Windows, the model loaded without the argument, a slot file found in the directory, and the variable gone for the next load), on a Windows job. Not filed upstream. **Drop-check on every bump:** read `get_value_from_env()` -- once it no longer takes a narrow `std::getenv()` value on Windows, drop the patch. |
| `0031-common-params-parse-reports-its-error.patch` | **A refused argument parse names its reason, and an error that is no invalid argument no longer ends the process.** `common_params_parse()` (`common/arg.cpp`) printed every refusal to stderr and answered `false` for an `std::invalid_argument` (every option handler's error is wrapped into one), but called **`exit(1)`** for any other exception -- which covers what is checked after the arguments are read: a `--chat-template` that `common_chat_verify_template()` refuses throws `std::runtime_error`, so `ModelParameters.setChatTemplate()` with a template that does not parse ended the JVM (measured with a death test at b12521). And the reason reached stderr only, so `jllama_model_load` and `LlamaModel` could only say "Failed to parse model parameters" (b12489: `--ignore-eos` next to `--grammar`). The patch answers `false` for every exception, with the parameters restored as for an invalid argument, and keeps the message in a thread-local string, `common_params_parse_error()`, cleared at the start of every parse; `jllama::engine::load` appends its first paragraph (the usage text after a blank line is cut). The requests of a command line -- `--help`, `--completion-bash`, `--version`, `--list-devices`, `--cache-list` -- still `exit(0)` in the parse; the engine refuses them before it, in a load, an embedded and an attached server's argv (`jllama::process_ending_option_refusal`, `argv_options.hpp`, read by position; since 2026-12-08, `CApiParseErrors.AnOptionThatPrintsAndEndsTheProcessIsRefused`, a death-test child, red before: the child ended inside the parse with status 0; over JNI `NativeServerProcessEndingOptionTest`, red before: surefire's fork ended with exit code 0). Touches `common/arg.{h,cpp}`, like `0015` and `0030`, in other places. **Guard:** `CApiParseErrors` (a template that does not parse is refused with its error and the test process goes on; a value `--override-kv` refuses is named with the option, without the usage text) and the `--ignore-eos` case of `CApi` (upstream's "--ignore-eos is not supported with --grammar"), on every platform; `LoadRefusalTest` holds the same over JNI, model-free. Not filed upstream. **Drop-check on every bump:** read the two `catch` blocks of `common_params_parse()` -- once neither calls `exit()` and the reason is handed to the caller, drop the patch and read upstream's way of reporting it in `jllama_engine.cpp`. |
| `0032-common-the-warmup-and-the-memory-probe-take-the-context-batch.patch` | **A context whose batch holds one token loads.** `common_context_can_seq_rm()` (`common/common.cpp`), which the server runs for the target and the draft context when it loads, decodes two tokens in one batch, and the warmup of `common_init_from_params()` up to `params.n_batch` tokens: with `-b 1`, `-c 1` (`llama_context` caps a causal context's `n_batch` at `n_ctx`) or `--embedding -ub 1` (an embedding context's batch is its ubatch) llama.cpp ended the process (`GGML_ABORT "failed to add token"` in `common_batch::get_sub_batch`) -- the JVM, for `setBatchSize(1)`. The probe now decodes in sub-batches of `llama_n_batch(ctx)`, the warmup takes at most `llama_n_batch(ctx)` tokens and the encoder's at most `llama_n_ubatch(ctx)`. Until this patch the engine refused a batch below two at load (`jllama::engine::batch_refusal`, which now refuses only a batch of no tokens). **Guard:** `CApiBatchSize` (a model with `-b 1` or `-c 1`, with and without the warmup, answers what a model with a batch of 64 answers in ubatches of one token; an embedding context and a BERT encoder with `-ub 1` load; the embedded server with `-b 1` starts and answers), each an abort of the test process without the patch (`-b 2 -ub 1` loaded before too); a decoder without causal attention needs `0036` as well; `SmallBatchIntegrationTest` over JNI. Not filed upstream. **Drop-check on every bump:** read `common_context_can_seq_rm()` and the warmup of `common_init_from_params()` -- once both decode no more than the context's batch in one call, drop the patch. |
| `0033-server-a-slot-drafts-at-most-its-share-of-the-batch.patch` | **A draft fits the server's batch.** `update_slots()` puts the sampled token and the draft of every generating slot into one batch of `max(n_batch, n_parallel)` tokens, and the length of a draft is limited by the context, the request and the speculative type's own `n_max`, never by that batch: `-b 3` next to a draft model (default draft three tokens, four with the sampled one) ended the process at the first generation step (`GGML_ASSERT "batch must be large enough to hold the sampled and draft tokens"` in `handle_last_sampled_token()`) -- a size the old refusal let through. A slot now drafts at most `n_tokens_alloc / n_parallel - 1` tokens: nothing changes with the default batch, a batch of one token per slot does not draft. **Guard:** `CApiBatchSize` (with a draft model, `-b 3` drafts and answers what the model answers without one, `-b 1` does not draft; an abort at `-b 3` without the patch); `CApiBatchSize.TwoSlotsThatDraftAtTheSameStepShareTheBatch` holds the two-slot case: the loop is held before its start (`set_worker_start_hook_for_testing`) until two requests wait, so their prompts share the first batch and both slots draft at the next step, the target as its own draft (every draft as long as allowed) -- an abort without the patch, 3 of 3 runs (without the held loop the first slot's draft filled the batch and the second waited, which no run could turn red). Not filed upstream. **Drop-check on every bump:** read the drafting loop of `update_slots()` -- once a draft is limited by the room left in the batch, drop the patch. |
| `0034-llama-a-context-holds-an-output-row-for-every-sequence.patch` | **A context with more sequences than batch tokens is created.** `llama_context`'s constructor caps the outputs of a batch at `n_batch` (or the caller's `n_outputs_max`), and `output_reserve()` keeps `max(n_outputs, n_seq_max)` rows and asserts that they fit: `-b 2 -np 4`, or a `NativeServer`'s four default slots on `-b 1`, ended the process while the context was created (`GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max)`, reached through `common_fit_params()`). The cap is now at least `n_seq_max`; nothing changes for a batch that holds a token per sequence. **Guard:** `CApiBatchSize` (two slots on a batch of one token and four on a batch of two answer together what one slot answers; the server with `-b 1`), an abort without the patch. Not filed upstream. **Drop-check on every bump:** read the `n_outputs_max` lines of `llama_context`'s constructor -- once the cap is at least `n_seq_max`, drop the patch. |
| `0035-llama-a-truncated-sequence-state-file-fails-the-load.patch` | **A cut slot file fails its restore instead of ending the process.** `llama_state_seq_load_file()` reads through `llama_file`, whose reads past the end of the file are no error -- the buffered read (a state file is opened `"rb"`) stops short and leaves the rest of the destination as it was, the direct-I/O read fills it with zeros, and both count the whole length -- on POSIX; on Windows `llama_file::read_raw()` refuses a read past the end since b12232 (#26014; only its `read_raw_unsafe()` clamps), so a cut file already failed the load there, and an earlier version of this row said the opposite -- and then asserted that it read no more than the file held: a truncated slot file -- an interrupted save, a full disk -- ended the process on its restore (`GGML_ASSERT(nread <= state_size)`). The load now logs the error, removes the sequence from the memory and returns 0, which the server answers as an invalid slot file. **Since 2026-12-07 every read of a state file is checked against the bytes left before it is made** (`llama_state_file_require`, in the header and token reads of `state_seq_load_file()` and `state_load_file()` and in each read of `llama_io_read_file`), throwing "unexpectedly reached end of file" as Windows' `read_raw()` does: the first form (2026-11-19) checked the size after the state was read, and the values the short reads left behind steered the restore up to there -- a magic of an empty file, a token count, a cell count, positions (valgrind: uninitialised values in `state_seq_load_file()` and the KV cache's `state_read_meta()`). The reader remembers that it reached the end, since the KV cache catches the exception and throws "failed to restore kv cache", and the error names it. The guard can be red on POSIX only. Found while red-checking `0021`'s truncated-section case against its previous form; the bounded reads by a valgrind run of the engine tests. **Guard:** `CApiSlotFiles.ASlotFileCutInsideItsStateIsRefusedAndTheModelGoesOn` (cuts at the end and inside the state abort without the patch; every cut is refused naming the end of the file, or for a cut token list upstream's check of the count against the file size -- the empty file was refused as an unknown magic by the first form; the whole file restores afterwards). Not filed upstream. **Drop-check on every bump:** read `state_seq_load_file()` and `llama_io_read_file` in `src/llama-context.cpp` and the reads of `llama_file` in `src/llama-mmap.cpp` -- once a read past the end throws on every platform, drop the patch. |
| `0036-llama-a-non-causal-contexts-batch-is-its-ubatch.patch` | **A decoder without causal attention evaluates its input a ubatch at a time.** Without causal attention every token of a call sees every other, so `llama_context::decode()` asserts that a call fits one ubatch (`"non-causal attention requires n_ubatch >= n_tokens"`), while the context's batch was `--batch-size` (a causal context's is capped at `n_ctx`, a non-causal one's not at all) and `llama_n_batch()` promised more per call than a call may hold. Every caller that splits by `llama_n_batch()` ended the process on such a decoder (a diffusion model, any GGUF with `<arch>.attention.causal = false`): the load's memory probe and warmup with `-ub 1`, and with the defaults (`-b 2048 -ub 512`) the first prompt longer than 512 tokens. An encoder's embeddings were safe only because `common_init_result` sets `n_batch` to `n_ubatch` with `--embedding`. A non-causal context's batch is now its ubatch; nothing changes for a causal context or an `--embedding` one. Found by the review of 2026-11-19 (of `0032`). **Guard:** `CApiBatchSize.ADecoderWithoutCausalAttentionEvaluatesItsInputAUbatchAtATime` (`tiny_model_spec::causal = false`: loads with `-ub 1`, answers a prompt longer than its ubatch with `-b 64 -ub 2` as with `-b 2 -ub 2`), an abort without the patch until b12981; since b12982 (#30523) `decode()` returns -1 for a call larger than the batch or, without causal attention, the ubatch instead of asserting, and without the patch the request fails ("non-causal attention requires n_ubatch >= n_tokens", measured). Not filed upstream. **Drop-check on every bump:** read the `n_batch` lines of `llama_context`'s constructor -- once a non-causal context's `n_batch` is no larger than its `n_ubatch`, or `decode()` splits a non-causal call itself, drop the patch. |
| `0037-mtmd-a-model-the-projector-keeps-on-the-cpu-uses-no-other-device.patch` | **A speech pipeline with a llama model of its own speaks after an RPC server went away.** Several pipelines build llama models from tensors of the mmproj (`mtmd_owned_llama_load` in `tools/mtmd/mtmd.cpp`: tiny-voca's prosody and acoustic stacks, VoxCPM2's residual LM, YuE2's NAR layers). On a GPU such a model gets that one device; kept on the CPU it got no device list, so llama.cpp gave it every registered device and its context initialised a backend for each, although no layer was on one. An RPC server a load registered stays a device for the life of the process (ggml's registry has no unregister, see "RPC backend"), so after it was gone every synthesis with such a pipeline failed ("failed to initialize RPC0 backend") -- with CI's tiny-voca pair among them; `exclude_stale_devices` guards the backbone only, these models are built inside mtmd. The CPU branch passes an empty device list, as `--device none` does. On a host with a GPU and the projector kept on the CPU (no GPU layers, `--no-mmproj-offload`) these models used to offload their large products to the GPU (op offload) and now run on the CPU like the rest of the projector. Found by a single-process run of `jllama_test`, where an earlier RPC test left its device behind. **Guard:** `CApiTinyVoca.APipelineWithAModelOfItsOwnSpeaksAfterAnRpcServerWentAway` (a load with `--rpc` against a loopback server, the server stopped, then the generator's tiny-voca and VoxCPM2 pairs synthesize; both red without the patch). Not filed upstream. **Drop-check on every bump:** read the else branch of `mtmd_owned_llama_load()` -- once it sets `mparams.devices` itself, drop the patch. |
| `0038-common-a-draft-or-a-lookup-cache-that-is-no-such-file-fails-the-load.patch` | **A draft or a lookup cache that is no such file fails the load, not the process.** Three places of `common/` ended the process on a file the caller named: `common_speculative_types_from_gguf()` (`common/speculative.cpp`), which the models handler calls for every draft given without `--spec-type`, read `<arch>.block_count` with `gguf_get_val_u32()` without looking for the key -- a projector, a LoRA adapter or a control vector named as the draft aborted the load (a `GGML_ASSERT`); the n-gram lookup caches of `--spec-type ngram-cache` (`-lcs`, `-lcd`) were `GGML_ABORT` when they could not be read, and `common_ngram_cache_load()` (`common/ngram-cache.cpp`) asserted on every short read. They throw now: the server logs "failed to initialize speculative decoding context" and runs without speculative decoding -- every configured type starts in one call (`common_speculative_init`), so a draft model next to such a cache drafts nothing either, and with synthetic draft lengths (`has_synth()`) the load fails; a file cut inside an n-gram is refused too, an empty file is an empty cache. The dynamic cache, saved when the server stops, is written beside the file and renamed over it, so a cut save leaves the previous cache. Found by the delta review of 2026-11-19 (reachable since the engine runs the models handler) and the patch review. **Guard:** `CApiDraft.ADraftThatIsNoModelFailsTheLoadAndTheProcessGoesOn` and `CApiNgramCache.ALookupCacheThatCannotBeReadDoesNotEndTheProcess`, aborts of the test process without the patch. Not filed upstream. **Drop-check on every bump:** read `common_speculative_types_from_gguf()`, the two `GGML_ABORT`s of the ngram-cache implementation's constructor and `common_ngram_cache_load()` -- once none of them aborts on the file, drop the patch. |
| `0039-common-argument-files-and-lookup-caches-are-opened-by-their-utf8-names.patch` | **Windows: argument files and lookup caches under a path outside ASCII.** `read_file()` of `common/arg.cpp` (behind `--grammar-file`, `--chat-template-file`, `--ui-config-file`, `-f`, `-sysf`), the streams of `--json-schema-file` and `--api-key-file`, the load and save of the lookup caches (`common/ngram-cache.cpp`, the existence check in `common/speculative.cpp`), and since 2026-12-07 the directory of `--log-prompts-dir` and the prompt files the HTTP routes write into it (`tools/server/server-context.cpp`, whose message of a failed write turned the path back into the code page; TODO DC8) opened narrow strings, which MSVC reads in the active code page inside `java.exe`; they open `std::filesystem::u8path()` now. Same class as `0024`-`0030`; found by the patch review of 2026-11-19, not measured on Windows. Applies after `0038`. Not covered and recorded in TODO.md: the download cache (`common/hf-cache.cpp`, `download.cpp` turn paths back into strings with `.string()`) and BoringSSL's file BIO behind `--ssl-key-file`. **Guard:** `CApiNonAsciiPaths.ArgumentFilesAreReadUnderNonAsciiNames`, `LookupCachesAreReadAndWrittenUnderNonAsciiNames` and `PromptsAreLoggedUnderANonAsciiDirectory`, on a Windows job. Not filed upstream. **Drop-check on every bump:** read the four sites of `common/arg.cpp`, the two functions of `common/ngram-cache.cpp` and the prompt log of `server-context.cpp` -- once none opens the narrow string, drop the patch. |
| `0040-common-closing-a-log-sink-does-not-turn-a-disabled-log-back-on.patch` | **Closing a log sink does not turn a disabled log back on.** `--log-disable` pauses `common_log`'s worker, and every setter of `common_log` pauses and resumes it, so a setter restarted a paused log -- also one that only takes a sink away: freeing a model closed its `--log-file` (`common_log_set_file(log, nullptr)`), and `LlamaModel.setLogger(format, null)` clears the callback, and either put the log of a process loaded with `--log-disable` back on the console. `set_file()` and `set_callback()` (`0014`'s) resume the worker now only when it ran before or when they set a sink: a logger or a log file asked for still turns it on. Found by the patch review of 2026-11-19. Applies after `0014` and `0027` (same functions). **Guard:** `CApiLogFile.ClosingALogSinkLeavesADisabledLogDisabled` (POSIX: a load with `--log-disable --log-file`, the model freed and the logger cleared, then stdout and stderr captured during a later load: nothing printed). Not filed upstream. **Drop-check on every bump:** read `set_file()` in `common/log.cpp` -- once closing the file leaves a paused worker paused, drop the patch (and keep the `set_callback()` half in `0014`). |
| `0041-common-the-log-scope-of-the-fit-is-safe-for-loads-on-several-threads.patch` | **Two models loaded at the same time crashed the process.** `common_fit_params()` (in every `common_init_from_params()`: a load, a wake from the idle sleep, TTS, the trainer) demotes llama's log lines for the length of its probe loads through `common_fit_log_scope` (`common/fit.cpp`), which saved the process-wide llama logger, installed one whose user data was the scope itself -- on the loading thread's stack -- and restored what it had saved. Two overlapping scopes restored each other's logger, and the next log line jumped into the frame of a scope that had ended (`SIGSEGV` in `llama_log_internal_v`, 4 of 5 runs of two loads at once). The scopes share one logger now, installed by the first and removed by the last under a mutex, and each thread demotes only its own lines (a `thread_local` level). Found by the test-gap round of 2026-11-19. The last scope puts back the logger the first one started from only while its own is still installed: a logger set in between (`setLogger` on another thread while a model loads) stays, where it was replaced by the one before it -- llama's own stderr logger, until the next load (TODO Lg9, `CApiLogCallback.ALoggerSetDuringAFitIsTheLoggerAfterIt`, red before). The shared state is never destroyed (since 2026-12-07: a static object was destroyed at exit while another thread could still log through it; no test, an exit race). **Guard:** `CApiConcurrency.TwoModelsLoadedAtOnceOnTwoThreadsAnswerAsEachAlone` (two loads at once, each model answering what it answers alone). Not filed upstream. **Drop-check on every bump:** read `common_fit_log_scope` in `common/fit.cpp` -- once it no longer installs a logger whose user data is the scope, or serialises the scopes itself, drop the patch. |
| `0042-common-a-json-schema-whose-bounds-admit-no-value-is-refused.patch` | **A JSON schema no value satisfies is refused by name.** The schema parser (`common/json-schema.cpp`) read `minItems`/`maxItems`, `minLength`/`maxLength` and an integer's `minimum`/`maximum` without comparing them, and `json_schema_to_grammar` wrote them into the grammar as they came. Measured with a chat request on the random model at b12631: `minItems 3 / maxItems 2` and `minLength 5 / maxLength 2` became a repetition the grammar parser refuses since b12604 (#32551) -- "failed to parse grammar", without the reason; `minItems 2 / maxItems 1` and `minLength 3 / maxLength 0` were answered with `[99996]` and `""`, against the schema; an integer from 6 to 5 became the character range `[6-5]` and failed the generation as a server error ("Unexpected empty grammar stack"). Each is a schema error now, naming the path and the bound, which the request paths answer as an invalid request -- as the converter already refused an `allOf` whose integer ranges do not meet (#31834). Since 2026-12-06 such a part refuses the schema only when every value needs it -- the root, an `allOf` member, a required property, a tuple item, the items of an array that must not be empty, every alternative of an `anyOf` or a type list; a part the values can avoid is cut out (an alternative, an optional property, the items of an array that may be empty, additional properties), so `{"type": ["integer", "null"], "minimum": 6, "maximum": 5}` is null; an integer's bounds are read whole -- the stricter of `minimum` and `exclusiveMinimum` (and of the maxima) holds, a bound beyond `int64_t` saturates, an exclusive bound at its end admits nothing (TODO M9, `CApiStatic.AnIntegersBoundsAreReadWholeAndSaturated`, red before: `minimum 1e30` admitted every integer on x86) (TODO M1: the first form refused every such part, `CApiStatic.ASchemaWhoseEmptyPartOtherValuesAvoidIsConverted`, red against it). A number's bounds, which the grammar does not carry, stay unchecked. **Guard:** `CApiStatic.ASchemaWhoseBoundsAdmitNoValueIsRefused` (the converter: refused cases with their reason, equal and open bounds kept) and `CApiStructured.ARequestWithASchemaNoValueSatisfiesIsRefusedAndTheModelGoesOn` (`response_format` on the chat path and `json_schema` on the raw path, `JLLAMA_STATUS_INVALID_REQUEST`, then an answer held to a schema whose bounds meet), both red without the patch. The parser's errors are `std::invalid_argument` since 2026-11-30 (were `std::runtime_error`): a specialized chat parser (Qwen3-Coder, the Harmony formats, Gemma 4, ...) reads a tool's parameters and a `response_format` with `common_chat_schema_from_json` itself, not through `json_schema_to_grammar` (which turned the error into an invalid argument), so the refusal reached the embedded server as a `500` -- `CApiChatTokens.AToolWhoseParameterBoundsAdmitNoValueIsTheCallersFaultOnEveryRoute` (the generator's Hermes-style and Qwen3-Coder-style models over the attached server, `400` for `tools`, `response_format` and the raw `json_schema`; red for the specialized parser before). Not filed upstream. **Drop-check on every bump:** read `build_array`, `build_string` and `build_integer` in `common/json-schema.cpp` -- once they compare the two bounds themselves, drop the patch. **At b12895 (#29497) upstream caps `maxItems` at `minItems` in `build_repetition` and refuses `{3,2}` in GBNF**: the grammar then holds `minItems` items, which a schema whose bounds admit no value still does not allow, so the patch stays (its refusal comes first, by name); the drop-check is unchanged. |
| `0044-llama-fine-tuning-refuses-a-graph-op-without-a-backward-pass.patch` | **Fine-tuning a model ggml cannot differentiate fails its run, not the process.** `ggml_build_backward_expand` (`ggml/src/ggml.c`) ends the process when the graph needs a gradient it cannot compute -- `GGML_ABORT` for an op `ggml_compute_backward` has no case for, `GGML_ASSERT` for a source of a supported op it does not differentiate (the softmax mask, ROPE's frequency factors, the loss's labels) -- and `llama_opt_epoch` builds that graph for every training step and returns nothing. Measured over the generator's architectures (2026-11-22): a mixture of experts (`MUL_MAT_ID`; Qwen3-Next and ZAYA1 too), a recurrent model (`SSM_SCAN`), Gemma 4 (the unary `TANH` of its soft-capping; since b12768, #32136, which gave `TANH` a backward pass, the `GEGLU` of its feed-forward) and Cohere2 (`NORM`) ended the process, llama, Domyn Edge, HY-V3 and Qwen3-VL train. `llama_context::opt_epoch_iter` (`src/llama-context.{h,cpp}`) now walks the forward graph with the backward pass's own rules before it hands it to ggml_opt -- the nodes that need a gradient (the first loop of `ggml_build_backward_expand`, its ignored sources, its type and in-place assertions), those that get one from the loss (the logits) or as parameters, and a case of `ggml_compute_backward` for each, in its order -- and stops the epoch at the first node it would fail on, before its first batch; the reason ("cannot train this model: ggml has no backward pass for <op> (tensor '<name>')") goes to the log and to `llama_opt_error()`, new in `include/llama.h`, which `train_engine.cpp` returns as the run's error. An evaluation step is checked too: `ggml_opt_alloc` builds the backward graph of a training context for it as well, so an epoch that only evaluates (`llama_opt_epoch` with `idata_split` 0, upstream's C API the library jars ship) ended the process (TODO Tp3, `CApiTrainer.AnEvaluationOnlyEpochOfAModelWithoutABackwardPassIsRefusedByTheOp`, red before); the shape assertions of the supported cases are not mirrored, except MUL_MAT's broadcast over the fourth dimension and a GET_ROWS of a tensor with more than two dimensions (`ggml_get_rows_back` asserts matrices; TODO Tp4, `CApiTrainer.AGetRowsOfATensorOfThreeDimensionsIsRefused`). **The op lists of `llama_opt_backward_op_supported()` (between `jllama-backward-*-ops-begin/end` markers) are held to `ggml_compute_backward`'s case labels by `llama/cmake/check-backward-ops.cmake`** at configure time, in both directions (verified red with `SIGMOID` dropped and `MUL_MAT_ID` added), and the `GGML_ASSERT` / `GGML_ABORT` statements of `ggml_compute_backward` and `ggml_build_backward_expand` by their pinned SHA-256 (`JLLAMA_BACKWARD_ASSERTS_SHA256`, since 2026-12-06, TODO CM7: an assertion added inside an accepted case moves no label; a change prints the statements and the new hash, to be read against the walk): an op upstream learns to differentiate -- b12635 added `SIGMOID`'s, b12832 `CONCAT`'s (#32151, which failed the configure until the list named it) -- would otherwise be refused although ggml could train it. Since b12832 (#32151) ggml differentiates `CONCAT`, whose backward views its gradient with explicit strides; a CONCAT whose gradient came back through a TRANSPOSE ended the process (found by the review of the bump), which the walk refused for a few hours by tracking every gradient's layout -- `patches/0049` makes every gradient ggml stores contiguous, which closes that and the compute-time cases the walk could not see (a fused `attn_qkv`), so the walk checks no layout. It has external linkage (declared in `src/llama-context.h`) so `test_c_api.cpp` drives it on graphs built from ggml ops. **A `MUL_MAT` that carries a weight or activation scale** (`src[2]` / `src[3]`, b12818 #28898, where a `<matrix>.scale` moved into the matmul) **is refused too**: `ggml_compute_backward` differentiates `src[0]`/`src[1]` as if both scales were 1, so a model with weight scales trained without an error and with every gradient through such a weight off by its scale (found by the upstream review of 2026-11-27; "ggml's backward pass of MUL_MAT ignores the scale of its weight"). **Guard:** `CApiTrainer.AModelWhoseGraphHasAnOpWithoutABackwardPassIsRefusedByTheOpAndTheProcessGoesOn` (the fourteen refused by their op -- MiniCPM5 MoE, Ergo, DeepSeek-V2 and GroveMoE among them, for `MUL_MAT_ID`, Quark for `SSM_CONV` (its short convolution), Cohere2 and GPT-NeoX for `NORM` --, no output, then a llama model trains; an abort of the test process without the check) `CApiTrainer.TheGeneratorsArchitecturesGgmlCanDifferentiateStillTrain` (Domyn Edge, HY-V3, Qwen3-VL) `CApiTrainer.AModelWithWeightScalesIsRefusedBecauseTheBackwardPassIgnoresThem` (red without the scale check: the model trained; folded it trains), `CApiTrainer.TheUnaryOpsWithABackwardPassGetTheirDerivatives` (TANH, SIGMOID, SILU, EXP, EXPM1 and SOFTPLUS held to a finite difference of step 1/64; red with TANH's derivative halved in `ggml.c`), and `CApiTrainer.GgmlDifferentiatesAConcatAlongEitherAxis` (the gradients through a CONCAT computed and held to their slices; no generator architecture trains a CONCAT, since the keys and values reach the attention through the KV cache, through which no gradient flows); `LlamaTrainerIntegrationTest` (stories260K over JNI) still trains. Not filed upstream. **Drop-check on every bump:** read `ggml_build_backward_expand` and `ggml_compute_backward` in `ggml/src/ggml.c` -- once neither aborts on an op or a source it cannot differentiate (a status, or a checked variant `llama_opt_epoch` reports), drop the patch and read upstream's way of reporting it in `train_engine.cpp`. |
| `0045-common-a-scaled-files-path-is-split-from-its-scale-at-the-last-colon.patch` | **A scaled LoRA adapter or control vector is named by an absolute Windows path.** `--lora-scaled` and `--control-vector-scaled` (`common/arg.cpp`) take `FNAME:SCALE,...` and split each item with `string_split(item, ':')`, demanding two parts, so the colon after a drive letter made `C:\models\a.gguf:0.5` three parts and the load failed (`BUGHUNT-MEASUREMENTS.md` M6; found again by CI, where the C API's control-vector test failed on Windows arm64 with a temp path). The patch splits at the last colon -- the scale is a number and has none --, so an item without a colon is still refused and a path with colons is kept whole; `ModelParameters.addLoraScaledAdapter` / `addControlVectorScaled` write such a path as it is instead of refusing it (an empty path stays refused). Touches `common/arg.cpp` like `0015`, `0030`, `0031` and `0039`, in other functions. **Guard:** `ScaledFiles` in `test_model_flags.cpp` (the real server parser: two adapters with drive letters, a control vector with a negative scale, an item without a scale and one with an empty scale refused), red without the patch on every platform; since 2026-11-29 the scale is read whole as a finite number (`parse_fname_scale`: `std::stof` took `nan`, `inf` and the `0.5` of `0.5x`), held by `ScaledFiles.AScaleThatIsNoFiniteNumberIsRefused`; `CApiControlVector` loads from a temp path, which has a drive letter on Windows, and `LoraCacheTwoAdapters.BothAdaptersApplyAndASlotFileMatchesThemByPathInEitherOrder` loads two adapters with `--lora-scaled` by absolute paths (until 2026-11-22 by paths relative to the working directory, which do not exist across drives -- red on both Windows jobs of main run 45052971364). Not filed upstream (TODO.md: small enough for an upstream PR). **Drop-check on every bump:** read the `--lora-scaled` and `--control-vector-scaled` handlers -- once neither splits an item at every colon, drop the patch. |
| `0046-server-a-failed-download-or-load-lets-models-sse-send-its-last-event.patch` | **A single-model server whose download or load fails sends `/models/sse` its last event before it exits.** Since b12637 (#32398) a single-model server listens before it downloads and loads its model and serves `GET /models/sse` meanwhile, and upstream's README promises a `status_change` to `unloaded` (with the exit code) before the server exits when the download or the load fails. `server_run_instance()` (`tools/server/server.cpp`) notified the event and called `clean_up()` right after it, which stops the HTTP server; cpp-httplib asks a chunked stream for its next chunk only while the server is not stopping (`write_content_chunked`), so an event still queued for a client was dropped whenever the stream had not asked for it yet -- the client saw `loading` and then the end. The load of a broken file fails within a millisecond: a real race, lost once on the macOS no-Metal job (run 45073054816), every time with a 30 ms pause after each chunk. Both failure paths now set `sse_stopping` and wait, at most 5 s, until every SSE client has ended its stream (`server_models_sse::wait_for_clients`, a count of the streams the handler started, in `tools/server/server-models.{h,cpp}`): a client sends what is queued and ends at its next poll of the stop flag, at most a second later; only then does `clean_up()` stop the HTTP server. Without an SSE client nothing waits. **Guards:** `CApiServer.ASingleModelServerWhoseModelFailsToLoadSaysSoOverModelsSseAndEnds` and `CApiServer.ASingleModelServerWhoseDownloadFailsSaysSoOverModelsSseAndEnds` (a model URL answering 404, held until the SSE client is connected) -- the last event is `unloaded` with exit code 1; with the 30 ms pause both are red without the patch and green with it (measured 2026-11-22), and since 2026-12-07 both tests set that pause through `patches/0089`, so they are red every run without the patch (3 of 3, with only `wait_for_clients` removed). **Refreshed at the b13085 bump** (#33835: a router child reports a failed download to its router first, `server_notify_download_result`): the drain follows that report; the `+` lines are unchanged. Refreshed again at b13091 (#33901 moved the shutdown handler next to it), only context. Not filed upstream. **Drop-check on every bump:** read the two failure paths of `server_run_instance()` -- once the HTTP server is stopped only after the SSE clients have their last event, drop the patch. |
| `0048-server-a-named-tool-choice-reaches-every-chat-format-and-route.patch` | **A named tool choice holds for every chat format and every route of the embedded server.** llama.cpp reads a named `tool_choice` and `allowed_tools` since b12731 (#31564), but only its automatic parser restricts the grammar to the named tools (`common_chat_foreach_tool`); the specialized parsers in `common/parsers/` (Qwen3-Coder, the Harmony formats, DeepSeek, Kimi, Gemma 4, Inkling, ...) build theirs over every tool they are given, so the C API, JNI, FFM and `NativeServer` could return a call to a tool the request did not allow (measured with the Qwen3-Coder format: naming `set` called `get`). `common_chat_templates_apply()` (`common/chat.cpp`) takes the grammar, the triggers and the parser from the allowed tools, which restricts the call for every format, and the prompt from a render with every tool, as upstream's automatic parser has it (until 2026-12-07 the server offered the template only the allowed tools, so the prompt changed with every choice and a conversation whose turns name different tools lost its cached prefix, TODO M4; `CApiChatTokens.ANamedToolChoiceKeepsEveryToolInThePromptAndTheCachedPrefix`, red with that filter; a template whose generation prompt depends on the tools keeps the prompt of the allowed ones). `NamedToolChoiceEveryTemplate` (`test_utils.cpp`) holds both halves over every template of the fetched tree, 29 of them red without the restriction. Since b13229 (#32033) upstream marks a continued final message in the Jinja render (`chat_mark_continuation`); the patch's render function does it for each render (refreshed at b13232). Two routes lost the name on the way (`tools/server/server-chat.cpp`): `/v1/responses` passed the Responses shape (`{"type":"function","name":...}`, `allowed_tools` with `mode`/`tools` at the top) on to a parser that refused it -- a 400 --, and `/v1/messages` dropped `{"type":"none"}` and `disable_parallel_tool_use` (which becomes `parallel_tool_calls` false since 2026-12-06, TODO M5; `CApiChatTokens.TheMessagesRouteMakesOneCallWhenParallelToolUseIsOff`, red before); both are converted now. Until b13039 it also turned Anthropic's `{"type":"tool","name":...}` into `required`, which upstream converts to the named function itself since b13040 (#33931): that half of the patch went. Since b13625 (#33394, `--prompt-hints`, on by default) both renders end the last user message with upstream's sentence naming the allowed tools, and only that of the request being rendered: the client's history does not hold it, so the next turn is evaluated again from that message on, its answer included, while the tool list and the turns before stay cached; the cached-prefix guard turns the hints off for its exact count. Found by the upstream review of 2026-11-27. Since b12999 (#33701) Qwen3-Coder's parser restricts its grammar itself; the others (MiniCPM5, the Harmony formats, Gemma 4, Inkling, K2 Horizon, Olala, ...) still do not, so the patch stays and its guard moved to MiniCPM5's parser (a Qwen3-Coder guard was green without the patch from b12999 on). **Guards:** `CApiChatTokens.ANamedToolChoiceHoldsForASpecializedParser` (MiniCPM5's template, `<function` and `</function>` as control tokens, a control EOS) and `CApiChatTokens.TheServerRoutesHonourANamedToolChoice` (also Anthropic's `{"type":"none"}`, a 500 without the patch, and Responses' `allowed_tools` in mode `auto`, a 400), each red without the patch. Not filed upstream. **Drop-check on every bump:** read `common_chat_templates_apply()` and the `tool_choice` handling of `server_chat_convert_responses_to_chatcmpl()` and `server_chat_convert_anthropic_to_oai()` -- once every parser honours the allowed tools (`grep -ln foreach_function common/parsers/*.cpp` names the ones that do not; the parsers are dialects since b13586, #35332, chosen below `common_chat_templates_apply()`, so the patch still reaches each) and both routes convert their named shapes, drop the patch. |
| `0049-ggml-every-gradient-the-backward-pass-stores-is-contiguous.patch` | **Every gradient ggml stores is contiguous.** The backward of TRANSPOSE and PERMUTE hands its source a transposed or permuted view of its gradient (`ggml_compute_backward`), and `ggml_add_or_set` / `ggml_acc_or_set` / `ggml_sub_or_set` stored it as it came or accumulated into it, while every reader assumed rows: ACC (the backward of VIEW) reads its second source by rows (`GGML_ASSERT(nb10 == sizeof(float))` in the CPU kernel) and `ggml_acc_impl` asserts a contiguous first one, ADD and SUB read their first source by rows (`nb00`), the backward of CONCAT, SET and ACC views the gradient with explicit strides (`ggml_view_4d`), CPY and CONT reshape it, CONT asserts a contiguous one, SCALE and the NEG of `ggml_sub_or_set` contiguous rows -- each a `GGML_ASSERT`, at build or at compute time. A real model reached it as soon as the trainer trained K and V (2026-11-28): a llama GGUF with a fused `attn_qkv` weight, whose value heads are a view of the QKV product that the training-mode attention transposes. The three helpers now `ggml_cont` a non-contiguous gradient before they store or accumulate it; the values are the same, a contiguous gradient is not copied. Found by the review of 2026-11-28. **Guard:** `CApiTrainer.AModelWithAFusedQkvWeightTrainsItsProjections` (the generator's `tiny_model_spec::fused_qkv`; the query, key and value rows of every `attn_qkv` change; an abort without the patch) and `CApiTrainer.AGradientThatArrivesTransposedOrPermutedIsComputedRight` (twelve graphs from ggml ops, every gradient held to a finite difference of the loss; eight abort without the patch, at six assertions -- the two CONCATs share one, the two CONTs another; one of the CONTs is behind a PERMUTE of a 3-D tensor that keeps its first axis, the shape of attention's heads, whose gradient has contiguous rows and is not contiguous, which a 2-D graph cannot build --, four are controls, one of them upstream's subtracting branch of `ggml_sub_or_set`; every graph runs a second time with gradient accumulators on the parameters, as ggml-opt builds a training graph, so the in-place additions into them are held too -- TODO Tp5). Not filed upstream. **Drop-check on every bump:** read the three helpers in `ggml/src/ggml.c` -- once they (or the backward of TRANSPOSE and PERMUTE) make the gradient contiguous, drop the patch. |
| `0050-llama-a-training-step-that-fails-ends-the-epoch-with-its-reason.patch` | **A failed training step ends the epoch with its reason.** `ggml_opt_alloc` (`ggml/src/ggml-opt.cpp`) ignored a failed `ggml_backend_sched_alloc_graph`, so a step whose compute buffers did not fit in memory ended the process in the first kernel without a buffer (`GGML_ASSERT(buf != NULL ...)`), a failed output buffer was `GGML_ABORT("TODO: handle this error")`, `ggml_opt_build` ignored a failed allocation of the static buffers (the gradient accumulators and the AdamW moments, three times the trainable F32 weights -- for a real model the likelier one) and `ggml_graph_reset` asserted on the missing accumulators, a batch the memory could not take broke out of `opt_epoch_iter` and the epoch returned as if it had trained, and an encoder (no memory: `create_memory` returns none for BERT) was a null dereference at the first step. `ggml_opt_build` and `ggml_opt_alloc` return `bool` now (were `void`; ggml's own `ggml_opt_epoch` ignores it and still aborts, now at `GGML_ASSERT(opt_ctx->eval_ready)`), the new `ggml_opt_static_allocated()` tells which of the two failed, and each failure sets the `opt_error` of `patches/0044`, which `llama_opt_error()` reports and `train_engine.cpp` returns ("fine-tuning failed: not enough memory for the compute buffers of a training step of <n> tokens ...", "... for the gradients and the optimizer state of the trainable weights ...", "cannot train this model: it keeps no KV cache (an encoder)"); the evaluation part stops on them too. With static graphs `ggml_opt_alloc` refuses buffers `ggml_opt_init` could not allocate before it resets the accumulators of a period of several steps (which asserted on them), and the three static allocations go through `ggml_opt_alloc_ctx_tensors_all_or_none()` (external linkage, for the test): a backend whose buffers have a maximum size (Vulkan, Metal, OpenCL, SYCL) allocates a context in chunks, and a failure part way freed the chunks but left the tensors placed in them pointing there, which the next try skipped as allocated. Not covered: `ggml_opt_eval` drops the status of the compute (no CPU path returns a failing one: a work buffer that cannot be allocated throws `std::bad_alloc`, which the trainer catches -- and which left the buffer freed twice until `patches/0051`), and an allocation the kernel grants and cannot back (overcommit) kills the process later. Before the first step `train_engine.cpp` names a training graph `llama_opt_init` cannot reserve and a context it cannot create (`CApiTrainer.ATrainingGraphOrContextThatDoesNotFitInMemoryFailsTheRunByName`, no patch involved). The trainer's default -- the whole context one ubatch, so that K and V are trained -- needs memory in proportion to the context squared, which is where the first case is reached. Found by the review of 2026-11-28. **Guard:** `CApiTrainer.ATrainingStepThatDoesNotFitInMemoryFailsTheRun` (Linux: a model with a context of 12288, its 7.9 GB backward buffer under a 6 GB `RLIMIT_AS` in a death-test child; a SIGABRT without the patch), `CApiTrainer.AnOptimizerStateThatDoesNotFitInMemoryFailsTheRun` (Linux: a 168 MB F32 model under a limit with room for twice its size besides; `GGML_ASSERT(tensor->data)` without the patch) -- both skipped where the limit does not take, which a forked probe checks: qemu-user, which runs `test-cpp-linux-s390x`, accepts `setrlimit(RLIMIT_AS)` and ignores it; on Windows both run under a Job Object's limit on the committed memory (TODO WN5) -- and `CApiTrainer.AnEncoderIsRefusedAndTheProcessGoesOn` (the random BERT; a SIGSEGV without it); `CApiTrainer.StaticGraphsWhoseBuffersDoNotFitAreRefusedByGgmlOptAlloc` (Linux, ggml-opt alone: static graphs of a 32-million-value parameter whose state does not fit, periods 1 and 2; `GGML_ASSERT(tensor->data)` for period 2 without the early check) and `CApiTrainer.AStaticAllocationThatFailsPartWayLeavesNoTensorInAFreedBuffer` (a buffer type of 1 MB buffers whose second allocation fails; red without the reset). Not filed upstream. **Drop-check on every bump:** read `ggml_opt_build`, `ggml_opt_alloc` and `opt_epoch_iter` -- once a failed allocation and each failed step reach the caller, drop the patch and read upstream's way in `train_engine.cpp`. |
| `0051-ggml-cpu-a-work-buffer-that-cannot-be-allocated-is-not-freed-twice.patch` | **A CPU work buffer that cannot be allocated is not freed twice.** `ggml_backend_cpu_graph_compute` (`ggml/src/ggml-cpu/ggml-cpu.cpp`) grows its work buffer with `delete[] work_data; work_data = new uint8_t[size];` and then checks the pointer for NULL, which a plain `new[]` never returns: it throws `std::bad_alloc`, and the throw left `work_data` at the deleted buffer, which the next compute wrote into and `ggml_backend_cpu_free` deleted again (glibc "double free or corruption", the process ends). The trainer catches the exception and frees its context, so it reaches both. The buffer comes from a nothrow `new[]`, the pointer and the size are reset from its result and the `std::bad_alloc` callers catch is thrown afterwards (since 2026-12-05: the first form reset both before a plain `new[]`, and GCC 15 drops such stores -- `-fassume-sane-operators-new-delete`, its default -- so the defect stayed in every GCC 15 build; measured in Ubuntu 26.04, the image of GitHub's `ubuntu-latest` runner since 2026-11, where the guard died with "double free or corruption (!prev)"). Found by the review of 2026-11-28. **Guard:** `CApiTrainer.ACpuWorkBufferThatCannotBeAllocatedIsNotFreedTwice` (Linux: a Q8_0 matmul whose work buffer, 272 MB of quantized activations, does not fit under an address-space limit, the `std::bad_alloc` caught, a small graph computed and the backend freed; "double free or corruption" without the patch; skipped where the limit does not take -- an F16 matmul needs no work buffer at b12843, measured). Not filed upstream. **Drop-check on every bump:** read `ggml_backend_cpu_graph_compute` -- once a failed allocation of the work buffer no longer leaves `work_data` at the deleted one, drop the patch. |
| `0052-mtmd-helper-an-audio-clip-of-fewer-than-two-samples-is-refused.patch` | **A WAV of one sample is refused, not asserted on.** `mtmd_helper_bitmap_init` (`tools/mtmd/mtmd-helper.cpp`) refused a clip that decodes to no sample and took one of a single sample, on which `mtmd_tokenize` asserts (`GGML_ASSERT(buf.size() > sizeof(float))` in `tools/mtmd/mtmd.cpp`): a one-sample WAV in a chat request's `input_audio`, a raw multimodal prompt, a transcription or a TTS speaker reference ended the process -- at the request of any client of the embedded server. The helper refuses a clip of fewer than two samples as one it cannot read, which the paths answer as an invalid request. Found by the review round of 2026-11-29. **Guards:** `CApiAudio.AClipOfOneSampleIsRefusedAndTheModelGoesOn` (chat and raw) and `CApiQwen3TtsClone.AReferenceClipOfOneSampleIsTheCallersMistakeAndTheModelGoesOn`, aborts of the test process without the patch. Refreshed at the b13186 bump (#33985, b13184: the sinc resampler's id marking sits next to the check; only context). Not filed upstream. Since b13243 (#34578) `mtmd_tokenize` returns an error for such a clip instead of asserting: without the patch the request fails as "Failed to tokenize prompt", a server error (500); the patch keeps it the caller's (400). **Drop-check on every bump:** read the audio branch of `mtmd_helper_bitmap_init_impl` and the audio check of `mtmd_tokenize` -- once a clip of one sample is refused as the caller's, drop the patch. |
| `0053-server-an-embedded-server-leaves-the-hosts-backend-alone-when-it-stops.patch` | **Stopping an embedded server leaves the host's backend alone.** Both role functions of `tools/server/server.cpp` end with a `clean_up` that calls `llama_backend_free()`, which frees ggml's quantization tables (`ggml_quantize_free`: the IQ1/IQ2/IQ3 grids). In a JVM the backend is the host's: a classic or router `NativeServer` stopped while an IQ2 quantization ran took the grids from under it (SIGSEGV in `iq2_find_best_neighbour_cached`). The embedded server (`g_llama_server_embedded`, `patches/0006`) no longer frees it, as it leaves `common_log` alone. Applies after `0006` and `0046`. Found by the review round of 2026-11-29. **Guard:** `CApiServer.StoppingAnEmbeddedServerLeavesAQuantizationOnAnotherThreadRunning` (six router starts and stops, then six of a server that runs its own model, while another thread quantizes to IQ2_XXS; a SIGSEGV without the router's hunk, an abort without the instance's -- measured 2026-12-07, TODO AB10). Refreshed at b13091 (#33901), only context. Not filed upstream (upstream's server is a process of its own). **Drop-check on every bump:** read the two `clean_up` lambdas -- once they no longer free the backend, drop the patch. |
| `0054-server-a-multimodal-prompt-that-ends-with-its-media-is-refused.patch` | **A multimodal prompt that ends with its media is refused, not asserted on.** A slot whose prompt ends with an image or a clip has no text token to take the logits from, and `update_slots` (`tools/server/server-context.cpp`) asserted on the empty batch (`GGML_ASSERT(batch.size() > 0)`). A chat template that renders nothing after the last message ends such a prompt with the media marker, so a chat request to a `NativeServer` ended the process at the request of any HTTP client. The engine refuses it before it posts a task (`configure_multimodal_task_impl`); this patch refuses it when a slot starts it (`ERROR_TYPE_INVALID_REQUEST`, answered 400), for the server's own routes. **Not refused** is an embedding input the server takes whole into one batch, media and text alike (`add_prompt_mixed()`: a context without memory, or without causal attention and without last-token pooling; `jllama_context::embeds_media_in_one_batch` is the engine's reading of it): until 2026-12-24 the patch refused every such prompt where it was tokenized (`process_mtmd_prompt`, `tokenize_chat_prompt`), so a model without causal attention could not embed an image alone, and the decision code, which tokenizes media before it appends the text, needed a `media_may_end` parameter, which is gone. Found by the audit of the night review round (2026-11-29, MM9), the over-refusal by the retrospective of the b13673 bump. **Guards:** `CApiVisionTemplateServer.AnHttpChatPromptThatEndsWithItsMediaIsRefusedAndTheServerGoesOn` (an abort of the test process without the patch), `CApiVisionTemplateServer.AModelWithoutCausalAttentionEmbedsAnImageAlone` (engine and `/v1/embeddings`; red with the old form) and `CApiSystemOne.AnLfm2D1OmniDecisionTakesAnImage`. Not filed upstream. **Drop-check on every bump:** read the `GGML_ASSERT(batch.size() > 0)` of `update_slots` -- once a prompt ending with media is refused or evaluated without the assertion, drop the patch. |
| `0055-ggml-opt-the-gradient-accumulators-of-a-graph-built-per-step-are-zeroed-every-period.patch` | **Every optimizer step of a fine-tuning run uses the gradients of its own period only.** llama's training builds a new graph for every step (`ggml_opt_prepare_alloc` in `opt_epoch_iter`), and `ggml_opt_build` keeps such a graph's gradients in accumulators also over a period of one step (`accumulate` is false only for static graphs of period 1), while `ggml_opt_alloc` zeroed them in the first build only -- its reset before the build is for static graphs of several steps, and for a graph built per step it reset the previous graph, which `ggml_opt_eval` had dropped. Every later step added its gradient to the sum of all before: the n-th SGD step moved the weights n times as far (measured: W 10 -> 9, 7, 4, 0, -5, -11 for a constant gradient of 1; period 2: 10, 8, 8, 4, 4, -2); AdamW's normalized steps hid it partly, and every trainer test only checked that the weights changed. The accumulators of a graph built per step are zeroed after the build at the start of every period now (TODO Tp1). **Guard:** `CApiTrainer.EveryOptimizerStepUsesTheGradientsOfItsOwnPeriodOnly` (ggml-opt driven as `opt_epoch_iter` drives it, periods 1 and 2: every optimizer step moves W by the same amount; the growing steps without the patch). Not filed upstream. **Drop-check on every bump:** read `ggml_opt_alloc` -- once the accumulators of a graph built per step are zeroed at the start of each period, drop the patch. |
| `0056-ggml-the-gradient-of-a-view-of-a-strided-tensor-lands-on-its-own-elements.patch` | **The gradient of a view of a tensor that is not contiguous lands on that tensor's own elements.** The backward of VIEW (`ggml_compute_backward`, `ggml/src/ggml.c`) accumulated the view's gradient into its source's at the view's offset and strides (an ACC), which address the source's memory, while the source's gradient is contiguous in the source's shape (`patches/0049`): for a source that is itself a strided view, a TRANSPOSE or a PERMUTE the gradient landed on other elements, or reached past the gradient's end, on which the CPU kernel of ACC asserts and the process ends. A NoPE layer over a fused `attn_qkv` weight views its query heads out of the strided view of the QKV product. For an F32 source that is not contiguous the backward now accumulates in a zeroed tensor laid out like the memory the source spans and reads the source's elements out of it with the source's own strides; a contiguous source, and one of another type (which ACC refuses anyway), keep upstream's path. Found by the night review round (TODO Tp2). **Guard:** `CApiTrainer.AViewOfATensorThatIsNotContiguousGetsTheGradientOfItsOwnElements` (five graphs held to a finite difference of the loss; measured without the patch one at a time: three end the process at the ACC assertion, one computes 6 of 24 values wrong, the fifth is the control). Not filed upstream. **Drop-check on every bump:** read the `GGML_OP_VIEW` case of `ggml_compute_backward` -- once it maps the view onto the layout of a source that is not contiguous, drop the patch. |
| `0057-server-a-stop-cancels-the-stream-sessions-before-it-waits-for-their-workers.patch` | **Stopping a server does not wait for a resumable stream whose client left.** A streamed response with an `X-Conversation-Id` header (the WebUI sends one) is teed into a stream session (`tools/server/server-stream.cpp`), and when its client leaves, the HTTP worker drains the rest of the generation into the session (`server_res_spipe::on_complete`) until the generation ends or the session is cancelled. `stream_session_manager::stop_gc()` finalized the live sessions without cancelling them, and the HTTP server's stop waits for its workers: a classic `NativeServer` waited for ever (its generation ends with the task queue), an attached one until the model's generation ended -- without a limit for a request without a token limit under context shift. `stop_gc()` now cancels every live session before it finalizes it, and the attached server's shutdown handler (`patches/0007`) stops the session manager before the HTTP server; the classic server's `clean_up()` stops it first already. Applies after `0007`, whose handler it changes. Found by the night review round (TODO P2). **Guard:** `CApiServer.AStopDoesNotWaitForAResumableStreamWhoseClientLeft` (a streamed `/completion` with the header, the client gone after its first chunk, then the stop -- classic and attached, each in a child process with a deadline; both waited more than 20 s without the patch). Not filed upstream. **Drop-check on every bump:** read `stream_session_manager::stop_gc()` -- once it cancels the sessions it takes, drop the `server-stream.cpp` hunks; the attach hunk goes with `patches/0007`. |
| `0058-cpp-httplib-the-read-of-a-request-ends-when-the-server-stops.patch` | **Stopping a server does not wait for a client that sent half a request.** cpp-httplib serves each connection on a worker of its thread pool (`KeepAliveConnection::serve_on`, `vendor/cpp-httplib/httplib.cpp`) and reads the request with the server's read timeout -- llama-server's `--timeout`, 3600 s by default --, while its `stop()` closes only the listening socket and llama-server's HTTP stop joins the workers: a client that sent the start of a request header, or half a body, and then nothing held the stop of a classic or attached `NativeServer` for the read timeout (measured with a thread dump: the worker in `poll()` with 3600000 ms under `read_headers()`). The server's streams now get the read interrupt the library's client already uses (`Stream::set_read_interrupt`, 100 ms slices), set to the listening socket being gone, so such a read ends within 100 ms of a stop. **Moved at the b13791 bump** (b13763, cpp-httplib 0.73.0): every connection, plain or TLS, is served through `serve_on()` now, and nobody calls `detail::process_server_socket()` and `process_server_socket_ssl()` any more, where the patch sat until b13762 -- it still applied and did nothing (both guards red, the stop past 20 s). 0.73.0 also turns keep-alive parking on by default; llama-server's task queue names no thread count (`TaskQueue::max_threads()` 0), which keeps it off there, and `serve_on()` is the parked connections' path too. Found by the night review round (TODO N2). **Guards** (POSIX, each scenario in a child process with a deadline): `CApiServer.AStopDoesNotWaitForAClientThatSentHalfAHeader` (classic and attached) and `CApiServer.AStopOfAServerBehindTlsDoesNotWaitForAClientThatSentHalfABody` (a certificate from the `openssl` command, skipped without it); each waited more than 20 s without its hunk. `CApiServer.AStopOfAServerBehindTlsDoesNotWaitForAClientThatNeverSendsItsClientHello` holds the same for a client that never starts the handshake, which cpp-httplib 0.68.0 (b12841) handles itself (coverage). Not filed upstream. **Drop-check on every bump:** read `serve_on()` and who calls it -- once a server read observes the stop, drop the patch; when connections are served elsewhere, move it there (only the guards see that it does nothing). |
| `0059-common-the-grammar-keeps-the-first-character-of-a-generation-prompt.patch` | **A chat answer held to a format works for a SentencePiece vocabulary that joins its space prefix with the first character of the generation prompt.** `common_sampler_init()` (`common/sampling.cpp`) feeds the template's generation prompt to an output-format or tool-call grammar, whose root starts with that prompt, and skips a first token whose piece starts with a space the prompt does not ("some tokenizers will add a space before the first special token"). A Llama vocabulary tokenizes `<|im_start|>assistant\n` -- llama.cpp's chatml fallback for a model without a template of its own -- starting with the piece ` <`, so the skip took the `<` with the space, the grammar was fed `|im_start|>assistant\n` and refused it: every chat request with a `response_format`, a `json_schema`, a server `--json-schema` or a required tool call failed with "Failed to initialize samplers" (measured with CI's AMD-Llama-135m draft model at b12853). The grammar is fed the token whose piece is the rest of the first piece, found by a search of the vocabulary in this case only; a vocabulary without such a token is left as it was. The search costs one `common_token_to_piece` per token up to the match, once per sampler (a request): measured 2026-12-18 on a generated SentencePiece vocabulary of 256,364 pieces, 5.3 ms for a scan that finds nothing (20 ns a token, 0.7 ms for 32,000; one core of a 2.1 GHz Xeon), against a request's prompt evaluation -- not cached. Found while writing the Java test of b12853's `--json-schema` for chat answers. **Guard:** `CApiStructuredSentencePiece.ASchemaHoldsTheChatAnswerOfAVocabularyThatJoinsTheSpacePrefixWithACharacter` (the generator's SentencePiece vocabulary with byte pieces and the extra piece ` <`, `tiny_model_spec::extra_pieces`; red without the patch) and `ServerJsonSchemaIntegrationTest` over JNI with the draft model. Not filed upstream. **Drop-check on every bump:** read the generation-prompt prefill of `common_sampler_init()` -- once a first piece that joins the space prefix with prompt text no longer drops that text, drop the patch. |
| `0060-cpp-httplib-a-request-in-flight-sees-its-connection-closed-when-the-server-stops.patch` | **Stopping an attached `NativeServer` does not wait for a request whose client still waits for its generation.** A handler waits for its result in `server_response_reader`, polling the request's `should_stop`, which `server-http.cpp` builds from cpp-httplib's `Request::is_connection_closed` (the client's socket); the HTTP stop joins the workers. A blocking request with context shift and no token limit therefore held the stop for as long as the generation ran. Upstream #33404 (b12900) ends it for a server running its own model by terminating its result queue; an attached server's model keeps running (the queue is the caller's), so the stop of an attached server waited for ever (measured). `is_connection_closed` (`Server::process_request`, `vendor/cpp-httplib/httplib.cpp`) now also answers true once the server stops (`is_stopping()`): the handler stops waiting, its reader cancels the task, the worker returns. **Guard:** `CApiServer.AStopEndsARequestWhoseClientStillWaitsForItsGeneration` (streamed and blocking, classic and attached, child processes with a deadline; the attached blocking case red without the patch). Applies after `0058` (same file). Not filed upstream. **Drop-check on every bump:** read the `is_connection_closed` lambda of `Server::process_request()` -- once it observes the server's stop, drop the patch. |
| `0063-mtmd-the-stacked-audio-frames-are-padded-by-division.patch` | **A Whisper-style audio encoder with a stack factor gives the reference's count and does not end the process.** `build_stack()` (`tools/mtmd/mtmd-graph.cpp`) pads the encoder frames to whole groups of `stack_factor` with `GGML_PAD`, which rounds by bit mask and is right only for a power of two: Ultravox v0.5 (CI's audio pair, Whisper 1280 wide, stack 8, a stride of 10240) kept 187 rows of a 30 s chunk (`GGML_PAD` rounded 1920000 to 1921024, no multiple of the stride, and 1921024 / 10240 = 187) and dropped the last 80 ms. Up to b13012 the count agreed (187); b13013 (#33377) counts as Python's `StackAudioFrames` does, `(3000 + 1) / 2` = 1500 encoder frames padded to 1504, 188 tokens, so every audio request to the real pair ended the process ("Invalid number of output tokens", measured with CI's Ultravox pair and `sample.wav`). The padded length is computed by division (GGML_PAD's value for a power of two): 188 rows. Voxtral Realtime, the other caller with a stride that is no power of two, feeds whole groups. **Guard:** `CApiAudio.AStackOfAnyStrideGivesTheReferencesCount` (188 for an encoder 40 and one 16 wide stacking 8, 375 stacking 4; an abort without the patch since b13013) and `AudioInputIntegrationTest` over CI's pair. Not filed upstream. **Drop-check on every bump:** read `build_stack()` -- once it pads without `GGML_PAD`, drop the patch. |
| `0064-common-every-parse-replaces-the-default-dry-sequence-breakers.patch` | **Every argv parse replaces llama.cpp's default DRY sequence breakers.** `--dry-sequence-breaker` clears the defaults (`\n`, `:`, `"`, `*`) at its first occurrence, and upstream remembered that in a `static` of the handler (`common/arg.cpp`): only the first parse of the process cleared them, so every later model load or server start with breakers of its own kept the defaults in front of them. The state is a field of the parse's parameters now (`common_params_sampling::dry_sequence_breakers_set`, `common/common.h`). Found by the review round of 2026-11-29 (TODO Jc2). **Guard:** `DrySequenceBreakers.EveryParseReplacesTheDefaultsWithTheBreakersItNames` in `test_model_flags.cpp` (three rounds of parses; the second and every later round kept the defaults without the patch). `ModelParameters.setDrySequenceBreaker` adds an option per call since the same day (TODO Jc3). Not filed upstream. **Drop-check on every bump:** read the `--dry-sequence-breaker` handler -- once it keeps no state in a `static`, drop the patch. |
| `0065-common-a-json-call-format-makes-one-call-without-parallel-tool-calls.patch` | **`parallel_tool_calls: false` holds for a JSON call between per-call tags.** llama.cpp's automatic parser builds the grammar of a JSON tool call between per-call tags without a section around the calls (Hermes 2 Pro, Qwen2.5, every template of that shape; `build_tool_parser_json_native()` in `common/chat-auto-parser-generator.cpp`) as `one_or_more` of the tagged call, whatever `parallel_tool_calls` says, while upstream's `docs/function-calling.md` has parallel calls off unless a request turns them on: CI's Qwen2.5-1.5B answered `tool_choice` `required` over two tools with `parallel_tool_calls` false with a call to each (2026-12-06). Without parallel calls the grammar admits one tagged call; with them (the template's default when the request does not say) nothing changes. Found while fixing the first full Java run with the tool model (`ToolCallingIntegrationTest`). **Guard:** `CApiChatTokens.AJsonCallFormatMakesOneCallWithoutParallelToolCalls` (a Hermes-style template, a logit bias on `<` that makes the random model open another call wherever the grammar lets it, the end of generation a control token: one call without parallel calls, more with them; two calls and `length` without the patch, measured by relinking `jllama_test` against the unpatched object). Not filed upstream. **Drop-check on every bump:** read `build_tool_parser_json_native()` -- once the per-call branch repeats the call only with `parallel_tool_calls`, drop the patch. Not covered: under `required` (and a named choice) the grammar of every automatic format admits text before the call, which a small model can write until its token limit (TODO.md). |
| `0066-common-a-windows-device-name-is-no-valid-file-name.patch` | **A Windows device name is no valid file name.** `fs_validate_filename()` (`common/common.cpp`) refuses on every platform what Windows changes in a name (a leading or trailing space, a trailing dot), so that a name means the same file everywhere, and let the names Windows reads as devices through: `CON`, `PRN`, `AUX`, `NUL`, `COM0`-`COM9`, `LPT0`-`LPT9` (and their superscript digits), `CONIN$`, `CONOUT$`, also with an extension. A slot file `NUL.bin` (the server's slots route, `jllama_slot_action`, `LlamaModel.saveSlot`) opened the null device on Windows -- the save reported success and wrote no file -- and `con` wrote to the console. Such a component is refused now, every component of a path that may have subdirectories. Found by the review round of 2026-11-29 (TODO L8). **Guard:** `FsValidateFilename.AWindowsDeviceNameIsRefusedOnEveryPlatform` (`test_utils.cpp`) and the device names of `CApiSlotFiles.ASlotFileIsNamedInsideTheSlotSaveDirectory`, both red without the patch on every platform. Not filed upstream. **Drop-check on every bump:** read `fs_validate_filename()` -- once it refuses a device name, drop the patch. |
| `0067-llama-hyperparameters-out-of-range-fail-the-load.patch` | **Hyperparameters out of range fail the load, not the process.** `load_hparams()` (`src/llama-model.cpp`) checked the block count (1 to `LLAMA_MAX_LAYERS`), the MTP layers, the classifier activation, the WavTokenizer layer counts and the expert counts with `GGML_ASSERT`: a GGUF the caller names, or one `--override-kv` away from it (`llama.block_count=int:0`, `llama.expert_count=int:4` for a dense model), ended the process. Each check throws `std::runtime_error` naming the key, which the load reports as "error loading model hyperparameters: ...". **Guard:** `CApiLoadErrors.HyperparametersOutOfRangeFailTheLoadAndTheProcessGoesOn` (six overrides of the generator's llama model, each refused by its key, then the model loads; an abort without the patch). Since b13444 (#35028) upstream throws for an invalid expert count itself; the patch keeps its refusal by key there (refreshed at b13445) and still covers the rest. Not filed upstream. **Drop-check on every bump:** read the block after `LLM_KV_BLOCK_COUNT` in `load_hparams()` -- once it throws instead of asserting, drop the patch. |
| `0068-server-a-slot-file-is-written-under-a-name-of-its-own-and-renamed.patch` | **A slot save that fails part way leaves the file that was there.** `SLOT_SAVE` (`tools/server/server-context.cpp`) wrote the state with `llama_state_seq_save_file` ("wb") and appended the checkpoints, the draft state and `0021`'s LoRA section to the file of the requested name: "wb" emptied a good file first, and a save cut by a full disk left a cut file -- one cut after its state reads as a whole file of upstream's format, without checkpoints and without a LoRA section ("computed under no adapters"), so a server without the adapter reused a state computed at scale 1 (TODO L1). The sections go to `.slot-save-<stamp>-<n>.part` in the same directory, removed when a section fails and renamed over the target once all are written. Applies after `0021`, `0025` (same function). **Guard:** `CApiSlotFiles.ASlotSaveTheFileSystemCutsShortKeepsTheFileThatWasThere` (POSIX: the sliding-window generator model under `RLIMIT_FSIZE` just below its file's size and at half of it; the old file kept, no other file left; red without the patch). Not filed upstream. **Drop-check on every bump:** read `SLOT_SAVE` -- once it writes to a temporary file and renames it, drop the patch. |
| `0069-llama-a-ubatch-too-small-for-a-drafts-rollback-fails-the-context.patch` | **A ubatch too small for a draft's rollback fails the load, not the process.** A model that rolls its recurrent state back for a rejected draft (`llm_arch_supports_rs_rollback`: Qwen3.5 and its MoE, Inkling 2, ...; speculative decoding with MTP, EAGLE-3 or the DFlash family, which ask for `n_rs_seq` = the draft length) keeps the last `n_rs_seq + 1` tokens of a sequence in one ubatch, and `split_equal()` (`src/llama-batch.cpp`) asserts `n_ubatch > n_rs_seq + 1`: `-ub 4` with the default draft of three tokens, `-b 4`, a draft of 8 with `-ub 8`, or a long draft in a small context (the batch is capped at the context) ended the process at the first decode. `llama_context`'s constructor refuses such a context once it has the ubatch ("n_ubatch (4) must be larger than the draft length + 1 (4) ..."), the load fails, and the engine names that reason (`CONTEXT_ERROR_MARKER` in `jllama_engine.cpp`, next to the loader's). **Guard:** `CApiQwen35.AUbatchTooSmallForTheDraftsRollbackFailsTheLoadAndTheProcessGoesOn` (four sizes refused naming `n_ubatch`, then `-ub 8` loads and drafts) and `CApiInkling2.ADFlashDraftWithAUbatchTooSmallForTheRollbackFailsTheLoad`, each red without the patch (the model loaded). Not filed upstream. **Drop-check on every bump:** read the `n_ubatch` lines of `llama_context`'s constructor and `split_equal()` -- once a ubatch that cannot hold the rollback is refused or split another way, drop the patch. |
| `0070-ggml-rpc-the-clients-handshake-has-a-deadline.patch` | **An RPC server that accepts and never answers fails its registration, not the process's other loads.** `rpc_dispatcher::start()` waited for the answer to its HELLO with a blocking `recv()` and no deadline, under `get_dispatcher()`'s lock (and `ggml_backend_rpc_add_server()`'s): a hung `rpc-server`, or another program on the port, held the registering load for ever, and with it every later registration and dispatcher lookup of the process. The client now sets a receive timeout on the socket for the handshake (`socket_t::set_recv_timeout`, `GGML_RPC_HELLO_TIMEOUT_MS`, default 10000, 0 for no bound) and lifts it before the first command, whose answer may take as long as the server computes; a handshake that times out fails like an unreachable server. The connect itself is not bounded (an address that drops the SYN waits for the kernel's timeout). With it, `rpc_support.hpp` registers outside its registry mutex (TODO R2). **Guard:** `CApiRpc.AnRpcServerThatNeverAnswersFailsTheLoadInTimeAndHoldsNoOtherLoad` (POSIX, a child process: a listener that accepts and stays silent, the load with `--rpc` to it refused after 6 s naming the endpoint while another load completes; the load never returned without the patch, the watchdog ended the child). Not filed upstream. **Drop-check on every bump:** read `rpc_dispatcher::start()` -- once the HELLO exchange has a deadline of its own, drop the patch. |
| `0071-server-a-model-that-cannot-be-loaded-again-after-sleeping-keeps-the-server-asleep.patch` | **A model that cannot be loaded again after sleeping keeps the server asleep, not the process down.** With `--sleep-idle-seconds` the server frees its model when idle and loads it again for the next request, and `handle_sleeping_state` ended the process when that load failed (`GGML_ABORT "failed to reload model after sleeping"`): a model file moved while the model slept took the JVM down with the next HTTP request to an attached or classic `NativeServer` (the engine's own entry points check the files before they wake, TODO E1). The callback now frees what the failed load left and calls `server_queue::fail_wake()`; the queue stays in the sleeping state and refuses the callers waiting in `wait_until_no_sleep()` with `std::runtime_error` ("the model could not be loaded again after sleeping"), which a route answers as 500, and the next request tries the wake again. A caller still waiting when the queue terminates is refused too (it waited for ever before). **Guard:** `CApiSleep.AnHttpRequestThatCannotWakeTheModelIsAServerErrorAndTheModelAnswersWhenItIsBack` (an attached server over the random model with `--sleep-idle-seconds 1`, the file moved while it sleeps: two requests are 500, then the file is back and the answer is the one before the sleep), an abort of the test process without the patch. Not filed upstream. **Drop-check on every bump:** read `handle_sleeping_state()` and the sleep branch of `server_queue::start_loop()` -- once a failed reload no longer aborts, drop the patch and keep the test. |
| `0072-server-a-batch-of-tasks-is-answered-and-cancelled-in-linear-time.patch` | **A batch of tasks is answered and cancelled in time in proportion to its size.** A request over many inputs (embeddings, rerank) is a batch of tasks, and two places of upstream's queues (`tools/server/server-queue.cpp`) were quadratic in its size: `server_response::send()` looked for a result's task by walking the whole set of waiting tasks, and `server_response_reader::stop()` -- an interrupt (`jllama_model_interrupt`), a client that left -- posts one cancel task per task, each of which `server_queue::post()` removed with a pass over the task queue that moved every task after it (4096 cancels against 4096 pending tasks 2.4 s, 8192 9.9 s, under the queue's mutex, which the server loop waits for; on the Windows runners an interrupted batch of 4096 inputs returned 2.2-3.7 s after the interrupt, on Linux 0.13 s). `send()` looks the task up, `post()` removes the targets of its cancel tasks in one pass (`cleanup_pending_tasks`), `remove_waiting_task_ids()` drops the pending results of the tasks it removes, and `stop()` no longer does that per task. Found while making `CApiInterrupt.AnInterruptEndsABatchWhoseResultsKeepComing` count instead of time. **Guards** (`test_server.cpp`): `ServerQueue.CancellingABatchTakesTimeInProportionToItsSize` and `ServerResponse.SendingTheResultsOfABatchTakesTimeInProportionToItsSize` (the ratio of the thread's CPU times of two sizes, each the shortest of five runs, against a bound between linear and quadratic; a quarter apart, the first form measured 15.8 and 16.9 before and up to 11 after, which a bound of 8 did not hold under `ctest -j4`, and timed by the wall clock 1024 and 8192 cancels once took 41.9 times as long with the patch, past a bound of 40 -- the thread was preempted -- so they are timed by the thread's CPU time and 16 times apart since 2026-12-08), `ServerResponse.LeavingTheWaitingListDropsTheResultsThatAlreadyArrived` (red before: the batched removal kept a stale result, which `stop()` cleaned per task). Not filed upstream. **Drop-check on every bump:** read `send()`, `post(std::vector<server_task> &&)` and `stop()` -- once `send()` looks the task up and a batch of cancels is removed in one pass, drop the patch and keep the tests. |
| `0073-common-the-counts-of-a-lookup-cache-saturate.patch` | **The counts of a lookup cache saturate instead of wrapping.** The n-gram lookup cache of `--spec-type ngram-cache` counts in an `int32_t` how often a token followed an n-gram; when a model is freed, its run's counts are added to the dynamic cache (`-lcd`) and the cache is saved, and a count at `INT32_MAX` wrapped to a negative sum, on which `common_ngram_cache_save()` asserts (`GGML_ASSERT(count > 0)`): the process ended at the model's free. `common_ngram_cache_merge()` and `common_ngram_cache_update()` (`common/ngram-cache.cpp`, also touched by `0038` and `0039`) saturate at `INT32_MAX`. Since 2026-12-07 the draft (`try_draft`) computes the counts, their products and their sum in `int64_t`: `count * 100 * static count` overflowed an `int` -- for a saturated count, and upstream already for a primary count of 1000 next to a static count of 30000 -- which UndefinedBehaviorSanitizer reported in the guard below. Since 2026-12-08 the overload that drafts from the static cache alone does too (a hundred times a static count of 30 million overflowed its `int`), and the one over the primary caches compares `count * 100 * static count` in 128 bits of two 64-bit halves: a saturated count next to a static count of 43 million is past 2^63 (the review of 2026-12-08). Found by the review round of 2026-11-29 (TODO M7). **Guard:** `CApiNgramCache.ADynamicCacheWhoseCountsAreAtTheLimitIsSavedAgain` (a death-test child: a run saves its cache, every count set to `INT32_MAX`, the same run frees the model again; an abort without the patch, and under UndefinedBehaviorSanitizer without the `try_draft` hunk) and `CApiNgramCache.TheDraftTakesTheMostFrequentContinuationAtAnyCount` (static counts of 30 million and up through either overload, a saturated dynamic count next to static counts of 43 million and `INT32_MAX`: the most frequent continuation is drafted; at `-O3` the wrapped products drafted none, red against the 64-bit form). Not filed upstream. **Drop-check on every bump:** read `common_ngram_cache_merge()`, `common_ngram_cache_update()` and both `try_draft` overloads -- once no count wraps and no comparison of counts overflows, drop the patch. |
| `0074-llama-fine-tuning-leaves-the-models-context-length-as-it-was.patch` | **A fine-tuned model keeps its context length.** `llama_context::opt_init` (`src/llama-context.cpp`) wrote the training window -- `llama_opt_params::n_ctx_train`, or the context's size for 0, which the trainer passes -- into the model's `hparams.n_ctx_train`, and the saver writes that as `<arch>.context_length`: the generator's 128-position model came out at 256 (the trainer rounds the context up to a multiple of 256), a model of 32768 positions fine-tuned in a window of 512 would have claimed 512. The window lives in the context now (`opt_n_ctx`), which `opt_epoch_iter` reads; the model's hparams stay as loaded. Found by the review of 2026-11-29 (TODO T3). **Guard:** `CApi.FinetuneKeepsTheModelsContextLength` (contexts 64 and 0, the output's `llama.context_length` 128; 256 without the patch). Not filed upstream. **Drop-check on every bump:** read `opt_init` -- once it no longer writes the model's `n_ctx_train`, drop the patch. |
| `0075-server-an-embedded-server-reports-when-it-listens.patch` | **A start of the embedded server waits until it listens, and a server that cannot bind fails its start.** `llama_server()` and `llama_server_attach()` bind their HTTP port inside the role function and return 1 when that fails; a host that starts them on a thread of its own cannot tell a server that listens from one that never will. `jllama_server_start` returned OK for a server whose port another program held, the server ended a moment later, and `NativeServer`'s next start was refused as "another NativeServer is already running" (TODO N4). The patch adds `llama_server_set_listening_callback()` (declared in `native_server_bridge.h`), called with the listening addresses after `ctx_http.start()` succeeds in the router, the instance (which listens before it downloads and loads) and the attach of `0007`; `native_server_engine.cpp` waits for it or for the role function's return and throws with the address. The router and the attach report it after they set their ready flag, and the callback runs outside the patch's lock (since 2026-12-07: reported before the flag, a request right after the start was answered 503 "Loading model" -- seen once in a full ctest run under load; `CApiServer.ARouterAndAnAttachedServerAreReadyWhenTheirStartReturns`, an engine hook holding the server's thread in the callback, red with the old order). Applies after `0057` (same file). **Guard:** `CApiServer.AServerThatCannotListenFailsItsStartAndTheNextOneStarts` (a router on a port another socket listens on: `JLLAMA_STATUS_ERROR` naming `127.0.0.1:<port>`, then a start on a free port succeeds; red without the patch, the start returned OK) and `NativeServerTakenPortTest` over JNI. **Refreshed at the b13085 bump** (#33835 rewrote the comment of the download block the report precedes); the `+` lines are unchanged. Not filed upstream. **Drop-check on every bump:** read the `ctx_http.start()` calls of `tools/server/server.cpp` -- once upstream reports the listening addresses to an embedding caller, drop the patch. |
| `0076-common-block-drafts-fit-the-draft-batch.patch` | **Block drafts fit the draft batch.** DFlash, DFlash2, DSpark and LiliCorr (`common/speculative.cpp`) put one block per drafting sequence into one decode of the draft context -- the drafter's length + 1 tokens each, whatever the sequence's own limit (`common_speculative_draft_params::n_max`, which `0033` lowers to a slot's share of the server's batch; the generic code truncates the result only afterwards) or the room of the draft batch (`llama_n_batch(ctx_dft)`): `-np 2 -b 5 -ub 5` with two requests ended the process (`GGML_ABORT "failed to add token"` in `common_batch::get_sub_batch`), and a draft ubatch smaller than a block (`--spec-draft-n-ubatch 2`) had every non-causal decode refused (since b12982), so nothing drafted. Each block is cut to its sequence's limit and to the room of one decode (the batch, and without causal attention the ubatch); a block that does not fit next to the ones before it waits, and the sequence that goes first rotates per round. LiliCorr's block is never cut, only deferred. Found by the review round of 2026-11-29 (TODO B3). **Guards:** `CApiInkling2.TwoSlotsDraftingBlocksIntoASmallBatchAnswerAsEachAlone` (the generated DSpark and DFlash2 drafts, two slots at once on `-b 5`: both answer as alone and the drafts run; an abort without the patch) and `CApiInkling2.ADraftWhoseUbatchIsSmallerThanABlockDraftsWhatFits` (nothing drafted without it). Not filed upstream. **Drop-check on every bump:** read the `draft()` methods of the DFlash family -- once a block honours `dp.n_max` and the room of the draft batch, drop the patch. |
| `0077-ggml-rpc-a-cached-tensor-is-read-by-its-hash-and-its-utf8-path.patch` | **An RPC server's tensor cache holds whole tensors under any directory.** A server with a cache directory (`rpc-server -c`, `jllama_rpc_server_serve`'s `cache_dir`, `RpcServer`'s `cacheDir`) saves every weight above 10 MB a client sends into a file named by its FNV hash (`ggml/src/ggml-rpc/ggml-rpc.cpp`), and a later `SET_TENSOR_HASH` set the tensor from that file without checking its contents: a file a full disk or a stop cut short (the write was not checked) set the first part of the tensor, left the rest, and told the client the tensor was set -- the model answered with weights that were not its own. And the path was built from the narrow `cache_dir`, which Windows reads in the active code page (TODO W1). A file whose contents are not its hash is a miss now and is removed, a tensor is written to a `.part` file renamed after a checked write, and both paths go through `std::filesystem::u8path()`. **Guard:** `CApiRpc.ACachedTensorWhoseFileWasCutIsSentAgain` (three feed-forward matrices of 11.5 MB over RPC into a cache under a directory outside ASCII: the cached load answers as the first, and after every file was cut in half too; other probabilities without the patch). Not filed upstream. **Drop-check on every bump:** read `rpc_server::get_cached_file()` and the cache branch of `rpc_server::set_tensor()` -- once the file is checked and written whole and the path is UTF-8, drop the patch. |
| `0078-common-an-allof-merges-its-strings-and-arrays-and-refuses-a-contradiction.patch` | **A JSON schema's `allOf` is held to its parts.** The converter (`common/json-schema-to-grammar.cpp`, `_visit_all_of`) merged an `allOf` only when every part was a number and fell back to the grammar of an empty object otherwise: a string of two to five characters, two arrays, two booleans, a string and an integer, two enums without a common value and two different consts all became `"{" space "}"` (measured). The parts of one type are merged (string lengths with at most one pattern or format, array item counts with at most one items schema, booleans and nulls); a const is an enum of one value, the values every value part names are kept when every other part admits them (type, an integer's range), and an anyOf that admits more than its values restricts nothing. An `allOf` whose parts have no value in common is refused by name (`std::invalid_argument`, an invalid request on the request paths); two patterns, two formats or two items schemas are refused as unsupported (TODO M2). **Guard:** `CApiStatic.AnAllOfMergesItsStringAndArrayPartsAndRefusesAContradiction` (red without the patch). Not filed upstream. **Drop-check on every bump:** read `_visit_all_of` -- once it merges strings and arrays and refuses parts of different types, drop the patch. |
| `0079-server-a-stop-during-the-models-download-ends-the-download.patch` | **A stop during the model's download ends the download.** A single-model server listens before it downloads (`--model-url`, `-hf`) and loads its model (b12637), and installs its shutdown handler only after the load, so `NativeServer.stop()` / `jllama_server_stop()` during a download waited for the whole file (TODO N3). upstream's downloader asks its progress callback whether to go on (`common_download_callback::is_cancelled`), and `server_download_progress` has a `should_stop` the instance did not set; `server_run_instance()` sets it now, and its shutdown handler sets the flag it reads (until b13090 the patch installed a handler of its own for the download, since upstream installed its handler after the load; #33901, b13091, installs it before the download): the download ends at its next progress report, `/models/sse` reports it failed, the server ends and writes no model file. A stop that comes as the download finishes skips the load; a stop during the load still waits for it. A router's download worker (`server_run_download`, a process of its own) had no handler either -- only the router's exit command on its stdin cancelled the download, so its host's stop waited for the whole file (TODO N11); it installs one that cancels the download as that command does, and the router answers the reported result with the exit command. Applies after `0006`, `0046`, `0053`, `0057` and `0075` (same file). **Guard:** `CApiServer.AStopDuringTheModelsDownloadEndsTheDownload` (a loopback server sends the model 256 bytes every 50 ms; red without the patch: the stop returned only once the test let the download finish) and `CApiServer.AStopOfADownloadWorkerEndsTheDownload` (POSIX, a process of its own that is a download worker, a thread playing its router over its stdin and stdout; red without the download role's hunk the same way). **Refreshed at the b13085 bump** (#33835: an instance managed by a router downloads too and relays its progress, and the block's comment changed); the `+` lines are unchanged. **Changed at the b13091 bump** (#33901): the handler of its own went, upstream's early handler sets the flag -- kept, it stayed installed through the load and never terminated the server. Not filed upstream. **Drop-check on every bump:** read the download block of `server_run_instance()` and `server_run_download()` -- once a stop during the download ends it in both, drop the patch. |
| `0080-ggml-the-gradient-of-a-broadcast-second-source-of-sub-and-div-is-summed-back.patch` | **A broadcast second source of SUB and DIV gets its gradient summed back to its shape.** `ggml_compute_backward` sums the gradient of a broadcast second source back for ADD and MUL (`ggml_repeat_back`) and did not for SUB and DIV: the source got a gradient of the result's shape and `ggml_build_backward_expand` ended the process at its same-shape assertion, so a model that subtracts or divides by a learned row or column could not be trained (TODO Tp4). Both sum it back now; operands of one shape are unchanged. **Guard:** `CApiTrainer.ABroadcastSecondSourceOfASubOrADivGetsItsGradientSummedBack` (rows and columns, one with a second consumer, every gradient held to a finite difference; an abort without the patch). Not filed upstream. **Drop-check on every bump:** read the SUB and DIV cases of `ggml_compute_backward` -- once the second source's gradient goes through `ggml_repeat_back` when the shapes differ, drop the patch. |
| `0081-common-a-log-sink-swap-loses-no-line.patch` | **A swap of the log sink loses no line.** `common_log_set_callback()` (`patches/0014`, as `0040` left it) paused the worker, set the sink and resumed it, and `add()` discards an entry while the worker is paused, so every line another thread logged during a swap was lost; `jllama_set_log_callback` and `LlamaModel.setLogger` swapped up to four times per call (a null sink first, so that queued lines reach the old one), and between the swaps a line went to the console. Measured with a thread logging 20000 lines while another swaps: 166 delivered (TODO Lg2; the review measured 1557 of 10166 through `setLogger`). A running worker takes the new sink from the queue now: `set_callback()` queues a swap entry with the callback and its user data and waits until the worker passed it -- every entry before it reaches the old sink, every later one the new sink, `add()` keeps queuing, and when the call returns the old sink is not called again. The C API and JNI swap once, with their state as the sink's user data (`log_target`, `java_logger`), and free the old state after the call. A log paused with `--log-disable` has no worker: the sink is set directly and a sink asked for resumes it, as `0040` has it. Not from the sink itself (it would wait for its own thread; the engine refuses that). Applies after `0014` and `0040`. **Guards:** `CommonLogCallback.ASwapWhileAnotherThreadLogsLosesNoLine` (19834 of 20000 lines lost without the patch), `CommonLogCallback.ALineLoggedBeforeASwapReturnsReachesTheOldSinkAndNoneAfterIt` and `CApiLogCallback.ASwapOfTheCallbackLosesNoLine` (the C API's single swap; 12778 of 20000 lines went to the console with the patch alone, while the C API still swapped twice) and `LlamaLoggerTest#aSwapOfTheLoggerLosesNoLineAnotherThreadLogs` (the `srv … loading model` line of 60 failed loads while another thread swaps `setLogger`; 25 lost before). Not filed upstream. **Drop-check:** goes with `0014`; on upstream's own sink, read how its swap treats lines logged meanwhile. |
| `0083-server-a-boolean-json-schema-is-read-on-the-chat-path.patch` | **A boolean JSON schema is read on the chat path.** A JSON schema may be a boolean (JSON Schema 2020-12): `true` admits every value, `false` none. The converter reads both since b12729 (#32908), so the raw path took `true` as any value and refused `false`; `oaicompat_chat_params_parse()` (`tools/server/server-common.cpp`) passed a boolean on as the schema, which the chat parsers read only when it is an object, so `json_schema` `true` or `false`, and a `response_format` whose schema is a boolean, left the chat answer unconstrained -- `false` included. `true` is the empty schema now (any object, upstream's reading of `{}` on that path), `false` is refused with the converter's message (`JLLAMA_STATUS_INVALID_REQUEST`). `OpenAiRequestMapper` forwards a boolean `json_schema` (it dropped one). Found by the review round of 2026-12-06 (TODO UP1). **Guard:** `CApiStructured.ABooleanSchemaIsAnyObjectOrTheCallersFaultOnTheChatPath` (red without the patch). Not filed upstream. **Drop-check on every bump:** read the `json_schema` block of `oaicompat_chat_params_parse()` -- once a boolean schema is read there, drop the patch. |
| `0084-server-an-attached-servers-props-describe-its-own-frontend.patch` | **An attached server's `/props` describe its own frontend.** The attached frontend of `0007` serves the model's `server_routes`, so `GET /props` took every field from the model's parameters: `cors_proxy_enabled` was the model's `--ui-mcp-proxy` while attach mode answers `/cors-proxy` with 403, and `--no-ui` and `--ui-config` of the attach argv were dropped. `llama_server_attach_parsed()` registers a `/props` that sets `ui` from the attach argv, `cors_proxy_enabled` to false, and `ui_settings` from the attach argv where it names it (the model's otherwise; until b13109 also `ui_agent`, which upstream took out of `/props` at b13110, #34107 -- refreshed at b13115); the wrapper sits in the caller's routes only while the route table is registered (which copies the handlers), so a later attach wraps the model's handler again. A `--ui-config` that is no JSON fails the attach. Applies after `0007`, `0057`, `0075`. Found by the review round of 2026-12-06 (TODO UP3). **Guard:** `CApiServer.TheAttachedServersPropsDescribeItsOwnFrontend` (red without the patch). Not filed upstream. **Drop-check:** goes with `0007`. |
| `0085-server-the-media-of-a-content-array-can-be-loaded-by-an-embedding-host.patch` | **An embedding host can load the media of typed content.** llama-server's `/embeddings` takes typed content (`{"content": [{"type": "text" | "image_url" | "input_audio" | "input_video", ...}]}`, #29556) and tokenizes it with `tokenize_oai_content_array` and the projector, which the engine cannot reach: it hands media to the worker through a task's CLI fields, as the completion paths do, and needs the prompt with the media marker and the bytes -- what `oaicompat_content_load_media` (`tools/server/server-common.cpp`) produces, which was `static`. The patch declares it in `server-common.h`; the function is unchanged. `jllama::engine::embeddings` reads every input as upstream's handler does: typed content (text tokenized here, media through the CLI fields), the raw multimodal prompt object, or a prompt `tokenize_input_subprompt` reads (TODO AB2). **Guard:** `CApiVisionEmbeddings.TypedContentAndMultimodalPromptsAreEmbeddedAsUpstreamDoes` (typed text equal to the plain text, an image adding its four patch embeddings, typed content and the prompt object equal, a batch of both kinds in order, refusals; does not compile without the patch). Not filed upstream. **Drop-check on every bump:** once `server-common.h` declares `oaicompat_content_load_media`, or the engine can reach the projector, drop the patch. |
| `0087-server-a-tts-speaker-reference-is-audio-and-leaves-no-decoder-behind.patch` | **NativeServer's `/tts` takes only audio as the speaker reference.** The route (and `/v1/audio/speech`, which it serves) handed `speaker_ref` / `speaker_ref_b64` to `mtmd_helper_bitmap_init_from_buf()`, which reads what is no WAV, MP3 or FLAC as an image and then as a video: bytes an HTTP client chose started `ffmpeg` and `ffprobe` on the server's machine, and the decoder of a video -- a running ffmpeg child, its pipes, a feeder thread -- was dropped, one per request, while the request failed with a 500. `handle_tts_impl()` (`tools/server/server-context.cpp`) refuses a reference whose first bytes are no WAV, MP3 or FLAC before the helper reads it (400, "is no audio"), as the engine does (`tts_params.hpp`, `starts_like_audio`), and frees a decoder the helper hands back all the same. **Guard:** `CApiQwen3TtsCloneServer.AReferenceThatIsNoAudioIsRefusedWithoutStartingADecoder` (POSIX, fake ffmpeg and ffprobe first on `PATH` leave a marker; an audio clip is still taken) and `CApiQwen3TtsCloneServer.AVideoAsTheSpeakerReferenceIsRefusedAndLeavesNoDecoderRunning` (Linux, real ffmpeg: three children without the patch), over an attached server on the generated Qwen3-TTS pair. Not filed upstream. **Drop-check on every bump:** read the `speaker_ref` branch of `handle_tts_impl()` -- once it refuses what is no audio before the helper reads it, or frees `wrapper.video_ctx`, drop the patch. |
| `0088-server-a-continued-message-with-media-is-refused-by-its-cause.patch` | **A continued message with media is refused by its cause.** A final assistant message is continued (prefilled, or `continue_final_message`): the chat code renders the conversation before it and appends the message's text -- `common_chat_msg::render_content()`, which every parser's continuation calls, keeps the text parts only. An image, a clip or a video in that message lost its marker while `oaicompat_chat_params_parse()` (`tools/server/server-common.cpp`) had already put its file into the request, which was then refused as "number of media markers in the prompt (0) does not match number of media files (1)" (a stream request accepted and failed at its first receive). The parse refuses such a message itself now, as it refuses a continued message with tool calls ("Cannot continue a message that contains media"); media in an earlier message is unchanged. **Guard:** `CApiVisionTemplate.AContinuedMessageWithMediaIsRefusedByItsCause` (chat, raw, stream and an explicit `continue_final_message` refused naming the cause; an image in an earlier message answered). Not filed upstream. **Drop-check on every bump:** read `render_content()` in `common/chat.cpp` and the continuation checks of `oaicompat_chat_params_parse()` -- once a continuation renders the media of the continued message, or upstream refuses it itself, drop the patch. |
| `0089-server-a-models-sse-stream-can-pause-after-every-chunk-for-tests.patch` | **A test seam for `0046`.** `llama_server_models_sse_set_pause_for_testing(ms)` (`tools/server/server-models.{h,cpp}`) makes every `/models/sse` stream sleep that long after each chunk, before cpp-httplib writes it, so the stream asks for its next chunk late; 0, the default, pauses nowhere, and nothing in the library sets it. With 30 ms the race `0046` fixes loses every time instead of now and then (TODO M6). **Guard:** it is the seam of `0046`'s two guards, which set it (red 3 of 3 with `0046`'s wait removed, green with it). Not filed upstream. **Drop-check:** goes with `0046`. |
| `0090-server-wire-audio-and-base64-embeddings-are-little-endian-on-every-host.patch` | **Wire audio and base64 embeddings are little-endian on s390x too.** The server wrote and read the bytes of its wire formats in host order: a base64 embedding (`format_embeddings_response_oaicompat`, a `memcpy` of the floats), PCM16 out (`pcm_f32_to_s16`: realtime audio, `/tts` `pcm16`), PCM16 in (the realtime routes' `input_audio_buffer.append`, `server-context.cpp` and `server-realtime.cpp`), `/tts` `pcm` (float32 samples as they lie in memory) and mtmd's WAV writer (`mtmd-helper-gen.cpp`: header fields and samples). Every one of these formats is little-endian, so the s390x jar sent and read them byte-swapped. They are written and read little-endian now (`pcm_s16_at`, `f32_le_bytes`, `put_le`); nothing changes on a little-endian host. **Guard:** `FormatEmbeddingsResponse.Base64Format_IsLittleEndianFloat32OnEveryHost`, `PcmF32ToS16.IsLittleEndianOnEveryHost` and `CApiQwen3TtsServer.TheTtsRouteAnswersLittleEndianWavAndPcm` (POSIX) hold the byte layout -- red on the s390x C++ job without the patch, and locally with the three writers made big-endian (measured 2026-12-07); the realtime and embedding cases of `test_c_api.cpp` send and decode little-endian (TODO X2-2). Not filed upstream. **Drop-check on every bump:** read `pcm_f32_to_s16()`, the base64 branch of `format_embeddings_response_oaicompat()`, the realtime PCM16 decoders, the `pcm` branch of the `/tts` handler and `write_wav16_header()` -- once all of them are byte-order independent, drop the patch. |
| `0091-common-a-tuple-honours-minitems-and-maxitems.patch` | **A tuple honours minItems and maxItems.** The JSON schema parser (`common/json-schema.cpp`) builds a tuple (`prefixItems`, or an array of `items`) at its length and returned before reading the counts, so the converter wrote every item: `{"prefixItems": [integer, string, boolean], "maxItems": 2}` let the model write three items, which the schema refuses. A `maxItems` below the length keeps the first items now (a shorter tuple is valid); a `minItems` above it needs items after the tuple, which the converter does not write, and is refused as unsupported; `minItems` above `maxItems` admits no value (refused, or cut out where the values can avoid it, as `0042` does for an array). Found by the review round of 2026-12-06 (TODO M9). **Guard:** `CApiStatic.ATuplesItemCountsAreHeld` (red without the patch). Not filed upstream. **Drop-check on every bump:** read the tuple branch of `build_array` -- once it reads `minItems` and `maxItems`, drop the patch. |
| `0092-ggml-cpu-the-wkv7-kernel-takes-a-head-of-any-width.patch` | **RWKV7's WKV kernel takes a head of any width.** The SIMD path of `ggml_compute_forward_rwkv_wkv7_f32` (`ggml/src/ggml-cpu/ops.cpp`) stepped through a head in blocks of `GGML_F32_STEP` floats (32 with AVX2, 64 with AVX-512, 16 with NEON) while the block's start was below the head's width, so a head that is no multiple of the block read the next heads' values into its sum and wrote its state into their rows and, for the last head, past the op's output; the scalar loop meant for the rest was never reached. Every real RWKV7 has heads of 64; a GGUF with another `wkv.head_size` computed other numbers and corrupted the heap (valgrind at a head of 8: a SIGSEGV in `llm_graph_result::reset()` once a prompt spans several ubatches -- found by the generator's first RWKV7, TODO UP8). Both loops take whole blocks only, the rest goes through the scalar loops. **Guard:** `Widths/Wkv7.TheOpComputesTheRuleForEveryWidthOfAHead` (`test_wkv7.cpp`: heads of 8, 24, 40 and 64 against the rule in double, and nothing written after the output; 8, 24 and 40 red without the patch on an AVX2 host). Not filed upstream. **Drop-check on every bump:** read the SIMD loops of `ggml_compute_forward_rwkv_wkv7_f32` -- once they stop at the last whole block and take the rest scalar, drop the patch. |
| `0093-common-a-parse-takes-the-files-its-caller-read-before-it.patch` | **A file option that waits for its writer holds no other load.** The server's parse reads five file options itself (`--grammar-file`, `--json-schema-file`, `--chat-template-file`, `--ui-config-file`, `--api-key-file`, and the variables of the last three), and the engine parses under the RPC registry's and the log's locks (options of the same argv change the device registry and `common_log`): a pipe, an open standard input or a file on a slow mount held every other load, server start and logger swap of the process for as long as its writer took (TODO CC1). `common_params_set_read_files()` (`common/arg.{h,cpp}`) hands the parses of the calling thread the contents the caller has read, by the name an option gives the file; `read_file()` takes a file in the map from there and opens nothing, and `--json-schema-file` and `--api-key-file` read through `read_file()` now (same text mode, same lines). The engine reads them before it takes its locks (`read_parse_files` in `jllama_engine.cpp`, the option names and variables listed there, the variables read as UTF-8 as `0030` reads them) and leaves a file it cannot open to the parse, which names it. Applies after `0031` and `0039` (same file). **Guard:** `CApiParseFiles.AFileOptionThatWaitsForItsWriterHoldsNoLoggerSwap` (POSIX, a FIFO the test writes only after a logger swap: loads with `--api-key-file`, `LLAMA_ARG_API_KEY_FILE`, `--json-schema-file` and `--grammar-file` and a server start; the swap waited for the writer without the engine's pre-read, and the grammar written to the FIFO holds the answer). Not filed upstream (the standalone tools parse once, without locks). **Drop-check:** goes when the engine no longer parses under a lock. |
| `0094-server-a-prompt-with-media-is-tokenized-on-the-calling-thread.patch` | **A request's media are decoded on the thread that made it, not on the inference thread.** The engine cannot reach the server's mtmd context and handed a prompt with media to the worker through a task's CLI fields: `tokenize_cli_input()` decoded them there, so every other slot stood still for the length of the decode (the audit measured the first chunk of another slot after 1707 ms instead of 1 ms), a video decoder of the host ran on a thread of the library, and the task's message spans were computed while it had no tokens, so a multimodal chat got no checkpoint at the start of its last user message (TODO MM3, CT2). The patch adds `server_context::tokenize_media_prompt(prompt, files, session)` (`tools/server/server-context.{h,cpp}`): with a session that has a template through `tokenize_chat_prompt()` (`process_mtmd_chat_prompt()` until b13228; only the session's marked media parts are media, the request's own marker since b13000, and since b13229 the server's `chat_input_special` decides whether the user's text is parsed for special tokens), else through `process_mtmd_prompt()`, as the HTTP routes call them. The engine calls it while it holds the server awake (`configure_multimodal_task_impl`, which takes the tokenizer as a function, `media_tokenizer_of` in `jllama_engine.cpp`) and posts the tokens; `apply_chat_session` then finds the spans in them. It replaced `0062` and `0086` (see `docs/history/dropped-llama-patches.md`). **Guards:** `CApiVideoDecoder.AVideoIsDecodedOnTheCallersThreadWhileTheOtherSlotsGoOn` (the first frame held at a gate: another slot answers meanwhile, and every call of the decoder is on the requesting thread; without the patch the other slot waited for the gate and the decoder ran on the worker), the thread check of `CApiVideoDecoder.AModelLoadedWithADecoderTakesVideoThroughIt` (raw, chat and stream requests) and `CApiVisionCheckpoints.AMultimodalChatKeepsACheckpointAtTheStartOfItsLastUserMessage` (the generator's sliding-window model with the vision projector, a last user message longer than its window cache: a chat that edits it takes everything before it from the checkpoint; with the spans empty, as before, the whole conversation was evaluated again). Not filed upstream (llama-server's routes reach the context themselves). **Drop-check:** goes when the engine can reach the mtmd context otherwise. |
| `0095-common-a-refused-grammar-leaks-no-sampler-chain.patch` | **A request refused for its grammar leaks no sampler chain.** `common_sampler_init()` (`common/sampling.cpp`) created the sampler chain at its start and threw afterwards when the grammar sampler could not be made -- a grammar trigger of an unknown type, a grammar that does not parse, a generation prompt the grammar refuses -- and the chain was never freed: one leak per refused request, for as long as the server answers. The prefill's refusal (an output-format or tool-call grammar that refuses the template's generation prompt) also left the grammar sampler allocated and rethrew a sliced copy (`throw e;`), so the request failed with "Failed to initialize samplers: std::exception" with libstdc++ and libc++ (the MSVC STL copies the message into the slice). The chain is created after the last refusal, where the samplers are added to it, and the prefill's catch frees the grammar sampler and rethrows the grammar's own exception (`throw;`). Found by a LeakSanitizer run of the C++ suite (TODO ME4) and its review. **Guards:** LeakSanitizer over `CApi.AGrammarThatDoesNotParseIsTheCallersFaultOnEveryRequestPath`, `AGrammarWhoseRepetitionEndsBeforeItBeginsIsRefusedWithItsReason` and `AGrammarTriggerOfAnUnknownTypeIsTheCallersFault` for the chain (an ASan build of `jllama_test`, `ASAN_OPTIONS=detect_leaks=1`: "Direct leak ... llama_sampler_chain_init <- common_sampler_init" without the patch, none with it), and `CApiStructuredSentencePiece.AGenerationPromptTheGrammarRefusesFailsTheRequestAndTheModelGoesOn` for the prefill's catch (a SentencePiece vocabulary whose first piece of the generation prompt is ` <|` with no token `<|`: the error names the grammar's reason in every build, "std::exception" without the rethrow on libstdc++/libc++ builds -- the Windows jobs cannot see the slice; the free only under LeakSanitizer, which reports 13 KB in 122 allocations per refused request without it); `test-cpp-linux-x86_64-asan` runs these tests under LeakSanitizer. Not filed upstream. **Drop-check on every bump:** read `common_sampler_init()` -- drop the patch only when upstream creates the chain after the grammar sampler (or frees it on every throw), frees the grammar sampler in the prefill's catch and rethrows unsliced; until then refresh the parts it has not taken. |
| `0096-server-an-image-larger-than-the-ubatch-of-a-non-causal-projector-is-refused-by-its-cause.patch` | **An image larger than the ubatch of a non-causal projector is refused by its cause.** Gemma 3 and 4, SenseNova and DeepSeek-V4 have the model attend to an image's embeddings without causal masking (`mtmd_decode_use_non_causal`), so every embedding of an image goes into one ubatch; `llama_decode` refuses a larger non-causal call (since b12982 with -1, before with an assertion). The server's load caps `--image-max-tokens` to the ubatch for such a projector, which a projector of a fixed token count per image (Gemma 3: 256) does not follow, so with `-ub` below that count every image request failed as "failed to process mtmd chunk". When a slot starts its prompt (`update_slots`, `tools/server/server-context.cpp`), such an image is refused next to upstream's check for an input that cannot split: "an image of the input takes N tokens, which the model attends to at once in one physical batch. increase the physical batch size (current batch size: M)". The refusal is `JLLAMA_STATUS_INVALID_REQUEST` (a 400) since b13418, as upstream's own "too large to process" since b13386 (#34579); it was a server error before. Found by measuring TODO B8 with the generator's Gemma 3 projector (`write_tiny_mmproj_gguf(prefix, true)`: 64x64 images in 8x8 patches, pooled 2x2 into 16 embeddings). **Guard:** `CApiVisionNonCausal.AnImageLargerThanTheUbatchOfANonCausalProjectorIsRefusedByItsCause` (`-ub 8` refused naming 16 tokens and the batch size and a text request answers after it, `-ub 16` answered with 16 embeddings; "failed to process mtmd chunk" without the patch). Not filed upstream. **Drop-check on every bump:** read the slot start of `update_slots()` and the `image_max_tokens` cap of `load_model()` -- once such an image is refused by its cause, or the load refuses the configuration, drop the patch. |
| `0097-mtmd-a-video-ends-after-the-frames-the-context-can-hold.patch` | **A video ends after the frames the context can hold.** mtmd keeps every frame of a video until the prompt is tokenized, and only then does the server compare the prompt's tokens with the context: an hour at four frames a second was decoded through ffmpeg and held whole -- 14400 frames -- before the refusal, at the request of any client. `mtmd_set_video_max_frames(ctx, n)` / `mtmd_get_video_max_frames(ctx)` (`tools/mtmd/mtmd.{h,cpp}`) give an mtmd context a bound (`<= 0`, the default, every frame), and `mtmd_helper_video_seq::read_next_frame` (`tools/mtmd/mtmd-helper.cpp`) ends the video there with a warning, whatever decoder reads it; the server sets it when it loads the projector (`load_model()`, `tools/server/server-context.cpp`) to twice the slot context and two -- every frame costs a token at least, two frames share theirs at most --, the bound `video_decoder_host` already put on an application's decoder (TODO MM7). **Guard:** `CApiVideo.AVideoLongerThanTheContextIsNotDecodedToItsEnd` (a minute at four frames a second against a slot of 64 tokens: the refusal names at most (2 * 64 + 2) * 4 tokens and a few words, 1093 -- every frame -- without the patch; a short clip is decoded whole; needs ffmpeg, `JLLAMA_REQUIRE_FFMPEG` in `test-cpp-linux-x86_64`). The bound is on the context since 2026-12-08: the first form appended it to `mtmd_helper_video_init_params`, which crosses libmtmd -- layer A, the drop-in surface -- by value (the `_default()` functions return it, the bitmap and video initialisers take it inside `mtmd_helper_init_opt`), so a program built against upstream's header read and wrote past its copy of 40 bytes (the review of 2026-12-08); `CApiMtmdAbi.UpstreamsVideoParametersKeepTheirLayout` holds the layout (upstream's last members: `no_pixel_aspect` and `audio_resample_sinc` since b13184, `decoder` before), red against the first form. Not filed upstream. **Drop-check on every bump:** read `read_next_frame()` and the video parameters of `load_model()` -- once a video is not decoded beyond what the context can hold, drop the patch. |
| `0098-ggml-cpu-the-iq3-s-dot-product-shifts-its-sign-masks-unsigned.patch` | **The IQ3_S dot product shifts its sign masks unsigned.** `ggml_vec_dot_iq3_s_q8_K` (`ggml/src/ggml-cpu/arch/x86/quants.c`) built a 32-bit mask as `signs[0] \| (signs[1] << 16)` from two `uint16_t` sign words: promoted to `int`, a word with its top bit set shifted by 16 overflows -- undefined behaviour, which UndefinedBehaviorSanitizer reported for every IQ3_S model (AVX2 branch; the AVX branch has the same two lines). The IQ2_S kernel of the file and LoongArch's IQ3_S kernel already shift `(uint32_t) signs[1]`; the four IQ3_S lines do now too, the bits are the same. Found by the first UndefinedBehaviorSanitizer run of the suite (2026-12-07, TODO ME4). **Guard:** `test-cpp-linux-x86_64-asan` (`-fno-sanitize-recover=undefined`) over `CApiEnumSweep.EveryQuantizationTypeOfTheJavaEnumGivesAModelThatLoadsAndAnswers` and `CApiEnumSweep.ATargetOfBitsPerWeightIsReachedAndTheModelAnswers`, reported there without the patch (measured in recover mode); the AVX branch runs only in the sandybridge/ivybridge modules. Not filed upstream. **Drop-check on every bump:** read the four `signs[...] << 16` of `ggml_vec_dot_iq3_s_q8_K` -- once they shift an unsigned value, drop the patch. |
| `0099-server-a-grammar-trigger-of-an-unknown-type-is-refused-before-it-is-an-enum-value.patch` | **A grammar trigger of an unknown type is refused before it is an enum value.** `server_grammar_trigger`'s JSON constructor (`tools/server/server-common.h`) cast the request's `type` into `common_grammar_trigger_type` unchecked, so 99 or -1 became an enum value no enumerator names -- undefined behaviour to load, and loaded five times before `common_sampler_init()` refused it (b12408). The constructor refuses it now with `std::invalid_argument` ("unknown grammar trigger type: 99"), an invalid request as before. Found by the same UndefinedBehaviorSanitizer run. **Guard:** `CApi.AGrammarTriggerOfAnUnknownTypeIsTheCallersFault` under UndefinedBehaviorSanitizer in `test-cpp-linux-x86_64-asan` (five reports without the patch, measured in recover mode; the request is `JLLAMA_STATUS_INVALID_REQUEST` naming the type either way). Not filed upstream. **Drop-check on every bump:** read the JSON constructor of `server_grammar_trigger` -- once it checks the type before the cast, drop the patch. |
| `0100-common-the-log-worker-tells-the-host-when-it-ends.patch` | **The log worker tells the host when it ends.** A host that delivers `common_log`'s lines into a runtime attaches the worker thread from the sink (`patches/0014`): the JNI binding attached it to the JVM once per worker and detached it in a thread-local destructor, which on Windows runs from the DLL's TLS callback under the loader lock, where `DetachCurrentThread` runs Java code -- anything the JVM did meanwhile that needed the loader lock waited for it. Every pause ends the worker (`--log-disable`, `--log-colors`, a flush, a load with one of them). `common_log_set_worker_exit(log, fn, user_data)` (`common/log.{h,cpp}`) names a function the worker calls on its own thread right before it ends -- after the last entry it delivered, before the pause's join returns, outside the log's lock --; `JNI_OnLoad` sets it to `jni_detach_log_worker`, which detaches there, and `JNI_OnUnload` removes it. The guard's destructor stays the fallback for the threads of a video decoder (`jllama-video`). Applies after `0014`, `0040` and `0081` (TODO WN7). **Guard:** `CommonLogCallback.TheWorkerExitHookRunsOnTheWorkerAfterItsLastEntryAndBeforeThePauseReturns` (`test_common_log_callback.cpp`: the hook runs on the worker's thread after its last line, at a flush and at a pause, and no more once removed; does not compile without the patch); the deadlock itself is a Windows matter no test reproduces. Not filed upstream. **Drop-check:** goes with `0014`; on upstream's own sink, read whether it lets a host leave the worker thread before the thread ends. |
| `0101-common-a-lookup-draft-reads-no-token-before-its-input.patch` | **The n-gram lookup draft reads no token before its input.** `common_ngram_cache_draft()` (`common/ngram-cache.cpp`) builds the n-grams of every size from 1 to 4 that end at the last token of the input and the draft, the one of size n starting at `inp_size - n + draft.size() - 1`; an input of two or three tokens -- the server passes the prompt and the last sampled token, so a prompt of one or two tokens with `--spec-type ngram-cache` -- gives the longer ones a negative start, and `get_token()` (a `size_t` index) read before the draft's heap memory. An n-gram longer than the tokens there are is left out, as the static one already is. Applies after `0038`, `0039` and `0073` (same file). **Guard:** `CApiNgramCache.TheDraftTakesTheMostFrequentContinuationAtAnyCount` (an input of two tokens) under AddressSanitizer in `test-cpp-linux-x86_64-asan`: a heap-buffer-overflow in `common_ngram_cache_draft` without the patch (run 47967987702; a standalone driver over the unpatched and patched file red and green the same way); without a sanitizer the read returns whatever lies before the draft. Not filed upstream. **Drop-check on every bump:** read the n-gram loop of `common_ngram_cache_draft()` -- once a size whose start is before the input is left out, drop the patch. |
| `0102-ggml-rpc-a-device-count-of-a-server-that-went-away-is-0.patch` | **A second load of an RPC server that went away is refused, not the end of the process.** `ggml_backend_rpc_get_device_count()` (`ggml/src/ggml-rpc/ggml-rpc.cpp`), with which `rpc_support.hpp`'s `register_server` re-checks an endpoint registered before, asked over the dispatcher `get_dispatcher()` returns -- the connection a model of the endpoint keeps open --, and a failed send there is upstream's `RPC_STATUS_ASSERT`: a load with `--rpc` to a server that was gone while an earlier model of it was still open ended the process. The count goes through `rpc_dispatcher::try_send()`, which marks the message failed and the dispatcher lost instead of aborting, and is 0 (`cannot reach RPC server <endpoint>`); `get_dispatcher()` leaves a lost dispatcher to the models that hold it and connects again for a new user, so the count is asked once more over a new connection (a server restarted on the same port answers it). Every other command keeps the assertion: a model that uses a server lost mid-inference still ends the process. **Guard:** `CApiRpc.ASecondLoadOfAnRpcServerThatWentAwayIsRefusedWhileTheFirstModelIsOpen` (a process of its own: a model over a loopback server, the server stopped, a second load with `--rpc` refused by the server's name and a load without it answering; the process ended at `RPC_STATUS_ASSERT` without the patch) and `CApiRpc.ALoadOfAnRpcServerRestartedOnItsPortAnswersWhileTheFirstModelIsOpen` (the server restarted on its port while the first model is open: the second load connects again and answers as the first; refused without the lost dispatcher left out of `get_dispatcher()` or with one attempt). Not filed upstream. **Drop-check on every bump:** read `ggml_backend_rpc_get_device_count()` and the dispatcher's work loop -- once a failed device count is reported instead of asserted, drop the patch. |
| `0103-llama-fine-tuning-trains-the-latent-of-a-latent-attention.patch` | **Fine-tuning trains the latent of a multi-head latent attention.** Since #28520 a training context is one ubatch over the whole sequence and the attention reads the current keys and values instead of the KV cache, through which no gradient flows -- which is how the K and V projections are trained. The `build_attn` of the K-only cache (`llm_graph_input_attn_k`: DeepSeek-V2/V3, Kimi K2, GLM 4.7 Flash and the other models that cache one latent row per token) had no such branch, so a fine-tuning run never trained the latent's projection (`attn_kv_a_mqa`) and its norm while everything else of the attention trained -- silently. In training it reads `k_cur` itself now (the values are its latent part, as the cache view has them), and its `set_input` leaves the index input alone, unallocated then, as the K/V variant does. Found by the review of 2026-12-08 (the claim that DeepSeek-V2's latent attention trains was unverified: the walk of `0044` stops at the experts). **Guard:** `CApiTrainer.ADeepseek2WithoutRoutedExpertsTrainsItsLatentAttention` (the generated DeepSeek-V2 with every block dense: every weight of the attention changes; `attn_kv_a_mqa` of every layer stayed as it was without the patch). A model with experts is refused anyway (`MUL_MAT_ID`). **Scope:** every `llm_graph_input_attn_k` reaches the patched `build_attn`, the hybrid models' (`llm_graph_input_mem_hybrid_k`) and the sliding half of DSA's iSWA cache (`llm_graph_input_attn_k_dsa_iswa`) included; not covered are the K-only iSWA input (`llm_graph_input_attn_k_iswa`, its own overload: DeepSeek-V4's MTP graph and the DSpark drafts), which still reads the cache in training, DSA's sparse attention (`llm_graph_input_attn_k_dsa`: DeepSeek-V3.2, GLM-DSA), which picks its keys from the cache through its indexer, and `llm_graph_input_mem_hybrid_k::set_input`, which sets the index input unguarded -- none reachable from the trainer, which refuses those models for their experts or recurrent layers (`0044`) and trains no draft. Not filed upstream. **Drop-check on every bump:** read the `build_attn` of `llm_graph_input_attn_k` in `src/llama-graph.cpp` -- once it reads `k_cur` in training, drop the patch. |
| `0104-common-a-config-file-asks-for-no-command-line-request.patch` | **A llama.cpp config file asks for no request of the command line.** Every parse applies the system's `/etc/llama.cpp/config.ini` and, since b13588 (#35229), `/etc/llama/config.ini` (`%PROGRAMDATA%`), and the user's `$XDG_CONFIG_HOME/llama/config.ini` (`~/.config`, `%APPDATA%`; the legacy `llama.cpp` directory's while that does not exist) before the argv (`common_params_apply_system_config`, `common/arg.cpp`), a key being any option of the parser without its dashes; a `help`, `usage`, `completion-bash`, `list-devices` or `cache-list` key printed and called `exit(0)` at the next model load or server start -- the JVM, where the engine refuses the same options in an argv (`argv_options.hpp`). Such keys are left out of the file's options with a warning (`version` never reached it: the preset reader skips that key); every other key applies. The log and `rpc` keys of such a file stay unhandled (TODO.md). **Guard:** `CApiParseErrors.AConfigFileThatAsksForACommandLineRequestDoesNotEndTheProcess` (a death-test child with the user's config directory pointed at a file of one such key per load, then a legacy file with one: each load answers, and `alias` still applies; the child printed and ended with status 0 at its first load without the patch). **Refreshed at the b13598 bump** (#35229, b13588: the new config directories and the move of the legacy file next to the function; the hunk's context moved, both calls stay in the one loop over the files found, which covers the new system and user paths and the legacy fallback). Not filed upstream. **Drop-check on every bump:** read `common_params_apply_system_config` -- once a config file cannot ask for a request that ends the process, drop the patch. |
| `0105-server-a-taken-prediction-route-fails-the-start.patch` | **A taken Vertex AI prediction route fails the start, not the process.** With `AIP_MODE=PREDICTION` the server registers its prediction route at `AIP_PREDICT_ROUTE` (default `/predict`) after the route table (`server_http_context::register_gcp_compat`, `tools/server/server-http.cpp`), and a route that is already llama-server's (`/health`, `/v1/chat/completions`, ...) called `exit(1)` -- the JVM of an embedded server, at its start, from an environment variable the host may not know about. And `gcp_params` read `AIP_HTTP_PORT` with `std::stoi` at **every** start, whatever `AIP_MODE` said, so a value that is no number threw on the server's thread (`std::terminate`). `register_gcp_compat` throws `std::runtime_error` naming the route; the port is read only in the mode, and a value that is no port (0 to 65535) throws by name; the engine's `run_catching` (`native_server_engine.cpp`) turns an exception that leaves the role function into exit code 1, logs it, and a start that waits for the server names it ("the server could not start: AIP_PREDICT_ROUTE=/health conflicts ..."; after the server listened, only the log and the exit code tell). The attach of `0007` gives the caller's routes their `/props` handler back (`0084`) and stops the stream session GC on the exception's way too: its wrapper reads the attach's parameters, which a failed start frees, and a route the HTTP library cannot compile (`AIP_PREDICT_ROUTE=/predict(`, `std::regex_error`) threw past the restore -- a use-after-free at the next `/props` of a later attach. Such a route is named with its variable (`AIP_PREDICT_ROUTE=/predict( is no route the HTTP server can register: ...`, the same for `AIP_HEALTH_ROUTE`) instead of `std::regex_error`'s bare text, and the router's models manager stops the children it started when it goes (`server_models`' destructor, and its constructor when `load_models()` throws after it started them; `tools/server/server-models.cpp`): the measurement workers of `--models-memory-margin` outlived a start that failed before the router's `clean_up` existed -- a route the HTTP server cannot register, a `--ui-config` that is no JSON (parsed after the manager was made), more models to load on startup than `--models-max` allows. **Guard:** `CApiServer.APredictionRouteThatIsTakenFailsTheServerStart` (a death-test child: without `AIP_MODE` an `AIP_HTTP_PORT` that is no number is not read and the attached, router and instance starts start; with `AIP_MODE=PREDICTION` a taken route, a route the library cannot compile and a port that is no number each fail all three by name while the model answers; with a free route all three start and the attached server's `/props` carries the model's `ui_settings`, not a failed attach's -- red before: exit code 1 at the first start, `std::terminate` for the port, and `{"from":"failed-attach"}` with the restore taken out of the `catch`; the route names red with the `std::regex_error` passed on) and `CApiServer.AFailedRouterStartLeavesNoMeasureWorkerBehind` (POSIX, a death-test child: a router with `--models-memory-margin 1` over a models directory and a taken or uncompilable prediction route fails by name and leaves no child process; `waitpid` found the measurement worker before) and `CApiServer.ARouterThatFailsWhileItIsCreatedLeavesNoMeasureWorkerBehind` (the same for a `--ui-config "{"` and for two models to load on startup with `--models-max 1`, which fail inside the creation of the router's routes, before the guard of the first form of this patch existed). Not filed upstream. **Drop-check on every bump:** read `register_gcp_compat` and `gcp_params` -- once a conflict no longer calls `exit()` and `AIP_HTTP_PORT` is read only in the mode without throwing past the role function, drop the patch (keep the attach's restore of `/props` while the route table can throw, and both halves of `server_models`' cleanup -- the destructor and the constructor's catch around `load_models()`, which no destructor covers -- until upstream stops the children in both cases). A download worker that reported its result is told to exit and not waited for, so a stop during a download can leave it a zombie of the host (pre-existing, TODO.md). **Refreshed at the b13584 bump** (#35268, b13571: `request_exit()` guards a null `subproc`, which a router entry has until its first load now; only the hunk's last context line moved -- upstream's destructor is still defaulted and its constructor has no catch, so both halves stay). |
| `0106-server-runtime-tuning-is-applied-by-the-loop.patch` | **`jllama_configure`'s thread counts and slot similarity are applied by the inference thread.** The engine called `llama_set_n_threads()` and `set_slot_prompt_similarity()` (`0003`) on the caller's thread while the loop reads the counts in `llama_decode()` and the threshold in its slot selection -- a data race, formally undefined. `server_context::set_runtime_tuning(n_threads, n_threads_batch, similarity)` stores the values and posts a task that does nothing (`SERVER_TASK_TYPE_NEXT_RESPONSE`, upstream's own wake); the loop applies them on its thread before it processes a task (not while it yields, when tasks are processed next to a decode) and before it updates its slots, and the call returns once they are applied or the server terminated. It must not be called while the server sleeps (the engine wakes it and holds it awake for the call); the wake's re-application (`apply_configured_tuning`) runs on the loop thread already. **Guard:** `EngineTuning.ConfigureIsAppliedByTheInferenceThread` (`test_engine_tuning.cpp`: with the inference thread held before its loop through `set_worker_start_hook_for_testing`, `jllama_configure` waits and the context keeps its counts; red before: the call returned at once with the counts changed under the held loop). Not filed upstream. **Drop-check on every bump:** goes with `0003`; if upstream applies runtime settings on the loop itself, port the engine to it and drop the patch. |
| `0107-common-a-color-change-leaves-a-paused-log-paused.patch` | **A color change leaves a paused log paused, and a host can read the log's state.** `common_log`'s `set_colors` (`common/log.cpp`) paused and resumed the worker whatever it was before, so `--log-colors` after `--log-disable` turned the log back on -- what `0040` fixed for the log file and the callback. It resumes only a worker that ran now. And the log options act on the process-wide `common_log` while the argv is read (`--log-disable` pauses it, `--log-jsonl`, `--log-colors`, `--log-prefix`, `--log-timestamps`, `-v`, `-lv` set it), so a refused load, server start or attach left every later line of the process disabled or JSONL: the engine reads the log's state at the start of a load or server start -- before it turns the prefix and timestamps on as `common_init()` would -- and puts it back whenever the load or start fails, the parse, a refusal after it, a model that does not load, a server that does not listen or an exception (`jllama::engine::log_start_scope`, which the server engine holds until the server listens) -- only the parts it set last: each part (running, colors, prefix, timestamps, JSONL, threshold) records the start that set it last, read under the parse's lock, a part counts as set when the start changed it or its argv or a variable of its parse names it (`log_parts_named`, the `LLAMA_ARG_NO_LOG_*` spellings included since the review of dc101fb4), and the running state when the start names a log file (`open_log_file_locked`: naming one resumes the worker as llama.cpp's `--log-file` does, also the file already open -- a start that joined it without resuming took a failed load's `--log-disable` over, the review of dc101fb4, and one that claimed nothing lost its log when the start that opened the file failed, the review of 5db82e2b), a part a later start set goes to that start together with what the failed one found there (`inherit_locked`), and one `setLogger` changed is the host's; for that the patch adds `common_log_get_running`, `common_log_get_prefix` and `common_log_get_timestamps` (colors, JSONL and the verbosity threshold have getters upstream). And `common_log_set_file_append`, `common_log_set_file` without emptying the file (the worker's file swap carries the mode): a load or start that took the log file over and failed gives it back to its holders (`release_log_file` in `jllama_engine.cpp`). Applies after `0014`, `0027`, `0040`, `0081` and `0100`. **Guard:** `CApiLogFile.AFailedLoadOrStartLeavesTheLogAsItWasAndColorsKeepItDisabled` (POSIX, a death-test child, stdout and stderr captured, each check red before -- a load with `--log-disable --log-colors off` printed again afterwards; a refused load, server start and attach with `--log-disable` or `--log-jsonl` left the log disabled or JSONL; a refused load left the prefix and timestamps on that were off; a load that failed after its parse (a missing model) and one refused for its `--reasoning-budget-message` left the log JSONL, disabled or at another verbosity; a router that failed while it was created and an attach whose port another socket holds left it JSONL or disabled; a failed load undid the verbosity a progress callback, standing in for another thread, set during it; a load that succeeds keeps its threshold, 3 without `-lv`) and `CApiLogFile.AFailedLoadUndoesOnlyWhatItSetAndNobodySetSince` (POSIX, a death-test child; loads held in their progress callback after the parse: a failed load undid a later load that set the same `-lv 1 --log-disable`, two failed loads left one's threshold, and a `--log-disable` made while a load waited for its file option before the parse counted as the failed load's -- each red against the value comparison of the first form; and, since the reviews of dc101fb4 and 5db82e2b, a load that joined the log file of a held `--log-disable` load, one that joined the file a held load opened after a `--log-disable`, and a load whose `LLAMA_ARG_NO_LOG_JSONL` set the value the part had, each red before), and `CApiLogFile.AFailedLoadThatNamedAnotherLogFileGivesTheFileBack` and `AFailedTakeoverWhoseFileAnotherLoadJoinedGivesTheFileBack` for `common_log_set_file_append` (the file given back keeps what was written into it before the takeover). Not filed upstream. **Drop-check:** read `set_colors` and `set_file` in `common/log.cpp` -- once `set_colors` resumes only a worker that ran, `common_log` has getters for its running state, prefix and timestamps and a file can be opened for appending, drop the patch (and call upstream's append form in `release_log_file`). |
| `0108-server-an-audio-streams-rows-go-into-the-batch-a-share-at-a-time.patch` | **An audio stream's rows go into the batch a slot's share at a time.** A step of a live transcription (`mtmd_audio_stream_step`) hands the slot its rows -- twelve audio rows and the markers around them for LFM3's -- and `handle_last_sampled_token()` (`tools/server/server-context.cpp`) put them into the server's one batch at once: a batch smaller than a step's rows (a model loaded with `-b 8`) failed its assertion ("batch must be large enough to hold the sampled and draft tokens") and ended the process at the first step of a `/v1/realtime?intent=transcription` session of any client of a `NativeServer`. The rows go in at most a slot's share of the batch (`n_tokens_alloc / n_parallel`, the share `0033` gives a drafting slot; `server_batch::n_parallel` is new) per step without an output, the rest stays in `inp_embd` (which `slot_audio_step()` hands back without a new step), and the slot is sampled once its last row is in; rows that fit go in as before. With it no slot takes more than its share, which `0033`'s drafts assumed. **Guard:** `CApiLfm3AudioSmallBatch.ALiveTranscriptionOnABatchSmallerThanAStepsRowsGoesOn` (a death-test child: the generated LFM3 pair with `-b 8` transcribes two seconds of a tone over the attached server's realtime route, the item completed with the text of its deltas; the child ended at the assertion before). Not filed upstream. **Drop-check:** read the audio branch of `handle_last_sampled_token()` -- once rows that do not fit the batch are fed over several steps (or the session is refused), drop the patch. |
| `0109-common-a-caller-can-apply-a-variable-of-the-parse-itself.patch` | **A load or server start opens `LLAMA_ARG_LOG_FILE`'s file only after its parse accepted the argv.** `common_params_parse` applies the environment before the argv, and `LLAMA_ARG_LOG_FILE` by opening the file for writing, which empties it -- before the engine knows whether the parse accepts the argv. In a process with the variable set, a load refused for its argv emptied the file another model writes and the refusal closed it (that model's lines went nowhere for the rest of its life), and every second load emptied it again, also one whose `--log-file` replaces it (the remaining half of TODO Lg3). `common_params_set_skipped_env(names)` (`common/arg.{h,cpp}`, thread-local like `0093`'s map) names the variables a parse on this thread leaves alone, as if they were not set (also for the warning that an argument overrides a variable); the engine skips `LLAMA_ARG_LOG_FILE` and applies it like `--log-file` -- after the parse accepted the rest, the argv's option first, the file the log writes already kept open, a file that cannot be opened refusing the load by its name (`take_log_file`, `skipped_env_scope` in `jllama_engine.cpp`). Every load naming the file holds it, and the last holder to go closes it (`g_log_file_holders`): a load or start that fails after its parse gives up only its own hold -- with the variable every load of the process names the file, and a single owner record handed it to the failing load, whose failure closed it for every model (the review of 19e76f74). A load or start naming another file, or none, takes the log over from every holder, and gives it back when it fails: the old file reopened for appending (`common_log_set_file_append`, `patches/0107`), its holders restored; a succeeded start keeps it (`confirm_log_file`, for a server once it listens) -- the review of 50dd3f41, `CApiLogFile.AFailedLoadThatNamedAnotherLogFileGivesTheFileBack` (red before; with the old holders kept on a takeover it is red too; since the review of dc101fb4 it also frees the holders of a file given back, which closes it, and holds that a load, a classic server and an attached server that succeeded do not give the file back when they go -- red with the give-back's holders, the load's confirm or the listening callback's confirm taken out). The takeovers of pending starts form a stack (`g_log_files_taken`, the file each replaced and its holders): when every holder of the current file is gone without a start that succeeded, the file below is given back, a start that succeeds makes its takeover and every one before it stand, and a holder that goes leaves every record -- a second pending start that joined the new file kept the give-back record from the first one, and the old file was lost when both failed (`CApiLogFile.AFailedTakeoverWhoseFileAnotherLoadJoinedGivesTheFileBack`, both orders of failing, red before). A start naming the file a pending takeover replaced reopens it for appending, and the file's old holders hold it again once that start succeeds (`ALoadNamingTheFileAPendingTakeoverReplacedJoinsItsHolders`: it emptied the file and became its only holder, red before); until then it is a takeover of its own, so its failure gives the log back to the pending takeover's file, which stands when that start succeeds (`ALoadThatNamesAReplacedFileAndFailsGivesTheLogBackToTheTakeover`: merged into the old holders at once, the log stayed on the old file, red before -- the review of 264d9c88); when the pending takeover succeeds first, the old holders are deferred to the start naming the file again and hold it when that start succeeds (`TheHoldersOfAReplacedFileHoldItAgainWhicheverStartSucceedsFirst`: dropped with their record, they lost the file in that order only, red before). A deferred holder carries its condition (`deferred_log_file_holder`: groups of starts, one of each must succeed; a group is the holders of the level at the deferral, the starts that named the file while the takeover was pending): it stays deferred when its record is merged (`AMergedTakeoverRecordKeepsItsDeferredHolderWaitingForItsStart`), keeps its groups when it is deferred again (`ADeferralToAPendingStartKeepsTheStartItWaitsFor`), and a start that named the file after the takeover stood brings nobody back (`AStartThatNamedTheFileAfterTheTakeoverStoodBringsNoOldHolderBack`, `AJoinerOfATakeoverBringsBackOnlyWhatWasPendingWhenItJoined`) -- TODO LF26-LF28, each red before; checked against an exhaustive model of the contract up to five starts with frees. Any start of a group brings the holder back, also after the others failed, and it holds the file of the record it waited in (`AStartThatJoinedTheFileWhileTheTakeoverWasPendingBringsTheOldHolderBack`, `ADeferredHolderComesBackWhereItWaitsAndNotOnceItIsGone`: coverage, green before the fix too, guards against six mutants of the group rules that pass the other tests). The file the log writes is identified by its device and inode when it was opened (POSIX), whatever path names it: a log rotation renames or removes it, and compared by path a start naming the path joined the rotated file while the new one stayed empty (`ALoadNamingARotatedLogFileOpensTheNewFileAtThePath`, red before), and a hard link to it, with its first name renamed away, was opened as a new file, which emptied it (`TheOpenLogFileUnderAnotherNameIsTheFileTheLogWrites`, red before; `std::filesystem::equivalent` also answers false for a FIFO or a character device). A start naming a rotated file's path takes the log over to the new file there. The takeover records carry the identity too, and pin it (`log_file_pin`: an `O_PATH` descriptor on Linux and Android, a read-only one of a regular file on macOS, none on Windows, where a path names an open file): a record's file is closed, and once it was deleted ext4 gave its inode to the next file created, which was taken for the record's (`ADeletedFileOfATakeoverRecordGivesItsIdentityToNoNewLogFile`, the review of 0691abf). A holder of a record's file is a holder of a file when the identities are equal or the path that holder named (`g_log_file_named`, one per holder) names that file now -- holders follow the path they named to the new file a rotation leaves there (`ALoadNamingARotatedLogFileOpensTheNewFileAtThePath`), and only their own: with one path per file, a start that joined the renamed file under its new name followed the opener's path too (`AJoinerDoesNotFollowTheOpenersPathToANewFile`, the review of 5c96100) -- in the reopen for appending and the merge and deferral of a confirm (`follows_to`): by path alone, a start naming a rotated file by a name it still has while a takeover was pending emptied it (`ARotatedLogFileIsFoundByItsLiveNameWhileATakeoverIsPending`, `TheHoldersOfARenamedFileHoldItAgainWhenAStartNamesItsNewName`, the review of 2ced1d2f, LF24). A give-back reopens the record's file itself (`live_names_of_record_file`): by the record's path or a path one of its holders named while it names the pinned file, which needs no `/proc` (reopened only through `/proc`, a process without one -- a chroot, a sandbox, a host whose main thread ended -- lost the file and the next start emptied it: `AGiveBackReopensTheRecordsPathWhileItNamesTheFileWithoutProc`, red only with both this and the fallback below undone, through the seam `set_proc_self_fd_for_testing`), else under the name it has now (`/proc/self/fd/<pin>` on Linux, `F_GETPATH` on macOS) while it has one, and the record's path last -- by the path alone it created a new file at a name the file had left (`AFailedTakeoverGivesBackTheFileItselfUnderWhateverNameItHasNow`, `ARotatedLogFileIsGivenBackUnderTheNameItStillHas`); a file under an NFS client's hidden `.nfs` name counts as deleted (`AFileAnNfsClientRenamedOnDeleteIsGivenBackByItsPath`, the rename played locally), and a record of no file (`--log-file ""`) is given back without a probe or a warning (`GivingBackNoFileWarnsOfNothing`); a file a name reaches and that refuses the open (a renamed FIFO whose reader ended) is given back as no file, with a warning -- falling through to the record's path made a regular file of it (`ARenamedFifoWhoseReaderEndedIsGivenBackAsNoFile`); and a file is created at the record's path only where a regular file was (`taken_log_file::regular`, `log_file_is_regular`): macOS pins regular files only, so a renamed FIFO is found by no name there and was replaced by a regular file at its old path (run 49096171215; the test's FIFO reader opens and reads as `cat` does, since macOS's `poll()` reports a FIFO readable only while it holds bytes, never at its end), also after a give-back without a file, which keeps the record's flag (a second failed takeover created one, the review of d2a35c6); the record's path, a new file there, only when no name reaches the file or it was deleted. A start that joins by identity while the recorded path is gone records the name it used only without a pin (with one, its own named path serves; the rewrite made the holders follow a name they never named: `HoldersFollowThePathTheyNamedNotAJoinersName`, the review of ef7e6fd); `ARotatedLogFileIsGivenBackUnderTheNameItStillHas` runs with and without `/proc`. The check that a log file can be opened (`log_file_probe`) keeps it open until the log has opened it, without waiting on POSIX: closed at once, it ended a reader of a FIFO that stops at the FIFO's end (`cat`), and the log's own open then waited for a reader for ever under `g_common_log_mutex`; a FIFO nobody reads is refused by name, and a FIFO whose reader ended while another start took the log over is given back without a file, with a warning (`AFifoAsTheLogFileNeverHoldsTheProcess`, a death-test child with a watchdog, LF23; since 2026-12-18 a test seam called when a probe closes its descriptor, `set_log_probe_close_hook_for_testing`, waits there for the FIFO's reader, so a probe closed before the log's open is red every time -- 3 of 3 with the early close planted, where the reader had to be scheduled between the two before, LF48). The probe waits for the lease of a regular file to be broken, as `fopen` did (`EAGAIN` without waiting: `ALogFileUnderALeaseIsOpenedOnceTheLeaseIsBroken`), and calls a refusal a FIFO's only for a FIFO, naming the system's reason otherwise (`ASocketAsTheLogFileIsRefusedWithoutBeingCalledAFifo`). A server confirms its takeover on its own thread -- in its listening callback, and a router's measure or download worker before its role runs -- so that it comes before the thread gives its hold up (`AServerThatListenedKeepsTheFileItTookOverWhicheverThreadComesFirst`, `AWorkerRoleThatNeverListensKeepsTheFileItTookOverWhicheverThreadComesFirst`; the seam `set_started_hook_for_testing` holds the start until the server returned: red with the confirm on the starting thread after the hook -- one before it comes first almost always, which no seam can hold); a server start that throws before its thread holds the file gives it back (`server_log_file_hold`); and a common_log call that throws leaves the records as they were (the reviews of 5db82e2b and 264d9c88). Applies after `0093` (same file). **Guard:** `CApiLogFile.TheFileOfLlamaArgLogFileIsOpenedAfterTheParseAndSharedByItsHolders` (a model logging into the file of the variable, then a load refused for its argv: the file was emptied and closed and the model's later lines lost; a second load with the variable and one whose `--log-file` replaces it keep the file; freeing the second holder, a load of a missing model file and a router that fails while it is created leave it open for the first; a variable naming a file in a directory that does not exist refuses the load -- red before: the model loaded without its log, and the three closed the file). Not filed upstream. **Drop-check:** goes when the engine no longer parses in the process of the models it loads, or upstream applies the variable only after a successful parse. |
| `0110-vendor-wuffs-a-picture-the-decoder-does-not-write-is-black.patch` | **A picture Wuffs does not write is black, not the heap's content.** Since b13206 (#34268) mtmd decodes images with Wuffs through its stb_image drop-in (`wuffs_drop_in__stb__load1`, `vendor/wuffs/wuffs-v0.4.c`), which allocated the pixel buffer with `malloc`; Wuffs' JPEG decoder accepts SOI, a frame header and EOI -- a frame without a scan -- and returns success without writing a pixel, so the picture was whatever the heap held there (under glibc the pixels of the image decoded before it, of another request; valgrind reports the uninitialised bytes), and it went to the vision projector. stb_image refused such a file since 2.33 (b12861). The buffer is allocated zeroed: such a picture is black, the same every time. The file is marked `-diff` in upstream's `.gitattributes`, so the patch is written with `git diff --text`. **Guard:** `MtmdImages.AJpegWithoutAScanIsABlackPictureAndNoHeapContent` (a white 8x8 picture decoded and freed, then an 8x8 JPEG without a scan through `mtmd_helper_bitmap_init_from_buf`: 185 of 192 bytes the white picture's without the patch, every byte 0 with it); `CApiVision.AGifOfAnLzwCodeSizeAboveEightIsRefusedAndAJpegWithoutAScanIsAnswered` holds the request path (the GIF refusal is Wuffs' too). Not filed upstream. **Drop-check on every bump:** read `wuffs_drop_in__stb__load1` -- once the pixel buffer is zeroed, or a frame without a scan is refused (Wuffs or mtmd's `wuffs-image.c`), drop the patch. |
| `0111-server-router-and-service-paths-read-utf8.patch` | **Windows: the router's and the service's paths are read as UTF-8 again.** b13517 (#35218, "server: drop u8path()") converts the narrow strings of `tools/server/server-models.cpp` (`same_path()`, `check_router_options()`, `server_models::spawn()`'s cwd and the model's stem) and `server-service.cpp` (the service socket) to `std::filesystem::path` directly: upstream's executables select UTF-8 with an app manifest, a library inside `java.exe` cannot, so MSVC reads them in the active code page and a path outside ASCII names another file. The patch puts the `u8path()` calls back, the identity elsewhere, and reads the three that become a string again (an option's value and a spawn's model joined to the cwd, a model's stem) with `u8string()`: until 2026-12-24 it used `string()` there, which gave their consumers (`ggml_fopen`, the worker's command line, JSON) code-page bytes, or threw for a character the code page lacks, where the unpatched round trip through one code page keeps the bytes on a single-byte one (found by the retrospective of the b13673 bump, by reading; not run on Windows). Same class as `0024`-`0030` and `0039`. **No guard can be red:** the service socket and its spawn route are reached only by `CApiServer.AnEmbeddedRouterServesItsServiceSocketAndStopsThroughIt`, which runs on POSIX (TODO.md). Not filed upstream. **Drop-check on every bump:** once the five sites no longer convert a narrow string, drop the patch. |
| `0112-llama-a-pooling-type-saved-as-unspecified-reads-as-unspecified.patch` | **A file saved with an unspecified pooling type loads.** Since b13528 (#35171) the loader refuses a pooling type above `LLAMA_POOLING_TYPE_RANK` ("invalid pooling type %u") and the saver no longer writes an unspecified one. Every file `llama_model_save_to_file` wrote before -- a fine-tuning output (`jllama_finetune`, `LlamaTrainer`) of a model without a pooling type, and a quantization of it, which copies the key -- carries `<arch>.pooling_type` `0xFFFFFFFF` and stopped loading. The patch reads that one value as unspecified (`src/llama-model-loader.cpp`), as every version before did; any other value above RANK stays refused. **Guard:** `CApiLoadErrors.APoolingTypeSavedAsUnspecifiedLoadsAndOneOutOfRangeIsRefused` (`tiny_model_spec::extra_u32`; the file loads and answers as the model without the key, 7 is refused by name; red without the patch). Not filed upstream. **Drop-check on every bump:** once the loader reads `0xFFFFFFFF` as unspecified itself, drop the patch. |
| `0113-common-a-dflash-draft-whose-window-does-not-bound-every-layer-is-refused.patch` | **A DFlash draft with hyper-connections whose window does not bound every layer is refused, not asserted on.** A DFlash draft that carries `dflash.hyper_connection.count` (DeepSeek-V4.1's DSpark, b13145, #33578) and a sliding window has its drafts bounded by the window, and the DFlash driver (`common/speculative.cpp`) asserted that every layer uses it: a GGUF with the key and a full-attention layer ended the process when the server set up speculative decoding. The set-up throws now, and the server runs without the draft. **Guard:** `CApiInkling2.ADFlashDraftWithHyperConnectionsAndAFullAttentionLayerIsRefusedAndTheProcessGoesOn` (the generated DSpark draft with the key at 0, the plain backbone, and a sliding and a full layer: the model answers what the target answers alone and drafts nothing; an abort of the test process without the patch). Not filed upstream. **Drop-check on every bump:** read the `is_swa_bounded` block of the DFlash driver's `init()` -- once it refuses such a draft without an assertion, drop the patch. |
| `0114-server-the-service-stop-and-lease-threads-do-not-outlive-the-router.patch` | **An embedded router's service threads do not outlive it.** With `--service-sock` (b13177) two requests answer with a detached thread: the end of the last lease of `GET /service/logs?follow=1&lease=1` unloads the model through the router's models manager (`server_service_lease_end`, b13446, #34350), and a lease ends when its log stream ends -- which a stop of the router does, so the thread used the manager after `server_run_router()` had returned and destroyed it; and `POST /service/stop` stops the router 200 ms after its answer, so a host that stopped the server itself in that time and started another one had the new one stopped. Both threads belong to the service now (`server_service_leases::threads`, of which a finished one is joined when the next one starts; a stop thread waiting on a condition variable); `server_service::shutdown()` cancels the pending stop and joins them, and the destructor does the same after it stopped the listener, should an exception have skipped `shutdown()`. Two test seams: `server_service_set_lease_end_hook_for_testing`, `server_service_set_stop_delay_for_testing`. **Guards** (POSIX, each in a process of its own): `CApiServer.ALeaseThatEndsWhileTheRouterStopsDoesNotOutliveIt` (`jllama_server_main` as the worker; the lease thread runs while the router is still there, red without the join) and `CApiServer.AServiceStopTheHostOvertookLeavesTheNextServerRunning` (the delay at 1.5 s, the router stopped and started again within it; red without the cancel). Not filed upstream. **Drop-check on every bump:** read `server_service_lease_end` and `post_stop` in `tools/server/server-service.cpp` -- once neither detaches its thread, drop the patch. |
| `0115-common-an-encoder-decoder-contexts-memory-probe-needs-no-encoder-output.patch` | **An encoder-decoder model loads without the warmup.** The server's load asks `common_context_can_seq_rm()` (`common/common.cpp`) whether its context removes part of a sequence, and the probe decodes two tokens; an encoder-decoder model (Cohere Transcribe 2.0, b13189; T5) decodes only after `llama_encode` -- its cross attention reads the encoder's output, and a decode before it asserts (`GGML_ASSERT(!cross->seq_ids_enc.empty() && "llama_encode must be called first")`). The warmup encodes first, so a load with it worked, and one with `--no-warmup` (`ModelParameters.skipWarmup`) ended the process. The probe answers partial removal for such a context without decoding -- its decoder keeps a KV cache, the answer the probe gives after a warmup. **Guard:** `CApiCohereAsrLoad.AnEncoderDecoderModelLoadsWithOneSlotOnly` and the `CApiCohereAsr` suite, which load the generated Cohere pair without the warmup (an abort of the test process without the patch). Found by the Cohere generator. Not filed upstream. **Drop-check on every bump:** read `common_context_can_seq_rm()` -- once it no longer decodes before an encoder-decoder model was encoded, drop the patch. |
| `0116-common-a-parse-moves-none-of-the-users-config-files.patch` | **A parse moves none of the user's config files.** Since b13588 (#35229) the user's config file is `$XDG_CONFIG_HOME/llama/config.ini` (`%APPDATA%\llama`), and `common_params_apply_system_config` (`common/arg.cpp`) moved the legacy `llama.cpp` directory's `config.ini` there on every parse while the new one does not exist (`migrate_legacy_config`). In this library a parse runs at every model load and server start, so the first program on the machine that loads a model through it moved a file that belongs to the user and to the llama.cpp tools installed beside it: an older llama.cpp, or an older jar of this library, lost its config. The call is left out; upstream's own fallback reads the legacy file where it is while the new one does not exist, as upstream does when the move fails. The service's files (`service.json`, `service.lock`) moved with the same commit to llama's data directory, `$LLAMA_HOME` else `~/.llama` (`%LOCALAPPDATA%\llama`); the service writes them there as before, and finds an older build's running service in the legacy directory. **Guard:** `CApiParseErrors.TheUserConfigFilesAreReadAndNoneIsMoved` (a death-test child with the user's config directory pointed at a temporary one: the new file wins over the legacy one, and a legacy file alone is read and stays where it is, with no new directory created; moved without the patch). Not filed upstream. **Drop-check on every bump:** read `common_params_apply_system_config` -- drop the patch once upstream moves no file in a parse, or an embedding host can turn the move off. |
| `0117-llama-plamo2-keeps-the-sequences-of-a-batch-apart.patch` | **PLaMo 2 keeps the sequences of a batch apart.** Its Mamba layer (`build_plamo2_mamba_layer`, `src/models/plamo2.cpp`) permuted the projected input of a ubatch of several sequences to token by token and read it as one sequence after the other, so two requests a server evaluated in one decode were both answered from each other's tokens (the first token's logits up to 2.4 off on the generated model); and it wrote the scan's last states at `kv_head * n_seqs` instead of `kv_head`, so two sequences behind a third one ended the process at `ggml_view_1d`'s assertion, or overwrote another cell where the cache was larger. One sequence at a time was right. The permutation is left out and the offset counts the cells once. Found by the generated PLaMo 2 of 2026-12-24. **Guard:** `Plamo2.SeveralSequencesInOneBatchAnswerAsEachAlone` (`test_plamo2.cpp`: two in one batch, and two behind a third one; red with either half taken out, the second an abort) and `CApiPlamo2.TwoSlotsAtOnceAnswerAsEachAlone`. Not filed upstream. **Drop-check on every bump:** read `build_plamo2_mamba_layer` -- once `zx` keeps the sequences one after the other and the offset of `ssm_states_all` is `kv_head` without `n_seqs`, drop the patch. |
| `0118-llama-an-indexer-key-length-that-is-no-multiple-of-64-fails-the-load.patch` | **An indexer key length the rotation cannot take fails the load, not the process.** DeepSeek's sparse attention keeps the keys of its lightning indexer rotated by a Hadamard matrix of 64 at least (`llama_kv_cache`, `lid_k_hdmd()`: DeepSeek-V3.2 and V4, GLM-5.2 and 5.4, dots3note, Mistral Large 4), and `<arch>.attention.indexer.key_length` was read unchecked: a value that is no multiple of 64 failed `ggml_mul_mat`'s assertion when the first graph was built, so a damaged GGUF ended the process. `load_hparams()` (`src/llama-model.cpp`) throws after the architecture's hyperparameters are read, naming the key; 0 is refused too. The real models have 128. **Guard:** `CApiGlmDsa.AnIndexerKeyLengthTheRotationCannotTakeFailsTheLoadByName` (generated GLM-5.2 and GLM-5.4 files with 32 and 96, and an override to 0; an abort without the patch). Not filed upstream. **Drop-check on every bump:** read `n_rot_k` in `llama_kv_cache`'s constructor and the indexer keys of the architectures whose `lid_k_hdmd()` is true -- once such a length is refused at load, drop the patch. |
| `0119-common-a-host-can-observe-the-errors-its-thread-logs.patch` | **A load the server refuses names its reason.** `server_context::load_model()` returns false and only logs why (`SRV_ERR`, a line of `common_log`, which reaches a sink on the log's worker thread), so a decision model with a token it cannot use, an encoder-decoder with two slots or a projector that does not load was "could not load model from given file path" alone. `common_log_set_error_observer(fn)` (`common/log.{h,cpp}`) names a function `common_log_add()` calls with the text of every ERROR line on the thread that logs it, before the line is queued and also while the log is paused; the engine (`server_error_scope` in `jllama_engine.cpp`) keeps the `srv` lines of a load on its thread and appends them to its error, after the loader's own reason (`load_error_scope`). A line the verbosity threshold drops (`-lv 0`) is not seen. Applies after `0014`, `0027`, `0040`, `0081`, `0100` and `0107` (same files). **Guards:** `CommonLogErrorObserver.SeesTheErrorsOfTheThreadThatLogsThem` (does not compile without the patch) and `CApiLoadErrors.ALoadTheServerRefusesNamesItsReason`. Not filed upstream. **Drop-check on every bump:** read `server_context::load_model()` -- once it hands its caller the reason, drop the patch and read that in `jllama_engine.cpp`. |
| `0120-llama-a-minimax-m3-indexer-that-cannot-run-fails-the-load.patch` | **A MiniMax M3 indexer that cannot run fails the load, not the process.** MiniMax M3's sparse attention ranks blocks of positions with an indexer whose hyperparameters were read unchecked (`src/models/minimax-m3.cpp`): `attention.indexer.block_size` 0 was a `GGML_ASSERT` while they were read; the graph pads the positions to whole blocks with `GGML_PAD`, a bit mask, so with blocks of 3 or 6 the 256th position had no block and the first prompt that long ended the process (measured); a block size or `top_k` above `INT32_MAX` is a negative int there; and an indexer whose head count is not the layer's key heads failed "MSA: one indexer head per GQA group" when the first graph was built. `load_arch_hparams()` throws naming the key. **Guard:** `CApiMiniMaxM3.AnIndexerLlamaCppDoesNotRunFailsTheLoadByName` (generated MiniMax M3.1 files; an abort without the patch). Not filed upstream. **Drop-check on every bump:** read `load_arch_hparams()` of `src/models/minimax-m3.cpp` -- once such a file is refused at load, drop the patch. |
| `0121-llama-a-quantized-file-names-no-alignment-it-does-not-have.patch` | **A model with an alignment of its own quantizes into a file that loads.** A GGUF may name the alignment of its tensor data (`general.alignment`, 32 without the key). `llama_model_quantize_impl()` (`src/llama-quant.cpp`) copied the key with the input's metadata and padded its output to 32 bytes -- gguf takes the alignment only from a file it reads --, so the quantization of a page-aligned model succeeded and nothing loaded the result ("tensor 'output_norm.weight' has offset 8704, expected 12288"). The key is left out of the output. **Guard:** `CApiShard.AModelWithAnAlignmentOfItsOwnLoadsWholeSplitAndQuantized` (red without the patch). Not filed upstream (`llama-gguf-split` pads to 32 bytes the same way, by reading). **Drop-check on every bump:** read the metadata copy of `llama_model_quantize_impl()` -- once the output is padded to the alignment it names, or the key is dropped, drop the patch. |

**Dropped patches** (`0001`, `0004`, `0005`, `0009`, `0010`, `0011`, `0012`, `0013`, `0016`, `0019`, `0043`, `0047`, `0061` (stb_image is gone since b13206), `0082` (b13234 checks a draft's target layers itself), and this project's own `0062` and `0086`, which `0094` replaced -- upstream fixed
each defect itself, or for `0016` added the model; `0019` is this project's own fix, merged upstream as #30505; `0001` went at b12014, when upstream removed the Windows argv substitution this project had reported as #26416) are recorded in [`docs/history/dropped-llama-patches.md`](docs/history/dropped-llama-patches.md):
why each went, and the runnable guards that stayed behind re-pointed at upstream's contract. Read the
matching note before reintroducing a patch for the same defect. **The standing drop-check on every
bump:** the applier detects "does not apply", never "upstream already fixed this" -- for each
remaining patch ask whether the *defect* is still there, not only whether the patch still applies.

**And read each drop-check's output rather than its exit code — both remaining ones (`0017`, `0018`) return
hits at every tag.** Each row above now says what its own output means, because the generic form of these
greps is not a true/false and reducing one to a boolean has the worst possible failure mode: it
deletes a fix that is still needed, silently, in the same commit that bumps the version. Measured at
b11639, while `0019` was still carried: its loose grep returned **3** hits (none in the branch it was about, while
`git apply --check` of the patch was clean — the two answers contradicted each other and the grep was the one that
was wrong; the sed over the `__ARM_NEON` branch alone printed nothing until b11760 and one line at b11761, which is
how that patch went, see `docs/history/dropped-llama-patches.md`), `0017`'s returns **4** at every tag because it
locates calls that exist either way, `0018`'s is **inverted** (a hit means the defect stands); `0016`'s was the
one clean true/false, and that patch went at the b11760 bump the way its row said -- upstream registered the
architecture at b11709, the applier fired on the file it would have created.
The same class cost a wrong answer once before, when a drop-check was run against a tag that did not
exist yet: `git show` returned an empty file, the grep found nothing, and "upstream has not fixed it"
was read out of a file that was never read. **A drop-check that cannot distinguish "no match" from
"nothing examined" has not been run.**

## Source archive: a release stays rebuildable without upstream

Every natives jar is compiled from the pinned upstream commit plus `llama/patches/`, a tree that
used to exist only transiently in each build job's `_deps/`. Two jobs of `publish.yml` keep it
(TODO.md, delivery roadmap, item 6):

- **`archive-llama-source`** (`.github/archive-llama-source.sh`): a full checkout of
  `ggml-org/llama.cpp` at the pinned commit (`JLLAMA_GIT_COMMIT`, else the tag; the commit count is
  checked against the number as the configure does), the applier run exactly as every build runs it
  (`cmake -P llama/cmake/apply-llama-patches.cmake`), `verify-patches-applied.sh` over the result,
  `.git` dropped, and the tree packed **reproducibly** (sorted, the commit's time as every mtime, no
  owner, `gzip -n`; measured: two packs of the same inputs hash the same) as
  `llama.cpp-b<nnnn>-jllama-<version>-src.tar.gz`, artifact `llama-cpp-source`. The tree keeps the
  applier's stamp `.jllama-patches-applied` (the commit it was patched at + every patch's hash).
- **`test-source-archive`** (gates both publish jobs): unpacks the archive and builds the static
  library with the tests from it through `-DFETCHCONTENT_SOURCE_DIR_LLAMA.CPP=<dir>`, then `ctest`.
  **FetchContent skips population entirely for an overridden source directory -- no download and no
  `PATCH_COMMAND`** (measured in `FetchContent.cmake`: "no population is required"), so the applier
  never runs there; the stamp is what proves the patches are in, and the job runs
  `verify-patches-applied.sh <dir>` against it before building. The applier itself also understands
  such a tree now: a non-git tree whose stamp names exactly the patches on disk with their hashes is
  "already applied", another patch set is a loud error (before, the legacy per-patch reverse check
  aborted on `0001`, carried until b12014, whose region `0006`/`0007` rewrote). The two build-info writers read the commit
  from the stamp when `.git` is absent (`jllama_archived_llama_commit` in `llama/CMakeLists.txt`), so
  `llama_build_info()` and `jllama-build.txt` of an archive build name `b<nnnn>-<commit>` rather than
  `unknown`. A shallow clone (git's `rev-parse --is-shallow-repository`, so a worktree counts too; e.g. a
  patched `git clone --depth 1` handed in the same way) gets the same treatment: its commit count is the
  clone's depth, so the number comes from `JLLAMA_GIT_TAG` and the commit from its HEAD, and the pin check
  compares that HEAD with `JLLAMA_GIT_COMMIT` instead of counting, so a shallow tree of another commit fails
  the configure (before 2026-12-05 `llama_build_info()` read `b1-<hash>` there and the pin check skipped it).
- The publish jobs sign the archive with the release key (`gpg --detach-sign --armor`, the key
  `setup-java` imported, the same passphrase name as maven-gpg) and collect it next to the Maven
  artifacts: a GitHub-only file of the signed publication, so the gate verifies its signature and
  `attest-*` covers it (see "Signed publication").
  A consumer rebuilds a release with `cmake -B build -DFETCHCONTENT_SOURCE_DIR_LLAMA.CPP=<unpacked>`.

## The C API: `jllama_api.h` over the engine (layer B)

[`docs/c-api.md`](docs/c-api.md) is the consumer-facing page; this is the layout. Three files
carry the one implementation behind both call paths into `libjllama`:

- **`src/main/cpp/jllama_context.hpp`** -- `jllama_context` (the handle both paths hold: the Java
  field's jlong, the C API's opaque `jllama_model *`), `erase_reader`, the user-reference release
  and `jllama_context_guard`, and `acquire_jllama_context(jllama_context *)` for a handle already
  known to be live. No JNI in it; `jni_helpers.hpp` includes it and adds the Java-field half
  (`acquire_jllama_context_impl`, under `g_ctx_mutex`).
- **`src/main/cpp/jllama_engine.{hpp,cpp}`** (`namespace jllama::engine`) -- the C++ over
  `server_context`: `load` (argv -> params, `--vocab-only`, the `--rpc` guard, upstream's models
  handler -- the downloads of `--model-url` / `-hf` and a draft's type, which the server example's
  parse leaves to `llama_server()` and the load ran itself only from 2026-11-19 on --, the control-vector
  check, what `common_init()` sets on common_log (not `common_init()` itself, TODO WN3), the worker thread -- a plain thread now, nothing on it calls into a host), `free` (closing flag, the
  readers cleared, wait for `users == 0`, terminate, join, delete; its first step alone is `interrupt`, the C API's `jllama_model_interrupt`, for a host
  that waits for its calls in flight before it frees), `wake_server` /
  `wake_and_get_meta`, `parse_oai_chat_params`, `populate_completion_task`, `wake_and_post`,
  `blocking_completion` (the body's `stream` forced off: the chunks of a streamed answer share one
  index, and the blocking wait aborts at the second), `streaming_request`, `stream_next`, `task_release`, the three chat
  operations over JSON text, `set_log_sink` (the swap mutex lives here). Errors are exceptions:
  `jllama_invalid_request` (400), `jllama_interrupted` (a wait cut by `free`), `std::runtime_error`.
- **`src/main/cpp/jllama_api.{h,cpp}`** -- the `extern "C"` shell: `jllama_status` codes, a
  thread-local `jllama_last_error()`, malloc'd strings (`jllama_string_free`), every call inside the
  user-reference guard and under the "C" numeric locale of its thread (`numeric_locale.hpp`: llama.cpp
  reads and writes numbers of the argv and of chat templates through `LC_NUMERIC`, which a JVM takes
  from its environment; the load and the server's worker thread run under it too -- per thread with
  glibc/musl and Windows, without copying its base on macOS, whose `newlocale` copies the base and leaves
  it to the caller (a `duplocale` leaked one locale object per call until 2026-11-19), and a no-op on
  Android, where bionic formats every number in "C"), `JLLAMA_API` export macro (`JLLAMA_BUILD` -> dllexport; the ELF/Mach-O
  export lists already let `jllama_*` through), `jllama_api_version()` =
  `JLLAMA_VERSION_STRING`, the pom version `cmake/jllama-build-info.cmake` resolves
  (`JLLAMA_VERSION_RESOLVED`).
- **`src/main/cpp/backend_modules.{hpp,cpp}`** -- `jllama::load_backend_modules()`: the ggml modules next
  to the library of a modular build (by directory, on Android by soname), once per process. `JNI_OnLoad`
  calls it, and so does every C API function that needs a backend before it touches one
  (`jllama_model_load*`, the quantizer, imatrix, trainer, TTS, RPC server, the embedded server, the MoE
  switch): a C or FFM host has no `JNI_OnLoad`, and ggml's own `ggml_backend_load_all()` searches next to
  the executable and in the working directory -- a C program linked against a library jar found no
  backend until 2026-11-19. The ctest `c_abi_implicit` (every modular build job) runs `test_c_abi.c`
  without its own module load, from a directory that is not the natives directory; its first C API call
  is `jllama_rpc_server_stop()` without a serve, a no-op that failed until 2026-12-06 because it resolved
  the RPC module's entry point before the modules were loaded (measured red and green in a local modular
  build).

**Every wake is given back (b12387, upstream #32133).** `server_queue::wait_until_no_sleep()` counts its caller as
in flight, and the idle timer of `--sleep-idle-seconds` does not fire while that count is positive; the caller owes
a `release_inflight()`. The engine therefore wakes the server only through `jllama_hold_server_awake()`
(`jllama_context.hpp`), which keeps one count per call, and `jllama_context_guard` -- the user reference every
C API call, every `LlamaModel` entry point and the attach server hold -- gives it back when the call ends. A wake
outside that helper keeps a model with an idle timeout loaded for good after its first request, silently;
`CApiSleep` is the guard (red with the bare call: the model never slept again). **The count belongs to the call's
guard, not to the thread** (since 2026-12-07): calls nest on one thread -- a request decodes its media on its own
thread (`patches/0094`), and a host's video decoder may call the library from there -- and a count kept per thread
was given back by the nested call, so the model fell asleep and freed the projector under the request's running
tokenization (`CApiVideoDecoder.ACallOfTheDecoderIntoTheLibraryKeepsTheModelAwakeForTheRequest`, a segmentation
fault before).

**`jllama.cpp` is the shell for Java.** Every `LlamaModel` and `LlamaQuantizer` entry point calls
the C API and maps a status with `throw_api_status` (`INVALID_REQUEST` -> `InvalidRequestException`,
else `LlamaException`); the out-strings cross through `api_string`, the task ids through
`api_task`. The file holds no server logic any more -- the old dispatch helpers, the batch and
result checks, the indexed token tasks and `post_and_wait` live in the engine. The same holds for
the other JNI files: `native_server.cpp` (`NativeServer`) is a shell over `jllama_server_*`, whose
engine is `native_server_engine.{hpp,cpp}` (compiled on every platform but Android, with
`JLLAMA_HAS_NATIVE_SERVER` guarding the C functions in `jllama_api.cpp`); `rpc_bridge.cpp`
(`RpcServer`) over `jllama_rpc_server_*` (rpc_support.hpp); the `TextToSpeech` entry points in
`jllama.cpp` over `jllama_tts_*` (`tts_engine.{h,cpp}`); `LlamaQuantizer`'s four over `jllama_quantize_imatrix`
(the engine's `quantize`), `jllama_quantize_target` (its `quantize_to_target`), `jllama_imatrix` (`imatrix_engine.{h,cpp}`, which loads its own model and, like every
entry point that does, calls `exclude_stale_devices`) and `jllama_imatrix_merge` (the same file's `merge`: no model, upstream's `common_imatrix_load` for GGUF and the legacy format); `train_engine.cpp`'s one entry point over
`jllama_finetune` (`finetune_json`, the parse it used to do itself). `REQUIRE_SERVER_CONTEXT` stays
on every `LlamaModel` entry point: it reads the handle from the Java field under `g_ctx_mutex`,
which is what makes `close()` safe against a racing call; the C API acquires a second, nested user
reference on the raw pointer (the attach server holds one for its worker's lifetime). **A new native method of
`LlamaModel` is written as an engine function plus a `jllama_*` function plus a JNI shell, in that
order** -- the Java side never gets logic the C side lacks again.

**The header ships in every library directory**, named in `jllama-files.txt` so the loader extracts
it next to the library and never loads it (the static platforms get a one-line `jllama-files.txt`
for exactly that; without the list the merge step derives every unlisted file into
`jllama-extras.txt`, which `LlamaLoader` `System.load`s). **On Windows the import library
`jllama.lib` ships the same way** (`ARCHIVE_OUTPUT_DIRECTORY` of `jllama` is the natives directory
and the list names `$<TARGET_LINKER_FILE_NAME:jllama>`), so a C consumer links it instead of
resolving the entry points with `GetProcAddress`. `verify-native-deps.py` looks at library
suffixes only, and the merge step's "nothing else" rule applies to module directories only.

**Tests.** `src/test/cpp/test_c_api.cpp` drives the C API compiled into `jllama_test`
(`jllama_engine.cpp` + `jllama_api.cpp` are in its source list, with the same two definitions) over
a tiny random llama-architecture GGUF it writes itself -- hermetic, so it runs in every `C++ Tests`
job without `fetch-models`; the output of a random model is noise, the contract is what is
asserted. `test_c_abi.c` (the modular jobs' `c_abi`) links the shipped `libjllama` and resolves
`jllama_api_version` / `jllama_build_info` through its exports, holding the build info's number to the
`llama.cpp=` line of the directory's `jllama-build.txt` (`llama_build_info()` itself is llama-common,
static and hidden inside `libjllama`, so a plain-C consumer cannot compare against it). `src/test/c/jllama_server_main.c`
(target `jllama_server_main`, every test build but Windows) is a llama-server over the C API linked against the static
build's `libjllama`: the worker program of the router tests whose roles run in a process of their own. And every model-backed Java test of
the migrated entry points runs through the C API.

## RPC backend: `--rpc` client and the in-JVM `RpcServer`

llama.cpp's RPC backend (`ggml-rpc`) is compiled into **every library jar** with `GGML_RPC=ON` forced
in `llama/CMakeLists.txt` (a GPU module jar has `GGML_RPC OFF`: the module is in the library jar it
joins). On the static platforms it stays inside the **one** `jllama` library:
`ggml_add_backend_library` makes `ggml-rpc` a static library linked into `ggml`, and its
registration is compiled in (`GGML_USE_RPC`); on the modular platforms (`GGML_BACKEND_DL`, see
"Modular natives") `libggml-rpc.so` / `ggml-rpc.dll` is a module next to the library that
`JNI_OnLoad` loads with the CPU modules; the entry points are resolved through
`ggml_backend_reg_get_proc_address` in every build for that reason. Client and server live in the same file, so the flag brings both.

**No new runtime dependency — and this is enforced, not assumed.** The transport is plain TCP:
BSD sockets from libc/libSystem/bionic, Winsock on Windows (`jllama.dll` already imported
`WS2_32.dll` through cpp-httplib). `GGML_RPC_RDMA` is forced **OFF**: upstream turns it on whenever
the *build host* has `libibverbs` (Linux) or `librdma` (Apple), which would make `libjllama.so` need
`libibverbs.so.1` at load time and fail on every machine without rdma-core; it cannot be linked
statically in a useful way either (it `dlopen`s its hardware providers), and upstream's own CMake
comment says the Apple weak link does not survive a static `ggml-rpc`. **`.github/verify-native-deps.py`**
(the `package` job; the code and its tests are `.github/buildcheck/nativedeps.py`) reads each shipped library's dependency list straight from the file — ELF
`DT_NEEDED`, PE import table including Windows arm64 (which binutils cannot read), Mach-O load
commands — and holds every library directory (`cpu`, `metal`) and the Android OpenCL module to an
exact per-directory allowlist (the other GPU directories only to a denylist, since they need their
vendor runtime). A new CPU
directory without an allowlist fails too. (That every build arrived is the merge step's check against
`natives.csv`.) **It found a pre-existing defect on its first run**: the macOS dylib linked Homebrew's
`openssl@3` (`/opt/homebrew/opt/openssl@3/lib/libssl.3.dylib` + `libcrypto`), so it did not load on a
Mac without that formula. Fixed in 6.0.0 by linking BoringSSL statically (see "HTTPS: BoringSSL,
statically" below); the allowlist no longer carries those paths, so their return reds `package`.

**Two steps around every parse (`src/main/cpp/rpc_support.hpp`).** ggml's backend registry
is process-wide and has no unregister, so an RPC server registered by one `--rpc` load stays a
device for the life of the JVM — and llama.cpp's default device selection puts RPC devices *first*.
In `LlamaModel`'s load and in `NativeServer`'s start (attach mode parses only HTTP args and only
registers):
1. **before the parse**, `jllama::rpc::register_requested_servers()` registers every endpoint of
   `--rpc` and of `LLAMA_ARG_RPC` (which a parse applies before the argv), and an unreachable one throws
   `std::invalid_argument` naming it → `LlamaException` (instead of upstream's generic parse failure).
   An endpoint registered before is asked for its device count (`ggml_backend_rpc_get_device_count`,
   which `patches/0015` puts into the proc-address table), since ggml-rpc answers it from its cache even
   when its server has gone away. **All of it runs before the engine takes the log lock, and the parse
   sees the argv without its `--rpc` pairs (`without_rpc_options`)**: the parse runs under
   `g_common_log_mutex`, and upstream's `--rpc` handler registers -- connects to -- every server it sees,
   so a slow server held every `setLogger` and every other load for its connect (until 2026-11-19
   `patches/0015` re-checked the cache hit inside `ggml_backend_rpc_add_server`, under that lock;
   `LLAMA_ARG_RPC`'s servers were registered there for the first time).
   `CApiRpc.ALoadWithASlowRpcServerDoesNotHoldTheLogLockWhileItConnects` measures it through a TCP proxy
   that delays the first connections. Every change and every read of ggml's device registry in
   `rpc_support.hpp` holds `registry_mutex()` (ggml's registry has no lock), and the engine's parse takes
   it before the log lock (llama.cpp's own reads in a concurrent load are not covered, TODO.md). **No
   connect runs under that mutex** (since 2026-12-06, TODO R2): `register_server` calls ggml-rpc's
   `ggml_backend_rpc_add_server` without it and takes it only for `ggml_backend_register`, and
   `patches/0070` bounds ggml-rpc's handshake (`GGML_RPC_HELLO_TIMEOUT_MS`, default 10 s), so a server
   that accepts and never answers fails its load after the deadline while every other load goes on
   (`CApiRpc.AnRpcServerThatNeverAnswersFailsTheLoadInTimeAndHoldsNoOtherLoad`, POSIX). ggml-rpc's own
   locks (`get_dispatcher`, `add_server`) still serialise its connects, for at most the deadline. The argv is read by
   position, as the parse reads it (`argv_options.hpp`: the parse's option table says how many values each option
   takes, so a value of another option that reads `--rpc` is that option's value; by name until 2026-12-08, as the
   engine's `--vocab-only`, `--log-file`, `--log-disable` and file-option scans were); an empty entry
   (`--rpc a:1,`) is refused, as upstream's split keeps it;
2. **after the parse**, `jllama::rpc::pin_devices()` sets the load's devices in its parsed params, at
   **every** load: `common_params::devices` to the list llama.cpp's default (`src/llama.cpp`,
   `llama_prepare_model_devices`) would take minus the RPC devices this load did not ask for
   (`default_devices`: the requested RPC devices first, GPUs with duplicates by `device_id` dropped, the
   integrated GPUs of the first one's backend only and only without a discrete GPU, `{nullptr}` = CPU only;
   `--split-mode tensor`: every GPU and iGPU whose buffers are not the CPU's -- OpenVINO gives the devices it does not run on the CPU's since b13646 --, `tensor_split_devices`), and the **multimodal projector's**
   device by clip's own rule (`mmproj_default_device`: the first GPU in registry order, else the first
   iGPU, else the CPU -- clip does not use the device list, and RPC devices are type GPU and registered
   after every local backend). A device list the caller named (`--device`, `LLAMA_ARG_DEVICE`) is kept,
   and the parse made the projector follow it; a projector device the caller named (`--mmproj-device`,
   `MTMD_BACKEND_DEVICE`) or kept on the CPU (`--no-mmproj-offload`, `LLAMA_ARG_MMPROJ_OFFLOAD`) is kept.
   The draft model follows `params.devices` unless it has a list of its own. Pinned at every load and
   not only when an RPC device is stale, because a wake from the idle sleep loads the model again over
   the same params: with no device named it took llama.cpp's default then, every RPC server registered
   since in front, and one that had gone away ended the process
   (`CApiRpc.ASleepingModelWakesOnItsOwnDevicesAndNotOnAnRpcServerRegisteredWhileItSlept`, TODO R1); a
   wake whose pinned RPC server does not answer is refused by name (`hold_awake`,
   `CApiRpc.AModelWhoseRpcServerWentAwayWhileItSleptIsNotWokenAndTheProcessGoesOn`). **Until 2026-11-29
   this step appended `--device` / `--mmproj-device` to the argv text**, which made the parse call
   `ggml_backend_load_all()` (every ggml module in the working directory and next to `java`, TODO R4) and
   reached router mode's workers, which number their RPC devices themselves
   (`CApiServer.ARouterHandsItsWorkersItsArgvWithoutADeviceListOfItsOwn`, TODO R5); the argv is never
   changed now.

**Entry points that build `common_params` themselves need the same guard, and it is easy to
forget.** `TextToSpeech` (`tts_engine.cpp`) and `LlamaTrainer` (`train_engine.cpp`) never parse an
argv, so `pin_devices` never sees them; they call `jllama::rpc::exclude_stale_devices(params.devices)`
(same selection, applied to the null-terminated device vector; TTS also applies the mmproj answer
to its `mtmd_context_params`). Found in CI, not by reading: `RpcIntegrationTest` followed by
`TtsIntegrationTest` in one fork aborted the JVM in `get_dispatcher()` while `common_fit_params`
built a context over the gone server — `RpcIntegrationTest` now ends with a `TextToSpeech` load
that pins it (verified red with the call removed). **A new native entry point that calls
`common_init_from_params` must call it too.** And a llama model llama.cpp builds itself does not pass
through either: mtmd's speech pipelines build theirs from the mmproj (`mtmd_owned_llama_load`), which
took every registered device when kept on the CPU until `patches/0037` gave it the empty list.
The selection rules are pure functions over a descriptor list (unit-tested with literals in
`test_rpc.cpp`); only `registered_devices()` / `register_server()` touch ggml. `RpcIntegrationTest`
pins the end-to-end reason: a model over RPC, the server stopped, then a load **without** `--rpc` in
the same JVM — which would offload to the stopped server and abort without step 2.

**`RpcServer` (root package) + `RpcServerNative` (`rpc_bridge.cpp`).** The native calls live in the
package-private `RpcServerNative`, behind the `RpcServer.Backend` seam, so `RpcServer` itself loads
without `libjllama` and its whole Java-side lifecycle is tested with a fake backend
(`RpcServerLifecycleTest`) — the analysis build (SonarCloud, no native library) sees it covered, and a
new lifecycle branch cannot hide behind "needs natives". The in-JVM `rpc-server`: ggml's blocking
`ggml_backend_rpc_start_server()` runs on a daemon Java thread, `close()` calls
`ggml_backend_rpc_stop_server()` (patch `0015`) through `jllama_rpc_server_stop()` -- which keeps a
stop issued during the serve call but before ggml binds the socket (ggml clears its own flag there)
and returns once the serve has, so the FFM and C callers get what `RpcServer`'s Java retry gave the
JNI path alone (F241); every serve call has an id, a stop is for the serves in progress when it is
made and waits for those only, so a serve started while the stop still waits (a restart from
another thread) is neither told to stop nor reached by the repeated ggml stop, which is issued under
the registration mutex (F271) -- and `start` waits for
`ggml_backend_rpc_server_listening()` so a bind failure is a `LlamaException` rather than a silently
dead thread. It serves every accelerator, else the CPU — **never an RPC device**
(`jllama::rpc::server_devices()`), which in a JVM that is also a client would forward to itself.
The overloads taking a device list (`--device` on the command line, upstream `rpc-server -d`) serve
named devices instead, resolved **before** the server thread starts so an unknown name is a
`LlamaException` listing the available ones. That was not a convenience: until b12931 ggml-rpc's client
answered every `supports_op` with `true`, so a served device that could not run an operation **aborted
the process** — the macOS CI runners' paravirtual Metal GPU has no `MUL_MAT` and took the first CI run
down that way. Since b12931 (#32532, protocol 11.0.0; 12.0.0 since b13331, #34414, a request of the op and its sources alone) the client asks its server per op
(`RPC_CMD_SUPPORTS_OP`, cached per device) and the scheduler keeps such an op off the RPC device
(`RpcLoopback.TheDeviceAnswersSupportsOpAsTheServedDeviceDoes`). **Every test that computes over RPC still
serves `CPU`** (C++ `loopback_server`, `RpcIntegrationTest`): what they test is the transport, not the
device behind it.
**`RpcServer` is the first entry point that loads the library before `LlamaModel`, which exposed a
loader defect** (fixed in `LlamaLoader.runOnceOnThisThread`): `JNI_OnLoad`'s `GetFieldID` on
`LlamaModel` initializes that class, whose static block re-entered `LlamaLoader.initialize()` on the
loading thread — the lock is reentrant, so a second complete load ran while the first was inside
`System.load`, clearing the temp files and, with every GPU jar on the classpath, extracting every
backend again over the library being loaded. The RPC smoke timed out on it (the doubled extraction
of the CUDA/ROCm/SYCL libraries, then still complete libraries); it now waits 300 s like the other
smoke and fails if the backend is selected more than once. Since 6.0.0 `initialize()` is also idempotent
after its first success (a changed `lib.path` or `backend` is named once on stderr and takes effect only
in a new JVM; F264); `BackendLoadTest` drives repeated loads through the package-private
`LlamaLoader.resetForTesting()`. **Since 2026-11-29 `JNI_OnLoad` does not touch `LlamaModel` at all** (TODO
Ld1): HotSpot's `FindClass` initializes a class as `GetFieldID` does, and a load another class started
(`TextToSpeech`, `RpcServer`, `LlamaQuantizer`, ...) held the loader's lock inside `System.load` while
`JNI_OnLoad` waited for `LlamaModel`'s static block on a second thread, which waited for that lock --
a deadlock at startup, reproduced by `LoaderClassInitDeadlockTest` (a child JVM, the two threads in
that order through the package-private `LlamaLoader.initializeForTesting`). `jllama.cpp` looks the `ctx`
field up from the object's class at the first native call of a `LlamaModel` (`model_pointer_field`),
where the class is initialized; the re-entry guard stays for any other class `JNI_OnLoad` might
initialize.
**Single instance per process** (ggml keeps the server state in globals). `startLocal` binds
loopback only; `startOnNetwork` is the explicit, warned opt-in, and binding needs an IPv4 literal
(the server uses `inet_addr`). Endpoints on the client side are `value.RpcEndpoint`
(`host:port`, IPv4 or host name — the transport has no IPv6, and upstream's parser would cut an IPv6
literal at its first colon). `main()` is the command-line form
(`java -cp <jar> net.ladenthin.llama.RpcServer --port 50052`). **Port 0 serves on a port the system
picks** (since 2026-12-07, TODO X1-13), which `getEndpoint()` names (`RpcServer.Backend.port()`, the C
API's `jllama_rpc_server_port()`, ggml-rpc's `ggml_backend_rpc_server_port()` from `patches/0015`,
`FfmRpcServer.port()`): a port probed for and found free can be taken by another program before the
server binds it, so every RPC server of the tests starts on 0 -- except the COMM_INIT peer listener of
`test_rpc_comm.cpp`, whose port the client names.

**Tests, by layer.** C++ `test_rpc.cpp` (28, every platform in `C++ Tests`): selection rules plus the
real client/server over loopback. Java: `RpcEndpointTest`, `RpcServerOptionsTest` and `RpcServerLifecycleTest` (pure; the last one
drives start/stop, bind failure, start timeout, interrupt and the single-instance slot over a fake backend),
`RpcServerTest` (native, model-free: lifecycle, restart on the same port, single instance, bind
failure, unreachable `--rpc` load), `RpcIntegrationTest` (draft model: layers on the RPC server
proven from the load log's `model buffer size` line naming the endpoint, then the stale-server
load). CI: `.github/smoke-rpc.sh` in the `linux-x86-64` row of `smoke-natives` runs **two JVMs from the
published jars** (the smoke set) — `RpcServer` in one, the default `NativeServer` with `--rpc` in the other — and requires a
chat completion, the RPC model buffer in the log, an accepted client on the server, and a clean
non-SIGABRT failure naming the endpoint for a server nobody runs.

**One visible side effect, deliberate:** `llama_supports_gpu_offload()` is `true` on a CPU-only
build now (upstream ORs in `llama_supports_rpc()`), so `-ngl` no longer prints "no usable GPU found"
there and the load log shows "offloading N layers to GPU" lines even when every layer stays on the
CPU. Nothing else reads it (checked at b11222: `common/arg.cpp` warnings + one `llama-model.cpp` log
block), and upstream's own release binaries, which all build with `GGML_RPC=ON`, behave the same.

**Known limits (in `TODO.md`):** a server lost *mid-inference* still aborts the process (upstream has
no error path for it); Android needs the app's `INTERNET` permission even on loopback, which the AAR
deliberately does not request; the server serves one client at a time; no authentication or TLS.

## HTTPS: BoringSSL, statically

Every desktop natives jar can fetch a model from an `https://` URL (`--model-url`, `-hf`, the
`ModelParameters` setters behind them) and serve the embedded server behind its own TLS certificate
(`--ssl-key-file` / `--ssl-cert-file`). The SSL library is **BoringSSL, built from source and linked
statically** -- `LLAMA_BUILD_BORINGSSL ON` in `llama/CMakeLists.txt` (the "HTTPS" block), the flag
upstream's own release builds pass; upstream's `vendor/cpp-httplib/CMakeLists.txt` fetches the pinned
tag and links `ssl`/`crypto` into its `cpp-httplib` target. **Android, s390x and the Linux SYCL jars
are the exceptions** (`LLAMA_OPENSSL=OFF`, so `find_package` cannot link a system OpenSSL by
accident): the dockcross cross-clang is not a configuration BoringSSL is built for here, big-endian
is outside its supported set, and `icx`/`icpx` (compiler id `IntelLLVM`) is neither GCC nor Clang to
BoringSSL's CMake -- upstream's `ubuntu-24-sycl` release job builds against the system OpenSSL instead since
b11676 (#30456; `libssl-dev`, a dynamic `libssl` a shipped library here must not import), while its
`windows-sycl` job (C by `cl`, C++ by `icx`) builds BoringSSL. The SYCL jars are module-only builds -- ggml
alone, no cpp-httplib -- so no SSL code reaches them either way; the exception matters for a full Linux SYCL
build of `libjllama` only. `verify-native-deps.py` is what holds the line: a `libssl` of any kind in a shipped
library's dependency list fails `package`. The one import this adds is Windows' `crypt32.dll`
(cpp-httplib's certificate-store lookup), an OS component since Windows 2000, in `WINDOWS_OS`.

**The defect this replaced was a link-order lottery, not a missing flag.** Until 6.0.0 `jllama`
compiled `vendor/cpp-httplib/httplib.cpp` itself, deliberately without `CPPHTTPLIB_OPENSSL_SUPPORT`
(the embedded server was "plain HTTP, front it with a TLS proxy"), while upstream's `llama-common`
-- `common/download.cpp` -- linked its own `cpp-httplib` static library *with* the define whenever an
OpenSSL was found. Two copies of the same classes with different layouts in one link; the linker's
choice per platform decided the behaviour: on **Linux** our objects won, `libssl` was never pulled in
(measured: no `NEEDED` on it even though CMake had found OpenSSL 3.0.13), and an `https://` download
threw `HTTPS is not supported` -- in **every** Linux jar ever shipped; on **macOS** the archive member
was pulled and the dylib depended on `/opt/homebrew/opt/openssl@3` (found by `verify-native-deps.py`,
carried as a known defect); on **Windows** BoringSSL was already configured but the same duplicate
sat in the link. The fix is one copy: `jllama` and `jllama_test` link upstream's `cpp-httplib` target
(PUBLIC define, so `server-http.cpp` and the download code agree) and no longer compile `httplib.cpp`.

**Certificates.** cpp-httplib loads the OS store: `crypt32` on Windows, Security.framework on macOS
(the two frameworks were already in the Mac allowlist), and on Linux BoringSSL's compiled-in defaults
`/etc/ssl/certs` (hashed directory) and `/etc/ssl/cert.pem`, overridable with `SSL_CERT_FILE` /
`SSL_CERT_DIR` -- which is also how a private CA or a corporate proxy's certificate is trusted.
Upstream's download code has no `--insecure`; since b11699 (#21752, `common/http.h`) its HTTP client honours the
`HTTP_PROXY` / `HTTPS_PROXY` / `NO_PROXY` environment variables (loopback never goes through the proxy). This project
adds nothing on top.

**Measured locally (Linux x86-64, the sandbox, BoringSSL `0.20260929.0`)** before the CI run: the
same `NEEDED` list as before (no `libssl`, no `libcrypto`), 56 `httplib::SSLClient` symbols linked,
603/603 C++ tests and the model-free Java suite green; the embedded server in router mode behind a
self-signed certificate answered `/health` and `/models` over TLS 1.3 and refused a plain-HTTP
request on the same port (curl exit 52); a download from a local TLS server was **refused** with
the certificate untrusted (`HEAD failed, status: -1`, nothing written) and **completed** with
`SSL_CERT_FILE` pointing at it (the 64 KB dummy landed at the `-m` path, then failed the GGUF magic,
as intended). Two things learned on the way, both now in the smokes: `--model-url` **alone** starts
the server in **router mode** (`is_router_server` looks at `model.path`, `hf_repo` and `docker_repo`
before the URL is resolved), so a download run names its target with `-m` too; and hostname
verification needs an IP SAN for an IP-literal host, which a bare `CN=127.0.0.1` certificate lacks
-- `curl -k` for the server round, a SAN for the client proof.

**What CI proves, per platform.** `verify-native-deps.py` (package): the allowlists above.
`smoke-natives` (Linux x86-64 / aarch64 in bash, Windows x86-64 / arm64 in PowerShell) and
`smoke-natives-macos`: a second server round behind a self-signed certificate, serving a model it
downloaded itself from the `https://` URL of `stories260K.gguf` (1 MB, `models.csv`) into a
`LLAMA_CACHE` of the run -- `/health` and a chat completion over HTTPS, plain HTTP on the TLS port
refused, the `.gguf` present in the cache. That download is the only place besides `fetch-models`
that reaches Hugging Face, on purpose: it is the end-to-end HTTPS client test with a real
certificate chain and the OS store, which no local check can give. The step passes the `HF_TOKEN`
secret, which llama.cpp sends as a bearer token (`-hft` reads it from the environment, also for a
`--model-url` download): anonymous, the runner IP's shared rate limit answered 429 once (run
40554119477). The macOS smoke thereby stopped being model-free; it still fetches no CI model and
takes ~1 min.

**Cost.** BoringSSL is ~400 C/C++ files compiled with `OPENSSL_NO_ASM` (upstream's setting, no
assembler needed), cached by sccache like everything else; the shipped library grows by its
`libssl` + `libcrypto` text. **On a BoringSSL or llama.cpp bump:** the tag is upstream's
(`BORINGSSL_VERSION` in `vendor/cpp-httplib/CMakeLists.txt`, `0.20261208.0` since b13130; it is a CMake **cache** variable, so an existing build directory keeps the old BoringSSL across a bump until it is configured fresh or with `-UBORINGSSL_VERSION`); it needs CMake >= 3.22, the floor of
every image here. A local build in a sandbox that cannot reach `boringssl.googlesource.com` passes
`-DBORINGSSL_GIT=https://github.com/google/boringssl` (the mirror carries the tags) or
`-DFETCHCONTENT_SOURCE_DIR_BORINGSSL=<clone>`.

## Qwen3-TTS via `mtmd_helper::gen_audio` (was: OuteTTS build-time extraction)

The `TextToSpeech` native pipeline (`tts_engine.{h,cpp}`) drives llama.cpp's upstream Qwen3-TTS
audio-generation pipeline directly through its public C++ API — `mtmd_helper::gen_audio`
(`tools/mtmd/mtmd-helper.h`) — rather than deriving/extracting anything from upstream source. `mtmd`
is already a `target_link_libraries(jllama ...)` dependency (vision/audio-input support), so this
needed no new CMake wiring at all: no generator, no build-time extraction, no hand-written interface
header to keep in sync. Loads a backbone text GGUF (a normal `llama_model`) plus an mmproj GGUF
(speaker encoder + code predictor + code2wav decoder, all bundled in one file by upstream's
`conversion/qwen3tts.py`), and drives the streaming API: `mtmd_helper_gen_audio_set_input()` (prompt
+ optional speaker-reference audio + language) → a `step_prompt()` loop → a `step_gen()` loop (the
engine owns semantic-token sampling via a `common_sampler`, feeding each sampled token + the
backbone's hidden state into `step_gen()` and receiving the next hidden state back — the same pattern
upstream's own `tools/tts/tts.cpp` `main()` uses) → `get_output()` for raw PCM, which the engine
encodes to WAV itself via `tts_wav.hpp` (not upstream's own WAV writer) so that already-tested code
stays in the loop. **The engine clears sequence 0 of the KV cache before `set_input()`**: the Qwen3-TTS
pipeline numbers every prompt from position 0 and leaves the cache to the caller (upstream's server
calls `prompt_clear()` right before `set_input()`; `tools/tts/tts.cpp` synthesizes once per process and
never needs to). Without it every synthesis after the first on one `TextToSpeech` failed with "prompt
processing failed" -- unseen until `TtsIntegrationTest` shared one instance across its tests;
`synthesizesAgainOnTheSameInstance` pins it.

**Why this replaced OuteTTS, not extended it.** Upstream #26254 ("mtmd: support Qwen3-TTS") deleted
the entire OuteTTS implementation from `tools/tts/tts.cpp` (it shrank from ~1450 to 205 lines) and
replaced the two-model OuteTTS-(text-to-codes)-+-WavTokenizer-(vocoder) design with the single
backbone+mmproj design above — there is no upstream code path for OuteTTS left at all past b10269
(`enum mtmd_gen_audio_type` has exactly `MTMD_GEN_AUDIO_TYPE_NONE` and `MTMD_GEN_AUDIO_TYPE_QWEN3TTS`).
See `docs/history/llama-cpp-breaking-changes.md`'s `b10269–b10270` row for the full investigation;
this was a breaking **public API** change (`TextToSpeech`'s constructor and `synthesize()` overloads
all changed shape) done deliberately — the project does not carry OuteTTS-compatibility shims.

**Nothing silent to re-verify on a llama.cpp bump, but the surface does move.** There is no generator or
extracted header any more, so a bump cannot break the TTS surface the way `patches/` or the old extraction
could: `mtmd_helper::gen_audio` is upstream's own committed public header, and a change there is a compile
error in `tts_engine.cpp` (`tools/mtmd/mtmd-helper.h` is on the priority list). It moved at b11796 (#30902):
the helper is default-constructed and initialised with `init(lctx, mctx)` / `valid()` instead of a
constructor, and `mtmd_helper_gen_audio_inp_default()` fills the input struct, which gained a `stream` flag
(off for a one-shot synthesis); `tts_engine.cpp` picked both up at the b11799 bump.

**A model with a `"tts"` chat template (LFM3-Audio, b11941, #31257) speaks the prompt rendered from it.**
The engine keeps the model's chat templates (`common_chat_templates_init(model, "")`, as `llama-tts`)
and asks `common_chat_get_tts_prompt(templates, text, lang, voice)` for every synthesis: non-empty for
such a model, which then gets the rendered prompt, empty for the others (Qwen3-TTS, Pocket TTS, Soprano),
which keep getting the text itself -- upstream's `/tts` route and `llama-tts` do exactly this. The voice
(LFM3-Audio: `female`/`male`; until b12061 also `mtmd_helper_gen_audio_inp::voice`, which #31429 removed:
a model with **predefined voices** in its projector -- `mtmd_gen_audio_info::n_voices`, Pocket TTS without
voice cloning -- takes one as its speaker reference, a voice bitmap from `mtmd_gen_audio_get_voice()`, and
`choose_predefined_voice` in `tts_params.hpp` is upstream's rule for it: the named voice, the first one
when the caller gave neither a voice nor a reference, a voice next to a reference refused, an unknown name
answered with the model's list) goes through `engine_synthesize`, the
C API's `jllama_tts_synthesize_voice` (6.1.0; `jllama_tts_synthesize` is it with a null voice, so its
callers are unchanged), the JNI `synthesizeNative`, `TextToSpeech.synthesize(text, ref, language, voice,
...)` and `FfmTextToSpeech`. **The language default depends on the template** (`tts_pipeline_lang` in
`tts_params.hpp`, unit-tested): a template-rendered prompt leaves an empty language empty, so LFM3-Audio
uses its template's default `en` (its codes are `en`, `de`, ...), while the pipelines without a template
keep this library's historical `"english"`. `TtsChatTemplateIntegrationTest` covers LFM3-Audio
(CI's LFM3-Audio pair, feature `realtime`; `-Dnet.ladenthin.llama.tts.template.model/.mmproj` names another): language and voice, the
template's defaults, two voices giving different samples for one seed, reproducibility, no voice cloning.

## Upgrading/Downgrading llama.cpp Version

**Runbook (documentation root):** [`docs/upgrade/llama-cpp-version-bump.md`](docs/upgrade/llama-cpp-version-bump.md)
covers the full bump process end-to-end — picking the target (topmost GitHub release, via the atom
feed), **chunking by `git diff` byte-size** (bump straight to the target when the diff is < 100 KiB,
else step through the largest intermediate tag still under the threshold), the
`.github/scripts/llama-next-version.sh` helper that computes the next reviewable step, and the
edit/verify/commit loop below. Use it for any non-trivial bump; the steps here are the mechanical core.

To change the llama.cpp version, update the following **four** files (and re-verify `patches/`):

1. **llama/CMakeLists.txt** — the pin: `set(JLLAMA_GIT_TAG    b8831)`. (There is no second tag to
   keep in sync any more: the cosmetic `-DLLAMA_TAG=` that fed the old build-time TTS extraction went
   away with the Qwen3-TTS rework — see "Qwen3-TTS via `mtmd_helper::gen_audio`".) **A number
   upstream has not tagged yet** (the tags trail master, and a fix worth bumping to may sit in
   between) is pinned the same way plus `set(JLLAMA_GIT_COMMIT "<full hash>")`, the commit the
   number names -- `llama-next-version.sh --resolve b<nnnn>` prints it. Only the two fetches
   (`FetchContent`, the `build-webui` checkout) read the hash; `jllama-build.txt`, the loader,
   `LlamaCppVersion`, README and this file keep the number, and the configure asserts that the
   fetched commit's `git rev-list --count` is the number (for a shallow clone, whose count is its
   depth, that its HEAD is the pinned commit; upstream's own tag-numbering rule, and
   also how llama.cpp's `build-info` derives `b<nnnn>-<commit>` -- so the Java pin check holds
   against a virtual number too). **Keep `JLLAMA_GIT_COMMIT` after upstream publishes the tag**: a
   tag name is a moving reference, so the commit is the pin and the tag only the display name, and
   CI refuses a fetch by name (`JLLAMA_REQUIRE_COMMIT`, set by `build.sh`/`build.bat` under GitHub
   Actions; a local configure without the commit still works, by the tag). Runbook: "Pinning a
   number upstream has not tagged yet".
2. **README.md** — the badge and link line with the version number
3. **CLAUDE.md** — the "Current llama.cpp pinned version" line
4. **llama/src/main/java/net/ladenthin/llama/value/LlamaCppVersion.java** — the
   `LLAMA_CPP_VERSION` constant (the compile-time pin exposed to Java/Kotlin consumers, e.g. the
   Android version badge). It is the *pure-Java mirror* of `JLLAMA_GIT_TAG` and must stay equal to it —
   the native `LlamaModel.getLlamaCppBuildInfo()` getter reports the actually-linked build
   (`b<number>-<commit>`), and `NativeLibraryLoadSmokeTest.nativeBuildInfoMatchesPinnedVersionConstant`
   **fails the build** if this constant and the linked binary drift apart.

Example: To upgrade from b8808 to b8831:
```bash
# Edit llama/CMakeLists.txt: change JLLAMA_GIT_TAG b8808 to b8831
# Edit README.md: change b8808 to b8831 (in both badge and link)
# Edit CLAUDE.md: change b8808 to b8831
# Edit LlamaCppVersion.java: change LLAMA_CPP_VERSION "b8808" to "b8831"
git add llama/CMakeLists.txt README.md CLAUDE.md \
        llama/src/main/java/net/ladenthin/llama/value/LlamaCppVersion.java
git commit -m "Upgrade llama.cpp from b8808 to b8831"
git push -u origin <your-branch>
```

**Note:** Always test the build with `cmake -B build && cmake --build build --config Release` after version changes to catch compatibility issues early.

### Inspecting API changes between versions

Use the GitHub compare URL to diff any two llama.cpp builds:

```
https://github.com/ggml-org/llama.cpp/compare/b<FROM>...b<TO>
```

Example — what changed between b6721 and b6732:
```
https://github.com/ggml-org/llama.cpp/compare/b6721...b6732
```

The GitHub HTML page may time out for large ranges; fall back to the API:
```
https://api.github.com/repos/ggml-org/llama.cpp/compare/b<FROM>...b<TO>
```

For individual file content at a specific build:
```
https://raw.githubusercontent.com/ggerganov/llama.cpp/b<VERSION>/common/chat.h
```

### Files to check for API compatibility

The project C++ files (`jllama.cpp`, the engine `jllama_engine.cpp`, `utils.hpp`, and the other
engines next to them) pull in the following llama.cpp headers. Any of these can introduce
breaking changes on upgrade.

**Include dependency graph:**
```
jllama.cpp / jllama_engine.cpp / utils.hpp
│
├── arg.h ──────────────────────────► common.h ─┐
├── common.h ──────────────────────────────────►├── ggml-opt.h ──► ggml.h
├── chat.h ─────────────► common.h, peg-parser.h └── ggml-backend.h ──► ggml-alloc.h
├── speculative.h ──────► llama.h, common.h
├── sampling.h ─────────► llama.h, common.h
├── download.h ─────────► (stdlib only, no deps)
├── log.h ──────────────► ggml.h
├── llama.h ────────────────────────────────────► ggml.h, ggml-cpu.h, ggml-backend.h, ggml-opt.h
│                                                  └── llama-cpp.h ──► llama.h
├── json-schema-to-grammar.h
├── base64.hpp
├── mtmd.h
└── mtmd-helper.h
```

**Priority-ordered review list for upgrade diffs** (highest break risk first)

The rows below cover the known **compile/link-level** breaks from b5022 to the current pin; start any
upgrade review with them rather than the full patch. Also review the project `CMakeLists.txt` for
build-system-level breaks (e.g. renamed link targets, new required headers) — those are not visible in
header file diffs alone.

**Two failure classes this list does NOT catch, both of which have bitten the project:**

1. **A same-repo header the project includes directly but that is not reachable through the
   dependency graph above.** `tools/server/server-schema.h` broke a full build at b10273 while sitting
   outside this table; it is in it now, and the `tools/server/*.h` rule in its row generalises that.
2. **A silent *contract* change behind an unchanged signature.** b10408 reduced
   `server_task_result_metrics::to_json()` to a bare slot array and b10519 split the task; no
   signature moved, every chunk compiled and linked clean, and `LlamaModel.getMetrics()` quietly
   returned the wrong shape for hundreds of builds. The same class hit `repeat_last_n` /
   `dry_penalty_last_n` at b10273, where only a *value range* moved. Two cheap mechanical checks catch
   these where a header diff cannot — run them on any bump that touches `tools/server/`:

```bash
# request-field set + their bounds, old tag vs new
git show <old>:tools/server/server-schema.cpp | grep -oE 'field_[a-z_]+\("[a-z_0-9]+"' | sort -u
git show <old>:tools/server/server-schema.cpp | tr '\n' ' ' \
  | grep -oE 'field_[a-z]+[^(]*\("[a-z_0-9]+"[^;]*?set_(hard_)?limits\([^)]*\)'
# response keys emitted by the result types
# response keys -- both emit forms; a single-form grep misses res["k"] = ... entirely
git show <old>:tools/server/server-task.cpp | { grep -oE '\{ *"[A-Za-z_0-9.]+" *,'; \
  git show <old>:tools/server/server-task.cpp | grep -oE '\[ *"[A-Za-z_0-9.]+" *\] *='; } | sort -u
```

| File | What to watch for |
|------|-------------------|
| `common/common.h` | `common_params`/`common_params_speculative` struct fields, `model_alias` container type, `common_init_result` shape, `build_info` symbol (removed in b8831 — now `llama_build_info()` from `build-info.h`) |
| `common/chat.h` | `common_chat_prompt` (b11612, #30389 "chat: replace output string with parts": `common_chat_params::prompt` and `common_chat_session::prompt()` are a list of template / user-input parts now, `str()` renders the text, `common_chat_template_direct_apply` returns one -- `jllama.cpp` never reads the prompt, so nothing here changed), `common_chat_session` (b11531, #30210: one object per generation owning the prompt and the parser state; `oaicompat_chat_params_parse` fills it as its last argument, `server_task::apply_chat_session` consumes it, `server_response_reader::post_tasks` takes it -- `jllama.cpp` threads one through every chat entry point), `common_chat_parser_params` (was `common_chat_syntax`), `to_json_oaicompat`, `common_chat_msg_diff_to_json_oaicompat`, `set_tool_call_ids` |
| `common/speculative.h` | `common_speculative_init`, `common_speculative_draft`, `common_speculative_accept` signatures, struct names |
| `tools/mtmd/mtmd.h` | `mtmd_context_params` fields, `image_marker`/`media_marker` API, deprecated symbols (was `common/mtmd.h` before ~b8190) |
| `include/llama-cpp.h` | `common_init_result_ptr` type, access pattern changes (`.get()` vs `->method()`) |
| `common/arg.h` | `n_parallel` sentinel value, what moved to `download.h` across versions |
| `include/llama.h` | Core llama_ function signatures, token types, `llama_model_ptr`, renamed structs |
| `common/download.h` | `common_remote_params` struct, `headers` field format (string vs key-value pair) |
| `common/common.cpp` | Implementation of any inline API used directly |
| `common/speculative.cpp` | Speculative decoding implementation details |
| `common/chat.cpp` | Chat parsing implementation |
| `common/sampling.h` | Sampler API, `common_sampler_*` functions |
| `common/log.h` | Log macro signatures |
| `tools/mtmd/mtmd-helper.h` | `mtmd_helper::gen_audio` (used directly by `tts_engine.cpp` since the Qwen3-TTS rework — no longer safe to skip), `mtmd_helper_bitmap_init_from_file` |
| `tools/server/server-schema.h` | `eval_llama_cmpl_schema` signature (called directly by `jllama.cpp`'s `populate_completion_task`) — **b10275 dropped its `n_ctx_slot` parameter** and broke a full build without any diff review catching it, because this file is a same-repo header `jllama.cpp` includes directly rather than one pulled in transitively through `common.h`/`llama.h`; it was outside this table until that incident (see `docs/history/llama-cpp-breaking-changes.md`'s b10270–b10275 row). Also watch `server-common.h`/`server-chat.h`/`server-task.h` the same way — anything under `tools/server/*.h` that `jllama.cpp`/`jni_helpers.hpp`/`json_helpers.hpp` `#include`s directly is in scope here, not just headers reachable from the dependency graph above. |
| `common/json-schema-to-grammar.h` | Grammar API |
| `ggml/include/ggml.h` | `ggml_type` enum values (e.g. `GGML_TYPE_F16`), tensor primitives |
| `ggml/include/ggml-backend.h` | Backend/device abstraction types |
| `ggml/include/ggml-opt.h` | Optimizer params pulled in via `common.h` |

**Safe to skip** (have never caused a break; not used directly by project code):
`common/sampling.h`, `common/log.h`, `common/json-schema-to-grammar.h`,
`ggml/include/ggml.h`, `ggml/include/ggml-backend.h`, `ggml/include/ggml-opt.h`,
`ggml-alloc.h`, `ggml-cpu.h`, `peg-parser.h`, `base64.hpp`

For the full record of upstream API breaks across version ranges (b5022 &#x2192; current), including which rows required project source changes vs. which stayed inside upstream-compiled translation units, see [`docs/history/llama-cpp-breaking-changes.md`](docs/history/llama-cpp-breaking-changes.md). When bumping the `llama.cpp` version, append a new row to that file covering the upgrade range.

## Build Commands

### Java (Maven)
```bash
mvn compile          # Compiles Java (jllama.h is maintained by hand, see "The JNI exception boundary")
mvn test             # Run all tests (requires native library and model files)
mvn package          # Build the classes JAR (the natives jars are the CI-only `natives` profile; there is no fat jar)
mvn test -Dtest=LlamaModelTest#testGenerateAnswer  # Run a single test method
```

### Native Library (CMake)
Run `mvn compile` first unless the configure names `-DOS_NAME` and `-DOS_ARCH`: CMake asks `OSInfo` in `target/classes` for the platform directory (the JNI header `jllama.h` is committed and maintained by hand), then:
```bash
# CPU only
cmake -B build
cmake --build build --config Release

# CUDA (Linux)
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release

# Metal (macOS)
cmake -B build -DGGML_METAL=ON
cmake --build build --config Release
```

Downloading a model by URL needs no option: every desktop build links BoringSSL statically (see
"HTTPS: BoringSSL, statically"); `-DLLAMA_CURL` is deprecated upstream and ignored.

Built libraries are placed in `src/main/natives/net/ladenthin/llama/{OS}/{ARCH}/{backend}/`
(`cpu` for a plain build; see "Natives jars").

### Building the native library for local Java tests

**Use Temurin 25 from `.java-version` for builds; the core still targets Java 8.**
The compiler must accept the configured `-XDaddTypeAnnotationsToSymbol` flag. Historically,
Temurin 21 accepted it while Oracle JDK 21 did not. NullAway's JSpecify mode needs it below JDK 22; on Oracle JDK 21.0.9 `mvn compile` dies in an
Error Prone `IllegalStateException` naming exactly that flag, while Temurin 21.0.12.1 compiles the
same tree (measured, `docs/handover/local-agent-report-b11538-windows.md`, deliverable 1). Check
`mvn -version` before blaming anything else.

`mvn test` does **not** build the native library — Maven only compiles Java
and runs surefire. The shared library must already exist on disk under the
platform-specific path that `LlamaLoader` resolves at runtime; surefire puts
`src/main/natives/` on the test classpath (`additionalClasspathElements`).
Without it the native-backed tests skip themselves or fail with
`UnsatisfiedLinkError`.

The output path is derived by `CMakeLists.txt` from `OS_NAME` and `OS_ARCH`
detected by the helper script `.github/dockcross/dockcross-resolve-host`
(falls back to `uname` on hosts where the script is absent). The mapping
mirrors `OSInfo.translateOSNameToFolderName` on the Java side, so the same
folder name is produced on both ends.

| Host | Library file | Path produced by `cmake --build` |
|------|--------------|-------------------------------------------|
| Linux x86_64 | `libjllama.so` | `src/main/natives/net/ladenthin/llama/Linux/x86_64/cpu/` |
| Linux aarch64 | `libjllama.so` | `src/main/natives/net/ladenthin/llama/Linux/aarch64/cpu/` |
| macOS Apple Silicon | `libjllama.dylib` | `src/main/natives/net/ladenthin/llama/Mac/aarch64/metal/` |
| Windows x86_64 | `jllama.dll` | `src/main/natives/net/ladenthin/llama/Windows/x86_64/cpu/` |

A plain `cmake -B build` is the **static** build: `CMakeLists.txt` forces `BUILD_SHARED_LIBS OFF`, so
upstream `llama` and `ggml` are static libraries linked into one `jllama` library (what ships for
macOS, and what every `test-cpp-*` job and the local test loop build). `LlamaLoader` then
extracts and loads that single file (plus the files in its `jllama-extras.txt`; a Metal build embeds
its shaders). The shipped Linux / Windows / Android library jars are
the **modular** build, `cmake -B build -DJLLAMA_BACKEND_DL=ON` (see "Modular natives"): ggml shared,
the directory holding its libraries and the CPU modules, which the loader extracts without loading
them (`jllama-files.txt`); a GPU module jar is `-DJLLAMA_MODULE_ONLY=ON -DGGML_<X>=ON` into the same
tree, and the loader of a local `mvn test` picks both up from `src/main/natives/`. Historical note:
upstream kherud once shipped split `ggml` + `jllama` libraries, which is where stale "three
co-located DLLs" claims came from.

End-to-end local workflow for running Java tests:

```bash
# 1. Compile the Java classes (a new native method also needs its line in jllama.h, by hand)
mvn -q compile

# 2. Configure + build the native library for the current host
cmake -B build
cmake --build build --config Release -j$(nproc)
# The shared lib lands directly in src/main/natives/.../{OS}/{ARCH}/{backend}/ —
# no separate install step is needed; surefire puts that tree on the test classpath.

# 3. Ensure model files referenced by tests are present under models/.
#    The default test models (downloaded by CI in publish.yml) are:
curl -L --fail "$MODEL_URL"          --create-dirs -o models/codellama-7b.Q2_K.gguf
curl -L --fail "$RERANKING_MODEL_URL" --create-dirs -o models/jina-reranker-v1-tiny-en-Q4_0.gguf
curl -L --fail "$DRAFT_MODEL_URL"     --create-dirs -o models/AMD-Llama-135m-code.Q2_K.gguf
curl -L --fail "$REASONING_MODEL_URL" --create-dirs -o models/Qwen3-0.6B-Q4_K_M.gguf

# 4. Run tests. Tests that need a model file self-skip via Assume.assumeTrue()
#    when their GGUF is absent, so partial model availability is OK.
mvn test
# CPU-only host (no GPU): pin GPU layers to 0
mvn test -Dnet.ladenthin.llama.test.ngl=0
# Run a single test class or method
mvn test -Dtest=MemoryManagementTest
mvn test -Dtest=LlamaModelTest#testGenerateAnswer
```

**Optional models.** Every model a test uses defaults to `models/<file>` from `.github/models.csv`
(`TestConstants.DEFAULT_*`), so downloading a model from that list into `models/` is all it takes
(`bash .github/fetch-models.sh vision`, or with no argument the whole set) —
the tests find it (module-relative or at the reactor root) and self-skip while it is missing. The
properties below only **override** a default. The full property → consumer → default table for every
`net.ladenthin.llama.*` property the library understands (runtime + test) is the user-facing
**[System Properties Reference](README.md#system-properties-reference)** in the README. The summary
below covers the model bindings:

| Property | Default test that uses it | Default (`models/…` unless noted) |
|----------|---------------------------|-------|
| `net.ladenthin.llama.text.model` | `LlamaModelTest` and most model-backed tests (`MODEL_PATH`) | `codellama-7b.Q2_K.gguf` |
| `net.ladenthin.llama.draft.model` | speculative decoding + the small-model tests (`DRAFT_MODEL_PATH`) | `AMD-Llama-135m-code.Q2_K.gguf` |
| `net.ladenthin.llama.reasoning.model` | reasoning-budget tests (`REASONING_MODEL_PATH`) | `Qwen3-0.6B-Q4_K_M.gguf` (must emit a thinking block) |
| `net.ladenthin.llama.rerank.model` | reranking tests (`RERANKING_MODEL_PATH`) | `jina-reranker-v1-tiny-en-Q4_0.gguf` (must be a reranker) |
| `net.ladenthin.llama.tool.model` | `ToolCallingIntegrationTest`, `OpenAiServerToolCallingIntegrationTest` | `Qwen2.5-1.5B-Instruct-Q4_K_M.gguf` |
| `net.ladenthin.llama.nomic.path` | `LlamaEmbeddingsTest#testNomicEmbedLoads` | `nomic-embed-text-v1.5.f16.gguf` (issue #98 regression) |
| `net.ladenthin.llama.vision.model` | `MultimodalIntegrationTest` | `SmolVLM-500M-Instruct-Q8_0.gguf` (any vision-capable GGUF works) |
| `net.ladenthin.llama.vision.mmproj` | `MultimodalIntegrationTest` | `mmproj-SmolVLM-500M-Instruct-Q8_0.gguf` |
| `net.ladenthin.llama.vision.image` | `MultimodalIntegrationTest` | committed `src/test/resources/images/test-image.jpg`; any png/jpeg/webp/gif |
| `net.ladenthin.llama.tts.model` | `TtsIntegrationTest` | `Qwen3-TTS-12Hz-1.7B-Base-Q4_K_M.gguf` (any Qwen3-TTS-family model works) |
| `net.ladenthin.llama.tts.mmproj` | `TtsIntegrationTest` | `mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf` |
| `net.ladenthin.llama.train.model` | `LlamaTrainerIntegrationTest` | `stories260K.gguf` (must be **F32**) |
| `net.ladenthin.llama.tts.pocket.model` / `.mmproj` | `PocketTtsIntegrationTest` (the speech pipeline contract, `AbstractTtsPipelineContract`) | `pocket-tts-english.gguf` + `mmproj-pocket-tts-english.gguf` (predefined voices, no voice cloning) |
| `net.ladenthin.llama.tts.chatterbox.model` / `.mmproj` | `ChatterboxIntegrationTest` (the same contract) | `chatterbox-Q8_0.gguf` + `mmproj-chatterbox-F16.gguf` |
| `net.ladenthin.llama.tts.zonos.model` / `.mmproj` | `ZonosTtsIntegrationTest` (the same contract, plus speed and loudness: the one pipeline with delivery control) | `ZONOS3-Mini-Q8_0.gguf` + `mmproj-ZONOS3-Mini-F32.gguf` |
| `net.ladenthin.llama.tts.kokoro.model` / `.mmproj`, `net.ladenthin.llama.tts.tinyvoca.model` / `.mmproj` | `KokoroTtsIntegrationTest`, `TinyVocaTtsIntegrationTest` (the same contract: the two pipelines that write the whole utterance in one pass) | `Kokoro-82M-F32.gguf` + `mmproj-Kokoro-82M-F16.gguf`, `tiny-voca-F32.gguf` + `mmproj-tiny-voca-F32.gguf` |
| `net.ladenthin.llama.realtime.model` / `.mmproj`, `net.ladenthin.llama.tts.template.model` / `.mmproj` | `RealtimeNativeServerIntegrationTest`, `TtsChatTemplateIntegrationTest` | `LFM3-Audio-2B-Q4_0.gguf` + `mmproj-LFM3-Audio-2B-Q8_0.gguf` |
| `net.ladenthin.llama.tts.pipeline.model` / `.mmproj` | `TtsPipelineIntegrationTest` (the same contract, for a pair outside the set: Drama-3 is 14.6 GB) | none |
| `net.ladenthin.llama.decision.model` | `SystemOneIntegrationTest` (decision-model half) | `tinylaya-for-testing-Q8_0.gguf` (upstream's own test model, decision type `laya`) |
| `net.ladenthin.llama.mtp.model` | `MtpDraftIntegrationTest` (`--spec-type draft-mtp` over a trained head) | `small-test-f16.gguf` (llama.cpp's own server CI fixture, a 95M Qwen3.5 with an MTP head) |
| `net.ladenthin.llama.audio.model` | `AudioInputIntegrationTest` (llama.cpp discussion #13759) | `Llama-3.2-1B-Instruct-Q4_K_M.gguf` (Ultravox v0.5's text model) |
| `net.ladenthin.llama.audio.mmproj` | `AudioInputIntegrationTest` | `mmproj-ultravox-v0_5-llama-3_2-1b-f16.gguf` |
| `net.ladenthin.llama.audio.input` | `AudioInputIntegrationTest` | committed `src/test/resources/audios/sample.wav`; any `.wav`/`.mp3` |

```bash
# CI's models, e.g. the vision pair (bash .github/fetch-models.sh vision) -- no property needed afterwards:
mvn test -Dtest=MultimodalIntegrationTest
# Another model than the default:
mvn test -Dtest=TtsIntegrationTest \
         -Dnet.ladenthin.llama.tts.model=/path/to/qwen3-tts-backbone.gguf \
         -Dnet.ladenthin.llama.tts.mmproj=/path/to/qwen3-tts-mmproj.gguf
# Audio input: CI's Ultravox pair (bash .github/fetch-models.sh audio), then no property needed:
mvn test -Dtest=AudioInputIntegrationTest
```

**Restricted-network environments.** Some hosts (e.g. ephemeral remote
execution sandboxes) block outbound traffic to `huggingface.co`. In that
case downloading models for the Java tests is not possible from the host
itself; the native library can still be built and the C++ test suite
(`ctest --test-dir build`) still runs because it depends only on the
upstream sources fetched at CMake configure time. Java tests should then
be exercised either in CI (via `.github/workflows/publish.yml`) or on a
developer machine with HF access; pre-staged models can also be uploaded
into `models/` out-of-band.

**Verifying the native library *loads* without models (model-free smoke).**
Even with HuggingFace blocked you can still do the one piece of *real native*
verification that does not need a GGUF: confirm the library loads and its
`JNI_OnLoad` resolves every Java class it looks up by name. The model-gated
tests cannot do this in a restricted sandbox — they self-skip via
`Assume.assumeTrue(model present)` **before** the lib is ever loaded, so a plain
`mvn test` is silent on load-time breakage. The full local recipe:

```bash
# 1. Build the native lib locally (FetchContent pulls llama.cpp from GitHub,
#    which is reachable even when huggingface.co is not):
mvn -q compile
cmake -B build -DBUILD_TESTING=ON
cmake --build build --config Release -j$(nproc)   # -> src/main/natives/.../<os>/<arch>/cpu/libjllama.so
# 2. Force LlamaModel.<clinit> (System.load -> JNI_OnLoad) with no model:
mvn test -Dtest=NativeLibraryLoadSmokeTest
```

`NativeLibraryLoadSmokeTest` (in the `loader` package) calls
`Class.forName("net.ladenthin.llama.LlamaModel")`, which runs
`LlamaLoader.initialize() -> System.load() -> JNI_OnLoad`, which in turn calls
`FindClass(...)` for every JNI-referenced Java class (`LlamaModel` itself is not among them: its `ctx`
field is looked up at the first native call, see "RPC backend"). It **passes** when the lib
loads cleanly, **fails** if the native-resource path in `LlamaLoader` is wrong
(lib not found) or a `FindClass`/field-signature FQN in
`src/main/cpp/jllama.cpp` is stale after a Java package move (lib loads but
`JNI_OnLoad` throws `NoClassDefFoundError: net/ladenthin/llama/...`), and
**self-skips** when `libjllama` is not on the classpath (pure-Java checkout, no
CMake build) so it never breaks a build-less `mvn test`.

Both of those failure modes shipped on a branch once — the layered-package
restructure left (a) `LlamaLoader.getNativeResourcePath()` deriving the resource
root from the loader's own package (which moved to `…loader`) and (b)
`jllama.cpp` still `FindClass`-ing the old flat paths — and neither was visible
to a local `mvn test` (model tests skipped) or to the pure-Java unit tests.
**When you move a Java class the JNI layer references by name** (`LlamaModel`
[root, its `ctx` field by name], `exception.LlamaException`, `exception.InvalidRequestException`, `value.LogLevel`, `args.LogFormat`,
`callback.LoadProgressCallback`), update the matching `FindClass` / `"L…;"`
signature string in `src/main/cpp/jllama.cpp` and keep the native-resource root
anchored at `net/ladenthin/llama` in `LlamaLoader.NATIVE_RESOURCE_BASE` (it must
not track the loader's own Java package; no leading slash, it is resolved through the ClassLoader). This is the same
"FQN/path not updated after a package move" class as the stale
`spotbugs-exclude.xml`, PIT `targetClasses`, and `CMakeLists.txt` OSInfo repairs.

### Code Formatting

C++ formatting is **enforced in CI** (`.github/workflows/clang-format.yml`) with a **pinned**
clang-format — currently **23.1.8**, installed via `pip install clang-format==23.1.8`. Format with
that exact version before committing; a different clang-format version reflows code differently and
will fail the check.

```bash
pip install "clang-format==23.1.8"
clang-format -i src/main/cpp/*.cpp src/main/cpp/*.hpp src/main/cpp/*.h src/test/cpp/*.cpp src/test/cpp/*.hpp \
    src/test/c/*.c src/test/c/*.h   # then put back src/main/cpp/jllama.h: git checkout -- src/main/cpp/jllama.h
```

The check covers C and C++, headers included. Two files are excluded: the JNI header
`src/main/cpp/jllama.h` (originally `javac -h` output, now maintained by hand in that layout) and
`src/main/cpp/webui_stub/ui.h` (upstream's empty-asset interface as it is).
To bump the enforced version, update the pin in **both** the workflow (`CLANG_FORMAT_VERSION`) and
this line, then reformat the whole tree with the new version in the same commit.

**`.clang-format` sets `SortIncludes: Never` — do not re-enable include sorting.** The project has
order-sensitive includes (see the "Include order rule" above): the upstream `server-*.h` headers and
`utils.hpp` must precede `json_helpers.hpp` / `jni_helpers.hpp`, which use the `json` alias those
headers define. Alphabetical sorting moves the helper headers first and breaks the build with
`'json' does not name a type` (it slips past a local build whose toolchain resolves `json` anyway,
but fails the manylinux/aarch64/Android CI compilers). Keep include order manual.

### Javadoc — must build cleanly before `mvn package`

The release packaging job runs `mvn package` with the `release` profile, which attaches
a javadoc jar via `maven-javadoc-plugin`. The plugin treats Javadoc tool **errors** as
build failures (warnings are tolerated). After changing any public/protected Java API,
verify the javadoc build succeeds locally:

```bash
mvn clean javadoc:jar -DskipTests=true -Dgpg.skip=true
# expected: BUILD SUCCESS
```

Common Javadoc errors that fail the build (not warnings):

- **Unbalanced HTML**: `</p>` without a matching `<p>`, mismatched `<ul>`/`<li>`, stray
  closing tags. Symptom: `error: unexpected end tag: </p>`.
- **Invalid `{@link …}` targets**: typo'd class, method, or parameter name.
- **Self-closing void HTML elements written as `<br>` inside `<pre>` blocks** in HTML5
  mode (rare but seen).

Common Javadoc *warnings* (do not fail the build, but should be cleaned up on new code):

- `no main description` — a doc comment containing only `@param`/`@return`/`@throws`
  tags with no leading prose. Fix: add a one-line description before the tags.
- `no @return` / `no @param` — public method missing the tag. Fix: add it.
- `no comment` — public method/field/enum constant has no doc comment at all.
- `use of default constructor, which does not provide a comment` — public class with
  no explicit constructor (the synthetic default has no Javadoc). Fix: add an explicit
  no-arg constructor with a Javadoc comment.

Preferred doc-comment shapes for getters and small value types:

```java
/**
 * Brief one-line description of the value.
 *
 * @return the value
 */
public T getThing() { ... }
```

A bare `/** @return … */` triggers `no main description`; add a leading sentence.

If the local check passes (`BUILD SUCCESS`), the `mvn package` job in
`.github/workflows/publish.yml` will pass the `attach-javadocs` step.

## Architecture

### Two-Layer Design

**Java layer** (`src/main/java/net/ladenthin/llama/`):
- `LlamaModel` — Main API class (AutoCloseable). Wraps native context for inference, embeddings, re-ranking, and tokenization.
- `TextToSpeech` — Separate AutoCloseable native type for speech synthesis over llama.cpp's upstream Qwen3-TTS pipeline (a backbone text GGUF + an mmproj GGUF bundling the speaker encoder, code predictor, and code2wav decoder); `synthesize(text)` returns a 24 kHz mono 16-bit WAV byte stream, with overloads for a cloned-voice speaker-reference clip and language; `supportsSpeakerReference()` says whether the pair clones voices (`tts_params.hpp`'s `pair_takes_speaker_reference`, read once at load: a pipeline that encodes a reference clip -- Qwen3-TTS, Pocket TTS, Chatterbox, Fish Audio S2, ZONOS3, VoxCPM2, since b12590 Drama-3 and since b13289 Reverb-TTS (which needs the clip's transcript; the engine refuses a clip without one as the caller's mistake), read from `mtmd-helper-gen.cpp` -- **and** a projector that takes audio in, `mtmd_support_audio`, as upstream's `/tts` route asks; CI's Pocket TTS pair "without voice cloning" has no voice encoder, CI's Chatterbox and ZONOS3 pairs have one. llama.cpp's own `mtmd_helper_cap::audio_gen_spk_ref` names only Qwen3-TTS and Pocket TTS, and until 2026-11-19 the engine took it, refusing cloning for the other four; the speech contract pins each CI pair's answer, `clonesVoice()`), and the engine refuses a reference clip by name for a pair that does not. What a synthesis refuses about the request -- such a reference, an unknown voice, a voice next to a reference -- is `JLLAMA_STATUS_INVALID_REQUEST` / `InvalidRequestException`, so the speech routes answer `400`. `getVoices()` (`jllama_tts_voices`, `FfmTextToSpeech.getVoices()`) lists the predefined voices of the projector (b12061, `mtmd_gen_audio_voice_name`, read once at load; empty for Qwen3-TTS). The longest positional `synthesize` overload ends in the audio frame temperature (`mtmd_helper_gen_audio_inp::temp`, b12218; only Pocket TTS reads it); every option of upstream's `/tts` goes through `synthesize(text, parameters.SpeechParameters)` (Lombok `@Builder`, defaults = what the short overloads pass), which the other overloads end in -- top-p and the repetition penalty of the backbone sampler and, for a model with delivery control (ZONOS3 Mini, b12431), `speed` and `loudness`. The C side is `jllama_tts_options` (a struct that starts with its own `struct_size`, filled by `jllama_tts_options_init`; the library reads only the bytes a caller declared, so a field is appended without another function) and `jllama_tts_synthesize_options`, which the other `jllama_tts_synthesize*` end in; `tts_params.hpp`'s `synthesis_options_refusal` refuses values out of range before the model is touched, and `set_input`'s `2` for a model without delivery control is `JLLAMA_STATUS_INVALID_REQUEST`. b12453 appended `speaker_reference_text` (`SpeechParameters.speakerReferenceText`, `/tts`'s `speaker_ref_text`): the transcript of the speaker reference, which Fish Audio S2 puts into its prompt and Qwen3-TTS (b12491, #32438) continues the reference speech from (its "ICL" mode, which needs an mmproj converted with the reference encoder; CI's pair predates it and falls back to the speaker embedding, `TtsIntegrationTest` holds that), while the other models ignore it -- a caller of the older header declares 64 bytes and keeps working. b12459 appended `cfg_scale` and `flow_steps` (`SpeechParameters.cfgScale` / `flowSteps`, `/tts`'s fields of the same names): the guidance and the solver steps of YuE2's flow-matching pipeline (MiniMax Music 3, b12480, and VoxCPM2, b12531, read them too), 0 for the model's own, which `set_input` refuses (`2`) for every other model. YuE2 is **stereo** (`mtmd_gen_audio_info::n_channels`, read once at load into `tts_engine::channels`): the engine writes the interleaved samples into a WAV header of that many channels (`pcm_to_wav16_bytes(..., channels)`), and the speech routes' `pcm` content type names `channels=2`. A frame cap of 0 or less is the model's own since b12459 (`gen_audio::max_frames()`, 512 for most, none for YuE2), while the repetition-penalty window stays 512 then; `OpenAiCompatServer`'s `/tts` passes 0 for a request without `n_predict`, the Java `SpeechParameters` default stays 512. b12494 appended `raw_prompt` (`SpeechParameters.rawPrompt`, `/tts`'s `raw_prompt`): the text is the backbone's prompt as given, the `tts` template is not applied. `llama-ffm` lays the struct out as `JllamaNative.TTS_OPTIONS` (88 bytes), held to the library's sizeof by `JllamaNativeTest`. Native orchestration in `tts_engine.{h,cpp}` drives upstream's `mtmd_helper::gen_audio` streaming API directly (see "Qwen3-TTS via `mtmd_helper::gen_audio`" below) — there is nothing extracted or hand-copied from llama.cpp source; the in-memory WAV writer is `tts_wav.hpp`.
- `ModelParameters` / `InferenceParameters` — Builder-pattern parameter classes. Every wire name they can
  emit is an enum constant carrying the contract it must satisfy (`args.ModelOption` + `args.ModelFlag` for
  argv, `parameters.RequestField` for the request body), and the base classes accept nothing else — see
  "Wire-name registries" below. `InferenceParameters.toJson()` renders the request body; its `toString()`
  is a redacted debug view and deliberately not valid JSON.
- `LlamaIterator` / `LlamaIterable` — Streaming generation via Java `Iterator`/`Iterable`.
- `LlamaLoader` — Extracts the platform-specific native library from the JAR to a temp directory, or finds it on `java.library.path`.
- `OSInfo` — Detects OS and architecture for library resolution.
- **`server` package — OpenAI-compatible HTTP endpoint (a single implementation).**
  - `server.OpenAiCompatServer` — built only on the JDK's `com.sun.net.httpserver` (no new dependency), embeddable and runnable via `java -cp <jar> net.ladenthin.llama.server.OpenAiCompatServer …` (the classes jar's `Main-Class`, `ServerLauncher`, runs `NativeServer` by default — see "Two server modes"). Serves `POST /v1/chat/completions` (streaming via SSE + non-streaming), `POST /v1/completions`, `POST /v1/embeddings`, `POST /v1/rerank`, `POST /infill`, `GET /v1/models` and `GET /health` (every route is also reachable without the `/v1` prefix), so editors that speak the OpenAI protocol (e.g. VS Code Copilot "Custom Endpoint", Cline, Roo Code, Continue) can drive a local model. Streaming chat uses the native OAI chunk path (`LlamaModel.streamChatCompletion` → `requestChatCompletionStream` / `receiveChatCompletionChunk` + the C++ `wrap_stream_chunk` helper), preserving `delta.tool_calls`; completions/embeddings/infill forward verbatim to the matching `LlamaModel.handle*`, and a streamed `/v1/completions` verbatim to `LlamaModel.streamCompletionsOai` (upstream's own `text_completion` chunks, `usage` on the last); rerank reshapes `handleRerank` into the OAI `results`/`data` shape with `usage`, or, for a request with TEI's `texts`, into TEI's bare `[{index, score[, text]}]` array (`OaiRerankSupport.toResponse`, as upstream's `format_response_rerank`). **`POST /v1/audio/speech`** (b12238's route) is served when the server was given a `SpeechBackend` (the public seam next to `OpenAiBackend`; `TextToSpeechBackend` wraps a `TextToSpeech`, `new OpenAiCompatServer(model, config, textToSpeech)`): `SpeechApiSupport` holds the request rules (`input`, `voice` as a name or `{"id"}`, `lang`, `response_format` `wav`/`pcm`, `stream_format` only `audio`, and every field of `/tts` besides, as upstream's `convert_speech_to_tts` keeps them -- `speed` included since b12431) and strips the WAV header for `pcm`; no engine is `501`, a refused request `400`; `GET /props` lists the backend's `voices` (`OpenAiCompatServerSpeechTest`, model-free). **`POST /v1/audio/transcriptions`** (TODO AB8) reads a `multipart/form-data` body (`MultipartFormData`: text fields as a JSON object of strings, a repeated field an array, parts with a file name files, as llama.cpp's `server-http.cpp` builds them) and hands the clip and the fields to `OpenAiBackend.transcriptions` (default `501`; `LlamaModelBackend` calls `LlamaModel.handleTranscriptions`); no file, no multipart body or `stream` true is `400` (`OpenAiCompatServerTranscriptionTest`, `MultipartFormDataTest`, model-free). **`POST /tts`** is llama.cpp's own speech route over the same backend (`SpeechApiSupport.parseTts`): `input`/`prompt`, `voice`, `lang`, `speaker_ref_b64`, `n_predict`/`max_tokens`, `top_k`, `seed`, `temperature`, `response_format` `wav` / `pcm` (32-bit float, converted from the engine's 16-bit samples) / `pcm16`; the options travel as a public `SpeechOptions` through `SpeechBackend.synthesize(text, voice, language, options)`, a default method that drops them, which `TextToSpeechBackend` overrides (a speaker reference goes through a temporary file, `TextToSpeech` reads one from a path); `stream` is refused. The chat mapper forwards `stream_options` and `response_format` and defaults `cache_prompt=true`; a heartbeat that cannot be written cancels the stream sink's `ChunkSink.cancellation()`, on which `LlamaModelBackend` releases its task, so a client that left before the first chunk ends its generation (`jllama_task_release` on another thread ends a receive that waits; TODO O3, blocking routes and Ollama's NDJSON excepted); a CORS `Filter` answers `OPTIONS` preflights; `OpenAiSseFormatter.ensureUsageCachedTokens` guarantees `usage.prompt_tokens_details.cached_tokens` on the streamed usage chunk (Copilot crash fix, microsoft/vscode #273482). **Agentic tool-calling is the primary target**; a C++ guard (`test_server.cpp`) pins `tool_calls.function.arguments` as a JSON string (llama.cpp #20198).
  - **Alternative protocol surfaces** (pure translation over the OpenAI chat core — no second inference path; each reconstructs streamed tool calls via `ToolCallDeltaAccumulator`): **Ollama-native** (`GET /api/version`, `/api/tags`, `POST /api/show`, `/api/chat` with NDJSON streaming, `/api/generate` prompt-completion/FIM — `OllamaApiSupport`; `/api/show` advertises tools/insert/vision capabilities + context length for Copilot's Ollama provider), **Anthropic Messages** (`POST /v1/messages`, SSE event stream — `AnthropicApiSupport` + `AnthropicStreamTranslator`; llama.cpp's `timings` on the message and on the final `message_delta`, as upstream since b12855), and **OpenAI Responses** (`POST /v1/responses`, SSE event stream — `ResponsesApiSupport` + `ResponsesStreamTranslator`; `text.format` becomes `response_format` the way upstream converts it since b12240 -- every key but `type`, replacing one the request carries, an unknown type a `400` -- and `extra_params` is merged last, b12022; the `timings` on the data of the terminal event, as upstream's stream). Upstream's three token-count routes (`/v1/messages/count_tokens`, `/v1/responses/input_tokens`, `/v1/chat/completions/input_tokens`) translate like their generating route and count through `OpenAiBackend.countTokens` (template + tokenize; `501` for content only the projector can count). Every route answers its own path only (F112), and a failure after a stream started is the route's error event, not a silent end (F262). **Four places where the translators differ from upstream's `server-chat.cpp` on purpose** (pinned by `AnthropicApiSupportTest` / `ResponsesApiSupportTest`, the review of 2026-11-19): an Anthropic message whose content array is empty keeps its turn as an empty message (upstream drops it), so the roles keep alternating for templates that require it; the `tool` messages of a user message's `tool_result` blocks come before the message's own text (upstream puts them after it), since they answer the assistant's tool calls; an assistant tool-call turn carries `null` content where upstream writes `""`; and a Responses assistant item may carry an `input_image` (upstream refuses it with `400`), which the chat parser reads from any role. The llama.cpp-native `GET /props` (context length + `modalities`) is served via `OpenAiSseFormatter.propsJson` for autocomplete clients that size their context from it.
  - Supporting classes: `OpenAiServerConfig` (builder; optional bearer auth; binds `127.0.0.1`; port 9931 by default, llama.cpp's, as `NativeServer`; `corsAllowOrigin`: `*`, `localhost` or a list of origins, and anything but `*` refuses a foreign `Origin` / `Sec-Fetch-Site` and, on a loopback connection, a foreign `Host` with `403` through the pure `OriginGuard`, llama.cpp's `--cors-origins` rules of b12309; `supportsVision`), `OpenAiServerCli` (testable CLI arg parser → `ModelParameters` + `OpenAiServerConfig`; flags incl. `--mmproj`/`-mmdev,--mmproj-device`/`--embedding`/`--reranking`), `OpenAiRequestMapper` (OAI chat request → `InferenceParameters`), `OpenAiSseFormatter` (SSE/models/error JSON + usage normalization), `OaiRerankSupport` (pure rerank request/response shaping), and the model-free test seam `OpenAiBackend`/`ChunkSink` + `LlamaModelBackend`. The streaming envelope is parsed by `json.ChatStreamChunkParser`; a client turns an SSE body (or the chunks of `LlamaModel.streamChatCompletion`) back into the non-streaming answer with `json.ChatStreamAssembler`, which shares `json.ToolCallDeltaAccumulator` with the server's protocol translators.
  - The `server` package is a dedicated top layer in the ArchUnit `layeredArchitecture` rule (the only layer allowed to access the root `Api`); `noInternalJdkImports` carries an explicit exception for the supported `com.sun.net.httpserver` (the exported `jdk.httpserver` module, which `module-info.java` `requires`). See README "OpenAI-compatible HTTP server".

**Native layer** (`src/main/cpp/`):
- `jllama.cpp` — JNI implementation bridging Java calls to llama.cpp. 49 native methods (40 `LlamaModel` + 5 `TextToSpeech` + 4 `LlamaQuantizer`) plus `JNI_OnLoad`/`JNI_OnUnload`; since the C API (see "The C API" below) every one of them is a shell over `jllama_api.cpp` / `jllama_engine.cpp`, where the model logic lives.
- `utils.hpp` — Helper utilities (format helpers, argv stripping, token-piece serialisation).
- `json_helpers.hpp` — Pure JSON transformation helpers (no JNI, no llama state). Independently unit-testable.
- `jni_helpers.hpp` — JNI bridge helpers (handle management + server orchestration). Includes `json_helpers.hpp`.
- **The `json` alias is upstream's `common_json`, not `nlohmann::ordered_json` (since llama.cpp b10585, upstream #27511).** `tools/server/server-common.h` now says `using json = common_json;` — a deliberately small pimpl wrapper (`common/json.{h,cpp}`, compiled into `llama-common`) around the vendored nlohmann copy. Two traps this cost the project once, both of which **compile silently**:
  1. **An unscoped enum became a JSON boolean — fixed upstream at b11080, and still worth knowing.** From b10585 to b11069, `common_json_value`'s integral constructor template was `std::is_integral`-gated, which excludes enums, so an enum bound to `common_json_value(bool)` and serialised as `true`/`false`. Upstream [#28518](https://github.com/ggml-org/llama.cpp/pull/28518) added an `std::is_enum`-gated constructor delegating to the underlying type, which retired `patches/0010` (see the drop note under the patches table). **Keep casting anyway** — `jllama.cpp`'s two `"vocab_type"` sites still `static_cast<int>(...)`, which is equivalent under the fix and immune to a revert of it. Guards, both in CI: `test_json_helpers.cpp`'s `CommonJsonEnum` trio pins the mechanism (uncast enum is numeric, explicit cast equivalent, `bool` still boolean); `LlamaModelTest`'s `isIntegralNumber()` assertion pins the real wire value (the model-gated suite no longer self-skips — see "CI model policy" below).
  2. **`common_json` converts to `std::string` implicitly**, so it binds happily to a `const nlohmann::json &` parameter (via nlohmann's string-constructible converting constructor) and then throws `json::type_error 302` at runtime. Never declare a project helper as taking `nlohmann::json` when callers pass the `json` alias — the presence check `require_json_field_impl` (removed with the JNI shells' logic, since 2026-12-06) was a template for exactly this reason.
  Other differences to know: no `get_ref`/`array_t`/`type_name()`; a braced list in *value* position does not build an array (write `json::array({...})`); `at(key)` needs an explicit `.get<T>()`; errors are `common_json_error`; and `get<T>()` is limited to the types explicitly specialised in `common/json.cpp`. `log_helpers.hpp` and `train_engine.cpp` keep their own `nlohmann::json` alias — they never touch the server's `json`.
- Uses `nlohmann/json` for JSON deserialization of parameters in the two files named above; everything on the server path uses `common_json`.
- The upstream server library (`server-context.cpp`, `server-queue.cpp`, `server-task.cpp`, `server-schema.cpp`, `server-models.cpp`, and — since b9829 — `server-stream.cpp`) is compiled directly into `jllama` via CMake — there is no hand-ported `server.hpp` fork. **`server-stream.cpp` is mandatory, not optional:** it defines the resumable-streaming SSE replay buffer (`g_stream_sessions`, `stream_session_attach_pipe`, `stream_aware_should_stop`, `stream_conv_id_from_headers`, the `stream_pipe_*` types) that `server-context.cpp` / `server-http.cpp` / `server-models.cpp` now `#include "server-stream.h"` and call, so omitting it fails the link with undefined references. It is platform-neutral (threads + std mutex/condvar, no `subprocess.h`/`posix_spawn_*`), so it builds on Android too and sits outside the `server-models.cpp` Android guard. `jllama` wires its own JNI routes and never calls `g_stream_sessions.start_gc()` (only the excluded standalone `server.cpp` `main()` does), so its GC thread stays dormant. **Two more units are mandatory for the same reason:** `server-realtime.cpp` (b11946, #31269; `server-context.cpp` creates a `server_realtime_slot` and serves `/v1/realtime` conversations through it -- it uses only the `ws_conn` interface, so it builds on Android too) and, next to `server-models.cpp` under its Android guard, `server-models-sched.cpp` (b11930, #21231; the router's request queue and memory accounting, which `server-models.cpp` calls on every spawn). Both were measured as link failures of `jllama_test` without them. **`server-service.cpp` too** (b13177, #31489, under the non-Android guard with `server.cpp`): the router's service socket (`--service-sock`), which `server.cpp` references unconditionally. **And `server-slot-sched.cpp`** (b12416, #32154; the slot selection `server_slot_sched`, which `server-context.cpp` calls for every task; platform-neutral, outside the Android guard). From b12416 to b13216 `server-common.cpp` hashed the prompt (the running hash) and media through `vendor::hash`, so `jllama` and `jllama_test` linked that target themselves; b13217 (#34449) removed the running hash, and the prompt cache on disk (b13372) brought `hash_sha256` back (`server_tokens::get_hash`, `server_prompt_cache_disk_compat`): both targets link `vendor::hash` themselves again since the b13638 bump. In the static build mtmd passes it on; in the modular one mtmd is a shared library, whose DLL does not export the function, so `jllama.dll` did not link, while `libmtmd.so` exports every symbol and hid it on Linux. `jllama` links with `-z defs` on ELF since (and libdl itself, for `dladdr` on glibc 2.28), so a missing source file or library of upstream's server is red on Linux too. **And `server-storage.cpp`** (b13630, #34711, under the non-Android guard with `server.cpp`): the WebUI's settings file and its `/storage/settings` routes. **Phase 2:** the upstream HTTP transport (`tools/server/server-http.cpp`) is compiled into `jllama` too, and `jllama` links upstream's `cpp-httplib` static target (`vendor/cpp-httplib/`) instead of compiling `httplib.cpp` a second time (it did until 6.0.0, without SSL -- see "HTTPS: BoringSSL, statically" for what that cost), so the OpenAI-compatible server can be driven natively from JNI *inside* `libjllama` — no separate `llama-server` executable (a JNI shared library loads anywhere a JVM runs, which a standalone binary does not). `server-http.cpp` does `#include "ui.h"` (the WebUI asset table that `ui/apps/chat`/`llama-ui-assets` normally generates); since the Svelte WebUI is not shipped, `src/main/cpp/webui_stub/ui.h` supplies the upstream **empty-asset** interface and leaves `LLAMA_UI_HAS_ASSETS` undefined (all static-asset-serving blocks compile out). `<cpp-httplib/httplib.h>` already resolves through `llama-common` — since upstream #27304 (b10488) not from a `PUBLIC ../vendor` include dir of its own but transitively, via the `vendor::nlohmann` / `vendor::sheredom` INTERFACE targets it links PUBLIC, each of which exports the `vendor/` root -- and that root came **before** the then FetchContent `json-src` include dir on every `jllama` compile line (measured in `flags.make`), so even our own `#include <nlohmann/json.hpp>` in `log_helpers.hpp` / `train_engine.cpp` compiles against upstream's **vendored** copy: one copy per TU. Since b11556 that copy is 3.12.0 plus upstream's `json-deep-nesting.patch` (nlohmann/json#5387, applied by `scripts/sync_vendor.py`), so the FetchContent `v3.12.0` was not even the same code; it is gone, and `llama/CMakeLists.txt` ("json: upstream's vendored copy, and only that one") guards that upstream's copy is there. **HTTPS is on**: the `cpp-httplib` target carries `CPPHTTPLIB_OPENSSL_SUPPORT` as a PUBLIC define whenever an SSL library is configured, and BoringSSL is linked statically on every desktop platform, so `server-http.cpp` serves TLS with `--ssl-key-file`/`--ssl-cert-file` and `common/download.cpp` fetches `https://` URLs (not on Android and s390x, where `LLAMA_OPENSSL=OFF`). **`server.cpp`, `server-tools.cpp` and `server-mcp.cpp` are now compiled in too** (on non-Android — they pull in `subprocess.h`/`posix_spawn_*`, so they share `server-models.cpp`'s Android guard): b9870 exposes `server.cpp`'s entry as `int llama_server(int, char**)` (no `main` in the file), and `patches/0006` makes it embeddable (no process signal handlers, forwarded-argv parse, out-of-band shutdown). **`server-mcp.cpp` is new in b10154** (upstream MCP-server support): both `server.cpp` (`llama_server`'s `mcp_mgr` lifecycle) and `server-tools.cpp` (`tools.setup(..., mcp_mgr)` / `server_mcp::call_tool`) reference `server_mcp`, so it **must** be in the `target_sources` list or the link fails with undefined `server_mcp::{start,shutdown,call_tool,list_tools,~server_mcp}` — **latent on Linux** (a shared object tolerates undefined symbols) but a **hard link error on macOS/ld64 and Windows/MSVC**. It is compiled into `jllama` and — on non-Android — into `jllama_test` too, together with `server.cpp`, `server-tools.cpp` and `server-http.cpp` (and the linked `cpp-httplib` target), so `test_native_server_shutdown.cpp` can drive the real `llama_server()`. The `NativeServer` JNI bridge (`src/main/cpp/native_server.cpp`) calls `llama_server` on a worker thread, so the **full** upstream server — WebUI and all — runs inside `libjllama`. See "Two server modes" below.

### Two server modes (`OpenAiCompatServer` vs `NativeServer`)

The library exposes **two** ways to serve a model over HTTP, on two different transports. The classes jar's `Main-Class` is `server.ServerLauncher`, a tiny dispatcher (`jbang --deps net.ladenthin:llama:<v>:<natives classifier> net.ladenthin:llama:<v> …` starts it from Maven Central, `examples/server/pom.xml` with Maven): it runs `OpenAiCompatServer` when `--jllama-openai-compat` is present (that marker is stripped, the rest forwarded) and the default `NativeServer` otherwise. Both mains are also runnable directly by class name via `java -cp`. The two modes:

1. **`server.OpenAiCompatServer` (Java transport).** OpenAI/Ollama/Anthropic-compatible JSON API on the JDK's `com.sun.net.httpserver`, driving the compiled server *core* over JNI. Embeddable, no extra dependency, and it can share/reuse a `LlamaModel`. It serves **no** static assets — its `/` route is a 404, so **no WebUI**. It has its own `main` (run via `java -cp <jar> net.ladenthin.llama.server.OpenAiCompatServer …`); its CLI (`OpenAiServerCli`) maps a curated flag subset (`-m/-c/-b/-ub/-ngl/-t/-tb/-ctk/-ctv/--jinja/--chat-template-kwargs/--host/--port/--parallel/--mmproj/--api-key/--cors-origins/--embedding/--reranking/--rpc`, and `--tts-model` + `--tts-mmproj` with `--tts-lang` / `--tts-voice`: the launcher then loads a `TextToSpeech` next to the model and serves the speech routes, which answer `501` without it).
2. **`server.NativeServer` (native transport) — what `ServerLauncher` runs by default (when `--jllama-openai-compat` is absent).** Runs the **full upstream `llama_server`** (via `patches/0006` + `native_server.cpp`) inside `libjllama`, forwarding the raw llama-server argv verbatim — so **every** llama-server flag works and the **embedded WebUI is served** (when the assets are compiled in; CI's released jars have them, local `cmake` builds use the empty-asset stub). With the classic constructor it is an **independent lifecycle** (loads its own model from the argv, like `llama-server.exe`; owns the process's llama backend + stderr logging while running); the **attach constructor** (`NativeServer(LlamaModel, String...)`, via `patches/0007`'s `llama_server_attach`) instead serves an **already-loaded `LlamaModel`** — one copy of the weights, the model's worker keeps driving inference, the HTTP routes post to its queue; caller closes the server before the model. **Router mode** (start without a model argument: `--models-dir`, `GET/POST /models`, per-request model selection) works in-JVM after `NativeServer.setWorkerCommand(...)` redirects the worker spawn to a fresh JVM (`patches/0008` — upstream re-execs its own binary, which in a JVM is `java`); the typed `server.RouterClient` (+ `value.RouterModel`, `json.RouterModelsResponseParser`) wraps the model-management endpoints (list/load/unload/await-loaded with fail-fast on failed workers, download, delete, and the `GET /models/sse` event stream through `openModelEvents()` -> `server.RouterModelEvents` of `value.RouterModelEvent`s, read over a socket of its own so that `close()` ends a waiting `next()` from another thread) so callers don't hand-roll HTTP+JSON, and its `apiKey` constructors send `Authorization: Bearer <key>` — required for **every** one of those calls against a router started with `--api-key` since b10519 (#26347 dropped `/models` + `/v1/models` from the public-endpoint set; `/models/load` and `/models/unload` were always gated). `awaitModelLoaded` cannot observe a model hidden by a preset with `dedup-cache-models` (b10505/#27346 omits it from `GET /models` although it still loads and serves by name), so its "not listed" message names that cause explicitly; such a model is reached by issuing the request directly instead. Either way it is **single-instance per process** (upstream keeps shutdown state in file-scope globals; `NativeServer` refuses a second one in Java, and since 2026-11-19 the C API refuses it too -- `jllama_server_start*` while a server runs is `JLLAMA_STATUS_ERROR`, before which a second server took over the first one's shutdown handler and the first stop never returned) and **not available on Android** (the `subprocess.h` guard). `libjllama` loading anywhere a JVM runs is what makes this "no separate `llama-server.exe`" possible.

### Video input: llama.cpp's ffmpeg decoder, or frames handed in by the host

A video is a content part like an image (`ContentPart.videoFile` / `videoBytes` / `videoUrl`, sent as
`{"type":"video_url","video_url":{"url":...}}`; upstream reads its own `input_video` the same way).
mtmd takes a media file that is neither audio nor an image stb_image reads as a video, samples its
frames (`--video-fps`, default 4) and hands them to the vision projector with timestamps in between,
so `modalities.video` is true for every model with a vision projector on a build with `MTMD_VIDEO`
(every desktop build; upstream turns it off where `LLAMA_SUBPROCESS` is off, Android). **The frames
come from the `ffmpeg` and `ffprobe` programs, which llama.cpp runs as child processes** (`PATH`, or
`--video-ffmpeg-dir`); a machine without them refuses the request with "Failed to load image or audio
file" (`InvalidRequestException`) and goes on.

**Decided 2026-11-14: this project builds no video decoder; where ffmpeg cannot run, the frames come
from an existing library through a pass-through.** llama.cpp b12387 lets a host hand in a decoder
(`server_context::set_video_decoder`, set before `load_model()`, which decides `modalities.video`
there). The layers, bottom up:

- **Engine** (`jllama_engine.cpp`, `video_decoder_host`): the host's functions behind mtmd's
  struct. mtmd passes its functions only the state `open` returned, so that state is wrapped with
  the decoder it belongs to; the holder lives in `jllama_context::video_decoder` as long as the
  context (a wake from the idle sleep runs `load_model()` again and needs it) and its destructor
  runs the host's `release` exactly once -- also when the load throws, which is why `load()` builds
  it first. A stream ends after twice the slot context plus two kept frames (TODO MM7): mtmd holds
  every frame until the prompt is tokenized, and every frame costs at least one token (two share theirs
  at most), so the frames after that cannot turn the context's refusal into an answer
  (`CApiVideoDecoder.AVideoLongerThanTheContextIsNotReadToItsEnd`); llama.cpp's own ffmpeg decoder ends there
  too since `patches/0097` (`mtmd_helper_video_init_params::max_frames`, set by the server's load).
- **C API**: `jllama_video_decoder` (`open`, optional `start`, `read_frame`, optional `read_audio`,
  `close`, optional `release`, `user_data`) and `jllama_model_load_video`; `jllama_model_load` is it
  with a null decoder.
- **JNI** (`jllama.cpp`, `jni_video_*`) and **Java**: `callback.VideoDecoder` (`open(byte[])`) and
  `callback.VideoStream` (description, `start`, `readFrame(ByteBuffer rgb, w, h)` with a direct
  buffer over mtmd's own frame memory or `null` to skip, `close`),
  `LlamaModel(parameters, progress, decoder)`. **The callbacks run on the thread that made the
  request** (since 2026-12-07, `patches/0094`: the engine tokenizes a request's media there, as
  llama-server's routes do, so the inference thread never waits for a decode -- TODO MM3; before, the
  worker decoded them and every other slot stood still); a request to an attached server reads them on
  the thread of its HTTP route, which is attached to the JVM as the daemon `jllama-video` on its first
  call. The classes and method ids are looked up at load time on the Java thread, because
  `FindClass` on an attached native thread sees only the system class loader. A Java exception is
  printed, cleared and turned into the failure value; nothing unwinds into llama.cpp.
- **Android**: `llama-android/src/main/java/.../android/MediaRetrieverVideoDecoder.java`, the
  decoder over `android.media.MediaMetadataRetriever` (`getFrameAtIndex`, API 28). It is why the AAR
  build compiles against an `android.jar` now (`compileAndroidClasses`; `ANDROID_HOME` /
  `-PandroidJar`), and why the CPU AAR's `classes.jar` is the core's classes plus the package
  `net/ladenthin/llama/android/` (`postrelease.py` and the AAR job's validation know that package and
  require the class). The example app loads a vision model with it and offers `video/*` in its
  attach picker (requirements.md R12.8).

Not passed through: the soundtrack (`read_audio`) in Java (TODO.md). `llama-ffm` passes the decoder
through as well (`FfmLlamaModel.load(parameters, progress, decoder)`, see "Java 22+ without JNI").

Guards of the pass-through: `CApiVideoDecoder` (C++, a stand-in decoder with its own eight-byte
"video" format: frames counted as prompt tokens, `--video-fps` skipping by a null buffer, a decoder
that resamples itself, refusals, release once also on a failed load, a model without a projector, a
model that slept, every call on the requesting thread and another slot answering while the first frame
is held) and `VideoDecoderIntegrationTest` (Java, the same over JNI, plus the thread and an
attached `NativeServer`); neither needs ffmpeg. `OnDeviceVideoDecoderTest` (consumer fixture,
`test-android-emulator`) reads the committed clip through `MediaRetrieverVideoDecoder` on the
emulator. No job runs a vision model on a device.

Guards: `CApiVideo` (C++, the random model and projector, clips ffmpeg writes at test time) and
`VideoInputIntegrationTest` (Java, CI's vision pair and the committed `videos/sample.mp4`: prompt
tokens per frame, the frame rate, the typed, streamed and HTTP paths, a machine without ffmpeg). The
decoding cases skip without the two programs, which no runner image has; `test-cpp-linux-x86_64` and
`test-java-linux-x86_64` install ffmpeg and set `JLLAMA_REQUIRE_FFMPEG`, which turns a skip into a
failure. On the other platforms the cases that need no ffmpeg run, the rest is skipped.

### `getMetrics()` — one object rebuilt from two upstream tasks

`LlamaModel.getMetrics()` / `getMetricsTyped()` return the single server-introspection object the
Java side has always documented: `idle` / `processing` / `deferred` / `t_start`, the cumulative and
current-window `n_*` / `t_*` counter pairs, and a `slots` array. Upstream stopped emitting that in
one piece — **b10408** (#26920) reduced `server_task_result_metrics::to_json()` to the slot array,
and **b10519** (#27376) split the task in two: `SERVER_TASK_TYPE_METRICS` keeps only the counters
(its `to_json()` is unused and returns JSON null; `to_metrics()` renders them as Prometheus text)
while `SERVER_TASK_TYPE_SLOT_GET` carries the slot array plus the idle-slot count.

`handleSlotAction(0, …)` therefore posts **both** tasks and merges the results through the pure
helper `server_metrics_to_json` (`json_helpers.hpp`, unit-tested in `test_json_helpers.cpp`), rather
than letting the Java contract follow upstream's transport split. Durations are converted from
upstream microseconds to the milliseconds the payload has always used. The merge also surfaces the
counters upstream added since — `n_prompt_tokens_cached_total` and the speculative-decoding tallies
(`n_draft_tokens_total`, `n_draft_accepted_total`, `n_draft_verif_steps_total`,
`n_accepted_per_pos_total` — upstream's own spellings, kept verbatim) — which upstream emits only
as Prometheus counters from `to_metrics()`, with no JSON representation at all; `value.ServerMetrics` exposes them with typed getters (plus a derived
`getDraftAcceptanceRate()`). No second JNI entry point and no Prometheus-text parser were needed.

The metrics task is posted with `server_task::metrics_reset_bucket` left at its default `false`, so
`getMetrics()` never resets the current-measurement window; only an HTTP `/metrics` scrape does.

### Native Helper Architecture

The project C++ helpers follow a strict semantic split:

**`json_helpers.hpp`** — Pure data transforms.
- Input: the `json` alias (upstream `common_json` since b10585), `server_task_result_ptr`, plain C++ types.
- Output: `json`, `std::vector`, `std::optional`, plain C++ types.
- Zero JNI calls (`JNIEnv*` never appears).
- Zero llama state (`llama_context*`, `llama_vocab*`, `server_context*` never appear).
- Functions are named without `_impl` suffix — they are the canonical implementation.
- Testable with JSON literals and fake result objects; no JVM and no loaded model required.
- Upstream server headers must be included by the translation unit first (they define `server_task_result_ptr`, `json`, etc.).

Functions: `get_result_error_message`, `results_to_json`, `rerank_results_to_json`,
`parse_encoding_format`, `extract_embedding_prompt`, `is_infill_request`,
`parse_slot_prompt_similarity`, `parse_positive_int_config`, `wrap_stream_chunk`,
`server_metrics_to_json`, `route_error_message`, `get_result_error_code`.

**`log_helpers.hpp`** — Pure log-formatting transforms.
- Input: `ggml_log_level`, message text (`const char*`), an explicit `std::time_t` timestamp.
- Output: `const char*` level label / `std::string` JSON.
- Zero JNI calls (`JNIEnv*` never appears).
- Zero llama/server state — depends only on the `ggml_log_level` enum (from `ggml.h`) and
  nlohmann/json; no upstream server headers required (more standalone than `json_helpers.hpp`).
- Functions are `[[nodiscard]] inline`, named without an `_impl` suffix — the canonical implementation.
- Testable with literal levels/strings and a fixed timestamp; no JVM and no loaded model required.

Functions: `log_level_name`, `format_log_as_json`.

**`jni_helpers.hpp`** — JNI bridge helpers, split into two layers:

*Layer A* (no server headers required): handle management.
- `jllama_context` struct — owns `server_context` (value member, pimpl inside), background
  worker thread, cached `vocab`, saved `params`, and a `readers` map for streaming tasks.
- `get_jllama_context_impl` — reads Java `ctx` handle, returns the `jllama_context*` wrapper.
  Does NOT throw on zero handle (valid no-op for destructor-style calls).
- `jint_array_to_tokens_impl` — reads a Java `int[]` into `std::vector<int32_t>`.

*Layer B* (requires upstream server headers in the TU before `jni_helpers.hpp`): orchestration.
Includes `json_helpers.hpp` so all bridge helpers can call transforms directly.
- `utf8_to_jstring_impl` — builds a `java.lang.String` from raw standard-UTF-8 bytes via the cached
  `String(byte[], "UTF-8")` constructor. **Payload text must never go through `NewStringUTF`**: JNI
  specifies *Modified* UTF-8 input there, so standard UTF-8 containing supplementary-plane
  characters (every 4-byte emoji) is spec-invalid — Android CheckJNI aborts on it. The mirror of
  `parse_jstring`'s `String.getBytes("UTF-8")` input path.
- **Messages go through `jni_utf8.hpp`** (`throw_utf8_impl`, `new_string_utf8_impl`): the same rule for
  error text, which quotes paths and request content. ASCII stays on `ThrowNew`/`NewStringUTF`
  (identical in both encodings), anything else crosses as bytes. Self-contained (jni.h only, no cached
  ids), so `train_engine.cpp`, which never includes this header, uses it too. A new `ThrowNew` or
  `NewStringUTF` with text that is not a literal goes through it.
- `json_to_jstring_impl` — serialises any `json` value to a JNI string via upstream
  `safe_json_to_str` (dump with `error_handler_t::replace`, so content ending in an incomplete
  UTF-8 sequence yields U+FFFD instead of throwing `json::type_error 316`) + `utf8_to_jstring_impl`.
- `vec_to_jarray_impl<JArray,JElem,CppElem>` — generic C++ vector → JNI primitive array.
- `embedding_to_jfloat_array_impl` — converts `std::vector<float>` to `jfloatArray`.
- `tokens_to_jint_array_impl` — converts `std::vector<int32_t>` to `jintArray`.

The `_impl` functions are what the JNI shells (`jllama.cpp`, `native_server.cpp`, `rpc_bridge.cpp`) call; the model logic behind them is the C API's (see "The C API"). A helper nothing calls any more is deleted with its tests, not kept for them (TODO J7: `require_json_field_impl`, `results_to_jstring_impl` and nineteen cached JNI classes and method ids of `java.util` collections, which `JNI_OnLoad` looked up for nothing since the shells moved to JSON strings).

**Include order rule:**
```
// In jllama.cpp and any TU that uses Layer B helpers:
#include "server-context.h"   // upstream server headers must come first
#include "server-queue.h"
#include "server-task.h"
#include "server-common.h"
#include "server-chat.h"
#include "jni_helpers.hpp"    // includes json_helpers.hpp internally
```

**Adding a new pure transform** (e.g. a new JSON field parser):
- Add it to `json_helpers.hpp`. No JNI, no llama types.
- Add tests to `src/test/cpp/test_json_helpers.cpp`.

**Adding a new JNI bridge helper:**
- Add it to `jni_helpers.hpp` in the appropriate layer.
- If it needs upstream server types, put it in Layer B (after the `json_helpers.hpp` include).
- Add tests to `src/test/cpp/test_jni_helpers.cpp`.

### The JNI exception boundary — `jni_guard_impl`

An exception that escapes a native method and unwinds across the JNI boundary is **undefined
behaviour and aborts the JVM** on most implementations. **Every `Java_*` entry point must therefore
convert anything that escapes into a Java exception**, and there are 62 of them across four TUs —
`jllama.cpp` (49), `native_server.cpp` (7), `rpc_bridge.cpp` (5), `train_engine.cpp` (1).

The mechanism is `jni_guard_impl(env, exception_class, [&]() -> Ret { … })` (`jni_helpers.hpp`,
Layer A). It is **additive**: an entry point that already converts `std::exception` itself keeps
doing so and never reaches the guard's handlers. What the guard adds everywhere is the
**`catch (...)` arm** — the case for an exception type not derived from `std::exception`, which
otherwise has no backstop at all. On a catch it returns the zero/`nullptr` sentinel for the entry
point's return type.

Two rules the handler keeps, both pinned by tests in `test_jni_helpers.cpp`:

- **Never `ThrowNew` over an already-pending Java exception.** The JNI spec forbids most calls in
  that state, and the pending exception is the more precise error — so it is left in place.
- **Never `ThrowNew` with a null class.**

**Three entry points are deliberately NOT routed through it, and each uses a function-try-block
instead** (which also avoids reindenting a `goto`-carrying body): `JNI_OnLoad` runs before
`c_llama_error` is cached and `JNI_OnUnload` after it is released, so neither has a class to throw
with — `JNI_OnLoad` returns `JNI_ERR` (the JVM surfaces that as `UnsatisfiedLinkError`) and
`JNI_OnUnload` swallows. `LlamaTrainer_finetuneNative` reports failure as its **return string**
rather than a Java exception, and `train_engine.cpp` deliberately keeps its own `nlohmann` alias
and never includes `jni_helpers.hpp`, so its backstop returns an error string to preserve that
contract.

**Two Java classes, chosen by what upstream would answer.** `c_llama_error` (`LlamaException`) is the
backstop and the class for everything that is not the request's fault; `c_llama_invalid_request`
(`InvalidRequestException`, a subclass) is thrown wherever llama.cpp's own HTTP server answers `400`,
so that `OpenAiCompatServer` can answer `400` too without matching on message text (it maps the type
like the `IllegalArgumentException` of its own validation; everything else is `500`). Three helpers
in `jllama.cpp` decide it: `throw_invalid_request` for request *parsing* (an invalid request whatever
the parser threw — upstream's parsers mix `std::invalid_argument` and `std::runtime_error` for the
same kind of defect; also behind `parse_json_params` and `require_json_field`),
`throw_by_exception_type` for upstream code whose exception type carries the verdict
(`std::invalid_argument` and `common_json_error` → 400, else 500 — the rule of upstream's `ex_wrapper`
in `tools/server/server.cpp`; tokenization, `format_prompt_infill`, the `/v1/systemone` handler), and
`error_class_for` for a failed task result (`get_result_error_code` reads the code
`format_error_response` put into it: 400 for `ERROR_TYPE_INVALID_REQUEST` and
`ERROR_TYPE_EXCEED_CONTEXT_SIZE`). A `ThrowNew(c_llama_error, …)` is still right for a missing
capability (`--embedding`, `--reranking`, FIM tokens: upstream answers those `501`) and for a broken
result. Pinned model-free by `OpenAiCompatServerHttpTest` (a backend throwing the typed exception is
`400` on every surface, a plain `LlamaException` `500`) and model-backed by `ErrorHandlingTest` and
the two server integration tests (an empty `input` array, a `/v1/completions` body without a prompt).

**When you add a native method, wrap it.** The guard is not enforced by a test — a new unguarded
entry point is invisible until something throws through it in production.

**And declare it in `src/main/cpp/jllama.h` by hand.** That header is committed and maintained
manually -- nothing regenerates it, `mvn compile` included, whatever older notes here say -- and it
is what gives the `LlamaModel` entry points in `jllama.cpp` their C linkage (they are not inside an
`extern "C"` block there). A method missing from it compiles and links, but under its C++-mangled
name, so the JVM cannot find it and the first call throws `UnsatisfiedLinkError`. Caught this way
for `handleSystemOne` at the b11361 bump, before the first build. `JniHeaderTest` (model-free) holds
the header to the class: a declaration per native method of `LlamaModel`, none for a removed one, and
each comment block's signature equal to the method's JNI descriptor.

### Parameter Flow
Java parameters are serialized to JSON strings and passed to native code, which deserializes them using nlohmann/json. This avoids complex JNI field mapping for the many llama.cpp parameters.

### Native Library Resolution
`LlamaLoader` tries in order:
1. System property `net.ladenthin.llama.lib.path` -- a **natives directory** (README, "Natives outside
   Maven"): the library jar's directory unpacked, optionally with module jars' files copied flat into
   it. `loadFromDirectory` loads it with the jar branch's logic minus the extraction: the files its
   `jllama-extras.txt` names by full path first (Windows: `ggml-base.dll`, `ggml.dll` -- a bare
   `System.load` of `jllama.dll` failed there until 5.2.x, because Windows resolves imports from
   `java.exe`'s directory and `PATH`, not from the DLL's), then the library; `jllama-build.txt` feeds
   `getBuildInfo()`; a `jllama-files.txt` entry that is missing is reported; the modules present are
   recognised by file name (`MODULE_LIBRARY_NAMES`, held to `natives.csv` by `check-natives.py`) and
   named in the same loader line; the `backend` filter has no effect and says so. The temp-directory
   cleanup and the module selection run only when the jars are reached, so a stale filter cannot fail
   a `lib.path` start. Proven by `NativeLibraryLoadSmokeTest` in a fresh JVM on every `test-java-*`
   job and by round 3 of every smoke row (`smoke_natives_directory`).
2. `System.loadLibrary` on Android (the AAR's `jni/`), then every `java.library.path` entry as a natives
   directory (same branch)
3. The natives jars on the classpath: the library directory `net/ladenthin/llama/{os}/{arch}/{backend}/`
   of the platform (`LIBRARY_BACKENDS`: `metal`, else `cpu`), extracted together with every GPU module
   directory present (`MODULE_BACKENDS`, filtered by `net.ladenthin.llama.backend`, each checked against
   the library's `jllama-build.txt`), then loaded (see "Natives jars"). `LlamaModel`'s static block warns
   when the loaded build's tag differs from `LlamaCppVersion`, or its `net.ladenthin:llama` version
   (`jllama.version` of `jllama-build.txt`, else the library's own `jllama_api_version`,
   `LlamaModel.getJllamaApiVersion()`) from the version of the classes (`loader.ForeignBuildCheck`, a
   filtered resource next to it; since 2026-12-07, TODO AB9) (either branch).

### Cross-compilation
Docker-based cross-compilation scripts are in `.github/dockcross/` for **Android** targets and the
two x86_64 manylinux_2_28 jobs (modular CPU, the CUDA module). **Linux `aarch64` is built natively** on a
GitHub `ubuntu-24.04-arm` runner inside the pypa manylinux_2_28 image, through
`.github/manylinux/manylinux_2_28-aarch64` (see "Linux aarch64" below). Deleted wrappers: the
`dockcross-linux-arm64-lts` cross-compiler (GCC 8.5), the never-wired 32-bit `dockcross-android-arm`,
and `dockcross-manylinux2014-x64` (GCC 10 cannot build the AVX-VNNI/AMX CPU variants).

### Linux aarch64: native build in the manylinux_2_28 image

The `crosscompile-linux-aarch64` job (id kept for its downstream `needs:` reference; display name
**"Build manylinux_2_28 aarch64 (CPU variants)"**) builds **natively on `ubuntu-24.04-arm`, inside
`quay.io/pypa/manylinux_2_28_aarch64`** (AlmaLinux 8, gcc-toolset-14 = GCC 14.2.1, glibc 2.28),
through the wrapper `.github/manylinux/manylinux_2_28-aarch64`, modular with the CPU variants
(`-DJLLAMA_BACKEND_DL=ON`, see "Modular natives").

**History, because each step had a reason.** The original `dockcross/linux-arm64-lts` cross image
(GCC 8.5 / glibc 2.17) could not compile llama.cpp b9789 (its C++17 CTAD-in-`new` needs GCC >= 12),
so the job moved to a native build on the arm64 runner with Ubuntu's `gcc-14`, as upstream's own
`ubuntu-cpu` aarch64 release job does -- at the price of a **glibc ~2.39** floor. The CPU variants
then asked for the same image generation as x86-64, and the pypa manylinux_2_28 aarch64 image gives
GCC 14 **and** glibc 2.28: the floor **falls** to 2.28 (RHEL 8, Ubuntu 20.04, Debian 10, Amazon Linux
2023 and later). Not dockcross's `manylinux_2_28-aarch64`: that is an **amd64 image with a
crosstool-NG cross-compiler** (measured: platform `linux/amd64`, 1.9 GB), i.e. a cross build on an
x86 runner; the pypa image is native arm64 (0.5 GB) and runs where the artifact runs.

Wiring:
- `runs-on: ubuntu-24.04-arm`; no `setup-java`/`mvn compile` (the JNI header is committed, and the
  dockcross x86-64 jobs never ran Maven either). The wrapper runs `build.sh` in the container as the
  runner's uid, with the repository mounted at `/work` and `HOME=/tmp`.
- `MANYLINUX_ARGS: "-e SCCACHE_WEBDAV_ENDPOINT -e SCCACHE_WEBDAV_TOKEN -e USE_CACHE"` forwards the
  cache env like `DOCKCROSS_ARGS`; `build.sh` fetches the aarch64 static-musl sccache inside the
  container (curl is in the image) and the probe guards it.
- The image is pinned by **digest** in the wrapper (tag `2026.12.26-1`). Bump it deliberately, with a
  Publish run: it decides the glibc floor `verify-native-deps.py` enforces (`GLIBC_2.28`) and the
  compiler.
- No `ctest` (the modular build has no static CPU backend for `jllama_test`): **`test-cpp-linux-aarch64`**
  builds the default static library with `gcc-14` on the same runner and runs the C++ suite on real
  ARM hardware, as this job did before.
- Branch protection: a required check pinned to "Build and Test Linux aarch64" must be repointed.

### Linux s390x: big-endian cross-build, IBM Z CPU variants, qemu test gate

`build-linux-s390x` adds **IBM Z (s390x, big-endian)** — the one target whose
byte order differs from every other platform. It **cross-compiles** at native x86 speed — no emulated
build — a **modular library jar with one CPU module per IBM Z level**, and `test-cpp-linux-s390x`
runs the **full C++ unit suite under `qemu-user`** against the static build of the same toolchain.

**The CPU variants (since 6.1.0).** `-DJLLAMA_BACKEND_DL=ON` with the toolchain below: `libjllama`,
`libllama`, `libmtmd`, `libggml`, `libggml-base`, `libggml-rpc` and `libggml-cpu-z13` (scalar),
`-z15` (VXE2) and `-z16` (VXE2 + NNPA), of which `ggml_backend_load_best` loads the best by the
kernel's `AT_HWCAP` (`arch/s390/cpu-feats.cpp`: VXE2 bit 15, NNPA bit 20). Everything but the two
vector modules is built at the toolchain's `-march=z13`, so the floor stays z13. **Two things in
upstream's s390x variant list needed `llama/patches/0023`:** clang could not build the vector modules
(`ggml-cpu-impl.h` and `llamafile/sgemm.h` both include `<vecintrin.h>`, and clang's copy has no
include guard -- "redefinition of 'vec_extract'"; GCC's has one, and upstream documents GCC as the
s390x compiler), and the list started at z15, so a z13/z14 would have had no CPU backend at all. The
patch drops the include from `sgemm.h` (it declares no vector type, and both its includers include
`ggml-cpu-impl.h` too; it came with ggml-org/llama.cpp#14273) and adds the scalar `z13` variant. z17
(`-march=arch15`) is skipped by ggml's own compiler check: clang 18 does not accept the flag.
**Measured on cfarm191** (z16, LinuxONE, Debian 13, clang 19.1.7, b11901 with the patch; Qwen3-0.6B
Q4_K_M converted to big-endian, `llama-bench -t 4 -p 64 -n 16`, two interleaved rounds): `z13`
19.7-19.8 / 13.6-13.8 t/s, `z15` 90.0-95.5 / 57.3-58.3, `z16` 82.6-88.3 / 51.9-53.9 (prompt /
generation) -- 4.5x and 4x over the scalar library every jar up to 6.0.x shipped. Correctness, by
`llama-perplexity --kl-divergence` against a Q8_0 reference computed on `z13`: the Q4_K_M model
lands at a mean KLD of 0.0777 on `z13` and 0.0746 on `z16` -- equally far from it; the 0.0087
between the two modules is about a tenth of what the quantization costs. The CI-built jar (run
40475405391) loads `libggml-cpu-z16.so` there and serves the same model through `ServerLauncher` at
29.9-35.6 t/s generation with 4 threads, against 9.9-10.0 for the static 6.1.0-SNAPSHOT jar before
it. **Under qemu** (the
`c_abi` run of `build-linux-s390x`, the RHEL 8 row of `smoke-glibc-floor`) ggml loads `z15`:
qemu-user's CPU model has VXE2 and no NNPA, so CI runs the vector code too, in emulation (measured
locally with the job's toolchain: `c_abi` reports `CPU : VXE = 1`, and the library loads in the UBI 8
OpenJDK 21 image on RHEL 8.10). `build-linux-s390x` checks that all three modules were built: a
variant whose `-march` the compiler rejects is skipped by the configure, not reported.

**The toolchain gives it the manylinux_2_28 floor** (glibc 2.28, `GLIBCXX_3.4.25`, `CXXABI_1.3.11`),
like the other two Linux CPU jars, without an s390x runner:
`.github/manylinux/manylinux_2_28-s390x-sysroot` unpacks the pypa `manylinux_2_28_s390x` image
(pinned by digest; nothing of it is executed) as a sysroot, and `.github/manylinux/s390x-toolchain.cmake`
compiles with Ubuntu 24.04's `clang-18` (`--target=s390x-linux-gnu --sysroot=…
--gcc-install-dir=<gcc-toolset-14 in the sysroot> -march=z13`) and links with `binutils-s390x-linux-gnu`
(`--ld-path`). clang takes the toolset's crt files, libgcc and libstdc++ exactly as a native
gcc-toolset build would — the system `libstdc++.so.6` of GCC 8 plus `libstdc++_nonshared.a` through
the toolset's linker script, whose absolute paths ld resolves inside the sysroot. No packaged x86 GCC
targets s390x with glibc 2.28, and running the toolset's own s390x gcc under qemu would take hours per
(uncached) tag build. `-march=z13` is the arch11 baseline the former GCC cross build defaulted to (and
RHEL 8's). The toolchain's emulator is `env QEMU_LD_PREFIX=<sysroot> qemu-s390x-static`, so `ctest`
runs against glibc 2.28 and GCC 8's libstdc++ -- the oldest runtime the jar promises; the prefix must
be an environment variable, not qemu's `-L`, because googletest's death tests re-execute the binary
through binfmt_misc without arguments (with `-L` the six `RpcComm` death tests failed on
`Could not open '/lib/ld64.so.1'`). The sysroot path is a cache variable, so a reconfigure without
`JLLAMA_S390X_SYSROOT` in the environment still finds it. The job then runs `verify-native-deps.py` on
its own tree, and `smoke-glibc-floor` loads the jar on RHEL 8.10 s390x under qemu.

**Mixing clang's objects with GCC's needs `s390x-typeinfo-names.ld`** (next to the toolchain, passed as
`-Wl,-T` with `INSERT`, so it only augments ld's default script). The s390x ABI promises every global
symbol an even address and GCC relies on it, loading addresses with `LARL` (`R_390_PC32DBL`, counted in
halfwords); clang emits typeinfo name strings (`_ZTS*`, COMDAT) with the alignment of `char`
(`GetAddrOfTypeName` in `ItaniumCXXABI.cpp`, unchanged on LLVM main in 2026-10), and the copy a link
keeps is clang's, from our objects. gcc-toolset-14's `libstdc++_nonshared.a` is GCC code
(`fs_path80.o`'s `_M_get_deleter` loads `_ZTSSt19_Sp_make_shared_tag`), so the link failed with
`misaligned symbol ... for relocation R_390_PC32DBL` whenever the strings before it added up to an odd
size: green on main, red in the next PR's `jllama_test` link (#577). The script puts every
`.rodata._ZTS*` into one output section with `SUBALIGN(2)`. Measured with Ubuntu's s390x cross GCC
standing in for the toolset (a GCC archive whose `_M_get_deleter` uses `LARL`, clang objects in front
of it, the real toolchain file over a sysroot in the RHEL layout): the link fails without the script
and succeeds with it, for an executable, a PIE and a shared object, and the program runs under qemu.
**The script reaches only names in a `.rodata._ZTS*` section of their own**, and clang gives one only
to COMDAT names; those of classes with a key function and of internal types (lambdas) sat in plain
`.rodata`, so the toolchain also passes **`-fdata-sections`**. **And the link is not the test:** it
fails only where GCC code happens to reference an odd name, so `verify-native-deps.py` reads the
static symbol table of every s390x library and fails any `_ZTS*` at an odd address -- by every
binding, because the export map makes all of `libjllama`'s local (`TYPEINFO_NAME_ALIGNMENT` in
`nativedeps.py`; a `libjllama` without any typeinfo name fails too, since it would pass vacuously;
the other libraries of the directory are checked when they carry any). It runs in
`build-linux-s390x` after the build. Measured on two local builds of the library with the
stand-in sysroot: script alone, 444 of 1833 typeinfo names odd; script plus `-fdata-sections`, 0.

Until 2026-10-25 the job used the runner's `g++-s390x-linux-gnu` (GCC 13) with its glibc 2.39
sysroot: the 6.0.0 jar referenced `GLIBC_2.38` (`__isoc23_strtol` & co., `fmod`), `GLIBCXX_3.4.32`
and `CXXABI_1.3.13`, and failed to load on RHEL 8/9 and Ubuntu 22.04 while every job was green --
`GLIBC_CEILING` held only the manylinux directories, and the qemu `ctest` ran against the same new
sysroot. Measured after the move (b11887): `GLIBC_2.27`, `GLIBCXX_3.4.25`, `CXXABI_1.3.11`, new
dependencies `libpthread.so.0` and `libdl.so.2` (glibc 2.28 has not merged them yet), 694/694 C++
tests under qemu against the sysroot and natively on a LinuxONE z16 (cfarm191, Debian 13), and the
jar loads on RHEL 8.10 s390x where the 6.0.0 one fails with `GLIBC_2.38 not found`.

That `ctest` run (`test-cpp-linux-s390x`) is a **real big-endian correctness gate** for the byte-order-sensitive surface — the
little-endian WAV writer (`tts_wav.hpp`), the JSON/token/embedding transforms, and the JNI helpers —
which is where an endian bug in *our* code could hide. Model-backed **Java** tests are deliberately
**not** run under emulation (a JVM + GGUF inference under `qemu-user` is slow and flaky); the Java↔JNI
boundary uses host-native array copies (endian-transparent), so the C++ gate covers the actual risk.
The job runs as four parts (`ctest -I <part>,,4`, every fourth test), since the whole suite took 5 h 20 min
of GitHub's 6 h in one job (run 50306113858), with two hours per test: two speech sweeps took 57 minutes each.
`-DGGML_OPENMP=OFF` sidesteps cross-libgomp issues (ggml uses its own `std::thread` pool).
`-DGGML_NATIVE=OFF` switches VXE off for everything outside the variant modules, which carry their
own `-march`; **do not pass `-DGGML_VXE=ON`**: ggml then adds VXE2 to every variant, the `z13` one
included, which would score 0 without VXE2 and leave a z13/z14 without a CPU backend (the static
build of the test job stays scalar; the `0013` note of `docs/history/dropped-llama-patches.md`
measured what the flag does to it). s390x is a
CPU platform like aarch64, so it ships as the natives jar `cpu-linux-s390x`, part of `llama-platform`
(`OSInfo` maps `os.arch=s390x` → `Linux/s390x`).
**Fail-loud** and in `package.needs` like every other build. (Upstream llama.cpp already supports s390x
— it ships `ubuntu-s390x` with GGUF big-endian handling — so the native inference path is upstream's
concern; this job validates only *our* layer's endian-safety.)

## Testing

### Java tests
Require a model file. The CI downloads models from HuggingFace:
- **LlamaModel tests**: CodeLlama-7B-GGUF (`codellama-7b.Q2_K.gguf`)
- **RerankingModel tests**: Jina-Reranker model

**CI model policy (publish.yml): the full model set is downloaded and exercised on EVERY
Java test job** — Linux x86_64, all three macOS arm64 jobs (Metal / no-Metal / Metal-15), and
both Windows jobs (MSVC + Ninja). That includes the nomic embedding model, the SmolVLM vision
model + mmproj, and the Qwen3-TTS backbone + mmproj (`ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF`,
smallest available quants: `Qwen3-TTS-12Hz-1.7B-Base-Q4_K_M.gguf` backbone +
`mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf` mmproj — no smaller mmproj quant is published), with
their `-Dnet.ladenthin.llama.*` properties set, so `LlamaEmbeddingsTest`, `MultimodalIntegrationTest`,
and `TtsIntegrationTest` are **intended** to run on every platform rather than self-skipping.

**How the paths resolve (this was silently broken until it was fixed after the b10618 bump).**
Surefire's working directory defaults to the **module** basedir (`<workspace>/llama`), while the
shared GGUF cache is restored to `<workspace>/models/` and every model path — the `TestConstants`
constants and the `-Dnet.ladenthin.llama.*` properties alike — is stated relative as `models/…`.
Those therefore resolved to `<workspace>/llama/models/…`, which does not exist: **every**
model-gated class aborted in its `@BeforeAll` `Assumptions.assumeTrue(file.exists())` and reported
as *nothing at all* while the job still went green, on every `test-java-*` job. Note the precise
shape, because it defeats the obvious guard: a class-level `@BeforeAll` assumption makes Surefire
record `tests="0" errors="0" skipped="0"` — the class contributes **no** test entries, so a check of
the form "did this run skip anything?" is blind to it. The only thing that catches it directly is a
floor on the number of tests actually executed -- `.github/verify-test-counts.sh`, run by every
`test-java-*` job: no class with zero entries, no class whose every test was skipped unless
`.github/skipped-test-classes.txt` names it for the runner's OS with a reason (six classes: five measured on
run 47684446701, TODO JT2, and `NativesWithoutApiVersionTest` on Windows, which has no `cc` for its stand-in library), and at least 2600 tests executed (run minus skipped;
measured at b12723, the Windows job executes 2736 and a checkout without the models about 2330; until
2026-11-29 the floor was 1800, which a run without any model passed). It is why several stale
assertions (e.g. `LlamaModelTest#testGetMetrics` against a payload shape upstream had dropped at
b10408) never failed in CI. The fix is **`TestConstants.resolveModelPath` /
`resolveModelProperty`**, which accept either layout — module-relative first, then the reactor root
— so a developer with models under `llama/models/` and CI with them at the workspace root both
work, with no workflow change. Every `TestConstants` path constant is routed through it, as is
every `-Dnet.ladenthin.llama.*` fixture property; `TestConstantsTest` pins both the resolver and
the wiring (a future edit that drops the wrapper from a constant fails that test rather than
silently re-muting the suite). `llama-langchain4j` had the identical defect and carries the same
resolver as `TestModelPaths` (test classes are not shared between modules).

`fetch-models.sh` treats every model a job asks for as **required** (a missing or changed model
hard-fails the job before tests run, so a download regression can never silently downgrade to a
skip). **The tests default to
exactly the CI model set**: every model-gated test reads its path through a `TestConstants`
`DEFAULT_*` constant (`models/<file>`), a `-Dnet.ladenthin.llama.*` property only overrides it, and
`TestConstantsTest.theModelDefaultsAreExactlyTheCiModelSet` asserts that the `.gguf` constants and the
rows of `models.csv` are the same set in both directions (a row no constant names is downloaded for
nothing; a constant naming a model the list lacks self-skips in CI). So the test jobs pass **no** model
properties. That also closed a gap this file used to describe: `LlamaTrainerIntegrationTest` defaults
to `stories260K.gguf` and runs on every Java test job, so the Java → JNI → native trainer round trip
has a runnable guard. `AudioInputIntegrationTest` runs since 2026-11-17 on Ultravox v0.5 over
Llama-3.2-1B (feature `audio`, 2.2 GB, `ggml-org/ultravox-v0_5-llama-3_2-1b-GGUF`) with its committed
clip (`src/test/resources/audios/sample.wav`). `SystemOneIntegrationTest` runs whole since 2026-11-11: its answering cases take upstream's
own test model for the route, `tinylaya-for-testing-Q8_0.gguf` (feature `decision`).
The model set has a **single source of truth: `.github/models.csv`**, one `filename,feature,sha256,url`
row per model (`#` comments): the **feature** says what the model is in the set for (`text`, `draft`,
`reasoning`, `tools`, `rerank`, `embedding`, `vision`, `tts`, `pockettts`, `chatterbox`, `zonos`, `kokoro`, `tinyvoca`, `realtime`, `decision`, `audio`, `mtp`, `train`), the **URL** is pinned to a
Hugging Face commit (`resolve/<commit>/`, never `main`) and the **SHA-256** is the file's. A job
gets its models from the composite action **`.github/actions/fetch-models`**, naming the features it
needs (`features: draft tts`; none = every row); it runs **`.github/fetch-models.sh`**, which downloads
those rows from Hugging Face with the **`HF_TOKEN`** secret (a fine-grained read-only token; on a
fork pull request it is absent and the download is anonymous), refuses a file whose SHA-256 differs,
and keeps a file that is already there with the right hash (so the same command fills a local
`models/`). What each job asks for:

| Job | Features |
|---|---|
| `test-java-linux-x86_64`, the five `java-tests.yml` callers | all |
| `test-java-llama-langchain4j-integration` | `reasoning embedding rerank tools` |
| `test-java-llama-ffm` | `draft tts vision rerank decision mtp` |
| `test-java-llama-atmosphere-agent-integration`, `smoke-agent-linux` | `tools` |
| `smoke-natives` (4 rows), `test-android-emulator`, `test-android-llmservice` | `draft` |
| `post-release.yml` `consumer` | `train` |

`buildcheck/models.py` (`check-natives.py`) holds the rows to that format (four fields, one
lower-case word as feature, a lower-case SHA-256, a pinned URL that names the row's file, no file
twice) and every `features:` of publish.yml to a feature of the list. **Moving a model** means a new
commit in its URL and the new SHA-256 in the same row (`/api/models/<repo>/revision/main` gives the
commit, `/api/models/<repo>/paths-info/<commit>` the `lfs.oid`, which is the SHA-256).

**Until 2026-10 the set went through the GitHub Actions cache**, and why that ended is worth keeping:
a `download-models` job fetched every row into one entry keyed `gguf-models-<hash of models.csv>`
(6.1 GB, `enableCrossOsArchive`), a three-OS `verify-model-cache` job proved it restorable, and
`restore-models` brought **the whole entry** to every job that needed any model -- one cache entry
cannot be restored in part -- about 20 times and 100 GB per Publish run. One restore failed with
"Egress is over the account limit" (run 40580317285), the repository's caches stood at 11.1 GB of the
10 GB GitHub keeps, and the one cold-cache download in between had to come from Hugging Face
anonymously, from a runner IP whose shared rate limit answered 429. A cache entry per feature would
have needed one fixed `actions/cache` step per entry (a composite action cannot loop over `uses:`)
and kept the egress on GitHub; Hugging Face with a token serves each file on its own and counts the
requests against the account. (The cache design had hardened after run 28805360584, when an entry
re-saved **empty** after an eviction and a `validate-models.bat` whose `exit /b 1` never fired let the
Windows jobs self-skip every model-backed test; the SHA-256 check is the stricter form of that gate.)
The remaining `*_MODEL_NAME` env vars of publish.yml
serve only the consumers outside the llama module's tests (smoke scripts, Android emulator jobs,
langchain4j/agent integration); `check-natives.py` fails when one is not a filename of `models.csv`.
Locally the model tests self-skip when a GGUF is absent (`Assume.assumeTrue`), so a partial local
checkout is fine.


**Never compare two generations across a prompt-cache hit.** A second request with the same (or a
prefix-equal) prompt and `cache_prompt` (the default) takes every prompt token but the last from the
slot and re-evaluates that one token in a batch of its own (upstream `[TAG_PROMPT_LOGITS]`); its
logits are not bit-identical to the batched prompt evaluation of the first request, and a greedy near
tie flips -- measured on the random test model over 4000 prompts: the first token's logprob differs
in 3999 first-vs-second pairs and the text in 4, while the second and the third request (both over
the cached prefix) agree in all 4000 and two requests with `cache_prompt=false` are bit-identical.
`ChatScenarioTest#testChatCompleteTextMatchesChatCompleteContent` was that lottery and lost once on
the MSVC Windows job (run 39702748614, F272). So a test that needs two generations to agree either
sets `withCachePrompt(false)` on both and proves it through the response's `timings` (`cache_n` 0,
`prompt_n` equal to the prompt tokens), or compares the second with the third cached request and
asserts the reuse (`cache_n == prompt_tokens - 1`, `prompt_n == 1`) -- never the first with the second.
A sweep of every test tree the same day rewrote eight more (the ledger's F272 Nachtrag names them);
the helpers to reuse are `MemoryManagementTest#assertCachedPrefixReused`,
`ChatScenarioTest#assertWholePromptEvaluated` and `test_c_api.cpp`'s `without_prompt_cache` /
`expect_whole_prompt_evaluated`.
**The same holds across batch shapes**: one batch against `-ub 1`, a target that verifies drafts in
batches against one that decodes alone. Those answers agree up to rounding, and a greedy near tie may
fall either way, so `test_c_api.cpp` compares them with `greedy_completion` / `expect_same_greedy_answer`
(the logprobs of the two best candidates of every step within 1e-3, the chosen token equal unless the
step was a near tie, after which nothing more is compared; `GreedyComparison` holds the helper to that)
and not by their text (TODO X1-1).


Test files are in `src/test/java/net/ladenthin/llama/` and `src/test/java/examples/`.

### C++ unit tests

**No JVM and no model file required.** All tests run on pure data structures using mock
objects. The binary is named `jllama_test` and is built by CMake when `BUILD_TESTING=ON`.

#### Commands

```bash
# 1. Configure (once per fresh clone or after CMakeLists.txt changes)
cmake -B build -DBUILD_TESTING=ON

# 2. Build (incremental; -j$(nproc) uses all CPU cores)
cmake --build build --config Release -j$(nproc)

# 3. Run all tests
ctest --test-dir build --output-on-failure

# Count tests across all files
grep -rn "^TEST\b\|^TEST_F\b\|^TEST_P\b" src/test/cpp/ | wc -l

# Run a single named test (GoogleTest filter syntax)
ctest --test-dir build --output-on-failure -R "ResultsToJson"
```

#### Test files

| File | Tests | Scope |
|------|-------|-------|
| `src/test/cpp/test_utils.cpp` | 163 | Upstream helpers: `server_tokens`, `server_grammar_trigger`, `gen_tool_call_id`, `json_value`, `json_get_nested_values`, UTF-8 helpers, `format_response_rerank`, `format_embeddings_response_oaicompat`, `oaicompat_completion_params_parse`, `oaicompat_chat_params_parse`, `are_lora_equal`, `token_piece_value`, `json_is_array_and_contains_numbers`, `format_oai_sse`, `format_oai_resp_sse`, `format_anthropic_sse`, `parse_lora_request`, `common_chat_parse` over malformed UTF-8 (the `ContentOnlyParseUtf8` guard, which pins upstream #29161's one-U+FFFD-per-invalid-run contract — formerly the guard for the dropped `patches/0011`), and a pythonic tool call of LFM2's template whose quoted argument holds raw control characters (`PythonicToolArguments`: valid JSON `arguments` since upstream #31937, red before it), and Llama 3.2's template, whose tool calls are bare JSON without a start marker, under `tool_choice` `auto` (`LazyToolGrammar`: a lazy grammar with a pattern trigger on the call's opening `{"name":`, which does not fire on plain text, the call still parsed, no grammar under `none`; since upstream #32497, red before it: no grammar at all), LFM2.5-VL's template, whose tool list has no `[` after `List of tools: `, parsing a pythonic call with `True` and `None` into JSON (`Lfm25VlToolCalls`: upstream #32843, b12645; red before it, which gave the template the generic parser and failed the parse), and Inkling 2 Small's template taking a call's name from its JSON -- a call without a name before `<|content_invoke_tool_json|>` under `auto` and `required`, another name there, a tool that was not offered with spaces in its JSON (`InklingToolCalls`: upstream #32833, b12650; red before it), and K2 Horizon's parser over a template of this project's own in the real one's shape, reading a call whose `<ifm|tool_calls>` section opens before the thought is closed, at high and medium effort, whole and streamed a character at a time -- neither the reasoning nor the content holding a `<` of a tag on the way --, with the real closer still the first end tag the reasoning budget forces, and a thought closed by any of its end tags, the generic `</ifm|think>` of medium effort included, with a text and a call after it (`K2HorizonToolCalls`: upstream #32993, b12830; red before it, which read the call as reasoning, and red with the generic closer left out of the parser's closers; the parser told from the automatic one by `<ifm|arg_type>` among its preserved tokens, which the template, `k2_horizon_template.hpp`, never writes), and the Olala parser (b12935, #33514) over upstream's own template, read from the fetched tree (`JLLAMA_LLAMA_CPP_SOURCE_DIR`, `models/templates/OVHaiLLM-Olala-v1.0-mini.jinja`): a call in the `tools` channel with its id and the reasoning of the `analysis` channel, parallel calls over several lines, and `<toolcalls>` written in the answer kept as text (`OlalaToolCalls`; red at b12934 with the template copied into the tree), and Qwen4's parser over upstream's own template (b12969, #33626, `models/templates/Qwen4-35B-A3B.jinja`): the generation prompt opens the thought with a bare `<think>`, the budget's end tags are `</think>` and `<tool_call>`, and a thought, a text and a call written without separators are read apart (`Qwen4ToolCalls`; red at b12968, whose parser opened `<think>\n` and ended with `\n</think>`), and `fs_validate_filename` refusing a Windows device name on every platform (`FsValidateFilename`, `patches/0066`), and a named tool choice over every template of the fetched tree (`NamedToolChoiceEveryTemplate`, TODO M10: of the 74 templates whose grammar names the tools under `required`, every one names only the chosen tool, and the prompt keeps every tool the template renders; with `patches/0048`'s restriction removed 29 fail -- Gemma 4, gpt-oss, Kimi, DeepSeek V3.2 and V4, MiniMax M3, Inkling, LFM2.x, Apertus, Ministral and others), and Qwen3-Coder's parser over upstream's template reading an empty string argument without swallowing the next parameter (`Qwen3CoderToolCalls.AnEmptyStringArgumentDoesNotSwallowTheNextOne`, b13044, #33772; red with the change reverted), and an exception thrown through a function with C linkage caught where it is called (`BuildFlags`, the guard of `/EHs` on the MSVC front ends, see "Windows natives"), and the Muse parser of b13580 (#35283) over upstream's three Muse templates (`MuseToolCalls`: Glimmer 1.0, Glimmer 1.5 and Spark declare the thinking tags `<|start|>assistant to=self<|message|>` and `<|eom|>`, Glimmer reads a commentary preamble as content next to a call, a required call follows at most one reasoning message, Spark's grammar is not lazy and a header naming another recipient is no call; red with the two parsers of b13579 back behind the one entry point; since b13691, #35590, an argument whose schema admits a string and other types keeps the type its text has -- null, a number, an object --, a string before), and Kimi K2's parser holding an answer to a JSON schema (`KimiK2ResponseFormat`, b13626, #35194: a grammar for the schema, not lazy, with the thought before the answer as reasoning; no grammar before), and Muse Glimmer 1.5's prompt stating the schema of a `response_format` (`MuseResponseFormat`, b13786, #35795; the schema was in the grammar only before, as it still is for 1.0, whose template has no sentence for it) |
| `src/test/cpp/test_server.cpp` | 194 | Upstream result types: `server_slot_stats` (the `timings` JSON payload; replaced `result_timings` in b10408), `task_params::to_json()` (incl. `dry_sequence_breakers`, `preserved_tokens`, `timings_per_token`), `completion_token_output`, `server_task_result_cmpl_partial` (non-oaicompat + `to_json_oaicompat` + logprobs + `to_json_oaicompat_chat` + `to_json_anthropic` + dispatcher), `server_task_result_cmpl_final` (non-oaicompat + `to_json_oaicompat` + `to_json_oaicompat_chat` + `to_json_oaicompat_chat_stream` + `to_json_anthropic` + `to_json_anthropic_stream`, both with `timings` since b12855, + tool_calls + dispatcher), `server_task_result_embd`, `server_task_result_rerank`, `server_task_result_metrics` (`to_metrics()` = the `/metrics` Prometheus exposition text; its `to_json()` has been unused since b10519 and returns `json{}` = JSON null), `server_task_result_slots` (`to_json()` = the `/slots` array, fed by the b10519 `SERVER_TASK_TYPE_SLOT_GET` task), `server_task_result_slot_save_load`, `server_task_result_slot_erase`, `server_task_result_apply_lora`, `server_task_result_get_lora`, `server_task_result_error`, `format_error_response`, `server_task::need_sampling()`, `server_task::n_tokens()`, `server_queue` (a terminate before the loop starts ends it at once, #33901), `server_chat_convert_anthropic_to_oai` (one text block is the string content, #33948), `server_schema::eval_llama_cmpl_schema()` (parsing pipeline + grammar routing + error paths + per-request `dry_*` and `sse_ping_interval` field round-trips incl. hard-limit + server-default inheritance), `response_fields` projection, and the guards of `patches/0072`: the results of a batch and the cancellation of a batch take time in proportion to its size (the ratio of the thread's CPU times of two sizes against a bound between linear and quadratic: 1024 and 16384 cancels 16 to 43 times, bound 100, quadratic about 190; 4096 and 32768 results 8 to 11 times, bound 32, quadratic about 64), and leaving the waiting list drops the results that already arrived A Responses answer a limit cut off is `incomplete` with its reason since b13236, #31638 (`ResponsesAnswerCutOffByALimitIsIncompleteWithItsReason`: the token, context, indentation and time limits; the last of two tool calls incomplete, the message not). |
| `src/test/cpp/test_json_helpers.cpp` | 74 | All functions in `json_helpers.hpp`: `get_result_error_message`, `get_result_error_code` (the HTTP code of a failed task result, from which `jllama.cpp` picks `InvalidRequestException` or `LlamaException`), `results_to_json`, `rerank_results_to_json` (incl. missing/out-of-range `index` rejection and the `tokens_evaluated` pass-through), `parse_encoding_format`, `extract_embedding_prompt`, `is_infill_request`, `parse_slot_prompt_similarity`, `parse_positive_int_config`, `wrap_stream_chunk`, `server_metrics_to_json`, `route_error_message` |
| `src/test/cpp/test_log_helpers.cpp` | 14 | All functions in `log_helpers.hpp`: `log_level_name`, `format_log_as_json` (a message that is no UTF-8 gets U+FFFD instead of throwing on common_log's worker, which was `std::terminate`) |
| `src/test/cpp/test_common_log_callback.cpp` | 12 | **The runnable guard for `patches/0014`**: `common_log_set_callback()` on a private `common_log_init()` instance (never `common_log_main()`, so the process-wide logger the other tests print through is untouched) — delivery of level + bare text, no prefix/timestamp even when both are on (what `common_init()` does), clearing stops delivery, a swap drains queued entries to the *previous* sink (the property behind `LlamaModel.setLogger(format, null)` being a synchronous flush), a `--log-file` keeps being written alongside the sink, every `ggml_log_level` passes through unchanged, and the sink is not gated on upstream's `common_log_set_stdo()` console switch (b11612: entries reach the callback with stdout/stderr output off); and for `patches/0081` that a swap of the sink or the log file while another thread logs loses no line and that the old sink is called no more once a swap returned. The Java half (`LlamaLoggerTest`, model-free) proves the JNI trampoline on top of it. And the guard of `patches/0119`: an observer sees every ERROR line of `common_log_add()` on the thread that logs it, also while the log is paused, and the log keeps every line. |
| `src/test/cpp/test_jni_helpers.cpp` | 65 | All functions in `jni_helpers.hpp` using a zero-filled `JNINativeInterface_` mock (incl. the `utf8_to_jstring_impl` byte-array string path: emoji byte-preservation, truncated-UTF-8 replace-not-throw), and `jni_utf8.hpp` (six: an ASCII message stays on `ThrowNew`, a 4-byte character or an invalid byte reaches the exception constructor as the original bytes through `String(byte[], "UTF-8")`, the same for `new_string_utf8_impl` and for the JNI exception boundary; and seven: an exception already pending is left in place on both paths, as `jni_guard_impl` does). Seven of them pin `jni_guard_impl` — the JNI exception boundary every `Java_*` entry point runs inside — including the `catch (...)` arm that is the only backstop for a non-`std::exception` type, and its two refusals (never `ThrowNew` over a pending Java exception, never with a null class). Two hold that a failed array allocation leaves the JVM's pending `OutOfMemoryError` in place (no `ThrowNew` over it, TODO J6), the float and the int conversion being the two types of one typed suite (`PrimitiveArrayConversion`). Two hold `jint_array_to_tokens_impl`'s refusals: a null array is a `NullPointerException` raised before any array call, and elements the JVM cannot hand out unwind without being read (`jni_pending_exception`, which the guard leaves pending). |
| `src/test/cpp/test_tts_wav.cpp` | 5 | The in-memory WAV writer `pcm_to_wav16_bytes` in `tts_wav.hpp` (WAV header/payload + little-endian clamping, and since b12459 a stereo header with the samples kept interleaved; since 2026-11-29 samples clamped to [-1, 1] and rounded as llama.cpp's own writers round them, a NaN sample as 0, and a sample count the RIFF header cannot describe refused, `wav16_fits`) — our own code, not upstream. The Qwen3-TTS pipeline it pairs with (`mtmd_helper::gen_audio`) is entirely upstream-owned (no project-side DSP to unit-test here). The load path is additionally covered by `test_tts_params.cpp` (3 tests over `tts_params.hpp`'s `build_tts_params`, plus 2 pinning the upstream `-1` default it depends on), which pins the CPU-thread resolution whose absence used to crash the JVM on every platform: a `common_params` built by hand keeps upstream's `n_threads` of `-1`, `ggml_threadpool_new` sizes its workers from it, and the `memset` of the failed allocation ends the process without an `hs_err` log (`cpu_params.hpp` has the whole mechanism). End-to-end coverage is `TtsIntegrationTest`, which is model-gated. |
| `src/test/cpp/test_tts_params.cpp` | 42 | The **three** builders every hand-assembled `common_params` goes through: `build_tts_params` (`tts_params.hpp`), `build_train_params` (`train_params.hpp`) and the shared `jllama::resolve_cpu_params` (`cpu_params.hpp`). Each builder is guarded separately on purpose — testing the resolver alone does **not** cover its call sites. (When these were written `train_engine.cpp` was in `jllama` only and `LlamaTrainerIntegrationTest` ran in no CI job; both run now, `train_engine.cpp` in `jllama_test` through the CApi finetune tests, and the model-free tests stay the cheapest guard.) Three more pin `speaker_reference_refusal` (`tts_params.hpp`), the rule `engine_synthesize` applies before it touches the model: a pair without a voice encoder (`mtmd_helper_cap::audio_gen_spk_ref` false, b11901) refuses a speaker reference by name, no reference or a pair that clones voices goes on. Three pin `tts_pipeline_lang`, and three `choose_predefined_voice`, upstream's rule for a model with predefined voices (b12061). Four pin `synthesis_options_refusal` (b12431): the defaults pass and leave the delivery to the model, a speed or loudness alone asks for it, top-p 0 or 1 is off, and a speed <= 0, a loudness > 0, a top-p outside [0, 1], a repetition penalty <= 0 and a NaN anywhere are refused by name. One more pins `cfg_scale` / `flow_steps` (b12459): 0 is the model's own, set they ask for a model that supports them, a negative scale and steps outside 0..1024 refused, and the penalty window 512 without a frame cap. Three more pin `pipeline_clones_voice_from_clip` / `pair_takes_speaker_reference` (2026-11-19): the eight pipelines that encode a clip clone (Drama-3 since b12590, #32586, Reverb-TTS since b13289, #34638), the others (Soprano, LFM3-Audio, YuE2, MiniMax Music 3, Kokoro, tiny-voca) do not, and a projector without audio in takes no reference whatever the pipeline. One more pins `build_tts_mtmd_params` (b12584, #32664): the projector takes the engine's thread count, 1 and 7, where `mtmd_context_params_default()` says 4 (red with the default left in place). One holds `starts_like_audio`, the signatures (WAV, MP3, FLAC) a speaker reference must start with before mtmd's helper, which hands anything else to ffmpeg, reads it. Four pin the trainer's batch sizes (2026-11-28): the context is passed on rounded up to a multiple of 256 (an n_ctx of 0 as the model's trained context, read from the GGUF), and a batch and ubatch the caller left unset are that context -- upstream trains the K and V projections only when one ubatch is the whole context (#28520) --, a batch the caller set is kept and the ubatch defaults to it, and `training_batch_refusal` names a batch that does not divide the context or a ubatch that does not divide the batch (`opt_init` asserts both). One more pins `training_config_refusal`: a learning rate that is not a finite number above 0, a weight decay outside [0, 1], a negative batch, an n_ctx whose rounding overflows, both corpora and neither, each refused by name (ggml-opt asserts the first two at the first optimizer step). Two more pin the context: the pipelines of YuE2 and MiniMax Music 3 (the engine reads the mmproj's `clip.gen.audio.projector_type` before the backbone loads, `projector_needs_training_context`) get the backbone's training context (`n_ctx` 0), every other one `TTS_N_CTX` (8192) -- Chatterbox's backbone declares classifier-free guidance too, with 131072 positions, and a rule on that flag ran CI's Chatterbox pair out of memory (locally) and into silence (the Windows runner). One holds `pipeline_load_refusal` (TODO S4): a projector without audio generation and the Moshi pipeline (Moshi, Hibiki: speech to speech, it refuses every prompt) are refused at load, every other pipeline loads. And one holds the imatrix run's threads (`jllama::imatrix::thread_count`): without a count the physical cores, as llama-imatrix takes them (a context's default of 4 before). Reverb-TTS (b13289) clones from a clip and needs its transcript, which the engine refuses missing as the caller's mistake (`ReverbNeedsTheTranscriptOfItsReferenceClip`). |
| `src/test/cpp/test_prefetch.cpp` | 5 | **The runnable guard for `patches/0017`** (the x86 prefetch helper). The patch fixes two defects in the four `_mm_prefetch` calls of `ggml_vec_dot_q4_0_q8_0`'s SSSE3-without-AVX branch, and only one of them is a build error. The **type** half is caught by the compiler, but only by a recent one: plain clang on a `*-windows-msvc` target gets MSVC's `char const *` declaration (its own casting macro sits behind `#ifndef _MSC_VER`), and the resulting `-Wincompatible-pointer-types` is an **error by default from clang 22 on** -- measured on the real file at `-msse4.2`: 4 warnings on 20.1.8, 4 errors on 22.1.3 and 23.1.3, and 0/0 on all three once patched (`-msse4.2 -mavx` compiles either way, taking the AVX branch). So `GGML_CPU_ALL_VARIANTS=ON` stops building with plain clang on Windows once the compiler is new enough -- via the **`sse42`** variant, the only one that reaches `#elif defined(__SSSE3__)` (the `x64` baseline has no SSSE3 and takes the scalar branch; everything richer has AVX). Nothing in a test can cover that half. The **arithmetic** half is what this file guards, and it is silent: `&x[ib] + sizeof(block_q4_0)` adds `sizeof()` *elements*, so with the sizes `ggml-common.h` pins by `static_assert` (18 and 34) the prefetch targets +324 and +1156 bytes instead of +18 and +34, and the `+ 2 *` pair +648 instead of +36 -- wrong on **every** platform, including the ones where the call compiles. `ggml_prefetch_at()` casts to `const char *` first, which is what makes the offset byte-wise. **The case that makes the file worth having:** writing the cast around the whole expression, `(const char *)(&x[ib] + sizeof(block_q4_0))`, silences the compiler and keeps the wrong address -- that form builds and fails here. Verified both ways: 5/5 green against the patched header, 5/5 red against a deliberately element-wise one. Includes two internal headers (`ggml-common.h` for the block types, `prefetch.h` for the helper) via the `${llama.cpp_SOURCE_DIR}/ggml/src` and `.../ggml/src/ggml-cpu/arch/x86` include dirs added for it. **Measured, so the upstream report does not overclaim:** the wrong prefetch distance costs no measurable throughput (Ryzen 7 5800H forced onto the `sse42` kernel, 0.6B Q4_0: pp512 101.3 vs 100.9, tg128 37.3 vs 37.0, inside each other's error bars) -- it is a correctness and portability fix, not a performance one. |
| `src/test/cpp/test_kolibri1.cpp` | 4 | **The guard for upstream's Kolibri-1 support** (b11709, #30673; carried as `patches/0016` until the b11760 bump, see `docs/history/dropped-llama-patches.md`). Writes tiny random `kolibri1` GGUFs with the public `gguf` API in the format upstream's converter writes (`conversion/kolibri1.py` over `AfmoeModel`: gating function 2, pre-tokenizer `qwen2`, `expert_weights_norm`, an explicit `output.weight`, the per-layer sliding-window pattern), loads them through the real library on the CPU and compares every logit -- one batch, and token by token through the iSWA KV cache -- with an independent double-precision reference written from Aleph Alpha's vLLM implementation, not from llama.cpp. The layer pattern puts a full-attention (NoPE) layer between sliding ones, the sequence is longer than the window, and the expert biases are large enough that DeepSeek-V3's router would pick other experts (one test asserts that, so the comparison cannot pass vacuously); the second comparison turns `norm_topk_prob` on. A red comparison means upstream computes something else than Aleph Alpha's reference (router, window boundary, positional encoding) and is a finding, not a test to adjust. The two format rows of the community dialects the patch loaded (gating 5 + pre `kolibri1` + tied output; the rejection of gating 1) went with the patch: upstream reads the keys above as required, knows no pre-tokenizer `kolibri1`, and passes an unknown gating value on to `build_moe_ffn` instead of refusing it -- those GGUFs are reconverted, not shimmed (README, "Kolibri-1"). Since b13172 (#34301) upstream calls the model Bienenelfe-1: its converter writes the architecture `bienenelfe1`, and a GGUF of the old name still loads as the same model -- `Kolibri1.TheNewArchitectureNameBienenelfe1MatchesTheReference` holds the new name against the same reference (red with the name unregistered), the other cases the old one. |
| `src/test/cpp/test_gemma4.cpp` | 5 | **Gemma 4 with several sequences in one batch** (b12588, #32342). `tiny_model_spec::gemma4()` writes a random Gemma 4 -- sliding, full, sliding, full layer, the last two keeping no KV and reading that of the first two, the sliding-window heads half as wide, norms on queries and keys, sandwich norms, the output tied to the token embedding -- and three prompts longer than the window, with outputs at other places and in other numbers, are decoded as three sequences of one batch (then a next token each) through llama.h, with a split and with a unified KV cache: every output equals what the prompt gives alone (2.3e-5 measured, 1e-3 allowed), and the three prompts differ. Since #32342 the graph prunes the rows without an output before the KV-shared layers per slice of the attention mask; red-checked against the patched tree: an output taken back by its place in the batch instead of in its slice is 2.45 apart (split cache), pruned rows given the mask rows of the first tokens 1.15 / 1.72. `CApiGemma4.ThreeSlotsAtOnceAnswerAsEachAlone` (`test_c_api.cpp`) holds it through the server: three requests at once on three slots, a batch of 8 tokens so prompts are evaluated in pieces next to generating slots, unified and split KV cache, each answering what it answers alone (red with the wrong mask rows; the output place does not reach the server's batches). A 48-layer Gemma 4 is labelled 12B (b12844, #33275; "?B" before). `CApiGemma4.EachLayerTypeRotatesWithItsOwnBaseAndTheFactorsReachTheFullLayersOnly` holds which layers read which RoPE parameters: the generator writes rope.freq_base 1e6, rope.freq_base_swa 1e4 and `rope_freqs` with two of four pairs left unrotated (`tiny_model_spec::rope_freqs_rotated`, the converter's partial rotation), and with one layer type silenced (its attention output projection zero) only that type's base -- and for the full-attention layers the factors -- may change the answer (red with the bases swapped and with the factors not read; TODO GN3). `tiny_model_spec::gemma4_ple()` adds the per-layer embeddings of the small models (E2B, E4B): the three sequences in one batch answer as each alone with them too (red with the rows of a KV-shared layer not pruned with the others), each layer reads its own slice of the table and of the projection (red with the next layer's), `--lazy-mode on` reads the table's rows from the file and answers as with it loaded, the quantizer keeps `per_layer_model_proj` F32, an image's rows take the row of token 0, and a layer split over a loopback RPC server answers as one device (`CApiGemma4`; the last is coverage for b13711's #31793, which copies less and computes the same). |
| `src/test/cpp/test_kv_swa_cells.cpp` | 2 | **Sliding-window KV cells that several sequences share are reused** (b12891, #32309). `llama_memory_seq_cp()` in a unified cache adds the second sequence to every cell of the first; until b12891 the sliding-window cache reused a cell only when one sequence held it, so once a copied prefix filled the window cache (sized to the window, 256 cells here) the sequences ran out of cells. `tiny_model_spec::swa(4)` with a unified cache of 512 cells and ubatches of 8: a prefix of 250 tokens copied to a second sequence, then both go on with different tokens for 40 more -- every decode succeeds, the prefix's cells are given up for both (`llama_memory_seq_pos_min` above 0 and equal), and every next-token logit is what the tokens give in a context of their own (5.4e-7 apart, tolerance 1e-3). Red with the shared-cell branch of `llama_kv_cache::find_slot` removed in the fetched tree: the fourth token of sequence 0 finds no slot. The server copies a slot's prompt this way for several completions of one request. And `llama_model_n_layer_swa()` (b13145, #33578) counts the sliding-window layers of a model: 0 for the plain llama model, 1 of 2 for `tiny_model_spec::swa()`, 2 of 3 for Domyn Edge (`LlamaApi.NLayerSwaCountsTheSlidingWindowLayers`; a new function, so without it the file does not compile). |
| `src/test/cpp/test_lfm2.cpp` | 2 | **LFM2 in embeddings mode** (b13193, #34407), over llama.h and the generator's LFM2 (`write_tiny_lfm2_gguf`: a short convolution, an attention and a short convolution layer, SwiGLU feed-forwards, the output norm as `token_embd_norm`). A context with embeddings on and no pooling keeps its logits, equal to a plain context's (red with the `if (!cparams.embeddings)` around the LM head of `src/models/lfm2.cpp` put back: no logits); and with LFM2-ColBERT's dense module (`dense_2` with a bias, `lfm2.embedding_length_out` 24) the rows of an embeddings context are the projection of the plain model's rows and the context keeps no logits (red with the dense check of `build_logits` taken out), while outside embeddings mode the two models answer bit for bit alike (coverage). LFM2 is a row of `CApiEveryTensor` too. |
| `src/test/cpp/test_plamo2.cpp` | 1 | **The runnable guard for `patches/0117`**, over llama.h and the generator's PLaMo 2: the prompts of two sequences in one batch, and of two behind a third one evaluated before, answer as each alone, as does the token after each, which reads the states the prompt left; the third one keeps its own. Without the patch the first is wrong and the second ends the process. |
| `src/test/cpp/test_granite.cpp` | 5 | **Granite and Granite Switch, held to equivalences** (b13722, #35790), over llama.h and the generator's `tiny_model_spec::granite()`, `granite_moe()` and `granite_switch()`. The graph of a model whose scales are 1 has one SCALE node, the logits', and with other scales one for the embedding and two per layer besides (`llama_graph_reserve` of `src/llama-ext.h`; red at b13721, which multiplied by 1); a Granite with unit scales is the llama decoder of the same weights bit for bit; each of the four scales, dense and with experts, is the same as the weights multiplied by it. Granite Switch keeps stacked LoRA adapters inside the model, and a control token of the prompt turns one on for itself and every token after it: a prompt that starts with the token answers as the model with that adapter merged into its weights, a prompt without one as the Granite of its weights, the tokens before a later one stay as they were, and three sequences in one batch each have their own (coverage). Its server half is `CApiGranite` (the three models answer and restore their slots, the control token of a prompt is one token, two slots at once) and `CApiSystemOne.AGraniteSwitchDecisionIsAnsweredByItsAdapter`; all three are rows of `CApiEveryTensor` and the trainer's lists (Granite trains, the other two are refused for `MUL_MAT_ID`). |
| `src/test/cpp/test_deepseek2.cpp` | 2 | **DeepSeek-V2's latent attention, YaRN and router against DeepSeek's own implementation** (2026-12-08). The generator's `tiny_model_spec::deepseek2()`, read back from its GGUF, against a double-precision reference written from `modeling_deepseek_v2.py` (the attention decompressing every key and value per head where llama.cpp absorbs the nope keys into the query and caches one latent row; `DeepseekV2YarnRotaryEmbedding`; V3's router: experts chosen by sigmoid + selection bias, weighted by the sigmoid alone, normalised, times `routed_scaling_factor`, plus the shared expert), with an F32 cache, in one batch and token by token, with a router selection bias that changes the chosen experts and every norm weight 1 + N(0, 0.5) (`with_noisy_norms`): about 1e-6 apart (tolerance 1e-4 relative), plain RoPE and DeepSeek-V2's YaRN (factor 40, mscale = mscale_all_dim = 0.707, an original context of 4096, which puts a pair half way up the ramp). Red-checked: the cancel of `llama_context` (magnitude 1.14) 1.2 apart, the softmax scale over `kv_lora + rope` 0.61, the deepseek2 override of `get_yarn_attn_factor` removed 0.49, the selection bias added to the expert weights 1.74, the key norm's weight dropped 2.31; the first one leaves `CApiDeepseek2`'s relative YaRN test green. |
| `src/test/cpp/test_model_flags.cpp` | 13 | **The contract between the Java CLI-flag registries and llama.cpp's server argument parser.** CMake reads `ModelFlag.java` + `ModelOption.java` (`cmake/extract-java-wire-names.cmake` → a generated header of `{name, contract}` pairs), and this file asserts every `SERVER_PARSER` name is in `common_params_parser_init(params, LLAMA_EXAMPLE_SERVER).options`. It exists because **no Java test can catch this class**: `ModelFlagTest`/`ModelParametersExtendedTest` pin the *string mapping* (`hasKey("--mlock")`), never that llama.cpp still accepts the string, so they stay green forever while the flag is dead — and `common_params_parse` treats an unregistered option as a hard error, so the affected builder method makes the model **unloadable**, not merely ineffective. **A grep over `arg.cpp` is not a substitute**: `--grp-attn-n`/`-w` are present there at every pinned tag but `set_examples()`-scoped to `LLAMA_EXAMPLE_COMPLETION`/`PASSKEY`, so the server parser rejects them exactly like a deleted flag — only the real option table sees that. `--vocab-only` is the one exemption, and it declares itself `CliContract.PROJECT_PSEUDO` on its own constant rather than appearing in a list inside this file; the test asserts such a name is **still unknown** to the parser (an exemption upstream later registers would be hiding a real check) and that the exempt set is non-empty. **Four more hold the enum *values* (`JavaCliEnumContract`)**: `jllama_extract_java_enum_values` reads the constants of every `CliArg` enum (`ActType`, `CacheType`, `FlashAttn`, `GpuSplitMode`, `LazyMode`, `LoadMode`, `MiroStat`, `NumaStrategy`, `PoolingType`, `Reasoning`, `ReasoningFormat`, `RopeScalingType`, `Sampler`, `DraftSampling`, `SpecType`) and of `QuantizationType` into `generated/jllama_java_enum_values.h`, and each `<option> <value>` pair is parsed by the real server parser. It found `--pooling unspecified` and `--rope-scaling unspecified` / `longrope` / `maxvalue`, constants the parser refuses; they are removed (the model's own choice is "no call"). A new enum for an option goes into the `STRING_ENUMS` list of `llama/CMakeLists.txt`. Two more (`DeviceLists`): `--tensor-split` (what `setTensorSplit` writes) and `--fit-target` take one value per device up to `llama_max_devices()` and refuse one more (upstream #31435; red before it, which refused the last). One more (`ScaledFiles`) is the guard of `patches/0045`: `--lora-scaled` and `--control-vector-scaled` take a path with a drive letter (`C:\models\a.gguf:0.5`, two items of one list) and split each item at its last colon, while an item without a scale and one with an empty scale are refused (red without the patch, which split at every colon). |
| `src/test/cpp/test_wire_contracts.cpp` | 6 | **The same contract for the two quieter surfaces.** `RequestField` against `server_schema::make_llama_cmpl_schema(...)` (5 tests) and `TrainingField` against `jllama_train::config_keys()` (1 test). Both receivers *silently ignore* an unknown key — the schema skips it, `train_engine.cpp` reads with `j.value(key, default)` and falls back — so a dead field produces no error anywhere and every string-mapping test keeps passing. `OAI_LAYER`-declared keys (consumed by `oaicompat_*_params_parse` before the schema) are exempt from the schema check, and are checked **both** ways: still unknown to the schema (the inverted check), and read by at least one upstream reader-shaped site (the configure-time sweep — this is what caught `chat_template`, a key a public builder wrote and nothing read). See [`docs/history/parameter-wire-surface.md`](docs/history/parameter-wire-surface.md). |
| `src/test/cpp/test_rpc.cpp` | 46 | **The runnable guard for `patches/0015` and for `rpc_support.hpp`.** The device-selection rules (pure, literal inputs: `--rpc` endpoints accumulate across repeated options, `LLAMA_ARG_RPC`'s come before the argv's, an empty entry is kept and refused as upstream's split keeps it, the argv a parse sees has no `--rpc` pair left (a `--rpc` without a value stays, for the parse to refuse), llama.cpp's default list without the RPC devices of other loads — duplicates by device id dropped, the iGPUs of the first iGPU's backend only and only without a discrete GPU, CPU only on a CPU-only host, every GPU and iGPU with buffers of its own for `--split-mode tensor`). Then the **real** ggml-rpc client and server over loopback, no model: a `mul_mat` graph computed on the RPC backend equals the local CPU result; `ggml_backend_rpc_stop_server()` ends the server, frees the port and disconnects a client that is still connected; an unreachable or malformed endpoint is `nullptr`/`std::invalid_argument` instead of an abort; a registered server that went away is answered from ggml-rpc's cache but refused by `register_server`, which asks it for its device count (`patches/0015` exposes the function); `register_requested_servers` registers `LLAMA_ARG_RPC`'s servers and names an unreachable one; its device reports 0/0 memory instead of aborting; `pin_devices` keeps a stale server out of a later load that did not ask for it and keeps a device list or projector device the caller named; and `GGML_OP_SLEEP` (b12550, protocol 10.0.1) waits on the server's device and returns its input. The loopback server picks a free port from a range so parallel jobs do not collide, and serves the **CPU** by name (until b12931 a served GPU that lacked an op aborted the process; see the RPC section). Also: server devices chosen by name (case-insensitive, deduplicated), an unknown name listing the available devices, and a registered RPC device refused; the mmproj device pinned the way clip would choose it minus the stale server; and `exclude_stale_devices()`, the params-level guard for TTS and the trainer. Since b12931 (#32532, protocol 11.0.0) the RPC device asks its server which ops the served device runs (`RpcLoopback.TheDeviceAnswersSupportsOpAsTheServedDeviceDoes`: the CPU refuses MUL_MAT_ID over Q4_0 experts with F16 activations and takes F32 ones, and so does the RPC device serving it; at b12930 it claimed both). A server restarted on the same port with fewer devices than were registered for it is refused by the next registration, one with more is accepted (`RpcClient.AServerRestartedWithFewerDevicesIsRefusedOnTheNextRegistration`, a stand-in server that answers the handshake and the device count; TODO R7, red before: the registration accepted it and the first command for a lost index ended the process), and only a dotted IPv4 literal is a host the serve can bind (`RpcSupport.OnlyADottedIpv4LiteralIsAHostTheServerCanBind`, TODO R9), and the `--rpc` scans read the argv by position, as the parse does (`RpcSupport.AValueOfAnotherOptionThatReadsLikeRpcIsAValue`: a value of another option that reads `--rpc` is that option's value; red when they read it by name). Since b12971 (#33611) the client's cache of the server's alloc sizes is keyed on the layouts of an op's sources too (`RpcLoopback.TheAllocSizeOfAnOpIsAskedAgainForALargerSource`: a stand-in server device runs on the CPU and reports for TOP_K four bytes per element of its source, the shape of Metal's TOP_K; a TOP_K over 4096 values got the size cached for one over 64 at b12970). Since b13079 (#33709) an asynchronous read of no bytes sends no command (`RpcLoopback.AnAsynchronousReadOfNoBytesLeavesNoAnswerOnTheConnection`: the server answered it, and the next command read that answer and ended the process), and since b13074 (#33716) the scheduler places an in-place op on a backend that can write its tensor (`RpcLoopback.AnInPlaceOpRunsOnABackendThatCanWriteItsTensor`: an add into a CPU tensor whose other source is on the RPC device; it ran on the RPC backend and the result never reached the tensor), and since b13095 (#34054) the client forgets its cached graph uids when it frees a buffer (`RpcLoopback.AGraphCachedBeforeABufferWasFreedIsSentAgain`: the next compute of a cached graph asked the server for a graph it had dropped, and the process ended), and since b13141 (#33256) a host weight read by several splits on the RPC device gets a copy in each split and a view of one a split of its own (`RpcLoopback.AHostWeightReadBySeveralSplitsIsCopiedInEachSplit`, upstream's test-backend-sched case over RPC: 2 copies for 3 passes and 1 split for the view before); since b13584 (#34482) a split's copy is named `<backend>#<weight>#s<split>`, as every other copy of the scheduler (it was `s<split>#<backend>#<weight>`, so a callback that reads the weight's name between the first two `#` -- llama-imatrix, the imatrix engine -- read the backend's name; red with the old format)., and since b13170 (#34302) the RPC device refuses a custom op (`MAP_CUSTOM*`, `CUSTOM`) without asking its server, whose op params are pointers of the client (`RpcLoopback.TheDeviceRefusesACustomOpWhoseParamsAreClientPointers`: the CPU takes both custom ops and the RPC device claimed them before). Since b13350 (#34669) the server erases its cached graphs when a buffer is freed, so both caches reach the limit of 1024 together (`RpcLoopback.AGraphCachedAfterABufferWasFreedSurvivesTheCacheLimit`, upstream's test-rpc-multi-server case in a process of its own: 600 graphs, a free, graph X, 500 more, then X again; the process ended with the change reverted). |
| `src/test/cpp/test_rpc_comm.cpp` | 10 | **`patches/0015`'s COMM_INIT and stop contract over real TCP, protocol v12 (b13331; v11 from b12931, v10 from b12387, v9 from b12217).** Each scenario runs the C API's RPC server in a fresh subprocess with a deadline, so a regression fails instead of hanging the runner: a loopback server opens no wildcard peer listener and a network bind stays an explicit opt-in; a stop with no peer closes both listeners and lets the port be bound again; a stop interrupts a stalled capability handshake of rank 0 and of rank 1; and a successful peer setup still works and stops. Two cases for the peer loop of b12079: three ranks whose peers connect in reverse order are sorted by the rank each names, negotiate, and are refused with an answer (no backend communicator, and the pairwise fallback covers two ranks); and a stop ends rank 0's wait for a second peer that never comes. Two for the server's validation of b12658 (#32651): a `GET_TENSOR` inside its buffer but past its tensor, and a tensor whose element count overflows `int64_t`, each end the connection and the server serves the next client -- both ended the server's process with a `GGML_ASSERT` before (red against b12657's `ggml-rpc.cpp`). No model, GPU or external network. |
| `src/test/cpp/test_c_api.cpp` | 863 | **The C API (`jllama_api.h`, layer B) without a JVM.** Writes a tiny random two-layer llama GGUF with the GPT-2 byte tokenizer (the public `gguf` API, like `test_kolibri1.cpp`), loads it through `jllama_model_load` and drives the shipped contract: version and build info, null-argument refusal with a message, a missing model failing to load, the load-progress callback (reported, and a `false` return aborts the load), a chat completion that is an OpenAI `chat.completion` object, an invalid request answered as the caller's fault (`JLLAMA_STATUS_INVALID_REQUEST`), streaming until `stop` with the task released afterwards ("Task not found" on the next receive), a released task gone, and the log callback seeing the server's lines with a null set flushing synchronously. Hermetic, so it runs in every `C++ Tests` job without `fetch-models`; the output of a random model is noise, the contract is what is asserted. The random numbers are the same on every platform (since 2026-12-07: `portable_normal`, `portable_uniform`, `portable_int` and `portable_hash` in `tiny_llama_gguf.hpp`, exact arithmetic over `std::mt19937`'s raw output, which the standard fixes): `std::normal_distribution`, `std::uniform_*_distribution` and `std::hash` differ between libstdc++, libc++ and the MSVC STL, so every platform tested another random model, and a result of one could not be reproduced on another (ZAYA1's last router saturated on the Windows model only). Use them, not the standard distributions, in a generator or a test that rewrites a model. Two things the fixture does on purpose: the output rows of every non-ASCII and special token are scaled to almost nothing, because a byte above 0x7F is an incomplete UTF-8 piece the server holds back rather than streams (a random model that emits only those sends no partial chunk at all), and the task id is checked `>= 0` -- the server numbers its tasks from zero. Then every other `LlamaModel` operation in turn (the meta, raw and OAI completions, raw streaming, the streamed OAI completion (`text_completion` chunks with one id, probabilities, `usage` on the last), the template, tokenize/detokenize, metrics, slots, LoRA, configure, the refusals of a model loaded without `--embedding`/`--reranking`/FIM tokens, the grammar conversion, a Q8_0 quantisation that loads again, several prompts in one request and several completions of one (`"n"` > 1) refused on the blocking, raw and streamed paths while a token array stays one prompt, and every OpenAI answer and chunk carrying a `chatcmpl-` id and the model name, one id per stream), then the other engines: the embedded server in router mode and attached to the model (which still answers after the server stopped), the RPC server over loopback, text to speech refusing missing models, and a fine-tuning run over the random F32 model that writes a GGUF -- which is why `tts_engine.cpp`, `train_engine.cpp` and `native_server_engine.cpp` are in `jllama_test`'s source list. Five model-free cases (`CApiStatic`) run before any load. `CApiSlotFiles` loads the random model with `--slot-save-path`: a saved slot file lands under that directory by its name and restores, and a name with a directory part, `..`, an absolute path or nothing is `JLLAMA_STATUS_INVALID_REQUEST` with nothing written (red before F251: the name was the path, relative to the working directory); a model without the directory refuses save and restore with `JLLAMA_STATUS_ERROR`. Four `CApiRpc` cases pin `jllama_rpc_server_stop()` around the bind and the next serve: a stop issued before ggml binds the socket -- from the serving thread through the test seam `jllama::rpc::set_serve_hook_for_testing()` (`rpc_support.hpp`, not exported), or from another thread while the serve is held in that seam, where the stop must not return before the serve has -- ends the serve instead of being lost (patches/0015 clears ggml's stop flag at the bind; red before F241), a stop while nothing serves does not stop the next serve, and a stop does not reach a serve started while it waits for the one it is for (the stop seam `set_stop_hook_for_testing()` starts the next serve once the stop is recorded; red before F271: the stop waited 30 s for the newcomer and ended it too). A fifth holds the repetition of ggml's stop: a stop that lands after the serve found none for it and before ggml binds (the start seam `set_start_hook_for_testing()`) issues ggml's stop where the bind clears it, and only the next one ends the serve (`CApiRpc.AStopBetweenTheCheckAndTheBindIsRepeatedUntilTheServeEnds`, TODO R9; red with the stop issued once: the serve went on listening). Two `CApiFim` cases load the same random model with FIM tokens (`write_tiny_llama_gguf(prefix, true)`): a raw completion with `input_prefix`/`input_suffix`, blocking and streamed, evaluates exactly the prompt `jllama_infill` builds from the same fields, and one of the two fields alone is refused naming the other (red before F246: the completion path completed the empty prompt and dropped both). Two more `CApi` cases pin `messages` on the raw paths: blocking and streamed, the request evaluates exactly the tokens of a completion of the prompt `jllama_apply_template` renders from them (an empty `prompt` beside them counts as none), and a non-empty `prompt` or the infill fields beside them are refused (red before F247: the field was ignored). Two more: the chat fields the raw paths cannot apply beside `messages` (`response_format`, `tools`, `tool_choice`, `parallel_tool_calls`, `top_logprobs`, `thinking_budget_tokens`) are refused by name on both raw paths, and `CApiTemplateStops` loads the random model with an end-of-generation byte of its own (`write_tiny_llama_gguf(prefix, false, 4)`) and a template upstream adds the stop string `</assistant>` to, which a grammar forces: the raw paths stop there as the chat path does, also beside a `stop` of the request (red before F248: dropped, `stop_type` `eos` and the string in `content`). And `CApiReasoningBudget` loads it with a template that opens a `<think>` block in its generation prompt: a raw completion with `messages` and `reasoning_budget_tokens` 1 completes the forced `</think>` and then the chat path's answer, blocking and streamed, while an output-format grammar beside it still runs (the generation prompt the budget is primed with is left out there); a template without thinking tags leaves the request unchanged (red before F249: the tags were dropped and the budget did nothing). A third case loads the random model with `<think>`, `</think>` and `<tool>` as control tokens (`write_tiny_llama_gguf(prefix, false, 4, special)`): the forced end tag reads as text in the raw content, blocking and streamed, and a request's own `preserved_tokens` stays in force beside the template's (red before F250: the session's preserved tokens were not taken over, and the special end tag was an empty piece). A fourth, without `messages`, names the tags in the request with a logit bias that makes the model write the start tag: a budget of zero forces the end tag after each one, and a `reasoning_budget_message` before it (red before F252: without the message the budget forced nothing). Four cases pin the raw multimodal prompt: `CApiVision` loads the random model with a random llava-style vision projector the shared fixture writes too (`write_tiny_mmproj_gguf()`, `--mmproj`) and finds the server's `media_marker` in the model meta; a raw completion whose `prompt` is upstream's `{"prompt_string": "...<marker>...", "multimodal_data": ["<base64>"]}` evaluates the text tokens plus the image's four patch embeddings on the blocking, streamed and OpenAI paths (red before F258: refused as if the model had no projector), an array of one such object is the same prompt and an array of several is refused (TODO MM5), while markers that do not match the images, data that is not base64, no data and an image at the very end (an abort of the process in `update_slots`) are refused, and the same object on the model without a projector is the caller's fault. `CApiVocabOnly` loads the random model with `--vocab-only`: the meta, tokenize and detokenize calls answer, and a parameterized case per other C function on a model (24 instances: every completion, chat and stream path, the transcription blocking and streamed, the template, embeddings, rerank, infill, metrics, slots, LoRA, configure, systemone, the attached server) is `JLLAMA_STATUS_ERROR` with "`jllama_<function>` is not available in vocab-only mode" (red before F266: a `SIGSEGV` in `llama_vocab::token_bos()` or a wait that never ended). Two pin the `capabilities` object of the model meta (b11901, from upstream's server meta): the random model chats and neither generates nor streams audio, with the vision projector loaded as well (`CApiVision`), while a vocab-only load claims none; and `CApiTts` refuses `jllama_tts_supports_speaker_reference()` with a null handle or out-parameter, `jllama_tts_voices()` the same way, and `jllama_tts_synthesize_voice()` (6.1.0) with a null handle or text. Four cases came with the b12233 bump, all over the generator: `CApiShard` -- `write_tiny_llama_gguf(..., &shard_path)` writes the last layer into a second GGUF in another directory, and the model loaded with `--shard` (or `--ple`) answers what the whole model answers, while without the shard, or with a missing one, the load fails; `CApiMoeCache` -- `--moe-cache-cpu-share` is accepted and range-checked by upstream (the cache itself runs over a loopback RPC server, see below); the quantizer refuses the two file types it does not produce (NVFP4 = 39, OCP FP8 E4M3 = 42: "invalid output file type"), which is why `QuantizationType` has no constant for 42; and `CApiSlotFiles` saves and restores a slot under a `--slot-save-path` with non-ASCII characters, without and with a draft model (`--spec-type draft-simple`, without which a draft model drafts nothing), and under a non-ASCII file name in an ASCII directory: one file, as many bytes read as written -- the guards of `patches/0024` and `0025`, which only a Windows job can turn red. **`CApiNonAsciiPaths`** (`--media-path`, the second caller of the directory check, and two cases with a non-ASCII directory and a non-ASCII file name each) holds the other paths that are UTF-8 on Windows: `-m`, `--shard`, `--mmproj`, `--lora`, the model and matrix the quantizer reads, the model, calibration text and GGUF output of `jllama_imatrix`, the legacy output of a merge and that file read back (`patches/0026`), and the trainer's model, `training_file` and output; the quantizer's output too (`patches/0028`), and a `--log-file` (`patches/0027`); a draft model, a control vector and a speech pair with its speaker reference (`TheDraftModelControlVectorAndSpeechFilesTakeNonAsciiPaths`, coverage: each reader is UTF-8 already). **`CApiEnumSweep` runs the same generated lists against a model** (accepting a value and running with it are two things): over `tiny_model_spec::wide(256)` with one layer -- quantized types work in blocks of up to 256 values, which the 32-wide default model cannot hold (`K cache type q8_0 with block size 32 does not divide n_embd_head_k=8`, Q1_0's `ncols 32 not divisible by 128`; at 128 the IQ3 types silently fell back to another type) -- every `QuantizationType` is quantized to twice, without an importance matrix, where exactly the nine that need one are refused (IQ2_XXS, IQ2_XS, Q2_K_S, IQ3_XS, IQ3_XXS, IQ1_S, IQ2_S, IQ2_M, IQ1_M), and with the random one of `write_tiny_imatrix_gguf`, where each result is loaded and asked; the matrix changes the bytes of a Q4_K_M and is recorded under `quantize.imatrix.*` (the matrix by its file name, never its path: the output is a file people publish), and a missing file or a GGUF that is no matrix is refused by name. `jllama_quantize_watched` / `jllama_quantize_target_watched` (TODO Q9) report 0, then the fraction every 100 ms and 1 before the file replaces the output; a false at the start, at the end and in the middle of a target's search (llama.cpp's own check, "failed to quantize: interrupted") answers `JLLAMA_STATUS_INTERRUPTED` and keeps the old output. `jllama_quantize_target` (b12669) quantizes the same model to a target: 3, 4.5 and 6 bits per weight land at 2.98, 4.49 and 5.95 (the bytes of every tensor over its elements) and name IQ3_XXS, Q4_K_M and Q6_K, a third of the F16 file's size is kept and names F16 (both red without the target reaching the quantizer), each result loads and answers, and a target out of range, two targets or none, and a target without a matrix are `JLLAMA_STATUS_INVALID_ARGUMENT` with the reason. Every CLI enum value loads the model and answers a completion or, for `--pooling`, an embedding (one row per token for `none`, one otherwise). Exceptions are named with their reason and must keep failing (`--spec-type draft-mtp`: no MTP layers; `--pooling rank`: the engine refuses rank pooling on a model without a classification head; `--split-mode tensor` depends on a GPU device; `--numa` is not swept, it sets the process's CPU affinity). `CApiPooling`: a model that declares `llama.pooling_type` (`tiny_model_spec::pooling_type`) answers without `--pooling` what the same weights answer with it. `CApiDraft`: a draft model drafts without a speculative type (the engine's `draft-simple` default; `draft-eagle3` for a draft whose architecture is `eagle3`, see `CApiEagle3`), and not with `--spec-type none`. **`CApiBert` is a second architecture**, the random BERT of `write_tiny_bert_gguf` (encoder, WordPiece vocabulary, optionally the pooler and a one-label classification head): embeddings with every pooling type (`none` one row per token, the model's own `cls` without the option, `cls`/`mean`/`last` different vectors) and `jllama_rerank` on the classifier model -- every document answered once, a score that depends on query and document and not on the document's place or neighbours, and a completion refused ("does not support logits"). An encoder without the head is refused as a reranker at load (`gguf_lacks_classification_head` in `jllama_engine.cpp`: no `cls.*` tensor in an unsplit GGUF), with `--reranking` and with `--pooling rank`, because llama.cpp would answer the first value of the pooled embedding as the score; it still loads with `--embedding`. A reranker whose head is in a `--shard` file (`write_tiny_bert_gguf(..., &shard_path)`) loads and scores like the whole model, and an encoder split the same way stays refused. **`CApiMoe`**: `tiny_model_spec::n_expert` makes the decoder a mixture of experts (a router plus `ffn_*_exps` tensors), which answers differently from the dense model of the same shape and, as F32 and Q4_0, the same on both paths of `patches/0022`'s switch (Q4_K and IQ4_NL only have to answer: their two kernels round differently). **`CApiImatrix`** drives `jllama_imatrix` (`imatrix_engine.{h,cpp}`, the collection of upstream's `tools/imatrix` as a library function): over a random text the file holds one `.in_sum2` with a value per input column and one `.counts` for every weight matrix of the layer -- the feed-forward ones of the last layer included, which is why the run asks for every token's output -- and none for the output layer; `max_chunks` limits the work; Q2_K_S and IQ1_M are written with it and loaded; a mixture of experts gets a count per expert; a missing model or text, a chunk below 16 tokens and a text shorter than one chunk are refused by name with nothing written. The collector itself, over nodes built by hand (`jllama::imatrix::testing::collect_nodes`): a weight multiplied whole (MUL_MAT) and by its experts (MUL_MAT_ID) in either order counts every expert -- the one count was overrun before (TODO Q6) -- and an input that is not contiguous float rows (an F16 input of MUL_MAT_ID, a transposed view) is refused by the weight's name. The run reports a fraction after every chunk through a callback of the load-progress shape and is cancelled by a `false` (an error naming the chunk, nothing written); watched or not, the same input gives the same file. `jllama_imatrix_merge` adds two matrices of one model up value by value (chunks and datasets too), converts one to the legacy binary format and back with the same mean per column, lets the quantizer read the legacy file, and refuses by name a missing file, two chunk sizes and two models. **`CApiMtp`**: `tiny_model_spec::mtp()` writes the smallest architecture llama.cpp has a multi-token-prediction graph for (`hy_v3`, dense: the decoder with a norm on the query and key heads, plus one MTP block with `nextn.eh_proj`/`enorm`/`hnorm`); with `--spec-type draft-mtp` it drafts, without a type or with `none` it does not, and the answer is the same in all three; a slot of the model drafting with its MTP block is saved, erased and restored whole, and the answer after the restore takes the prompt from the restored slot, answers what the cached prompt answered and drafts (b12091). **`CApiQwen35`** (b12676): `tiny_model_spec::qwen35(prefix, 1)` writes Qwen3.5 -- Qwen3-Next's delta net and gated attention with a dense feed-forward, separate beta and alpha projections, RoPE in sections -- with an MTP block; with `--spec-type draft-mtp` the load logs `rs_replay = true`, the random block's drafts are rejected (0 of 135 accepted) and the greedy answer is the model's alone, every token (red with the CPU kernel's replay loop skipped). A plain draft model (`draft-simple`) asks for no recurrent rollback: the server keeps context checkpoints for it. **`CApiPromptCache`** (b12686, #28992): two slots and a host-memory prompt cache (`--cache-ram`), a model with a training context of 2048 (`tiny_model_spec::n_ctx_train`; the server caps a slot at it), and upstream's two cases with its prompts shortened -- a request naming an empty slot takes its prompt's state from the cache, and a slot holding a shorter prefix gives way to the cache's longer state; the short prompt ends with a byte the long one lacks there, as a BPE vocabulary's trailing space does (an exact token prefix keeps all of the slot, and the cache is rightly not preferred). Both red with b12685's scheduler: the whole prompt, and only the slot's own prefix, evaluated again. **`CApiStructured`** (the random model with an end-of-generation byte of its own as a control token, `tiny_model_spec::eos_is_control`: a grammar aborts the process when the EOS byte is part of the generation prompt, which the default `>` is): a `response_format` of type `json_schema` constrains the answer with the schema nested in the wrapper and at its top level (b12229), and next to `tools` the model may call it is `JLLAMA_STATUS_INVALID_REQUEST` ("Cannot use response_format or json_schema with tools", b12853, #31862; from b12242 to b12852 it held the whole answer and the tools were never called), while with `tool_choice` `none` it holds. `CApiServerJsonSchema`: a model loaded with `--json-schema` holds a chat answer to it (b12853; until b12852 every chat request of such a model failed, "Failed to initialize samplers"), unless the request names its own `response_format`, `json_schema` or `grammar` or offers tools to call; a raw completion is held by it as before. `CApiStructuredSentencePiece`: a SentencePiece vocabulary whose first piece of `<|im_start|>assistant\n` is ` <` (`tiny_model_spec::extra_pieces`) answers a chat request held to a schema (`patches/0059`; "Failed to initialize samplers" before). A schema whose bounds admit no value (`minItems` above `maxItems`, `minLength` above `maxLength`, an integer range without an integer) is `JLLAMA_STATUS_INVALID_REQUEST` naming the bound, on the chat and the raw path, and the model answers the next request (`patches/0042`). The model meta carries a `voices` key, empty for this model. **`CApiTokenizers`**: `tiny_model_spec::tokenizer` -- a BPE whose merges apply (`hello world` is two tokens, a partly covered word merges as far as it goes, the byte vocabulary has one token per byte) and SentencePiece (scored pieces, `<unk>`/`<s>`/`</s>`, vocab type 1), whose round trip without special tokens comes back behind a space, which is upstream's behaviour and pinned as such. Three more vocabularies: SentencePiece with byte pieces (a character without a piece is its UTF-8 bytes and comes back, where the vocabulary without them fails the tokenization with an error), Unigram (`t5`: the best-scoring pieces, `</s>` at the end with the special tokens, no BOS) and RWKV (the longest token greedily, escaped tokens as the bytes they stand for). And a BPE with `tiny_model_spec::pre_tokenizer` `inkling2` and two `unmerged_tokens` no merge builds: a word that is a token is taken whole (b12641, `ignore_merges`), under `gpt-4o`, the same regex without the flag, it is bytes (red at b12640). **Four more models of the generator (2026-11-11), each for a path no CI model reached.** `tiny_model_spec::swa()` (arch `cohere2`: the decoder without the feed-forward norm, output tied to the token embedding, a sliding-window layer and a full-attention one -- both layers were sliding until 2026-12-06, TODO GN8) is a model the server keeps context checkpoints for: `CApiSlotFiles.ASlidingWindowModelsSlotFileCarriesItsContextCheckpoints` saves its slot under a non-ASCII file name, finds one file of the reported size, restores it, and requires the server's "appended N context checkpoint(s)" and "restored N context checkpoint(s)" log lines, so the checkpoint half of `patches/0025` has a guard (on a Windows job; without the two lines it would pass on a model that wrote none). `tiny_model_spec::recurrent()` (arch `mamba`: no KV cache, a state per layer; `ssm_a` is written negative so the state decays) answers the same from the cached prompt and from a saved, erased and restored slot, loaded with `--cache-ram 0` so the slot file is the only source of the state, the request after the restore splitting the prompt as the cached one does (`CApiRecurrent`); with `tiny_model_spec::ssm_a_growth` its state grows with every token and a long prompt overflows it, after which an erased slot answers a short prompt as the fresh model does (upstream #31913, b12529: the cell was cleared by a scale by 0, which keeps a NaN). `tiny_model_spec::decision()` (`<arch>.decision.type = openjev` plus a `tokenizer.chat_template.systemone`) is a decision model: `CApiSystemOne` asks upstream's own three-question request through `jllama_systemone` -- a distribution per question that sums to one, the choice its most probable option, the score inside its scale, the same answer twice, three malformed requests `JLLAMA_STATUS_INVALID_REQUEST`, and a completion refused naming `/v1/systemone`; spoken instructions (an `input_audio` part) are refused by name on it, as on every model but lfm3-d1-omni with audio input (b12592, #32578; a server error before). `write_tiny_audio_mmproj_gguf()` is an ultravox-style audio projector (a Whisper encoder over a 16-bin mel spectrogram, one layer, four frames stacked): `CApiAudio` loads the model with it, reads `modalities.audio` from the meta and sends half a second of a tone as WAV in upstream's multimodal prompt object -- 375 embeddings between the text tokens on the raw, streamed and OpenAI paths -- and as an `input_audio` part of a chat message; an image is refused. A streamed `/v1/audio/transcriptions` over the same projector, with a template that opens a thinking block and `--reasoning-budget 2`, sends the parsed content as its deltas, equal to the final text (b12597, #32571; the raw text with the reasoning and `</think>` before). `CApiQwen3Audio` loads it with the generated Qwen3-Omni / Qwen3-ASR projector (`write_tiny_qwen3a_mmproj_gguf`: three stride-2 convolutions over 100-frame chunks, the conv projection, per-chunk position embeddings, one layer and the two-layer projector) and counts the embeddings of a clip: 13 per 100 frames and `ceil^3` of a shorter last chunk, the frames n / 160 (b12643, #32697; red at b12642, which padded the last chunk to 100 frames and counted one frame more). `CApiQwen3Omni` loads the same audio encoder in one file with a Qwen3-VL vision encoder whose first layer is a deepstack layer (`write_tiny_qwen3a_mmproj_gguf(prefix, true)`, a `qwen3vl` text model with `tiny_model_spec::n_deepstack` 1): the omni pair hears a clip with exactly the logprobs the same text model without deepstack has through the audio encoder alone -- the audio rows padded with zeros to the vision width, b12851 (#33041; refused at b12849) -- and sees an image. One more holds how llama.cpp stacks the 1500 encoder frames of a chunk (`write_tiny_audio_mmproj_gguf(prefix, width, stack)`, the shape learned from CI's real Ultravox pair): with stack 8 a chunk is 188 embeddings, as Python's `StackAudioFrames` gives, for a stride that is no power of two (40 * 8, like the real 1280 * 8) and for one that is (16 * 8) -- `patches/0063`; `GGML_PAD` in `build_stack` rounded by bit mask, which gave 187 and since b13013 (#33377, which counts 188) the abort "Invalid number of output tokens" for the real pair, and 188 rows but an abort for a power of two up to b13012. **`CApiFp8Cache`** (b12289): `tiny_model_spec::cache_scales` writes the per-layer KV cache scales (`blk.N.attn_k.k_scale`, `attn_v.v_scale`) an 8-bit float cache divides K and V by. The model with them answers with `f8_e4m3` on both sides and on one, with flash attention on and off, the same from a saved and restored slot (taking the prompt from the restored cache), and under an F16 cache exactly like the model without scales; a scale of zero fails the load with the 8-bit float cache only. Scales of 0.5 and 0.25 move a value of the 8-bit grid onto the grid again, so those cases could not see whether the scales are used at all: with a scale of 0.05 on K or on V the f8 cache answers with other probabilities than the model without scales (the scales are read) and stays no further from the F16 cache than that model plus 0.1 (they are multiplied back; not multiplied back, it is off by 0.15 and more, measured on the portable model -- a scale of 0.3 stayed inside the bound when broken) -- `TheCacheScalesAreAppliedOnStoreAndRead`, red with the scales never read and with the store multiplying instead of dividing (TODO X1-2); a scale of 1e-4, which saturates the stored K and V, keeps the answer finite and other than the plain model's (TODO GN4). **`CApiTemplate`** (b12309): a chat template with a chained comparison (`0 < n < 3`) and arguments unpacked from a list and a dict loads and renders, and one with `tojson(sort_keys=true)` sorts the keys at every level (b12440, #32366); an edited prompt takes the prefix it shares with the slot's from the cache and evaluates exactly the rest, and the same edit again answers the same (`CApi.AnEditedPromptTakesTheSharedPrefixFromTheCacheAndEvaluatesTheRest`, the ranged KV-cache removal of b12440, #32380); a `reasoning_effort` the template raises on is `JLLAMA_STATUS_INVALID_REQUEST` naming the levels it supports, and a level it renders still answers (b12431, #32332), and `none` is a level of its own when the template renders it, passed to it, and dropped when the template raises on it (b12624, #32763). Of the Java tests of the last two generator models, `SystemOneIntegrationTest` runs in CI since upstream's `tinylaya-for-testing` joined `models.csv` (feature `decision`, 97 MB, another decision type than the generator's `openjev`); `AudioInputIntegrationTest` runs on CI's Ultravox pair (feature `audio`). A `grammar_triggers` entry of an unknown type is `JLLAMA_STATUS_INVALID_REQUEST` and the model answers the next request (b12408, #31478: an assertion that ended the process until then), and the attached server keeps a keep-alive connection open after a streamed `/completion`, so the next request goes over the same socket (b12408, #30492; cpp-httplib's socket-options hook counts the sockets). A tool call of the history whose arguments are no JSON (cut off by Stop, or empty) is `JLLAMA_STATUS_INVALID_REQUEST` ("Failed to parse tool call arguments as JSON") for a template that reads the arguments as an object, on the template and the chat path, and the history without it renders -- the server's half of the WebUI's b12663 (#32738), which drops such a call and its result. **`CApiSleep`** (b12387): the random model loaded with `--sleep-idle-seconds 1` sleeps again after a completion, after the completion that woke it, after a metadata call and after a tokenization (the server's "entering sleeping state" line, counted through the log callback) -- the guard of the wake the engine gives back, see "The C API". **`CApiVideo`** (seven cases): video input over llama.cpp's own decoder, the `ffmpeg` / `ffprobe` programs. The random model with the random vision projector reports `modalities.video` (and does not without the projector); a clip ffmpeg writes at test time (its test picture, mp4 and Matroska) costs the prompt tokens of its frames -- eight frames of four patch embeddings for two seconds at four per second, eight more for twice the length --, the same streamed; a chat message carries it as `input_video` (base64 or data URL) and as `video_url`, also next to an image; `--video-fps` 4 / 2 / 1 with timestamps off differ by exactly the embeddings of the frames left out; a file that is no media is `JLLAMA_STATUS_INVALID_REQUEST`; and with `--video-ffmpeg-dir` on an empty directory, a machine without ffmpeg, the request is refused and the model answers the next one. Five of the seven need the two programs and skip without them; `JLLAMA_REQUIRE_FFMPEG` turns the skip into a failure, set in `test-cpp-linux-x86_64`, which installs ffmpeg. **`CApiVideoDecoder`** (eleven cases, no ffmpeg): `jllama_model_load_video` with a stand-in decoder -- see "Video input". Two `CApiTts` cases hold `jllama_tts_options` (b12431): `jllama_tts_options_init` writes the engine's defaults and its own sizeof (88 since b12494, the FFM layout), and `jllama_tts_synthesize_options` refuses a `struct_size` that does not hold the field and values out of range before the handle is used, with the out-parameters untouched. **`CApiZonos3`** is the first speech pipeline of the generator: `write_tiny_zonos3_gguf()` (arch `zonos3`: a gated-delta-net layer and an attention layer, both dense, the routed residuals, the byte vocabulary behind `<|bos|>`/`<|eos|>` and the loudness / speaking-rate condition tokens the pipeline looks up by name) and `write_tiny_zonos3_mmproj_gguf()` (the ten codebook heads, one voice `test`, the ZAC codec decoder at the shapes llama.cpp fixes, stages without transformer layers, no speaker encoder). The pair loads through `jllama_tts_load`, lists its voice and clones none; a synthesis of 40 frames is a WAV at 44.1 kHz, the same for one seed; a speed and a loudness are spoken and change the audio (other condition tokens), two speeds of one bucket give the same audio (red without the engine passing `speed`/`loudness` on); an unknown voice and out-of-range values are `JLLAMA_STATUS_INVALID_REQUEST`. Fewer than about ten frames give no audio: the codebooks are delayed by one row each. A caller of the 64-byte header (struct_size without `speaker_reference_text`, b12453) gets the same audio and the pointer behind it is not read; ZONOS3, which uses no transcript, speaks the same with one, and refuses `cfg_scale` and `flow_steps` by name (b12459); its WAV header says one channel, and a frame cap of 0 gives exactly the audio of 512, the model's own. **`CApiMusic3`** (b12480, #32435) is the second: `write_tiny_music3_gguf()` (a one-layer `qwen3` with `classifier_free_guidance`, so common_init doubles the sequences, tied output, and the checkpoint's 168059 tokens, because the pipeline reads `<|audio_end|>` and the 16384 semantic codes by id; a `tts` template renders `<|im_start|>` text `<|audio_start|>`) and `write_tiny_music3_mmproj_gguf()` (the RVQ depth decoder with two residual codebooks of 16 codes, the condition encoder, a one-layer DiT of one 64-wide head, the DAC vocoder of three stride-8 blocks). A song is a stereo WAV at 44.1 kHz of whole 512-sample latent frames, the same for one seed; a guidance scale of 3 and of 1 (no unconditioned sequence) and five instead of two solver steps change it; 260 frames are decoded in two windows, whose crops give 896 latent frames where one window would give 895. **`CApiTtsDict`** (b12480, #32397): the ZONOS3 backbone with a `tts` template and two dictionaries (`write_tiny_zonos3_gguf(prefix, template, dicts)`, `tiny_tts_dict`): a word of the dictionary is spoken exactly as its entry (both keys, the binary search), another word as itself, a dictionary with fewer values than keys is ignored, so a template naming it fails the synthesis by its name; `llama_model_meta_arr_n` / `_str` read the dictionary arrays and answer -1 for the vocabulary, the one other array of the file. `CApiTemplate` holds b12480's saturating Jinja integers (`float_to_int`: a float out of range to `int`, an integer product and sum through a double) and the Jinja of b12431 (floor division, string comparison, a unary minus after a keyword, `sum(start=)`, a caller kept past its call block); `CApiTtsDict` also the normalizer builtin `tts_norm_sub` in a `tts` template, and `tts_g2p()` (b12497) answering none for a projector without a letter-to-sound model. Since b12490 (#32377) a grammar or JSON schema next to `ignore_eos` (or an EOG token banned with -inf) is `JLLAMA_STATUS_INVALID_REQUEST` and a load with `--ignore-eos --grammar` fails. Added from a review of the last bumps: an empty stop string changes nothing (#32093); `allOf` over integers is one range and an empty range is refused (#31834); an `image_url` on a loopback server is refused as not public and fetched with `--media-allow-private-urls` (#32115, `CApiMediaUrls`); `none`, `mmap` and `dio` load the same weights (`CApiLoadModes`, the Windows direct-I/O reader of #26014); a clip of 480000 samples is one Whisper chunk and 480001 two (#30403). **`CApiPocketTts`** is the third speech pipeline of the generator, written from the schema of CI's real english_2026-04 pair (`write_tiny_pockettts_gguf()` / `write_tiny_pockettts_mmproj_gguf(prefix, eos_bias, voices)`: the T5 Unigram vocabulary with byte pieces and `<|pad|>`, `<|bos_before_voice|>`, `<|audio_bos|>`; the flow net, the end-of-speech head and the Mimi decoder with its fixed strides 6/5/4 and upsampling by 16, every free width small). The end-of-speech bias makes every length exact: +100 ends a chunk at its first frame, then 5 frames for up to 6 tokens and 3 for more; -100 ends it at the budget `ceil((tokens / 3 + 2) * 12.5)` ("Hi." 42 frames); 121 tokens are three chunks of at most 50 (9 frames). A frame is 1920 samples at 24 kHz. Also: the two voices listed, no cloning, the first voice the default, an unknown one refused naming the others, seed and flow temperature (0 makes the seed irrelevant), and a pack without voices that leaves a voice name unused, as upstream does. **`CApiQwen3Tts`** / **`CApiQwen3TtsClone`**: the same for CI's Qwen3-TTS pair (`write_tiny_qwen3tts_gguf()`, `write_tiny_qwen3tts_mmproj_gguf(prefix, speaker_encoder)`): a qwen3vl backbone whose codec head covers only the last 32 ids (llama.cpp pads the others with -inf), the vocabulary in the checkpoint's order with `suppress_tokens` above the 16-code codebook, the code predictor with three acoustic codebooks, code2wav at what llama.cpp fixes (8 layers of 16 heads, a 72-frame window, DAC strides 8/5/4/3, so 1920 samples a frame), and optionally the ECAPA-TDNN speaker encoder (scale 8, dilations 2/3/4). Pinned: whole frames at 24 kHz, the seed, 72/73/150 frames across the code2wav window with the first 72 bitwise equal (over a backbone whose end of speech is suppressed too, `write_tiny_qwen3tts_gguf(prefix, false)`: the end scores about as much as a random code, and on Windows arm64 and macOS a 150-frame synthesis ended at frame 86), the language token (`en` = `english`, `de` different, an unknown one `JLLAMA_STATUS_ERROR` as upstream's server error), `top_k` 1 seed-independent, no cloning without the encoder, and with it two clips cloning differently. With `write_tiny_qwen3tts_mmproj_gguf(prefix, true, true)` the projector also carries the speech tokenizer's encoder (b12491, #32438: mimi's SEANet at llama.cpp's ratios 4, 5, 6, 8, one transformer layer at 8 heads, the downsample by 2, the RVQ into the code predictor's tables), and a clip with its transcript continues the reference speech (ICL): the transcript changes the audio, the same one again does not, another one does, the frames spoken are 30 x 1920 samples, and without the encoder the transcript changes nothing (`ATranscriptContinuesTheReferenceSpeechWithTheTokenizersEncoder`). That last case decodes greedily over 30 frames: one prompt row more moves a two-layer random backbone's distribution too little for seeded top-k 4 draws to change (measured: the row arrives, 22 prompt rows instead of 21), an argmax over 120 codes does. **`CApiLfm3Tts`** / **`CApiLfm3TtsEnd`**: CI's LFM3-Audio pair the same way (`write_tiny_lfm3_gguf(prefix, tts_template)`, `write_tiny_lfm3_mmproj_gguf(prefix, eos_scale)`): a backbone with LFM3's short-convolution, sliding-window and full attention layers (gated, q/k norm, sandwich norms), a `tts` template of this project's own in the real one's shape, the depthformer over llama.cpp's fixed 12 codebooks (MaskGIT 4/4/4), and the codec decoder at its fixed 8 layers, 30-frame window and 1282 polar rows -- 512 wide, because llama.cpp sizes the state of its convolution layers from that constant rather than from the tensors. Pinned, greedy: 1920 samples a frame (1, 2, 10, 31 frames), 29 frames of a 30- and a 31-frame synthesis bitwise equal, the seed and the temperature, the two voices (none = female, male different, `robot` refused) and the language in the template's system turn, an end of audio at the first frame `JLLAMA_STATUS_ERROR` "no audio", and a backbone without its `tts` template unable to speak. A raw prompt (`raw_prompt`, b12494) that is the rendered template speaks bitwise the same, the bare text as a raw prompt does not speak, and a caller that declares the struct without the field gets the template. **`CApiLfm3Audio`** is the pair's audio input: `write_tiny_lfm3_mmproj_gguf(prefix, eos_scale, true)` adds the encoder half the real file holds (lfm3a, from its schema: three stride-2 convolutions over time and mel bins, a short-convolution and a sliding-window attention layer with q/k norms, the LayerNorm-GELU projector; 16 mel bins and 4 channels instead of 128 and 256), and `write_tiny_lfm3_gguf(prefix, true, true)` the default chat template -- marked `<additional_tools>`, the text llama.cpp recognises LFM3 by -- and the real `asr` one. Pinned: the model hears (`modalities.audio`), a clip costs `((((frames + 1) / 2) + 1) / 2 + 1) / 2` embeddings of its 400/160 log-mel frames (400, 8000, 16000, 48000 samples: 1, 7, 13, 38), the same clip gives the same probabilities and another tone others (the answer held to a letter by a grammar: the server reports no probabilities for an end of generation or a byte of an unfinished UTF-8 character, which Windows arm64 answered one clip with), an image is refused, and the encoder in the same file leaves the speech bitwise as it was. Over the attached server: `/v1/audio/transcriptions` answers what a chat request with the system turn `Perform ASR in German.` and the clip answers (red with `Perform ASR.`), another `response_format` is `400`, and `/v1/realtime?intent=transcription` streams deltas for appended PCM16 and completes the item with their text; a realtime session switched to the type `transcription` by `session.update` reports its `audio.input.transcription.prompt` in `session.updated`, and the prompt changes the answer to the same clip, which without it is the same every time (b12511, #32507: red at b12506, where the prompt was not read). Without the intent the session is a conversation (four cases): its formats (16 kHz in, 24 kHz out), a text answer whose `output_text.done` is its deltas and a second turn, an audio answer of exactly its six frames of PCM16 and no text, spoken input answered, and `response.create` without a turn (`conversation_empty`), an unknown event and an unknown modality refused with the session still answering. `CApiLfm3AudioSleep` opens a live transcription and a conversation on the pair loaded with `--sleep-idle-seconds 1` after it fell asleep: both work, and the model sleeps again after each (upstream #32567, b12528: the handler read the freed projector first, a segmentation fault). The fixture loads with `--seed 5` (a realtime session samples with the model's seed) and a projector whose audio codes are greedy and whose end of audio never wins (`write_tiny_lfm3_mmproj_gguf(..., -10, true, 0)`: a negative `eos_scale` writes a large constant into the first element of the depthformer's input bias and the end-of-audio row only there, a sign the random weights cannot flip -- with a row of zeros the end of audio won in the first frame for this hidden state). **`CApiTinyVoca`** (b12497): `write_tiny_voca_gguf(prefix, tts_template)` / `write_tiny_voca_mmproj_gguf(prefix, frames, presence, g2p_symbol)`, from the schema of ggml-org's real pair -- the phoneme encoder over the real 76 symbols and their classes, the duration predictor, the prosody and acoustic stacks at the 2 and 5 layers llama.cpp fixes, the source-filter heads at its 98 + 36 outputs, two voices, optionally a letter-to-sound GRU. The duration head's weight is zero, so every token gets `frames` frames of 256 samples at 24 kHz and every length is exact: `<bos>`, the phonemes, the full stop the pipeline adds without a final mark, `<eos>`; the speed divides the frames (0.5 and 2 exact, 5 refused), a negative presence logit silences punctuation and specials, an unknown symbol is `<unk>` and counts, `<eos>` in the prompt splits sentences, and more than 3000 frames in one sentence are refused. Voices: the default first, none cloned, another voice other audio, an unknown one refused naming the others. The G2P answers one fixed CMUdict symbol for every word, so a `tts` template that branches on `tts_g2p()` speaks the raw phonemes of its first branch -- red without the engine's callback (b12497). **`CApiWeightScales`**: `tiny_model_spec::weight_scale` writes a `<matrix>.scale` (one value, or one per expert) next to every weight matrix llama.cpp's generic loader reads one for, and `weight_scale_folded` multiplies the weights instead; scaled by 2, the two files are one model bit for bit, so the plain decoder, the one with experts, the recurrent one and `tiny_model_spec::qwen3next()` (a gated delta net and an attention layer with experts and a shared expert; the delta net of it and of `qwen35()` has two key heads for four value heads, and `CApiDeltaNet` holds which value heads share a key head: a copy with four key heads in llama.cpp's order -- Qwen3-Next interleaved, as its graph repeats them, Qwen3.5 in turn, as the kernel tiles them -- answers the same, and the other order does not, each red with the order swapped; TODO GN2); `CApiNormWeights` gives the llama model's pre-norm weights (`attn_norm`, `ffn_norm`, `output_norm`) values of 1 + N(0, 0.5) -- the generator writes every norm weight as one -- and requires the answer of the same weights folded into the input columns of the matrices after each norm, and another one folded into the other sublayer's (red with `ffn_norm` before the attention; TODO GN1); `tiny_model_spec::rwkv7()` writes RWKV7 (a WKV state and two token-shift rows per layer, heads of 64, as every real RWKV7; a narrower one crashed before `patches/0092`) and `tiny_model_spec::rwkv6()` RWKV6 (its data-dependent token shift and decay, the current token's bonus, a gated output, a channel mix with receptance), and `CApiRwkv7` / `CApiRwkv6` hold each over the cached prompt and a restored slot, in one batch and with `-ub 1`, and on two slots at once (the last two red with the token-shift store zeroed; TODO UP7), and since b12622 (#32669) ZAYA1's experts, Qwen3-Next's legacy `ssm_in` layout (`tiny_model_spec::qwen3next_legacy`), Gemma 4, Domyn Edge, Cohere2 and Qwen3-VL, must answer the same both ways and differently from the model without scales -- the guard of #32393, red with it reverted. llama.cpp refuses an output scale on a tied output, so the generator writes none for Gemma 4 and Cohere2. The MTP model (`tiny_model_spec::mtp()`, its `nextn.eh_proj` scaled too) loads without MTP drafting (a failed load until b12818, which this project's `patches/0043` fixed until upstream's #28898 did) and drafts the same tokens scaled and folded. **`CApiZaya1`** (b12521, #32071): `tiny_model_spec::zaya1()` writes ZAYA1 at the generator's width -- CCA attention (the queries and keys of two positions convolved, kernel 2, and the previous token's value as the second value head, both a recurrent state), a router MLP with one class more than experts (the skip), the learned residual scales -- which loads, answers the same over the cached prompt and from a restored slot, and answers the same with the prompt in one batch and one token at a time (`-ub 1`: the state carries the previous position instead of the batch) and two prompts in two slots at once as each alone (one batch with two sequences: the state is per sequence) -- both red with the delayed value head scaled to zero; `tiny_model_spec::zaya1_wide()` (width 128, heads of 32) is quantized to Q8_0 with the router MLP and `cca_conv_grp` still F32, as upstream's quantizer keeps them (every other matrix Q8_0), and answers. **`CApiThreads`** (b12521, #32514): the token embedding lookup of a 2100-token prompt in one batch of the wide model is above the 262144 elements from which the CPU splits a `GET_ROWS` over every thread, and its first token's probabilities on one and four threads agree (red with a row split that skips a row per thread). **`CApiParseErrors`** (`patches/0031`): a `--chat-template` that does not parse is `JLLAMA_STATUS_ERROR` naming the template's error and the test process goes on (`exit(1)` before the patch), and a value an option refuses is named with the option, without the usage text. **`CApiBatchSize`** (patches `0032`-`0034` and `0036`, 2026-11-19): a model with `-b 1`, `-c 1` or `-b 2 -ub 1`, with and without the warmup, answers what a model with a batch of 64 answers in ubatches of one token (the server's two-token memory probe and the warmup aborted the process at `-b 1` and `-c 1`; `-b 2 -ub 1` loaded before too); with a draft model `-b 3` drafts and answers the same (an abort without `0033`), `-b 1` does not draft; two slots on a batch of one token and four on a batch of two answer together what one slot answers (an abort without `0034`), and two drafting slots on a batch of four do too and draft (no guard of `0033`: they reach the abort only when both draft long at the same step); an embedding context and a BERT encoder with `-ub 1` load; a decoder without causal attention (`tiny_model_spec::causal = false`) loads with `-ub 1` and answers a prompt longer than its ubatch (an abort without `0036`); the embedded server with `-b 1` (argv, `-b 1x`, the last of two, `LLAMA_ARG_BATCH="1 "`) starts and answers (its four default slots need `0034`); only a batch of no tokens is refused, by name, and an argv the parser refuses fails the server's start itself. **`CApiSlotFiles.ASlotFileCutInsideItsStateIsRefusedAndTheModelGoesOn`** (`patches/0035`): a slot file cut at its end, inside its state or inside its header is an invalid slot file, the slot is left empty, the whole file restores afterwards. **`CApiRpc.ALoadWithASlowRpcServerDoesNotHoldTheLogLockWhileItConnects`** (POSIX): a TCP proxy delaying every connection by 400 ms in front of the loopback RPC server; the first two connections through it wait 1.5 s, and a logger swap during a load with `--rpc`, with `LLAMA_ARG_RPC`, during `jllama_server_start` and during `jllama_server_start_attached` waits a few ms (about the delay before the registration moved out of the parse); the attach also refuses an unreachable `--rpc` by name. **`CApiLogFile`** (2026-11-18): a model freed closes the `--log-file` its load opened, so a later model without one writes nothing into it, and only after its context is destroyed, so the teardown's lines (`~llama_context:` at `-lv 5`, in a process of its own) still reach the file (`AFreedModelsTeardownLinesReachItsLogFile`, 2026-12-18; red with the file released first); a failed load closes the file at once; a second `--log-file` takes the file over, and freeing the first model leaves the second's open (each red without the owner record in `jllama_engine.cpp`); a stopped embedded server closes the `--log-file` its argv opened, in router mode and attached (red without the release in `native_server_engine.cpp`). From the review of 2026-11-18: a refused parse -- an unknown option before `--log-file`, or the `--log-file=<path>` spelling upstream does not have -- neither opens its file nor closes a live model's, and `--log_file` is owned and closed like the other spelling (both red when the owner was read from the argv's text); `CApiSleep.AWakeDoesNotCallTheLoadProgressCallbackAgain` (the reload of a wake from the idle sleep reports nothing to the first load's callback); the embedded server's batch check, read in every spelling the parse accepts (`CApiBatchSize`, a refusal of `-b 1` then, a start since `patches/0032`); and the Zaya1 restore case asserts the cache reuse its comparison relies on. Round two: the load refused `--embedding -ub 1` and `-c 1` too until `patches/0032` (the context's batch is the ubatch, or at most the context; `jllama::engine::batch_refusal`); `CApiLogFile.ARefusedServerArgvNeitherOpensNorClosesALogFile` (the server's argv is parsed before its worker starts, `prepare_server_argv`) and `LogDisableAfterTheLogFileStillDisablesTheLog`; `CApiInterrupt` (`jllama_model_interrupt` ends an endless completion -- context shift, no limit -- with `JLLAMA_STATUS_INTERRUPTED`, the meta still answers, the model is still freed); `CApiBert.AnInputLongerThanTheUbatchIsRefusedAndTheEncoderGoesOn` (the server's refusal of an encoder input longer than `-ub`, which stands before llama.cpp's own check, an assert until b12525). Three more (2026-11-18): the adaptive-p sampler (`Sampler.ADAPTIVE_P` with `adaptive_target` / `adaptive_decay`) answers the same twice for one seed and a decay outside 0..0.99 is `JLLAMA_STATUS_INVALID_REQUEST`; a draft is sampled on the backend and on the CPU (`--[no-]spec-draft-backend-sampling`) with the same greedy answer; and `CApiTokenizers` holds the engine's message for a character a vocabulary without byte tokens cannot spell, on tokenization and completions, and since 2026-12-07 in the request's text the completion schema tokenizes (a logit bias by text, the reasoning budget's tags and message, preserved tokens, a trigger word), which answered `unordered_map::at`. Round three of the review of 2026-11-18: a blocking call whose body says `"stream": true` answers the whole result (`CApi.ABlockingCallAnswersAStreamRequestWhole`; the process ended at the second chunk, `GGML_ASSERT "duplicate result received"`); an embedded server whose `--api-key-file` is a pipe refuses a request without the key (`CApiServer`, read empty by the second parse before the argv was parsed once); after `jllama_model_interrupt` a stream receive in flight and a new stream request answer `JLLAMA_STATUS_INTERRUPTED` (`CApiInterrupt`); the argv's numbers are read with a decimal point under `de_DE` (`CApiLocale`, skipped without such a locale unless `JLLAMA_REQUIRE_DECIMAL_COMMA_LOCALE`, which `test-cpp-linux-x86_64` sets after `locale-gen`); `jllama_tts_options_init_size` writes no more than the caller declares and a `struct_size` between two versions of the header is refused (`CApiTts`); a `LLAMA_ARG_LOG_FILE` a load opened is closed by the free, and a refused load or server argv opens none (`patches/0109`; before it the parse opened and emptied it, and the refusal closed it), and `-b 1` / rank pooling without a head leave a live model's `--log-file` alone (`CApiLogFile`); `jllama_embed` answers the first row of `jllama_embeddings` for every pooling type (`CApiBert`); an idle `/v1/realtime` client does not hold `jllama_server_stop` (`CApiLfm3Audio`). **`CApiFishCodec`** (Drama-3, b12116, #31613; Fish Audio S2 Pro, b12406, #32330): `write_tiny_fish_backbone_gguf(prefix, drama3, eos_scale)` -- Drama-3 on a Qwen3.5 (imrope: the pipeline hands it its speech rows with M-RoPE positions), Fish S2 on a plain decoder, both with the chat tags, two speaker tags and the 4096 `<|semantic:N|>` tokens after the bytes, and a constant 8 in the first element of every hidden state (`TINY_FISH_LEAD`) so that the end-of-speech row decides alone -- and `write_tiny_fish_mmproj_gguf(prefix, drama3)`: Drama-3's codebook tower (one shared layer and one per residual codebook, heads of 64 because the graph rotates 64 dimensions, sampled) or Fish's two-layer fast AR (greedy, no q/k norms), the backbone tables and the Fish DAC (8 transformer layers of 16 heads, upsampling 2 x 2, DAC strides 8, 8, 4, 2: 2048 samples a frame at 44.1 kHz). Pinned for both: whole frames at 44.1 kHz, mono, no voices and no cloning without the codec encoder; one seed one WAV, another seed or text another; an untagged text is speaker 0 bitwise and speaker 1 differs; 64 frames are decoded per graph and the first 64 frames of a 70-frame synthesis are those of a 64-frame one; an end of speech at the first frame is "no audio". With the codec encoder (`write_tiny_fish_mmproj_gguf(prefix, drama3, true)`: fish_s2_spkenc, the DAC encoder with strides 2, 4, 8, 8, its 4 transformer layers, the quantizer's two downsampling blocks and 8 layers -- llama.cpp fixes the 12 -- and the residual VQ on the decoder's tables) both clone: a clip changes the audio, the same clip again does not, another clip and a transcript do (Drama-3 forces its tower to the clip's codes row by row). Both projectors are in the speech tensor sweep, and Fish S2's encoder through a cloning synthesis (`fish_s2_clone` and `fish_s2_clone_blk`, the codec and the encoder's transformers, the slowest rows: every load warms the encoder up on 30 s of audio). YuE2's projector is swept in four rows (`yue2`, `yue2_vae0` to `yue2_vae2`) and Fish S2's encoder in two since one row of each ran into the hour ctest gives a test on s390x under qemu (run 48005253710), where a synthesis of YuE2 runs 70 to 100 times as long as on x86. Qwen3-TTS's speech tokenizer encoder (ICL) is swept in three rows (`qwen3tts_icl`, `qwen3tts_icl_seanet`, `qwen3tts_icl_enc`) for the same reason: one row took 3587 s there and then more than the hour (run 48187754661). **`CApiVoxCpm2`** (b12531, #32443): `write_tiny_voxcpm2_gguf()` / `write_tiny_voxcpm2_mmproj_gguf(prefix, eos_bias, speaker_encoder)`, the first pipeline whose backbone emits no audio token -- the projector turns every hidden state into a patch of four latents (FSQ, the residual LM as a context of its own, LocDiT flow matching with guidance, LocEnc for the next row) and the AudioVAE a patch into 7680 samples at 48 kHz; the stop head's fixed score makes every length exact (+100: 4 frames, -100: 6 per text token plus 10). Pinned: no predefined voices, a mono WAV of whole frames, the frame budget, a voice description in parentheses spoken as part of the prompt, a Chinese word counting its characters, collapsed whitespace, the temperature (at 0 the seed is irrelevant), `cfg_scale` and `flow_steps` read and range-checked, the options it does not read leaving the audio as it is. `CApiVoxCpm2Clone`: with the AudioVAE encoder in the mmproj the C API clones (two clips, two voices) -- red with llama.cpp's `audio_gen_spk_ref`, which does not name VoxCPM2, the rule the engine had. `CApiShard.AModelSplitByGgufSplitLoadsFromItsFirstFile`: `tiny_model_spec::split_dir` writes a gguf-split pair (`split.no` / `split.count` / `split.tensors.count`), which loads from its first file and answers what the whole model answers, also from a directory of fewer than 260 characters and more than 260 bytes of UTF-8 (red with the 260-byte buffer the loader had on Windows until b12540, #32557, measured by restoring it), refuses its second file, takes the second from another directory through `--shard` (matched by file name) and quantizes into one file. **`CApiEagle3`** (b12542): `write_tiny_eagle3_gguf(target, own_head)` writes an EAGLE-3 draft in the layout of upstream's converter (one decoder layer over `fc` of three target layers' inputs, `eagle3.target_layers` [2, n/2, n-3], the target's token embedding, its own head over a smaller vocabulary mapped by `d2t` or the target's head) for a three-layer target, and `tiny_model_spec::qwen3vl()` a text-only Qwen3-VL. With the draft the target answers what it answers alone, with `--spec-type draft-eagle3` and without a type, and only those draft; `--spec-type none` does not. The Qwen3-VL case is the guard of #32589 (red: the process ends at "layer input tensor is null"), and the case without a type the guard of the engine's inference (an EAGLE-3 draft run as `draft-simple` read layer inputs nobody wrote; red without it). `CApiTinyVoca.APipelineWithAModelOfItsOwnSpeaksAfterAnRpcServerWentAway` is the guard of `patches/0037`. **The test-gap round of 2026-11-19** (from a review that listed every untested path): attach mode keeps its `--api-key` and `--cors-origins` and answers `/cors-proxy` and `/tools` with the 403 stubs, its endpoint toggles are the model's; a prompt longer than the context and a grammar that does not parse -- also a repetition whose maximum is below its minimum (b12604, #32551; the reason read from stderr) -- are `JLLAMA_STATUS_INVALID_REQUEST` on every blocking and stream path, the task is gone afterwards and the model answers; every operation as the first call after a sleep lets the model sleep again (metrics, LoRA list, slot erase, a stream, detokenize, template, infill, embeddings and rerank on the BERT); a raw completion whose `messages` carry an image evaluates its four patches; the OpenAI embeddings keep their order and decode from base64, `--pooling none` is refused, a rerank of no documents answers `[]`; the imatrix and the trainer run after an RPC server went away; top-p and the repetition penalty reach the TTS sampler, two syntheses at once equal the same one after the other; fine-tuning changes the weights with either optimizer and a validation split, and refuses a corpus shorter than one window; `-r` stops stay beside the template's; the infill prompt carries `input_extra` and the FIM_REP / FIM_SEP order (`tiny_model_spec::fim_repo`), reversed by `--spm-infill`; an id outside the vocabulary is the caller's fault; a server whose model fails to load ends and the next one starts; `--alias` is the model of every OpenAI answer; a plain draft answers the model's greedy answer; a slot action of an id outside the slots is refused, while a request's id_slot wraps around (b13643, #34531; before, a save or erase of slot 3 of two was slot 1); a slot file of a model of another shape, vocabulary or longer context is refused (one of a same-shape model with other weights fits and is restored: a slot file names no model); `--no-log-prefix` / `--no-log-timestamps` take effect in a load and the embedded server; a delivery next to guidance is refused naming both; a control vector (`write_tiny_control_vector_gguf`) changes the answer on the layers of its range, and one that does not fit is refused; a model URL is downloaded from a loopback HTTP server (and a failed download names its URL without the user part, the query or the fragment, `CApiDownload.AFailedDownloadNamesItsUrlWithoutItsCredentialsOrQuery`, TODO SEC3), and an MTP draft without a type drafts as `draft-mtp`. Six defects came out of it, each red before its fix (CHANGELOG, "Fixed"). **The fourth review round of 2026-11-19** (each red before its fix): a draft that is no model and an unreadable n-gram lookup cache fail the load instead of the process (`CApiDraft`, `CApiNgramCache`, `patches/0038`); two models loaded at once on two threads answer as each alone (`CApiConcurrency`, `patches/0041`); a sleeping model whose file is gone is not woken and answers once it is back; an interrupted `jllama_systemone` is `JLLAMA_STATUS_INTERRUPTED`; the trainer refuses an output it cannot write and the config `TrainingParameters` refuses (`CApiTrainer`); a second embedded server is refused and the first one's stop returns; an attached server keeps the model's log format; closing a log sink keeps `--log-disable` (`patches/0040`, POSIX: stdout and stderr captured); a reranker without a head downloaded by `--model-url` and an `-hf` preset repository (a loopback server answering the Hugging Face API) are refused by their cause; a control vector on the MTP block; vocab-only token pieces; `embed("")`; a LoRA list that is no array; malformed infill fields; an empty speech text and an image as the speaker reference; a long imatrix name cut at a character; the locale guard leaking nothing (`CApiLocale`, red on macOS). And the coverage tests of the same round: free waits for an attached server; the attached server renders template numbers under de_DE; a stream drained after the model fell asleep; every operation and a decision as the first call after a sleep; restoring a file never saved and a slot saved with a larger context; MoE imatrix through the legacy format and merged either way, an output directory that does not exist; TTS projectors that are missing or do not speak; `--kv-unified-per-slot`; an options struct of the header before guidance; vocab-only with a video decoder; backend sampling seen in the log; the hybrid sliding-window graph reused with flash attention (`CApiGraphReuse`, b12549); argument files and lookup caches under non-ASCII names (`patches/0039`, Windows). **`CApiYuE2`** (b12459, #32369; the guard of b12553's #32606): `write_tiny_yue2_gguf()` (a one-layer `qwen3` with `classifier_free_guidance`, the converter's vocabulary layout -- `<|endoftext|>` 151643, `<abc>`/`</abc>`, `<|music_start|>`/`<|music_end|>`, 32768 codec tokens from 151853 -- and upstream's `tts` template verbatim, the mode taken from the voice; every token embedding has a 5 in its first element and `</abc>` a 50, so a score ends after exactly the 32 tokens the pipeline asks for at least) and `write_tiny_yue2_mmproj_gguf()` (the NAR projections, the timestep MLP, one qwen3 NAR layer of the backbone's shape that mtmd runs on the backbone's keys and values, the Oobleck VAE of strides 8/12/20 = 1920 samples per latent frame, two channels; no `cls.output.weight`, as the converter writes none). The pair loads (red without #32606: "tensor cls.output.weight is missing from the mmproj"); a song of n codes is a stereo WAV at 48 kHz of 1920 * n - 64 samples, the same for one seed and another for another seed or text; without the `off` mode the first 33 steps are the score and its end (33 frames: no code, an error; 34: one code), `melody` another instruction; a cover brings its score and the codes come at once, and the `off` mode drops it; guidance 3 and five solver steps change the song, 0 steps is 32; guidance 1 runs no unconditioned sequence, so a raw prompt without the line break its negative prompt needs sings with it and is refused with the model's own 1.01 (whether 1.01 and 1 give other audio is rounding: the same WAV on Windows arm64 and macOS, 2026-11-22); 128 and 140 codes decode in one and two VAE tiles of whole frames; no voice cloning and no predefined voices; a raw prompt that is the rendered template sings the same, one without `<|endoftext|>` in front or `<abc>` / `<|music_start|>` at the end is refused. **`CApiHrm`** (b12556, #32601): an `hrm_text` GGUF with hparams and a byte vocabulary only -- a cache-slot count of 2 against 4 blocks and one whose product is 2^32 + 4 are refused by name and the process loads the next model (at b12555 the first ended the process at a `GGML_ASSERT`, the second passed in 32 bits), a matching count fails at the first tensor. **`CApiDomynEdge`** (b12568, #32559): `tiny_model_spec::domyn_edge(window)` writes Domyn Edge -- sliding, full and sliding layer, the sliding-window heads half as wide and rotated by RoPE (`attention.rope_pattern`), the full-attention one without positions, a K-norm with a weight and a Q-norm without, sandwich norms. It answers over the cached prompt, and a slot saved, erased and restored carries its context checkpoints and continues from one (at most two prompt tokens evaluated after the restore); one batch and `-ub 1` agree; a window of 4 and of 512 over the same weights agree on a prompt inside both and differ on a longer one (red with the window left unbounded at load); `rope.dimension_count_swa` above the sliding-window head is refused at load naming both numbers, and the next model loads (red without the check: the CPU's ROPE asserts and the process ends). A GGUF whose tensor type id (1000) or value type id (99) is outside its enum fails the load naming the tensor or the key and the id, and the process loads the next model (`CApiStatic.AGgufWithATypeIdOutsideItsEnumIsRefusedAndTheProcessGoesOn`; since b12636, #32641, the reader keeps the id an integer until it is range-checked -- the refusal was there before too, so the case holds the contract, not that change). `CApiTrainer` holds `patches/0044`: fine-tuning a mixture of experts, Mamba, Gemma 4, Qwen3-Next, ZAYA1, MiniCPM5 MoE, Ergo and Cohere2 is `JLLAMA_STATUS_ERROR` naming the op without a backward pass (`MUL_MAT_ID`, `SSM_SCAN`, `GEGLU` -- `TANH` until b12768 --, `NORM`), no output is written, and the process trains a llama model afterwards (an abort without the patch); Domyn Edge, HY-V3 and Qwen3-VL still train; a model with weight scales is refused naming the matmul whose backward pass ignores them (b12818; it trained with wrong gradients before), and the same model folded trains. Three `CApiServer` cases hold b12637's `GET /models/sse` on a single-model server (#32398): a `--model-url` download a loopback server holds at half the file is seen in progress on the stream while `/health` is 503, then `download_finished`, `loading` and `loaded` with the model's info, the last event replayed to a later client by the id `/models` lists, and a stop that ends both streams; bytes that are no GGUF, and a model URL answering 404, end the stream with `unloaded` and exit code 1 as its last event, and the server ends (`patches/0046`: the event used to race the stop of the HTTP server). Three cases hold b12638's token-aware parsing (#29307): `CApiGrammar` -- GBNF token rules over sets and ranges of ids (`<[97-99]> <[120,122]>`, the logit-biased member taken; `!<[...]>` refusing the biased token it names) and a token a token rule names no longer matched by a character rule (`[a-c] [a-c] <[b]>` with `b` biased answers `?` `?` `b`, `bbb` at b12637, where the sets did not parse either); `CApiChatTokens` -- a Qwen3-Coder-style template over a vocabulary with the thinking and tool-call tags as control tokens, whose reasoning a grammar-forced answer ends at the token `</think>` but not at the same characters spelled out (split like the tokens at b12637), and a `tool_choice` `required` call opened at the token `<tool_call>` (a logit bias) and parsed into the call with its boolean argument. The generator's EOS byte 4 is an ordinary byte token whose piece the answer keeps (`without_eos_byte`). `CApiServerTools` drives the built-in tools of the embedded server (a router with `--tools grep_search`, `POST /tools`): b12640's `grep_search` pages 150 matches over two files by `offset` (100, then 50), in the order of the files' paths, the first page ending with the offset to continue at (red with b12639's tool, which ignored the offset). Since b12667 (#32894) `exec_shell_command` asks for a `description` of the command as its first and a required property, which it ignores, and still runs a call without one (red at b12666). `CApiServer.ARouterCancelsTheLoadOfAModelWhoseWorkerHasNotComeUpAndCanLoadItAgain` holds the router's side of b12652's cancel-load button (#32225, POSIX): with a worker script that never comes up (`jllama_server_set_worker_command`), `/models/unload` of the loading model kills the worker within 5 s (a running one is asked to exit and killed after a 10 s stop timeout), `/models/sse` reports it unloaded (`model_status` for the load, `status_change` for the exit; the WebUI reads both), and a second load starts a new worker, which the server's stop ends too (red with the force-kill removed from `server_models::unload`). **`CApiInkling2`** (2026-11-24): `write_tiny_inkling2_gguf()` writes Inkling 2 (b12406, #32217) with the hyperparameters of upstream's `tests/test-llama-archs.cpp` and small widths -- sliding / full / sliding attention without RoPE, the learned relative-position bias, four short convolutions whose last inputs are a recurrent state per sequence, depth attention over blocks of two layers, four experts with a sigmoid router, two padding rows past the vocabulary. It answers over the cached prompt and from a saved, erased and restored slot; the prompt in one batch and with `-ub 1` gives the same probabilities, which the case records (`--gtest_output=xml`) for a comparison across versions (b12696's clip and b12701's depth mix moved them by at most 3.4e-5, b12723's cached depth stacks not at all; an unnormalized block of a stack moves them by 0.50); two slots at once answer as each alone. Red-checked: every convolution state written to one place fails the `-ub 1` case, every sequence reading the first one's state the two-slot case. `write_tiny_inkling2_dspark_gguf()` writes an Inkling 2 DSpark draft (b12720, #32218) in the converter's layout -- arch `dflash`, two decoder layers whose context K and V are each layer's own mix of the target's layer inputs (`ctx_mix`, target layers [1, 3], the last the final norm output), the RNN Markov head that also reads that mix of the last committed token (`has_markov_context`), no token embedding or head of its own -- over a target 160 wide (`write_tiny_inkling2_gguf(prefix, 8, 160)`: the head packs 2 + 2 * 64 values of every draw into a row of the hidden size). With `--spec-type draft-dspark`, `draft-dflash` and without a type (the models handler infers `draft-dflash`) it drafts and the target answers what it answers alone, with the plain Markov head too and on two slots at once; with `--spec-draft-sampling probabilistic` a request answers the same twice for one seed and differently for another; a draft with `markov_ctx_norm` but no Markov context is refused by name. Red-checked: without the reseed per request the sampled case fails, without the stored context state nothing drafts, Inkling 2 without its layer inputs (`t_layer_inp`) ends the process, and the two-slot case -- which compares probabilities, since on Windows and macOS the two prompts' greedy answers are the same loop (run 45555863304) -- fails with one convolution state read for both sequences. `CApiPromptCache.AUnifiedCacheRestoresAPromptAfterClearingTheIdleSlots` is upstream's `test_restore_under_cache_pressure` on the random model (b12699, #30997): with `-kvu` and two or three slots, two prompts of 350 and 300 tokens that do not fit the 512 cells together, taken in turns, each reuse what the host-memory cache holds of them -- red at b12698, which kept the cache entry but evaluated the prompt whole. `CApiServerTools.AnMcpToolResultCarriesItsImageAndAudioAsDataUris` (POSIX) starts the embedded server with `--mcp-servers-json` naming a stand-in MCP server, a shell script answering `initialize`, `tools/list` and `tools/call` over stdio: the tool is listed as type `mcp`, and a call answers its text, image and audio parts as three lines, the media as data URIs with wrapped base64 joined (b12708, #32064; red at b12707, the text alone). **The b12723-b12818 bump (2026-11-27)** added ten cases, each red against the commit before its own: the attached server reports `--ui-agent` in `/props` as `ui_agent` (b12724, #33004); a boolean JSON schema `true` converts to the grammar of `{}` and `false` is refused by name (b12729, #32908); a named `tool_choice` and `allowed_tools` restrict the call to the named tools for a Hermes-style template the automatic parser reads, and an unknown name, an empty `required` set and another type are `JLLAMA_STATUS_INVALID_REQUEST` (`CApiChatTokens`, b12731, #31564 -- the specialized parsers ignored it, which `patches/0048` fixed, `CApiChatTokens.ANamedToolChoiceHoldsForASpecializedParser`); a llama model reads the YaRN parameters of its file (`CApiYarn`, `tiny_model_spec::extra_f32`, b12746, #33032), and OLMo 2 (`tiny_model_spec::olmo2()`: post norms, query and key norms over the whole width) takes a legacy `rope.scaling.attn_factor` as the final YaRN magnitude, which the general rule multiplies with the default one (b12865, #33314; red with OLMo 2's override removed in `src/models/olmo2.cpp`); `tokenizer.ggml.metaspace.prepend_scheme` `first` on SentencePiece puts the space piece before the first text only, not after a special token (b12747, #31986), and `always` on BPE loads and starts every word with the metaspace (b12751, #33038; `tiny_model_spec::metaspace_prepend_scheme`); Inkling 2 with flash attention and the indexed relative-position bias answers what the dense bias answers (b12757, #33053; both paths recorded for comparisons across versions, b12859's move of the bias into the mask changed neither); a DFlash2 draft (`write_tiny_inkling2_dspark_gguf(..., dflash2, softcap_post)`: the selector over the top-4 candidates and the dynamic convolutions) drafts without a type, with `draft-dflash2` and with `draft-dflash` while the target answers as alone, and `draft-dspark` is named as the wrong type (b12785, #33073); that its two other parts are read is shown apart from the answer, which the target decides: `selector_softcap_after_correction` keeps the selector's scores within a cap of 0.3 and, with `--spec-draft-p-min 0.5`, stops every block before its first token (every block drafts with the cap on the logits), and `token_embd_norm.weight` changes the answers of four seeds sampled with `--spec-draft-sampling probabilistic` (`ADFlash2DraftSoftcapsItsSelectorScoresWhenItsFileSaysSo`, `ADFlash2DraftNormalisesTheEmbeddingsOfItsBlock`, each red with its part not read; TODO UP5); a failed load names the loader's reason (`CApiLoadErrors`: `could not load model from given file path: llama_model_loader: failed to load model from ...`, the engine's `load_error_scope` keeps the first `error loading model:` line of the loading thread; also over JNI, `LoadRefusalTest`); and an FP8 E4M3 weight needs its `<matrix>.scale` -- refused by name without it, answered with it (`CApiFp8Weights`, b12818, #28898). **Its review round (2026-11-27)** added four more, each red before its fix: a failed load names its reason while another thread loads in a loop (`CApiLoadErrors.AFailedLoadNamesItsReasonWhileAnotherThreadLoads`, 70 of 300 without it), a named or allowed tool choice holds for the Qwen3-Coder-style template (`ANamedToolChoiceHoldsForASpecializedParser`, `patches/0048`), the attached server's `/v1/responses` (Responses shape) and `/v1/messages` (Anthropic's named tool) call the named tool (`TheServerRoutesHonourANamedToolChoice`), and a model with weight scales is refused for fine-tuning (`CApiTrainer.AModelWithWeightScalesIsRefusedBecauseTheBackwardPassIgnoresThem`). **The b12826 bump** added one: Inkling 2 with its merged gate/up experts in NVFP4 and a per-expert `<matrix>.scale`, the file `conversion/inkling2.py` writes since b12824 (#33062; `with_nvfp4_experts` rewrites the generator's model at width 64) -- refused by name without the scale and with fewer values than experts, bit for bit like the experts with the power-of-two scales multiplied in (the weights times 4 first, so every UE4M3 block scale is normal), close to their F32 values and unlike scales of 1 (`CApiInkling2.Nvfp4ExpertsWithAScalePerExpertAnswerAsTheirScaledWeights`). **The review of the b12835 bump** added graph tests that drive `patches/0044`'s walk on graphs built from ggml ops (the three death tests of its layout tracking, replaced the same day by `CApiTrainer.AGradientThatArrivesTransposedOrPermutedIsComputedRight` when `patches/0049` made the layouts moot), one that computes the gradients through a CONCAT (`CApiTrainer.GgmlDifferentiatesAConcatAlongEitherAxis`, b12832), and made the NVFP4 case check that every UE4M3 block scale is normal and compare the F32 and unit-scale files on the first token only. **Fine-tuning (2026-11-28):** `CApi.FinetuneTrainsTheKeyAndValueProjections` (every `attn_k` and `attn_v` changes with an n_ctx of 64 and of 0, and stays with a ubatch of 32 the caller chose; red before the trainer passed the rounded context as the batch: llama.cpp's "n_ubatch (64) != n_ctx (256), the K and V projections will not receive gradients"), `CApi.FinetuneRefusesABatchThatDoesNotDivideTheContextAndTheProcessGoesOn` (an abort before, `GGML_ASSERT(n_ctx_train % n_batch == 0)`; checked against the loaded context's own sizes), the **disabled** `CApi.DISABLED_FinetuneTrainsEveryWeightIncludingTheTokenEmbedding`, red on purpose: the machine check of upstream leaving `token_embd.weight` untrained (TODO.md; ctest lists it as "Not Run (Disabled)", `--gtest_also_run_disabled_tests` runs it), and from the review of the same day `CApiTrainer.AModelWithAFusedQkvWeightTrainsItsProjections` and `CApiTrainer.AGradientThatArrivesTransposedOrPermutedIsComputedRight` (`patches/0049`; the latter replaced three death tests of the walk's layout tracking: its twelve graphs are trained, every gradient held to a finite difference of the loss), `CApiTrainer.ATrainingStepThatDoesNotFitInMemoryFailsTheRun`, `CApiTrainer.AnOptimizerStateThatDoesNotFitInMemoryFailsTheRun`, `CApiTrainer.StaticGraphsWhoseBuffersDoNotFitAreRefusedByGgmlOptAlloc` and `CApiTrainer.ATrainingGraphOrContextThatDoesNotFitInMemoryFailsTheRunByName` (Linux only, skipped where `RLIMIT_AS` does not take, as under qemu; the last one a graph `llama_opt_init` cannot reserve and a context the trainer cannot create, each named), `CApiTrainer.AStaticAllocationThatFailsPartWayLeavesNoTensorInAFreedBuffer` and `CApiTrainer.AnEncoderIsRefusedAndTheProcessGoesOn` (`patches/0050`), `CApiTrainer.ACpuWorkBufferThatCannotBeAllocatedIsNotFreedTwice` (Linux, `patches/0051`), `CApi.FinetuneRefusesAConfigurationItCannotRunAndTheProcessGoesOn` (a learning rate of 0 ended the process at the first optimizer step), and `CApiReasoningBudget.TheBudgetForcesK2HorizonsCloserAndNotItsCallSection` (the budget over the K2 Horizon template forces `</ifm|think>` or `</ifm|think_fast>`, red with the call section the first end tag). **The review round of 2026-11-29** added eleven, each red before its fix: the quantizer refuses its input as output (SIGBUS before), leaves no file after a refusal inside its tensor loop and names llama-quant's reason, and quantizing over the file of a loaded model leaves that model answering; `jllama_imatrix` refuses its model or text as output; the trainer refuses its model or corpus as output and fails a save `RLIMIT_FSIZE` cuts short, keeping the old file (`ATrainedModelTheFileSystemCutsShortFailsTheRunAndKeepsTheOldFile`, POSIX); a crafted importance matrix is refused by name on the merge and the quantizer (`CApiImatrix.ACraftedMatrixIsRefusedByNameOnTheMergeAndTheQuantizer`, SIGSEGV before); the file's sampling defaults and the biases of `--ignore-eos` reach every request (`CApiLoadedParams`); a decision on a sleeping model whose file is gone is refused (an abort before); a video as a TTS speaker reference leaves no ffmpeg child (Linux, ffmpeg); and a TTS backbone whose chat template does not parse fails by name without leaking (`CApiTtsLoad`). After the b12844 bump three more, each red before its fix: a chat prompt the template renders ending with its image is `JLLAMA_STATUS_INVALID_REQUEST` on the chat, raw and stream paths (`CApiVisionTemplate`; `GGML_ASSERT(batch.size() > 0)` before), a WAV of one sample is refused as chat input and as a TTS speaker reference (`patches/0052`), and stopping a router server leaves an IQ2_XXS quantization on another thread running (`patches/0053`; a SIGSEGV before); the same media-last chat prompt sent to an attached server over HTTP is a `400` (`CApiVisionTemplateServer`, `patches/0054`; an abort before). After the b12845 bump three more, each red before its fix: a model without `--rpc` woken after another load registered an RPC server that went away answers on its own devices (`CApiRpc.ASleepingModelWakesOnItsOwnDevicesAndNotOnAnRpcServerRegisteredWhileItSlept`; `GGML_ABORT "failed to reload model after sleeping"` before), a model whose own RPC server went away while it slept is refused by the server's name (`AModelWhoseRpcServerWentAwayWhileItSleptIsNotWokenAndTheProcessGoesOn`; the same abort), and a router's workers get its argv without a `--device` list (`CApiServer.ARouterHandsItsWorkersItsArgvWithoutADeviceListOfItsOwn`, POSIX); and every SGD step of a training with a graph built per step moves the weights by the same amount for a constant gradient (`CApiTrainer.EveryOptimizerStepUsesTheGradientsOfItsOwnPeriodOnly`, `patches/0055`; W 10 -> 9, 7, 4, ... before); a gradient through a view of a strided view or of a PERMUTE of attention's heads reaches the source's own elements (`CApiTrainer.AViewOfATensorThatIsNotContiguousGetsTheGradientOfItsOwnElements`, `patches/0056`; three of its graphs end the process at the ACC assertion before, one computes 6 of 24 values wrong); and stopping a classic or an attached server does not wait for a resumable stream whose client left (`CApiServer.AStopDoesNotWaitForAResumableStreamWhoseClientLeft`, `patches/0057`; both waited more than 20 s before); nor for a client that sent half a header or, behind TLS, half a body (`CApiServer.AStopDoesNotWaitForAClientThatSentHalfAHeader`, `CApiServer.AStopOfAServerBehindTlsDoesNotWaitForAClientThatSentHalfABody`, `patches/0058`; each waited more than 20 s before); and with the b12847 bump `tiny_model_spec::minicpm5_moe()` writes MiniCPM5 MoE (#32644: attention gated by `sigmoid(attn_gate x)` before the output projection, a leading dense block, four experts behind a sigmoid router with a selection bias and a shared expert), which loads (an unknown architecture at b12846), answers the same over the cached prompt and from a restored slot, in one batch and with `-ub 1`, and on two slots at once as each alone (`CApiMiniCpm5Moe`), whose router's selection bias (`tiny_model_spec::expert_selection_bias`, Ergo too) chooses the experts and leaves their weights (another pair of experts favoured: another answer; a larger bias for the same pair: the same answer bit for bit; TODO GN1, red with the bias left as ones and with the bias added to the weights in `llama-graph.cpp`), and whose fine-tuning is refused naming `MUL_MAT_ID`; a failed stream request writes the task id -1, not the valid id 0 (`CApi.AStreamRequestThatFailsReturnsNoTaskId`); an RPC port outside 1..65535 is `JLLAMA_STATUS_INVALID_ARGUMENT` and a serve whose server never listened is `JLLAMA_STATUS_ERROR` (`CApiRpc.APortOutOfRangeIsRefusedAndAServerThatNeverListenedIsAnError`; port 0 bound an ephemeral port and blocked, a bind failure returned OK); a thread count below 1 is `JLLAMA_STATUS_INVALID_ARGUMENT` too (`CApiRpc.AThreadCountBelowOneIsRefused`; 0 and -1 reached ggml-rpc as a `size_t` and the server listened); and `jllama_server_exit_code` is -1 while a server runs (`CApiServer.TheExitCodeIsMinusOneWhileTheServerRunsAndForNull`). From the backlog round of 2026-11-29, each red before its fix: the trainer refuses a decay schedule that is not finite (an abort at `GGML_ASSERT(opt_pars.adamw.alpha > 0.0f)` before), an empty model path, a directory as the model or the corpus, and writes its numbers with `%g` (`CApi.FinetuneRefusesAConfigurationItCannotRunAndTheProcessGoesOn`); an embedding logs no text of its input (`CApiBert.AnEmbeddingDoesNotLogItsInput`); a load with an unreachable `--rpc` server is `JLLAMA_STATUS_ERROR` (`CApiRpc.ALoadWithAnUnreachableRpcServerFailsAsAServerStartDoes`); an interrupted model attaches no server (`CApiInterrupt.AnInterruptedModelAttachesNoServer`). The b12859-b12874 bump added six, each red before its commit: `CApiBert.ADenseProjectionMapsTheEmbeddingToItsOutputWidth` (the BERT generator's `dense_out` writes `dense_2.weight` and `bert.embedding_length_out`; every row is the plain model's times the projection, the pooled ones normalised again, and the meta reports `n_embd_out`; "wrong number of tensors" at b12862), `CApiTemplate.AReplaceWithACountOfZeroReplacesNothingAndANegativeIndexCountsFromTheEnd`, `CApiQwen3Asr.TheTranscriptionRoutePutsTheContextIntoTheSystemTurnAndTheClipAloneIntoTheUserTurn` (upstream's `Qwen3-ASR.jinja` over the generated Qwen3 audio pair: `/v1/audio/transcriptions` answers what a chat with the context as system turn and the clip alone answers; since b13581 with the language's assistant prefix continued, see below), `CApiVision.AGifOfAnLzwCodeSizeAboveEightAndAJpegWithoutAScanAreRefused` (stb_image 2.34), `CApiServerTools.TheShellToolRunsTheCommandAsAJobItEndsWithEverythingItStarted` (POSIX: a background process ends with the shell and a timeout ends the whole command, 30 s instead of 2 before) and `CApiStatic.AGgufWhoseKeyOrTensorNameHoldsANulByteIsRefusedAndTheProcessGoesOn`. **The b12874-b12967 bump (2026-12-03)** added these, each red before its commit: `CApiTemplate.ModuloLoopsTruthinessAndStripFollowPython` (Jinja: `%` with the divisor's sign, b12880; a function is truthy, b12896; `for` over a string, b12907 -- its load failed before; Unicode `strip`/`trim`, b12917); `CApiTokenizers.ACaseSensitivePreTokenizerSplitsAWordWhereItsCaseChanges` (a Youtu vocabulary with ignore_merges and the words of `getUserByID` as tokens: four tokens, one per word, and `ÀbcDÉf` two, b12886; bytes before); `CApiApertus.AnOutputLayerSmallerThanTheVocabularyNeverPicksATokenPastIt` (`tiny_model_spec::apertus(vocab_out)`, the llama decoder with q/k norms and an ungated xIELU feed-forward, its four parameters as arrays: the plain model answers, one with `apertus.vocab_size_out = 128` loads -- b12898, a failed load before -- and a logit bias of +100 on token 200 changes nothing while one on `A` takes every step); `CApiRequestAliases.RepetitionPenaltyIsAnAliasOfRepeatPenalty` (b12903); `CApiServer.AStopEndsARequestWhoseClientStillWaitsForItsGeneration` (an endless generation, streamed and blocking, whose client stays connected, then the stop of a classic and an attached server in child processes with a deadline: the blocking ones waited for ever, the classic until b12900, the attached until `patches/0060`); `CApiServerTools.ABackgroundTaskOfTheShellToolOutlivesItsCallAndEndsWithTheServer` (POSIX, b12901: without a conversation refused, a quick command returns like any other, a longer one moves to the background with `task_id`, `/tools/tasks/output` reads it to its exit code, `background_task` lists it and another conversation cannot read it, and the server's stop ends a `sleep 30` task); and the attached server answers the four `/tools/tasks*` routes 403 (`patches/0007`, 404 without). A context whose last tensor is larger than a buffer type's maximum size gets memory for the views of it at the end (`CApiChunkedBuffers.AViewOfATensorLargerThanTheMaximumBufferSizeIsInitialised`, the 1 MB chunked buffer type of the trainer's test; b12959, #25584). `tiny_model_spec::ergo()` writes Ergo (b12938, #33485: a sliding-window layer with RoPE, a full-attention one without positions and another sliding-window one, q/k norms, sandwich norms, learned residual scales, a leading dense ReLU^2 block, then four experts with a norm per expert output behind a sigmoid router with a selection bias, plus a shared expert with its own norm), which loads (an unknown architecture at b12937), answers the same over the cached prompt and from a restored slot with its context checkpoints, in one batch and with `-ub 1`, and on two slots at once as each alone; a window of 4 and of 512 agree inside both and differ beyond (`CApiErgo`); its fine-tuning is refused naming `MUL_MAT_ID`; and Ergo, MiniCPM5 MoE and Apertus v1.5 apply their weight scales like the folded weights (`CApiWeightScales.EveryDecoderOfTheGeneratorAppliesItsScales`). Since b12946 (#33172) `ggml_flash_attn_ext` asserts 16-byte query strides, so the stack test's encoder is 40 wide instead of 20 (`GGML_PAD` behaves as for 1280 there, 24 would pad a whole row) and the Qwen3-TTS code2wav heads are 4 floats instead of 2. **The b12967-b12972 bump (2026-12-03)** added, each red against the commit before its own: `CApiReasoningBudget.TheBudgetForcesQwen4sBareCloserRightAfterTheThought` (upstream's Qwen4 template from the fetched tree over a model with a training context of 512 -- its system turn alone is about a hundred byte tokens: the generation prompt ends with `<think>` and a budget of 0 forces `</think>`, `\n</think>` at b12968), `CApiTemplate.AReasoningEffortOfOffTurnsThinkingOffLikeNone` (`off` renders Qwen4's thought closed like `none`; at b12968 the server passed `off` on as a level next to thinking on, and the template raised "Conflicting thinking settings") and `CApiTokenizers.AQwen4VocabularyTakesAWholeWordItHasAsOneTokenWithoutMerges` (`tokenizer.ggml.pre` `qwen4`: Qwen3.5's regex with ignore_merges; an unknown pre-tokenizer at b12968, a failed load). **The b12972-b12979 bump (2026-12-04)** added `CApiVision.ATopDownBmpIsTheSamePictureAsABottomUpOne`, the guard of `patches/0061`: red over blue stored top-down (a negative height) gives the model the probabilities of the same picture stored bottom-up and a flipped picture others, with an empty `--video-ffmpeg-dir` so that a refusal is stb_image's (refused at b12979 without the patch, read before b12861's stb update). **The b12979-b13012 bump (2026-12-05)** added, each red against the commit before its own: `CApiVision.TheMarkerTypedIntoAChatMessageIsText` (b13000, #33555: the model's `media_marker` typed into a message is text, one and two images, chat and raw `messages`; with `patches/0062`), `CApiDownload.HfWithoutATagTakesAQ4KFileBeforeQ8_0` (b12987, #33686: a loopback Hugging Face API for a repository of BF16, Q4_K and Q8_0 files, the Q4_K one fetched; Q8_0 before), `CApiExaone.AnEpsilonUnderTheLayerNormKeyIsTheRmsNormsEpsilon` (b12990, #33693: an EXAONE file with the RMS epsilon under `attention.layer_norm_epsilon`, `tiny_model_spec::rms_eps_under_layer_norm_key`, loads and answers as with the RMS key; it did not load before) and `CApiQwen35.AnMtpSidecarWithATrimmedDraftVocabularyDrafts` (b13009, #29143: a Qwen3.5 MTP sidecar, `tiny_model_spec::mtp_only`, with a draft vocabulary of 26 tokens and its I64 `d2t`, `-md` with `--spec-type draft-mtp`: it loads, drafts, and the target answers as alone; at b13008 it did not load). `CApiChatTokens.ANamedToolChoiceHoldsForASpecializedParser` moved from Qwen3-Coder's parser, which honours a named choice itself since b12999 (#33701), to MiniCPM5's (still red without `patches/0048`). **The b13012-b13015 bump (2026-12-05)** added `CApiImageCap.AQwenVlImageIsCappedAtTheDefaultTokensUnlessTheOptionRaisesIt` (b13013, #33377: a 1504-pixel square through the generated Qwen3-VL projector is 2116 tokens by default and 2209 with `--image-max-tokens 2209`, 1024 with 1024; 2209 by default at b13012), `CApiTinyVoca.APipelinesRefusalNamesItsReasonAndReachesTheLogCallback` (a speed of 5 names libmtmd's "speed must be between 0.25 and 4" in the error and reaches the log callback in a process that only speaks; red before the TTS engine set libmtmd's logger), `CApiTinyVoca.ARefusalNamesItsReasonAfterAnotherModelWasLoaded` (the same after a vocab-only load, whose `server_context` resets libmtmd's logger; red while the engine set it only at its load) and `CApiAudio.AStackOfAnyStrideGivesTheReferencesCount` (`patches/0063`, which replaced the two stack cases of b12493). From the first full Java run of the branch (2026-12-06): `CApiChatTokens.AJsonCallFormatMakesOneCallWithoutParallelToolCalls` (`patches/0065`: one call between the per-call tags without `parallel_tool_calls`, two without the patch). `CApiDraft.ADraftOfNoTokensIsRefusedAndTheProcessGoesOn` (`--spec-draft-n-max 0` next to a decoder that drafts is refused at load and at an embedded server's start, `jllama::engine::draft_length_refusal`; it ended the process at the first generated token). `CApiLifecycle.AFreeRightAfterTheLoadStopsALoopThatHasNotStartedYet` (a test seam, `set_worker_start_hook_for_testing`, holds the worker between its ready signal and `start_loop()`; the free used to hang there until the 60 s watchdog) and the staged output names (`CApi.AnOutputNameOfTheFileSystemsLengthIsWritten`: a quantization to a 255-byte name, ASCII and two-byte UTF-8 -- on Windows the ASCII name is the longest that keeps the target below MAX_PATH, where the staged path has to stay below it too --, leaves exactly that file; `StagedOutput.TheStagedNameFitsTheFileSystemAndEndsAtACharacter`: the staged name at most 255 bytes, ending at a character, and a staged path shorter than MAX_PATH for a target that is; both red before `output_file.hpp` bounded the name). `CApiYuE2Context.AModelThatNeedsItsTrainingContextSingsWithIt` (`write_tiny_yue2_gguf(prefix, 12288)`: a YuE2 backbone trained on more than 8192 positions sings; llama.cpp's driver refused the engine's fixed 8192 before). `CApiLogCallback.ACallbackThatSetsTheCallbackOrLoadsIsRefusedAndTheLogGoesOn` (a log callback that sets the callback, loads and frees: the first two are refused, the free runs on a thread of its own, and the next swap of the callback no longer ends the process with std::terminate). `CApiLoadErrors.HyperparametersOutOfRangeFailTheLoadAndTheProcessGoesOn` (`patches/0067`: a block count of 0 or 1000, more MTP layers than blocks, experts without a used count, too many experts and an unknown classifier activation, each through `--override-kv`, refused by its key; an abort before). `CApiSlotFiles.ASlotSaveTheFileSystemCutsShortKeepsTheFileThatWasThere` (`patches/0068`, POSIX: a slot save cut by `RLIMIT_FSIZE` after the state and inside it keeps the old file and leaves no other; red before). A ubatch too small for a draft's recurrent-state rollback fails the load naming `n_ubatch` (`patches/0069`): Qwen3.5 with its MTP block and `-ub 4`, `-b 4`, `-ub 8 --spec-draft-n-max 8` or `-c 64 --spec-draft-n-max 300`, and Inkling 2 with a DFlash draft and `-ub 4` (`CApiQwen35.AUbatchTooSmallForTheDraftsRollbackFailsTheLoadAndTheProcessGoesOn`, `CApiInkling2.ADFlashDraftWithAUbatchTooSmallForTheRollbackFailsTheLoad`; the model loaded and the first decode ended the process before); the engine names a refused context by llama.cpp's own reason (`failed to initialize the context: ...`). An RPC server that accepts and never answers fails its load after `GGML_RPC_HELLO_TIMEOUT_MS` while another load goes on (`patches/0070`, `CApiRpc.AnRpcServerThatNeverAnswersFailsTheLoadInTimeAndHoldsNoOtherLoad`: the load never returned before, and with the deadline alone the other load waited for it); an HTTP request that cannot wake a sleeping model whose file is gone is a 500 and the next one tries again (`patches/0071`, `CApiSleep.AnHttpRequestThatCannotWakeTheModelIsAServerErrorAndTheModelAnswersWhenItIsBack`, an abort before); an interrupt ends a batch of embeddings whose results keep coming (`CApiInterrupt.AnInterruptEndsABatchWhoseResultsKeepComing`: it answered OK 1.25 s after the interrupt before). An interrupted model is not woken from its idle sleep (`CApiInterrupt.AnInterruptedModelIsNotWokenFromItsSleep`, the wake ran before), a stream request an interrupt meets in the window before its reader is kept is refused (`CApiInterrupt.AStreamRequestThatAnInterruptMeetsLeavesNoStreamBehind`, the engine's test seam `set_stream_keep_hook_for_testing`; it answered a task nobody would receive before), and a task is received on one thread at a time (`CApiReceive.ATaskIsReceivedOnOneThreadAtATime`, the seam `set_stream_receive_hook_for_testing` holds the first receive; the second took a chunk before). A second RPC serve while one runs is refused and the first stops at once (`CApiRpc.ASecondServeWhileOneRunsIsRefusedAndTheFirstStopsAtOnce`, a child process; it served and the stop waited 30 s before), and a restart on the same port while the stop waits serves once the old serve returned (`CApiRpc.ARestartOnTheSamePortWhileTheStopWaitsServesOnceTheOldServeReturned`; it bound too early before). An importance matrix carries the activation sums (`.in_sum`), a merge adds them up while every input has them, and the quantizer's target search gets them (`CApiImatrix.AComputedMatrixCarriesTheActivationSumsAMergeAddsAndTheTargetSearchReads`; none before). A merge names the datasets of its inputs by their file names, a path another tool wrote included, and a POSIX file name keeps its backslash (`CApiImatrix.AMergeNamesTheDatasetsByTheirFileNames`; paths passed through and a backslash cut before). A refused `jllama_embed` / `jllama_rerank` does not wake a sleeping model (`CApiSleep.ARefusedEmbedOrRerankDoesNotWakeTheModel`), and a second load naming the open `--log-file` goes on in it while one that cannot be opened is refused (`CApiLogFile.ASecondLoadOfTheSameFileKeepsItsLinesAndAFileThatCannotBeOpenedIsRefused`); both red before. A dynamic lookup cache whose counts are at `INT32_MAX` is saved again at the model's free (`CApiNgramCache.ADynamicCacheWhoseCountsAreAtTheLimitIsSavedAgain`, `patches/0073`; an abort before). `--embd-normalize` reaches `jllama_embed` and `jllama_embeddings`, a request's `embd_normalize` overrides it, and a text of a batch has the vector of the single call (`CApiBert.TheNormalisationOfTheLoadReachesEverySingleEmbedding`; both paths took the task's default, 2, before). Two drafting slots put their DSpark or DFlash2 blocks into a draft batch of five tokens and answer as each alone, and a draft ubatch smaller than a block drafts what fits (`CApiInkling2.TwoSlotsDraftingBlocksIntoASmallBatchAnswerAsEachAlone`, `ADraftWhoseUbatchIsSmallerThanABlockDraftsWhatFits`, `patches/0076`; an abort and no draft before). A context `llama_init_from_model()` refuses under its own name (a quantized V cache without flash attention, an embedding context with `-ub 0`) fails the load with that reason (`CApiLoadErrors.AContextLlamaCppRefusesNamesItsReason`; "could not load model from given file path" alone before). A speaker reference that is no WAV, MP3 or FLAC is refused before mtmd reads it, and no ffmpeg runs (`CApiQwen3TtsClone.AReferenceThatIsNoAudioIsRefusedWithoutStartingADecoder`, POSIX, a fake ffmpeg first on `PATH`; it ran before). A tensor an RPC server cached in a file that was cut is sent again, under a cache directory outside ASCII (`CApiRpc.ACachedTensorWhoseFileWasCutIsSentAgain`, `patches/0077`; the cut file set part of the tensor before). `CApiParseFiles.AFileOptionThatWaitsForItsWriterHoldsNoLoggerSwap` (POSIX, `patches/0093`): a load whose `--api-key-file`, `LLAMA_ARG_API_KEY_FILE`, `--json-schema-file` or `--grammar-file` is a FIFO, and a server start with one, wait for the writer while a logger swap returns (red before: the parse read the file under the log lock). `CApiServerRoutes.TheOaiCompletionRefusesTheFieldsTheServerRouteIgnores` (coverage, TODO CT3): `jllama_completions_oai` refuses OpenAI's `suffix`, `best_of` other than 1 and `echo` true, which the attached server's `/v1/completions` ignores since b7090. And for `patches/0094` (2026-12-07, each red before): a video is decoded on the requesting thread while the other slot answers (`CApiVideoDecoder.AVideoIsDecodedOnTheCallersThreadWhileTheOtherSlotsGoOn`, the stand-in decoder holding its first frame at a gate), and a multimodal chat on the generator's sliding-window model keeps a checkpoint at the start of its last user message (`CApiVisionCheckpoints.AMultimodalChatKeepsACheckpointAtTheStartOfItsLastUserMessage`). `jllama_transcriptions` (TODO AB8) answers the chat answer to the template's ASR preset, numbers as JSON or strings (`CApiLfm3Audio.ATranscriptionIsTheChatAnswerToTheAsrPresetOfTheTemplate`, red without the conversion of JSON numbers), and refuses a model without audio input (`CApi.ATranscriptionNeedsAModelThatHears`); streamed (`jllama_transcriptions_stream_request`), its `transcript.text.delta` events add up to the blocking text and its `transcript.text.done` is the blocking answer, whatever the form says about `stream` (`CApiLfm3Audio.AStreamedTranscriptionSendsTheTextAsDeltasAndEndsWithTheDoneEvent`, red with the stream flag not forced; a grammar holds the random model to letters). A quantization, TTS, the trainer and the imatrix reuse the logger target they made before (`CApiLogTargets.AQuantizationReusesTheLoggerTargetItMadeBefore`: six targets for six calls before, found by LeakSanitizer, TODO ME4). Ergo's query- and key-norm weights are read for their own head dimensions: a query weight `w` and a key weight `1/w`, one value per pair normal RoPE rotates, answer what weights all one answer, either alone does not (`CApiNormWeights.TheQueryAndKeyNormWeightsMeetInTheDotProductOfTheirHeadDimensions`, TODO GN1; red with the key-norm weight dropped in `src/models/ergo.cpp`). A final assistant message is continued: the prompt ends with its text, `continue_final_message` true or "content" with `add_generation_prompt` false gives the same prompt, and both fields on, two assistant messages, another value and a message with tool calls are refused (`CApi.AFinalAssistantMessageIsContinuedAndTheContinuationFieldsAreChecked`, coverage, TODO CT8). A response_format grammar that refuses the template's generation prompt (a SentencePiece vocabulary whose first piece is ` <|`) fails the request naming the grammar's reason, and the model answers afterwards (`CApiStructuredSentencePiece.AGenerationPromptTheGrammarRefusesFailsTheRequestAndTheModelGoesOn`, `patches/0095`; red before: "std::exception"). A video decoder that calls the library from inside a request -- the model's meta, another model's tokenization -- leaves the request's hold on the model in place: the model does not fall asleep during the decode and sleeps again afterwards (`CApiVideoDecoder.ACallOfTheDecoderIntoTheLibraryKeepsTheModelAwakeForTheRequest`, a segmentation fault before). On Windows a load leaves the console's input and output code pages as the host set them (`CApiConsole.ALoadLeavesTheConsoleCodePagesAsTheyWere`, TODO WN3: `common_init()` set both to UTF-8, and the engine calls it no longer; Windows only, so it was not run before the fix). A worker a router spawns in a role that never listens -- the measure role, run in this process with stdout captured -- starts and reports its result (`CApiServer.AWorkerInARoleThatNeverListensStartsAndReportsToItsRouter`, red before: `jllama_server_start` answered "could not listen" once the role was done), and a router whose worker program is `jllama_server_main` (`src/test/c`, a llama-server over the C API, POSIX) downloads a model from a loopback Hugging Face API in the download role, loads it, answers through it and deletes it (`CApiServer.ARouterDownloadsAModelWithAWorkerOverTheCApiAndServesIt`, coverage, TODO AB7). The tests that point `LLAMA_CACHE` at a directory of their own -- that one, `CApiDownload.ARepositoryOfPresetsIsRefusedByItsCause` and `HfWithoutATagTakesAQ4KFileBeforeQ8_0` -- run their body in a process of their own (`in_a_process_of_its_own`, a threadsafe death-test child): llama.cpp fixes the Hugging Face cache directory on its first use in a process, and in a run of the whole binary an earlier router start had fixed it to the developer's real `~/.cache`, where the download landed and a second run fetched nothing (red: the Q4_K test failed on its second run after a router test, review of 2026-12-07). An image of the generator's Gemma 3 projector (`write_tiny_mmproj_gguf(prefix, true)`, 16 embeddings the model attends to without causal masking) is refused naming its tokens and the batch size with `-ub 8` and answered with `-ub 16` (`CApiVisionNonCausal.AnImageLargerThanTheUbatchOfANonCausalProjectorIsRefusedByItsCause`, `patches/0096`, TODO B8; "failed to process mtmd chunk" before). A video longer than the context can hold is no longer decoded to its end through ffmpeg: a minute at four frames a second against a slot of 64 tokens is refused naming at most (2 * 64 + 2) * 4 tokens (`CApiVideo.AVideoLongerThanTheContextIsNotDecodedToItsEnd`, `patches/0097`, TODO MM7; every frame, 1093 tokens, before). **The b13019-b13041 bump (2026-12-08)** added `CApiVisionTemplate.ATemplateThatRewritesTheMessageTextKeepsItsImage` (b13041, #33933: a template whose `replace`, `join` or `split` over the content drops the media mark keeps its image, on the chat and the raw path; red with upstream's change reverted, "number of media markers in the prompt (0) does not match number of media files (1)"). **The b13041-b13068 bump** added five, each red with the upstream change reverted: `CApiStatic.PropertiesNextToOneOfOrAnyOfKeepTheObject` (b13043, #33927: an object's properties next to a `oneOf`/`anyOf` of required keys keep the object; the grammar named no field before), `CApiDownload.AModelUrlWhoseResponseCarriesAHeaderLineLongerThan8KbIsDownloaded` (b13055, cpp-httplib 0.70.0: a 16 KB response header; red with the client's old 8192-byte limit), `CApiDetokenize.APromptWhoseTextExceedsInt32IsRefusedAndTheModelGoesOn` (b13059, #33802: 256 prompt tokens of 16 MiB + 1 byte each fail the request by name and the model answers the next; the wrapped int32 sum answered OK with 256 NUL bytes before), `CApiCohere2.AnUntiedOutputWeightIsTheLmHead` (b13065, #33896: a Cohere2 GGUF with its own `output.weight` loads and takes it as the head; "wrong number of tensors" before) and `CApiTemplate.EqAndNeTestsCompareNoneUndefinedArraysAndObjects` (b13066, #33884: Jinja's eq / ne / selectattr / unique compare none, undefined, arrays and objects). **The b13068-b13085 bump** added two, each red with the change reverted: `CApiTemplate.AFloatIsWrittenAsPythonsStrWrites` (b13072, #33820: `{{ x }}` of a tool parameter's default and of `chat_template_kwargs` writes 5e-07, 40.6892494 and 1e+20 as Python's `str()`; 0.0, 40.689249 and 100000000000000000000.0 before) and `CApiServer.ARouterPassesOnTheDownloadOfAnInstanceOverModelsSse` (b13084, #33835, POSIX: a router whose preset names a model URL, `jllama_server_main` as the worker; the router's `/models/sse` carries the instance's `download_progress` while the file is held half-way, `download_finished`, `loaded`, and for a URL answering 404 `download_failed` and an unloaded model with exit code 1; no progress reached the stream before). **The b13085-b13101 bumps** added `CApiSlotFiles.OldContextCheckpointsAreThinnedToTheMinimumSpacingBeforeTheListIsFull` (b13101, #34101: eight growing requests on the generator's sliding-window model keep 16 checkpoints without a spacing, 6 with one of 12 tokens and 4 in a list of room 4; 16 and 3 with the change reverted), `CApiQwen2Vl.TheRmsNormEpsilonOfTheFileIsRead` (b13114, #34008: `tiny_model_spec::qwen2vl()`, the llama decoder with M-RoPE sections; the file's epsilon set to 1 changes the answer, red when the key is not read) `ServerChatAnthropic.ASingleTextBlockIsTheStringContent` (`test_server.cpp`, b13112, #33948) and `CApiTemplate.TheIntFilterParsesAStringAsJinja2Does` (b13133, #33880: `|int` reads a string whole in 64 bits, a float string, the 0x/0o/0b prefixes in base 0; "x|0 42 1 12 0 -42" with the change reverted), and adapted the `/props` tests to `--ui-agent` being a no-op without `ui_agent` (b13110, #34107). `CApiNonAsciiPaths.AnRpcServerOfTheEnvironmentIsNamedAsUtf8` (2026-12-08): an unreachable server of `LLAMA_ARG_RPC` with a host name outside ASCII is refused under the name the variable holds -- the engine read the variable in the active code page while the parse reads it as UTF-8, so only a Windows job can be red. `CApiRpc.ASecondLoadOfAnRpcServerThatWentAwayIsRefusedWhileTheFirstModelIsOpen` (2026-12-08, `patches/0102`; the process ended at ggml-rpc's `RPC_STATUS_ASSERT` before), and `CApiRpc.ALoadOfAnRpcServerRestartedOnItsPortAnswersWhileTheFirstModelIsOpen` (the same server restarted on its port: the second load connects again and answers as the first), and `CApiLogFile.AValueOfAnotherOptionThatReadsLikeTheLogFileOptionIsAValue` (2026-12-08: `--alias --log-file -n 8` names the model `--log-file`; the engine's scan took the alias's value for the option and opened a log file named `-n`, the alias was `8`), with `CApiLogFile.AValueOfAnotherOptionThatReadsLikeTheLogDisableOptionIsAValue`, `CApiVocabOnlyArgv.AValueOfAnotherOptionThatReadsLikeVocabOnlyIsAValue` (a whole model named `--vocab-only`; vocab-only and a refused parse before), `CApiParseFiles.AValueOfAnotherOptionThatReadsLikeAFileOptionOpensNoFile` (POSIX: a FIFO after `--alias --grammar-file` is not opened; the load waited for its writer when the scan read by name) and `CApiRpc.AValueOfAnotherOptionThatReadsLikeRpcIsAValue` (`--alias --rpc -n 8` loads; refused for the server `-n` before), and `CApiSystemOne.AnLfm3D1SetKeepsItsQuestionsApartInTheMask` (b12523, #32553: `write_tiny_lfm3_gguf(..., d1_decision)` writes an lfm3-d1 decision model -- non-causal, a causal sliding-window layer and a scoped full-attention one, a `systemone` template in D1's layout --, whose two questions are packed into one pass: the set costs fewer input tokens than the two questions alone, the first question answers as alone, its answer does not change with the second's text at the same length, the second's does; coverage, red with the scope check of `fill_mask` removed and with the packing turned off). **`CApiDeepseek2`** (2026-12-08): `tiny_model_spec::deepseek2()` writes DeepSeek-V2/V3's decoder in the converter's layout -- multi-head latent attention (a low-rank query, `attn_q_a` / `attn_q_a_norm` / `attn_q_b`, one latent row per token, `attn_kv_a_mqa` / `attn_kv_a_norm`, which the KV cache keeps as a single head, and the split decompression `attn_k_b` / `attn_v_b`), RoPE over the last 8 dimensions of each head, a leading dense block, four experts behind a sigmoid router with a selection bias and a shared expert --, the architecture of DeepSeek V3, Kimi K2 and GLM 4.7 Flash, which no CI model has. It answers the same over the cached prompt and from a restored slot, in one batch and with `-ub 1` with flash attention and without, the two attention paths alike, and on two slots at once as each alone (coverage); its YaRN magnitude (b12865, #33314) is held by an equivalence: with `rope.scaling.yarn_log_multiplier` 0.1 * 0.707 the model answers what the same file with mscale_all_dim 1 answers whose `attn_q_b` is multiplied by the ratio of the squared mscales (`tiny_model_spec::query_factor`) -- a relation, which a factor both paths share cannot move; the absolute numbers are `test_deepseek2.cpp`'s. The generator keeps the latent attention's sizes apart (query rank 28, latent 16, rope 8, a cached key row of 24 and query/key heads of 20; nope and value 12, which DeepSeek-V3 shares as well, 1536/512/64/128/128), so a size taken for another one fails the load or the reference. It is a row of `CApiEveryTensor` (every tensor read), `CApiWeightScales` (the scales of the five MLA matrices applied -- a file shape the converter does not write, whose `_map_fp8_weight_names` gives the MLA projections no scale, while llama.cpp reads and applies one) and the trainer's refusal (`MUL_MAT_ID`, the last layer's experts, where the walk stops); `CApiTrainer.ADeepseek2WithoutRoutedExpertsTrainsItsLatentAttention` trains the same model with every block dense (`tiny_model_spec::n_dense_lead`), every weight of the attention changing -- `attn_kv_a_mqa` and its norm only since `patches/0103`. **`CApiQwen1`** (2026-12-08): `tiny_model_spec::qwen1()` writes Qwen (v1) -- one QKV matrix with its bias, NeoX RoPE, a feed-forward n_ff / 2 wide --, whose file with the RMS norm's epsilon under `attention.layer_norm_epsilon` loads and answers as the one with the RMS key (b12990, #33693; red with the fallback of `src/models/qwen.cpp` removed: "key not found"), the half of the change `CApiExaone` does not reach; a row of `CApiEveryTensor` and `CApiWeightScales`. **`CApiGroveMoe`** (2026-12-08): `tiny_model_spec::grovemoe()` writes GroveMoE -- q/k norms, NeoX RoPE, four experts in two groups (`experts_per_group`), each group with an adjugate expert (`ffn_*_chexps`) whose output for the chosen experts of its group is added times `expert_group_scale` --, which loads, answers over the cached prompt and from a restored slot (coverage), and holds b13067's fix (#33071) by an equivalence: with every expert of a group and its adjugate expert copies of one another (`grove_mirror`), the model answers what the same model answers whose experts' down projections are 1.5 times as large and whose adjugate experts give nothing -- with two and with three experts per token -- red with the adjugate experts fed the experts' output (0.179), with their routing weights taken at the group's index (0.162), and with three experts per token against the fix's views (`std::min` of the old code read past the expert outputs: an abort), the fix's three changes; a group size that does not divide the expert count is refused by name (red: it loaded, and 0 ended the process at a `GGML_ASSERT`). **`CApiLfm3Omni`** (2026-12-08): `write_tiny_lfm3_mmproj_gguf(..., vision_encoder)` adds LFM3-Omni's vision encoder (lfm3vl: two patchifier kernels for the temporal slices, the embedding norm, a short 2D convolution layer and an attention layer with q/k norms and one key head, the projector's input LayerNorm and the GELU MLP over 2x2 merged patches) next to the lfm3a audio encoder: a 32x32 image is four embeddings and a 64x64 one sixteen; a video through the stand-in decoder (`FakeVideoDecoder`, which can answer `read_audio` now) is sampled at two frames a second and merged in pairs, and its soundtrack, asked for at the projector's 16 kHz, is heard as well (25 rows for two seconds); soundtracks of every short length -- none, one sample, a last piece of one or two samples after the first pair of frames, more than the video's span -- are answered -- the piece of one or two samples the second pair of frames gets at 20001 and 20002 samples (eight frames sampled as 0, 2, 5, 7, the pair from frame 5 at 20000 samples) is joined to the clip and here takes no row, the rounding of the first piece having taken all 16 -- and the overlong one cut (coverage: the TODO item that read a one-sample piece to reach `mtmd_tokenize`'s assertion was stale, the tokenizer joins the pieces first). A projector with the vision encoder alone takes llama.cpp's LFM3 video template: the prompt the Omni pair gives a silent decoder, four frames read and no soundtrack asked for (`AVisionOnlyProjectorTakesTheLfm3VideoTemplateAndNoSoundtrack`, red with the template branch returning the generic template: eight frames). Both LFM3 encoders are rows of `CApiEveryProjectorTensor` (`speech_generator` false leaves the speech half out; red-checked with an unread `v.post_ln.weight` planted). `CApiSources.NoSourceDeclaresANameWindowsDefinesAsAMacro` reads every source of the library and the tests and fails on a variable named after an object-like macro of `windows.h` -- `small`, `hyper`, `near`, `far`, `interface`, `pascal`, `cdecl`, `IN`, `OUT`, `OPTIONAL`, `ERROR`, `DELETE`, `IGNORE`, `INFINITE`, `NEAR`, `FAR`, `CONST`, `PASCAL`, `CALLBACK`, `OPAQUE`, `TRANSPARENT`, `RELATIVE`, `ABSOLUTE`, `STRICT`, `SYNCHRONIZE`, `ALTERNATE`, `WINDING`, `PLANES`, `PASSTHROUGH` and winnt.h's `MIN*`/`MAX*` constants, read from mingw-w64's headers (a `const int small` in this file failed every Windows job of run 48126108480, a `constexpr int OUT` those of run 47566190992, renamed in ad057fa; `OUT` red when planted since 2026-12-18; not `TRUE`, `FALSE`, `VOID` or `NULL`, which Windows-only code passes as arguments): after a type, a pointer or reference declarator, a comma, a bracket or a brace, or at the start of a line (an enumerator), ended by a declarator's or an enumerator's end or a range-for's colon, with string literals blanked first (red for each of six forms planted, and since 2026-12-18 for `enum class side { IN, OUT };` and a line `    ERROR,`); fourteen sample lines hold the forms the pattern takes and leaves, one of them 400 spaces long: the separator after a type is one run of a class (`[&*]*\s[&*\s]*`), since `\s*[&*]*\s+[&*]*\s*` split a run of spaces in cubically many ways, which libc++ refuses (`error_complexity`: the macOS job of run 50285113276 failed on 29 spaces of alignment in `argv_options.hpp`; reproduced with clang's libc++ on Linux, and on 393,000 source lines with one identifier replaced by `OUT` the two forms agree). `CApiQwen3VlVideo` (coverage): Qwen3-VL's video template over the generated Qwen3-VL encoder, sampled at two frames a second and merged in pairs (an odd count reads the last frame for the last pair), and a decoder's soundtrack not asked for (only LFM3-Omni hears one). A DFlash draft with attention biases (`write_tiny_inkling2_dspark_gguf`'s `attn_bias` for the query, key and value projections and `attn_output_bias`, each from a generator of its own) loads and drafts, and either kind changes the sampled answers of four seeds (b13174, #34254: a failed load before, "wrong number of tensors"; red with the query, key and value biases loaded and not added: `CApiInkling2.ADFlashDraftWithAttentionBiasesLoadsAndAppliesThem`). An embedded router with `--service-sock` (b13177, #31489; POSIX, a process of its own with `XDG_CONFIG_HOME` and `LLAMA_HOME` in a temp directory) answers `/models` and `/service/status` over its UNIX socket, writes `service.json` -- since b13588 (#35229) into `$LLAMA_HOME`, mode 0600 in a directory of mode 0700, where it was the config directory's `llama.cpp` before (red with the commit reverted) --, stops through `/service/stop`, leaves neither socket nor lock file, and starts again in the same process (`CApiServer.AnEmbeddedRouterServesItsServiceSocketAndStopsThroughIt`); the service's mutex is `$LLAMA_HOME/service.lock`, which refuses the start when held, and a held lock of the old config directory does not while `LLAMA_HOME` is set (`CApiServer.TheServiceMutexIsInTheDataDirectory`, red with the commit reverted). Since b13586 (#35332) llama.cpp's chat code is a set of dialects, four of which cap the `reasoning_effort` levels of a template that renders any level as given: gpt-oss and llm-jp take low, medium and high, Olala none, low, medium and high, Muse Glimmer 1.0 low, medium, high and xhigh, and refuse the other candidates as the caller's fault naming the levels, while `none` renders the template's own default where its levels lack it (`Dialects/CApiReasoningEffortCaps.ADialectCapsTheReasoningEffortItsTemplateWouldRenderVerbatim`, upstream's four templates; red at b13584, where every level was the template's), and a level outside the candidates or given as a template kwarg is not checked (`CApiReasoningEffortCheck.ALevelOutsideTheCandidatesOrGivenAsATemplateKwargIsNotChecked`, coverage). A MiniMax-01 `full_attention_interval` and a Nemotron-H `ssm.group_count` of 0 fail the load by name (b13603, #35489; b13609, #35492): GGUFs of the hyperparameters only, in a process of its own, a 1 reaching the tensors (`Architectures/CApiZeroDivisor.AHyperparameterThatWouldDivideByZeroFailsTheLoadByName`; red at b13602, MiniMax-01 by `SIGFPE`). A fused op of a CPU layer stays on when an accelerator device runs it (b13602, #35519): an ACCEL device of the test's own, which computes with a CPU backend and counts its graphs, takes the CPU layers' ops, flash attention among them, and flash attention is enabled (`CApiAccelDevice.AnAcceleratorThatRunsTheFlashAttentionOfCpuLayersKeepsItOn`, a process of its own, as ggml's registry has no unregister; red at b13598, "Flash Attention not supported, set to disabled"). The user's config file is read from `$XDG_CONFIG_HOME/llama` since b13588 and wins over the legacy `llama.cpp` one, which is read alone and not moved (`CApiParseErrors.TheUserConfigFilesAreReadAndNoneIsMoved`, `patches/0116`; red with the commit reverted, and the last part red without the patch). A router's `POST /models/unload?wait=1` answers once the model's worker ended (b13188, #34351; `jllama_server_main` as the worker, `--models-max 1`): the listing right after the answer says unloaded and another model loads (`CApiServer.ARouterUnloadThatWaitsAnswersOnceTheWorkerEnded`, red 3 of 3 with the change reverted). A chat template with empty and trailing-comma tuple literals loads and renders them as jinja2 does (b13194, #34382: `CApiTemplate.TupleLiteralsMayBeEmptyOrEndWithAComma`, upstream's own cases; the load failed before), and the pre-tokenizer `bilge` keeps the suffix of "Ankara'dan" whole where llama3 splits off "'d" (b13192, #34408: `PreTokenizers/CApiPreTokenizerSplits.TheTokensShowWhereThePreTokenizerSplits/BilgeKeepsATurkishSuffixAfterAnApostropheWhole`, merges building "'dan"; an unknown pre-tokenizer before) -- both red with the change reverted. A reranker (rank pooling) answers no embedding on any path: `jllama_embed` and `jllama_embeddings` refuse it as the caller's fault with upstream's message, and the attached server's `/embeddings` and `/v1/embeddings` answer 400 (b13200, #30068; `CApiServerRoutes.ARerankerAnswersNoEmbeddingsOnAnyPath`, red with the route's check reverted and the engine's taken out: the scores were answered as an embedding). Wuffs (b13206, #34268) decodes a JPEG frame without a scan to a picture it never writes: black since `patches/0110` (`MtmdImages.AJpegWithoutAScanIsABlackPictureAndNoHeapContent`, a white 8x8 picture decoded and freed first: 185 of 192 bytes were its pixels without the patch), and the request with such a JPEG is answered (`CApiVision.AGifOfAnLzwCodeSizeAboveEightIsRefusedAndAJpegWithoutAScanIsAnswered`; stb_image refused it). The Jinja `indent` filter keeps a text's leading blank lines (b13230, #33769; `CApiTemplate.TheIndentFilterKeepsLeadingBlankLines`), PNM and TGA are decoded again (b13232, #34512; `MtmdImages.PnmAndTgaAreDecodedToTheirPixels`, with an empty ffmpeg directory so that a refusal is the image decoder's), and `--no-chat-input-special` (b13229, #32033) tokenizes a control token a user typed as its bytes on the engine's chat and raw paths and the attached server's route, and is refused with `--no-jinja` (`CApiChatTokens.NoChatInputSpecialTokenizesTheUsersSpecialTokensAsText`), each red with its change reverted. Phonon (b13241, #34439), a Pocket TTS pack whose model variant is `phonon`, counts the frames after the end of speech by words, 4 for at most four words and 2 for more (`CApiPocketTts.PhononCountsTheFramesAfterTheEndOfSpeechByWords`, `write_tiny_pockettts_mmproj_gguf`'s variant; red with the pack's row removed: 5 and 3, the english pack's). A user's text keeps its input mark through `split`, `rsplit`, `join` and `tojson` (b13270, #33388; `CApiChatTokens.TheUsersTextStaysTextThroughSplitJoinAndTojson`, red with the change reverted). A realtime conversation takes a template that renders the think block of the last assistant turn and drops it from an earlier one (`CApiLfm3Audio.ARealtimeConversationTakesATemplateWhoseGenerationPromptOpensAThinkBlock`, b13319, #34738; the session answered `error` before). gguf writes all four dimensions of every tensor since b13341 (#31845): `CApiStatic.AGgufKeepsEveryDimensionOfATensor` writes tensors of shapes {4,0}, {3,2,0}, {5,1,1,1} and {2,3,1,2} and reads each back whole (red with the change reverted: `{4,0}` came back as `{4,1,1,1}`). Since b13376 (#33987) a packed lfm3-d1 set too large for the ubatch is split, a question too large is `JLLAMA_STATUS_INVALID_REQUEST`, and `set_size`, `score_readout` and `abstain_below` are read by lfm3-d1 and refused by every other decision type (`CApiSystemOne.AnLfm3D1SetLargerThanTheUbatchIsSplitAndAQuestionLargerThanItIsTheCallersFault`, `TheLfm3D1RequestOptionsAreReadAndRefusedByEveryOtherDecisionType`, each red with the change reverted); the generator's lfm3-d1 vocabulary carries "yes" and "no" as tokens, which the decision context reads at load since then. Since b13382 (#33695) a DFlash draft names the hidden state it reads (`dflash.target_feature_tap`): `layer_input` drafts, `attn_input` (Qwen4's) and an unknown tap are refused by name and the target answers alone (`CApiInkling2.ADFlashDraftThatReadsTheAttentionInputDraftsOnlyForATargetThatExposesIt`, red with the change reverted); since b13406 (#34847) a server bound to 127.0.0.1 names itself `localhost` when the resolver maps that name to it, which `CApiServer.AServerNamesTheAddressesItListensOn` asks the resolver for. Since b13430 (#34995) `in` with an array on both sides is membership (`CApiTemplate.AnArrayInAnArrayIsMembership`), since b13426 (#34993) a Qwen3-TTS speaker reference of at most four mel frames is the caller's mistake (`CApiQwen3TtsClone.AReferenceOfAFewMelFramesIsTheCallersMistake`, in a process of its own) and since b13419 (#29144) a LoRA adapter whose expert tensors have another expert count than the model's is refused at load (`CApiMoe.ALoraWhoseExpertCountDiffersFromTheModelsIsRefused`), each red with its change reverted. Since b13445 (#32358) a task copies the prefix it shares with a busy slot (`CApiPromptSharing.ASecondSlotCopiesThePrefixItSharesWithABusySlot`: two prompts of 400 shared characters started in the held loop's first step, one with `cache_n` 256 or more and fewer than 100 tokens evaluated, both answering as alone; red with the sharing switched off). Since b13461 (#34983) a Unigram vocabulary with byte pieces spells a character it has no piece for in bytes (`CApiTokenizers.AUnigramVocabularyWithByteTokensSpellsACharacterItHasNoPieceForInBytes`, the generator's `UNIGRAM_BYTES`), since b13462 (#35060) `llama_detokenize` keeps the spaces before punctuation for `exaone-moe` (`CApiTokenizers.TheExaoneMoePreTokenizerKeepsTheSpacesBeforePunctuation`), and since b13446 (#34350) the embedded router's `service.json` names its URL and a spawn with other router options is refused by name (in the service-socket test); each red with its change reverted. Since b13475 (#35114) a number after a dot is a member and since b13468 (#35099) `dictsort` gives tuples (`CApiTemplate.ANumberAfterADotIsAMemberAndDictsortGivesTuples`, upstream's cases, red with either change reverted). Since b13482 (#33562) a full unified cache pauses the newest request and recomputes it (`CApiPreemption.AFullUnifiedCachePausesARequestAndBothAnswerAsAlone`: two requests that fit 256 cells alone, not together, answer as alone; with `--no-kv-unified-preempt`, the behaviour before, a request fails). Since b13489 (#35153) a video without a frame count is sampled by the frames its duration holds (`CApiQwen3VlVideo.AVideoWithoutAFrameCountIsSampledByTheFramesItsDurationHolds`, the stand-in decoder hiding its count; red with the estimate removed). Since b13528 (#35171) a pooling type above RANK is refused; a file saved as unspecified loads (`CApiLoadErrors.APoolingTypeSavedAsUnspecifiedLoadsAndOneOutOfRangeIsRefused`, `patches/0112`, red without it) and a fine-tuning output carries no pooling key (`CApi.FinetuneWritesNoPoolingTypeForAModelWithoutOneAndTheOutputLoads`, red with the saver reverted). Since b13531 (#35163) GPT-4o's pre-tokenizer splits "aÀ" and "aǅ" (`PreTokenizers/CApiPreTokenizerSplits.TheTokensShowWhereThePreTokenizerSplits/Gpt4oSplitsALowercaseLetterFromAnUppercaseOne`, `.../Gpt4oSplitsALowercaseLetterFromATitlecaseOne` and `.../Gpt4oSplitsALowercaseLetterFromAnUppercaseOneInsideAWord`), and since b13515 (#34276) the router's `context_length` is the slot context (`CApiServer.ARoutersModelListingNamesTheContextAModelRunsWith`), each red with the change reverted. **`CApiNemoChonk`** (2026-12-20): `tiny_model_spec::nemochonk(prefix, n_layer_nextn)` writes NemoChonk (b13444, #35028) in the converter's layout -- three residual streams joined by hyper-connections (diagonal retention, as the converter writes it), a gated delta product of three Householder updates per token over the 128-wide state llama.cpp requires in layers 0 and 2, attention of one key head without positions behind a lightning indexer in layer 1, a latent mixture of experts (a sigmoid router with a selection bias in the logit or the score space, one shared expert), and an MTP block drawn after the trunk. It answers over the cached prompt and from a restored slot, in one batch and with `-ub 1` with flash attention and without, on two slots at once with a cache per sequence and a unified one (llama.cpp's exclusion of NemoChonk from the fused KV rows reverted, the process aborts); the indexer keeps every key of a prompt of at most four tokens and drops keys of a longer one (red with the indexer's mask left out); a file with its MTP block answers as the trunk alone (b13448, #35052; red with the old draft-only check); a draft of the MTP block has `n_rs_seq = 3` and `rs_replay = true` and answers as the model alone (b13518, #35206: red with NemoChonk taken out of the rollback list, and red with the replay stride `n_rep * n_rep_stride` reverted to `n_rep`); a ubatch too small for the rollback is refused (`patches/0069`, red without b13518); an MTP sidecar drafts; the router's bias space and the decay bound are read (each red reverted); four configurations llama.cpp does not run are refused by name. It is a row of `CApiEveryTensor` and of the trainer's refusal of what llama.cpp cannot save. **`CApiMuseGlimmer`** (2026-12-20): `write_tiny_muse_glimmer_mmproj_gguf(prefix, version15, kernels)` writes a Muse Glimmer vision projector (b13489, #35153) for the generator's llama model, the converter's two slabs of the temporal patch embedding, their sum, or the first alone. An image is its 16-pixel cells; 1.5 interpolates its position table to the patch grid as it is and 1.0 to the grid with its sides swapped (a square picture the same bit for bit, a 64 x 32 one otherwise; red with both swapped); a still image goes through both slabs (as their sum, up to rounding; red with the second slab not read), a video pair each frame through its own (with one slab all zeros the pair is seen by the other slab's frame only; red with the slabs exchanged in the graph); a video is sampled at two frames a second with truncated indices, pooled 2 x 2 for 1.5, between `<|vid_start|>` and `<|vid_end|>` with "Time: X.Xs" stamps and `<|vid_frame_separator|>` (red with Qwen3-VL's rounded indices, with the pooling of 1.0, with the separator left out); the indices follow torch.linspace in float32 (b13509, #35170: 62 frames at 13 a second end at 61, red with b13489's float64 truncation, which read 60). It is a row of `CApiEveryProjectorTensor`. **`CApiGptNeox`** (b13549, #33441): `tiny_model_spec::gptneox()` writes GPT-NeoX (LayerNorms with biases, one QKV matrix, a parallel residual); without `hidden_activation` it answers as with `gelu` bit for bit, otherwise than with `gelu_new` and `relu` (red with the hunk reverted, where every GPT-NeoX ran tanh GELU); a row of `CApiEveryTensor`. **`CApiLlama4`** (2026-12-21): `tiny_model_spec::llama4()` writes Llama 4 -- dense and mixture-of-experts layers in turn (`interleave_moe_layer_step` 2, top-1 sigmoid router, a shared expert), four layers so that the real models' layout leaves the last one without RoPE and with temperature tuning --; with `sliding_window` 0 it answers as the chunked file whose `rope_pattern` rotates every layer and otherwise than the one with the NoPE layer, each the same with `-ub 1` (b13219, #33758; red with either half reverted); a row of `CApiEveryTensor` and of the trainer's refusal (`MUL_MAT_ID`). **`CApiSystemOne.ANemotronDecision...`** (2026-12-21): `tiny_model_spec::nemotron_decision()` writes Nemotron 3.5 Decision (b13205, #33620) -- the decoder without causal attention, a control token `<mask>` as the vocabulary's mask token, the labels A to D (`<arch>.decision.labels`), a `systemone` template over `decision_content` / `decision_part` and optionally a state-end token (`decision_state_end`) --: a distribution per question that sums to one, the same answer twice, another state other probabilities, more options than labels and a field a text decision does not take refused, `"assets": {}` taken (coverage); a state that spells `<mask>` or `<sep>` answered (red with upstream's plain re-encoding of a control token in the input reverted), and a state-end token that is the mask token refused at load. For Group A and B of 2026-12-20: `CApiPromptCache.APromptCacheOnDiskKeepsAPromptForTheNextLoadAndCountsItInTheMetrics` (`--cache-disk`: a prompt saved when the model is freed and loaded by the next load, `prompt_cache_disk` in the metrics), the preemption counters in `CApiPreemption`, `CApiMoe.MoeCacheFitLeavesAHostWithoutADeviceAsItIs` (coverage), and the guards of `patches/0113` and `0114`. **`CApiCohereAsr`** (b13189, #34034): `write_tiny_cohere_asr_gguf()` / `write_tiny_cohere_asr_mmproj_gguf()` write Cohere Transcribe 2.0 in the converter's layout -- an encoder-decoder model (arch `cohere_asr_v2`: self attention with q/k norms and NeoX RoPE, cross attention over the projector's rows, the output tied to the token embedding, a SentencePiece vocabulary with byte pieces and the task tags, the converter's template) and its conformer projector (the conv subsampling by 8, one macaron layer with the convolution module, the bridge to the decoder's width). Loaded with one slot and without the warmup (`patches/0115`), a clip is ceil(floor(n / 160) / 8) rows before the six text tokens (13 for one second, 25 for two), the same clip gives the same answer and another clip another one, the system turn selects the task tags (none is `<|verbatim|><|unklang|>`), and `/v1/audio/transcriptions` asks for the language in the system turn (`<|verbatim|><|de|>`, `<|unklang|>` without one); two slots are refused. Coverage: the architecture is new in b13189, so before it the file was an unknown architecture. **`CApiReverbTts`** (b13289, #34638): `write_tiny_reverb_gguf()` / `write_tiny_reverb_mmproj_gguf()`, a non-causal qwen3 backbone and the masked-diffusion projector (the code tables of 8 codebooks of 1025 codes, the RVQ, a snake VAE of strides 8, 5, 4 and 6 -- 960 samples a frame at 24 kHz -- and two predefined voices, no speaker encoder): the voices listed with the default first and no cloning, a synthesis of 960 * (frames - 5) samples for the frames the text's weight gives against the voice's pace (60 for 30 letters, 29 for five, stretched towards 50), the same seed the same audio, the speed dividing the frames (30 and 120), two main passes other codes than the default eight, another voice and `de` other audio, an unknown voice the caller's mistake; the projector is a row of `CApiEverySpeechTensor` (the other voice by design). Coverage: the projector is new in b13289; cloning from a clip (the speaker encoder, about 190 tensors more) is not generated. A router request without autoload to a model whose stop is under way -- the unload posted, the worker (`jllama_server_main` reading a FIFO instead of the router's pipe, so it never reads the exit command) not ended -- is refused, 400 "model name=tiny is not running", and one with autoload is answered by a next worker, coverage that cannot tell whether it waited for the stop (`CApiServer.ARouterRefusesARequestWithoutAutoloadToAModelWhoseStopIsUnderWay`, b13571, #35268; the request was proxied to the stopping worker before, red with the check of `acquire_request` reverted; the autoload half is coverage). `--moe-cache-fit` with `--fit off` measures the projector's memory and adds it to the fit margin, as fit on does and `--fit off` alone does not (`CApiMoe.MoeCacheFitWithFitOffKeepsTheProjectorsMemoryAsItsMargin`, b13564, #35356: the two lines of the measure at `-lv 5`; red with the measure requiring fit again; the margin changes no cache size without a GPU) A known language of a Qwen3-ASR transcription -- `de`, `German`, `en-US` -- is the start of the assistant turn, `language German<asr_text>`, which the prompt continues and the parser takes out of the transcript as reasoning, on the engine (`jllama_transcriptions`) and the attached server's route; an unknown language, none, or a model loaded with `--skip-chat-parsing` leaves it to the model (`CApiQwen3Asr.AKnownLanguageStartsTheAnswerAndSkipChatParsingLeavesItToTheModel`, b13581, #34309; red with the `assistant_prefix` assignment of `common_chat_get_asr_prompt` removed, and its `--skip-chat-parsing` case of the engine red without the engine's `force_pure_content` argument to `convert_transcriptions_to_chatcmpl`). **`CApiQuark`** (b13559, #34041): `tiny_model_spec::quark()` writes Quark in the converter's layout -- three local layers (a sliding-window attention with a sink per head next to LFM2's gated short convolution, blended by `local_mix`, the share of the attention; two key and value heads) and a global one (a full attention over `rope_freqs`; one key and value head), the value residual of layer 0's values into every later layer (`attn_value_res_z`, `attn_value_res_lambda`), q/k norms per head, sandwich norms, an input norm, the output tied. It answers and restores its slot (the hybrid iSWA memory: both KV caches and the convolution states), one batch and `-ub 1` with both attention paths answer alike, two slots answer as each alone, the window of 4 against 512 bounds the local layers (`expect_the_window_limits_what_the_layers_see`, which Domyn Edge and Ergo share; red with the window unbounded at load, and the process ends with the sliding-window type unset), `local_mix` 0 leaves the local attention out bit for bit while 0.5 does not (red with the blend reversed), each layer type rotates with its own parameters (the local layers plain RoPE over `rope.freq_base_swa` whatever the file's scaling, the global one with `rope.freq_base`, `rope_freqs` and `rope.scaling.attn_factor`, without the file's frequency scale next to the factors and with it without them; each of the three branches of `llama_model_quark::get_rope_params` red when reverted), a GGUF whose local heads have another size is refused by name (red with the check removed: the load fails later on a tensor's shape) and the quantizer keeps `attn_value_res_*` F32 (red with its rule removed: Q8_0 and F16). A row of `CApiEveryTensor` (red with the add of `attn_value_res_lambda` taken out of the graph), `CApiWeightScales` and the trainer's refusal (`SSM_CONV`). The pre-tokenizer changes of b13572 and b13574 (#35303, #35304) are rows of `CApiPreTokenizerSplits` (a TEST_P over {pre-tokenizer, merges, text, pieces}; each merge spans a boundary only one way of splitting keeps inside a pre-token, so the tokens show the split): AFMOE splits Hangul from CJK, a superscript from the digits after it and Thai from Latin, Tiny Aya groups digits from the left, SuperBPE groups Arabic-Indic digits (`\d` is `\p{Nd}`), Laguna keeps a run of line breaks together, DeepSeek LLM splits every digit -- each red with its change reverted -- and the default pre-tokenizer keeps three digits together (coverage, the control); the GPT-4o, bilge/llama3 and Raon/default rows of the earlier bumps are rows of it too (an optional round-trip text per row). `CApiReasoningBudget.TheBudgetEndsAMuseGlimmerThoughtWithEom` (b13580, #35283): upstream's Muse Glimmer template over a vocabulary with `<|start|>`, `<|message|>` and `<|eom|>` as control tokens, a continued thought of two tokens and a budget of two: the raw completion starts with the forced `<|eom|>` (red with the old parsers, which declared no thinking tags; a budget of 0 counts the continued thought as forced positions, TODO.md). **`CApiKvOffloadDir`** (b13576, #34174, `--kv-offload-dir`): the generated NemoChonk keeps its attention layer's K/V in a file of the directory -- the load's one `file-backed in <dir>` line, the directory empty (the file is unlinked) -- and answers as without the option, its first-step logprobs within 1e-4, a slot saved, erased and restored included; with its own MTP block the MTP context keeps the block's layer in a second file, while a sidecar draft (`-md`) gets none (common_base_params_to_speculative clears the directory); a directory that does not exist fails the load naming the file it could not create; on Windows every load is refused ("only supported on Linux and macOS"). `CApiLoadErrors.AContextLlamaCppRefusesNamesItsReason` takes the llama model with the option ("kv_offload_dir is not supported for llama"). All four red with the directory kept out of the context's parameters (`llama_context`'s constructor); the sidecar's count is not red-checked (its clearing is in `common/speculative.cpp`, a file the configure depends on). A chat prompt says what its `tool_choice` allows (b13625, #33394): the last user message ends with a sentence for `none`, a named function and `allowed_tools`, not for plain `auto` / `required`, and the request's `prompt_hints` overrides `--prompt-hints` (`CApiChatTokens.APromptHintSaysWhatTheToolChoiceAllowsUnlessTheRequestOrTheLoadTurnsItOff`). The WebUI's settings are kept in `ui.json` of the user's llama config directory by a server whose origins are not `*` (`--cors-origins`, or `localhost` as `--tools`, MCP servers and `--ui-mcp-proxy` set it) on a loopback address or with an API key (b13630, #34711): written, refused when a value is no scalar, read by the next server; the default server and an attached one answer `{"writable": false}` and 403 (`CApiServer.TheWebUiSettingsAreKeptInTheConfigDirectoryWhereTheOriginsAreRestricted`, a process of its own). Jinja's `isalnum()` (b13655, #35654; `CApiTemplate.IsalnumIsTrueForLettersAndDigitsOnly`) and the `case_sensitive` of `sort`, `min`, `max`, `unique` and `dictsort` (b13670, #35691; `CApiTemplate.SortingComparesStringsWithoutTheirCaseUnlessAskedTo`, expectations from jinja2 3.1.6), which changes the order in which Gemma 4's template lists a tool's parameters (`CApiTemplate.Gemma4ListsTheParametersOfAToolWithoutTheirCase`, upstream's template). Images next to speculative decoding (coverage, for b13671's #35273, which moved an image's rows to the draft's batch as ranges of the projector's output): a draft that is the model itself has every token accepted, so it saw the same two pictures, also with a batch of three tokens, which a picture's rows cross, and an MTP head drafts next to an image (`CApiVisionDraft`); and a slot finds its encoded images by their place in the prompt, so a request sees its own picture and not the one encoded for that place before, two in one projector batch or each alone (`CApiVisionBatch`, a llava-style and a Gemma 3 projector). The fit's measurement of a paired draft (b13608, #35189) is held by the log of the DSpark, DFlash and EAGLE-3 loads at `-lv 4` (`expect_the_fit_measured_the_draft`; also on a host without a GPU), and the images of a model without causal attention, whose rows go into one batch with the text as ranges of the projector's output (b13671, #35273), by `CApiVisionEmbeddings.AModelWithoutCausalAttentionEmbedsTheImagesOfSeveralInputsAsEachAlone` (coverage: red and blue, two pictures in either order, and four inputs in one request against each alone). An image alone is embedded by a model without causal attention, through the engine and an attached server, and refused by one with it (`CApiVisionTemplateServer.AModelWithoutCausalAttentionEmbedsAnImageAlone`, `patches/0054`; refused by both before). A template's `replace` takes a count (`CApiTemplate.AReplaceWithACountReplacesThatManyFromTheLeft`, b13675, #35652; the load failed before), and a DSpark draft without a device gets the features of a target on a loopback RPC server gathered there (`CApiInkling2.ADSparkDraftWithoutADeviceReadsItsTargetsFeaturesOnTheTargetsDevice`, b13681, #35642, a process of its own: red by the log's "via host copies"; the sampled answers of four seeds are those of the host copies, `LLAMA_DFLASH_DEV=0`). **`CApiGlmDsa`** and **`CApiGlmLoop`** (2026-12-24): `tiny_model_spec::glm_dsa(prefix, n_layer_nextn)` writes GLM-5.2 in the converter's layout -- deepseek2's latent attention behind a lightning indexer of 16 heads of 64 (64 is the narrowest llama.cpp rotates; with two heads a quarter of the ReLU scores were exactly 0, and which tied keys the top_k kept depended on their cells), layers with an indexer (0 and 2) and layers that share the last one's keys, optionally an MTP block --, and `tiny_model_spec::glm_loop(window)` GLM-5.4 (b13688, #35707, arch `glm-loop`): the same decoder whose layers 2 and 3 run twice, the second pass over the first one's kept keys and a sliding window of its own in one softmax, each pass gated by `loop_gate_0` / `loop_gate_1`. Each answers and restores its slot (GLM-5.4 from a context checkpoint of the slot file), one batch and `-ub 1` with both attention paths alike, two slots as each alone with a cache per sequence and a unified one (`expect_two_slots_alike_in_both_caches`, shared with NemoChonk, as `expect_the_indexer_keeps_the_top_k_keys`); GLM-5.2's MTP block drafts and leaves the answer as it is; the window of 4 against 128 bounds the second pass; with the first gate at exactly 1 and the second at 0 GLM-5.4 answers as the GLM-5.2 of the same weights, and every other gate otherwise; with the first gate closed, an indexer that keeps every key and a window that holds the prompt, the second pass sees every key twice, which a softmax weighs as once, and GLM-5.4 answers as GLM-5.2 again; six loops llama.cpp does not run are refused by name; the quantized file keeps the gates F32 (they are one row, which the quantizer skips anyway). Both are rows of `CApiEveryTensor`, `CApiWeightScales`, `CApiKvOffloadDir` and the trainer's refusals (GLM-5.2 for `MUL_MAT_ID`, GLM-5.4 because llama.cpp cannot save it). Red-checked over a mutated `glm-dsa.cpp`: the window unbounded, both passes on the first gate, the second pass reading another layer's kept keys, its softmax scale. Not held: which keys the second pass drops (it runs with every key in the equivalence), and no reference implementation of GLM-5.4 is held against it. **`CApiPlamo2`** (2026-12-24): `tiny_model_spec::plamo2()` writes PLaMo 2 in the converter's layout -- Mamba layers with a scalar decay per head (0 and 2) and an attention layer with one QKV matrix, the head counts per layer, 0 for the first as in the released models, and no `rope.dimension_count`. It answers and restores its hybrid state, one batch and `-ub 1` with both attention paths alike, two slots as each alone, and rotates the whole head unless the file names another width; red without b13689's #35789, where the load's warmup ended the process. A row of `CApiEveryTensor` and of the trainer's refusal (its one-matrix SwiGLU). A load the server refuses names its reason (`CApiLoadErrors.ALoadTheServerRefusesNamesItsReason`, `patches/0119`: a decision model with an unusable token, a projector that is no projector, a draft that is not there, and only its own thread's errors). The prompt cache on disk (b13372, coverage): `--cache-disk-max-size` removes the file used longest ago first and an oversized or a short prompt is not written (`CApiPromptCache.ThePromptCacheOnDiskStaysBelowItsSizeAndSkipsShortAndOversizedPrompts`); a prompt takes the half it shares with a saved one unless `--cache-disk-min-tokens` asks for more, another model leaves the files alone and takes none, and a cut file is removed (`CApiPromptCache.ThePromptCacheOnDiskGivesAPrefixAndLeavesTheFilesOfAnotherModelAlone`). `pool_groups` of an embeddings request (b13699, #34451) answers one pooled row per group of token or byte ranges, each held to the token rows of `--pooling none` for mean, cls and last pooling, a whole-text group to the plain embedding (`CApiBert.PoolGroupsAnswerOneRowPerGroupOfTokenRanges`; red without the engine's half, which answered one row for the text), a decoder with last pooling takes 64 pieces and refuses 65, and a text longer than the physical batch, whose one embedding it answers, and eleven requests that cannot be cut are the caller's fault on the engine and 400 on the attached server's route, which answers a good one with the same rows. A Pocket TTS text is split at the ideographic full stop when the vocabulary has a piece for it (nine frames for three chunks, three for one before b13701, #35380), and Phonon's `tts` template of the fetched tree speaks Japanese as the text with a space between its characters (`CApiPocketTtsText`). **`CApiPixtral`**: `write_tiny_pixtral_mmproj_gguf()` writes a Pixtral projector in Mistral Small 3.1's shape (RMS norms, 2D RoPE, a gated SiLU feed-forward, the 2 x 2 merger through an im2col, the `[IMG_BREAK]` row) or the original without a merger; a picture is its 16-pixel cells and a break after every row but the last, and red and blue are told apart. **`CApiMiniCpmVision`** (b13762, #35686): `write_tiny_minicpm_mmproj_gguf(prefix, tiny_minicpm_vision)` writes the vision projector of MiniCPM-o 5.5 and, under their own types, of MiniCPM-V 4.7 and 4.6 (a SigLIP encoder over tiles of 32 x 32, the ViT merger behind layer 0, a second merger, the rows of the tile separators; `downsample_mode` 16x or 4x), `tiny_model_spec::minicpm_o55()` the text model, a Qwen3.5 mixture of experts with `rope.section_order` zyxt. A picture is its overview, its tiles and their separators, the same count for the three types; MiniCPM-o 5.5 answers as MiniCPM-V 4.7 of the same weights bit for bit (a failed load before b13762; red with its tiles sent as separate chunks); each separator row changes the answers of exactly the pictures that have it (red with the line break's row replaced); and the section order turns the positions of a picture and leaves a text's bit for bit (red with the order ignored). A row of `CApiEveryProjectorTensor`. **`CApiVllmD3`** (b13707, #35240): `tiny_model_spec::vllm_d3()` writes vllm-sr's Decision 3.0 -- the generated Qwen3.5 without causal attention, the decision type and a short form of upstream's `systemone` template --, `write_tiny_qwen3vl_mmproj_gguf()` Qwen3-VL's vision encoder without a deepstack layer, as Qwen3.5 has it (also a row of `CApiEveryProjectorTensor`). A video of `/v1/systemone` through the stand-in decoder is at most 32 frames over its whole length and a 1280 x 720 frame is 576 x 320, while a plain Qwen3.5 with the same projector takes 100 frames at full size; images are read before videos whichever field names them, and a `video_url` part of a chat message is the same video (each red with its half of the change undone); another decision type refuses `videos` by name. **`CApiMiniMaxM3`** (2026-12-28): `tiny_model_spec::minimax_m3()` writes MiniMax M3 in the converter's layout -- two key heads for four query heads, half of each head rotated, a leading dense block, experts behind a sigmoid router with a selection bias and a shared expert, and an indexer that ranks blocks of four positions and keeps the two best and the current one; M3.1 has one in every layer. It answers and restores its slot, one batch (a mask) and `-ub 1` (the blocks gathered) answer alike, two slots with a cache per sequence answer as each alone (llama.cpp leaves the indexer out over a unified cache of several sequences), an indexer that keeps every block answers as the dense attention without flash attention, a file without `attention.indexer.types` answers as one with it (b13748, #36061; red reverted: "wrong number of tensors"), and the quantizer keeps the indexer F32; a row of `CApiEveryTensor`, `CApiWeightScales` and the trainer's refusal (`SWIGLU_OAI`). The other cases of the b13735-b13753 bump, each red with its change reverted: two conversations behind one long system prompt keep their states in the host-memory cache (`CApiPromptCache.TwoConversationsThatShareALongSystemPromptKeepTheirStates`, #35898), the text after a picture on a device reserves the compute buffers once per picture (`CApiVisionBatch.TheTextAfterAPictureOnADeviceReservesItsBuffersAgain`, #36083, counted in the log over a loopback RPC server), PLaMo 2's `ssm_out` stays F32 (#36123), a reranker with a ReLU head loads and scores with it (#35946, by the homogeneity of ReLU), and three `CApiTemplate` cases of the Jinja filters (dotted attributes, `capitalize` / `title` over a string of several parts, `float`; expectations from jinja2 3.1.6). **`CApiActType`** (b13733, #33975; Inkling 2 since b13743, #35361, whose ubatches of up to eight tokens stay in F32): `--act-type bf16` over a loopback RPC server, a device that is no CPU and serves kernels that take BF16, for Q8_0 copies of the generated llama, its mixture of experts, Inkling 2, Qwen3.5 and Qwen3.5 as a mixture of experts (`tiny_model_spec::qwen35moe`: `qwen35()` with the experts of `qwen3next()`; also a row of `CApiEveryTensor`, `CApiWeightScales` and the trainer's refusal, and `CApiQwen35.AMixtureOfExpertsAnswersRestoresItsSlotAndDrafts`, coverage): the load logs `act_type = bf16`, the probabilities are other than with F32 and within 0.05 of them, in one batch and with `-ub 1` (Inkling 2 with `-ub 1` is told `act_type = bf16 is not used` and answers as F32); and six loads that cannot use it (a layer on the CPU, F32 weights, another architecture, the KV cache on the CPU, a LoRA adapter) name the reason and answer bit for bit as F32. `CApi.ALeadingTopKSamplesAsOneBehindAnotherSampler` (b13735, #32458): a top-k of at most 128 at the head of the chain draws the tokens a chain with a logit bias of 0 in front of it draws, with the same probabilities, and a grammar whose tokens are outside the top k is still held. **`CApiMoeCache`** (b13758, #33248 and the cache before it): the MoE cache on a loopback RPC server, a device that is no CPU -- 16 experts of 384 KiB, a cache of 2 MiB and a host tier of 3 MiB, so both evict; the answers are those of the experts in host memory, also with half of the misses computed on the CPU, and the log counts those and the hits and misses of the tier (red with every upload read from the tier's first slot, and with the size not handed to the context); `--moe-cache-fit` picks a cache as large as the experts (6 MiB, 15 of the 16: one slot is a reserve) and no tier, keeps a given one, and its first request misses less than with `LLAMA_MOE_CACHE_WARMUP=0`; a tier without a cache is refused by name. `CApiPlamo2.AMambaOutputProjectionInAShorterTypeAnswersAsInF32` (b13755, #35798): `ssm_out` in BF16, F16 and Q8_0 answers as in F32, also with an input far beyond a half float and one of zeros (NaN with the scaling or its lower bound removed). A slot file of a model loaded with `--swa-full` holds every cell of the sliding-window cache, so a prompt that leaves the saved one before its last window reuses the shared start as it does without the file (`CApiSlotFiles.ASlotFileOfAFullSizeWindowCacheHoldsThePromptBeforeTheWindow`, b13791, #34469), and a Ministral 3 chat keeps a checkpoint at the start of its last user message (`CApiChatCheckpoints`, b13785, #35511; the conversation shared with `CApiVisionCheckpoints`); each red with its change reverted. **`CApiInkling2Loop`** (2026-12-29): `tiny_inkling2_spec::loop()` writes Inkling 2 with a loop (arch `inkling2_loop`) in the converter's layout -- seven layers in depth blocks of two, of which four run twice over the same weights, each pass from the input of the first one with KV rows and convolution states of its own, and four controllers per layer (Q, K, V, the experts) that forget a share of their input and add one of a message, a depth mix of the blocks the pass before left. It answers and restores its slot, one batch and `-ub 1` with both attention paths alike, two slots as each alone; with controllers that add nothing it answers as the plain Inkling 2 of the same weights bit for bit, whether the layers run twice or three times, and so does a varying loop of one pass, while either controller output alone gives another answer (red with a pass that starts from the output of the one before, with the depth blocks not reset, with the weights of another layer); a DSpark draft counts the layers as they run (eleven); nine loops llama.cpp does not run are refused by name; the quantized file keeps the loop's tensors F32. A row of `CApiEveryTensor` and of `CApiActType`, whose tolerance is a row's own now (the BF16 rounding adds up over the layers: 0.01 over three, 0.06 over eleven). And `CApiMiniMaxM3` refuses an indexer llama.cpp cannot run (`patches/0120`), and `CApiMiniCpmVision` answers a row and a column of nine tiles (coverage). A model whose GGUF names an alignment of its own (`tiny_model_spec::alignment`, a page here; `init_empty_gguf` makes a context that pads to it) answers as the one without, whole and as a gguf-split pair whose files both name it (what llama.cpp's converter writes since b13794, #36147), and quantized (`CApiShard.AModelWithAnAlignmentOfItsOwnLoadsWholeSplitAndQuantized`, `patches/0121`; the quantized file did not load before). **`CApiBitNet`** (b13795, #36177): `tiny_model_spec::bitnet(prefix, activation)` writes BitNet -- the llama decoder with a norm before the attention's output projection and one before the feed-forward's down projection, the output tied --, which answers over the cached prompt and from a restored slot, in one batch and with `-ub 1` with both attention paths (coverage), and gates its feed-forward with the file's activation: without `hidden_activation` as with `silu` bit for bit, `relu2` otherwise than SiLU and than `relu`, and the same with a gate matrix twice as large, which the sub-norm divides out (red with the graph's activation back at SiLU). A row of `CApiEveryTensor` and `CApiWeightScales`. An architecture llama.cpp cannot save (`llama_arch_supports_save`: BitNet, NemoChonk, GLM-5.4) is refused before it is trained (`CApiTrainer.AModelLlamaCppCannotSaveIsRefusedBeforeItIsTrained`; the BitNet was trained and then ended the process at the saver's assertion before). |
| `src/test/cpp/test_native_server_shutdown.cpp` | 3 | **The runnable guard for the shutdown-handler guard in `patches/0006`/`0007`.** Runs the real `llama_server()` in router mode over an empty `--models-dir` on an ephemeral loopback port (no model, no worker) and stops it the way `native_server.cpp` does. Pins a clean stop (exit code 0), that `llama_server_request_shutdown()` **after** the server returned is a no-op (the deterministic form of the CI `SIGSEGV` — it crashed every run before the fix), and that requests hammered from another thread while the server tears down are safe (5 rounds). Compiled on non-Android only, like `server.cpp` itself. |
| `src/test/cpp/test_native_server_cors.cpp` | 7 | **`--cors-origins` on the embedded server (upstream #32098, b12309)**, and without the UI (`--no-ui`) both service-worker paths, `sw.js` and since b12480 `service-worker.js` (#32463), answering an uncached worker that unregisters itself. And the MCP CORS proxy (b12580, #32633): a loopback HTTP server stands in for an MCP server and counts its requests -- `/cors-proxy` is 403 without `--ui-mcp-proxy`, 400 "host is not a public address" with it (the local server not reached), and its answer with `--ui-mcp-proxy-allow-private-urls`. The real `llama_server()` in router mode on a loopback port, asked with cpp-httplib's client: with a list of origins, the client's own `Host`, `localhost`, the host of an allowed origin and the allowed `Origin` are served, while a foreign `Host` (DNS rebinding), a foreign `Origin`, the same origin under another scheme and `Sec-Fetch-Site: cross-site` are `403 permission_error`; with `localhost`, the server's own origin is served without a header and another port of the machine or a foreign origin refused (b12387; until then every local origin, reflected); without the option everything is served (upstream's default `*` with credentials names the origin that asked). It is what a `NativeServer` started with the option does, and the last case fails should upstream change the default. `OriginGuardTest` / `OpenAiCompatServerOriginTest` hold the same rules for the Java server. Non-Android only, like `server.cpp`. Since b12963 (#33602) a list of origins is answered with the origin that asked and `Vary: Origin` (the whole comma-separated list before, which browsers refuse), no header without an `Origin`; `*` without credentials stays `*`. |
| `src/test/cpp/test_gallocr_leafs.cpp` | 7 | **The runnable guard for `patches/0020`.** Two graphs with the same two nodes in the same order (`n1 = add(x, x)`, `n2 = mul(w, n1)`) and only the leafs moved: one expands `n1` before `n2` and meets the input first, the other expands only `n2`, whose first source is the weight -- the shape of the llama.cpp case, where every node and node source still matches its slot, so the old check passed it. Reserved with the first, the second must get an allocation for the input inside the allocator's buffer and compute the right product on it. No model, every platform. **Verified both ways:** with the fix removed from the source tree the test dies with SIGSEGV (rc 139); a first version that swapped the operands of one `add` passed without the fix, because a swapped *node source* was already caught -- a guard has to move only the leafs. The second (G2): two inputs of the same size that swap places, `n1 = neg(a)` computed in `a`'s place and `b` read after it -- with the size check alone `b` shared its memory with `n1` (6 instead of -24). Three more (`GallocrViewParents`, b13083, #34030): an op over a reshaped parent is computed in the parent's place (red before: the branch for a view parent was dead), and -- coverage -- a view at an offset and a parent read through a second view are not overwritten (the first red with the offset condition removed). And `GallocrGlu` (b13668, #34944): a split gated linear unit is computed in the place of its gate, of its other input when the gate is read later, and of neither when both are, with REGLU, SWIGLU and GEGLU held to their rules (red at b13666, where it always got a place of its own). And `GallocrZeroSize` (b13411, #34898; upstream's `test_free_zero_size` with sizes for the CPU buffer type's alignment): freeing a tensor of no elements inside a free block leaves the block whole, so a later tensor fits the freed space (red with the change reverted), and the graph computes the right mean. |
| `src/test/cpp/test_lora_cache.cpp` | 19 | **The runnable guard for `patches/0021` and for upstream's cache checks behind it (#30367, b12416; #32434, b12498).** Writes a random llama model (the shared `tiny_llama_gguf.hpp`, also used by `test_c_api.cpp`) and a random LoRA adapter on K, V and the FFN output of every layer, loads them with one slot and `--cache-ram 0`, and answers the same prompt greedily. After `jllama_set_lora_adapters` (scale 1 -> 0 and back) and after a request with its own adapters, the warm slot must answer exactly like an emptied one. One case guards the others against passing vacuously: the adapter changes the answer, and a repeated request reuses the cache (`timings.cache_n > 0`; not `tokens_cached`, which counts every token the slot holds and is positive after any request). After each adapter change the next request must take nothing from the cache (`timings.cache_n == 0`), so those three cases are red without the patch whether or not the random model happens to answer differently. **Verified both ways:** without the patch 3 of 4 red (the warm slot answered from the old scales), with it 4 of 4 green in three runs; no model, every platform. A second fixture (`LoraCacheFreshSlot`: two slots, `--slot-save-path`) saves slot 0 (by its file name inside that directory) after a request and restores it into the never-used slot 1, whose request must take all of the prompt but at most two tokens from it and answer like slot 0 -- red before the patch (`Expected: (prompt_n) <= (2), actual: 77 vs 2`, again at b12498 until the patch set `prompt.lora` in the restore), green with it (F240). A third (`LoraCacheHostMemory`: one slot, `--cache-ram 64`) holds the host-memory cache's half of #32434: after a change of the scale the slot's state goes to the cache and is not taken back, and after the change back the state of the first scale comes back from it (`cache_n > 0`, at most two prompt tokens evaluated) -- red at b12497, where the cache kept no adapters. A fourth case restores a state saved at scale 1 after the scale was set to 0, which may not be reused (`cache_n` 0), and a copy of the file under another name, which carries the same config and is (since the config is a section of the file, 2026-11-19; the save and the restore report the whole file's bytes) -- red when the restore was labelled with the adapters at the time of the restore, and the copy red against the map-by-path form; a section cut by two bytes refuses the restore and leaves the slot empty. `LoraCacheFiles` (no fixture: three models one after the other on one slot directory) restores a file into the model loaded again, which keeps it (red against the map-by-path form, where the next process counted every file as computed under none); a model without the adapter refuses it naming the adapter's path and keeps a state saved at scale 0; a file that model saves has no `SLRA` section, and the model with the adapter clears it at its first task. One file carries all three sections behind the state -- the generator's sliding-window model's checkpoints, a draft model's state and the config -- under a directory and a file name outside ASCII: it restores whole and answers what the cached prompt answered, and a copy with one section damaged (a magic, a version, a length past the end of the file, a byte of the adapter's path) is refused and leaves the slot empty (`ASlotFileWithCheckpointsADraftStateAndAConfigRoundTripsAndRefusesADamagedSection`; a coverage case, green when written; its non-ASCII half reaches the section's `u8path` only on a Windows job). And `jllama_set_lora_adapters` answers upstream's `{"success": true}` and gives an adapter the array does not name scale 0; and with two slots holding the same prompt at scale 1 and at scale 0, a request that names no slot goes to the slot of its own config and reuses its cache (b12498's scheduler skips a slot the task would clear; red with that check removed from `server-slot-sched.cpp`). |
| `src/test/cpp/test_engine_tuning.cpp` | 2 | **What `jllama_configure` set holds after the idle sleep.** Loads the random model with `--sleep-idle-seconds 1`, configures one thread and a slot similarity of 0.25, and reads the context's threads and the scheduler's similarity after two sleeps -- the first woken through the queue as an HTTP route of an attached server wakes it, the second through the engine. The wake built the context from the load's values; until 2026-12-06 the engine applied the configured ones again only in `wake_server`, i.e. at the next engine call and from the caller's thread, so a wake through HTTP kept the load's (TODO P5, red before). A sleep callback the load registers before `server_routes` (callbacks run in reverse order at a wake, so it runs last, after the reload, on the inference thread) applies them now, by the values and not by the context's address -- the first form compared pointers, and a rebuilt context allocated where the freed one was kept the load's values. A file of its own because it needs the engine's headers (`jllama_context.hpp`), whose `json` is the server's. And the guard of `patches/0106`: with the inference thread held before its loop (`set_worker_start_hook_for_testing`), `jllama_configure` waits and the context keeps its thread counts and similarity until the loop applies them (red before: the call set them at once from the caller's thread). |
| `src/test/cpp/test_moe_repack.cpp` | 3 | **The runnable guard for `patches/0022`.** `MUL_MAT_ID` over weights in the `CPU_REPACK` buffer -- MXFP4, Q4_0, IQ4_NL, Q4_K, Q8_0, Q2_K, Q5_K and Q6_K, random, quantized with `ggml_quantize_chunk` -- against ggml's generic `MUL_MAT_ID` over the same bytes in plain memory (independent code, the same activation quantization), for both settings of the switch on 1, 3 and 4 threads (3 does not divide the 9 column blocks, 1 leaves a unit past the last column). Routings: experts with 0, 1, 3, 4, 15 and 17 tokens (the gemv rest alone, one gemm group, a full 16-row group plus a rest), the same with one slot of -1 (its row stays zero), a single token, and tokens that name one expert in two or three of their slots (duplicate expert ids, which ggml documents as supported on every backend since b12557, #32505: one token twice in a gemm group; with one input row per token the two slots' products are equal), and more rows for an expert than there are tokens next to an expert with rows and for the last expert (`duplicates_beyond_one_row_per_token`, the guard of TODO G1: red before 0022 sized the row map at `n_ids*ne12` rows), and experts of 16, 20 and 36 rows over rows of three super-blocks (`large_groups`, K = 768: full 16-row gemm groups with and without a group of four after them, TODO G4); each with one input row per token (gate/up) and one per slot (down): 96 instances. A type the running CPU does not repack is skipped, not passed (Q8_0, Q5_K and Q6_K are repacked on ARM only and Q2_K with AVX-512 only, so 40 skip on the AVX2 baseline of x86) -- which is why `test-cpp-linux-aarch64` builds with `GGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16`: on plain ARMv8 nothing was repacked until b12711 (#32142), which repacks Q4_0 and Q8_0 for an AArch64 core without dotprod; measured under qemu-aarch64 as a Cortex-A53 with a cross-built ggml (`-DGGML_CPU_ARM_ARCH=armv8-a`): every type case skipped at b12710, the 8 Q4_0 and 8 Q8_0 cases run and pass at b12711, and a wrong shift in the new nibble unpack or a wrong activation in the new Q8_0 gemv fails them. Since b13018 (#31736) Q5_K's gemv has an SVE kernel for a 256-bit vector length with i8mm, which no CI runner has: measured under qemu-aarch64 (`-cpu max,sve-default-vector-length=32`, ggml cross-built with `-DGGML_CPU_ARM_ARCH=armv8.6-a+dotprod+fp16+sve+i8mm`), the 8 Q5_K cases pass, and a wrong shift of the high-bit sums in the new kernel fails them at 256 bits and not at 128 (the NEON code); a wrong scale in the repacking of Q6_K (qemu) or Q2_K (an AVX-512 build) fails theirs. The second test resolves the switch through the CPU backend's `get_proc_address`, as libjllama does, and round-trips it, so a bump that drops the patch reds this file. The third starts the binary again per spelling (threadsafe death tests) and holds `GGML_CPU_REPACK_MMID_BATCHED`: `0`, `false`, `off`, `no` in any case turn the switch off, `1`, `true`, `on`, `yes` leave it on (only `0` did before 2026-11-30). |
| `src/test/cpp/test_scaled_matmul.cpp` | 3 | **NVFP4 and FP8 E4M3 matmuls with a weight scale (b12818, #28898), held to the format rather than to another file of the same weights.** The weights are decoded by a decoder of the file's own, written from the layout llama.cpp's converter writes (`conversion/inkling2.py`, `_repack_nvfp4_rows`: four UE4M3 scales per 64 values, then per 16 values 8 bytes, low nibble value j, high nibble value 8 + j; FP8 E4M3 as OCP defines it), which ggml's `to_float` has to match bit for bit, each value within the format's rounding of the one quantized; `MUL_MAT` with a scale of one value or one per channel and `MUL_MAT_ID` with one value, one per expert or one per channel of each expert (every expert, one twice in a token, a slot of -1, a row per token and per slot, 1 and 3 threads) are held to a double-precision product of the decoded weights, the activations and the scales -- the activations multiples of 2^-7 with a peak of 127 * 2^-7 per 32 values, which Q8_0 holds exactly. Two instances each (`nvfp4`, `f8_e4m3`). **Why:** `CApiInkling2`'s NVFP4 case compares a file with its scales against one with them folded in, which a factor both share cannot change: a halved UE4M3 scale (in `ggml_ue4m3_to_fp32`, so in the decode and the dot product alike) left it and `CApiFp8Weights` green and reds this file, as do a factor in the NVFP4 or the FP8 dot product, a reversed expert index, a dropped expert scale and a dropped channel scale (each measured). |
| `src/test/cpp/test_wkv7.cpp` | 1 | **The runnable guard for `patches/0092`.** RWKV7's WKV op (`ggml_rwkv_wkv7`) against the rule it computes -- per sequence, token and head, `sa = a . state[i]`, `state[i][j] = state[i][j] w_j + k_j v_i + sa b_j`, `out_i = state[i] . r` -- in double, and the last state of every sequence after the output; heads of 8, 24, 40 and 64, one sequence and two (6 instances), and a guard tensor after the output that nothing may write. 8, 24 and 40 red without the patch on an AVX2 host (the SIMD path had no rest), 64 green either way. |
| `src/test/cpp/test_flash_attn.cpp` | 2 | **The CPU's flash attention accumulates V in F32** (b12309, upstream #29810). Every key scores the same, so sixteen F16 values of 40000 enter the sum with weight 1 -- 640000, beyond F16's 65504 -- and the output must be their mean; one query row over 16 keys (the kernel that walks the keys), one over 512 keys (`use_split_kv_path`: the keys split between the threads and the partial sums combined) and 64 rows (the tiled kernel), each on 1 and 4 threads: 6 instances. Coverage: the F16 accumulator is gone at this tag; with the accumulator rounded through F16 after every key they are red (inf), the 512-key ones also with the combined partial sums rounded through F16 (a one-row case over 16 keys never reached that path). Since b13355 (#33664) the tiled kernel takes quantized and asymmetric K/V: `FlashAttnQuantizedKv` (Q8_0/Q8_0 and Q4_0/Q4_0 on 1 and 4 threads, F16/Q8_0, Q8_0/F16; 64 query rows, 80 keys, a causal mask) holds the output to a double-precision attention over the dequantized K and V to 1e-5 -- the tiled kernel is 2e-7 off, the one-row kernel those types took before 7e-4 with a quantized K (measured at 63 rows); 6 instances. |
| `src/test/cpp/test_soft_max.cpp` | 1 | **The CPU's softmax against its rule** (b13695, upstream #26468: copy, scale and mask in one pass into the output, three passes over a work buffer before). Rows of 1 to 259 values, without a mask, with an F32 and an F16 one that masks values out with -inf, with ALiBi's slope per head, out of place and in place, on 1 and 3 threads (7 instances), each value within 2e-6 of exp(a * scale + slope * mask) normalised in double. Coverage of the new kernel. |
| `src/test/cpp/test_dsv4_hc.cpp` | 1 | **DeepSeek-V4's hyper-connection ops on the CPU, F32 and BF16** (b13144, upstream #34062): `hc_pre`, `hc_pre_gated` and `hc_post` with and without `comb`, on 1 and 4 threads (8 instances): the F32 result against the rule of `ggml.h` in double, the BF16 result over the same values (all representable in BF16) equal to the F32 result rounded to BF16, of type BF16. Until b13143 a BF16 input was a `GGML_ASSERT` at graph construction (red with the change reverted). ZONOS3's routed residuals reach the F32 `hc_pre` through a model; the gated `hc_pre` and `hc_post` have no other caller here. |
| `src/test/cpp/test_conv_2d_dw.cpp` | 1 | **The direct depthwise 2D convolution on the CPU over F16 and BF16 kernels** (b13154, upstream #34164: Qwen4 Exp's per-layer-embedding conv takes it with a BF16 kernel). `ggml_conv_2d_dw_direct` with a 4x1 kernel, dilation 3 and one-row images -- the PLE conv's shape --, in the WHCN layout and with the channels innermost (CWHN, the kernel laid out the same way, as the CPU's kernel requires): every kernel value is representable in all three types, so the F16 and BF16 results must equal the F32 one, which is held to the rule in double (4 instances). Until b13153 the CPU device did not claim the op for a BF16 kernel and the compute asserted (red with the change reverted: "the CPU claims the op for a bf16 kernel"). No generator writes qwen4exp. |
| `src/test/cpp/test_pad_circular.cpp` | 1 | **Circular padding on the CPU when a padding is wider than its dimension** (b13314, upstream #33624). `ggml_pad_ext_circular` over a 3x2x2 tensor with paddings of 5/4, 3/2 and 3/0 -- every one but the last wider than its dimension, upstream's own test-backend-ops cases -- on 1 and 3 threads, against the torus rule with the non-negative remainder. Until b13313 `ggml_wrap_around` computed `(coord + size) % size`, which stays negative below `-size` and read before the source (red with the change reverted). No generator's model pads circularly. |
| `src/test/cpp/test_graph_plan.cpp` | 1 | **The CPU's graph plan counts only the nodes it computes** (b13410, upstream #34957). `ggml_build_forward_select` builds every branch into a graph and marks the selected one to be computed; a graph whose unselected branch is a Q8_0 matmul (whose quantized activations need a work buffer) and whose selected branch a scale gets the work buffer and thread count of the scale alone, and with the matmul selected a larger buffer. Red with the change reverted (the unselected matmul sized the buffer and woke four threads). The compute flag sits on the tensors, so each graph is planned before the next is built. |
| `src/test/cpp/test_cross_entropy_loss.cpp` | 1 | **The CPU's cross-entropy loss reads its rows through every stride** (b13417, upstream #34591). The logits a permuted view of a [5, 2, 3] tensor, the labels a plain [5, 3, 2] one, every label row a distribution of its own: the loss equals a double-precision mean of -sum(labels * log softmax(logits)) over the right pairs of rows. Until b13416 the kernel read row i at i * nb[1] (red with the change reverted). The trainer's graphs reach the op with contiguous sources only. |
| `src/test/cpp/test_kv_rows_order.cpp` | 1 | **Flash attention reads a sequence's KV cells in the order of their positions** (b13445, upstream #32358). Over llama.h, the generator's llama model with a unified cache of 256 cells and flash attention (KV rows on the CPU): sequence 0 in cells 0-99, sequence 1 in 100-239; sequence 1 removed, sequence 2's first 16 tokens in cells 100-115 (a removal moves the search to the lowest free cell), sequence 0 removed, its next 24 tokens in cells 0-23. Its next-token logits equal, bit for bit, those of the same two decodes in a fresh context; with the change reverted 224 of 256 differed (the attention summed in cell order). The server's prompt sharing (the same commit) copies a donor's cells and relies on the order. |
| `src/test/cpp/test_user_config.cpp` | 1 | **The tests stay off the developer's llama.cpp configuration.** Every argv parse applies the user's `config.ini` before the argv, so a key there (an `alias`, a `ctx-size`) changed what every test loads. A googletest environment of this file points `XDG_CONFIG_HOME`, `APPDATA` and `LLAMA_HOME` at a directory nobody creates before the first test, through ctest and for the binary run alone, and the test checks that llama.cpp resolves its config and data directories below it and that no test created it. The root pom does the same for surefire (`environmentVariables`, held by `UserConfigIsolationTest`), the CMake `ENVIRONMENT` for `c_abi`; PIT reads none of it, and the system's file (`/etc/llama`) stays. |
| `src/test/cpp/test_kv_shift.cpp` | 1 | **A shift of the KV cache only turns the cached keys** (b13789, upstream #36012). A key carries RoPE's magnitude factor -- YaRN's mscale, `rope.scaling.attn_factor` -- from its first rotation, and until b13788 every shift (`llama_memory_seq_add`: `--context-shift`, `--cache-reuse`) applied it again. The generator's llama decoder with one layer, whose keys depend on their token and position alone: three times seven tokens are removed from the front, the rest moved there and a token decoded, and its logits equal those of the same tokens in a fresh context; 6 instances (no factor as the control, an attention factor, YaRN, both, with F32 keys, 3e-6 apart, and two with Q8_0 keys, 0.06). With the change reverted 0.17 to 1.6 apart, the control unchanged. |
| `src/test/cpp/test_gelu_erf.cpp` | 1 | **The exact GELU on the CPU in its negative tail** (b13525, upstream #35117). GELU_ERF and GEGLU_ERF (gate 1) at x from -1 to -12, held to `0.5 x erfc(-x / sqrt 2)` in double to a relative 1e-3: below -5.5 `1 + erff` cancelled to 0, which the CPU replaced by `erfcf` there (red with the old expression). Above -5.5 the old expression stays, a few percent off at -5. |

**Current total: 1590 tests** (`TEST`/`TEST_F`/`TEST_P`/`TYPED_TEST` definitions; ctest counts 1854 cases on Linux -- `configure_checks` (the checks of `llama/cmake/` over fixture trees,
`src/test/cmake/test-configure-checks.cmake`) among them --, because the parameterized `CApiVocabOnly` case expands to 24 instances, `CApiEveryTensor` to 37, `CApiEveryProjectorTensor` to 10, `CApiEverySpeechTensor` to 19, `CApiFishCodec` to 12, `CApiPreTokenizerSplits` to 16, `CApiReasoningEffortCaps` to 4, `KvShift` to 6, `CApiZeroDivisor` to 2, `Utf8Input` to 14, `MoeRepack` to 96, `Wkv7` to 6, `FlashAttnAccumulation` to 6, `FlashAttnQuantizedKv` to 6, `SoftMax` to 7, `Dsv4Hc` to 8, `Conv2dDw` to 4 and the three of
`ScaledWeights` and the six typed tests of `PrimitiveArrayConversion` to two each; one of them is disabled on purpose,
`CApi.DISABLED_FinetuneTrainsEveryWeightIncludingTheTokenEmbedding`, which ctest lists as "Not Run
(Disabled)", and the five address-space-limit cases of `CApiTrainer` --
`ATrainingStepThatDoesNotFitInMemoryFailsTheRun`, `AnOptimizerStateThatDoesNotFitInMemoryFailsTheRun`,
`ATrainingGraphOrContextThatDoesNotFitInMemoryFailsTheRunByName`,
`StaticGraphsWhoseBuffersDoNotFitAreRefusedByGgmlOptAlloc` and
`ACpuWorkBufferThatCannotBeAllocatedIsNotFreedTwice` -- are compiled on Linux and Windows (`RLIMIT_AS` there, a
Job Object's limit on the committed memory of the death-test child here, since 2026-12-08, TODO WN5), and
`CApiQwen3TtsClone.AVideoAsTheSpeakerReferenceIsRefusedAndLeavesNoDecoderRunning` on Linux only; the file-size-limit cases
`CApi.ATrainedModelTheFileSystemCutsShortFailsTheRunAndKeepsTheOldFile`, `CApi.AQuantizationTheFileSystemCutsShortNamesTheOutputAndKeepsTheOldFile`, `CApiImatrix.AMatrixTheFileSystemCutsShortKeepsTheOldFile`, `CApiSlotFiles.ASlotSaveTheFileSystemCutsShortKeepsTheFileThatWasThere` and the symbolic-link case
`CApi.AQuantizationWritesThroughASymbolicLinkAndKeepsTheModeOfTheFileItReplaces` on every POSIX platform, as are `CApiRpc.AnRpcServerThatNeverAnswersFailsTheLoadInTimeAndHoldsNoOtherLoad` and the two stop cases of `patches/0058`, `CApiServer.AStopDoesNotWaitForAClientThatSentHalfAHeader` and `CApiServer.AStopOfAServerBehindTlsDoesNotWaitForAClientThatSentHalfABody`; `CApiConsole.ALoadLeavesTheConsoleCodePagesAsTheyWere` is compiled on Windows only).

#### Upstream source location (in CMake build tree)

llama.cpp is fetched via CMake FetchContent, pinned to `JLLAMA_GIT_TAG b13795`.

**GoogleTest** is a separate `BUILD_TESTING`-only FetchContent (the v1.18.0 release archive, `URL` +
`URL_HASH`; a git clone of it failed on the macOS runners in two runs in a row on 2026-12-05), used solely
by the `jllama_test` C++ unit-test binary — not by the shipped library, and not coupled to the
llama.cpp pin or the bundled nlohmann/json. There is **no constraint behind the exact tag**; it
is just the latest stable at the time it was last touched. Bump it from time to time (nothing
auto-tracks it), pairing the bump with a green `C++ Tests` CI run.

```
build/_deps/llama.cpp-src/tools/server/   ← server-task.h, server-common.h, etc.
build/_deps/llama.cpp-src/include/        ← llama.h, llama-cpp.h
build/_deps/llama.cpp-src/common/         ← common.h, chat.h, arg.h, etc.
```

When reading a `to_json()` implementation to write tests against it, read from:
`build/_deps/llama.cpp-src/tools/server/server-task.cpp`

#### Mock JNI pattern used in test_jni_helpers.cpp

```cpp
// Zero-fill the interface so all unpatched fn pointers are nullptr
JNINativeInterface_ iface = {};
// Patch only the stubs this test needs, e.g.:
iface.GetLongField  = [](JNIEnv*, jobject, jfieldID) -> jlong { return some_handle; };
iface.ThrowNew      = [](JNIEnv*, jclass, const char*) -> jint { return 0; };
// Wire up the env
JNIEnv_ fake_env = {};
fake_env.functions = &iface;
JNIEnv *env = &fake_env;
```

Any stub that is called but not patched will crash (null function pointer) — deliberately,
so missing stubs are caught immediately rather than silently.

#### How to add a new C++ test

1. Open the appropriate `src/test/cpp/test_*.cpp`:
   - Pure JSON transform → `test_json_helpers.cpp`
   - JNI helper → `test_jni_helpers.cpp`
   - Upstream result type `to_json()` → `test_server.cpp`
   - `utils.hpp` function or upstream utility → `test_utils.cpp`
   - A function one of the local `patches/` adds to llama.cpp → its own file, e.g.
     `test_prefetch.cpp` for `0017`. Give every patch that introduces a callable a
     guard here: upstream tests carried by a patch are **not** compiled (a FetchContent
     subproject sets `LLAMA_BUILD_TESTS=OFF`), so this is the only place a dropped patch
     reds CI on every platform instead of on whichever job happens to hit it.
2. Add a `TEST(SuiteName, TestName) { ... }` block using GoogleTest macros. A test that writes a file writes it below
   `jllama_test::test_temp_directory()` (`test_temp_dir.hpp`), never below
   `std::filesystem::temp_directory_path()`: the tests hand narrow strings to APIs that read UTF-8, and on
   Windows the narrow string of a `%TEMP%` outside ASCII is the code page's (TODO WN6; the Windows x86-64 C++
   job runs under such a `%TEMP%`). Nor below googletest's `TempDir()`, which is `%TEMP%` too:
   `CApiNonAsciiPaths.NoTestTakesItsDirectoryFromTheEnvironment` reads every test source and fails on either call
   (a deliberate one carries the marker `jllama-env-temp` on its line).
3. Rebuild: `cmake --build build --config Release -j$(nproc)`
4. Run: `ctest --test-dir build --output-on-failure`
5. Commit with message summarising coverage added and new test total.

#### Finding untested code paths

```bash
# List all functions defined in a header
grep -n "^inline\|^static\|^\[\[nodiscard\]\]" src/main/cpp/utils.hpp

# Check which functions already have tests
grep -n "function_name" src/test/cpp/*.cpp

# Find all fields in an upstream to_json() method
grep -n "\"field_name\"" build/_deps/llama.cpp-src/tools/server/server-task.cpp

# Check which JSON fields Java actually reads (important: must test these)
grep -rn "field_name" src/main/java/net/ladenthin/llama/
```

#### Testing complex scenarios — methodology

Simple tests verify individual field values on a default-constructed struct.
Complex tests verify **control flow**: switch dispatchers, cross-cutting flags, and
multi-step parameter pipelines.  The same build/run/commit loop applies.

**1. Dispatcher (switch) coverage**

Every `to_json()` that is a switch on `res_type` has one test per arm:

```cpp
// Pattern: set is_updated=true, set res_type, call to_json(), check the
// distinguishing field that differs between arms.
server_task_result_cmpl_final f;
f.is_updated = true;
f.stream     = false;
f.res_type   = TASK_RESPONSE_TYPE_OAI_CMPL;
// ... set required fields ...
const json j = f.to_json();
EXPECT_EQ(j.at("object").get<std::string>(), "text_completion");
```

The same pattern handles the `stream` flag fork inside `OAI_CHAT`:
`stream=false` → single object with `"object":"chat.completion"`;
`stream=true`  → JSON array of chunks with `"object":"chat.completion.chunk"`.

**2. Cross-cutting flag interaction**

Some flags (verbose, include_usage, timings.prompt_n) cut across multiple formatters.
Test each flag in one formatter only — they share the same code path:

```cpp
// verbose=true must add __verbose to the first chunk/top-level object
f.verbose = true;
EXPECT_TRUE(j.contains("__verbose"));

// timings absent when prompt_n < 0 (default), present when >= 0
f.timings.prompt_n = 5;
EXPECT_TRUE(j.contains("timings"));
```

**3. Parameter parsing (`eval_llama_cmpl_schema`) without a model**

`server_schema::eval_llama_cmpl_schema(vocab, params_base, logit_bias_eog, data)`
can be called with `nullptr` vocab **if the JSON does not trigger grammar/preserved_tokens
tokenisation** (those are the only vocab-dependent paths).  This lets us test the full
parsing pipeline including error throws.  **It takes four arguments** — the `n_ctx_slot`
parameter was dropped at b10275; a five-argument call has not compiled since.  `test_server.cpp`
wraps it in a `parse_params` helper, which is the form to copy:

```cpp
namespace {
task_params parse_params(const json &data) {
    common_params params_base;
    std::vector<llama_logit_bias> no_bias;
    return server_schema::eval_llama_cmpl_schema(nullptr, params_base, no_bias, data);
}
} // namespace

// test: a value inside the hard limits round-trips
EXPECT_EQ(parse_params({{"sse_ping_interval", 5}}).sse_ping_interval, 5);

// test: out-of-range and malformed values throw std::invalid_argument
EXPECT_THROW(parse_params({{"repeat_last_n", -1}}), std::invalid_argument);
EXPECT_THROW(parse_params({{"dry_sequence_breakers", json::array()}}), std::invalid_argument);
```

Note what the second line pins: `repeat_last_n` and `dry_penalty_last_n` carry
`set_hard_limits(0, INT32_MAX)` since **b10273**, so `-1` is simply out of range.  It does
**not** expand to the slot context size any more — an older version of this section said it did.

**4. Array-returning formatters**

Some methods (e.g. `to_json_oaicompat_chat_stream()`) return a JSON array of event objects,
not a single object.  Check with `is_array()` first, then iterate or index:

```cpp
const json j = f.to_json_oaicompat_chat_stream();
ASSERT_TRUE(j.is_array());
ASSERT_GE(j.size(), 1u);
// Last chunk always has a non-null finish_reason
EXPECT_FALSE(j.back().at("choices")[0].at("finish_reason").is_null());
```

**5. `response_fields` projection**

`to_json_non_oaicompat()` supports a projection list via `response_fields`.
When non-empty, only those dot-separated paths survive:

```cpp
f.response_fields = {"content", "tokens_predicted"};
const json j = f.to_json_non_oaicompat();
EXPECT_TRUE(j.contains("content"));
EXPECT_FALSE(j.contains("stop_type"));  // filtered out
```

## Key Constraints

- **Java 8+** runtime required. Built with JDK 25 targeting bytecode 1.8 for broad compatibility.
- Native memory allocated by llama.cpp is not GC-managed — always use `LlamaModel` in try-with-resources or call `close()` explicitly.
- The upstream server library is compiled in as it is; changes to llama.cpp go through `llama/patches/` (see "Local llama.cpp source patches"), never into a copy of its sources.
- Platform-specific native libraries must be pre-built and placed under `src/main/natives/` before packaging for distribution (CI does this; see "Natives jars").

## Javadoc Conventions

See [`../workspace/policies/javadoc-conventions.md`](../workspace/policies/javadoc-conventions.md).

## Java 8 bytecode floor — what may ship

This artifact targets **Java 8** (`release 8`), so **every class a consumer's JVM can load must be
class-file major 52 or lower**. Two entries in `llama/pom.xml` exist only for that, and both are
easy to undo by accident:

- **`slf4j-simple`, not logback, is the shipped SLF4J binding.** Every logback release from 1.4.0 on
  is Java 11 bytecode, so `LogbackServiceProvider` cannot load on Java 8 — SLF4J's `ServiceLoader`
  finds it at startup and the JVM throws `UnsupportedClassVersionError`. The Java 8 line (1.3.x) is
  end-of-life (last release 1.3.16, 2025-10-29) and every logback CVE disclosed since has been fixed
  only in 1.5.x/1.6.x with no backport, so it is not an option either. `slf4j-simple` is six classes
  from the same release train as `slf4j-api`, with no configuration or socket layer for a CVE to
  live in. Configure it with a classpath `simplelogger.properties` or `-Dorg.slf4j.simpleLogger.*`.
- **`checker-qual` is `provided` scope, not a pinned old version.** Its annotations are major 55
  from 4.0.0 on and `@Retention(RUNTIME)`, so anything reflecting over an annotated element (Jackson
  does) loads them and a Java 8 JVM throws `UnsupportedClassVersionError`. **Pinning the shipped copy
  to the last Java 8 line (3.55.1) does not work** — that was shipped in #411 and broke `main`
  outright: the Nullness Checker resolves its own qualifiers through javac's symbol table, i.e. the
  *compile classpath*, so a 3.x checker-qual under the 4.x processor fails every build with
  `Could not load type: org.checkerframework.framework.qual.DoesNotUnrefineReceiver`. Processor and
  qualifiers must share a major version. `provided` satisfies both constraints: 4.x (`checker.version`) on the compile
  classpath where the checker needs it, and excluded from consumers' graph (and from a consumer's
  own `jar-with-dependencies`, which takes scope `runtime`), so no checker-qual class of any version
  ships.
  `<optional>true</optional>` would not have been enough on its own — that descriptor filters on
  scope only. Safe because no source imports `org.checkerframework` — but the **class files do
  reference it**: the Nullness Checker writes its qualifiers (`@NonNull`, `@UnknownKeyFor`,
  `@Initialized`, `@Pure`, `@SideEffectFree`, …) into the classes it checks, 133 of the core's 146
  (measured on the 6.0.0-SNAPSHOT jar). Harmless where checker-qual is absent: a JVM or ART that
  reflects over an annotated element skips an annotation type it cannot resolve. R8 does not skip it —
  it reports the missing class — hence `-dontwarn org.checkerframework.**` in the AAR's consumer rules.

**The gate: the `java/verify-bytecode` action of [bernardladenthin/actions](https://github.com/bernardladenthin/actions)** (its `verify-bytecode-version.sh`).
It opens every `.class` in every jar it is given and fails on any whose class-file major version
exceeds `max-major`:

```yaml
- uses: bernardladenthin/actions/java/verify-bytecode@<commit> # v1.x.y
  with:
    max-major: "52"
    paths: |          # jars or directories, one per line
      llama/target
    allow: |          # optional: '<jar-basename>:<entry-path>' globs to tolerate
```

Paths may be jars or directories (searched recursively for `*.jar`), so one invocation covers a whole
artifact set — here the classes jar and all 23 natives jars, then each smoke set. `module-info.class`
and `META-INF/versions/**` are skipped unconditionally: a classpath JVM never loads either, which is
why a `release 9` `module-info` is fine. `allow` takes globs matched against
`<jar-basename>:<entry-path>` for anything else that must be tolerated. Exit codes: 0 clean,
1 violations, **2 nothing to scan** (an empty input is a failure, never a pass — the first version of
this check reported a clean pass over a directory a failed build had left empty).

It runs twice: in the `package` job over `llama/target` (every jar, as early as they exist), and
again in the two Linux rows of `smoke-natives` over the downloaded smoke set — the jars plus the
runtime dependencies a consumer resolves with them, i.e. the classpath users actually get.

**Surefire AND PIT both exclude `org.slf4j:slf4j-simple` from the test classpath**
(`classpathDependencyExcludes` in each). Runtime scope is on the test classpath too, and LogCaptor
(test scope) requires logback specifically — with both providers present SLF4J's `ServiceLoader`
picks one arbitrarily and the LogCaptor assertions fail. The exclusions leave logback the sole
provider in tests and do not touch the artifact: the jar's pom still names slf4j-simple at runtime scope.

**The PIT half is not redundant, and forgetting it is a trap worth naming.** `spotbugs:check` and
`spotless:check` bind to `verify`, so `mvn test` misses them — a different trap. This one is
sharper: **PIT builds its own classpath and never reads Surefire's configuration**, so a
Surefire-only exclusion leaves the mutation run with two providers. It then aborts the whole gate
with *"N tests did not pass without mutation … requires a green suite"* — a red gate on a suite
Surefire had just reported green, which reads like a PIT bug rather than a classpath one. This
shipped once (#411 added the binding with only the Surefire exclusion; the five affected
LogCaptor tests reddened `Java Tests Ubuntu` and the failure went unseen because every publish run
in between was cancelled). The sibling repo srcmorph hit the identical thing and solved it a
different way — there both providers arrive transitively, so it excludes at the dependency instead.
Same rule either way: **one SLF4J provider on the test classpath, enforced everywhere a test
classpath is built.**

## SpotBugs Suppressions

See [`../workspace/policies/spotbugs-suppressions.md`](../workspace/policies/spotbugs-suppressions.md).

**`spotbugs:check` binds to `verify`, so neither `mvn test` nor `mvn package` runs it.** A change
can pass every local gate and still red the pipeline in the `Code style (spotless) + package graph`
job. Before pushing, run what that job runs:

```bash
mvn -B --no-transfer-progress -f llama/pom.xml -DskipTests -Denforcer.skip=true compile spotbugs:check
```

This has actually shipped twice. Most recently the `--flash-attn` / `--lazy-mode` work reddened
`main`: the design-intent `OCP_OVERLY_CONCRETE_PARAMETER` suppression in
`llama/spotbugs-exclude.xml` lists methods **by name**, so renaming `setTensorReadLazy` to
`setLazyMode` left a dead entry while the new `setLazyMode` and `setFlashAttn` were uncovered. **Any
rename or addition of an enum-valued `ModelParameters` setter needs that list updated in the same
commit** — `setLoadMode` was added to it for exactly this reason — the same "FQN not updated after a rename" class as the stale PIT `targetClasses` and
`CMakeLists.txt` OSInfo repairs.

**Half of that is now a test.** `WireNameRegistryTest.everyOcpSuppressionStillNamesAnEnumValuedSetter`
asserts every method named in those suppressions still exists as an enum-valued setter, which is the
half nothing else covers: a suppression for a method that no longer exists is silently inert, so the
next real finding on the renamed method arrives as a surprise. The opposite direction — a flagged
setter *missing* from the list — already reds `spotbugs:check`, and is not derivable by reflection
anyway: SpotBugs raises OCP only when a method uses nothing beyond the interface, so `setPoolingType`
(compares a concrete constant) and `withMiroStat` (calls `ordinal()`) are legitimately absent.

## Spotless Formatting

See [`../workspace/policies/spotless-formatting.md`](../workspace/policies/spotless-formatting.md).
Run `mvn spotless:apply` before every commit that touches `.java` files.

## jqwik Policy

See [`../workspace/policies/jqwik-prompt-injection.md`](../workspace/policies/jqwik-prompt-injection.md).

## Lombok Config

See [`../workspace/policies/lombok-config.md`](../workspace/policies/lombok-config.md).

## CI Test Diagnostics

See [`../workspace/policies/ci-test-diagnostics.md`](../workspace/policies/ci-test-diagnostics.md).

## PIT Mutation Testing

See [`../workspace/policies/pit-mutation-testing.md`](../workspace/policies/pit-mutation-testing.md).
Run PIT with the lifecycle prefix — `mvn test-compile org.pitest:pitest-maven:mutationCoverage`
(from the repo root add `-f llama/pom.xml`). The gate is **hermetic** — no model or audio fixture
needed: `ContentPartTest`'s `@TempDir` tests cover `value.ContentPart.audioFile(Path)` (verified
318/318 killed, 0 NO_COVERAGE, test strength 100% in a fixture-less sandbox; the former
audio-fixture gotcha is resolved).
**PIT builds its own classpath and reads none of Surefire's settings**, so everything the tests need
from Surefire's configuration is repeated on the PIT plugin: the `slf4j-simple` exclusion (see "Java 8
bytecode floor") and `src/main/natives` as `additionalClasspathElements` (the natives left
`target/classes` with the natives jars; without it a model-backed test in a target-test package aborts
the gate in CI, where its model exists). `TestClasspathTest` is in PIT's `targetTests` and fails under
both runners when the native library is missing from the classpath, when the tests run in a named
module (Surefire's default with a `module-info.class`, hence `useModulePath=false`), or when Jackson is
not on `java.class.path` (which the router worker JVM is started with).

**`net.ladenthin.llama.value.*` is a target at `mutationThreshold` 100**, so a new getter on a
`value` type needs its own test or the gate reds — the `ServerMetrics` counters added for the
`getMetrics()` merge are covered by `ServerMetricsTest`.

**`parameters.JsonParameters` is on the gate too**, because it carries the one-JSON-value invariant
rather than plumbing. The rest of the `parameters` package is deliberately **not**: ~200 one-line
builder setters would add cost without signal. Getting `JsonParameters` to 100% needed one test more
than expected — the bounded excerpt in its rejection message is observable only *exactly* at the
limit, so it is pinned from both sides.

## JPMS Module Descriptor

This repo ships a `module-info.java` compiled in a separate `release 9` execution. Javadoc
currently runs in **classpath mode** (javadoc `<source>` is `1.8`), which is the *only* thing
keeping it clear of the JPMS module-mode javadoc trap that bit BAF. **Before raising the Java /
javadoc source level to ≥ 9, read**
[`../workspace/policies/jpms-module-descriptor.md`](../workspace/policies/jpms-module-descriptor.md).

## Repository layout — Maven reactor (`llama/` + `llama-langchain4j/` + `llama-kotlin/` + `llama-ffm/` + `llama-platform/`) + the `llama-android/` Gradle build

The repo root is a thin **aggregator/parent POM** (`net.ladenthin:llama-parent`,
`packaging=pom`) with five modules:

- **`llama/`** — the native JNI core (`net.ladenthin:llama`). *All the core sources and build
  files live here now:* `llama/src/`, `llama/CMakeLists.txt`, `llama/cmake/`, `llama/patches/`,
  `llama/pom.xml`, `llama/spotbugs-exclude.xml`, `llama/lombok.config`, `llama/.clang-format`.
  Its published coordinates are unchanged (`net.ladenthin:llama`), so consumers are unaffected.
- **`llama-langchain4j/`** — the LangChain4j adapters (see below).
- **`llama-kotlin/`** — the Kotlin coroutines façade (see "Android AAR + Kotlin façade" below).
- **`llama-ffm/`** — the C API through the Java 22+ FFM API, no JNI (see "Java 22+ without JNI" below).
- **`llama-platform/`** — a pom-packaging dependency list: the classes jar plus the CPU natives jars
  of every desktop platform (see "Natives jars" above).

All modules inherit the single `<version>` from the parent, so they **ship in lockstep by
construction** (no CI guard needed). The parent also holds the shared `release` profile (GPG +
Central Publishing) and a `<pluginManagement>` with every plugin version more than one module uses
(compiler, jar, resources, surefire, source, javadoc, gpg, central-publishing -- a module names such a
plugin without a version; without it a module that pins nothing builds with the default of whatever
Maven runs it, which differed between CI and a local build; and, for the same reason, clean, install,
deploy and dependency, which no module configures but the lifecycle and CI's `mvn dependency:...` run), so one reactor `mvn -P release,natives deploy` signs and publishes all six
Maven artifacts (`llama-parent` pom, `llama` with its natives jars, `llama-langchain4j`,
`llama-kotlin`, `llama-ffm`, `llama-platform` pom) at the same version.

**`llama-android/` is deliberately NOT a reactor module** but a standalone plain-Gradle build
(no AGP; of the Android SDK only a platform's `android.jar`, for the AAR's own classes): Maven cannot produce or deploy an artifact with
`<packaging>aar</packaging>` (the only android-maven-plugin is dead), while Gradle's built-in
`maven-publish` can. It stays version-locked anyway — `llama-android/build.gradle.kts` parses
the version and the mirrored dependency versions out of the Maven poms at configure time, so
`mvn versions:set` remains the single bump point (no Gradle-side edit on a bump). See
"Android AAR + Kotlin façade" below.

**Consequences for build commands:** the core's cmake/native build runs *in `llama/`*.
`.github/build.sh` / `build.bat` `cd` into `llama/` themselves (relative to the script), so CI
and the dockcross containers (whose workdir stays the repo root) are unaffected. Locally, run
core cmake builds from `llama/` (e.g. `cd llama && cmake -B build && cmake --build build`), and
target the core with Maven via `-f llama/pom.xml` (or `-pl llama -am` from the root). A plain
`mvn` at the root builds the whole reactor. **When a build-command example elsewhere in this
file shows `cmake -B build` / `src/main/...` / `mvn compile` at the root, read it as running in
`llama/`** (the paths moved; the recipes are otherwise unchanged).

**Version bump:** the child modules declare **no `<version>` of their own** — their *project*
version is inherited from the parent. But each child still hardcodes the parent version inside its
`<parent><version>` pointer (Maven requires a literal there — there is **no `${revision}`/CI-friendly
versioning** here), so a version change must be applied to **all six poms in lockstep**:

- `pom.xml` (root) — `<version>`
- `llama/pom.xml` — `<parent><version>`
- `llama-langchain4j/pom.xml` — `<parent><version>`
- `llama-kotlin/pom.xml` — `<parent><version>`
- `llama-ffm/pom.xml` — `<parent><version>`
- `llama-platform/pom.xml` — `<parent><version>`

(`llama-android/` needs **no** edit — its Gradle build reads the root pom's version at
configure time.)

(`versions:set` reaches all six.) The safe way is `mvn -q versions:set -DnewVersion=X.Y.Z -DgenerateBackupPoms=false` from the repo
root (it updates the parent and every child `<parent>` reference at once). Changing only the root
`<version>` leaves the children pointing at a non-existent parent and **fails the reactor build**
(`Could not find artifact net.ladenthin:llama-parent:pom:X.Y.Z`).

`versions:set` only rewrites the **poms**. Hardcoded release-version dependency snippets in the
README files and examples listed below must be bumped **manually and in the same commit** — miss one
and the published docs point consumers at the previous release. (The `llama-langchain4j/README.md`
snippet was exactly the one forgotten on the `5.0.4 → 5.0.5` bump; it is listed here so it is not
missed again.)

- **`README.md`** (root) — the install snippet, the two classifier-example snippets (default + the
  `<classifier>` template), and the `llama-langchain4j` snippet. The Maven Central **badge**
  auto-pulls the latest released version, so leave it. The **`-SNAPSHOT` line** in the "Snapshot
  builds" section documents the snapshot channel — set it to the *next* dev version, not the release.
  Update the runnable server, agent and native-download examples as well as dependency snippets.
- **`examples/jbang/Chat.java`** — the version in its `//DEPS` lines; `check-natives.py` holds it to
  the README install snippet's version, so forgetting it fails `code-style`.
- **`llama-langchain4j/README.md`** — its own `<dependency>` snippet.
- **`llama-atmosphere-agent/pom.xml`** — its own `<version>`, which must equal the reactor's
  (standalone project outside the reactor, so `versions:set` skips it; `check-natives.py` fails until
  they agree), plus the JBang coordinates in the root README's "Local coding agent" section and the
  project's own README, and `<llama.version>` in `examples/server/pom.xml` (held to the README's
  install snippet by `check-natives.py`).
- **`llama-android/README.md`** and **`llama-kotlin/README.md`** — their Gradle dependency
  snippets, plus the `llama-android`/`llama-kotlin` snippets in the root README's
  "Importing in Android" section.
- **`llama-ffm/README.md`** — its `<dependency>` snippets (the module and `llama-platform`).

(If single-source ergonomics are wanted, the Maven
CI-friendly `${revision}` property + `flatten-maven-plugin` would let a bump touch only the root —
that plugin is not configured today, so do not rely on "root only".)

## Java 22+ without JNI (`llama-ffm` reactor module)

`llama-ffm/` is the C API ("The C API: `jllama_api.h`") called through the Java 22+ Foreign Function
and Memory API: `net.ladenthin:llama-ffm`, package `net.ladenthin.llama.ffm`, **Java floor 22**
(`maven.compiler.release`; the FFM API is final there, JEP 454) while the core stays Java 8. It is
the "Java 22+ over the C API" item of the delivery roadmap (TODO.md item 10), decided 2026-10-15.

- **One loading path.** `JllamaNative`'s static initializer initializes `LlamaModel`, whose static
  block runs the core's `LlamaLoader.initialize()` -- the same natives jars, `lib.path` /
  `java.library.path`, module jars and build check as `LlamaModel` -- and resolves every `jllama_*`
  function with `SymbolLookup.loaderLookup()`, which sees what `System.load` put into the class
  loader. Through `LlamaModel` and not `LlamaLoader` on purpose: the core's `module-info.java` does
  not export `net.ladenthin.llama.loader` (javadoc in module mode refused the import, and a
  module-path consumer would hit the same wall), and the module surface of the core is not this
  module's to widen. There is no `System.load` and no jar handling in this module; a library of
  another version fails with an `UnsatisfiedLinkError` before any binding is used: `ApiVersionCheck` holds
  `jllama_api_version()` to the module's version, which the build writes into `llama-ffm.properties` (a library
  with every symbol could still lay out a struct differently; until 2026-12-06 only a missing symbol failed).
- **Hand-written bindings, no jextract** (not in the JDK, not in CI): one `MethodHandle` per
  declaration of `jllama_api.h` in `JllamaNative` -- except four that a wider function covers
  (`jllama_quantize` by `jllama_quantize_watched`, `jllama_tts_synthesize`, `_voice` and `_temperature`
  by `jllama_tts_synthesize_options`) --, plus the marshalling helpers (`cString`,
  `cStrings` for an argv, `takeString` / `takeFloats` / `takeTokens` / `takeBytes` / `takeStrings` for
  the out-parameters, each releasing with the typed `jllama_*_free`). `size_t` is `JAVA_LONG`: every
  platform this project ships natives for is 64-bit. The callbacks are upcall stubs: the load-progress
  one in the confined arena of the load call (it runs on the loading thread), the log one in a shared
  arena `Jllama` keeps until the next `setLogCallback` swap -- the C side drains the previous sink
  before `jllama_set_log_callback` returns, so the old stub is closed after the call. An exception
  inside an upcall would end the JVM, so both bridges catch everything (the progress bridge aborts
  the load instead). **The video decoder** (`FfmLlamaModel.load(parameters, progress, VideoDecoder)`
  over `jllama_model_load_video`, the core's `callback.VideoDecoder` / `VideoStream`): `FfmVideoDecoder`
  builds the `jllama_video_decoder` struct in a shared arena the model keeps until after
  `jllama_model_free` (llama.cpp calls `release` there, or in a failed load), and keeps the open
  streams in a table whose key is the state pointer llama.cpp hands back; `read_audio` is null (the
  core's interface has no soundtrack), every bridge method catches everything and answers the failure
  value, which refuses the request.
- **The core's exceptions.** `JllamaNative.check` maps `JLLAMA_STATUS_INVALID_REQUEST` to
  `InvalidRequestException`, `JLLAMA_STATUS_INVALID_ARGUMENT` to `IllegalArgumentException`, everything
  else to `LlamaException`, each with `jllama_last_error()` as the message -- the same verdicts the
  JNI shells give.
- **Lifecycle of `FfmLlamaModel`**: every native call holds the read lock of a `ReentrantReadWriteLock`
  (`InUse`; `withHandle` for a call from another class, `FfmNativeServer.startAttached`), `close()`
  sets `closed`, calls `jllama_model_interrupt` -- a blocking completion in flight throws within about
  a second, as with `LlamaModel` -- and frees under the write lock. A call never reaches a freed
  handle; `afterCheckForTesting` is the test hook that holds a call right after its check.
- **Public API**: `FfmLlamaModel` (the `LlamaModel` operations, JSON text in and out, `FfmTaskStream`
  for the streams: an `Iterator<String>` that releases the task at `stop` or on `close()`),
  `FfmNativeServer` (classic, attached, `setWorkerCommand`), `FfmRpcServer` (static; `serve` blocks
  like `RpcServer`'s thread body), `FfmTextToSpeech`, `Jllama` (version, build info, the log callback,
  grammar conversion, quantise, finetune), `SlotOp`. `ModelParameters.toArray()` is the argv
  (`argv[0]` is "", which the C API accepts as the program name).
- **No `module-info.java`**, on purpose: javadoc stays in classpath mode
  (`../workspace/policies/jpms-module-descriptor.md`), the manifest carries
  `Automatic-Module-Name: net.ladenthin.llama.ffm`. The compiler runs `-Xlint:all -Werror` minus
  `restricted` (every FFM call is one) and `classfile` (the core's checker-qual annotations are
  provided scope there and absent here). Surefire passes `--enable-native-access=ALL-UNNAMED`.
- **Toolchain.** The reactor uses JDK 25 from the shared `.java-version`. The core still targets
  Java 8, this optional module targets Java 22, and test release settings remain unchanged.
  CI needs one JDK installation. The `toolchain-jdk22` profile remains a local fallback for
  Maven running below JDK 22, selecting a registered JDK 22+ from `~/.m2/toolchains.xml`.
- **CI**: `test-java-llama-ffm` (`needs: [crosscompile-linux-x86_64]`) downloads
  the Linux x86-64 natives, fetches the `draft`, `tts`, `vision`, `rerank`, `decision` and `mtp` models, builds the core, runs `mvn -f llama-ffm/pom.xml
  verify` with `lib.path` and the draft model, and fails when `FfmLlamaModelIntegrationTest`,
  `FfmEmbeddingRerankDecisionIntegrationTest`, `FfmInfillIntegrationTest`, `FfmTextToSpeechIntegrationTest`, `FfmVideoDecoderIntegrationTest` or
  `JllamaNativeTest` skipped itself (a self-skip would hide a broken
  binding). It gates both publish jobs; the release gate check
  demands it. The bytecode gate (`java/verify-bytecode`) keeps scanning `llama/target` only: the module's classes
  are major 66 and are not part of the smoke sets.
- **Tests**: `JllamaNativeTest` (model-free: `apiVersion` equals the pom version surefire passes,
  `buildInfo` starts with `LlamaCppVersion`, a grammar conversion, a missing model's message, the log
  callback reached from the worker and flushed on `null`, an `Error` thrown by the log callback losing
  that line and nothing else, RPC device names, and three `takeStrings` cases: a populated array read
  in order and freed with its count, an empty non-null array still freed, a null array not freed,
  `jllama_tts_supports_speaker_reference` refusing a null handle through its bool slot, and `jllama_tts_voices` refusing one),
  `FfmNativeServerTest` and `FfmTextToSpeechTest` (no native library, fake `Backend`s: `close()` waits
  for an `isRunning()` / `synthesize` call inside the native call -- the lifecycle lock, a read/write
  lock for TTS --, a call after `close()` does not touch the handle -- `supportsSpeakerReference()` and `getVoices()`
  included --, a second `close()` has no effect), `FfmRpcServerTest` (loopback, CPU: a stop while nothing serves does not stop the next serve,
  a stop ends it) and `FfmLlamaModelIntegrationTest` (the draft model, or
  `-Dnet.ladenthin.llama.ffm.model`: progress callback, meta, chat completion, streaming to `stop` and
  an early close, raw completion and its stream, the OAI completion stream ending with `usage`,
  tokenize/detokenize round trip, template, metrics, LoRA and configure, slot erase, the save refused
  without `--slot-save-path` and a slot file named inside that directory (a path refused), the embedding refusal, invalid requests, the attached server answering `/health` and the model
  outliving it, an `Error` thrown by the progress callback aborting the load instead of the JVM, a
  closed model refusing calls, the meta's `capabilities`), `FfmEmbeddingRerankDecisionIntegrationTest` (the draft model
  with `--embedding`: `embed` -- the float vector `takeFloats` reads and `jllama_floats_free` releases -- and both
  embeddings shapes; CI's reranker scoring every document once; CI's decision model through `systemOne`),
  `FfmInfillIntegrationTest` (CI's MTP model, `small-test-f16.gguf`, the one small model of the set with FIM tokens:
  an infill evaluates the prefix, the suffix and the FIM tokens, and a raw completion with the same fields the
  same prompt and the same greedy answer) and
  `FfmTextToSpeechIntegrationTest` (CI's
  Qwen3-TTS pair, or `-Dnet.ladenthin.llama.ffm.tts.model` / `.tts.mmproj`: the speaker-reference
  capability and a synthesis with a voice cloned from the core's `sample.wav`; the CI job fails when
  it skipped itself, like the other two), `FfmVideoDecoderTest` (no native library: the struct's layout
  against the C declaration, `open` copying the request's bytes and filling `jllama_video_info`, `start`
  writing `fps_picked`, frames written into the buffer llama.cpp hands over and skipped by a null one, the
  end of the stream, a closed state unknown, a decoder answering null, throwing or reporting a rate of 0
  leaving nothing open, and `close()` closing a stream llama.cpp left open) and
  `FfmVideoDecoderIntegrationTest` (CI's vision pair, or `-Dnet.ladenthin.llama.ffm.vision.model` /
  `.vision.mmproj`: a request's video read through the Java decoder on a thread of the library, its
  frames costing prompt tokens, bytes the decoder does not open refused as invalid, a failed load). Locally the C++ test fixture's twin, a
  tiny random llama GGUF written with `gguf-py`, serves as the model where no download is possible.
- **`maven-versions.poms`** of `.github/actions-config.json` names `llama-ffm/pom.xml` (the siblings
  read this repository's POM list from there).

## Code signing of the Windows DLLs (SSL.com eSigner, one switch; inert until the certificate exists)

Decided 2026-10-15 (TODO.md, delivery roadmap, item 11): Authenticode over every DLL of every Windows
natives jar with an **SSL.com IV code-signing certificate held in eSigner** (SSL.com's cloud HSM),
Windows only (the macOS Developer ID was declined; the dylib stays ad-hoc signed by the linker, with
the `.asc` and the Sigstore attestation as its provenance). **Azure Trusted Signing was the first
choice and is a dead end for the owner**: Microsoft's identity validation does not take an individual
in Germany (country not supported), the organisation form needs a registered business, and the
account created for it costs 9.99 USD/month for nothing -- the first form of this section and of
`sign-windows-natives.sh` (OIDC to Azure, `TRUSTEDSIGNING`) was replaced on the same day. SignPath
Foundation (free for open source) was declined because the publisher on the signature would read
"SignPath Foundation", not the owner. The code side is in place and does nothing until the
certificate and the secrets exist.

- **One switch, `sign_windows`**, a `workflow_dispatch` input next to `publish_to_central` and
  `use_cache`, turned into the workflow-level `SIGN_WINDOWS` the way `USE_CACHE` is. Snapshot and
  release alike: the pipeline is the same at that point, a release is both switches on, and a push
  or a pull request never signs (nothing publishes from those either). `publish-release` warns
  (`::warning::`) when it deploys without the switch -- deliberately no failure, the switch is the
  decision.
- **Where**: a job of its own, `sign-windows-natives`, after the ten Windows build jobs and
  `test-java-windows-x86_64`, before `package`. It downloads the `natives-*-windows-*` artifacts
  unmerged (one `Windows/<arch>/<backend>/` directory each, as uploaded), signs, verifies and
  **re-uploads each under its own name with `overwrite: true`**, so `package` and both publish jobs
  merge signed DLLs, the Windows `smoke-natives` rows run the signed sets and the jars carry them
  ("no asset ships that CI has not run"). Not steps in `package`: the secrets live in the
  `maven-central` environment (the GPG key's, same trust class, same rules), and `package` runs on
  every pull request, where that environment's rules must not apply (it admits only `main` and
  `v*` tags, which is why `verify-signing-key` on the same environment runs only on a publishing
  dispatch). The job waits for the Windows Java test
  job because it reads `natives-cpu-windows-x86-64`: `overwrite` deletes the artifact for a moment,
  and a download in that moment fails. **The job runs on every run and is never skipped**: without
  the switch its steps are gated off (`env.SIGN_WINDOWS`) and it takes the unprotected environment
  `unsigned` -- the environment name is an expression, `maven-central` only when signing, so that
  environment's rules never apply to a pull request -- and `package` lists it in `needs` with the
  default condition: run and failed (wrong secrets, the environment refusing the branch) means
  `package` is skipped, because the signature was asked for. The first form had the job itself
  `if:`-skipped without the switch and `package` tolerating the skip (`!cancelled() &&
  !contains(needs.*.result, 'failure') && ...`), and that lost every job behind `package`: GitHub
  applies a skip "to all jobs in the dependency chain from the point of failure or skip onwards",
  past any `if:` in between, so run 38870889665 (attempt 2, the first run to reach `package` after
  the job existed, a dispatch on main) ended "success" with `package` green and the smoke sets, the
  report and both publish jobs skipped -- and so did every run since, until this was corrected on
  2026-10-22 (the fix had sat on the unmerged branch `claude/jolly-brahmagupta-0ydzby` since
  2026-10-16). A job that other jobs depend on must run or fail, never skip.
- **How**: `.github/sign-windows-natives.sh` -- **jsign** (`net.jsign:jsign:7.7` from Maven Central,
  pinned by version and SHA-256; Java, runs on the Linux runner, no signtool) with
  `--storetype ESIGNER --keystore <endpoint> --storepass "<username>|<password>" --alias
  <credential id> --keypass <TOTP secret>` (read from jsign's `KeyStoreType`: the store password must
  carry the `|`, the key password is stored as the TOTP secret and jsign generates each one-time
  code itself), SHA-256, an RFC 3161 timestamp from `ts.ssl.com`, every `Windows/*/*/*.dll` of the
  tree in one call; then `signed=no` -> `signed=yes` in each directory's `jllama-build.txt` (CMake
  writes `no`; the merge step requires the key with either value). `JSIGN_JAR` names a local jar
  instead of the Maven fetch (measured with a real DLL and dummy credentials: the options are
  accepted and the run fails at SSL.com's authentication, nothing flipped). The two passwords reach
  jsign through its `env:` prefix (`--storepass env:JSIGN_STOREPASS`, `--keypass env:ES_TOTP_SECRET`;
  both of `KeyStoreBuilder`'s password getters resolve it), so no secret is a process argument. No
  `set -x`, no echoed argument.
- **Secrets and variables**: `ES_USERNAME`, `ES_PASSWORD`, `CREDENTIAL_ID`, `ES_TOTP_SECRET` -- the
  names of SSL.com's own GitHub action, so their documentation maps 1:1 -- as secrets of the
  `maven-central` environment; optionally the repository variable `ES_ENDPOINT` (empty =
  `https://cs.ssl.com`; `https://cs-try.ssl.com` is SSL.com's sandbox, whose test certificate
  Windows does not trust, for a dry run of the pipeline). **The TOTP secret lets whoever holds it
  sign in the owner's name**, which is why it reaches exactly one job, only on the explicit switch,
  only under that environment's rules.
- **The gate on the result**: `verify-native-deps.py` carries `pe_signed()` (the attribute certificate
  table, `IMAGE_DIRECTORY_ENTRY_SECURITY`, presence only -- the chain is Windows' and jsign's business)
  and `signature_violations()`: a Windows directory whose `jllama-build.txt` says `signed=yes` must hold
  only signed DLLs, and with `--require-signed` a directory saying `signed=no` is a violation. The
  sign job runs it with `--require-signed` over the signed artifacts before re-uploading, and
  `package` and both publish jobs run it over the merged tree with the flag whenever `SIGN_WINDOWS`
  is on -- so a signed run cannot let an unsigned DLL into a jar, and a run without the switch is
  not blocked. Unit tests in `test_nativedeps.py` (`SignatureTest`, a synthetic PE with and without
  the security directory). `check-natives.py` holds the job itself (`natives.check_signing`): one
  `overwrite: true` upload per Windows row of `natives.csv`, the job waits for every job that
  uploads one of them, and it carries no job-level `if:` (the chain rule above; a step-level gate
  is what it uses).
- **What the owner does, in order** (TODO.md, delivery roadmap, item 11 carries the
  details and the prices): delete the Azure Trusted Signing account; SSL.com's IV validation; the IV
  code-signing certificate enrolled in eSigner; the TOTP secret and the credential id from the
  eSigner settings; the four secrets into the `maven-central` environment; a dispatch with
  `sign_windows` and without `publish_to_central`; `Get-AuthenticodeSignature` (or `signtool verify
  /pa /v`) on a `jllama.dll` unpacked from the run's smoke set must name the owner as the publisher.
  eSigner meters per signature: a signed run signs **35 DLLs** (20 in `cpu-windows-x86-64`, 7 in
  `cpu-windows-aarch64`, one in each of the 8 Windows module jars), so the plan's quota is read
  against that before the first run.
- **Not covered, on purpose**: the jars (`jarsigner` only on a consumer's request -- a fat jar breaks
  it), Linux and Android (no OS mechanism; `.asc` + attestation), macOS (declined).

## LangChain4j integration (`llama-langchain4j` reactor module)

`llama-langchain4j/` adapts a `LlamaModel` to LangChain4j's `ChatModel`,
`StreamingChatModel`, `EmbeddingModel` and `ScoringModel` interfaces **in-process over
JNI** (no HTTP hop). It is a **reactor module** alongside the core `llama` module (see
"Repository layout" above), so it is built, versioned and released together with the core.

Why it is a **separate artifact** and not a classifier of the core: langchain4j 1.x
requires **Java 17** (the core stays Java 8), and classifiers share the core's single POM —
adding `langchain4j-core` there would force it (and the Java 17 floor) on every plain
`net.ladenthin:llama` consumer. A separate `artifactId` (its own module POM) is the only way to
keep that dependency (and Java floor) off the core. It is pure Java with **no per-classifier
matrix**: it compiles against the core's Java API, which is identical across every native
classifier; the backend (CPU/CUDA/OpenCL/Vulkan) is a runtime classpath choice for the
consumer.

Wiring:

1. **`llama-langchain4j/pom.xml`** — `net.ladenthin:llama-langchain4j`, `release 17`, a child of
   `net.ladenthin:llama-parent` (so it **inherits `${project.version}`** — no hardcoded *dependency*
   version, no lockstep guard; the `<parent><version>` literal itself is still bumped in lockstep,
   see "Version bump" above). Depends on `net.ladenthin:llama:${project.version}` and
   `dev.langchain4j:langchain4j-core`. Builds its own sources/javadoc jars; the `release`
   profile (GPG + Central Publishing) is **inherited from the parent**, not duplicated here.
   Java package stays `net.ladenthin.llama.langchain4j` (package name need not track the artifactId).
2. **`.github/workflows/publish.yml`** — the `test-java-llama-langchain4j` job installs
   parent + core into the local repo (`mvn -pl llama -am -DskipTests install`), then
   `mvn -f llama-langchain4j/pom.xml verify` (7 model-free mapping unit tests run; the 4
   model-backed integration tests self-skip without a GGUF; `verify` also builds the javadoc
   jar so a release-time javadoc break is caught in PR CI). The `publish-snapshot`/
   `publish-release` jobs `needs:` this job; deployment is a **single reactor**
   `mvn -P release deploy` (no separate module deploy step — the parent's inherited `release`
   profile signs and publishes every reactor module together at the same version).
   A separate **`test-java-llama-langchain4j-integration`** job runs the model-backed tests
   (chat/streaming/embedding/scoring/tool adapters) with the four models it fetches
   (`features: reasoning embedding rerank tools`) and the `natives-cpu-linux-x86-64` native
   artifact: it `needs: [crosscompile-linux-x86_64]`, installs parent+core (classes), points the test JVM at the
   downloaded library with `-Dnet.ladenthin.llama.lib.path`, and passes the chat (`REASONING_MODEL_NAME`), nomic-embedding,
   jina-reranker and tool model paths via the module's
   `-Dnet.ladenthin.llama.langchain4j.{embedding,rerank}.model` / `net.ladenthin.llama.model.path`
   properties.

**Mapped** (since 5.0.6): blocking tool calling (`ToolSpecification` ↔ jllama `ToolDefinition`
via the module's own `JsonSchemaElementSerializer` — langchain4j's serializer lives in its
`internal` package, so the module carries a public-API-only recursive walk emitting the same
`$defs`/`#/$defs/…` conventions; tool-call turns round-trip in both directions),
`response_format`/JSON mode (`json_object` + `json_schema` structured output), and multimodal
user input (`ImageContent`/`AudioContent` → `ContentPart` array-form content; needs `--mmproj`).
Streaming (since 5.0.6, second pass): `JllamaStreamingChatModel` now streams over the native
OAI chunk path via the module's `StreamingChunkAssembler` — streamed tool calls
(`onPartialToolCall`/`onCompleteToolCall` + `toolExecutionRequests()` on the final response),
per-token thinking events (`onPartialThinking` + `AiMessage.thinking()`), real finish reason and
token usage. **Open follow-up** (documented in `llama-langchain4j/README.md`): `modelName()` is
ignored (one model per adapter).

## Android AAR + Kotlin façade (`llama-android/` + `llama-kotlin/`)

Two consumable Android-facing artifacts, replacing the submodule/NDK source-integration flow as
the recommended path (README "Importing in Android", Option 1):

- **`net.ladenthin:llama-android`** / **`llama-android-opencl`** — AARs (`<packaging>aar</packaging>`).
  The CPU AAR carries the core classes, its own package `net.ladenthin.llama.android`
  (`MediaRetrieverVideoDecoder`, compiled against the platform's `android.jar`: the build needs
  `ANDROID_HOME`, see "Video input") + every `.so` of the CI-built modular natives directory under
  `jni/<abi>/` (`libjllama.so`, `libggml.so`, `libggml-base.so`, `libggml-rpc.so` and the
  `libggml-cpu-<variant>.so` modules; see "Modular natives" for the soname loading) and is
  **multi-ABI** (`arm64-v8a` devices + `x86_64` emulators/Chromebooks, built by the
  `crosscompile-android-x86_64` dockcross job, which also ships as the `cpu-android-x86-64` natives
  jar). The OpenCL AAR holds **only** `jni/arm64-v8a/libggml-opencl.so` (Adreno is Qualcomm ARM
  hardware) and its POM depends on `llama-android` of the same version (type `aar`), so AGP merges the
  two `jni/` trees and `JNI_OnLoad` finds the module by name -- additive, like the module jars on the
  desktop. Both carry a `minSdkVersion 28` manifest (AGP enforces the floor on consumers), and
  consumer R8/ProGuard rules (`consumer-proguard.txt` → `proguard.txt` in the AAR; keeps
  `net.ladenthin.llama.**` for the JNI `FindClass`/Jackson reflection surface). The AAR's
  CPU AAR's `classes.jar` is the **byte-identical Maven-built classes jar** minus `module-info.class` (D8
  rejects it) — it carries no natives, which ship as separate natives jars; on Android `LlamaLoader`
  resolves via `System.loadLibrary("jllama")`, which finds the AAR-installed `.so` — no loader
  change was needed. `registerAarTask` copies `**/*.so` only (the `jllama-*.txt` lists are desktop
  loader input) and fails loud on the flavor's defining library per ABI; the CI job validates the
  full set. The additive OpenCL AAR has an empty `classes.jar`: its CPU AAR dependency already
  supplies the Java API, and duplicating it breaks D8/R8. Built by the **standalone plain-Gradle build** in `llama-android/`
  (see "Repository layout" for why it is not a Maven module); the POM mirrors the core's
  compile-scope deps — the list itself, versions **and scopes**, is read from `llama/pom.xml`
  (`coreCompileDependencies`: no `<scope>` or `compile`, not optional; today jackson-databind,
  slf4j-api, jspecify). Not mirrored: the `provided` ones (checker-qual, lombok, animal-sniffer) and the
  SLF4J binding, which is the JVM-only runtime dependency. The 6.0.0 AAR poms were written from a
  hand-kept list that also carried checker-qual at `compile`, which the core keeps `provided` (major
  55, see "Java 8 bytecode floor"); the versions were derived and stayed right, the scopes drifted.
  `.github/verify-aar-poms.py` checks the poms `publishToMavenLocal` wrote against the core pom in
  `package-android-aar`. The consumer rules carry `-dontwarn org.checkerframework.**`: the classes
  reference the checker's qualifiers (below), which no Android app has.
- **`net.ladenthin:llama-kotlin`** — Maven reactor module; pure-Kotlin (2.4, jvmTarget 1.8)
  coroutines façade: `generateFlow`/`generateChatFlow` (cold `Flow`, source closed on
  completion/error/cancellation) and `completeSuspend`/`chatSuspend`/`chatCompleteTextSuspend`/
  `embedSuspend` (`completeSuspend` wires coroutine cancellation into the cooperative
  `CancellationToken`). The core dep is **provided-scope** so Android consumers pair it with the
  AAR instead of transitively pulling the desktop classes jar. 6 model-free unit tests fake the
  `Iterable & AutoCloseable` seam (`closeableIterableFlow`/`withCancellationToken` internals).

**16 KB page-size invariant (Google Play, Android 15+ targets):** `llama/CMakeLists.txt` pins
`-Wl,-z,max-page-size=16384` in the Android guard block, and `.github/buildcheck/nativedeps.py`
(`verify-native-deps.py`, run by the `package-android-aar` job on the staged libraries and by
`package` on every natives jar) asserts every LOAD segment of an Android `.so` is 16384-aligned,
reading the ELF program headers itself — a dockcross toolchain bump cannot silently regress Play
compatibility.

**dlopen-ability invariant (bionic-only DT_NEEDED):** the same Android guard block sets
`GGML_OPENMP OFF` (ggml uses its std::thread pool — Android ships no `libomp.so`; same trade
as the Windows-arm64 clang-cl job) and links `-static-libstdc++` (no `libc++_shared.so`
dependency — that runtime only exists when an app packages it itself). Without both, the
dockcross cross-clang emitted `DT_NEEDED` on `libomp.so` + `libc++_shared.so`, which made
`System.loadLibrary("jllama")` fail with `UnsatisfiedLinkError` on every device (caught by the
`test-android-emulator` job; the released 5.0.5 arm64 lib had the same latent defect). The
`nativedeps.ALLOWED` holds each Android directory to an exact `DT_NEEDED` list (`libc.so libm.so
libdl.so liblog.so libandroid.so`, the siblings next to it -- which bionic finds through the app's
native-library directory, not through a run path: an Android library carries none, see "Modular
natives" -- plus `libOpenCL.so` and `libggml-base.so` for the module in `Linux-Android/aarch64/opencl`) — the
same allowlist mechanism as every desktop CPU build, where the AAR job used to carry a copy of its
own; the AAR job additionally asserts the AAR's `jni/` library is the staged one. And
`LlamaLoader` now includes the swallowed `System.loadLibrary` message in its
"Directly from .apk/lib (…)" tried-path entry so a future dlopen reason is never invisible.

**CI (`publish.yml`):** `test-java-llama-kotlin` (model-free unit tests);
`package-android-aar` (needs both Android native jobs) builds the core jar, stages the natives,
assembles both AARs, validates structure (entries, minSdk, classes.jar content, 16 KB alignment),
publishes to mavenLocal, and runs the **AGP consumer smoke test** — the minimal app fixture in
`.github/android-consumer-test/` resolves each AAR from mavenLocal (`jllamaBackend=cpu` and
`jllamaBackend=opencl`, the latter with its transitive CPU AAR) and runs a full R8
`assembleRelease` for each on the runner's preinstalled Android SDK (this is what actually validates
AGP/Android Studio consumption). **On-device runtime IS now CI-covered** via
`test-android-emulator`: a KVM-accelerated x86_64 emulator (API 30) runs the fixture's
`connectedDebugAndroidTest` — `System.loadLibrary` from the AAR's `jni/x86_64`, on-device
`GgufInspector`, and real native inference against the adb-pushed cached draft model
(AMD-Llama-135m). The job is a **release gate** (in both
publish `needs:` graphs) since PR #298, after running flake-free through the PR's validation
cycle. arm64 kernels + the Adreno/OpenCL flavor remain out of emulator scope —
the planned example app covers those on hardware.
Both publish jobs `need` these jobs (fail-loud release gating) and stage the signed AARs with
Gradle into `llama-android/build/staging-repo` (`publishAllPublicationsToStagingRepository`, a file
repository), a Central root of `.github/release-assets.json`; `central-snapshot` / `central-release`
transfer them with the rest of the frozen publication (see "Signed publication"). For a snapshot
Gradle writes timestamped names there (`llama-android-<base>-<yyyyMMdd.HHmmss>-<n>.aar`, also into a
file repository), which the gate maps back to `-SNAPSHOT`. `llama-kotlin` rides the reactor's
staged deploy.

## Local coding agent with Atmosphere (`llama-atmosphere-agent/`, standalone)

A copy-and-run terminal agent (console, `--web`, `--acp`) pairing Atmosphere's OpenAI-compatible
agent runtime with this project's `OpenAiCompatServer`. A **standalone Maven project** (Java 21,
Atmosphere's floor), **not** a reactor module: an application, built without a parent so the folder
can be copied out and run. **Published to Maven Central** at the core's version as a thin jar whose
pom names `llama-platform` as a runtime dependency, so `jbang net.ladenthin:llama-atmosphere-agent:<v>`
starts it with the CPU natives of every desktop platform. Everything about the
agent itself -- the REPL, approval gate, file tools, JLine console and its eight carried JLine fixes,
the three front ends -- is in **[`llama-atmosphere-agent/CLAUDE.md`](llama-atmosphere-agent/CLAUDE.md)**,
which Claude Code loads when working in that directory. What matters from the rest of the repository:

- **Maven Central:** a step of its own in `publish-snapshot` / `publish-release`, right after the
  reactor deploy (`-f llama-atmosphere-agent/pom.xml -P release deploy`), resolving the core and its
  natives jars from the local repository that deploy just filled. Its CI jobs install only the classes
  and the `llama-platform` pom and pass `-Dllama.natives=none` (a profile that excludes everything that
  pom names), since no natives jar exists before `package`.
- **No release asset:** the thin jar on Central is the deliverable (the `-P assembly` jar without
  the core and its `Class-Path` into the core fat jars went with the fat jars). A GPU is one more
  natives jar on the JBang line (`--deps net.ladenthin:llama:<v>:<backend>-<os>-<arch>`) or the
  `gpu-natives` profile (`-Dllama.classifier=…`).
- **CI:** the model-free job (which also collects the thin jar + its dependencies without
  `net.ladenthin:*` as artifact `llama-atmosphere-agent-jar`), the model-backed integration job and
  `smoke-agent-linux` (that directory on one classpath with the `linux-x86-64` smoke set of the core,
  `.github/smoke-agent.sh`) all gate both publish jobs.
- **Version bump:** the pom's `<version>` is the reactor's, and `versions:set` does not touch this
  standalone pom -- bump it by hand (`check-natives.py` fails until it agrees) with the JBang
  coordinates in the two READMEs; `llama.version` follows (`${project.version}`).
- **The one core change it needed:** `OpenAiBackend`, `ChunkSink` and
  `OpenAiCompatServer(OpenAiBackend, OpenAiServerConfig)` are public, so the agent's tests can drive
  the real server without a model. Keep them public.

## Android app "LLM Service" (`android-llmservice/`)

A fully-offline on-device chat app consuming the `llama-android` AAR + `llama-kotlin` façade
(applicationId `net.ladenthin.android.llmservice`), a **standalone Gradle/AGP build**, not a reactor
module and not published to Maven Central. Details -- structure, AGP/Gradle pins, signing, i18n --
are in **[`android-llmservice/CLAUDE.md`](android-llmservice/CLAUDE.md)**. Two rules that reach
outside the directory: **`requirements.md` is the spec of record** (any behaviour change updates it in
the same commit), and its two CI jobs, `build-android-llmservice` and `test-android-llmservice`, are
**not** publish gates (both are named with a reason in `.github/release-gate-exemptions.txt`).

## Dependency Convergence Pinning

`dependencyConvergence` is enabled (maven-enforcer, `llama/pom.xml`). Convention for pinning a
direct-vs-transitive version mismatch in `dependencyManagement`, the
`excludedScopes=[test,provided]` enforcer default gotcha (jspecify/logback-classic here are
pinned defensively because of it — see that file), and merge-discipline guidance are in
[`../workspace/policies/dependency-convergence-pinning.md`](../workspace/policies/dependency-convergence-pinning.md).

## Open TODOs

Open TODOs for this repo live in [`TODO.md`](TODO.md). Cross-repo status
tracking lives in [`../workspace/crossrepostatus.md`](../workspace/crossrepostatus.md).

## Signed publication: one gate, three independent consumers

The actions of [bernardladenthin/actions](https://github.com/bernardladenthin/actions), shared by the four Java repositories; the full text is
[docs/publication.md](https://github.com/bernardladenthin/actions/blob/main/docs/publication.md) there, the JSON contract and its rules
[`../workspace/policies/release-asset-scripts.md`](../workspace/policies/release-asset-scripts.md).
The jobs stay in this workflow (environment, permissions, concurrency); `java/check-publication`
checks their wiring and dry-runs `.github/release-assets.json` in every pull request.

- **`check-snapshot` / `check-tag`** run `java/check-release-ref`: a release publishes only from the
  tag `v<version>` of a non-SNAPSHOT version, a snapshot only a `-SNAPSHOT` version and never from a
  tag (the snapshot check only when the run publishes: `main` carries the release version for the
  commit a release is tagged on).
- **`publish-snapshot` / `publish-release`** build and sign everything, stage the Central files
  locally (`-DskipUpload=true deploy`, here plus the Gradle staging repository of the AARs) and end in
  `java/finalize-publication`: the collection of what `.github/release-assets.json` names, then
  `publication prepare --channel <channel>`, the one gate. It checks the version against the
  channel and `GITHUB_REF`, exact membership of the Central staging (every artifact with its own
  signature, no orphan, no unknown file; Maven metadata and checksums are ignored, Gradle's
  timestamped snapshot names are mapped back to `-SNAPSHOT`) and of the GitHub files against the
  contract, names GitHub would rename, byte equality of each Central file with its GitHub twin, and
  every signature with `gpg --verify`. It freezes `central/`, `github/` and `manifest.json`
  (commit, version, channel, size and SHA-256 per file), and only after the Actions upload of that
  package does the job output `assets_complete=true`.
- **The consumers** each `need` only that job and that output, never each other:
  `github-snapshot` / `github-release` (`java/publish-github`: attach the `github/` files; the rolling
  `snapshot` pre-release is serialized, prunes only after a complete upload and starts as a draft),
  `central-snapshot` / `central-release` (`java/publish-central`: the release as one Portal bundle
  with `publishingType=AUTOMATIC`, no validation polling; the snapshot through
  `maven-deploy-plugin:deploy-file`, serialized by a concurrency group and skipped when another run
  already transferred a newer commit), and `attest-snapshot` / `attest-release`
  (`java/attest-publication`: Sigstore over `github/*`). Each verifies the manifest after the
  download; none rebuilds or re-signs. A failed Central transfer leaves the GitHub release and the
  attestation in place, and the other way round.
