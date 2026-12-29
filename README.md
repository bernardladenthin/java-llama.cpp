<p align="center">
  <img src="docs/branding/java-llama-cpp.svg" alt="java-llama.cpp" width="720">
</p>

> [!NOTE]
> **No IDE or local setup required.** This repository is optimized for fully AI-assisted development using [Claude Code](https://claude.ai/code). No local toolchain, no IDE, nothing to install — everything works completely through Claude.

**AI:**  
[![Claude](https://img.shields.io/badge/Claude-D97757?logo=claude&logoColor=fff)](#)  
[![CodeRabbit Pull Request Reviews](https://img.shields.io/coderabbit/prs/github/bernardladenthin/java-llama.cpp?utm_source=oss&utm_medium=github&utm_campaign=bernardladenthin%2Fjava-llama.cpp&labelColor=171717&color=FF570A&label=CodeRabbit+Reviews)](https://coderabbit.ai)

**Build:**  
![Java 8+](https://img.shields.io/badge/Java-8%2B-informational)  
![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20macOS%20%7C%20Windows%20%7C%20Android-lightgrey)  
[![llama.cpp b13795](https://img.shields.io/badge/llama.cpp-%23b13795-informational)](https://github.com/ggml-org/llama.cpp/releases/tag/b13795)  
[![JPMS](https://img.shields.io/badge/JPMS-modular%20JAR-25A162)](https://openjdk.org/projects/jigsaw/)  
![JUnit](https://img.shields.io/badge/tested%20with-JUnit6-25A162)  
[![JSpecify](https://img.shields.io/badge/JSpecify-1.0.1%20%40NullMarked-25A162)](https://jspecify.dev)  
[![NullAway](https://img.shields.io/badge/NullAway-strict%20JSpecify-25A162)](https://github.com/uber/NullAway)  
[![Checker Framework](https://img.shields.io/badge/Checker%20Framework-Nullness-25A162)](https://checkerframework.org)  
[![Error Prone](https://img.shields.io/badge/Error%20Prone-12%20patterns%20at%20ERROR-25A162)](https://errorprone.info)  
[![Maven Enforcer](https://img.shields.io/badge/Maven%20Enforcer-strict-25A162)](https://maven.apache.org/enforcer/)  
[![Lombok](https://img.shields.io/badge/Lombok-1.18.48-bc3f3c)](https://projectlombok.org/)  
[![jqwik](https://img.shields.io/badge/tested%20with-jqwik-1f6feb)](https://jqwik.net)  
[![ArchUnit](https://img.shields.io/badge/tested%20with-ArchUnit-c71a36)](https://www.archunit.org)  
[![SpotBugs](https://img.shields.io/badge/analyzed%20with-SpotBugs-3b5998)](https://spotbugs.github.io)  
[![jcstress](https://img.shields.io/badge/tested%20with-jcstress-007396)](https://openjdk.org/projects/code-tools/jcstress/)  
[![Lincheck](https://img.shields.io/badge/tested%20with-Lincheck-7F52FF)](https://github.com/JetBrains/lincheck)  
[![vmlens](https://img.shields.io/badge/tested%20with-vmlens-ff6f00)](https://vmlens.com)  
[![JMH](https://img.shields.io/badge/benchmarked%20with-JMH-25A162)](https://openjdk.org/projects/code-tools/jmh/)  
[![Publish](https://github.com/bernardladenthin/java-llama.cpp/actions/workflows/publish.yml/badge.svg)](https://github.com/bernardladenthin/java-llama.cpp/actions/workflows/publish.yml)  
[![CodeQL](https://github.com/bernardladenthin/java-llama.cpp/actions/workflows/codeql.yml/badge.svg)](https://github.com/bernardladenthin/java-llama.cpp/actions/workflows/codeql.yml)  

**Build cache:**  
[![Build cache by Depot](https://img.shields.io/badge/build%20cache-Depot-FF5C35)](https://depot.dev)  

**Coverage:**  
[![Coverage Status](https://coveralls.io/repos/github/bernardladenthin/java-llama.cpp/badge.svg?branch=main)](https://coveralls.io/github/bernardladenthin/java-llama.cpp?branch=main)  
[![codecov](https://codecov.io/gh/bernardladenthin/java-llama.cpp/graph/badge.svg)](https://codecov.io/gh/bernardladenthin/java-llama.cpp)  
[![JaCoCo](https://img.shields.io/codecov/c/github/bernardladenthin/java-llama.cpp?label=JaCoCo&logo=java)](https://codecov.io/gh/bernardladenthin/java-llama.cpp)  
[![PIT Mutation](https://img.shields.io/badge/PIT%20mutation-100%25%20(value%2C%20exception%2C%20args%20%2B%205%20classes)-brightgreen)](https://github.com/bernardladenthin/java-llama.cpp/actions/workflows/publish.yml)  

**Quality:**  
[![Quality Gate](https://sonarcloud.io/api/project_badges/measure?project=bernardladenthin_java-llama.cpp&metric=alert_status)](https://sonarcloud.io/dashboard?id=bernardladenthin_java-llama.cpp)  
[![Code Smells](https://sonarcloud.io/api/project_badges/measure?project=bernardladenthin_java-llama.cpp&metric=code_smells)](https://sonarcloud.io/dashboard?id=bernardladenthin_java-llama.cpp)  
[![Security Rating](https://sonarcloud.io/api/project_badges/measure?project=bernardladenthin_java-llama.cpp&metric=security_rating)](https://sonarcloud.io/dashboard?id=bernardladenthin_java-llama.cpp)  

**Security:**  
<!--
Coverity Scan is not configured for this repository.
To enable, register the project at https://scan.coverity.com/ and add a badge
using the assigned ID:
[![Coverity Scan Build Status](https://scan.coverity.com/projects/<ID>/badge.svg)](https://scan.coverity.com/projects/<ID>)
-->
[![Known Vulnerabilities](https://snyk.io/test/github/bernardladenthin/java-llama.cpp/badge.svg?targetFile=pom.xml)](https://snyk.io/test/github/bernardladenthin/java-llama.cpp?targetFile=pom.xml)  
[![FOSSA Status](https://app.fossa.com/api/projects/git%2Bgithub.com%2Fbernardladenthin%2Fjava-llama.cpp.svg?type=shield)](https://app.fossa.com/projects/git%2Bgithub.com%2Fbernardladenthin%2Fjava-llama.cpp?ref=badge_shield)  
[![Dependencies](https://img.shields.io/librariesio/github/bernardladenthin/java-llama.cpp)](https://libraries.io/github/bernardladenthin/java-llama.cpp)  
[![OSV-Scanner](https://github.com/bernardladenthin/java-llama.cpp/actions/workflows/osv-scanner.yml/badge.svg)](https://github.com/bernardladenthin/java-llama.cpp/actions/workflows/osv-scanner.yml)  

**Package:**  
[![Maven Central](https://img.shields.io/maven-central/v/net.ladenthin/llama)](https://central.sonatype.com/artifact/net.ladenthin/llama)  
[![Snapshot](https://img.shields.io/badge/snapshot-latest-informational)](https://central.sonatype.com/repository/maven-snapshots/net/ladenthin/llama/)  
![Release Date](https://img.shields.io/github/release-date/bernardladenthin/java-llama.cpp)  
![Last Commit](https://img.shields.io/github/last-commit/bernardladenthin/java-llama.cpp)  

**License:**  
[![License](https://img.shields.io/badge/License-MIT-yellow)](./LICENSE)  

**Community:**  
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/12862/badge)](https://www.bestpractices.dev/projects/12862)  
[![Contribute with Gitpod](https://img.shields.io/badge/Contribute%20with-Gitpod-908a85?logo=gitpod)](https://gitpod.io/#https://github.com/bernardladenthin/java-llama.cpp)  
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/bernardladenthin/java-llama.cpp/badge)](https://scorecard.dev/viewer/?uri=github.com/bernardladenthin/java-llama.cpp)  
[![Dependabot](https://img.shields.io/badge/Dependabot-enabled-success?logo=dependabot)](./.github/dependabot.yml)  
[![Conventional Commits](https://img.shields.io/badge/Conventional%20Commits-1.0.0-yellow.svg)](https://www.conventionalcommits.org/en/v1.0.0/)  
[![Keep a Changelog](https://img.shields.io/badge/changelog-Keep%20a%20Changelog-blue)](https://keepachangelog.com/en/1.1.0/)  
[![SemVer](https://img.shields.io/badge/SemVer-2.0.0-blue)](https://semver.org/spec/v2.0.0.html)  
[![REUSE](https://api.reuse.software/badge/github.com/bernardladenthin/java-llama.cpp)](https://api.reuse.software/info/github.com/bernardladenthin/java-llama.cpp)  
[![Maintained?](https://isitmaintained.com/badge/resolution/bernardladenthin/java-llama.cpp.svg)](https://isitmaintained.com/project/bernardladenthin/java-llama.cpp)  
[![Issues](https://img.shields.io/github/issues/bernardladenthin/java-llama.cpp)](https://github.com/bernardladenthin/java-llama.cpp/issues)  
[![Pull Requests](https://img.shields.io/github/issues-pr/bernardladenthin/java-llama.cpp)](https://github.com/bernardladenthin/java-llama.cpp/pulls)  
[![GitHub Stars](https://img.shields.io/github/stars/bernardladenthin/java-llama.cpp?style=social)](https://github.com/bernardladenthin/java-llama.cpp/stargazers)  
[![Treeware](https://img.shields.io/badge/dynamic/json?color=brightgreen&label=Treeware&query=%24.total&url=https%3A%2F%2Fpublic.offset.earth%2Fusers%2Ftreeware%2Ftrees)](https://treeware.earth)  
[![Stand With Ukraine](https://raw.githubusercontent.com/vshymanskyy/StandWithUkraine/main/badges/StandWithUkraine.svg)](https://stand-with-ukraine.pp.ua)

# Java Bindings for [llama.cpp](https://github.com/ggerganov/llama.cpp)
> **Forked from** [kherud/java-llama.cpp](https://github.com/kherud/java-llama.cpp): many thanks to [@kherud](https://github.com/kherud) for the great work!

Inference of Meta's LLaMA model (and others) in pure C/C++.

**You are welcome to contribute**

1. [Features](#features)
2. [Quick Start](#quick-start)  
    2.1 [No Setup required](#no-setup-required)   
    2.2 [Setup required](#setup-required)
3. [Documentation](#documentation)  
    3.1 [Example](#example)  
    3.2 [Inference](#inference)  
    3.3 [Chat Completion](#chat-completion)  
    3.4 [Infilling](#infilling)  
    3.5 [Embeddings & Reranking](#embeddings--reranking)  
    3.6 [Raw JSON Endpoints](#raw-json-endpoints)  
    3.7 [Local agent: terminal, browser, IDE via ACP](#local-agent-terminal-browser-ide-via-acp)
4. [Android](#importing-in-android)
5. [Feature Ideas](#feature-ideas)

## Features

- Text completion (blocking and streaming) with full control over sampling parameters.
- OpenAI-compatible **chat completion** with automatic chat-template application, including streaming and tool/function calling support via the upstream server.
- **Embeddings** (single and native-batched via `embed(Collection<String>)`) and **reranking** for retrieval pipelines.
- **Runtime LoRA adapter control** — list the loaded adapters and change their scales at runtime without reloading the model (`getLoraAdapters()` / `setLoraAdapters(Map)`), the typed counterpart of the upstream `GET`/`POST /lora-adapters` endpoints.
- **Text-to-speech** (`TextToSpeech`) over llama.cpp's Qwen3-TTS pipeline (`mtmd_helper::gen_audio`), returning WAV audio.
- **In-JVM GGUF quantization** (`LlamaQuantizer`) over llama.cpp's `llama_model_quantize` — convert a GGUF to another quantization scheme without shelling out to `llama-quantize`.
- **Kolibri-1** (Aleph Alpha's German/English reasoning MoE, architecture `kolibri1`), supported by llama.cpp itself since b11709; GGUFs converted with upstream's converter. See [Kolibri-1](#kolibri-1-aleph-alpha).
- **Decision models** (`handleSystemOne`) — llama.cpp's TypeSafe-compatible `/v1/systemone` API: typed `choice` / `score` / `noul` questions about a state, answered with probabilities in one forward pass, no token generated (laya, julia-1, lev, openjev, kev, and since llama.cpp b11954 MiniCPM-OCR-Jev and LiquidAI's LFM3 d1 / d1-omni; vllm-sr's Decision 3.0 reads videos as well). See [Decision models](#decision-models-v1systemone).
- **Infilling** (fill-in-the-middle) for code models.
- **Tokenize / detokenize** and **JSON-schema → grammar** conversion.
- **Raw JSON endpoint handlers** mirroring the upstream llama.cpp HTTP server (`/completions`, `/v1/completions`, `/embeddings`, `/infill`, `/tokenize`, `/detokenize`).
- **Two runnable HTTP server modes, one entry point.** The classes jar's `Main-Class` is `ServerLauncher`, which dispatches on the `--jllama-openai-compat` flag. Without it, `jbang --deps net.ladenthin:llama:6.0.0:cpu-linux-x86-64 net.ladenthin:llama:6.0.0 -m model.gguf --port 9931` runs the full upstream llama.cpp server (embedded **WebUI**, every llama-server flag forwarded) hosted inside `libjllama` over JNI — no separate `llama-server.exe`. With it, the same line plus `--jllama-openai-compat --model model.gguf --port 9931` runs the Java-transport, zero-extra-dependency **OpenAI-compatible** server (`OpenAiCompatServer`, streaming SSE) instead. Both are also runnable directly by class name via `java -cp … net.ladenthin.llama.server.{NativeServer,OpenAiCompatServer}`; see [Running the server from Maven Central](#running-the-server-from-maven-central).
- **Model metadata** access (`getModelMeta()`) and **server management** (metrics, slot save/restore, runtime thread reconfiguration).
- **Conversation checkpoints** — `Session.checkpoint(...)` / `rewind(...)` / `fork(...)` branch and roll back a chat (KV-cache slot save/restore + transcript snapshot) without re-prefilling.
- **GGUF metadata inspection** without loading the model (`GgufInspector` — pure Java, reads header + key/value table only, big-endian aware).
- **Distributed inference over RPC** — offload a model's layers to llama.cpp RPC servers on other machines (`ModelParameters.setRpcServers(...)` / `--rpc host:port`), and serve this machine's devices to them with `RpcServer` (the in-JVM `rpc-server`). See [Distributed inference over RPC](#distributed-inference-over-rpc).
- **Local agent** ([`llama-atmosphere-agent`](llama-atmosphere-agent/), JDK 21+) — a fully offline agent on top of this library that reads and edits files and, if allowed, runs commands. One agent session, three ways to use it: a **terminal** (full console or line-oriented `--plain`, fine over SSH/PuTTY), a **browser** (`--web`, token-protected, loopback by default — reach it from elsewhere through an SSH tunnel), and **IDEs** over the [Agent Client Protocol](https://agentclientprotocol.com) (`--acp`: JetBrains IDEs and Zed natively, VS Code through an ACP extension). See [Local agent](#local-agent-terminal-browser-ide-via-acp).
- **Multi-model router mode** (`--models-dir` + per-request model selection, managed via the typed `RouterClient`) and **attach mode** (`NativeServer(LlamaModel, ...)` serves an already-loaded model over the full upstream HTTP frontend — one copy of the weights).
- **llama.cpp with fixes of our own** — the natives are built from the pinned llama.cpp release plus a series of patches: crashes that would end the JVM, wrong answers, and what embedding llama.cpp in a JVM needs. [`docs/patches.md`](docs/patches.md) lists every one in a sentence, with llama.cpp's own issue where there is one.
- **HTTPS built in** — model downloads from `https://` URLs (`--model-url`, `-hf`) and a TLS-capable embedded server (`--ssl-key-file`/`--ssl-cert-file`) on every desktop platform, with BoringSSL linked statically: no OpenSSL to install, and no dependency on one (Android and s390x ship without SSL).
- Pre-built native binaries for Linux (x86-64, aarch64, s390x), macOS (arm64, Metal included), Windows (x86-64, arm64) and Android (arm64, x86-64), plus GPU backends (CUDA, Vulkan, OpenCL, ROCm/HIP, SYCL, OpenVINO) — one natives jar each, loadable side by side and skipped when their vendor runtime is missing, so the model runs on the CPU modules; OpenVINO is opt-in (`-Dnet.ladenthin.llama.backend=openvino`). See [Choosing the natives jars](#choosing-the-natives-jars). Android additionally ships as the [`llama-android` AAR](#importing-in-android) with the optional `llama-kotlin` coroutines façade.

## Quick Start

Access this library via Maven (released versions on Maven Central). `llama-platform` brings
the classes plus the CPU natives of every desktop platform:

```xml
<dependency>
    <groupId>net.ladenthin</groupId>
    <artifactId>llama-platform</artifactId>
    <version>6.0.0</version>
    <type>pom</type>
</dependency>
```

(`<type>pom</type>` is required in Maven: `llama-platform` is a dependency list, not a jar.
In Gradle it is just `implementation("net.ladenthin:llama-platform:6.0.0")`.)

> [!NOTE]
> This layout starts with **6.0.0**. Up to 5.1.0, `net.ladenthin:llama` was one jar that
> carried the CPU natives of every platform, and each GPU classifier was a complete
> replacement for it. Upgrading from 5.1? Everything a 5.1 consumer has to change -- the
> dependency, the logging binding, the default port 9931 of both servers, renamed builder methods,
> slot file names, requests refused instead of dropped -- is listed in one place:
> [CHANGELOG.md, "Upgrading from 5.1"](CHANGELOG.md#upgrading-from-51).

There are multiple [examples](llama/src/test/java/examples).

### Try it with JBang, no project needed

[`examples/jbang/Chat.java`](examples/jbang/Chat.java) is a one-file console chat that
[JBang](https://www.jbang.dev) runs straight from the repository, with any JDK 8+ and a GGUF of an
instruction-tuned model:

```bash
jbang https://github.com/bernardladenthin/java-llama.cpp/blob/main/examples/jbang/Chat.java model.gguf
```

Its `//DEPS` lines name the classes jar and the CPU natives jar of every desktop platform (the jars
`llama-platform` names; JBang treats a `pom` dependency as a BOM and puts nothing of it on the
classpath), and the loader picks this machine's. Copy the file as a starting point; a GPU backend is
one more `//DEPS` line (see [Choosing the natives jars](#choosing-the-natives-jars)).

### Snapshot builds

A run of the Publish workflow on `main` started by hand with `publish_to_central` enabled publishes a snapshot to the [Sonatype Central snapshot repository](https://central.sonatype.com/repository/maven-snapshots/net/ladenthin/llama/); a push to `main` alone builds and tests but does not deploy.

To use the latest snapshot, add the repository and dependency to your `pom.xml`:

```xml
<repositories>
  <repository>
    <id>sonatype-snapshots</id>
    <url>https://central.sonatype.com/repository/maven-snapshots/</url>
    <snapshots><enabled>true</enabled></snapshots>
    <releases><enabled>false</enabled></releases>
  </repository>
</repositories>

<dependency>
    <groupId>net.ladenthin</groupId>
    <artifactId>llama-platform</artifactId>
    <version>6.1.0-SNAPSHOT</version>
    <type>pom</type>
</dependency>
```

No credentials are required — the repository is publicly readable.

### No Setup required

We support CPU inference for the following platforms out of the box:

- Linux x86-64, aarch64, s390x
- macOS aarch64 (Apple silicon, with Metal)
- Windows x86-64, aarch64
- Android aarch64, x86-64 (see [Importing in Android](#importing-in-android))

If any of these match your platform, you can include the Maven dependency and get started.

### Choosing the natives jars

`net.ladenthin:llama` is the Java classes only. The native code ships as separate jars of the
same artifact, selected by a Maven `<classifier>` of the form `<backend>-<os>-<arch>`, of two kinds:

- **One library jar per platform** (`cpu-<os>-<arch>`, `metal-macos-aarch64`): `libjllama` -- on
  Linux x86-64 / aarch64 / s390x, Windows and Android next to llama.cpp's and ggml's shared libraries
  (`libllama`, `libmtmd`, `libggml*`) and the CPU backend modules (one per instruction-set level, of
  which the best for the running CPU is loaded at start; a single one on Windows arm64), on macOS
  one static library with llama.cpp and ggml linked in. Exactly one is loaded, the one of
  the running platform; `llama-platform` collects them for every desktop platform.
- **GPU module jars** (`cuda13-…`, `rocm-…`, `sycl-…`, `vulkan-…`, `opencl-…`, `openvino-…`): each
  holds only ggml's backend module for that GPU (`libggml-cuda.so`, `ggml-vulkan.dll`, …). They are
  **additive**: the loader puts every GPU module jar of the platform next to the library (the opt-in
  OpenVINO jar only when `net.ladenthin.llama.backend` names it, see below), ggml loads
  each module whose vendor runtime is installed and registers its devices, and a module whose runtime
  is missing is skipped with a log line — the model then runs on the CPU, so a GPU jar on a machine
  without that GPU just works. Several GPU jars together are fine (llama.cpp lists every device they
  bring, the same GPU seen through two backends once). A module jar alone is not enough: it needs
  the library jar of its platform, **from the same release** — the loader compares the build stamp
  (`jllama-build.txt`, the llama.cpp tag) of every module jar with the library's and refuses a
  mismatch before loading anything, which the module's own export check at load time cannot see.

Each jar holds exactly one directory, `net/ladenthin/llama/<OS>/<ARCH>/<backend>/`, so **any
combination can share one classpath**. The start-up log names the library, the modules put in place
and the backends and devices ggml registered.

`llama-platform` is the classes jar plus the library jars of every desktop platform. For GPU
acceleration, add the module jar for your GPU next to it:

```xml
<dependency>
    <groupId>net.ladenthin</groupId>
    <artifactId>llama-platform</artifactId>
    <version>6.0.0</version>
    <type>pom</type>
</dependency>
<!-- Add any natives jar from the table below. Example shown: CUDA 13 on Linux x86-64. -->
<dependency>
    <groupId>net.ladenthin</groupId>
    <artifactId>llama</artifactId>
    <version>6.0.0</version>
    <classifier>cuda13-linux-x86-64</classifier>
</dependency>
```

To ship less, depend on `net.ladenthin:llama` (the classes) plus only the natives jars of the
platforms you target, e.g. `cpu-linux-x86-64`.

For one concrete machine worked through end to end -- which classifiers to take and which to skip,
how to point Maven at the right JDK first, and ready-to-run command lines for the built-in C++
server with its WebUI and for the agent in the terminal and the browser -- see
[`docs/windows-intel-core-ultra.md`](docs/windows-intel-core-ultra.md) (Windows x86-64 with an Intel
iGPU, the example being a Core Ultra 7 165U).

| Classifier | Backend | Target platform | Runtime requirement |
|---|---|---|---|
| `cpu-linux-x86-64` | CPU | Linux x86-64 | A JDK 8+ JVM; glibc ≥ 2.28 (manylinux_2_28: RHEL 8, Ubuntu 20.04, Debian 10 and later). Ships one CPU backend module per instruction-set level (x86-64 baseline, SSE4.2, AVX, AVX2, AVX-512, AVX-VNNI, AMX), of which ggml loads the best for the running CPU at start-up — a CPU without AVX2 works, and an AVX-512/AMX machine uses its kernels. |
| `cpu-linux-aarch64` | CPU | Linux aarch64 | glibc ≥ 2.28 (RHEL 8, Ubuntu 20.04, Debian 10, Amazon Linux 2023 and later) — built in the manylinux_2_28 image on an arm64 runner. Ships one CPU backend module per ARM feature level (armv8.0 up to armv9.2: dotprod, fp16, SVE, i8mm, SVE2, SME), chosen at start-up like the x86-64 ones. |
| `cpu-linux-s390x` | CPU | Linux s390x (IBM Z, big-endian) | A JDK 8+ JVM; glibc ≥ 2.28 (RHEL 8, Ubuntu 20.04, Debian 10 and later) on z13 or newer — cross-compiled against the manylinux_2_28 s390x image, so the floor of the other Linux CPU jars applies; CI loads it on RHEL 8.10. Three CPU modules, of which the best for the machine is loaded at start: `z13` (scalar), `z15` (vector, VXE2) and `z16` (VXE2 + NNPA); on a z16 the vector modules process prompts about 4.5x and generate about 4x faster than the scalar library of 6.0.x. (The 6.0.0 jar needed glibc 2.38 and did not load on RHEL 8/9 or Ubuntu 22.04.) |
| `cpu-windows-x86-64` | CPU | Windows x86-64 | A JDK 8+ JVM; **Windows 10 or newer**. Ships one CPU backend module per instruction-set level (as the Linux x86-64 jar: x86-64 baseline, SSE4.2, AVX, AVX2, AVX-512, AVX-VNNI, AMX), of which ggml loads the best for the running CPU at start-up. Built with clang, hybrid CRT: the STL and vcruntime are static (no `msvcp140.dll` / `vcruntime140.dll`, no VC++ redistributable), the Universal CRT is the OS one (`ucrtbase.dll`), so Microsoft's UCRT security updates apply. |
| `cpu-windows-aarch64` | CPU | Windows on ARM (Snapdragon X / Surface) | A JDK 8+ JVM; **Windows 10 or newer** on an ARMv8.2 CPU with the dot-product and FP16 extensions (every Snapdragon Windows 11 supports, from the 7c on; not the ARMv8.0 Snapdragon 835). Built natively on `windows-11-arm` with `clang-cl`, same hybrid CRT as the x86-64 jar; one CPU backend module (ggml builds no ARM variant set for Windows), so the Vulkan and OpenCL module jars can join it. |
| `metal-macos-aarch64` | Metal + CPU | macOS aarch64 (Apple silicon) | A JDK 8+ JVM. |
| `cpu-android-aarch64` / `cpu-android-x86-64` | CPU | Android | The libraries of the [`llama-android` AAR](#importing-in-android) (with the CPU modules, aarch64 one per ARM feature level), which is how an app gets them: bionic finds `libjllama`'s siblings and the CPU modules by soname in the app's native-library directory, so these jars cannot be loaded from the classpath on Android, and the loader says so. |
| `cuda13-linux-x86-64` | CUDA 13 | Linux x86-64 with NVIDIA GPU | NVIDIA driver + CUDA 13 runtime libraries (`libcudart.so.13`, `libcublas.so.13`). **The driver must be new enough for CUDA 13.5** -- see the note below. |
| `cuda13-windows-x86-64` | CUDA 13 | Windows x86-64 with NVIDIA GPU | NVIDIA driver + CUDA 13 Toolkit (`cudart64_13.dll`, `cublas64_13.dll`, `cublasLt64_13.dll` on `PATH`). **The driver must be new enough for CUDA 13.5** -- see the note below. |
| `vulkan-linux-x86-64` | Vulkan | Linux x86-64 with a Vulkan 1.2+ GPU (NVIDIA / AMD / Intel) | A Vulkan runtime (`libvulkan.so.1`), which current GPU drivers install. The most portable Linux GPU option. glibc ≈ 2.39 (built on `ubuntu-24.04`). |
| `vulkan-linux-aarch64` | Vulkan | Linux aarch64 with a Vulkan 1.2+ GPU | A Vulkan runtime (`libvulkan.so.1`). glibc ≥ 2.39. |
| `vulkan-windows-x86-64` | Vulkan | Windows x86-64 with a Vulkan 1.2+ GPU | A Vulkan runtime (`vulkan-1.dll`), which current GPU drivers install. The most portable Windows GPU option. |
| `vulkan-windows-aarch64` | Vulkan | Windows on ARM (Snapdragon X) with a Vulkan 1.2+ GPU | A Vulkan runtime (`vulkan-1.dll`), which current GPU drivers install. Built natively on `windows-11-arm` with `clang-cl`, like upstream's Windows arm64 Vulkan release. |
| `opencl-windows-x86-64` | OpenCL | Windows x86-64 with an OpenCL 2.0+ GPU | A vendor OpenCL ICD (`OpenCL.dll`). The GGML OpenCL backend is Adreno-tuned; on desktop GPUs CUDA or Vulkan are better supported. |
| `opencl-windows-aarch64` | OpenCL (Adreno) | Windows on ARM (Snapdragon X) | The Adreno driver's OpenCL ICD (`OpenCL.dll`). Optional: Qualcomm's Adreno binary kernel library (`adreno-opencl-kernels.dll`, faster MoE kernels on X2 GPUs, from the Qualcomm Software Center under Qualcomm's license) on `PATH`, or next to `ggml-opencl.dll` when the natives come from a directory (`net.ladenthin.llama.lib.path`); it is not shipped, and without it the module runs its builtin kernels. |
| `opencl-android-aarch64` | OpenCL (Adreno) | Android aarch64 with Adreno GPU | A device OpenCL ICD (`libOpenCL.so`); see also the `llama-android-opencl` AAR. Optional: an app may package Qualcomm's `libadreno-opencl-kernels.so` in its own `jniLibs/arm64-v8a`; it is not shipped, and without it the module runs its builtin kernels. |
| `rocm-linux-x86-64` | ROCm / HIP | Linux x86-64 with AMD GPU | An AMD ROCm **10** runtime (`libamdhip64.so`, `librocblas.so`, `libhipblas.so`) — built against ROCm 10.0 (TheRock), like upstream llama.cpp; every GPU TheRock builds for Linux, Instinct included (gfx900/gfx906/gfx90c/gfx1153 best effort — built, but not release-ready in ROCm 10). |
| `rocm-windows-x86-64` | ROCm / HIP | Windows x86-64 with AMD GPU | The AMD ROCm **10** runtime DLLs (`amdhip64_7.dll`, `hipblas.dll` and what they load, `rocblas.dll` among them) on `PATH`. **An installed Adrenalin driver has an `amdhip64_7.dll` of its own in `System32`, which Windows searches before `PATH`**; upstream therefore puts `amdhip64_7.dll`, `rocm_kpack.dll` and `amd_comgr.dll` of ROCm 10 next to its executables, which here is the directory of `java.exe` (llama.cpp issue 26929, not measured with this library); every Radeon target TheRock builds for Windows, gfx900 through RDNA4 (gfx900/gfx906/gfx90c/gfx1153 best effort). |
| `sycl-linux-x86-64` | SYCL (Intel oneAPI, fp16) | Linux x86-64 with Intel GPU (Arc / iGPU) | The Intel oneAPI 2026 runtime (`setvars.sh`: SYCL, MKL, oneDNN, TBB) and the Level Zero loader (`libze_loader.so.1`, part of Intel's GPU driver stack). fp16 accumulation, as upstream's SYCL release builds. |
| `sycl-windows-x86-64` | SYCL (Intel oneAPI, fp16) | Windows x86-64 with Intel GPU (Arc / iGPU) | The Intel oneAPI 2026 runtime DLLs on `PATH` (`sycl9.dll`, `mkl_sycl_blas.6.dll`, `dnnl.dll`, `tbb12.dll`) and `ze_loader.dll` from Intel's graphics driver. A 2025.x runtime (`sycl8.dll`) no longer loads the module. |
| `openvino-linux-x86-64` | OpenVINO | Linux x86-64 with an Intel GPU or NPU | **Opt-in** (see the note below): the jar does nothing until `-Dnet.ladenthin.llama.backend=openvino` names it. The Intel OpenVINO **2026.5.1** runtime (`setupvars.sh`; the module asks for that release's `libopenvino.so.2651`, so another OpenVINO version does not open it; `toolkit=` in the jar's `jllama-build.txt` names the version a module was built with) **and an OpenCL ICD loader** (`libOpenCL.so.1`, package `ocl-icd-libopencl1` -- the OpenVINO archive does not ship it; without it the module silently does not open). |
| `openvino-windows-x86-64` | OpenVINO | Windows x86-64 with an Intel GPU or NPU | **Opt-in** (see the note below): the jar does nothing until `-Dnet.ladenthin.llama.backend=openvino` names it. The Intel OpenVINO **2026.5.1** or later runtime DLLs on `PATH` (the OS supplies `OpenCL.dll`). |

> [!NOTE]
> No vendor runtime is bundled; it comes from the GPU driver or toolkit on the host. The GPU
> module jars are validated **build-only** in CI (GitHub runners have no GPU): the smoke jobs put
> every GPU module of the platform next to the library and see ggml skip each one for lack of a
> runtime, so end-to-end GPU inference is verified locally / on self-hosted hardware. A module
> whose runtime is installed but finds no device (e.g. the CUDA toolkit without an NVIDIA GPU)
> simply registers none -- **with two measured exceptions, both described below.** `-Dnet.ladenthin.llama.backend=<a>,<b>` restricts the modules put in
> place to the named ones (`cpu` for none) and fails loud when a named jar is not on the
> classpath; unset, every GPU module jar on the classpath is used except the opt-in `openvino` one
> (see below).

> [!NOTE]
> **Two GPU modules that see the same GPU use it once.** With `cuda13-windows-x86-64` and
> `vulkan-windows-x86-64` on the classpath, ggml registers an NVIDIA GPU twice, as `CUDA0` and as a
> `Vulkan` device. llama.cpp then skips the second entry by its PCI id ("skipping device Vulkan0 …
> already using device CUDA0 … with the same id"). The first registered backend wins, which is CUDA,
> and the whole model goes to `CUDA0`. An integrated GPU next to a discrete one is not used either
> way. Measured on a published 6.0.0 set (an RTX 3070 Laptop GPU and an AMD iGPU), the three sets
> perform the same: [`docs/benchmarks/gpu-module-jars.md`](docs/benchmarks/gpu-module-jars.md),
> section 3. **The device numbering is not stable across module sets:** with only the Vulkan module,
> the RTX is `Vulkan1` and the iGPU `Vulkan0`; with CUDA loaded as well, Vulkan lists the RTX as
> `Vulkan0`. A `--device` / `setDevices(...)` name is only valid for the set of modules it was read
> from, so re-read the device list in the log after adding or removing a GPU jar.

> [!IMPORTANT]
> **Two GPU jars need more than their runtime, and both were found by measurement rather than by
> reading the code** ([`docs/benchmarks/gpu-module-jars.md`](docs/benchmarks/gpu-module-jars.md)).
>
> **CUDA: the module ships native code for Turing through Blackwell, and a GPU outside that set
> needs a driver new enough for CUDA 13.5.** `sm_75` (T4, RTX 20xx), `sm_80` (A100), `sm_86`,
> `sm_89`, `sm_90` (H100), `sm_100` and Blackwell are compiled in, so those GPUs do not depend on
> the driver at all; anything newer falls back to the module's PTX, which the driver must be able to
> compile. **A driver too old for that does not fall back to the CPU -- it ends the process**: ggml
> calls `abort()`, which no Java `catch` can intercept, and it happens even with `-ngl 0`, because
> having the jar on the classpath is enough for the backend to register and the device to be used
> during setup whatever the layer count says.
>
> That was measured the hard way. On a Tesla T4 with driver 595.91.07 the previous module, which
> shipped Turing as PTX only, aborted the JVM in all three configurations; the same AMI, driver and
> GPU with native `sm_75` code runs cleanly and gives **20.6x prompt processing and 7.0x generation**
> over the CPU baseline. If you run a GPU generation newer than the list above and cannot control the
> driver, keep the jar off the classpath or pass `-Dnet.ladenthin.llama.backend=cpu`.
>
> **OpenVINO is opt-in, and that is why.** On a host *without* an Intel accelerator its CPU plugin
> opens perfectly well and contributes a device, so llama.cpp prefers it -- measured on an Intel
> Sapphire Rapids machine at **21.7x slower prompt processing and 336x slower generation** than the
> CPU modules (481.3/33.6 down to 22.2/**0.1** tokens per second, i.e. about ten seconds per token).
> It therefore breaks the premise every other module jar keeps ("a module that cannot help is
> skipped") in both directions: it also fails to open at all without an OpenCL ICD loader
> (`libOpenCL.so.1`, package `ocl-icd-libopencl1`), which its own runtime archive does not include.
> So its jar on the classpath does nothing until `net.ladenthin.llama.backend` names it, and the
> loader says so on stderr.
>
> **The OpenCL modules keep compiled programs on disk.** ggml-opencl caches every OpenCL program it
> builds, the last flash-attention ones too since llama.cpp b13641 (upstream #35535), so the next start
> skips the driver's compile: under `%LOCALAPPDATA%\llama.cpp\cl-cache` on Windows (else `%APPDATA%`,
> then `%TEMP%`), and below the temporary directory on Android (`<tmp>/llama.cpp/cl-cache`, no cache
> when there is none). `GGML_OPENCL_KERNEL_CACHE_DIR` names another directory, and `0`, `off`, `none`,
> `disable` or `disabled` turn the cache off. Since b13683 (upstream #35699) a flash-attention program the
> driver could not build is remembered there too and not tried again until the driver changes; delete the
> directory to retry it. It concerns `opencl-windows-x86-64`,
> `opencl-windows-aarch64`, `opencl-android-aarch64` and the `llama-android-opencl` AAR.
>
> **Vulkan is the one that behaves exactly as designed** and is the recommended portable choice:
> without an ICD it is skipped, with throughput identical to the CPU baseline (201.8/24.1 against
> 202.2/24.1 on the same machine).

> [!NOTE]
> On the **module path** each natives jar is an automatic module
> (`net.ladenthin.llama.natives.<classifier>`, with `_` for `-`) that nothing requires, so
> resolve them with `--add-modules ALL-MODULE-PATH` (or keep the natives jars on the
> classpath).

> [!NOTE]
> A JVM gives a native library to **one class loader**. Two web applications of one servlet
> container, or two plugins with class loaders of their own, cannot each load `net.ladenthin:llama`:
> the second fails with "already loaded in another classloader". Put the jars into a class loader
> both share (the container's own `lib` directory, a common parent loader) instead.

> [!NOTE]
> Android `armeabi-v7a` (32-bit ARM) is **not** published. Only 64-bit
> Android binaries are shipped: `aarch64` (devices) and `x86_64`
> (emulators, Chromebooks, x86-64 Android hardware) as the `cpu-android-*`
> natives jars and in the `llama-android` AAR, plus `aarch64` as
> `opencl-android-aarch64`. 32-bit Android devices are unsupported
> by the released artifacts.
>
> The minimum required Android version is **API 28 (Android 9.0 Pie)**.
> Devices running Android 8.1 (API 27) or earlier are not supported.

### Running the server from Maven Central

There is no all-in-one jar to download: the natives are modular, and every combination of them is
a classpath Maven resolves. The classes jar's `Main-Class` is `ServerLauncher`, so the
[embedded server](#native-server-with-the-built-in-webui-nativeserver) starts straight from the
coordinates with [JBang](https://www.jbang.dev) — the library jar of your platform, plus any GPU
module jars, as `--deps`:

```bash
# CPU only (Linux x86-64; cpu-windows-x86-64, metal-macos-aarch64, ... for the others)
jbang --deps net.ladenthin:llama:6.0.0:cpu-linux-x86-64 net.ladenthin:llama:6.0.0 -m model.gguf --port 9931
# with a GPU backend -- several may be named, ggml uses the ones whose runtime is installed
jbang --deps net.ladenthin:llama:6.0.0:cpu-linux-x86-64,net.ladenthin:llama:6.0.0:vulkan-linux-x86-64 \
    net.ladenthin:llama:6.0.0 -m model.gguf --port 9931 -ngl 99
```

Every llama-server flag works, the WebUI included; add `--jllama-openai-compat` to run the Java
[OpenAI-compatible server](#openai-compatible-http-server) instead. With Maven, from a checkout,
[`examples/server/pom.xml`](examples/server/pom.xml) depends on `llama-platform` and carries one
profile per GPU module jar, named after its classifier:

```bash
mvn -f examples/server/pom.xml exec:java -Dexec.args="-m model.gguf --port 9931"                      # CPU
mvn -f examples/server/pom.xml -P cuda13-linux-x86-64 exec:java -Dexec.args="-m model.gguf -ngl 99"   # + CUDA
# a local jar-with-dependencies of exactly that combination, for a machine without Maven
mvn -f examples/server/pom.xml -P assembly,cuda13-linux-x86-64 package
java -jar examples/server/target/llama-server-6.0.0-jar-with-dependencies.jar -m model.gguf -ngl 99
```

The GitHub Release of a version attaches the Maven artifacts themselves — the classes jar, every
natives jar, the poms, sources and javadoc, the two Android AARs and the agent's jar (not
`llama-ffm`'s, which is on Central only), each with the detached GPG `.asc` that signed it for
Central — plus the signed llama.cpp source archive the natives were built from
(`llama.cpp-b<nnnn>-jllama-<version>-src.tar.gz`), and nothing else; a jar of every backend of every
platform would be the opposite of modular natives.

### Setup required

If none of the above listed platforms matches yours, or you want a GPU backend no module jar exists
for (e.g. ROCm on Linux aarch64), you have to compile the library yourself.

This consists of two steps: 1) Compiling the libraries and 2) putting them in the right location.

##### Library Compilation

First, have a look at [llama.cpp](https://github.com/ggerganov/llama.cpp/blob/master/docs/build.md) to know which build arguments to use (e.g. for CUDA support).
Most build options of llama.cpp work the same way for this project; the ones it pins are overridden whatever you pass: `GGML_NATIVE` is always OFF, the x86 instruction-set flags are fixed at the Haswell level (AVX2, no AVX-512) in the default static build, `GGML_OPENMP` is OFF on Linux and Android, and `GGML_RPC` is ON with `GGML_RPC_RDMA` OFF.
You then have to run the following commands in the `llama/` module directory (the native core lives
there; the repository root is just the Maven reactor aggregator):

```shell
cd llama       # the native core module
mvn compile    # don't forget this line
cmake -B build # the library; on Linux and Windows add -DJLLAMA_BACKEND_DL=ON for the modular layout their jars ship
cmake --build build --config Release
```

> [!TIP]
> Downloading a model from Java (`ModelParameters#setModelUrl(String)`, `setHfRepo(String)`) needs no build option: the build links BoringSSL statically and fetches `https://` URLs out of the box (not on Android, s390x or a Linux SYCL build). `-DLLAMA_CURL` is deprecated upstream and ignored. The download runs at the load, through llama.cpp's own models handler, which also reads `LLAMA_ARG_HF_REPO`, `LLAMA_ARG_MODEL_URL` and `LLAMA_ARG_DOCKER_REPO` from the JVM's environment, as `llama-server` does: set there, they apply to every load (`-hf` takes the place of an explicit `setModel`). A Hugging Face repository of presets (a `preset.ini` at its root) is a set of models and is refused by a `LlamaModel`; `NativeServer` serves it in router mode.

The library is put in a directory matching your platform and backend, which appears in the cmake output. For example:

```shell
-- Backend 'cpu' - installing files to /java-llama.cpp/llama/src/main/natives/net/ladenthin/llama/Linux/x86_64/cpu
```

`mvn test` puts that directory on the test classpath; `mvn -P natives package` turns it into a
natives jar (in CI, together with every other platform's).

A GPU backend is not an argument of this build: it is a ggml module next to a modular library. Build
the library above with `-DJLLAMA_BACKEND_DL=ON` (Linux and Windows, x86-64 and aarch64; on Windows
x86-64 with plain clang, `-DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++`), then the module
in a build directory of its own, which writes into the same natives tree: e.g.
`cmake -B build-cuda -DJLLAMA_MODULE_ONLY=ON -DGGML_CUDA=ON` and
`cmake --build build-cuda --config Release` (likewise `GGML_VULKAN`, `GGML_HIP`, `GGML_SYCL`,
`GGML_OPENCL`, `GGML_OPENVINO`). A plain `cmake -B build -DGGML_CUDA=ON` writes its library into the
`cuda13/` directory, from which the classpath loader takes no library; such a build loads only
through `-Dnet.ladenthin.llama.lib.path=<that directory>`.

#### Library Location

The loader looks for a **natives directory** -- the `jllama` library (`jllama.dll`, `libjllama.so`,
`libjllama.dylib`) together with the files next to it: on the modular platforms ggml's shared
libraries and the CPU backend modules, any GPU backend modules, and the three list files
`jllama-build.txt`, `jllama-files.txt` and (on Windows) `jllama-extras.txt`. It searches in this
order and stops at the first directory from which the library loads (a directory whose library
fails to load is reported on stderr and the next place is tried; on Android,
`System.loadLibrary("jllama")`, which finds the AAR's `jni/`, is tried between the first two):

- **net.ladenthin.llama.lib.path**: one directory you name, `-Dnet.ladenthin.llama.lib.path=/path/to/directory`.
  This is the "natives outside Maven" path, see the next section.
- **java.library.path**: every entry of the JVM's library path is tried as a natives directory
  (`System.out.println(System.getProperty("java.library.path"))` prints them). Use this to install
  the natives as system libraries. Mind what the default holds: on Windows the JVM puts every `PATH`
  directory and the current directory (`.`) into it, on Linux `LD_LIBRARY_PATH`, so a `jllama.dll` /
  `libjllama.so` in one of those wins over the natives jars -- one somebody else could write there is
  loaded into your process. Where that matters, start the JVM with an explicit
  `-Djava.library.path=` (empty, or directories only you can write) or name the natives directory with
  `net.ladenthin.llama.lib.path`.
- The **natives jars** on the classpath: the library directory of your platform plus every GPU
  module directory found, extracted into the temp directory and loaded from there, as described in
  [Choosing the natives jars](#choosing-the-natives-jars).

The first two load **the same way as the third, minus the extraction**: the files
`jllama-extras.txt` names are loaded first (on Windows `ggml-base.dll`, `ggml.dll`, `llama.dll` and
`mtmd.dll`, which `jllama.dll` imports and which the system loader does not look for next to the
DLL), then the
library; ggml then loads every backend module that lies in the directory. The start-up line
`[jllama] native backend '<backend>' loaded from <directory> ...` says which branch loaded what.

#### Natives outside Maven: the natives directory

Every natives jar is a zip holding exactly one directory, so the natives can be used without Maven
resolving them onto a classpath -- next to an application, in a Docker image layer, in a directory
an application-control policy allows, or as sidecar files of a native image. The contract:

> A natives directory is the content of `net/ladenthin/llama/<OS>/<ARCH>/<backend>/` of a **library
> jar** (`cpu-<os>-<arch>`, `metal-macos-aarch64`), optionally plus the files of **GPU module jars** of
> the same platform and the same version, copied flat into that directory. The loader loads it from
> `net.ladenthin.llama.lib.path` exactly like from the classpath: extras first, then the library,
> and ggml loads the modules next to it.

Getting a natives jar on its own: it is an ordinary Maven artifact, so any of these works

```bash
# Maven: copy one classifier jar into a directory (any artifact repository you resolve from)
mvn dependency:copy -Dartifact=net.ladenthin:llama:6.0.0:jar:cpu-linux-x86-64 -DoutputDirectory=.
# or unpack it straight away
mvn dependency:unpack -Dartifact=net.ladenthin:llama:6.0.0:jar:cpu-linux-x86-64 -DoutputDirectory=natives
# plain HTTP: Maven Central's layout is <group path>/<artifact>/<version>/<artifact>-<version>-<classifier>.jar
curl -LO https://repo1.maven.org/maven2/net/ladenthin/llama/6.0.0/llama-6.0.0-cpu-linux-x86-64.jar
unzip llama-6.0.0-cpu-linux-x86-64.jar 'net/ladenthin/llama/*'
```

Then start the JVM with the classes jar (and its dependencies, Jackson and SLF4J) on the classpath
and the directory named:

```bash
java -cp 'llama-6.0.0.jar:lib/*' -Dnet.ladenthin.llama.lib.path=natives/net/ladenthin/llama/Linux/x86_64/cpu MyApp
```

To add a GPU backend, unpack its module jar the same way and copy the files of its directory
(`net/ladenthin/llama/Linux/x86_64/cuda13/` for example) **flat** into the library's directory: the
module library next to the CPU set; its `jllama-files.txt` and, if it ships one, its
`jllama-extras.txt` (a vendor loader it needs preloaded) are appended to the library's files of the
same name rather than copied over them; its own `jllama-build.txt` and `jllama-sbom.json`
are not needed (the module and the library must come from the same `net.ladenthin:llama` version,
which the loader checks when the jars are on the classpath and you check by taking both from the same
version here). What the directory tells you: `jllama-build.txt` names the llama.cpp tag and commit,
this project's version and commit, the [carried patches](docs/patches.md), the compiler and the
toolkit; `jllama-sbom.json` is the same as a CycloneDX bill of materials; `LlamaModel.getJllamaBuildInfo()`
returns the keys at run time (from the same record compiled into the library, without `signed`, where the
directory has no `jllama-build.txt` -- on Android, for one), and a tag that differs from the classes jar's pin is reported on
stderr at start. `net.ladenthin.llama.backend` has no effect on a directory (ggml loads every module
that lies in it); the loader says so when it is set. Nothing is extracted and nothing is written:
the directory may be read-only.

**The directory is also a C library.** On the modular platforms (Linux x86-64 / aarch64, Windows, Android) it holds
upstream's own `libllama` / `libmtmd` / `libggml*` as shared libraries built from this project's
patched source -- the same files and symbols as upstream's release zips, usable with upstream's
`llama.h` / `mtmd.h` / `ggml.h` -- and on every platform `libjllama` exports this project's own
**C API** (`jllama_api.h`, shipped in the directory, with the import library `jllama.lib` on
Windows): everything the Java API offers -- model loading, chat and raw completions, streaming,
embeddings, rerank, tokenisation, metrics and slots, LoRA, the embedded HTTP server, the RPC
server, text to speech, quantisation, fine-tuning, logging -- callable from C, Rust or Python without a JVM, and from Java 22+ without JNI; the Java entry
points are shells over the same functions. See
[docs/c-api.md](docs/c-api.md).

**Java 22+ without JNI: `net.ladenthin:llama-ffm`.** The same C API through the Foreign Function
and Memory API ([`llama-ffm/README.md`](llama-ffm/README.md)): `FfmLlamaModel`, `FfmNativeServer`,
`FfmRpcServer`, `FfmTextToSpeech` and `Jllama` over the same natives jars (loaded by the core's
loader, so `llama-platform` and the GPU module jars apply unchanged), JSON in and out, the core's
exceptions. Java 22 or newer, `--enable-native-access=ALL-UNNAMED`; not for Android.

The CI smoke of every desktop platform runs this path on the published jars (unpacked into a
directory, started with `lib.path` and no natives jar on the classpath), so a release cannot ship
with the directory mode broken on a platform.

#### System Properties Reference

Every `net.ladenthin.llama.*` system property recognised by the library, deep-scanned from the source. Runtime properties are resolved through `LlamaSystemProperties`; test-only properties are declared in the test sources (`TestConstants`) and consumed by individual test classes.

| Property | Default | Scope | Consumer | Description |
|---|---|---|---|---|
| `net.ladenthin.llama.lib.path` | unset (falls back to `java.library.path`, then the natives jars) | runtime | `LlamaLoader` | A natives directory (see [Natives outside Maven](#natives-outside-maven-the-natives-directory)): the `jllama` library with the files next to it, loaded with the same logic as from the natives jars but without extraction. Checked first. Set with `-Dnet.ladenthin.llama.lib.path=/path/to/dir`. |
| `net.ladenthin.llama.tmpdir` | unset (falls back to `java.io.tmpdir`) | runtime | `LlamaLoader` | Directory the natives are extracted into, one subdirectory per backend and build (`jllama-backend-<backend>-<key>`). It is kept across runs: the next start of the same build compares each file with the jar and copies nothing; a directory of a build that is no longer on the classpath is removed by a later start once it is 10 minutes old. Point it elsewhere when the default temp directory is on a slow or policy-restricted volume. |
| `net.ladenthin.llama.osinfo.architecture` | unset (uses `os.arch`) | runtime | `OSInfo` | Override for the architecture string used to locate the bundled library inside the JAR. Useful when `os.arch` reports an unexpected value (e.g. inside dockcross / chrooted environments). |
| `net.ladenthin.llama.backend` | unset (every GPU module jar on the classpath is put next to the library, except the opt-in `openvino` one) | runtime | `LlamaLoader` | A comma-separated filter over the GPU module jars (e.g. `vulkan`, `cuda13,vulkan`): only the named modules are put in place, `cpu` (or `metal`) names none, and an opt-in module (`openvino`) is used only when named; a named module whose jar is not on the classpath, or an unknown name, fails the load. The library jar is never a choice — it is the one of the running platform. See [Choosing the natives jars](#choosing-the-natives-jars). |
| `net.ladenthin.llama.test.ngl` | `43` for the general suite; `0` for `ToolCallingIntegrationTest`, `TtsIntegrationTest` and `ReactorIntegrationTest` | test | Model-backed integration tests | Number of GPU layers used during testing. Pin to `0` on CPU-only hosts: `mvn test -Dnet.ladenthin.llama.test.ngl=0`. The tool test also selects device `none` at zero layers so Metal/CUDA is not initialized. |
| `net.ladenthin.llama.text.model` | `models/codellama-7b.Q2_K.gguf` (tests self-skip if missing) | test | `LlamaModelTest` and most model-backed tests (`TestConstants.MODEL_PATH`) | Path to the main text-generation GGUF. Most tests only need an instruct-capable model; a few assertions are tuned to the CI model. |
| `net.ladenthin.llama.draft.model` | `models/AMD-Llama-135m-code.Q2_K.gguf` (tests self-skip if missing) | test | Speculative-decoding tests and the tests that need a small, fast model (`TestConstants.DRAFT_MODEL_PATH`) | Path to the draft GGUF. |
| `net.ladenthin.llama.reasoning.model` | `models/Qwen3-0.6B-Q4_K_M.gguf` (tests self-skip if missing) | test | Reasoning-budget tests (`TestConstants.REASONING_MODEL_PATH`) | Path to a thinking model (one that emits a thinking block). |
| `net.ladenthin.llama.rerank.model` | `models/jina-reranker-v1-tiny-en-Q4_0.gguf` (tests self-skip if missing) | test | Reranking tests (`TestConstants.RERANKING_MODEL_PATH`) | Path to a reranker GGUF (must load with `enableReranking()`). |
| `net.ladenthin.llama.tool.model` | `models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf` (test self-skips if missing) | test | `ToolCallingIntegrationTest` | Path to a tool-capable GGUF used to verify required blocking and streaming tool calls. The default matches the Qwen2.5 model in upstream llama.cpp's tool-call test matrix. |
| `net.ladenthin.llama.nomic.path` | `models/nomic-embed-text-v1.5.f16.gguf` (test self-skips if missing) | test | `LlamaEmbeddingsTest#testNomicEmbedLoads` | Path to a Nomic embedding model (`nomic-embed-text-v1.5.f16.gguf` or a compatible BERT-family encoder). Regression test for upstream issue #98 (BERT-encoder `result_output` assertion). |
| `net.ladenthin.llama.vision.model` | `models/SmolVLM-500M-Instruct-Q8_0.gguf` (test self-skips if missing) | test | `MultimodalIntegrationTest` | Path to a vision-capable model GGUF. Any vision-capable GGUF works; CI default is `SmolVLM-500M-Instruct-Q8_0.gguf`. |
| `net.ladenthin.llama.vision.mmproj` | `models/mmproj-SmolVLM-500M-Instruct-Q8_0.gguf` (test self-skips if missing) | test | `MultimodalIntegrationTest` | Matching mmproj GGUF for the vision model. |
| `net.ladenthin.llama.vision.image` | `llama/src/test/resources/images/test-image.jpg` (a CC-BY-4.0 / MIT-granted photo committed to the repo) | test | `MultimodalIntegrationTest` | Visual prompt image. Any png/jpeg/gif works (webp too where llama.cpp's video decoder, `ffmpeg`, is installed: llama.cpp decodes WebP as a video of one frame); the extension drives MIME detection. |
| `net.ladenthin.llama.decision.model` | `models/tinylaya-for-testing-Q8_0.gguf` | test | `SystemOneIntegrationTest` | Path to a decision model GGUF (laya, julia-1, lev, openjev, kev, MiniCPM-OCR-Jev, LFM3 d1, ...) for the `/v1/systemone` tests of `LlamaModel.handleSystemOne`; the default is upstream's own test model (`ggml-org/tinylaya-for-testing-gguf`, in CI's set). While the file is missing only the rejection of a non-decision model runs. |
| `net.ladenthin.llama.mtp.model` | `models/small-test-f16.gguf` | test | `MtpDraftIntegrationTest` | Path to a GGUF with a trained multi-token-prediction head for speculative decoding with `--spec-type draft-mtp`; the default is llama.cpp's own server CI fixture (`ggml-org-dev/small-test`, a 95M Qwen3.5, in CI's set). The test self-skips while the file is missing. |
| `net.ladenthin.llama.audio.model` | `models/Llama-3.2-1B-Instruct-Q4_K_M.gguf` (CI's Ultravox pair) | test | `AudioInputIntegrationTest` (llama.cpp discussion #13759) | Path to an audio-input model GGUF (e.g. Ultravox, Qwen2.5-Omni). |
| `net.ladenthin.llama.audio.mmproj` | `models/mmproj-ultravox-v0_5-llama-3_2-1b-f16.gguf` | test | `AudioInputIntegrationTest` | Matching audio mmproj (encoder) GGUF. |
| `net.ladenthin.llama.audio.input` | `src/test/resources/audios/sample.wav` (committed) | test | `AudioInputIntegrationTest` | `.wav`/`.mp3` audio prompt clip; the extension drives format detection. |
| `net.ladenthin.llama.tts.model` | `models/Qwen3-TTS-12Hz-1.7B-Base-Q4_K_M.gguf` (test self-skips if missing) | test | `TtsIntegrationTest` | Path to the Qwen3-TTS backbone (text) GGUF. Any Qwen3-TTS-family model works; CI default is `Qwen3-TTS-12Hz-1.7B-Base-Q4_K_M.gguf`. |
| `net.ladenthin.llama.tts.mmproj` | `models/mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf` (test self-skips if missing) | test | `TtsIntegrationTest` | Path to the matching Qwen3-TTS mmproj GGUF (speaker encoder + code predictor + code2wav decoder); CI default is `mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf`. |
| `net.ladenthin.llama.tts.template.model` | `models/LFM3-Audio-2B-Q4_0.gguf` (test self-skips if missing) | test | `TtsChatTemplateIntegrationTest` | Path to a TTS backbone GGUF whose chat templates include a `"tts"` one, LFM3-Audio (e.g. `LFM3-Audio-2B-Q4_0.gguf` of `LiquidAI/LFM3-Audio-2B-GGUF`): the synthesis speaks the prompt rendered from that template with language and voice. |
| `net.ladenthin.llama.tts.template.mmproj` | `models/mmproj-LFM3-Audio-2B-Q8_0.gguf` (test self-skips if missing) | test | `TtsChatTemplateIntegrationTest` | Path to its mmproj (e.g. `mmproj-LFM3-Audio-2B-Q8_0.gguf`). |
| `net.ladenthin.llama.tts.pipeline.model` | unset (test self-skips) | test | `TtsPipelineIntegrationTest` | Path to the backbone GGUF of a speech pipeline outside CI's set (Drama-3, Soprano): what every pipeline has to do whatever its sample rate, voices and voice cloning are. |
| `net.ladenthin.llama.tts.pipeline.mmproj` | unset (test self-skips) | test | `TtsPipelineIntegrationTest` | Path to its mmproj. |
| `net.ladenthin.llama.tts.pocket.model` | `models/pocket-tts-english.gguf` (test self-skips if missing) | test | `PocketTtsIntegrationTest` | Path to a Pocket TTS backbone; CI's is the pair without voice cloning of `macolomb/pocket-tts-without-voice-cloning`, which ships predefined voices. The same contract as `TtsPipelineIntegrationTest`. |
| `net.ladenthin.llama.tts.pocket.mmproj` | `models/mmproj-pocket-tts-english.gguf` (test self-skips if missing) | test | `PocketTtsIntegrationTest` | Path to its mmproj. |
| `net.ladenthin.llama.tts.chatterbox.model` | `models/chatterbox-Q8_0.gguf` (test self-skips if missing) | test | `ChatterboxIntegrationTest` | Path to a Chatterbox backbone; CI's is the multilingual `ggml-org/chatterbox-GGUF`. The same contract. |
| `net.ladenthin.llama.tts.chatterbox.mmproj` | `models/mmproj-chatterbox-F16.gguf` (test self-skips if missing) | test | `ChatterboxIntegrationTest` | Path to its mmproj. |
| `net.ladenthin.llama.tts.zonos.model` | `models/ZONOS3-Mini-Q8_0.gguf` (test self-skips if missing) | test | `ZonosTtsIntegrationTest` | Path to a ZONOS3 backbone (`ggml-org/ZONOS3-Mini-GGUF`), the pipeline with delivery control; the same contract plus speed and loudness. |
| `net.ladenthin.llama.tts.zonos.mmproj` | `models/mmproj-ZONOS3-Mini-F32.gguf` (test self-skips if missing) | test | `ZonosTtsIntegrationTest` | Path to its mmproj. |
| `net.ladenthin.llama.tts.kokoro.model` | `models/Kokoro-82M-F32.gguf` (test self-skips if missing) | test | `KokoroTtsIntegrationTest` | Path to a Kokoro backbone (`ggml-org/Kokoro-82M-GGUF`), a pipeline that writes the whole utterance in one pass; the speech pipeline contract. |
| `net.ladenthin.llama.tts.kokoro.mmproj` | `models/mmproj-Kokoro-82M-F16.gguf` (test self-skips if missing) | test | `KokoroTtsIntegrationTest` | Path to its mmproj. |
| `net.ladenthin.llama.tts.tinyvoca.model` | `models/tiny-voca-F32.gguf` (test self-skips if missing) | test | `TinyVocaTtsIntegrationTest` | Path to a tiny-voca backbone (`ggml-org/tiny-voca-GGUF`), the same kind of pipeline at 4.5M parameters; the speech pipeline contract. |
| `net.ladenthin.llama.tts.tinyvoca.mmproj` | `models/mmproj-tiny-voca-F32.gguf` (test self-skips if missing) | test | `TinyVocaTtsIntegrationTest` | Path to its mmproj. |
| `net.ladenthin.llama.realtime.model` | `models/LFM3-Audio-2B-Q4_0.gguf` (test self-skips if missing) | test | `RealtimeNativeServerIntegrationTest` | Path to a model that holds a spoken conversation on `NativeServer`'s `/v1/realtime` (audio in, text and audio out), CI's is LFM3-Audio. |
| `net.ladenthin.llama.realtime.mmproj` | `models/mmproj-LFM3-Audio-2B-Q8_0.gguf` (test self-skips if missing) | test | `RealtimeNativeServerIntegrationTest` | Path to its mmproj (e.g. `mmproj-LFM3-Audio-2B-Q8_0.gguf`). |
| `net.ladenthin.llama.train.model` | `models/stories260K.gguf` (test self-skips if missing) | test | `LlamaTrainerIntegrationTest` | Path to the model the fine-tuning smoke trains. Must be **F32**: `llama_set_param` skips every other tensor type, so a quantized model would train only its F32 tensors (the norms), not its matrices. |
| `net.ladenthin.llama.model.path` | the `reasoning.model` path (`models/Qwen3-0.6B-Q4_K_M.gguf`; tests self-skip if missing) | test | `IdleSleepWakeIntegrationTest`, `SessionForkRewindIntegrationTest` | Path to the model these two tests load; unset, they use the reasoning model. |
| `net.ladenthin.llama.server.model` | the `text.model` path (`models/codellama-7b.Q2_K.gguf`) | test | `examples.OpenAiServerExample` (a `@Disabled` demo, run by hand) | GGUF the demo's OpenAI-compatible endpoint serves. |
| `net.ladenthin.llama.server.port` | `9931` | test | `examples.OpenAiServerExample` | Port of the demo's endpoint. |

The other modules read their own test properties (`net.ladenthin.llama.ffm.model`, `net.ladenthin.llama.langchain4j.*`), documented in [`llama-ffm/README.md`](llama-ffm/README.md) and [`llama-langchain4j/README.md`](llama-langchain4j/README.md).

The test-model defaults are exactly CI's model set (`.github/models.csv`, URLs included; `bash .github/fetch-models.sh [feature ...]` downloads it and checks every file's SHA-256), so a model downloaded into `models/` is found without any property; the properties only point a test at another file. `MultimodalIntegrationTest` self-skips when any of the three `vision.*` paths is missing, so a partial setup (just the vision model + the committed image, no mmproj) lets the test class load without erroring. `AudioInputIntegrationTest` self-skips the same way over the three `audio.*` properties. `TtsIntegrationTest` likewise self-skips unless both `tts.model` and `tts.mmproj` paths exist, and `LlamaTrainerIntegrationTest` unless `train.model` (default `models/stories260K.gguf`, an **F32** model) does.

## Documentation

### Example

This is a short example on how to use this library:

```java
public class Example {

    public static void main(String... args) throws IOException {
        ModelParameters modelParams = new ModelParameters()
                .setModel("models/mistral-7b-instruct-v0.2.Q2_K.gguf")
                .setGpuLayers(43);

        String system = "This is a conversation between User and Llama, a friendly chatbot.\n" +
                "Llama is helpful, kind, honest, good at writing, and never fails to answer any " +
                "requests immediately and with precision.\n";
        BufferedReader reader = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
        try (LlamaModel model = new LlamaModel(modelParams)) {
            System.out.print(system);
            String prompt = system;
            while (true) {
                prompt += "\nUser: ";
                System.out.print("\nUser: ");
                String input = reader.readLine();
                prompt += input;
                System.out.print("Llama: ");
                prompt += "\nLlama: ";
                InferenceParameters inferParams = new InferenceParameters(prompt)
                        .withTemperature(0.7f)
                        .withMiroStat(MiroStat.V2)
                        .withStopStrings("User:");
                for (LlamaOutput output : model.generate(inferParams)) {
                    System.out.print(output);
                    prompt += output;
                }
            }
        }
    }
}
```

Also have a look at the other [examples](llama/src/test/java/examples).

### Inference

There are multiple inference tasks. In general, `LlamaModel` is stateless, i.e., you have to append the output of the 
model to your prompt in order to extend the context. If there is repeated content, however, the library will internally
cache this, to improve performance.

```java
ModelParameters modelParams = new ModelParameters().setModel("/path/to/model.gguf");
InferenceParameters inferParams = new InferenceParameters("Tell me a joke.");
try (LlamaModel model = new LlamaModel(modelParams)) {
    // Stream a response and access more information about each output.
    for (LlamaOutput output : model.generate(inferParams)) {
        System.out.print(output);
    }
    // Calculate a whole response before returning it.
    String response = model.complete(inferParams);
    // Embeddings need a model loaded with enableEmbedding(), see "Embeddings & Reranking" below.
}
```

> [!NOTE]
> Since llama.cpp allocates memory that can't be garbage collected by the JVM, `LlamaModel` is implemented as an
> AutoClosable. If you use the objects with `try-with` blocks like the examples, the memory will be automatically
> freed when the model is no longer needed. This isn't strictly required, but avoids memory leaks if you use different
> models throughout the lifecycle of your application.

### Chat Completion

For chat models, build a list of role/content pairs and let the library apply the model's chat template.
`chatComplete()` returns the full response, `generateChat()` streams tokens, and `chatCompleteText()` returns
just the text content of the assistant message.

```java
List<Pair<String, String>> messages = new ArrayList<>();
messages.add(new Pair<>("user", "Write a haiku about Java."));

InferenceParameters inferParams =
        new InferenceParameters("").withMessages("You are a helpful assistant.", messages);

try (LlamaModel model = new LlamaModel(modelParams)) {
    // Streaming
    for (LlamaOutput output : model.generateChat(inferParams)) {
        System.out.print(output);
    }
    // Or blocking, returns the OpenAI-compatible JSON envelope
    String json = model.chatComplete(inferParams);
    // Or just the assistant text
    String text = model.chatCompleteText(inferParams);
}
```

Reasoning/thinking models can receive custom Jinja template variables via
`ModelParameters#setChatTemplateKwargs(Map)`.

### Vision / Multimodal Chat

Load a vision-capable GGUF with its matching projector, then place text and image parts in the
same user message. Images may come from a file, raw bytes, a data URI, or an HTTP(S) URL:

```java
ModelParameters modelParams = new ModelParameters()
        .setModel("models/SmolVLM-500M-Instruct-Q8_0.gguf")
        .setMmproj("models/mmproj-SmolVLM-500M-Instruct-Q8_0.gguf");

ChatMessage message = ChatMessage.userMultimodal(
        ContentPart.text("Describe this image in one short sentence."),
        ContentPart.imageFile(Paths.get("photo.jpg")));

try (LlamaModel model = new LlamaModel(modelParams)) {
    String answer = model.chatCompleteText(InferenceParameters.empty()
            .withMessages(Collections.singletonList(message))
            .withNPredict(64));
    System.out.println(answer);
}
```

The same multipart `messages[].content` shape works through `ChatRequest` and the embedded
OpenAI-compatible `/v1/chat/completions` server. For a strictly CPU-only run, use
`setDevices("none").setMmprojOffload(false)` in addition to `setGpuLayers(0)`; projector offload
has its own upstream default.

**How many tokens an image costs.** A projector with a dynamic resolution (Qwen-VL and the others
llama.cpp resizes by pixel count) scales an image to fit its token budget; one with a fixed input size
ignores it. Since llama.cpp b13013 most of the former cap an image below what the model
supports, because the projector reserves its compute buffer once, at load, for the largest image it
takes -- the Qwen-VL family at 2116 tokens (46 by 46 merged patches) where the model's own limit is
4096, Gemma 4 at 280 instead of 1120; the load logs "image max tokens is capped to ... by default, the
model supports up to ...". `setImageMaxTokens(int)` (`--image-max-tokens`) raises the budget again, at
the cost of that buffer, and a lower value shrinks it: the projectors that warmed up with a smaller image
before b13013 reserve their whole default budget at load now, which matters on a small GPU or a phone.
`setImageMinTokens(int)` sets the floor (Qwen-VL logs a recommendation of 1024 for grounding tasks); a
floor above the default maximum is lowered to it unless `setImageMaxTokens` raises the maximum too.
`setMtmdBatchMaxTokens(int)` sets how many image tokens the server encodes at once.

On a multi-GPU host the projector can be placed independently of the weights with
`setMmprojDevice("CUDA1")` (llama.cpp `--mmproj-device`, added upstream in b10541). Exactly one
device may be named; the literal `"none"` keeps the projector on the CPU. `OpenAiCompatServer`'s CLI
accepts the same flag as `-mmdev`/`--mmproj-device`, and `NativeServer` forwards it verbatim like
every other llama-server flag.

`setMmprojDevice(...)` and `setMmprojOffload(...)` write the **same** upstream field
(`common_params::mmproj_use_gpu`), so where they disagree the outcome would depend on argv order —
and the rendered argv keeps each option at the position where it was first set (a `LinkedHashMap`),
so a later call does not necessarily come last. The builder therefore
resolves the two genuinely ambiguous combinations by dropping the earlier call, and leaves the rest
alone:

| Combination | Resolves to | Builder behaviour |
|---|---|---|
| named device + `setMmprojOffload(true)` | `(use_gpu=true, device)` in either order | both kept — no clash |
| named device + `setMmprojOffload(false)` | order-dependent | **last call wins** |
| `"none"` + `setMmprojOffload(true)` | order-dependent | **last call wins** |
| `"none"` + `setMmprojOffload(false)` | `(use_gpu=false)` in either order | both kept when `"none"` is set last; `setMmprojOffload(false)` after it drops the `"none"` (same end state) |

So a multi-GPU projector pin survives an explicit `setMmprojOffload(true)`; only a call that would
actually contradict the other is dropped. If you need a device after disabling offload, call
`setMmprojDevice` last.

**Video input** is one more content part. llama.cpp samples the frames of a video and gives them to
the vision projector as images, with a timestamp between them, so every model loaded with a vision
`--mmproj` takes video (`LlamaModel.supportsVideo()`):

```java
ChatMessage message = ChatMessage.userMultimodal(
        ContentPart.text("What happens in this video?"),
        ContentPart.videoFile(Paths.get("clip.mp4")));   // or videoBytes(bytes, "video/mp4"), videoUrl(url)

try (LlamaModel model = new LlamaModel(modelParams)) {
    System.out.println(model.supportsVideo()); // true
    System.out.println(model.chatCompleteText(InferenceParameters.empty()
            .withMessages(Collections.singletonList(message))
            .withNPredict(64)));
}
```

- **It needs `ffmpeg` and `ffprobe` on the machine.** This library decodes nothing itself: llama.cpp runs
  the two programs as child processes and reads the frames from them. They are found on `PATH`, or in
  the directory `setVideoFfmpegDir(String)` names -- which an application server or a container image
  often needs. Without them a request with a video is refused as invalid (`InvalidRequestException`,
  `400` on the HTTP servers) and the model keeps answering other requests.
- **On Android, and wherever no `ffmpeg` can be run, the frames come from a `VideoDecoder`** given to
  the model: `new LlamaModel(parameters, null, decoder)`. The interface (`callback.VideoDecoder` /
  `VideoStream`: open the bytes, describe the video, deliver frame after frame as RGB) is the door
  for a media library that is there anyway -- this project implements no codec. The `llama-android`
  AAR brings the one for Android, `MediaRetrieverVideoDecoder`, over the platform's
  `MediaMetadataRetriever`; see [Importing in Android](#importing-in-android). A model loaded with a
  decoder uses it instead of ffmpeg on every platform.
- **Every container and codec that `ffmpeg` reads** works; the MIME type of `videoBytes` is not what
  decides it. `videoUrl` takes a `data:video/...;base64,` URI, an `http(s)` URL of a public address
  (`allowPrivateMediaUrls()` for others) or a `file://` URL naming a file below the directory
  `setMediaPath(String)` (`--media-path`) names, as `imageUrl` does.
- **The frame rate decides the cost.** `setVideoFps(float)` (default 4 per second) is how many frames
  per second reach the model, each as many prompt tokens as an image of its size;
  `setVideoTimestampInterval(long)` is how often a `[1m05.00s]` timestamp is put between them. A minute
  at the default is 240 images -- size the context for it or lower the rate.
- **An image the image reader refuses goes to `ffmpeg` too.** llama.cpp hands every media file that is
  neither audio nor an image mtmd's image decoder (Wuffs since b13206, stb_image before) reads to the video decoder, so on a machine with `ffmpeg` a corrupt
  or exotic image (a GIF the decoder refuses, say) is read after all, as a video of one frame, and `ffmpeg` parses
  whatever bytes a client sent. A server that should take images only can name an empty directory with
  `setVideoFfmpegDir(String)` (`--video-ffmpeg-dir`): a refused image then stays refused.
- The part is sent as `{"type":"video_url","video_url":{"url":...}}`; llama.cpp reads its own
  `input_video` (`{"data": ...}`) the same way. `OpenAiCompatServer` forwards both and reports
  `modalities.video` in `GET /props`; the LangChain4j adapter maps `VideoContent`.

**Audio input** works identically — load an audio-capable model (Ultravox, Qwen2.5-Omni, …) with its
audio `--mmproj` and add a `ContentPart.audioFile(...)` (or `inputAudio(bytes, "wav"|"mp3")`) part. It
serializes to the OpenAI `input_audio` content part and routes through the same `mtmd` pipeline:

```java
ModelParameters modelParams = new ModelParameters()
        .setModel("models/ultravox-v0_5-llama-3_2-1b.gguf")
        .setMmproj("models/mmproj-ultravox-v0_5-llama-3_2-1b-f16.gguf");

ChatMessage message = ChatMessage.userMultimodal(
        ContentPart.text("Transcribe the audio."),
        ContentPart.audioFile(Paths.get("speech.wav")));

try (LlamaModel model = new LlamaModel(modelParams)) {
    System.out.println(model.supportsAudio()); // true
    String answer = model.chatCompleteText(InferenceParameters.empty()
            .withMessages(Collections.singletonList(message))
            .withNPredict(64));
    System.out.println(answer);
}
```

**Transcription** is llama.cpp's `/v1/audio/transcriptions` without HTTP: `handleTranscriptions(audio, requestJson)`
lets the model's chat template choose the prompt (its ASR preset: LFM3's "Perform ASR in German.", Qwen3-ASR's
context turn, a generic instruction otherwise) and answers upstream's transcript object. The request is the
route's form fields as JSON (`language`, `prompt`, `response_format` `json`, `temperature`, `max_tokens`, any
chat field), or `null`; the C API's `jllama_transcriptions` and `FfmLlamaModel.transcriptions` are the same call.
`streamTranscriptions(audio, requestJson, eventSink)` streams it as the route does with `"stream": true`:
`transcript.text.delta` events whose deltas add up to the text, then the `transcript.text.done` object (C API
`jllama_transcriptions_stream_request`, received with `jllama_chat_completions_stream_receive`; FFM
`transcriptionsStream`).

```java
byte[] clip = Files.readAllBytes(Paths.get("speech.wav"));
String transcript = model.handleTranscriptions(clip, "{\"language\": \"de\", \"max_tokens\": 128}");
// {"type": "transcript.text.done", "text": "...", "usage": {"input_tokens": ..., "output_tokens": ...}}
```

`LlamaModel.supportsVision()` / `supportsAudio()` / `supportsVideo()` report which modalities the loaded projector enables.
`getModelMeta()` adds what llama.cpp derives from it: `supportsChat()` (false only for a
text-to-speech-only model), `supportsAudioGeneration()` (speech output, the embedded server's
`POST /tts`) and `supportsAudioStream()` (realtime transcription, `/v1/realtime`), and from the chat
template `supportsReasoningEffort()` and `getReasoningEffortLevels()`: the `reasoning_effort` levels the
template renders differently (llama.cpp b11954), so a client offers only the settings that change
something. Since b12624 `none` is one of them when the template renders it, and a request with
`reasoning_effort: none` then passes it to the template; otherwise `none` only turns thinking off.
`InferenceParameters.withReasoningEffort(String)` sets the level of a request, and `OpenAiCompatServer`
forwards an OpenAI request's `reasoning_effort` the same way; a level the template raises on is refused
as an `InvalidRequestException` naming the levels it supports. Since llama.cpp b13586 four chat formats
name their levels themselves although their templates render any level: gpt-oss and llm-jp low, medium and
high, Muse Glimmer 1.0 low to xhigh, Olala none to high; another level is refused the same way, and a
`none` they do not name renders the template's default level.

### Tool Calling

Use a tool-aware instruct model and enable Jinja when loading it. A typed request can either return
the model's tool calls through `chat`, or execute registered handlers through `chatWithTools` until the model produces a normal assistant
response or `ChatRequest#withMaxToolRounds(int)` chat calls (default 8) have been made; the last
response is then returned as it is, tool calls included:

```java
ToolDefinition weather = new ToolDefinition(
        "get_weather",
        "Get the current weather for a city",
        "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},"
                + "\"required\":[\"city\"]}");

ChatRequest request = ChatRequest.empty()
        .appendMessage("user", "What is the weather in Paris?")
        .appendTool(weather)
        .withToolChoice("auto")
        .withParallelToolCalls(Boolean.FALSE);

Map<String, ToolHandler> handlers = Collections.singletonMap(
        "get_weather", argumentsJson -> "{\"temperature_c\":21,\"condition\":\"sunny\"}");

try (LlamaModel model = new LlamaModel(new ModelParameters()
        .setModel("models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf")
        .enableJinja())) {
    ChatResponse response = model.chatWithTools(request, handlers);
    System.out.println(response.getFirstContent());
}
```

`tool_choice` is the OpenAI-compatible string form (`auto`, `none`, or `required`);
`withToolChoiceFunction("name")` names the one tool the model must call (on `ChatRequest` and on
`InferenceParameters`, which also has `withAllowedTools(mode, names...)`, OpenAI's `allowed_tools`). In
`chatWithTools` a choice that forces a call -- `required` or a named tool -- holds for the first round; the
rounds after it run with `auto`, so that the model can answer the tool results. Set
`parallel_tool_calls` to `false` when handlers should be issued one at a time. Handler failures and
unknown tool names are returned to the model as valid `{"error":"..."}` tool-result JSON.

With `none`, a named function or `allowed_tools`, llama.cpp also **tells the model** so: a sentence is appended to
the last user message (b13625; plain `auto` and `required` leave the prompt as it was). It is not part of the
conversation you send back, so the next turn evaluates the prompt again from that message on.
`ModelParameters.setPromptHints(false)` turns it off for the model, `InferenceParameters.withPromptHints(false)` or
the request field `prompt_hints` for one request.

**Deferred tools** (llama.cpp b11940): `new ToolDefinition(name, description, schema, true)` withholds
a tool from the system prompt (`"defer_loading": true`) until a message names it with
`ContentPart.toolReference(name)`, typically the result of a tool-search tool,
`ChatMessage.toolResult(callId, ContentPart.toolReference("buy"))`. A catalogue of tools then costs
prompt only for the ones the model actually asks for. The template decides what deferred means: LFM3's
renders the referenced definition at that point, a template without the notion renders deferred tools
like any other.

### Infilling

Set both `InferenceParameters#withInputPrefix(String)` and `InferenceParameters#withInputSuffix(String)`;
`complete`, `completeWithStats` and `generate` then format the prompt around the model's fill-in-the-middle tokens,
exactly as `handleInfill` does (an optional `withPrompt` is appended to the prefix). A request with only one of
the two fields is an `InvalidRequestException`, a model without FIM tokens a `LlamaException`.

### Embeddings & Reranking

Load the model with `enableEmbedding()` (or `enableReranking()`) and call `embed(String)` to get a sentence
embedding, or `rerank(query, documents...)` to get relevance scores.

```java
ModelParameters modelParams = new ModelParameters()
        .setModel("/path/to/embedding-model.gguf")
        .enableEmbedding();
try (LlamaModel model = new LlamaModel(modelParams)) {
    float[] embedding = model.embed("Embed this sentence");
    // Batch form: one native dispatch for many inputs, results in request order.
    List<float[]> embeddings = model.embed(Arrays.asList("First sentence", "Second sentence"));
}
```

`embedParts` embeds the parts of one text with the whole text as their context ("late chunking"): a sentence that
says "it" is embedded knowing what the sentence before was about. The text is evaluated once and pooled per part.
It needs mean, cls or last pooling, and the text has to fit one physical batch (`setUbatchSize`).

```java
String text = "Berlin is the capital of Germany. It has 3.7 million inhabitants.";
List<float[]> sentences = model.embedParts(text, Arrays.asList(TextPart.of(0, 33), TextPart.of(34, 65)));
```

### Kolibri-1 (Aleph Alpha)

[Kolibri-1](https://huggingface.co/Aleph-Alpha/Kolibri-1) is Aleph Alpha's 78B-parameter Mixture-of-Experts
reasoning model for German and English (about 3.5B parameters active per token, Apache-2.0). llama.cpp supports
the architecture since b11709 ([ggml-org/llama.cpp#30673](https://github.com/ggml-org/llama.cpp/pull/30673)), and
this library has carried it as a patch before that (`0016-model-kolibri1.patch`, dropped at the b11760 bump). Use a
GGUF converted with upstream's `convert_hf_to_gguf.py` at b11709 or later: the GGUFs the two community ports
published earlier were written before upstream's converter existed, and the dropped patch tolerated metadata
upstream does not: [Hob-forge/Kolibri-1-GGUF](https://huggingface.co/Hob-forge/Kolibri-1-GGUF) uses a
pre-tokenizer name upstream does not know (`kolibri1`) and a tied output, both refused at load (its other
gating-function value is not checked there; on its own it would abort the process when the context is
created); [Eliasfpv28/Kolibri-1-Q3_K_S-GGUF](https://huggingface.co/Eliasfpv28/Kolibri-1-Q3_K_S-GGUF) uses
upstream's gating value and pre-tokenizer and loads only if it carries every key upstream requires (not
verified here). Since b13172 ([ggml-org/llama.cpp#34301](https://github.com/ggml-org/llama.cpp/pull/34301))
upstream calls the model Bienenelfe-1: its converter writes the architecture `bienenelfe1`, and GGUFs of the old
name `kolibri1` load as before. The embedded chat template handles reasoning and
Hermes-style tool calls; for a split GGUF, point the model path at the first part.

```java
ModelParameters params = new ModelParameters()
        .setModel("/models/Kolibri-1-Q4_K_M.gguf")
        .setCtxSize(32768)
        .enableJinja();
try (LlamaModel model = new LlamaModel(params)) {
    ChatResponse answer = model.chat(ChatRequest.empty()
            .appendMessage("user", "Warum ist der Himmel blau?"));
}
```

The model is large (the Q4_K_M file is 47.5 GB) and runs from system RAM on the CPU, or partly offloaded to a
GPU. Upstream's implementation is checked numerically against Aleph Alpha's reference on tiny random models in
every C++ test run of this project (`test_kolibri1.cpp`); the real model was not run in this project's CI.

### Decision models (`/v1/systemone`)

A decision model answers typed questions about a state without generating text: each question is
evaluated in one forward pass and returns probabilities. `handleSystemOne` takes and returns
llama.cpp's TypeSafe-compatible `/v1/systemone` JSON, served by the upstream handler itself (the full
request/response description is in upstream's `tools/server/README.md`). The native server serves the
same endpoint at `POST /v1/systemone`, in attach mode too.

```java
try (LlamaModel model = new LlamaModel(new ModelParameters().setModel("/path/to/laya.gguf"))) {
    String answers = model.handleSystemOne("{"
            + "\"state\": \"I was charged twice for my order and nobody replied.\","
            + "\"questions\": {"
            + "  \"route\":   {\"type\": \"choice\", \"instructions\": \"Which team?\","
            + "                \"criteria\": {\"billing\": null, \"shipping\": null}},"
            + "  \"urgency\": {\"type\": \"score\", \"instructions\": \"How urgent?\","
            + "                \"criteria\": [\"can wait\", \"today\", \"right now\"]},"
            + "  \"angry\":   {\"type\": \"noul\", \"instructions\": \"Is the customer angry?\"}}}");
    // {"answers": {"route": {"choice": "billing", "probabilities": {...}, ...}, ...}, "usage": {...}}
}
```

A model that is not a decision model throws a `LlamaException` ("This model is not a decision model").

With a vision projector (`setMmproj`) many decision models look at images as well: `"images"` is an array of data
URLs. vllm-sr's Decision 3.0 (`vllm-d3`) also reads videos, in `"videos"` or as `video_url` parts of a
state made of chat messages: two frames a second, at most 32 over the whole video, at most 196 tokens for a pair of
frames. The frames come from the `ffmpeg` program, or from the `VideoDecoder` the model was loaded with. The whole
prompt of such a model has to fit into one physical batch (`setUbatchSize`).

### Runtime LoRA adapter control

Adapters loaded at model-load time (`addLoraAdapter(...)` / `addLoraScaledAdapter(...)`, optionally
`setLoraInitWithoutApply()` to start disabled) can be listed and re-scaled at runtime without
reloading the model — the typed counterpart of the upstream `GET`/`POST /lora-adapters` endpoints:

```java
ModelParameters modelParams = new ModelParameters()
        .setModel("models/base.gguf")
        .addLoraScaledAdapter("models/adapter.gguf", 1.0f);
try (LlamaModel model = new LlamaModel(modelParams)) {
    List<LoraAdapter> adapters = model.getLoraAdapters();      // [{id=0, path=..., scale=1.0}]
    model.setLoraAdapter(0, 0.5f);                             // re-scale at runtime
    model.setLoraAdapters(Collections.emptyMap());             // disable all adapters
}
```

Per the upstream contract, a scale update lists the adapters to keep active — any adapter missing
from the map is set to scale `0` (disabled). A slot whose cache was computed under other scales clears
it at its next request, so no answer mixes old and new adapters (upstream does the same since
llama.cpp b12431, #30367). The host-memory prompt cache (`--cache-ram`, on by default) records the
adapters of every state since b12498 and loads only the states of the adapters a request runs with. A
slot file records them too (`patches/0021`: a section after the state, each adapter's path and
scale), so a restored slot counts as computed under the scales it was saved with -- in another
process as well, matched by the adapter's path. A file without the section (saved by a model
without adapters, or by llama.cpp itself) counts as computed under none, which the first request
with adapters clears; a file saved under an adapter the model has not loaded is refused by the
adapter's path (unless its scale was 0, which is no adapter at all), and so is a file whose sections
cannot be read up to the LoRA config. Mind the files written before the section existed (up to 6.0.x)
and by llama.cpp's own server: they carry no LoRA config either, so a state saved under adapters there
counts as computed under none -- reused by a server without adapters (or with every adapter at
scale 0) although it holds the adapters' effect. Save such slots again with this version.

### Text-to-Speech

`TextToSpeech` synthesizes audio from text over llama.cpp's upstream Qwen3-TTS pipeline
(`mtmd_helper::gen_audio`). It is a separate `AutoCloseable` native type (not a `LlamaModel`)
because TTS loads its own **model pair**: a backbone (text) GGUF and an mmproj GGUF bundling the
speaker encoder, code predictor, and code2wav decoder. `synthesize(String)` returns a 16-bit WAV
byte stream at the pipeline's sample rate and channel count: 24&nbsp;kHz mono for Qwen3-TTS and most
others, 44.1&nbsp;kHz for ZONOS3 and MiniMax Music 3, 48&nbsp;kHz for YuE2 and VoxCPM2, stereo for
YuE2 and MiniMax Music 3.

```java
try (TextToSpeech tts = new TextToSpeech(
        "models/qwen3-tts-backbone.gguf", "models/qwen3-tts-mmproj.gguf")) {
    byte[] wav = tts.synthesize("Hello from llama dot c p p.");
    Files.write(Paths.get("out.wav"), wav);
}
```

Add `(modelPath, mmprojPath, gpuLayers, threads)` to offload to the GPU, or
`synthesize(text, maxFrames, topK, seed)` for explicit sampling, or the full
`synthesize(text, speakerReferenceAudioPath, language, maxFrames, topK, seed)` overload for
voice cloning from a reference clip. `supportsSpeakerReference()` says whether the loaded pair can
clone a voice (Qwen3-TTS, Chatterbox, Fish Audio S2, ZONOS3, VoxCPM2 and Drama-3 can, as can Pocket TTS, each
when its projector carries the voice encoder -- CI's Chatterbox and ZONOS3 projectors do, its Pocket TTS
projector does not; a pair that cannot refuses a reference clip with an `InvalidRequestException`, as it does a voice it does not have). `getVoices()` lists the predefined voices of a model that ships some (Pocket TTS
without voice cloning, LFM3-Audio); such a model speaks with the one named as `voice`, or with the
first of the list. As with `LlamaModel`, native memory is not GC-managed — use
try-with-resources or call `close()`.

A model whose GGUF carries a `"tts"` chat template, **LFM3-Audio** (`LiquidAI/LFM3-Audio-2B-GGUF`,
llama.cpp b11941), speaks the prompt rendered from that template, as upstream's `/tts` route and
`llama-tts` do; `synthesize(text, speakerReferenceAudioPath, language, voice, maxFrames, topK, seed)`
adds its voice preset (`"female"`, the default, or `"male"`), and its language is a code (`"en"`,
`"de"`, ...; empty for the template's default). It clones no voice, and it samples its frames with
the settings of its model card rather than `topK`:

```java
try (TextToSpeech tts = new TextToSpeech(
        "models/LFM3-Audio-2B-Q4_0.gguf", "models/mmproj-LFM3-Audio-2B-Q8_0.gguf")) {
    byte[] wav = tts.synthesize("Guten Morgen.", null, "de", "male", 200, 4, 0);
    Files.write(Paths.get("out.wav"), wav);
}
```

One more overload ends in a `float temperature`: the temperature a pipeline samples its audio
frames at (Pocket TTS, LFM3-Audio, ZONOS3, YuE2, MiniMax Music 3, VoxCPM2; `0` is greedy,
`TextToSpeech.MODEL_DEFAULT_TEMPERATURE` the model's own).

Every option of llama.cpp's own `/tts` route goes in a `SpeechParameters` (llama.cpp b12431): the
voice, the sampling (`topK`, `topP`, `repeatPenalty`, `seed`, `temperature`) and the delivery,
`speed` (relative to the model's own pace) and `loudness` (LUFS, below 0). **ZONOS3 Mini**
(`ggml-org/ZONOS3-Mini-GGUF`) speaks both at this pin, Kokoro and tiny-voca take a speed (their
durations are divided by it); another model refuses a speed other than 1 or a loudness other than 0
with an `InvalidRequestException` naming the one asked for, as it refuses values out of range:

```java
try (TextToSpeech tts = new TextToSpeech(
        "models/ZONOS3-Mini-Q8_0.gguf", "models/mmproj-ZONOS3-Mini-F32.gguf")) {
    byte[] wav = tts.synthesize("The old lighthouse keeper climbed the stairs.",
            SpeechParameters.builder().voice("Imogen_en-British_F_1").speed(0.8f).loudness(-20f)
                    .maxFrames(600).build());
}
```

Two more come from a model that sings rather than speaks, **YuE2** (llama.cpp b12459, a song from
lyrics in **stereo**: the WAV file then says two channels, and `/tts`'s `pcm` answers name
`channels=2`): `cfgScale` (classifier-free guidance of the audio codes, above 0, `1` = none) and
`flowSteps` (steps of its flow-matching solver, 1 to 1024; fewer is faster and less accurate), both
`0` for the model's own. MiniMax Music 3 (b12480) and **VoxCPM2** (b12531) read them too, and every
other model refuses them. VoxCPM2 speaks at 48 kHz and ships no predefined voices: a voice is designed
by a description in parentheses at the start of the text, or cloned from a speaker reference when its
mmproj carries the AudioVAE encoder (it clones without the transcript and ignores
`speakerReferenceText`). No VoxCPM2 conversion is in CI's model set; the C++ suite drives the pipeline
over a random pair. **Hibiki** (b12619, Kyutai's full-duplex speech translation over Moshi) speaks while
it listens: llama.cpp's pipeline for it takes neither a text prompt nor a speaker reference and only
streams PCM, so `TextToSpeech` cannot drive it and refuses the pair at load, naming it a speech to speech
model (until 2026-12-06 it loaded and every synthesis was refused as an invalid request; read from
upstream's code: no Hibiki conversion is in CI's set and the C++ suite has no generator for it);
`NativeServer` serves it on `/v1/realtime`, where the first audio opens a response that runs until it is
cancelled. `speakerReferenceText` (b12453) is the
transcript of a speaker reference, which Fish Audio S2 puts into its prompt and Qwen3-TTS (b12491) clones
the voice from more closely (with a clip of 30 s or less and an mmproj converted with the reference encoder). A `maxFrames` of `0` leaves
the length to the model (512 frames for most; YuE2 stops by itself), which is what `/tts` does when a
request names none. `rawPrompt` (b12494, `/tts`'s `raw_prompt`) speaks the text as the backbone's prompt as given,
without the model's `tts` chat template -- for a caller that renders the prompt itself.

`FfmTextToSpeech` (`llama-ffm`) has the same overloads, over the C API's
`jllama_tts_synthesize_options` (a `jllama_tts_options` struct, filled by `jllama_tts_options_init_size`
with the size of the module's own layout, as a C caller's `jllama_tts_options_init` passes its header's).

This replaces the project's earlier two-model OuteTTS + WavTokenizer pipeline, which upstream
[#26254](https://github.com/ggml-org/llama.cpp/pull/26254) deleted entirely in favor of Qwen3-TTS
(llama.cpp `b10270`); there is no backward-compatible path for the old model pair.

### GGUF Quantization

`LlamaQuantizer` converts a GGUF to another quantization scheme in-process (llama.cpp's
`llama_model_quantize` — the `llama-quantize` tool without the separate binary):

```java
LlamaQuantizer.quantize("model-f16.gguf", "model-q4_k_m.gguf", QuantizationType.Q4_K_M);
// Re-quantizing an already-quantized GGUF degrades quality and must be opted into:
LlamaQuantizer.quantize("model-q8_0.gguf", "model-q4_0.gguf", QuantizationType.Q4_0,
        /* threads */ 0, /* allowRequantize */ true);
// With an importance matrix (the file llama-imatrix computed for the model), which the smallest
// types need (QuantizationType.requiresImportanceMatrix()) and the others below Q8 gain from:
LlamaQuantizer.quantize("model-f16.gguf", "model-iq2_xs.gguf", QuantizationType.IQ2_XS,
        0, false, "model.imatrix.gguf");
// The matrix itself, computed from a calibration text (llama-imatrix without the separate binary;
// the file is interchangeable with that tool's):
int chunks = LlamaQuantizer.computeImportanceMatrix("model-f16.gguf", "calibration.txt", "model.imatrix.gguf");
// Matrices of one model over different texts add up (llama-imatrix with several --in-file); the
// inputs are GGUF or the legacy binary format, and "true" as a third argument writes the latter.
LlamaQuantizer.mergeImportanceMatrices(
        Arrays.asList("model.code.imatrix.gguf", "model.prose.imatrix.gguf"), "model.imatrix.gguf");
// A target instead of a type (llama-quantize --target-bpw / --target-size): llama.cpp picks the
// type of every tensor from the importance matrix, which these need, so that the file reaches it.
LlamaQuantizer.quantizeToBitsPerWeight("model-f16.gguf", "model-3.5bpw.gguf", 3.5, "model.imatrix.gguf");
LlamaQuantizer.quantizeToSize("model-f16.gguf", "model-4gb.gguf", 4L << 30, "model.imatrix.gguf");
// With a report: the fraction of the tensors started, at least every 100 ms; returning false cancels
// the run, which then throws and keeps the output that was there.
LlamaQuantizer.quantize("model-f16.gguf", "model-q4_k_m.gguf", QuantizationType.Q4_K_M, 0, false, null,
        fraction -> {
            System.out.printf("%.0f %%%n", fraction * 100);
            return true;
        });
```

The target search runs on the CPU, evaluates several types for every tensor and takes longer than a
quantization to one type; the file names the type `llama-quantize` starts from (for bits per weight
the first type whose own are not below the target, for a size F16), its tensors the types the search
chose. During the search the report stays at 0 and still comes every 100 ms, so the search can be
cancelled too (`quantizeToBitsPerWeight` / `quantizeToSize` with a callback).

### Raw JSON Endpoints

For direct access to the upstream llama.cpp server API, the following methods take a JSON request and return
a JSON response, matching the HTTP server's contract:

`handleCompletions`, `handleCompletionsOai`, `handleChatCompletions`, `handleInfill`,
`handleEmbeddings` (its second argument, `oaiCompat`, selects the OpenAI response format).

`embedParts` (see "Embeddings & Reranking") is the typed form of an embeddings request with `pool_groups`, which
embeds several parts of one text in one pass, each with the whole
text as its context, and answers one row per group of `[start, end)` ranges (tokens, or bytes with
`pool_unit`; mean, cls or last pooling, at most 64 pieces, not in the OpenAI format):

```java
model.handleEmbeddings(
        "{\"content\": \"Paris is the capital of France.\","
                + " \"pool_groups\": [[[0, 5]], [[13, 20], [24, 30]]], \"pool_unit\": \"byte\"}",
        false);
```

`handleTokenize(String content, boolean addSpecial, boolean withPieces)` and `handleDetokenize(int... tokens)`
take plain arguments and return the JSON response of the server's `/tokenize` and `/detokenize` routes.
They read the text of a control token (`<s>`, `<|im_start|>`, ...) as that token; to tokenize untrusted
text as text, `handleTokenizeRequest(String)` takes the body of the `/tokenize` route itself, with
`"parse_special": false` (and `content`, `add_special`, `with_pieces`).

Server state is exposed via `getMetrics()`, `eraseSlot(int)`, `saveSlot(int, String)`,
`restoreSlot(int, String)`, and `getModelMeta()`. Saving and restoring a slot need a slot directory
(`ModelParameters.setSlotSavePath`, `--slot-save-path`), and the `String` is a file name inside it, as
the server's `/slots` route takes it -- a name with a directory part or `..` is an
`InvalidRequestException`. The directory and the name are UTF-8 on every platform. **On Windows the
download paths still have to be ASCII**, because llama.cpp opens them in the process's ANSI code
page: the target of a model download (`--model-url` / `-hf` with `-m`, `LLAMA_CACHE`) and,
unmeasured, `--models-dir` in router mode. The model, mmproj, LoRA and shard files, the slot files,
the importance matrix, the trainer's files, `--log-file`, the output of
`LlamaQuantizer.quantize` and a `file://` media URL below `--media-path` are read and written under
any path, and so is a value llama.cpp takes from an environment variable
(`LLAMA_ARG_SLOT_SAVE_PATH`, ...). Still read in the ANSI code page on Windows, so ASCII is the
safe choice there: the TLS key and certificate of the embedded server (`--ssl-key-file`,
`--ssl-cert-file`), `--mcp-servers-config`, the built-in file tools of `--tools` (the paths a model
names), `--log-prompts-dir`, and the tensor cache of `RpcServer` (its `cacheDir`). Two limits are the
JVM's. The directory the natives are extracted to (`java.io.tmpdir`, `net.ladenthin.llama.tmpdir`)
must be representable in the system's ANSI code page -- `System.load` passes the path in it, so
`tmp-日` on a code-page-1252 system fails with "Can't find dependent libraries", while `Prüfung`
works; the loader's error then says so and names the two properties. And `java.exe` reads its
command line in that code page, so the `main` methods (`ServerLauncher`, `NativeServer`,
`OpenAiCompatServer`, `RpcServer`) and the worker JVMs a router starts (`NativeServer.setWorkerCommand`)
get a character outside it as `?`; a path handed to the Java API is not affected.

### Conversation checkpoints: rewind + fork (`Session`)

A `Session` can be snapshotted and branched — the KV-cache slot state and the transcript move
together, so native state and history can never drift apart:

```java
// The model is loaded with a slot directory (ModelParameters.setSlotSavePath("checkpoints")); a
// checkpoint is a file name inside it, as for LlamaModel.saveSlot.
try (Session session = new Session(model, 0, "You are terse.")) {
    session.send("My name is Alice.");
    SessionCheckpoint cp = session.checkpoint("turn1.bin");

    session.send("Tell me a joke.");
    session.rewind(cp);                     // undo everything after the checkpoint
    session.send("Tell me a story instead."); // retry from the branch point

    // Branch into a second slot (model loaded with setParallel(2)+):
    try (Session forked = session.fork(1, "branch.bin")) {
        forked.send("Answer as a pirate.");   // both sessions continue independently
    }
}
```

Checkpoint files are caller-managed (KV dumps grow with context usage) and both operations are
rejected while a stream is in progress. For plain transformer models a rewind is also achievable
cheaply by resending a truncated history with `cache_prompt` (prefix reuse); checkpoints make the
branch point exact and are the only reliable rollback for recurrent/hybrid models (e.g.
Granite-4), whose state cannot be recomputed from a prefix.

### GGUF metadata inspection (no model load)

`GgufInspector` reads a GGUF's header and key/value table **without loading the model** — pure
Java, no native library, cost independent of file size (parsing stops before the tensor data).
Useful for model pickers and download validators:

```java
GgufMetadata meta = GgufInspector.read(Paths.get("models/Qwen3-0.6B-Q4_K_M.gguf"));
meta.getArchitecture();   // Optional[qwen3]
meta.getModelName();      // Optional[Qwen3 0.6B]
meta.getParameterCount(); // OptionalLong[751632384]
meta.getContextLength();  // OptionalLong[40960]  (<arch>.context_length)
meta.getFileType();       // OptionalLong[15]     (llama_ftype, cf. QuantizationType)
meta.getChatTemplate();   // Optional[{{- ... }}]
meta.getEntries();        // full decoded key/value table
```

Supports GGUF v2/v3, little- and big-endian (auto-detected), and fails loud on v1/corrupt files.
For metadata of an already-loaded model use `getModelMeta()` instead.

### Prompt and KV Cache Reuse

Prompt-prefix reuse is enabled by default in llama.cpp and can be controlled per request with
`InferenceParameters.withCachePrompt(boolean)`. `withCacheReuse(int)` enables non-prefix chunk reuse,
while `withSlotId(int)` pins a request to a specific server slot. `Session` applies its slot id to every
request, so generation and `save`/`restore` operate on the same KV state.

Typed results expose logical prompt, generated, cached prompt, and evaluated prompt counts through
`Usage`. Per-request timing also remains available through `Timings.getCacheN()`.
`LlamaModel.getMetricsTyped().getSlotMetrics()` reports each slot's logical, processed, cached,
decoded, and remaining token counts, and the same `ServerMetrics` view carries the server-wide
lifetime counters — including cached prompt tokens (`getCumulativeCachedPromptTokens()`) and the
speculative-decoding tallies (`getDraftTokensTotal()`, `getDraftAcceptedTotal()`,
`getDraftVerifyStepsTotal()`, `getDraftAcceptedPerPosition()`, plus the derived
`getDraftAcceptanceRate()`), which upstream otherwise exposes only as Prometheus text.

The prompt cache in host memory (`ModelParameters.setCacheRamMib`) can also keep its prompts on disk
(`setCacheDiskPath`, `setCacheDiskMaxSizeMib`, `setCacheDiskMinTokens`; llama.cpp's experimental
`--cache-disk`): the prompts it drops, and the idle slots when the model is closed, are saved into a
directory and loaded back by a later request, also of a later load of the same model. Its counters are
`ServerMetrics.getPromptCacheDisk()`. With several slots, a unified KV cache and flash attention, a request
copies the prompt prefix it shares with another slot's request instead of evaluating it again, and a full
unified cache pauses the newest request and evaluates it again later instead of failing it
(`setKvUnifiedPreempt`, on by default; counted by `getKvPreemptionsTotal()` and
`getKvPreemptedTokensTotal()`). A draft context (a draft model, MTP, EAGLE-3, DFlash) shares the compute
buffers of its target since llama.cpp b13338; `LLAMA_SHARE_COMPUTE_BUFFERS=0` in the environment gives every
context buffers of its own again. A model whose attention layers pick their keys with an indexer (NemoChonk, Kimi K3.1, Qwen4 Exp,
DeepSeek-V3.2 and the other DSA models) can keep the K/V of those layers in a file mapped to host memory
(`setKvOffloadDir`, llama.cpp's `--kv-offload-dir`, Linux and macOS only); every other model refuses the option,
and a file system that runs full ends the process. `setActType(ActType.BF16)` (llama.cpp's `--act-type`) computes
the activations of a Llama, Qwen3.5, Qwen4 Exp or Inkling 2 model in BF16 where the GPU supports it, and in F32
otherwise; the load log then names the reason. Inkling 2 uses it for batches of more than eight tokens only, that is
for the prompt.

`OpenAiCompatServer` exposes the same JSON at `GET /metrics` (behind the API key when one is
configured), with the slot array alone at `GET /slots`; `NativeServer` serves upstream's routes
instead, where `GET /metrics` is Prometheus text and needs `--metrics`
(`ModelParameters.enableMetricsEndpoint()` in attach mode). OpenAI responses preserve
`usage.prompt_tokens_details.cached_tokens`; Responses API output uses
`usage.input_tokens_details.cached_tokens`; Anthropic output uses `cache_read_input_tokens`.

### OpenAI-compatible HTTP server

`net.ladenthin.llama.server.OpenAiCompatServer` turns a loaded model into a local
OpenAI-compatible HTTP endpoint using only the JDK's built-in `com.sun.net.httpserver` — no extra
dependency and no separate server process. It is embeddable, and runnable via
`java -cp <jar> net.ladenthin.llama.server.OpenAiCompatServer …` (the classes jar's
`Main-Class`, `ServerLauncher`, starts `NativeServer` by default — see "Native server with the
built-in WebUI" below). It serves:

| Method &amp; path | Backed by |
|---|---|
| `POST /v1/chat/completions` | `LlamaModel.streamChatCompletion` (streaming SSE) / `chatComplete` (blocking) |
| `POST /v1/completions` | `LlamaModel.streamCompletionsOai` (streaming SSE) / `handleCompletionsOai` (blocking) |
| `POST /v1/embeddings` (requires `--embedding`) | `LlamaModel.handleEmbeddings` |
| `POST /embedding` | the same request in llama.cpp's own response shape, the route for `pool_groups` |
| `POST /v1/rerank` (requires `--reranking`) | `LlamaModel.handleRerank` (reshaped to `results`/`data` with `usage`; a request with TEI's `texts` is answered as TEI's bare `[{index, score[, text]}]` array, `text` on `return_text`, as upstream; the query and each document are a string or `{"text": string or [strings]}`, as upstream reads them since llama.cpp b11820, and one with an `image` -- which upstream ranks through the projector -- is a `400` rather than its text alone; `NativeServer` serves upstream's route with images) |
| `POST /infill` | `LlamaModel.handleInfill` (fill-in-the-middle autocomplete) |
| `POST /v1/audio/speech` | a `SpeechBackend` handed to the server (`new OpenAiCompatServer(model, config, textToSpeech)`; on the command line `--tts-model <gguf> --tts-mmproj <gguf>`): `input`, `voice`, `lang`, `response_format` `wav` / `pcm`, and every field of `/tts` (`speed` and `loudness` included, b12431); `501` without one |
| `POST /v1/audio/transcriptions` | a model that hears (an audio `--mmproj`): a `multipart/form-data` body with the clip as `file` and the text fields `language`, `prompt`, `response_format` (`json`), `temperature`, `max_tokens`; the answer is llama.cpp's transcript object (`LlamaModel.handleTranscriptions`); with `stream` `true` its `transcript.text.delta` / `transcript.text.done` events as server-sent events ending with `data: [DONE]` (`LlamaModel.streamTranscriptions`). `501` for a model without audio input |
| `POST /tts` | the same `SpeechBackend`, with llama.cpp's own fields: `input` / `prompt`, `voice`, `lang`, `speaker_ref_b64`, `n_predict`, `top_k`, `seed`, `temperature`, `response_format` `wav` / `pcm` (float) / `pcm16`; `stream` is refused |
| `GET /v1/models` | the configured model id |
| `GET /metrics` | native server and per-slot token/cache counters (JSON) |
| `GET /slots` | native per-slot token/cache counters (JSON array) |
| `GET /health` | static `{"status":"ok"}` (unauthenticated) |

Chat completions support **streaming via Server-Sent Events** and non-streaming, forwarding
`messages`/`tools` verbatim. The streaming path carries `delta.tool_calls` and (with
`stream_options.include_usage`) a trailing `usage` chunk, so **agent/tool-calling clients work** —
this is the recommended surface for VS Code Copilot agent mode, Cline, Roo Code and Continue.
`response_format` (`json_object` / `json_schema`) is forwarded for structured outputs. `/v1/completions` streams with `"stream": true` (upstream's own `text_completion` chunks, `usage` on the
last); embeddings, rerank and infill are non-streaming.

Every route is also reachable **without the `/v1` prefix**, the server answers **CORS preflight**
(`OPTIONS`) and stamps `Access-Control-Allow-Origin` (so browser/webview clients work), and
`POST /infill` is the llama.cpp-native FIM endpoint for local ghost-text autocomplete plugins
(llama.vscode, Twinny, Tabby, Continue's `llama.cpp` provider); it answers whole, so a request with
`"stream": true` is refused with `400` (llama.cpp's own server streams it). Note: GitHub Copilot's **inline**
completions cannot be served by any local endpoint — only its chat/agent surfaces — so use one of
those autocomplete plugins for ghost text.
Continue's **Ollama** provider decides FIM support from a `{{ .Suffix }}` in the model's `template`
(`/api/show`), which this server leaves empty — it does not know the model's prompt format, and an
invented template would be wrong for most models. Continue then uses its own prompt templates for
autocomplete; for the model's own FIM tokens point it at `POST /infill` (its `llama.cpp` provider).

**Alternative protocol surfaces.** For clients that don't speak OpenAI Chat Completions, the same model
is exposed through additional protocols (pure translation over the OpenAI core — no extra inference
path), all supporting tools and streaming:

| Surface | Routes | For |
|---|---|---|
| **Ollama-native** | `GET /api/version`, `GET /api/tags`, `POST /api/show`, `POST /api/chat` (NDJSON streaming), `POST /api/generate` (through the chat template with `system`, as Ollama does -- a request's own `template` and a token `context` are refused there, since the model's chat template renders the prompt and no answer hands out a context; the bare prompt with `raw: true`, where `format` constrains the answer and each image goes where its `[img-N]` tag stands, as in Ollama -- an image no tag places is refused; FIM with `suffix`, which takes `format` too but no images; a `format` other than `"json"` or a schema object is refused; without a prompt and without a suffix Ollama's "model loaded" answer; unlike Ollama, a request with only a suffix stays fill-in-the-middle at the start of the file, and `keep_alive: 0` does not unload and is answered "load") | Copilot's built-in **Ollama** provider; Ollama-hardcoded tools |
| **Anthropic Messages** | `POST /v1/messages` (SSE event stream), `POST /v1/messages/count_tokens` (`{"input_tokens": N}`, the prompt `/v1/messages` would evaluate; text only, a request with an image is answered 501) | Claude-shaped clients (Claude Code); Copilot `messages` apiType |
| **OpenAI Responses** | `POST /v1/responses` (SSE event stream), `POST /v1/responses/input_tokens` (upstream's token count, `{"input_tokens": N, "object": "response.input_tokens"}`; the same for chat at `POST /v1/chat/completions/input_tokens`) | Copilot `responses` apiType; Responses-API clients |

`/api/show` advertises the model's capabilities (`tools`, `insert`, and `vision` when `--mmproj` is set)
and context length, which Copilot's Ollama provider reads to enable agent mode. The llama.cpp-native
`GET /props` reports `default_generation_settings.n_ctx` and a `modalities` block, which autocomplete
clients such as llama.vscode read to size their context window.

**Request checks on the translated routes.** The chat routes (OpenAI chat, Anthropic Messages, Ollama,
OpenAI Responses) build the native request themselves rather than forwarding the body, so they check
what llama-server checks and answer `400` (Anthropic's `invalid_request_error`, Ollama's `{"error":…}`)
where it does; where llama-server would drop part of a request without a word, they refuse it instead:

- A number field (`max_tokens`, `temperature`, `n`, `n_probs`, `seed`, the llama.cpp sampling
  extensions, Ollama's `options`, …) holding anything but a JSON number is refused with llama-server's
  message (`Field 'max_tokens': type must be number, but is string`); `null` is the default, a fraction in
  an integer field is truncated, as there. Stricter than llama-server: a boolean is refused (llama-server
  reads it as 0 or 1), and so is a mistyped `top_logprobs`, `id_slot` or reasoning budget, where
  llama-server logs a warning and uses the default.
- `tool_choice` naming one tool (OpenAI `{"type":"function","function":{"name":…}}`, Responses
  `{"type":"function","name":…}`, Anthropic `{"type":"tool","name":…}`) forces a call to that tool and
  OpenAI's `allowed_tools` (chat and Responses shapes) holds the model to the tools it names, in its mode
  (`auto` or `required`; an empty `auto` set is `none`); a name that no tool or more than one carries is
  refused, also when the request carries no tools. llama-server reads both chat objects itself since b12731;
  this project's `patches/0048` makes it hold the call to the named tools for every chat format (several of
  its parsers allowed a call to any tool) and read the Responses shape on `/v1/responses` (a 400 before), so
  `NativeServer`, the C API, JNI and FFM honour a named tool the same way. The prompt lists every tool, so the
  tool list stays in the cached prefix whichever tool a turn names, and carries llama.cpp's sentence about the
  choice (see `setPromptHints` above). A `tool_choice` object of any other type (`custom`, `mcp`, a hosted tool) is refused, as llama-server
  refuses it; so is a value that is neither a string nor an object (on Anthropic, one that is no object,
  and `allowed_tools`, which the Messages API does not have).
- `logprobs: true` on a streamed chat request with tools is refused with llama-server's own message
  (`logprobs is not supported with tools + stream`); blocking, or without tools, it is answered.
- An Anthropic `base64` image without `media_type` is named by its bytes (PNG, JPEG, GIF, WebP) and as
  `image/jpeg` otherwise; llama-server names every such image `image/jpeg`. The type is informational,
  llama.cpp decodes the image by its content.
- An Anthropic image whose source is neither `base64` nor `url` (the Files API's `file`, which a local
  server cannot fetch) or lacks its `data` / `url` is refused (`image source type 'file' is not
  supported; send base64 or url`), in a message and inside a `tool_result`; llama-server drops such an
  image without a word, and the model answers as if none had been sent.

Embed it in your app:

```java
// the alias is the name llama.cpp puts into every answer; set it to the id /v1/models advertises
ModelParameters modelParams =
        new ModelParameters().setModel("models/model.gguf").setParallel(2).setAlias("local-model");
OpenAiServerConfig config = OpenAiServerConfig.builder().port(9931).modelId("local-model").build();
try (LlamaModel model = new LlamaModel(modelParams);
     OpenAiCompatServer server = new OpenAiCompatServer(model, config).start()) {
    Thread.currentThread().join(); // serve until interrupted
}
```

…or run it standalone. The classes jar's `Main-Class` is the `ServerLauncher` dispatcher, so add
`--jllama-openai-compat` to select this Java server (the launcher strips that flag and forwards the rest);
or name the class explicitly via `-cp`:

```bash
# from Maven Central (JBang resolves the classes jar, the natives jar named and the Java deps)
jbang --deps net.ladenthin:llama:6.0.0:cpu-linux-x86-64 net.ladenthin:llama:6.0.0 --jllama-openai-compat \
    --model models/Qwen3-0.6B-Q4_K_M.gguf --host 0.0.0.0 --port 9931 --n-gpu-layers 99

# or name the class explicitly, with the jars on the classpath
java -cp 'target/llama-<version>.jar:target/llama-<version>-cpu-linux-x86-64.jar:<deps>' \
  net.ladenthin.llama.server.OpenAiCompatServer --model models/model.gguf --port 9931 --model-id local-model
```

Run with `--help` for the full option list (`-m/--model`, `--host`, `-p/--port`, `-c/--ctx-size`,
`-b/--batch-size`, `-ub/--ubatch-size`, `-ngl/--n-gpu-layers`, `-t/--threads`, `-tb/--threads-batch`,
`-ctk/--cache-type-k`, `-ctv/--cache-type-v`, `--jinja`, `--chat-template-kwargs`, `--parallel`,
`--model-id`, `--api-key` / `--api-key-file` (or `LLAMA_API_KEY` in the environment), `--cors-origins`, `--mmproj`, `-mmdev/--mmproj-device`, `--rpc`, `--embedding`, `--reranking`,
`--tts-model` + `--tts-mmproj` for a speech model, with `--tts-lang` / `--tts-voice` as its defaults). The tuning flags mirror
llama.cpp's server, so an invocation like
`--jinja --chat-template-kwargs '{"reasoning_effort":"low"}' -ctk q8_0 -ctv q8_0 -b 4096 -ub 2048`
works directly.

Verify with curl (streaming chat):

```bash
curl -N http://127.0.0.1:9931/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local-model","stream":true,"messages":[{"role":"user","content":"hi"}]}'
```

**VS Code Copilot setup:** Command Palette → **Chat: Manage Language Models** → **Add Models** →
**Custom Endpoint**; enter a group name, a display name and any non-empty API key, and pick API type
**Chat Completions**. VS Code then opens `chatLanguageModels.json` — set the model `url` to your
endpoint (the host/port go here, not in the form):

```json
[
  {
    "name": "Local llama.cpp",
    "vendor": "customendpoint",
    "apiKey": "local-dummy-key",
    "apiType": "chat-completions",
    "models": [
      {
        "id": "local-model",
        "name": "Local model",
        "url": "http://127.0.0.1:9931/v1/chat/completions",
        "toolCalling": true,
        "vision": false,
        "maxInputTokens": 6144,
        "maxOutputTokens": 2048
      }
    ]
  }
]
```

Notes: BYOK powers the chat/agent experience only (inline completions and embeddings still require a
GitHub account). On CPU, prefer a smaller model and a modest context window — the server emits SSE
heartbeats so a long prompt prefill does not trip the client's stream-inactivity timeout -- a heartbeat
that cannot be written ends the generation of a client that went away before the first chunk (a request
queued for a slot, a long prompt being evaluated; `ChunkSink.cancellation()` for an own backend), while
a blocking request runs to its end, since the JDK's HTTP server reports no closed connection -- and ends the
stream of a client that stopped reading once a write has waited a minute
(`OpenAiServerConfig.Builder.writeTimeoutMillis`); a request body that has not arrived within a minute
closes its connection (`readTimeoutMillis`), and one of more than two million JSON tokens is refused with
413. Agent-mode
tool calling depends on the model's own tool-calling quality. Pass `--api-key` (or `--api-key-file`, which keeps the key out of the process list, or `OpenAiServerConfig.builder().apiKey(...)`) to require the key, sent as
`Authorization: Bearer <key>` (or as `x-api-key`, the header Anthropic clients send); the server binds to
`127.0.0.1` by default. Browser pages of every origin may call it (`corsAllowOrigin` `*`); name the
origins with `--cors-origins` / `corsAllowOrigin(...)` (`localhost` for the server's own origin only --
a page on another port of the machine is refused, name it in a list --, or a comma-separated list such as
`http://localhost:5173,https://app.example`) and the server refuses a request from anywhere else with
`403` -- a foreign `Origin`, and on a loopback connection a `Host` header that names another machine
(DNS rebinding) -- by the rules of llama.cpp's own `--cors-origins`. A client that is no browser sends
neither header and is not affected.

### Native server with the built-in WebUI (`NativeServer`)

`OpenAiCompatServer` above is a JSON **API** server (its `/` is a 404 — no web page). If you want
the **full upstream llama.cpp server, including its bundled Svelte WebUI**, use
`net.ladenthin.llama.server.NativeServer`. It runs the real `llama_server` inside `libjllama` over
JNI — no separate `llama-server.exe` — and **forwards the raw llama-server arguments verbatim**, so
every flag works exactly as it does for the standalone binary. `ServerLauncher` (the classes jar's
`Main-Class`) runs it **by default** (when `--jllama-openai-compat` is absent), forwarding its args to
the native server (pass `--help` for the full llama-server option list):

```bash
jbang --deps net.ladenthin:llama:6.0.0:cpu-linux-x86-64 net.ladenthin:llama:6.0.0 \
    -m models/model.gguf --host 127.0.0.1 --port 9931 -c 65536 --jinja
# then open http://127.0.0.1:9931/ for the WebUI
```

Or embed it:

```java
try (NativeServer server = new NativeServer(
        "-m", "gpt-oss-20b-UD-Q4_K_XL.gguf",
        "--host", "127.0.0.1", "--port", "9931",
        "-c", "65536", "-b", "4096", "-ub", "2048",
        "--jinja", "-ngl", "0", "-t", "8", "-tb", "16",
        "-ctk", "q8_0", "-ctv", "q8_0",
        "--chat-template-kwargs", "{\"reasoning_effort\":\"low\"}",
        "--parallel", "1").start()) {
    // Open http://127.0.0.1:9931/ in a browser for the WebUI; the OpenAI API is at /v1/... too.
    Thread.currentThread().join();
}
```

**The WebUI can keep its settings in a file of the user.** A server that is not open to every origin
(`--cors-origins` with anything but `*`, which `--tools`, MCP servers and `--ui-mcp-proxy` set by themselves) and
that listens on loopback or has an API key answers `GET` / `POST /storage/settings`, through which the WebUI reads
and saves its settings in `ui.json` of llama's config directory (b13630): `$XDG_CONFIG_HOME/llama`, else
`~/.config/llama`, on Windows `%APPDATA%\llama`. Every llama-server of that user shares the file; it is written only
when the WebUI saves a setting. A server with the default origins, and one attached to a `LlamaModel`, keeps none.

Differences from `OpenAiCompatServer`: with the classic constructor it **loads its own model** from
the arguments (an independent lifecycle, like `llama-server.exe`), it is **single-instance per
process**, it serves the **WebUI** (in released jars — local `cmake` builds ship the empty-asset
stub, so no UI there), and it is **not available on Android** (the upstream server needs
`posix_spawn`). Readiness: poll `GET /health`, which answers 503 while the model downloads or
loads; since llama.cpp b12637 the server listens before it downloads its model, and `GET /models/sse`
streams the download's progress, the load and the loaded model as server-sent events (a client that
connects later gets the last event first; a failed download or load ends the stream with the model
`unloaded` before the server stops). TLS: pass `--ssl-key-file` and `--ssl-cert-file`
(BoringSSL is linked statically into every desktop library jar except `cpu-linux-s390x`, which ships
without SSL; nothing to install). The same
build fetches models from `https://` URLs (`--model-url`, `-hf`), verified against the OS
certificate store -- on Linux `/etc/ssl/certs` or `/etc/ssl/cert.pem`, overridable with
`SSL_CERT_FILE` / `SSL_CERT_DIR`. Note that `--model-url` alone starts the router; name the
download target with `-m` as well.

#### Attach mode — serve an already-loaded `LlamaModel`

`NativeServer` can also **attach** the full upstream HTTP frontend (routes, WebUI, resumable
streaming) to a `LlamaModel` you already loaded — one copy of the weights, shared between direct
JNI calls and HTTP:

```java
try (LlamaModel model = new LlamaModel(new ModelParameters().setModel("models/model.gguf"));
     NativeServer server = new NativeServer(model, "--host", "127.0.0.1", "--port", "9931").start()) {
    // HTTP (incl. WebUI in released jars) and direct Java calls share the same loaded model.
    String direct = model.complete(new InferenceParameters("2+2=").withNPredict(4));
    Thread.currentThread().join();
}
```

In attach mode the arguments carry only the HTTP-side flags (`--host`, `--port`, `--api-key`,
`--ssl-key-file`, …; no `-m`); the routes served are the model's own, so route-level settings — the
endpoint toggles `--metrics` / `--props` / `--slots`, `--slot-save-path`, the slot count — are set on
the model's `ModelParameters` (`enableMetricsEndpoint()`, `enablePropsEndpoint()`,
`enableSlotsEndpoint()` / `disableSlotsEndpoint()`), not in the attach arguments. What `/props` tells
the WebUI follows the attach arguments (`--no-ui`, `--ui-config`, the model's where they
name none), and it reports no CORS proxy, which attach mode does not serve. The server reports
healthy immediately (the model is already loaded; `/models/sse`, a report of the download and load,
is not served there), and the **caller keeps ownership of the model** —
close the server before the model, never the other way around.

#### Router mode — multi-model management

Started **without** a model argument, the upstream server runs in **router mode**: it lists models
from `--models-dir`, loads/unloads them on demand (`GET /models`, `POST /models/load`,
`POST /models/unload`, per-request `"model"` selection) and serves each model from a **worker
subprocess**. Upstream spawns workers by re-executing its own binary — inside a JVM that binary is
`java`, so before starting an embedded router you must point the worker spawn at this library's
bootstrap:

```java
String javaBin = System.getProperty("java.home") + File.separator + "bin" + File.separator + "java";
NativeServer.setWorkerCommand(javaBin, "-cp", System.getProperty("java.class.path"),
        "net.ladenthin.llama.server.NativeServer");
try (NativeServer router = new NativeServer(
        "--host", "127.0.0.1", "--port", "9931", "--models-dir", "models").start()) {
    Thread.currentThread().join(); // each loaded model runs as a fresh worker JVM
}
```

Each worker-command token is passed as it is, spaces included (a JDK under `C:\Program Files`, a
classpath entry with spaces); the library keeps the command, not the process environment.

**Typed model management (`RouterClient`).** Instead of hand-rolling HTTP+JSON against the
management endpoints, use `server.RouterClient` — a plain-HTTP typed client (works against the
embedded router above or any external `llama-server` router):

```java
RouterClient client = new RouterClient(9931);
List<RouterModel> models = client.listModels();          // GET /models, typed status per entry
client.loadModel("Qwen3-0.6B-Q4_K_M");                   // POST /models/load (non-blocking)
client.awaitModelLoaded("Qwen3-0.6B-Q4_K_M", 240_000L);  // poll until LOADED (or SLEEPING); fails fast if the
                                                         // worker died (exit code in the message)
client.unloadModel("Qwen3-0.6B-Q4_K_M");                 // POST /models/unload
client.downloadModel("ggml-org/gemma-3-1b-it-GGUF:Q4_K_M"); // POST /models: download from Hugging Face in a
                                                         // worker of the router; listed as DOWNLOADING
client.deleteModel("Qwen3-0.6B-Q4_K_M");                 // DELETE /models?model=...: worker stopped, files gone
```

`RouterModel` carries the identifier, the lifecycle status
(`UNLOADED`/`LOADING`/`LOADED`/`SLEEPING`/`DOWNLOADING`/`INCOMPLETE`/`DOWNLOADED`, and `UNKNOWN` for a
status this binding does not recognise), the router's
failed-worker marker, and the model's input/output modalities (`getInputModalities()`,
`getOutputModalities()`), which the router computes without loading the model: `isDecisionModel()`
picks out a [decision model](#decision-models-v1systemone) for `/v1/systemone` before its first load.
A loaded `LlamaModel` reports the same through `getModelMeta()`. Chat requests then select a model per
request via the standard `"model"` field on `POST /v1/chat/completions`.

Against a router started with `--api-key`, pass the key — it is sent as
`Authorization: Bearer <key>` on every call. All of them need it: `/models/load` and
`/models/unload` were always gated, and since llama.cpp b10519 the listing endpoints are too.

```java
RouterClient client = new RouterClient(9931, System.getenv("LLAMA_API_KEY"));
// or, for a remote router: new RouterClient("router.internal", 9931, key)
```

> [!NOTE]
> `awaitModelLoaded` waits by polling `GET /models`, so it cannot observe a model the router
> deliberately hides from that listing — a cache model deduplicated by a preset with
> `dedup-cache-models` still loads and still serves by name, but never appears. For those, skip the
> await and issue the request directly; with autoload the router waits for the worker itself.

`findModel` and `awaitModelLoaded` accept a model's aliases (a preset's `--alias`) as well as its id, as
the router itself does; `RouterModel.getAliases()` lists them.

`openModelEvents()` reads the server's event stream, `GET /models/sse`: every change of a model's state
and every download's progress as the server reports it, instead of polling. A router reports its workers;
a single-model `NativeServer` (or `llama-server`) its own download and load, sending its last event first
to a client that connects later. `close()` from another thread ends a `next()` that waits.

```java
try (RouterModelEvents events = client.openModelEvents()) {
    RouterModelEvent event;
    while ((event = events.next()) != null) {      // null: the stream ended or was closed
        if (event.getStatus() == RouterModel.Status.LOADED) {
            break;                                 // event.getModel() is loaded
        }
    }
}
```

### Distributed inference over RPC

llama.cpp's RPC backend spreads one model over the devices of several machines: every machine
that contributes runs an **RPC server**, and the machine that loads the model names them with
`--rpc`. Layers are then distributed over local and remote devices exactly as over several local
GPUs (`setGpuLayers`, `setTensorSplit`). Both halves are in every library jar (`cpu-<os>-<arch>`,
`metal-macos-aarch64`), so they are there whatever GPU module jars you add, with **no additional
runtime dependency** (plain TCP over the system socket library the library already links).

Serve this machine's devices (every GPU this library found, else the CPU):

```java
try (RpcServer server = RpcServer.startLocal(RpcEndpoint.DEFAULT_PORT)) {   // 127.0.0.1:50052
    server.awaitTermination();
}
```

or from the command line, from Maven Central:

```bash
jbang --main net.ladenthin.llama.RpcServer --deps net.ladenthin:llama:6.0.0:cpu-linux-x86-64 \
    net.ladenthin:llama:6.0.0 --port 50052
```

Use the servers from a model:

```java
ModelParameters params = new ModelParameters()
        .setModel("models/big-model.gguf")
        .setGpuLayers(99)
        .setRpcServers(RpcEndpoint.parse("10.0.0.2:50052"), RpcEndpoint.parse("10.0.0.3:50052"));
```

The same works for both HTTP servers: `--rpc 10.0.0.2:50052,10.0.0.3:50052` is forwarded to the
native server as-is, and `OpenAiCompatServer` accepts it too. An upstream `rpc-server` works as a
server, and this library's `RpcServer` for an upstream client, **when both ends are the same llama.cpp
build** (`LlamaCppVersion` names this library's): ggml-rpc refuses a peer of another protocol major
version at the handshake (6.0.0 speaks 8, this release 11), and within one major an older end can
compute differently without an error -- in major 10 a server older than b12818 computed a matmul with
a weight scale (FP8, NVFP4, `<matrix>.scale`) without the scale.

> [!WARNING]
> The RPC protocol has **no authentication and no encryption**: whoever reaches the port can use the
> devices and read or write the tensors on them. `RpcServer.startLocal` therefore binds to loopback
> only; `RpcServer.startOnNetwork(address, …)` (or `--host` on the command line) is the explicit
> opt-in for another interface and logs a warning. Across machines, use a trusted network or a
> tunnel (SSH, WireGuard).

Peer listeners used by tensor-split RPC inherit that same bind address. Stopping the server
also interrupts peer setup when the other server is absent or has not completed its handshake.

What to know:

- **An unreachable server fails the load** with a `LlamaException` naming it, instead of reaching
  llama.cpp. So does a server that accepts the connection and never answers, after 10 seconds
  (`GGML_RPC_HELLO_TIMEOUT_MS` in the environment, milliseconds, 0 for no bound); other loads of the
  process do not wait for it. A server that disappears **after** the model loaded still terminates the process —
  llama.cpp has no error path for a device lost mid-inference.
- **One `RpcServer` per process.** A second `start` while one runs throws `IllegalStateException`.
- **Endpoints are IPv4 addresses or host names** (`host:port`); llama.cpp's RPC transport has no
  IPv6. `RpcServer` binds to an IPv4 literal (`127.0.0.1`, `0.0.0.0`, an interface address).
- **Registered servers stay registered.** llama.cpp keeps RPC devices in a process-wide registry
  with no way to remove them; this library therefore gives every load an explicit device list
  without the servers it did not ask for, so a model loaded without `--rpc` never offloads to a
  server an earlier model used — the same holds for the multimodal projector, `TextToSpeech` and
  `LlamaTrainer`, and for a model woken from its idle sleep (`setSleepIdleSeconds`), which keeps the
  devices of its load. A sleeping model whose own RPC server no longer answers is not woken: the
  request fails, naming the server. An explicit `setDevices(...)` / `--device` or a projector device
  you named is never overridden.
- **Android** needs the `android.permission.INTERNET` permission for RPC, even over loopback — the
  `llama-android` AAR does not request it, so an app that wants RPC must declare it itself.
- `RpcServer.startLocal(port, threads, cacheDir)` enables upstream's tensor cache: a client that
  loads the same model again sends the large tensors only once.
- **Choose the served devices when the default is wrong.** `RpcServer.startLocal(port, threads,
  cacheDir, Arrays.asList("CPU"))` (or `--device CPU` on the command line; names as llama.cpp
  prints them, e.g. `CUDA0`, `Vulkan1`, `MTL0`) replaces the default of every accelerator. Since
  llama.cpp b12931 the client asks the server which operations a served device runs and keeps the
  others on its own devices; before it, a served GPU that could not run one terminated the server
  process (the paravirtual GPU of a macOS virtual machine), and serving `CPU` was the way around.

### LangChain4j integration

A separate artifact, **`net.ladenthin:llama-langchain4j`**, adapts a `LlamaModel` to
[LangChain4j](https://github.com/langchain4j/langchain4j)'s `ChatModel`, `StreamingChatModel`,
`EmbeddingModel` and `ScoringModel` interfaces **in-process over JNI** — no HTTP hop, no separate
server. It is a separate `artifactId` (not a classifier of the core) because LangChain4j 1.x
requires **Java 17** while the core `net.ladenthin:llama` stays Java 8; keeping it separate avoids
forcing that floor on every core consumer. It ships and versions in lockstep with the core.

```xml
<dependency>
    <groupId>net.ladenthin</groupId>
    <artifactId>llama-langchain4j</artifactId>
    <version>6.0.0</version>
</dependency>
```

From 6.0.0 on, add the natives next to it — `llama-platform` or the natives jars you need (see
[Choosing the natives jars](#choosing-the-natives-jars)); the core it depends on is classes only.

Each adapter **borrows** a `LlamaModel` you already loaded — it never loads or closes the native
model, so you manage its lifecycle (try-with-resources), and one `LlamaModel` can back several
adapters at once:

```java
try (LlamaModel llama = new LlamaModel(new ModelParameters().setModel("models/qwen3-0.6b.gguf"))) {
    ChatModel chat = new JllamaChatModel(llama);
    String reply = chat.chat("Write a haiku about lazy senior devs.");
    System.out.println(reply);
}
```

| Adapter | LangChain4j interface | java-llama.cpp call |
|---------|-----------------------|---------------------|
| `JllamaChatModel` | `ChatModel` | `LlamaModel.chat(...)` |
| `JllamaStreamingChatModel` | `StreamingChatModel` | `LlamaModel.streamChatCompletion(...)` (OAI chunk streaming: text, thinking, tool calls) |
| `JllamaEmbeddingModel` | `EmbeddingModel` | `LlamaModel.embed(...)` (model loaded with `enableEmbedding()`) |
| `JllamaScoringModel` | `ScoringModel` (re-ranking) | `LlamaModel.handleRerank(...)` (model loaded with `enableReranking()`) |

See [`llama-langchain4j/README.md`](llama-langchain4j/) for streaming/embedding/re-ranking
examples and the mapped features: tool calling (blocking and streamed), JSON mode / JSON-schema structured output
and multimodal input are forwarded; `modelName()` is ignored (one model per adapter).

### Local agent: terminal, browser, IDE via ACP

> [!TIP]
> **Supported front ends** — all on the same agent session (history, slash commands, approval mode):
>
> | Front end | Start with | Where it runs |
> |---|---|---|
> | Terminal | *(default)* / `--plain` | this console; `--plain` for piped, logged or line-only sessions |
> | Browser | `--web` | `http://127.0.0.1:8787/?token=…` — over SSH: `ssh -L 8787:127.0.0.1:8787 user@server` |
> | IDE via **ACP** | `--acp` | JetBrains IDEs and Zed natively, VS Code through an ACP extension |

`llama-atmosphere-agent/` is a copy-and-run **general-purpose agent on the JVM** — Claude Code /
OpenCode reduced to the essentials, fully offline; it edits files and, with `--allow-shell`, runs any command on your machine
(`docker`, `git`, build tools) — built from [Atmosphere](https://github.com/Atmosphere/atmosphere)'s
built-in OpenAI-compatible agent runtime (streaming, tool loop, workspace file tools) driven
**headless** against this project's OpenAI-compatible server. It is a standalone Maven project (not a
reactor module) published to Maven Central at the core's version, so the quickest way needs only
JDK 21+ and [JBang](https://www.jbang.dev) — it resolves the agent and the core with the natives of
every desktop platform:

```bash
jbang net.ladenthin:llama-atmosphere-agent:6.0.0 \
    --model Qwen3-4B-Instruct-2507-Q4_K_M.gguf --workspace /path/to/project
```

Or clone the repository and run it from that folder, which needs only JDK 21+ and Maven — the agent's pom pulls in the CPU natives jar of every desktop platform through `llama-platform`:

```bash
# get the folder and a tool-capable model (Qwen3-4B-Instruct-2507, 2.3 GB)
git clone --depth 1 https://github.com/bernardladenthin/java-llama.cpp.git
cd java-llama.cpp/llama-atmosphere-agent
curl -L --create-dirs -o models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf

# the agent with the model loaded in-process — an input prompt appears (/clear, /exit)
mvn -q compile exec:java \
    -Dexec.args="--model models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf --ctx-size 16384 --workspace /path/to/project --allow-shell"
```

**Straight from Maven Central instead of cloning.** The agent is published as a thin jar whose pom
names `llama-platform`, so [JBang](https://www.jbang.dev) resolves it with the CPU natives of every
desktop platform and starts it; a GPU is one more natives jar on the same line (the module jars are
additive, see [Choosing the natives jars](#choosing-the-natives-jars)):

```bash
jbang net.ladenthin:llama-atmosphere-agent:6.0.0 \
    --model Qwen3-4B-Instruct-2507-Q4_K_M.gguf --ctx-size 16384 --workspace /path/to/project --allow-shell

# e.g. with Vulkan on Linux x86-64 (any current GPU driver), all layers offloaded
jbang --deps net.ladenthin:llama:6.0.0:vulkan-linux-x86-64 net.ladenthin:llama-atmosphere-agent:6.0.0 \
    --model Qwen3-4B-Instruct-2507-Q4_K_M.gguf --ngl 99 --workspace /path/to/project
```

The agent carries no core of its own (started without one it stops with `NoClassDefFoundError:
net/ladenthin/llama/LlamaModel`); CI launches the published thin jar on one classpath with the
published core jars on every run (`smoke-agent-linux`) before anything is published.

> [!WARNING]
> `--allow-shell` lets the model run any command with your user's rights. By default every write and
> every command is confirmed on the console (`[y]es / [n]o / [a]uto`); `--auto` turns that off. Use a
> workspace you are willing to hand to the model.

In the REPL, `/help` lists the commands (`/status`, `/tools`, `/mode manual|auto`, `/compact`,
`/clear`, `/exit`); anything else goes to the model. A status line shows the workspace, the approval mode, the context used, the tool count and the model
(`[▤ /path/to/project · ⏸  manual · ▦ ~3.1k/16k · ⚒ 9 · ◆ local-model]`; `◇` instead of `◆` for a model
reached with `--base-url`), and the answer is rendered with
headings, bullets and code spans.

**Also in a browser or an editor.** The same agent session has two more front ends. `--web` serves it
to a browser on `127.0.0.1:8787` (Atmosphere's own AI console on an embedded Jetty, a random access
token in the printed address; from another machine open an SSH tunnel, `ssh -L 8787:127.0.0.1:8787
user@server`, rather than binding to the network). `--acp` speaks the
[Agent Client Protocol](https://agentclientprotocol.com) on stdin/stdout, so JetBrains IDEs and Zed —
and VS Code through an ACP extension — run it as their chat agent, with the editor's own permission
dialog for writes and commands:

```bash
jbang net.ladenthin:llama-atmosphere-agent:6.0.0 --model model.gguf --allow-shell --web
# JetBrains, ~/.jetbrains/acp.json: {"agent_servers": {"Local llama": {"command": "jbang",
#   "args": ["net.ladenthin:llama-atmosphere-agent:6.0.0", "--acp", "--model", "/path/model.gguf"]}}}
```

On Windows PowerShell quote the whole argument (`"-Dexec.args=--model models\… --allow-shell"`); for
the GPU add e.g. `-Dllama.classifier=vulkan-windows-x86-64` and `--ngl 99`. The agent's
[README](llama-atmosphere-agent/) walks through all of it step by step. Other ways to run it, e.g.
against a java-llama.cpp server that is already running (tool calling needs the Jinja chat template, which the server enables by default:
`--jinja` below only makes that explicit, and `--no-jinja` would make it refuse tool requests;
see [Running the server from Maven Central](#running-the-server-from-maven-central) for a GPU
backend):

```bash
# 1. the server, from Maven Central
jbang --deps net.ladenthin:llama:6.0.0:cpu-linux-x86-64 net.ladenthin:llama:6.0.0 \
    -m models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf --jinja --port 9931

# 2. the agent, from the llama-atmosphere-agent/ folder — an input prompt appears (/clear, /exit)
mvn -q compile exec:java \
    -Dexec.args="--base-url http://127.0.0.1:9931/v1 --workspace /path/to/project --allow-shell"

# a single turn instead of the prompt loop
mvn -q compile exec:java \
    -Dexec.args="--base-url http://127.0.0.1:9931/v1 --workspace /path/to/project --prompt 'Read the README and summarize it'"

# or without a separate server: load the GGUF in-process
mvn -q compile exec:java \
    -Dexec.args="--model models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf --ngl 99 --workspace /path/to/project"

# everything at once: shell access plus your own system prompt (replaces the built-in one)
mvn -q compile exec:java \
    -Dexec.args="--model models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf --ngl 99 --ctx-size 16384 --workspace /path/to/project --allow-shell --system 'You are a local assistant on this machine with full shell access. run_command executes any command line, including docker, git and build tools. When asked about the system, run a command instead of explaining it. Answer in the language of the user.'"
```

The full streaming tool-calling loop (tools → `delta.tool_calls` → Java tool → `role:"tool"` result →
next turn, over several rounds) is verified on every PR against the real `OpenAiCompatServer` with
no model, and in CI against the Qwen2.5-1.5B tool model — both gate every publish, as does the
release-jar smoke above. See
[`llama-atmosphere-agent/README.md`](llama-atmosphere-agent/) for the options and the verified
compatibility matrix.

### Model/Inference Configuration

There are two sets of parameters you can configure, `ModelParameters` and `InferenceParameters`. Both provide builder 
classes to ease configuration. `ModelParameters` are once needed for loading a model, `InferenceParameters` are needed
for every inference task. All non-specified options have sensible defaults.

```java
ModelParameters modelParams = new ModelParameters()
        .setModel("/path/to/model.gguf")
        .addLoraAdapter("/path/to/lora/adapter");
String grammar = """
		root  ::= (expr "=" term "\\n")+
		expr  ::= term ([-+*/] term)*
		term  ::= [0-9]""";
InferenceParameters inferParams = new InferenceParameters("")
        .withGrammar(grammar)
        .withTemperature(0.8f);
try (LlamaModel model = new LlamaModel(modelParams)) {
    model.generate(inferParams);
}
```

The grammar is llama.cpp's GBNF. A token rule names tokens by id: `<[1000]>`, since llama.cpp b12638
also several ids and inclusive ranges (`<[1000,1005-1010]>`) and their complement (`!<[1000-1010]>`). A
token a token rule names is matched as that token only: once the grammar names `<[98]>`, a character
rule such as `[a-c]` no longer takes token 98, even where its text would fit.

### Reactive integration (Reactor, RxJava, Kotlin Flow, Akka)

`LlamaIterable` (returned by `model.generate(...)` and `model.generateChat(...)`)
implements `Iterable<LlamaOutput> & AutoCloseable`, so every mainstream reactive
library wraps it in a few lines without `java-llama.cpp` pulling in a runtime
reactive dependency.

**Always wrap with the library's resource-management primitive** — `Flux.using`,
`Flowable.using`, Kotlin `use {}`, etc. — so that subscription cancellation flows into `LlamaIterable.close()`, which releases the task's
native reader and so cancels the generation in llama.cpp's server. A plain
`Flux.fromIterable(iterable)` or `for (x in iter)` loop will NOT close the iterable on cancel: the
generation keeps its slot until it stops on its own (e.g. `n_predict`, an end-of-generation token
or the end of the context), and its undelivered results stay queued until the model is closed.

#### Project Reactor (Spring WebFlux)
```java
Flux<LlamaOutput> tokens = Flux.using(
        () -> model.generate(params),
        Flux::fromIterable,
        LlamaIterable::close)
    .subscribeOn(Schedulers.boundedElastic());
```

#### RxJava 3 (also for RxAndroid)
```java
Flowable<LlamaOutput> tokens = Flowable.using(
        () -> model.generate(params),
        Flowable::fromIterable,
        LlamaIterable::close)
    .subscribeOn(Schedulers.io());
```

#### Kotlin Flow (Android / coroutines)

Ready-made: the optional [`net.ladenthin:llama-kotlin`](llama-kotlin/README.md) artifact ships
`generateFlow`/`generateChatFlow` extensions (close-on-cancellation included) plus `suspend` wrappers (`completeSuspend`, `chatSuspend`, `chatCompleteTextSuspend`, `embedSuspend`).
Only `completeSuspend` wires coroutine cancellation to the binding's cooperative `CancellationToken`;
the other three resume only after the native call has returned:

```kotlin
model.generateChatFlow(params).flowOn(Dispatchers.IO).collect { print(it.text) }
```

Hand-rolled equivalent (no extra dependency):
```kotlin
fun llama(model: LlamaModel, params: InferenceParameters) = flow {
    model.generate(params).use { iterable ->
        for (output in iterable) emit(output)
    }
}.flowOn(Dispatchers.IO)
```
The companion Android sample [LLaMAndroid](https://github.com/Rattlyy/LLaMAndroid)
demonstrates the `flow { for (output in model.generate(params)) emit(output) }`
shape against the upstream binding. Wrap the `for` loop in
`.use { }` if your collector may cancel mid-stream — otherwise the generation keeps its slot until its natural stop, and its undelivered results stay
queued until the model is closed.

#### Akka Streams
```scala
val tokens: Source[LlamaOutput, NotUsed] = Source
    .unfoldResource[LlamaOutput, LlamaIterator](
        () => model.generate(params).iterator(),
        it => if (it.hasNext) Some(it.next()) else None,
        _.close()) // Akka's blocking-IO dispatcher by default; closes the iterator on completion, failure and cancellation
```

**Why no built-in `Publisher`?** Earlier snapshots of this fork shipped a
hand-rolled `LlamaModel.streamPublisher(...)` returning a Reactive Streams
`Publisher<LlamaOutput>`. Since every reactive library bridges blocking
iterables in a few lines via its own resource-management primitive, the binding
now stays free of any reactive runtime dependency — pick whichever library your
app already uses. The pattern is verified end-to-end by
`ReactorIntegrationTest` in the test sources.

### Logging

Per default, llama.cpp writes its log as text to **stderr** (`0.00.035.060 I slot …` once a model is
loaded): the server's own `srv …` / `slot …` lines, the llama/ggml warnings and errors and, from
verbosity 4 on, the llama/ggml info lines as well.
All of it can be intercepted via the static method
`LlamaModel.setLogger(LogFormat, BiConsumer<LogLevel, String>)`: with a callback set, every line goes
to the callback instead of the console (a `setLogFile` file keeps receiving them). The callback
survives model loads, so set it before `new LlamaModel(…)` to capture the loading lines too.
`LogFormat.TEXT` hands over the bare message, `LogFormat.JSON` one JSON object per line. Passing
`null` as the callback restores the console output (always llama.cpp's own text format; the format
argument only matters with a callback). Logging can be disabled by passing an empty callback.
Messages arrive asynchronously from llama.cpp's log worker thread; replacing or removing the logger
flushes what is queued to the previous callback first. The verbosity threshold
(`ModelParameters.setLogVerbosity(int)`, llama.cpp's `-lv`: 1 errors, 2 warnings, 3 info, 4 trace,
5 debug) applies before the callback: `2` keeps warnings and errors and silences the per-request
INFO lines, which is what a console application sharing the terminal with its own output wants.

```java
// Re-direct log messages however you like (e.g. to a logging library)
LlamaModel.setLogger(LogFormat.TEXT, (level, message) -> System.out.println(level.name() + ": " + message));
// Back to llama.cpp's own console output (stderr)
LlamaModel.setLogger(LogFormat.TEXT, null);
// Disable logging by passing a no-op
LlamaModel.setLogger(LogFormat.TEXT, (level, message) -> {});
```

The `LogLevel` enum values passed to the callback correspond to the native llama.cpp log levels:

| Value | Meaning |
|---|---|
| `DEBUG` | Verbose diagnostic output |
| `INFO` | Informational messages about model loading and inference |
| `WARN` | Non-fatal warnings |
| `ERROR` | Errors that may affect inference results |

### Mixture-of-experts models on the CPU

A mixture-of-experts model (gpt-oss, Qwen3-MoE, ...) whose expert weights the CPU backend repacks at
load -- MXFP4, Q4_0, IQ4_NL and Q4_K experts on an AVX2 or ARM CPU -- runs its expert
multiplications through a path this project changes (`llama/patches/0022`): the tokens routed to one
expert are multiplied together, and the work is handed out to the threads in small units, so a slower
core takes fewer of them. Upstream llama.cpp multiplies one token at a time and gives every thread a
fixed share. The results are the same up to rounding; measured on gpt-oss-20b in a sandbox, prompt
processing was 47 % faster and token generation 26 %
([`docs/benchmarks/moe-mxfp4-cpu-alderlake.md`](docs/benchmarks/moe-mxfp4-cpu-alderlake.md)).
With trained weights (gpt-oss-20b, Qwen3-30B-A3B, OLMoE) prompt processing was 13 % to 66 % faster
on a Zen 3, a Neoverse-N1 and an IBM z16, token generation unchanged
([`docs/benchmarks/moe-repack-real-weights.md`](docs/benchmarks/moe-repack-real-weights.md)).

Both paths stay available, so the difference can be measured on your own machine:

```java
LlamaModel.setCpuMoeBatched(false); // upstream's path
LlamaModel.setCpuMoeBatched(true);  // the batched path (the default)
boolean batched = LlamaModel.isCpuMoeBatched();
```

The switch is process-wide and takes effect from the next computation on, for `NativeServer` as well.
`GGML_CPU_REPACK_MMID_BATCHED=0` (or `false`, `off`, `no`, in any case) in the environment starts a
process on upstream's path without a line of code, e.g. for the server launched from the command line;
any other value leaves the batched path on.

## Importing in Android

> [!IMPORTANT]
> **Minimum Android version: API 28 (Android 9.0 Pie).** Devices running
> Android 8.1 (API 27) or earlier are not supported.

### Option 1 (recommended): the `llama-android` AAR from Maven Central

One dependency line in Android Studio — no submodule, no NDK build, no manual ProGuard rules:

```kotlin
dependencies {
    implementation("net.ladenthin:llama-android:6.0.0")
    // additionally, for Qualcomm Adreno GPUs (device must provide an OpenCL ICD) -- the OpenCL
    // backend module; it depends on llama-android, so the line above may also be left out:
    // implementation("net.ladenthin:llama-android-opencl:6.0.0")

    // optional Kotlin coroutines facade (Flow streaming + suspend wrappers):
    implementation("net.ladenthin:llama-kotlin:6.0.0")
}
```

The AAR carries the full `net.ladenthin:llama` Java API, the CI-built native library with ggml's
CPU backend modules (one per instruction-set level, ARM feature levels on `arm64-v8a` and x86
levels on `x86_64`, the best for the device loaded at start) for
`arm64-v8a` (devices) **and** `x86_64` (Android Studio emulator, Chromebooks — app bundles
split per ABI so phones download only arm64), all 16 KB page-size compliant, consumer
R8/ProGuard rules (applied automatically), and a manifest `minSdkVersion 28` that AGP
enforces against your app. The OpenCL AAR adds the `libggml-opencl.so` module, which the same
start loads when the device has an OpenCL ICD and skips otherwise. CI boots an x86_64 emulator
and runs real on-device inference against the CPU AAR's `x86_64` libraries on every run; the
`arm64-v8a` libraries and the OpenCL AAR are checked for structure and dependencies, not run on a device.
Do **not** also depend on the desktop `net.ladenthin:llama` JAR in the same app — the AAR
already contains those classes (the JAR carries no natives since 6.0.0, it would only duplicate
every class). See [`llama-android/README.md`](llama-android/README.md) and
[`llama-kotlin/README.md`](llama-kotlin/README.md) for details.

**Runnable example app — "LLM Service".** A minimal, KISS, fully-offline on-device chat app
— pick a GGUF from the file system, then chat with it, tokens streaming into a Jetpack
Compose UI, with a 13-language flag picker and private local save/load — lives in
[`android-llmservice/`](android-llmservice/README.md) (`net.ladenthin.android.llmservice`).
It builds with plain Gradle/AGP (no Android Studio required), produces a Play-shaped signed
`.aab`, and is validated in CI by a real on-device emulator UI test. See its README for the
build, signing/Play, and testing walkthrough.

**Video input on Android.** An app cannot run the `ffmpeg` program llama.cpp decodes video with, so
the AAR carries `net.ladenthin.llama.android.MediaRetrieverVideoDecoder`: it asks the platform's
`MediaMetadataRetriever` for the frames (the codecs of the device, rotation applied) and hands them to
the model. Load a vision model with it and send a video like an image:

```kotlin
val model = LlamaModel(
    ModelParameters().setModel(modelPath).setMmproj(mmprojPath),
    null,                              // no load-progress callback
    MediaRetrieverVideoDecoder(),
)
val message = ChatMessage.userMultimodal(
    ContentPart.text("What happens in this video?"),
    ContentPart.videoBytes(bytes, "video/mp4"),
)
```

llama.cpp samples 4 frames per second (`setVideoFps`), each as costly as an image, and the whole file
is held in memory: this is for short clips. The example app [`android-llmservice/`](android-llmservice/README.md)
does exactly this behind its attach button.

### Option 2 (advanced): build from source inside your app

Use this only if you need to patch the native layer or build for an ABI this project does
not ship.
1. Add java-llama.cpp as a submodule in your an droid `app` project directory
```shell
git submodule add https://github.com/bernardladenthin/java-llama.cpp 
```
2. Declare the library as a source in your build.gradle
```gradle
android {
    val jllamaLib = file("java-llama.cpp")

    // Execute "mvn compile" in the llama/ core module if its target/ doesn't exist
    // (the repository root is the Maven reactor aggregator; the native core lives in llama/).
    // No "mvn compile" step is needed: under AGP, CMake takes OS_NAME/OS_ARCH from ANDROID_ABI,
    // and the JNI header (llama/src/main/cpp/jllama.h) is committed.

    ...
    defaultConfig {
	...
        externalNativeBuild {
            cmake {
		// Add an flags if needed
                cppFlags += ""
                arguments += ""
            }
        }
    }

    // Declare c++ sources
    externalNativeBuild {
        cmake {
            path = file("$jllamaLib/llama/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    // Declare java sources
    sourceSets {
        named("main") {
            // Add source directory for java-llama.cpp
            java.srcDir("$jllamaLib/llama/src/main/java")
        }
    }
}
```
The sources need the core's compile dependencies in the app's `dependencies { }`: `com.fasterxml.jackson.core:jackson-databind`, `org.slf4j:slf4j-api` and `org.jspecify:jspecify`, plus `org.projectlombok:lombok` as `compileOnly` + `annotationProcessor` and `org.codehaus.mojo:animal-sniffer-annotations` as `compileOnly` (versions in `pom.xml` and `llama/pom.xml`). Three files of `llama/src/main/java` do not compile against `android.jar` and have to be excluded from the source set: `module-info.java`, `net/ladenthin/llama/server/OpenAiCompatServer.java` (the JDK's `com.sun.net.httpserver`) and `net/ladenthin/llama/server/ServerLauncher.java`, which calls it. The AAR of Option 1 avoids all of this: it ships the classes jar Maven compiled.

3. Exclude `net.ladenthin.llama` in proguard-rules.pro (the full rule set the AAR ships is [`llama-android/consumer-proguard.txt`](llama-android/consumer-proguard.txt))
```proguard
-keep class net.ladenthin.llama.** { *; }
```

## TODO

Open work items live in [`TODO.md`](TODO.md), among them widening the PIT mutation-testing gate.

## Feature Ideas

Forward-looking ideas being tracked for this fork:

- **Adopt feature ideas from the Kotlin Llama Stack client.** Candidates (multimodal image input, typed chat messages, async API, batch inference, typed usage/timings) are inventoried with effort estimates in [`docs/feature-investigation-llama-stack-client-kotlin.md`](docs/feature-investigation-llama-stack-client-kotlin.md), derived from [`ogx-ai/llama-stack-client-kotlin`](https://github.com/ogx-ai/llama-stack-client-kotlin).
- **Ship a directly Android-capable artifact — DONE.** `net.ladenthin:llama-android` / `llama-android-opencl` (AARs: the CPU one for arm64-v8a and x86_64, the OpenCL one for arm64-v8a; minSdk 28, consumer ProGuard rules, 16 KB page-size compliant) plus the optional `net.ladenthin:llama-kotlin` coroutines façade ship from this repo — see [Importing in Android](#importing-in-android). Typed image input for VLMs is covered by `ContentPart.imageBytes(...)` / `imageFile(...)` (see the multimodal section), so downstream Android projects can drop their dependency on [`ogx-ai/llama-stack-client-kotlin`](https://github.com/ogx-ai/llama-stack-client-kotlin) entirely. A dedicated KISS example app — **"LLM Service"** (SAF model picker + Compose streaming chat, 13-language flag picker, private local save/load, plain Gradle/AGP, signed `.aab`, on-device emulator UI test) — ships in [`android-llmservice/`](android-llmservice/README.md).
- **Resolve all upstream `kherud/java-llama.cpp` open issues.** All 37 open issues at fork time are catalogued with per-issue verdicts in [`docs/history/49be664_open_issues.md`](docs/history/49be664_open_issues.md); fixes land in this fork as they are completed. Vision inputs (issues [#103](docs/history/49be664_open_issues.md#103--vlm-support--image-input-for-multimodal-models) and [#34](docs/history/49be664_open_issues.md#34--support-multimodal-inputs)) are now wired end to end through blocking, typed, streaming, and OpenAI-compatible request surfaces.

## Troubleshooting

### Windows: EXCEPTION_ACCESS_VIOLATION with msvcp140.dll

A crash of this shape was reported against early releases:

```
EXCEPTION_ACCESS_VIOLATION (0xc0000005) at pc=0x00007ffa8f4b2f58
C [msvcp140.dll+0x12f58]
```

**This cannot come from this library any more, and the old advice here — deleting
`msvcp140.dll` from your JDK — is obsolete. Do not do it.** The Windows natives link the C++
standard library and vcruntime statically (hybrid CRT), so they do not import `msvcp140.dll`,
`vcruntime140.dll` or `vcruntime140_1.dll` at all; the only non-OS import left is the Universal
CRT, which Windows itself provides and keeps updated. The import table of `jllama.dll` is `KERNEL32`, `ADVAPI32`, `SHELL32`, `WS2_32`, `CRYPT32`
(cpp-httplib's certificate-store lookup for HTTPS), the `api-ms-win-crt-*` forwarders, and the
`ggml-base.dll`, `ggml.dll`, `llama.dll` and `mtmd.dll` shipped next to it. CI enforces that per
release (`.github/buildcheck/nativedeps.py` holds every Windows CPU directory to an exact allowlist
of those OS DLLs plus the files next to the library).

The report dates from before that: the troubleshooting note was written on 2026-04-04 and the
switch from the DLL runtime (`/MD`) to a static one landed on 2026-05-13, so releases from
**5.0.0** on are unaffected. An older JDK does ship its own outdated `msvcp140.dll` next to
`java.exe`, and Windows resolves an import from the already-loaded module list before searching
any directory -- which is why a library that *did* import it got the JDK's copy. Removing the
dependency fixes that by construction, where moving files around could not.

If you still see a crash inside `msvcp140.dll`, it originates in **another** native library loaded
into the same JVM, not in `jllama.dll` -- check the rest of the `hs_err` frame list. Please open an
issue with that file rather than editing your JDK installation.

### Windows: DLLs on a WDAC / AppLocker-managed client, and the code signature

Whether the Windows DLLs of a build are **Authenticode-signed** is in its `jllama-build.txt`
(`signed=yes` or `signed=no`, also `LlamaModel.getJllamaBuildInfo()` and `Diagnose`). The pipeline
signs them with the project's SSL.com code-signing certificate (eSigner) on a publish run started
with the `sign_windows` switch, snapshot or release, **once the certificate exists** (the signature
carries an RFC 3161 timestamp, and such a run refuses to ship an unsigned DLL); a run without the
switch, a pull-request build and a local build say `signed=no`. Check a DLL with
`Get-AuthenticodeSignature <dll>` in PowerShell or `signtool verify /pa /v <dll>`: the publisher is
the project's owner. Upstream llama.cpp ships its DLLs unsigned. The `.asc` next to every jar is the
project's OpenPGP signature, which Windows does not look at. `LlamaLoader` extracts the DLLs into
the temp directory on first use. A client whose
application-control policy (WDAC, AppLocker) blocks unsigned DLLs, or any DLL under `%TEMP%`,
refuses the load with `UnsatisfiedLinkError`. The way out is a directory the policy allows: unpack
the natives jar's `net/ladenthin/llama/Windows/x86_64/cpu/` directory there (a GPU module jar's
files flat next to it, if you use one) and start the JVM with
`-Dnet.ladenthin.llama.lib.path=<that directory>`, which loads from it without extracting anything
-- the full recipe is in [Natives outside Maven](#natives-outside-maven-the-natives-directory). (Until
5.2.x this advice did not work on the modular Windows build: the `lib.path` branch loaded only
`jllama.dll`, whose imports of `ggml.dll` and `ggml-base.dll` Windows then looked for next to
`java.exe`; the branch now preloads what `jllama-extras.txt` names, and CI runs it on every
desktop platform.) A signed DLL is also what lets such a policy allow the files by publisher
instead of by hash.

### Contributors: build with Temurin 25

CI and `.java-version` use Temurin 25. This is the build JDK, not the runtime floor:
the core still compiles with `--release 8`, and other modules retain their declared targets.
`mvn -version` shows the JDK Maven actually uses. Historically, Oracle JDK 21 rejected the
`-XDaddTypeAnnotationsToSymbol=true` flag required by NullAway below JDK 22; Temurin 21
accepted it. That older-JDK incident does not require raising any bytecode target.

### Contributors: do not upgrade jqwik past 1.9.3

> ⚠️ **DO NOT UPGRADE jqwik past 1.9.3.** jqwik 1.10.0 added an anti-AI prompt-injection string to test stdout; the 1.10.1 user guide states the library "is not meant to be used by any 'AI' coding agents at all." 1.9.3 is the last pre-disclosure release and is the pinned version. See the "jqwik Policy" section of `CLAUDE.md`, which points to the cross-repo policy `workspace/policies/jqwik-prompt-injection.md`, for the full context. Dependabot is configured to ignore **all** `net.jqwik` updates (every version, including patches) — see the `ignore` rule in [`.github/dependabot.yml`](./.github/dependabot.yml).

## Similar Projects / Usage

**Bindings / wrappers**

- [kherud/java-llama.cpp](https://github.com/kherud/java-llama.cpp) — the upstream Java binding this project was forked from (see the note at the top of this README); development continues independently here, with the fork-time upstream issues catalogued in [`docs/history/49be664_open_issues.md`](docs/history/49be664_open_issues.md).
- [llamacpp4j](https://github.com/sebicom/llamacpp4j) — alternative Java/JNI binding to llama.cpp (SWIG-generated facade); pre-GGUF, dormant since 2023 but historically the other Java JNI option.
- [llama-cpp-python](https://github.com/abetlen/llama-cpp-python) — the Python llama.cpp binding; the de-facto feature benchmark among llama.cpp bindings (server mode, multimodal, speculative decoding).
- [LLamaSharp](https://github.com/SciSharp/LLamaSharp) — C#/.NET llama.cpp binding with per-backend runtime packages (CPU/CUDA/Vulkan/Metal), the .NET analogue of this project's classifier matrix.
- [node-llama-cpp](https://github.com/withcatai/node-llama-cpp) — Node.js/TypeScript llama.cpp binding (prebuilt binaries, JSON-schema-constrained output, function calling).
- [LLaMAndroid](https://github.com/Rattlyy/LLaMAndroid/tree/main/app) — Android app demonstrating usage of llama.cpp bindings.
- [llama-stack-client-kotlin](https://github.com/ogx-ai/llama-stack-client-kotlin) — Kotlin client for the Llama Stack API with an ExecuTorch-backed local-inference path (the [`llama-android`](llama-android/) AAR + [`llama-kotlin`](llama-kotlin/) façade cover the same on-device ground natively).
- [llama.cpp-android-tutorial](https://github.com/JackZeng0208/llama.cpp-android-tutorial) — Step-by-step tutorial for running llama.cpp on Android.

**Other local inference stacks (no llama.cpp JVM binding)**

- [Ollama](https://github.com/ollama/ollama) — llama.cpp-based local model runner with its own HTTP API and model registry. This project's OpenAI-compatible server implements the Ollama-native API surface (`/api/version`, `/api/tags`, `/api/show`, `/api/chat`, `/api/generate`), so Ollama-speaking clients (e.g. VS Code Copilot's Ollama provider) work against an in-process jllama model.
- [ExecuTorch](https://github.com/pytorch/executorch) — PyTorch's on-device inference runtime (`.pte` models, XNNPACK/NPU delegates); the engine behind `llama-stack-client-kotlin`'s local mode and the main non-llama.cpp alternative for Android on-device inference (GGUF is not supported there — different model format ecosystem).

**Pure-Java single-model inference (no JNI / no llama.cpp)** — Alfonso² Peterssen's `*.java` family of standalone, dependency-free Java inference runtimes, one per model architecture. Useful when JNI is unavailable (e.g. some sandboxes / GraalVM native-image scenarios) or when you want a single jar with no native side at all. Different design point from this project, which prioritises GGUF compatibility and llama.cpp performance via JNI.

- [llama3.java](https://github.com/mukel/llama3.java) — Llama 3 / 3.1 / 3.2 inference.
- [gemma4.java](https://github.com/mukel/gemma4.java) — Gemma 4 (and earlier Gemma 2/3) inference.
- [gptoss.java](https://github.com/mukel/gptoss.java) — GPT-OSS architecture inference.
- [qwen35.java](https://github.com/mukel/qwen35.java) — Qwen 3.5 inference.
- [nemotron3.java](https://github.com/mukel/nemotron3.java) — NVIDIA Nemotron-3 inference.

**Pure-Java inference engines (no JNI / no llama.cpp)**

- [Jlama](https://github.com/tjake/Jlama) — a full pure-Java LLM inference engine for the JVM (multiple model architectures, quantization, and distributed inference) built on the Java Vector API. A no-native alternative to the JNI approach here; different design point (pure JVM portability vs. GGUF compatibility and llama.cpp performance via JNI).

**Frameworks / orchestration**

- [LangChain4j](https://github.com/langchain4j/langchain4j) — LLM-application framework for Java (chat, embeddings, RAG, tool calling, agents) over a unified provider API. This project ships a first-class **in-process** integration — see the [`llama-langchain4j`](llama-langchain4j/) module — so a llama.cpp model plugs straight into LangChain4j's `ChatModel` / `StreamingChatModel` / `EmbeddingModel` / `ScoringModel` without an HTTP hop.
