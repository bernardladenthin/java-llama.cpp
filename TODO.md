<!--
SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>

SPDX-License-Identifier: MIT
-->

# TODO — java-llama.cpp

Open work items and the decisions that constrain them. Cross-cutting tracking lives in
[`../workspace/crossrepostatus.md`](../workspace/crossrepostatus.md);
items here are jllama-specific or are this repo's slice of a
cross-cutting initiative.

**Completed work is not recorded here.** It lives in git history and in
`crossrepostatus.md`; a finished item is deleted from this file rather than annotated,
so entries below describe remaining work or an explicit deferral policy.

## After the 6.0.0 release — open

6.0.0 is published (Central, GitHub Release, attestations; Publish run 40239731871); `main` is at
`6.1.0-SNAPSHOT`. What the release left open:

- [ ] **Owner:** turn off GitHub's "Automatic dependency submission" (repository settings, Code
      security). The generated run fails on every push (it has no JDK 22+ toolchain);
      `dependency-submission.yml` (JDK 25, `push` on `main`) replaces it. A bot token cannot change
      the setting (403).
- [ ] **Owner: the open points of the natives license texts** (`llama/legal/natives/`, in every
      natives jar since 2026-10-25): whether the oneMKL SYCL headers compiled into the two SYCL
      modules need Intel's Simplified Software License text (it ships only in Intel's installer); the
      provenance of the DRY sampler in `src/llama-sampler.cpp` (upstream treats it as an MIT
      contribution by its author; KoboldCpp, where it came from, is AGPL-3.0); the third-party logos
      the WebUI embeds (trademarks, no license text). The WebUI package list is an upper bound
      (imports + lockfile); an exact list from the bundle would need a plugin in upstream's build.
- [ ] After publication: carry out the upstream submissions queued below (`main` is at
      `6.1.0-SNAPSHOT` since the post-release bump).
- [ ] **The automated post-release check** (`.github/workflows/post-release.yml`,
      docs/post-release-check.md "Automated") is proven by hand: the `workflow_dispatch` with `v6.0.0`
      (run 40515663015, 2026-10-27) passed the 8 audit checks, `post-release-check.py` (failing android
      on exactly the expected checker-qual finding, fixed since) and all four Java 8 consumers, and
      `LocalCheck` / `FfmCheck` passed against the 6.0.0 jars from Central. Open: the first
      `workflow_run` after 6.1.0. The `workflow_run` runs after #573 and since (40367736958,
      40367890447, ...) ended `skipped`, correctly: no `v*` tag is behind those Publish runs.

## Delivery roadmap — remaining work

The remaining items retain the numbering of the 2026-10-15 roadmap referenced by `CLAUDE.md`.
Done and therefore deleted here, while comments in the code still name them by number: **1** the
provenance record (`jllama-build.txt` keys, `jllama-sbom.json`, `docs/patches.md`; CLAUDE.md,
"Modular natives"), **2** the natives directory as a tested contract (`lib.path`; CLAUDE.md, "Native
Library Resolution"), **4** export hygiene (the export lists; CLAUDE.md, "Natives jars"), **5** the
model-backed plain-C smoke (`c_abi` loads, tokenizes and completes a generated model in every modular
build job; CLAUDE.md, "Modular natives"), **6** the
signed source archive of a release (CLAUDE.md, "Source archive"; the push of the pinned commit to a
fork was removed again on 2026-10-25, the owner maintains that fork), **7** layer B, the `jllama_*`
C API (CLAUDE.md, "The C API"; `docs/c-api.md`), **9** the decision for 6.0.0
(6.0.0 is released; CHANGELOG) and **10** `llama-ffm` (CLAUDE.md, "Java 22+ without JNI").
Windows code signing stays deferred by the owner's decision. Vendor hash pinning and the
measurements below remain open hardening/coverage work; they do not establish a runtime defect.

### 3. Hard pinning (C.2) — four repos

- [ ] **Pin the vendor checksums into `publish.yml`** (`OPENVINO_LINUX_SHA256`,
      `OPENVINO_WINDOWS_SHA256`, `VULKAN_SDK_SHA256`). The fallback verifies downloads against
      vendor-hosted checksums, but an archive and checksum replaced together would still pass.
      Obtain the values from a trusted download or the successful Publish logs and verify them
      before pinning. `CUDA_REDIST_MANIFEST` is already version-pinned.
- [ ] **Hash the oneAPI installers and Level Zero downloads.** Both SYCL jobs use versioned
      `ONEAPI_DLE_URL` / `ONEAPI_ONEDNN_URL` installers (Deep Learning Essentials 2026.2.0 and
      oneDNN 2026.1.0 since b12283). Download them on a machine that can reach Intel, then add pinned SHA-256
      checks; do the same for the Level Zero debs and SDK zip.
- [ ] **Hash the ROCm wheels.** `stable.repo.amd.com/rocm/whl-next/` is a moving index; versions
      are constrained with `==`, but hashes are absent. Generate a complete hash-pinned
      requirements file for `rocm[libraries,devel]` using `pip download` / `pip hash`, then use
      `pip install --require-hashes`.
- [ ] BoringSSL's tag pin (`BORINGSSL_VERSION` in upstream's
      `vendor/cpp-httplib/CMakeLists.txt`) remains an upstream follow-up; no downstream override.

### 8. Cached/uncached reproducibility measurement (C.3)

- [ ] Compare native hashes from cached and uncached builds of the same commit before considering
      a reproducibility job as a replacement for disabling the shared cache on release tags.
      The release-tag cache bypass is already implemented.

### 11. Windows code signature — deferred by the owner (C.4, C.5)

The signing implementation and `--require-signed` checks exist. A successful
`sign-windows-natives` job without the `sign_windows` switch is an unsigned pass-through and
does not prove Authenticode signing. The owner selected SSL.com IV + eSigner; macOS remains
ad-hoc signed with GPG/Sigstore provenance, without an Apple Developer subscription.

- [ ] **Owner:** obtain the SSL.com IV certificate, enroll it in eSigner and verify the quota
      against **35 DLL signatures per run**. Configure `ES_USERNAME`, `ES_PASSWORD`,
      `CREDENTIAL_ID`, `ES_TOTP_SECRET` in `maven-central`; keep the TOTP secret scoped to the
      signing job. Recheck pricing before ordering (the original estimate was ~129 USD/year
      for the certificate plus ~15–20 USD/month, metered, for eSigner).
- [ ] Dispatch a first signed run on `main` with `sign_windows` and without
      `publish_to_central`. Verify the publisher on an unpacked `jllama.dll` with
      `Get-AuthenticodeSignature` / `signtool verify /pa /v`, signed Windows smoke artifacts and
      `package`'s `--require-signed` check; then verify a signed snapshot publication.
      `ES_ENDPOINT=https://cs-try.ssl.com` can prove the sandbox flow, but its certificate is
      not trusted by Windows. Unsigned delivery remains possible under the existing owner decision.
- [ ] **Owner:** delete the Azure Trusted Signing account of the first signing plan, if it still exists.
      It costs 9.99 USD/month and cannot sign for the owner: Microsoft's identity validation does not
      take an individual in Germany. CLAUDE.md ("Code signing of the Windows DLLs") lists it as the
      first of the owner's steps.

## What still has to be measured

Kept as a list because each entry names the machine it needs -- the harness is
[`docs/benchmarks/ec2-harness.md`](docs/benchmarks/ec2-harness.md) and a run is cents:

| what | needs | why it cannot wait for CI |
|---|---|---|
| **OpenVINO on an Intel GPU/NPU** | suitable Intel device, unavailable to these sessions | the 21.7x/336x figures are CPU-plugin fallback only; they do not prove GPU/NPU execution |
| the two **SME** aarch64 modules | Linux aarch64 with SME, absent from current CI/cloud machines | macOS's static Metal library does not exercise these modules |
| **gpt-oss-20b on both MoE paths of `llama/patches/0022`**, on the **Core Ultra 7 165U** (`-t 6/8/10`) | the laptop; switch with `LlamaModel.setCpuMoeBatched` or `GGML_CPU_REPACK_MMID_BATCHED=0` ([`docs/benchmarks/moe-mxfp4-cpu-alderlake.md`](docs/benchmarks/moe-mxfp4-cpu-alderlake.md)) | upstream's static work split meets real P-, E- and LP-E-cores only there; the sandbox could emulate one slow core for prompt processing (−49 % upstream's path, −24 % batched) but not for generation |
| **`llama/patches/0022` with real weights on the CPU families still missing** -- done on Zen 3 (AVX2, `haswell`), a Neoverse-N1 (dotprod, `armv8.2_2`) and an IBM z16 (VXE, `z16`), with gpt-oss-20b, Qwen3-30B-A3B Q4_K_M and OLMoE Q4_0 ([`docs/benchmarks/moe-repack-real-weights.md`](docs/benchmarks/moe-repack-real-weights.md): +13 % to +66 % prompt processing, generation unchanged, KLD 0 for MXFP4/Q4_0); the same `llama-bench` + `llama-perplexity --kl-divergence` pair, both switch positions, on the rest | x86-64 with AVX-512/AMX and Zen 4 (EC2 or Vultr, paid: the `sapphirerapids` and `zen4` modules); aarch64 with i8mm/SVE (Graviton 3/4, paid: the `q4_K_8x8` / `q4_0_4x8` kernels) | each module calls other gemm kernels; the N1 run found a defect (Q4_K −18 % at 32 threads, fixed) that x86 did not show. The C++ guard (`test_moe_repack`) still skips every type on s390x, where nothing is repacked in the scalar test build; on the other jobs it skips only the types their CPU does not repack (Q2_K without AVX-512, Q8_0, Q5_K and Q6_K on x86) |
| [`docs/local-test-plan.md`](docs/local-test-plan.md) parts A–D on the **Core Ultra 7 165U** | the laptop the Windows guide (#575) is written for | part A -- which CPU module ggml picks there and what it gains -- is what CI cannot measure; the only report so far is the Zen 3 one (`docs/handover/local-agent-report-b11538-windows.md`). One result file per machine, unmeasured values marked as such |
| **JVM start-up share of a cold one-token run** (the draft model and Qwen3-0.6B, three warm runs, JVM start and class loading apart from the model load) -- the trigger of GraalVM Native Image, deferred until a consumer asks for an executable or this share dominates ([`docs/graalvm-native-image-evaluation.md`](docs/graalvm-native-image-evaluation.md)) | any machine with the two models; one result file per machine (`docs/local-test-results-<cpu>.md`) | the evaluation names it a local measurement: below ~10 % of the run Native Image buys nothing, above ~50 % it is worth a second build matrix; nothing is built for Native Image before then |
| **The next costs of gpt-oss-20b on the `alderlake` module after `llama/patches/0022`**: the Q8_0 GEMV of token generation (45.5 % of its time after the fix; x86 has no repacked Q8_0 path, ARM has one) and flash attention at long contexts (64 query heads over 8 KV heads; with 8,192 tokens in the cache pp512 39.28 and tg32 4.99 against 64.10 and 9.63) | a profile of the module, as in [`docs/benchmarks/moe-mxfp4-cpu-alderlake.md`](docs/benchmarks/moe-mxfp4-cpu-alderlake.md) (next step 4) | unmeasured as fixes; which kernel change pays is a profiler question for one module at a time, and CI runs no profiler |

## Review round of 2026-11-29 (37 agents, b12843) -- open findings

Open findings of 37 review agents, each on one module or perspective (read-only, measured where marked):
`[ ]` open, `[-]` declined or recorded elsewhere, with the reason. A fixed item is deleted from this
section; its test (red without the fix) and its CHANGELOG entry record it. Duplicates across agents
point at the first ID.

#### S -- TTS (agent 14)

- [ ] **S1** The TTS load does not run the gen helper's context check: `mtmd_helper::gen_audio::init` / `valid()` run only in `synthesize` (`tts_engine.cpp`), so a pipeline that refuses its context (YuE2's `check_context` in `mtmd-helper-gen.cpp`) fails at the first synthesis instead of at the `TextToSpeech` load. A check at load (`engine_init`) should keep llama.cpp's reason in its message, as `engine_synthesize` does (it appends the first error line libmtmd logged).
- [ ] **S2** No test observes that Chatterbox Multilingual gets no `[english]` prefix when the caller names no language (`tts_pipeline_lang` in `tts_params.hpp`). CI's multilingual pair could hold it in `ChatterboxIntegrationTest`: at a fixed seed, a synthesis without a language must differ from one with `english`.
- [ ] **S3** bug: temperature never reaches backbone sampler (no temp step); defaults differ from upstream /tts (repeat 1.05 vs off, seed random vs 0, top-k 40 vs 4); Java topK=4 also caps Qwen3-TTS code predictor (model default 50). tts_engine.cpp:153-165. Audit detail: the topK javadoc says 'semantic (backbone) token stream' only, although topK also caps the Qwen3-TTS code predictor. Partly done 2026-12-06: the temperature is the last step of the backbone sampler when given, as upstream's /tts (`build_tts_sampling` in tts_params.hpp, `TtsSampling.TheBackboneTakesTheRequestsTemperature`, red before). The topK Javadoc names the code predictor too (2026-12-06). Open, a product decision: the defaults (upstream: repeat penalty 1.05, top-k 40, the server's seed; here off, 4, the caller's).
#### C -- C API (agent 11)

- [ ] **C1** A log callback that calls an inference function is not refused: `refused_in_log_callback` (`jllama_api.cpp`) refuses the logger swap, the loads, quantize/imatrix/merge, the trainer, the servers and the RPC serve from a callback, but not an inference call. Such a call waits for the server's thread, which deadlocks once that thread logs more than the 512 lines common_log's queue holds. Refuse the inference functions too, or name the limit on `jllama_log_fn` in `jllama_api.h`.
#### G -- ggml CPU patches (agent 4)

- [ ] **G3** An s390x `arch15` (z17) CPU variant would score what `z16` scores, and `ggml_backend_load_best` keeps the first of a tie in directory order (a strict `>`), so a z16 could load z17 code (SIGILL). Before such a variant is enabled, its score needs a hwcap2 probe (`cpu-feats.cpp`); until then `build-linux-s390x` fails when a CPU module besides z13/z15/z16 ships.
- [ ] **G6** doc/nit: 0017's byte-wise prefetch now prefetches x[ib+1]/x[ib+2] (near, ~no effect); drop 0017 or choose a measured distance.
#### J -- JNI (agent 12)

- [ ] **J6** nit: bad_alloc into C frames. (Done 2026-12-06: the array helpers, synthesizeNative and voicesNative leave the JVM's pending OutOfMemoryError in place instead of a ThrowNew over it, parse_jstring checks GetByteArrayElements, parse_string_array clears a failed element's error; `PrimitiveArrayConversion/EmbeddingToJfloatArray.AllocFailsWithTheJvmsErrorPending_LeavesItInPlace` and its `TokensToJintArray` twin.)
#### Ld -- Loader (agent 19)

- [ ] **Ld2** The extraction directories sit directly in the shared temp directory under predictable names (`LlamaLoader.prepareExtractionDirectory`). Another user who creates one first makes this user extract into a fresh, unreused `createTempDirectory` at every start: a nuisance, no longer a takeover. A per-user parent directory, made `rwx------` and checked for owner and link like the directories in it, would end it.
- [ ] **Ld5** Not measured on Windows: two JVMs starting on a cold extraction directory, where the second one's move onto a DLL the first has loaded fails and `LlamaLoader.extractFile` takes the file in place. Only a seam test covers it (`LlamaLoaderTest.extractFileTakesTheCopyAnotherJvmMovedInWhenItsOwnMoveFails`).
- [ ] **Ld6** `LlamaLoader.holdInUse` checks only that a lock file is there once it has its shared lock. A JVM that waited while a sweep unlinked the file, and another JVM created it again, holds a lock on a file that is no longer in the directory and guards nothing. Java cannot read the file key of an open channel; instead the sweep could mark the lock file while it holds the exclusive lock, and `holdInUse` read its own channel after locking and retry on the mark.
#### Jc -- Java core API (agent 17)

- [ ] **Jc1** No model-backed Java test continues a final assistant message (`InferenceParameters.withContinueFinalMessage` / `withAddGenerationPrompt`): `InferenceParametersTest` holds the request JSON and `CApi.AFinalAssistantMessageIsContinuedAndTheContinuationFieldsAreChecked` the engine. Optional, since the C API test covers the engine.
#### R -- RPC (agent 3)

- [ ] **R1** No test covers a `NativeServer`'s HTTP wake of a sleeping model whose pinned RPC server went away. That wake goes through upstream's `server_queue`, not the engine's `hold_awake`; `patches/0071` answers a failed reload with 500, but whether the reload over the gone device fails softly or ends the process at an RPC assertion is not shown. A test: a server with `--rpc` and `--sleep-idle-seconds 1`, the RPC server stopped while the model sleeps, then a request must be 500 and the process go on.
- [ ] **R2** `patches/0070` bounds the RPC handshake (`GGML_RPC_HELLO_TIMEOUT_MS`) but not the TCP connect: a registration to an address that drops the SYN waits for the kernel's timeout, and ggml-rpc's own locks (`get_dispatcher`, `ggml_backend_rpc_add_server`) serialise the other registrations meanwhile. A non-blocking connect with a deadline in ggml-rpc's `socket_t` would end it; it is hard to test without a network that drops SYNs.
#### N -- Native server (agent 13)

- [ ] **N2** The guards of `patches/0058` (`CApiServer.AStopDoesNotWaitForAClientThatSentHalfAHeader`, `CApiServer.AStopOfAServerBehindTlsDoesNotWaitForAClientThatSentHalfABody`) run on POSIX only: both use POSIX sockets, and the TLS one makes its certificate with the `openssl` command. A Windows port needs Winsock and a test certificate made without that command.
#### O -- Java OpenAI server (agent 18)

- [ ] **O2** `OpenAiCompatServer` runs its requests on an unbounded pool (`Executors.newCachedThreadPool`; a bound would queue long-lived streams behind each other), so many slow connections are as many threads. The JDK's `HttpServer` reads the request line and headers without a deadline of the library's own: only the JVM-wide `sun.net.httpserver.maxReqTime`, which the library leaves unset. A non-streamed answer has no write deadline either: only the streams are watched (`ResponseStream.watchWrites`), so a client that stops reading a body larger than the socket buffers (the WAV of `/v1/audio/speech`, a large embeddings answer) holds its thread. The JVM-wide `sun.net.httpserver.maxRspTime` is unset too.
- [ ] **O3** bug: disconnected client does not cancel generation (blocking routes run to the end; failed heartbeat write swallowed; Ollama NDJSON no heartbeat). Cancel hook on OpenAiBackend. Audit detail: for blocking routes offer a server-side t_max_predict_ms default. Partly done 2026-12-07: a failed heartbeat cancels `ChunkSink.cancellation()`, `LlamaModelBackend` releases the task on it, and a release on another thread ends a receive that waits for the first result (`CApiReceive.AReleaseFromAnotherThreadEndsAReceiveThatWaitsForTheTask`, `OpenAiCompatServerHttpTest#aClientThatLeavesBeforeTheFirstChunkCancelsTheGeneration`). Open: the blocking routes (`com.sun.net.httpserver` reports no closed connection; a server-side `t_max_predict_ms` default would bound them) and the Ollama NDJSON stream (a heartbeat line would break its clients' line parser).

#### W -- Windows non-ASCII paths (agent 6)

- [ ] **W2** bug/limit: router workers (java.exe) receive args via GetCommandLineA -> characters outside ANSI become '?'/best-fit; worker -cp too. Native GetCommandLineW in worker main or document/refuse. Read. Partly done 2026-12-06: README (the Windows paths paragraph) names the limit for the mains and the worker JVMs; open: a worker main that reads GetCommandLineW.

#### Tp -- Training patches 0044/0049/0050 (agent 9)

- [ ] **Tp2** The backward of VIEW over a source that is not contiguous (`patches/0056`) handles F32 only: a source of another type (F16) takes upstream's path, whose ACC asserts, and `patches/0044`'s walk does not refuse it. No generator architecture takes a view of a view in its training graph (SmolLM3, a NoPE layer over a fused QKV, is not in the generator), so no model-level test reaches the case.

#### P -- Server-embedding patches 0002/0003/0006/0007/0008 (agent 1)

- [ ] **P2** `patches/0057` cancels the stream sessions before the HTTP server stops, but a session created between that cancel and the stop still holds a server that is signalled only once: a standalone llama-server, and possibly a router's worker child, which the router ends with one exit command (and kills after its stop timeout). The embedded engine signals until the worker ends (`native_server_engine.cpp`), so it is not affected.
- [ ] **P6** doc/test-gap: host load-progress callback covers only the main model; mmproj (server-context.cpp:1277) and draft (:1381) loads always use the server's reporter; LoadProgressCallback javadoc "return false to abort". Audit detail: alternative fix = forward the draft and mmproj stages through the relay in 0002. Doc half done 2026-12-06: `LoadProgressCallback` and `jllama_load_progress_fn` say the callback reports the weights only (not the projector, the draft, or a reload after sleep); forwarding the other stages stays open.
- [ ] **P8** The comment `patches/0006` adds above `g_llama_server_embedded` says its symbols are "called by native_server.cpp"; they are called by `native_server_engine.cpp`. Fix it at the next regeneration of that patch (any change to a patch rebuilds every patched build tree).

#### B -- Argument parsing and batch sizes, patches 0031-0036/0045 (agent 7)

- [ ] **B2** An embedded server start does not refuse `--spec-draft-n-max 0` for a `-md` draft whose type the models handler infers from the file (a draft with an MTP block, a DFlash-family draft): `draft_length_refusal(params, false)` (`jllama_engine.cpp`) sees the type as none, and the process can abort at the first generated token. Fix: apply the handler's inference (`common_speculative_types_from_gguf`) before the refusal at the start, and test with `tiny_model_spec::mtp()` as the `--spec-draft-model` of `jllama_server_start`; a plain draft without a type is not affected (it is never used) and must stay accepted. Possibly also a load whose draft comes from an `-hf` repository's sidecars, since the load's refusal runs before `common_models_handler_apply` (unverified).
- [ ] **B4** `--override-kv` can still reach the per-architecture `GGML_ASSERT`s of the hparams after the block `patches/0067` patched (a tensor's shape, `segments.size()` in `llama-model.cpp`): a crafted override ends the process there.
- [ ] **MT1** bug (upstream, measured on the macOS Metal runner): a model or draft offloaded to Metal with a KV cache type Metal cannot run ends the process while the context is created -- `ggml-backend.cpp:1372: pre-allocated tensor (cache_k_l0) in a buffer (MTL0) that cannot run the operation (NONE)`, in `llama_context::resolve_fused_ops` -> `graph_reserve` -> `ggml_backend_sched_split_graph` (Publish run 47854094019, `CApiEnumSweep.EveryCliEnumValueLoadsTheModelAndIsUsable`, a `--spec-draft-type-k` value with the draft on the GPU by default). The sweep keeps its draft on the CPU now (`--spec-draft-ngl 0`, as the model's `-ngl 0`). Open: which cache types Metal refuses, and a refusal at load (the engine, or a patch that turns the abort into a failed context) instead of the abort; the main model with `-ngl` > 0 and such a `--cache-type-k` likely aborts the same way (read, unmeasured).

#### GN -- tiny model generator (agent 26)

- [ ] **GN-R** refactor of the generators (`tiny_llama_gguf.hpp`), the stages after the first. Done 2026-12-21:
  one `unique_gguf_path` for the 34 copies of the path code; `gguf_file`, the GGUF a generator writes (key-value
  store, ggml context, random numbers, the three ways of filling a tensor the generators used, `write`), which 28 of
  the standalone writers use; `add_snake_vae` for the snake VAE decoder MiniMax Music 3, YuE2 and Reverb wrote three
  times; the same day `write_tiny_llama_gguf`, one function of 22 architecture switches, became `decoder_writer`
  (the keys, the vocabulary, the global tensors and the plain llama layer, each a virtual step, with the shared
  blocks -- q/k/v, gated feed-forward, router, selection bias, experts, shared expert, MTP block -- as helpers) and a
  class per architecture overriding the steps it changes, chosen by `make_decoder_writer`; and the four writers
  that still built their files by hand went onto them too: BERT and its shard (`gguf_file::to`, a shard written by
  `write_model_and_shard`, which the decoder shares), the importance matrix (a `gguf_file` without an architecture),
  Inkling 2 and its DSpark draft, and the Fish backbone, which wrote a decoder and rewrote two of its tensors in a copy
  and is now the decoder's writer with the rewrite as its `before_write` step; and the eleven GPT-2 byte vocabularies
  (the decoder's, Inkling 2 and its draft, EAGLE-3, Reverb, ZONOS3, MiniMax Music 3, YuE2, Qwen3-TTS, LFM3, LFM2)
  are a `tiny_vocabulary` each, which writes them as they all did; and the eight GGUF rewriters (`with_tensors_rewritten`
  and seven in `test_c_api.cpp`: the untied output, the pre-norm and q/k norm weights, the value heads, FP8, the
  zeroed attention outputs, NVFP4 experts, and the importance matrix with other dataset names) are a `gguf_copy` each. Every file a test writes
  stayed byte for byte what it was (a full `ctest` with a temporary FNV hook in `write_gguf_whole` and, from the
  third stage on, `with_tensors_rewritten`, before and after
  each stage). Left, in the order of their value:
  - The dimension test's file of metadata only (`CApiStatic.AGgufKeepsEveryDimensionOfATensor`) still builds its
    GGUF by hand; the HRM file, the two LoRA adapters (`tiny_lora`) and the crafted importance matrix went onto
    `gguf_file` and `tiny_vocabulary` on 2026-12-21, and the C++ tests' common logic into `c_api_test_support.hpp`,
    `llama_direct_support.hpp` and `upstream_templates.hpp` the same day. Left of that, each judged not worth a
    shared form yet or not equivalent: about 15 GGUF read-back sites of `test_c_api.cpp` (`tensor_names`,
    `gguf_tensor_bytes`, `read_gguf_bits`, `read_imatrix`, ...) not on `llama_direct_support.hpp`'s reader; the
    free-and-remove pairs (about 350 frees, 190 removes, each test with its own order and files); 12 deadline
    loops of another shape; the 37 `--models-dir` router starts, whose argv and restarts differ; the socket helpers
    of `test_rpc_comm.cpp` and `test_c_api.cpp` (a shared header would bring `windows.h` into a common test
    header); and the three LoRA suites' `SetUpTestSuite` bodies.
  - The DFlash draft's attention biases (`write_tiny_inkling2_dspark_gguf`'s `attn_bias`, `attn_output_bias`) are
    ones: the generator drew them through `add_random_tensor`, which makes any 1-D tensor ones, so the values only
    switch them on and the random stream meant for them (`bias_rng`, dropped with the move) never drew a number.
    `CApiInkling2.ADFlashDraftWithAttentionBiasesLoadsAndAppliesThem` holds that each kind changes the answers, which
    ones do too; noise of the given spread (`gguf_file::noise`) would change the file and every answer of the test.

- [ ] **GN1** test-gap (most serious; the pre-norm half done 2026-12-07: `CApiNormWeights.APreNormWeightScalesTheInputOfTheMatricesAfterIt` gives the llama model's attn_norm, ffn_norm and output_norm weights of 1 + N(0, 0.5) and requires the same answer with them folded into the input columns of the matrices after each norm, and another one folded into the other sublayer's, red with ffn_norm before the attention; the selection bias of a sigmoid router done the same day: `CApiMiniCpm5Moe.TheSelectionBiasChoosesTheExpertsAndLeavesTheirWeights` sets `exp_probs_b` of MiniCPM5 MoE and Ergo through `tiny_model_spec::expert_selection_bias` -- another favoured pair of experts gives another answer, a larger bias for the same pair the same answer bit for bit --, red with the bias left as ones and with the bias added to the expert weights in `llama-graph.cpp`; the query and key norms of Ergo done the same day: `CApiNormWeights.TheQueryAndKeyNormWeightsMeetInTheDotProductOfTheirHeadDimensions` gives the query norm `w` and the key norm `1/w`, one value per pair normal RoPE rotates, which leave every attention logit as it is, and requires the answer of weights all one, and another answer for either alone (red with the key-norm weight dropped in the Ergo graph; a swap of the two weights is invisible to it, the dot product being symmetric); ZAYA1's selection bias done the same day: `CApiZaya1.TheSelectionBiasChoosesTheExpertAndTheSkipAndLeavesTheWeight` (`expert_selection_bias` with the skip class last: another expert and the skip class give other answers, a larger bias for the same expert the same answer bit for bit); the q/k norms of the NeoX architectures done the same day: `CApiNormWeights.TheQueryAndKeyNormWeightsMeetInTheDotProductForTheNeoxArchitectures` (Apertus, HY-V3 with its MTP block, Qwen3-VL; w and 1/w paired as NeoX pairs dimensions, red with Apertus' key-norm weight dropped; Gemma 4 left out, its KV-shared layers read another layer's keys); the post norms done the same day: `CApiNormWeights.APostNormWeightActsOnTheOutputOfItsOwnSublayer` (Gemma 4, Domyn Edge, Ergo: with every attention silenced -- `attn_output` zero -- the weight of `post_attention_norm` sees zeros and may not change the answer, bit for bit, while `post_ffw_norm`'s must; with every feed-forward silenced the other way round; red with Domyn Edge's attention output normed with `post_ffw_norm`); and every tensor of every architecture done the same day: `Architectures/CApiEveryTensor.ChangesTheAnswerWhenItChanges` (21 generator architectures since DeepSeek-V2, GroveMoE and Qwen (v1) joined on 2026-12-08, every tensor perturbed on its own -- noise of its own size, stronger, reversed, at last NaN, which any read carries into the answer -- must change the greedy answer; read only by design are the MTP blocks of HY-V3 and Qwen3.5 and RWKV7's layer-0 `time_mix_v0/v1/v2`, which llama.cpp loads as 'actually not used'; red with Domyn Edge's `attn_post_norm` dropped from its graph; it proves that a tensor is read, not that it is read for the right place), and every tensor of four generated projectors the same day (`Projectors/CApiEveryProjectorTensor.ChangesTheAnswerToItsMediaWhenItChanges`: LLaVA, Gemma 3, Ultravox, Qwen3 audio, the answer to a prompt with an image or a clip; by design LLaVA's last encoder layer, as `tools/mtmd/models/llava.cpp` takes the second to last; red with LLaVA's `mm.2.bias` dropped from its graph), and every tensor of the generated speech projectors the same day (`SpeechPipelines/CApiEverySpeechTensor.ChangesTheAudioWhenItChanges`: ZONOS3, Pocket TTS, Qwen3-TTS, LFM3, VoxCPM2, MiniMax Music 3, tiny-voca, YuE2, the WAV of a seeded synthesis; since 2026-12-07 Drama-3, Fish Audio S2 and Fish S2's codec encoder, since 2026-12-08 Qwen3-TTS's reference encoder in ICL mode, `qwen3tts_icl`, whose test passed with every weight of the encoder zero; by design the predefined voices the synthesis does not choose and Qwen3-TTS's RVQ input projections, which only an encoder reads; tiny-voca with negative presence logits and VoxCPM2 with a stop score of +1 within twelve frames, so that `a.gen.token_class` and the stop head decide something); left: where a tensor is read, for the other biases and other architectures than llama): every 1-D tensor is 1.0 (tiny_llama_gguf.hpp:76) -> ZAYA1 exp_probs_b bias, cca_temp, DSpark ctx_mix/markov_ctx_mix (rms_norm cancels), all norm weights (q_norm vs k_norm, Domyn K-norm-with-weight), intended-noise biases unobservable. Separate rng for 1-D, noise for biases, 1+noise for norms, explicit ones(). Audit detail: the hy_v3 MTP block omits the optional nextn.shared_head_norm real checkpoints carry (hy-v3.cpp:86, fallback at 344-346), so the fallback path is always taken; with every norm weight 1, the wrong norm (q_norm/k_norm, post_attention/post_ffw, hy_v3 output_norm instead of shared_head_norm) computes the same result.

#### A -- Android AAR + app (agent 32)

- [ ] **A4** app bug: Load session enabled while a reply streams (MainActivity.kt:215, ChatViewModel.kt:512-527) -> restored history overwritten / model closed under the stream.
- [ ] **A5** app bug: openModel builds the new model before closing the old; failure leaves the old resident; reload doubles peak memory (ChatViewModel.kt:295-343).
- [ ] **A6** app bug vs spec R8.2: every picked model is current-model.gguf, so "re-open if different" never fires; modelName never compared.
- [ ] **A8** spec gap: R12.1 "in either order" impossible (projector picker only before the model).
- [ ] **A9** test-gap: no minified (R8) build runs on a device (connectedDebugAndroidTest only). Audit detail: testBuildType set to a minified type.
- [ ] **A10** test-gap: the AAR's API 28 floor never executed (its emulator job boots API 30); compile against platform 28 or an API 28 row.
- [ ] **A14** doc/possible bug (low confidence): MediaRetrieverVideoDecoder returns no video when METADATA_KEY_VIDEO_FRAME_COUNT missing (Matroska/WebM?); rotation branch untested. Audit detail: fall back to getFrameAtTime with start() returning true.
- [ ] **A15** test-gap (the app's spec R11.3): the LLM Service app has no unit tests -- no `app/src/test`, no `testImplementation`; its only tests are instrumented (`ChatFlowInstrumentedTest`, `LanguagePickerInstrumentedTest`). Candidates from `android-llmservice/requirements.md` ("Known coverage gaps"): the `SessionStore` JSON round trip, `flagForActiveTags`, the `GenerationSettings` defaults and reset, the history trimming of `regenerate`, the log cap at `MAX_LOG_LINES`.

#### MM -- Multimodal + video decoder (agent 36)

- [ ] **MM3** A free of the model (`LlamaModel.close()`, `jllama_model_free`) waits for a video decode in progress: the request holds its user reference, and `video_decoder_host::read_frame` (`jllama_engine.cpp`) checks only `max_frames`, not `jllama_context::closing`. Ending the stream there once the model is closing would fix it for a host decoder; `VideoDecoder`'s Javadoc does not mention the wait.

#### CC -- Cross-cutting concurrency (agent 29)

- [ ] **CC4** test-gap: the CApiLoadErrors flake cause not found (traced, 37 pinned iterations); join with a deadline, print counts, TIMEOUT property in gtest_discover_tests. Partly done 2026-12-07: the test says which of its two conditions failed, with the counts of both threads and the seconds, and prints what it waits for before the join (a hung load of the other thread would lose the counts at ctest's timeout, which every CI ctest sets: `--timeout 1800`, so no TIMEOUT property is needed); the bound for the other thread's 40 loads is five minutes instead of one (a test that is done ends as soon as both counts are reached, 0.3 s here). Not reproduced: 120 runs, three processes at once next to the trainer's address-space cases, all green. Open: the cause, once a CI log shows the counts.

#### WN -- Windows code paths (agent 33)

- [ ] **WN7** risk (read): the log worker detaches from the JVM in a TLS destructor (loader lock on MSVC) -> possible deadlock on every setLogger swap. Audit detail: detach outside DllMain on Windows, by attaching per line as before 5.2.x or by detaching explicitly before the worker exits. Partly done 2026-12-07: the log worker detaches in ordinary code right before it ends (`patches/0100`, `common_log_set_worker_exit`; `jni_detach_log_worker` from `JNI_OnLoad`), the guard `CommonLogCallback.TheWorkerExitHookRunsOnTheWorkerAfterItsLastEntryAndBeforeThePauseReturns`. The threads a video decoder's callbacks attach (`jllama-video`, an attached `NativeServer`'s HTTP route threads) detach when the last stream their open attached them for is closed (`jni_video_release_attachment`), `VideoDecoderIntegrationTest#aServerAttachedToTheModelDecodesOnItsOwnThreads` counts no live `jllama-video` thread after the request. Open: a stream closed on another thread than the one that opened it leaves the opener attached until it ends (the guard's destructor), and the closing thread too; mtmd closes a stream on the thread that tokenized it, so no path is known to reach it.

#### AB -- After the b12844 bump: surface parity, guards, routes (agent "absolute state")

- [ ] **AB5** not-exposed (decide + record): server options without a ModelOption/ModelFlag. Done 2026-12-07: `--override-tensor` (+draft), `--cpu-moe` (+draft, draft layers), `--fit-target`, `--fit-ctx`, `--no-host`, `--(no-)repack`, `--(no-)op-offload`, `--backend-sampling`, `--spec-draft-type-k/-v`, `--spec-draft-threads[-batch]`, `--spec-draft-n-ubatch`, `-r`, `-lcs/-lcd` (`CApiDraft.TheModelOptionsOfTheJavaApiLoadTheModelAndItAnswers`). Not exposed on purpose: `--spec-draft-p-split`, which the server parser takes and nothing of the server reads (`common_params_speculative::draft.p_split` is read by `examples/speculative` only, checked at b13019; a setter was added and removed again the same day, rule 2 of the wire registries). Left to decide: `--spec-draft-hf` (a second download path next to `--spec-draft-model`), the 12 `--spec-ngram-*` knobs (benchmark-oriented upstream), and the rest of the 278 options, most of them `llama-cli`-only or covered by an argv string. Reviewed at b13673 and left out at load level because each has another form -- add one when somebody asks: `--reasoning-effort` (`setChatTemplateKwargs`), `--reasoning-budget-message`, `--top-nsigma`, `--adaptive-target`, `--adaptive-decay` and `--sse-ping-interval` (per request, `InferenceParameters`).

#### LF -- Log-file holders, takeovers and log parts (review rounds of 2026-12-08 to 2026-12-15)

- [ ] **LF21** (round 4) test limit: `AFailedStartLeavesTheListeningCallbackOfTheNextStart` and
  `AWorkerRoleThatNeverListensKeeps...` see a clear / confirm on the starting thread only when it is placed after the
  started hook; one placed before it (where the code before the fixes had it) wins its race almost always and stays
  green. A seam can only hold the start where it is.
- [ ] **LF22** (round 4) Windows: the file the log writes is compared by path there (`std::filesystem::equivalent`);
  an open file cannot be renamed or removed with the C runtime's share mode, so a rotation cannot happen -- unverified
  on a Windows machine.
- [-] **LF23** (round 5, known limit, left as it is) A takeover closes a FIFO named as the log file, which ends a
  reader that stops at the FIFO's end (`cat`): common_log writes one file, so `common_log_set_file` (called by
  `open_log_file_path` in `jllama_engine.cpp`) closes the FIFO when the log moves to another file. The other limit of
  the FIFO case, a reader that leaves between the probe and the log's own open, is LF34.
- [ ] **LF28** (the review of its fix, 2026-12-15, low) `confirm_log_file` (`jllama_engine.cpp`) is not transactional:
  after it meets the groups (moves only), the promotion of holds without groups and the carry of the records below into
  higher levels insert in place (`std::set::insert`, `push_back`) inside a `try` that swallows the exception. A
  `std::bad_alloc` there leaves the rest of the confirm undone: the records stay, and a hold without groups is not a
  holder until the next confirm. Hardening, with LF43/LF44: keep meeting the groups in place first, do the rest on
  copies and commit with noexcept moves. Check such a change against the exhaustive model of the record bookkeeping
  (its description: TODO.md at 87f8e14, the paragraph before LF26).
- [-] **LF34** (round 6, refuted by both verifiers) claim: the log's own open of a FIFO still waits for ever when the
  reader leaves between the probe and that open. Kept as a known limit of LF23 (the window is the time between two
  `open` calls under the lock; the probe cannot hand its descriptor to common_log).
- [ ] **LF36** (round 7, not measured on NFS) a takeover record pins its file (`pin_log_file` in `jllama_engine.cpp`:
  `O_PATH` on Linux, a read-only descriptor of a regular file on macOS), so a record's file deleted on NFS stays as a
  silly rename (`.nfsXXXX`) and keeps its directory busy while the takeover is pending: `rm -rf` of the log directory
  fails meanwhile. Dropping the pin on NFS would drop the record's identity with it (it counts only with a pin): a
  give-back would then reopen the record's path, not the file under a name it was renamed to.

Round 9 (on 30e6065) looked for severe defects only -- hangs, crashes, growing leaks, lost lines of a file holders still
write, regressions against main's plain cases (one model, two on one file, a failed load, `LLAMA_ARG_LOG_FILE`,
`--log-file ""`, a `NativeServer` with `--log-file`): none. Two hardening notes, refuted as defects of this round (both
need `std::bad_alloc` or a failed `std::thread` in a teardown, and main left a file open with no owner the same way):

- [ ] **LF43** (round 9, low) `release_log_file` pops the record before it copies it into the current state
  (`taken` is const): a `std::bad_alloc` in those copies leaves the failed start's file open with no holder, and no
  later release closes it. Hardening: commit the record with noexcept moves only and compute the names
  (`live_names_of_record_file`) from the committed state afterwards. Computing into locals first is no fix: the owner
  has already left `g_log_file_holders` then, so every later release returns early.
- [ ] **LF44** (round 9, low) `open_log_file_locked`'s rollback restores the records but not common_log's file (the
  takeover's open already switched it, and emptied a "w" file), and `pin_log_file` leaks its descriptor when
  `make_shared` throws. Hardening: take the descriptor into RAII before `make_shared`, and allocate the holder's
  `g_log_file_named` entry before the open.

Two checks outside the pipeline were red on this branch, none of them a required check:

- [ ] **GitHub's "Automatic Dependency Submission (Maven)"** (`dynamic/dependency-graph/auto-submission`, a repository
  setting) fails on `main` as well (both runs there, 2026-12-13): it runs Maven at the reactor root with a JDK below 22,
  and `llama-ffm`'s `toolchain-jdk22` profile finds no JDK 22 toolchain. The repository's own `dependency-submission.yml`
  (bernardladenthin/actions) is green. Either turn the automatic submission off in the repository settings (Code
  security, Dependency graph) or keep the profile from failing without a toolchain.
- [ ] **The Maven jobs download their dependencies from Maven Central on every run.** Only the `vmlens` job of
  `publish.yml` has `cache: maven`; every other job that calls Maven starts with an empty repository. On 2026-12-23 the
  agent's integration job (run 51281275054) got HTTP 429 from Central for `jackson-bom` on four attempts in five
  minutes and failed before a test ran. `setup-java`'s `cache: maven` in every such job (one key per POM set, so they
  share it) would cover it; read the repository's 10 GB cache limit first, and keep the release build's own rule (no
  shared cache on a `v*` tag) in mind.
- [ ] **"Claude Code Review"** ends with `is_error: true` (after 14 s, no permission denial) on most pushes of this
  branch since 2026-12-12 (af2018d, 0691abf to 212a8d3; d20aca7 passed). The size of the pull request is not the
  reason: the runs of PR #647 looked at on 2026-12-22 ended after 0.24 to 0.5 s of session time, at no cost and with an
  empty `modelUsage`, so no model was called. Check the `ANTHROPIC_API_KEY` secret and its credit.

## Open — jllama-specific

### Deferred API features from the b11800–b11827 range

- **Server-side TTS through `LlamaModel`.** `POST /tts` (b11781, #26603) runs
  `SERVER_TASK_TYPE_TTS` on a chat model loaded with a TTS mmproj and streams `server_task_result_tts` chunks
  (`audio`, `sample_rate`, `final`; WAV or PCM per `out_type`). `NativeServer` serves it already (classic and
  attach mode, the route is in upstream's `server_register_routes()`, which `0007` registers), and
  `OpenAiCompatServer` serves `/tts` and `/v1/audio/speech` over a `TextToSpeech` (its own context over
  `mtmd_helper::gen_audio`, one shot). Missing is a streamed `LlamaModel.tts(...)` over the C API on the
  model's own server context. Not before the release.
- **Multimodal rerank through `LlamaModel` / the Java transport.** Since b11820 (#29625) upstream's rerank
  route takes `{"text": ..., "image": ...}` items and splices the images through `process_mtmd_prompt`
  (`format_prompt_rerank(..., query_files, doc_files, ...)`, `handle_media()` for the decoding); `NativeServer`
  serves it. `engine::rerank` passes empty file lists, `jllama_rerank` and `LlamaModel.rerank` take strings,
  and `OpenAiCompatServer` refuses an `image` with a `400` naming `NativeServer` rather than ranking the text
  alone. Wiring it means items in the C API (text plus base64 media, as the multimodal prompt of
  `jllama_completions` -- `multimodal_data` -- already carries) and a typed overload on `LlamaModel`; it
  needs a multimodal reranker in the CI model set to be tested. Not before the release.
- **Realtime transcription** (`/v1/realtime`, WebSocket, b11780, #30636: `mtmd_audio_stream`,
  `SERVER_TASK_TYPE_TRANSCRIBE_RT`, `SERVER_CONTROL_ACTION_AUDIO_*`). Served by `NativeServer`; the JDK's
  `com.sun.net.httpserver` has no WebSocket, so the Java transport cannot follow without a dependency. Not
  planned.
- **Realtime conversations** (`/v1/realtime`, WebSocket, b11946, #31269: `SERVER_TASK_TYPE_REALTIME`,
  `server_realtime_slot`, the `TEXT_APPEND` / `RESPONSE_CREATE` / `RESPONSE_CANCEL` / `CLEAR` control actions,
  `server_task_result_realtime` with text, audio, `response_done`). A model that answers after the audio (an
  audio-in/audio-out model such as LFM3-Audio) holds a spoken conversation with text and audio out. `NativeServer`
  serves it already (classic and attach mode: `server-realtime.cpp` is compiled in since #590 and the route is
  upstream's), and `RealtimeNativeServerIntegrationTest` drives it end to end with LFM3-Audio over the JDK's
  WebSocket client: session formats, a text and an audio response, spoken input, a transcription session and a
  tool call (b11960, #31287), 6 cases in ~12 s on 16 cores (measured locally; in CI since 2026-11-10 with the `realtime` rows). Missing is a Java API: a session type on `LlamaModel` over the C API -- push PCM, append text,
  request a response with an output mode (`MTMD_HELPER_GEN_AUDIO_OUT_AUTO` / `TEXT` / `AUDIO` / `MIXED`), receive
  text and PCM events, cancel, clear -- and on the Java transport the same as for transcription above: the JDK's
  `com.sun.net.httpserver` has no WebSocket. The model to test it with is in CI's set (LFM3-Audio, feature `realtime`). Large; decide when
  someone asks for spoken conversations from Java.
- **`--connect` / `--connect-code`** (b11744, #28277): the server spawns the separate `llama-connect`
  binary (WebRTC tunnel to a browser outside the LAN). `LLAMA_CONNECT` stays OFF (a prebuilt download at
  configure time), `tools/server/server-connect.cpp` is compiled because `server.cpp` references it, and the
  flag answers with upstream's "not available" message. No plan to bundle a binary.

### Open from the llama.cpp bumps (b11968 onward) -- to implement, to decide, to measure

- **From the b13805-b13806 bump (2026-12-29)**: the reworked few-token kernel of the ROCm module (#33411) is not measured,
  nor run, on an AMD GPU; it was compiled for all 27 targets of the Linux jar. Upstream's `test-backend-ops -o MUL_MAT` on
  an RDNA 3 or 4 card and on an Instinct (gfx908 to gfx950) would show both.
- **From the b13801-b13805 bump (2026-12-29)**: the GPU changes are not measured -- CUDA's matrix-vector kernel for short
  rows, which stops after one pass of its loop (#36163), and Metal's allocation order for fused operations (#36186:
  upstream's `test-backend-ops` and its fusion list hold it).
- **From the b13800-b13801 bump (2026-12-29)**: Spark-X2.5 and X2.6 run on generated files only, never on a real model.
- **From the b13795-b13800 bump (2026-12-29)**: K-EXAONE runs on generated files only, never on the real 236B model, so
  neither its MTP block's gain nor the converter's tensors are checked against it; an MTP sidecar (the block alone, `-md`)
  is not possible for it, since the loader wants the trunk's output norm and the converter has no `--mtp` for it. The
  AMX fix that replaced `patches/0018` (#34909) was not run on an AMX machine; it is the line the patch had.
- **From the b13794-b13795 bump (2026-12-29)**: Microsoft's BitNet b1.58 2B4T runs on generated files only, never on the
  real model, and nothing holds the ternary weights its converter writes.
- **llama.cpp issues found while linking the patches (2026-12-29)**: #36027 also reports a JSON schema count above
  `INT32_MAX` that wraps (`"maxLength": 4294967296` becomes 0), which `patches/0042` does not cover. The author of #36019
  (OpenELM's fine-tuning, `patches/0049`) plans a pull request: check on the next bumps whether it lets the patch go.
- **From the b13792-b13794 bump (2026-12-29)**: not measured on a GPU -- the 16-byte vector paths of CUDA's
  `DSV4_HC_PRE` / `DSV4_HC_POST` for prompts of 32 tokens or more (#36036; DeepSeek-V4, Qwen4 Exp). The CPU's ops are
  held by `test_dsv4_hc.cpp`.
- **From the b13791-b13792 bump (2026-12-29)**: not measured on a GPU -- OpenCL's flash attention on an Intel GPU with a
  context of 2048 or more (#36129), whose split kernel now runs in work groups of 32; before, it needed subgroups the
  program was not told to use. `inkling2_loop` runs on generated files only: no reference implementation holds what a
  message of the pass before adds, only that each of its tensors is read and that a loop whose controllers add nothing is
  the plain decoder.
- **From the b13762-b13791 bump (2026-12-28)**: not measured on a GPU -- Vulkan's fusion of the ops after a matrix product
  (#35040), its host buffers per device (#35935) and the faster delta net on Xe2 (#35987), the tuned flash attention on
  Metal (#34978), and the 16-column flash attention kernel CUDA no longer takes on Volta (#36106), whose architecture
  (`70`) is not in our CUDA list. cpp-httplib's keep-alive parking (on by default since 0.73.0) stays off in the server,
  because its task queue names no thread count; once upstream turns it on, the stop cases of `CApiServer` run through it.
- **From the b13761-b13762 bump (2026-12-28)**: the MiniCPM projectors run on generated files only, never on a real
  model, and no test compares the positions of a tiled picture (`mtmd_canvas_decoder_pos`) with MiniCPM's own code; its
  overview with two tokens on one cell and a video are not reached either (nine tiles in a row or a column are).
- **From the b13753-b13761 bump (2026-12-28)**: not measured on a GPU -- the matrix-vector kernels of CUDA and ROCm,
  configured per GPU generation (#36068), CUDA's pipelined matrix kernel for Q4_K, Q5_K and IQ4_XS experts on Blackwell
  (#34310; it needs a mean of 8 tokens per expert), CUDA's few-row kernel for FP8 E4M3 experts (#35548), and the MoE
  cache's host tier with pinned memory (#33248), whose point, a model larger than the RAM, no test reaches either.
- **From the b13735-b13753 bump (2026-12-28)**: not measured on a GPU -- CUDA's SiTU and depth-mix fusions of Inkling 2 in
  BF16 (#35361; a loopback RPC server holds the answers, not the speed), the text after a picture without new
  allocations (#36083; a test counts the reservations), and SYCL's chunked gated delta net for long prompts (#35005,
  `GGML_SYCL_GDN_CHUNKED`, on by default), its convolution fusion over a cached state (#35866) and its deterministic
  oneDNN matmuls (#35259).
- **From the b13723-b13735 bump (2026-12-27)**: not measured on a GPU -- BF16 activations (`ModelParameters.setActType`,
  #33975; a loopback RPC server holds the answers, not the speed or the memory), CUDA's kernels for matrices with few
  rows (#36014) and the strided batched GEMM (#35989), Vulkan's integer dot products for IQ2_XXS, IQ2_XS, IQ2_S,
  IQ3_XXS, IQ3_S and IQ4_NL (#34121), SYCL's DPAS flash attention over an F16 KV cache (#35447, #34832) and its IQ4
  decode (#35201), and `--moe-cache-fit` with a cache that has to shrink more than four times (#35961). BF16
  activations of `qwen4exp` are not reached by a test: no generator writes that architecture (see "Qwen4's dense
  variant" below).
- **From the b13722-b13723 bump (2026-12-26)**: not measured on a GPU -- Vulkan's `GATED_DELTA_NET` with one subgroup
  reduction per token (#35618). It reorders the sums, so an answer may differ from b13722's by rounding.
- **From the b13712-b13721 bump (2026-12-26)**: not measured on a GPU -- SYCL's flash attention over K/V row lists
  (#33487; a unified cache with several slots reaches it), its dense ESIMD product for quantized weights of 16M values
  and more (#32750, on by default on Xe2 and Xe-HPC; `GGML_SYCL_DENSE_ESIMD_MAX_COLS=0` turns it off), the XMX kernels on
  Panther Lake and Wildcat Lake (#35073) and the reused graphs (#35122); OpenCL's Qwen4 paths on an Adreno X2 (#35464)
  and its POOL_1D (#35878); Vulkan's BF16 flash attention without cooperative matrix 2 (#35710).
- **From the b13711-b13712 bump (2026-12-25)**: not measured on a GPU -- OpenCL's subgroup kernel for a max POOL_2D of
  128x1 (#35794), on Adreno (not A6x) and Intel; MiniMax-M3's sparse attention is its one caller.
- **From the b13710-b13711 bump (2026-12-25)**: not measured -- the smaller copies between two GPUs of a Gemma 4
  E2B/E4B split by layers (#31793); a loopback RPC server holds the answer only.
- **From the b13706-b13710 bump (2026-12-25)**: not measured on a GPU -- SYCL's softmax fix (#35708) and the two
  opt-in flash-attention paths for Xe2 (`GGML_SYCL_FA_DPAS_F16_KV`, `GGML_SYCL_FA_DPAS_Q8_0_RETILE`, #32486), and
  CONV_3D over Qualcomm's binary kernels on an Adreno X2 (#32269).
- **From the b13689-b13706 bump (2026-12-24)**: not measured on a GPU -- Vulkan on AMD's proprietary driver from 26.12.1
  (#35074) and on NVIDIA DGX/RTX Spark under Windows
  (#35049); OpenCL's GET_ROWS over Q8_0 (#32204) and POOL_2D (#35763) on Adreno; and the start of a mixture of experts
  whose experts stay on the CPU, no longer prefetched (#35518). Pixtral's im2col kernel has contiguous strides now
  (#35525); the CPU never read them, so the generated projector (`CApiPixtral`) cannot be red, and which backend
  needed them upstream does not say.
- **From the b13685-b13689 bump (2026-12-24)**: not measured -- the Vulkan module's integer matmuls on an Intel Xe2 GPU
  with Mesa (#35560: Arc B series, Lunar Lake); and GLM-5.4 (#35707) with a real GGUF or against its reference
  implementation (`CApiGlmLoop` holds either pass alone to GLM-5.2; which keys the second pass drops, and the two
  passes together, are held to nothing but themselves).
- **From the b13673-b13683 bump (2026-12-24)**: not measured on a GPU -- the Android OpenCL module on a driver without
  the OpenCL 2.1/3.0 entry points (#35515), OpenCL's PAD_REFLECT_1D (#35692), the Q6_K matmul on an Adreno 830 (#31485)
  and its memory of failed builds (#35699), Vulkan's coopmat1 flash attention (#35717), CUDA's trimmed flash-attention
  instances for head sizes 40, 72, 80, 96 and 112 (#35697), and what a draft on the CPU or a second GPU gains from
  gathering the target's features on its GPU (#35642; the path is held over a loopback RPC server). And llama.cpp's
  `replace` still differs from jinja2: a count given as a keyword (`count=2`) or as `none` is refused, and an empty
  string over text outside ASCII is found between the bytes of a character. Worth an upstream patch only when a
  template that does it turns up.
- **From the b13666-b13673 bump (2026-12-23)**: not measured on a GPU -- the rows of an image that stay on the
  projector's device until the decode (#35273: on the CPU the tests hold the rows a draft model and an MTP head get;
  on a GPU `mtmd_batch_transfer_output` copies a tensor of another backend), CUDA's overlap of the shared expert with
  the expert cache's fills (#35512, `--moe-cache-mib`) and GLU in place on CUDA, Vulkan and Metal (#34944; the fused
  gate/up kernel of CUDA relies on new allocation rules).
- **From the b13652-b13666 bump (2026-12-23)**: the GPU changes are not measured -- CUDA's CUMSUM over long rows (#35545),
  its and HIP's argsort of rows wider than the shared memory (#35468), cuBLAS instead of MMQ on sm_80 (#35247: an A100
  sweep at `-ub 512` against the b13652 module would show it), HIP's NVFP4 decode (#35594), Vulkan's workgroups on
  RDNA3 (#35000) and Metal's tensor kernels without BF16 (#35077). And `str.isalnum()` is ASCII only upstream (#35654,
  its own FIXME; Python's takes every letter), so a template that asks it about `name_ä` goes another way than in
  Python: worth an upstream patch only when a template that asks it about user text turns up.
- **From the b13646-b13652 bump (2026-12-23)**: the GPU changes are not measured -- the CUDA module's batched matmul and
  OUT_PROD over matrices that are not 16-byte aligned (#35567, #35572; upstream names Blackwell) and Metal's matmul over
  misaligned sources (#35659). Upstream's `test-backend-ops` has cases for all three; run it on such a GPU. The macOS
  runners' paravirtual GPU has no `MUL_MAT`, so no job of ours reaches the Metal one.
- **From the b13638-b13646 bump (2026-12-23)**: the GPU changes are not measured -- OpenVINO (#35655, a large one:
  MoE fusion, `--split-mode tensor`, recurrent replay, NPU requantization; whether its CPU plugin is still 17x/172x
  slower than the CPU modules, the reason the module is opt-in, was measured with runtime 2026.4.1 only), Vulkan on
  Adreno (#35596, #35601), OpenCL (#35542, #35030, #35535) and the ROCm module's FP8 decode (#33149).
- **From the b13610-b13638 bump (2026-12-22)** -- what the bump's tests could not reach or leave open:
  - **Inkling 2's depth mix without OUT_PROD** (b13638, #35255): where the layer's device does not run the op, the
    model falls back to the matmul over a transposed copy. The CPU runs it, so no test takes the fallback.
    Measured once with the fallback forced: the probabilities `CApiInkling2` records differ by at most 1e-6.
  - **`ui.json` under a Windows profile outside ASCII** (b13630, #34711): `/storage/settings` answers the file's path
    through `path.string()`, the active code page, so the WebUI shows a mangled name; and `%APPDATA%` is read with the
    narrow `getenv` (`common_get_env`), so a profile name the code page cannot spell gives another path, which
    Windows refuses: GET answers no settings and every POST fails. Read, not measured; class of `patches/0030`.
  - **The GPU changes of the bump are not measured**: Vulkan (missing copy synchronisation #35202, partial KV tiles in
    the coopmat1 flash attention #35044, FP8 KV flash attention #35377, very small K #35102, MoE density gate #27332),
    OpenCL (one program per kernel on Adreno A6x #30185, sparse flash attention #35463, the Adreno kernel library is
    looked for next to the backend module first #35471 -- in the loader's extraction directory here), CUDA (grouped
    MMVQ #34307, IM2COL #35469) and HIP (staged upload chunks #35322).
- **From the b13598-b13610 bumps (2026-12-22)** -- what no CI job reaches:
  - **The meta backend's rotation of source-only buffers** (b13610, #35486): with `--split-mode tensor` over several
    GPUs every graph allocation leaked compute views of the weights until ggml ran out of object space. No runner has
    two GPUs, and the meta backend is not reached on the CPU; not measured.
  - **The SVE i8mm Q8_0 dot product for two rows** (b13606, #33545) runs in the Linux aarch64 jar's SVE modules
    (Graviton 3/4, Neoverse V1/V2/N2). At vector length 128 the `c_abi` matrix check of `crosscompile-linux-aarch64`
    runs it whenever the arm64 runner has SVE and i8mm (Neoverse N2 and V3 seen: `MATMUL_INT8 = 1 | SVE_CNT = 16`, plain
    Q8_0 over six rows and 2 and 8 columns), and the `linux-aarch64` row of `smoke-natives` answers a request there; at
    256 (Graviton 3) no CI job does. Checked on 2026-12-22 with upstream's own `test-quantize-fns`,
    cross-built at b13609 for `armv8.6-a+sve+i8mm` and run under qemu-aarch64 (`-cpu max,sve-default-vector-length=16`
    and `32`, the kernel's two lengths): passed at both; with the scale indices of the new kernel swapped, both fail
    (`q8_0 dot product error (nrc=2): FAILED` and four cancellation cases), so the test reaches the path. Not measured
    on hardware at 256.
  - **An accelerator device in a shipped jar**: none registers one (ggml-blas, ggml-zdnn and ggml-zendnn are not
    built), so b13602's fused-op probe (#35519) is held only by `CApiAccelDevice`'s device of its own.
- **From the b13584-b13598 bump (2026-12-22)** -- what the bump's tests could not reach or leave open:
  - **Muse Glimmer 1.0 renders high effort for `reasoning_effort` "none"** (upstream, b13586, #35332): its dialect's
    levels are low, medium, high and xhigh, so the server leaves a "none" out and only turns thinking off, which
    neither the template nor the parser reads; the template's default is "high" (`Reasoning strength: high.`), where
    it rendered "none" before. gpt-oss and llm-jp render their default "medium" the same way. Ollama's `think: false`
    is translated to "none" (`OllamaApiSupport`), so such a request now asks these models for medium or high effort.
    An upstream report is worth considering; `CApiReasoningEffortCaps` holds the behaviour as it is.
  - **A `reasoning_effort` in `chat_template_kwargs` is not checked** against the levels (only the body's field is,
    `server-common.cpp`): it reaches the template as given (`ALevelOutsideTheCandidatesOrGivenAsATemplateKwargIsNotChecked`,
    coverage). Upstream's behaviour, not changed.
  - **`service.lock` is created with mode 0664** (`common/file-lock.cpp`), inside the 0700 data directory and never
    removed; only `service.json` is the owner's alone. Harmless inside a private directory, noted only.
  - **The OpenCL program cache under a `%LOCALAPPDATA%` outside ASCII** (Windows, since b10121, the flash-attention
    programs since b13591): `default_cache_dir()` builds the path from the narrow `getenv` value and
    `make_dir_recursive` reads it through `fs::u8path`, which mis-decodes a code-page string (the class of
    `patches/0024`-`0030`). Needs Windows and an OpenCL device; unverified.
- **From the b13556-b13584 bump (2026-12-21)** -- what the bump's tests could not reach:
  - **The imatrix engine never meets a split host copy** (b13584, #34482: a split's copy of a host weight is named
    `<backend>#<weight>#s<split>` now, where `collector::weight_name` read the backend's name in
    `s<split>#<backend>#<weight>`). Such a copy exists only where a backend other than the weights' takes an op
    that reads them -- upstream's case is `llama-imatrix --cpu-moe` on CUDA, whose `offload_op` takes the host
    experts' MUL_MAT_ID. `jllama_imatrix` takes no argv (no `-cmoe`, no `--rpc`) and drops every RPC device its
    load did not ask for (`exclude_stale_devices`), and an RPC device has no `offload_op`: measured 2026-12-21 with a
    live loopback RPC server and `GGML_SCHED_DEBUG=2`, a mixture of experts at `n_gpu_layers` 0 and 99 runs every
    split on the CPU and the matrix holds the `blk.N.ffn_*_exps` entries. So no test here can be red; on a GPU host
    a partial offload reaches the copies (the layers left on the CPU, offloaded op by op). Before #34482 the
    collector's `blk.` filter skipped the misnamed MUL_MATs (missing entries, no error) while their MUL_MAT_IDs were
    collected under the backend's name. `RpcLoopback.AHostWeightReadBySeveralSplitsIsCopiedInEachSplit` holds the
    naming itself. Part of "Not measured on a GPU or accelerator". And since #34482 the split index is the end of
    the name, which `ggml_format_name` cuts at `GGML_MAX_NAME - 1` characters: a weight whose name is that long
    gives every split's copy the same name (before, the index led and survived the cut; upstream shortened the name
    in its own test, as `RpcLoopback.AHostWeightReadBySeveralSplitsIsCopiedInEachSplit` did, so no test holds distinct
    names under truncation). Harmless for the scheduler, which identifies a copy by its tensor; a callback that keys
    on the name (an imatrix over such a weight) would merge two splits' copies. No real GGUF of the generator or CI
    has a 63-character weight name.
  - **DFlash2's graph after #35371** (b13578): strided views instead of contiguous copies, a broadcast instead of a
    repeat. `CApiInkling2`'s DFlash2 cases pass, but they hold the target's answers and relative effects, not the
    draft's own numbers; whether the draft computes bit for bit what it did at b13556 was not compared (the draft's
    tokens and logits recorded on both trees).
  - **The router's eviction guard** (b13571, #35268): of the change, the refusal of a request without autoload to a
    model whose stop is under way has a test (`CApiServer.ARouterRefusesARequestWithoutAutoloadToAModelWhoseStopIsUnderWay`).
    Not covered: a model evicted between the readiness check and the request's hold (the hold is taken under the
    same lock now; a test needs a seam between the two, which upstream has not, and `LLAMA_SERVER_DEBUG_FAKE_TIMING`
    sleeps after the hold), and a proxy that outlives a killed worker no longer decrementing the next worker's
    request count (a second worker holding a request while an eviction is tried). Recorded rather than covered by a
    stress test that could pass by chance.
  - **Quark** (b13559, #34041; `tiny_model_spec::quark()`, `CApiQuark`): the tests hold which parameter reaches
    which layer type (equivalences and changes), not the numbers. Not reached: the YaRN of a real checkpoint as the
    converter writes it (the ramp in `rope_freqs`, `rope.scaling.attn_factor`) against the Python reference, and the
    value residual and the depth-scaled residual against an independent double-precision reference, as
    `test_deepseek2.cpp` holds DeepSeek-V2 -- a `test_quark.cpp` of that kind is open. The refusal of
    `--split-mode tensor` (`llm_arch_supports_sm_tensor`) needs a GPU. And with the sliding-window type left unset at
    load the generated model ends the process (SIGSEGV) instead of failing its load: not investigated, since no
    file can unset it (the type is the architecture's).
  - **Muse on the token path** (b13580, #35283): `MuseToolCalls` runs the parser over the templates alone, where no
    vocabulary registers `<|start|>`, `<|message|>` and `<|eom|>`, so `p.token()` takes its literal fallback; only
    `CApiReasoningBudget.TheBudgetEndsAMuseGlimmerThoughtWithEom` has them as control tokens. A real Muse GGUF (GPT-4o
    byte BPE with the tags special) and Spark's tool grammar over it are not reached.
  - **A reasoning budget of 0 next to a continued thought forces a cut end tag** (upstream's
    `common/reasoning-budget.cpp`, measured 2026-12-21 with the generated model and upstream's Muse Glimmer template):
    the sampler is primed with the generation prompt, reaches `FORCING` at the start tag and counts every token of the
    continued thought after it as a forced position, so with a two-token thought it forced `eom|>` of a byte-spelled
    `<|eom|>`, and nothing at all where `<|eom|>` is one control token. A budget of at least the thought's length is
    unaffected (the test takes 2). Not ours to patch for now; an upstream report once the policy allows.
  - **`tinylaya-for-testing` is probably a `tiny_aya` vocabulary** (b13572, #35303 changed how Tiny Aya groups
    digits): `SystemOneIntegrationTest`'s texts carry no digits, so nothing is expected to move; read its first Java
    run after the bump.
  - **A later gcc-toolset for the CUDA job needs #34991** (b13569): `ggml-cuda/internal-ops.cu` included
    `<immintrin.h>` from b13146 (#33963) to b13568, whose AMX headers nvcc's host pass cannot parse with a newer GCC;
    it includes `<emmintrin.h>` now. The `crosscompile-linux-x86_64-cuda` job (manylinux_2_28, gcc-toolset-14) built
    either way. When the image or `build_cuda_linux.sh` moves to gcc-toolset-15 (CUDA 13.5 takes GCC up to 15), this is
    the change that lets it build; nothing to do at this pin.
- **From the b13197-b13549 bumps (2026-12-19)** -- what the bumps' tests could not reach, and what is
  left to decide:
  - **Nemotron 3.5 Decision** (b13205, #33620; `tiny_model_spec::nemotron_decision()` since 2026-12-21): not reached
    are more than 512 questions (refused by upstream), a request without a state-end token next to a model that has
    one, and the "full" template part's answers against the state/question split.
  - **Llama 4** (b13219, #33758; `tiny_model_spec::llama4()` since 2026-12-21): the generator writes its dense and
    expert layers in turn, the shared expert, and the real models' layout or `sliding_window` 0 / a `rope_pattern`.
    Not reached: the chunked attention and the temperature tuning act from position 8192 on, past any generated
    context, and the MobileLLM variant without experts is refused by llama.cpp at load.
  - **A joint decision's span cap** (b13231, #34514): a decision head reads at most 1024 spans
    (`llama_n_spans_max`), and a clef / clef-omni request with more questions and options is refused. No generator
    writes clef; with one, 342 yes/no questions must be refused and the model answer afterwards.
  - **`--no-chat-input-special` and the Java server's token count** (b13229, #32033): the engine tokenizes every
    prompt a chat session rendered through `tokenize_chat_prompt` now, so its chat, raw-`messages` and media paths
    honour the option. `OpenAiCompatServer`'s count routes (`/v1/messages/count_tokens` & co.,
    `OpenAiBackend.countTokens`) count `applyTemplate` + `tokenize`, which parses every special token: with the
    option set they count the user's special-token text as one token where the generation takes its bytes. A
    count through a session (a C API function over `tokenize_chat_prompt` with `is_placeholder`) would close it.
  - **A DFlash draft over an M-RoPE target** (b13233, #34486): a draft without rope sections gets the degenerate
    sections `[n_rot/2, 0, 0, 0]` and follows the target's positions. A test would write a DFlash draft at the
    width of `tiny_model_spec::qwen3vl()` with and without the sections and compare the sampled answers.
  - **Vulkan shaders compiled at run time** (b13265, #33639): Shaderc compiles each shader on its first use, which
    is latency at a model's first requests, not measured on a GPU. A rebuild of the Vulkan module from the release's
    source archive without network needs Shaderc's four sources (`-DGGML_VULKAN_SHADERC_SOURCE_DIR`, a Shaderc
    checkout with `third_party/{glslang,spirv-tools,spirv-headers}`), which the archive does not carry. The
    module's size with Shaderc linked in is not measured either.
  - **Phonon's other keys** (b13241, #34439): `clip.gen.audio.eos_threshold`, `clip.gen.audio.flow.time_rms_norm`
    and the bias of the latent-to-backbone linear are read for a Phonon pack; the test covers the frame rule only.
  - **Reverb-TTS's voice cloning and clef-2 without generators** (b13289, #34638; b13276, #34533): the generator
    writes Reverb's backbone and its generation projector with predefined voices (`CApiReverbTts`), not the speaker
    encoder that clones from a clip with its transcript (a codec encoder, HuBERT, the semantic encoder and the RVQ:
    about 190 tensors more, and a warmup over 20 s of audio). clef-2's decision head over a qwen4exp trunk is
    reached only through upstream's code. The engine's rules for Reverb (clones, needs the transcript) are
    unit-tested in `test_tts_params.cpp`.
  - **T5 has no generator**: `patches/0115` (an encoder-decoder model's memory probe) is held by the Cohere pair; a
    T5 model, the other encoder-decoder architecture, is loaded by no test.
  - **BF16 matmul results** (b13272, #33024): the CPU can write a BF16 MUL_MAT / MUL_MAT_ID result, which the
    repack buffer refuses -- should a llama graph set that compute type, MoE matmuls leave `patches/0022`'s batched
    path for ggml's generic one, and `patches/0044`'s walk meets BF16 results whose backward pass is unverified.
  - **Fish Audio Realtime1** (b13319, #34738): the projector `fish_rt_a` (the Qwen3 audio stem, a streaming
    windowed attention encoder, a log-mel with a fixed floor, `<|audio_end|><|audio_start|>` between blocks of 13
    rows) and its realtime audio stream are reached by no generator. A variant of
    `write_tiny_qwen3a_mmproj_gguf` with `attn_window_size`, `post_ln` and the K/V heads would reach the token count
    and the stream.
  - **M-RoPE audio positions in a realtime session** (b13319, #34738): `server_realtime_slot::decode` passes a
    position per M-RoPE section for audio rows; before it read past one `llama_pos` on the stack. A test would pair
    `tiny_model_spec::qwen3vl()` with the LFM3 audio encoder at its width and run a live transcription (red under
    AddressSanitizer). The same single-position pattern stays upstream at `common/speculative.cpp` (an encoder
    batch `add_embd(..., &pos, ...)`), harmless while that context has one position per token.
  - **AVX-VNNI Q4_K repack kernel** (b13313, #33343): compiled only into the `alderlake` CPU module, which no CI
    runner picks; `test_moe_repack`'s Q4_K cases and `c_abi`'s K-quant check never reach it. Run both on a Core
    Ultra or under Intel SDE `-adl`.
  - **qwen4exp, Spark 2.5 and DFlash's erf GELU** (b13323 #34647, b13322 #34431): Hadamard-folded qwen4exp weights,
    Spark 2.5's erf GELU and a DFlash draft whose `dflash.hidden_activation` is `gelu` (erf) instead of
    `gelu_pytorch_tanh` have no generator; a DFlash case over the existing draft generator was too weak to be red
    (the two GELUs differ by about 1e-3 on its activations).
  - **s390x prefetches** (b13312, #34580): performance only, unmeasured; cfarm191 (z16) against b13293.
  - **Draft contexts share their target's compute buffers** (b13338, #34202): a draft, MTP, EAGLE-3 or DFlash
    context is a child of its target (`ctx_other`), and the target's destructor asserts that it has no children
    left -- any engine code that frees a target before its draft ends the process (`server_context::destroy()` frees
    the draft first). The memory a load reports for a draft (fit, `llama_get_memory_breakdown`) no longer counts the
    shared buffer (`LLAMA_SHARE_COMPUTE_BUFFERS=0` turns the sharing off; README and `setModelDraft`'s Javadoc).
    No test reaches a graph reuse after the partner grew the buffers (a llama.h case with two contexts of one model,
    the target decoding one token twice around a large draft batch, would).
  - **The MoE cache borrows the prefill scratch** (b13353, #33473): GPU only (`--moe-cache-cpu-share` with a GPU
    backend); `llama_test_get_moe_cache_borrow_info` is a new export of the shipped `libllama`.
  - **The prompt cache on disk** (b13372, #32303; `ModelParameters.setCacheDiskPath` & co. and
    `ServerMetrics.getPromptCacheDisk()` since 2026-12-20). On Windows the cache directory is a narrow string
    (`server_prompt_cache_disk` builds its `std::filesystem::path` from it, and `common_file_lock` converts its lock
    path through the active code page) -- the same class as `patches/0024`-`0030`, but `common_file_lock` is shared
    with the download cache, whose callers pass code-page strings; a patch needs both sides at once. The disk cache
    stores only states computed with the load's LoRA config, so after `setLoraAdapters` every save is skipped
    (visible in `getPromptCacheDisk().getSkipsLoraTotal()`). Untested: two processes sharing one directory (the lock);
    the rest is held by three `CApiPromptCache` tests.
  - **lfm3-d1's typed answers** (b13376, #33987): number, box, boxes and multiple-choice questions, the calibration
    tables and `score_readout` / `abstain_below` beyond their refusal are reached by no test; a box needs the
    LFM3-Omni vision encoder next to the d1 template, and a spoken lfm3-d1-omni question in a packed set
    (`fill_task_set`) an lfm3-d1-omni generator.
  - **The quantizer's measured dKL scoring** (b13415, #33794): upstream's `llama-quantize` scores the search of a
    target size by the degrade-one dKL probe rows an importance matrix can carry (`llama-imatrix --dkl-probe`,
    `llama_model_quantize_params::dkl_probes`); `jllama_quantize_target` passes no probes, so one matrix gives
    another type mix than upstream, and `jllama_imatrix` writes none (the probe needs a writable, unmapped model).
    The loader now refuses a matrix whose probe arrays are partly missing or of unequal length -- untested here.
  - **Thin images** (b13404, #34952): the resizers of Qwen2/2.5-VL, Pixtral, MiniCPM-V and LFM2 cap the long edge of
    a very thin image; no generator writes one of those projectors.
  - **Prompt sharing across slots** (b13445, #32358): on by default for a model the engine loads with several
    slots, a unified cache and flash attention; held by one C test (two requests, one copy). Untested: a slot that
    waits for a donor (`SLOT_STATE_WAIT_OTHER`) while `jllama_slot_action` saves, restores or erases it, or while the
    donor's task is cancelled or interrupted; the interplay with `patches/0021`'s LoRA labels beyond upstream's own
    check (a donor of other adapters is skipped).
  - **`llama_model_n_embd_nextn`** (b13459, #34462): new in llama.h; qwen4exp and deepseek4 with `--embedding` no
    longer read out of bounds at warmup, and the model meta's `n_embd_out` is their embedding width now. No generator
    writes either.
  - **The ROCm `--offload-compress` line** (b13465, #35094): upstream compresses the HIP device code itself
    (`GGML_HIP_OFFLOAD_COMPRESS`, default ON) and then reverted it at b13487 (#35140) over a ccache issue of its Ubuntu
    ROCm release; `llama/CMakeLists.txt` keeps its own line either way. Whether the issue concerns sccache over compressed
    bundles too is unread (#35094).
  - **KV preemption** (b13482, #33562; `setKvUnifiedPreempt` and `getKvPreemptionsTotal()` since 2026-12-20).
    Untested: a paused request that `jllama_slot_action` saves,
    erases or restores, one the caller interrupts or releases while paused, and `patches/0106`'s runtime tuning
    posted while a request is paused.
  - **Glimmer 1.5, what `CApiMuseGlimmer` (2026-12-20) does not reach:** b13514 (#35195) sets BF16 accumulation on
    the adapter's three matmuls, which the CPU backend never reads (no test can be red on the CPU); b13509's single
    frame of a one-frame source (one bitmap instead of the pair {0, 0}) is the same embedding through the engine,
    only a test through mtmd's helper with an `mtmd_helper_video_decoder` of its own would see it. And a possible
    upstream defect to check against the real checkpoint: with `v.patch_embd.weight.1` present -- what the converter
    writes since b13489 -- the graph takes `build_inp_temporal_merge`, which adds no `v.patch_embd.bias`, while the
    legacy still-image path (`build_inp`) does (the legacy video pair does not either); if the HF patch embedding has a
    bias, it is dropped since b13489 (the generator writes none, so the sweep cannot see it). And which of 1.0 and 1.5
    swaps the grid's sides for the position table is not held: the test sees only that they differ for a non-square
    picture, which a swap of the two rules would leave green -- a reference would need a position table with a known
    orientation and a picture whose patches differ.
  - **`patches/0111` has no Windows guard** (b13517, #35218): the router's spawn route and the service socket are
    reached by `CApiServer.AnEmbeddedRouterServesItsServiceSocketAndStopsThroughIt` only, which runs on POSIX. That is
    how the patch could read three paths back with `string()` until 2026-12-24 (code-page bytes, or an exception)
    unnoticed. A Windows port, with a worker that records its argv, would hold it: `/service/spawn` with a `cwd`
    `d-ä-日` and `-m modell-日.gguf` answers the model `modell-日`, and the worker gets the UTF-8 path. It needs
    AF_UNIX on the runner, which is not checked.
  - **NemoChonk, what `CApiNemoChonk` (2026-12-20) does not reach:** No `CApiWeightScales` row: the generator draws the attention at
    scales of its own, without the helper that writes a `<matrix>.scale`. The indexer's cache in a slot file is held
    only by the restore answering as the cached prompt, not by a revert. The generator always writes the MTP block's
    `ffn_pre_exp_norm`, which llama.cpp loads as optional for the draft (`routed = cur` without it): that path is not
    reached.
  - **llama.cpp's saver drops `hidden_activation`** (b13549, #33441): GPT-NeoX and ModernBERT read their activation
    from `<arch>.hidden_activation`, which `llama_model_save_to_file` does not write. Not reachable through this
    library today: the trainer, the only caller of the saver here, refuses GPT-NeoX (its LayerNorm, `NORM`, has no
    backward pass; `CApiTrainer.AModelWhoseGraphHasAnOpWithoutABackwardPassIsRefusedByTheOpAndTheProcessGoesOn`) and
    every encoder. Once ggml differentiates `NORM`, a GPT-NeoX with tanh GELU (`gelu_new`) fine-tuned by
    `jllama_finetune` would come back from its own output with exact GELU, without an error. Upstream's to fix (the
    saver would map `llm_ffn_op` back to a name).
  - **Not reached by a generator:** the KV cache re-created when automatic flash attention resolves to disabled
    (b13516, #26460; the CPU resolves it enabled, a GPU without flash attention reaches it).
- **From the b13085-b13197 bumps (2026-12-19)** -- what the bumps' tests could not reach, and what is
  left to decide:
  - **RPC graph uids across two models on one endpoint** (b13095, #34054): `RpcLoopback.AGraphCachedBeforeABufferWasFreedIsSentAgain`
    holds the client half with ggml calls. In this project the defect is reached when two models share one
    `--rpc` endpoint: model A generates (graph reuse sends cached uids) while model B on the same endpoint is
    freed or falls asleep (`--sleep-idle-seconds` frees its buffers) -- before b13095 the JVM aborted at A's
    next reused step. A projector on the RPC device does not reach it (the scheduler gives every split a new
    uid after a free). An end-to-end test needs a deterministic interleaving (a hook between two generation
    steps of A), so it is not written.
  - **Qwen4 Exp with a fused `attn_qkv`** (b13111, #33853): the full-attention layers build Q, gate, K and V
    through `build_qkv` now, so a GGUF with a fused QKV weight runs (it crashed on null weights before) and
    separate Q/K/V files read optional biases. No generator writes `qwen4exp` (hyper-connections, the QSA indexer,
    a gated delta net, experts); a test would compare a fused file with the separate one. Later bumps changed the
    architecture further with nothing here to reach it: the PLE conv as a direct depthwise conv (b13152, only the
    op is held, `test_conv_2d_dw.cpp`) and the QSA selection read through K/V row lists with the internal op
    `ggml_internal_top_k_rows` (b13159, #33007) -- a generator would compare a prompt in one batch, with `-ub 1` and
    with `LLAMA_KV_ROWS_DISABLE` set.
  - **Metal's NORM fusion with a reused intermediate** (b13103, #34108): the shipped Metal library no longer fuses
    NORM(+MUL(+ADD)) when another node reads an intermediate. A ggml-level test (`n = norm(x); m = mul(n, n)` on
    the GPU device against the CPU, skipped without one) could run on the Metal build's ctest job; the runner's
    paravirtual GPU is not guaranteed to take the op, so it is not written.
  - **Hugging Face sharing in the shipped WebUI** (b13125, #34178): upstream builds the WebUI with sharing
    conversations to Hugging Face datasets and its OAuth sign-in unless `VITE_PUBLIC_HUGGING_FACE=false`. It
    was off in every jar so far, and `build-webui` sets the variable to `false` to keep it so (measured at
    b13129, and again at b13685: the default build carries the share dialog and `oauth/authorize`, the build with
    `false` neither). To decide: offer it (drop the variable; data leaves only when a user shares) or keep it off.
  - **Inkling 2's node order** (b13129, #33726): the relative-position bias and the sinks are expanded before the
    layer's KV stores, so CUDA can fuse PAD, MUL_MAT and SUB and the attention stays with its KV cache under
    partial offload; the CPU computes the same values. A guard would record the node order through
    `llama_context_params.cb_eval` over the generated Inkling 2 and require each layer's bias before its
    `SET_ROWS` into `cache_k_l<il>` -- an upstream layout detail without an effect on the CPU, so not written.
  - **DeepSeek-V4.1 (`deepseek41`) has no generator** (b13145, #33578: its prompt processing, a multi-ubatch
    SWA mask, the rollback margin and the DSpark draft's stale KV). A generator of its hyper-connections,
    compressed KV cache and indexer is large; until then nothing here runs the architecture.
  - **`--kv-offload-dir` can end the process twice** (b13576, #34174, `ModelParameters.setKvOffloadDir`). The file
    is sparse and mapped `MAP_SHARED`: a write into the mapping that a full or quota-limited file system cannot back
    raises `SIGBUS` in native code, and the JVM ends without an exception. `RLIMIT_FSIZE` cannot reproduce it (the
    load's `ftruncate` set the size first, a page fault inside it is not counted). And `llama_kv_cache::clear`
    (`src/llama-kv-cache.cpp`) drops the file's pages with `ftruncate` to 0 and back and asserts that both succeeded
    (`GGML_ASSERT(ok && "kv_offload_dir: ftruncate failed")`): the server's memory probe (`patches/0032`, `0115`), the
    warmup and every `llama_memory_clear` reach it, so an `ftruncate` that fails after the load (EIO on the mount, a
    file-size limit lowered meanwhile) ends the process. Every failure of the load itself (`mkstemp`, the first
    `ftruncate`, `mmap`) throws and is refused by name (`CApiKvOffloadDir`). To decide: a patch that throws from
    `clear()` (its callers do not expect an exception either), `posix_fallocate` at load on Linux (which gives up the
    sparse file upstream wants), or leave it to the Javadoc, which says so now.
  - **The row gather of `--kv-offload-dir` runs nowhere here** (#34174, `build_attn_gather_file_kv`, for MLA with V
    a view of the gathered K): it needs a second backend (`ggml_backend_sched_get_n_backends > 1`), so on a CPU-only
    host the generated NemoChonk, GLM-5.2 and GLM-5.4 keep their K/V in the file and attend over the top-k mask as
    before; whether the macOS Metal ctest job, or a loopback RPC device next to the CPU, builds it was not measured.
    Of the models with an indexer DeepSeek-V3.2, Mistral Large 4, HY-V4, dots3note, Kimi K3.1 and Qwen4 Exp have no
    generator (GLM-5.2 and GLM-5.4 have one since b13688).
  - **The MoE cache's lookup within the CUDA graph** (b13146, #33963): with host experts in pinned memory
    (`-lm none|mlock|dio`) and batches of up to 8 tokens, the CUDA module looks up the cache and copies the
    missing experts on the device (`LLAMA_MOE_CACHE_IN_GRAPH=0` turns it off). `CApiMoeCache` runs the cache over RPC,
    whose lookups are on the host, so nothing here runs the one in the graph; upstream's
    `test-moe-cache-ops` covers the ops on a GPU. Part of "Not measured on a GPU or accelerator".
  - **The router's service socket in a `NativeServer`** (b13177, #31489): `--service-sock <path>.sock` makes an
    embedded router the user's llama.cpp service -- `service.json` (mode 0600) and `service.lock` in llama's
    data directory since b13588 (#35229: `$LLAMA_HOME`, else `~/.llama`, `%LOCALAPPDATA%\llama`; the config
    directory `$XDG_CONFIG_HOME/llama.cpp` before, where an older build's running service is still found),
    the router API without the API key on the socket,
    `/service/spawn` (models started through the router's worker command, `setWorkerCommand`) and
    `/service/logs`. `CApiServer.AnEmbeddedRouterServesItsServiceSocketAndStopsThroughIt` covers start, status
    and stop; `/service/spawn` and `/service/logs`, Windows (AF_UNIX there) and whether `ModelParameters` / the
    README should name the option are open. Upstream's `llama service` client is not shipped.
  - **DSpark Spark2.5 drafts** (b13178, #34316): `src/models/dflash.cpp` reads the Spark2.5 variant; the generator
    writes no such draft.
  - **An lfm3-d1 decision prepares its media as the reference does** (b13184, #33985): frames at their stored size
    (`no_pixel_aspect`), audio resampled with a windowed sinc (`audio_resample_sinc`), pictures above
    `clip.vision.image_input_max_pixels` downscaled first. The generator writes lfm3-d1 decision models and the
    LFM3 projectors, but no test sends a d1 decision media; a guard would hold a clip at another rate than 16 kHz
    answering otherwise than the chat path's linear resampling, and an anamorphic video's frame count.
- **From the b12849-b12874 bumps (2026-11-30)** -- what the bumps' tests could not reach, and what is
  left to decide:
  - **T5's dense KQ bias** (b12859, #33178, moved into the mask of the path without flash attention) is
    not reached: the server does not run an encoder-decoder, and no test drives `llama_encode` /
    `llama_decode` of one directly. Inkling 2, the other user of a bias, is held by
    `CApiInkling2.FlashAttentionWithTheIndexedBiasAnswersWhatTheDenseBiasAnswers`. A generated T5 compared
    with flash attention on and off would prove nothing (read 2026-12-08): `build_attn_mha` uses flash
    attention only for no bias or an indexed one (`use_flash_attn = cparams.flash_attn && (!bias || bias_idxs)`),
    so T5 takes the masked path either way; a guard needs an independent T5 reference (relative-position
    buckets, cross attention), as `test_kolibri1.cpp` has one for Kolibri-1.
  - **Vulkan on lavapipe only in parts**: at b12859 upstream's `test-backend-ops -o FLASH_ATTN_EXT -b
    Vulkan0` ran 4825 cases plus the indexed-bias and folded-row subsets, not to the end (4 cores). At
    b12874 CONV_2D (2004 cases), CONV_3D (310) and ADD_ID (73) passed there in full, but none of the ADD_ID
    cases has more tokens than `maxComputeWorkGroupCount[1]` (65535), the case #33232 fixed, and upstream
    added none; it would need a test of its own with 65536 rows. No CI job runs a Vulkan module on a GPU.
  - **The shell tool's Windows half** (b12872, #33367: a Job Object, created suspended, then assigned)
    is not tested here: `CApiServerTools.TheShellToolRunsTheCommandAsAJobItEndsWithEverythingItStarted`
    is POSIX only. Upstream's own test runs `start /b ping -n 30 127.0.0.1 & echo started` on Windows;
    the timing half of the test could do the same, red-checked on a Windows machine first.
  - **An image stb refuses goes on to ffmpeg** (measured 2026-11-30): `mtmd_helper_bitmap_init_impl` hands
    every buffer stb_image cannot read to the video decoder, and with `ffmpeg`/`ffprobe` installed a GIF of
    LZW code size 9 is read after all, as a one-frame video -- `ffmpeg` parses whatever bytes an HTTP client
    sends to a `NativeServer`. Documented since 2026-12-04 (README, "Video input": an image-only server names
    an empty `--video-ffmpeg-dir`). Open: a way to keep still images off the video path is upstream's to add
    (nothing filed, policy).

- **From the b12874-b12967 bump (2026-12-03)** -- what the bump's tests could not reach, and what is left to
  decide:
  - **clef-omni (b12920, #33354) has no generator**: a decision head over Qwen3-VL-MoE, loaded through
    upstream code no test of ours reaches; it needs a Qwen3-VL-MoE generator and a decision fixture of its
    type. (Ergo, b12938, got one: `tiny_model_spec::ergo()`, `CApiErgo`.)
  - **`ggml_flash_attn_ext` aborts the process on a query whose strides are no multiple of 16 bytes**
    (b12946, #33172, a `GGML_ASSERT` at graph build, not a `supports_op` refusal). Every real model's head is
    a multiple of 4 floats, so only our generated projectors hit it (the Qwen3-TTS code2wav with heads of 2
    floats, an audio encoder 20 wide with heads of 10; both widened). A crafted GGUF with an odd head size
    would end the JVM at load; whether llama.cpp should refuse such a file instead is upstream's to decide,
    nothing filed.
  - **Jinja iterates a string by bytes** (b12907, #33433, upstream's FIXME): `{% for c in 'é' %}` gives two
    pieces of one character, where Python gives one. No CI template iterates over non-ASCII text.
  - **RPC protocol 12** (b13331; 11 since b12931): an `RpcServer` of this release and a `--rpc` client of an older one (or
    the reverse) refuse each other at HELLO, as at every major protocol bump; both ends need this llama.cpp.
    The per-op `SUPPORTS_OP` round trips during the first graph reserve are not measured over a real network.
  - **LFM3 `prism.hadamard` folded weights** (b12884, #33387) and qwen4exp's PLE convolution (b12892, #33380) change
    loaders of architectures the generator does not write (LFM3's backbone is written, its prism tensors
    are not).

- **From the b12967-b12972 bump (2026-12-03)**:
  - **Qwen4's dense variant (b12969, #33626) has no generator**: `qwen4exp` now loads a layer without
    experts (`ffn_gate`/`ffn_up`/`ffn_down`, `n_expert` 0, SiLU-gated) and names a 40-layer model 35B-A3B.
    No generator writes `qwen4exp` at all -- DeepSeek-V4's hyper-connections around every mixer (`hc_*`, two
    per layer plus the head's), QSA attention with its indexer and compress ratios, the gated-delta-net
    layers, the optional PLE n-gram table, the MTP block: several hundred lines of generator --, so neither
    the dense FFN nor the MoE one is reached. What
    the same commit changed elsewhere is held: the compact-thought parser (`Qwen4ToolCalls`, over upstream's
    own template), the reasoning budget's bare `</think>` (`CApiReasoningBudget`), `reasoning_effort`
    `off` (`CApiTemplate`, `ReasoningEffortIntegrationTest`) and the `qwen4` pre-tokenizer
    (`CApiTokenizers`, a generated BPE vocabulary, not Qwen4's tiktoken one). The parser's new tool-result
    delimiter `<|im_start|>tool\n`, which a continued message needs, is not reached by our tests.
  - **RPC alloc sizes (b12971, #33611)** are held by a stand-in server device whose TOP_K size grows with
    its source (`RpcLoopback.TheAllocSizeOfAnOpIsAskedAgainForALargerSource`); the real growth -- Metal's
    TOP_K, CUDA's and Metal's FLASH_ATTN_EXT with the KV length -- is not measured over RPC on a GPU. The key
    now holds the sources' layouts, so a growing KV cache asks the server once per new length (upstream
    traded that against the overrun); not measured over a real network.

- **From the CI run of 2026-12-05 (bernardladenthin/java-llama.cpp#642)**:
  - **Kotlin stays at 2.4.21 until CodeQL can extract 2.5**: CodeQL 2.27.6 refuses Kotlin 2.5.0 ("too
    recent ... supports versions below 2.4.30") and fails the whole Java analysis. Take 2.5 together
    with a CodeQL release whose changelog names it -- `llama-kotlin/pom.xml`
    says the same next to the version. It came back with the group merge of 2026-12-20 (bernardladenthin/java-llama.cpp#646, CodeQL red on `main`) and
    was set back to 2.4.21 a second time; since 2026-12-23 `.github/dependabot.yml` (this repository's own file now)
    ignores Kotlin from 2.4.30 on, for the POMs and the Compose compiler plugin -- remove both entries with the
    bump. The CodeQL workflow is the reusable one of bernardladenthin/actions.
  - **GCC 15 drops stores before a throwing `new`** (`-fassume-sane-operators-new-delete`, its default):
    `patches/0051` relied on that and did nothing in a GCC 15 build, found on the `ubuntu-26.04` runner
    image. No other place of ours resets state before a throwing allocation on purpose (the review round
    of the same day searched for it); the shipped Linux natives are GCC 14 (manylinux_2_28) and not
    affected. Whether GCC means the exception path to be covered by that option is not settled; not
    reported upstream (policy).
  - **A mingw syntax check before the Windows jobs**: two test variables named `small` / `OUT` reached main
    because #641 was merged while its run was going; both Windows C++ jobs then failed to compile.
    `CApiSources.NoSourceDeclaresANameWindowsDefinesAsAMacro` refuses the object-like macros of `windows.h`
    it lists (read from mingw-w64's headers), but only those names and only in the declaration shapes its
    pattern knows. `x86_64-w64-mingw32-g++ -fsyntax-only` over every C++ source with the test target's flags
    (the Windows JNI headers) catches any such clash in a minute on Linux -- measured: red with the old
    `test_c_api.cpp`. Not wired into CI: it needs the configured tree (FetchContent + generated headers),
    i.e. a job of its own after a configure.
  - **FOSSA's "License Compliance" status is red on main** ("26 issues found"), independent of the diff;
    the license gate is the owner's decision (see "License compliance gate").
  - **Under `tool_choice` `required` or a named function, the grammar of every automatic format admits
    text before the call** (`p.optional(p.content(p.until(tool_start)))` in
    `common/chat-auto-parser-generator.cpp`): to "Call a tool with success set to true." CI's Qwen2.5-1.5B
    answered with a question it repeated until its 512-token limit, so a "required" call never came
    (2026-12-06). OpenAI's `required` means the model calls; forbidding the text would be a patch over
    every automatic format, decided against for now (a model may preface its call by design). The Java
    test asks for the call outright; `patches/0065` fixed the other half (two calls without
    `parallel_tool_calls`).

- **From the b13016-b13019 bump (2026-12-05)**:
  - **Not run on a device**: Vulkan's coopmat1 flash-attention flip shader for head widths divisible by
    eight and partial KV tiles, and its aligned fp16 matmul pipeline with a K tail (#33800, AMD RDNA3/4
    vision encoders; lavapipe has no cooperative matrix, so it is not reachable here), and ggml-et's
    inline-asm fix (#33689; ggml-et is not built). The Vulkan modules are built by CI.
  - **Q5_K's SVE gemv (#31736) runs only at a 256-bit vector length with i8mm** (a Graviton3, i.e. a
    Neoverse V1), which no CI runner has (`ubuntu-24.04-arm` is a Neoverse N2 with 128-bit SVE). It is
    held by `MoeRepack`'s Q5_K cases under qemu-aarch64 only (`-cpu max,sve-default-vector-length=32`,
    ggml cross-built for `armv8.6-a+dotprod+fp16+sve+i8mm`). Not run on such a core, and its speed is not
    measured (upstream: 1.5-1.6x token generation on a Llama-3.1-8B Q5_K_S).
  - **Q2_K's repacked kernels run only with AVX-512**, which the static test build's baseline (AVX2) does
    not compile, so `MoeRepack`'s Q2_K cases skip in every CI job and ran in a local AVX-512 build only.

- **From the b13012-b13015 bump (2026-12-05)**:
  - **Not run on a device**: HIP's Vega20 MMVQ-to-MMQ crossover for speculative verification (#33448, MI50
    gfx906 only). The ROCm modules are built by CI.
  - **No generator for these**, so their changes of b13013 (#33377) are unreached: Qwen4exp's control
    vectors (#33786), Pixtral's image-break rows built without an uninitialised tensor (a NaN an earlier
    graph left in the buffer came out as NaN), Voxtral without average pooling, Gemma 4's image cap of 280
    tokens (1120 before) and Inkling 2 / Muse Glimmer vision's 1024 (4096 before), Soprano decoded in pieces,
    Chatterbox ending at 1000 speech tokens and capping its reference at 10 s, MiniMax Music 3's 200-frame
    window and YuE2's 160 VAE rows per call (the helper tiles within both, so `CApiYuE2` and `CApiMusic3`
    stay green), and VoxCPM2's rows in pieces of 64 (no generator prompt reaches 64 rows).
  - **Chatterbox's zero paddings** (its flow, speaker-encoder and conditioning graphs) are built without
    uninitialised tensors since b13013; CI's pair reaches them through `ChatterboxIntegrationTest`, but no
    case leaves a non-finite value in the reused compute buffer first, so the fix itself is not held.
  - **Long audio input is chunked since b13013**: the conformer encoder (LFM2-Audio), Parakeet and Muse
    Spark audio cut a clip into equal chunks of at most 30 s, MiMo audio into 60 s segments (a tail under 3
    frames dropped), each normalised and encoded on its own (lfm3-d1-omni's spoken instructions are cut to
    30 s before it, unchanged). No generator or CI pair has these encoders; unmeasured.
  - **Load memory of capped vision projectors**: Pixtral, LightOnOCR, KimiVL, Gemma 4, Phi4, SenseNova U1,
    Youtu-VL, PaddleOCR and HunyuanVL warmed up with a smaller image "to avoid OOM" before b13013 and
    reserve their whole default budget now, and with it the projector's estimate the server adds to the
    `--fit` target. Unmeasured (no generator of these families); `setImageMaxTokens` lowers it.
  - **New process-ending assertions on a crafted speech projector** (b13013): Soprano asserts `n_core > 0`
    at its first synthesis when its convolutions' receptive field reaches about 64 frames, and Muse Spark
    audio asserts `audio_patch_sizes[i] >= 1` and `hop <= 1 << 20` at load, where a refusal would have
    let `mtmd_init_from_file` return null. No generator for either; a patch turning them into refusals
    would need one for its red test.
  - **Kokoro refuses an utterance of more than 2048 frames** (b13013), and the helper splits a text by its
    tokens (at most 510 per segment), not by the frames they take: a long sentence at a low speed is refused
    ("split the text or raise the speed", `KokoroTtsIntegrationTest`), where b13012 spoke it. Splitting by
    frames would need the durations before the split (the helper's job, upstream); not done here.
  - **libmtmd's logger is process-wide and unsynchronised**: the TTS engine sets it before every synthesis
    (llama.cpp's `server_context` constructor resets it at every model load, `NativeServer` included), and a
    write while another thread logs through it is formally a data race -- the same class as llama.cpp's own
    writes; both values have a valid callback and a null user pointer. A synthesis whose refusal falls into
    another thread's `mtmd_get_memory_usage()` (a server load swaps in a stub logger for its length) names
    no reason. A fix needs an atomic logger in libmtmd or a `mtmd_get_memory_usage()` that does not swap it.
  - **The default image cap is lower than the model's** for most dynamic-resolution projectors since b13013
    (Qwen-VL: 2116 tokens instead of 4096). Measured with the generated Qwen3-VL projector only; what it
    costs a real model on large images (answer quality against the old 4096) is not measured.
- **From the b12979-b13012 bump (2026-12-05)**:
  - **Not run on a device**: CUDA's few-row MMQ for F8_E4M3 weights (#33584), Vulkan's clamped read of the
    fused rms_norm_mul_rope (#33705, an out-of-bounds read) and its flash-attention flip shader tuned for
    RDNA3/4 (#33683), Metal's bf16 K/V cache and the fix of its flash attention's partial kv_rows chunks
    (#33608), OpenCL's f16 fill (#33678), OpenVINO's Q2_0 and NPU changes (#33652), Hexagon's flash
    attention, GLU and W8A8 changes and DSV4_HC_COMB (#33741, #33581, #33565) and ggml-et's barrier fix
    (#33478). The CUDA, Vulkan, OpenCL and OpenVINO modules are built by CI; Metal is the shipped macOS
    library; Hexagon and ggml-et are not built here. Vulkan's #33705 could be run on lavapipe with
    `test-backend-ops -o RMS_NORM_MUL_ROPE` (as other Vulkan ops were, see the b12849-b12874 entry).
  - **No generator for these architectures**, so their changes are unreached: control vectors in HY-V4
    and HY-V4-Flash (#33644), Qwen4exp's MTP (#33702, #33778), the early token crop in the last layer of
    Spark 2.5, K2 Horizon, Muse Glimmer, Muse Spark and Ricursive (#33734; meant to change no output). (The
    RMS-epsilon key of #33693 is held for both its architectures: `CApiExaone` and, since 2026-12-08 with the
    generated Qwen (v1), `CApiQwen1.AnEpsilonUnderTheLayerNormKeyIsTheRmsNormsEpsilon`.)
  - **Gemma 4's assistant heads with `-sm tensor`** (#33659) need several GPUs; not reachable here.
  - **`jllama_apply_template` with the model's `media_marker` typed into a message**: since b13000 the
    marker in a message's text is text, but the rendered prompt names the media with that same marker
    (the engine's translation in `jllama_apply_template`, so that the output stays a raw multimodal prompt), so its raw form has
    one marker more than images. Upstream's `/apply-template` writes the request's own marker instead,
    which nothing outside the request can use. Decide whether the typed marker should be escaped in the
    output, or the translation dropped (an API change of `applyTemplate`).
  - **`patches/0094` (which replaced `0062`) and the extension of `0054`** are this project's own; not filed
    upstream (policy).

- **From the b12972-b12979 bump (2026-12-04)**:
  - **CUDA's batched concat** (#33463: contiguous slices in one launch) is built into the CUDA module by CI
    and not run on a GPU here; `CApiTrainer.GgmlDifferentiatesAConcatAlongEitherAxis` holds CONCAT on the CPU
    only.
  - **The OpenCL backend split** (#29354, one file per operation, 81 files) is meant to change nothing; the
    three OpenCL module jobs build it, and no CI job runs an OpenCL module on a device (as before).
  - **`patches/0061` was a fix of stb_image itself** (nothings/stb master carries the unsigned height check
    too): worth an issue there with the two-line reproducer, not before the release (policy). llama.cpp no
    longer uses stb_image since b13206 (Wuffs), so the patch is gone; the issue would be stb's alone.

- **Fine-tuning does not train the token embedding** (measured at b12838, 2026-11-28): llama.cpp
  leaves `token_embd.weight` out of the trained parameters on purpose -- `llama_set_param` in
  `src/llama-context.cpp` returns for it with `// FIXME`, and the call in `opt_init` is commented out
  the same way, since #10544 (b5358) -- so a fine-tuned model keeps the embedding it had (`rope_freqs`
  is left out the same way). **Machine-checked:** the disabled
  `CApi.DISABLED_FinetuneTrainsEveryWeightIncludingTheTokenEmbedding` (`test_c_api.cpp`) fine-tunes the
  random llama model and fails naming `token_embd.weight` as the one tensor written back unchanged;
  run it with `jllama_test --gtest_also_run_disabled_tests
  --gtest_filter='CApi.DISABLED_FinetuneTrainsEveryWeight*'` (on a bump: once it passes, upstream has
  changed it -- drop the prefix and this entry). Upstream's behaviour, documented in `LlamaTrainer`'s
  Javadoc; whether to report it is open -- not before the release (policy). (The key and value
  projections were not trained either until 2026-11-28; that half was this project's, see CHANGELOG. Nor was
  the latent of a multi-head latent attention, `attn_kv_a_mqa` and its norm, until 2026-12-08: upstream's
  attention over the K-only cache read it from the cache in training, `patches/0103`. Still read from the cache
  in training: the K-only iSWA input (`llm_graph_input_attn_k_iswa`: DeepSeek-V4's MTP graph, the DSpark drafts),
  DSA's sparse attention (`llm_graph_input_attn_k_dsa`: DeepSeek-V3.2, GLM-DSA), and the hybrid
  K-only input sets its index input unguarded -- both behind models the trainer refuses for their experts or
  recurrent layers, see the patch's scope.)

- **Fine-tuning: two failures `patches/0050` does not report** (read, not measured, 2026-11-28):
  `ggml_opt_eval` drops the status of `ggml_backend_sched_graph_compute`, and on Linux the kernel may
  grant a buffer it cannot back later (overcommit), so the process is killed while it trains. No CPU
  compute of a training graph returns a failing status today (a work buffer that cannot be allocated
  throws `std::bad_alloc`, which the trainer catches -- since `patches/0051` without freeing the buffer
  twice --, and the trainer sets no abort callback), so the
  first needs a GPU backend that returns one; reporting it means a status out of `ggml_opt_eval`
  (void today). The second is outside a process's reach.

- **The Javadoc of the Lombok value classes is not what the classes are** (found by the trainer review of
  2026-11-28, `TrainingParameters`): the javadoc jar is built from the sources as written, never passed
  through delombok, so it lists a `public TrainingParameters()` constructor that does not exist (`javap`
  shows a package-private all-args one), has no `builder()`, getters or builder setters, and the `//`
  comments on the fields -- the rounding of `nCtx` to 256, the defaults, the memory growing with the
  context squared -- reach no published page. Every `@Builder`/`@Getter` class of the core has the same
  shape. Fix: `lombok-maven-plugin`'s delombok into `target/delombok` as javadoc's source path (the
  module-info / classpath-mode constraints of `../workspace/policies/jpms-module-descriptor.md` apply), and
  the field comments as Javadoc, which `@Builder` copies onto the builder setters. Until then the Javadoc
  of `LlamaTrainer` and `TrainingParameters`' class comment carry the rules.

- **`CApiLoadErrors.AFailedLoadNamesItsReasonWhileAnotherThreadLoads` failed once** in a full
  `ctest -j4` run on 2026-11-28 (b12843, next to the address-space-limit cases of `CApiTrainer`); its
  output was overwritten before it was read, and 60 runs (four in parallel) plus three `ctest -j4`
  repeats next to the trainer cases passed, and 120 more on 2026-12-07. Either the reason of a failed load
  is still lost in a rare interleaving, or the other thread did not load 40 times within the minute on a
  loaded machine (both are assertions of the test). Since 2026-12-07 the test names which of the two
  failed, with the counts, and waits five minutes for the other thread (TODO CC4).

- **The activation scale of `ggml_mul_mat_ext` is tested only on the CPU**, which ignores it (measured at
  b12843: a scale of 3 gives bit-identical output for NVFP4 and FP8). `test_scaled_matmul.cpp` holds the
  contract -- divided out before quantizing, multiplied back after, so the product is unchanged -- with a
  scale of 4 and per-expert scales; a backend that reads it (CUDA's FP8 path) runs in no job here.

- **Weight scales since b12818 (#28898) -- not measured.** (1) The scale is a source of `MUL_MAT` /
  `MUL_MAT_ID` now, and the Vulkan, OpenCL, SYCL and OpenVINO modules (also BLAS and CANN) answer
  `supports_op` false for a scaled matmul, so a GGUF with `<matrix>.scale` tensors (FP8 and NVFP4
  conversions) runs those matmuls on the CPU there; before b12818 the scale was a MUL of its own and the
  matmul stayed on the GPU. Only CUDA/HIP, Metal and, since b12845 (#33266), WebGPU apply the scale (no WebGPU natives jar is built here). Measure on a GPU before calling it a
  regression (`docs/benchmarks/gpu-module-jars.md`). (2) Plain `ggml_mul_mat` aborts the process for a type
  that needs a scale; `tools/mtmd` has no such guard, so an FP8 or NVFP4 tensor in a projector would end
  the process (read from the code by the review of 2026-11-27, no such projector at hand).

What the bumps brought that this library does not use yet, or that changed under it and is not
verified. Done items are not listed (CHANGELOG, `docs/history/llama-cpp-breaking-changes.md`).

**Windows, non-ASCII paths** (since b12131 / b12132, #31682, #31681, upstream builds its
`std::filesystem::path` and `std::fstream` objects in `common/` and `tools/server/` from a plain
`std::string`, which Windows reads in the active code page inside `java.exe`; patches `0024`-`0030`
fix every site measured, [`docs/handover/local-agent-report-windows-non-ascii-paths-b12283.md`](docs/handover/local-agent-report-windows-non-ascii-paths-b12283.md)):
- **Open, narrow sites in llama.cpp where a non-ASCII path fails or lands under a mangled name:** the
  download paths (`-m` as the target of `--model-url`, `LLAMA_CACHE`; several files under
  `common/`). README names them. Options: (a) a patch that restores `u8path()` at the affected sites
  (about 30 lines over `common/{common,download,hf-cache,preset}.cpp` and
  `tools/server/server-{context,mcp,models,tools}.cpp`; upstream removed exactly these, so it has to
  be refreshed whenever they move); (b) refuse such a path in the Java layer on Windows with a
  message; (c) report it upstream as the embedding-host half of #31329 -- a library cannot carry a
  manifest. `setlocale(LC_ALL, ".UTF-8")` would switch MSVC's narrow file APIs to UTF-8 but changes
  the C locale of the whole JVM (the UCRT is shared), so it is not an option to take silently. Not
  decided.
- **Not measured:** `--models-dir` in router mode, `-hf`, the MCP configuration file and the built-in
  file tools. Since 2026-11-19 the load runs llama.cpp's models handler, so `-hf` and `--model-url`
  without `-m` reach the default Hugging Face cache of `LlamaModel` too: `hf-cache.cpp` builds its paths
  from `USERPROFILE` / `LOCALAPPDATA` and turns them back into strings with `.string()` (the code
  page), which `ggml_fopen` then reads as UTF-8 -- under a Windows user name outside ASCII the download
  is likely to succeed and the load to fail (the review of 2026-11-19, from reading). The same review
  found BoringSSL's file BIO (`crypto/bio/file.cc`, a narrow `fopen`) behind `--ssl-key-file` /
  `--ssl-cert-file`; BoringSSL is no llama.cpp source, so `llama/patches/` cannot reach it. (`0039`
  covers the argument files and the lookup caches.)
- **An extraction directory with a character outside the ANSI code page cannot be loaded from.**
  `java.io.tmpdir` / `net.ladenthin.llama.tmpdir` under `tmp-日` on code page 1252: Java extracts the
  files, `System.load` then names `tmp-?` and fails (the JVM passes the path in `sun.jnu.encoding`).
  The 8.3 short name is no way around it (measured). The error names the cause
  (`LlamaLoader.unencodablePathHint`); what is left is a fallback to a directory inside the encoding,
  not implemented.

**Deliberately left out or deferred**
- Of upstream's `tools/imatrix`, `jllama_imatrix` does not port the per-tensor statistics (`.stats`,
  which the target search reads when they are there), `--process-output`, the perplexity report,
  intermediate saves, and the tool's
  `--include-weights` / `--exclude-weights` on the quantizer side. Different chunk sizes are refused
  where upstream warns and goes on.
- The random test models do not build the PLaMo vocabularies or an encoder-decoder (T5 itself: the
  Unigram vocabulary sits on the `llama` decoder here).
- **`LLAMA_MOE_RANDOM_ROUTING`** (b12515, #29539) is an environment variable of the process and
  reaches every model the JVM loads; it is for throughput measurements only (the answers are not
  valid) and has no setter here on purpose.
- **RPC over more than two ranks / NCCL** (b12079 #28967): the CUDA module would link NCCL only if
  the toolkit image has it; nothing ships it, `RpcServer` serves the pairwise path. Only relevant if
  someone wants multi-node tensor parallelism from Java.
- **`mtmd_helper_resampler`** (b12236 #31964), a streaming resampler for mono F32 PCM: a use here
  would be a speaker reference handed in as PCM at another rate, which only a PCM overload of
  `TextToSpeech.synthesize` would need.
- **`/tts` on `OpenAiCompatServer`** leaves out `stream` (refused: `TextToSpeech` has no streaming
  entry point, the audio is answered in one piece) and a multipart `speaker_ref` upload.

- **A router's download worker can outlive a stop as a zombie of the host** (the review of 19e76f74, pre-existing):
  `server_models::unload_all()` waits only while a model's status is `DOWNLOADING`, and a download worker that
  reported its result (status `DOWNLOADED`) is told to exit by the router and exits a few milliseconds later -- after
  the monitor quit, so nobody reaps it. One zombie per download that runs while a `NativeServer` router stops, until
  the JVM ends. A fix waits for every live child in `unload_all()` (a count the monitor keeps).

**Left open by the review of 2026-11-18** (two review agents over the branch; the defects they
found are fixed, these are what is left)
- **Keys of llama.cpp's config files** (`/etc/llama[.cpp]/config.ini`, the user's; `common_params_apply_system_config`, applied inside every
  parse): the log keys bypass the log-file holders and the scan for `--log-disable`; an `rpc` key
  connects to its server inside the parse, under the log lock (the argv and `LLAMA_ARG_RPC` no longer
  do, see "RPC backend"), and `pin_devices`, which does not know that server, leaves its device out of
  the load. The user's file is read too (`$XDG_CONFIG_HOME/llama/config.ini`, `%APPDATA%` on Windows, since
  b13588; the legacy `llama.cpp` directory's while that does not exist, which `patches/0116` keeps from being
  moved), and the system's `/etc/llama/config.ini` next to the legacy one. The keys of the requests that print and `exit(0)` (`help`, `list-devices`, `cache-list`, ...)
  are dropped with a warning since 2026-12-08 (`patches/0104`; `version` was never read, the preset reader
  skips that key); the log and `rpc` keys are not handled (the review of 2026-11-19).
- **The models handler honours its environment** (since the load runs it, 2026-11-19):
  `LLAMA_ARG_HF_REPO`, `LLAMA_ARG_MODEL_URL` and `LLAMA_ARG_DOCKER_REPO` in the JVM's environment
  reach every `LlamaModel` load as llama-server takes them -- `-hf` replaces an explicit `-m`, and a
  `--model-url` downloads onto the `-m` file when no `.etag` matches. Upstream's semantics, the same
  as for every other `LLAMA_ARG_*` variable the parse reads; not changed, named in the README.

**Left open by the changes of 2026-11-19** (small batches, the slot file's LoRA section, RPC outside
the log lock)
- **The slow-server test of the log lock is POSIX only**
  (`CApiRpc.ALoadWithASlowRpcServerDoesNotHoldTheLogLockWhileItConnects`): its delaying proxy uses BSD
  sockets and `poll`; the code it guards is the same on Windows.
- **The RPC registry mutex covers this library's reads and writes, not llama.cpp's.** ggml's backend
  registry has no lock; `rpc_support.hpp` serialises every registration and every read it makes
  (and the engine's parse takes the mutex before the log lock), but a model load running at the same
  time on another thread enumerates the devices inside llama.cpp without it. A first registration of
  a new RPC server next to such a load can still race on the registry's vectors.
- **A slot file's LoRA section names an adapter by the path the server was given.** Another spelling
  of the same path (relative against absolute, a `.` component) is the same adapter since 2026-12-08
  (`patches/0021`, compared as strings); a symbolic link or a hard link to the file, and a relative path
  saved under another working directory, are still another adapter to the restore, which then refuses a
  state computed with it at a scale other than 0. Asking the file system (`std::filesystem::equivalent`)
  would close that, but the path comes from the file the request names, and on Windows a UNC path there
  would make the server open a network share.

**Not tested, for want of a model or a case**
- **ZAYA1 with real weights** (b12521, #32071): the generator's model has the architecture's shapes
  at a hundredth of the width; the 8B checkpoint would be ~16 GB as F16.
- **Domyn Edge with real weights** (b12568, #32559): `CApiDomynEdge` runs the generator's three-layer
  model (two head widths, the window, the NoPE layer, the sandwich norms); on 2026-11-20 Hugging Face
  had no GGUF of it, only `domyn/Domyn-Edge-*` as safetensors (4B, ~8 GB as BF16) and MLX / LiteRT
  quantizations, so a real checkpoint means a conversion with upstream's `convert_hf_to_gguf.py`.
- **The realtime transcription prompt for a model whose preset puts the audio first** (VibeVoice-ASR,
  `media_first`) goes in after the audio (b12515, #32507); no generated model has that preset, so
  only the LFM3 order is tested.
- **Speech pipelines without real weights in CI** (all reach `TextToSpeech` through upstream's
  helper): Qwen3-TTS's ICL mode (#32438: CI's mmproj, `ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF` at
  `ca27d74`, predates it and `TtsIntegrationTest` holds the fallback; the generator's pair with the
  encoder continues a clip, `CApiQwen3TtsClone.ATranscriptContinuesTheReferenceSpeechWithTheTokenizersEncoder`; a reconverted mmproj carries the
  reference encoder as `a.gen.enc.*` tensors -- none in llama.cpp's format on 2026-11-17; moving the
  pair flips that test, which then has to assert that the transcript changes the audio); MiniMax
  Music 3 (#32435, `MiniMax-Music3-GGUF` 9.1 GB + 6.6 GB, licence "other") and Kokoro's `tts_dict`
  (#32397), YuE2-3B (#32369, 5.4 GB, CC-BY-NC-4.0) and Fish Audio S2 (#32330, `s2-pro-GGUF` 6.3 GB,
  licence "other") -- each covered by the generator (`CApiMusic3`, `CApiTtsDict`, `CApiYuE2`, `CApiFishCodec`) on
  random weights only; **VoxCPM2** (b12531, #32443; `CApiVoxCpm2` on a random pair): upstream's
  `docs/multimodal/tts.md` converts `openbmb/VoxCPM2` (2B) itself, ggml-org published no pair, and the
  third-party `*VoxCPM2-GGUF` repositories on Hugging Face were not checked against llama.cpp's
  format on 2026-11-19 -- a pair in CI's set would also exercise the real cloning path; and **Drama-3** (b12116 #31613): the smallest pair is 14.6 GB
  (`mradermacher/drama-3-GGUF`, research licence), so `TtsPipelineIntegrationTest` runs the contract
  on it by property only (the generator's random pair, `CApiFishCodec`, since 2026-12-07). Its rows, should a runner for it exist: `drama-3.Q2_K.gguf` sha256
  `10c87623811b8948806801c8263b3d896f3cd751067d14eeddf5ba6c6732fc75`, `drama-3.mmproj-Q8_0.gguf`
  sha256 `dc7fe995f67a68f375d86b8f0ad6fe2d8b4761210a73dca9bc49768761edcc2f`, both at commit
  `690a670e47fb6bdd3ff5683b9f7dca9338aad448`.
- **Kokoro has no generator**, decided against for now: `tools/mtmd/models/kokoro.cpp` fixes the
  predictor and text width at 512 (`KOKORO_N_HIDDEN`), 9 harmonics, an ISTFT of 20/5 and 300 samples
  per F0 step, so a random pair could not be small, and the host reads its LSTMs itself (about 120
  coupled tensors). The real pair covers the pipeline in CI.
- **The MoE cache on a real GPU**: `CApiMoeCache` runs the cache, its host tier (b13758, #33248), its warmup (b13563,
  #35301) and `--moe-cache-fit` on a loopback RPC server. What that device does not have is not reached: pinned host
  experts (b13024 #33698, b13042 #33612, b13068 #33966; an RPC device has no host buffer type) and direct I/O (it reads
  into such a buffer; only on macOS llama.cpp takes a CPU buffer instead), the large batches a GPU computes from host weights and which fill the tier (RPC offloads no such op),
  the layers moved into the compute buffer (too little of it is free in a small model), the tier fit picks when the
  experts do not fit in the RAM, and the Apple memory estimate of b13583 (#34961).
- **Hibiki has no generator** (b12619, #32491): Kyutai's full-duplex speech translation, a Moshi
  backbone (`moshi`) with a depformer over the Mimi codes and a Mimi encoder for the audio it listens
  to, served on `NativeServer`'s `/v1/realtime` only (its pipeline refuses a text prompt and a speaker
  reference, so `TextToSpeech` cannot drive it). What a generated pair would let a test hold: the
  duplex conversation through the attached server (the first audio opens a response that runs until
  it is cancelled), and `TextToSpeech` refusing the pair at load by name (done 2026-12-06, TODO S4, held
  by `TtsLoad.APipelineThatTakesNoTextIsRefusedAtLoad` over the type alone).
  The Pocket TTS generator already writes a Mimi decoder; the encoder, the depformer's acoustic delay
  of two frames and the backbone are new. No Hibiki conversion is in `models.csv`.
- **Parakeet has no generator** (b12628, #32722): llama.cpp fixed an out-of-bounds read in the
  relative-position scores of the Parakeet encoder (`tools/mtmd/models/parakeet.cpp`, two views over
  the scores merged into one with the diagonal stride), which nothing here exercises -- no Parakeet
  conversion is in `models.csv`, and the generator writes no FastConformer (subsampling convolutions,
  relative-position attention, the convolution module). A generated projector would let a test hold
  that the encoder's embeddings of a clip do not depend on what lies past its last frame.
- VibeVoice-ASR and higgs v3 STT have no model in `models.csv`; Nemotron 3.5 Transcribe (b12087),
  MageVL-Cowork (b12192), Qwen3-VL's video prompt format (b12098), Gemma 4's audio stream (b12237) and
  Inkling 2 (#32217) are reached through the existing multimodal paths and exercised by no test here.
- **`draft-dflash2` / `draft-lilicorr`** load on the random test model like `draft-simple`
  (`CApiEnumSweep`); what they draft with a real draft model of their architecture is unmeasured.
  The generator writes a DFlash2 draft (`write_tiny_inkling2_dspark_gguf(..., dflash2=true)`, since
  b12785; `CApiInkling2` drafts with it), no LiliCorr draft.
- **`OriginGuard`** has no browser test (the rules are tested over a socket), and unlike upstream it
  has no page of its own to let a cross-site navigation through.
- **The 8-bit float KV cache** (`CacheType.F8_E4M3`, #31922): memory and quality against `q8_0` on
  a real model, and any GPU backend, are unmeasured; the CPU path is tested on a generated model.

**Video input** (b12387, decoded by llama.cpp's ffmpeg or a host decoder)
- **No device run with a model.** `OnDeviceVideoDecoderTest` reads the clip on the CI emulator; no
  job has a vision model on a device, so "a video answered on a phone" is unmeasured -- as is the
  time `getFrameAtIndex` takes per frame on real hardware.
- **The soundtrack** (`read_audio` of the C decoder, for LFM3-Omni) is not in the Java interface.
- **The whole video is one `byte[]`** (base64 in the request, a copy for the decoder): fine for
  clips, not for long recordings.
- Not measured: the answer quality of a real video model (Qwen3-VL, LFM3) on a real clip; CI checks
  that the frames arrive, with SmolVLM.

**Not measured on a GPU or accelerator** (no runner has one): CUDA 13.5 on a GPU (built and cached:
the warm Linux job of run 43687582684 hit 2170 of 3141, 60 min against 100 cold); the bf16 Vulkan
operators (b12506, #32202); the OpenVINO changes (b12504, #32172; the module stays opt-in); HIP
stream-K tuning (b12496); the CUDA module's FP8 KV cache (#28413), flash-attention cases and BF16 MMVF
(b12289) and its SM103 kernels, few-row MMQ and NVFP4 prefill (b12387; decided 2026-11-14 not to
measure); the Vulkan flash attention for Intel; Vulkan with `VK_NV_cooperative_matrix2` (#31526); the
OpenCL module's decomposed flash attention on an Adreno GPU (#32046) and the CUDA change #32067;
the SYCL XMX (DPAS) code paths (b11980, #31125); the CUDA and HIP MMQ path re-quantizing IQ2_XS to
Q8_0 on load (b13548, #35243; IQ2_S since b13551, #35307), the simplified MMVQ launches (b13550, #35142), the OpenCL
Adreno kernels of b13554-b13556 (a residual add fused into the following RMS norm, #30184; Adreno 850 with an
unparsed compiler version, #30555; the 32-bit transpose when restoring Q4_0 weights, #35298) and the launch bounds of CUDA's RMS norm (b13547, #34667); the OpenCL kernels of b13557-b13562 (the gated delta net's chunked prefill and recurrent-cache fusions and Mamba2's `ssm_scan` row fold, #30183; int8 attention scores for 512-wide heads on an Adreno 850, #35324; the Q5 noshuffle GEMM's output offset, #35278; `MUL_MAT_ID` for the IQ expert types, #34622; the decode GEMV over the resident slots, #35326), the CUDA `mul_mat` path for K <= 8 (b13565, #35314), the CUDA module's internal host call on a driver below 13.1 (b13566, #35378: the MoE cache's host call took `cudaLaunchHostFunc_v2`, which needs a 13.1 driver, and aborted with a 13.0 driver next to the 13.5 runtime; it falls back to `cudaLaunchHostFunc` now), the Vulkan BF16 and misaligned-batch-stride matmul fixes (b13579, #35244) and `--split-mode tensor` across two GPUs with a zero-sized slice (b13568, #35367: the meta backend's `graph_optimize` forwarding and its delayed AllReduce; one device is reached by the Metal jobs' `CApiEnumSweep` row). The cache size `--moe-cache-fit` picks with a projector and `--fit off` (b13564, #35356: the projector's measured memory is its margin per device; on the CPU only the measure is checked, `CApiMoe.MoeCacheFitWithFitOffKeepsTheProjectorsMemoryAsItsMargin`), and the split host copies of a partly offloaded `jllama_imatrix` run named as b13584 names them (#34482). Not benchmarked: the NEON 4x4 `sgemm` tile on
aarch64 (CI builds and runs it); the OpenCL changes of b13590-b13596 (contiguous f32 LEAKY_RELU, #34465; the flash-attention programs in the on-disk program cache, #31484; the Q4_K scales' address space, #35252; the MoE dp4a kernels' host side for Q4_1, Q5_0, Q5_1 and Q5_K, #33640, effective only with Qualcomm's kernel library; Q4_0 and Q8_0 views through get_tensor and MUL_MAT, #35439 and #35441; the argsort pointer casts, #35477), the CUDA ssm_conv_state fusion along the tokens of a prompt batch (b13597, #34386), the Xe flash-attention prefill path of Vulkan on Intel Alchemist dGPUs (b13599, #34423), a fused op kept on a real accelerator device (b13602, #35519; held with an accelerator of the test's own, `CApiAccelDevice`), the CUDA dp4a MMQ path in the mma data layout (b13605, #35431) and the BF16 gated-delta-net decode fusions (b13607, #34787), Vulkan's multi_add fusion without RTE fp16 (b13604, #34494), and `--fit` / `--moe-cache-fit` measuring a DFlash, EAGLE-3 or Gemma 4 assistant draft with its target context and keeping the draft's ubatch (b13608, #35189; `--fit`'s measurement is held on a CPU host, what it places on a GPU is not measured), and that the macOS dylib no longer links MetalKit (b13598, #34287), which only `verify-native-deps.py` over the real artifact in the `package` job proves.

**Compatibility notes to carry into the release notes**
- **RPC protocol 12** (b13331, a `SUPPORTS_OP` of one op; 11 since b12931, 10 since b12387, 9 since b12217): `RpcServer` and
  a `--rpc` client must run the same version of this library.
- **`TextToSpeech` voice handling** changed for models with predefined voices (first voice by
  default, voice + speaker reference refused).
- **`HF_TOKEN` is sent to `huggingface.co` hosts only** (b12166 #31730): a mirror on another host
  that needs the token no longer receives it.
- **A refused load parameter's message** carries llama.cpp's reason after "Failed to parse model
  parameters: " (patch `0031`), and an unparseable chat template fails the load instead of ending
  the process.
- **A failed model load names the loader's reason** after "could not load model from given file
  path: " (`LlamaException`, the C API's `jllama_last_error()`), e.g. "llama_model_loader: failed to
  load model from <path>"; callers matching the message as a whole see the longer text.
- **FP8 E4M3 and NVFP4 weights need their `<matrix>.scale`** (b12818, #28898): a GGUF converted
  without them fails the load ("requires a weight scale ... re-convert the model").
- **An `RpcServer` and its `--rpc` clients run the same version**: since b12818 a matmul carries its
  weight scale, which an older server drops without an error (the RPC protocol did not change).
- **`chatWithTools` forces a call (`required`, a named tool) in its first round only**, and fine-tuning
  refuses a model with weight scales.

### Modular natives -- follow-ups

1. **Windows GPU modules on real hardware -- the tg128 of the CUDA module.** Device registration,
   the `device_id` dedup (CUDA wins), the iGPU, OpenCL and the README sentence on device names were
   measured on 2026-10-26 on the published 6.0.0 jars
   ([`docs/benchmarks/gpu-module-jars.md`](docs/benchmarks/gpu-module-jars.md), section 3). Still open:
   the tg128 of the CUDA module against the static build's 265.6 t/s (`GGML_CUDA_GRAPHS_DEFAULT` is
   repeated in the modular path, so the 88.8 of addendum 3 of
   `docs/handover/local-agent-report-b11538-windows.md` should be gone). That figure used another
   model, so it needs the same model, `llama-bench`-style, in both builds.
2. **CUDA for Windows arm64 (`cuda13-windows-aarch64`) -- upstream builds it, we do not.** Their
   `windows-cuda` job is a matrix over `x64` and `arm64`, the latter through
   `cmake/arm64-windows-msvc-cuda` plus the arm64 `cudart`/`cublas` redistributables. This project has
   `cuda13-windows-x86-64` only. The arm64 Windows toolchain already exists here (the `cpu` and
   `vulkan` jars for that platform), so the missing piece is the CUDA toolkit's arm64 components and
   the toolchain file. Niche hardware today (Windows-on-ARM with a discrete NVIDIA GPU), but it is a
   straight coverage gap against upstream rather than a judgement call, and the "support more rather
   than fewer" policy that governs the ROCm targets applies. **Not** a gap: Linux aarch64 CUDA
   (Jetson, Grace-Hopper) -- upstream does not build that either, so it would be new ground.

3. **A Vulkan module for Android** (`vulkan-android-aarch64`, upstream ships none either): `JNI_OnLoad`
   already tries `libggml-vulkan.so` by soname, so it is one more module-only dockcross job plus the
   natives-jar wiring and an AAR flavor -- if anyone asks.

### sccache — optional upstream follow-up

- **After the release:** propose support for `-Xclang -flto-visibility-public-std` in sccache
  (`src/compiler/clang.rs`, `PassThroughFlag`, with a test of CMake's full sequence). The Windows
  workaround in `llama/cmake/msvc-runtime-gnu-clang.cmake` already permits caching; see CLAUDE.md
  "sccache on every Windows Ninja job".

### RPC backend — follow-ups

- **Old Windows and COMM_INIT's retries** (`patches/0015`): the stoppable non-blocking connect waits
  through `WSAPoll`, which does not report a refused connect before Windows 10 2004 / Server 2022 (its
  documentation; not reproduced). A rank > 0 would wait for the stop there instead of retrying.
  Multi-node COMM_INIT on such a host only.

- **A server lost mid-inference still aborts the JVM.** A failed registration no longer aborts
  (upstream returns no device since b12283, and `0015` turns that into an error naming the server),
  and the device count of a gone server is 0 (`patches/0102`), but every other command
  (`RPC_STATUS_ASSERT` in the dispatcher's `work()`) still ends in `GGML_ABORT`, because the ggml
  backend interface has no error return for a lost device (`graph_compute` returns a status, but
  buffer `set/get_tensor` are `void`). A real fix is an upstream change: carry a failed-state flag
  through the dispatcher, fail the pending futures, and surface it as a `GGML_STATUS_FAILED` at the
  next `graph_compute`, which llama.cpp already turns into a decode error. File upstream first; do
  not carry it downstream.
- **Android RPC is untested on a device.** Bionic sockets build (upstream ships RPC in its Android
  release too), but the app needs `android.permission.INTERNET` even for loopback, which the AAR
  deliberately does not declare and the emulator fixture does not have. A loopback test on the
  emulator needs that permission in the fixture's manifest only.
- **RPC smoke on Windows.** `smoke-rpc.sh` runs in both Linux rows of the `smoke-natives` matrix
  (`linux-x86-64`, `linux-aarch64`; the step's `if: runner.os == 'Linux'`); the Windows rows need a
  PowerShell port of the script. The Java `RpcServerTest`/`RpcIntegrationTest` already run on every `test-java-*` job
  (Windows and macOS included), so this is about the published jars, not the code path.
- **Authentication / TLS.** Upstream has none; the documented answer is a trusted network or a
  tunnel. Only worth doing if it lands upstream.
- **RDMA transport** (`GGML_RPC_RDMA`) as its own classifier, since it needs `libibverbs` at runtime.
- **Several clients at once.** Upstream's server serves one connection at a time.
- **Edges of `0015`'s stoppable server, from the review of 2026-10-25 (none seen in CI).**
  `wait_socket()` waits with `WSAPoll`, which before Windows 10 2004 does not report a refused
  non-blocking connect, so a peer connect there waits for the stop instead of failing; checking
  `SO_ERROR` while the wait times out would close that. An `accept()` error other than "would block"
  ends the serve loop, as it does upstream (a retry on `ECONNABORTED`/`EMFILE` would keep it alive).
  `test_rpc_comm.cpp` takes the port of the COMM_INIT peer listener the client names from `free_port()`
  (bind to 0, close, reuse), which another process can take in between (every other test server starts
  on port 0 since X1-13); a bind failure there is a flaky test, not a defect. The first needs a Windows
  build to verify; all three belong into the upstream submission of `0015`.

### Atmosphere coding agent (`llama-atmosphere-agent/`) — follow-ups

- **Tool rounds across REPL turns ride as a note, not as `tool_calls` messages -- and that cannot
  change on this Atmosphere.** The earlier entry here asked to keep the full `ChatMessage` list
  (incl. `tool_calls`/`tool`) per turn; the recorded measurement used `atmosphere-ai` 4.0.72:
  `AbstractAgentRuntime.assembleMessages` rebuilds every history entry as
  `new ChatMessage(h.role(), h.content())` (checked in the bytecode), so the tool-call array and the
  tool-call id never leave the framework. What ships instead: `AgentSession.toolNote` carries each
  turn's calls and results (cut at 400 chars) in front of the next user message, pinned by
  `LocalAgentTest.aToolCallStaysInTheHistorySoTheNextTurnSeesItHappened`; the full placement
  argument is in `llama-atmosphere-agent/CLAUDE.md`, point 8. Reopen only with an Atmosphere
  release whose `assembleMessages` preserves tool calls (then a protocol-faithful replay is the
  better form, and the note goes).
- **In-stream engine errors are swallowed by Atmosphere** (pinned in
  `AtmosphereWireContractTest.midStreamEngineFailureCompletesSilentlyRatherThanErroring`): an SSE
  `data: {"error":…}` after HTTP 200 is ignored by `OpenAiCompatibleClient.processSSELine` (it reads
  only `choices[0]`). Worth an upstream PR to Atmosphere; until then the console shows an empty turn.
- **Spring Boot `@Agent` variant** (WebSocket/SSE UI via `atmosphere-ai-spring-boot-starter` and
  `LLM_BASE_URL`) is expected to work on the same runtime but is not CI-covered; a smoke that boots
  the starter against the scripted `OpenAiCompatServer` would close that.
- **Anthropic Messages surface.** The server also speaks `/v1/messages`; the Anthropic adapter
  (`org.atmosphere:atmosphere-anthropic`) was not tested against it.
- **Model recommendation table** for the agent (which local GGUFs actually complete an
  edit→build→test loop) — needs a GPU host, not CI.
- **A window that gets shorter leaves the prompt inside the pinned block.** Shrinking 20 rows to 14 puts
  the prompt on row 13 where 10 is right, inside the status band, where the block draws over it; `/cls`
  repairs it. `ScreenUseCasesTest.aWindowThatGetsSHORTERLeavesThePromptOnTheRowTheBlockLeavesForIt` is
  the `@Disabled` reproduction (`llama-atmosphere-agent/CLAUDE.md`, "The shrinking half stays open").
  The growing half is fixed by printing, which moves the cursor down; this half needs a move up that
  JLine's line reader tolerates (`cursor_address` inside `printAbove` was tried twice and stranded
  characters above the prompt), most likely a JLine change.
- **The JLine fixes the console needs are not upstream.** Seven changes to JLine's `LineReaderImpl`,
  `Status` and `Display`, each with a test in JLine's own style, built locally as `4.4.6-atmosphere`
  ([`docs/upstream-investigation-jline-status-windows-redraw.md`](docs/upstream-investigation-jline-status-windows-redraw.md);
  against the released 4.4.6, 26 of the agent's 233 tests failed). `ScreenUseCasesTest` runs only on a
  JLine with `Status.repaint()`, and 4.7.0, which the pom pins, has none (and no synchronized `Status`
  methods; read from its jar on 2026-12-18), so CI skips the class. Open: re-measure the set against
  4.7.0 (`-Datmosphere.screen.tests.runAnyway=true`), file it at jline/jline3 together with the defect
  the investigation left unfixed (a bar whose height changes while a line is edited loses the edit
  line), and update `llama-atmosphere-agent/CLAUDE.md`, which measures against 4.4.6. On each JLine
  bump, check for `Status.repaint()` and re-check the three `@Disabled` double-width-glyph cases.
- **The agent's own limitations** (`llama-atmosphere-agent/README.md`, "Limitations / next steps"):
  approval is per call, with no "always allow `git status`" rule per command prefix and no
  approve-with-edited-arguments (Atmosphere's `ApprovalResolution` supports it); no auto-compaction when
  the context fills up (`/compact` is manual); `/loop` cannot be interrupted in the middle of a step;
  `--web` serves one conversation to every tab; `--acp` offers neither `session/load` nor MCP servers
  from the editor and drops attached images and audio. Take them up on a user's request.

### OpenAI-compatible HTTP endpoint — open follow-ups (Java transport; deprioritized)

The `OpenAiCompatServer` surface itself is shipped (routes, protocol translations, integration
round-trips — see CLAUDE.md "Two server modes"). **Owner priority: the native-transport
`NativeServer` comes first; Java-transport-only items below are deliberately deprioritized.**

- **Streaming raw-completion remainder:** token-streaming Ollama `/api/generate` (translate
  `text_completion` chunks to NDJSON, mirroring the chat→Ollama translator) and Continue's native
  `POST /completion` route in the llama.cpp-native
  streaming shape (`{"content":…,"stop":…}` per chunk). Java-only server wiring.
- **Future *output* modalities (image) — design note, not yet actionable.** Speech is served
  (`/v1/audio/speech`, `/tts` over a `SpeechBackend`); what is left is proxying image generation to
  an external model. The Java transport's integration points are isolated (a new
  `OpenAiBackend.stream*` primitive + `OpenAiSseFormatter.*Chunk` per modality); keep chunk
  formatters modality-neutral.
- **Incremental tool-call streaming on the alternative surfaces.** Ollama/Anthropic/Responses emit each
  tool call whole at end-of-stream (`ToolCallDeltaAccumulator`); revisit only if a client needs
  incremental `input_json_delta` / `function_call_arguments.delta` fidelity.
- **Per-model FIM template registry** — only needed if `/v1/completions`-with-`suffix` FIM is exposed;
  `/infill` applies the model's FIM tokens server-side, so low value.
- **Multi-model registry (Java transport).** The native surface has this via router mode +
  `RouterClient`; the Java `OpenAiCompatServer` still advertises/serves a single model id.
- **Manual real-client validation.** Server-side round-trips exist for every surface; what remains is
  pointing the actual editor clients (Copilot Ollama provider / Custom Endpoint, Claude Code, a
  Responses client) at a running server, since round-trips confirm wire shapes but not each client's
  parser.

### LangChain4j adapters (`llama-langchain4j/`) — not mapped yet

- **`modelName()` is ignored, and the blocking `chatAsync` is not supported**
  (`llama-langchain4j/README.md`, "Not mapped yet"; CLAUDE.md calls the first an open follow-up). One
  model is bound per adapter, so a `ChatRequest` naming another model is answered by the bound one, and
  `JllamaChatModel.chatAsync` / `doChatAsync` keep langchain4j's default, which throws
  `AsyncNotSupportedException` (a future comes from the streaming adapter through
  `StreamingChatModelHelper.chatAsync`). Decide on a request: map them (refuse a model name other than
  the bound one; delegate `chatAsync` to the streaming adapter), or record them in the README as
  non-goals.

### License compliance gate (owner's decision)

The FSFE REUSE check is green on every run. FOSSA analyses the dependencies against the policy the
four Maven repositories share (`.fossa.yml`; rules and the version-specific decisions in
[the dependency license review](https://github.com/bernardladenthin/actions/blob/main/docs/dependency-license-review.md)), and its "License
Compliance" check reports open findings as review requests, not approvals. Which of them block a
release, and which get a documented component decision in FOSSA, is the owner's call.

### Upstream submissions -- not before the release (policy)

**Nothing is filed upstream before the release is out**, neither issues nor PRs; the drafts are not
written before that either. Everything below is the inventory for that day, so it is not rediscovered.

#### The four issues to file, prepared

These are the ones with **no patch to offer** -- a measurement and a question. The work left on each is
writing it; the evidence exists and is linked. File them as **separate issues**, since they touch
different subsystems and a combined report gets triaged as one.

| # | title to use | the evidence to paste | the question for the maintainers |
|---|---|---|---|
| 1 | `ggml_backend_load_best picks the richest CPU module, not the fastest` | the three tables in [`docs/benchmarks/cpu-backend-modules.md`](docs/benchmarks/cpu-backend-modules.md): on Granite Rapids the pick gives up 10-11% of token generation, on Graviton 4 **27% of prompt processing** as well | scoring is by feature level by construction. Is a throughput-aware choice wanted at all, or should a consumer be able to override the pick? There is no downstream lever today -- `net.ladenthin.llama.backend` cannot select a *CPU* module |
| 2 | `ggml-rpc: a server lost mid-inference aborts the process` | `patches/0015`'s header plus the RPC section of `CLAUDE.md`: registration was made non-aborting downstream, every path *after* registration still ends in `GGML_ABORT` | the ggml backend interface has no error return for a device that went away. Is adding one in scope, or is aborting the intended contract for a lost device? This is the blocker for using RPC from a long-lived host process |
| 3 | `windows-rocm: 83,362 compiler warnings, against 9 on linux-rocm` | the table below in this section (714,345 log lines against 2,455; the per-class counts; all of them in `ggml/src/ggml-cuda/*.cu`) | the cause is the language, not the arch count: HIP sources are compiled as plain C++ on Windows (`CXX_IS_HIPCC` on `WIN32`) and as HIP on Linux. Fix the warnings, or the C++-on-Windows choice? Their own `windows-rocm` job pays the identical cost |
| 4 | `server: /v1/completions no longer refuses suffix, best_of and echo since #17216` | `oaicompat_completion_params_parse` (`tools/server/server-common.cpp`) refuses OpenAI's `suffix`, `best_of` other than 1 and `echo` true; the route stopped calling it at b7090 (#17216) and ignores them, while embedders that call the parser (this project's C API, `CApiServerRoutes.TheOaiCompletionRefusesTheFieldsTheServerRouteIgnores`) refuse them | was dropping the validation intended, and if so, should the parser drop it too? (TODO CT3) |

#### Submission rules and remaining patches

**Two rules for the day.** State the measurement and ask the question; do not propose the fix for 1-2,
because each is a design decision in code this project does not own. And say plainly what was done
downstream instead (the opt-in, the non-aborting registration, the `-w` on `ggml-hip`), so a
maintainer can see what a merged change would let this project delete.

`docs/patches.md` lists the patches carried today, with the llama.cpp issues that report the same problem; the list below names the ones
reviewed for submission. Each accepted upstream change deletes a patch from the
bump checklist once the pin is bumped past it.

- **Submittable as they are** (self-contained, no jllama specifics): `0002` (preserve the caller's load-progress callback), `0006` (embeddable
  `llama_server`), `0007` (`llama_server_attach`), `0008` (`llama_server_set_worker_command`), `0014` (`common_log_set_callback`), `0015`
  (stoppable server, `ggml_backend_rpc_server_port`, a failed registration reported as an error,
  transport fixes), `0017` (x86 prefetch helper),
  `0020` (validate leaf allocations before
  reusing a graph allocation), `0021` (a slot file carries the LoRA config its state was computed with; its earlier halves
  went upstream as #30367 at b12416 and #32434 at b12498), `0022` (batch an expert's tokens
  through gemm in the repack `MUL_MAT_ID` and hand its work out dynamically -- submitted **without**
  its switch, which exists for measurements here; the evidence is
  `docs/benchmarks/moe-mxfp4-cpu-alderlake.md`), `0023` (IBM Z: drop the duplicate `<vecintrin.h>`
  include that breaks clang, and a scalar `z13` variant below upstream's `z15` -- two questions,
  since upstream documents GCC for s390x and may prefer its own baseline name), `0024`-`0030` (the
  file and environment sites that read a narrow path in the active code page on Windows, as one
  submission: the embedding-host half of #31329), `0031` (`common_params_parse` answers false with
  its reason instead of `exit(1)`).
- **Permanent:** `0003` carries upstream PR #22393, which upstream closed without merging.
- **An upstream-only defect worth an issue on that day, no patch here:** a lost RPC server
  mid-inference still aborts the process (the ggml backend interface has no error return for a lost
  device; under "RPC backend" above). The separate sccache flag proposal is
  listed under "sccache — optional upstream follow-up"; the local workaround already
  permits plain-clang Windows caching.
- **Measured 2026-10-11 and again 2026-10-12: the Windows HIP build produces 83,362
  compiler warnings, and the Linux one produces 9.** The full measurement came from run
  38172107721, where the Windows ROCm job's log was
  **714,345 lines with 83,362 warning messages** against **2,455 lines and 9 warnings** in the Linux
  ROCm job -- the same upstream sources, the same TheRock clang, the same 23 GPU targets. It is
  **60x larger than the next biggest job of that run** and carries **98.5%** of all the warnings its
  Windows jobs emit:

  | job | log lines | warnings |
  |---|---:|---:|
  | **Windows ROCm/HIP** | **714,345** | **83,362** |
  | Windows SYCL | 11,981 | 724 |
  | Windows CPU (clang) | 2,627 | 407 |
  | Linux CUDA | 3,266 | 9 |
  | Linux ROCm/HIP | 2,455 | 9 |
  | C++ Tests Windows | 1,655 | 66 |
  | Windows arm64 | 1,499 | 24 |
  | Windows CUDA | 1,068 | 0 |

  The cause is **the language, not the arch count**: upstream compiles the HIP sources as plain C++
  on Windows (`CXX_IS_HIPCC` on `WIN32`) and as the HIP language on Linux, and clang's C++ frontend
  reports what the HIP one does not -- `-Wsign-compare` 29,673 times, `-Wnested-anon-types` 17,964,
  `-Wmissing-noreturn` 16,378, then unused variables, missing braces, unused parameters, cast-qual
  and unreachable breaks. **Every one is in `ggml/src/ggml-cuda/*.cu`**, upstream's own code: not a
  line of ours. Mitigated downstream with `-w` on the `ggml-hip` target, Windows only, which
  subsumes the dllimport suppression; the Linux job keeps every warning, so the information stays
  where it is legible. **Worth an upstream issue with this table** -- the fix is theirs (either the
  warnings or the C++-on-Windows choice), and their own `windows-rocm` job pays the same cost.

- **Measured 2026-10-11: `ggml_backend_load_best` picks a slower CPU module than one it
  rejects.** On a Graviton 4 it selects `armv8.6_2` (198.0 t/s pp512) while `armv8.2_2` reaches
  **271.4** on the same machine and model -- the SVE/SVE2/i8mm paths losing to plain DOTPROD+FP16 --
  with generation inside the noise. The scoring function ranks by feature *level*, not by measured
  throughput, so it is by construction rather than a bug, but it costs 37 % of prompt processing on
  the hardware AWS rents most cheaply, and it is invisible to anyone who only runs the module their
  own CPU picks. Worth an issue with the table from `docs/local-test-plan.md`; **no patch here** --
  overriding upstream's scoring downstream would be a maintenance burden with no end.

- **Measured 2026-10-19 (F187): `--lora-scaled` / `--control-vector-scaled` cannot name an
  absolute Windows path.** `common/arg.cpp` splits each `FNAME:SCALE` item with `string_split(item, ':')`
  and demands exactly two parts, so `X:\models\a.gguf:1.0` is rejected as three. Measured against the
  real parser in `BUGHUNT-MEASUREMENTS.md` M6 (of four argv forms only a relative path and plain
  `--lora` were accepted). `patches/0045` splits at the **last** colon since 2026-11-22 (found again by
  CI: the C API's control-vector test failed on Windows arm64 with a temp path), and `ModelParameters`
  writes such a path instead of refusing it; still small enough for an upstream PR, so draft it then.

- **From the branch review of 2026-10-20 (F221): upstream's Anthropic answer names a matched stop
  word in `stop_sequence` but says `stop_reason` `end_turn`**, where the Messages API specifies
  `stop_reason` `stop_sequence`. The fix is one line in each of the two `to_json_anthropic*` functions
  of `tools/server/server-task.cpp` plus an assertion in `test_compat_anthropic.py`; downstream
  `AnthropicApiSupport` corrects it meanwhile. Small enough for a PR, so draft it then.

- **A structural follow-up to upstream #30270** (F16C on AVX2 CPUs; measured 2026-10-12 against b11574's
  header, [`docs/benchmarks/upstream-f16c-30270.md`](docs/benchmarks/upstream-f16c-30270.md)): in
  `ggml/src/ggml-cpu/simd-mappings.h` the two `GGML_CPU_FP16_TO_FP32` lines sit 88 lines below the
  `__F16C__` branch they complete, so a reordering of the file falls back to the lookup table without a
  word. Move them into the branch and add the `#error` guard that page proves red without the fix and
  green with it. No patch here; check first whether upstream changed the header since. Small enough for
  a PR, so draft it then.

Dropped-patch decisions, including `0012`, `0016` and `0019`, live in
[docs/history/dropped-llama-patches.md](docs/history/dropped-llama-patches.md).

### llama.cpp upstream feature exposure (queued, deferred by policy)

Add typed API surface only after a real user request. Raw native-server argv already reaches
upstream options; absence of a Java builder method alone does not make a release blocker.

- **JSONL logging:** decide whether the process-wide upstream logger or Java's `args.LogFormat`
  owns the format before exposing `--log-jsonl` / `--no-log-jsonl`; the callback sink is shared.
- **Request keys of upstream's schema with no `RequestField`** (compared at b12521; everything else
  has a builder method): `grammar_lazy` + `grammar_triggers` (the lazy grammar the chat templates
  arm for tool calls; a typed trigger API would need the trigger types), `echo` (continued assistant
  message in the output), `n_cmpl` (several completions: the engine refuses them, one request each),
  `reasoning_control` (see below), `return_progress` (prompt-progress chunks, which the streaming
  iterators would have to skip or surface), and the TTS fields `speed` / `loudness` / `cfg_scale` /
  `flow_steps`, which `TextToSpeech` carries. Expose on demand.
- **`--spec-synth-len` / `--spec-synth-rates`: deliberately not exposed.** They synthesize fake
  acceptance probabilities for upstream benchmarks. Keep them out of application builder API;
  they remain reachable through raw `NativeServer` argv.
- **Runtime reasoning control:** `InferenceParameters.setReasoningControl(boolean)` and a
  corresponding `LlamaModel.endReasoning(...)` action must land together. The flag only arms the
  sampler; the action needs access to the running slot/task. The existing reasoning budget/tag
  fields do not implement this runtime control (F252).
- **Output-slot allocation:** `common_params::n_outputs_max` (`llama_context_params::n_outputs_max`)
  has no command-line option upstream, so a `ModelParameters` setter would need a project
  pseudo-flag the engine applies; only when a consumer needs the memory limit.

### ROCm Windows — real Radeon runtime verification

The ROCm Windows build uses HIP's clang as a plain C++ compiler, so it takes the hybrid CRT path
(`-fms-runtime-lib=static` plus `/nodefaultlib:libucrt.lib`). Linking succeeds; runtime behaviour
still needs measurement across the `/MT`/`/MD` library boundary, because **ROCm's device libraries
may use the dynamic CRT**. The same class of boundary is why CMake treats SYCL/OpenVINO separately.

The job has been **green** since, so the link holds. What is unmeasured is the **runtime** behaviour
of the resulting module on an actual Radeon GPU -- and that cannot be rented (see the rented-hardware
plan), because the only AMD-GPU instance class has been withdrawn and never officially supported
ROCm anyway. So this needs a real Radeon machine, or a deliberate decision to ship it on the strength
of a green link plus `verify-native-deps.py`'s dependency allowlist. Do not quietly treat "the job is
green" as the measurement.

And the DLL the module gets: `ggml-hip.dll` imports `amdhip64_7.dll`, and an Adrenalin driver has one of its own in
`System32`, which Windows searches before `PATH` (upstream issue 26929; its release puts `amdhip64_7.dll`,
`rocm_kpack.dll` and `amd_comgr.dll` of ROCm 10 next to its executables). The README says to put them next to
`java.exe`. On a Radeon machine, measure that, and whether `LlamaLoader` should load the three by full path from
`HIP_PATH\bin` before the module, as it does with the files of `jllama-extras.txt`.

### Linux s390x -- open

The glibc floor 2.28 (clang-18 against the pypa `manylinux_2_28_s390x` sysroot) and the IBM Z CPU
modules `z13` / `z15` / `z16` are done, measured on real IBM Z (cfarm191, z16) and documented in
CLAUDE.md, "Linux s390x".

- [ ] **z17 (`-march=arch15`)** is skipped: clang 18 rejects the flag (clang 19 on cfarm191 too), and
      ggml's configure drops the variant silently. Re-check when the toolchain's clang moves, and
      measure on a z17 if the farm gets one. Upstream builds `-march=arch15` since b11968 (its zDNN
      release job) with GCC 15.1 / binutils 2.44 on native Ubuntu 26.04 s390x runners (#31317);
      which clang accepts the flag is still to check.
- **Ruled out:** `ubuntu-22.04` as the runner (glibc 2.35 still misses RHEL 8/9, and its cross GCC 11
  cannot build llama.cpp, which needs GCC >= 12). `-static-libstdc++` alone is ruled out too: it
  fixes GLIBCXX but not GLIBC.

### Hardware and test-fixture coverage

- **Real arm64 Android / Adreno OpenCL device:** run the AAR + Kotlin facade and LLM Service app
  on-device. The x86_64 emulator and app UI jobs already run in CI.
- **Kolibri-1 through upstream's implementation:** the real 78B model ran on the CPU in both community
  GGUF dialects while `patches/0016` carried the architecture; since the patch was dropped (upstream added
  Kolibri-1 at b11709), no real Kolibri-1 file has been loaded through upstream's loader and graph here, and
  that loader refuses the Hob-forge dialect (README, "Kolibri-1"). Open: a GGUF converted by upstream's
  converter (b11709 or later), loaded through the current library, one short generation in German on the
  CPU, then a partial GPU offload (`-ngl` well below the layer count). `test_kolibri1.cpp` holds the graph
  to Aleph Alpha's reference meanwhile ([`docs/local-test-plan.md`](docs/local-test-plan.md), Part D).
- **Windows module measurements:** see "Modular natives -- follow-ups"; the remaining Intel
  GPU/NPU and Linux SME measurements are in "What still has to be measured".
- **Interactive agent:** real console/terminal behaviour needs a person at a terminal; model-backed
  headless integration coverage does not replace that check.
- **Test gaps the review of 2026-11-19 named and that no hermetic test reaches yet** (the others got
  tests in the same round; lfm3-d1 decision packing has one since 2026-12-08,
  `CApiSystemOne.AnLfm3D1SetKeepsItsQuestionsApartInTheMask`; video beyond the llava projector since 2026-12-08:
  LFM3-Omni's soundtrack through `jllama_video_decoder.read_audio` and the LFM3-Omni video template, `CApiLfm3Omni`,
  over a generated lfm3vl encoder; the LFM3 video template of a projector without the audio encoder,
  `CApiLfm3Omni.AVisionOnlyProjectorTakesTheLfm3VideoTemplateAndNoSoundtrack` (red with the template branch
  returning the generic one); Qwen3-VL's video template, `CApiQwen3VlVideo`). Not covered: the 768-frame clamp of
  the LFM3 template against LFM3-Omni's 384 (a video longer than 192 s at two frames a second, beyond what the
  context of a generated model holds). The PIT gate leaves
  the `server` package out, and five classes of `json`: `ChatStreamChunkParser`, `ToolCallDeltaAccumulator`,
  `EmbeddingResponseParser`, `LoraAdapterResponseParser` and `RouterModelsResponseParser` (`llama/pom.xml`).
- **The Fish DAC's state between its 64-frame pieces is untested** (the review of 2026-12-08, finding 10):
  `CApiFishCodec.TheCodecDecodesSixtyFourFramesAtATime` holds that the first 64 frames of a 70-frame synthesis
  are those of a 64-frame one and that the generation goes on after the boundary; a decoder that started the
  second piece from a fresh state (`list_c2w_state_slots`, `tools/mtmd/models/drama3-gen.cpp`) passes both. A
  guard needs the codes decoded twice -- as the pipeline does, and with the state slots zeroed before the second
  piece -- through `mtmd_helper::gen_audio` directly, as `CApiVoxCpm2Clone` drives its pipeline, and the frames
  after the boundary must differ between the two and the stateful ones equal what the C API returns.

## Open — cross-cutting (slice for this repo)

- **jqwik pin policy** — see [`../workspace/policies/jqwik-prompt-injection.md`](../workspace/policies/jqwik-prompt-injection.md). `jqwik.version ≤ 1.9.3` is mandatory.

- **`@VisibleForTesting` audit.** No usages currently. Walk the production tree for package-private/protected methods or fields that exist purely so tests can reach them, and either annotate (`com.google.common.annotations.VisibleForTesting`) or move into the test source tree.

- **Null-safety refinement.** Review remaining public API surfaces for places where `@Nullable` is more precise than the `@NullMarked` default, respecting the existing `Optional<T>` policy and strict JSpecify/NullAway checks.

- **Review the project-wide `OPM_OVERLY_PERMISSIVE_METHOD` suppression in
  `llama/spotbugs-exclude.xml`.** The package layers now exist. Recheck the findings against the
  current public API before removing the suppression; align with BitcoinAddressFinder and the
  workspace's "OPM scope-tightening" policy. The former "single-root package" premise is stale.

- **Additional ArchUnit rules to consider:** further per-module import restrictions and public-API constraints if useful. Existing layer, Jackson-import and non-final-public-field rules already cover those cases.

- **Cross-repo code-quality TODOs** — see [`../workspace/policies/code-quality-todos.md`](../workspace/policies/code-quality-todos.md) for the canonical `@VisibleForTesting` design-fit review, package hierarchy review, and class/method naming review. This repo has no `@VisibleForTesting` usages today; package and naming reviews remain open.

- **Widen the PIT gate.** `llama/pom.xml` gates `value.*`, `exception.*`, `args.*`, six `json` classes and `parameters.JsonParameters` at `mutationThreshold` 100. Not gated: the other `json` classes (`ChatStreamChunkParser`, `EmbeddingResponseParser`, `LoraAdapterResponseParser`, `RouterModelsResponseParser`, `ToolCallDeltaAccumulator`) and the pure helpers of the `server` package (`OaiRerankSupport`, `OriginGuard`, `MultipartFormData`, `OpenAiRequestMapper`, `OpenAiSseFormatter`, the protocol translators). Add them one at a time, each once its mutants are killed; the one-line builder setters of `parameters` stay off on purpose.

## GPU backends on rented hardware

Use [docs/rented-hardware-test-plan.md](docs/rented-hardware-test-plan.md) and
[the EC2 harness](docs/benchmarks/ec2-harness.md) for new probes. Recheck current region capacity,
GPU vCPU quotas and prices before launching; the old quota-0 failure predates successful T4
measurements and is not evidence that GPU testing is currently blocked.

| remaining target | hardware needed |
|---|---|
| Windows CUDA/Vulkan/OpenCL coexistence and throughput | real Windows GPU host (RTX 3070 + AMD iGPU target in the local handover) |
| ROCm runtime, including Windows CRT behaviour | actual supported Radeon/Instinct GPU; the retired AWS g4ad is not evidence for current ROCm support |
| OpenVINO GPU/NPU and SYCL GPU execution | suitable Intel GPU/NPU host; CPU fallback does not prove GPU execution |
| `armv9.2_1` / `armv9.2_2` CPU modules | Linux aarch64 with SME; Graviton 4 lacks it, and macOS's static Metal library does not exercise these modules |

## Other open verification and maintenance

- **UndefinedBehaviorSanitizer's alignment check is off** (`-fno-sanitize=alignment` in
  `test-cpp-linux-x86_64-asan`): ggml reads its quantized blocks through wider pointers at 2-byte offsets,
  which x86 allows. The reports were never counted, nor judged for the other targets that ship (aarch64,
  s390x, Windows arm64). Open: run the suite once with the alignment check on, in recover mode, count and
  classify the reports, then decide between a patch and a recorded exception (the rest of ME4).
- **WER minidumps are switched on but unproven.** #506 makes the Windows test step set
  `Disabled=0` / `DontShowUI=1` under both WER keys next to the `LocalDumps\java.exe` entry
  (`DumpType` 2), because the AMX heap corruption left no dump behind. No Windows crash has happened
  since, so nothing shows that a `.dmp` now lands in the failure artifact. Prove it once rather
  than wait: a throwaway step that crashes a `java.exe` on purpose (an access violation through
  `sun.misc.Unsafe`, or `jshell` writing to address 0) on a branch run, then look for the dump in
  the artifact -- and if none appears, replace the WER route with `procdump -ma -e` around the
  surefire run.
- **Maven plugin policy:** the default release lifecycle plugins (`clean`, `resources`,
  `install`, `deploy`, `compiler`, `jar`) are pinned in this reactor. Still open across the four
  repositories: an explicit `site` version where that lifecycle is used and an enforcer
  `requirePluginVersions` rule, initially warnings-only while aligning the repositories.
- **Maven Central answers 429 to the jobs that build the core.** In Publish run 49175423371 (e9f46ec, 2026-12-14)
  three jobs (llama-kotlin, both llama-atmosphere-agent jobs) failed in the `build-core` step resolving
  `com.fasterxml.jackson:jackson-bom:pom:2.23.0` (HTTP 429), and passed on the rerun; in the next run, 49203712236
  (09455c7), llama-kotlin failed the same way and the model-backed llama-langchain4j job got a 404 ("Could not find
  artifact") for the same BOM, which Central serves. ad057fa had already removed three needless `mvn compile` steps
  for the same reason. Every job but one starts with an empty local repository (only one `setup-java` step has
  `cache: maven`), so a run of some 80 jobs resolves the build's plugins and dependencies from Central dozens of
  times. **Since 2026-12-14 the `build-core` action builds again** when the build failed on a transfer (the log
  names status 429 or 5xx, "Too Many Requests", "Could not transfer artifact" or "Non-resolvable import POM"),
  after 30, 60 and 120 s and with `-U` from the second attempt on, so a missing artifact the resolver recorded is
  asked for again; any other failure fails at once (checked with a stand-in `mvn` in each case: success, a compile
  error, a 429 that stays, a 429 once, a 404 twice). **It is not enough**: in run 49234492031 (935940e) the retry
  fired in the LLM Service app job and all four builds (07:32 to 07:37) got 429, and `Java Tests Ubuntu Latest
  x86_64` failed in its own first `mvn` call in all three attempts of that run (the third run of it with a 429 on
  the same BOM). What was measured on 2026-12-14: Central is served by Cloudflare now (`server: cloudflare`), and
  from this sandbox a quarter to two fifths of plain `curl` requests for any path (the BOM, slf4j-api, junit-bom)
  were answered 429, while Maven 3.9.11 resolved the same BOMs into an empty local repository twelve times without
  one; Maven's resolver (1.9.24) already retries a 429 three times (`aether.connector.http.retryHandler.serviceUnavailable`
  is `429,503` by default, interval 5 s), so on a runner whose address is throttled for minutes more resolver
  attempts do not help either. Every failing job ran on `ubuntu-latest` (the ubuntu-26.04 image), which most jobs
  use, so that tells nothing. Still open, and a decision of the owner: a Maven repository cache for the jobs
  (`setup-java` `cache: maven`, not on a `v*` tag, so that no release build takes an artifact from the cache, as
  for sccache) -- with the hazard that a cached "not found" (`*.lastUpdated`, the 404 above) makes every job that
  restores it fail until the update interval passes, so the cache would have to be saved without those files or
  the builds run with `-U`; or a mirror of Central for CI (Google's), which changes where the build's artifacts
  come from and is a supply-chain decision. Until then a rerun of the failed jobs passes.
- **macOS jobs cancelled without a runner.** In run 49234492031 (2026-12-14) the macOS 26 and macOS 15 build jobs,
  and on the rerun one macOS build and one macOS Java test job, were cancelled exactly 15 minutes after they were
  queued, with no runner assigned (`runner_name` empty, no step run); a later rerun of the same job got one. Nothing
  in the workflow sets a 15-minute limit on waiting; it reads like GitHub's macOS capacity, as in
  snapshot dispatches 40367798517 and 40699518595 (2026-10-26 and 2026-10-28), which also failed on cancelled
  macOS arm64 build jobs. Open: whether the runner pool or a policy of the account cancels them.
- **SonarCloud's findings on `main`** (read through its API on 2026-12-14; its last analysis of `main` is b177dfa
  of 2026-12-05): no security finding and no security hotspot, 744 maintainability findings and 7 reliability
  findings. The five S8786 (super-linear backtracking) are fixed on the branch of PR 642: the whitespace check of
  `NativeServer.setWorkerCommand` went with N8, and `TestConstantsTest` and the two router tests no longer match
  with overlapping quantifiers (the router tests' skip for a classpath with spaces went too, since the worker
  command carries one since N8). S2095 `BatchDispatch.java:126` and S2142 `BatchDispatch.java:146` are false
  positives -- the executor is shut down in `finally`, and the interrupt is restored once every result is in --
  and stay open in SonarCloud until someone with a login marks them. The "1 new issue" reported on #486 cannot be
  identified any more: SonarCloud keeps the analyses of the newest pull requests only (#617 is the oldest).
- **REUSE attribution review:** check the remaining Java/documentation attribution to the original
  fork author with `git blame`, file by file. Attribution is not removed without an explicit owner
  decision. The generated dockcross wrappers already carry dockcross's own copyright attribution.
- **The README's gpt-oss-20b `NativeServer` example runs on the CPU with a quantized KV cache** (`-ngl 0`,
  `-ctk q8_0 -ctv q8_0`; README, "Native server with the built-in WebUI"). On the `alderlake` module
  that cache cuts prompt processing at an 8k context to a quarter (30.76 -> 7.45 t/s): ggml's fast
  flash-attention paths need an F16/F32 cache with K and V of one type
  ([`docs/benchmarks/moe-mxfp4-cpu-alderlake.md`](docs/benchmarks/moe-mxfp4-cpu-alderlake.md), next step
  3). Owner's call: keep the flags, for a reason that page does not see, or drop them from the example.
