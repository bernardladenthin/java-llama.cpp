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

- [ ] **The snapshot path of bernardladenthin/actions, read in dispatch
      [40227501358](https://github.com/bernardladenthin/java-llama.cpp/actions/runs/40227501358)**
      (`081457f0`, b11887, actions v1.0.1, `publish_to_central`): every build, test and smoke job
      green, and so is the gate `Prepare and verify signed snapshot artifacts` -- the
      `_remote.repositories` fix of v1.0.1 holds, the Android AARs' timestamped Gradle names map
      back -- and `attest-snapshot`. Two consumers failed, neither on the release path:
      - `github-snapshot`: uploaded the assets, then `PATCH git/refs/tags/snapshot` with the workflow
        token was refused (`Resource not accessible by integration`, 403), so the `snapshot` tag and
        notes still name `53f307ac` (May) and nothing was pruned. Presumably the workflow token may
        not move a ref across commits that change `.github/workflows/` (12 files between the two);
        not verified. actions v1.0.3 (and later; v1.1.0 is pinned) deletes and re-creates the tag on that 403 and points
        the release at it; whether GitHub accepts that shows only a snapshot dispatch that gets that far:
        [40367798517](https://github.com/bernardladenthin/java-llama.cpp/actions/runs/40367798517)
        (`efc279c8`, 2026-10-26) and
        [40699518595](https://github.com/bernardladenthin/java-llama.cpp/actions/runs/40699518595)
        (`c8de6e7a`, 2026-10-28) both failed on cancelled macOS arm64 build jobs (runner capacity), so
        the snapshot jobs were skipped and the tag is still `53f307ac`. Done when a dispatch's
        `github-snapshot` has moved the `snapshot` tag to its commit and `central-snapshot` has passed
        `superseded()` without a 502.
        `github-release` does not move a tag (the owner's `v6.0.0` exists already).
      - `central-snapshot`: `superseded()` died on a GitHub API `502` listing the jobs of an older
        run, in the re-run too: with 100 per page GitHub fails that listing for large runs, with 50
        it answered every try. actions v1.0.3 (and later) lists 50 per page and repeats GitHub reads on
        5xx. `central-release` does not call it.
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

## What still has to be measured

Kept as a list because each entry names the machine it needs -- the harness is
[`docs/benchmarks/ec2-harness.md`](docs/benchmarks/ec2-harness.md) and a run is cents:

| what | needs | why it cannot wait for CI |
|---|---|---|
| **OpenVINO on an Intel GPU/NPU** | suitable Intel device, unavailable to these sessions | the 21.7x/336x figures are CPU-plugin fallback only; they do not prove GPU/NPU execution |
| the two **SME** aarch64 modules | Linux aarch64 with SME, absent from current CI/cloud machines | macOS's static Metal library does not exercise these modules |
| **gpt-oss-20b on both MoE paths of `llama/patches/0022`**, on the **Core Ultra 7 165U** (`-t 6/8/10`) | the laptop; switch with `LlamaModel.setCpuMoeBatched` or `GGML_CPU_REPACK_MMID_BATCHED=0` ([`docs/benchmarks/moe-mxfp4-cpu-alderlake.md`](docs/benchmarks/moe-mxfp4-cpu-alderlake.md)) | upstream's static work split meets real P-, E- and LP-E-cores only there; the sandbox could emulate one slow core for prompt processing (−49 % upstream's path, −24 % batched) but not for generation |
| **`llama/patches/0022` with real weights on the CPU families still missing** -- done on Zen 3 (AVX2, `haswell`), a Neoverse-N1 (dotprod, `armv8.2_2`) and an IBM z16 (VXE, `z16`), with gpt-oss-20b, Qwen3-30B-A3B Q4_K_M and OLMoE Q4_0 ([`docs/benchmarks/moe-repack-real-weights.md`](docs/benchmarks/moe-repack-real-weights.md): +13 % to +66 % prompt processing, generation unchanged, KLD 0 for MXFP4/Q4_0); the same `llama-bench` + `llama-perplexity --kl-divergence` pair, both switch positions, on the rest | x86-64 with AVX-512/AMX and Zen 4 (EC2 or Vultr, paid: the `sapphirerapids` and `zen4` modules); aarch64 with i8mm/SVE (Graviton 3/4, paid: the `q4_K_8x8` / `q4_0_4x8` kernels) | each module calls other gemm kernels; the N1 run found a defect (Q4_K −18 % at 32 threads, fixed) that x86 did not show. The C++ guard (`test_moe_repack`) still skips on Windows arm64 and s390x, where nothing is repacked in the test build |
| [`docs/local-test-plan.md`](docs/local-test-plan.md) parts A–D on the **Core Ultra 7 165U** | the laptop the Windows guide (#575) is written for | part A -- which CPU module ggml picks there and what it gains -- is what CI cannot measure; the only report so far is the Zen 3 one (`docs/handover/local-agent-report-b11538-windows.md`). One result file per machine, unmeasured values marked as such |

## Review round of 2026-11-29 (37 agents, b12843) -- being worked off

Findings of 37 review agents, each on one module or perspective (read-only, measured where marked).
They are entered here first and worked off from here: `[ ]` open, `[x]` fixed (with a test that is red
without the fix, and a CHANGELOG entry), `[-]` declined or recorded elsewhere, with the reason. A fixed
item leaves this section once the round is committed. Duplicates across agents point at the first ID.

#### Q -- Quantizer + imatrix (agent 16)

- [x] **Q1** bug severe: quantize with input==output -> SIGBUS (mmap'd input truncated by ofstream), input destroyed; also output == path of a loaded model. Refuse std::filesystem::equivalent (upstream quantize.cpp:905); write <out>.tmp + rename. jllama_engine.cpp:2124-2195. Measured.
- [x] **Q2** bug: refusal inside llama-quant's tensor loop (requantize w/o opt-in, imatrix of another model, missing imatrix tensor) leaves half-written GGUF; also imatrix compute/save_legacy write in place. Temp+rename, remove on failure. Measured (c.gguf 49312 bytes, zeros).
- [x] **Q3** bug: quantize failure message only "failed with code 1"; capture llama-quant's "failed to quantize: ..." line like load_error_scope. Measured.
- [x] **Q4** bug: imatrix merge drops .in_sum/.stats (activations) which the b12669 target search reads; upstream merge keeps them. imatrix_engine.cpp:42-45,204-216,404-437. Read. **Done 2026-12-06:** `jllama_imatrix` writes the activation sums (`.in_sum`) next to their squares, and a merge adds them up while every input carries them and drops them when one does not (the legacy format), as llama-imatrix does; the quantizer's target search gets them (`CApiImatrix.AComputedMatrixCarriesTheActivationSumsAMergeAddsAndTheTargetSearchReads`: no `.in_sum` and no " - N activations" line of llama-quant before). Not ported: the per-tensor statistics (`.stats`), which llama-imatrix derives from the sums when it writes and the target search reads when they are there.
- [x] **Q5** doc: TODO.md:299-300 and imatrix_engine.cpp:5-8 call .in_sum "statistics only"; comment says merge/legacy left out though implemented. **Done 2026-12-06** with Q4: the header comment of `imatrix_engine.cpp` and the "Deliberately left out" entry name only `.stats` and the perplexity report now.
- [x] **Q7** bug low: jllama_imatrix output == model path or text path overwrites it. Refuse equivalent. Measured.
- [x] **Q8** bug: imatrix threads<=0 -> 4 (llama_context default), Javadoc says llama.cpp picks; use cpu_params.hpp. imatrix_engine.cpp:310-313. **Done 2026-12-06:** `jllama::imatrix::thread_count` takes the physical cores (`common_cpu_get_num_math`, what llama-imatrix gets through `postprocess_cpu_params`) for a count <= 0; `ImatrixThreads.WithoutACountTheRunTakesThePhysicalCores` (4 before, the context default). The Javadoc and the header say so. On a machine with four cores the default is the same as before.
- [x] **Q10** test-gap: requantize test checks no message/no leftover; no test for input==output, imatrix of another model.
- [x] **Q11** nit: quantize.imatrix.chunks_count written when 0 (upstream only when >0). jllama_engine.cpp:2190.
- [x] **Q12** nit: LlamaQuantizer blank imatrix path -> LlamaException instead of IAE (LlamaQuantizer.java:113). Done 2026-11-29: a blank path is an `IllegalArgumentException` in all three entry points; measured before the fix, `quantize(..., "")` quantized without a matrix and reported success (`QuantizerIntegrationTest.quantize_blankImportanceMatrixPath_isRefusedBeforeTheNativeCall`). The C API keeps `""` as "none", as its header says.
- [x] **Q13** nit: merge passes imatrix.datasets through (absolute paths possible); file_name() splits at '\' on POSIX (jllama_engine.cpp:2181). **Done 2026-12-06:** a merge records the datasets of its inputs by their file names (cut at either separator: another tool may have written them on any system), and a name of this machine (the calibration text, a legacy input, the matrix the quantizer records) by its file name under this system's separators, so a POSIX name keeps its backslash; `CApiImatrix.AMergeNamesTheDatasetsByTheirFileNames` (both red before).
#### T -- Trainer (agent 15)

- [x] **T1** bug: failed save reported as success; output removed before save; llama_model_save_to_file drops gguf_write_to_file's false; partial file passes written==0 check; model_path==output_path destroys base model. Temp+rename, verify, refuse equal paths, RLIMIT_FSIZE test. train_engine.cpp:239-253. Measured.
- [x] **T2** bug: finite lr_min/decay_epochs accepted by both validators still abort (scale_epoch inf -> NaN lr -> GGML_ASSERT alpha>0): lr_min 1.4e-45, decay_epochs 1e-39. Check scale_epoch/get_lr finite >0. Measured. Audit detail: mirror the same formula in Java TrainingParameters.validate() (lr_min = Float.MIN_VALUE passes today) and add both cases to AConfigurationTheTrainerCannotRunIsRefusedByName and the CApi refusal test. Done 2026-11-29: `training_config_refusal` and `TrainingParameters.validate()` compute lr_opt's halvings per epoch and refuse a schedule that is not finite (`CApi.FinetuneRefusesAConfigurationItCannotRunAndTheProcessGoesOn`: both cases ended the process at `GGML_ASSERT(opt_pars.adamw.alpha > 0.0f)` before; `TrainingParametersTest.aDecayScheduleThatIsNotFiniteIsRejected`).
- [x] **T3** bug (upstream): opt_init sets hparams.n_ctx_train = n_ctx, saver writes it: output context_length = training context (128 -> 256, plus rope.scaling.original_context_length). Patch / restore before save; test reading output context_length. Measured. Audit detail: opt_init sets model->hparams.n_ctx_train = n_ctx() (llama-context.cpp:4208), the saver writes it (llama-model-saver.cpp:191); opt_epoch_iter (llama-context.cpp:4479) reads llama_model_n_ctx_train, so either use cparams.n_ctx there and leave hparams alone, or restore the value before the save. The output also gains rope.scaling.original_context_length 128. Test reads the output's context_length. Done 2026-12-06: `patches/0074` keeps the window in the context (`opt_n_ctx`); the model's hparams stay as loaded (`CApi.FinetuneKeepsTheModelsContextLength`, red before: 256 for 128).
- [x] **T4** bug: out-of-range ints in JSON config wrap (n_ctx 4294967552 -> 256, epochs 2^32+1 -> 1, 2.5 -> 2, true -> 1); float > FLT_MAX UB; type errors don't name key. train_engine.cpp:268-278. Measured. Done 2026-12-05: every key is read as its type (`config_int` / `config_float` / `config_string` in `train_engine.cpp`): an integer key takes a JSON integer of int's range, a float key a number a float holds, null is unset, anything else is refused by its key (`CApi.FinetuneReadsEveryConfigValueAsItsTypeAndNamesTheKeyOfOneThatIsNot`, red before: n_ctx 4294967552 trained, the type errors named no key).
- [x] **T5** bug/doc: "need at least N tokens" wrong under default val_split (385 -> "leaves no training window"); compute from val_split; LlamaTrainerIntegrationTest comment. train_engine.cpp:173-192. Measured. Done 2026-12-05: the minimum holds as many windows as the split needs to leave one to train on (`windows_for_split`; 513 tokens for a context of 256 under the default 0.05), and a corpus of that size trains (`CApi.FinetuneRefusesACorpusShorterThanOneTrainingWindowAndASplitWithoutTrainingData`, under 0.05, 0.5 and 0.8; red before: the named 385 was refused again for its split); the Java test's comment says 513.
- [x] **T6** doc: TrainingParameters lrMin comment ("whole run at lrMin") only true without decayEpochs. :61-63. Done 2026-11-29 (the comment says what lr_opt does with decayEpochs).
- [ ] **T7** API nit: config refusals JLLAMA_STATUS_ERROR vs INVALID_ARGUMENT (quantize_target); FFM throws LlamaException vs JNI IAE.
- [x] **T8** nit: empty corpus: Java accepts trainingText(""), C refuses; "" + file refused by Java as both, C uses file. Treat "" as unset. Done 2026-11-29: Java treats an empty `trainingText` as unset, as the C side does, and leaves it out of the JSON (`TrainingParametersTest.anEmptyTrainingTextCountsAsUnset`, red before).
- [x] **T9** nit: empty model_path/output_path not in early check; model missing reported at load with empty name. Audit detail: also check is_regular_file(model). Done 2026-11-29: an empty `model_path` is "model_path is required", a model path that exists and is no file "is no file" (same C test, red before: "failed to load model for training: "). A missing model keeps the load's message.
- [x] **T10** nit: floats printed with %f ("-0.000000"); use %g. Done 2026-11-29: the refusals write floats with %g (`number_text`; the same test pins "was -1e-07", red before with "-0.000000").
- [x] **T11** nit: training_file a directory -> "basic_filebuf::underflow ..." no prefix. train_engine.cpp:104-111. Audit detail: a read error after a successful open is not checked either. Done 2026-11-29: a training file that is no regular file is refused by name, a read error after the open is "cannot read training file" (same test, red before with the bare "basic_filebuf::underflow ...").
- [x] **T12** doc: LlamaTrainer.java:73 @throws incomplete; :86 comment says null on success, it's "". Done 2026-11-29 (the convenience overload's @throws; the comment on finetuneNative says "" on success).
#### S -- TTS (agent 14)

- [x] **S1** bug: backbone n_ctx fixed 8192: YuE2 check_context needs n_ctx_seq >= n_ctx_train (24576 real) -> every synthesis fails generic; Music 3 songs cut (default 10240). CApiYuE2 passes only because generator writes 8192. Use max(TTS_N_CTX, n_ctx_train) or expose; gen.init at load. tts_params.hpp:26,43, tts_engine.cpp:196. Audit detail: the check is check_context in mtmd-helper-gen.cpp:3946. Done 2026-12-06: the pipelines of YuE2 and Music 3 get the backbone's training context, decided from the mmproj's `clip.gen.audio.projector_type` before the backbone loads (`projector_needs_training_context`, `build_tts_params(..., training_context)`; first decided from the backbone's `classifier_free_guidance`, which Chatterbox declares too with 131072 positions -- out of memory locally and silence on the Windows CI runner, run 47656139485); the others keep 8192, which a backbone trained on 32768 positions does not need for its KV cache (`CApiYuE2Context.AModelThatNeedsItsTrainingContextSingsWithIt`, red before; `TtsParams.ABackboneThatAsksForItsTrainingContextGetsIt`). Not done: the gen helper's check at load (a pipeline that refuses its context still fails at the first synthesis, with llama.cpp's reason in the message).
- [x] **S2** bug: Chatterbox Multilingual gets "[english]" prefix when no language given (tts_pipeline_lang default). Pass null. Done 2026-12-06: an empty language reaches the pipeline empty (`tts_pipeline_lang` returns the caller's value); llama.cpp takes "english" for Qwen3-TTS itself (`mtmd-helper-gen.cpp`), and only Qwen3-TTS and Chatterbox Multilingual read the language (`TtsPipelineLang.WithoutATtsTemplateAnEmptyLanguageStaysEmptyForTheModelToChoose`, red before; `CApiQwen3Tts` still speaks the same audio without a language as with "english"). No generator for Chatterbox Multilingual, so the prefix itself is not observed in a test.
- [ ] **S3** bug: temperature never reaches backbone sampler (no temp step); defaults differ from upstream /tts (repeat 1.05 vs off, seed random vs 0, top-k 40 vs 4); Java topK=4 also caps Qwen3-TTS code predictor (model default 50). tts_engine.cpp:153-165. Audit detail: the topK javadoc says 'semantic (backbone) token stream' only, although topK also caps the Qwen3-TTS code predictor. Partly done 2026-12-06: the temperature is the last step of the backbone sampler when given, as upstream's /tts (`build_tts_sampling` in tts_params.hpp, `TtsSampling.TheBackboneTakesTheRequestsTemperature`, red before). Open, a product decision: the defaults (upstream: repeat penalty 1.05, top-k 40, the server's seed; here off, 4, the caller's) and the topK Javadoc.
- [x] **S5** doc+bug: Kokoro/tiny-voca support speed; docs say Zonos3 only; refusal message for Kokoro+loudness says "speed or loudness". Done 2026-12-06: the docs name ZONOS3, Kokoro and tiny-voca for the speed, ZONOS3 for the loudness; the refusal names what the request set (`CApiTinyVoca.ARefusedDeliveryNamesWhatWasAskedFor`, red before).
- [x] **S6** doc: "only Pocket TTS reads temperature" stale (LFM3, ZONOS3, YuE2, Music3, VoxCPM2 do). Done 2026-12-06 (header, Java, FFM, README).
- [x] **S7** doc: "24 kHz mono" stale (44.1/48 kHz, stereo); thread-safety docs contradict the engine mutex. Done 2026-12-06: rate and channels per pipeline; syntheses on one handle run one after another.
- [x] **S8** doc: TextToSpeech.java:276 javadoc says Pocket ignores unknown voice; engine refuses. Done 2026-11-29 (TextToSpeech: only the pipelines without a template and without predefined voices ignore `voice`).
- [x] **S9** bug/nit: SpeechApiSupport /tts: ints as strings refused (upstream converts), seed 4294967295 refused, n_predict < -1 accepted, negative temp refused (upstream clamps), misplaced javadoc. Done 2026-12-06: `SpeechApiSupport` reads the fields as `make_tts_schema` does -- `temperature`, `top_p` and `top_k` clamped into their range, `n_predict` below -1 refused, the seed a `uint32_t` (4294967295 = -1, random), integers given as strings read (`OpenAiCompatServerSpeechTest.theTtsFieldsAreReadAsUpstreamsSchemaReadsThem`, red before). The Javadoc of `parseTts` is in place (it was moved before this round).
- [x] **S10** nit: tts_wav NaN sample UB, truncation vs lround, no size guard; +inf temperature accepted. Done 2026-11-29: `pcm_to_wav16_bytes` clamps to [-1, 1] and rounds with `std::lround` as llama.cpp's own writers do, writes NaN as 0 and refuses more samples than the RIFF header can describe (`wav16_fits`); a temperature that is not finite is refused (`TtsWav.NaNIsSilenceAndSamplesAreRoundedAsLlamaCppRoundsThem`, `TtsWav.ASampleCountTheHeaderCannotDescribeIsRefused`, the two infinite cases of `TtsSynthesisOptions.ValuesNoModelCanTakeAreRefusedByName`, each red before; the stereo test's and the clamp test's values follow the rounding).
- [ ] **S11** hardening: HTTP speaker reference not audio -> ffmpeg spawned (upstream same); check audio signature first.
- [x] **S12** nit: custom SpeechBackend non-WAV -> 400 instead of 500. Done 2026-12-06: the conversion of the engine's bytes is outside the request's try, a failure there is 500 (`OpenAiCompatServerSpeechTest.aBackendThatAnswersNoWavFileIsAServerErrorNotTheRequestsFault`, red before).
#### L -- Slot files (agent 5)

- [x] **L1** bug: failed/interrupted slot save leaves file without SLRA section (looks like upstream format = "no adapters"); server without adapter reuses KV computed at scale 1; "wb" also destroys a good file of that name. Temp+rename in SLOT_SAVE (patch 0021/0025 area). Test: cut exactly at end of state. Measured (RLIMIT_FSIZE). Done 2026-12-06: `patches/0068` writes every section to a `.part` file of its own in the slot directory and renames it over the target once all are written (`CApiSlotFiles.ASlotSaveTheFileSystemCutsShortKeepsTheFileThatWasThere`, POSIX, the sliding-window model's checkpoints cut and its state cut; red before).
- [x] **L2** bug: file with no section labelled [] -> server with adapters all at scale 0 ([A@0]) clears it (are_lora_equal size mismatch). Label with params_base adapters at scale 0. Measured. Done 2026-12-06: `patches/0021` labels a file without a section with the loaded adapters at scale 0 (`LoraCacheFiles.AFileWithoutASectionIsKeptByAServerWhoseAdaptersAreAtScaleZero`, red before).
- [x] **L3** bug low: slot name with embedded NUL truncated (jllama.cpp:1405 c_str; FFM cString) -> writes another file. Refuse '\0'. Done 2026-11-29: `LlamaModel.saveSlot` / `restoreSlot` and `FfmLlamaModel.slotAction` refuse a name with a NUL character (`InvalidRequestException`); before, `saveSlot(0, "other\0.bin")` wrote `other` (`SlotFileNameIntegrationTest`, the FFM slot test, red before).
- [x] **L4** doc/test-gap: "slot file of another model refused" overstates; same-shape model restores foreign KV. Rename test / document; optional fingerprint. Audit detail (L report): the zero.bin-kept-in-plain case would pass without the patch; it documents behaviour rather than guarding the patch. Done 2026-12-06: the test is `CApiSlotFiles.ASlotFileThatDoesNotFitTheModelIsRefusedAndTheModelGoesOn` and restores a file of a same-shape model with other weights (it fits); `jllama_slot_action` and `LlamaModel.restoreSlot` say a slot file names no model and a slot directory belongs to one. No fingerprint: it would change the file format upstream reads.
- [x] **L5** doc: old files with adapters (<=6.0.x, llama-server) read as "no adapters"; README warn. Done 2026-12-06: the README's LoRA paragraph says it.
- [ ] **L6** test-gap: no test with checkpoints+draft+LoRA section together; non-ASCII slot tests load no adapter (section u8path unguarded); no byte-flip corruption tests.
- [x] **L7** doc/nit: jllama_api.h:397-402 / LlamaModel.saveSlot don't say id wraps modulo slot count, refused restore empties slot; Javadoc says LlamaException, actually InvalidRequestException; Session.fork(slotId+n_parallel) lands on own slot (Session.java:257). Done 2026-12-06: the header, `LlamaModel` (`eraseSlot`, `saveSlot`, `restoreSlot`) and `Session.fork` say that an id is taken modulo the slot count, a negative one is an `InvalidRequestException`, and a refused restore is an `InvalidRequestException` that leaves the slot empty.
- [x] **L8** nit: Windows reserved names (NUL, CON, COM1) pass fs_validate_filename (upstream). Done 2026-12-06: `patches/0066`.
#### C -- C API (agent 11)

- [x] **C1** bug: log callback calling jllama_set_log_callback (or load/free/server) -> EDEADLK self-join, common_log left running=false joinable -> next resume std::terminate. Measured. thread_local "in log callback" flag, refuse; document on jllama_log_fn. jllama_api.cpp:126,1204. Done 2026-12-06: refused from a log callback -- `jllama_set_log_callback`, the model loads, quantize/imatrix/merge, the trainer, the TTS load, the embedded server's start and stop and the RPC serve answer `JLLAMA_STATUS_ERROR`; `jllama_model_free` frees on a thread of its own. JNI's `setLogger` and FFM's `setLogCallback` refuse before their own locks, where a callback waited for a swap in progress (`CApiLogCallback.ACallbackThatSetsTheCallbackOrLoadsIsRefusedAndTheLogGoesOn`: std::terminate before; `LlamaLoggerTest.aLoggerThatSetsTheLoggerOrLoadsAModelIsRefusedAndTheLogGoesOn`, `JllamaNativeTest.aCallbackThatSetsTheCallbackIsRefusedWhileAnotherThreadSwapsIt`: hung before). Not refused: an inference call from a callback, which waits for the server's thread; one that logs more than 512 lines while the callback waits still deadlocks.
- [x] **C2** bug: jllama_rpc_server_serve returns OK for a server that never ran (invalid host, bind fail); single-thread caller can't tell. Measured (999.1.1.1 -> 0). Patch 0015 start_server report failure. **Done 2026-11-29:** a watcher notes whether ggml's server ever listened during the serve call; when it did not and no stop was requested, serve returns `JLLAMA_STATUS_ERROR` naming the endpoint. `CApiRpc.APortOutOfRangeIsRefusedAndAServerThatNeverListenedIsAnError` (a host that is no IPv4 address of this machine, a port another socket listens on).
- [x] **C3** bug: RPC port not range-checked (112659 -> 47123 accepted; 0 -> ephemeral). Refuse outside 1..65535. jllama_api.cpp:840; FfmRpcServer. **Done 2026-11-29:** a port outside 1..65535 is `JLLAMA_STATUS_INVALID_ARGUMENT` naming it (same test; port 0 bound an ephemeral port and blocked before).
- [x] **C4** bug: second concurrent RPC serve accepted; stop then hangs 30 s; refuse serve while another runs (not targeted by stop). Measured. Audit detail (RPC report, R3): ggml's single g_rpc_server_client slot is overwritten by the second serve's client, and a second serve that binds clears g_rpc_server_stop. Fix also: or make a newer serve wait until the older ones returned; the header promise at jllama_api.h:551-552 must change with a refusal. Test gap: CApiRpc.AStopDoesNotReachTheServeStartedAfterIt holds the first serve in the seam before ggml, so it never exercises this. **Done 2026-12-06:** a serve while another runs that no stop is for is refused (`JLLAMA_STATUS_ERROR`, "an RPC server already runs in this process"), and a serve that starts while a stop ends the running one waits until that one has returned (`rpc_serving_scope::wait_for_older_serves` in `jllama_api.cpp`); the header says so. `CApiRpc.ASecondServeWhileOneRunsIsRefusedAndTheFirstStopsAtOnce` (it served and the stop waited before) and `ARestartOnTheSamePortWhileTheStopWaitsServesOnceTheOldServeReturned` (the restart bound too early and returned before), both red without the wait.
- [x] **C5** bug: jllama_model_load_video maps every std::invalid_argument (unreachable --rpc) to INVALID_REQUEST; server_start gives ERROR. jllama_api.cpp:291-292. Measured. Done 2026-11-29: an incomplete decoder is checked before the load (`JLLAMA_STATUS_INVALID_REQUEST`, as documented), every failure of the load itself is `JLLAMA_STATUS_ERROR` (`CApiRpc.ALoadWithAnUnreachableRpcServerFailsAsAServerStartDoes`, red before with 2; `RpcServerTest` now holds the plain `LlamaException`).
- [ ] **C6** doc: TTS header/c-api.md "Qwen3-TTS 24 kHz mono" (dup of S7).
- [x] **C7** doc: INVALID_ARGUMENT / INTERRUPTED docs narrower than code. Done 2026-12-06: the enum comments in `jllama_api.h` name every case (an argument out of range, a call refused after an interrupt).
- [x] **C8** doc: jllama_set_cpu_moe_batched "ERROR before first load" stale (loads modules itself). header:247-249. Measured. Done 2026-12-06.
- [x] **C9** bug low: failed stream request writes *task_id = 0, a valid id; write -1. jllama_api.cpp:329,405,415,425. **Done 2026-11-29:** every request function that returns a task id writes -1 on failure; `CApi.AStreamRequestThatFailsReturnsNoTaskId` (0 before).
- [x] **C10** doc: c-api.md:181 "protocol-v8, six scenarios" stale (v10, 10 tests). Done 2026-11-29 (docs/c-api.md: protocol v10, the ten scenarios).
- [x] **C11** nit: TTS functions leave out-params untouched on failure, others null them; document one rule. Done 2026-12-06: the header states the rule (out-parameters set to "nothing" once checked) and the exception (the `jllama_tts_*` functions leave theirs as they were).
- [x] **C12** doc: jllama_tts_free / jllama_server_stop not safe against concurrent calls; document. Done 2026-12-06: `jllama_server_stop` once per handle from one thread; `jllama_tts_free` frees at once and waits for nothing, the Java classes hold a lock for that.
- [ ] **C13** nits: header line 25 "every function returns jllama_status" (not all); model_free error unobservable; set_worker_command std::string outside try (:811); rpc serve threads undocumented; "one synthesis at a time" reads as caller duty; jllama_video_decoder has no struct_size. Audit detail (C report): the load and imatrix progress callbacks run under the "C" numeric locale, which a host formatting numbers in them would notice -- one doc line on jllama_progress_fn. Partly done 2026-12-06: the header no longer says every function returns a status.
#### G -- ggml CPU patches (agent 4)

- [x] **G1** bug: duplicate expert ids overflow repack matrix_rows [n_as][ne12] (generic uses n_ids*ne12); spill into next expert / 0022 state block; guard's duplicates() routing hides it (neighbour e4 empty). Measured 144/216/432 wrong. Stride n_ids*ne12 in work_size + MMID_MATRIX_ROW; better duplicate routing in test_moe_repack. repack.cpp:4603-4614,4856,4886. Audit detail: use a stride of n_ids*ne12 in work_size and MMID_MATRIX_ROW, moving mmid_state after the enlarged row map (the overflow spills into 0022's state block), or at least GGML_ASSERT(count < ne12); give the duplicate routing a populated neighbour expert and a duplicated last expert. Done 2026-12-05: `patches/0022` sizes the row map at `n_ids*ne12` rows per expert (`rows_per_as`, in `work_size` and `MMID_MATRIX_ROW`, the state word after the larger map); `duplicates_beyond_one_row_per_token` in `test_moe_repack.cpp` (e3 12 rows next to e4's 6, e5 the last expert 12 rows) was red on both paths for MXFP4, Q4_0, IQ4_NL and Q4_K before.
- [x] **G2** bug: 0020 checks only sizes; equal-size input leafs swapping places alias (n2=18 instead of 109 measured). Record leaf identity per slot; add swap case to test_gallocr_leafs. Done 2026-12-06: `patches/0020` records the name of the leaf a slot was planned for (or the tensor without a name) and reserves again when another leaf arrives there (`GallocrLeafOrder.TwoLeafsOfTheSameSizeThatSwapPlacesAreAllocatedAgain`: `n1 = neg(a)` in a's place, b read after it; 6 instead of -24 before).
- [x] **G3** latent: s390x arch15 variant would tie with z16 score -> SIGILL on z16 once a toolchain accepts -march=arch15; CI should assert no libggml-cpu-arch15.so. Audit detail: fix = drop or refuse the arch15 variant in 0023 or the configure, or give it a hwcap2 probe; CI asserts no libggml-cpu-arch15.so ships. Root cause: ggml_backend_load_best keeps the first highest score with a strict `>`, so a tie goes to directory order (ggml-backend-reg.cpp:529, score in cpu-feats.cpp). The z17 item under "Linux s390x -- open" must not be read as an invitation to enable the variant (see G3). Done 2026-12-06 (the CI half): `build-linux-s390x` fails when any CPU module besides z13/z15/z16 ships. Open: a hwcap2 probe for the variant, should it ever be wanted.
- [ ] **G4** test-gap: no CI job runs 0022's batched MUL_MAT_ID on shipped kernels (AVX-512/VNNI/AMX, i8mm/SVE, VXE); guard has no expert with 16/20/32+ rows, K=256 single super-block. Add repack MUL_MAT_ID check to kquant_matmul.h (both switch positions) + 36+ rows, K>=512.
- [x] **G5** nit: 0023 depends on GGML_VXE=OFF; FATAL_ERROR for s390x+variants+GGML_VXE. Done 2026-12-06: `JLLAMA_BACKEND_DL` on Linux s390x refuses `GGML_VXE` at configure (measured with a configure for s390x on the host against the patched tree: accepted before, refused with the flag and accepted without it after).
- [ ] **G6** doc/nit: 0017's byte-wise prefetch now prefetches x[ib+1]/x[ib+2] (near, ~no effect); drop 0017 or choose a measured distance.
- [x] **G7** nit: check-aligned-free-pairing.cmake no lower bound / no headers; require checked>=4, include .h/.hpp/.cuh. Done 2026-12-06: the glob takes .h/.hpp/.cuh too (6 files at b13019, ggml-impl.h added) and fewer than 4 fails the configure; checked with `cmake -P` against the tree (6, paired), an empty tree (refused) and a .cuh that only allocates (refused).
- [x] **G8** nit: GGML_CPU_REPACK_MMID_BATCHED any value but "0" -> on; document or parse false/off. Done 2026-11-30: `0`, `false`, `off` and `no` in any case turn it off (`patches/0022`); `MoeRepackSwitch.TheEnvironmentTurnsItOffWithTheUsualSpellingsOfOff`, threadsafe death tests that read the variable afresh in a child process, red for the four spellings besides `0` before.
- [ ] **G9** nit/doc: 0022 work reservation n_ids*ub rows regardless of switch (~50 MB gpt-oss ub 4096), outside memory fit.
- [ ] **G10** nit: 0022 dynamic chunking even under NUMA.
- [x] **G11** nit: ggml_backend_cpu_graph_plan_create same dead NULL check + leak on throw; ACpuWorkBuffer test clears 1 GB buffer needlessly (test_c_api.cpp:15989). Done 2026-12-06: the test no longer clears the 1 GB of activations its large product never computes. graph_plan_create left as upstream has it: nothing in llama.cpp, common, the tools or this library calls ggml_backend_graph_plan_create (grep at b13019), so a patch would carry code no caller reaches.
#### M -- patches 0037-0048 (agent 8)

- [x] **M1** bug regression: 0042 refuses schemas other values satisfy: type [integer,null] with empty int range; anyOf with an empty branch; type [array,string]; nullable property. Mark node empty, unions drop empty children, fail only at root/required. Measured. Done 2026-12-06: the builder records the reason of a part whose bounds admit no value, derives it for the parts every value needs (allOf member, required property, tuple item, the items of an array that must not be empty, every alternative), refuses the root with it and cuts the rest out; the empty items of an array that may be empty become null's, since the converter writes the item rule also for an array of no items (`CApiStatic.ASchemaWhoseEmptyPartOtherValuesAvoidIsConverted`, red before).
- [ ] **M2** bug upstream: allOf over string/array leaves -> empty-object grammar "{}"; contradictory sets not refused. Merge leaves, refuse empty intersections/mixed types. Measured.
- [x] **M3** bug: imatrix-loader.cpp:117-119 gguf_get_val_u32 on chunk_count/chunk_size/n_layer_nextn without type check -> GGML_ASSERT abort (quantize with imatrix, merge). 0038 pattern. Read.
- [ ] **M4** bug/perf: 0048 filtering tools removes them from the rendered prompt -> KV prefix invalidated each turn; count_tokens counts only allowed. Filter only for specialized parsers / pass restricted list to parser builders.
- [x] **M5** bug: native /v1/messages ignores tool_choice.disable_parallel_tool_use (Java honours it). Map in 0048 hunk + test. Done 2026-12-06: `patches/0048` turns it into `parallel_tool_calls` false (`CApiChatTokens.TheMessagesRouteMakesOneCallWhenParallelToolUseIsOff`, red before).
- [ ] **M6** test-gap: 0046 guard probabilistic (no 30 ms pause seam in committed test). Add delay hook.
- [x] **M7** bug low: lookup-cache count INT32_MAX -> signed overflow in merge, GGML_ASSERT(count>0) in save at free. Saturate / refuse. **Done 2026-12-06:** `patches/0073` saturates the merge and the update at `INT32_MAX`; `CApiNgramCache.ADynamicCacheWhoseCountsAreAtTheLimitIsSavedAgain` (`GGML_ASSERT(count > 0)` at the save before).
- [x] **M8** bug low: 0042 bound errors in tool parameters of specialized parsers throw runtime_error -> HTTP 500 on NativeServer; throw invalid_argument from fail(). Done 2026-11-30: `fail()` throws `std::invalid_argument` (`patches/0042`), so every schema error of the parser is the caller's. `CApiChatTokens.AToolWhoseParameterBoundsAdmitNoValueIsTheCallersFaultOnEveryRoute` over the generator's Hermes-style (automatic parser) and Qwen3-Coder-style (specialized parser) models and the attached server: `tools` and `response_format` were `500` for the specialized parser before, `400` now; the automatic parser and the raw `json_schema` were `400` already.
- [ ] **M9** nit: exclusiveMinimum with minimum ignored; prefixItems + bad minItems/maxItems accepted; exclusiveMinimum INT64_MAX +1 UB; floor(1e30) cast UB. Partly done 2026-12-06: an integer's bounds are read whole (the stricter of minimum and exclusiveMinimum, saturated at int64_t, an exclusive bound at its end admits nothing; `CApiStatic.AnIntegersBoundsAreReadWholeAndSaturated`, red before). Open: prefixItems with minItems/maxItems (the converter writes the tuple at its length and ignores both).
- [ ] **M10** test-gap (part done 2026-12-06: Anthropic {"type":"none"} and Responses allowed_tools mode auto are in `CApiChatTokens.TheServerRoutesHonourANamedToolChoice`, red without patches/0048); of ~20 specialized parsers only MiniCPM5's is exercised with a named tool choice (Qwen3-Coder's until b12998; it honours the choice itself since b12999).
- [x] **M11** doc: 0038 header "runs without that type": a throwing ngram-cache constructor ends whole common_speculative_init (draft-simple lost too). Done 2026-12-05: the 0038 header and its CLAUDE.md row say the server runs without speculative decoding then (and fails the load with synthetic draft lengths).
- [ ] 0041 nit: static shared_state destroyed at exit while another thread logs.
#### J -- JNI (agent 12)

- [x] **J1** bug high: JSON log format + verbosity 5 -> log_obj.dump() throws type_error 316 on invalid UTF-8 token piece on log worker -> std::terminate. Measured exit 134. dump with error_handler replace + try/catch in trampoline + test. log_helpers.hpp:41, jllama.cpp:423.
- [x] **J2** bug: null array to handleDetokenize/decode/handleRerank -> SIGSEGV GetArrayLength(NULL). jni_helpers.hpp:132, jllama.cpp:1024. Measured.
- [x] **J3** bug: jni_video_open calls 5 getters back to back with exception pending (CheckJNI abort). jllama.cpp:738-742.
- [x] **J4** hygiene: progress trampoline no ExceptionCheck after CallBooleanMethod (112 -Xcheck:jni warnings). jllama.cpp:668. Done 2026-11-29: the trampoline calls `ExceptionCheck` after every report (`LoadProgressCheckJniIntegrationTest`, a child JVM with `-Xcheck:jni`: 224 warnings for two loads before, none after).
- [x] **J5** latent: JNI_OnUnload deletes global refs before draining log sink. jllama.cpp:637-646; doc claim. Done 2026-12-06: the sink is detached (and drained) first, then the logger's reference and the cached classes are released and nulled. No test: JNI_OnUnload runs only when the class loader that loaded the library is collected, which no test arranges.
- [ ] **J6** nit: OOM paths call JNI with exception pending (vec_to_jarray_impl, synthesizeNative, voicesNative, parse_string_array, parse_jstring null elements UB, bad_alloc into C frames).
- [ ] **J7** doc/nit: jllama.h "DO NOT EDIT machine generated" + stale signature comments; jllama.cpp:1430 "javac-generated"; :347 static common_log destroyed claim; dead helpers and cached classes; CLAUDE.md "_impl helpers called directly". Partly done 2026-12-06: jllama.h says it is maintained by hand, jllama.cpp no longer calls it javac-generated, and the comment on the log worker says llama.cpp leaks the common_log singleton (it is never destroyed). Open: the signature comments in jllama.h, dead helpers and cached classes, the CLAUDE.md wording.
#### Lg -- Logging (agent 2)

- [x] **Lg1** = J1 (JSON log invalid UTF-8 -> terminate), also reachable at default verbosity via a GGUF key name with a cut multi-byte char (gguf.cpp:591), and -lv 4 with CJK general.name (substr(0,37)); g_log_active not RAII. Measured.
- [ ] **Lg2** bug: logger swap = 4 pause/resume cycles; null-callback window prints to stderr, add() discards while paused -> lines lost (1557 of 10166 delivered under tight swap; ~370 lost at 100 ms). One pause per swap / switch at queue mark in 0014. Audit detail (FFM report, F1): alternative fix = install log_adapter once and swap (fn, user_data) through one atomic pointer plus an in-flight counter, without pausing; at minimum document it. Measured also 3-4 timestamped lines on the console in a 15 s swap run.
- [x] **Lg3** bug/doc: every load naming the same --log-file (or LLAMA_ARG_LOG_FILE) truncates it ("w"); failed open silent. Keep same-path file open / append; report failed open. Audit detail: LLAMA_ARG_LOG_FILE's file is opened (and truncated) by the parse even when the argv's --log-file then replaces it (jllama_engine.cpp:430-445; the empty variable is B6). **Done 2026-12-06 for the argv:** a load naming the file the log writes already keeps it open (no second open, which emptied it), the later load owns it; a `--log-file` that cannot be opened for writing refuses the load naming it (`log_file_refusal`, a probe in append mode); `CApiLogFile.ASecondLoadOfTheSameFileKeepsItsLinesAndAFileThatCannotBeOpenedIsRefused` (the first model's lines were gone, and the load succeeded without its log). Still open: `LLAMA_ARG_LOG_FILE`'s file is opened (and emptied) by the parse itself, before the argv, also when it is the file already open or the argv's `--log-file` replaces it.
- [x] **Lg4** doc: NativeServer.java:34-36 says classic server logs not to JNI callback; opposite since 0014. Measured. Done 2026-11-29 (NativeServer's class Javadoc: the classic server's lines go to the logger of `setLogger` when one is set).
- [x] **Lg5** = J5 (JNI_OnUnload order). Audit detail: also null the pointers. Done with J5.
- [ ] **Lg6** doc: deadlock/reentrancy rules documented only for setLogger; load with log options, close() owning log file, NativeServer start/stop also join the worker; C header nothing; Jllama.setLogCallback detaches JNI logger silently.
- [ ] **Lg7** doc/nit: disableLog() is process-wide and survives close; --log-disable --log-file order differs from upstream (engine always file then disable).
- [ ] **Lg8** nit: JNI setLogger ignores jllama_set_log_callback status. jllama.cpp:1214,1271. Note 2026-11-30: the status is an error only when `set_log_sink` throws (a thread `common_log` cannot start, `bad_alloc`); no generated model reaches it, so a fix needs a fault-injection seam for its red test.
- [ ] **Lg9** nit: set_log_sink's llama_log_set overrides another thread's fit scope (0041); may restore ggml default. Audit detail: if the fit began before any llama logger was installed, its end restores ggml's stderr default and llama/ggml lines bypass common_log and the Java logger until the next load. Fix: do not reset the llama logger after the first install, or install it through the fit scope's shared state.
- [ ] **Lg10** nit: JSON timestamp is delivery time.
#### Ld -- Loader (agent 19)

- [x] **Ld1** bug high: deadlock between INITIALIZE_LOCK and LlamaModel <clinit>: thread A initialize() via TTS/RPC/quantizer, thread B new LlamaModel -> A's JNI_OnLoad GetFieldID waits for B's clinit, B waits for lock. Measured hang. Initialize LlamaModel class before taking the lock, or lazy field lookup. **Done 2026-11-29:** JNI_OnLoad no longer looks up `LlamaModel` (HotSpot's `FindClass` initializes it too, so a lazy `GetFieldID` alone was not enough); `jllama.cpp` takes the `ctx` field from the object's class at the first native call. Lazy lookup rather than initializing `LlamaModel` first, which would have marked it erroneous after a failed load another class started and broken the retry of a later `new LlamaModel`. `LoaderClassInitDeadlockTest` (child JVM, the threads in that order through `LlamaLoader.initializeForTesting`), hung 120 s before.
- [x] **Ld2** bug/security high (multi-user Linux): predictable extraction dir in shared temp, owner not checked: another user's dir locks out (setLastModifiedTime EPERM, no retry); symlink followed -> planted libggml-cpu-x.so dlopened (root JVM); cleanPath TOCTOU recursive delete. Per-user parent 0700, refuse symlink/foreign owner/group-writable, no recursion. **Done 2026-11-29 (the parts that do not need a new layout):** `prepareExtractionDirectory` creates the directory `rwx------` and uses it only when it is no link, a directory and owned by this user; one of this user that others can write to is locked and emptied first; otherwise a fresh `createTempDirectory` (not reused). The cleanup sweeps only this user's directories and locks each before it lists it (no swap of an entry between check and delete). `BackendLoadTest.aLinkAtTheExtractionDirectoryIsNotFollowed`, `aFileInThePlaceOfTheExtractionDirectoryDoesNotFailTheStart`, `anExtractionDirectoryOthersCanWriteToIsLockedAndEmptiedFirst`, `anExtractionDirectoryOfAnotherUserIsNotUsed` (root only), `LlamaLoaderTest.staleExtractionKeepsAnotherUsersDirectory` (root only), each red before. Not done: the per-user parent directory (the names stay predictable, so another user can still make this user fall back to an unreused directory at every start -- a nuisance, no longer a takeover).
- [x] **Ld3** bug: Windows PATH entry with quote -> Paths.get throws InvalidPathException out of initialize(). LlamaLoader.java:712. Catch per entry. Done 2026-11-29: `LlamaLoader.directoryOf` skips an entry that is no path and names it in the tried paths, for `lib.path` too (`BackendLoadTest.aLibraryPathEntryThatIsNoPathIsSkippedAndTheJarsAreStillReached`, a NUL character on Linux; red before with the `InvalidPathException`).
- [x] **Ld4** bug/doc: second classloader cannot load library ("already loaded in another classloader"); document + clear error. Measured. Done 2026-12-06: the load error names the cause and the fix (`LlamaLoader.otherClassLoaderHint`), the README says it next to the module-path note (`NativeLibraryLoadSmokeTest.aSecondClassLoaderIsToldTheLibraryBelongsToTheFirst` loads `LlamaLoader` in a second `URLClassLoader` of the test JVM; red before).
- [x] **Ld5** bug: Windows two JVMs cold cache: B's move onto loaded DLL fails -> extractFile null -> start fails. Return target if resourceMatchesFile. Done 2026-12-06: when the move fails and the file in place is the resource byte for byte, `extractFile` returns it (`LlamaLoaderTest.extractFileTakesTheCopyAnotherJvmMovedInWhenItsOwnMoveFails`, a seam `fileMover` stands in for the other JVM; red before). Not measured on Windows.
- [ ] **Ld6** bug: cleanup race vs a starting JVM of the swept build (mtime check then delete). Lock file / rename-then-recheck.
- [x] **Ld7** bug/doc: extraction key (libjllama CRC+size, module jllama-files.txt CRC) doesn't separate builds differing in ggml-base/patches; add CRC of jllama-build.txt. **Done 2026-12-06:** the key of a jar entry carries the CRC of the `jllama-build.txt` next to it (`-b<crc>`); `LlamaLoaderTest.testExtractionKeyOfAJarEntryFollowsTheBuildFileNextToIt` (two builds with the same library shared a directory before). A natives directory on the class path as files (a local build) keeps the library's mtime and size as its key.
- [x] **Ld8** bug/doc: requireSameBuild compares only llama.cpp tag; compare jllama.version + patches.sha256. **Done 2026-12-06:** where the library records `jllama.version` and `patches.sha256`, the module must record the same (a library of the time before those keys compares the tag only); `LlamaLoaderTest.requireSameBuildComparesTheVersionAndThePatchesWhereTheLibraryRecordsThem` (red before).
- [ ] **Ld9** bug/doc: cpu-android-* natives jars cannot load through jar branch (no run path, modules by soname); README promises "other Android JVM setups". Preload extras or document AAR-only.
- [x] **Ld10** bug low: interrupted .tmp copies never removed in kept directory. **Done 2026-12-06:** a start that prepares its kept directory removes the interrupted copies there once they are `STALE_EXTRACTION_AGE` old, a younger one may be another JVM's copy in progress; `BackendLoadTest.aStaleInterruptedCopyInTheExtractionDirectoryGoesAndAYoungOneStays` (red before).
- [x] **Ld11** bug low: lib.path without library falls back silently; warn/fail. Done 2026-11-29: a `lib.path` directory without the library is named on stderr before the loader looks further (`BackendLoadTest.aLibPathWithoutTheLibraryIsNamedOnStderrBeforeTheJarsAreTried`, red before). Not a failure: a consumer may set the property for one platform of several.
- [ ] **Ld12** security/doc low: Windows jllama.dll in cwd/PATH wins over jars.
- [ ] **Ld13** nit: OSInfo.isMusl false positive on "musl" in mapped paths. Audit detail: the per-call `uname -o` spawns come from the vendored sqlite-jdbc code (a performance nit).
- [x] **Ld14** nit: opt-in notice printed twice per load (selectModules twice). Done 2026-11-29: `selectModules` prints nothing; the load names the left-out opt-in modules once (`optInModulesLeftOut`; `LlamaLoaderTest.selectingTheModulesPrintsNothingAndTheOptInModulesLeftOutAreNamedOnce`, red before).
#### Jc -- Java core API (agent 17)

- [x] **Jc1** bug: withContinueFinalMessage fails every chat request (add_generation_prompt defaults true; no field). Add ADD_GENERATION_PROMPT (OAI_LAYER), continuation setters write false; model test. Measured. Done 2026-12-05: `RequestField.ADD_GENERATION_PROMPT` (OAI_LAYER), `withAddGenerationPrompt`, and every continuation setter writes `add_generation_prompt: false` (`InferenceParametersTest.continuingTheFinalMessageTurnsTheGenerationPromptOff`, red before). Not yet run: the model-backed chat test and the C++ wire-contract test for the new key (CI runs both).
- [x] **Jc2** bug upstream: --dry-sequence-breaker static defaults_cleared (arg.cpp:2203) -> second load keeps defaults. Patch + C++ test parsing twice. Measured. Done 2026-12-05: `patches/0064` keeps the cleared state in the parse's parameters (`dry_sequence_breakers_set`); `DrySequenceBreakers.EveryParseReplacesTheDefaultsWithTheBreakersItNames` was red from the second parse on.
- [x] **Jc3** bug: setOverrideKv / setLogitBias / setDrySequenceBreaker replace previous (putString); override-kv CSV split on comma in str: value. appendCsvValue for --override-kv; repeated-option support for -l and breaker. Measured. Done 2026-12-05: `setLogitBias` and `setDrySequenceBreaker` add an option per call (`CliParameters.appendRepeated`, rendered once per value), `setOverrideKv` appends a CSV field (quoted when it holds a comma, so a `str` value with a comma stays one override); `ModelParametersExtendedTest` `everyLogitBiasIsAnOptionOfItsOwn`, `everyDrySequenceBreakerIsAnOptionOfItsOwn`, `everyOverrideKvIsKeptAndAStringValueWithACommaStaysOneOverride`, each red before.
- [ ] **Jc4** bug: typed chat API drops reasoning_content (ChatResponseParser, ChatMessage, ParameterJsonSerializer) -> next round prompt differs; ChatMessage.assistantToolCalls doc calls content "optional reasoning text".
- [x] **Jc5** bug: LlamaIterator.cancel/close throws on closed model each time (not idempotent); streaming finally hides original error. LlamaIterator.java:102, LlamaModel.java:877,912. Measured. Done 2026-11-29: releasing or cancelling a task of a closed model is a no-op in the JNI shell, so `LlamaIterator.cancel()` / `close()` are idempotent after the model was closed and a stream whose sink failed keeps the sink's exception (`ClosedModelTaskReleaseIntegrationTest`, both red before with "Model is not loaded").
- [x] **Jc6** doc: never-closed LlamaIterable keeps slot generating (generate() starts at once); cancel() note "slot may continue" wrong. Measured. Done 2026-12-06: `LlamaIterable`'s Javadoc says the generation starts when `generate` returns and an iterable neither read to its end nor closed keeps its slot generating; `LlamaIterator.cancel()` says the release cancels the task in llama.cpp (the reader's destructor posts the cancel).
- [x] **Jc7** bug: enable/disable pairs (ContBatching, SlotsEndpoint, Escape) don't clear opposite flag -> enable().disable().enable() = disabled. Measured. Done 2026-11-29: each of the six methods clears the opposite flag (`ModelParametersExtendedTest.testTheLaterCallOfEveryEnableDisablePairReplacesTheEarlierOne`, red before).
- [x] **Jc8** bug: embed() logs whole input at INFO (jllama_engine.cpp:1696 SRV_INF "Calling embedding '%s'"); error names setEmbedding(boolean) (is enableEmbedding()). Measured. Done 2026-11-29: the embedding is logged at DEBUG with its size only, and the refusal names `--embedding` and `ModelParameters#enableEmbedding()` (`CApiBert.AnEmbeddingDoesNotLogItsInput`, the two message assertions of `CApi.OperationsTheModelWasNotLoadedForAreServerErrors`, red before).
- [x] **Jc9** doc: setLoraAdapters Javadoc describes old 0021 map; restoreSlot @throws misses adapter refusal. Done 2026-12-06.
- [x] **Jc10** bug minor: setPriority(-1) refused, upstream accepts (GGML_SCHED_PRIO_LOW). ModelParameters.java:118. Done 2026-11-29: `setPriority` takes -1 (low), as upstream's `--prio`; `--prio-batch` still takes 0..3, as upstream (`ModelParametersTest.testSetPriorityLowIsUpstreamsMinusOne`, red before).
- [x] **Jc11** doc: wrong defaults in Javadoc (ubatch 512, keep 0, cont-batching enabled, special false, cache types, top_p 0.95, min_p 0.05, seed -1 only random), setGpuLayers -1/-2, enableLogPrefix reason, CancellationToken.reset "package-private", setMmprojDevice HashMap comment. Audit detail: also an API gap -- ModelParameters has enableLogPrefix() (--log-prefix) but no setter for --no-log-prefix, and the engine sets the prefix before parsing now. Done 2026-12-06: checked against b13019 and corrected (ubatch 512, keep 0, special false, continuous batching on, every cache type allowed with a quantized V cache needing flash attention, sampling defaults from the model file first, only -1 a random seed, `setGpuLayers` -1 auto / -2 all, the LinkedHashMap order in `setMmprojDevice`'s comment, `CancellationToken.reset` public); `disableLogPrefix()` / `disableLogTimestamps()` added, each replacing its opposite (`ModelParametersExtendedTest.testTheLaterCallOfEveryEnableDisablePairReplacesTheEarlierOne`, `test_model_flags.cpp` holds the two names to the server parser).
#### E -- Engine lifecycle (agent 10)

- [x] **E1** bug (the attached server's HTTP half is P3, still open): jllama_systemone on sleeping model whose file is gone -> GGML_ABORT (no wake_server); also configure() thread counts not reapplied; attached server's upstream routes abort too. wake_server at top; doc attach. Measured exit 134.
- [x] **E2** bug: interrupt/free does not cut batched embeddings/rerank (reader next() checks should_stop only after 1 s without result); 150 inputs returned OK 7.85 s after interrupt. Engine loop checking closing per result. Measured. Done 2026-12-06: `wait_for_all_results` in `jllama_engine.cpp` checks the interrupt before every result, at all four blocking batch waits (`CApiInterrupt.AnInterruptEndsABatchWhoseResultsKeepComing`: OK 1.25 s after the interrupt before). The test counts the inputs the server starts (its log lines) since the same day: timed, it lost once under `ctest -j4`, where the batch it was calibrated on ran four times slower than the one it interrupted; without the fix all 4096 inputs ran, 520 when it was interrupted.
- [x] **E3** bug: calls after interrupt wake sleeping model before checking closing; streaming_request inserts reader after closing check (race); reader_of reads closing outside lock. Measured partly. Done 2026-12-06: `hold_awake` refuses to wake a sleeping model once it is closing, `streaming_request` checks closing under `readers_mutex` before it keeps its reader (the lock `interrupt()` clears them under), and `reader_of` reads closing under it (`CApiInterrupt.AnInterruptedModelIsNotWokenFromItsSleep`, `CApiInterrupt.AStreamRequestThatAnInterruptMeetsLeavesNoStreamBehind`, both red before).
- [x] **E4** bug (read): free() can hang forever right after load (start_loop writes running=true unlocked; terminate before it lost). Repeat terminate until loop returned flag. Done 2026-12-06: the worker reports when `start_loop()` returned (`worker_done`), and `free()` terminates every millisecond until it has; a test seam holds the worker between ready and the loop (`CApiLifecycle.AFreeRightAfterTheLoadStopsALoopThatHasNotStartedYet`, red before: the free hung until the 60 s watchdog).
- [x] **E5** bug: wake failure on chat paths reported as INVALID_REQUEST (catch-all in parse_oai_chat_params). jllama_engine.cpp:1043-1055. Measured. Done 2026-12-05: the wake runs before the parse's try; `CApiSleep.ASleepingModelWhoseFileIsGoneIsNotWokenAndAnswersWhenItIsBack` holds the chat, chat-stream, chat-request, template and raw-`messages` paths to `JLLAMA_STATUS_ERROR` naming the file (each `INVALID_REQUEST` before).
- [x] **E6** bug low: start_attached ignores closing. Done 2026-11-29: `start_attached` refuses an interrupted model with `JLLAMA_STATUS_INTERRUPTED`, checked before and after it takes its user reference (`CApiInterrupt.AnInterruptedModelAttachesNoServer`, red before: the server started).
- [x] **E7** doc/test-gap: two threads receiving one task id race on reader; document or serialize. Done 2026-12-06: serialized by refusal -- a receive claims its task (`jllama_context::receiving`) until it returns, and a second receive of the same task meanwhile is `JLLAMA_STATUS_ERROR` ("... is being received on another thread"); documented in `jllama_api.h` (`CApiReceive.ATaskIsReceivedOnOneThreadAtATime`, red before: the second receive took a chunk).
- [x] **E8** nit: embed()/rerank() wake before capability check; interrupt() catch comment misleading. **Done 2026-12-06:** `embed()` and `rerank()` refuse a model loaded without `--embedding` / `--reranking` before they wake it (`CApiSleep.ARefusedEmbedOrRerankDoesNotWakeTheModel`: one wake before; `embeddings()` checked first already), and the comment of `interrupt()`'s catch names what can throw (the lock, a reader's stop()).
#### F -- FFM (agent 20)

- [ ] **F1** = Lg2 (log swap drops lines) measured 213/300.
- [x] **F2** bug: FfmLlamaModel call during close() blocks on read lock instead of throwing (indefinitely with attached server); FfmTaskStream.close in finally hangs; interrupt invoke throwing would hang a second close. Check closed before lock; releaseTask early return; interrupt inside try. FfmLlamaModel.java:204-225,255,593. Measured. Done 2026-12-06: a call during a close is refused before the lock, a stream's release returns, the interrupt sits in the try that frees and counts down (`FfmLlamaModelIntegrationTest.aCallAndAStreamCloseDuringACloseDoNotWaitForIt`, red before; the throwing interrupt has no test, nothing makes it throw).
- [x] **F3** doc: FfmLlamaModel.close blocks while attached server runs; document. Done 2026-12-06 (close()'s Javadoc). Audit detail: alternative fix = startAttached registers with the model so close() can refuse or stop the server.
- [x] **F4** doc: FfmNativeServer.java:86 "Java side does not enforce" stale (C refuses); no FFM test. Done 2026-11-29 (FfmNativeServer: a second start fails with a LlamaException).
- [x] **F5** nit: FfmTaskStream.hasNext stays true after failed next(); set finished. Done 2026-11-29: a failed receive ends and releases the stream (`FfmLlamaModelIntegrationTest.aStreamWhoseReceiveFailedHasNoNextResult`, red before).
- [ ] **F6** test-gap: no FFM test of successful embed/embeddings/rerank/infill/systemOne (takeFloats/jllama_floats_free unexercised).
- [ ] **F7** test-gap: A->B log swap path untested in JllamaNativeTest.
- [ ] **F8** hardening: FFM frame buffer usable after frame freed; per-call confined arena.
- [ ] **F9** hardening: no check jllama_api_version vs llama-ffm Implementation-Version.
- [x] **F10** nit: cStrings null element -> "" silently (NativeServer rejects). Done 2026-11-29: `cStrings` throws `NullPointerException` naming the element (`JllamaNativeTest.cStringsRefusesANullElementInsteadOfPassingAnEmptyString`, red before).
- [ ] **F11** doc: "one handle per declaration" inaccurate (4 unbound); README Jllama table misses moe_batched functions.
- [x] **F12** = S7 doc (24 kHz mono) in FfmTextToSpeech, package-info. Done 2026-12-06 with S7.
#### R -- RPC (agent 3)

- [x] **R1** bug high: model woken from idle sleep reloads onto RPC devices registered after its load (params.devices empty -> default selection puts RPC first); server gone -> GGML_ABORT "failed to reload after sleeping". Pin explicit device list at every load; refuse wake on unreachable endpoint. Measured. Audit detail: the multimodal projector is affected the same way (clip takes the first GPU, the RPC device on a CPU-only host). Pin an explicit device list at every load (default selection minus unrequested RPC devices) plus the projector's device. **Done 2026-11-29:** the engine pins `params.devices` and the projector's device after every parse (`rpc::pin_devices`: llama.cpp's default minus the RPC devices of other loads, clip's rule for the projector), and `hold_awake` refuses a wake whose pinned RPC server does not answer. `CApiRpc.ASleepingModelWakesOnItsOwnDevicesAndNotOnAnRpcServerRegisteredWhileItSlept` and `AModelWhoseRpcServerWentAwayWhileItSleptIsNotWokenAndTheProcessGoesOn`, both `GGML_ABORT "failed to reload model after sleeping"` before. Not covered: a NativeServer's own wake (upstream's, P3), and `--split-mode tensor` on a host without any non-CPU device keeps llama.cpp's refusal.
- [x] **R2** bug: registry_mutex held across ggml_backend_rpc_add_server network I/O without timeout -> a hung server (no HELLO) blocks every other load and jllama_rpc_server_devices indefinitely. Network I/O outside registry mutex; connect/HELLO deadline in 0015. Measured. Done 2026-12-06: `patches/0070` bounds ggml-rpc's handshake (`GGML_RPC_HELLO_TIMEOUT_MS`, default 10 s) and `register_server` connects outside `registry_mutex` (`CApiRpc.AnRpcServerThatNeverAnswersFailsTheLoadInTimeAndHoldsNoOtherLoad`: red without the deadline, the load never returned, and red without the mutex move, the other load waited). Not covered: the connect itself (a SYN that is dropped waits for the kernel's timeout) and ggml-rpc's own locks, which still serialise its connects for at most the deadline.
- [x] **R3** = C4 (one RPC server per process; restart while stop waits fails past device selection). Measured. Done with C4.
- [x] **R4** bug: injected --device makes the parse call ggml_backend_load_all() (cwd/java dir modules dlopened; measured abort with foreign ggml-base). Set params.devices after parse instead of argv text. **Done 2026-11-29:** the argv is no longer changed (`register_requested_servers` only registers); the devices go into the parsed params (see R1). No test can observe `ggml_backend_load_all()` in a static build; R5's test holds the unchanged argv.
- [x] **R5** bug: router mode passes injected --device RPCn to workers (numbering per process) -> worker refuses. Original argv to llama_server_parsed / fix R4. **Done 2026-11-29** with R4: `CApiServer.ARouterHandsItsWorkersItsArgvWithoutADeviceListOfItsOwn` (POSIX, a worker script that writes its arguments; `--device` in them before).
- [x] **R6** bug: projector pin overrides user's --device / -dev none; MTMD_BACKEND_DEVICE, LLAMA_ARG_NO_MMPROJ_OFFLOAD not honoured. rpc_support.hpp:381-394. **Done 2026-11-29** with R1: after the parse the user's `-dev` / `LLAMA_ARG_DEVICE` (which upstream's parse already makes the projector follow), `--mmproj-device` / `MTMD_BACKEND_DEVICE` and `--no-mmproj-offload` / `LLAMA_ARG_MMPROJ_OFFLOAD` are what they are in the params, and `pin_devices` keeps them (`RpcClient.AStaleServerIsKeptOutOfALaterLoadThatDidNotAskForIt`).
- [ ] **R7** bug low: re-check of known endpoint accepts any non-zero device count; compare with ggml_backend_reg_dev_count. Audit detail: failure mode -- a server restarted on the same port serving fewer devices refuses device index >= the new count, and the client then aborts in RPC_STATUS_ASSERT.
- [x] **R8** bug low: device_override keeps every iGPU; upstream keeps only first iGPU backend's. rpc_support.hpp:193-195. Audit detail: no test covers two iGPU backends. **Done 2026-11-29:** `default_devices` keeps the iGPUs of the first iGPU's backend only, as upstream (`device_info::backend`; `RpcSupport.TheIntegratedGpusOfTheFirstIntegratedGpusBackendOnly`).
- [ ] **R9** test-gap+nit: repeated ggml stop never exercised (hook after stop_requested); C/FFM serve no host/port validation (= C3); FfmRpcServerTest ports in ephemeral range.
#### N -- Native server (agent 13)

- [x] **N1** bug high: NativeServer.main ignores llama_server_parsed's exit code -> failed model load / bind exits 0; router never marks worker failed (exit_code 0 -> unloaded), awaitModelLoaded waits full timeout. Expose exit code, System.exit, awaitModelLoaded fail on LOADING->UNLOADED; router test with broken GGUF. Measured. **Done 2026-11-29:** `jllama_server_exit_code` (C API), `NativeServer.getExitCode()`, and `main` throws when the worker ended on its own with a non-zero code -- an uncaught exception is the exit status a main has under the `noSystemExit` rule (status 1, not llama-server's own code). A router then reads the worker's exit as failed. `NativeServerMainExitCodeTest` (child JVM over a file that is no GGUF: exit 0 before), `CApiServer.ASingleModelServerWhoseModelFailsToLoadSaysSoOverModelsSseAndEnds` (exit code 1), `TheExitCodeIsMinusOneWhileTheServerRunsAndForNull`, `NativeServerLifecycleTest.getExitCode_isTheWorkersOnlyWhileTheHandleLives`. Not done: `RouterClient.awaitModelLoaded` failing on LOADING -> UNLOADED (the router now reports such a worker as failed, which it already fails on).
- [x] **N2** bug high: client with half-sent request header blocks stop for --timeout (3600 s) (cpp-httplib worker reading); attach close() blocked. Patch server-http to shut down accepted sockets on stop; test. Measured. **Done 2026-11-29 (`patches/0058`):** the worker sits in cpp-httplib's thread-pool path (`process_server_socket`, measured with a thread dump: `poll()` with 3600000 ms under `read_headers()`), not in the keep-alive parking path a first attempt patched; the server's plain and TLS streams now get the library's read interrupt (`set_read_interrupt`, the listening socket gone), so a read ends within 100 ms of a stop. `CApiServer.AStopDoesNotWaitForAClientThatSentHalfAHeader` (classic and attached) and `CApiServer.AStopOfAServerBehindTlsDoesNotWaitForAClientThatSentHalfABody` (half a body over TLS), POSIX, each red (more than 20 s) without its hunk. Not covered: the parking path (`serve_on`), which llama-server does not turn on, and Windows (the tests use POSIX sockets and the `openssl` command).
- [ ] **N3** bug: SIGTERM/close during -hf/--model-url download waits whole download (handler installed after load). Early handler + abort via progress. Measured.
- [ ] **N4** bug/API: start() reports success for a server that cannot bind; RUNNING stays true; --port 0 bound port unknown. Wait for listening or exit; expose addresses. Audit detail: a second instance then gets 'another NativeServer is already running' although none runs; no test covers a taken port.
- [x] **N5** security: NativeServer.toString() prints --api-key (Lombok @ToString on args). Exclude/mask; test.
- [x] **N6** doc: NativeServer.java:74-75 "No SSL" stale. Done 2026-11-29 (NativeServer's platform note names `--ssl-key-file` / `--ssl-cert-file`).
- [x] **N7** bug/test: getPort() treats -p as port (it's --prompt) + test pins it; first occurrence vs last-wins; ignores LLAMA_ARG_HOST/PORT. Measured. Done 2026-11-29: `getPort()` reads the last `--port` (`-p` is `--prompt`), `getHosts()` the last `--host`, each else `LLAMA_ARG_PORT` / `LLAMA_ARG_HOST` (`NativeServerSmokeTest`: three cases red against the old code; the test that pinned `-p` as the port now pins the prompt).
- [ ] **N8** bug low: documented worker command fails on Windows JDK path with space (setWorkerCommand refuses whitespace). Token list not split on whitespace.
- [ ] **N9** bug low: setWorkerCommand setenv/unsetenv races getenv in concurrent parse. Mutex-guarded global read by 0008.
- [x] **N10** nits: start_attached ignores closing (= E6). (The backend-free half is P4, fixed by patches/0053.) Done with E6 (2026-11-29).
#### O -- Java OpenAI server (agent 18)

- [x] **O1** bug: client that stops reading blocks request thread forever (no write timeout) while holding lock; heartbeat threads block on the same monitor -> heartbeats stop for every stream. Measured. tryLock heartbeat + per-write deadline. OpenAiCompatServer.java:1414-1462,256-262. Done 2026-12-06: every response stream's writes are watched (`ResponseStream.watchWrites`): one that waits longer than `OpenAiServerConfig.writeTimeoutMillis` (default one minute) is ended by interrupting its thread, which closes the connection's channel, and the stream's later writes fail at once; a heartbeat skips while a write is in progress instead of waiting for the lock (`OpenAiCompatServerHttpTest.aClientThatStopsReadingEndsItsStreamAfterTheWriteTimeout`: a raw socket that never reads, the backend's generation ends; never before). A non-streamed answer is not watched (one write of a body that fits the buffers more often than not).
- [x] **O2** bug: no read timeout + unbounded cached pool -> 300 slow connections = 300 threads (no key needed); 15 MB body of {} -> 495 MB Jackson tree. Bounded executor/semaphore, request deadline, lower cap / node limit. Measured. Done 2026-12-06 in part: a request body that has not arrived within `OpenAiServerConfig.readTimeoutMillis` (one minute) closes the connection (`ReadDeadline`, the reading thread interrupted), and a body of more than 2,000,000 JSON tokens is refused with 413 before its tree is built (Jackson's `maxTokenCount`) (`OpenAiCompatServerHttpTest.aClientThatStopsSendingItsBodyIsDisconnectedAfterTheReadTimeout`, `aBodyOfTooManyJsonValuesIsRefusedBeforeItsTreeIsBuilt`, both red before). Open: the pool stays unbounded (a bound would queue long-lived streams behind each other), and the request line and headers are read by the JDK's server on a pool thread without a deadline of ours (only `sun.net.httpserver.maxReqTime`, JVM-wide and unset by the library).
- [ ] **O3** bug: disconnected client does not cancel generation (blocking routes run to the end; failed heartbeat write swallowed; Ollama NDJSON no heartbeat). Cancel hook on OpenAiBackend. Audit detail: for blocking routes offer a server-side t_max_predict_ms default.
- [ ] **O4** bug: chat mapper drops ~25 request fields upstream honours (mirostat, dry_*, samplers, continue_final_message, reasoning_format, t_max_predict_ms, ...). Map or 400. OpenAiRequestMapper.java:146-283. Measured. Audit detail: Anthropic and Responses extra_params go through the same mapper and lose them too.
- [ ] **O5** bug: Anthropic/Responses translators drop defer_loading tools and tool_reference results (upstream keeps since b11940).
- [ ] **O6** bug: /infill with stream:true answers one JSON object (upstream streams). Stream or 400.
- [ ] **O7** low: error bodies lose exceed_context_size_error (n_prompt_tokens, n_ctx), code null, 401 typed invalid_request_error.
- [x] **O8** nit: malformed JSON with trailing tokens accepted (readBody); FAIL_ON_TRAILING_TOKENS. Done 2026-11-29: the body reader has `FAIL_ON_TRAILING_TOKENS` (`OpenAiCompatServerHttpTest.aBodyWithDataAfterItsJsonObjectReturns400`, red before: 200).
- [x] **O9** nit: Anthropic tool_choice ignored when tools absent/empty (upstream 400). Done 2026-11-29: `AnthropicApiSupport` translates `tool_choice` with or without tools, as upstream does, so a named tool the request does not offer is refused by the chat mapper (`AnthropicApiSupportTest.aToolChoiceWithoutToolsIsTranslatedAsUpstreamDoesAndANamedOneIsRefused`, red before).
- [x] **O10** nit: OpenAiBackend.streamCompletions default -> 500 instead of 501. Done 2026-11-29: the streamed completion answers `501` with `not_supported_error` (`aStreamedCompletionTheBackendCannotStreamReturns501`, red before: 500).

#### W -- Windows non-ASCII paths (agent 6)

- [ ] **W1** bug: RPC tensor cache does nothing on Windows under a non-ASCII directory (ggml-rpc.cpp:1918-1921,1974-1979 fs::path(narrow) from our UTF-8; ofstream failure unchecked; DBCS code page may throw system_error ending server). u8path at both sites in 0015; CApiNonAsciiPaths case with a >10 MB weight. Read.
- [ ] **W2** bug/limit: router workers (java.exe) receive args via GetCommandLineA -> characters outside ANSI become '?'/best-fit; worker -cp too. Native GetCommandLineW in worker main or document/refuse. Read.
- [ ] **W3** doc: command-line launchers (ServerLauncher, NativeServer, OpenAiCompatServer, RpcServer mains) have the same JVM limit; README:1101-1112 says "any path".
- [ ] **W4** test-gap: slot file's LoRA section under non-ASCII dir untested (=L6).
- [ ] **W5** doc: C API does not say every char* (paths, argv) is UTF-8; Windows hosts must convert.
- [x] **W6** bug: FFM serve / jllama_rpc_server_serve do not create the cache directory (RpcServer.java does); cache silently does nothing on every platform. Create it in jllama_rpc_server_serve. Done 2026-12-06: `jllama_rpc_server_serve` creates the directory (a UTF-8 name) and refuses one it cannot create, naming it (`CApiRpc.ServeCreatesItsTensorCacheDirectoryAndRefusesOneItCannotCreate`, red before).
- [ ] **W7** doc: README omits known narrow-path exceptions (--ssl-*-file, --mcp-servers-config, file tools, --log-prompts-dir, RPC cache).
- [ ] **W8** nit/test-gap: _putenv_s return ignored (native_server_engine.cpp:184); no non-ASCII case for TTS model/mmproj/speaker reference, quantize_target, draft model, --control-vector.

#### Tp -- Training patches 0044/0049/0050 (agent 9)

- [x] **Tp1** bug high (upstream, on 0050's path): gradient accumulators never reset for non-static graphs (llama's training): accumulate true even with opt_period 1, in-place add each step; reset only for period > 1 and on gb_grad which ggml_opt_eval nulls. Every step uses the sum of all gradients since step one (SGD lr grows linearly). Measured W 9,7,4,0,-5 (expected 9,8,7). Fix: ggml_graph_reset(gb_grad) after ggml_opt_build when backward && opt_i==0; ggml-opt test: three SGD steps each move W by 1. ggml-opt.cpp:787-789,369. Audit detail: period 2 measured W 10, 8, 8, 4, 4, -2 (expected 10, 8, 8, 6, 6, 4); every trainer test only checks that the weights changed. **Done 2026-11-29:** `patches/0055` zeroes the accumulators of a graph built per step after the build at the start of every period; `CApiTrainer.EveryOptimizerStepUsesTheGradientsOfItsOwnPeriodOnly` (periods 1 and 2, W 10 -> 9, 7, 4, 0, -5, -11 before), the 23 trainer tests green with it.
- [x] **Tp2** bug high: VIEW of a non-contiguous tensor passes the walk; VIEW backward uses forward view strides for a contiguous gradient -> wrong gradients (14/24 measured) or ACC GGML_ASSERT abort (SmolLM3 arch with fused_qkv: NoPE layer takes view_4d of strided Q view). Refuse in walk or rebase strides; add permute+view body. **Investigated 2026-11-29:** the backward of VIEW (`ggml_compute_backward`, `case GGML_OP_VIEW`) takes the forward view's `offset` and `nb[1..3]`, which address `src0`'s memory; since `patches/0049` the gradient of `src0` is contiguous in `src0`'s logical shape, so for a `src0` that is itself a strided view, a TRANSPOSE or a PERMUTE the ACC writes the gradient to other elements (or asserts on the row stride). Two ways: refuse such a VIEW in `patches/0044`'s walk (`llama_opt_backward_op_supported`, naming the tensor; cheap), or rebase the view onto `src0`'s contiguous layout -- possible only when the view is a regular block of `src0`'s index space, which a view of a strided view (the fused-QKV NoPE case) need not be. A test: the graph of `AGradientThatArrivesTransposedOrPermutedIsComputedRight` with a VIEW over a PERMUTE, held to a finite difference. **Done 2026-11-29 (`patches/0056`):** for an F32 source that is not contiguous the backward of VIEW accumulates the gradient in a zeroed tensor laid out like the memory the source spans and reads the source's elements out of it with the source's strides; a contiguous source keeps upstream's path. `CApiTrainer.AViewOfATensorThatIsNotContiguousGetsTheGradientOfItsOwnElements`, measured without the patch one graph at a time: a VIEW of a strided VIEW (twice) and a 3-D VIEW of a strided VIEW end the process (the CPU kernel of ACC asserts that the view lies inside the gradient), a VIEW of a PERMUTE of attention's heads computes 6 of 24 values wrong; the control passes either way. Not covered: a source of another type than F32 (ACC takes only F32, so upstream's path asserts there as before), and no generator architecture takes a view of a view in its training graph (SmolLM3 is not in the generator).
- [ ] **Tp3** bug medium: evaluation-only epoch (idata_split 0) builds backward graph without the walk -> MUL_MAT_ID abort; not reachable from the Java trainer (split refused) but through llama_opt_epoch. 0044 header "evaluation builds no backward graph" false. Run walk when !train && !static_allocated.
- [ ] **Tp4** bug low: SUB/DIV with broadcast second source needing a gradient passes the walk then same_shape assert aborts; mirror; get_rows_back asserts.
- [ ] **Tp5** test-gap: graph harness never uses accumulators (ggml_build_backward_expand with nullptr) -> 0049's acc/sub-or-set with in-place accumulators untested in shipped mode. Run bodies with accumulators too.
- [ ] **Tp6** doc: llama.h:1771 llama_opt_error description narrow; 0050 header claim about ggml_opt_epoch's abort point for loss types with labels.

#### K -- langchain4j + Kotlin modules (agent 21)

- [ ] **K1** bug: streaming adapter calls only the old onPartialResponse(String)/onPartialThinking/onPartialToolCall overloads, never the (..., PartialResponseContext) ones -> a handler overriding only the context overload gets nothing, and TokenStream's streamingHandle().cancel() throws UnsupportedFeatureException. StreamingChunkAssembler.java:120,125,179. Measured (probe got [] for "Hello"). Send the context overloads with a handle whose cancel() makes the sink throw a private sentinel.
- [x] **K2** bug: tool result with an image or several text parts throws IllegalStateException from tool.text() (LangChain4jMapping.java:259-260). Map contents() through toContentPart when !hasSingleText(). Measured. Done 2026-12-06: a tool result that is not a single text maps its contents through `toContentPart` (`LangChain4jMappingTest.aToolResultWithAnImageOrSeveralTextPartsKeepsEveryPart`, red before).
- [x] **K3** bug/doc: supportedCapabilities() not overridden -> AiServices never sends the JSON schema (prompt-only POJO output). Return RESPONSE_FORMAT_JSON_SCHEMA from both adapters. Done 2026-12-06: both adapters return `RESPONSE_FORMAT_JSON_SCHEMA` (`JllamaCapabilitiesTest`, red before); `JllamaChatModel` got a package-private constructor over a chat call, as the streaming adapter has.
- [ ] **K4** doc/gap: doChatAsync / the Flow.Publisher doChat fail with AsyncNotSupportedException; README lists only modelName(). Implement or document.
- [x] **K5** bug: assembler.complete() and onCompleteResponse run outside the try in JllamaStreamingChatModel.doChat (44-49): exception escapes to the caller instead of onError (Javadoc says onError). Audit detail: exceptions from the partial callbacks abort generation and go to onError, whereas langchain4j's own providers report them and continue; wrap complete() and onCompleteResponse the way InternalStreamingChatResponseHandlerUtils does. Half done 2026-11-29: `complete()` runs inside the try, so a broken stream (K9) reaches `onError`; `onCompleteResponse` and the partial callbacks are unchanged. Done 2026-11-30: every handler call goes through `StreamingChunkAssembler.callHandler` (an exception goes to `onError`, the stream goes on; one of `onError` is logged and dropped), as `InternalStreamingChatResponseHandlerUtils` does. `JllamaStreamingChatModelTest` drives `doChat` without a model through a package-private chunk-stream seam: six of its eight cases were red before (the exception of `onCompleteResponse` reached the caller, a partial callback that threw ended the stream).
- [ ] **K6** bug low: Kotlin withCancellationToken cancels the token only when the cancelled await() resumes; on the caller's single-threaded dispatcher it never does; a Job in context escapes coroutineScope. LlamaSuspend.kt:122-134. invokeOnCompletion + context.minusKey(Job). Read.
- [ ] **K7** test-gap: Kotlin tests only fakes; nothing runs generateFlow/completeSuspend/... against a real model. Audit detail: add a draft-model test -- take(1) followed by a second request that succeeds (slot released), and cancelling completeSuspend returns promptly.
- [ ] **K8** test-gap: langchain4j integration job has no self-skip guard; streamed tool-call IT asserts no partial/complete tool-call events; scoring/embedding ITs assert sizes only.
- [x] **K9** bug low: nameless streamed tool call completed with name '' (StreamingChunkAssembler.java:224-230). Measured. Done 2026-11-29: `complete()` fails the stream naming the call, as the other contract violations do (`StreamingChunkAssemblerTest.aToolCallThatNeverGotANameFailsTheStream`, red before); with K5 it reaches `onError`.
- [ ] **K10** nit: content-less streamed answer text() null vs "" blocking.
- [ ] **K11** perf/low: JllamaEmbeddingModel one native call per segment; overrides legacy embedAll so listeners fire only on embed(EmbeddingRequest). Audit detail: override doEmbed and batch the call, after checking that embed(Collection) returns the same vectors (normalisation).
- [ ] **K12** low: history drops ToolExecutionResultMessage.toolName(), UserMessage.name(), AiMessage.thinking() (needs core ChatMessage fields).
- [x] **K13** low: slf4j-simple reaches langchain4j users (runtime dep of the core); exclude in llama-langchain4j/pom.xml and document. Done 2026-12-06: `llama-langchain4j/pom.xml` excludes `slf4j-simple` from the core dependency (the runtime tree holds slf4j-api only); the README says why and how to add a binding.
- [ ] **K14** doc: langchain4j README "langchain4j-core 1.18.0" (pom 1.24.0), "shared GGUF cache"; pom comments "no parent", "CI guard"; Kotlin pom "fat desktop JAR ~70 MB"; IT Javadocs "already-cached". Partly done 2026-12-06: the README names 1.24 and the models the CI job fetches; the pom comment no longer mentions a CI guard.
- [x] **K15** nit: parseRerankScores returns 0.0 for a missing index / non-array response; throw. Done 2026-11-29: a non-array response, a document without a score and an entry for no document are `IllegalStateException`s (`LangChain4jMappingTest.rerankScoresRefuseAResponseThatDoesNotScoreEveryDocument`, which replaced the test that pinned the 0.0, red before).

#### P -- Server-embedding patches 0002/0003/0006/0007/0008 (agent 1)

- [x] **P1** bug high: the parameters load_model computes (general.sampling.* defaults, --ignore-eos EOG -inf biases, n_batch=n_ubatch for --embedding; upstream ends load_model with params = params_base) never reach jctx->params: engine requests and attached server routes use the pre-load values. Measured: GGUF top_k 7 + --ignore-eos -> classic /props top_k 7 + 1 bias, attached top_k 40 + 0; jllama_completions "logit_bias":[] (ignore_eos set at load does nothing). jllama_engine.cpp:779,824,1110. Load into jctx->params; C API test on generation_settings.
- [x] **P2** bug high: stop hangs on a resumable stream (X-Conversation-Id, the WebUI sends it) whose client left: server_res_spipe::on_complete drains on a pool thread, checks only is_cancelled; stop_gc finalizes, does not cancel; join waits. Classic: forever; attach: until generation ends. Measured (15 s). Cancel every session before ctx_http.stop() in 0006/0007 handlers; timed CApiServer test. **Done 2026-11-29 (`patches/0057`):** `stream_session_manager::stop_gc()` cancels every live session before it finalizes it, and the attached server's shutdown handler stops the session manager before the HTTP server (the classic server's `clean_up()` stops it before the HTTP server already). `CApiServer.AStopDoesNotWaitForAResumableStreamWhoseClientLeft`: a streamed `/completion` with `X-Conversation-Id`, the client gone after its first chunk, then the stop, classic and attached, each in a child process with a deadline -- both waited more than 20 s without the patch (context shift, no token limit), 2.2 s for both with it. Not covered: a session created between the handler's cancel and the HTTP server's stop on a standalone llama-server, which signals once (the embedded engine signals until the worker ends, and each signal cancels again).
- [x] **P3** bug medium: HTTP request to an attached (or classic) server whose sleeping model's file is gone -> GGML_ABORT "failed to reload model after sleeping" (server-context.cpp:1184). Measured rc 134. (=E1 class) Patch: failed reload stays asleep and fails tasks. **Investigated 2026-11-29:** the queue cannot report a failed wake: `server_queue::callback_sleeping_state` is `std::function<void(bool)>`, `start_loop` calls it and then sets `sleeping = false` unconditionally, and `wait_until_no_sleep()` waits only for `!sleeping` -- so a patch needs a `bool` from the callback, a queue that stays asleep and answers the tasks waiting in `wait_until_no_sleep` (and those queued) with an error, `handle_sleeping_state` returning `load_model()`'s result instead of `GGML_ABORT`, and every route caller of `wait_until_no_sleep` (server-context.cpp's handlers, `server_routes`) handling the refusal. The engine's own entry points are guarded already (`hold_awake` checks the model file and the pinned RPC servers before it wakes), so only requests that reach the HTTP routes of an attached or classic server are open. Done 2026-12-06: `patches/0071` -- `server_queue::fail_wake()`, the queue stays asleep and `wait_until_no_sleep()` throws to the waiting callers, a route answers 500, the next request tries again (`CApiSleep.AnHttpRequestThatCannotWakeTheModelIsAServerErrorAndTheModelAnswersWhenItIsBack`, an abort before).
- [x] **P4** bug medium: stopping a classic/router NativeServer calls llama_backend_free() (server.cpp:632,748) -> frees IQ grids a running quantizer uses: SIGSEGV in iq2_find_best_neighbour_cached. Measured. Skip in 0006 when embedded. (=N10)
- [ ] **P5** bug low-medium: configure() threads/similarity lost after an HTTP-triggered wake (re-applied only on the next engine call); wake_server calls llama_set_n_threads from the caller thread while the worker may decode. Register own on_sleeping_state callback before server_routes (runs last, on the worker).
- [ ] **P6** doc/test-gap: host load-progress callback covers only the main model; mmproj (server-context.cpp:1277) and draft (:1381) loads always use the server's reporter; LoadProgressCallback javadoc "return false to abort". Audit detail: alternative fix = forward the draft and mmproj stages through the relay in 0002. Doc half done 2026-12-06: `LoadProgressCallback` and `jllama_load_progress_fn` say the callback reports the weights only (not the projector, the draft, or a reload after sleep); forwarding the other stages stays open.
- [ ] **P7** bug low: setWorkerCommand whitespace split (Windows JDK path) and setenv race while a router runs (=N8, N9). Audit detail: the P report's fix differs from N8/N9 -- refuse the call while a server runs, and use a separator a path cannot contain, or one environment variable per token.
- [x] **P8** doc: native_server_bridge.h:16, native_server_engine.cpp:91 "honours the forwarded argv" stale; NativeServer.java:74 "No SSL" (=N6); :25 "verbatim" (engine removes --log-file, appends --device); 0006 header "called by native_server.cpp". Done 2026-11-29 except the 0006 header (left for the next regeneration of that patch, since a header change alone invalidates every patched build tree): native_server_bridge.h, native_server_engine.cpp and NativeServer's class Javadoc no longer say "verbatim" or "honours the forwarded argv"; "No SSL" is N6.

#### B -- Argument parsing and batch sizes, patches 0031-0036/0045 (agent 7)

- [x] **B1** bug: recurrent/hybrid target with MTP/EAGLE3/DFlash/DSpark drafting aborts when ubatch <= n_max+1: need_n_rs_seq() returns the raw draft.n_max (common.h:417-428), GGML_ASSERT(n_ubatch > n_keep_tail) (llama-batch.cpp:764). Measured: Qwen3.5+MTP -ub 4, -b 4, -ub 8 --spec-draft-n-max 8, --spec-draft-n-max 300 -c 64; Inkling2+DFlash -ub 4. Patch llama_context to refuse/clamp; CApiBatchSize case. Done 2026-12-06: `patches/0069` refuses the context in `llama_context`'s constructor, the load fails naming `n_ubatch` (`CApiQwen35.AUbatchTooSmallForTheDraftsRollbackFailsTheLoadAndTheProcessGoesOn` with the four measured sizes, `CApiInkling2.ADFlashDraftWithAUbatchTooSmallForTheRollbackFailsTheLoad`; both red before: the model loaded).
- [x] **B2** bug: --spec-draft-n-max 0 with a draft model aborts at the first generated token (GGML_ASSERT n_outputs_max, llama-context.cpp:2791): outputs sized n_parallel*(1+0), draft-simple/MTP/EAGLE3 push a token before checking n_max, get_n_draft_max ignores n_max. Engine infers draft-simple for a draft without type -> path exists only here. Measured. Do not infer / refuse n_max 0, or cap in update_slots. Done 2026-12-06: refused at load and at an embedded server's start for every type that drafts with a decoder (`draft_length_refusal`, `CApiDraft.ADraftOfNoTokensIsRefusedAndTheProcessGoesOn`). Not covered: a type the server's own models handler infers from the file (an MTP head, a DFlash family draft) in an embedded server, which the start sees as none.
- [ ] **B3** bug: DFlash/DSpark block drafts bounded by no batch (speculative.cpp:1480-1545, ignores dp.n_max which 0033 lowers): -np 2 -b 5 -ub 5 two requests -> "failed to add token"; --spec-draft-n-ubatch 2 (DFlash) / 1 (DSpark) -> non-causal assert (runtime toggle, 0036 decided at construction). Measured. Since b12982 (#30523) `decode()` returns -1 for that call instead of asserting, so the non-causal half no longer ends the process (the draft fails; not re-measured); "failed to add token" is common_batch's `GGML_ABORT` and stays. 0033 header/setBatchSize javadoc overclaim. Audit detail: fix = bound each block by dp.n_max and decode the blocks in groups that fit llama_n_batch / llama_n_ubatch(ctx_dft), or refuse at load when n_parallel*(n_max+1) exceeds the draft context's ubatch for block types; CApiBatchSize has nothing for B1-B3.
- [x] **B4** bug: --override-kv reaches the loader's hparams asserts: llama.block_count=int:0 / 1000, llama.expert_count=int:4 -> SIGABRT (llama-model.cpp:1616,1649-1661). Measured. Extends the TODO block_count item. Done 2026-12-06: `patches/0067` throws for every check of that block, naming the key (`CApiLoadErrors.HyperparametersOutOfRangeFailTheLoadAndTheProcessGoesOn`, an abort before). The per-architecture checks after it (a tensor's shape, `segments.size()`) still assert.
- [ ] **B5** bug/doc: context-creation failures report only "could not load model from given file path" (-np 300, -c -1, -ctk q4_0 -fa off, --embedding -ub 0); capture llama_init_from_model's error lines; refuse ub 0 with --embedding; ModelParameters.java:236 "default: 0" wrong (512). Measured.
- [ ] **B6** bug: empty LLAMA_ARG_LOG_FILE: upstream get_env_utf8 treats set-but-empty as set -> common_log_set_file(log,"") closes another model's file; env_is_set (jllama_engine.cpp:394) treats it as unset; argv --log-file "" dropped by take_log_file_option. Read.
- [ ] **B7** nit: has_mmproj_device_option misses --mmproj_device / --no_mmproj_offload spellings and MTMD_BACKEND_DEVICE / LLAMA_ARG_NO_MMPROJ_OFFLOAD (rpc_support.hpp:217-224,371-391). Read.
- [ ] **B8** bug (read, unmeasured): fixed-token non-causal image projectors (gemma3, gemma4v, SenseNova, DeepSeek4V) with small -ub: mtmd_helper_decode_image_chunk toggles non-causal at runtime and decodes in n_batch chunks -> non-causal assert. Since b12982 (#30523) `decode()` returns -1 there instead of asserting: the image request fails rather than the process (read, unmeasured).
- [x] **B9** nit (B report, 0045 notes): a NaN scale of --lora-scaled / --control-vector-scaled is accepted by stof; refuse it. Done 2026-11-29: `patches/0045` reads the scale with `parse_fname_scale` (the whole text, a finite number); `nan`, `inf`, `0.5x` and `1e99` are refused (`ScaledFiles.AScaleThatIsNoFiniteNumberIsRefused`, red before).

#### X1 -- test_c_api.cpp lines 1-8000 test quality (agent 24)

- [ ] **X1-1** test-gap/flake: exact text across batch shapes (F272 class): draft vs single-token (3616 CApiDraft plain draft, 3657 Qwen35, 5032 dspark, 5084/5097 DFlash2, 5217 two-slot DSpark); one batch vs -ub 1 exact content/top-3 (4651/4657 Zaya1, 4873 Inkling2, 5462/5468 Domyn). Near-ties measured (0.0014). Run both sides -ub 1 or compare logprobs with tolerance.
- [ ] **X1-2** test-gap: FP8 cache test (4410-4417) never shows the scales are applied (f8 arms check !empty only); restore (4442) without cache-reuse assertion.
- [x] **X1-3** test-gap: Mamba restore (4544/4559) no timings assertion -> passes if restore loads nothing. Done 2026-11-30: the model is loaded with `--cache-ram 0` (the host-memory prompt cache handed the state back after an erase, so even a restore that kept nothing passed) and the request after the restore must split the prompt as the third did (`cache_n`, `prompt_n`); red with the restored state erased again.
- [ ] **X1-4** hygiene: CApiAudio power-of-two death test leaks two temp GGUFs every passing run (child aborts before cleanup), FLAGS_gtest_death_test_style set globally (4175-4237). Measured.
- [ ] **X1-5** test-gap: "N slots at once" tests (4699, 4917, 5160, 5267, 6065) do not prove the requests overlapped.
- [ ] **X1-6** test-gap: blocking interrupt test (6289) does not prove the call was in flight (sleeps 500 ms).
- [x] **X1-7** test-gap (F272 rule): 2478 ARawCompletionWithMessagesRendersTheTemplatesSpecialTagsAsText compares 2nd/3rd requests across a cache hit without reuse assertion. Done 2026-11-30: the raw blocking answer and the stream must both take all of the prompt but its last token from the slot (`cache_n` prompt - 1, `prompt_n` 1) before their texts are compared.
- [x] **X1-8** test-gap: Domyn restore (5427-5432) compares text without equal prompt_n. Done 2026-11-30: measured, the third answer evaluates one prompt token and the one after the restore two (from a checkpoint); the text is compared between two restores of one split now, the first token's probabilities with the third within 1e-3, and the load has `--cache-ram 0`.
- [ ] **X1-9** nit: slot0.bin in the cwd asserted/removed (1281, 1311, 1398); ASSERTs before free/remove leak.
- [ ] **X1-10** nit: configure test leaves fixture at n_threads 1 / similarity 0.5 (1414-1421).
- [ ] **X1-11** nit: LLAMA_SERVER_WORKER_CMD left "" / set on ASSERT failure (6694-6702).
- [ ] **X1-12** test-gap: TheAttachedServerServesTheModelAndLeavesItUsable (6953) never sends HTTP (--port 0).
- [ ] **X1-13** nit: free-port probe race; AttachedServer ctor does not assert /health (6802-6826, 6178, 6719).
- [ ] **X1-14** nit: CApiLoadModes dio arm tests nothing on macOS (666-698); assert the direct-I/O log line where supported.

#### CI -- workflows, .github scripts, buildcheck (agent 23)

- [x] **CI1** bug: merge-native-artifacts.sh `read -r classifier dir lib _platform kind` reads 5 of 6 fields (optin column) -> kind is "module,no", the module-directory check never runs; a vendor runtime in a module artifact lands in jllama-extras.txt (System.load'ed). Measured with a fake tree. :65,:110. Add the field + a test of the script.
- [x] **CI2** bug: verify-patches-applied.sh checks stamp by name only (grep -qF "$name"), never the sha256; prints "tree dirty" for a non-git tree. Measured (zeroed hashes pass). :58,:66-74.
- [x] **CI3** bug: "Enable core dumps" ulimit -c in its own step (publish.yml:2979, java-tests.yml:78) does nothing for the later mvn step.
- [ ] **CI4** test-gap: nothing before publication proves the WebUI is embedded (CMake falls back silently to the stub, CMakeLists.txt:1084-1091); only post-release-webui.sh. Run it in the linux-x86-64 smoke row or fail configure under GITHUB_ACTIONS.
- [ ] **CI5** test-gap: langchain4j integration job and atmosphere-agent integration job (-Dsurefire.failIfNoSpecifiedTests=false) have no "tests ran" check; langchain4j exemption reason stale ("cold model cache"). (=K8)
- [ ] **CI6** test-gap: the publish jobs rebuild the AARs and nothing validates them before upload (publish.yml:3941,4064).
- [ ] **CI7** security: SCCACHE_WEBDAV_TOKEN at job level in ~14 build jobs that run third-party actions (ilammy/msvc-dev-cmd, jakoch, free-disk-space); move to the build step's env. Audit detail: the fix has two parts -- move the token into the build step's env AND gate the install step on a non-secret job flag: every Install sccache step is gated on env.SCCACHE_WEBDAV_TOKEN != '', so moving the token alone silently stops sccache from installing.
- [ ] **CI8** supply chain: brew install sccache unpinned on the shipped macOS build (publish.yml:2936,1697,1736); download + sha check.
- [ ] **CI9** test-gap: clang-format CI skips .h/.c and llama/src/test/c (test_c_abi.c 33, kquant_matmul.h 98 violations, measured).
- [ ] **CI10** bug: OpenVINO Windows step: failed vcpkg install passes ($LASTEXITCODE of the last call) (publish.yml:2682).
- [ ] **CI11** test-gap: build.sh:260 / build.bat:134 ctest c_abi with --no-tests=ignore; a lost registration passes silently. --no-tests=error for library-jar builds.
- [ ] **CI12** nits: smoke-rpc.sh:68 -le 1 passes with 0; smoke-agent.sh:100 grep '4'; "plain HTTP refused" passes when the server is dead (smoke-test-natives.sh:140, smoke-native-macos.sh:143); failure upload omits server-dir-*.log (publish.yml:3651-3660).
- [ ] **CI13** doc: build_cuda_linux.sh:19 (no set -e, comment wrong); publish.yml:677 SCCACHE_WRAP_NVCC comment; CUDA arch lists Linux/Windows equal but unchecked.

#### D -- Docs vs code (agent 31)

- [ ] **D1** doc: ModelParameters defaults wrong: setUbatchSize "0" (512, =B5), setKeep "-1" (0), enableSpecial "true" (false), setMirostat "PLACEHOLDER" (0), enableContBatching "disabled" (true), YaRN 0.0/1.0/1.0/32.0 (all -1).
- [ ] **D2** doc: InferenceParameters top-p 0.9 / min-p 0.1 (0.95 / 0.05).
- [ ] **D3** doc: patch 0049 header + docs/patches.md "ten graphs, seven abort, three controls" (12/8/4).
- [ ] **D4** doc: CLAUDE.md "mvn compile first to generate JNI headers"; "-DLLAMA_CURL=ON optional" (deprecated, ignored).
- [ ] **D5** doc: CLAUDE.md server.hpp references (Key Constraints, "three project C++ files").
- [ ] **D6** doc: test_c_abi.c links jllama llama ggml-base (CLAUDE.md:316 "llama and ggml-base only"); CMakeLists.txt:1311 "first and only test".
- [ ] **D7** doc: CLAUDE.md test_rpc.cpp (28 -> 34), test_common_log_callback.cpp (6 -> 7), 0015 row "protocol-v9" (v10).
- [ ] **D8** doc: CLAUDE.md example LlamaModelTest#testGenerate does not exist.
- [ ] **D9** doc/bug: NativeServer.getPort -p (=N7).
- [ ] **D10** doc: INVALID_ARGUMENT/INTERRUPTED descriptions narrow (jllama_api.h:68,70, c-api.md:84-85, llama-ffm README:39).
- [ ] **D11** nit: CHANGELOG:735 TtsParams.TheSevenPipelines... -> TtsSpeakerReference.

#### Y -- other C++ tests + src/test/c (agent 27)

- [x] **Y1** bug (=J1/Lg1): JSON log invalid UTF-8 -> std::terminate; test_log_helpers has no non-UTF-8 case. Measured.
- [ ] **Y2** bug: vec_to_jarray_impl ThrowNew over a pending OOM (jni_helpers.hpp:265-268), pinned by the mock (test_jni_helpers.cpp:654-661,718-725).
- [x] **Y3** bug: jint_array_to_tokens_impl no null array / null elements check (jni_helpers.hpp:131-137); decode((int[])null) crashes the JVM. Read.
- [ ] **Y4** test-gap: test_moe_repack slot -1 zero check only on the generic path; fresh zeroed 64 MB contexts make a dropped memset invisible; same in test_scaled_matmul:415. Pre-fill mem_buffer with NaN.
- [ ] **Y5** test-gap: test_rpc "port free again" proves nothing on Windows (SO_REUSEADDR); require connect refused. Audit detail: the 'bind failed, try the next port' probing does not work on Windows either; under ctest -j4 two processes can share a port (test_rpc.cpp:199-222). test_rpc_comm.cpp is better because it also requires connect to be refused.
- [ ] **Y6** nits: kolibri discriminator only seed 1/renorm off; test_rpc.cpp:536 pins "OFF" (upstream refuses it); K2 tests pin the whole thinking_end_tags vector; test_native_server_cors destructor UAF on failure path, port race.
- [ ] **Y7** doc: test_wire_contracts.cpp:176-179 trainer IT "gated on property no CI sets"; test_json_helpers.cpp:678 enum->bool stale; test_jni_helpers.cpp:15-16 function locations.

#### JT -- core Java test suite (agent 28)

- [x] **JT1** bug (CI guard): --min-executed 1800 (publish.yml:3007, java-tests.yml:121) below a run without models (~2330 of 2790); raise to ~2600 or cap skipped. Measured. CLAUDE.md numbers stale.
- [ ] **JT2** doc/test-gap (comment corrected 2026-11-29; the all-skipped check per class still open, it needs the list of the classes CI skips whole per platform): verify-test-counts.sh check 1 premise wrong (surefire 3 reports @BeforeAll-aborted classes as all skipped, not tests=0); fail classes all-skipped by TestAbortedException except a list.
- [x] **JT3** test-gap: LlamaParameterProperties never runs (name matches no surefire pattern); asserts toString not toJson. Measured.
- [x] **JT4** test-gap: testDrySamplingAltersRepetitiveGeneration compares across a cache hit (LlamaModelTest.java:159-188).
- [ ] **JT5** test-gap: IdleSleepWakeIntegrationTest / NativeServerAttachSleepIntegrationTest never assert the model slept. Audit detail: assert that the 'entering sleeping state' line was logged at least once, using setLogger in try/finally, as CApiSleep does.
- [ ] **JT6** test-gap: NativeServerAttachClosedModelIntegrationTest:79-88, RpcServerTest:106-109 leak the single-instance server on regression (one fork).
- [ ] **JT7** test-gap/nit: ConfigureParallelInferenceTest asserts only "no exception"; ErrorHandlingTest:323-330 contains("n_threads") matches n_threads_batch.
- [x] **JT8** nit: LlamaModelTest.testReRanking dead (@Disabled, no @Test).

#### GN -- tiny model generator (agent 26)

- [ ] **GN1** test-gap (most serious): every 1-D tensor is 1.0 (tiny_llama_gguf.hpp:76) -> ZAYA1 exp_probs_b bias, cca_temp, DSpark ctx_mix/markov_ctx_mix (rms_norm cancels), all norm weights (q_norm vs k_norm, Domyn K-norm-with-weight), intended-noise biases unobservable. Separate rng for 1-D, noise for biases, 1+noise for norms, explicit ones(). Audit detail: the hy_v3 MTP block omits the optional nextn.shared_head_norm real checkpoints carry (hy-v3.cpp:86, fallback at 344-346), so the fallback path is always taken; with every norm weight 1, the wrong norm (q_norm/k_norm, post_attention/post_ffw, hy_v3 output_norm instead of shared_head_norm) computes the same result.
- [ ] **GN2** test-gap: gated delta net K heads == V heads (GDN_HEADS both, hpp:393,436-437,1772,1798); repeat-interleave branch never runs; ssm_a uniform. Audit detail: ssm_dt.bias is all ones too; fix = time_step_rank 4 and group_count 2 (inner size 32), with distinct per-head A values.
- [ ] **GN3** test-gap: Gemma 4 rope_freqs all ones (converter writes 1.0*n_rot + 1e30*n_unrot); freq_base == freq_base_swa. Audit detail: write the converter's pattern (e.g. 1 of 4 dimensions rotated), plus freq_base 1e6 and freq_base_swa 1e4.
- [ ] **GN4** test-gap (=X1-2): FP8 KV scales powers of two, f8 asserts only !empty; compare scaled-vs-plain f8 probs, saturating scale.
- [ ] **GN5** doc/test-gap: llava "two-layer" encoder runs one layer (loop il < n_layer-1); V_LAYER 3 or fix comment.
- [ ] **GN6** hygiene: tests leak into /tmp (measured 916 entries, 1.6 GB): CApiAudio death test (=X1-4), helper early return -1 (4183-4185), CApiNonAsciiPaths .shards dirs (14420-14462), killed runs.
- [ ] **GN7** nit: failed writes cleaned up only in the default writer (split branch hpp:903-908, ~25 writers).
- [ ] **GN8** nit: Cohere2 swa() has no full-attention layer (2 layers, pattern 4 -> both sliding).

#### CM -- CMake build (agent 22)

- [ ] **CM1** test-gap: "Linux: GGML_OPENMP OFF" force tests OS_NAME before it is computed (CMakeLists.txt:257, 183, 265 vs 768-799): test-cpp-linux-x86_64 and test-source-archive (no -DOS_NAME) build with OpenMP, unlike every shipped Linux library. Key on CMAKE_SYSTEM_NAME or move OSInfo up.
- [ ] **CM2** bug (local): editing/adding a patch does not reconfigure (no CMAKE_CONFIGURE_DEPENDS on patches/*), build keeps the old tree; a later reconfigure fails "FRESH build directory". GLOB CONFIGURE_DEPENDS + reset a FetchContent-owned tree.
- [ ] **CM3** latent bug: applier on a non-git tree nested in another work tree: rev-parse succeeds in the outer repo, git apply applies nothing, stamp with empty-diff hash. Measured. Require --show-toplevel == LLAMA_SRC; fail on empty fingerprint after applying.
- [ ] **CM4** bug: tree fingerprint depends on git config/version (diff.noprefix etc.) -> false fail. Measured. git -c core.abbrev=40 diff --no-ext-diff --no-textconv --full-index --src-prefix=a/ --dst-prefix=b/.
- [ ] **CM5** test-gap: check-prefetch-byte-offset passes on a missing file / 0 calls / "_mm_prefetch (" spelling; require 4 calls, glob arch/x86/*.
- [ ] **CM6** test-gap: check-aligned-free-pairing no floor (0 sources pass), skips headers (ggml-impl.h); refuse free(buffer->context) in amx.cpp.
- [ ] **CM7** test-gap: check-backward-ops holds case labels only, not the asserts inside supported cases mirrored by 0044's walk; hash the asserts of ggml_compute_backward.
- [ ] **CM8** nit: CMAKE_C_COMPILER_ID empty at top scope (project(jllama CXX)) -> llama_compiler() " " in modular jars ("built with   for"). Measured. Use CXX vars / enable C.
- [ ] **CM9** doc: GGML_NATIVE forced OFF everywhere (CMakeLists.txt:302): the "host-native" macos-26 job is not native; CLAUDE.md macOS table wrong; -DGGML_NATIVE=OFF in publish.yml redundant.
- [ ] **CM10** doc: CLAUDE.md "a version bump in an existing build dir yields a clean tree" wrong (git update stashes and pops the patched tree).
- [ ] **CM11** nit/bug: dead code after module-only return() (:1210, :1266); Metal block :1301 tests deprecated LLAMA_METAL and copies a non-existent ggml-metal.metal path (GGML_METAL_EMBED_LIBRARY=OFF ships no shader); CLAUDE.md -DLLAMA_CURL/-DLLAMA_METAL deprecated (=D4).
- [ ] **CM12** nit: jllama_api.h copied at configure time only (file(COPY), :1130) -> stale after an edit.
- [ ] **CM13** nit: module-only cl.exe builds miss upstream's /utf-8 (em-dash in ggml-opencl.cpp log strings as cp1252 0x97).

#### X2 -- test_c_api.cpp 8000-end test quality (agent 25)

- [x] **X2-1** test-gap (F272 rule): CApiMtp.ASlotOfAModelDraftingWithItsMtpBlockIsSavedAndRestoredWhole (13229-13263) compares the first answer with one after a cache hit (measured n_past 10); slot never erased before restore; no check that MTP still drafts after restore. Audit detail: assert timings.cache_n == prompt_tokens-1 and prompt_n == 1 after the restore, and that n_draft_tokens_total grows. Done 2026-11-30: the answer to compare with comes over the cached prompt (`cache_n` = prompt - 1), the slot is erased before the restore, the answer after it must take the prompt from the restored slot (`cache_n` prompt - 1, `prompt_n` 1) and, with `draft-mtp`, report drafted tokens (`timings.draft_n`); red with the restored state erased again.
- [ ] **X2-2** test-gap/bug: s390x: base64 embeddings (12511/12565 memcpy host order) and realtime PCM16 in/out (8850, 8888, 9188; upstream server-common.cpp:1745, server-realtime.cpp:397, pcm_f32_to_s16) are host order -> the shipped s390x jar sends big-endian; tests share the assumption. Encode/decode LE in tests, then patch or document.
- [ ] **X2-3** test bug: AnOptimizerStateThatDoesNotFitInMemoryFailsTheRun writes the 168 MB model + sets the env var before the RLIMIT_AS probe; skip leaves both (qemu); later death tests get the wide model. 16000-16007.
- [ ] **X2-4** false-red risk: thread_stacks() uses hardware_concurrency, trainer starts cpu_get_num_math() threads; on ~24-core SMT hosts the state fits and the test fails. Audit detail: call pthread_setattr_default_np with a small stack, or estimate the stacks from cpu_get_num_math()+2.
- [x] **X2-5** flake risk: Qwen3-TTS exact frame counts on the backbone that can end speech (TopPAndTheRepetitionPenaltyReachTheSampler 16 frames, ASynthesisIsAWavOfWholeFramesAt24kHz 10 frames); use the ends=false backbone. Done 2026-11-30: the `CApiQwen3Tts` fixture loads the backbone that cannot end its speech (`write_tiny_qwen3tts_gguf(prefix, false)`), so every synthesis of the suite runs to its frame cap.
- [ ] **X2-6** test-gap: ClosingALogSinkLeavesADisabledLogDisabled (16832) only checks "loading model" absent (no positive control); LogDisableAfterTheLogFileStillDisablesTheLog sleeps 300 ms.
- [ ] **X2-7** nit: TheLogPrefixAndTimestampOptionsOfTheArgvTakeEffect does not check --no-log-prefix for the load.
- [ ] **X2-8** nit (=X1-13): free-port probe-release-reuse race. Audit detail: let the C API report the bound port of a server started with --port 0, or retry the start.
- [x] **X2-9** (already so in commit 228f0a4f: both answers are asked with cache_prompt false; the audit read an older working tree) test-gap (F272 rule): CApi.QuantizingOverTheFileOfALoadedModelLeavesThatModelAnswering compares greedy_answer(model_) before and after on the same model; in a fresh ctest process the second call is a prompt-cache hit. Compare without the prompt cache or against the cached pair.

#### A -- Android AAR + app (agent 32)

- [ ] **A1** bug: OpenCL AAR inert for targetSdk >= 31: libggml-opencl.so needs vendor libOpenCL.so, not declared via <uses-native-library android:name="libOpenCL.so" android:required="false"/> (manifest llama-android/src/main/AndroidManifest.xml:17 shared). Measured in the AAR; the Android 12 rule from memory. Own manifest for the OpenCL AAR.
- [ ] **A2** bug: CPU AAR classes.jar carries Gradle's previous-compilation-data.bin (24515 bytes, measured): from(compileAndroidClasses) takes all outputs (build.gradle.kts:232); use destinationDirectory + CI check of classes.jar entries.
- [ ] **A3** bug/doc: backend diagnostics invisible on Android: score_module_by_soname drops dlerror(), registry line via common_log fprintf (discarded), before setLogger (backend_modules.cpp:69-80,107-112). __android_log_print + dlerror.
- [ ] **A4** app bug: Load session enabled while a reply streams (MainActivity.kt:215, ChatViewModel.kt:512-527) -> restored history overwritten / model closed under the stream.
- [ ] **A5** app bug: openModel builds the new model before closing the old; failure leaves the old resident; reload doubles peak memory (ChatViewModel.kt:295-343).
- [ ] **A6** app bug vs spec R8.2: every picked model is current-model.gguf, so "re-open if different" never fires; modelName never compared.
- [ ] **A7** app bug/doc: default jllamaVersion "5.1.0" cannot compile the app (needs MediaRetrieverVideoDecoder, 3-arg LlamaModel ctor) (app/build.gradle.kts:17). Derive from ../pom.xml. Measured.
- [ ] **A8** spec gap: R12.1 "in either order" impossible (projector picker only before the model).
- [ ] **A9** test-gap: no minified (R8) build runs on a device (connectedDebugAndroidTest only). Audit detail: testBuildType set to a minified type.
- [ ] **A10** test-gap: API 28 floor never executed (emulators API 30); compile against platform 28 or an API 28 row.
- [ ] **A11** doc: NativeServer.java:72-75 "on Android use OpenAiCompatServer" (ART lacks com.sun.net.httpserver), "No SSL"; raw UnsatisfiedLinkError on Android -> refuse clearly. (=N6/P8)
- [ ] **A12** doc/nit: AAR carries no jllama-build.txt / sbom -> getJllamaBuildInfo() empty on Android.
- [ ] **A13** nit: publish.yml:1229,1291 library lists omit libllama.so/libmtmd.so; ConsumerSmoke.java:14 "never installed on a device" stale.
- [ ] **A14** doc/possible bug (low confidence): MediaRetrieverVideoDecoder returns no video when METADATA_KEY_VIDEO_FRAME_COUNT missing (Matroska/WebM?); rotation branch untested. Audit detail: fall back to getFrameAtTime with start() returning true.

#### SEC -- Security (agent 30)

- [x] **SEC1** bug high: jllama_imatrix_merge writes through a file-controlled pointer: merge never checks sums.size() % counts.size(); save() memcpys the whole vector over the next tensor struct and writes counts->data[i] (imatrix_engine.cpp:205-213, 252-256, 401-437). Measured: fault at rdx=0x4141414141414141; SIGSEGV; legacy SIGFPE (per_matrix 0). Refuse like load_importance_matrix (jllama_engine.cpp:2047); crafted-GGUF test.
- [x] **SEC2** bug medium (upstream; refused by the engine's pre-check, no patch): imatrix loader reads .in_sum as F32 whatever its type (common/imatrix-loader.cpp:201-204): I8 in_sum -> heap over-read, SIGSEGV via merge and quantize. Measured. Patch type check + test.
- [ ] **SEC3** bug low-medium: failed model download puts URL credentials + signed query into the exception (jllama_engine.cpp:770-771 wraps download.cpp:914). Measured. Mask userinfo/query.
- [ ] **SEC4** bug low: agent WebAccessGuard.isLoopback accepts any Host starting "127." (127.attacker.example) (WebAccessGuard.java:173). Parse dotted quad; tests.
- [ ] **SEC5** security low: agent cookie is the bearer token, not port-scoped (WebAccessGuard.java:89-91). Audit detail: fix = do not use a cookie for the credential; keep the token in sessionStorage and send it per request or per WebSocket connect, or document the limitation.
- [ ] **SEC6** hardening: OpenAiServerCli --api-key only on the command line; add --api-key-file / LLAMA_API_KEY.
- [ ] **SEC7** nit: 0021 refusal echoes the adapter path from the file unbounded (patch :146); file name only, strip control chars.

#### DC -- Patch drop-checks vs upstream (agent 35)

- [ ] **DC1** doc medium: 0006 drop-check "none of this is upstream's yet" false: upstream has llama_server(params, argc, argv) and llama_server_terminate() since b9927 (#24948); applied literally it says drop -> loses mutex/reset (the SIGSEGV), resolve_model=true, GC start, backend/NUMA init, skipped flush. Rewrite header + CLAUDE.md row with the real criterion.
- [ ] **DC2** doc/test-gap medium: 0035 on Windows: read_raw throws past EOF since b12232 (#26014) -> patch branch dead on Windows; header/CLAUDE.md "POSIX and Windows alike / red on every platform" wrong. Audit detail: new drop criterion -- once POSIX reads past the end throw too.
- [ ] **DC3** doc low: 0036 applies only after 0034 (measured); base headers (0014, 0034, 0038, 0044) name no dependents (0040, 0036, 0039, 0050).
- [ ] **DC4** doc: CLAUDE.md 0014 row "no other patch touches common/log.cpp" (0027, 0040 do).
- [ ] **DC5** bug medium: EAGLE-3 / DFlash draft built for a larger target aborts at load (speculative.cpp:608 GGML_ABORT target layer id > n_layer; DFlash :1119 GGML_ASSERT lid <= n_layer). Read. Extend 0038 to throw.
- [ ] **DC6** doc low: 0018 / 0023 drop-checks read "no grep hit" as fixed; positive evidence instead; 0018 header line ggml-backend.cpp:2464 -> 2920.
- [ ] **DC7** nit: 0008: inherited LLAMA_APP_CMD inserts "serve" at args[1] (server-models.cpp:344-349); JVM worker gets it. Audit detail: when LLAMA_SERVER_WORKER_CMD is set, also drop the injected app_cmd.
- [ ] **DC8** test-gap low: --log-prompts-dir narrow paths on Windows (arg.cpp:4020, server-context.cpp:5320) not in 0039.
- [ ] **DC9** nit: 0025 header says checkpoint appendix untested (it is since 2026-11-11).

#### MM -- Multimodal + video decoder (agent 36)

- [x] **MM1** bug high: WAV with one sample aborts (mtmd.cpp:2223 GGML_ASSERT(buf.size() > sizeof(float)); mtmd-helper.cpp:445-458 passes 1): chat input_audio, raw multimodal_data, transcription, TTS speaker reference (tts_engine.cpp:183) -> any HTTP client kills the JVM. Measured (ultravox, qwen3a, Qwen3-TTS; 2-3 samples give 500 for a request fault). Patch + guards.
- [x] **MM2** bug high: rendered chat prompt ending with a media marker aborts (server-context.cpp:4644 GGML_ASSERT(batch.size() > 0)); engine guard only on the raw prompt object (jllama_engine.cpp:1082-1088). Measured (template without trailing text). Check in configure_multimodal_task_impl / patch process_mtmd_prompt (also NativeServer).
- [ ] **MM3** bug/design medium: media decoded on the single inference worker (tokenize_cli_input): measured first chunk of another slot after 1707 ms vs 1 ms; Java VideoDecoder calling the model deadlocks; close() waits for the decode. Docs (VideoDecoder.java, CLAUDE.md) understate.
- [x] **MM4** bug medium: a video as TTS speaker reference leaks a live ffmpeg child (tts_engine.cpp:183-193 drops wrapper.video_ctx). Measured 3 children after jllama_tts_free. Upstream /tts too.
- [ ] **MM5** bug low: raw multimodal prompt in array form refused with "model does not support multimodal" (jllama_engine.cpp:1065,1095). Measured.
- [ ] **MM6** doc low: WebP images need ffmpeg (decoded via the video decoder); Android host decoder gets WebP; ContentPart.java:150-160, README.
- [ ] **MM7** hardening low: no video frame cap before the context check (expand_lazy_bitmaps keeps every frame); cap in video_decoder_host::read_frame. Audit detail: the host-decoder cap does nothing for the ffmpeg path desktop users run; also pre-check duration x fps x size through mtmd_helper_get_media_meta for ffmpeg.
- [ ] **MM8** nit: ContentPart.imageBytes accepts any MIME type (upstream refuses non image|video|audio data URIs).
- [x] **MM9** bug high (second half of MM2): NativeServer's routes reach upstream's process_mtmd_prompt without the engine's check, so an HTTP client whose chat prompt the template renders ending with its media marker still kills the JVM (GGML_ASSERT(batch.size() > 0), server-context.cpp:4644). Patch upstream's prompt path (or refuse in oaicompat_chat_params_parse) + a NativeServer test.
- [ ] **MM10** bug low (MM report, finding 2): a prefilled final assistant message ending in an image does not abort, but the continuation drops the marker and the request is refused with an unhelpful 400 'Failed to tokenize prompt' (CT report: a marker-count error). Name the cause.
- [ ] **MM11** bug (second half of MM4/ME1): upstream's /tts handler (server-context.cpp:7266) leaks the video decoder of a video given as the speaker reference in NativeServer (a running ffmpeg child, pipes, a feeder thread per request), as the engine did before tts_engine.cpp took mtmd_helper::video_ptr. Patch upstream's handler + a NativeServer test.
- [ ] **MM12** bug (rest of MM1): a speaker reference of 2 or 3 samples gives JLLAMA_STATUS_ERROR 'failed to set TTS input ...' (tts_engine.cpp:312-314), a 500 for a request fault; it should be INVALID_REQUEST (400).

#### CT -- Chat/completion semantics through the engine (agent 37)

- [ ] **CT1** bug medium: completion/chat routes never check upstream's has_cap_chat gate (server-context.cpp:5447-5450 answers 501): TTS-only pair or Voxtral Realtime backbone runs generation via C/JNI/FFM (jllama_engine.cpp:1236,1266). Read. Refuse when !has_cap_chat; CApi case with ZONOS3/Pocket pair via --mmproj. Audit detail: refuse in blocking_completion / streaming_request / infill (and its stream) when !meta.has_cap_chat; a backbone without an LM head gives get_logits_ith a null result in release builds (llama-context.cpp:1160-1166), which the sampler dereferences.
- [ ] **CT2** bug/perf medium (=MM3): multimodal chats: task is CLI, tokens empty when apply_chat_session computes message_spans -> no user-start checkpoints; media decoded on the worker. Tokenize eagerly on the caller. Audit detail: minimum fix = carry the session's delimiters and recompute the spans in tokenize_cli_input; doc: the raw path with messages posts no session, so it has no spans either.
- [ ] **CT3** divergence: /v1/completions refuses suffix, best_of, echo:true via oaicompat_completion_params_parse (dead upstream since b7090 #17216); attached NativeServer ignores them. Keep + document. Audit detail: also queue an upstream issue (by policy recorded under "Upstream submissions") saying that #17216 lost this validation.
- [ ] **CT4** (=MM5) raw multimodal prompt in an array.
- [ ] **CT5** bug low: raw completion with messages: logprobs:true -> n_probs 1 (chat path 20); echo, reasoning_format dropped silently (not in CHAT_ONLY_FIELDS) (jllama_engine.cpp:1557,1621-1660).
- [ ] **CT6** doc: jllama_api.h:223-229, c-api.md:42,154 streamed chunk shape (array of deltas, may be empty); chat_completions_stream_request does not force stream:true (completions_oai does).
- [ ] **CT7** nit: jllama_json_schema_to_grammar("{}") any-value grammar vs request json_schema {} -> {"type":"object"}.
- [ ] **CT8** test-gap: no C test of streamed tool calls; continuation fields on the chat path; CApiStructured json_object, json_schema+grammar refused, streamed, raw messages+json_schema on a thinking template; chat:false pair; multimodal SWA checkpoints. Audit detail: on that template the raw path forces JSON inside the open <think>, while the chat path's session grammar allows reasoning first; patch 0048's named choice with a specialised parser is tested blocking only (CApiChatTokens:17885).

#### ME -- Native memory and ownership (agent 34)

- [x] **ME1** bug high (=MM4): a video as TTS speaker reference leaks ffmpeg child, pipes, feeder thread, file copy per call (tts_engine.cpp:183-193). Measured fds 3->9, 3 children after free. Upstream /tts same.
- [x] **ME2** bug medium: failed TTS load leaks the whole engine when the backbone's chat template does not parse (raw new at tts_engine.cpp:50; common_chat_templates_init throws), error "std::exception" (sliced rethrow). Measured ~12 MB per attempt. unique_ptr + wrap the template error.
- [x] **ME3** (=SEC1) imatrix merge sums % counts crash.
- [ ] **ME4** test-gap: no sanitizer/leak job; test-side leaks reusing one Owned (CApiStatic.JsonSchemaToGrammarNeedsNoModel, AnAllOfOverNumbers...).
- [ ] **ME5** nit: OOM ownership gaps: jllama_tts_voices / jllama_rpc_server_devices copy_out partial; api_video_decoder before the host (release not exactly once on bad_alloc); new opened{} in the open callback; rpc_serving_scope outside the try (jllama_api.cpp:838) -> terminate.

#### CC -- Cross-cutting concurrency (agent 29)

- [ ] **CC1** bug medium: the whole common_params_parse (incl. --api-key-file getline to EOF, -f, -sysf, --grammar-file, ... read_file) runs under registry_mutex + g_common_log_mutex (jllama_engine.cpp:686-693, 614-622): a FIFO / open stdin blocks every load, server start, setLogger, RpcServer start, TTS/trainer load. Read file options before the locks or lock only for the options that need it.
- [ ] **CC2** bug low-medium: rpc_proc (jllama_api.cpp:853,868,916) and cpu_proc (jllama_engine.cpp:1321-1338) read ggml's backend registry without registry_mutex; RpcServer.awaitListening polls every 10 ms while a --rpc load pushes. Cache the proc addresses / lock.
- [ ] **CC3** bug low: first TTS/trainer fit scope saves ggml's default logger; a concurrent first LlamaModel load installs the keeping logger; the scope end restores default -> reasons lost for good, llama lines bypass common_log. Install in load_backend_modules / before every fit, or 0041 setter (also Lg9).
- [ ] **CC4** test-gap: the CApiLoadErrors flake cause not found (traced, 37 pinned iterations); join with a deadline, print counts, TIMEOUT property in gtest_discover_tests.
- [ ] **CC5** doc: rpc_support.hpp:337-340 "Takes no lock" while holding registry_mutex across connects.
- [ ] **CC6** nit: wake_server writes jctx->vocab from every thread (formal data race, TSan).

#### WN -- Windows code paths (agent 33)

- [ ] **WN1** perf bug: Windows arm64 CPU jar built for plain ARMv8.0 (GGML_NATIVE off, no GGML_CPU_ARM_ARCH; clang-cl defines NEON only): no DOTPROD/FP16/I8MM (publish.yml:1919, :2905). Measured in run 45555863304's log; Graviton armv8.0_1 116.6/43.3 vs armv8.2_2 271.4/61.6. Pass -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16 to both jobs (test_moe_repack stops skipping).
- [ ] **WN2** process: no Windows toolchain compiled the last 63 commits (last Windows build at 83946437); dispatch Publish before release.
- [ ] **WN3** bug Windows: every load's common_init() sets the console to UTF-8 (SetConsoleOutputCP/SetConsoleCP), outliving the JVM; Java keeps the start code page. Skip common_init (check-common-init pins it) or save/restore, or document.
- [ ] **WN4** doc: c-api.md:132-134 jllama.lib / LoadLibrary advice fails (imports ggml-base/ggml/llama/mtmd resolved from exe dir/PATH). Document PATH / LoadLibraryExW flags / preload order.
- [ ] **WN5** test-gap: the OOM guards of 0050/0051 run only on Linux; Windows Job Object memory limit in the death-test child.
- [ ] **WN6** test-gap: generator and tests pass .string() (ANSI) paths to UTF-8 APIs (~20 sites); %TEMP% under a non-ASCII user name breaks them. u8string helper.
- [ ] **WN7** risk (read): the log worker detaches from the JVM in a TLS destructor (loader lock on MSVC) -> possible deadlock on every setLogger swap. Audit detail: detach outside DllMain on Windows, by attaching per line as before 5.2.x or by detaching explicitly before the worker exits.
- [ ] **WN8** nit: check-common-init.cmake / check-backward-ops.cmake assume LF (autocrlf=true local checkouts fail falsely); normalise CRLF.
- [ ] **WN9** nits: dead MODULE_ONLY branches (=CM11); jllama_api.h MinGW branch exports nothing; smoke-test-natives.ps1 unquoted paths with spaces; FinetuneTrainsTheRandomModelAndRefusesABadConfig "/dev/null" refused on Windows for the output.

#### AB -- After the b12844 bump: surface parity, guards, routes (agent "absolute state")

- [ ] **AB1** bug: the engine ignores `embd_normalize` (request field and `--embd-normalize`): `embed()`/`embeddings()` (jllama_engine.cpp:1769,1835) never set `task.params.embd_normalize`; upstream reads the CLI default then the field (server-context.cpp:6970-6991). Measured: L2 1.0 with `-1` through the C API, 60.12 through an attached NativeServer. Fix + CApiBert case (-1: L2 != 1; 1: abs sum 1), Java option.
- [ ] **AB2** not-exposed: embeddings of typed content (`{"content":[...]}`, #29556) refused by the C API (tokenize_input_prompts with nullptr mctx, jllama_engine.cpp:1820); upstream dispatches to tokenize_oai_content_array. Port + CApiVision case.
- [ ] **AB3** doc/API: `ContentPart.videoUrl` promises `file://` below `--media-path`, which Java cannot set (no MEDIA_PATH ModelOption); attach mode freezes chat_params.media_path at load. Setter + test, or drop the sentence.
- [ ] **AB4** not-exposed: model-level options read at load, unsettable from Java and ignored by attach mode: `--ui-config(-file)`, `-rea/--reasoning off`, `--(no-)prefill-assistant`, `--reasoning-preserve`, `--skip-chat-parsing`, `--chat-template-file`, `--log-prompts-dir` (server-context.cpp:1719-1777).
- [ ] **AB5** not-exposed (decide + record): 125 of 271 server options have no ModelOption/ModelFlag; useful ones: `-ot/--override-tensor` (+draft), `--cpu-moe` (+draft), `-fitt`, `-fitc`, `--no-host`, `--(no-)repack`, `--op-offload`, `--image-min/max-tokens`, `--mtmd-batch-max-tokens`, `--spec-draft-type-k/-v`, `--spec-draft-threads[-batch]`, `--spec-draft-n-ubatch`, `--spec-draft-p-split`, `--spec-draft-hf`, the 12 `--spec-ngram-*` knobs, `-lcs/-lcd`, `-bs`, `-r`.
- [ ] **AB6** test-gap: NativeServer routes no test sends a request to: `/v1/stream` (GET/DELETE), `/v1/streams/lookup`, `/lora-adapters`, `POST /slots/:id`, `/tokenize`, `/detokenize`, `/embeddings`, `/rerank*`, `/infill`, `/v1/completions`, `/tts`, `/v1/audio/speech`, the token-count routes, `/v1/systemone`, router `POST`/`DELETE /models`. Probe answered correctly; a parameterized attached case per route group.
- [ ] **AB7** not-exposed: RouterClient lacks `POST /models` (download), `DELETE /models`, `GET /models/sse`; the download-role worker is never run in a test.
- [ ] **AB8** not-exposed: `/v1/audio/transcriptions` only through NativeServer (no C/JNI/FFM call, no OpenAiCompatServer route).
- [ ] **AB9** not-exposed low: Java never calls `jllama_api_version`; `warnOnForeignBuild` compares only the llama.cpp tag (two jllama versions on one tag mix silently; on Android the only version source). (F9 is the FFM half.)
- [ ] **AB10** test-gap: patches/0053's instance-role hunk unguarded (the guard starts router servers only). Add single-model server rounds.
- [ ] **AB11** test-gap low: success paths of `jllama_tts_synthesize` / `_voice` / `_temperature` untested (only null refusals, test_c_api.cpp:7988-8005).
- [ ] **AB12** test-gap low: `LlamaModel.chatCompleteAsync` / `chatCompleteTextAsync`, `FfmNativeServer.setWorkerCommand` untested.
- [ ] **AB13** nit/API: tokenization always parses special tokens (jllama_engine.cpp:1887); upstream `/tokenize` takes `parse_special`. A host cannot tokenize untrusted text without control tokens.

#### UP -- After the b12844 bump: the upstream delta b12723..b12844 (agent "upstream delta")

- [ ] **UP1** bug: a boolean JSON schema (#32908) works in the converter only. Chat path: `"json_schema": true` -> INVALID_REQUEST "Failed to initialize samplers: std::exception" (any-value grammar rejects the generation prompt; sampling.cpp:309-318 slices the message); `response_format.json_schema.schema: true` and `false` are accepted unconstrained (parsers count a format only when `is_object()`, chat-auto-parser-generator.cpp:84,130). OpenAiRequestMapper.java:282 drops a boolean. Patch next to 0042 (true -> {}, false refused), mapper accepts booleans, CApiStructured cases. Measured.
- [ ] **UP2** doc: README:1527-1529 "any upstream rpc-server works" is wrong: protocol majors refuse each other (6.0.0 = v8, this branch v10), and since #28898 an older 10.0.x server silently computes FP8/NVFP4/`<matrix>.scale` matmuls without the scale. "Same llama.cpp build on both ends"; add the scale case to the protocol-skew TODO entry.
- [ ] **UP3** bug low: attached server `/props` says `cors_proxy_enabled: true` (model's `--ui-mcp-proxy`) while 0007's `/cors-proxy` stub answers 403; `--no-ui` in the attach argv still `ui: true`; `--ui-agent`/`--ui-config` in the attach argv silently dropped. Report false when attached / take `ui` from the HTTP params, or log route-level flags. Measured.
- [ ] **UP4** test-gap: RAON-1-mini pre-tokenizer (#32176, `tokenizer.ggml.pre = raon`, NFC in the BPE session) untested; measured working (1234567 -> 1|234|567; e + U+0301 -> é). CApiTokenizers case.
- [ ] **UP5** test-gap: DFlash2's softcap-after-correction and `tok_norm` (#33073) invisible to CApiInkling2's guard (target checks every draft). Pin accepted count / drafted ids, or probabilistic with a fixed seed, softcap_post on/off.
- [ ] **UP6** test-gap: TANH backward (#32136) admitted by 0044 without a finite-difference case; add a `ggml_tanh` graph to the gradient harness.
- [ ] **UP7** test-gap: RWKV6/7 state reads rewritten (#30139) and a new graph-reuse condition; the generator writes no rwkv6/rwkv7 model.
- [ ] **UP8** test-gap: `ui_agent` in router mode (server-models.cpp:2119) untested.
- [ ] **UP9** doc: TODO.md "the generator writes no such model" for `draft-dflash2` is stale (write_tiny_inkling2_dspark_gguf(..., dflash2=true) since b12785).
- [ ] **UP10** nit: NativeServer.main does not handle CTRL_BREAK on Windows (#32080: llama-server shuts down on it; the JVM prints a thread dump). Document or handle Signal("BREAK").

#### DL -- After the b12844 bump: java-llama.cpp's delta since ff107aaa (agent "branch delta")

- [x] **DL1** bug: staged output replaces a symlinked target with a regular file (the link target keeps the old content) and drops the file's mode (0444 -> 0644): output_file.hpp:83, for quantize, quantize_target, imatrix, merge. Measured. Stage next to the resolved target, copy permissions, symlink case; document the staging and the refusals in jllama_api.h:428-483 and LlamaQuantizer Javadoc.
- [ ] **DL2** not-exposed: the loader's reason reaches `jllama_model_load` only; TTS (tts_engine.cpp:68), trainer (train_engine.cpp:161), imatrix (imatrix_engine.cpp:321) give the bare message. Move load_error_scope/keep_llama_log_errors into a shared header, test per engine with a non-GGUF file. Measured.
- [ ] **DL3** test-gap: imatrix staged output has no guard that fails without it (the cited test's failed-run half cancels before the old code opened the output); merge staging untested. RLIMIT_FSIZE death-test child for jllama_imatrix and both merge formats.
- [x] **DL4** doc + dead code: llama-quant does check its ofstream (`fout.exceptions(failbit)`, llama-quant.cpp:3587, since #10902); the quantizer's `gguf_file_is_complete` branch is unreachable, and the texts (jllama_engine.cpp:2283, gguf_file_check.hpp:8, CHANGELOG) say otherwise. Under RLIMIT_FSIZE the message is "basic_ios::clear: iostream error". Map it to "could not write '<out>' (a full disk or a file size limit?)", RLIMIT_FSIZE quantize test. Measured. Done 2026-12-06: the quantizer names the output and the cause for a stream failure ("could not write '<out>' (a full disk or a file size limit?)", read from "iostream" in llama-quant's reason), the unreachable branch and the texts are gone (`CApi.AQuantizationTheFileSystemCutsShortNamesTheOutputAndKeepsTheOldFile`, POSIX, red before).
- [ ] **DL5** tracker: Q11 marked [x] without a test that the key is absent; Q10 claims "imatrix of another model" and an output equal to the importance matrix, neither tested; M3 is fixed and tested (ACraftedMatrix..., "a chunk count as text") but still [ ].
- [x] **DL6** bug low: `ChatRequest.withToolChoiceFunction` dropped silently without tools (LlamaModel.java:769 forwards tool_choice only with tools); upstream refuses, the Java server twins answer 400, the Javadoc promises the refusal. Forward or throw IAE + test. **Done 2026-11-29:** `chat()` forwards the name with or without tools, llama.cpp's refusal arrives as `InvalidRequestException`; `NullArrayArgumentIntegrationTest.aNamedFunctionWithoutToolsIsRefusedNotIgnored`, red before (answered).
- [x] **DL7** doc: the b12844 CHANGELOG entry and test_gemma4.cpp:236-237 claim the size label reaches the C API meta and /props; only llama_model_desc and the load log line change, the binding exposes neither.
- [ ] **DL8** doc: release notes miss the trainer default (one micro-batch of the whole rounded context: nCtx 0 on a 32k model is one 32k-token step, memory ~ context squared; 6.0 used 512), the staged outputs and the same-file refusals. Consider a warning when nCtx 0 resolves above a few thousand tokens.
- [ ] **DL9** doc: ToolCallingIntegrationTest.aNamedFunctionIsTheToolTheModelCalls comment claims every chat format incl. the specialized parsers; CI's Hermes model goes through the automatic parser. The C++ CApiChatTokens case is the guard; fix the comment.
- [ ] **DL10** race low (read): keep_llama_log_errors() reads llama_log_get and stores the forward target under its own mutex only; racing the first load's call_once it can store the stderr default, so llama/ggml lines bypass common_log until the next set_log_sink. One mutex for both install paths.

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

- **From the b12849-b12874 bumps (2026-11-30)** -- what the bumps' tests could not reach, and what is
  left to decide:
  - **OLMo 2's YaRN magnitude is untested** (b12865, #33314): `llama_model_olmo2::get_yarn_attn_factor`
    takes a legacy `rope.scaling.attn_factor` as the final YaRN magnitude (old OLMo 3 converters stored
    it there) and skips the default one. The generator has no OLMo 2 (norms after attention and
    feed-forward, query and key norms over the full width); with one, a YaRN file with and without the
    legacy factor would show it. DeepSeek-V2's special case moved into its model unchanged; no generator
    architecture of ours has it either.
  - **T5's dense KQ bias** (b12859, #33178, moved into the mask of the path without flash attention) is
    not reached: the server does not run an encoder-decoder, and no test drives `llama_encode` /
    `llama_decode` of one directly. Inkling 2, the other user of a bias, is held by
    `CApiInkling2.FlashAttentionWithTheIndexedBiasAnswersWhatTheDenseBiasAnswers`.
  - **Vulkan on lavapipe only in parts**: at b12859 upstream's `test-backend-ops -o FLASH_ATTN_EXT -b
    Vulkan0` ran 4825 cases plus the indexed-bias and folded-row subsets, not to the end (4 cores). At
    b12874 CONV_2D (2004 cases), CONV_3D (310) and ADD_ID (73) passed there in full, but none of the ADD_ID
    cases has more tokens than `maxComputeWorkGroupCount[1]` (65535), the case #33232 fixed, and upstream
    added none; it would need a test of its own with 65536 rows. No CI job runs a Vulkan module on a GPU.
  - **The shell tool's Windows half** (b12872, #33367: a Job Object, created suspended, then assigned)
    is not tested here: `CApiServerTools.TheShellToolRunsTheCommandAsAJobItEndsWithEverythingItStarted`
    is POSIX only. Upstream's own test runs `start /b ping -n 30 127.0.0.1 & echo started` on Windows;
    the timing half of the test could do the same, red-checked on a Windows machine first.
  - **Jinja's `replace` with a positive count** is still `NotImplemented` upstream (b12862 only made 0 a
    no-op): a chat template with `x.replace(a, b, 2)` fails to load. A small patch to
    `common/jinja/value.cpp` if a real template needs it; none of the CI models does.
  - **An image stb refuses goes on to ffmpeg** (measured 2026-11-30): `mtmd_helper_bitmap_init_impl` hands
    every buffer stb_image cannot read to the video decoder, and with `ffmpeg`/`ffprobe` installed a GIF of
    LZW code size 9 is read after all, as a one-frame video -- `ffmpeg` parses whatever bytes an HTTP client
    sends to a `NativeServer`. Documented since 2026-12-04 (README, "Video input": an image-only server names
    an empty `--video-ffmpeg-dir`). Open: a way to keep still images off the video path is upstream's to add
    (nothing filed, policy).
  - **`patches/0059` searches the vocabulary once per sampler** when the first piece of a generation
    prompt joins the space prefix with prompt text (a SentencePiece vocabulary with ` <`): a linear scan
    over every token, per request with a format grammar. Not measured on a large vocabulary (256k); if it
    shows, keep the found token per model.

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
  - **The KV cache's SWA cell reuse across sequences** (b12891, #32309) is not reached by a test: the
    server keeps one sequence per slot; sequences that share cells need `llama_memory_seq_cp`, which only
    the server's prompt-cache restore and speculative paths call. Upstream's `test-kv-cache` holds it.
  - **RPC protocol 11** (b12931): an `RpcServer` of this release and a `--rpc` client of an older one (or
    the reverse) refuse each other at HELLO, as at every major protocol bump; both ends need this llama.cpp.
    The per-op `SUPPORTS_OP` round trips during the first graph reserve are not measured over a real network.
  - **OpenVINO 2026.5** (#33505): both OpenVINO jobs moved to the archive upstream's release uses
    (`2026.5.0.23836.73088206582`); the archives could not be fetched from this sandbox (proxy), so the first
    CI run is the check, as with every OpenVINO bump.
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
    recent ... supports versions below 2.4.30") and fails the whole Java analysis. Dependabot's weekly
    `maven` group will propose `kotlin-stdlib` / `kotlin-maven-plugin` 2.5.x again; leave it unmerged (or
    take it together with a CodeQL release whose changelog names Kotlin 2.5) -- `llama-kotlin/pom.xml`
    says the same next to the version. The CodeQL workflow is the reusable one of bernardladenthin/actions.
  - **GCC 15 drops stores before a throwing `new`** (`-fassume-sane-operators-new-delete`, its default):
    `patches/0051` relied on that and did nothing in a GCC 15 build, found on the `ubuntu-26.04` runner
    image. No other place of ours resets state before a throwing allocation on purpose (the review round
    of the same day searched for it); the shipped Linux natives are GCC 14 (manylinux_2_28) and not
    affected. Whether GCC means the exception path to be covered by that option is not settled; not
    reported upstream (policy).
  - **A Windows-header macro check before the Windows jobs**: two test variables named `small` / `OUT`
    reached main because #641 was merged while its run was going; both Windows C++ jobs then failed to
    compile. `x86_64-w64-mingw32-g++ -fsyntax-only` over every C++ source with the test target's flags
    (the Windows JNI headers) finds such names in a minute on Linux -- measured: red with the old
    `test_c_api.cpp`, clean now. Not wired into CI: it needs the configured tree (FetchContent + generated
    headers), i.e. a job of its own after a configure.
  - **FOSSA's "License Compliance" status is red on main** ("26 issues found"), independent of the diff;
    the license gate is the owner's decision (see "License compliance gate").
  - **Review round of 2026-12-05 (ten agents over main, the patches and TODO.md)** -- fixed in the same
    branch, each with a test that was red before: a quantization while another thread's load was inside
    the fit's log scope made the engine's llama logger and the fit's forward to each other for good (a
    loop with tail calls, else a stack overflow; `CApiConcurrency.AQuantizationWhileAnotherThreadLoadsLeavesTheLlamaLoggerWorking`);
    `patches/0054` refused every lfm2-d1-omni decision with an image or a clip
    (`CApiSystemOne.AnLfm2D1OmniDecisionTakesAnImage`); E5 below; `OpenAiCompatServer`'s rerank answer
    without a request `model` (llama.cpp names the server's); the completed response of a Responses
    stream listed the reasoning item first even when the text had output_index 0. Open from it:
    - [x] **Staged outputs append ~30 bytes to the file name** (`output_file.hpp`, `.jllama-part-<ns>-<n>`):
      a legal output name of more than ~220 bytes fails quantize, imatrix and (after the whole run) the
      trainer with ENAMETOOLONG; on Windows the suffix can push a path past MAX_PATH. Bound the staged name.
      Done 2026-12-06: the staged name keeps as much of the target's name as fits 255 bytes, cut at a
      character, and for a target shorter than MAX_PATH a staged path shorter than it too
      (`CApi.AnOutputNameOfTheFileSystemsLengthIsWritten`,
      `StagedOutput.TheStagedNameFitsTheFileSystemAndEndsAtACharacter`, both red before; the MAX_PATH half
      can only fail on Windows).
    - [x] **Responses: an unknown content part type, or `input_text` without `text`, is dropped** instead
      of refused (upstream `convert_responses_to_chatcmpl` answers 400): `ResponsesApiSupport` keeps only
      parts with a textual `text` or `input_image`. Done 2026-12-06: every part is checked per role as
      upstream checks it (`checkContentParts`; an assistant `input_image` stays allowed);
      `ResponsesApiSupportTest.aMessagePartOfAnotherTypeOrWithoutItsFieldIsRejectedLikeUpstream`.
    - [x] **`completeAsync(params, token)`: a future cancelled before its task started leaves the reusable
      token cancelled** (nothing runs `complete()`'s finally); the next call with that token returns "".
      Done 2026-12-06: `CancellableAsync` skips the work and leaves the token alone when the cancel came
      first, and resets it when the work ends (`CancellableAsyncTest`, red before).
    - [x] **`jllama_rpc_server_stop()` is `JLLAMA_STATUS_ERROR` in a C host of a modular build** when it is
      the first RPC call (it resolves the RPC proc before `load_backend_modules()`); the header calls it a
      no-op without a serve. Red only in the modular `c_abi` run. Done 2026-12-06: it loads the modules
      first; `c_abi_implicit` calls it as the first C API call (red, then green, in a local modular build).
    - [ ] **Under `tool_choice` `required` or a named function, the grammar of every automatic format admits
      text before the call** (`p.optional(p.content(p.until(tool_start)))` in
      `common/chat-auto-parser-generator.cpp`): to "Call a tool with success set to true." CI's Qwen2.5-1.5B
      answered with a question it repeated until its 512-token limit, so a "required" call never came
      (2026-12-06). OpenAI's `required` means the model calls; forbidding the text would be a patch over
      every automatic format, decided against for now (a model may preface its call by design). The Java
      test asks for the call outright; `patches/0065` fixed the other half (two calls without
      `parallel_tool_calls`).
    - **Where to resume (session stopped for budget, 2026-12-05):** PR bernardladenthin/java-llama.cpp#642's
      first full run (b52d2d4a, the first Java run of the branch since b12720) had the C++ jobs green (the
      macOS googletest archive, the aarch64 shell-tool race, the Windows RPC port) and two Java failures,
      both fixed on 2026-12-06: the named-tool test (prompt, `patches/0065`) and Chatterbox's one voice
      past the per-voice budget on the macOS runners (budget 8 minutes; not slower than on 2026-11-23,
      the TTS classes take about ten times as long there as on Linux). Deferred from the
      review round, in this order: E4 (done 2026-12-06), the staged-output name length above (done
      2026-12-06), the Responses content-part
      refusal above, the doc items S5/S6/S7/C8/Jc9 (done 2026-12-06, with B2 and L8), then the remaining "todo-feasible" items of the review
      (L1, C1, R2, B1, B4, O1, O2, S1, G2, F2, P3 are rated high); the Responses part check and
      `completeAsync`'s token are done (2026-12-06). The review workflow's agents for
      todo-3/todo-4 and docs-tests had not reported; rerun them on a later state rather than resuming.
    - [ ] **A one-sample soundtrack slice of a video** (`mtmd_helper_video_seq::soundtrack_slice` checks
      only `begin >= end`) reaches `mtmd_tokenize`'s assertion; `patches/0052` covers decoded files only.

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
  - **The s390x K-quant change** (#33260: Q4_K and Q5_K sum two groups in 16 bits in tinyBLAS_QK_VXE, IQ4_NL
    accumulates in floats) is reached by `c_abi`'s matrix check in `build-linux-s390x` under qemu (the
    extreme pattern at the 16-bit lanes' limit, 4 x 31 x 127 fits) and was not run locally this time.
  - **No generator for these architectures**, so their changes are unreached: control vectors in HY-V4
    and HY-V4-Flash (#33644), Qwen4exp's MTP (#33702, #33778), the early token crop in the last layer of
    Spark 2.5, K2 Horizon, Muse Glimmer, Muse Spark and Ricursive (#33734; meant to change no output), and
    the Qwen (v1) half of the RMS-epsilon key (#33693; EXAONE's half is held by
    `CApiExaone.AnEpsilonUnderTheLayerNormKeyIsTheRmsNormsEpsilon`).
  - **Gemma 4's assistant heads with `-sm tensor`** (#33659) need several GPUs; not reachable here.
  - **`jllama_apply_template` with the model's `media_marker` typed into a message**: since b13000 the
    marker in a message's text is text, but the rendered prompt names the media with that same marker
    (`patches/0062`'s translation, so that the output stays a raw multimodal prompt), so its raw form has
    one marker more than images. Upstream's `/apply-template` writes the request's own marker instead,
    which nothing outside the request can use. Decide whether the typed marker should be escaped in the
    output, or the translation dropped (an API change of `applyTemplate`).
  - **`patches/0062` and the extension of `0054`** are this project's own; not filed upstream (policy).

- **From the b12972-b12979 bump (2026-12-04)**:
  - **CUDA's batched concat** (#33463: contiguous slices in one launch) is built into the CUDA module by CI
    and not run on a GPU here; `CApiTrainer.GgmlDifferentiatesAConcatAlongEitherAxis` holds CONCAT on the CPU
    only.
  - **The OpenCL backend split** (#29354, one file per operation, 81 files) is meant to change nothing; the
    three OpenCL module jobs build it, and no CI job runs an OpenCL module on a device (as before).
  - **`patches/0061` is a fix of stb_image itself** (nothings/stb master carries the unsigned height check
    too): worth an issue there with the two-line reproducer, not before the release (policy).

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
  projections were not trained either until 2026-11-28; that half was this project's, see CHANGELOG.)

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
  repeats next to the trainer cases passed. Either the reason of a failed load is still lost in a rare
  interleaving, or the other thread did not load 40 times within the minute on a loaded machine (both
  are assertions of the test). Next time: keep `LastTest.log`, and count which of the two failed.

- **No test stops the embedded server while a TLS client never sends its ClientHello** (from the review of
  the b12841 bump, cpp-httplib 0.68.0): the new cpp-httplib stops such a server at once (0.8 ms, was 19.8 s
  measured by the review), and nothing here would see it return to the old wait. A `CApiServer` case with
  `--ssl-key-file` / `--ssl-cert-file` and a raw socket that connects and stays silent while
  `jllama_server_stop` is timed would.

- **The activation scale of `ggml_mul_mat_ext` is tested only on the CPU**, which ignores it (measured at
  b12843: a scale of 3 gives bit-identical output for NVFP4 and FP8). `test_scaled_matmul.cpp` holds the
  contract -- divided out before quantizing, multiplied back after, so the product is unchanged -- with a
  scale of 4 and per-expert scales; a backend that reads it (CUDA's FP8 path) runs in no job here.

- **Smaller findings of the patch review of 2026-11-19, not fixed:** the engine sets the slot-prompt
  similarity (`patches/0003`'s accessor) from the caller's thread, which the accessor's comment rules
  out -- a formal data race with the worker's slot selection over one float, benign in practice;
  `patches/0008` replaces only `args[0]`, so an `LLAMA_APP_CMD` in the JVM's environment (a JVM
  started below `llama serve`) leaves the subcommand in a worker's argv, which `NativeServer` then
  refuses; `--log-prompts-dir` (not exposed in Java) opens its files through a narrow path, the class
  of `0024`-`0030`.

- **Done 2026-12-06 (`patches/0067`, with B4): A GGUF whose `block_count` is 0 or above 512 ends the process** (found at the b12616 bump,
  measured at b12631 with a death test over a hand-written llama GGUF with 0 and with 600 blocks): the
  generic loader checks `hparams.n_layer_all` with a `GGML_ASSERT` (`src/llama-model.cpp`, after
  reading `LLM_KV_BLOCK_COUNT`), not with an exception, so `LlamaModel` on such a file takes the JVM
  down instead of throwing. The same block asserts `n_layer_nextn <= n_layer_all` and a known
  classifier activation. The class of `patches/0035` and `0038` (a file the caller names ends the
  process); a patch would turn the three into `std::runtime_error`, which the load already reports.
  Not filed upstream (policy).

- **Weight scales since b12818 (#28898) -- not measured.** (1) The scale is a source of `MUL_MAT` /
  `MUL_MAT_ID` now, and the Vulkan, OpenCL, SYCL and OpenVINO modules (also BLAS and CANN) answer
  `supports_op` false for a scaled matmul, so a GGUF with `<matrix>.scale` tensors (FP8 and NVFP4
  conversions) runs those matmuls on the CPU there; before b12818 the scale was a MUL of its own and the
  matmul stayed on the GPU. Only CUDA/HIP, Metal and, since b12845 (#33266), WebGPU apply the scale (no WebGPU natives jar is built here). Measure on a GPU before calling it a
  regression (`docs/benchmarks/gpu-module-jars.md`). (2) Plain `ggml_mul_mat` aborts the process for a type
  that needs a scale; `tools/mtmd` has no such guard, so an FP8 or NVFP4 tensor in a projector would end
  the process (read from the code by the review of 2026-11-27, no such projector at hand). (3) An
  `RpcServer` of a jar before b12818 receives the scale in `src[2]` / `src[3]` of a matmul and drops it --
  the protocol is still 10.0.2, so nothing refuses the pair (see the compatibility notes).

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
- **A second build directory rewrites the shared natives directory's provenance.** A configure of
  another build tree (the counter-checks' `build-no00NN`) writes `jllama-build.txt` and
  `jllama-sbom.json` into `src/main/natives/...` too, so they then name that tree's patch set;
  reconfigure the main build directory afterwards.

**Deliberately left out or deferred**
- Of upstream's `tools/imatrix`, `jllama_imatrix` does not port the per-tensor statistics (`.stats`,
  which the target search reads when they are there), `--process-output`, the perplexity report,
  intermediate saves, and the tool's
  `--include-weights` / `--exclude-weights` on the quantizer side. Different chunk sizes are refused
  where upstream warns and goes on.
- The random test models do not build the PLaMo vocabularies, an encoder-decoder (T5 itself: the
  Unigram vocabulary sits on the `llama` decoder here) or RWKV as an architecture.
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

**Left open by the review of 2026-11-18** (two review agents over the branch; the defects they
found are fixed, these are what is left)
- **A command line can still end the process.** `--help`, `--usage`, `--version`, `--list-devices`,
  `--cache-list` and `--completion-bash` call `exit(0)` inside the parse (`patches/0031` keeps them
  on purpose). No `ModelParameters` setter writes one, but the raw argv of `jllama_model_load`,
  `FfmLlamaModel.load(String[])` and a `NativeServer` reaches them; refusing them in the engine (or
  making them answer without exiting) is undecided.
- **A refused parse does not undo its log side effects.** `--log-disable` pauses the process-wide
  log for good and `--log-colors` stays switched; `patches/0031` restores the parameters, not
  `common_log`.
- **Keys of `/etc/llama.cpp/config.ini`** (`common_params_apply_system_config`, applied inside every
  parse): the log keys bypass the log-file owner record and the scan for `--log-disable`; an `rpc` key
  connects to its server inside the parse, under the log lock (the argv and `LLAMA_ARG_RPC` no longer
  do, see "RPC backend"), and `prepare_argv`, which does not know that server, counts it stale on the
  next load; a `version` or `list-devices` key would `exit(0)`. A file an administrator writes for the
  host, not one the caller hands in; not handled (the review of 2026-11-19).
- **`jllama_configure` sets the thread counts on the caller's thread** (`llama_set_n_threads`), while
  the worker reads them in `llama_decode`: a data race on two ints, formally undefined and in practice a
  decode that runs with the old or the new count. A fix would post the change to the worker as upstream
  posts every other change of the context; not done (the test-gap review of 2026-11-19, from reading;
  no TSAN run). `patches/0003`'s similarity accessor has the same shape and is recorded there.
- **The models handler honours its environment** (since the load runs it, 2026-11-19):
  `LLAMA_ARG_HF_REPO`, `LLAMA_ARG_MODEL_URL` and `LLAMA_ARG_DOCKER_REPO` in the JVM's environment
  reach every `LlamaModel` load as llama-server takes them -- `-hf` replaces an explicit `-m`, and a
  `--model-url` downloads onto the `-m` file when no `.etag` matches. Upstream's semantics, the same
  as for every other `LLAMA_ARG_*` variable the parse reads; not changed, named in the README.
- **A vocabulary gap in the server's own `--reasoning-budget-message`** is answered as
  `JLLAMA_STATUS_INVALID_REQUEST` (the completion wrapper takes every error of the task's setup for
  the request's).
- **The `--log-file` scan reads by name, not by position**: a value of another option that is
  literally `--log-file` is taken for the option.
- **The vocabulary-gap message** does not reach the string fields the request schema tokenizes
  (stop strings, `preserved_tokens`, a string `logit_bias`): those still answer `unordered_map::at`.
- **That a freed model's teardown lines reach its log file** has no test: the random models and the
  draft model log nothing at teardown, even at `-lv 4`.

**Left open by the changes of 2026-11-19** (small batches, the slot file's LoRA section, RPC outside
the log lock)
- **Two slots drafting into a small batch have no deterministic guard.** `patches/0033` gives each
  slot at most its share of the batch; `CApiBatchSize` holds it with one slot (`-b 3` next to the
  default draft of three tokens aborts without the patch), while two slots on a batch of four reach
  the abort only when both draft long at the same step, which the random model does not do on
  demand.
- **The slow-server test of the log lock is POSIX only**
  (`CApiRpc.ALoadWithASlowRpcServerDoesNotHoldTheLogLockWhileItConnects`): its delaying proxy uses BSD
  sockets and `poll`; the code it guards is the same on Windows.
- **The RPC registry mutex covers this library's reads and writes, not llama.cpp's.** ggml's backend
  registry has no lock; `rpc_support.hpp` serialises every registration and every read it makes
  (and the engine's parse takes the mutex before the log lock), but a model load running at the same
  time on another thread enumerates the devices inside llama.cpp without it. A first registration of
  a new RPC server next to such a load can still race on the registry's vectors.
- **A second load of a dead RPC server whose first model is still open ends the process.**
  `ggml_backend_rpc_get_device_count`, with which `register_server` re-checks a known endpoint,
  reuses the dispatcher the open model keeps alive, and a failed send there is upstream's
  `RPC_STATUS_ASSERT` -- the same class as a server lost mid-inference (upstream has no error path).
- **`LLAMA_ARG_RPC` is read with `std::getenv` by `prepare_argv`**, ANSI on Windows, while the parse
  reads it as UTF-8 (`patches/0030`); only a non-ASCII host name would read differently.
- **`patches/0033`'s share assumes one row per slot that does not draft**: a slot that streams audio
  (a realtime transcription) adds its embedding rows, so on a very small batch the others' drafts
  can still overflow it.
- **`set_slot_prompt_similarity` from a caller thread** (`patches/0003`, used by `wake_server` and
  `configure`) writes the scheduler's float while the server loop reads it: a benign data race that
  ThreadSanitizer would report.
- **A slot file's LoRA section matches adapters by the path the server was given.** The same adapter
  file loaded under another spelling of its path (relative against absolute, a symbolic link) is
  another adapter to the restore, which then refuses a state computed with it at a scale other
  than 0.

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
  `ca27d74`, predates it and `TtsIntegrationTest` holds the fallback; a reconverted mmproj carries the
  reference encoder as `a.gen.enc.*` tensors -- none in llama.cpp's format on 2026-11-17; moving the
  pair flips that test, which then has to assert that the transcript changes the audio); MiniMax
  Music 3 (#32435, `MiniMax-Music3-GGUF` 9.1 GB + 6.6 GB, licence "other") and Kokoro's `tts_dict`
  (#32397), YuE2-3B (#32369, 5.4 GB, CC-BY-NC-4.0) and Fish Audio S2 (#32330, `s2-pro-GGUF` 6.3 GB,
  licence "other") -- each covered by the generator (`CApiMusic3`, `CApiTtsDict`, `CApiZonos3`) on
  random weights only; **VoxCPM2** (b12531, #32443; `CApiVoxCpm2` on a random pair): upstream's
  `docs/multimodal/tts.md` converts `openbmb/VoxCPM2` (2B) itself, ggml-org published no pair, and the
  third-party `*VoxCPM2-GGUF` repositories on Hugging Face were not checked against llama.cpp's
  format on 2026-11-19 -- a pair in CI's set would also exercise the real cloning path; and **Drama-3** (b12116 #31613): the smallest pair is 14.6 GB
  (`mradermacher/drama-3-GGUF`, research licence), so `TtsPipelineIntegrationTest` runs the contract
  on it by property only. Its rows, should a runner for it exist: `drama-3.Q2_K.gguf` sha256
  `10c87623811b8948806801c8263b3d896f3cd751067d14eeddf5ba6c6732fc75`, `drama-3.mmproj-Q8_0.gguf`
  sha256 `dc7fe995f67a68f375d86b8f0ad6fe2d8b4761210a73dca9bc49768761edcc2f`, both at commit
  `690a670e47fb6bdd3ff5683b9f7dca9338aad448`.
- **Kokoro has no generator**, decided against for now: `tools/mtmd/models/kokoro.cpp` fixes the
  predictor and text width at 512 (`KOKORO_N_HIDDEN`), 9 harmonics, an ISTFT of 20/5 and 300 samples
  per F0 step, so a random pair could not be small, and the host reads its LSTMs itself (about 120
  coupled tensors). The real pair covers the pipeline in CI.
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
  (`CApiEnumSweep`); what they draft with a real draft model of their architecture is unmeasured,
  and the generator writes no such model.
- **The `lfm3-d1` decision packing** (b12525, #32553): up to 16 questions of a `/v1/systemone` request
  in one pass, kept apart in the full-attention mask. No model in `models.csv` has the type, and the
  generator writes only `openjev` decision models. The test that would mean something: a generated
  LFM3 with `lfm3.attention.causal = false` (llama.cpp gives it no memory, the only case the
  decision groups reach the mask) and full-attention layers only (the mask is not applied to the
  sliding-window and convolution layers), a `systemone` template in the D1 layout
  (`<|startoftext|><|im_start|>user\n`, then `QUESTION:\n` per packed question), labels A..Z --
  and the assertion that a question's distribution does not change when another question of the
  set changes its text at the same token length (the positions stay, only the mask can keep them
  apart). Checked 2026-11-18 and left for its own session: the generator needs the non-causal,
  full-attention LFM3 variant and the template first.
- **Upstream's Windows release builds with LLVM 22.1.8** (b12525, #32548, from Chocolatey); the
  Windows CPU job here takes the image's clang. `patches/0017` keeps either building; following
  upstream's version would be a decision of its own (sccache, the image's VS-bundled clang 22).
- **The F32 accumulation** (b12309) needs a context long enough to overflow F16; not tested.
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
the SYCL XMX (DPAS) code paths (b11980, #31125). Not benchmarked: the NEON 4x4 `sgemm` tile on
aarch64 (CI builds and runs it).

**Compatibility notes to carry into the release notes**
- **RPC protocol 10** (b12387; 9 since b12217; 10.0.1 since b12550, `GGML_OP_SLEEP`): `RpcServer` and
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

### sccache — optional upstream and nvcc follow-ups

- **After the release:** propose support for `-Xclang -flto-visibility-public-std` in sccache
  (`src/compiler/clang.rs`, `PassThroughFlag`, with a test of CMake's full sequence). The Windows
  workaround in `llama/cmake/msvc-runtime-gnu-clang.cmake` already permits caching; see CLAUDE.md
  "sccache on every Windows Ninja job". This is independent of the nvcc issue below.
- **The Windows CUDA job is the pipeline's critical path, uncached: 96 min** in run 40217818548,
  nearly all of it nvcc, because `build.bat` does not wrap nvcc (12 compile requests through
  sccache, all C/C++). The Linux CUDA job wraps it again since 2026-10-25 and hit 2640 of 2640
  (CUDA, PTX and CUBIN at 100 %, build step ~12 min) in the same run. Whether sccache 0.19.0 parses
  the Windows nvcc command line (#2470, fixed by #2811 since 0.18.0) is untested: try
  `-DCMAKE_CUDA_COMPILER_LAUNCHER=sccache` in `build.bat` on a branch, with the existing uncached
  retry as the fallback, and read two runs (the first fills the cache).
- **Upstream sccache, open on their side:** mozilla/sccache#2809 (the `-virtual` arch fix, not ours;
  not in 0.20.0).

### RPC backend — follow-ups

- **A protocol skew under one version number (b12543, #32542).** Metal's `get_alloc_size` adds the
  split-K scratch of `CONV_2D`, and `ggml_op_alloc_size_may_expand` gained `CONV_2D`, which the RPC
  client asks before it sizes a tensor; `RPC_PROTO` stayed 10.0.0. A client of b12387..b12542 (an
  earlier 6.x jar) next to a Metal `RpcServer` of b12543 on sizes a `CONV_2D` tensor with
  `ggml_nbytes`, and the server's scratch overruns its neighbour -- silently. Projector and codec graphs
  only (an LLM graph has no `CONV_2D`). The docs say "both ends need the same llama.cpp" for a major
  protocol step; it holds for every step (the patch review of 2026-11-19, from reading).

- **Old Windows and COMM_INIT's retries** (`patches/0015`): the stoppable non-blocking connect waits
  through `WSAPoll`, which does not report a refused connect before Windows 10 2004 / Server 2022 (its
  documentation; not reproduced). A rank > 0 would wait for the stop there instead of retrying.
  Multi-node COMM_INIT on such a host only.

- **A server lost mid-inference still aborts the JVM.** Patch `0015` makes *registration* fail
  softly; every call after it (`get_dispatcher()`, `RPC_STATUS_ASSERT` in the dispatcher's `work()`)
  still ends in `GGML_ABORT`, because the ggml backend interface has no error return for a lost
  device (`graph_compute` returns a status, but buffer `set/get_tensor` are `void`). A real fix is an
  upstream change: carry a failed-state flag through the dispatcher, fail the pending futures, and
  surface it as a `GGML_STATUS_FAILED` at the next `graph_compute`, which llama.cpp already turns into
  a decode error. File upstream first; do not carry it downstream.
- **A served device that cannot run an operation aborts the server process.** ggml-rpc's client
  answers every `supports_op` with `true` (upstream `//TODO: call the remote backend and cache the
  results` in `ggml_backend_rpc_device_supports_op`), so the scheduler never falls back and the
  server hits `GGML_ABORT("unsupported op")` in the device's graph compute. Seen on the macOS CI
  runners, whose paravirtual Metal GPU has no `MUL_MAT`: an in-JVM `RpcServer` serving it takes the
  JVM down on the first inference. Mitigated, not fixed: `RpcServer`'s device list (`--device CPU`)
  and the tests serve the CPU. The fix is upstream — forward `supports_op` over the protocol (a new
  command, with a per-op cache on the client) — and belongs there, not in `0015`.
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
  `test_rpc_comm.cpp` takes ports from `free_port()` (bind to 0, close, reuse), which another process
  can take in between; a bind failure there is a flaky test, not a defect. Each needs a Windows
  build to verify and belongs into the upstream submission of `0015`.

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
writing it; the evidence exists and is linked. File them as **four separate issues**, since they touch
three different subsystems and a combined report gets triaged as one.

| # | title to use | the evidence to paste | the question for the maintainers |
|---|---|---|---|
| 1 | `ggml_backend_load_best picks the richest CPU module, not the fastest` | the three tables in [`docs/benchmarks/cpu-backend-modules.md`](docs/benchmarks/cpu-backend-modules.md): on Granite Rapids the pick gives up 10-11% of token generation, on Graviton 4 **27% of prompt processing** as well | scoring is by feature level by construction. Is a throughput-aware choice wanted at all, or should a consumer be able to override the pick? There is no downstream lever today -- `net.ladenthin.llama.backend` cannot select a *CPU* module |
| 2 | `ggml-rpc: a server lost mid-inference aborts the process` | `patches/0015`'s header plus the RPC section of `CLAUDE.md`: registration was made non-aborting downstream, every path *after* registration still ends in `GGML_ABORT` | the ggml backend interface has no error return for a device that went away. Is adding one in scope, or is aborting the intended contract for a lost device? This is the blocker for using RPC from a long-lived host process |
| 3 | `ggml-rpc: the client answers every supports_op with true` | the RPC section of `CLAUDE.md`: a served device that lacks an op **aborts the server**. Reproduced on the macOS CI runners' paravirtual Metal GPU, which has no `MUL_MAT` and took the first run down; it is why every test here serves `CPU` by name | upstream's own TODO comment admits it. Should the client forward the query to the server, or should `rpc-server -d` refuse a device whose op set it cannot report? |
| 4 | `windows-rocm: 83,362 compiler warnings, against 9 on linux-rocm` | the table below in this section (714,345 log lines against 2,455; the per-class counts; all of them in `ggml/src/ggml-cuda/*.cu`) | the cause is the language, not the arch count: HIP sources are compiled as plain C++ on Windows (`CXX_IS_HIPCC` on `WIN32`) and as HIP on Linux. Fix the warnings, or the C++-on-Windows choice? Their own `windows-rocm` job pays the identical cost |

#### Submission rules and remaining patches

**Two rules for the day.** State the measurement and ask the question; do not propose the fix for 1-3,
because each is a design decision in code this project does not own. And say plainly what was done
downstream instead (the opt-in, the non-aborting registration, the `-w` on `ggml-hip`), so a
maintainer can see what a merged change would let this project delete.

There are **21** patches today (`0002`, `0003`, `0006`–`0008`, `0014`, `0015`, `0017`, `0018`,
`0020`–`0031`; `docs/patches.md` lists them). Each accepted upstream change deletes a patch from the
bump checklist once the pin is bumped past it.

- **Submittable as they are** (self-contained, no jllama specifics): `0002` (preserve the caller's load-progress callback), `0006` (embeddable
  `llama_server`), `0007` (`llama_server_attach`), `0008` (`LLAMA_SERVER_WORKER_CMD`), `0014` (`common_log_set_callback`), `0015`
  (non-aborting RPC registration, stoppable server, transport fixes), `0017` (x86 prefetch helper),
  **`0018`** (the AMX buffer released with `free()` instead of `ggml_aligned_free` -- one line, with
  the 6/6-against-0/6 measurement in its header and a configure-time guard that is red without it;
  the clearest submission of the set, since the defect reproduces on any AMX machine and the fix
  copies the line `ggml-backend.cpp` already has), `0020` (validate leaf allocations before
  reusing a graph allocation), `0021` (a restored slot counts as computed under the server's LoRA adapters; its earlier halves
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
- **Two upstream-only defects worth an issue on that day, no patch here:** a lost RPC server
  mid-inference still aborts the process (the ggml backend interface has no error return for a lost
  device), and ggml-rpc's client answers every `supports_op` with `true`, so a served device without
  an op aborts the server (both under "RPC backend" above). The separate sccache flag proposal is
  listed under "sccache — optional upstream and nvcc follow-ups"; the local workaround already
  permits plain-clang Windows caching.
- **A fourth, measured 2026-10-11 and again 2026-10-12: the Windows HIP build produces 83,362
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

- **A third, measured 2026-10-11: `ggml_backend_load_best` picks a slower CPU module than one it
  rejects.** On a Graviton 4 it selects `armv8.6_2` (198.0 t/s pp512) while `armv8.2_2` reaches
  **271.4** on the same machine and model -- the SVE/SVE2/i8mm paths losing to plain DOTPROD+FP16 --
  with generation inside the noise. The scoring function ranks by feature *level*, not by measured
  throughput, so it is by construction rather than a bug, but it costs 37 % of prompt processing on
  the hardware AWS rents most cheaply, and it is invisible to anyone who only runs the module their
  own CPU picks. Worth an issue with the table from `docs/local-test-plan.md`; **no patch here** --
  overriding upstream's scoring downstream would be a maintenance burden with no end.

- **A fourth, measured 2026-10-19 (F187): `--lora-scaled` / `--control-vector-scaled` cannot name an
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
- **Kolibri-1 on GPU:** CPU inference and both published GGUF dialects were measured on the real
  78B model; GPU inference remains unmeasured. `0016` was dropped when upstream added Kolibri-1;
  see the retained history and numerical guard, not the former patch, for the current contract.
- **Windows module measurements:** see "Modular natives -- follow-ups"; the remaining Intel
  GPU/NPU and Linux SME measurements are in "What still has to be measured".
- **Interactive agent:** real console/terminal behaviour needs a person at a terminal; model-backed
  headless integration coverage does not replace that check.
- **Test gaps the review of 2026-11-19 named and that no hermetic test reaches yet** (the others got
  tests in the same round): lfm3-d1 decision packing (b12525, #32553; the generator would need the
  LFM3 backbone non-causal with `lfm3.decision.type = lfm3-d1`), video beyond the llava projector
  (LFM3-Omni's soundtrack through `jllama_video_decoder.read_audio`, the LFM3 and Qwen3-VL video
  templates; needs their vision towers), Qwen3-TTS's ICL mode, Fish Audio S2 in the generator,
  and the RPC server's `cache_dir` hash path (only weights above 10 MB are hashed). The PIT gate leaves
  the `server` package and the `json` stream parsers out (`llama/pom.xml`).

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
- **Unread SonarCloud finding:** inspect the "1 new issue" reported on #486. The quality gate
  subsequently passed, but that does not identify or explain the finding; the sandbox proxy
  previously blocked access to sonarcloud.io.
- **SonarCloud quality gate red: Reliability E on new code** (not a release gate). Checked and false
  positives: S2095 `BatchDispatch.java:126` and S2142 `BatchDispatch.java:146`; S3077 (`LlamaLoader`'s
  volatile map of the loaded build) is fixed with an `AtomicReference`. Not yet looked at: the two
  S8786 findings (sonarcloud.io is blocked from the sandbox). Fix them or mark them in SonarCloud
  with the reason.
- **REUSE attribution review:** check the remaining Java/documentation attribution to the original
  fork author with `git blame`, file by file. Attribution is not removed without an explicit owner
  decision. The generated dockcross wrappers already carry dockcross's own copyright attribution.
