# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
from version 5.0.0 onward. Pre-fork releases (`1.x`–`4.2.0`) were authored by
[`kherud/java-llama.cpp`](https://github.com/kherud/java-llama.cpp).

## [Unreleased]

### Added
- **`ModelParameters.setMoeCacheHostMib(int)`** (llama.cpp b13758, #33248, `--moe-cache-host-mib`, the variable
  `LLAMA_ARG_MOE_CACHE_HOST_MIB`): a tier of host memory between the MoE expert cache on the GPU and the model files, for
  a model whose experts do not fit in the RAM. It needs `setMoeCacheMib` or `enableMoeCacheFit`, which picks its size when
  none is given. Tests: `CApiMoeCache`, `ModelParametersTest`.
- **`ModelParameters.setActType(ActType)`** (llama.cpp b13733, #33975, `--act-type`, the variable
  `LLAMA_ARG_ACT_TYPE`): `ActType.BF16` computes the activations in 16-bit brain floats where the model and every device
  it runs on support it -- Llama, Qwen3.5, Qwen4 Exp and Inkling 2 with quantized, BF16 or FP8 weights, whole on the
  GPU, without a LoRA adapter --, and in F32, the default, otherwise; the load log then names the reason. Inkling 2 takes
  batches of up to eight tokens in F32, so it generates in F32. Tests: `CApiActType`,
  `ActTypeTest`, `ModelParametersExtendedTest`.
- **`LlamaModel.embedParts(String, List<TextPart>)`** and `value.TextPart`: the embeddings of several parts of one text,
  each with the whole text as its context ("late chunking"), over the `pool_groups` below. The parts are ranges of the
  text's characters (a part may have several); the byte offsets llama.cpp wants are computed here, and more than 32
  ranges take several passes, since llama.cpp cuts a text into at most 64 pieces. Tests: `TextPartTest`,
  `EmbeddingResponseParserTest`, `LlamaEmbeddingsTest#testEmbedPartsOfOneText` (nomic, in CI).
- **`OpenAiCompatServer` serves `POST /embedding`**, llama.cpp's own embeddings route: its raw result array whichever of
  `input` and `content` names the text, and `pool_groups`, which `/v1/embeddings` refuses as llama.cpp's does
  (`OpenAiCompatServerHttpTest`).
- **A generated Pixtral vision projector for the C++ tests** (`write_tiny_pixtral_mmproj_gguf()`, `CApiPixtral`, a row
  of `CApiEveryProjectorTensor`): Mistral Small 3.1's merger and the original without one.
- **`pool_groups` and `pool_unit` in an embeddings request** (llama.cpp b13699, #34451): several parts of one text --
  its sentences, say -- are embedded in one pass, each with the whole text as context. `LlamaModel.handleEmbeddings`,
  `jllama_embeddings` and `FfmLlamaModel` answer one pooled row per group of `[start, end)` ranges, in tokens or in
  bytes of the text, for a model with mean, cls or last pooling; at most 64 pieces a request, and not in the OpenAI
  response format. What cannot be cut is refused with llama.cpp's message (`InvalidRequestException`). The engine
  tokenizes embeddings itself, so without this it would have answered one row for the whole text and ignored the
  field. Tests: `CApiBert.PoolGroupsAnswerOneRowPerGroupOfTokenRanges` (each row held to the token rows of
  `--pooling none`), `CApiBert.PoolGroupsThatCannotBeCutAreTheCallersFaultAndTheServerRouteAnswersAlike` and
  `CApiPooling.PoolGroupsOfADecoderAreCutIntoAtMostSixtyFourPieces`.
- **`ModelParameters.setPromptHints(boolean)` and `InferenceParameters.withPromptHints(boolean)`** (llama.cpp
  b13625, #33394, `--prompt-hints`, the request field `prompt_hints`, which `OpenAiCompatServer` forwards): whether
  the prompt tells the model what `tool_choice` allows. On by default: with `none`, a named function or
  `allowed_tools` the last user message ends with a sentence naming it; plain `auto` and `required` leave the prompt
  as it was. The sentence is not part of the conversation the client sends back, so the next turn evaluates the prompt
  again from that message on; without the hints it takes everything before its new message from the cache. Tests: `CApiChatTokens.APromptHintSaysWhatTheToolChoiceAllowsUnlessTheRequestOrTheLoadTurnsItOff` and the
  builders' and mapper's unit tests.
- **`ModelParameters.setKvOffloadDir(String)`** (llama.cpp b13576, #34174, `--kv-offload-dir`, the variable
  `LLAMA_ARG_KV_OFFLOAD_DIR`): the K/V of the sparse attention layers -- those whose keys an indexer picks -- are
  kept in a file of the directory, mapped to host memory, instead of in a device or RAM buffer. llama.cpp creates the
  file under a name of its own and unlinks it at once, and keeps it sparse. NemoChonk, Kimi K3.1, Qwen4 Exp and the
  DSA family (DeepSeek-V3.2, GLM-DSA, Mistral Large 4, HY-V4, dots3note) take it, every other model fails to load
  with it ("kv_offload_dir is not supported for <arch>"), and on Windows every model does. A full file system ends
  the process (`SIGBUS` on a write into the mapping; llama.cpp has no error path, TODO.md), which the Javadoc says.
  An empty directory is refused. Tests: `CApiKvOffloadDir` (the generated NemoChonk keeps its attention layer in the
  file and answers as without, a slot round trip included; its own MTP block keeps a second file, a sidecar draft
  none; a directory that does not exist fails the load by name), the llama model's refusal in
  `CApiLoadErrors.AContextLlamaCppRefusesNamesItsReason`, `ModelParametersExtendedTest` and the reachability of the
  constant in `WireNameRegistryTest`, each red with its half taken out.
- **The MoE expert cache is filled when the model loads** (llama.cpp b13563, #35301): with `setMoeCacheMib` /
  `enableMoeCacheFit` the load uploads whole layers of experts, from the first on, up to the cache's size, which
  costs load time and saves misses on the first requests; `LLAMA_MOE_CACHE_WARMUP=0` in the environment of the
  process turns it off. The Javadoc of `setMoeCacheMib` names it and the other variables of upstream's
  `docs/moe-cache.md` (#35385); on macOS the cache counts the free memory without the speculative pages twice
  (b13583, #34961), so it reads the experts with direct I/O earlier. The cache needs a GPU, so no test here runs it
  (TODO.md).
- **Generated GLM-5.2 and GLM-5.4 models for the C++ tests** (`tiny_model_spec::glm_dsa()` and `glm_loop()`,
  `CApiGlmDsa`, `CApiGlmLoop`): the first generated models of the DSA family -- latent attention whose keys a lightning
  indexer picks, layers with an indexer and layers that share the last one's keys, an MTP block -- and llama.cpp
  b13688's GLM-5.4 (#35707), whose middle layers run twice, the second pass over a sliding window next to the first
  one's keys, each pass gated. Both answer and restore their slot (GLM-5.4 from a context checkpoint), `-ub 1` and both
  attention paths answer alike, two slots answer as each alone with a cache per sequence and a unified one, the
  indexer drops keys of a prompt longer than its `top_k`, the MTP block drafts and leaves the answer as it is, the
  window limits what the second pass sees, a GLM-5.4 with its first gate open and its second closed answers as the
  GLM-5.2 of the same weights, as does one with only its second pass open that sees every key, a loop llama.cpp does not run is refused by name, and the quantizer keeps the gates
  F32. Every tensor read (`CApiEveryTensor`), the weight scales applied, `--kv-offload-dir` answers as without,
  fine-tuning refused for the experts.
- **A generated PLaMo 2 for the C++ tests** (`tiny_model_spec::plamo2()`, `CApiPlamo2`): Mamba layers and an attention
  layer in turn, the first layer without attention heads, in the converter's layout. It answers and restores its hybrid
  state, `-ub 1` and both attention paths answer alike, two slots answer as each alone (`patches/0117`), and RoPE rotates
  the whole head unless the file says otherwise; red with llama.cpp b13689's fix taken out, where the process ended. Every tensor read
  (`CApiEveryTensor`), fine-tuning refused for its one-matrix SwiGLU.
- **A generated Quark for the C++ tests** (`tiny_model_spec::quark()`, `CApiQuark`, llama.cpp b13559, #34041): three
  local layers -- a sliding-window attention with a sink per head next to LFM2's gated short convolution, blended by
  `local_mix` -- and a global one, the value residual from layer 0's values, the hybrid iSWA memory. It answers and
  restores its slot, `-ub 1` and both attention paths answer alike, two slots answer as each alone, the window bounds
  the local layers, `local_mix` is the share of the attention, each layer type rotates with its own RoPE parameters
  (the local layers with plain RoPE whatever the file's scaling, the global one through `rope_freqs` without the
  file's frequency scale, and with it where the file has no factors), a GGUF whose local heads have another size is
  refused by name, and the quantizer keeps the value residual F32. Red against the reverted line where upstream has
  one: the sliding-window type, the blend, each of the three RoPE branches, the head-size check and the quantizer's
  rule. Every tensor read (`CApiEveryTensor`), the weight scales applied, fine-tuning refused for its short
  convolution (`SSM_CONV`).
- **Generated Cohere Transcribe 2.0 and Reverb-TTS pairs for the C++ tests** (`CApiCohereAsr`,
  `CApiReverbTts`, llama.cpp b13189 and b13289): the encoder-decoder transcription model with its conformer
  projector (rows per clip, the task tags of the system turn, the transcription route's language), and the
  masked-diffusion speech pair with two predefined voices (the length the text is estimated at, the speed, the
  flow steps, the voice and the language).
- **A generated LFM2 for the C++ tests** (`write_tiny_lfm2_gguf`, `test_lfm2.cpp`, llama.cpp b13193): an
  embeddings context without pooling keeps its logits, and with LFM2-ColBERT's dense module the rows are the
  projected hidden states and no LM head is computed; each red with its half of the upstream change reverted. LFM2
  joins the tensor sweep.
- **A generated Nemotron 3.5 Decision for the C++ tests** (`tiny_model_spec::nemotron_decision()`, b13205): the
  decoder without causal attention, read at its mask token over the label tokens of the GGUF; a distribution per
  question, the same answer twice, the type's refusals, and a request that spells the mask or the state-end token in
  its state answered (upstream tokenizes those spellings as text; red with that reverted).
- **A generated Llama 4 for the C++ tests** (`tiny_model_spec::llama4()`, `CApiLlama4`): dense and mixture-of-experts
  layers in turn with a shared expert, the real models' layout (the last of four layers without RoPE) or
  `sliding_window` 0 and a `rope_pattern` (llama.cpp b13219): a file without a window answers as the one whose pattern
  rotates every layer, otherwise than the one with a NoPE layer, and each the same with `-ub 1`; red with either half
  of b13219 reverted. Every tensor read (`CApiEveryTensor`), fine-tuning refused for its experts.
- **llama.cpp's new server options and counters reach the Java API.** `ModelParameters.setCacheDiskPath`,
  `setCacheDiskMaxSizeMib` and `setCacheDiskMinTokens` (the prompt cache on disk, `--cache-disk` & co., b13372),
  `setKvUnifiedPreempt` (`--kv-unified-preempt` / `--no-kv-unified-preempt`, b13482) and `enableMoeCacheFit`
  (`--moe-cache-fit`, b13435), each a constant `test_model_flags.cpp` holds to the server parser. `getMetrics()`
  carries the KV preemption counters (`n_kv_preempted_total`, `n_kv_preempted_tokens_total`;
  `ServerMetrics.getKvPreemptionsTotal()` / `getKvPreemptedTokensTotal()`) and the disk cache's
  (`prompt_cache_disk`, `ServerMetrics.getPromptCacheDisk()`), which upstream emits only as Prometheus text.
  `RouterModel.isEvicted()` reads `/models`' `status.evicted` (b13446), a model the router unloaded to make room.
  Tests: a prompt saved to disk when the model is freed and loaded by the next load, its counters in the metrics
  (`CApiPromptCache`); the preemption counters of `CApiPreemption`'s full cache, 0 with preemption off;
  `--moe-cache-fit` on a host without a GPU (coverage). The README, `setParallel`'s Javadoc (prompt sharing across
  slots, b13445, and how to turn it off), `setModelDraft`'s (`LLAMA_SHARE_COMPUTE_BUFFERS=0`) and
  `handleSystemOne`'s (lfm3-d1's answer types and request options, b13376) describe what they did not.
- **`-DJLLAMA_NATIVES_DIR=<dir>`: a second build tree of one checkout writes into a natives root of its own**
  (`llama/cmake/jllama-natives-dir.cmake`). Every configure wrote its `jllama-build.txt` and `jllama-sbom.json`, and
  every build its libraries, into the checkout's `src/main/natives/`, so a counter-check build with one patch moved
  out rewrote the main tree's provenance (it then named the counter-check's patch set) until the main tree was
  configured again. Empty, the default, keeps `src/main/natives/`; the ctest `configure_checks` holds both.
- **Tests for four gaps of the C++ suite**: sliding-window KV cells that two sequences share after
  `llama_memory_seq_cp` are reused once the window has passed them for both (`test_kv_swa_cells.cpp`, llama.cpp b12891;
  red with that branch of `find_slot` removed, the copied prefix's cells were never given up); a freed model's teardown
  lines reach its log file (`CApiLogFile.AFreedModelsTeardownLinesReachItsLogFile`, red with the file released
  first); the check of a log file's FIFO reader no longer depends on timing (a test seam where the probe closes its
  descriptor, LF48: red 3 of 3 with the early close planted); and the source check for names `windows.h` defines as
  macros knows more of them (`IN`, `OUT`, `OPTIONAL`, `ERROR`, ... read from mingw-w64's headers) and an enumerator
  too (`enum class side { IN, OUT };`) -- `OUT`, the second name of run 47566190992's Windows failure (renamed in
  ad057fa), passed it.
- **Generated NemoChonk and Muse Glimmer models for the C++ tests** (`tiny_model_spec::nemochonk()`, `CApiNemoChonk`;
  `write_tiny_muse_glimmer_mmproj_gguf()`, `CApiMuseGlimmer`), the two architectures the b13197-b13548 bumps could not
  reach. NemoChonk: slot restore, `-ub 1`, two slots with a cache per sequence and a unified one, the lightning
  indexer's top-k, the MTP block in the model's file (b13448), the rollback of a rejected draft's gated delta product
  (b13518: `n_rs_seq` and `rs_replay`, and red with the replay stride reverted), the router's bias space and the decay
  bound; every tensor of the trunk read. Glimmer 1.5: the image cells, the position table of a non-square grid read
  otherwise by 1.5 and 1.0,
  the two slabs of the temporal patch embedding and which frame of a pair goes through which, the video template with its stamps and separators, the 2 x 2 video
  pooling of 1.5, and the frame indices of b13489 and b13509; every projector tensor read. Each red against the
  upstream change it holds.
- **A generated Qwen (v1) for the C++ tests** (`tiny_model_spec::qwen1()`, `CApiQwen1`): its file with the RMS
  norm's epsilon under the LayerNorm key loads and answers as the one with the RMS key (llama.cpp b12990), the half of
  that change no test reached; every tensor read (`CApiEveryTensor`), its weight scales applied.
- **A generated GroveMoE for the C++ tests** (`tiny_model_spec::grovemoe()`, `CApiGroveMoe`): its adjugate experts,
  whose input, routing weights and views llama.cpp b13067 fixed, are held by an equivalence with a model of plain
  experts, with two and with three experts per token, red against each of the fix's three changes (with three experts
  the old views read past the expert outputs); a group size that does not divide the expert count is refused by name.
- **A generated DeepSeek-V2 for the C++ tests** (`tiny_model_spec::deepseek2()`, `CApiDeepseek2`): the latent attention
  and the expert layout of DeepSeek V3, Kimi K2 and GLM 4.7 Flash, which no CI model covers -- slot save and restore,
  `-ub 1`, flash attention on and off, two slots at once, every tensor read, the weight scales, the trainer's refusal,
  and DeepSeek-V2's YaRN magnitude (the cos/sin magnitude 1, the softmax scale times mscale_all_dim's mscale squared),
  which no test reached since llama.cpp b12865 moved it into the model. `test_deepseek2.cpp` holds every
  logit of the model, plain and with DeepSeek-V2's YaRN, to a double-precision reference written from DeepSeek's own
  implementation (about 1e-6 apart, with a router selection bias that changes the chosen experts and norm weights away
  from one), so a magnitude or a scale both sides of an equivalence share is seen too; the latent attention's sizes
  differ from each other except the nope and value head widths, which DeepSeek-V2/V3 share as well (128).
- **The build record is compiled into the library** (TODO A12): `jllama_build_record()` returns the lines of the
  `jllama-build.txt` every natives directory carries (without `signed`, which the signing after the build
  decides), and `LlamaModel.getJllamaBuildInfo()` answers from it for a library loaded without that file -- on
  Android, which loads the library by soname, it was empty; `Jllama.buildRecord()` in `llama-ffm`. A commit reconfigures
  the build (the files git writes on one are configure dependencies), so the record and `jllama-build.txt` name
  the commit the library was built from, where they kept the commit of the last configure.
- **`RouterClient.downloadModel` and `deleteModel`** (TODO AB7): a router downloads a Hugging Face
  repository (`POST /models`, with an optional `:tag`) in a worker of its own, and removes a model with its
  files (`DELETE /models?model=...`); both were reachable over raw HTTP only.
- **Transcription without HTTP** (TODO AB8): `LlamaModel.handleTranscriptions(audio, requestJson)`, the C API's
  `jllama_transcriptions` and `FfmLlamaModel.transcriptions` run llama.cpp's `/v1/audio/transcriptions`: the
  template's ASR preset builds the chat request (`convert_transcriptions_to_chatcmpl`), the answer is upstream's
  transcript object. Form fields may be JSON numbers or strings; a model without audio input is a `LlamaException`
  (`JLLAMA_STATUS_ERROR`), what the route refuses an `InvalidRequestException`. It was reachable through the
  embedded server only. `OpenAiCompatServer` serves it as `POST /v1/audio/transcriptions` (a `multipart/form-data`
  body with the clip as `file`, read by the new `MultipartFormData`, which refuses a boundary longer than the 70
  characters RFC 2046 allows: the delimiter search costs its length at every byte of the body; a model that does
  not hear is answered `501`, as llama.cpp's route answers it). Streamed as upstream streams it
  (`"stream": true`): `LlamaModel.streamTranscriptions`, the C API's `jllama_transcriptions_stream_request`
  (received with `jllama_chat_completions_stream_receive`), `FfmLlamaModel.transcriptionsStream`, and the route
  answers server-sent `transcript.text.delta` events, `transcript.text.done` and `data: [DONE]`.
- **`RouterClient.openModelEvents()`** (TODO AB7): the server's `GET /models/sse` stream as
  `RouterModelEvent`s (model, event, status, exit code, data), read one at a time from a
  `RouterModelEvents` whose `close()` ends a waiting `next()` from another thread. A router reports its
  workers' states and downloads -- since llama.cpp b13085 also the files an instance fetches while it loads (a
  model of a preset that is not in the cache) --, a single-model server its own download and load (llama.cpp b12637). The
  stream goes over a socket of its own (HTTP/1.1, chunked, length-delimited or close-delimited bodies),
  since `HttpURLConnection.disconnect()` does not reliably end a read in progress on another thread.
  Since it writes its headers itself, a `RouterClient` refuses an API key with a control character other
  than a tab (`IllegalArgumentException`): a line break in the key started a header of its own there.
- **An RPC server on port 0, which names the port the system picked** (TODO X1-13): `RpcServer.startLocal(0)`
  / `startOnNetwork(host, 0, ...)` serve on a free port and `getEndpoint()` names it; the C API's
  `jllama_rpc_server_serve` takes port 0 and `jllama_rpc_server_port()` reports the port (from
  `ggml_backend_rpc_server_port()`, `patches/0015`), and so does `FfmRpcServer.port()`. Before, port 0 was
  refused, and a host had to probe for a free port, which another program could take before the server
  bound it. Every RPC server of the tests starts on port 0 now.
- **Tensor placement, the fit, the draft context, reverse prompts and the lookup caches in `ModelParameters`** (TODO AB5): `addTensorOverride(pattern, bufferType)` / `addDraftTensorOverride` (`--override-tensor`, `--spec-draft-override-tensor`; one rule per call, a comma in either part or an `=` in the pattern refused, since llama.cpp splits the value there), `enableCpuMoe()` / `enableDraftCpuMoe()` / `setDraftCpuMoeLayers(int)` (`--cpu-moe`, `--spec-draft-cpu-moe`, `--spec-draft-n-cpu-moe`), `setFitTarget(int...)` / `setFitContext(int)` (`--fit-target`, `--fit-ctx`), `disableHostBuffer()`, `setRepack(boolean)`, `setOpOffload(boolean)`, `enableBackendSampling()`, `setDraftCacheTypeK/V(CacheType)`, `setDraftThreads(int)`, `setDraftThreadsBatch(int)`, `setDraftUbatchSize(int)`, `addReversePrompt(String)` (one stop per call) and `setLookupCacheStatic/Dynamic(String)`. The C++ contract checks that the server's parser takes every name and the draft cache types, and `CApiDraft.TheModelOptionsOfTheJavaApiLoadTheModelAndItAnswers` loads a model with each.
- **`ModelParameters.setUiConfig(String)` and `setUiConfigFile(String)`** (`--ui-config`, `--ui-config-file`; TODO AB4): the WebUI's default settings of a model, which `GET /props` reports as `ui_settings` -- an attached `NativeServer` reports the model's unless its own argv names others (`patches/0084`). The two replace each other, like `setChatTemplate` and `setChatTemplateFile`.
- **`LlamaModel.getJllamaApiVersion()`, and a warning for natives of another version** (TODO AB9): the
  `net.ladenthin:llama` version the loaded native library was built as, from the library itself
  (`jllama_api_version`), so it answers on Android, where no `jllama-build.txt` ships. The loader compared
  only the llama.cpp tag with the classes, so natives of another version on the same tag mixed silently; it
  warns on stderr now when the library's version (`jllama.version` of the build file, else its own) differs
  from the version of the classes, which the build writes into a resource next to `loader.ForeignBuildCheck`.
  The library is asked only when its build file does not name the version, and a library older than
  `jllama_api_version` counts as unknown: it made `LlamaModel` fail to initialize (`UnsatisfiedLinkError`).
- **Chat options of llama-server as `ModelParameters` setters** (TODO AB4): `setReasoning(Reasoning)`
  (`--reasoning on|off|auto`: `enable_thinking` for every chat), `setReasoningPreserve(boolean)`
  (`--[no-]reasoning-preserve`), `enableSkipChatParsing()` (`--skip-chat-parsing`), `disablePrefillAssistant()`
  (`--no-prefill-assistant`), `setChatTemplateFile(String)` (`--chat-template-file`, replacing an earlier
  `setChatTemplate` and the other way round) and `setLogPromptsDir(String)` (`--log-prompts-dir`). The model
  reads them at load, so an attached `NativeServer` serves them too; `test_model_flags.cpp` holds every name
  and the `Reasoning` values to llama.cpp's server parser.
- **Embeddings of typed and multimodal content** (TODO AB2): `jllama_embeddings()`, `LlamaModel.handleEmbeddings`
  and `FfmLlamaModel.embeddings` take the inputs llama-server's `/embeddings` takes since #29556 -- typed
  content (`{"content": [{"type": "text" | "image_url" | "input_audio" | "input_video", ...}]}`) and the raw
  multimodal prompt object -- which they refused as no prompt or as if the model had no projector. Text is
  tokenized as before, media reach the projector on the worker as on the completion paths; `patches/0085`
  declares upstream's `oaicompat_content_load_media` for that
  (`CApiVisionEmbeddings.TypedContentAndMultimodalPromptsAreEmbeddedAsUpstreamDoes`, red before).
- **Tokenization without control tokens:** `jllama_tokenize_request()` (C API),
  `LlamaModel.handleTokenizeRequest(String)` and `FfmLlamaModel.tokenizeRequest(String)` take the body of
  llama-server's `POST /tokenize` -- `content` (a string, or an array of strings and token ids),
  `add_special`, `parse_special`, `with_pieces`. With `"parse_special": false` the text of a control token
  stays text; every other tokenizer call reads it as the token, so a host could not tokenize untrusted text
  without them (TODO AB13). `CApiTokenizeRequest.ParseSpecialDecidesWhetherTheTextOfAControlTokenIsThatToken`,
  `TokenizeRequestTest`, `FfmLlamaModelIntegrationTest#aTokenizeRequestReadsParseSpecialAsUpstreamsRouteDoes`.
- **Where an embedded server listens:** `jllama_server_listening_addresses()` (C API),
  `NativeServer.getListeningAddresses()` and `FfmNativeServer.getListeningAddresses()` list the addresses
  as llama-server prints them (`http://127.0.0.1:43289`, `https://...` behind TLS, `unix://<path>`), with
  the port the system picked for `--port 0`. A caller had to probe for a free port first, which another
  program can take before the server binds it (TODO N4; `patches/0075` hands the addresses over). The C++
  tests' attached servers start on port 0 now. `CApiServer.AServerNamesTheAddressesItListensOn`,
  `NativeServerTakenPortTest#aServerStartedOnPortZeroNamesTheAddressItListensOn`,
  `FfmLlamaModelIntegrationTest#anAttachedServerOnPortZeroNamesTheAddressItListensOn`.
- **`ModelParameters.setMediaPath(String)`** (upstream `--media-path`): a `file://` URL in an image,
  audio or video part names a file below that directory. `ContentPart.videoUrl` promised such URLs,
  and Java could not set the directory (TODO AB3). `MediaPathIntegrationTest` holds it with CI's vision
  pair: `file://picture.jpg` gives the prompt tokens of the same picture sent as a file, a name with
  `..` and a missing file are invalid requests.
- **The configure-time checks of `llama/cmake/` have tests of their own** (the ctest `configure_checks`,
  `src/test/cmake/test-configure-checks.cmake`: each check over trees it writes, with the outcome it must
  have), and three of them refuse more (TODO CM5, CM6, CM7): the prefetch check refuses a tree without
  `quants.c`, one whose x86 kernels hold other than four `_mm_prefetch` calls and a call spelled
  `_mm_prefetch (` or in another source of the kernels -- each passed before; the aligned-free check refuses
  a plain `free(buffer->context)` in a file that allocates with `ggml_aligned_malloc`, also when it calls
  `ggml_aligned_free` elsewhere; and the backward-ops check pins the SHA-256 of the assertions of
  `ggml_compute_backward` and `ggml_build_backward_expand`, so an assertion upstream adds inside a case
  `patches/0044`'s walk accepts fails the configure with the statements to review.
- **A chat message carries a name** (`ChatMessage.withName(String)` / `getName()`, sent as the message's
  `name`): the tool a tool result answers for, the speaker of a user turn. llama.cpp hands it to the chat template.
  langchain4j's `ToolExecutionResultMessage.toolName()` and `UserMessage.name()` reach the request through it
  (TODO K12; they were dropped).
- **`ModelParameters.setEmbeddingNormalisation(int)`** (`--embd-normalize`): how a pooled embedding is
  normalised (-1 none, 0 int16, 1 taxicab, 2 Euclidean -- the default --, p-norm above); a request's
  `embd_normalize` overrides it (`EmbeddingNormalisationIntegrationTest`).
- **A quantization reports its progress and can be cancelled**: `jllama_quantize_watched()` and
  `jllama_quantize_target_watched()`, `LlamaQuantizer.quantize` / `quantizeToBitsPerWeight` /
  `quantizeToSize` with a `LoadProgressCallback`, and the same in `llama-ffm`'s `Jllama`. The callback
  is called on the calling thread with 0, at least every 100 ms with the fraction of the tensors
  started (0 during a target's search) and with 1 before the file replaces the output; `false`
  cancels the run -- llama.cpp checks before every tensor and throughout the search -- which then
  writes nothing and keeps the old output.
- **`ModelParameters.disableLogPrefix()` / `disableLogTimestamps()`** (`--no-log-prefix` /
  `--no-log-timestamps`): both are on by default, and the builder could only turn them on. Each replaces
  its opposite, like the other enable/disable pairs. The Javadoc of `ModelParameters` and
  `InferenceParameters` names the defaults llama.cpp b13019 has (ubatch 512, keep 0, special tokens off,
  continuous batching on, the sampling defaults of the model file first, only -1 a random seed, `-ngl`
  -1 auto and -2 all).
- **The image token budget of a vision projector**: `ModelParameters.setImageMinTokens(int)`,
  `setImageMaxTokens(int)` (`--image-min-tokens`, `--image-max-tokens`) and `setMtmdBatchMaxTokens(int)`
  (`--mtmd-batch-max-tokens`), each refusing a value below 1. Since llama.cpp b13013 a projector with a
  dynamic resolution caps an image below the model's own limit by default (Qwen-VL: 2116 tokens instead of
  4096, see "Changed"); `setImageMaxTokens` raises it again.
- **`repetition_penalty` as an alias of `repeat_penalty` in `OpenAiCompatServer`**, as llama.cpp's own
  request schema reads it since b12903 (the name Hugging Face's generation config and vLLM use): the chat
  and completion routes, `/v1/responses` (passed through to the chat request) and `/tts`.
  `repeat_penalty` wins when a request names both.
- **The width of an embedding row in the model meta**: `n_embd_out` of `jllama_model_meta` and
  `ModelMeta.getNEmbdOut()` -- `n_embd`, or the output width of a dense projection the model applies
  after the pooling (a Sentence Transformers BERT since llama.cpp b12863, EmbeddingGemma), which is the
  length of every vector `embed()` and `handleEmbeddings()` answer. A payload without the key answers
  `getNEmbd()`.
- **Scaled weights, K2 Horizon's reasoning budget and the s390x kernels are held more closely
  (review of 2026-11-28).** `test_scaled_matmul.cpp` holds NVFP4 and FP8 E4M3 matmuls with a weight
  scale of every shape ggml takes -- one value, one per channel, one per expert, one per channel of each
  expert, `MUL_MAT` and `MUL_MAT_ID` -- to a double-precision product of weights decoded by a decoder of
  its own, written from the layout llama.cpp's converter writes; ggml's `to_float` has to agree with it
  bit for bit. The model-level NVFP4 test compares a file with its scales against one with them folded
  in and cannot see a factor both share: a halved UE4M3 block scale left it green and reds the new test,
  as do a factor in either dot product, a mixed-up expert index, a dropped expert scale and a dropped
  channel scale. `CApiReasoningBudget.TheBudgetForcesK2HorizonsCloserAndNotItsCallSection` runs the
  budget over the K2 Horizon template on the random model (the forced text is `</ifm|think>` or
  `</ifm|think_fast>`, red with the call section first), and `K2HorizonToolCalls` streams the answer a
  character at a time (red without #32993) and tells the K2 parser from the automatic one by a
  preserved token the template never writes. `c_abi`'s matrix check (`kquant_matmul.h`) moves its
  activations off the grid to hold the activation quantizer's rounding direction (a truncating Q8_0 or
  Q8_1 quantizer passed before, on s390x and x86), keeps random activations away from rounding
  boundaries (a fused multiply-add in GCC's gnu11 on aarch64 could round one quant the other
  way), adds eight columns (x86's tiled K-quant kernel), Q1_0 and the repacked Q2_K, Q5_K, Q6_K
  and Q1_0, fails when a CPU with AVX2, DOTPROD or VXE repacks nothing, and fails in
  `build-linux-s390x` unless ggml loaded a module with VXE (`JLLAMA_C_ABI_REQUIRE_CPU_FEATURE`).
  Measured on x86 (AVX-512), s390x z15 and aarch64 armv8.6 under qemu.
- **Speculative decoding with a trained MTP head is tested over JNI.** `MtpDraftIntegrationTest`
  loads llama.cpp's own server CI fixture `small-test` (b12838, #28815: a 95M Qwen3.5 with an MTP
  head, Apache-2.0, new in `.github/models.csv` as feature `mtp`, 191 MB) and holds that
  `--spec-type draft-mtp` drafts tokens the model takes (22 of 73 accepted, measured) while the greedy
  answer stays the model's own, token for token; without a speculative type the head drafts nothing.
  The C API tests drive the same paths over random weights, whose drafts are all rejected.
- **A failed model load names the loader's reason.** llama.cpp logs why a file did not load and hands
  back only a null model, so the message used to end at "could not load model from given file path";
  the engine now keeps the last `error loading model:` line of the loading thread and appends it
  (`LlamaException`, the C API's `jllama_last_error()`, a vocab-only load too) -- e.g. "could not load
  model from given file path: llama_model_loader: failed to load model from <path>", or b12818's
  "tensor '...' of type f8_e4m3 requires a weight scale, but '...scale' is missing; re-convert the
  model". The logger that keeps it is the process's for good: the engine runs `common_init()` once and
  sets common_log's prefix and timestamps itself on every load, because `common_init()` points the
  logger at llama.cpp's default and so took the reason away from a load on another thread (769 of 1000
  lost, measured by the review; `check-common-init.cmake` holds `common_init()`'s body to what the engine
  repeats). `CApiLoadErrors` (also with a second thread loading), `CApiFp8Weights` and `LoadRefusalTest`
  (over JNI, model-free).
- **`tool_choice` with `allowed_tools`** in `OpenAiCompatServer`'s chat and Responses translators
  (OpenAI's shapes: `{"type":"allowed_tools","allowed_tools":{"mode":...,"tools":[...]}}` and the flat
  Responses form), validated as llama.cpp b12731 (#31564) validates it: a name no supplied tool carries
  (also in a request without tools, which used to drop the choice) or two supplied tools carry, an empty
  `required` set and another type are `400`; an empty `auto` set is `none`. The choice goes to llama.cpp
  as it came, which holds the call to the named tools for every chat format (`patches/0048`, see below).
- **A named tool choice for every chat format and route** (`patches/0048`). llama.cpp restricted the call
  to the named or allowed tools only for the formats its automatic parser handles; the specialized parsers
  (Qwen3-Coder, the Harmony formats, DeepSeek, Kimi, Gemma 4, Inkling, ...) offered every tool, so the C
  API, JNI, FFM and `NativeServer` could return a call to a tool the request did not allow (measured:
  naming `set` called `get`). The patch offers only the allowed tools, and makes the embedded server read
  the Responses shape on `/v1/responses` (a 400 before) and Anthropic's named tool and `none` on
  `/v1/messages` (`required` over every tool, and dropped, before). `CApiChatTokens`, each red without it.
- **`InferenceParameters.withToolChoiceFunction(name)` / `withAllowedTools(mode, names...)` and
  `ChatRequest.withToolChoiceFunction(name)`**: OpenAI's named function and `allowed_tools`, which
  `withToolChoice(String)` could not send (it encodes a string). `ToolCallingIntegrationTest` holds that
  the named one of two tools of one shape is the one called.
- **Quantization to a target** (llama.cpp b12669): `LlamaQuantizer.quantizeToBitsPerWeight` and
  `quantizeToSize` quantize a GGUF file to an average number of bits per weight or a file size, as
  `llama-quantize --target-bpw` / `--target-size` do: llama.cpp picks the type of every tensor so that
  the file reaches the target at the lowest error it estimates from the importance matrix, which these
  methods require. The C API has it as `jllama_quantize_target` (a target out of range or without a
  matrix is `JLLAMA_STATUS_INVALID_ARGUMENT` with its reason), `llama-ffm` as
  `Jllama.quantizeToBitsPerWeight` / `quantizeToSize`. The matrix's mean activations and statistics
  (`.in_sum`, `.stats`, which upstream's `llama-imatrix` writes) reach the search as they do from
  upstream's tool; no `.bpw_state` file of the search is kept. `CApiEnumSweep` holds it on the wide
  random model -- 3, 4.5 and 6 bits per weight land at 2.98, 4.49 and 5.95 and name IQ3_XXS, Q4_K_M
  and Q6_K, a third of the F16 file's size is kept and names F16, every result loads and answers, red
  without the target reaching the quantizer -- and `QuantizerIntegrationTest` on CI's draft model.
- **More of llama.cpp's request and sampler options.** `Sampler.ADAPTIVE_P` and `Sampler.TOP_N_SIGMA`
  (upstream's sampler names `adaptive_p` and `top_n_sigma`, which the enum lacked) with
  `InferenceParameters.withAdaptiveTarget` / `withAdaptiveDecay` for the adaptive-p sampler (the
  decay refused outside 0..0.99, as the server does); `withBackendSampling`; `withLoraAdapters(Map)`,
  the adapters of one request (id to scale, the model's own scales untouched); `withPreservedTokens`
  (read by the raw completion paths; the chat paths drop it, as llama.cpp's server does);
  and `ModelParameters.setSpecDraftBackendSampling(boolean)` (`--spec-draft-backend-sampling` /
  `--no-spec-draft-backend-sampling`). The request keys are held to llama.cpp's schema and the
  sampler names to its parser by the C++ wire contracts; `CApi` and `CApiDraft` run them on the
  random model.
- **`jllama_model_interrupt`** (C API, `jllama_api.h`): the first half of `jllama_model_free` on its
  own -- every call that waits for the model's inference loop returns `JLLAMA_STATUS_INTERRUPTED`
  within about a second, nothing is released. For a host that waits for its calls in flight before
  it frees; `FfmLlamaModel.close()` uses it (`CApiInterrupt`).
- **`llama-ffm` takes a video decoder**: `FfmLlamaModel.load(parameters, progress, VideoDecoder)` over
  `jllama_model_load_video`, with the core's `VideoDecoder` / `VideoStream`, as
  `new LlamaModel(parameters, progress, decoder)` does over JNI (`FfmVideoDecoderTest`, model-free, and
  `FfmVideoDecoderIntegrationTest` on CI's vision pair, which the `llama-ffm` job fetches now).
- **`GgufMetadata.getSuppressTokens()`**: the token ids of `tokenizer.ggml.suppress_tokens`, which
  llama.cpp never samples, read without loading the model.
- **Video input.** `ContentPart.videoFile(Path)`, `videoBytes(byte[], String)` and
  `videoUrl(String)` put a video into a chat message; llama.cpp samples its frames (4 per second,
  `setVideoFps`) and gives them to the vision projector as images, so every model loaded with a
  vision `--mmproj` takes it (`LlamaModel.supportsVideo()`). The video is decoded by the `ffmpeg`
  and `ffprobe` programs of the machine -- llama.cpp's own decoder; this library adds none --
  found on `PATH` or in `setVideoFfmpegDir`. Without them a request with a video is refused
  (`InvalidRequestException`, `400`) and nothing else changes.
  **Where no ffmpeg can be run, a `VideoDecoder` hands in the frames:**
  `new LlamaModel(parameters, progress, decoder)` with `callback.VideoDecoder` / `VideoStream`
  (C API: `jllama_model_load_video` with a `jllama_video_decoder`), the door for a media library
  that is there anyway. The `llama-android` AAR brings the one for Android,
  `net.ladenthin.llama.android.MediaRetrieverVideoDecoder` over the platform's
  `MediaMetadataRetriever`, and the example app attaches videos with it. The AAR build now needs an
  Android platform's `android.jar` (`ANDROID_HOME`).
  `OpenAiCompatServer` reports `modalities.video` in `GET /props`
  (`OpenAiServerConfig.Builder.supportsVideo`) and forwards `input_video` / `video_url` parts as
  before; the LangChain4j adapter maps `VideoContent`. Tested from C++ (`CApiVideo`: frames
  counted in the prompt tokens for mp4 and Matroska, the frame rate option, both part names, a
  machine without ffmpeg) and from Java (`VideoInputIntegrationTest`, also over HTTP), with ffmpeg
  installed in the two Linux test jobs.
- **`OpenAiCompatServer` refuses requests from somewhere else** once `corsAllowOrigin` is not `*`
  (new CLI option `--cors-origins`; the values are llama.cpp's: `*`, `localhost` -- the server's own
  origin only --, or a comma-separated list of origins). `OriginGuard` applies the rules of llama.cpp's own server
  (upstream #32098): a foreign `Origin` or `Sec-Fetch-Site`, and on a loopback connection a `Host`
  that names neither loopback nor the host of an allowed origin (DNS rebinding), are answered `403`
  `permission_error` before any route runs. The `Access-Control-Allow-Origin` header alone only hid
  the response from a foreign page; the request still ran. **Behaviour change for a configured
  origin:** such a server answered every request before, with the configured value in the header;
  a list or `localhost` is now answered with the one origin that asked, and `Vary: Origin` is set.
  The default `*` is unchanged, and so is every client that is no browser.
- **The loader explains a natives directory the JVM cannot load from.** When a load fails and the
  path holds a character the platform encoding (`sun.jnu.encoding`, on Windows the ANSI code page)
  cannot represent, the `UnsatisfiedLinkError` says so and names `net.ladenthin.llama.tmpdir` /
  `java.io.tmpdir`, where it used to read "Can't find dependent libraries" only.
- **`TextToSpeech.getVoices()`** (and `FfmTextToSpeech.getVoices()`, `jllama_tts_voices()` in the C
  API): the predefined voices of a model that ships some in its projector (llama.cpp b12061: Pocket
  TTS without voice cloning, LFM3-Audio), to pass as `voice` to `synthesize`. Empty for a model
  without them (Qwen3-TTS).
- **`POST /v1/audio/speech` on `OpenAiCompatServer`** (also `/audio/speech`), OpenAI's speech
  route as llama.cpp serves it since b12238: `input`, `voice` (a name or `{"id": ...}`), `lang`,
  `response_format` `wav` or `pcm` (`audio/pcm;rate=<n>;encoding=signed-int;bits=16`). The server
  takes the engine as a `SpeechBackend`: `new OpenAiCompatServer(model, config, textToSpeech)`, or
  any implementation of the interface. Without one the route answers `501`; `stream_format` other
  than `audio` and another `response_format` are `400`. `GET /props` lists
  the engine's `voices`.
- **`POST /tts` on `OpenAiCompatServer`**, llama.cpp's own speech route: `input` (or `prompt`),
  `voice`, `lang`, `speaker_ref_b64` (an audio file whose voice is cloned), `n_predict`, `top_k`,
  `seed`, `temperature`, and `response_format` `wav`, `pcm` (32-bit float samples) or `pcm16`. The
  options reach the engine as a `SpeechOptions` (`SpeechBackend.synthesize(text, voice, language,
  options)`, a default method an engine overrides). `stream` is refused: the audio is answered in
  one piece.
- **`OpenAiServerConfig.speechLanguage` / `speechVoice`**: the language and voice the speech routes
  of `OpenAiCompatServer` use when a request names none, as llama.cpp's `--tts-lang` /
  `--tts-voice` (b12283). A speaker reference in the request overrides the default voice.
- **Merging importance matrices**: `LlamaQuantizer.mergeImportanceMatrices(inputs, output[,
  legacyFormat])`, `jllama_imatrix_merge()` in the C API and `Jllama.mergeImportanceMatrices` in
  `llama-ffm` add up matrices of one model computed over different texts, as `llama-imatrix` does
  with several `--in-file`. Inputs are GGUF or the legacy binary format, the output either; one
  input converts a file between the two. Matrices whose chunk sizes or tensor shapes differ are
  refused; two models of the same shape are not told apart, so the inputs have to be one model's.
- **`TextToSpeech.synthesize(text, SpeechParameters)`** (and `FfmTextToSpeech`,
  `jllama_tts_synthesize_options()` with `jllama_tts_options` / `jllama_tts_options_init()` in the C
  API -- a static inline over the exported `jllama_tts_options_init_size()`, so a library that grew
  never writes past an older caller's struct, and a `struct_size` that is no version of the header is
  refused): every option of llama.cpp's `/tts` route in one immutable builder -- the voice, the sampling
  (`topK`, `topP`, `repeatPenalty`, `seed`, `temperature`) and the delivery of a model that controls
  it, `speed` and `loudness` (llama.cpp b12431, ZONOS3 Mini). A model without delivery control
  refuses a speed other than 1 or a loudness other than 0, and values out of range (a top-p outside
  `[0, 1]`, a speed or repetition penalty `<= 0`, a loudness `> 0`) are refused before the model is
  touched; both are an `InvalidRequestException` (`JLLAMA_STATUS_INVALID_REQUEST`). The
  `jllama_tts_options` struct carries its own size, so a later field is added without another
  function. `OpenAiCompatServer`'s `/tts` reads `top_p`, `repeat_penalty`, `speed` and `loudness`
  (also as strings, as a multipart form sends them), and its `/v1/audio/speech` every `/tts` field,
  as upstream converts the request since b12431 -- a `speed` other than 1 is no longer a `400`.
  ZONOS3 Mini joins the CI model set (`ZonosTtsIntegrationTest`), and the C++ suite writes a random
  ZONOS3 pair of its own (`CApiZonos3`), so the delivery path runs in every C++ test job without a
  download.
- **`TextToSpeech.synthesize(..., float temperature)`** (and `FfmTextToSpeech`,
  `jllama_tts_synthesize_temperature()` in the C API): the temperature a pipeline samples its audio
  frames at (Pocket TTS, llama.cpp b12218); `TextToSpeech.MODEL_DEFAULT_TEMPERATURE` (-1) is what
  the other overloads pass.
- **`ModelMeta.getVoices()`** and `voices` in the model meta (`jllama_model_meta`): the predefined
  text-to-speech voices of a model loaded through `LlamaModel`, as upstream's `GET /props` lists
  them; empty for every other model.
- **`extra_params` on `/v1/responses`** (`OpenAiCompatServer`): llama.cpp parameters the Responses
  API has no field for (`{"seed": 42, "min_p": 0.05}`) are merged into the converted request, as
  upstream does since b12022.
- **`ModelParameters.addShard(String)`** -- an extra GGUF shard of the model, anywhere on disk
  (upstream `--shard` / `--ple`, llama.cpp b12233); repeatable.
- **`ModelParameters.setMoeCacheCpuShare(float)`** -- the share of the MoE expert cache's misses the
  CPU computes instead of uploading them (upstream `--moe-cache-cpu-share`, llama.cpp b12191).

- **Quantizing with an importance matrix**: `LlamaQuantizer.quantize(input, output, type, threads,
  allowRequantize, importanceMatrixPath)`, `jllama_quantize_imatrix()` in the C API and the same
  overload of `Jllama.quantize` in `llama-ffm` take the file `llama-imatrix` computed (GGUF or the
  legacy format) and record it in the output under `quantize.imatrix.*`, as `llama-quantize` does.
  `QuantizationType.requiresImportanceMatrix()` names the nine types that cannot be written without
  one (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ2_M, IQ3_XXS, IQ3_XS, Q2_K_S); asked for without
  one, `LlamaQuantizer` throws `IllegalArgumentException` before the native call instead of failing
  with "code 1".
- **Computing an importance matrix**: `LlamaQuantizer.computeImportanceMatrix(modelPath, textPath,
  outputPath[, chunkSize, maxChunks, threads, gpuLayers])`, `jllama_imatrix()` in the C API and
  `Jllama.computeImportanceMatrix` in `llama-ffm` -- what the `llama-imatrix` tool does, in the
  library: the model reads a calibration text in chunks and the file it writes is the one
  `quantize` takes (and the one upstream's tools read and write). An overload takes a
  `LoadProgressCallback`, called after every chunk with the fraction done; `false` cancels.
- **`ModelParameters.setSpecTypes(SpecType, SpecType...)`** and the enum `SpecType` -- the types
  of speculative decoding (upstream `--spec-type`): `draft-simple`, the n-gram types, `none`.

### Removed
- **Enum constants no receiver accepts** (breaking; each could only fail or was silently dropped):
  `PoolingType.UNSPECIFIED` and `RopeScalingType.UNSPECIFIED` (the model's own choice is not calling
  the setter), `RopeScalingType.LONGROPE` and `MAX_VALUE` (not values of `--rope-scaling`),
  `QuantizationType.NVFP4` (written by converters, refused by the quantizer).
  `RopeScalingType.YARN2` is `YARN`.
  Tests now feed every enum value to llama.cpp's parser and run it against a model.

### Changed
- **`llama-langchain4j` over langchain4j 1.25.1**: an exception the handler's `onError` throws comes out of
  `JllamaStreamingChatModel.chat()` once the stream is over, langchain4j's own contract since 1.25.0 (it was logged and
  dropped); the stream still goes on after it.
- **The C++ tests' model generator shares its file handling** (`tiny_llama_gguf.hpp`): one path helper for the
  34 copies of the path code, a `gguf_file` that 28 of the standalone generators write through, and one snake VAE
  writer for MiniMax Music 3, YuE2 and Reverb; and the decoder generator, one function of 22 architecture switches,
  is a class per architecture now: `decoder_writer` writes the keys, the vocabulary, the global tensors and the
  layers of the plain llama decoder, and each architecture overrides the steps it changes; BERT, the importance
  matrix, Inkling 2 and its DSpark draft and the Fish backbone write through the same helpers, and the eleven
  GPT-2 byte vocabularies through one vocabulary helper; and the tests' GGUF rewriters copy a model through one class. Every file a test writes
  is byte for byte what it was (TODO.md, GN-R, for the stages left). The C++ tests share their common logic too:
  `c_api_test_support.hpp` (owned strings, scope guards, argv loads, files, environment, polling, the log capture,
  answer comparisons, the suites over one shared model, speech pairs and WAV readers, server health waits and stop
  harnesses, meta, tokenize, stream and metrics helpers), `llama_direct_support.hpp` (CPU loads, batch decodes and
  reference math of the tests that call llama.h directly), `upstream_templates.hpp`, and one temporary-path helper,
  LoRA writer and set of small GGUF builders; 3,369 lines fewer, with every test asserting what it asserted. A
  second pass wrote once what differed only in its values: the per-architecture "answers and restores its slot"
  scenarios, the load-a-file-and-compute-one-thing helpers, the drafting, load-refusal, router, RPC and
  refusal-with-its-reason checks, the request builders, tables (`TEST_P`) for the UTF-8, error-type, task-type
  and stop-string cases of the small suites, and the generator's shared blocks (every file byte-identical);
  2,081 lines fewer again.
- **`OSInfo.isAndroid()` starts `uname -o` once** (TODO Ld13): whether this is Termux cannot change while the
  JVM runs, and every call -- the loader, every `NativeServer`, the natives folder lookup -- spawned the
  process again; the answer is kept per process runner -- also the answer of a `uname` that could not be started
  (Windows) or did not answer in time, which started the process, or waited the whole timeout, on every call.
- **The C++ suite runs under AddressSanitizer and LeakSanitizer in CI** (TODO ME4): the new job
  `test-cpp-linux-x86_64-asan` builds the static test build, llama.cpp included, with `-fsanitize=address`
  and runs `ctest` with leak detection; a memory error or a leak fails it. ggml-rpc's two process-lifetime
  caches are suppressed (`.github/lsan-suppressions.txt`), the five address-space-limit cases of the trainer
  and one template case with a known reference cycle of llama.cpp's jinja closures are left out. The router
  test's worker processes report into files the test reads, so a leak in a worker fails it too.
- **An edited patch rebuilds an existing build directory** (TODO CM2): `llama/patches/*` is a configure
  dependency, and the applier puts a llama.cpp tree it patched back to its commit and applies the current
  set when the patch set changed -- only when the tree's fingerprint proves it holds exactly the stamped
  modifications; a hand edit still stops the configure. Before, the build went on with the old tree and the
  next reconfigure failed with "configure into a FRESH build directory".
- **A Metal build always embeds its shaders** (TODO CM11): `llama/CMakeLists.txt` forces
  `GGML_METAL_EMBED_LIBRARY` ON on Apple. A build without it looks for a compiled `default.metallib` or the
  `kernels/*.metal` sources at run time, which no natives jar ships; the configure copied a
  `ggml-metal.metal` that upstream no longer has (behind the deprecated `LLAMA_METAL`), and `LlamaLoader`
  extracted that file when a jar carried it. Both are gone, and the macOS CI jobs no longer pass the
  deprecated `-DLLAMA_METAL_EMBED_LIBRARY=ON`.
- **`jllama_finetune` reports a refused configuration as `JLLAMA_STATUS_INVALID_ARGUMENT`** (TODO T7), as
  the quantizer's target does: a configuration that does not parse or names a value out of its range (every
  refusal of `TrainingParameters`, and a missing `model_path` or `output_path`). What the file system refuses
  (a model or corpus that cannot be read, an output that cannot be written) stays `JLLAMA_STATUS_ERROR`.
  FFM's `Jllama.finetune` throws `IllegalArgumentException` for it, as `TrainingParameters` does before a
  JNI run.
- **`jllama_video_decoder` starts with `size_t struct_size`** (TODO C13), which a caller sets to
  `sizeof(jllama_video_decoder)`: a field appended to the struct later is read only from a caller whose
  struct covers it, so the struct can grow without a new load function. `jllama_model_load_video` refuses a
  size below this version's fields with `JLLAMA_STATUS_INVALID_ARGUMENT` and calls none of the decoder's
  callbacks, `release` included. **A C caller of 6.0 has to set the field**; the JNI and FFM paths do it
  themselves.
- **`JllamaEmbeddingModel` (llama-langchain4j) embeds a request in one call** (TODO K11). It made one
  native call per segment; it implements langchain4j's `doEmbed(EmbeddingRequest)` now and hands all
  inputs to `LlamaModel.embed(Collection)`, which the server spreads over its slots. Listeners added with
  `addListener` see every path as before. A model loaded with pooling `none` is refused by name (it has one
  vector per token, not per text), where the adapter returned each text's first token row
  (`JllamaEmbeddingModelTest`).
- **`chatWithTools` forces a call in its first round only.** A tool choice that forces a call --
  `required`, or a named function -- holds for the first round; the rounds after it run with `auto`.
  Forced in every round, the model could never answer the tool results, and the loop ran to its cap with
  a call as its last response (`ToolCallingAgentTest`).
- **Fine-tuning refuses a model with weight scales** (`patches/0044`). Since b12818 a weight's
  `<matrix>.scale` is a source of the matmul, whose backward pass ignores it: such a model (FP8 and NVFP4
  conversions carry scales) trained without an error and with every gradient through a scaled weight off by
  its scale. It is refused now, naming the matmul (`CApiTrainer`, red without the check).
- **The LLM Service app needs Android 13 and targets Android 17** (`minSdk` 33 from 28, `targetSdk` 37 from 35,
  `compileSdk` 37.2): an example on the current platform, without compatibility code. The language picker uses the
  platform's `LocaleManager` (a language chosen before stays), `androidx.appcompat` and the launcher icons of Android 7
  are gone, the icon has a themed layer, the UI follows the device's dark mode (it was light in a dark window before),
  and data extraction rules keep the chat out of device-to-device transfers as well. `app_name`, translated on purpose
  into no language, is marked `translatable="false"`. The AAR keeps API 28, and so does its consumer fixture, which
  compiles against 37.2 and targets 37; the app's emulator job boots API 35 and also tests the language picker.
- **sccache 0.20.0** (from 0.19.0) on every cached build: `SCCACHE_DL_VERSION` in `build.sh` (the
  Linux and container builds) and the Windows action, each archive pinned by the SHA-256 mozilla
  publishes next to it (0.19.0 stays pinned as the one to fall back to with `SCCACHE_DL_VERSION`).
  Measured locally with the musl binary over a WebDAV server, the CI's backend: ggml-base and the CPU
  backend of the pinned llama.cpp, 26 compiles cold and 26 of 26 hits warm (30 s and 1 s), the probe
  of `build.sh` passing for `cc`, `clang` and `g++`, and the stats lines `build.sh` / `build.bat`
  parse unchanged. It still refuses a TU with `-Xclang -flto-visibility-public-std`, so the plain-clang
  Windows jobs keep `msvc-runtime-gnu-clang.cmake`. It reads the compressed `-E` output of a HIP
  compile with `--offload-compress` in its preprocessor cache mode (mozilla/sccache#2788), which a
  local build with the disk backend used to fail on; `build.sh` no longer advises `SCCACHE_DIRECT=false`.
- **Atmosphere 4.0.78** for `llama-atmosphere-agent` (its 288 tests pass, the model-backed ones skip
  without a model as before), **animal-sniffer-annotations 1.29.2** in the core, and the **Vulkan SDK
  1.4.357.0** for the Windows x86-64 Vulkan module (from 1.4.350.0), upstream's version since b10211
  (#26303) and the one the Windows arm64 Vulkan job already installed. The license record of the
  Vulkan and SPIR-V headers follows: Vulkan-Headers' `LICENSE.md` at `vulkan-sdk-1.4.357.0` (the
  copyright years and one sentence of its note changed, the two license texts did not).
- **Build images, pinned by digest as before:** dockcross `android-arm64`, `android-x86_64` and
  `manylinux_2_28-x64` from `20261028-1173e18` to `20261117-2eda373`. Between the two, dockcross
  changed only its own CI (`actions/checkout` v7), so the images are the same toolchains (NDK r30,
  gcc-toolset-14, glibc 2.28) rebuilt on refreshed base packages.
- **The plain-C test of every modular build job runs a model.** `c_abi` loads and tokenizes the C++
  suite's random llama model through upstream's C API and answers a completion through
  `jllama_model_load` / `jllama_completions`, so each library jar is proven to load and generate from
  plain C before any Java runs; the model is written by a small helper against the shipped `ggml-base`
  (ctest fixture `c_abi_model`), no download.
- **Dependabot reads every build of the repository**: the standalone projects `llama-atmosphere-agent` and
  `examples/server`, the two Gradle builds (AGP, Compose, AndroidX) and the composite actions, next to the
  reactor; it no longer proposes Kotlin 2.5, which CodeQL cannot extract yet. `.github/dependabot.yml` is
  therefore no template of bernardladenthin/actions here any more.
- **CI: sccache 0.23.0 (from 0.20.0).** 0.22.0 changed the cache version, so the first run after this compiles
  everything once.
- **CI: a build whose compiler cache fails says why.** `build.sh` starts the sccache server with a log and prints its
  first messages, with a warning on the run's page, when cache reads or writes failed. In one Publish run three Linux jobs
  got a read error for nearly every file and built uncached, the ROCm module for three hours instead of eight minutes,
  without a word about the reason.
- **CI: the Windows x86-64 jobs run on `windows-2025`.** GitHub deprecated the label `windows-2025-vs2026` on
  2026-12-01 (actions/runner-images#15373); both name the same image today.
- **Gradle 9.9.4 (`GRADLE_VERSION`), the Android Gradle Plugin 9.5.3 (`android-llmservice` and the AAR consumer
  fixture), the Compose BOM 2026.12.00 and activity-compose 1.13.1 (`android-llmservice`), OpenCL-Headers and
  OpenCL-ICD-Loader v2026.12.21 (the OpenCL modules' build), jsign 7.7 (the Windows signing step) and
  clang-format 23.1.8** (no source reformatted).
- **maven-enforcer-plugin 3.8.0 (from 3.7.0)**, in step with the sibling repositories. It needs Maven 3.9.0, which the
  build requires already.
- **logback-classic 1.6.10 and Project Reactor 3.9.1 (both test scope), pitest-maven 1.31.1,
  maven-source-plugin 3.5.0, git-commit-id-maven-plugin 10.1.1 and `codecov/codecov-action` v7.2.0**, in step
  with the sibling repositories;
  in the standalone `llama-atmosphere-agent` **Atmosphere 4.0.83, Jetty 12.1.16 and the ACP SDK 0.84.0** (no
  production code change needed), maven-source-plugin 3.5.0 and maven-surefire-plugin 3.7.0; exec-maven-plugin 3.8.0
  there and in `examples/server`. The two standalone poms had stayed behind the reactor's surefire and exec
  plugins, since Dependabot reads only the root pom and its modules. The agent also takes **JLine 4.7.1**, whose
  `Terminal` has a public `describe()` now; the test harness's method of that name is `screenDump()`.
- **logback-classic 1.6.8 (test scope), Project Reactor 3.9.0 (test scope, `ReactorIntegrationTest`),
  spotless-maven-plugin 3.12.0 (the core and the standalone `llama-atmosphere-agent`), Gradle 9.9.2
  (`GRADLE_VERSION`), the Android Gradle Plugin 9.5.2 (`android-llmservice` and the AAR consumer
  fixture), the Compose BOM 2026.11.01 and lifecycle 2.11.1 in `android-llmservice`,
  `ossf/scorecard-action` v2.6.0, `github/codeql-action` v4.39.4 and `anthropics/claude-code-action`
  v1.0.286**, in step with the sibling repositories. The BOM brings Compose UI 1.13.0 and Material 3
  1.5.0, which need AGP 9.1 or newer and compile against the minor API level 37.1: `android-llmservice`
  (and, to stay in step, the AAR consumer fixture) compiled against 37.1 from then on (37.2 now, see above), set with AGP's
  `compileSdk { version = release(37) { minorApiLevel = 1 } }` block. That requirement was missed at
  first, and the app's two CI jobs failed their AAR-metadata check against 37.0 (run 45073054816).
- **`anthropics/claude-code-action` v1.0.278**, in step with the sibling repositories.
- **logback-classic 1.6.7 (test scope), JLine 4.7.0 in the standalone `llama-atmosphere-agent` (no source
  change needed), `actions/setup-java` 6.3.0 and `anthropics/claude-code-action` v1.0.276**, in step with
  the sibling repositories.
- **A refused speech request is an `InvalidRequestException`** (`JLLAMA_STATUS_INVALID_REQUEST` in the
  C API, `400` from `/v1/audio/speech` and `/tts` instead of `500`): a voice the model does not have,
  a voice next to a speaker reference, a reference the pair cannot use or that cannot be read. It is
  a subclass of `LlamaException`, so existing handlers keep working.
- **`supportsSpeakerReference()` is `false` for a projector without its voice encoder** (Pocket TTS
  "without voice cloning"): llama.cpp reports the capability per pipeline, and a reference clip then
  failed to decode instead of being refused by name.
- A failed quantization names the importance matrix only for the file types that need one, and a
  reranker whose classification head lies in a `--shard` file is no longer refused at load.
- **CI model set: Pocket TTS, Chatterbox and LFM3-Audio** (`.github/models.csv`, features
  `pockettts`, `chatterbox`, `realtime`). `PocketTtsIntegrationTest` and `ChatterboxIntegrationTest`
  run the speech pipeline contract on them, `TtsChatTemplateIntegrationTest` and
  `RealtimeNativeServerIntegrationTest` default to the LFM3-Audio pair instead of skipping.
  Drama-3 (14.6 GB) stays a property-gated `TtsPipelineIntegrationTest`.
- **The CUDA modules are built with CUDA 13.5** (were 13.4), as upstream's release builds, and with
  the CCCL the toolkit bundles. They still need the CUDA 13 runtime; a GPU newer than Blackwell
  needs a driver new enough for 13.5.
- **`text.format` of `/v1/responses` is converted as llama.cpp converts it** (b12240): the format
  object becomes `response_format` with every key but `type` (`strict` and `description` included),
  it replaces a `response_format` the request also carries, `type` `text` removes one, and a `text`
  or `format` that is not an object or a `type` other than `text` / `json_object` / `json_schema` is
  a `400`, where it was ignored.
- **A model without a classification head is refused as a reranker.** Loading one with
  `enableReranking()` (or rank pooling) used to work and `rerank` answered the first value of the
  pooled embedding as the score; the load now fails naming the missing head. A model split into
  several GGUF files is not checked.
- **A draft model is used without naming a speculative type.** `setModelDraft` (`--spec-draft-model`)
  alone loaded the second model and drafted nothing, because llama.cpp's speculative types default
  to `none`; the library now uses it as `draft-simple` unless `setSpecTypes` says otherwise
  (`SpecType.NONE` keeps it unused). Also for the C API and `llama-ffm`.
- - **Dependabot: one grouped pull request per ecosystem a week, on Saturday.**
  `.github/dependabot.yml` is the template of bernardladenthin/actions v1.2.1: every minor and
  patch update of Maven, and of the GitHub Actions, comes in one pull request (a major update
  stays a pull request of its own), on Saturday, so a week of updates is one merge and one run of
  the pipeline on `main`. `common/check-dependabot` in `repository-checks` holds the file to that
  rule, and every action and reusable workflow of bernardladenthin/actions is pinned at v1.2.1.
- **bernardladenthin/actions v1.2.7.** The Claude review of a pull request and the answer to an `@claude` mention are
  its actions `common/claude-review` and `common/claude-assistant`: `claude-code-review.yml` and `claude.yml` only call
  them, and the model (Claude Haiku 5.5 now) is set in one place for every repository.
- **bernardladenthin/actions v1.2.5.** Its reusable CodeQL workflow runs `github/codeql-action` v4.39.7, which
  fixes GHSA-r4rr-x8p7-qv2x (tokens given to `codeql-action/init` could leak; none are given here), and its
  OSV-Scanner, Gradle and release actions are current.
- **bernardladenthin/actions v1.2.4.** Every action and reusable workflow of it is pinned at v1.2.4
  (from v1.2.3). Its `.gitattributes` template checks batch files (`*.bat`, `*.cmd`) out with CRLF, because
  cmd.exe can miss a label in a file with LF line ends; the repository still stores them with LF.
- **bernardladenthin/actions v1.2.3.** Every action and reusable workflow of it is pinned at v1.2.3
  (from v1.2.2), a release of newer pins only: actions/setup-java v6.3.0 in its composite actions,
  github/codeql-action v4.39.4 and google/osv-scanner-action v2.7.1 in its reusable workflows, and
  Gradle 9.9.2 as the default of `java/verify-signing-key-gradle`.
- **bernardladenthin/actions v1.2.2.** The snapshot publication no longer deletes the `snapshot` tag
  when GitHub refuses the workflow token the move (a 403 after a change to a workflow file): the
  tag stays where it is, the run warns with the command that moves it, and the pre-release is
  updated all the same. Before, the fallback deleted the tag, could not create it again, and left
  the pre-release a draft (java-llama.cpp, Publish run 42708115919).
- **CI: every artifact upload and download step times out**, after the minutes of the repository
  variable `ARTIFACT_TIMEOUT_MINUTES`, else 20 (110 steps in `publish.yml`, `java-tests.yml` and
  `post-release.yml`). In Publish run 42675444364 an `upload-artifact` step hung for hours after a
  build of a minute and a half, with GitHub's 360-minute default the only limit; the longest
  transfer measured over two complete runs of that pipeline took 18 s. The workflow's top-level
  `env` reads the variable with the default, each step says `timeout-minutes: ${{
  fromJSON(env.ARTIFACT_TIMEOUT_MINUTES) }}`, and `common/check-artifact-timeouts` of
  bernardladenthin/actions v1.2.0 holds that layout in `repository-checks`.
- **CI: a pull request Dependabot opens or rebases does not run the Publish pipeline.** Its
  `startgate` job, which every other job needs, is skipped for it (`github.actor`), so every job
  of the run is skipped. Such a run got none of the repository's secrets (no Depot cache, so every
  native jar was built cold) and Dependabot rebases its pull requests on every change of `main`.
  The merge to `main` runs the pipeline; a push of a person to the branch, or a dispatch on it,
  runs it too.
- **bernardladenthin/actions v1.2.0** (from v1.1.1) for every action and reusable workflow it
  pins.
- **Build images, pinned by digest as before:** dockcross `android-arm64`, `android-x86_64` and
  `manylinux_2_28-x64` from `20260712-79e54f9` to `20261028-1173e18`, which moves the two Android
  builds from **NDK r28b to r30** (clang 21; API level 24 in the image, the jar's floor stays 28) and
  only refreshes the manylinux one (gcc-toolset-14, glibc 2.28); the three wrappers are generated
  anew from the image's template, which drops the `which` and the unquoted `$HOST_PWD` they still
  carried from an older template. pypa `manylinux_2_28` aarch64 and s390x from `2026.10.03-1` to
  `2026.11.07-1` (AlmaLinux 8.10, glibc 2.28, GCC 14.2.1, unchanged), and UBI 8
  `openjdk-21-runtime` 1.23 to its rebuild `1.23-6.1793319828` (OpenJDK 21.0.13). The Android arm64
  library jar and the OpenCL module, built locally with NDK r30, pass `verify-native-deps.py`
  (bionic-only dependencies, 16 KB alignment, 97 exports).
- **Kokoro and tiny-voca speak** (they answered "no audio was generated" on every synthesis since
  b12494 / b12497): the engine refused a synthesis that reported no frame, and these two pipelines
  write the whole utterance in one pass and report none. Only the output decides now, as in upstream's
  `llama-tts`. Both real pairs are in CI (`models.csv` features `kokoro`, 270 MB, and `tinyvoca`,
  26 MB) and run the speech pipeline contract (`KokoroTtsIntegrationTest`, `TinyVocaTtsIntegrationTest`);
  the C++ suite generates a random tiny-voca pair (`CApiTinyVoca`, 7 cases).
- **llama.cpp b12525** (from b12522, 3 upstream commits): a decision model of the `lfm3-d1` type
  (LiquidAI's d1-2B, d1-Omni-2B) answers up to 16 questions of a `/v1/systemone` request in one pass
  (#32553), cpp-httplib 0.67.0 (#32563), and upstream's CI moved to LLVM 22.1.8 (#32548), for which it
  cast the four `_mm_prefetch` calls that `patches/0017` replaces -- around the whole expression, so
  the prefetch address is still wrong there; the patch was refreshed onto the new lines and keeps
  the byte offset.
- **llama.cpp b12522** (from b12521, 1 upstream commit): the CUDA module picks the FP16/BF16
  accumulation precision per GPU model through NVML, which it loads at run time when the driver has
  it (#30672); the Windows CUDA build installs NVML's header (`cuda_nvml_dev`) for it, as upstream
  does. Nothing of the other natives changed.
- **llama.cpp b12573** (from b12525, 48 upstream commits in seventeen steps; master, pinned by commit
  before upstream tags it). b12549 (#32429) gives Inkling 2 an attention input of its own for its
  relative positions and builds the masks of the hybrid sliding-window memory (LFM2, LFM3, Inkling 2)
  the way the plain one builds them, so these models reuse their compute graph with flash attention --
  the reuse check failed on every step before (`CApiGraphReuse`: the generator's LFM3 backbone with
  `-fa on --kv-unified` reuses its graph and answers as with `LLAMA_GRAPH_REUSE_DISABLE=1`). **VoxCPM2** text to speech (#32443): a MiniCPM4 backbone that makes one
  hidden state per frame and a projector with FSQ, a residual LM run through libllama, LocDiT flow
  matching and a causal AudioVAE at 48 kHz; a voice description in parentheses designs the voice,
  a reference clip clones it (see "Fixed": `TextToSpeech` refused it until the same day), and
  `flow_steps` / `cfg_scale` (`SpeechParameters`, `/tts`) reach it without a change here
  (`CApiVoxCpm2`, a random pair the generator writes). An EAGLE-3 draft over a Qwen3-VL target
  reads the target's layer inputs (#32589, b12542); before, the process ended at an assertion. A `/v1/realtime` session on a model that fell asleep wakes it before it
  touches the model (#32567; a segmentation fault before, `CApiLfm3AudioSleep`), a recurrent cell
  is cleared with zeros instead of scaled by 0, so a NaN left in it no longer reaches the next
  sequence (#31913, `CApiRecurrent.AStateThatOverflowedDoesNotReachTheNextSequence`, a Mamba whose
  state grows until it overflows: `tiny_model_spec::ssm_a_growth`), `limite` refuses mudd metadata
  past its index array (#32562), a direct-I/O read that fails with `EIO` falls back to buffered I/O
  (#32545), the IQ2 quantizer caches its grid search (#31910), `PATH_MAX` is gone (#32557: on Windows a split model under a path of
  more than 260 bytes of UTF-8 did not load, `CApiShard.AModelSplitByGgufSplitLoadsFromItsFirstFile`,
  over a gguf-split pair the generator writes), Vulkan,
  CUDA and OpenCL kernel work, CONV_2D through Metal's tensor API on M5 and split-K on every Apple
  chip (#32542, b12543) and a fix of one of Metal's ranges (#32602), the graph parameters without the
  fields the graph reads from the model (#32596), and the WebUI loads diagrams, math and PDFs on demand (#32555; its npm
  license texts are regenerated, 282 packages). b12550 adds ggml's busy-wait operator `GGML_OP_SLEEP`
  for scheduler tests (#27258, RPC protocol 10.0.1: the handshake accepts the patch step, and the op
  runs on an RPC server's device, `RpcLoopback.TheSleepOperationRunsOnTheServerAndKeepsItsInput`),
  b12551 a scatter kernel for CUDA's batched tensor writes (#32489), b12552 OpenVINO fixes and
  fewer prefill recompiles (#32590), b12553 loads a YuE2 projector without the unused reranking head
  `cls.output.weight` (#32606; its load failed before, `CApiYuE2` over a generated pair holds it) and b12554 gives ROPE and SET_ROWS BF16 inputs
  on the CPU and CUDA, where a BF16 rope is fused into a BF16 cache (#32387), and b12555 gives the
  OpenCL module int8 KQ products in the decomposed flash attention for Adreno GPUs (#32577). b12556
  refuses an HRM-Text GGUF whose cache-slot count does not match its block count instead of ending
  the process, and computes the count in 64 bits, so a product that wrapped to the block count no
  longer gets the tensor loader past the layers (#32601, `CApiHrm`, red at b12555 with the
  assertion), and b12557 lets the CUDA module run an expert matmul whose token names one expert in
  several slots (#32505; ggml now documents duplicate expert ids as supported on every backend, and
  `test_moe_repack` holds both CPU repack paths of `patches/0022` to them), and b12558 turns subgroup
  arithmetic off on Qualcomm's proprietary Vulkan driver, where `subgroupAdd()` after divergent code
  returned wrong sums and the fused ADD+RMS_NORM gave a wrong norm in every decode step, so a model
  wrote stray tokens after a long prompt (#30826) -- the case of the `vulkan-windows-aarch64` module on a
  Snapdragon X laptop. No CI job runs a Vulkan module on a GPU; locally the b12558 module was built
  from the patched tree and upstream's `test-backend-ops -o ADD_RMS_NORM,RMS_NORM_MUL_ADD` passed
  139 of 139 on Mesa's lavapipe, a CPU Vulkan driver that reports subgroup arithmetic, so the fused
  path the commit turns off on Adreno ran there and was right; the Qualcomm branch itself needs an
  Adreno GPU. b12559 folds the query heads of a KV group into one tile of the OpenCL module's
  decomposed f16 flash attention for short batches (#32631, Adreno; `GGML_OPENCL_FA_KQ_P8_FOLD=0`
  turns it off): the changed kernel passes clang's OpenCL front end, the module's host part compiles,
  and a model of the grid shows the folded and the unfolded one write the same cells once each over
  1932 shapes; it runs only on an Adreno GPU. b12560 gives the WebGPU backend `COL2IM_1D` (#31708),
  which no natives jar builds. b12561 computes Vulkan's `GATED_DELTA_NET` in chunks on GPUs with
  matrix cores (#30207; the plain shader reads K through strides of its own now) and b12562 tightens
  the loop of the fused `RMS_NORM_MUL_ROPE` (#31149): upstream's `test-backend-ops` for both ops passed
  348 of 348 on lavapipe from the patched tree, the new padded and permuted cases included, while the
  matrix-core shaders need a GPU. b12563 keeps the precision of CUDA's per-expert `MUL_MAT_ID`
  fallback (#31345), b12564 speeds up CUDA's single-column MMVQ on Orin (#31268), b12565 fixes a
  WebGPU copy (#32576), b12566 lets KleidiAI build for HarmonyOS (#32265), and b12567 gives the s390x
  modules built with VXE (`z15`, `z16`) llamafile kernels for Q2_K to Q6_K (#32600). Nothing in CI ran
  those on K-quant weights, so `c_abi` now multiplies Q2_K to Q6_K through the CPU module ggml loaded
  against a reference from ggml-base's dequantization (`kquant_matmul.h`), on every library-jar build
  and on s390x under qemu, where ggml loads `z15`: locally green there, and with the kernel's block
  scale off by 0.1% all ten cases the kernel computes are red, the five one-column cases ggml computes
  itself green. b12568 adds **Domyn Edge** (#32559, arch `domynedge`): sliding-window layers with RoPE
  and narrower heads, full-attention layers without positions, a norm on the keys with a weight and
  one on the queries without, and norms after attention and feed-forward; the load refuses a
  sliding-window rotation wider than the head (`CApiDomynEdge`, a random three-layer model the
  generator writes: it answers over the cached prompt and from a restored slot, which continues from
  a checkpoint of the slot file; one batch and `-ub 1` agree; the window changes what a long prompt
  sees and not a short one, red with the window left unbounded; the refusal, red without it, ends the
  process in the CPU's ROPE). b12569 reserves graph nodes for the MoE cache (#32636), b12572 moves
  the per-architecture node budget into the model classes and adds the nodes of LoRA adapters for
  every architecture (#32648; every architecture keeps its factor), and b12570, b12571 and b12573
  change the WebUI (a full-screen diagram preview, the reasoning effort in the model picker, icons
  for vision and audio; no npm package changed). All 26
  patches applied unchanged at every step, the 31 of today at the last nine; `0037` came with the tests of the bump, `0038`-`0041` with the fourth review round
  (see "Fixed").
- **Build toolchain:** the Windows CUDA module is built with the CUDA 13.5.1 archives (13.5.0 before; the Linux job
  takes the newest 13.5 package by itself), and the Linux aarch64 and s390x libraries in the manylinux_2_28 images of
  2026-12-26, which bring no new compiler or C library. The load test of the three Linux CPU jars on RHEL 8 runs in
  UBI 8 `openjdk-21-runtime` 1.24-10 (RHEL 8.10, glibc 2.28, OpenJDK 21.0.13.1).
- **CI:** the macOS jar is packaged by a job of its own (`package-macos`). A missing macOS runner holds back that jar, its
  smoke run and the publication; the other jars are packaged and launched without it.
- **llama.cpp b13806** (from b13805, one upstream commit; the patch series applies unchanged). ROCm: the kernel for a
  batch of few tokens over quantized weights is reworked for RDNA 3 and 4 and runs on the Instinct GPUs (CDNA) as well.
- **llama.cpp b13805** (from b13801, four upstream commits; the patch series applies unchanged). A chat template may ask
  `loop.changed(...)`, which failed the render before. On Metal, a fused operation's inputs stay in memory until it has
  read them. Test: `CApiTemplate`.
- **llama.cpp b13801** (from b13800, one upstream commit; the patch series applies unchanged). Spark-X2.6 of 36 layers is
  labelled 4B; the model and its chat template ran before. Tests: `CApiSpark`, `Spark`.
- **llama.cpp b13800** (from b13795, five upstream commits). K-EXAONE drafts with its own MTP block
  (`--spec-type draft-mtp`, `SpecType.DRAFT_MTP`), and a chat template may `join` items of any type. llama.cpp frees the
  AMX weight buffer correctly on Windows itself now, so `patches/0018` is gone. A model with several MTP blocks of an
  architecture for which llama.cpp runs one -- K-EXAONE, GLM, DeepSeek, Qwen3.5 and others -- fails its load by name when it is asked
  to draft, where it ended the process (`patches/0122`). Tests: `CApiExaoneMoe`, `CApiMtp`, `CApiTemplate`.
- **llama.cpp b13795** (from b13794, one upstream commit; the patch series applies unchanged). Microsoft's BitNet b1.58
  2B4T runs with the squared ReLU of its feed-forward (#36177), which its file names; every BitNet ran SiLU before. Tests:
  `CApiBitNet`, over a BitNet the test generator writes now.
- **Fine-tuning a model llama.cpp cannot save is refused before the training** (BitNet, NemoChonk, GLM-5.4, Gemma 3n, ...):
  the trainer saved after its last epoch, where llama.cpp ended the process.
- **`docs/patches.md` is a short page:** one line per patch in a table per area, with links to the patch, to llama.cpp's
  own issue about the problem and to the changes the patch refers to. It is still generated from the patch headers; the
  new `AGENTS.md` holds the rule that it stays current.
- **llama.cpp b13794** (from b13792, two upstream commits; the patch series applies unchanged). The CUDA module runs
  DeepSeek-V4's and Qwen4 Exp's residual streams faster for prompts of 32 tokens or more (#36036; not measured). llama.cpp's
  converter names the alignment of the tensors in every file of a split model (#36147). And a model whose file names an
  alignment of its own is quantized into a file that loads (`patches/0121`): `LlamaQuantizer` reported success for a
  file no loader could read. Test: `CApiShard.AModelWithAnAlignmentOfItsOwnLoadsWholeSplitAndQuantized`.
- **llama.cpp b13792** (from b13791, one upstream commit; the patch series applies unchanged). The OpenCL module's flash
  attention on an Intel GPU works with a context of 2048 or more (#36129; not measured). And a MiniMax M3 GGUF whose sparse
  attention llama.cpp cannot run -- another number of indexer heads than key heads, blocks that are no power of two, a
  block count out of range -- fails its load by the key's name instead of ending the process (`patches/0120`). Tests:
  `CApiInkling2Loop`, over the looped Inkling 2 the test generator writes now, `CApiMiniMaxM3`, `CApiActType` and
  `CApiMiniCpmVision`, and a row of `CApiEveryTensor`.
- **llama.cpp b13791** (from b13762, 29 upstream commits). With `enableSwaFull()` a saved slot of a model with a sliding
  attention window holds the whole prompt, so a restored slot can go back further than the window (#34469). A context shift
  no longer scales the cached keys once more on a model with YaRN or an attention factor of its own, whose answers got
  worse with every shift (#36012). An edited last message of a Ministral 3 chat reuses the conversation before it on a
  model that keeps context checkpoints (#35511), and Muse Glimmer 1.5 is told the schema of a `response_format` (#35795).
  cpp-httplib 0.73.0 serves its connections through other code, where our fix for a server stop that waits for a client
  with half a request did nothing any more; `patches/0058` moved with it. Tests: `KvShift`, `CApiSlotFiles`,
  `CApiChatCheckpoints`, `MuseResponseFormat`, the stop cases of `CApiServer`.
- **llama.cpp b13762** (from b13761, one upstream commit; the patch series applies unchanged). MiniCPM-o 5.5 (text and
  pictures, #35686): its projector loads like MiniCPM-V 4.7's, with nothing to set on the Java side. llama.cpp's
  converter leaves out the model's hearing and speech. Tests: `CApiMiniCpmVision`, over a projector the test generator
  writes for MiniCPM-o 5.5 and MiniCPM-V 4.6 and 4.7, and a row of `CApiEveryProjectorTensor`.
- **llama.cpp b13761** (from b13760, one upstream commit; the patch series applies unchanged). The CUDA module multiplies
  the FP8 E4M3 experts of a mixture of experts for small prompt batches with its kernel for few rows on GPUs from Ampere
  to Blackwell (#35548, not measured here).
- **llama.cpp b13760** (from b13759, one upstream commit; the patch series applies unchanged). On Blackwell GPUs the CUDA
  module multiplies the Q4_K, Q5_K and IQ4_XS experts of a mixture of experts for a prompt batch with a kernel that loads
  the next tile while it computes the current one (#34310, not measured here).
- **llama.cpp b13759** (from b13753, six upstream commits; the patch series applies unchanged). The host tier of the MoE
  cache (#33248, see "Added"); `--moe-cache-fit` leaves the server's prompt cache (`setCacheRamMib`) out of the RAM it
  gives to that tier. A PLaMo 2 with F16 or quantized `ssm_out` weights answers again (#35798): the graph scales the input
  of that projection into the range of a half float, so a file quantized before b13752 need not be made again. The WebUI's
  voice settings explain what a model needs, and dictation replaces the selected text (#36114). The CUDA
  and ROCm modules get their matrix-vector kernels configured per GPU generation (#36068, not measured here). The
  converter's change for pre-quantized Qwen3.5 and Qwen4 checkpoints (#36048) is in no jar.
- **Tests:** the MoE cache runs in CI without a GPU, on a loopback RPC server: evicting, with a share of the misses on
  the CPU, with a host tier, sized by `--moe-cache-fit`, and with and without its warmup; every answer is that of the experts in host memory.
- **llama.cpp b13753** (from b13735, 18 upstream commits; the patch series applies unchanged). A slot's conversation goes
  to the host-memory prompt cache (`setCacheRamMib`) also when the next one shares a long system prompt with it, so two
  conversations that take turns on one slot are no longer evaluated again (#35898). `--act-type bf16` takes Inkling 2
  (#35361). The quantizer leaves PLaMo 2's `ssm_out` as it is, since a PLaMo 2 with F16 or quantized `ssm_out` weights
  answered NaN (#36123; b13755 above computes them). A
  MiniMax M3.1 file that does not name its indexer layers loads (#36061), and so does a DistilBERT classifier with a ReLU
  head (#35946); one converted before does not name its activation, is scored with tanh and has to be converted again. Chat templates: `map`, `selectattr`, `sort` and `unique` take a dotted
  attribute (`function.name`, #36069), and `capitalize`, `title` (#36066) and `float` (#35831) do what jinja2 does. The text
  after a picture on a GPU no longer allocates its buffers anew each time (#36083). In the GPU backends, none of it
  measured here (TODO.md): CUDA's fused operations of Inkling 2 in BF16, and SYCL's gated delta net, convolution state, unary
  operations and a deterministic oneDNN mode (`GGML_SYCL_DNN_DETERMINISTIC=1`); `GGML_SYCL_GDN_CHUNKED=0` turns the new
  path of the gated delta net off. An invalid `GGML_SYCL_DYNAMIC_PRECISION` or `GGML_SYCL_DYNAMIC_REQUIRED_PRECISION` in
  the environment ends the process now, where it was a warning.
- **Tests:** the generator writes MiniMax M3 and M3.1 (`tiny_model_spec::minimax_m3`), a sparse attention over blocks of
  positions, and what it shares with the other mixtures of experts and indexers is written once.
- **Tests:** the generator writes Qwen3.5 as a mixture of experts (`tiny_model_spec::qwen35moe`), and the plain decoder
  and its mixture of experts have a factory each, which replaced 84 copies in the tests; the two
  writers of a LoRA adapter are one.
- **Tests:** the model generator (`tiny_llama_gguf.hpp`) makes every tensor and array key in one place and names its
  shared values (weight spread, norm epsilon, token types, BOS/EOS); each of 731 generated files is byte for byte the
  one before.
- **llama.cpp b13735** (from b13725, ten upstream commits). `--act-type bf16` (#33975, see "Added"). A top-k of at most
  128 at the head of the sampler chain, the default 40 included, takes its candidates straight from the logits instead
  of sorting the vocabulary (#32458); the same tokens are drawn. The Android OpenCL module opens again with a driver
  older than OpenCL 3.0 (#35899). In the GPU backends, none of it measured here (TODO.md): CUDA kernels for matrices
  with few rows (#36014) and one call per batch for a broadcast matmul (#35989); Vulkan's integer dot products for
  IQ2, IQ3 and IQ4_NL (#34121); SYCL's IQ4 decode without a table (#35201), a copy within one device that can no longer
  hang (#35865), and K/V staged while the XMX flash attention computes (#34832). `patches/0095` was refreshed, the
  others apply unchanged.
- **llama.cpp b13725** (from b13723, two upstream commits): `setMoeCacheFit` tries eight sizes instead of four,
  in growing steps, before it gives the MoE cache up (#35961), and SYCL's XMX flash attention also decodes over an F16 KV cache at
  head size 128 on Xe2 (#35447). The patch series applies unchanged.
- **llama.cpp b13723** (from b13722, one upstream commit): the Vulkan backend computes the gated delta net of Qwen3-Next,
  Qwen3.5 and Kimi Linear with one reduction per token instead of two (#35618; upstream measured 9 to 41 percent less
  time for a prompt's gated delta net on two NVIDIA GPUs). Not measured here (TODO.md). The patch series applies unchanged.
- **llama.cpp b13722** (from b13721, one upstream commit): a Granite or Granite Switch model whose residual or embedding
  scale is 1 no longer computes that multiplication (#35790); the answers are the same. The patch series applies
  unchanged. The C++ tests generate Granite, its mixture of experts and Granite Switch now.
- **llama.cpp b13721** (from b13712, nine upstream commits, all in the GPU backends; none measured on a GPU, TODO.md).
  SYCL: flash attention reads a cache that several sequences share itself instead of leaving the operation to the CPU
  (#33487), quantized matrix products of large weights run in a kernel that needs no F16 copy of the weight (#32750),
  the XMX kernels run on Panther Lake and Wildcat Lake (#35073), the graph is reused in shared compute buffers (#35122),
  and a mask shared by several sequences is no longer read past its end (#35355). OpenCL: faster prompt processing of
  Qwen4 on Adreno (#35464), and `POOL_1D` runs on the GPU (#35878). Vulkan: a flash attention shader
  casts its BF16 values before it adds them (#35710). The patch series applies unchanged.
- **llama.cpp b13712** (from b13711, one upstream commit): the OpenCL backend has a faster kernel for the max pooling
  over blocks of 128 values, which picks the blocks of MiniMax-M3's sparse attention (#35794); a device that cannot
  compile it keeps the generic one. Not measured on a GPU (TODO.md). The patch series applies unchanged.
- **llama.cpp b13711** (from b13710, one upstream commit): Gemma 4's small models (E2B, E4B) split over several GPUs
  copy only the per-layer inputs of the layers on the other device (#31793); not measured on GPUs (TODO.md). The patch
  series applies unchanged.
- **llama.cpp b13710** (from b13706, four upstream commits). vllm-sr's Decision 3.0 (`vllm-d3`) reads videos in
  `/v1/systemone` (#35240): `LlamaModel.handleSystemOne`, `jllama_systemone` and the native server take `"videos"`, or
  `video_url` parts of a state of chat messages, decoded by `ffmpeg` or by the application's `VideoDecoder`
  (`CApiVllmD3`, over a generated model and a generated Qwen3-VL projector). **The Android OpenCL module needs an
  OpenCL 3.0 driver**: it references `clCreateBufferWithProperties` (#32269), and on a device whose `libOpenCL.so` lacks
  it the module does not open and the model runs on the CPU. The SYCL module no longer writes past its local memory in
  a softmax with a large work group (#35708), and two of its flash-attention paths for Intel's Xe2 GPUs can be turned
  on with `GGML_SYCL_FA_DPAS_F16_KV` and `GGML_SYCL_FA_DPAS_Q8_0_RETILE` (#32486). None of the GPU changes was measured
  (TODO.md). The patch series applies unchanged; the WebUI did not change.
- **llama.cpp b13706** (from b13689, 17 upstream commits). `pool_groups` for embeddings (#34451, see "Added"). A tool
  argument that may be a string or something else keeps its type with the Muse models (#35590): null, a number or an
  object was handed over as its text (`MuseToolCalls.AnArgumentOfSeveralTypesKeepsTheTypeItsTextHas`). Pocket TTS and
  Phonon split a long text at the sentence marks of Chinese, Japanese, Hindi and Arabic too, so the model no longer
  skips words, and a Phonon GGUF converted with this llama.cpp or later spaces Japanese text as the model was trained
  (#35380; `CApiPocketTtsText`; the language comes from the checkpoint or from `lang`). Youtu's tokenizer splits every
  Hangul letter as its original does (#35714). The CPU's softmax copies, scales and masks a row in one pass
  instead of three (#26468, `test_soft_max.cpp`), and its Q4_K products on ARM with i8mm are the same with every compiler (#33543). A mixture of
  experts whose experts stay on the CPU next to a GPU no longer reads its whole file at the start (#35518). The Vulkan
  module gets back two optimisations on AMD's Windows driver 26.12.1 (#35074) and uses fast device memory on NVIDIA's DGX and RTX Spark under Windows (#35049); the OpenCL module runs
  GET_ROWS over Q8_0 and 2D pooling itself (#32204, #35763). None of the GPU changes was measured (TODO.md). The patch
  series applies unchanged; the WebUI did not change.
- **llama.cpp b13689** (from b13685, four upstream commits). A PLaMo 2 model answers again: its first decode ended the
  process at an assertion (#35789), the JVM with it, since its first layer has no attention heads and no layer read the
  positions. GLM-5.4 loads (`glm-loop`, text only, #35707; see "Added"). In the WebUI, "Skip reasoning" works after a
  tool call too (#35777): it named the message before the call, and the model went on thinking. The Vulkan module
  multiplies quantized matrices with the integer matrix units of Intel's Xe2 GPUs (Arc B series, Lunar Lake) under Mesa
  (#35560; not measured, TODO.md). The patch series applies unchanged, and `patches/0117` is new (see "Fixed").
- **llama.cpp b13685** (from b13683, two upstream commits). In the WebUI the sign-in to the Hugging Face MCP server
  asks for four scopes (`openid`, `profile`, `contribute-repos`, `read-mcp`) instead of everything that server lists,
  write access to every repository included, and a server that works without signing in offers its sign-in in its
  details only (#35588). Upstream has a backend for Alibaba's PPU accelerators (HGGC, #34899), off by default and
  not built here; the CUDA and ROCm modules compile the same code as before. The patch series applies unchanged; no
  source of this project changed.
- **llama.cpp b13683** (from b13673, 10 upstream commits). A chat template may give `replace` a count (#35652); a model
  whose template has one failed to load. A DFlash, DFlash2 or DSpark draft on another device than its target -- on the
  CPU next to a target on a GPU, or on a second GPU -- gets the target's hidden states gathered on the target's device
  instead of the whole buffer copied through the host (#35642). The Android OpenCL module (`opencl-android-aarch64`,
  `llama-android-opencl`) no longer references two functions of OpenCL 2.1 and 3.0 (#35515); b13710 above
  references one again, so the module needs an OpenCL 3.0 driver. The OpenCL modules pad by reflection (#35692),
  compute a Q6_K matmul on an Adreno 830 with a legal work group (#31485) and remember a flash-attention program the driver refused to build
  (#35699, see the README); the Vulkan module gets a fix to its cooperative-matrix flash attention (#35717), and the
  CUDA module is built with fewer flash-attention variants for five rare head sizes (#35697). The patch
  series applies unchanged; no source of this project changed.
- **llama.cpp b13673** (from b13666, 7 upstream commits). A chat template's `sort`, `min`, `max`, `unique` and
  `dictsort` ignore the case of strings unless it asks for `case_sensitive`, as jinja2 does (#35691), so the prompt
  of a template that sorts can change: Gemma 4's lists a tool's parameters that way. The server hands an image's or a clip's embeddings to
  the model, and to a draft model or an MTP head next to it, without a copy through the host (#35273), and the
  feed-forward's gated activation is computed in place, which needs less compute memory (#34944). The CUDA module
  overlaps the shared expert of a mixture of experts with the filling of its expert cache (#35512). The patch series
  applies unchanged; no source of this project changed.
- **llama.cpp b13666** (from b13652, 14 upstream commits). A chat template may call `isalnum()` on a string (#35654),
  as Relic-Y2K's does on the keys of a tool's schema; it failed the load or the request before. The CUDA module
  computes a cumulative sum over a long row in segments (#35545), sorts a row that does not fit a GPU's shared memory
  (#35468) and leaves the large quantized matmuls of an A100 to cuBLAS (#35247); the ROCm module reuses the decoded
  NVFP4 weights of a matmul's columns (#35594), the Vulkan module takes larger workgroups on RDNA3 (#35000), and the
  Metal library loads on a device without BF16 that has the tensor API (#35077). The WebUI's reasoning and microphone
  controls are simpler (#35675). The patch series applies unchanged; no source of this project changed.
- **llama.cpp b13652** (from b13646, 6 upstream commits, upstream master of 2026-12-23, pinned by its commit). The
  Metal library no longer loads a misaligned matrix in its matrix multiplication (#35659), and the CUDA module
  multiplies a batch whose matrices are not 16-byte aligned one by one: the batched call silently corrupted the result
  on GPUs whose kernels need the alignment, Blackwell among them (#35567, #35572). In the WebUI's model selector a
  running download has a row in the list instead of a section of its own (#35665). The patch series applies unchanged;
  no source of this project changed.
- **llama.cpp b13646** (from b13638, 8 upstream commits, upstream master of 2026-12-23, pinned by its commit). The
  slot operations refuse a slot id the model does not have (next entry). The rest is GPU backends: OpenVINO (gpt-oss'
  experts on the GPU, `--split-mode tensor`, audio input, Qwen3.5's recurrent replay, Q3_K on the NPU, #35655; a tensor split
  leaves out the devices OpenVINO does not run on, here too, where the load names its devices itself), Vulkan
  on Adreno (shorter submissions, which ended in a lost device before, and MoE matmuls on the GPU with cooperative
  matrices, #35596, #35601), OpenCL (`COL2IM_1D`, the KV cache shift into Q8_0 and Q4_0, every program cached on disk,
  #35542, #35030, #35535) and the FP8 decode of the ROCm module (#33149).
- **A slot save, restore or erase of an id the model has no slot for is refused** (`InvalidRequestException`,
  `JLLAMA_STATUS_INVALID_REQUEST`, HTTP 400 on the slots route; llama.cpp b13643, #34531). The id was taken modulo the
  slot count: `eraseSlot(3)` on a model with two slots erased slot 1, and `Session.fork(2, ...)` from slot 0 restored
  into the session's own slot. A request's `id_slot` (`InferenceParameters.withSlotId`) still wraps around, so a `Session`
  on an id at or above the slot count (one, unless `setParallel` says otherwise) answers its messages as before and
  now throws in `save`, `restore`, `checkpoint`, `rewind`, `fork` and `close()`: keep its id below the count. Test:
  `CApiSlotFiles.ASlotActionOfAnIdOutOfRangeIsRefusedAndARequestsIdWrapsAround` (red at b13638).
- **llama.cpp b13638** (from b13610, 28 upstream commits, upstream master of 2026-12-22, pinned by its commit). A chat
  prompt says what its `tool_choice` allows (#33394, see "Added"); Kimi K2 answers are held to a `response_format` or
  `json_schema`, which got no grammar before (#35194); the WebUI of a `NativeServer` whose
  origins are restricted -- `--cors-origins` other than `*`, which `--tools`, MCP servers and `--ui-mcp-proxy` also set --
  and that listens on a loopback address or has an API key keeps its settings in `~/.config/llama/ui.json`, shared by
  every browser (#34711); a server without these and an attached one write nothing, and `patches/0007` answers the route
  on the latter; cpp-httplib 0.72.0;
  Inkling 2 mixes its depth stacks with one outer product (#35255). The rest is GPU backends (Vulkan, OpenCL, CUDA,
  HIP, SYCL), the converters and upstream's tools.
- **llama.cpp b13610** (from b13609, 1 upstream commit, upstream master of 2026-12-22, pinned by its commit). The
  meta backend of `--split-mode tensor` rotates the compute views of a buffer whose tensors are only sources of the
  graph, the weights, so a graph allocation no longer leaks them until ggml runs out of object space (#35486); a
  multi-GPU concern, not reachable on a host without one.
- **llama.cpp b13609** (from b13602, 7 upstream commits, upstream master of 2026-12-22, pinned by its commit). A
  MiniMax-01 GGUF with a `full_attention_interval` of 0 fails its load by name, where it ended the process
  (`SIGFPE`), and a Nemotron-H one with an `ssm.group_count` of 0 likewise (#35489, #35492); the Linux aarch64 jar's
  SVE modules compute the Q8_0 dot product with i8mm (#33545); `--fit` and `--moe-cache-fit` measure a DFlash,
  EAGLE-3 or Gemma 4 assistant draft with its target (#35189; `--fit`, on by default, went on without the draft
  before, on a CPU host too, where it can size an unset context; `--moe-cache-fit` is a GPU host's concern); the rest changes the CUDA and
  Vulkan backends.
- **llama.cpp b13602** (from b13598, 4 upstream commits, upstream master of 2026-12-22). A fused op of a CPU layer --
  flash attention among them -- stays on when an accelerator device (ggml-blas, ggml-zdnn, ggml-zendnn) runs it
  (#35519); before, llama.cpp turned it off wherever such a device was registered. No shipped jar has one;
  `CApiAccelDevice` registers an accelerator of its own. The other commits change the Vulkan backend and the
  converter.
- **llama.cpp b13598** (from b13584, 14 upstream commits, upstream master of 2026-12-22, pinned by its commit).
  Four chat templates take only the `reasoning_effort` levels their dialect names since b13586 (#35332): gpt-oss and
  llm-jp low, medium and high, Olala none, low, medium and high, Muse Glimmer 1.0 low, medium, high and xhigh. The
  other candidates (minimal and max, and for all but Glimmer xhigh) are refused as the caller's fault naming the levels
  (`InvalidRequestException`, HTTP 400), also where it comes from Ollama's, Anthropic's or the Responses API's
  effort; a "none" their levels lack -- Ollama's `think: false` -- renders the template's default, medium or, for
  Glimmer, high (TODO.md). Since b13588 (#35229) llama.cpp reads the user's config file from
  `~/.config/llama/config.ini` (`%APPDATA%\llama`), and `/etc/llama/config.ini` next to `/etc/llama.cpp`; the
  legacy `~/.config/llama.cpp/config.ini` is read while the new one does not exist. Upstream moves the legacy file
  into the new directory at every parse; a load of this library does not (`patches/0116`), so an older llama.cpp
  beside it keeps its config. A `NativeServer` router with `--service-sock` keeps `service.json` (mode 0600) and
  `service.lock` in `$LLAMA_HOME`, else `~/.llama` (`%LOCALAPPDATA%\llama`). The OpenCL modules keep the
  flash-attention programs in their on-disk program cache too (b13591, #31484; README); the other commits change
  the OpenCL, CUDA and WebGPU backends, and ggml-metal no longer links MetalKit (b13598, #34287), which left the
  macOS allowlist of `verify-native-deps.py`. `patches/0104` is refreshed, the other patches apply unchanged.
- **llama.cpp b13584** (from b13556, 28 upstream commits, the last of 2026-12-21). A `NativeServer` router
  refuses a request without autoload to a model whose unload is under way (400, "model name=... is not running";
  it was proxied to the stopping worker) and takes a request's hold on a worker under the lock of its readiness
  check, so the model cannot be evicted in between (#35268; `patches/0105` refreshed). `--moe-cache-fit` keeps the
  projector's memory free with `--fit off` too (#35356). A host weight copied for a split is named
  `<backend>#<weight>#s<split>`, as every other scheduler copy (#34482). A transcription of a Qwen3-ASR model
  (`LlamaModel.handleTranscriptions`, `jllama_transcriptions`, the `/v1/audio/transcriptions` route of
  `OpenAiCompatServer` and `NativeServer`) takes a known `language` of the request (a code, a code with a region or
  the language's name) as the start of the answer, `language German<asr_text>`, which the prompt continues and the
  text leaves out; an unknown language, or a model loaded with `--skip-chat-parsing`, leaves it to the model as before
  (#34309; the engine passes `--skip-chat-parsing` on as upstream's route does). Tests:
  `CApiServer.ARouterRefusesARequestWithoutAutoloadToAModelWhoseStopIsUnderWay`,
  `CApiMoe.MoeCacheFitWithFitOffKeepsTheProjectorsMemoryAsItsMargin`, the copies' names in
  `RpcLoopback.AHostWeightReadBySeveralSplitsIsCopiedInEachSplit` and
  `CApiQwen3Asr.AKnownLanguageStartsTheAnswerAndSkipChatParsingLeavesItToTheModel`, each red with its change
  reverted; `CApiQwen3Asr.TheTranscriptionRoutePutsTheContextIntoTheSystemTurnAndTheClipAloneIntoTheUserTurn` takes
  upstream's Qwen3-ASR template and the continued prefix (its own template wrote the prefix into the generation
  prompt, which became part of the transcript).
  The pre-tokenizers of AFMOE (Arcee's Trinity), Tiny Aya / Cohere2 MoE, SuperBPE and Laguna split as their
  references (#35303: `\d` is `\p{Nd}`; AFMOE splits a run of numbers first and keeps Hangul, CJK and Thai apart
  from each other and from Latin, Tiny Aya groups digits from the left, Laguna keeps a run of line breaks together),
  and DeepSeek LLM's splits every digit (#35304), so a vocabulary of one of them tokenizes such texts into other
  tokens than before. Muse Glimmer 1.0, Muse Glimmer 1.5 and Muse Spark share one chat parser (#35283): it declares
  the thinking tags, so a reasoning budget (`reasoning_budget_tokens`, `--reasoning-budget`) applies to them now and
  forces `<|eom|>`; Glimmer reads a commentary message as content, a required tool call follows at most one
  reasoning message, and Spark's grammar holds from the first token and takes the tool's name from the message
  header. Tests: `CApiPreTokenizerSplits` (a row per pre-tokenizer change, and a control row),
  `MuseToolCalls` and `CApiReasoningBudget.TheBudgetEndsAMuseGlimmerThoughtWithEom`, each red with its change
  reverted.
  A Quark model (`QuarkForCausalLM`, #34041) loads, its value residual kept F32 by the quantizer; the generated
  Quark of the C++ tests is under "Added", as are `ModelParameters.setKvOffloadDir` (#34174) and the MoE cache's
  warmup at load (#35301). The `cuda13` modules no longer abort the process in the MoE cache's host call with a
  CUDA 13.0 driver next to the 13.5 runtime (#35378), and their nvcc host pass no longer reads GCC's AMX headers
  (#34991). Not measured, as no runner has the GPU: the OpenCL kernels for Adreno (#30183, #35324, #35278, #34622,
  #35326), the CUDA `mul_mat` path for very small K (#35314), the Vulkan BF16 matmul fixes (#35244) and
  `--split-mode tensor` across two GPUs (#35367).
- **llama.cpp b13556** (from b13549, 7 upstream commits; upstream master of 2026-12-20). CUDA (simplified MMVQ
  launches, IQ2_S re-quantized to Q8_0 on load in MMQ), OpenCL (a residual add fused into the following RMS norm,
  Adreno 850 detection, Q4_0 bin-kernel weights restored with a 32-bit transpose) and Hexagon only; nothing changes
  in the CPU build or the C API. Not measured on a GPU.
- **llama.cpp b13549** (from b13548, 1 upstream commit; upstream master of 2026-12-20). GPT-NeoX reads its activation from
  the file and runs exact GELU without one (#33441); until b13548 every GPT-NeoX ran tanh GELU, so a Pythia answers
  slightly differently now.
- **llama.cpp b13548** (from b13546, 2 upstream commits, both CUDA). The CUDA and ROCm modules re-quantize IQ2_XS
  weights to Q8_0 for their MMQ kernels on load (b13548, #35243); not measured on a GPU.
- **llama.cpp b13546** (from b13534, 12 upstream commits; upstream master of 2026-12-20, pinned by commit). mtmd
  hands encoded image and audio embeddings to the decode batch directly (b13535, #35055); no behaviour change here.
- **llama.cpp b13534** (from b13495, 39 upstream commits; pinned by commit, a number upstream has not tagged). The
  loader of b13528 (#35171) refuses a pooling type it does not know and the saver no longer writes an unspecified
  one; a model fine-tuned with this library before (whose file says pooling type `0xFFFFFFFF`), and a quantization
  of it, still loads (`patches/0112`). The router's model listing reports as `context_length` the context a request
  to the model may use -- its slot context -- instead of the trained one (b13515, #34276), which
  `RouterModel.getContextLength()` returns. GPT-4o's and TEKKEN's pre-tokenizers split a word at an uppercase or
  titlecase letter after a lowercase one, as their reference tokenizers do (b13531, #35163). The exact GELU is
  right in its negative tail (b13525, #35117). On Windows the router's and the service's paths outside ASCII are
  read as UTF-8 again (`patches/0111`, after #35218 removed it upstream).
- **llama.cpp b13495** (from b13486, 9 upstream commits). A pre-tokenizer regex engine of llama.cpp's own replaces
  `std::regex` (b13495, #35021): the text splits of several BPE vocabularies (llama3's family, DeepSeek, GPT-4o,
  MiniMax M2, Youtu, Tiny Aya, SuperBPE) match the reference tokenizers in more cases, so a few rare inputs tokenize
  differently. A video whose container names no frame count is sampled by the frames its duration holds (b13489,
  #35153), as one that names it; that commit also adds the Glimmer 1.5 projector.
- **llama.cpp b13486** (from b13479, 7 upstream commits; pinned by commit, a number upstream has not tagged).
  When a unified KV cache is full, the server pauses the newest request and recomputes it later instead of failing
  the requests (b13482, #33562); on by default for every model with a unified cache (`--no-kv-unified-preempt` keeps
  the old behaviour). A new request waits while one is paused.
- **llama.cpp b13479** (from b13462, 17 upstream commits; pinned by commit, a number upstream has not tagged).
  Chat templates: `x.1.0` indexes twice and `dictsort` gives (key, value) pairs, as in jinja2 (b13475, #35114;
  b13468, #35099).
- **llama.cpp b13462** (from b13445, 17 upstream commits; pinned by commit, a number upstream has not tagged).
  A Unigram (T5) vocabulary with byte pieces spells a character it has no piece for in bytes instead of `<unk>`
  (b13461, #34983). An embedded router's `service.json` names its URL instead of its host, and its
  `/service/spawn` can check the router options (b13446, #34350).
- **llama.cpp b13445** (from b13431, 14 upstream commits). Concurrent requests that share a long prompt prefix
  (256 tokens or more) on a model with several slots, a unified KV cache and flash attention on the CPU -- the default
  for most models -- copy the prefix from the slot that is evaluating it instead of evaluating it again (b13445,
  #32358); the second request waits for the first to get that far. Flash attention reads a sequence's KV cells in
  the order of their positions, so its answers no longer depend on where in the cache its cells landed.
- **llama.cpp b13431** (from b13418, 13 upstream commits; pinned by commit, a number upstream has not tagged).
  cpp-httplib 0.71.0. A Qwen3-TTS speaker reference too short for the speaker encoder is refused as the caller's
  mistake instead of ending the process (b13426, #34993); a LoRA adapter whose expert count differs from the model's
  is refused at load (b13419, #29144); a chat template may test whether a list is in a list of lists (b13430, #34995).
- **llama.cpp b13418** (from b13378, 40 upstream commits). A server bound to `127.0.0.1` or `::1` names itself
  `localhost` in `NativeServer.getListeningAddresses()` (and the C and FFM equivalents) when that name resolves to its
  address (b13406, #34847). An input longer than the physical batch -- an encoder's text, an image a non-causal
  projector reads at once (`patches/0096`) -- is the caller's mistake (`InvalidRequestException`; a `LlamaException`
  before; b13386, #34579). A DFlash draft trained on Qwen4's attention input is refused for any other target, and
  the model runs without it (b13382, #33695).
- **llama.cpp b13378** (from b13355, 23 upstream commits). lfm3-d1 decision models answer typed questions (number,
  box, boxes, multiple choice) and take the request options `set_size`, `score_readout` and `abstain_below`, which
  every other decision type refuses; a set of questions too large for the physical batch is split instead of failing,
  and a single question too large is the caller's mistake (`InvalidRequestException`) (b13376, #33987). llama.cpp's
  server can keep its prompt cache on disk (`--cache-disk`, b13372, #32303); `ModelParameters` has no setter for it
  yet, the option goes through the argv.
- **llama.cpp b13355** (from b13330, 25 upstream commits). The RPC protocol is 12.0.0 (b13331, #34414): an
  `RpcServer` of an older jar and a `--rpc` client of this one, or the reverse, refuse each other. A server no longer
  ends its client after 1024 graphs once a buffer was freed (b13350, #34669). Every GGUF this library writes stores all
  four dimensions of each tensor (b13341, #31845). On the CPU, quantized and asymmetric KV caches with flash attention
  take the tiled kernel from 64 prompt tokens on (b13355, #33664), faster and closer to F32 than before; answers with
  such caches can move slightly. A draft, MTP, EAGLE-3 or DFlash context shares its target's compute buffers
  (b13338, #34202), so speculative decoding needs less memory; `LLAMA_SHARE_COMPUTE_BUFFERS=0` turns it off.
- **llama.cpp b13330** (from b13293, 37 upstream commits; pinned by commit, a number upstream has not tagged).
  A realtime conversation takes a chat template that renders a past assistant turn without the think block its
  last turn has (Qwen3.5's shape; b13319, #34738), where the session was refused at its start. Circular padding
  (`ggml_pad_ext_circular`) wraps a padding wider than its dimension (b13314, #33624).
- **llama.cpp b13293** (from b13269, 24 upstream commits; pinned by commit, a number upstream has not tagged).
  `QuantizationType.PTQ1_0`, a ternary type at groups of 128 (b13279, #29672). Reverb-TTS is supported (b13289,
  #34638); it clones a voice from a clip together with the clip's transcript, and a reference clip without one is
  refused as the caller's mistake. A chat template that rewrites a user's text with `split`, `join` or `tojson`
  keeps it the user's (b13270, #33388), so `disableChatInputSpecial()` holds for it too.
- **llama.cpp b13269** (from b13232, 37 upstream commits). A speculative draft built for another target (an
  EAGLE-3 or DFlash draft naming layers the target does not have, or of another width) now fails the model load
  naming the layer (b13234, #29286); `patches/0082`, which let the model run without such a draft, is dropped. The
  Vulkan module compiles its shaders at run time with Shaderc, which it links statically with glslang and
  SPIRV-Tools (b13265, #33639; the natives carry their license texts and the SBOM names them); the first use of
  each shader compiles it. Upstream's `/v1/responses` reports why an answer was cut off (b13236, #31638), Phonon
  TTS packs are read (b13241, #34439), and a clip too short to tokenize is an error instead of an assertion in
  mtmd (b13243, #34578).
- **llama.cpp b13232** (from b13206, 26 upstream commits; pinned by commit, a number upstream has not tagged).
  `ModelParameters.disableChatInputSpecial()` (`--no-chat-input-special`, b13229, #32033): the special tokens a user
  writes in a chat are tokenized as text -- experimental upstream, refused with `--no-jinja`. The library now
  tokenizes every prompt a chat template rendered the way upstream's chat route does (the template's parts and the
  user's input apart); with the default nothing changes. The Jinja `indent` filter keeps leading blank lines
  (b13230, #33769), PNM and TGA images are read again (b13232, #34512), and the OpenCL module indexes its MoE
  activation reorder with 32 bits (b13227, #34505).
- **llama.cpp b13206** (from b13205, one upstream commit; pinned by commit, a number upstream has not tagged).
  mtmd decodes images with Wuffs instead of stb_image (#34268): BMP, GIF, JPEG and PNG (WebP through the video
  decoder as before; TGA, PNM, PSD, HDR and PIC no longer at this number). `patches/0061` is gone with stb_image
  (Wuffs reads a top-down BMP), and `patches/0110` keeps a JPEG frame without a scan from becoming a picture of
  heap content: Wuffs left its pixels unwritten, so a request's picture could be the previous request's image; it
  is black now. The natives carry Wuffs' license instead of stb_image's.
- **llama.cpp b13205** (from b13197, eight upstream commits; pinned by commit, a number upstream has not tagged).
  A model with rank pooling gives no embedding: upstream's `/embeddings` routes refuse it (b13200, #30068), and so do
  `LlamaModel.embed` / `jllama_embed` and `jllama_embeddings` now (`InvalidRequestException` /
  `JLLAMA_STATUS_INVALID_REQUEST`), which answered the reranker's scores as an embedding. The decision type
  `nvidia-nemotron-decision` (b13205, #33620) is supported.
- **llama.cpp b13197** (from b13196, one upstream commit; pinned by commit, a number upstream has not tagged).
  The OpenVINO module jars build against OpenVINO 2026.5.1, as upstream's release does (b13197, #34374), with
  upstream's GPU and NPU improvements and an MXFP4 matmul pass.
- **llama.cpp b13196** (from b13190, six upstream commits; pinned by commit, a number upstream has not tagged).
  A chat template may write empty and trailing-comma tuple literals (b13194, #34382). The `bilge` pre-tokenizer
  (b13192, #34408) keeps Turkish suffixes after an apostrophe whole. Chatterbox's projector no longer overwrites
  the heap while it reads tensors back (b13196, #33812), LFM3's audio generation indexes its code tables per
  codebook (b13191, #34349), and an LFM2 model computes logits in embeddings mode (b13193, #34407).
- **llama.cpp b13190** (from b13186, four upstream commits; pinned by commit). A router's
  `POST /models/unload?wait=1` answers once the model's process has ended, so a load right after it does not meet
  `--models-max` (b13188, #34351). Cohere Transcribe 2.0 is supported (b13189, #34034).
- **llama.cpp b13186** (from b13178, eight upstream commits; pinned by commit). An lfm3-d1 decision model prepares
  images, video frames and audio as its reference implementation does (b13184, #33985), MiniCPM-V 4.7 puts its
  image separators where the model expects them (b13182, #32995), and a router's service mode respects
  `--models-max` and `--models-memory-margin` (b13183, #34328).
- **llama.cpp b13178** (from b13176, two upstream commits; pinned by commit). A router `NativeServer` started
  with `--service-sock <path>.sock` also serves its API on that UNIX socket for upstream's `llama service`
  (b13177, #31489). DSpark Spark2.5 drafts load (b13178, #34316).

- **llama.cpp b13176** (from b13170, six upstream commits; pinned by commit). Kolibri-1 is called Bienenelfe-1
  upstream (b13172, #34301): GGUFs of the architecture `bienenelfe1` load, and those of `kolibri1` load as before.
  A DFlash draft may carry attention biases (b13174, #34254), which failed its load before.
- **llama.cpp b13170** (from b13159, eleven upstream commits; pinned by commit). An RPC server no longer runs a
  custom op, whose parameters are pointers of the client (b13170, #34302): the client keeps such an op on another
  backend, and the server refuses it. The Vulkan module balances sliding-window attention over its workgroups and
  reads a Q4_0 KV cache faster in flash attention (b13164, b13165).
- **llama.cpp b13159** (from b13154, five upstream commits; pinned by commit). Qwen4 Exp attends to its QSA
  selection through lists of K/V rows instead of a mask over the whole cache (b13159, #33007).
- **llama.cpp b13154** (from b13146, eight upstream commits; pinned by commit). The CPU computes the direct
  depthwise convolution over a BF16 kernel, which Qwen4 Exp's per-layer-embedding conv uses now (b13154, #34164).
  On Android phones with slow and fast cores, the OpenCL module keeps the GPU driver's submission threads on the
  fast ones (b13147, #26437; upstream measured 3.8 -> 15.2 tokens per second on an Adreno 850,
  `GGML_OPENCL_PIN_DRIVER_CORES=0` turns it off).
- **llama.cpp b13146** (from b13145, one upstream commit; pinned by commit). With the CUDA module, the MoE cache
  looks up and copies the missing experts within the graph for batches of up to 8 tokens when the host experts
  are in pinned memory (b13146, #33963).
- **llama.cpp b13145** (from b13144, one upstream commit; pinned by commit). DeepSeek-V4.1 evaluates prompts
  faster, masks its sliding window right across ubatches and runs its DSpark draft without stale KV (b13145,
  #33578); `llama.h` gains `llama_model_n_layer_swa()`, the count of a model's sliding-window layers.
- **llama.cpp b13144** (from b13133, 11 upstream commits; pinned by commit). The scheduler copies a host weight
  read by several splits on another backend into each split and frees the copy after it (b13141, #33256), so a
  looped layer's compute buffer does not grow with its passes. DeepSeek-V4's hyper-connection ops take BF16
  (b13144, #34062). The WebUI starts with MCP off in a fresh browser profile unless the server offers MCP
  tools (b13135, #34188).
- **llama.cpp b13133** (from b13129, four upstream commits; pinned by commit). BoringSSL 0.20261208.0 is linked
  into the desktop library jars (b13130, #34162). A chat template's `|int` reads a string as jinja2 does
  (b13133, #33880): 64-bit numbers, float strings ("1e3" is 1000), the 0x/0o/0b prefixes in base 0, and the
  default for a string with trailing garbage. `build-webui` fails when the bundle carries the Hugging Face
  sharing it turns off.
- **llama.cpp b13129** (from b13119, ten upstream commits; pinned by commit). Upstream's WebUI has sharing
  conversations to Hugging Face in every build unless it is turned off (b13125, #34178); the embedded WebUI
  keeps it off, as before (`build-webui` sets `VITE_PUBLIC_HUGGING_FACE=false`). The WebUI attaches the files
  picked with @ mentions (b13123, #33146), and CUDA fuses Inkling 2's relative-position bias and the
  hyper-connection weights (b13129, #33726; b13124, #34052; not measured on a GPU).
- **llama.cpp b13119** (from b13115, four upstream commits; pinned by commit). The OpenVINO module fuses the
  paged gated delta net on GPUs and replaces `GGML_OPENVINO_COMPILE_MEM_SPILL` with
  `GGML_OPENVINO_COMPILE_MEM_SPILL_DIR` (b13119, #34158), and the SYCL module decodes NVFP4's scales faster
  (b13117, #32981); neither measured on a GPU.
- **llama.cpp b13115** (from b13101, 14 upstream commits; pinned by commit). `--ui-agent` has no effect any more
  and `GET /props` reports no `ui_agent` (b13110, #34107): every chat of the WebUI offers the tools that run in
  the browser, a server's own tools come with `--agent`; `ModelParameters.enableUiAgent()`, which these snapshots
  had since b12724 and no release, is removed. An attached server's `/props` (`patches/0084`) follows. An
  Anthropic message of one text block is rendered as its plain text, so the cached prompt prefix holds between
  requests that add `cache_control` (b13112, #33948). Qwen2-VL reads its RMS norm epsilon again (b13114,
  #34008; it normalized with 0). Qwen4 Exp takes a fused QKV weight (b13111, #33853), and Metal no longer fuses a
  norm whose intermediate another node reads (b13103, #34108; not measured on a GPU).
- **llama.cpp b13101** (from b13099, two upstream commits; pinned by commit). A slot thins its context
  checkpoints by `--checkpoint-min-step` on every new one (b13101, #34101): before the last span it keeps the
  newest checkpoint of each span, the oldest and the current request's, and a full list now keeps its newest
  checkpoints instead of the oldest and the current request's -- on a sliding-window, recurrent or hybrid model
  an edit near the start of a long conversation is evaluated from the start. The WebUI's MCP client moved into
  a package of its own (b13100, #34091), which `build-webui` checks out; its SDK changed, so the npm license
  texts were regenerated (205 packages, was 281; the MCP SDK is Apache-2.0 now).
- **llama.cpp b13099** (from b13093, six upstream commits; pinned by commit). An RPC client forgets its cached
  graphs when it frees a buffer, as its server does (b13095, #34054): two models on one `--rpc` endpoint, one
  generating while the other is freed or falls asleep, ended the process before. Argmax on Metal gives an index
  for a row of only -inf (b13099, #33974; not measured on a GPU), and the WebUI chains the tool results of one
  agentic turn (b13094, #33750).
- **llama.cpp b13093** (from b13091, two upstream commits; pinned by commit). The SYCL modules take every weight
  format in their grouped XMX expert matmuls and keep BF16 weights out of FP16 operands (b13092, #32730; not
  measured on a GPU). No other change of what this project ships.
- **llama.cpp b13091** (from b13085, six upstream commits; pinned by commit). A stop of a server that runs its own
  model, made while the model loads, is kept and ends the server right after the load (b13091, #33901: the queue
  keeps a terminate made before its loop, and the shutdown handler is installed before the download and the load).
  `patches/0079`, which ends a download on a stop, adds its flag to that handler now; its own handler for the
  download would otherwise have stayed installed for the server's life and no stop would have ended it.
  `patches/0006`, `0046` and `0053` were refreshed around the moved handler. On the aarch64 CPU modules with i8mm
  a matmul's chunks are padded to the two rows its kernel takes (b13090, #33541).
- **llama.cpp b13085** (from b13068, 17 upstream commits; pinned by commit). A router's instance that downloads
  its model while it loads reports the download to its router, which passes `download_progress`,
  `download_finished` and a failed download on over `/models/sse` (b13084, #33835; `patches/0046`, `0075` and
  `0079` were refreshed around the changed block, their `+` lines unchanged). Jinja writes a float as
  Python's `str()` does (b13072, #33820: `5e-07` and `40.6892494`, where it wrote `0.0` and `40.689249`). The
  scheduler places an in-place op on a backend that can write its tensor (b13074, #33716), an asynchronous RPC
  read of no bytes sends no command (b13079, #33709: the process ended at the next command), and the graph
  allocator computes an op over a reshaped parent in the parent's place (b13083, #34030). Each has a test that
  is red with the change reverted.
- **llama.cpp b13068** (from b13041, 27 upstream commits; pinned by commit). No source change of this project.
  An object's properties next to a `oneOf` / `anyOf` of required keys stay in the grammar (b13043, #33927),
  Qwen3-Coder's parser no longer lets an empty string argument swallow the next one (b13044, #33772),
  cpp-httplib 0.70.0 reads response header lines longer than 8 KB (b13055), a prompt whose text exceeds an
  `int32` is refused by name instead of answered with NUL bytes (b13059, #33802), a Cohere2 GGUF with its own
  `output.weight` loads and takes it as the head (b13065, #33896), and Jinja's `eq` / `ne` / `selectattr` /
  `unique` compare none, undefined, arrays and objects (b13066, #33884); each has a test that is red with the
  change reverted. GroveMoE's adjugate experts (b13067) are held by `CApiGroveMoe`; the MoE cache's pinned
  experts are recorded in `TODO.md` as untested.
- **llama.cpp b13041** (from b13019, 22 upstream commits; pinned by commit). Upstream converts Anthropic's named
  tool to the named function itself (b13040, #33931), so `patches/0048` keeps only `{"type":"none"}` and
  `disable_parallel_tool_use` of the Messages route. The server looks for a request's media marker in the
  whole rendered prompt (b13041, #33933): a template whose `replace()`, `join()` or `split()` over the content
  drops the media mark keeps its image, on the chat and the raw path (refused before, "number of media markers
  in the prompt (0) does not match number of media files (1)"); `patches/0054`'s header hunk was refreshed.
- **llama.cpp b13019** (from b13016, three upstream commits; pinned by commit). Q5_K's repacked gemv has
  an SVE kernel for a 256-bit vector length with i8mm (b13018, #31736: a Graviton3, i.e. a Neoverse V1),
  which the `armv8.6_1` CPU module of the Linux aarch64 library jar compiles and other vector lengths
  pass by. `MoeRepack` covers it: its weight types now include Q5_K and Q6_K, which ARM repacks, and Q2_K,
  which AVX-512 repacks. Under qemu-aarch64 with a 256-bit vector length the Q5_K cases compute what ggml's
  generic path computes on both paths of `patches/0022`, and a wrong shift in the new kernel fails them at
  256 bits and not at 128. A wrong scale in the repacking of Q6_K or Q2_K fails theirs too.
  `test-cpp-linux-aarch64` reaches the dotprod kernels of Q5_K and Q6_K. b13017 extends Vulkan's coopmat1
  flash-attention flip shader to head widths divisible by eight and partial KV tiles and adds an aligned
  fp16 matmul pipeline with a K tail, for vision encoders on AMD RDNA3/4 (#33800). b13019 fixes inline-asm
  clobbers of ggml-et (#33689, not built here). Neither was run on a device. All patches applied unchanged.
- **llama.cpp b13016** (from b13015, one upstream commit; pinned by commit). The locals of the CPU's FP8
  E4M3 dot product (its x86 kernel, which #33714 moved into `arch/x86/quants.c` at b13008) are declared
  inside its AVX2 / AVX-512 guard, so an x86 build without AVX2 -- the `x64`, `sse42`, `sandybridge`,
  `ivybridge` and `piledriver` CPU modules of every x86 library jar -- no longer warns about unused
  variables (#33810); the code is unchanged. All patches applied unchanged.
- **llama.cpp b13015** (from b13012, three upstream commits; pinned by commit). libmtmd reserves every
  compute graph once, at load, for the largest input it takes (b13013, #33377), and caps what it takes so
  that the reserve stays bounded: most vision projectors with a dynamic resolution now scale an image to a
  default budget below the model's limit -- the Qwen-VL family 2116 tokens instead of 4096, Gemma 4 280
  instead of 1120, Inkling 2 and Muse Glimmer vision 1024 instead of 4096, most others as many tokens as
  46 x 46 x 4 encoder patches make; the load log names the cap -- and an explicit `--image-min-tokens`
  above that cap is lowered to it unless the maximum is raised too (`setImageMaxTokens`, see "Added"); the
  projectors that warmed up smaller before reserve their whole default budget at load. The speech
  decoders refuse
  an utterance longer than their graph -- Kokoro 2048 frames ("split the text or raise the speed", reached
  by a long sentence at a low speed), tiny-voca 512 tokens (not reachable through `TextToSpeech`: the helper
  splits a text at 512 tokens), Chatterbox 1000 speech tokens (it ends there now). LFM3-Audio encodes a
  clip longer than 30 s in pieces with its streaming state (measured with the generated pair and a chirp:
  29 s bit-identical to b13012's single pass, 31 s and 45 s within 9.5e-7 in every log-probability, same
  ranking and token count), the conformer encoder (LFM2-Audio), Parakeet
  and Muse Spark audio cut a long clip into chunks of at most 30 s and MiMo
  audio into 60 s segments, each normalised and encoded on its own, VoxCPM2, YuE2, Soprano and MiniMax Music 3
  decode in bounded pieces, and Pixtral's image-break rows and the zero paddings are built without
  uninitialised tensors (a NaN left by an earlier graph came out as NaN). Qwen4exp applies control
  vectors (#33786), HIP tunes Vega20's MMVQ-to-MMQ crossover (#33448). All patches applied unchanged;
  `patches/0063` is new (see "Fixed": the count of #33377 made every Ultravox request end the process).
- **llama.cpp b13012** (from b12979, 33 upstream commits; pinned by commit). A chat marks its media with a
  marker of the request's own (b13000, #33555): the model's `media_marker` typed into a message is text,
  and `patches/0062` lets the engine tokenize a chat prompt through the session's marked parts (see
  "Fixed"). `llama_decode` returns an error for a batch larger than its batch, or, without causal
  attention, its ubatch, instead of ending the process (b12982, #30523); `patches/0036` stays, since a
  decoder without causal attention still has to evaluate its input a ubatch at a time. `-hf` without a
  tag takes a Q4_K file before a Q8_0 one (b12987); an EXAONE or Qwen (v1) file with the RMS epsilon under
  `attention.layer_norm_epsilon` loads (b12990); a Qwen3.5 MTP sidecar may carry a trimmed draft
  vocabulary, `d2t` (b13009); Qwen3-Coder's parser honours a named `tool_choice` itself (b12999), and
  `patches/0048` stays for the other specialized parsers; s390x sums two K-quant groups in 16 bits in its
  tinyBLAS kernel (b12988); the CPU's FP8 E4M3 dot product became a generic kernel plus an x86 one for
  AVX2 and AVX-512 (#33714, b13008; held by `ScaledWeights`' FP8 cases, which run whichever of the
  two the build compiled); the server's signal handler became async-signal-safe (b12981; the embedded
  server installs none), and RPC gained an rdma_cm setup path (b13011; RDMA is off in these builds).
  `patches/0006` and `0015` were refreshed (context only), `0054` covers the new chat tokenization too.
  The CUDA, Vulkan, Metal, OpenCL, OpenVINO and Hexagon changes are built by CI and not run on a device
  here (TODO.md).
- **llama.cpp b12979** (from b12972, seven upstream commits; pinned by commit). CUDA batches the
  contiguous slices of a concat into one launch (#33463), the OpenCL backend is split into one file per
  operation (#29354), two Hexagon changes, and the version pairs move (llama.cpp 1.1.1, ggml 1.2.0). Nothing
  of it runs on the CPU; all patches applied unchanged. The CUDA and OpenCL modules are built by CI and not
  run on a GPU here (TODO.md).
- **llama.cpp b12972** (from b12967, five upstream commits; pinned by commit). b12969 (#33626) adds
  **Qwen4**: the Qwen3-Coder parser reads a template that writes its thought as `<think>...</think>` with
  no newlines, opens the generation prompt with a bare `<think>` and lets the reasoning budget force the
  bare `</think>` (it forced `\n</think>`, a newline the model never writes); the pre-tokenizer `qwen4`
  is Qwen3.5's regex with ignore_merges; `reasoning_effort` `off` turns thinking off as `none` does
  (Qwen4's template raised on it before, since the server passed it on as a level next to thinking on);
  and `qwen4exp` loads dense layers and names a 40-layer model 35B-A3B (no generator writes `qwen4exp`,
  TODO.md). b12971 (#33611) keys the RPC client's cache of the server's alloc sizes on the layouts of an
  op's sources: a size cached for a small source came back for a larger one and overran the server's
  compute buffer (Metal's TOP_K, CUDA's and Metal's FLASH_ATTN_EXT with the KV length). Rest: gguf-py's
  endian converter (F64 and integer tensors), the WebUI (one slideshow for every image of a conversation)
  and a Vulkan subgroup shader for POOL_1D. All patches applied unchanged. Tests, each red before its
  commit: `Qwen4ToolCalls.TheThoughtOpensAndClosesWithoutANewline` (upstream's template from the fetched
  tree), `CApiReasoningBudget.TheBudgetForcesQwen4sBareCloserRightAfterTheThought`,
  `CApiTemplate.AReasoningEffortOfOffTurnsThinkingOffLikeNone`,
  `CApiTokenizers.AQwen4VocabularyTakesAWholeWordItHasAsOneTokenWithoutMerges` and
  `RpcLoopback.TheAllocSizeOfAnOpIsAskedAgainForALargerSource` (a stand-in server device whose TOP_K size
  grows with its source); `ReasoningEffortIntegrationTest` holds `off` over JNI.
- **llama.cpp b12967** (from b12874, 93 upstream commits; pinned by commit; reached in three steps,
  b12900, b12935, b12967). Jinja follows Python more closely: `%` takes the sign of the divisor (b12880,
  #33336), a function is truthy and has no attributes, so `if param['items']` on a tool schema without
  `items` reads the dict's `items()` as true (b12896, #33419), a `for` loop iterates over a string's
  characters -- bytes, upstream's FIXME -- instead of failing the template's load (b12907, #33433), and
  `strip`/`trim` remove Unicode whitespace and take characters of several bytes (b12917, #33461).
  b12886 (#33403) makes `\p{Lu}` and `\p{Ll}` of a pre-tokenizer regex case-sensitive: Youtu, Tiny Aya
  and FLINT split camel case into words as HF tokenizers does (GPT-4o's rewritten regex was not affected).
  b12898 (#32880) loads **Apertus v1.5** (`<arch>.vocab_size_out`: an output layer smaller than the
  vocabulary, the logits past it padded with -FLT_MAX; such a file failed to load). b12900 (#33404)
  terminates the server's result queue on a stop, so a classic `NativeServer` no longer waits for a
  request whose client still waits for an endless generation (the attached server needed `patches/0060`,
  see "Fixed"). b12901 (#33391) gives the built-in shell tool **background tasks** (`background: true`
  with an `X-Conversation-Id`, the `background_task` tool, `/tools/tasks*`), which the embedded server
  stops with everything they started when it stops; an attached server answers the new routes 403 like
  `/tools` (`patches/0007`). b12903 (#33439) reads `repetition_penalty` as an alias of `repeat_penalty`
  (see "Added" for the Java server). b12895 (#29497) caps `maxItems` at `minItems` in the grammar
  builder and refuses `{3,2}` in GBNF; `patches/0042` still refuses such a schema first, by name.
  b12921 (#33305) replaces the decision models' batch API with pooled spans (`llama_batch_ext_set_pool_span`);
  the server's decision route is unchanged (`CApiSystemOne` green). b12931 (#32532) moves **RPC to
  protocol 11.0.0** and has the client ask its server which ops the served device runs
  (`RPC_CMD_SUPPORTS_OP`) instead of claiming every op -- a served device that lacks an op no longer
  takes it; both ends need this llama.cpp. b12935 (#33514) adds the **Olala** chat parser (channels,
  `<toolcalls>` with JSON arguments). b12946 (#33172) makes `ggml_flash_attn_ext` assert that the query's
  rows are a multiple of 16 bytes -- every real model's head is; two generated projectors with heads of
  2 and 10 floats were widened (TODO.md). b12963 (#33602) answers a list of `--cors-origins` with the
  origin that asked and `Vary: Origin` (the whole list before, which browsers refuse). OpenVINO moves to
  2026.5 with upstream (#33505; both OpenVINO jobs). b12938 (#33485) loads **Ergo** (Amazon-FMR), held by a generated model of its own (`CApiErgo`). Rest: clef-omni (no generator, TODO.md),
  LFM3 `prism.hadamard` weights, qwen4exp, KV cache SWA cell reuse across sequences (#32309), the
  KV-rotation node budget, a view initialised after a split on a size-limited buffer type (#25584), BF16
  refused in `supports_op` where no kernel takes it (#33190), ggml internal ops (#33000), and the CUDA,
  Vulkan (fp8 and scaled matmul, kv rows in flash attention, SSM_SCAN), Metal, SYCL, OpenCL, WebGPU,
  Hexagon and HRX backends. Tests, each red before its commit: `CApiTemplate.ModuloLoopsTruthinessAndStripFollowPython`,
  `CApiTokenizers.ACaseSensitivePreTokenizerSplitsAWordWhereItsCaseChanges`,
  `CApiApertus.AnOutputLayerSmallerThanTheVocabularyNeverPicksATokenPastIt` (the generator's Apertus,
  `tiny_model_spec::apertus`), `CApiRequestAliases.RepetitionPenaltyIsAnAliasOfRepeatPenalty`,
  `CApiServer.AStopEndsARequestWhoseClientStillWaitsForItsGeneration`,
  `CApiServerTools.ABackgroundTaskOfTheShellToolOutlivesItsCallAndEndsWithTheServer`, the attached
  server's `/tools/tasks*` stubs, `RpcLoopback.TheDeviceAnswersSupportsOpAsTheServedDeviceDoes`,
  `OlalaToolCalls` (two, over upstream's template from the fetched tree) and
  `NativeServerCors.AListOfOriginsIsAnsweredWithTheOriginThatAsked`.
- **llama.cpp b12874** (from b12859, 15 upstream commits; pinned by commit; reached in three steps,
  b12863, b12867, b12874). b12863 (#33280) loads a **BERT with a Sentence Transformers dense projection**
  (`dense_2.weight` with `bert.embedding_length_out`, applied after the pooling, or to every row without
  one) -- a model whose GGUF carries it failed to load before ("wrong number of tensors"); its embeddings
  are `n_embd_out` wide, which the model meta now reports (see "Added"). b12862 and b12867 (#33319,
  #33370) bring two Jinja fixes a chat template may rely on: `replace` with a count of 0 replaces nothing,
  and a negative string index counts from the end (a template with one failed to load). b12864 (#33135)
  gives a **Qwen3-ASR** template (recognised by `<asr_text>`) an ASR preset of its own:
  `/v1/audio/transcriptions` puts the request's `prompt` (names, hotwords) into the system turn and the
  clip alone into the user turn, where it used to send "Transcribe audio to text" or the prompt plus
  "(language: de)" before the clip. b12861 (#33337) moves stb_image to 2.34, which refuses a GIF whose
  LZW code size is outside 2..8, a JPEG without a scan and a BMP of width or height 0 -- on a machine
  without ffmpeg: mtmd hands an image stb cannot read to its video decoder, and ffmpeg reads such a GIF
  (TODO.md). b12872 (#33367)
  runs a **server tool's shell command as a job**: a process the command leaves running is ended with
  the shell, and a timeout ends the whole command -- `exec_shell_command` with a background process used
  to wait until it ended, and a timeout killed only the shell, so the call waited for the rest. b12873
  (#33355) refuses a GGUF whose key or tensor name holds a NUL byte, which llama.cpp read as a shorter
  name (a key could shadow another for llama.cpp alone). b12865 (#33314) moves the YaRN attention factor
  into the model classes (DeepSeek-V2's special case unchanged; OLMo 2 takes a legacy
  `rope.scaling.attn_factor` as the final magnitude, held by
  `CApiYarn.AnOlmo2ModelTakesALegacyAttnFactorAsTheFinalYarnMagnitude`). b12860, b12866 and
  b12868-b12871 change the Metal, WebGPU, Vulkan (CONV_2D/3D, ADD_ID over more tokens than one
  workgroup dimension holds), SYCL and Hexagon backends, b12874 the WebUI; upstream's `test-backend-ops`
  from the b12874 tree passed CONV_2D (2004 cases), CONV_3D (310) and ADD_ID (73) on Mesa's lavapipe. Tests, each red before its
  commit: `CApiBert.ADenseProjectionMapsTheEmbeddingToItsOutputWidth` (the BERT generator's `dense_out`:
  every row the plain model's times the projection, the pooled ones normalised again),
  `CApiTemplate.AReplaceWithACountOfZeroReplacesNothingAndANegativeIndexCountsFromTheEnd`,
  `CApiQwen3Asr.TheTranscriptionRoutePutsTheContextIntoTheSystemTurnAndTheClipAloneIntoTheUserTurn`,
  `CApiVision.AGifOfAnLzwCodeSizeAboveEightAndAJpegWithoutAScanAreRefused`,
  `CApiServerTools.TheShellToolRunsTheCommandAsAJobItEndsWithEverythingItStarted` (30 s instead of 2 at
  b12871) and `CApiStatic.AGgufWhoseKeyOrTensorNameHoldsANulByteIsRefusedAndTheProcessGoesOn`.
- **llama.cpp b12859** (from b12855, four upstream commits; pinned by commit). b12856 (Metal: one
  pipeline cache lookup less, #32977), b12857 (Vulkan: speculative verify tokens and the query heads of
  a KV group in one flash-attention row tile, #30190) and b12858 (SYCL: f32 to FP8 E4M3 without
  `frexpf` in device code, #33035) change backends only. b12859 (#33178) cleans up flash attention's
  bias API (`ggml_flash_attn_ext_set_bias` / `set_sinks`, the old names deprecated wrappers) and moves
  the dense KQ bias of the path without flash attention into the mask, where the indexed bias already
  was; no project source calls either. Inkling 2, the one generator architecture with such a bias,
  answers with exactly the probabilities of b12855 with flash attention and without
  (`CApiInkling2.FlashAttentionWithTheIndexedBiasAnswersWhatTheDenseBiasAnswers` records both paths
  now); T5, the other user of a dense bias, is an encoder-decoder the server does not run.
  No CI job runs a Vulkan module on a GPU; upstream's `test-backend-ops` from the b12859 tree passed
  on Mesa's lavapipe: the 38 indexed-bias cases Vulkan supports (those with `kv_rows` run on the CPU),
  the 16 new folded-row cases of b12857 (GQA groups of 2 to 16 with 5 to 8 query tokens, padded
  masks) and 4825 further `FLASH_ATTN_EXT` cases, none failed.
- **llama.cpp b12855** (from b12853, two upstream commits; pinned by commit). b12854 shares the
  KV-cache type parser with llama-bench (`common_parse_kv_cache_type`, a refactor; the `CacheType`
  sweep holds every value). b12855 (#30244) puts llama.cpp's `timings` into an Anthropic
  `/v1/messages` answer and into the final `message_delta` of its stream, so a client reads the
  generation speed there; `NativeServer` serves it as it is. **`OpenAiCompatServer` does the same now**,
  and also puts the timings on the terminal event of a streamed `/v1/responses`
  (`response.completed` / `response.incomplete`), as upstream's Responses stream has done for a long
  time: the translators forward the `timings` of the chat answer, or of the last chunk that carried
  them. `CmplFinalAnthropic.Timings_PresentWhenStatsSet` and
  `CmplFinalAnthropicStream.MessageDelta_CarriesTimingsWhenStatsSet` (both red at b12853), and the
  Java translator tests (red before the change).
- **llama.cpp b12853** (from b12852, one upstream commit; pinned by commit). b12853 (#31862) applies
  `--json-schema` (`ModelParameters.setJsonSchema`) to a chat answer too, through the chat template,
  unless the request names its own `response_format`, `json_schema` or `grammar` or offers tools to
  call -- until b12852 every chat request of a model loaded with it failed ("Failed to initialize
  samplers": the schema's grammar refused the generation prompt). **And a `response_format` or
  `json_schema` next to tools the model may call is refused now** ("Cannot use response_format or
  json_schema with tools", `InvalidRequestException`, a `400` on the servers), as a custom grammar next
  to them always was; with `tool_choice` `none` the schema holds. From b12242 to b12852 the schema held
  the whole answer and the tools were never called. `CApiServerJsonSchema` and
  `CApiStructured.AResponseFormatNextToToolsIsRefused` (both red at b12852),
  `ToolCallingIntegrationTest.aResponseFormatNextToToolsIsRefusedAndHoldsTheAnswerWithoutACallToMake`.
- **llama.cpp b12852** (from b12849, three upstream commits; pinned by commit). b12851 lets a
  Qwen3-Omni projector carry a deepstack vision encoder next to its audio encoder (#33041): the audio
  rows are padded with zeros to the vision width, which the text model's deepstack layers then add as
  nothing, where the load refused the pair before ("mismatch between vision and audio mmproj"); the
  converter writes the text model's deepstack layers for Omni now too. `CApiQwen3Omni` writes such a
  pair with the generator (a Qwen3-VL vision encoder of two layers, the first a deepstack layer, next
  to the qwen3a audio encoder, and a `qwen3vl` text model with one deepstack layer) and holds that it
  hears a clip exactly as the same text model without deepstack hears it through the audio encoder
  alone, and sees an image (red at b12849: the load failed). b12850 is the converter only, b12852 a
  sparse flash-attention kernel for GCN GPUs in the ROCm modules. The patches apply unchanged.
- **llama.cpp b12849** (from b12848, one upstream commit; master, pinned by commit). b12849 fixes the
  `CU_CHECK` macro of the HIP backend (#33227: a local `err` that shadowed the caller's, named in the commit
  as the cause of an endless loop with virtual memory management), which reaches the ROCm module jars only;
  the patches apply unchanged.
- **llama.cpp b12848** (from b12847, one upstream commit; master, pinned by commit). b12848 moves the
  vendored cpp-httplib to 0.69.0 (#33310: the client's Digest authentication picks the first challenge
  whose algorithm it implements and prefers `auth` over `auth-int`, and a build with Mbed TLS must be
  thread-safe; this project links BoringSSL). The server's reads still ignore a stop, so `patches/0058`
  stays and applies unchanged, as do the other patches.
- **llama.cpp b12847** (from b12846, one upstream commit; master, pinned by commit). b12847 adds the
  MiniCPM5 MoE architecture (#32644, `minicpm5_moe`): llama attention whose output is gated by
  `sigmoid(attn_gate x)` before the output projection, leading dense blocks and experts behind a sigmoid
  router with a selection bias and shared experts. The test generator writes a random one
  (`tiny_model_spec::minicpm5_moe`), and `CApiMiniCpm5Moe` holds that it loads, answers the same over the
  cached prompt and from a restored slot, in one batch and one token at a time, and on two slots at once as
  each alone; its fine-tuning is refused naming `MUL_MAT_ID`. The patches apply unchanged.
- **llama.cpp b12846** (from b12845, one upstream commit; master, pinned by commit). b12846 speeds up
  the WebGPU backend's flash-attention prefill (#33192: masked tiles skipped, K rows padded), which this project does not build; the
  patches apply unchanged.
- **llama.cpp b12845** (from b12844, one upstream commit; master, pinned by commit). b12845 makes the
  WebGPU backend apply the weight scale of a matmul (#33266), which this project does not build; the
  patches apply unchanged.
- **llama.cpp b12844** (from b12843, one upstream commit; master, pinned by commit). b12844 names a
  Gemma 4 of 48 layers the 12B model (#33275), whose size label (`llama_model_desc` and the load log's
  "model type" line; the binding exposes neither) read "?B" until then; `Gemma4.FortyEightLayersAreThe12BModel` holds it on a generated
  48-layer model. The 39 patches apply unchanged.
- **llama.cpp b12843** (from b12842, one upstream commit; master, pinned by commit). b12843 makes
  `llama-perplexity --kl-divergence` honour `--chunks` (#32257), a tool the binding does not ship. The
  38 patches apply unchanged.
- **llama.cpp b12842** (from b12841, one upstream commit; master, pinned by commit). b12842 speeds up
  tokenization (#33164): the BPE byte encoding no longer decodes and re-encodes every word, and the
  byte table is an array. The tokenizer tests pass unchanged; no source of the binding changed, and the
  38 patches apply unchanged.
- **llama.cpp b12841** (from b12840, one upstream commit; master, pinned by commit). b12841 moves the
  vendored cpp-httplib to 0.68.0 (#33259): idle keep-alive connections can be parked on a poller (off
  by default), and WebSocket connections set `TCP_NODELAY`. The embedded server, its TLS and the
  realtime WebSocket pass the C++ suite; no source of the binding changed, and the 38 patches apply
  unchanged.
- **llama.cpp b12840** (from b12839, one upstream commit; master, pinned by commit). b12840 lets the
  Metal backend fuse a chain of ADDs only when every addend lives in the same backend buffer, also in
  the structural check that orders the graph (#33217): a bias add next to a residual add was packed for
  a one-token batch and not for a larger one, so the node order depended on the ubatch and the scheduler
  aborted on the unexpected reallocation (nemotron_h). It affects the macOS library only, which CI
  builds and tests; no source of the binding changed, and the 38 patches apply unchanged.
- **llama.cpp b12839** (from b12838, one upstream commit; master, pinned by commit). b12839 gives the
  ROCm module a DPP and `ds_swizzle` path for the warp sums of ggml's CUDA/HIP kernels (#32215); for
  CUDA the reduction is the same shuffle loop as before, and the vector matmuls (`mmvf`) write only lane
  0 of each warp into shared memory. Neither module is measured on a GPU (TODO.md). No source of the
  binding changed; the 36 patches apply unchanged.
- **llama.cpp b12838** (from b12835, three upstream commits; master, pinned by commit). b12838 adds
  `small-test` to llama.cpp's server tests (#28815), a 95M Qwen3.5 trained as a CI fixture with an
  MTP head, which `MtpDraftIntegrationTest` drives over JNI too (see "Added"); b12836 gives the ROCm
  module few-row matrix multiplications with WMMA on RDNA3.5 (#32224, not measured on a GPU) and
  b12837 rewrites upstream's agent instructions. No source of the binding changed; the 36 patches
  apply unchanged.
- **llama.cpp b12835** (from b12828, seven upstream commits in one step; master, pinned by commit).
  b12832 gives `CONCAT` a backward pass (#32151): `patches/0044`'s list of the ops fine-tuning accepts
  names it now, which `check-backward-ops.cmake` demanded (the configure failed until it did);
  `CApiTrainer.GgmlDifferentiatesAConcatAlongEitherAxis` computes the gradients through a CONCAT of two
  sources along either axis and holds them to the slices they must be (red with the second source's
  offset broken). No architecture of the generator trains one: in the training graph the keys and values
  go into the KV cache, through which no gradient flows. That backward views its gradient with explicit
  strides, and `ggml_view_4d` asserts that the first one is the element's: a CONCAT whose gradient comes
  back through a TRANSPOSE ended the process (found by the review of the bump); `patches/0049` makes
  every gradient ggml stores contiguous, which closes that and the other layout aborts of the backward
  pass (see "Fixed"). b12830 lets K2 Horizon open a tool-call section before it
  closes its thought (#32993): the section start ends the reasoning, so the call is read instead of
  lost in it (`K2HorizonToolCalls`, a template of this project's own in the real one's shape; red
  before it). b12831 rewrites the s390x dot products (#32253: pairs of products in 16-bit lanes for
  Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, MXFP4, IQ4_NL and IQ4_XS, a saturating Q8_0 quantizer, tinyBLAS_Q0_VXE
  and the Q4_0 4x4 repack); the matrix check of `c_abi` (`kquant_matmul.h`) multiplies all of them now,
  with activations every quantizer reproduces exactly and an extreme pattern at the 16-bit lanes'
  limit, through the plain and the CPU_REPACK buffer -- on s390x the `z15` module under qemu, whose CPU
  model has no NNPA, so `z16` runs in no CI job (red with each of three helpers of the rewrite broken,
  measured with a GCC cross build of ggml for z15). b12835 lets tensor parallelism keep a tensor on one
  device (#32983, `GGML_BACKEND_SPLIT_AXIS_NONE` public), b12834 changes a CUDA compiler hint (#33064),
  b12833 adds a WebGPU kernel and b12829 a test tolerance. The 36 patches apply.
- **llama.cpp b12828** (from b12826, two upstream commits; master, pinned by commit). b12828 builds
  Inkling 2's log-scaled positions after the token embeddings (#33186), so a GPU backend runs those six
  ops itself instead of the CPU thread pool (upstream measured +23 % decode on a GB10 with CUDA, and the
  same pattern on Vulkan and Metal); on the CPU the generator's Inkling 2 record is bitwise b12826's.
  b12827 changes the CUDA module's flash-attention kernel selection (#32626). Not measured on a GPU.
- **llama.cpp b12826** (from b12818, eight upstream commits in one step; the tag, pinned by commit).
  b12824 lets `conversion/inkling2.py` keep the experts of an NVFP4 checkpoint NVFP4 instead of
  dequantizing them to F32, each expert's outer scale a per-expert `<matrix>.scale` (#33062). Such a
  file loads and computes what its weights times their expert's scale compute: refused by name without
  the scale and with fewer values than experts, bit for bit like the same experts with the scales
  multiplied in, close to their F32 values (`CApiInkling2`, a new case over the generator's model with
  its gate/up experts rewritten). b12823 fixes the CUDA module's `ADD_ID` (gpt-oss's expert biases) for
  more than 65535 tokens in a batch (#33162); the other steps change the CUDA, Vulkan and zDNN backends
  (zDNN is not built here) and the WebUI (no npm package changed; it builds from CI's sparse checkout,
  293 assets). The 36 patches apply unchanged.
- **llama.cpp b12818** (from b12723, 95 upstream commits in thirty-five steps; master, pinned by commit).
  b12724 adds `--ui-agent` (without effect again since b13110). b12729 accepts the boolean
  JSON schema `true` as any value and refuses `false` by name (#32908; `CApiStatic`, red before).
  b12731 reads a named `tool_choice` and `allowed_tools` (#31564; `CApiChatTokens`, red before; the
  Java server accepts `allowed_tools` now). b12746 reads the YaRN parameters of the GGUF for every
  architecture (#33032), a llama model's included (`CApiYarn`, red before; the generator writes further
  architecture keys, `tiny_model_spec::extra_f32`). b12747 and b12751 honour
  `tokenizer.ggml.metaspace.prepend_scheme`: `first` on SentencePiece (#31986) and `always` on BPE
  (#33038): the SentencePiece vocabulary read the key and ignored it, the BPE one refused the load (two
  `CApiTokenizers` cases, red before). b12757 hands
  Inkling 2's relative-position bias to flash attention as an indexed bias (#33053; flash attention on
  and off agree, red with the CPU ignoring the bias; the recorded probabilities move by 1.7e-4). b12768
  gives `TANH` a backward pass (#32136): `check-backward-ops.cmake` failed the configure until
  `patches/0044` listed it, and Gemma 4 is now refused for fine-tuning by its `GEGLU`. b12785 supports
  Inkling-2-Mini's DFlash2 draft (#33073); the DSpark draft generator writes a DFlash2 draft, which
  drafts while the target answers as alone (`SpecType.DRAFT_DFLASH2` had no test before). b12775 and
  b12794 change only the WebUI package and its demo harness (the license texts are the same 281
  packages, the lockfile digest is regenerated); b12811 shares conversations to Hugging Face datasets
  from a new library, `ui/lib/huggingface`, which `build-webui` and the license workflow check out now
  (without it vite fails; sharing stays off). b12816 reads recurrent states in place (#30139; the
  Inkling 2 record is bitwise unchanged). b12818 applies weight and activation scales inside the matrix
  multiplication (#28898): a skipped weight's scales are skipped with it, which `patches/0043` fixed --
  the patch is dropped (`docs/history/dropped-llama-patches.md`) -- and FP8 E4M3 / NVFP4 weights need
  their scale (`CApiFp8Weights`); a GGUF converted without them fails the load now ("requires a weight
  scale ... re-convert the model"). Since the scale is part of the matmul, the Vulkan, OpenCL, SYCL and
  OpenVINO modules (which do not take it) leave such matmuls to the CPU; only CUDA, HIP and Metal apply it
  (not measured, TODO.md). And an `RpcServer` of an older jar computes such a matmul without its scale for
  a client of this one: the RPC protocol did not change, so keep both ends at the same version. The other steps change backends this project does not build here
  (SYCL, Hexagon, OpenVINO, CUDA/HIP, Metal, Vulkan, WebGPU, OpenCL kernels), upstream's CI and tests,
  or the WebUI without a dependency change. 35 patches remain, all applying at b12818; the WebUI builds
  from CI's sparse checkout at every WebUI step (293 assets).
- **llama.cpp b12723** (from b12652, one upstream commit at a time; pinned by commit). b12653 links
  ggml-base against `MATH_LIBRARY` only when it names a library (#32864): a parent project whose
  `find_library(MATH_LIBRARY)` found nothing set it to `MATH_LIBRARY-NOTFOUND`, which the `DEFINED`
  test let through on Windows. This project sets no `MATH_LIBRARY`, so nothing changes in its builds.
  b12654 regenerates the Qwen3.6-27B snapshot of upstream's own tests (#32845), which this project
  does not build. b12655 silences the warnings of the vendored KleidiAI sources (#32605), which no
  build here enables (`GGML_CPU_KLEIDIAI` stays off). b12656 gives every collapsible of the WebUI the
  same height transition (#32873) and moves Llama UI to 0.6.0, its own version only: the npm license
  texts still match the lockfile, and the WebUI builds from CI's sparse checkout with npm 11 and embeds
  291 assets. b12657 lets the CUDA module quantize a block of zeros for its few-row matrix
  multiplication (#32566): the scale was `127 / 0`, and the quantized values of such a block were
  `0 * inf`; both are 0 now. Not measured here, no CI job has a GPU. b12658 gives the RPC server one
  validation step for what a client sends (#32651; wire format and protocol 10.0.2 unchanged, so both
  ends of a b12657 and a b12658 jar still speak to each other): a request outside its tensor, a tensor
  ggml would assert on, a graph whose nodes are out of order and an allocation of a client-given size
  that fails are refused and end the connection, where several of them ended the server's process.
  `RpcServer` serves the next client afterwards; two new cases of `test_rpc_comm.cpp` hold that (a
  read past its tensor and an element count that overflows, both a `GGML_ASSERT` of the server at
  b12657). `patches/0015` was refreshed: the server's code moved by some 200 lines and one hunk split
  in two, the `+`/`-` lines are unchanged. The other 35 patches apply unchanged. b12659 brings Intel's
  round of OpenVINO work (#32861): an `ARGMAX` translator, the RoPE angle kept in F32 under the F16
  hint, a compiled-model cache of several shapes instead of one, consecutive `SET_ROWS` writes as one
  scatter, the speculative-decoding buffers kept on the device, and static NPU graphs that keep a
  fixed token count (GATED_DELTA_NET models translate again there). The module builds against the
  OpenVINO 2026.4.1 that CI installs (built here against PyPI's wheel of that release; its
  dependencies pass `verify-native-deps.py` as before). Upstream still pins that release, so CI's
  install steps are unchanged. Not measured on an Intel accelerator. b12660 names the WebUI's PWA
  from `VITE_PUBLIC_APP_NAME` of the build and defaults it to "Llama Chat" (#32890); `build-webui`
  sets no name, so the embedded WebUI is "Llama Chat" now. b12661 gives the WebUI's send button a red
  edge in its error state (#32856). b12662 splits a Metal graph into eight command buffers on iOS
  (#31815), which stops a command buffer that runs for more than a few seconds; macOS keeps one, so
  `metal-macos-aarch64` is unchanged. b12663 makes the WebUI drop a tool call that Stop cut off, with
  the tool result answering it, from the next request (#32738): for a template that reads a call's
  arguments as an object, the server parses every call's arguments and refuses the whole request when
  one is no JSON. A new case of `CApiTemplate` holds that half for the C API -- cut-off and empty
  arguments are `JLLAMA_STATUS_INVALID_REQUEST` on the template and the chat path, the model answers
  the next request, and the history the WebUI sends instead renders. b12664 unmounts a closed
  collapsible's body after one transition (#32881), and b12665 sets code in messages at the size of
  the text around it (#32892). b12666 shows an agentic reply of the WebUI as one grouped "Agent
  Trace" of its tool calls (#32879); no npm package changed, and the WebUI builds from CI's sparse
  checkout with npm 11 and embeds 291 assets. b12667 has the built-in `exec_shell_command` tool of the
  embedded server ask for a short `description` of the command, as its first and a required argument
  (#32894): a client can show it while the call streams, the tool ignores it, and a call without it
  still runs (`CApiServerTools`, red at b12666). b12668 lets Metal multiply with a BF16 or F32
  second operand (`MUL_MAT`, `MUL_MAT_ID`, #32677) and hands the precision policy the weight of
  every matrix multiplication; the temporary environment variable `LLAMA_MOE_AMAX_SKIP` swaps the
  amax rescaling of the MoE down projection of Mistral 4, Mellum, Flint and Laguna for a BF16
  operand (upstream measured +22 % to +25 % token generation on M2 Ultra and M5 Max). The CPU
  library builds the same graphs as before; the MoE, weight-scale and trainer cases pass unchanged. b12669
  lets the quantizer aim at a target instead of a type (#15550; "Added" above): with an importance
  matrix it scores the candidate types of every tensor and picks the mix that reaches the bits per
  weight or the file size asked for. `patches/0028` was rewritten by hand: the output is opened in a
  lambda of its own now, which still takes the narrow name, and the patch passes it through
  `std::filesystem::u8path()` there. A quantization to a type writes the same files as before. b12670
  gives ggml's flash attention an indexed bias (#32740: a table of biases per head and query, looked up
  by an index per key, added to the mask in F32), with a reference implementation on the CPU that the
  CPU backend does not offer yet (`supports_op` answers no for it), and no llama.cpp graph uses it
  yet. Without the bias the CPU computes the mask as before (`slope * mask`); the flash attention
  cases pass unchanged. b12671 batches the rows of Metal's
  `CONCAT` and copies them in vector chunks (#32824), only in `metal-macos-aarch64`; not measured here
  (no Mac), the macOS Metal Java tests run it. b12672 gives Metal NVFP4 (#32825): mat-vec, MUL_MAT_ID,
  mul_mm and tensor-op kernels, get_rows and cpy, so an NVFP4 model runs on the GPU of
  `metal-macos-aarch64` instead of falling back to the CPU; the CPU and the other backends are
  unchanged. b12673 removes the WebUI's Matte theme and its "Light surfaces" setting (#32906): Paper
  is the only light theme. No npm package changed; the npm license texts still match the lockfile,
  and the WebUI builds from CI's sparse checkout with npm 11 and embeds 291 assets. b12674 lets
  the OpenCL module load Qualcomm's Adreno binary kernel library by default (#31759:
  `GGML_OPENCL_USE_ADRENO_BIN_KERNELS` is an option, default ON; the library has MoE matmul
  kernels for Snapdragon X2 GPUs) and has every Windows ARM64 configure download it from the
  Qualcomm Software Center (`GGML_OPENCL_ADRENO_BIN_KERNELS_FETCH`, default ON).
  `llama/CMakeLists.txt` forces the download off, as upstream's own opencl-adreno release job does:
  the DLL is proprietary, under Qualcomm's license, and no natives jar ships it (a module directory
  holds its one module). The three OpenCL modules now try to load `adreno-opencl-kernels.dll`
  (`libadreno-opencl-kernels.so` on Android) by name and run their builtin kernels without it; the
  Android module links `libdl.so` for that, which its allowlist already has. Not measured on an
  Adreno GPU. b12675 keeps a host-memory prompt-cache entry intact until its restore has succeeded
  (#32828): the target state used to be freed as soon as it was loaded, so when the draft model's
  state then failed to load, the entry stayed in the cache without its target state. The entry is
  still removed after a successful restore. The prompt-cache cases (`LoraCacheHostMemory`, the slot
  files, the drafts) pass unchanged. No case reaches the fixed path: no way was found to make a
  draft state fail to load through the API. b12676 rolls the gated delta net of Qwen3.5, Qwen3.5-MoE,
  Qwen4-Exp, Clover-MoE, Kimi K3 / K3.1, GLM5-Next and BailingMoE3 back by replay (#31669): where a
  draft that needs a recurrent rollback (MTP, EAGLE-3, DFlash) kept a snapshot of the state per draft
  token, the model now keeps one state and the inputs of the last ubatch, and the delta net op
  replays the kept tokens before the new ones (CPU, CUDA, Metal, Vulkan, OpenCL and the other
  backends; one without it leaves the op to the CPU). A sequence also keeps its rollback depth when
  its cell is moved (#31656). A new generator model holds it: Qwen3.5 with an MTP block
  (`CApiQwen35`), whose random drafts are all rejected while the greedy answer stays the model's
  alone, token for token -- red with the CPU kernel's replay loop skipped. The full C++ suite passes
  at b12676. b12677 makes the target quantizer's constants `static constexpr` for MSVC (#32902),
  the cause of the `C2131` that `patches/0047` worked around; the patch is dropped (see "Fixed"), and
  the quantizer and imatrix cases pass unchanged. b12678 removes trailing whitespace from `ggml.c`
  (#32914). b12679 gives the OpenCL module a Q6_K matrix multiplication for two to eight columns, the
  batch a speculative verification step sends (#32909); it runs only when Qualcomm's Adreno binary
  kernel library is loaded, which no natives jar ships (see b12674), and
  `GGML_OPENCL_COOPK_Q6_K_BIN=0` turns it off. The module builds here against the system OpenCL
  headers; not measured on an Adreno GPU. b12680 has the OpenCL gated delta net read the keys at
  their own strides (#32747): it read them at the queries', which is wrong wherever the two tensors
  are laid out differently. OpenCL only, built here, not measured on a GPU. b12681 lets the Vulkan
  `SSM_SCAN` run a state of 96 (#32162), which went to the CPU before: upstream's two new
  `test-backend-ops` cases for it and the other twelve the device supports pass on Mesa's lavapipe
  (14 of 14). b12682 computes softplus as `log1p` (#32655): the CPU's `SSM_SCAN` (the step size of a
  Mamba layer) and XIELU's parameters keep the value below an input of -16.6, where
  `log(1 + exp(x))` rounded to 0, and the Metal, OpenCL and Vulkan shaders use a range-reduced
  `log1p`. The recurrent, Qwen3.5, mixture-of-experts and trainer cases of the C API pass, and so do
  upstream's softplus cases on lavapipe, the new one with negative inputs included (13 of 13).
  b12683 lets the RPC server reuse one context for the tensors of every request (#32896) instead
  of creating one per request; `patches/0015` was refreshed for it (only the context of its
  constructor hunk moved), the wire format is unchanged, and the 52 RPC cases of the C++ suite pass
  (the loopback math, the stop, COMM_INIT with its peers, the requests the server refuses).
  b12684 has the WebUI's submit button follow the model picked in the chat form (#32920): a
  conversation whose model was gone kept it disabled. Only the WebUI changed; its unit tests pass
  (896), and the new form test fails against the previous hook and passes against this one.
  b12685 gives the WebUI's tool-call timer the font size of its title (#32922); the WebUI builds and
  embeds its 291 assets.
  b12686 lets the slot scheduler ask the host-memory prompt cache (`--cache-ram`) for every request
  (#28992). It asked only when the slot's state was worth saving, so a request that named an empty
  slot evaluated its whole prompt although the cache held its state, and a slot holding a shorter
  prefix was reused as it was. Two new C API cases hold both, red with the previous scheduler.
  b12687 changes only upstream's own CI.
  b12688 moves the WebUI's agentic loop into a library of its own, Llama Harness (`ui/lib/harness`,
  #32927), which the chat app compiles from source; `build-webui` and `webui-licenses.yml` check it
  out with the other two libraries (without it the build fails: "Could not load
  ../../lib/harness/src/index.ts"), and the license check reads its imports, of which it has none.
  The WebUI builds and embeds its 291 assets, its unit tests pass (929) and the license texts match.
  b12694 keeps the BPE merges as string views (#32859): the same tokens as before for Llama 3.2,
  Qwen3-TTS, SmolVLM and LFM3-Audio over 655 KB of mixed text, 15 to 33 % faster for three of them.
  b12696 and b12701 change Inkling 2's graph (the row clip as an L2 norm, #32940; the depth mix with
  the scores first, #32855): a generated Inkling 2 model (`write_tiny_inkling2_gguf`, new) answers
  with probabilities within 3.4e-5 of b12695's, and three new C API cases hold its hybrid memory
  (`-ub 1`, two slots at once, a restored slot). b12699 restores a prompt from the host-memory
  cache after clearing the idle slots when a unified KV cache had no room for it (#30997; new case
  `CApiPromptCache.AUnifiedCacheRestoresAPromptAfterClearingTheIdleSlots`, red before). b12700
  makes the WebUI a plain chat unless the server offers built-in tools or the MCP proxy
  (`--agent`, #32949), which an attached `NativeServer` does not. b12704 lets Vulkan's
  cooperative-matrix gated delta net replay a rejected draft (#32721; the 98 GATED_DELTA_NET cases
  pass on lavapipe). b12707 pauses the CPU threadpool after a graph split across several backends,
  so its workers stop spinning while a GPU or an RPC server finishes (#32378; without OpenMP, as
  every shipped build is). b12708 passes an MCP tool's image and audio parts on as data URIs (#32064;
  new case over a stand-in MCP server, red before). b12709 adds SVE dot products for Q5_0 and Q5_1
  (#30867) and b12711 repacks Q4_0 and Q8_0 on ARM cores without dotprod (#32142), both checked under
  qemu-aarch64 against the reference, the second through both paths of `patches/0022`, whose test now
  runs Q8_0 too. b12714 bumps the WebUI to 0.2.0, which can name its server in a `config.json`
  (#32945); the license texts were regenerated for the new lockfile and lost `rehype-highlight`,
  which the app has not imported since b12582. The other steps change backends this project builds
  but cannot run here (HIP, CUDA, Metal) or does not build (WebGPU, SpacemiT), the WebUI's styling,
  upstream's conversion script, CI or docs. b12720 adds DSpark drafting for Inkling 2 (#32218: the
  DFlash/DSpark draft reads the target's layer inputs and an RNN Markov head); the Inkling 2 model's
  probabilities are bitwise those of b12719. The generator writes an Inkling 2 DSpark draft in the
  converter's layout (`write_tiny_inkling2_dspark_gguf`: two decoder layers whose context K and V are
  each layer's own mix of the target's layer inputs, the RNN Markov head reading the same mix of the
  last committed token, no token embedding or head of its own) over an Inkling 2 target 160 wide (the
  head packs 130 values of every draw into a row of the hidden size). `CApiInkling2` holds that it
  drafts with `--spec-type draft-dspark`, `draft-dflash` and without a type and that the target then
  answers what it answers alone, with the plain Markov head too and on two slots at once; that a
  request sampled with `--spec-draft-sampling probabilistic` answers the same twice for one seed (red
  without upstream's reseed per request); and that a draft with `markov_ctx_norm` but no Markov
  context is refused by name. b12722 adds OpenCL cooperative-matrix MoE kernels for Adreno (#32971);
  the OpenCL module builds with and without the Adreno kernels. b12723 builds Inkling 2's graph with
  fewer ops (#32948: each depth block normalized once per graph, the stacks cached); the generated
  model's probabilities are bitwise those of b12722, and a stack with an unnormalized block moves
  them by 0.50. b12721 changes only upstream's own tests.
- **llama.cpp b12652** (from b12573, 79 upstream commits in twenty-three steps; master, pinned by commit
  before upstream tags it). b12574 slims the WebUI's design tokens and sets its text through type roles
  (#32615; only `ui/` changed, and the npm license texts still match the lockfile). The WebUI builds
  from CI's sparse checkout (`ui/apps/chat`, `ui/lib/ui`, `scripts`) with npm 11 and embeds 96 assets
  at every step. b12580 adds `--ui-mcp-proxy-allow-private-urls` (#32633): the MCP CORS proxy of
  `--ui-mcp-proxy` refuses local and private addresses, and with the option it reaches an MCP server
  on localhost or the LAN; `NativeServer` takes it as it forwards every argument
  (`NativeServerCors.TheMcpProxyReachesALocalAddressOnlyWithItsOption`: the route is 403 without the
  proxy, 400 "host is not a public address" without the option -- a local server behind it is never
  reached -- and the local server's answer with it; red at b12574, whose parser does not know the
  option). b12576 moves the Hadamard rotation of lightning-indexer keys into the model classes
  (#32653), b12577 loads `ffn_gate_up_exps.scale` for fused expert matrices and Inkling 2 passes its
  expert scales on (#32657), b12578 updates CUDA's `GATED_DELTA_NET` check (#32660), and b12579 focuses
  the WebUI's chat form when the user types with nothing focused (#32570). b12582 loads
  highlight.js's languages on demand, so the embedded WebUI carries 291 assets instead of 96
  (#32661; dist 8.1 MB instead of 7.6), b12584 passes `llama-tts`'s thread count to its projector
  (#32664, the gap `TextToSpeech` had too, see "Fixed"), b12585 publishes Llama UI under a second npm
  name (#32667) and b12586 searches message contents from the WebUI's search dialog (#32670). b12587
  gives the WebUI voice messages and dictation with live waveforms and transcripts (#32531, through
  the server's `/v1/audio/transcriptions` and `/v1/realtime`): the chat app compiles a new library,
  Llama Voice (`ui/lib/voice`), from source, so `build-webui` and `webui-licenses.yml` check it out too
  and the license check scans its imports (it has none; without the folder vite fails with "Could not
  load ../../lib/voice/src/index.ts"). The embedded WebUI keeps 291 assets (8.2 MB). b12588 prunes
  the rows without an output before Gemma 4's KV-shared layers in a batch of several sequences too
  (#32342; until then only in a context of one), slice by slice of the attention mask
  (`Gemma4.ThreeSequencesInOneBatchOf*`: three prompts of a generated Gemma 4 decoded as three
  sequences of one batch, with a split and a unified KV cache, get the logits each gets alone, 2.3e-5
  apart at most; red-checked against the patched tree, an output taken back by its place in the batch
  instead of in its slice is 2.45 apart and wrong mask rows 1.15 and 1.72;
  `CApiGemma4.ThreeSlotsAtOnceAnswerAsEachAlone` holds the same through the server, three requests at
  once on three slots with a batch of 8 tokens, red with the wrong mask rows). b12589 extends Vulkan's
  `COL2IM_1D` (#32673). b12590 gives Drama-3 voice cloning through Fish Audio S2's codec encoder
  (#32586): `TextToSpeech.supportsSpeakerReference()` is true for a Drama-3 pair whose projector
  carries the encoder, as for the other six pipelines that encode a clip
  (`TtsSpeakerReference.TheSevenPipelinesThatEncodeAClipCloneAVoice`). b12591 marks ggml's version for the next
  major bump and deprecates `ggml_ftype` (#32647; nothing here uses it). b12592 refuses spoken
  decision instructions on every model but lfm3-d1-omni with audio input (#32578): on another decision
  model they are an invalid request with that reason, where they failed as a server error ("Failed to
  load image or audio file") before
  (`CApiSystemOne.SpokenInstructionsAreRefusedByEveryModelButLfm3D1OmniWithAudioInput`, red against the
  old condition). b12593 changes upstream's Docker CI only. b12594 stages Llama Voice's sources for
  upstream's CMake and Docker UI builds too (#32680; `build-webui` builds with `BUILD_UI=OFF` and the
  prebuilt `dist`, so it changes nothing here), b12595 fixes a flaky story of the WebUI's tests
  (#32675; the WebUI still builds and embeds 291 assets, the npm license texts still match the
  lockfile), b12596 lets Metal fuse a norm chain in either operand of `MUL`/`ADD` (#32300), and
  b12597 streams only the parsed content of a transcription (#32571): the deltas of
  `/v1/audio/transcriptions` with `stream` are the transcript, as the final event's text is, and a
  reasoning part (Qwen3-ASR's "language ..." prefix) is not
  (`CApiAudio.AStreamedTranscriptionCarriesTheTranscriptAndNotTheReasoning`: the generator's audio
  projector on the decoder with a template that opens a thinking block and `--reasoning-budget 2`;
  red against b12596's partial result, whose deltas were the raw text: `e</think>=eeeeeeeeee` for the
  transcript `=eeeeeeeeee`). b12598 changes upstream's
  OpenVINO CI, b12599 tunes HIP's `MMVQ` for RDNA1 (#32389), and b12600 adds Inkling 2 Mini, the
  looped variant of Inkling 2 (#32694, architecture `inkling2_loop`). b12601 documents the OpenVINO
  backend and fixes the SYCL docs (#30967), and b12602 runs SYCL's grouped XMX GEMM without staging
  through shared local memory (#31428; the SYCL module is built in CI only). b12603 scores only the
  k-pools of the ubatch's sequences in QSA (#32519, `qwen4exp`'s sparse attention; no generator
  here, upstream's architecture test covers it), b12604 refuses a grammar repetition whose maximum is
  below its minimum (#32551): `"a"{3,2}` is an invalid request with the parser's reason "incorrect
  number of repetitions", where the number of optional repetitions wrapped around and the parser
  added rules until the memory ran out
  (`CApi.AGrammarWhoseRepetitionEndsBeforeItBeginsIsRefusedWithItsReason`: refused on every request
  path, the reason on stderr, `{2,3}` still constrains the answer; red against b12603 under a 4 GB
  address-space limit, each parse a `std::bad_alloc` after 10 s), and b12605 changes upstream's server
  CI. b12606 always uses the fused lightning indexer and drops its switch (#32650; DeepSeek V3.2/V4,
  GLM-DSA, Kimi K3.1 and the other sparse-attention models; nothing here named it), b12607 and b12608
  are ppc64le CI and tinyBLAS (#32659), b12609 fixes a load race in zDNN (#32279), b12610 adds bound
  checks to hrm_text's cycle counts (#32720; with the slot count equal to the block count they cannot
  be exceeded, so `CApiHrm` sees the same refusals), b12611 shares Inkling 2 Mini's loop slots after
  the scale pass (#32704), b12612 and b12613 tune Vulkan for RDNA4 and work around an AMD Windows
  driver in flash attention (#31804, #32466), b12614 makes CUDA's fastdiv abort instead of shifting by
  32 (#32698), b12615 fuses `ADD`/`RMS_NORM`/`MUL` in SYCL (#31753), and b12616 opens the WebUI's
  context gauge as a popover (#32685; 291 assets, the license texts unchanged). b12617 and b12618 give
  SYCL a column-blocked `GATED_DELTA_NET` kernel and an IQ4_NL/IQ4_XS weight reorder (#32456, #31998;
  built by the CI SYCL jobs only). b12619 adds Kyutai's Hibiki, full-duplex speech translation over a
  Moshi backbone (#32491, architecture `moshi`, `MTMD_GEN_AUDIO_TYPE_MOSHI`): the model speaks while it
  listens, on the embedded server's `/v1/realtime` (`mtmd_helper_cap::audio_duplex`); its pipeline
  refuses a text prompt and a speaker reference, so `TextToSpeech` cannot drive it (README). The same
  commit moves Pocket TTS's Mimi decoder into a shared SEANet module and changes the Qwen3-TTS pipeline;
  the generated Pocket TTS and Qwen3-TTS pairs (`CApiPocketTts`, `CApiQwen3Tts*`) keep every exact
  length and the LFM3 realtime cases pass. No generator for Hibiki yet (TODO.md). b12620 improves the
  memory access of the CPU's `mul_mat` chunks (#30846), b12621 bounds SYCL's `CONV_TRANSPOSE_1D` input
  (#31109), and b12622 applies a weight's `.scale` tensor wherever its matrix is multiplied (#32669;
  `build_lora_mm` / `build_lora_mm_id` look it up by name): ZAYA1, whose graph passed no expert scale
  on although its `ffn_gate_up_exps.scale` has loaded since b12577, now computes its experts scaled
  (`CApiWeightScales.Zaya1ScalesItsExperts`: the generator's ZAYA1 with scales answers what the same
  model with folded weights answers; red at b12619, where it answered like the unscaled model).
  b12623 merges Parakeet's relative-position views (#32722), b12624 makes `reasoning_effort: none` a
  level of its own (#32763): a template that renders it lists it in `getReasoningEffortLevels()` and is
  rendered with it, one that raises on it does not list it and the request goes on without the level
  (`CApiTemplate.AReasoningEffortOfNoneReachesATemplateThatRendersIt`, red against b12623's probe).
  b12625 fixes `no_realloc` for two decision models (#32754), b12626 and b12628 fix Vulkan's memset of
  unaligned ranges and `SCALE` of a non-contiguous source (#32725, #32735), and b12627 fits the
  server's non-causal batches into one ubatch (#32713) -- which `patches/0036` already does for
  every caller (a non-causal context's batch is its ubatch), so it stays. b12629 adds cooperative-matrix
  GEMM kernels for the Adreno 850 to the OpenCL backend (#32686; Q4_0, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K,
  seven kernels more in the embedded set the Android and Windows OpenCL modules carry; built here as CI's
  Android job configures it, module-only with the Adreno kernels embedded, all seven are in
  `libggml-opencl.so`), and b12630 and
  b12631 move WebGPU to a recent Dawn (#32779, #32782; no WebGPU module is built here). b12632 to
  b12636: a HIP fix for NVFP4 scales on CDNA3 (#32790), a Vulkan/WebGPU clear on non-UMA devices
  (#32727), a lazy grammar for tool calls a template writes as bare JSON without a start marker (#32497:
  Llama 3.x under `tool_choice` `auto` had no grammar at all; `LazyToolGrammar` holds it, red before it),
  the backward pass of `SIGMOID` (#32126, `GGML_OP_SIGMOID_BACK` appended after the last op,
  so the op numbers stay and the RPC protocol only moves to 10.0.2), and the GGUF reader keeping a
  tensor or value type read from the file an integer until it is range-checked (#32641; a type id outside
  its enum fails the load by name and the process goes on, which a new C API case holds). All patches
  apply unchanged up to there. b12637 lets a single-model server serve `GET /models/sse` (#32398): it
  starts listening before it downloads and loads its model, answers `/health` with 503 meanwhile, and
  streams the download's progress, the load and the loaded model (the last event replayed to a client
  that connects later, `unloaded` with the exit code when the download or the load fails). That holds
  for `NativeServer` with its own model; attach mode, whose model is loaded already, does not serve the
  route. `patches/0006` was refreshed for it (the instance's shutdown handler also ends the SSE
  clients), and two C API cases follow a held download from its first half to the loaded model and a
  load that fails to its end. b12638 parses chat answers by token (#29307): the chat templates of a
  model know its control and user-defined tokens, and the formats built on them (Qwen3-Coder, Qwen3.5,
  Nemotron Nano 3, gpt-oss, Gemma 4, Muse Glimmer and others) end a reasoning block or open a tool call
  only at the token itself, while the same characters written out stay text. GBNF token rules take
  sets and ranges of ids (`<[1000,1005-1010]>`, negated `!<[...]>`), and a token a token rule names is
  no longer matched by a character rule. Three C API cases hold it, the first two red at b12637: a grammar
  of token sets and ranges and one whose `[a-c]` no longer takes the token it names elsewhere (`bbb`
  before); a Qwen3-Coder-style template whose reasoning ends at the token `</think>` but not at the same
  characters spelled out; and a tool call of that format opened at the token `<tool_call>` and parsed
  into the call. All patches apply unchanged. b12639 changes a skill document only; b12640 pages the
  built-in `grep_search` tool of a full server (`NativeServer` with `--tools`, `POST /tools`, #32792): an
  `offset` skips that many matching lines, the files of a directory are searched in the order of their
  paths, and a full page of 100 matches ends with the offset to continue at instead of "limit reached". A
  C API case pages 150 matches over two files (red against b12639's tool, which ignored the offset).
  b12641 gives Inkling 2's pre-tokenizer (`inkling2`) `ignore_merges`, as its `tokenizer.json` says
  (#32799): a pre-tokenized word that is a token of the vocabulary is taken whole, whether or not a
  merge builds it, where it was spelled out from the merges before. A C API case tokenizes with a
  vocabulary whose words no merge builds (red at b12640), next to `gpt-4o`, the same regex without the
  flag. b12642 copies every expert of a host weight to the device for Inkling 2 Mini (`inkling2_loop`,
  #32807): its looped layers share one weight, and with `--n-cpu-moe` a later pass could pick experts
  the first pass had not copied. That path needs a GPU backend that runs the expert products of host
  weights, which no CI job has (the RPC backend offloads no op), so nothing here tests it.
  b12643 counts the audio embeddings of the Qwen3-Omni / Qwen3-ASR encoder (`qwen3a`) from the frames
  a clip has (#32697): 13 for every 100-frame chunk and, for a shorter last chunk, its frames halved
  three times, where the last chunk was padded to 100 frames and counted 13; and a clip is n / 160
  frames, one fewer than before (the last STFT frame is dropped, as WhisperFeatureExtractor does), so
  0.25 s of audio is 4 embeddings instead of 13 and 1 s 13 instead of 26. A C API case over a new
  generated `qwen3a` projector counts the embeddings of clips from 1 to 850 frames (red at b12642).
  b12644 rewrites the FFT of mtmd's audio code with iterative radix-2 stages (#32815), keeping the
  order of the operations: measured with every generated pipeline whose audio goes through it
  (ZONOS3, tiny-voca, LFM3-Audio, Qwen3-TTS cloning a voice, the Ultravox, qwen3a and lfm3a encoders),
  the WAV of every synthesis and the probabilities of every heard clip are bit for bit those of b12643.
  b12645 gives LFM2.5-VL's template LFM2.5's parser (#32843): its tool list follows `List of tools: `
  without a `[`, which the detection looked for, so the template got the generic parser and an answer
  with a call such as `[toggle(enabled=True)]` failed its parse; now the call is read and its Python
  literals (`True`, `None`) become JSON (`Lfm25VlToolCalls`, red at b12644). b12646 gives
  `ggml_backend_tensor_memset` a fallback for a buffer without a memset of its own (#32574), which the
  KV cache and the recurrent state now clear through, and the RPC server no longer refuses such a
  buffer; every buffer the CI jobs use (CPU, RPC over the CPU) has its own. b12650 takes an Inkling
  tool call's name from its JSON (#32833): a call written without the name before
  `<|content_invoke_tool_json|>`, with another name there, of a tool that was not offered or with
  spaces in its JSON is read as a call, and the grammar of `tool_choice` `auto` lets the text through
  until the tool token and constrains the call after it, where a lazy grammar waited for a header
  followed by a name (`InklingToolCalls` over Inkling 2 Small's template, three cases red at b12644).
  b12652 gives the WebUI a button that cancels a model's load (#32225; only `ui/` changed, and the npm
  license texts still match the lockfile; it builds with npm 11 and embeds 291 assets): it posts
  `/models/unload` while the model is loading. A C API case holds the router's side in the embedded
  server: with a worker that never comes up (`jllama_server_set_worker_command`), the unload kills it
  within 5 s instead of the 10 s stop timeout of a running worker, `/models/sse` reports the model
  unloaded, and a second load starts a new worker, which the server's stop ends too (POSIX; red with
  the router's force-kill of a loading worker removed).
- **llama.cpp b12521** (from b12515, 6 upstream commits; master, pinned by commit before upstream
  tags it). The ZAYA1 architecture (Zyphra's 8B, #32071: CCA attention with a recurrent
  convolution state and a delayed value head, a top-1 router that can skip the experts), the CPU's
  `GET_ROWS` on all threads (#32514), and the WebUI's `@ggml-org/llama-brand` from npm instead of a
  GitHub commit (#32544; declared `CC-BY-NC-4.0 AND MIT AND OFL-1.1`). The WebUI license list now
  takes the license files below a package's root when its license joins several with AND, so
  llama-brand's CSS (MIT, `css/LICENSE`) and fonts (OFL-1.1, `fonts/OFL.txt`) carry their texts;
  `LICENSES/OFL-1.1.txt` and the REUSE annotation follow. New: `CApiZaya1` (a random ZAYA1 answers,
  restores a slot, gives the same answer with the prompt in one batch and one token at a time and in
  two slots at once as in each alone -- the last two red with the delayed value head dropped -- and
  keeps the router and the grouped convolution in F32 when quantized) and `CApiThreads` (the
  embedding lookup of a 2100-token prompt gives the same answer on one and four threads; red with a
  broken row split).
- **A batch of one token, more slots than batch tokens, and a draft model next to a small batch
  work.** Three places in llama.cpp ended the process -- the JVM -- for a small batch, and the
  engine refused a `--batch-size` below 2 to avoid the first. `patches/0032`: the server's load
  evaluates two tokens in one batch to probe the memory (`common_context_can_seq_rm`) and the warmup
  up to `--batch-size` tokens; both take the context's batch now, so `setBatchSize(1)`,
  `setCtxSize(1)` (a causal context's batch is at most its size) and `--embedding` with
  `--ubatch-size 1` load and answer. `patches/0034`: a context with more sequences than its batch
  holds tokens -- `setParallel(4)` on a batch of 2, or a `NativeServer`'s four default slots on a
  batch of 1 -- asserted while it was created (`n_outputs_max`). `patches/0033`: a slot drafts at
  most its share of the server's batch; `-b 3` next to a draft model (whose default draft is three
  tokens) aborted at the first generation step, and the old refusal let it through. Each such model
  answers exactly what a model with a large batch answers in ubatches of one token. Only a batch of
  no tokens is refused now ("--batch-size must be at least 1"), and a negative `--ubatch-size`,
  which an embedding context would take for its batch. A `NativeServer` parses its argv
  with llama.cpp's own parser before its worker starts, so the check reads every spelling and the
  environment, and an argv the parser refuses fails `NativeServer`'s start itself (`CApiBatchSize`:
  `-b 1`, `-c 1`, `--embedding -ub 1`, two and four slots on a batch of one and two tokens, `-b 3`
  next to a draft model and the server's start with `-b 1` each abort without their patch;
  `SmallBatchIntegrationTest` over JNI; `LoadRefusalTest`).
- **llama.cpp b12515** (from b12506, 9 upstream commits; master, pinned by commit before upstream
  tags it). A `/v1/realtime` session switched to the type `transcription` takes its instruction the way
  `/v1/audio/transcriptions` does (#32507): `session.audio.input.transcription.prompt` goes in before
  the audio (after it for a model whose preset puts the audio first), the language is named when the
  preset does not, and `session.updated` reports the prompt; before, the prompt was not read. (The
  slot's own live transcription, `?intent=transcription` on a model with an `asr` template, is
  unchanged.) Also
  CUDA fuses `NORM` + `MUL` (+ `ADD`) (#32454), `LLAMA_MOE_RANDOM_ROUTING=1` picks random experts
  for benchmarks (#29539; the answers are not valid), and tokenizer refactors (#30962, #31070). The
  WebUI's `package.json` became a publishable npm package (`npx @ggml-org/llama-chat`, #32524); the
  embedded build is unchanged, its license list is regenerated for the lockfile.
- **llama.cpp b12506** (from b12504, 2 upstream commits): bf16 for more operators (#32202) -- on the
  CPU `scale`, `clamp`, `leaky_relu`, `swiglu_oai`, `swiglu_clamp`, `tri` and `diag`, on Vulkan the
  unary and binary operators and `rms_norm` -- and follow-ups to the WebUI Storybook (#32523). No API
  change.
- **llama.cpp b12504** (from b12499, 5 upstream commits): CUDA kernel tuning (conv2d, MMQ for MoE on
  V100, Pascal DP4A), the OpenVINO backend's larger op set and NPU/GPU passes (#32172), and a
  Storybook for the WebUI's component library (#32485). No API change.
- **A model closes the log file its load opened.** `--log-file` (`ModelParameters.setLogFile`, the
  variable `LLAMA_ARG_LOG_FILE`) sets the file of llama.cpp's process-wide log, and nothing closed it:
  every later model of the JVM kept writing into it, and Windows could not delete it while the JVM
  ran. Freeing the model whose load opened the current file (`LlamaModel.close()`,
  `jllama_model_free`) now closes it, after the model's teardown, a failed load closes it at once,
  and a later model with a log file of its own takes it over. The option is taken out of the argv
  (both spellings, `--log-file` and `--log_file`) and the file opened after the parse accepted the
  rest, so a refused load opens nothing and closes nobody else's file; every such change of the log
  is serialised with `setLogger`, as two of them interleaved could end the process. A `NativeServer`
  does the same after its argv was accepted; with `LLAMA_ARG_LOG_FILE` also set, its `--log-file` is
  applied after the variable, as upstream orders them, and the embedded server no longer flushes the
  log on its own when it returns (`patches/0006`). `--log-file f --log-disable` keeps the log
  disabled (`CApiLogFile`).
- **llama.cpp b12499** (from b12497, 2 upstream commits). The host-memory prompt cache records the
  LoRA config of every state (#32434) and loads only the states of the adapters a request runs with:
  it no longer serves a state computed under other scales after `setLoraAdapters`, the gap the
  Javadoc named. A recurrent or hybrid model reuses its context checkpoints by the position of its
  state, not by a sliding window (#32434). `patches/0021` now labels a restored slot with the LoRA
  scales its file was saved with and applies them to the adapters loaded at the restore -- also
  after the model slept and loaded them again; without it a slot file restored on a server started
  with `--lora` was cleared again at its first request, and a state saved under other scales than
  the current ones must not be reused (`LoraCacheFreshSlot`, `LoraCacheSleep`; the file carries the
  config since, see "Fixed"). Also Vulkan `rms_norm` on Qualcomm (#30824).
- **llama.cpp b12497** (from b12496, 1 upstream commit: tiny-voca TTS, #32427). The `tts`
  template's new `tts_g2p()` asks the projector's letter-to-sound model for the pronunciation of a
  word; the engine hands it `mtmd_gen_audio_g2p`, as `/tts` and `llama-tts` do, so a tiny-voca pair
  speaks words its lexicon lacks. A projector without one answers none. No tiny-voca pair in CI.
- **llama.cpp b12496** (from b12494, 2 upstream commits): stream-K matrix multiplication for the
  HIP module on AMD GCN GPUs (#30022), and the Llama UI library at 0.4.0 (#32480, the version only:
  the embedded WebUI and its license list are unchanged).
- **llama.cpp b12494** (from b12493, 1 upstream commit: Kokoro TTS, #32413). `/tts` takes
  `raw_prompt`, which speaks the text as the backbone's prompt without the model's `tts` template; it
  reaches the library as `SpeechParameters.rawPrompt`, `jllama_tts_options.raw_prompt` (the struct
  grows from 80 to 88 bytes, a caller of the older header keeps working) and `SpeechOptions` on the
  Java server's `/tts`. Kokoro itself is a new pipeline the engine runs through the same calls;
  there is no Kokoro pair in CI.
- **llama.cpp b12493** (from b12490, 3 upstream commits; pinned by commit, upstream has not tagged
  the number yet). Qwen3-TTS clones a voice more closely from the transcript of the speaker reference
  (#32438, its "ICL" mode): `SpeechParameters.speakerReferenceText` / `jllama_tts_options` /
  `/tts`'s `speaker_ref_text` reach it unchanged. It needs a clip of 30 s or less and an mmproj
  converted with the reference encoder; an older one, such as CI's, clones from the speaker embedding
  as before. Also OpenCL and CUDA kernel work. The C++ suite now checks that the per-tensor weight
  scales of NVFP4 and FP8 checkpoints are applied, on a dense, a mixture-of-experts, a recurrent and a
  Qwen3-Next model (whose delta net ignored the scale of its output projection before #32393).
  `AudioInputIntegrationTest` runs in CI now, on Ultravox v0.5 over Llama-3.2-1B (`models.csv` feature
  `audio`, 2.2 GB); it skipped itself everywhere before, for want of an audio model in the set. It
  covers the typed and streamed chat, the raw prompt object, a 35 s clip as two Whisper chunks,
  determinism, and an image refused by the audio-only projector. Comparing the real pair with the C++
  suite's generated projector found an upstream defect: llama.cpp drops the last 80 ms of every 30 s
  chunk of Ultravox v0.5, and aborts the process for an Ultravox projector whose stack stride is a
  power of two (fixed since by `patches/0063`); the C++ suite pins both. The speech contract's delivery case speaks a longer
  sentence: ZONOS3 ends "Hello." within its codebook delay at a faster speed, which gave silence.
- **llama.cpp b12490** (from b12480, 10 upstream commits; pinned by commit, upstream has not tagged
  the number yet). A grammar or JSON schema next to `ignore_eos` is refused now (#32377): a request
  throws `InvalidRequestException` (`400` on the HTTP routes) where the sampler used to crash, and a
  model loaded with `--ignore-eos` and `--grammar` / `--json-schema` fails to load. The C++ suite holds
  both, and several upstream changes of the last bumps that had no test here: the empty stop string,
  `allOf` over numbers in a JSON schema, the Jinja of b12431, media URLs on private addresses (refused
  without `--media-allow-private-urls`), every load mode reading the same weights, a 30 s audio clip as
  one chunk, the TTS template's normalizer, control characters in a pythonic tool argument (LFM2;
  escaped into valid JSON since #31937) and a `--tensor-split` / `--fit-target` value for every device
  (#31435). Also CUDA, Vulkan and PLaMo tokenizer speedups.
- **llama.cpp b12480** (from b12463, 17 upstream commits; pinned by commit, upstream has not tagged
  the number yet). The WebUI moves to SvelteKit 3 and its built-in service worker (#32463) and compiles
  the sources of Llama UI, upstream's new design system in `ui/lib/ui` (#32468): `build-webui` and the
  license check now check out that folder too, and the license texts of the WebUI's npm packages
  (`llama/legal/natives/webui-npm/`) are generated anew, over the imports of the library's sources as
  well (357 packages). Minimax-Music3 sings (#32435), and a TTS template can read a model's
  pronunciation dictionaries (`tts_dict`, #32397, Kokoro); both reach `TextToSpeech` through upstream's
  helper without a change here. The C++ suite's GGUF generator now writes a random MiniMax Music 3 pair
  (`CApiMusic3`: a stereo song at 44.1 kHz, classifier-free guidance and the flow-matching steps
  changing it, a long song decoded in two windows), and a ZONOS3 with a `tts` template and dictionaries
  (`CApiTtsDict`: a word of the dictionary spoken as its entry, a malformed dictionary ignored); further
  cases hold the saturating integer conversion of the Jinja templates and the `service-worker.js` route
  of the embedded server without the UI. Not tested with real weights (no such pair in `models.csv`). Also the
  output projection scale of Qwen3-Next (#32393) and CUDA, Vulkan, SYCL, OpenCL, Metal and WebGPU
  kernel fixes.
- **llama.cpp b12463** (from b12453, 10 upstream commits; pinned by commit, upstream has not tagged
  the number yet). YuE2-3B sings lyrics (#32369), in **stereo**: the speech engine reads the channel
  count of the model and writes the interleaved samples into a WAV header that says so (until now every
  WAV was written as mono, which would have played a stereo song at half its length), and the `pcm`
  answers of the speech routes name `channels=2`. Its two options go through every layer:
  `SpeechParameters.cfgScale` / `flowSteps`, the C API's `jllama_tts_options.cfg_scale` /
  `flow_steps` (the struct grows from 72 to 80 bytes; an older caller keeps working) and `/tts`'s
  `cfg_scale` / `flow_steps`; 0 leaves both to the model, and every other model refuses another value
  with an `InvalidRequestException` naming them. A frame cap of 0 or less is now the model's own (512
  for most, none for YuE2, which stops by itself), and `/tts` without `n_predict` passes 0 as upstream
  does; the Java `SpeechParameters` default stays 512. A context too small for a model's audio pipeline
  is refused with a message saying so (#32369). Muse Glimmer's vision embeddings are in the right order
  (#32433). Also the Inkling chat parser (#32381) and OpenCL kernel
  fixes.
- **llama.cpp b12453** (from b12445, 8 upstream commits; pinned by commit, upstream has not tagged
  the number yet). Fish Audio S2 speaks (#32330): `SpeechParameters.speakerReferenceText`, the C
  API's `jllama_tts_options.speaker_reference_text` (the struct grows from 64 to 72 bytes; a caller
  of the older header keeps working, the library reads only the bytes it declares) and `/tts`'s
  `speaker_ref_text` carry the transcript of the speaker reference, which Fish S2 puts into its
  prompt and the other models ignore. `--tensor-split` and `--fit-target` take as many values as
  there are devices (#31435; one fewer before). The WebUI moved to `ui/apps/chat` and is called
  Llama Chat (#32032): `build-webui` and the license check read it from there, the bundle is
  unchanged. Upstream deprecated the old batch API (#32306); the importance-matrix collection and
  the Kolibri-1 test decode through `llama_batch_ext` / `llama_process` now. The speech engine hands the speech helper the context's own batch size: from b12453 the helper refuses a larger one, which failed every synthesis ("prompt processing failed") with the 2048 the engine asked for and the 512 the context has.
- **llama.cpp b12445** (from b12431, 14 upstream commits; pinned by commit, upstream has not tagged
  the number yet). What reaches a user of this library: a chat template may render JSON with
  `tojson(sort_keys=true)` (#32366; before it threw "not implemented", which failed the load of a
  model whose template does that); removing a sequence from the KV cache no longer scans every cell
  (#32380); a CUDA `MUL_MAT_ID` with an odd number of weight columns no longer aborts on AMD (#32385);
  the Vulkan radix top-k picks ties deterministically (#31931), the Vulkan flash attention no longer
  overflows its shared memory on NVIDIA in fp32 (#32244) and Vulkan conv3d splits K (#29929); the
  gated-delta-net MMA kernel runs on AMD CDNA (#31327).
- **llama.cpp b12431** (from b12416, 15 upstream commits; pinned by commit, which upstream has
  tagged b12431). What reaches a user of this library: a `reasoning_effort` the chat template raises
  on (e.g. `max` on Qwen3.8) is an `InvalidRequestException` naming the levels the template supports
  (#32332; before it failed inside the template render); an empty stop string is ignored (#32093);
  the TTS routes of `NativeServer` take `speed` and `loudness` for models that support them, and
  Zonos3 is a new TTS model (#32020); higgs v3 STT and VibeVoice-ASR for audio input (#32329);
  MiniMax-M3.1 (#32301); four more Jinja features (#32352); an x86 VNNI Q2_0 dot product (#26348).
- **llama.cpp b12416** (from b12408, 8 upstream commits; pinned by commit, two past upstream's tag
  b12414). What reaches a user of this library: the Anthropic Messages route of `OpenAiCompatServer`
  maps `output_config.effort` to `reasoning_effort`, as upstream does since #32321 (llama.cpp's own route
  in `NativeServer` has it from upstream); a slot's cache is cleared when the server's LoRA adapters
  change also upstream now (#30367), which this library did through `patches/0021` already; slot
  selection moved into upstream's `server_slot_sched` (#32154) without a change in behaviour; Inkling 2's
  image tokens are placed correctly in its chat template (#32294); stb_image synced (#32305).
- **llama.cpp b12408** (from b12387, 21 upstream commits; pinned by commit, one past upstream's tag
  b12407). No header this library includes changed, and every patch applies unchanged. What reaches a
  user of this library: a `grammar_triggers` entry of an unknown `type` used to end the process (an
  assertion in `common_sampler_init()`, upstream #31478) and is an `InvalidRequestException`
  (`JLLAMA_STATUS_INVALID_REQUEST`) now; a streamed HTTP response no longer closes the connection
  behind it (#30492); Inkling 2 (text and vision, #32217) loads; tool calls inside a reasoning block
  are parsed for Gemma 4 and Ministral 3 (#32232, #32271); more Q0 kernels for s390x (#32203), and
  Vulkan, CUDA, OpenCL and SYCL speed-ups.
- **llama.cpp b12387** (from b12316, 71 upstream commits; pinned by commit, upstream has not tagged
  the number yet). Upstream calls this state llama.cpp and ggml 1.0.0 and pruned its public headers
  for it. What reaches a user of this library:
  - **RPC protocol 10.** A `--rpc` client and an `RpcServer` must be of the same llama.cpp again: a
    jar before this bump and one after it refuse each other at the handshake.
  - **`--cors-origins localhost` serves the server's own origin only** (`NativeServer`, and
    `OpenAiCompatServer`'s `corsAllowOrigin("localhost")`, which follows it). A page on another port
    of the machine was served until now and is answered `403`; name it in a list
    (`http://localhost:5173`).
  - **Media URLs are fetched from public addresses only** (upstream #32115, against server-side
    request forgery): an `image_url` or audio URL naming a local or private address is refused.
    `ModelParameters.allowPrivateMediaUrls()` (`--media-allow-private-urls`) allows them again.
  - **`ModelParameters.allowUnauthenticatedTools()`** (`--allow-unauthenticated-tools`), for the
    embedded server's rule below.
  - **Removed: `ModelParameters.setDefragThold(float)`**, with upstream's `--defrag-thold`. The
    option had been without effect for a long time; a model loaded with it fails to load now.
  - **`SpecType.DRAFT_DFLASH2` and `SpecType.DRAFT_LILICORR`**, upstream's two new speculative
    decoding types, both variants of DFlash drafting (#32016).
  - **A model with `--sleep-idle-seconds` kept sleeping** -- which took a change here: upstream
    (#32133) now counts whoever wakes the server and does not let it sleep while the count is
    positive. Without the engine giving its wake back, such a model stayed loaded for good after
    its first call.
  - **The embedded server** asks for an API key (or `--allow-unauthenticated-tools`) before it
    offers its built-in tools or MCP on an address that is not loopback, and a model worker of
    router mode refuses a browser's request that does not come through the router.
  - **`libllama` lost the functions upstream had marked deprecated** (`llama_load_model_from_file`,
    `llama_new_context_with_model`, `llama_free_model`, the `llama_token_*` family, the session
    file and `llama_copy_state_data` functions, ...). This library uses none; a C program linked
    against the `libllama` of a library jar has to move to their successors.
  - Backends: CUDA kernels compiled for GB300 (`103-real` joins the architecture list of both CUDA
    jobs), faster MMQ for few rows; Vulkan flash attention for Intel GPUs; an ARM NEON 4x4 tile in
    `sgemm`; a Metal offset fix in `mul_mv`. Chat: Gemma 4 parsing reworked, a faster Jinja render,
    left-factored grammars.
  Patches `0003` and `0015` refreshed (context only), the other 18 unchanged. The WebUI's
  `llama-brand` dependency is resolved from GitHub's archive of a commit now, which the license
  generator reads. C++ suite: 749 tests, 793 cases (`CApiSleep`, `CApiVideo` and `CApiVideoDecoder` are new).
- **llama.cpp b12316** (from b12309, 7 upstream commits; pinned by commit): the embedded WebUI takes
  its logo and favicons from upstream's `llama-brand` package (CC BY-NC 4.0 with a `BRAND-USAGE.md`
  that permits redistribution with software, commercial included; both texts are in the natives
  jars' license file, `llama-brand` is named in `NOTICE.md`), keeps downloads listed during a search
  and reports a paused download as stopped, not failed; the OpenCL module gains a decomposed flash
  attention for Adreno (five new kernels), the CUDA module skips empty MoE tiles. Patch `0006`
  refreshed (upstream includes `<mutex>` itself now). The WebUI license generator reads a
  dependency npm resolved from a GitHub commit.
- **llama.cpp b12309** (from b12292, 17 upstream commits; pinned by commit, upstream has not tagged
  the number yet): flash attention on the CPU sums an F16 V cache in F32 (no more inf/NaN on a long
  context), a `tts` template can normalize its text itself (`tts_norm_scan`, `tts_norm_sub`), Jinja
  templates may chain comparisons and unpack arguments, and the embedded server's `--cors-origins`
  refuses a foreign `Host` or `Origin` on a loopback connection with `403` (the default `*` is
  unchanged). cpp-httplib 0.66.0. No patch changed. New in the C++ suite: `NativeServerCors` (the
  embedded server with and without the option) and a chat template with a chained comparison and
  unpacked arguments (736 tests, 780 cases).
- **llama.cpp b12292** (from b12289, 3 upstream commits, all in the Vulkan and WebGPU backends and
  upstream's tests): the Vulkan module converts a quantized KV cache to F16 for flash attention on
  devices with `VK_NV_cooperative_matrix2` too, once the cache holds 4096 positions and the batch
  is large enough to pay for it, and passes a buffer for the vendor binary when it reads device
  fault information. No patch and no API changed.
- **llama.cpp b12289** (from b12283, 6 upstream commits, all in the CUDA module, upstream's tests
  and the WebUI): the 8-bit float KV cache (`CacheType.F8_E4M3`) on CUDA, flash attention for head
  sizes 40 and 72 and for 256/256 on sm70, MMVF for BF16 matrices of few rows. The CUDA module links
  `cublasLt` itself now (`cublasLt64_13.dll` / `libcublasLt.so.13`, part of the CUDA 13 runtime the
  module already needed). No patch and no API changed. New in the C++ suite: the generator writes KV
  cache scales, and `CApiFp8Cache` runs the 8-bit float cache on such a model (732 tests, 776 cases).
- **llama.cpp b12283** (from b12242, 41 upstream commits): an 8-bit float KV cache
  (`CacheType.F8_E4M3`, `--cache-type-k` / `-v f8_e4m3`, #28392), a default language and voice for
  the server's speech and realtime routes (`ModelParameters.setTtsLanguage` / `setTtsVoice`,
  `--tts-lang` / `--tts-voice`, #31982), the voice and language of a realtime session's spoken
  answer in `session.update`, Kimi K3.1 vision, a device-side MoE scheduler in the SYCL module.
  Upstream took the client half of patch `0015` (#30415: an unreachable RPC server is an error, not
  an abort), which shrinks to the stoppable server and the re-check of a cached registration. The
  SYCL modules are built with oneAPI 2026.2, oneDNN 2026.1 and Level Zero 1.34.0, as upstream's.
  The WebUI gained a CodeMirror editor (22 npm packages, all MIT; the license texts are regenerated).
- **Windows: `--log-file` and the quantizer's output under a non-ASCII path.** Both went through a
  narrow open in llama.cpp (`fopen` in `common/log.cpp`, `std::ofstream` in `src/llama-quant.cpp`),
  which inside `java.exe` reads the path in the active code page: the file landed under a mangled
  name or the call failed. Patches `0027` and `0028` open them as UTF-8, and `0029` a `file://`
  media URL below a `--media-path` outside ASCII. `0030` reads an option's environment variable
  (`LLAMA_ARG_SLOT_SAVE_PATH`, ...) as UTF-8 too: in the ANSI code page a path outside ASCII in it
  failed the model load, whatever the arguments said. Of the Windows paths only the download target
  (`--model-url` / `-hf` with `-m`, `LLAMA_CACHE`) still has to be ASCII.
- **The standalone `OpenAiCompatServer` speaks.** `--tts-model <gguf> --tts-mmproj <gguf>` load a
  speech model next to the model, and `POST /v1/audio/speech` and `POST /tts` are served; without
  them both answer `501` as before. `--tts-lang` / `--tts-voice` are the defaults of a request
  that names none. `OpenAiCompatServerSpeechLauncherIntegrationTest` starts `main` with CI's draft
  model and tiny-voca pair in a child JVM and asks it to speak.
- **llama.cpp b12242** (from b12233, 9 upstream commits): `NativeServer` serves OpenAI's
  `POST /v1/audio/speech` over a model that generates audio; Gemma 4 audio input as a stream;
  `text.format.json_schema` on the upstream `/v1/responses`; a request with `response_format` and
  `tools` constrains the whole answer. No patch and no source of this project changed.
- **llama.cpp b12233** (from b12217, 16 upstream commits): extra GGUF shards for a model
  (`--shard`, #31185), an unbuffered model load on Windows (#26014), a temperature for the audio
  frames of Pocket TTS (#31655), `response_format` with an unnested `json_schema` (#28697). No
  source change here.
- **llama.cpp b12217** (from b12216, one upstream commit): **RPC protocol 9** (#29413, faster model
  loading over RPC: the client sends a tensor's hash first when the server caches tensors). A
  server and a client of different protocol versions refuse each other, so `RpcServer` and a
  `--rpc` client must run the same version of this library. Patch `0015` refreshed.
- **llama.cpp b12216** (from b12079, 137 upstream commits, the last before the RPC patch needs work
  again): llama.cpp 0.9.0 and ggml 0.29.0; Chatterbox and Drama-3 text to speech, Nemotron 3.5
  Transcribe, MageVL-Cowork (#30993, #31613, #31471, #31819); Metis-1.6, xing4_0, Ripple and
  Kimi-K3.1-Pro (#31134, #31589, #31692, #31779); a hybrid MoE expert cache that can compute misses
  on the CPU (#31233, #30966); reference-counted prompt checkpoints in the server (#30137); the
  Hugging Face token is sent to `huggingface.co` hosts only (#31730); cpp-httplib 0.65.0 and
  BoringSSL 0.20261105.0. No source change here. **On Windows**, upstream now reads its secondary
  paths in the process's active code page, which inside `java.exe` is not UTF-8. Measured since:
  the slot directory and slot files are fixed by patches `0024` and `0025`, and `--log-file`, the
  quantizer's output and a `file://` media URL by `0027` to `0029`; a download target still needs
  an ASCII path there (README, TODO.md).
  The model path itself is unaffected.
- **llama.cpp b12079** (from b12078, one upstream commit): the RPC server's COMM_INIT connects
  more than two ranks and can hand the collective to a backend communicator (CUDA with NCCL,
  #28967). Patch `0015` is refreshed over the new peer loop with the same stop contract.
- **llama.cpp b12078** (from b12061, 17 upstream commits, the last before the RPC patch needs
  work): GLM-5.3's next tensor format (#30499), a constraint type after gpt-oss's final channel
  (#31556), IQ4_XS on OpenCL, a GGUF split merge that rejects mismatched shards (#31579). No source
  change here.
- **llama.cpp b12061** (from b12060, one upstream commit): predefined voices for audio generation
  models (#31429, Pocket TTS without voice cloning). Upstream removed the `voice` field of the TTS
  input; `TextToSpeech.synthesize(..., voice, ...)` / `jllama_tts_synthesize_voice` now hand a model
  with predefined voices the named one (its first when neither a voice nor a speaker reference is
  given), refuse a voice next to a speaker reference, and name the model's voices for an unknown
  one. Models without predefined voices behave as before.
- **llama.cpp b12060** (from b12014, 46 upstream commits, the last before the TTS input changes):
  a more efficient unified KV cache for several sequences (#29510), Clover (#31306), Gemma 4 images
  resized without letterbox padding (#30922), `extra_params` on `/v1/responses` (#30959),
  `map('filter')` in chat templates (#24033), miniaudio 0.11.26. No source change here.
- **llama.cpp b12014** (from b12013, one upstream commit): upstream removed the Windows argv
  substitution from `common_params_parse` (#31417, fixing this project's report #26416), so
  **patch `0001` is dropped** and `0006` lost its forwarded-argv hunk; 13 local patches remain.
- **llama.cpp b12013** (from b11968, 45 upstream commits, the last before a local patch needs
  work): the OCP FP8 E4M3 quantization type (#27512), a batched tensor copy API in ggml (#30881),
  IQ1/IQ2/Q2_0 on OpenCL, a DPAS flash-attention kernel for quantized KV caches in SYCL (#31125),
  faster MXFP4 on Metal (#31075), Limite 1B and Mistral "le chonk" (#29433, #31376), cpp-httplib
  0.64.0. No source change here.
- **llama.cpp b11968** (from b11960, 8 upstream commits): SVE-256 kernels for the Q6_K gemm and the
  MXFP4 gemv on ARM CPUs (#27472, #28141), CUDA's MMQ fuses a MoE's gate/up projections with the GLU
  (#31188), a work-group argmax for short TOP_K rows in SYCL (#31110), DeepSeek-V4's KV cache without
  the simple batch split (#31300). No source change here.
- **llama.cpp b11960** (from b11954, 6 upstream commits): llama.cpp 0.8.0 and ggml 0.28.0, tool calls in
  `/v1/realtime` (#31287), video input for LFM3 (#31283), the WebUI's reasoning menu built from the
  template's effort levels (#31273). No source change here.
- **llama.cpp b11954** (from b11901, 53 upstream commits, in five steps, all tagged). Two upstream
  server units are compiled into `libjllama` now: `server-models-sched.cpp` (#21231, the router's
  request queue, with optional device-memory accounting through `--models-memory-margin`) next to
  `server-models.cpp`, and `server-realtime.cpp` (#31269, realtime conversations and transcription on
  `/v1/realtime`), which the server context needs on every platform. Upstream also brings LiquidAI
  LFM3 (text, VL, Audio, Omni and the d1 decision models, #31252, #31257, #31275) and MiniCPM-OCR-Jev
  (#30980), deferred tools and `tool_reference` content parts in the chat layer (#31256), the
  reasoning effort levels of a chat template in `/props` (#31271), qwen3-coder parsing that stops
  before the template separators (#30557); a parse without a model now fails with `--model or -hf is
  required` (#31242, the text only). No patch changed; the request schema is the same.
- **exec-maven-plugin 3.7.0, animal-sniffer-annotations 1.29.1, Jetty 12.1.15 and
  `anthropics/claude-code-action` v1.0.271**, in step with the sibling repositories: the plugin in `llama`,
  `examples/server` and `llama-atmosphere-agent`, Jetty in `llama-atmosphere-agent`. exec-maven-plugin
  3.7.0 needs Maven 3.9.0, so maven-enforcer requires Maven 3.9.0 instead of 3.6.3 to build; running
  `examples/server` needs it too.
- **Dependencies, build plugins and CI pins, in step with the sibling repositories:** Jackson 2.23.0,
  Checker Framework 4.4.0, animal-sniffer-annotations 1.29; in the standalone `llama-atmosphere-agent`
  JLine 4.6.0, Atmosphere 4.0.77, the ACP Java SDK 0.81.0 (no source change needed) and
  spotless-maven-plugin 3.11.0; Gradle 9.9.1 (`GRADLE_VERSION`) and the Android Gradle
  Plugin 9.5.1 in `android-llmservice` and the consumer fixture; `anthropics/claude-code-action`
  v1.0.269; the enforced clang-format 23.1.5 (from 23.1.3, no formatting change).
  `bernardladenthin/actions` is pinned at v1.1.1: its actions and reusable workflows run
  `actions/setup-java` 6.2.0, `github/codeql-action` 4.39.3, `gradle/actions/setup-gradle` 6.4.1 and
  `softprops/action-gh-release` 3.0.4, and `verify-signing-key-gradle` signs with Gradle 9.9.0 by
  default. That is `GRADLE_VERSION` again, so the signing preflight and the AAR build use the same
  Gradle.
- **Dependencies and build plugins:** logback-classic 1.6.6, NullAway 0.14.3, maven-surefire-plugin
  3.6.1, jacoco-maven-plugin 0.8.16, palantir-java-format 2.103.0 (no formatting change), and in the
  standalone `llama-atmosphere-agent` Atmosphere 4.0.76 (with surefire and palantir); the Android Gradle
  Plugin 9.4.1 in `android-llmservice` and the consumer fixture; `anthropics/claude-code-action`
  v1.0.264.
- **CI downloads its test models from Hugging Face, per job and per feature, instead of through the
  GitHub Actions cache.** `.github/models.csv` has four columns now, `filename,feature,sha256,url`,
  with every URL pinned to a Hugging Face commit; `.github/fetch-models.sh` (the composite action
  `fetch-models`, replacing `restore-models`, `validate-models.sh` and the `download-models` /
  `verify-model-cache` jobs) downloads the rows of the features a job names with the `HF_TOKEN`
  secret and refuses a file whose SHA-256 differs. The 6.1 GB cache entry, restored whole by about 20
  jobs per Publish run, had gone over the account's cache egress once; the smoke jobs need 57 MB now,
  and the natives smoke's HTTPS round sends the token too (it had got a 429 anonymously). Locally,
  `bash .github/fetch-models.sh [feature ...]` fills `models/`.
- **The GPG signing-key preflight runs only when something is published.** The two jobs
  `verify-signing-key` and `verify-signing-key-gradle` ran on every trigger: red on every pull request,
  because the `maven-central` environment admits only `main` and `v*` tags, and on a push to `main`
  they sat out the environment's wait timer for a run that publishes nothing. They run now on a
  `publish_to_central` dispatch only, still at the start of the run, and both publish jobs need them
  (no longer an exemption of the release gate).
- **llama.cpp b11901** (from b11887, 14 upstream commits, tagged). Nothing new to call from Java;
  what changes is robustness. Input nested deeper than upstream's new limits is refused instead of
  overflowing the native stack, which ended the JVM (#31153): a JSON schema (`response_format`, tool
  parameters) nested more than 128 levels deep -- or, with `additionalProperties`, a property name of
  128 characters or more -- is an invalid request (`InvalidRequestException`); a chat template nested
  more than 128 levels deep, or with macro calls nested that deep, is an error of its own; model output
  the chat parser would have to follow more than 64 levels deep (a tool call's arguments) fails the
  request with a `LlamaException`. Long
  tokens of a GGUF no longer recurse in the tokenizer or the grammar sampler, which upstream also
  measures as faster grammar sampling. Metal no longer overflows the output offset of very large
  matrix multiplications (#30072), the SYCL module bounds its reorder buffer to 32 MiB (#31062),
  DeepSeek-V4.1 review fixes (#31137), WebUI layout work (#31030, #31119). No patch changed.
- **`cpu-linux-s390x` uses the IBM Z vector unit.** The jar was one static, scalar library; it is a
  modular one now, like the other Linux CPU jars, with three CPU modules of which the best for the
  machine is loaded at start: `z13` (scalar, the floor stays z13), `z15` (VXE2) and `z16` (VXE2 +
  NNPA). On a z16 (LinuxONE, Qwen3-0.6B Q4_K_M, 4 threads) prompt processing went from 19.7 to
  82.6-95.5 tokens per second and generation from 13.6 to 51.9-58.3. New patch `0023`: clang could
  not build ggml's IBM Z vector code (a duplicate `<vecintrin.h>` include that only GCC's header
  guard hid), and upstream's variant list had no module for machines older than z15. The C++ test
  suite for s390x runs in its own job (`test-cpp-linux-s390x`), still under qemu.
- **`bernardladenthin/actions` pinned at v1.1.0.** v1.1.0 adds `java/audit-publication`, which
  `post-release.yml` uses (see Added); nothing changes for the actions already in use.

### Fixed
- **A model file whose indexer key length is no multiple of 64 fails its load by name** (`patches/0118`: DeepSeek-V3.2
  and V4, GLM-5.2 and 5.4, dots3note, Mistral Large 4). llama.cpp ran into an assertion when it built the first graph,
  and the JVM ended. `CApiGlmDsa.AnIndexerKeyLengthTheRotationCannotTakeFailsTheLoadByName`, an abort before.
- **A load llama.cpp's server refuses names its reason** (`patches/0119`): "could not load model from given file path:
  failed to init decision model: ..." for a decision model it cannot use, "failed to load multimodal model, '...'" for a
  projector, "encoder-decoder models only support one slot (-np 1)" -- the message ended after "file path" before, and
  the reason was in the log only. `CApiLoadErrors.ALoadTheServerRefusesNamesItsReason`.
- **`OpenAiCompatServer`, a named tool or `allowed_tools`**: the choice goes to llama.cpp next to every tool of the
  request instead of the allowed tools alone with `required` / `auto`. The prompt keeps the whole tool list, so a
  conversation whose turns name different tools keeps its cached prefix, and carries llama.cpp's sentence about the
  choice (b13625), as `NativeServer` and the native paths have both. What the choice itself refuses is
  unchanged; a tool it does not name reaches llama.cpp now too, so one llama.cpp cannot take (a type other than `function`)
  is a `400`, as with `auto`.
- **`OpenAiCompatServer`'s `/v1/responses` after a cut-off** follows llama.cpp's (b13236): the item the limit fell into
  is `incomplete` -- the last tool call, else the message, else the reasoning; the message was marked with tool calls
  after it, and a tool call or the reasoning never. A cut-off tool call gets no `response.function_call_arguments.done`,
  `completed_at` is set (null when cut off) and `incomplete_details` is null on a complete answer. A streamed tool call
  opens `in_progress` with empty arguments and sends them as a `response.function_call_arguments.delta`.
- **The project's tests read no llama.cpp configuration of the user**: a `config.ini` in the developer's home changed
  what every model-backed test loads (`test_user_config.cpp`, surefire's `environmentVariables`).
- **PLaMo 2 answers several requests at once.** Two requests a server evaluated in one decode were answered from each
  other's tokens, and with a third slot in use before them the process ended at an assertion: llama.cpp's Mamba layer of
  PLaMo 2 mixed up the sequences of a batch. `patches/0117` keeps them apart (`Plamo2`, `CApiPlamo2`, red without it).
- `build-webui` refuses a WebUI bundle with sharing to Hugging Face again. Since llama.cpp b13347 it looked for a text
  upstream had reworded and passed every bundle. No bundle with sharing was shipped: the switch that leaves it out
  (`VITE_PUBLIC_HUGGING_FACE=false`) worked all the time.
- **`OpenAiCompatServer` reads the llama.cpp fields at the top level of a `/v1/responses` request** as
  llama-server does: mirostat, the DRY fields, `samplers`, adaptive-p, `backend_sampling`, `t_max_predict_ms`,
  `n_discard`, `n_indent`, `reasoning_effort`, `reasoning_format`, `add_generation_prompt`,
  `continue_final_message` and `lora` were dropped there without a word (only `extra_params` carried them), so such
  a request sampled differently, ran past its time limit or without its LoRA scale. Five stay out on purpose:
  `post_sampling_probs`, `return_tokens` and `timings_per_token`, whose output the Responses format does not show,
  `preserved_tokens`, which the chat parser sets itself, and `sse_ping_interval` (this server has its own heartbeat).
  And `/v1/chat/completions` and `/v1/responses` forward `reasoning_budget_message`, `/v1/messages` in its
  `extra_params`; no route did (Ollama's has no field for it). `ResponsesApiSupportTest` compares both routes over the
  fields, `OpenAiRequestMapperTest.theReasoningBudgetMessageIsForwarded`; both red before.
- **A model without causal attention embeds an image alone**: an embedding input that ends with an image or a clip was
  refused for every model ("a multimodal prompt must have text after its last media marker"), by the engine and by
  `patches/0054`, although such a model takes text and media in one batch. A model with causal attention still needs
  text after the last media, and says so. `CApiVisionTemplateServer.AModelWithoutCausalAttentionEmbedsAnImageAlone`.
- **Windows: an embedded router's spawn takes paths outside ASCII** (`patches/0111`): the patch read the model's
  path, joined to the request's `cwd`, and the model's name back in the active code page, so the worker of such a
  path did not start or the request failed. By reading, not run on Windows (TODO.md).
- **The README names what two GPU modules load**: the OpenVINO release (2026.5.1; `check-natives.py` holds the README
  to the one CI builds with) and ROCm's `amdhip64_7.dll`, which an Adrenalin driver in `System32` shadows.
- **The modular Windows natives link again**: since llama.cpp b13372 the server's prompt cache on disk calls
  `hash_sha256`, which `jllama.dll` got only where mtmd is linked statically; `jllama` links it itself. An undefined
  symbol now fails the link on Linux and Android too (`-z defs`), where a library carried it silently; `dladdr` was such a symbol on glibc 2.28, resolved only because another library
  of the directory loads libdl, and `jllama` links libdl itself now.
- **CodeQL reads the Kotlin module again**: Kotlin is back at 2.4.21, since CodeQL refuses 2.5.0.
- **An encoder-decoder model loads without the warmup** (`patches/0115`): with `--no-warmup`
  (`ModelParameters.skipWarmup`) a Cohere Transcribe or T5 model ended the process at its load, since the
  server's memory probe decoded before the model was encoded.
- **Two ends of the JVM through llama.cpp's server and speculative decoding.** A DFlash draft with
  `dflash.hyper_connection.count` and a full-attention layer ended the process at the server's speculative set-up
  (an assertion); the model loads without the draft now (`patches/0113`). And an embedded router with
  `--service-sock` let two detached threads outlive it: the one that unloads a model when its last log lease ends
  used the freed models manager when the lease ended with a stop of the router, and the delayed stop of
  `POST /service/stop` stopped the next router a host started within 200 ms; the service joins and cancels them
  when it shuts down (`patches/0114`; a finished lease thread is joined when the next one starts, and the service's
  destructor stops its listener first should an exception skip the shutdown). Each red without its patch.

- **A router `NativeServer` with the service socket keeps its shutdown safe** (b13177, `patches/0006`): the
  router's shutdown handler stops the service socket, which upstream declares after the object that clears the
  handler, so a stop in that window ran the handler over a destroyed service; the patch declares it before. And
  `llama_server_terminate()`, which `/service/stop` calls from a thread of its own 200 ms after its answer, takes
  the handler's mutex as every other use of the handler does.
- **`OpenAiCompatServer` answers a refusal whose message reads like a context overflow with a huge count**: a
  refusal that quotes the request (an unknown `/v1/responses` input item's type) let a client put
  `request (99999999999999999999 tokens) exceeds the available context size (8 tokens)` into the message, and the
  error envelope, which reads those counts for `exceed_context_size_error`, threw a `NumberFormatException`; the
  client got no answer at all. Such a message keeps its type now.
- **A live transcription on a model with a small batch no longer ends the process** (`patches/0108`): a step of
  the audio stream put its rows (twelve and the markers around them for LFM3) into the server's batch at once, and
  a batch smaller than that (`-b 8`) failed llama.cpp's assertion at the first step of a
  `/v1/realtime?intent=transcription` session. The rows go in over several steps now.
- **A `--reasoning-budget-message` the vocabulary cannot spell fails the load**, naming the option: the chat
  paths put the load's message into every request with a thinking template, so each such request failed as the
  caller's fault (`InvalidRequestException`, 400).
- **A failed model load or server start leaves the log of the process as it was** (`patches/0107`): the log
  options act on the process-wide log while the argv is read, so a load, server start or attach refused for another
  parameter -- or one that failed after the parse: a missing model file, a server whose port is taken, a router that
  fails while it is created -- left every later line of the process disabled (`--log-disable`), JSONL
  (`--log-jsonl`), at another verbosity, or with the prefix and timestamps a load turns on. Only the parts the failed
  start set last are put back: what another load set after it, even the same value, or `setLogger` changed stays,
  and a part a later load set goes back with that load if it fails too. And
  `--log-colors` turned a log that `--log-disable` had paused back on; it no longer does. A load that succeeds still
  sets the threshold, to 3 without `-lv`. The log file is the next entry's.
- **`LLAMA_ARG_LOG_FILE` no longer empties or closes the log of another model** (`patches/0109`): llama.cpp's
  parse opened the variable's file for writing -- which empties it -- before it read the argv, so a load refused for
  its argv emptied the file another model of the process writes and closed it, and that model logged nowhere from
  then on; every later load emptied it again. The variable is applied like `--log-file` now: after the parse
  accepted the rest, the argv's `--log-file` first, a file the log writes already kept open, and a file that cannot
  be opened refuses the load by its name. Every load naming a log file holds it and the last one to go closes it,
  so a load or server start that fails after its parse (a missing model, a taken port) leaves the file open for the
  models still writing it; one that named another file, or none, and failed gives the old file back, reopened for
  appending -- also when a second pending load named the same new file and failed after it, and to holders that
  hold it again (freeing them closes it). A load or server start that succeeded keeps what it took over -- a server
  once it listens, also when its model then does not load. A load naming the file a pending load took over reopens
  it for appending instead of emptying it, gives the log back to the pending load's file when it fails, and its old
  holders hold it again when it succeeds, also when the pending load succeeded first -- only a load that named the file
  while the pending load was pending, and only when that load succeeds: a load that named the file after the takeover
  stood, or one that succeeded while the load the old holders waited for failed, no longer keeps the file open for
  them in one order of events and not in the other. A log file that was rotated
  (renamed or removed while it is open) is no longer taken for the file at its path: a load naming the path opens
  the new file; and the open file under another name -- a hard link, `/dev/stdout`, a FIFO -- is the same file, no
  longer emptied as a new one. The file is recognised by its identity also in the record of a pending load's
  takeover, which keeps the file pinned (POSIX), so no new file gets its identity once it was deleted: a load naming a
  rotated file by a name it still has appends to it, and a failed takeover gives back the file itself -- by its path
  while that names it, else under whatever name it has now, instead of creating a new file at the path it was opened
  under (by that path only once the file was deleted, also when an NFS client keeps it under a hidden `.nfs` name). A FIFO as the log file no longer holds the process: the check that the file can be opened closed it
  again, which ended a reader that stops at the FIFO's end (`cat`), and the log's own open then waited for a reader
  for ever under the lock every load waits for; the check keeps the file open until the log has opened it, a FIFO
  nobody reads is refused by name, and a FIFO whose reader ended while another load took the log over is given back
  without a file (a later load naming it opens it again); a give-back creates a file at a path only where a regular
  file was, so a FIFO renamed while a takeover was pending (on macOS, where it cannot be found under its new name) is
  not replaced by a regular file. The check waits for the lease of a regular file to be
  broken (an NFS delegation), as before, and names the system's reason when it refuses a file. Naming the log file that is already open turns the log on as opening it does
  (llama.cpp's `--log-file` resumes the log), so a failed load's `--log-disable` no longer stays after a load that
  joined its file succeeded, and a failed load that opened the file no longer pauses the log of a load that joined
  it; `LLAMA_ARG_NO_LOG_JSONL`, `LLAMA_ARG_NO_LOG_PREFIX` and `LLAMA_ARG_NO_LOG_TIMESTAMPS` count like their
  positive spellings.
- **A server start that fails no longer leaves a second start waiting for ever**: the listening callback is one slot,
  and a start whose server ended without listening cleared it after the server had given the server slot up -- a
  start another thread had begun meanwhile then never learnt that its server listens (the C API and FFM, which
  start servers from any thread). The server's thread clears it now, before it gives the slot up.
- **`--help`, `--version`, `--list-devices`, `--cache-list` and `--completion-bash` in an argv no longer end the JVM**: llama.cpp's
  parse prints and calls `exit(0)` for them, so one of them in the raw argv of `jllama_model_load`,
  `FfmLlamaModel.load(String[])` or a `NativeServer` (classic or attached) ended the host with status 0. The load and
  both server starts refuse them by name before anything is parsed, connected or opened. `NativeServer.main` and
  `ServerLauncher` are llama-server's command line and still answer them (`java -cp ... NativeServer --version` prints
  the version and ends with 0): `main` passes `--jllama-command-line` as the first argument, which the C API's
  `jllama_server_start` takes out before the parse.
- **A llama.cpp config file no longer ends the process with a request of the command line** (`patches/0104`): every
  parse applies the system's and the user's `llama.cpp/config.ini` before the argv, and a key there such as
  `list-devices` or `help` printed and called `exit(0)` at the next model load or server start. Such keys are left
  out with a warning; every other key applies as before.
- **`jllama_configure` no longer races with the inference thread** (`patches/0106`): it set the context's thread
  counts (`llama_set_n_threads`) and the slot similarity on the caller's thread while the inference thread read
  them in its decode and slot selection, formally undefined. The inference thread applies them now, between two of
  its steps, and the call (`LlamaModel.configureParallelInference`, `FfmLlamaModel.configure`) returns once it has.
- **Vertex AI's environment no longer ends the process at a server start** (`patches/0105`): with `AIP_MODE=PREDICTION`
  an `AIP_PREDICT_ROUTE` that names a route of llama-server (`/health`, ...) called `exit(1)` while the routes were
  registered, and llama-server read `AIP_HTTP_PORT` with `std::stoi` at every start, with `AIP_MODE` or without
  it, so a value that is no number threw on the server's thread (`std::terminate`). The classic, router and
  attached starts fail instead (`JLLAMA_STATUS_ERROR`, a `LlamaException`) naming the route or the port, the port is
  read only with `AIP_MODE=PREDICTION`, and the model goes on. An exception that escapes llama-server on its thread
  ends the server with exit code 1 and is logged; before the server listens, the start fails naming it. A route the
  HTTP library cannot compile (`/predict(`) also left an attached server's `/props` handler over the parameters of
  the failed start behind, which the next attach to the model served; such a route is named with its variable
  (`AIP_PREDICT_ROUTE` or `AIP_HEALTH_ROUTE`) now. A router started with `--models-memory-margin` whose start failed
  this way -- or failed while it was created, for a `--ui-config` that is no JSON or more models to load on startup
  than `--models-max` allows -- left the measurement workers it had spawned running; it stops them before it
  returns.
- **Fine-tuning trains the latent of a multi-head latent attention** (`patches/0103`): llama.cpp's attention over the
  K-only cache (DeepSeek-V2/V3, Kimi K2, GLM 4.7 Flash) read the latent from the cache in training too, through which
  no gradient flows, so a run never trained the latent's projection (`attn_kv_a_mqa`) and its norm while everything
  else of the attention trained, silently. It reads the current latent in training now, as the K/V attention does
  since llama.cpp #28520. Reachable for a model without routed experts; one with experts is refused for `MUL_MAT_ID`.
- **Exceptions llama.cpp throws through its C API are caught where they are called on the MSVC front ends**: CMake's
  `/EHsc` lets cl.exe and clang-cl assume that a function with C linkage never throws, and `llama_opt_init` or a CPU
  graph compute does throw (a training graph that cannot be reserved, a work buffer that cannot be allocated). The
  handler around such a call was dropped: in the Windows arm64 build (clang-cl, the shipped `cpu-windows-aarch64` jar)
  a fine-tuning run whose graph did not fit in memory reported llama.cpp's raw "failed to allocate compute pp buffers"
  instead of the trainer's message, and the frames between may have skipped their cleanup. Everything builds with
  `/EHs` there now (llama.cpp and ggml included); the Linux, macOS, Android and plain-clang Windows x86-64 builds
  were not affected. Found by the first Windows run of the trainer's memory-limit tests.
- **`jllama_apply_template` names an image with the model's marker also behind a template that rewrites the
  content**: since b13000 the media of a request carry a marker of the request's own, which the engine swapped
  for the model's `media_marker` in the parts still marked as media. A template that runs `replace()` or
  `join()` over the content drops that mark (b13041 looks for the marker in the whole text since), and the
  rendered prompt carried the request's marker, which no later request knows.

- **A value that reads like an option is a value to the engine's argv scans too**: the engine takes
  `--vocab-only`, `--log-file` and the `--rpc` servers out of the argv before the parse, checks it for
  `--log-disable` and reads the files of the file options before the parse's locks, and found them by name --
  `--alias --log-file -n 8` opened a log file named `-n` and named the model `8`, `--alias --vocab-only -n 8`
  loaded a vocab-only model and failed the parse, `--alias --rpc -n 8` refused the load for the server `-n`,
  and `--alias --grammar-file <pipe>` waited for the pipe's writer. The scans walk the argv by the parse's own
  option table now, as the parse does.

- **A second load of an RPC server that went away fails by the server's name** (`patches/0102`): a load with
  `--rpc` to a server that was gone while an earlier model of it was still open ended the process, because
  ggml-rpc asked the device count over that model's broken connection and asserted on the failed send. The
  count reports the failure now and connects again, so a server restarted on the same port is asked anew; a
  model that uses a server lost mid-inference still ends the process (upstream has no error path).

- **Windows: an RPC server of `LLAMA_ARG_RPC` outside ASCII is the server the variable names**: the engine
  registers the variable's servers before the parse and read it in the active code page, while the parse reads
  it as UTF-8 (`patches/0030`), so a host name outside ASCII was registered and refused under another name. Both
  read it as UTF-8 now (`env_utf8.hpp`).

- **A request's text the vocabulary cannot spell is named in every field**: a logit bias by text, the reasoning
  budget's tags and message, a preserved token and a grammar trigger's word with a character a vocabulary without
  byte tokens has no token for answered "Field '<name>': unordered_map::at"; they name the cause now, as the
  prompt does. A logit bias the schema skips (a value that is neither a number nor `false`) is not checked, as
  llama.cpp does not tokenize it.
- **The log worker leaves the JVM in ordinary code** (TODO WN7): the JNI log sink attaches common_log's worker
  thread to the JVM and detached it in a thread-local destructor, which on Windows runs under the loader lock,
  where `DetachCurrentThread` runs Java code -- a deadlock waiting for anything else in the JVM that needs that
  lock. Every pause ends the worker (`--log-disable`, `--log-colors`, a flush). It now calls a hook
  right before it ends (`patches/0100`, `common_log_set_worker_exit`), and the binding detaches there. The
  thread a video decoder attaches (`jllama-video`, a request's own thread since `patches/0094`) is detached when
  the stream it was attached for is closed, instead of when the thread ends; a thread that was a Java thread
  already stays attached. `VideoDecoderIntegrationTest` checks that no `jllama-video` thread is left.
- **The generated test models are the same on every platform**: the C++ suite's model generator drew its
  weights through `std::normal_distribution` and `std::uniform_*_distribution` and named things through
  `std::hash`, which the standard leaves to the implementation, so libstdc++, libc++ and the MSVC STL built three
  different random models, and a result on Windows could not be reproduced on Linux (ZAYA1's last router
  saturated on the Windows model only). It draws them with exact arithmetic over `std::mt19937`'s raw output now.
  The new model found two defects of the generator itself -- a negative constant given to its tensor writer was
  read as the size of random noise (Pocket TTS's end-of-speech bias), and the named tool choice's model ended
  with its end-of-generation byte in the answer, which the chat parser refuses -- and two test bounds that held by
  luck (the 8-bit KV cache scales, a chat answer held to a schema).
- **Three kinds of undefined behaviour UndefinedBehaviorSanitizer found** (TODO ME4): the IQ3_S dot product of the
  x86 CPU backend shifted a 16-bit sign word with its top bit set by 16 as an `int` (`patches/0098`), and a
  grammar trigger of an unknown type was cast into the trigger enum before it was refused (`patches/0099`; the
  request is still an invalid request), and the n-gram lookup draft multiplied the counts of its cache in `int`,
  which overflowed for a saturated count and, upstream too, for large static caches (`patches/0073`; both of its
  overloads, the one over the static cache alone at 30 million, and the product of a saturated count with a static
  count of 43 million compared in 128 bits, past 2^63 -- the wrapped products drafted no token). The sanitizer
  job builds with UndefinedBehaviorSanitizer too since.
- **A slot file's LoRA adapter is matched under another spelling of its path** (`patches/0021`): the section
  names each adapter by the path the server was given, and a restore compared that string, so the same file
  loaded as `dir/./a.gguf`, or relative where it was saved absolute, was refused as an adapter the server has not
  loaded. Another spelling of the same path is the same adapter now (compared as strings: the path comes from the
  file the request names, so the file system is not asked, and a symbolic link stays another adapter).
- **The n-gram lookup draft reads no token before its input** (`patches/0101`): with `--spec-type ngram-cache`
  a prompt of one or two tokens made llama.cpp build the longer n-grams from a start before the input, and read
  before the draft's heap memory (AddressSanitizer: heap-buffer-overflow in `common_ngram_cache_draft`). An n-gram
  longer than the tokens there are is left out.
- **A router's download worker ends its download when its host stops it** (TODO N11, `patches/0079`): the worker
  -- a process of its own in the download role, a JVM worker's `NativeServer` -- installed no shutdown handler, so
  `NativeServer.close()` on SIGTERM or `jllama_server_stop` waited for the whole file; only the router's exit command
  cancelled it. A stop cancels the download now, the worker reports it as failed, and the router's answer ends it.
- **A video is not decoded beyond what the context can hold** (TODO MM7, `patches/0097`): mtmd keeps every frame
  until the prompt is tokenized, and the server compares the prompt with the context only then, so a video of
  an hour was decoded through ffmpeg and held whole -- 14400 frames at four a second -- before the refusal. A
  video ends after twice the slot context and two frames now, for ffmpeg as for an application's decoder. The
  bound is a property of the mtmd context (`mtmd_set_video_max_frames`), so `mtmd_helper_video_init_params`, which
  crosses libmtmd by value, keeps upstream's layout.
- **An image larger than the ubatch of a non-causal projector is refused by its cause** (TODO B8,
  `patches/0096`): Gemma 3 and 4, SenseNova and DeepSeek-V4 have the model attend to every embedding of an image
  at once, all of them in one ubatch, and a projector with a fixed count per image (Gemma 3: 256) does not follow
  the load's `--image-max-tokens` cap. With `-ub` below that count every image request failed as "failed to process
  mtmd chunk"; it names the image's tokens and the batch size now ("increase the physical batch size").
- **Android tells why a backend module was not taken** (TODO A3): an app's stdout and stderr go nowhere and no
  Java logger can be set before `JNI_OnLoad` loads the modules by soname, so the registry line ("N backend(s)
  registered ... device(s): ...") reached no one, and dlopen's reason for a module it could not open was dropped
  altogether. Both go to logcat now (tag `jllama`; a module of this build that cannot be opened as a warning, a GPU
  module of another AAR that is not there as information) and to the common log as before; the library links
  `liblog`, a system library the allowlist already named. Held on the emulator by
  `OnDeviceInferenceTest#theModuleLoadingIsInLogcat`.
- **A router's download and measure workers start over the C API** (TODO AB7): `jllama_server_start` and
  `NativeServer.start()` returned once the server listened and refused a server that returned without
  listening -- which a worker a router spawns to download a model or to measure the memory one needs always
  does (`LLAMA_SERVER_CHILD_ROLE`): the role did its work, and the start then failed with "the server could
  not listen on ...", so `NativeServer.main` ended every such worker with an exception and a C host could not
  tell a done role from a failed one. Such a worker's start returns once it runs, and its exit code is the
  role's result.
- **The Windows arm64 CPU module uses the dot-product and FP16 kernels** (TODO WN1): it was built without an
  ARM architecture, so clang-cl enabled NEON only and the module ran ARMv8.0 kernels (on Graviton the ARMv8.0
  module is less than half as fast in prompt processing as the ARMv8.2 one). It targets
  `armv8.2-a+dotprod+fp16` now, which every Snapdragon Windows 11 supports has; an ARMv8.0 Windows on ARM
  device (Snapdragon 835) no longer runs it.

- **A video decoder that calls the library keeps the request's model awake** (review of 2026-12-07): since a
  request decodes its media on its own thread (`patches/0094`), a host's decoder runs inside that request's call,
  and a call it makes into the library -- the model's meta, another model's tokenization -- gave back the request's
  hold on the model when it returned. With `--sleep-idle-seconds` the model could then fall asleep and free its
  projector while the request still decoded and tokenized (a crash of the JVM). The hold belongs to each call now.
- **A model load on Windows leaves the console's code pages as they were** (TODO WN3): the first load called
  llama.cpp's `common_init()`, which sets the console's output and input code pages to UTF-8
  (`SetConsoleOutputCP`, `SetConsoleCP`) -- a property of the console, which outlived the JVM in the terminal it
  ran in, while Java went on writing in the code page it started with. The engine does what `common_init()` does
  for common_log itself and no longer calls it (`CApiConsole.ALoadLeavesTheConsoleCodePagesAsTheyWere`, Windows).
  The local coding agent's `.mvn/jvm.config`, which pinned the `mvn` JVM's stdout and stderr to UTF-8 to match the
  switched console, is gone: the JVM's default, the console's code page, is the one that matches now (with
  `--base-url`, where nothing switched the console, the pin had written UTF-8 into a console of another code page).
  The other side of it: llama.cpp's own log lines are UTF-8, and written straight to a console of another code
  page (no `LlamaModel.setLogger`, no `--log-file`) a character outside ASCII in them shows wrongly; a logger, a
  log file or a UTF-8 console (`chcp 65001`) shows them right.
- **A request refused for its grammar leaks no sampler chain** (TODO ME4, `patches/0095`): llama.cpp's
  `common_sampler_init()` made the chain before it parsed the grammar, and a grammar that does not parse, a
  trigger of an unknown type or a prefill the grammar refuses left it allocated, once per refused request (found
  by LeakSanitizer). The prefill's refusal also leaked the grammar sampler and, on Linux and macOS, failed the
  request with "Failed to initialize samplers: std::exception" (the MSVC STL keeps the message of the sliced
  copy); it names the grammar's reason now.
- **A quantization, text to speech, the trainer and the importance matrix no longer allocate a logger target per
  call** (TODO ME4): each wrapped the llama logger it found in a new target that is never freed, also when the
  current one already forwarded to that logger, so a process that quantized after every load grew by one per
  call (found by a LeakSanitizer run of the C++ suite). The targets are kept in a registry and reused.
- **The natives extraction directory of a starting JVM is not swept from under it** (TODO Ld6): a start
  removes the extraction directories of other builds once they are ten minutes old, and a JVM of such a
  build that started right after the age was read touched the directory and extracted into it while the
  sweep deleted its files. A JVM holds a shared lock on `jllama-in-use.lock` in its directory for its life
  now, and the sweep deletes only a directory it can lock exclusively. A start whose directory a sweep
  removed between preparing and holding it makes the directory again; it failed with "Failed to create the
  natives extraction directory". `InUseLockAcrossProcessesTest` holds the lock across two JVMs (within one,
  any second lock on the file fails, shared or not).
- **A video longer than the context is not decoded to its end** (TODO MM7): mtmd keeps every frame a
  video decoder of the application hands over until the prompt is tokenized, and only then is the prompt
  compared with the context, so an hour of video was decoded and held before it was refused. The stream
  of a decoder passed to `jllama_model_load_video` / `LlamaModel(parameters, progress, decoder)` /
  `FfmLlamaModel.load` ends after twice the slot context plus two frames, which keeps the refusal
  (`CApiVideoDecoder.AVideoLongerThanTheContextIsNotReadToItsEnd`: 255 frames read before, 130 after).
  Videos llama.cpp decodes through ffmpeg end there too since `patches/0097`
  (`CApiVideo.AVideoLongerThanTheContextIsNotDecodedToItsEnd`).
- **A router or an attached `NativeServer` answers the first request after its start** (`patches/0075`): the
  start returns once the server reports that it listens, and the two reported it before they marked themselves
  ready, so a request right after `start` could be answered `503 Loading model` (seen once under load). They are
  ready before they report now.
- **A request's media no longer stop the other slots while they are decoded** (`patches/0094`, TODO MM3, CT2): the
  engine handed a prompt with an image, a clip or a video to the server's one inference thread, which decoded it
  there, so every other request stood still for the length of the decode, a `VideoDecoder` of the application
  ran on a thread of the library, and a multimodal chat on a model that keeps context checkpoints got none at the
  start of its last user message (its message spans were computed while the task had no tokens yet), so editing
  that message evaluated the whole conversation again. The media are read on the thread that makes the request
  now, as llama-server's own routes read them. **Behaviour change:** a `VideoDecoder` (JNI, FFM and the C API's
  `jllama_video_decoder`) is called on the requesting thread for a `LlamaModel` / `FfmLlamaModel` / C API call;
  an attached `NativeServer` calls it on the thread of its HTTP route (`jllama-video`) as before. `patches/0062`
  and `0086` went with it.
- **A named tool choice no longer changes the prompt** (`patches/0048`, TODO M4): to restrict the specialized chat parsers to the tools a `tool_choice` names, the server offered the chat template only those tools, so the rendered prompt changed with every choice -- a conversation whose turns name different tools evaluated its prompt again from the tool list on, and a count of its tokens counted the named tools only. The prompt renders every tool again, as llama.cpp's automatic parser has it, and the grammar and the parser come from the named tools. Held by `CApiChatTokens.ANamedToolChoiceKeepsEveryToolInThePromptAndTheCachedPrefix` (the second turn takes everything but its last prompt token from the cache) next to `ANamedToolChoiceHoldsForASpecializedParser`.
- **A file option that waits for its writer no longer holds every other load** (`patches/0093`, TODO CC1): the engine parses an argv under the RPC registry's and the log's locks, and llama.cpp's parse read the files of `--api-key-file`, `--json-schema-file`, `--grammar-file`, `--chat-template-file` and `--ui-config-file` (and of `LLAMA_ARG_API_KEY_FILE`, `LLAMA_ARG_CHAT_TEMPLATE_FILE`, `LLAMA_ARG_UI_CONFIG_FILE`) itself, so a pipe, an open standard input or a file on a slow mount held every other model load, server start and `setLogger` of the process until its writer was done. The engine reads these files before it takes the locks and hands the parse their contents; a file it cannot open is still named by the parse. Held by `CApiParseFiles.AFileOptionThatWaitsForItsWriterHoldsNoLoggerSwap` (a FIFO written only after a logger swap returned). It reads the variables as UTF-8, as the parse does (`patches/0030`): on Windows `std::getenv()` answers in the active code page, and a name outside ASCII threw in `std::filesystem::u8path` and failed the load (`CApiNonAsciiPaths.AFileOptionFromTheEnvironmentIsReadAsUtf8BeforeTheParse`, red on Windows only).
- **RWKV7 with heads of another width than 64 is computed right and no longer corrupts the heap** (`patches/0092`, TODO UP8): the SIMD path of the CPU kernel of RWKV7's WKV stepped through a head in blocks of `GGML_F32_STEP` floats (32 with AVX2, 64 with AVX-512, 16 with NEON) without a rest, so a GGUF whose `wkv.head_size` is no multiple of the block computed other heads' values into each head and wrote past the op's output -- measured with valgrind at a head of 8, a crash once a prompt spans several ubatches. Every real RWKV7 has heads of 64 and is computed as before. Found by the generator's first RWKV7 model; held by `Widths/Wkv7.TheOpComputesTheRuleForEveryWidthOfAHead` (heads of 8, 24, 40 and 64 against the rule computed in double).
- **A JSON schema's tuple honours minItems and maxItems** (`patches/0091`, TODO M9): the converter wrote a
  tuple (`prefixItems`, or an array of `items`) at its length whatever the counts said, so a `maxItems` below
  the length let the model write more items than the schema allows. It keeps the first items now; a
  `minItems` above the length is refused as unsupported, and `minItems` above `maxItems` as admitting no
  value.
- **A MinGW build exports the C API** (TODO WN9): `jllama_api.h` marked `jllama_*` with a visibility
  attribute under MinGW, which a PE DLL ignores; GNU ld exports every symbol only while none is marked, and
  the JNI entry points are (`JNIEXPORT`), so such a `jllama.dll` exported `Java_*` alone. MinGW takes
  `dllexport` / `dllimport` now like the other Windows toolchains (measured with `x86_64-w64-mingw32-gcc`:
  the export table had no `jllama_*` before and has it now). The PowerShell smoke quotes its path
  arguments, which `Start-Process` passes on unquoted.
- **s390x: wire audio and base64 embeddings are little-endian** (`patches/0090`, TODO X2-2): llama.cpp's
  server wrote base64 embeddings, PCM16 (realtime audio, `/tts` `pcm16`), `/tts` float32 `pcm` and mtmd's WAV
  output (header and samples) in host order and read realtime PCM16 input the same way, so the s390x jar
  sent and read all of them byte-swapped. They are little-endian on every host now; nothing changes on the
  other platforms.
- **Out-of-memory paths of the C API release what they hold** (TODO ME5): `jllama_tts_voices` and
  `jllama_rpc_server_devices` freed nothing when a name could not be copied part way; a load with a video
  decoder owed the host's `release` and lost it when its wrapper could not be allocated; a stream the
  host's `open` returned stayed open when its wrapper could not be; and `jllama_rpc_server_serve` let a
  `std::bad_alloc` of its bookkeeping out of the C function. No test: the paths need a failing allocator.
- **A quantization racing the first load no longer sends llama's lines past common_log** (TODO DL10): the
  logger install of a quantization (and since DL2 of text to speech, the trainer and imatrix) read the
  logger that was set and stored it as its target under a lock of its own; a first load on another thread
  between the two was overwritten by the stderr default it had read, so llama's and ggml's lines bypassed
  `common_log` (and a Java logger) until the next `setLogger`. Both installs take one lock now. No
  deterministic test: the window is two statements wide.
- **Text to speech, the trainer and the importance matrix name the loader's reason** (TODO DL2): only
  `jllama_model_load` appended what llama.cpp's loader logged for a model that does not load; the other three
  named the file and nothing else. The scope that keeps the reason is a header of its own now
  (`load_error_scope.hpp`), used by every engine that loads a model
  (`CApiLoadErrors.EveryEngineNamesTheLoadersReason`, red before for all three). The three install the
  callback that keeps the reason before their load, so the fit's log scope of a first TTS or training load
  saves that callback, not llama's default: a first `LlamaModel` load on another thread during that fit
  kept its reasons and its lines in `common_log` afterwards, where the scope's end put the default back
  (TODO CC3; no deterministic test, a race between two first loads).
- **A continued message with media is refused by its cause** (`patches/0088`, TODO MM10): a final
  assistant message is continued (prefilled) with its text only, so an image, clip or video in it was
  refused later as "number of media markers in the prompt (0) does not match number of media files (1)" --
  and a stream request was accepted and failed only at its first receive. Such a request is refused when it
  is parsed now ("Cannot continue a message that contains media"), on every path and over HTTP;
  media in an earlier message is unchanged (`CApiVisionTemplate.AContinuedMessageWithMediaIsRefusedByItsCause`).
- **NativeServer's `/tts` takes only audio as the speaker reference** (`patches/0087`, TODO MM11):
  upstream's route handed `speaker_ref` / `speaker_ref_b64` to mtmd's helper as it came, which reads what is
  no WAV, MP3 or FLAC as an image and then as a video -- bytes an HTTP client chose started `ffmpeg` and
  `ffprobe` on the server's machine, and a video left its decoder running (a ffmpeg child, pipes and a
  thread per request) while the request failed with a 500. Such a reference is refused with 400 before the
  helper reads it (`CApiQwen3TtsCloneServer`, both red before).
- **The proc-address lookups of the RPC and CPU backends hold the registry lock** (TODO CC2):
  `rpc_proc<>` (the RPC server's serve, stop and listening check, every `--rpc` registration) and the MoE
  switch's `cpu_proc<>` read ggml's list of backend regs, which an RPC registration on another thread
  extends under `registry_mutex`, without it. No deterministic test: a data race a thread sanitizer would
  report.
- **llama-ffm: a video frame buffer is valid for its call only** (TODO F8): `FfmVideoDecoder` handed a
  `VideoStream` llama.cpp's frame memory as a direct buffer that stayed usable after `readFrame` returned,
  so a stream that kept it wrote into memory llama.cpp had reused or freed. The buffer is bound to an arena
  closed when the call returns; an access afterwards throws `IllegalStateException`
  (`FfmVideoDecoderTest.theFrameBufferCannotBeUsedAfterTheCall`, red before).
- **A request with media that waits for a slot keeps its prompt** (`patches/0086`): a request whose image,
  audio or video the worker tokenizes was tokenized again from cleared fields when it had been deferred for
  want of a free slot, and answered as an empty prompt -- no text, nothing evaluated. Reached by every
  multimodal completion and chat request of the C API, JNI and FFM when the slots were busy
  (`CApiVisionDeferred.AMultimodalRequestThatWaitsForTheSlotIsEvaluatedWhole`, 0 tokens evaluated before).
- **A client that leaves before the first chunk ends its generation** (TODO O3): `OpenAiCompatServer`
  swallowed a failed heartbeat, so a stream whose client went away while its request waited for a slot or
  its prompt was evaluated generated on until its first chunk failed to write. A failed heartbeat cancels
  the stream sink's token now (`ChunkSink.cancellation()`, a default method: a token nobody cancels), and
  `LlamaModelBackend` ends the generation on it. Below it: `jllama_task_release()` on another thread ends a
  receive in flight at its next poll (about a second) with `JLLAMA_STATUS_INTERRUPTED` -- before, the
  receive held its own reference and waited for the task's next result; `CancellationToken.onCancel()`
  runs an action on the cancelling thread, through which `LlamaModel.complete(params, token)` and the new
  `streamChatCompletion(params, sink, token)` / `streamCompletionsOai(json, sink, token)` release their
  task, so a cancel no longer waits for the first token (`CApiReceive.AReleaseFromAnotherThreadEndsAReceiveThatWaitsForTheTask`,
  `LlamaModelTest#aCancelEndsACallThatWaitsForASlot` and `#aCancelEndsAStreamThatWaitsForASlot` with one
  slot held by an endless completion, `OpenAiCompatServerHttpTest#aClientThatLeavesBeforeTheFirstChunkCancelsTheGeneration`
  on four routes; each red before). A `LlamaIterator.next()` that waits when `cancel()` comes from another
  thread ends with `NoSuchElementException` (the receive it waited in ends now;
  `LlamaIteratorCancelTest.cancel_whileNextWaits_endsThatNextWithNoSuchElement`). Not covered: a blocking
  request (the JDK's HTTP server reports no closed connection) and the Ollama NDJSON stream (no heartbeat a
  client would accept).
- **A model that does not chat refuses completions** as llama-server does (501 there): a backbone loaded
  with a projector that generates speech and nothing else (mtmd's capability `chat` false, e.g. a ZONOS3
  pair through `--mmproj`) generated through every completion, chat and infill path of the C API, JNI and
  FFM, from whatever the backbone handed the sampler. Those paths are `JLLAMA_STATUS_ERROR` /
  `LlamaException` now ("does not support chat/completions"); the meta and tokenization still answer
  (TODO CT1). `CApiZonos3.AModelLoadedWithItsSpeechProjectorRefusesCompletionsAsUpstreamDoes`.
- **The `/props` of an attached `NativeServer`** (`patches/0084`) describe its own frontend:
  `cors_proxy_enabled` is false (attach mode answers `/cors-proxy` with 403; it reported the model's
  `--ui-mcp-proxy`), and `--no-ui`, `--ui-agent` and `--ui-config` of the attach argv reach `ui`,
  `ui_agent` and `ui_settings` (they were dropped; the model's own `--ui-agent` / `--ui-config` stay
  where the argv names none). A `--ui-config` that is no JSON fails the start (TODO UP3).
  `CApiServer.TheAttachedServersPropsDescribeItsOwnFrontend`.
- **A boolean JSON schema on the chat path** (`patches/0083`): `"json_schema": true` and a
  `response_format` whose schema is `true` hold the chat answer to an object, as `{}` does there, and
  `false` is an invalid request (the converter's "false schema is not supported"). Both were passed on
  to chat parsers that read only an object schema, so the answer was unconstrained -- `false`
  included. `OpenAiCompatServer` forwards a boolean `json_schema` instead of dropping it (TODO UP1).
  `CApiStructured.ABooleanSchemaIsAnyObjectOrTheCallersFaultOnTheChatPath`,
  `OpenAiRequestMapperTest#aBooleanJsonSchemaReachesTheMappedRequest`.
- **Windows: `--log-prompts-dir` outside ASCII.** The option created its directory and the embedded
  server's HTTP routes wrote each prompt into it through narrow strings, which MSVC reads in the active
  code page inside `java.exe`, and the message of a failed write turned the path back into the code page
  (TODO DC8). `patches/0039` covers both now. `CApiNonAsciiPaths.PromptsAreLoggedUnderANonAsciiDirectory`
  (a Windows job can turn it red; not measured on Windows).
- **A slot file whose LoRA section names an adapter this server has not loaded is refused by the adapter's
  file name.** The refusal quoted the path from the file as it stood -- a file the request names, so a
  crafted one put any bytes into the error a client receives and into the log: the whole path, control
  characters and all, as long as the file. It names the file name only, control characters replaced, at
  most 80 bytes (TODO SEC7, `patches/0021`). `LoraCacheFiles.ARefusalNamesTheAdapterByAShortPrintableFileName`
  (a 5 KB path with an escape sequence and a line break; red before).
- **A raw completion with `messages` reads `logprobs` as the chat path does and refuses the output-parsing
  fields.** `"logprobs": true` reached the completion schema as the alias of `n_probs`, so a token came
  with 1 candidate where the chat path gives 20 (or `top_logprobs`, which the raw path refuses); it gives
  20 now, and an `n_probs` of the request's own still decides. `reasoning_format` and `echo: true`, which
  only the chat path's output parser reads, were dropped without a word and are refused like the other chat
  fields (TODO CT5). `CApi.ARawCompletionWithMessagesTakesLogprobsAsTheChatPathDoesAndRefusesTheOutputParsingFields`
  (red before).
- **A speaker reference too short for the speaker encoder is the request's fault.** A WAV of two or three
  samples passes mtmd's reader and fails the pipeline's input (`Unable to preprocess audio`), which the
  engine answered as `JLLAMA_STATUS_ERROR`, a `500` on the speech routes, as upstream's `/tts` does. A
  failed input that is taken without the request's reference is now `JLLAMA_STATUS_INVALID_REQUEST`
  naming the reference (TODO MM12). `CApiQwen3TtsClone.AReferenceClipTooShortForTheSpeakerEncoderIsTheCallersMistake`
  (red before).
- **A C API chat stream request streams whatever the body says about `"stream"`.**
  `jllama_chat_completions_stream_request` and `jllama_chat_completions_request` took the body's flag as it
  was, and the server streams only when it is true: a body without it gave one envelope holding the whole
  answer -- a `chat.completion` object where every other envelope holds an array of chunks (TODO CT6). They
  stream now, as `jllama_completions_oai_stream_request` always did; the header and `docs/c-api.md` say that
  a chat envelope's `data` is an array of chunks, which may be empty. The raw
  `jllama_completions_stream_request` keeps reading the body's flag: with `false` it is a task posted now
  and received later as one whole result, which `LlamaModel.complete`, `completeWithStats` and the batch
  forms are built on (forced for a few hours on 2026-12-06, which handed them the answer's first chunk;
  `CompleteIntegrationTest`, red then). `CApi.AStreamRequestStreamsWhateverTheBodySaysAboutStream`.
- **A raw multimodal prompt in an array of one is that prompt** (TODO MM5): `"prompt": [{"prompt_string":
  ..., "multimodal_data": [...]}]` was tokenized without the projector and refused as if the model had
  none. It is the object's prompt now, and an array of several prompts is refused naming the count, as
  every request of several prompts is (`CApiVision.AMultimodalPromptInAnArrayOfOneIsTheSamePrompt`, red
  before).
- **`NativeServer.start()` on Android says why it cannot run** (TODO A11): the Android library is built
  without llama.cpp's server, and a start failed with a raw `UnsatisfiedLinkError`. It throws a
  `LlamaException` naming Android before the library is touched (`NativeServerLifecycleTest`, red
  before), and its documentation no longer points Android at `OpenAiCompatServer`, which needs
  `com.sun.net.httpserver`.
- **The AAR checks require `libllama.so` and `libmtmd.so`** (TODO A13): `libjllama` links the shared
  llama and mtmd libraries on Android as on every modular platform, and neither `validate-aar.sh` nor the
  consumer APK check named them, so an AAR without them would have passed and failed at
  `System.loadLibrary` (`test_validateaar.py`, red before).
- **A router worker started through the host's command gets no `serve` argument** (TODO DC7, patch
  `0008`): llama.cpp's unified binary sets `LLAMA_APP_CMD`, and the router put it after the binary path
  of every worker's command line, so with `NativeServer.setWorkerCommand` the host's program got it as
  its first argument. It goes with the binary path now
  (`CApiServer.AWorkerCommandOfTheHostGetsNoSubcommandOfLlamasUnifiedBinary`, red before).
- **An EAGLE-3 or DFlash draft built for a larger target no longer ends the process** (TODO DC5, patch
  `0082`): such a draft names target layers the model does not have, and llama.cpp aborted when it set
  up speculative decoding. The draft is refused with the layer in the log and the model runs without
  speculative decoding, as with any draft that cannot run (`CApiEagle3` and `CApiInkling2`, an abort
  before).
- **A failed model download names its URL without its credentials** (TODO SEC3): the load's error put
  the downloader's message in as it came, and that message names the URL with the password of its user
  part and the signature or token of its query. Every URL in the error keeps its scheme, host, port and
  path now, the rest reads `***` (`CApiDownload.AFailedDownloadNamesItsUrlWithoutItsCredentialsOrQuery`,
  red before).
- **`OpenAiCompatServer`'s command line takes the API key from a file or the environment** (TODO SEC6):
  `--api-key` puts the key into the process list, which every user of the machine can read.
  `--api-key-file <path>` reads one key from a file (a final line break is not part of it; an empty
  file, a file of several lines and a file that cannot be read are refused by name), and without
  either option `LLAMA_API_KEY` from the environment is the key, as llama-server reads it
  (`OpenAiServerCliTest`, red before).
- **`ContentPart.imageBytes` refuses a MIME type llama.cpp cannot read** (TODO MM8): llama.cpp's server
  reads a data URI only of an image, video or audio type, and another type (`application/octet-stream`,
  `text/plain`, a bare `image`) was built into the request and refused there, far from the call that
  named it. The call throws `IllegalArgumentException` now (`ContentPartTest`, red before); the LLM
  Service app refuses such an attachment when it is picked (requirements R12.3).
- **The coding agent's web front end takes `127.<anything>` for a host name** (TODO SEC4). The Host check
  against DNS rebinding counted every name starting with `127.` as loopback, so
  `127.attacker.example` passed it. Only a dotted-quad address in 127.0.0.0/8 counts now
  (`WebServerTest#aForeignHostNameIsTurnedAwayOnLoopback`, red before).
- **A swap of the logger loses no line** (TODO Lg2, patch `0081`). `LlamaModel.setLogger`,
  `jllama_set_log_callback` and the FFM `Jllama.setLogCallback` paused llama.cpp's log worker up to four
  times per call, and the worker discards every line logged while it is paused: with a thread logging
  20000 lines while another swapped, 166 arrived, and between the swaps lines went to the console. The
  worker takes the new logger from its queue now, so a swap returns once every line queued before it
  reached the previous logger and keeps every line logged meanwhile. Opening or closing a `--log-file`
  (a load and its free) did the same and goes through the queue too. Red before: 19834 of 20000 lines
  lost (`CommonLogCallback.ASwapWhileAnotherThreadLogsLosesNoLine`), every line lost around file changes,
  12778 lines on the console through the C API, 25 of 60 load lines through `setLogger`
  (`LlamaLoggerTest#aSwapOfTheLoggerLosesNoLineAnotherThreadLogs`).
- **The OpenCL AAR declares the device's `libOpenCL.so`** (TODO A1). Android 12 and newer give an app
  targeting API 31 or above a vendor library only when its manifest names it (`<uses-native-library>`), so
  `libggml-opencl.so` could not open the ICD in such an app and the model ran on the CPU. The AAR's manifest
  names it, not required (a device without OpenCL still installs the app); `validate-aar.sh` requires the
  declaration (red before on a synthetic AAR, and a locally built OpenCL AAR passes with it).
- **The CPU AAR's `classes.jar` carries no Gradle state** (TODO A2): the jar took every output of the
  task that compiles the AAR's own classes, Gradle's `previous-compilation-data.bin` (24515 bytes) among
  them. It takes the class directory now, and `validate-aar.sh` refuses a `classes.jar` entry that is no
  class, directory or `META-INF/` file (red before on a synthetic AAR; the payload built with a stub
  `android.jar` held the file before the fix and none after, from a clean build).
- **A GPU module compiled by `cl.exe` reads its sources as UTF-8** (TODO CM13). llama.cpp's root sets
  `/utf-8` and `/bigobj` for every directory below it, ggml only for its CPU targets; the modular and the
  module-only builds add ggml before the root, so `ggml-cuda`, `ggml-vulkan`, `ggml-opencl` & co. under
  MSVC were compiled in the code page (the em dash in `ggml-opencl.cpp`'s log strings as 0x97). The
  configure sets both before ggml. Read, not measured: there is no Windows here.
- **A Linux configure without `-DOS_NAME` builds without OpenMP, as the shipped libraries do** (TODO
  CM1). The configure computes `OS_NAME` from `OSInfo` after the point that turns OpenMP off on Linux, so
  the local recipe (`cmake -B build`) and a consumer's source build linked `libgomp` (measured: a fresh
  configure found OpenMP and cached `GGML_OPENMP=ON`, and `OFF` with the fix). Every CI job passes
  `-DOS_NAME` and was not affected.
- **The patch applier patches a source tree that is no git checkout of its own below another work
  tree, and a git setting no longer makes a patched tree look modified** (TODO CM3, CM4). A tree handed in
  with `FETCHCONTENT_SOURCE_DIR_LLAMA.CPP` below an ignored directory of another repository was answered for
  by that repository: `git apply` skipped every path and the stamp said applied, so the build compiled the
  tree unpatched. Git looks no higher than the source tree now. And the stamp's tree fingerprint depended on
  the git configuration (`diff.noprefix`, `core.abbrev`, `diff.algorithm`, `diff.context`,
  `status.showUntrackedFiles`), so a setting changed between two configures failed the second as "local
  modifications that do not match"; the commands pin those settings and leave the abbreviated blob hashes
  out. A build directory an earlier applier stamped is reconfigured as before: a stamp whose fingerprint
  is in the earlier form is rewritten in the new one.
- **The build info of a modular library names its compiler** (TODO CM8): `common_init()` logs
  `build ... with <compiler> for <target>`, and every modular jar said `with   for` -- the configure took
  the C compiler's id in a directory where C is not enabled. It takes the C++ compiler's now, and the
  configure fails when the generated `build-info.cpp` names none (red before the fix: `LLAMA_COMPILER = " "`).
- **An edit of `jllama_api.h` reaches the natives directory with the next build** (TODO CM12); it was
  copied once at the first configure.
- **On Android the loader names the `llama-android` AAR instead of extracting a natives jar** (TODO Ld9). When
  `System.loadLibrary` found no library, it tried the natives jars, whose `libjllama` carries no run path (bionic
  resolves its siblings and the CPU modules by soname in the app's native-library directory), and its error told
  the app to add the natives jar of the platform. It refuses that branch now and names the AAR; the README no
  longer offers the `cpu-android-*` jars for "other Android JVM setups".
- **An RPC server restarted with fewer devices ends no process** (TODO R7). ggml-rpc numbers an endpoint's
  devices once, when it first registers it, and ggml cannot unregister one: a server restarted on the same
  port with fewer devices kept them all registered, and the first command for an index it no longer has ended
  the process (`RPC_STATUS_ASSERT`). The registration of a load with `--rpc` refuses it by name now (the
  devices it serves and the number registered); a server with more devices than before is accepted.
- **The C API's and FFM's RPC serve refuse a host that is no IPv4 literal** (TODO R9). ggml-rpc binds with
  `inet_addr`, so `localhost` returned at once as a server that never listened (`JLLAMA_STATUS_ERROR`, a
  `LlamaException`); it is `JLLAMA_STATUS_INVALID_ARGUMENT` naming the host, an `IllegalArgumentException`
  in FFM, as `RpcServer` refuses it. `FfmRpcServer.serve` takes `threads` 0 as the default again (half the
  hardware threads), which it promised and the C API refused since it requires at least one thread.
- **Fine-tuning a graph that subtracts or divides by a broadcast learned row or column** (TODO Tp4,
  `patches/0080`, `patches/0044`): ggml gave the smaller source a gradient of the result's shape and ended the
  process; it sums it back now, as for ADD and MUL. A GET_ROWS of a tensor with more than two dimensions, which
  ggml cannot differentiate, is refused by name instead of ending the process.
- **An evaluation-only training epoch of a model ggml cannot differentiate fails, not the process** (TODO Tp3,
  `patches/0044`). `llama_opt_epoch` with `idata_split` 0 -- upstream's C API, which the library jars ship --
  builds the backward graph for its evaluation steps too, and a mixture of experts ended the process there;
  `llama_opt_error()` names the op now, as for a training step.
- **Stopping a `NativeServer` while it downloads its model ends the download** (TODO N3, `patches/0079`). A server
  started with `--model-url` or `-hf` downloads after it listens and installed its shutdown handler only after the
  load, so `stop()` (and `jllama_server_stop`) waited for the whole file. The download is cancelled at its next
  progress report now, `/models/sse` reports it failed, and no model file is written.
- **A logger set while a model loads stays the logger** (TODO Lg9, `patches/0041`). The fit a load starts with
  demotes llama's lines through a logger of its own and put back the one it started from at its end, also
  when `LlamaModel.setLogger` (or `jllama_set_log_callback`) had set another one on a thread in between: in a
  process that had not loaded a model before, llama's and ggml's lines then went to stderr past the Java logger
  until the next load.
- **A JSON schema's `allOf` over strings, arrays, booleans, enums or consts is held to the schema** (TODO M2,
  `patches/0078`). The grammar converter merged an `allOf` only when every part was a number and fell back to
  the grammar of an empty object otherwise: `{"allOf":[{"type":"string","minLength":2},{"type":"string","maxLength":5}]}`
  held the model to `{}`, and so did a string that is also an integer or two enums without a common value. The
  parts of one type are merged now (lengths, item counts, the values every enum admits), and an `allOf` no value
  satisfies is refused by name -- an invalid request (`400`, `InvalidRequestException`) on the request paths;
  two patterns, two formats or two items schemas are refused as unsupported.
- **An RPC server's tensor cache holds whole tensors** (TODO W1, `patches/0077`). A server with a cache
  directory set a tensor from its cache file without checking the file: one a full disk or a stop cut
  short set only the first part, and the model answered with weights that were not its own. A file that is
  not its tensor's hash is a miss now and is removed, a tensor is cached through a file renamed after a
  checked write, and the cache directory is read as UTF-8 on Windows, where one outside ASCII cached nothing
  (`CApiRpc.ACachedTensorWhoseFileWasCutIsSentAgain`).
- **A speaker reference that is no audio starts no decoder** (TODO S11). mtmd's helper reads a file that
  is no WAV, MP3 or FLAC as an image and then as a video, which starts ffmpeg on bytes the caller chose
  (an HTTP client through `/tts`'s `speaker_ref_b64` or `/v1/audio/speech`); the engine refused such a
  reference only afterwards. It checks the first bytes before the helper sees them now
  (`CApiQwen3TtsClone.AReferenceThatIsNoAudioIsRefusedWithoutStartingADecoder`).
- **A context llama.cpp refuses names its reason** (TODO B5). `llama_init_from_model()` refuses some
  settings before it builds a context and logs them under its own name -- a quantized V cache without
  flash attention, a ubatch of no tokens for an embedding context, cache types the model does not take --,
  which the load reported as "could not load model from given file path" alone. The load appends the
  reason now, as it did for a context whose constructor threw
  (`CApiLoadErrors.AContextLlamaCppRefusesNamesItsReason`).
- **Block drafts fit the draft batch** (TODO B3, `patches/0076`). DFlash, DFlash2, DSpark and LiliCorr
  drafts put one block of the drafter's length per drafting slot into one decode of the draft context,
  ignoring the slot's share of the batch: two slots on `-b 5` ended the process ("failed to add token"),
  and a draft ubatch smaller than a block drafted nothing. Each block is cut to its slot's limit and to
  the room of one decode, and a block that does not fit waits its turn
  (`CApiInkling2.TwoSlotsDraftingBlocksIntoASmallBatchAnswerAsEachAlone`,
  `ADraftWhoseUbatchIsSmallerThanABlockDraftsWhatFits`).
- **`--embd-normalize` and a request's `embd_normalize` take effect** (found with TODO K11). Both engine
  paths -- `LlamaModel.embed(String)` / `jllama_embed` and `handleEmbeddings` / `jllama_embeddings`, which
  `embed(Collection)` and the servers' embedding routes use -- built their tasks with the default
  normalisation (2, Euclidean), whatever the load or the request named; upstream's handler reads both. They
  take the load's normalisation now, the request's overriding it, and an `embd_normalize` that is no
  integer is an invalid request (`CApiBert.TheNormalisationOfTheLoadReachesEverySingleEmbedding`, which
  also holds a text of a batch to the vector of the single call; `LlamaEmbeddingsTest`).
- **A `NativeServer` whose port is taken fails its `start()`** (TODO N4, `patches/0075`). The start returned
  before the server had bound its port; a port another program held gave a server that ended a moment
  later, and the next start in the process was refused as "another NativeServer is already running". The
  start (`jllama_server_start`, `jllama_server_start_attached`, `NativeServer.start()`,
  `FfmNativeServer`) waits until the server listens now -- before its model loads -- and fails with a
  `LlamaException` / `JLLAMA_STATUS_ERROR` naming the address otherwise
  (`CApiServer.AServerThatCannotListenFailsItsStartAndTheNextOneStarts`, `NativeServerTakenPortTest`).
- **What `configure()` set holds after a wake that an HTTP request made** (TODO P5). A model with an
  idle timeout builds its context again from the load-time parameters when it wakes; the engine applied
  the configured threads and slot similarity again only at its next own call, and from the caller's
  thread while the inference thread could be decoding, so an attached `NativeServer` that a request woke
  ran on the load's values. A sleep callback registered before the server's routes applies them on the
  inference thread, after the reload, at every wake (`EngineTuning.WhatConfigureSetHoldsAfterTheIdleSleep`,
  its queue-woken half red before).
- **An empty log file name closes the log file and owns that** (TODO B6). llama.cpp's parse applies
  `LLAMA_ARG_LOG_FILE` set to an empty value, and `--log-file ""`, by closing the log's file; the engine
  took the variable for unset and dropped the option, so the model that had opened the file still owned
  it, and a later load naming the same file found it open, kept it closed and logged nothing into it.
  Both are a load without a log file now, owning that, and `--log-file ""` closes the file as llama.cpp
  does (`CApiLogFile.AnEmptyLogFileNameClosesTheFileForEveryHolder`, red before; the variable's
  half on POSIX only, since Windows' C runtime removes a variable set to an empty value).
- **The loader takes a process for a musl one only when it maps musl's C library** (TODO Ld13).
  `OSInfo.isMusl` looked for "musl" anywhere in the paths of the mapped files, so an application under
  a directory such as `~/muslim-notes/` made the loader look for natives under `Linux-Musl/`, which no
  natives jar has, and the load failed. Only a file named `ld-musl-*` or `libc.musl-*` counts now
  (`OSInfoTest.onlyMuslsOwnLibraryMarksAMuslProcess`, red before).
- **`JllamaStreamingChatModel` publishes its events as a `Flow.Publisher`** (TODO K4).
  `chat(ChatRequest)` returned langchain4j's default publisher, which fails with
  `AsyncNotSupportedException`, and `StreamingChatModelHelper.chatAsync`, which subscribes to it, failed
  with it. The publisher is cold (a generation per subscriber, on a daemon thread), hands out events as
  far as they are requested, ends with `CompleteResponse` and `onComplete` or `onError`, stops the
  generation on a cancel and treats a subscriber whose `onNext` throws as cancelled
  (`JllamaStreamingChatModelPublisherTest`, every case red before). The blocking adapter's
  `chatAsync` keeps langchain4j's default (README).
- **`jllama_rpc_server_serve` refuses a thread count below 1** with `JLLAMA_STATUS_INVALID_ARGUMENT`
  (TODO C13), as `RpcServer` and upstream's `rpc-server` do. ggml-rpc takes the count as a `size_t`, so
  0 and -1 served the CPU device with 0 and `SIZE_MAX` threads (`CApiRpc.AThreadCountBelowOneIsRefused`,
  red before). `FfmRpcServer.serve` goes through the same check.
- **The Anthropic and Responses routes of `OpenAiCompatServer` keep deferred tools and tool
  references** (TODO O5). A tool with `defer_loading` lost the flag in both translators, so the model
  was offered it like any other tool, and a `tool_reference` block of an Anthropic `tool_result` (a
  tool search naming a deferred tool) was dropped with the rest of the parts. The flag goes next to
  `type` (Anthropic) or into the function (Responses), and the block becomes a `tool_reference` part
  naming the tool, as upstream's converters write them since b11940
  (`AnthropicApiSupportTest.deferredToolsAndToolReferencesAreKept`,
  `ResponsesApiSupportTest.aDeferredFunctionToolKeepsDeferLoading`, both red before).
- **`OpenAiCompatServer` forwards the llama.cpp fields of a chat request** that upstream's chat
  parser copies into the request (mirostat, the DRY fields, `samplers`, adaptive-p,
  `t_max_predict_ms`, `reasoning_format`, `continue_final_message`, `add_generation_prompt`,
  `preserved_tokens`, `lora`, `post_sampling_probs`, `return_tokens`, `timings_per_token`,
  `n_discard`, `n_indent`, `sse_ping_interval`, `backend_sampling`); they were dropped, so a request
  sampled differently than on llama-server. The Anthropic and Responses routes get them in `extra_params`, which
  goes through the same mapper. A value upstream refuses is a `400`, as are the samplers
  string form and a sampler name without a constant.
- **Kotlin: `completeSuspend` cancels the generation whatever thread the caller runs on.** The token
  was cancelled only when the cancelled `await()` resumed, which needs the caller's dispatcher: a
  single-threaded one whose thread was busy never ran it, and the generation went on. It is
  cancelled from the thread that cancels the caller now, and a `Job` in the given context no longer
  takes the generation out of the call (the call returned while it still ran).
- **langchain4j streaming: the context overloads and `streamingHandle().cancel()`.** The partial
  events went to the old overloads only, so a handler overriding `onPartialResponse(PartialResponse,
  PartialResponseContext)` (and the thinking and tool-call counterparts) got nothing, and
  `cancel()` threw `UnsupportedFeatureException`; it stops the native generation now. A streamed
  answer without text and tool calls has the text `""`, as the blocking adapter gives it (was
  `null`), and an `AiMessage`'s `thinking()` goes back into the history.
- **A router's worker command takes tokens with spaces** (`NativeServer.setWorkerCommand`, the new
  `jllama_server_set_worker_argv` and `FfmNativeServer.setWorkerCommand(List)`): a JDK under
  `C:\Program Files` or a classpath entry with spaces was refused (Java) or cut in two (the C API's
  whitespace-split command). The library keeps the command itself instead of setting
  `LLAMA_SERVER_WORKER_CMD`, whose `setenv` raced with the environment reads of a load on another
  thread.
- **`OpenAiCompatServer`'s error bodies are llama.cpp's**: the HTTP status as the integer `code`
  (was `null`), `authentication_error` for a missing or wrong API key (was `invalid_request_error`),
  and a prompt larger than the context is `exceed_context_size_error` with `n_prompt_tokens` and
  `n_ctx`, so a client can shorten its history by them.
- **The typed chat API keeps the assistant's reasoning.** A `ChatMessage` parsed from a response
  carries its `reasoning_content` (`getReasoningContent()`, `withReasoningContent(String)`), and the
  history sends it back, so a template that renders the thought of an earlier turn (Qwen3 after a
  tool call) renders the prompt the model saw; before, the next round's prompt lost it.
- **`OpenAiCompatServer`: `POST /infill` with `"stream": true` is refused with `400`** instead of
  being answered as one JSON object where the client reads a stream (llama.cpp's own server streams
  it; this server answers an infill whole). `"stream": false` is answered as before.
- **langchain4j: a tool result with an image or several parts no longer fails the request**
  (`ToolExecutionResultMessage.text()` throws for those; the contents are mapped as parts), both
  adapters report `RESPONSE_FORMAT_JSON_SCHEMA`, so `AiServices` sends a structured output's schema
  instead of describing it in the prompt only, and `llama-langchain4j` no longer brings the core's
  `slf4j-simple` binding to the application's classpath.
- **An RPC server of the C API or `llama-ffm` caches tensors again in a directory that did not exist**:
  ggml-rpc creates nothing and cached nothing there; `jllama_rpc_server_serve` creates the directory
  and refuses one it cannot create (the Java `RpcServer` created it already).
- **An importance matrix of a weight multiplied whole and by its experts counts every expert**: the
  run wrote past the end of the weight's one count when an expert product followed a whole one; an
  input that is not contiguous float rows fails the run by the weight's name instead of being read
  as floats.
- **A speech to speech projector (Moshi, Hibiki) is refused when `TextToSpeech` loads it**, naming it;
  it loaded and every synthesis was refused as an invalid request (400). A pipeline that refuses its
  input for no option the request set is a server error now, not the request's fault.
- **A speech synthesis's temperature reaches the backbone's token sampler** too, as llama.cpp's `/tts`
  applies it; it reached only the pipelines that sample audio frames. Without a temperature nothing
  changes.
- **An integer schema's bounds are read whole**: `exclusiveMinimum` next to `minimum` (and the maxima)
  was ignored, a bound beyond 64 bits (`1e30`) was undefined behaviour that admitted every integer on
  x86, and an exclusive bound at the end of the range overflowed (`patches/0042`).
- **A speech backend that answers no WAV file is a server error**: the speech routes of
  `OpenAiCompatServer` answered it as the request's fault (400) when raw samples were asked for.
- **`OpenAiCompatServer`'s `/tts` and `/v1/audio/speech` read their fields as llama.cpp's `/tts` does**:
  `temperature`, `top_p` and `top_k` out of range are clamped instead of refused, `n_predict` below -1
  is refused, a seed up to 4294967295 is taken, and an integer sent as a string is read.
- **A second class loader that loads jllama is told why it fails**: the JVM gives a native library to
  one class loader, and its "already loaded in another classloader" now comes with the fix (load the
  jars through a class loader both share).
- **Two JVMs of one build starting at the same time on Windows**: the second one's move of a natives file
  onto the copy the first had just loaded (and locked) failed its start; the loader now takes the copy in
  place when it is the same bytes.
- **A fine-tuned model keeps its context length**: llama.cpp wrote the training window into the model,
  and the trainer's output claimed it as its `context_length` (256 for a model of 128 positions, the
  window for a long-context model). `patches/0074` keeps the window in the training context.
- **`/v1/messages` honours `tool_choice.disable_parallel_tool_use`** of the embedded server: it becomes
  `parallel_tool_calls` false (`patches/0048`), as `OpenAiCompatServer` already did.
- **A slot file without a LoRA section is kept by a server whose adapters are all at scale 0**: it was
  labelled with no adapters, which the next task (one adapter at scale 0) did not take as equal and
  cleared (`patches/0021`).
- **A JSON schema with a part no value satisfies is refused only when every value needs that part**:
  a nullable integer whose range is empty, an optional property, an alternative of an `anyOf` or a type
  list, and the items of an array that may be empty are cut out of the grammar instead of refusing the
  schema (the first form of `patches/0042` refused all of them).
- **Chatterbox Multilingual without a language speaks without a language tag**: the library passed
  "english" to every pipeline without a `tts` template, which Chatterbox Multilingual put in front of
  the text as "[english]", no language code it knows. An empty language now reaches the pipeline empty;
  llama.cpp still takes "english" for Qwen3-TTS.
- **A lookup cache whose counts reach the limit is saved again** (`--spec-type ngram-cache` with
  `-lcd`): a count at `INT32_MAX` wrapped when the run's counts were added at the model's free, and the
  save asserted on the negative count, ending the process. `patches/0073` saturates the counts.
- **A second model naming the same `--log-file` goes on in it instead of emptying it**, and a log file
  that cannot be opened for writing fails the load naming it (it was ignored, and the model ran without
  the log asked for).
- **`embed()` and `rerank()` on a model without that capability refuse before waking it** from its idle
  sleep (`--sleep-idle-seconds`): they loaded the whole model again only to refuse.
- **The natives loader tells builds apart by more than the llama.cpp tag**: a GPU module jar must record
  the same `jllama.version` and `patches.sha256` as the library jar it joins (the patches change ggml),
  and the extraction directory is keyed by the build file next to the library too, so two builds that
  differ only in ggml no longer share one directory. A start also removes the interrupted copies
  (`*.<digits>.tmp`) a killed JVM left in its kept directory once they are ten minutes old.
- **An importance matrix and a quantized model name the calibration texts by their file names only**:
  a merge passed the datasets of a matrix another tool wrote through, paths included, and a file name
  with a backslash was cut there on Linux and macOS.
- **A batch of many inputs is answered and interrupted in time in proportion to its size**
  (embeddings, rerank, and every request the embedded server cancels): llama.cpp's result queue looked
  for each result's task by walking every waiting task, and cancelling a batch removed each task with a
  pass over the whole task queue -- 8192 pending inputs took 9.9 s to cancel, holding the lock the
  server loop waits for; an interrupted batch of 4096 inputs returned 2-4 s after the interrupt on
  Windows. `patches/0072` makes both linear.
- **An importance matrix carries the activation sums the quantizer's target search reads**
  (`jllama_imatrix`, `LlamaQuantizer.computeImportanceMatrix`): the file has the column sums of the
  activations (`.in_sum`) next to their squares, as `llama-imatrix` writes them, and a merge adds them up
  instead of dropping them (a legacy input, which has none, drops them, as upstream does). A run without a
  thread count takes the physical cores, as `llama-imatrix` does, instead of a context's default of 4.
- **A second RPC server in one process is refused instead of taking over the first**
  (`jllama_rpc_server_serve`, `RpcServer`, `FfmRpcServer`): ggml keeps one server per process in globals,
  and a second serve while one ran took over its client slot and cleared the stop flag, after which the
  stop waited 30 s and failed. A serve while another runs that no stop is for is now
  `JLLAMA_STATUS_ERROR` ("an RPC server already runs in this process"); a serve that starts while a stop
  ends the running one (a restart on the same port) waits until that one has returned and then serves,
  where it bound too early and failed before.
- **`parallel_tool_calls: false` holds for a JSON call between per-call tags** (Hermes, Qwen2.5 and every
  template of that shape, which llama.cpp's automatic parser reads): its grammar admitted any number of
  calls, and CI's Qwen2.5-1.5B answered `tool_choice` `required` over two tools with a call to each.
  `patches/0065` admits one call unless parallel calls are on (the template's default when the request does
  not say).
- **`FfmLlamaModel`: a call made while `close()` waits for the calls in flight is refused at once**
  instead of waiting for the close (for ever while an attached server runs), and a stream closed then
  returns; a close whose interrupt fails still frees the model and releases a second close.
- **`--spec-draft-n-max 0` next to a decoder that drafts is refused at load** (and at an embedded
  server's start) instead of ending the process at the first generated token: the server sizes its outputs
  for one token per slot, and the draft pushes a token before it reads the limit.
- **A slot file may not be named after a Windows device** (`NUL.bin`, `con`, `COM1`, ...): on Windows the
  save opened the device and reported success without a file. `patches/0066` refuses such a name on every
  platform, as llama.cpp already refuses a trailing dot or space.
- **Freeing a model right after its load no longer can hang**: `start_loop()` sets its running flag
  without looking at it, so a stop that landed between the worker's ready signal and the loop was lost and
  `jllama_model_free` (`LlamaModel.close()`) waited for ever. The free now stops the loop until the worker
  reports that it returned.
- **An output name of up to 255 bytes is written**: the quantizer, the imatrix and the trainer write next
  to the target under its name plus about 30 bytes, which a file system refused for a name of more than
  ~220 bytes (the trainer after its whole run). The temporary name keeps as much of the target's name as
  fits, and on Windows stays shorter than MAX_PATH wherever the target is.
- **YuE2 and MiniMax Music 3 get their training context**: the TTS engine gave every backbone 8192
  positions, so a real YuE2 (trained on 24576) failed every synthesis ("yue2 needs a context of 24576
  positions per sequence") and a song of Music 3 was cut at 8192. Their pipelines (read from the mmproj's
  projector type before the backbone loads) now get the context the backbone was trained with; the others
  keep 8192 -- also Chatterbox, whose backbone declares classifier-free guidance with 131072 positions.
- **A log callback that sets the logger or loads a model is refused instead of hanging or ending the
  process**: the callback runs on the logger's own thread, which a swap of the callback stops and every
  log line passes through. `LlamaModel.setLogger`, `Jllama.setLogCallback` and the C API's log, load,
  server and file-writing functions throw `LlamaException` (`JLLAMA_STATUS_ERROR`) from a callback; a
  model closed from a callback is freed on a thread of its own. Before, the JVM hung, or ended at the next
  swap of the logger (`std::terminate`).
- **A model whose hyperparameters are out of range fails its load instead of ending the process**: a
  block count of 0 or above 512, more MTP layers than blocks, experts without a used count, too many
  experts or an unknown classifier activation -- in the file or through `--override-kv` -- reached a
  `GGML_ASSERT` of llama.cpp's loader. `patches/0067` turns those checks into a load error naming the key.
- **A slot save that fails part way keeps the file that was there**: the save emptied a slot file of that
  name first and left a cut one on a full disk -- cut after its state, it read as a whole file without its
  checkpoints and its LoRA section. `patches/0068` writes the slot file under a name of its own and renames
  it over the target once it is whole.
- **`OpenAiCompatServer` ends the stream of a client that stopped reading**: its next write waited for
  room in the socket's buffers for ever, holding the stream's lock, and the stream's heartbeats waited for
  that lock on the shared heartbeat pool, so enough stalled clients stopped the heartbeats of every
  stream. A write that waits longer than `OpenAiServerConfig.Builder.writeTimeoutMillis` (one minute) ends
  the stream, and the generation stops as for a client that went away; a heartbeat no longer waits for a
  write in progress.
- **`OpenAiCompatServer` closes a request whose body does not arrive and refuses a body of too many JSON
  values**: a client that sent its headers and then stopped held a request thread for as long as it kept
  the connection open (the pool is unbounded), and 15 MB of empty objects became a Jackson tree of about
  500 MB. A body read that takes longer than `readTimeoutMillis` (one minute) ends the connection, and a
  body of more than two million JSON tokens is answered with 413.
- **An RPC server that accepts the connection and never answers no longer hangs the process's loads**:
  the load that names it fails after 10 seconds (`GGML_RPC_HELLO_TIMEOUT_MS`, `patches/0070`), and other
  loads no longer wait for it (the registration connects outside the RPC registry's lock).
- **An HTTP request that cannot wake a sleeping model ends with a server error instead of the process**:
  with `--sleep-idle-seconds`, a model file moved while the model slept ended the JVM at the next request
  to an attached or classic `NativeServer` (`patches/0071`); the server stays asleep, answers 500, and
  the next request tries again.
- **An interrupted model is not woken from its idle sleep**, and a stream request that an interrupt
  meets before it returns is refused (`JLLAMA_STATUS_INTERRUPTED`) instead of answering a task nobody
  would receive.
- **`jllama_rpc_server_stop()` without a serve is a no-op in a C host of a modular build** also as its
  first call; it failed resolving the RPC module's entry point before the modules were loaded.
- **A streamed task is received on one thread at a time**: a second receive of the same task while
  another thread waits for its next result is `JLLAMA_STATUS_ERROR` (a `LlamaException` in Java); two
  receives called the same reader concurrently before.
- **An interrupt or close ends a batch of embeddings or rerank results that keep coming**: such a batch
  ran to its end after `jllama_model_interrupt` / `LlamaModel.close()` and answered OK; it is cut at the
  next result now.
- **A ubatch too small for a draft's recurrent-state rollback fails the load instead of the process**:
  Qwen3.5, Inkling 2 and the other models that roll their state back for a rejected MTP, EAGLE-3 or DFlash
  draft keep the draft length + 1 tokens of a sequence in one ubatch, and llama.cpp asserted that at the
  first decode (`-ub 4` with the default draft of three tokens, `-b 4`, a long draft in a small context).
  `patches/0069` refuses such a context; the load fails naming `n_ubatch`.
- **ggml's graph allocator re-plans a graph whose leafs of the same size swapped places**:
  `patches/0020` compared each leaf slot by size only, so two such leafs each took the slot planned for the
  other, and a leaf could share its memory with a node computed before the leaf was read. The slot now
  records which leaf it was planned for.
- **A refused speech delivery names what the request asked for**: Kokoro and tiny-voca take a speed and
  no loudness, which only ZONOS3 takes; the refusal said "does not support speed or loudness" whatever
  was set. The TTS documentation names the pipelines that read the speed, the loudness and the audio
  frame temperature, and the sample rate and channels a pipeline writes (not always 24 kHz mono).
- **`OpenAiCompatServer`'s `/v1/responses` refuses a content part it cannot read** with 400 and
  upstream's message: a part of another type, `input_text` without `text`, an assistant `output_text`
  without `text` or a `refusal` without `refusal` was dropped, and the model answered the rest.
- **`LlamaModel.completeAsync(parameters, token)`: a future cancelled before its call started leaves
  the token usable.** Nothing reset it, so the next call with that token returned "" at once; the call
  is now skipped and the token left as it was, and a cancel that arrives after the call's own reset is
  reset when the call ends.
- **`InferenceParameters.withContinueFinalMessage` works**: llama.cpp refuses a continuation next to a
  generation prompt, which is on by default, so every chat request with it failed. The continuation setters
  now also write `add_generation_prompt: false`; `withAddGenerationPrompt(boolean)` sets it on its own.
- **A quantization while another thread loads a model no longer loops llama's logger.** The quantizer makes
  the engine's logger llama's logger, forwarding to the logger it finds; inside a load's fit scope that is
  the fit's (patches/0041), which forwards back to the engine's, and the next log line went round for good
  -- the process hung (tail calls) or overflowed its stack, also after the load. A line that comes back to
  the engine's logger on the same thread now goes on to the logger before it.
- **An lfm2-d1-omni decision with an image or a clip** is answered again: patches/0054 refused the media the
  decision code tokenizes alone before it appends the text ("a multimodal prompt must have text after its
  last media marker"); those two calls skip the check now.
- **A sleeping model that cannot be woken is no request error on the chat paths**: its file gone, a chat
  completion, a chat stream, `applyTemplate` and a raw completion with `messages` answered
  `JLLAMA_STATUS_INVALID_REQUEST` (`InvalidRequestException`, HTTP 400) where a completion answers an error.
- **`OpenAiCompatServer`**: a rerank answer names the server's model when the request names none, as
  llama.cpp's does; the completed response of a Responses stream lists its items in the order of their
  `output_index` (the reasoning item came first even when the text did).
- **The C++ test build fetches GoogleTest as its release archive** (v1.18.0, pinned by SHA-256, the same tree
  as the commit it was cloned at) instead of cloning it: on the macOS runners the clone failed in two runs in
  a row ("could not read Username for 'https://github.com'") while llama.cpp cloned in the same configure.
- **A CPU work buffer that cannot be allocated is not freed twice in a GCC 15 build either
  (`patches/0051`).** The patch reset the work buffer's pointer and size before a plain `new[]`, so that a
  `std::bad_alloc` the trainer catches did not leave the pointer at the deleted buffer. GCC 15 drops those
  stores (`-fassume-sane-operators-new-delete`, its default), and in a build with it the next compute wrote
  into the freed buffer and freeing the backend ended the process with "double free or corruption" -- found
  by the first CI run on GitHub's Ubuntu 26.04 runner image (GCC 15.2), where
  `CApiTrainer.ACpuWorkBufferThatCannotBeAllocatedIsNotFreedTwice` failed, and reproduced in an Ubuntu 26.04
  container. The buffer now comes from a nothrow `new[]`, the pointer is set from its result and the
  exception is thrown afterwards. The shipped Linux natives are built with GCC 14 (manylinux_2_28), the other
  platforms with clang or MSVC, so no published library carried it; a build from source with GCC 15 did.
- **Repeated model options keep every value**: `ModelParameters.setLogitBias` and `setDrySequenceBreaker` add an
  option per call, and `setOverrideKv` appends to the CSV list llama.cpp reads (a `str` value with a comma stays
  one override). Each call replaced the previous one, so only the last bias, breaker or override reached
  llama.cpp, although the Javadoc of `setOverrideKv` promised it could be given several times.
- **Every model load replaces the default DRY sequence breakers** (`patches/0064`): llama.cpp remembered in a
  `static` that `--dry-sequence-breaker` had cleared its defaults, so only the first load of the process cleared
  them and every later one kept them in front of the breakers it named.
- **A MoE model whose tokens name one expert in several slots computes right over repacked CPU weights**
  (`patches/0022`): an expert's row map held one row per token, and the rows past it landed on the next
  expert's -- for the last expert past the map (a heap overflow in upstream's form). Since llama.cpp b12557 a
  token may name an expert more than once.
- **The trainer reads its configuration as typed values** (`jllama_finetune`, `LlamaTrainer`, the FFM
  `Jllama.finetune`): an integer key takes a JSON integer of int's range and a float key a number a float
  holds, and any other value is refused by its key. Before, an `n_ctx` of 4294967552 wrapped to 256 and
  trained, 2.5 epochs were 2 and `true` 1, a float beyond a float's range was cast (undefined), and a value
  of another type was refused without naming its key.
- **The trainer's "too few tokens" names a corpus that trains**: the minimum counts the windows a
  validation split needs to leave one to train on -- two under the default `val_split` 0.05, i.e. 513
  tokens for a context of 256 where 385 was named, and a corpus of 385 tokens was then refused again for
  its split.
- **The C++ tests compile on Windows again**: three tests named a variable `small` or `OUT`, which the
  Windows headers define as macros (`rpcndr.h`, `minwindef.h`); both Windows C++ jobs failed to compile
  `test_c_api.cpp`.
- **A build from a shallow llama.cpp clone names the pinned number in its build info, and is held to the
  pinned commit.** A shallow clone's commit count is its depth: built with
  `-DFETCHCONTENT_SOURCE_DIR_LLAMA.CPP=<git clone --depth 1>` (patched with
  `cmake/apply-llama-patches.cmake`, which FetchContent does not run for a tree handed in),
  `LlamaModel.getLlamaCppBuildInfo()` reported `b1-<hash>` and `NativeLibraryLoadSmokeTest` failed, while
  the pin check skipped the tree, so a shallow clone of another commit was not refused either. A shallow
  tree's build info now takes its number from `JLLAMA_GIT_TAG` and its commit from the tree's HEAD (the
  pinned commit when FetchContent checks it out), as an archived source tree already did, and the pin check
  compares the tree's HEAD with `JLLAMA_GIT_COMMIT` instead of counting: a shallow tree of another commit
  fails the configure as a full clone does. Git is asked whether a tree is shallow, so a worktree or a
  submodule (whose `.git` is a file) counts too; before, the pin check counted such a shallow worktree and
  failed with its depth. Measured with depth-1 clones: b13016 handed in `b1-fac2b15` before,
  `b13016-fac2b1567` after (static and modular configure, also as a worktree); b13015 handed in under the
  pin b13016 configured as `b13016-db7654fe6` before and is refused now, as is a stale b13015 tree in
  `_deps` with `FETCHCONTENT_FULLY_DISCONNECTED`, which was labelled `b13016-fac2b1567`.
- **An audio request to Ultravox v0.5 does not end the process at llama.cpp b13013 and later**
  (`patches/0063`). llama.cpp stacks eight encoder frames of a 30 s chunk into one token and padded them
  with a bit-mask rounding that is right only for a power of two: Ultravox's stride of 1280 x 8 kept 187
  rows and dropped the last 80 ms. Since b13013 llama.cpp counts as the reference does, 188 tokens, and the
  encode of every chunk aborted ("Invalid number of output tokens", measured with CI's Ultravox pair). The
  frames are padded by division: 188 tokens, the clip's last 80 ms included, one prompt token more per 30 s
  chunk than before.
- **A speech pipeline's refusal names its reason, and libmtmd's lines reach the log callback in a process
  that only speaks.** libmtmd refuses inside a pipeline (a speed out of range, b13013's limits) by logging
  the reason and failing the call, and the TTS engine answered "failed to read generated audio output"
  alone; in a process that had loaded no model with a projector, libmtmd's lines went straight to stderr,
  past `LlamaModel.setLogger` and the C API's log callback. The engine points libmtmd's logger at
  common_log, as llama.cpp's server does, before every synthesis (every model load resets it), and
  appends the first error line of the synthesis to its message
  ("... (encode_kokoro: the utterance has 3597 frames, at most 2048 are allowed, split the text or raise
  the speed)").
- **A chat with an image, a clip or a video works through the C API, JNI and FFM at llama.cpp b13000 and
  later** (`patches/0062`). llama.cpp gives every chat request a media marker of its own since b13000, and
  the engine, which hands a multimodal prompt to the server's worker as text, split it at the
  process-wide marker: every chat request with media, and every raw completion whose `messages` carry
  media, would have failed. The worker now takes the media from the chat session's marked parts, as
  llama.cpp's own chat route does, so the model's `media_marker` typed into a message is text (at b12979 it
  was a media slot, and the request was refused for a marker without an image). `applyTemplate` still
  names the media with the model's `media_marker`, so its output remains a raw multimodal prompt.
- **A top-down BMP is read again** (`patches/0061`). A BMP whose height is negative stores its rows from
  the top (Windows' clipboard, several screenshot tools). stb_image 2.34, which llama.cpp vendors since
  b12861, compares that height unsigned against its maximum and refused every such file as "bad size", so a
  chat or completion request with one was an invalid request. The height is compared signed again; a height
  of 0 or beyond the maximum is still refused.
- **Stopping an attached `NativeServer` does not wait for a request whose client still waits for its
  generation** (`patches/0060`). A handler waits for its result polling whether its connection is closed,
  and the stop of the HTTP server joins its workers; a blocking request with context shift and no token
  limit kept its worker, and so the stop, for as long as the model generated -- for ever. Upstream ended
  it at b12900 for a server that runs its own model (the result queue is terminated), not for one
  attached to a model that keeps running. cpp-httplib's `is_connection_closed` now answers true once the
  server stops, the handler returns and its task is cancelled.
- **A chat answer held to a format works on a SentencePiece vocabulary that joins its space prefix with
  the first character of the generation prompt** (`patches/0059`). llama.cpp feeds the template's
  generation prompt to the grammar of a `response_format`, a `json_schema`, a server `--json-schema` or a
  required tool call, and drops a first token that starts with a space the prompt lacks; a Llama
  vocabulary spells `<|im_start|>` (llama.cpp's chatml fallback) starting with the piece ` <`, so the `<`
  went with the space and every such chat request failed with "Failed to initialize samplers" --
  measured with CI's AMD-Llama-135m draft model. The grammar is now fed the token of the rest of that
  piece. Guards: `CApiStructuredSentencePiece` (a generated vocabulary with the piece ` <`) and
  `ServerJsonSchemaIntegrationTest` (the draft model over JNI), each red before.
- **Three more review findings (2026-11-30), each with a test that was red before.** A tool whose
  parameter schema admits no value (`minItems` above `maxItems`, ...) is a `400` on the embedded server
  for every chat format: a specialized parser (Qwen3-Coder, the Harmony formats, Gemma 4, ...) reads the
  tool's parameters and a `response_format` itself, and the schema parser's error reached the server as
  a `500` (`patches/0042`; the C API, JNI and FFM answered an invalid request already). The environment
  variable `GGML_CPU_REPACK_MMID_BATCHED` turns the batched MoE path off with `false`, `off` and `no`
  in any case, not only with `0` (`patches/0022`). The langchain4j streaming adapter treats an
  exception of a handler method the way langchain4j's own providers do: reported to `onError`, the
  stream going on after a partial callback that threw; an exception of `onCompleteResponse` no longer
  escapes `chat()`, and one of `onError` itself is logged and dropped.
- **More small fixes from the review backlog (2026-11-29), each with a test that was red before.**
  The trainer refuses a learning-rate decay that llama.cpp's `lr_opt` halves infinitely often per
  epoch (`lrMin` 1.4e-45, or `decayEpochs` 1e-39: the first rate was NaN and the process ended in
  `ggml_opt_eval`), in `TrainingParameters` and natively; an empty `trainingText` counts as unset; an
  empty model path, a model or a corpus that is a directory and a corpus that cannot be read are
  refused by name, and the numbers of its refusals are written with `%g` (`-1e-07`, not
  `-0.000000`). A WAV sample is rounded as llama.cpp rounds it (clamped to [-1, 1], `std::lround`),
  a NaN sample is silence instead of undefined behaviour, a sample count the RIFF header cannot
  describe is refused, and an infinite speech temperature is refused. A slot file name with a NUL
  character is an `InvalidRequestException` (it wrote the file named by the text before the NUL).
  `--lora-scaled` and `--control-vector-scaled` refuse a scale that is no finite number
  (`patches/0045`). An embedding no longer logs its input at INFO, and the refusal of a model without
  `--embedding` names that option and `ModelParameters#enableEmbedding()`. A load whose `--rpc` server
  does not answer is `JLLAMA_STATUS_ERROR` / `LlamaException`, as a server start is (it was
  `INVALID_REQUEST` / `InvalidRequestException`). The JNI load-progress trampoline checks for an
  exception after every report (CheckJNI warned once per report). An interrupted model attaches no
  server (`JLLAMA_STATUS_INTERRUPTED`). `NativeServer.getPort()` / `getHosts()` read the last
  `--port` / `--host` and else `LLAMA_ARG_PORT` / `LLAMA_ARG_HOST`, as the parse does (`-p` was taken
  as the port; it is `--prompt`). Cancelling or releasing a task of a closed model is a no-op, so
  `LlamaIterator.cancel()` / `close()` stay quiet after the model was closed and a stream whose sink
  failed keeps the sink's exception. `OpenAiCompatServer`'s `/v1/messages` translates `tool_choice` without
  tools too, as upstream does, so a named tool the request does not offer is a `400`. A
  `net.ladenthin.llama.lib.path` directory without the library is named on stderr before the loader
  falls back to `java.library.path` and the jars.
- **Small fixes from the review backlog (2026-11-29), each with a test that was red before.**
  `ModelParameters.enableContBatching()` / `disableContBatching()`, `enable/disableSlotsEndpoint()`
  and `enable/disableEscape()` replace an earlier call of the other one (both flags stayed, and the
  parser's last one decided: `enable().disable().enable()` was disabled); `setPriority(-1)` is
  upstream's low priority. `LlamaQuantizer` refuses a blank importance matrix path, which the native
  side read as none and quantized without one. The loader skips a `java.library.path` or `lib.path`
  entry that is no path (a quote in a Windows `PATH` entry made `initialize()` throw
  `InvalidPathException` before the jars were reached) and names the opt-in GPU modules it leaves out
  once per load instead of twice. `OpenAiCompatServer` refuses a body with data after its JSON value
  (`400`) and answers a streamed `/v1/completions` the backend cannot stream with `501`. In
  `llama-langchain4j` a rerank response that leaves a document unscored is an error instead of a score
  of 0.0, and a streamed tool call that never got a name fails the stream through `onError`. In
  `llama-ffm` a failed `FfmTaskStream.next()` ends the stream, and a `null` document or argument is a
  `NullPointerException` instead of an empty string.
- **A quantization, an importance matrix and a trained model are written under a name of their own
  and renamed over the output once they are whole (review of 2026-11-29).** The quantizer refused
  inside its tensor loop -- a model of quantized weights without the opt-in to requantize, a matrix of
  another model -- after it had written the header and the first tensors, and left that file (49312
  bytes of header and zeros, measured); a file of that name that was there before was gone. The output
  may also be the file of a model this process has mapped: truncated in place, the mapped weights went
  away and the next completion of that model ended the process with SIGBUS (POSIX keeps the old file to
  whoever maps it when another is renamed over it; Windows refuses to replace a mapped file, an error).
  A quantization whose output is its input, or its importance matrix, is refused by name, as
  upstream's `llama-quantize` refuses it (it truncated the input it was reading: SIGBUS, the input
  lost); `jllama_imatrix` refuses an output that is its model or its calibration text, and the trainer
  one that is the model it trains or its training file -- both overwrote the file they read, and a
  trained model written over its base model reported success. A save the file system cut short (a
  full disk, a file size limit) reported success: llama.cpp's model saver drops `gguf_write_to_file`'s
  result, the partial file passed the trainer's check for an empty one, and the old file had been
  removed before the save; the written file is now checked to hold every tensor its header names before
  it is renamed over the output (`gguf_file_check.hpp`, `output_file.hpp`). The quantizer's stream
  throws on such a write, and the run said only "basic_ios::clear: iostream error"; it names the output
  and the likely cause now ("could not write '<out>' (a full disk or a file size limit?)"). A failed quantization names llama-quant's reason ("requantizing from type q8_0 is
  disabled") instead of "failed with code 1", and `quantize.imatrix.chunks_count` is written only when
  the matrix says how many chunks it has, as upstream does. Guards:
  `CApi.TheQuantizerRefusesToWriteOverItsInput` and `QuantizingOverTheFileOfALoadedModelLeavesThatModelAnswering`
  (SIGBUS before), `ARefusedQuantizationLeavesNoFileKeepsTheOldOneAndNamesItsReason`,
  `FinetuneRefusesToWriteOverTheModelItTrainsAndOverItsCorpus`,
  `ATrainedModelTheFileSystemCutsShortFailsTheRunAndKeepsTheOldFile` (POSIX, under `RLIMIT_FSIZE`) and
  `CApiImatrix.TheOutputIsNeitherTheModelNorTheTextAndAFailedRunKeepsTheOldFile`, each red without the fix.
  A symbolic link as the output is written through -- the file it names is replaced and the link
  stays, also when that file does not exist yet -- and the replaced file keeps its permission bits;
  the first form of this change replaced the link itself with a regular file and left the file it named
  untouched, and a read-only output came back writable (found by the review after the b12844 bump).
  Guard: `CApi.AQuantizationWritesThroughASymbolicLinkAndKeepsTheModeOfTheFileItReplaces` (POSIX).
- **An importance matrix from elsewhere is input, and the merge no longer writes where the file says
  (review of 2026-11-29).** `jllama_imatrix_merge` (`LlamaQuantizer.mergeImportanceMatrices`, FFM
  `Jllama.mergeImportanceMatrices`) took an entry whose sums are no whole number of matrices: the GGUF
  writer copied the sums over the counts tensor that follows them in its context and then wrote through
  that tensor's data pointer, which the sums had overwritten -- a write to an address the file chose
  (measured: a fault at `0x4141414141414141`); the legacy writer divided by zero. llama.cpp's loader
  also reads an entry's column means (`.in_sum`) as F32 whatever their type (a heap over-read, SIGSEGV
  with an I8 tensor) and a metadata number with `gguf_get_val_u32`, which ends the process on another
  type. Every reader of a matrix -- the merge and the quantizer -- now asks
  `jllama::imatrix::file_refusal` first, which reads the GGUF's metadata only and names what it refuses,
  and both writers check the shape again. Guard: `CApiImatrix.ACraftedMatrixIsRefusedByNameOnTheMergeAndTheQuantizer`
  (SIGSEGV without the fix).
- **A model's loaded parameters reach every request (review of 2026-11-29).** `load_model()` hands
  back what the load computed by assigning its parameters to the caller's (upstream ends it with
  `params = params_base`): the sampling defaults the file recommends (`general.sampling.*`), the `-inf`
  biases on the end-of-generation tokens `--ignore-eos` asks for -- the server stops at such a token
  only through them --, `n_batch = n_ubatch` for `--embedding`. The engine loaded a copy and kept the
  values from before the load, which every request of the C API, JNI and FFM and the routes of an
  attached `NativeServer` read: a file's `top_k` never applied (40 instead of 7, measured), and
  `ModelParameters.ignoreEos()` set at load did nothing. Guard:
  `CApiLoadedParams.TheSamplingDefaultsOfTheFileAndTheBiasesOfIgnoreEosReachEveryRequest`.
- **A decision request on a sleeping model whose file is gone fails instead of ending the process.**
  `jllama_systemone` (`LlamaModel.handleSystemOne`) went to upstream's route handler, which wakes the
  server itself, past the engine's check of the files a wake loads again, and upstream's reload ends the
  process when one is gone (`GGML_ABORT "failed to reload model after sleeping"`, exit 134). The engine
  wakes the model first and refuses the wake by name. Guard:
  `CApiSleep.ADecisionOnASleepingModelWhoseFileIsGoneIsRefusedAndTheProcessGoesOn`.
- **A video given as a TTS speaker reference no longer leaves its decoder running.** mtmd's helper
  opens a video with ffmpeg and hands its decoder back next to the first frame; the engine kept the
  frame, refused it, and left a running ffmpeg child, its pipes, a feeder thread and a copy of the file
  behind for every request (three refused syntheses, three children after the free, measured) --
  reachable over `/tts` and `/v1/audio/speech` of `OpenAiCompatServer`. Guard:
  `CApiQwen3TtsClone.AVideoAsTheSpeakerReferenceIsRefusedAndLeavesNoDecoderRunning` (Linux, ffmpeg).
- **A TTS backbone whose chat template does not parse fails the load by name and frees what it
  loaded.** `common_chat_templates_init` throws after the backbone, its context and the projector were
  loaded; the engine, a raw pointer, leaked them (about 12 MB per attempt for the tiny pair, measured),
  and the error read "std::exception" (upstream rethrows it sliced). Guard:
  `CApiTtsLoad.ABackboneWhoseChatTemplateDoesNotParseFailsTheLoadByNameAndLeaksNothing`.
- **A null array handed to `LlamaModel` is a `NullPointerException`, not a JVM crash.**
  `decode((int[]) null)`, `handleDetokenize((int[]) null)` and `handleRerank(query, (String[]) null)`
  reached `GetArrayLength` with the null reference, which ended the JVM with a SIGSEGV; an int array
  whose elements the JVM cannot hand out (an `OutOfMemoryError` pending) was read from a null pointer.
  Guards: `NullArrayArgumentIntegrationTest` (a SIGSEGV of the test fork before) and two
  `ArrayFixture` cases of `test_jni_helpers.cpp`.
- **A Java video stream whose property getter throws is asked nothing else.** The JNI bridge asked
  the stream its width, height, frame rate, frame count and duration back to back, so a getter that
  threw left its exception pending while the next four were called -- undefined in JNI, reported by
  CheckJNI and fatal under Android's. Each getter is called only while no exception is pending, and
  the request is refused as before. Guard: `VideoDecoderCheckJniIntegrationTest` (a child JVM with
  `-Xcheck:jni`; it printed "JNI call made with exception pending" twice before).
- **The natives extraction directory is used only when it can be trusted.** Its name is computed from
  the public jars, so another user of the machine could create it first in the shared temp directory: a
  link to a directory of theirs was followed (the natives went next to a module they had planted, which
  ggml loads with the CPU modules -- in a root JVM, their code), a directory of theirs failed every start
  of everybody else ("Failed to create the natives extraction directory"), and so did a file of that name.
  The loader now creates the directory for this user alone and uses it only when it is no link, a
  directory and (POSIX) owned by this user; a directory of this user that others can write to is locked
  and emptied before the natives go in; otherwise it extracts into a fresh directory of its own and says
  so. The cleanup of old extraction directories sweeps only this user's, each locked before it is listed.
- **A failed stream request returns no task id.** It wrote 0, a valid id, and a C caller that released it
  after the failure released the task of another stream; it writes -1 now.
- **`jllama_rpc_server_serve` refuses a port outside 1..65535 and reports a server that never listened.**
  ggml-rpc writes the port into 16 bits (112659 bound 47123, 0 an ephemeral port nobody could name), and
  a socket that could not be bound -- a port in use, a host that is no IPv4 address of the machine --
  returned OK, which a caller on one thread could not tell from a stop. Now
  `JLLAMA_STATUS_INVALID_ARGUMENT` and `JLLAMA_STATUS_ERROR` naming the endpoint (FFM:
  `IllegalArgumentException` / `LlamaException`; `RpcServer` names the cause).
- **Fine-tuning takes every optimizer step with the gradients of its own period (`patches/0055`).**
  llama's training builds a new graph for every step, and ggml-opt keeps such a graph's gradients in
  accumulators -- also over a period of one step -- which it zeroed at the first step only: every later
  step added its gradient to the sum of all before, so the n-th SGD step moved the weights n times as far
  (for a constant gradient: W 10 -> 9, 7, 4, 0, -5), and AdamW's normalized steps hid it partly. Every
  `LlamaTrainer` / `jllama_finetune` run since this project trains was affected. Guard:
  `CApiTrainer.EveryOptimizerStepUsesTheGradientsOfItsOwnPeriodOnly`.
- **Fine-tuning through a view of a view gets the gradient of the right elements (`patches/0056`).** The
  backward of a ggml VIEW put its gradient at the view's offset and strides, which address the memory of
  its source, into the source's gradient, which is contiguous in the source's shape: for a source that is
  itself a strided view or a PERMUTE of attention's heads the gradient landed on other elements, and where
  it reached past the gradient's end the CPU kernel asserted and the process ended. A NoPE layer over a
  fused `attn_qkv` weight takes such a view of its query heads. The gradient is now accumulated in the
  layout of the source's memory and read back with the source's strides. Guard:
  `CApiTrainer.AViewOfATensorThatIsNotContiguousGetsTheGradientOfItsOwnElements` (three of its graphs end
  the process without the patch, one computes six of 24 gradient values wrong).
- **Stopping a `NativeServer` does not wait for a resumable stream whose client left (`patches/0057`).**
  A streamed response requested with an `X-Conversation-Id` header -- the WebUI sends one -- keeps
  generating into its stream session after the client leaves, so that it can be resumed, and the stop of
  the server waited for that work: a classic server for ever, an attached one until the model's generation
  ended (without a limit under context shift). The stop now cancels the stream sessions first. Guard:
  `CApiServer.AStopDoesNotWaitForAResumableStreamWhoseClientLeft`.
- **Stopping a `NativeServer` does not wait for a client that sent half a request (`patches/0058`).** A
  client that connected and sent the start of a request header -- or, behind TLS, half a body -- and then
  nothing held the stop for the server's read timeout (`--timeout`, 3600 s by default), because
  cpp-httplib's workers read without looking at the stop. A server read now ends within 100 ms of a stop.
  Guards: `CApiServer.AStopDoesNotWaitForAClientThatSentHalfAHeader` and
  `CApiServer.AStopOfAServerBehindTlsDoesNotWaitForAClientThatSentHalfABody`.
- **`NativeServer.main` ends its process with an error status when llama-server fails.** A model that did
  not load (or a port that could not be bound) ended the worker, and `main` returned normally: the JVM
  exited with 0, so a router that had started it as a model worker read a clean stop and reported the
  model unloaded rather than failed, and `RouterClient.awaitModelLoaded` waited out its timeout. `main`
  now throws when the worker ended on its own with a non-zero exit code (status 1).
  `NativeServer.getExitCode()`, `FfmNativeServer.getExitCode()` and the C API's `jllama_server_exit_code()`
  report what the worker returned (-1 while it runs). Guard: `NativeServerMainExitCodeTest` (a child JVM over a file that is no GGUF;
  exit status 0 before).
- **A model woken from its idle sleep stays on its own devices.** A load that named no device took
  llama.cpp's default list, and the wake from `--sleep-idle-seconds` loads the model again over the same
  params -- taking the default anew, with every RPC server registered since in front of the local GPUs.
  Once such a server had gone away, the next request to the sleeping model ended the process
  (`GGML_ABORT "failed to reload model after sleeping"`); so did a model whose own `--rpc` server went
  away while it slept. The engine pins the devices of every load in its parsed params (llama.cpp's default
  without the RPC devices of other loads, and the projector's device by clip's rule) and refuses a wake
  whose RPC server does not answer, naming it. The devices used to be appended to the argv as `--device`
  and `--mmproj-device` when an RPC device of another load existed: that made the parse load every ggml
  module of the working directory (`ggml_backend_load_all`), handed router mode's workers a device list
  numbered by this process, and replaced a projector device named through `MTMD_BACKEND_DEVICE`; the argv
  is not changed any more. Integrated GPUs follow upstream's rule (those of the first one's backend).
  Guards: `CApiRpc.ASleepingModelWakesOnItsOwnDevicesAndNotOnAnRpcServerRegisteredWhileItSlept`,
  `CApiRpc.AModelWhoseRpcServerWentAwayWhileItSleptIsNotWokenAndTheProcessGoesOn` (both the abort before),
  `CApiServer.ARouterHandsItsWorkersItsArgvWithoutADeviceListOfItsOwn` (`--device` in the worker's argv
  before).
- **Loading the library through another class no longer deadlocks against a `new LlamaModel` on a second
  thread.** A load started by `TextToSpeech`, `RpcServer`, `LlamaQuantizer`, `LlamaTrainer`, `NativeServer`
  or `Diagnose` held the loader's lock inside `System.load`, where `JNI_OnLoad` looked up `LlamaModel`
  (HotSpot's `FindClass` and `GetFieldID` both initialize the class) and so waited for `LlamaModel`'s
  static block on the other thread, which waited for the lock: the application hung at startup, for
  example when a TTS pipeline and a chat model were loaded in parallel. `JNI_OnLoad` no longer touches
  `LlamaModel`; its `ctx` field is looked up at the first native call of a model. Guard:
  `LoaderClassInitDeadlockTest` (a child JVM with the two threads in that order; it hung before).
- **A chat request naming a function without tools is refused, as `ChatRequest` promises.**
  `LlamaModel.chat()` forwarded `ChatRequest.withToolChoiceFunction(name)` only together with tools, so
  a request that named a function and supplied none was answered as if nothing had been asked; llama.cpp
  refuses a named function no supplied tool has (b12731), and `OpenAiCompatServer` answers such a body
  `400`. The name is forwarded either way now and the request is an `InvalidRequestException`. Guard:
  `NullArrayArgumentIntegrationTest.aNamedFunctionWithoutToolsIsRefusedNotIgnored` (answered before).
- **`toString()` of `ModelParameters` and `NativeServer` no longer prints secrets.** Both render
  the argument vector, which ends up in log lines and exception messages, and showed the value of
  `--hf-token` (`ModelParameters.setHfToken`) and of `--api-key` in clear. The value of `--api-key`,
  `--hf-token` / `-hft` and `--mcp-servers-json` (whose servers may carry an `Authorization` header)
  is shown as `<redacted>` now (`args.SecretArguments`); `toArray()`, the argument vector the native
  parser gets, is unchanged. Guards: `ModelParametersTest.testToStringRedactsTheHuggingFaceTokenAndToArrayKeepsIt`,
  `NativeServerLifecycleTest.toString_redactsTheApiKeyAndTheHuggingFaceToken`, `SecretArgumentsTest`.
- **A chat prompt that ends with its media is refused instead of ending the process.** A chat
  template that renders no text after the last message (`{% for m in messages %}{{ m['content'] }}{% endfor %}`)
  ends the prompt of a message whose last part is an image with the media marker; the server then
  evaluated an empty text batch after the image (`GGML_ASSERT(batch.size() > 0)` in
  `server-context.cpp`) -- the engine refused that only for upstream's raw prompt object, not for the
  rendered chat prompt. Such a request is `JLLAMA_STATUS_INVALID_REQUEST` (`InvalidRequestException`)
  on the chat, raw-with-messages and stream paths. The server's own routes, which a `NativeServer`
  serves, asserted the same way at the request of any HTTP client; `patches/0054` refuses such a
  prompt there with a 400. Guards:
  `CApiVisionTemplate.AChatPromptThatEndsWithItsMediaIsRefusedAndTheModelGoesOn` and
  `CApiVisionTemplateServer.AnHttpChatPromptThatEndsWithItsMediaIsRefusedAndTheServerGoesOn`.
- **A WAV of one sample is refused instead of ending the process** (`patches/0052`). mtmd's helper
  refused a clip without samples and took one of a single sample, on which `mtmd_tokenize` asserts
  (`GGML_ASSERT(buf.size() > sizeof(float))`): a one-sample WAV as chat input, in a raw multimodal
  prompt, as a transcription or as a TTS speaker reference ended the process, for the embedded server
  at the request of any client. Guards: `CApiAudio.AClipOfOneSampleIsRefusedAndTheModelGoesOn` and
  `CApiQwen3TtsClone.AReferenceClipOfOneSampleIsTheCallersMistakeAndTheModelGoesOn`.
- **Stopping a `NativeServer` leaves a quantization of the same process running** (`patches/0053`).
  Upstream's server frees the llama backend when it stops, and with it ggml's IQ1/IQ2/IQ3 grids: a
  classic or router server stopped while another thread quantized to an IQ2 type ended the process
  (SIGSEGV in `iq2_find_best_neighbour_cached`). The embedded server leaves the backend to the host.
  Guard: `CApiServer.StoppingAnEmbeddedServerLeavesAQuantizationOnAnotherThreadRunning`.
- **Four checks of the pipeline checked less than they said (review of 2026-11-29).**
  `merge-native-artifacts.sh` read five of the six columns of `natives.csv`, so `kind` was
  "module,no" and the rule that a GPU module directory holds its module, the two lists and the BOM
  and nothing else never ran: a vendor runtime in a module artifact would have been written into
  `jllama-extras.txt`, which `LlamaLoader` loads (measured with a staging tree of all 23 artifacts;
  guarded by `buildcheck/tests/test_mergenatives.py`, red before). `verify-patches-applied.sh` looked
  for each patch's name in the stamp and never compared its SHA-256, which is all `test-source-archive`
  has for a tree that is no git work tree, and called that tree dirty; it compares the hashes now and
  says the content was not examined (`test_verifypatches.py`, red before). The Java test jobs'
  `--min-executed 1800` lay below a run without any model (about 2330 of 2770 executed; 2736 on the
  Windows job of run 45555863304) and is 2600 now. The "Enable core dumps" steps set `ulimit -c` in
  a shell of their own, which the test step never saw; the limit is set in the test step.
  `LlamaParameterProperties` (jqwik) ran in no build -- its name matches none of Surefire's
  patterns, which now include `*Properties` -- and checked the redacted debug view instead of the
  request body.
- **A JSON log line with bytes that are no UTF-8 no longer ends the process.** With
  `setLogger(LogFormat.JSON, ...)` a line holding part of a multi-byte character -- a token piece of
  the server's debug lines, a GGUF key cut inside a character -- made `format_log_as_json` throw
  `type_error 316` on common_log's worker thread, which is `std::terminate` (measured exit 134). The
  bytes are replaced by U+FFFD as the server's own `safe_json_to_str` does, and the JNI log trampoline
  lets nothing out of the worker thread (a callback that throws loses its line). Guard:
  `FormatLogAsJson.InvalidUtf8BecomesAReplacementCharacterAndDoesNotThrow`.
- **Fine-tuning trains the key and value projections.** Since llama.cpp #28520 (b11304) the attention
  of a training step reads the keys and values of the step itself only when one micro-batch is the
  whole context; otherwise it reads them back from the KV cache, through which no gradient flows.
  llama.cpp caps the batch at the context it is asked for before it rounds the context up to a
  multiple of 256, so `LlamaTrainer` / `jllama_finetune` with an `nCtx` of 64 trained with a batch of 64
  in a context of 256, and with the native defaults (a micro-batch of 512) every context but 256 and 512
  did the same: `attn_k` and `attn_v` stayed as they were unless the context asked for was 256 or 512 (measured on
  the random llama model; llama.cpp logged "the K and V projections will not receive gradients"). The
  trainer now passes the rounded context (an `nCtx` of 0 as the model's trained context, read from the
  GGUF, which also means that llama.cpp's memory fit no longer lowers an automatic context) and makes it
  the batch and the micro-batch a caller leaves unset -- what upstream's own example runs (`-c 512 -b 512
  -ub 512`). That needs memory in proportion to the context squared; a smaller `nUbatch` needs less and
  leaves the two projections as they were. **An `nCtx` of 0 on a model trained for a long context is one
  step of the whole context** -- 32768 tokens for a model of 32768 positions, where 6.0.0 trained in windows
  of 512 --; the trainer names such a run in a warning before it loads the model, above 4096 tokens (TODO
  DL8, `CApiTrainer.AnAutomaticContextOfManyTokensIsNamedInAWarning`, red before). Name an `nCtx` to train
  in windows of that size. The token embedding is still not trained: llama.cpp leaves
  it out on purpose (TODO.md; the disabled `CApi.DISABLED_FinetuneTrainsEveryWeightIncludingTheTokenEmbedding`
  checks it on demand).
- **A fine-tuning batch that does not divide the context is refused instead of ending the process.**
  `llama_opt_init` asserts that the batch divides the context and the micro-batch the batch
  (`GGML_ASSERT`). With the old defaults (a batch of the asked context, at most 2048, and a micro-batch of
  at most 512, in the context rounded up to a multiple of 256) only these `nCtx` trained: up to 256 the
  divisors of 256, then 512, the multiples of 512 up to 2048, and above 2048 a context that rounds up to a
  multiple of 2048. Every other ended the process -- 100 (a batch of 100 in a context of 256), 300 (a batch
  of 300 in a context of 512), 768 (a micro-batch of 512 in a batch of 768) --, and so did an `nBatch` of 100
  in a context of 512. The new defaults divide by construction; sizes a caller sets are checked
  against the loaded context's own (`llama_n_batch` / `llama_n_ubatch`, so a non-causal model's rules
  apply) and refused by name before training. A negative `nCtx` is refused too.
- **A model with a fused `attn_qkv` weight trains instead of ending the process, and so does every graph
  whose gradient arrives transposed (`patches/0049`).** ggml's backward of TRANSPOSE and PERMUTE hands its
  source a transposed view of its gradient, and the kernels and backward cases that read gradients
  assume rows: ACC (the backward of VIEW) and ADD aborted while the step was computed, CONCAT, SET, ACC,
  CONT, CPY, SCALE and the NEG of a SUB's second gradient while the backward graph was built. A llama-architecture GGUF with `attn_qkv` reached the
  first as soon as the trainer trained K and V (its value heads are a view of the QKV product, which the
  attention transposes). ggml now stores every gradient contiguous; `0044`'s walk, which refused the
  build-time cases since b12835, no longer needs to. `CApiTrainer.AModelWithAFusedQkvWeightTrainsItsProjections`
  and `CApiTrainer.AGradientThatArrivesTransposedOrPermutedIsComputedRight` (twelve graphs whose gradients
  are held to finite differences of the loss; eight of them aborted without the patch, at six
  assertions, among them a PERMUTE of a 3-D tensor that keeps its first axis, the shape of attention's
  heads, whose gradient has contiguous rows and is not contiguous; four are controls, one of them
  upstream's subtracting branch of `ggml_sub_or_set`).
- **A training step that fails ends the run with its reason (`patches/0050`).** A step whose compute
  buffers did not fit in memory ended the process (`ggml_opt_alloc` ignored the failed allocation, and a
  failed output buffer was a `GGML_ABORT`), so did gradients and an optimizer state that did not fit
  (`ggml_opt_build` ignored that allocation too, and `ggml_graph_reset` asserted on the missing
  accumulators -- for a real model the likelier one: AdamW keeps three times the trainable F32 weights),
  a batch the memory could not take ended the epoch silently as if it had trained, and an encoder (BERT)
  was a null dereference. Each is now an error (`LlamaException`, `JLLAMA_STATUS_ERROR`): "fine-tuning
  failed: not enough memory for the compute buffers of a training step of <n> tokens ...", "... for the
  gradients and the optimizer state of the trainable weights ...", "cannot train this model: it keeps no
  KV cache (an encoder)". With static graphs `ggml_opt_alloc` refuses buffers `ggml_opt_init` could not
  allocate before it resets the accumulators of a period of several steps (which asserted on them), and
  the static buffers are allocated all or none: a backend whose buffers have a maximum size (Vulkan,
  Metal, OpenCL, SYCL) allocates in chunks, and a failure part way left the tensors placed so far in the
  freed chunks, which the next try skipped as allocated. Before the first step, the trainer reports a
  training graph `llama_opt_init` cannot reserve ("fine-tuning failed: could not prepare the training graph
  of <n> tokens (...)", where an exception skipped the trainer's cleanup) and a context it cannot create
  ("failed to create the training context of <n> tokens (batch <b>, ubatch <u>) ...", which read "failed to
  load model for training"). `CApiTrainer.ATrainingStepThatDoesNotFitInMemoryFailsTheRun`,
  `CApiTrainer.AnOptimizerStateThatDoesNotFitInMemoryFailsTheRun`,
  `CApiTrainer.ATrainingGraphOrContextThatDoesNotFitInMemoryFailsTheRunByName`,
  `CApiTrainer.StaticGraphsWhoseBuffersDoNotFitAreRefusedByGgmlOptAlloc` (Linux, each under an
  address-space limit, skipped where the limit does not take: qemu-user ignores it),
  `CApiTrainer.AStaticAllocationThatFailsPartWayLeavesNoTensorInAFreedBuffer` (a buffer type of 1 MB
  buffers whose n-th allocation fails) and `CApiTrainer.AnEncoderIsRefusedAndTheProcessGoesOn`.
- **A CPU work buffer that cannot be allocated is not freed twice (`patches/0051`).** The CPU backend grows
  its work buffer with `delete[]` and `new[]`, which throws `std::bad_alloc`; the throw left the pointer
  at the deleted buffer, and the next compute and the backend's free wrote into and deleted it again
  ("double free or corruption"). The trainer catches the exception and frees its context, so a step
  whose work buffer did not fit ended the process there. The pointer is reset before the allocation.
  `CApiTrainer.ACpuWorkBufferThatCannotBeAllocatedIsNotFreedTwice` (Linux: a Q8_0 matmul whose work
  buffer does not fit under an address-space limit; aborts without the patch).
- **A training configuration the trainer cannot run is refused instead of ending the process.** A learning
  rate of 0 or below ended the process at the first optimizer step (`GGML_ASSERT(opt_pars.adamw.alpha > 0.0f)` in
  `ggml_opt_eval`), and so did a weight decay outside [0, 1]; a negative `nBatch` or `nUbatch` counted as unset, an `nCtx` whose
  rounding to a multiple of 256 overflows kept the unrounded value, both corpora were accepted (the file
  won), and neither was reported only after the model had loaded, as a corpus of too few tokens. `jllama_finetune` refuses each by name, and
  `TrainingParameters` those of its fields before the native trainer runs: a learning rate that is not a finite number above 0, an `lrMin` or `decayEpochs` that is
  not finite, a weight decay outside [0, 1], an `nCtx` outside [0, 2147483392], a negative `nBatch` or
  `nUbatch`, a `valSplit` outside [0, 1), fewer than one epoch, an optimizer other than AdamW (0) or SGD
  (1), both `training_text` and `training_file`, or neither. `CApi.FinetuneRefusesAConfigurationItCannotRunAndTheProcessGoesOn`
  (an abort without the check), `TrainParams.AConfigurationTheTrainerCannotRunIsRefusedByName` and
  `TrainingParametersTest`.
- **The MSVC build of llama compiles again.** llama.cpp b12669's target quantizer reads a `constexpr`
  local of its function in a constant expression inside a lambda, which GCC and clang accept and MSVC
  14.52 refuses (`C2131`); `build-windows-x86_64-msvc` and its Java suite failed in run 45233019300.
  `patches/0047` made the value a plain `const` from b12672 on; upstream fixed the cause at b12677
  (#32902: the constants are `static constexpr`), and the patch was dropped with that bump.
- **The Windows x86-64 CPU build (`cpu-windows-x86-64`) never finished since 2026-11-22.** Its job took the
  clang Visual Studio ships (22.1.3) from that day, because the STL of MSVC 14.52 refuses the image's
  LLVM 20.1.8; with it the build compiled every file and then never linked `ggml.dll` and
  `ggml-cpu-sapphirerapids.dll`, and stood still until the job was cancelled (37 min in run
  45052971364, 5 h 51 min in run 45157679242), while the static test build with the same clang passed.
  Both plain-clang Windows jobs now install LLVM 22.1.8 from Chocolatey, the toolchain upstream's
  `windows-cpu` release job builds the same modular CPU-variants configuration with, check that it is
  the clang on `PATH`, and give the build step 90 minutes. The hang could not be reproduced off
  Windows (clang 22 compiles and sccache passes the 13.5 MB WebUI table in seconds on Linux); the next
  CI run is the proof.
- **`ZonosTtsIntegrationTest.everyListedVoiceSpeaks` timed out on every macOS job.** The contract's voice
  test synthesizes once per predefined voice under a 10-minute limit for the whole test; CI's ZONOS3 Mini
  lists 27 voices of 150 to 320 prompt rows each, about 34 s apiece on the macOS CPU runners (939 s on
  2026-11-16, 925 s on 2026-11-23), and 26 s for all of them on a 4-core Linux machine. The budget is per
  voice now (2 minutes, `assertTimeout` naming the voice), under a 60-minute limit for the test.
- **`CApiServer.ARouterCancelsTheLoadOfAModelWhoseWorkerHasNotComeUpAndCanLoadItAgain` could miss the
  load it cancels.** The router replays no `/models/sse` event, and the test posted `/models/load` without
  waiting for its stream to answer, so a reader that connected a moment later never saw `loading` (the
  macOS 15 job of the Publish run of 2026-11-23). The test waits for the stream now
  (`ModelsSseReader::await_connected`, which the failed-load case uses as well); with the reader held back
  300 ms it fails as on macOS without the wait and passes with it.
- **A single-model server whose download or load failed could end its `/models/sse` stream without
  the last event.** llama.cpp promises a `status_change` to `unloaded` (with the exit code) before the
  server exits, and notified it -- then stopped the HTTP server at once, and cpp-httplib asks a stream
  for its next chunk only while the server is not stopping, so a client whose stream had not asked
  yet saw `loading` and the end. The load of a broken file fails within a millisecond; macOS CI lost
  the event (run 45073054816). `patches/0046` sets the streams' stop flag and waits, at most 5 s,
  until every SSE client has sent what is queued and ended, before the HTTP server stops; a failed
  start with a client connected takes up to a second longer (the stream's poll interval).
  `CApiServer.ASingleModelServerWhoseModelFailsToLoadSaysSoOverModelsSseAndEnds` and the new
  `...WhoseDownloadFailsSaysSoOverModelsSseAndEnds` (a model URL answering 404) hold it; with a 30 ms
  pause after every chunk both are red without the patch.
- **The `llama-android` AAR build found no platform installed under a minor API level.** It picked the
  newest `android.jar` by reading the platform directory's name as a number, so `android-37.0`,
  `android-37.1` or `android-36.1` -- the names `sdkmanager` installs them under -- were skipped, and
  an SDK holding only such platforms failed with "No platform of API 28 or newer". The name is read as
  a major and an optional minor level now; found while building the app against a fresh SDK.
- **`CApiServerTools.GrepSearchPagesItsMatchesByOffsetInTheOrderOfTheFiles` failed on every Windows
  job.** It wrote its files in text mode, so their lines ended in `\r\n` on Windows, and upstream's
  `grep_search`, which reads a file as bytes, answers a line with its `\r` -- the test looked for
  `"match b 9\n"`. The files are written in binary mode now; the tool's answer was right.
- **A scaled LoRA adapter or control vector could not be named by an absolute Windows path.**
  llama.cpp reads `--lora-scaled` and `--control-vector-scaled` as `FNAME:SCALE,...` and split each
  item at every colon, so the colon after a drive letter made `C:\models\a.gguf:0.5` three parts and
  the load failed; `ModelParameters.addLoraScaledAdapter` / `addControlVectorScaled` refused such a path
  for that reason. `patches/0045` splits at the last colon (the scale has none), and the two setters
  write a path with colons as it is. Found by the first CI run of the C API's control-vector test on
  Windows arm64; `ScaledFiles` in `test_model_flags.cpp` holds the parser's half on every platform.
- **Fine-tuning a model ggml cannot differentiate ended the process.** `LlamaTrainer` and
  `jllama_finetune` run llama.cpp's training loop, whose backward graph is built by
  `ggml_build_backward_expand`; that function ends the process (`GGML_ABORT`) on a graph op it has no
  backward pass for, and `llama_opt_epoch` reports nothing. Measured over the test generator's
  architectures: a mixture of experts (`MUL_MAT_ID`, also Qwen3-Next and ZAYA1), a recurrent model
  (`SSM_SCAN`), Gemma 4 (the unary `TANH` of its soft-capping) and Cohere2 (`NORM`) each ended the JVM,
  while llama, Domyn Edge, HY-V3 and Qwen3-VL train. `patches/0044` walks the forward graph with the
  backward pass's own rules before the first training step and stops the epoch at the first node it
  would fail on; the reason reaches `llama_opt_error()`, a new function of `llama.h`, and the engine
  answers `JLLAMA_STATUS_ERROR` / `LlamaException` with "cannot train this model: ggml has no backward
  pass for MUL_MAT_ID (tensor 'ffn_moe_down-1')" and writes no output. `llama/cmake/check-backward-ops.cmake`
  holds the patch's op lists to the case labels of `ggml_compute_backward` at configure time, so an op
  upstream learns to differentiate (b12635 added `SIGMOID`'s) is not refused here afterwards. Two
  `CApiTrainer` cases hold it: six architectures refused by their op and the process training the next
  model (an abort of the test process without the check), and the four that still train.
- **A model with weight scales and an MTP block did not load without MTP drafting.** llama.cpp loads
  the weight scales of NVFP4 and FP8 conversions (`<matrix>.scale`, `<matrix>.input_scale`) next to the
  weights an architecture has, and skips the weights of an MTP block unless the model drafts with it
  (`--spec-type draft-mtp`): the block's scales counted as tensors nobody loaded, and the load failed
  with "wrong number of tensors" -- for every architecture that skips an MTP block this way (18 at
  b12631: HY-V3, DeepSeek, GLM, Qwen3.5, Qwen3-Next, ...) whose block carries scales. The loader skips
  a skipped weight's scales with it now (new `patches/0043`;
  `CApiWeightScales.AScaledModelWithAnMtpBlockLoadsWithoutMtpDrafting`, a failed load without it). The
  weight-scale tests cover Gemma 4, Domyn Edge, Cohere2, Qwen3-VL, the MTP block's projection and
  Qwen3-Next's legacy `ssm_in` layout too, which llama.cpp b12622 (#32669) scales since it applies a
  weight's scale in `build_lora_mm` itself (the TODO entry for that layout is gone).
- **A JSON schema no value satisfies was answered against it, or failed without its reason.** llama.cpp
  read `minItems`/`maxItems`, `minLength`/`maxLength` and an integer's `minimum`/`maximum` without
  comparing them and wrote them into the grammar as they came: `minItems 2 / maxItems 1` was answered
  with one item and `minLength 3 / maxLength 0` with the empty string; `minItems 3 / maxItems 2` and
  `minLength 5 / maxLength 2` failed as "failed to parse grammar" (llama.cpp's grammar parser refuses
  such a repetition since b12604); and an integer from 6 to 5 failed the generation as a server error.
  Each is refused now while the schema is read, naming the schema path and the bound -- an
  `InvalidRequestException` (`JLLAMA_STATUS_INVALID_REQUEST`) for the `response_format` or `json_schema`
  of a request, a `LlamaException` from `LlamaModel.jsonSchemaToGrammar` -- as llama.cpp already refused
  an `allOf` whose integer ranges do not meet (new `patches/0042`; `CApiStatic.ASchemaWhoseBoundsAdmitNoValueIsRefused`,
  `CApiStructured.ARequestWithASchemaNoValueSatisfiesIsRefusedAndTheModelGoesOn`, both red without it).
- **`OpenAiCompatServer` handled `reasoning_effort` itself, after llama.cpp's rule of b11639, and
  `LlamaModel` had no way to set it.** The chat mapping turned the field into `chat_template_kwargs`
  (`none` into `enable_thinking: false`), so two later rules of llama.cpp's chat parser never applied
  to this server: since b12624 a template that renders `none` as a level of its own gets it, and since
  b12431 a level the template raises on is refused naming the levels it supports -- here it was
  refused with the template's own exception (`Jinja Exception: max is not supported`). The mapping
  forwards the field now, through the new `InferenceParameters.withReasoningEffort(String)`
  (`RequestField.REASONING_EFFORT`, held to upstream's readers by the C++ wire contract), so the
  Ollama `think`, Anthropic `output_config.effort` and Responses `reasoning.effort` translations take
  the same way. `ReasoningEffortIntegrationTest` (CI's draft model with a template that prints the
  level and raises on `max`): `none` and `high` reach the template from the builder and the mapping,
  `max` is refused naming `high`; red against the old mapping on both counts.
- **`TextToSpeech`'s thread count reached the backbone only.** The projector -- the speech pipeline's
  own computation, and the llama contexts it builds itself (tiny-voca's stacks, VoxCPM2's residual LM,
  YuE2's NAR layers) -- ran on the 4 threads `mtmd_context_params_default()` fixes, whatever
  `TextToSpeech(model, mmproj, gpuLayers, threads)`, `jllama_tts_load` or `FfmTextToSpeech.load` was
  given; upstream's own `llama-tts` had the same gap until b12584 (#32664). The projector takes the
  engine's count now (`jllama_tts::build_tts_mtmd_params`; `TtsParams.TheProjectorComputesWithTheEngineThreadCount`,
  red with the default left in place). It matters most next to other work: ggml's threads spin at
  every barrier, so four of them per synthesis on fewer free cores wait for each other. Measured on a
  4-core machine with `CApiQwen3Tts.Code2wavDecodesAcrossItsSeventyTwoFrameWindow` (the generator's
  Qwen3-TTS pair, 2 engine threads): alone 0.71 s before and 0.76 s after, three at a time 525-537 s
  before and 1.5-1.9 s after; the full C++ suite (`ctest -j3`) went from 32 to 3 minutes.
- **Found by the fourth review round of 2026-11-19 (two reviews and a test-gap hunt), each red before
  its fix:**
  - **Two models loaded at the same time on two threads crashed the process** (a segmentation fault
    in 6 of 6 runs): llama.cpp's fit step swapped the process-wide llama logger for one on the loading
    thread's stack, and two overlapping loads restored each other's (`patches/0041`,
    `CApiConcurrency`).
  - **Three ways a load ended the process (the JVM):** a draft that is no model (a projector, a
    control vector) given without `--spec-type` -- llama.cpp read its layer count without looking for
    it (`patches/0038`); `--spec-type ngram-cache` with a lookup cache that is missing or cut short
    (`-lcs`, `-lcd`; `patches/0038`, which also writes the dynamic cache beside the file and renames it
    over it); and the first request to a model whose file was moved or deleted while it slept
    (`--sleep-idle-seconds`): the wake reloads the files and upstream aborts when that fails, so the
    engine refuses such a wake by the missing path and answers once the file is back
    (`CApiDraft`, `CApiNgramCache`, `CApiSleep`).
  - `jllama_finetune` / `LlamaTrainer` reported success when the output could not be written (a
    directory that does not exist): llama.cpp's saver ignores the failed write. The output is tried
    before the training and checked after the save; 0 epochs and an unknown optimizer are refused, as
    `TrainingParameters` refuses them, instead of being trained as one epoch and AdamW.
  - An interrupted or closed `jllama_systemone` / `handleSystemOne` answered OK with an empty body;
    it is `JLLAMA_STATUS_INTERRUPTED`.
  - The C API (a C or FFM host without `JNI_OnLoad`) found no backend module in a modular library
    jar: only `JNI_OnLoad` loaded the modules next to `libjllama`, and ggml's own search looks next to
    the executable. Every C API function that needs a backend loads them first now
    (`backend_modules.cpp`; the modular build jobs run `c_abi_implicit`, the plain-C test without its
    own module load).
  - A second embedded server (`jllama_server_start`, `FfmNativeServer`) while one ran replaced the
    first one's shutdown handler, and the first one's stop never returned. It is refused while one
    runs (`NativeServer` refused it already).
  - An attached `NativeServer` turned log prefix and timestamps back on for the whole process,
    undoing the model's `--no-log-prefix` / `--no-log-timestamps`.
  - Closing a model's `--log-file` or clearing the logger turned a log disabled by `--log-disable`
    back on, onto the console (`patches/0040`); setting a logger or a log file still turns it on.
  - The refusal of a reranker without a classification head read the model before it was
    downloaded, so `--model-url` / `-hf` of such an encoder reranked with meaningless scores; an `-hf`
    repository of presets failed with "could not load model from given file path" and is refused by
    its cause now.
  - A control vector with a direction on a model's multi-token-prediction block passed the
    refusal and was then dropped by llama.cpp (the refusal counted the MTP blocks).
  - `embed("")` was a server error where `embeddings` refuses the empty input as the caller's
    (`InvalidRequestException`); a LoRA list that is no array, an empty or blank speech text and an
    image as the speaker reference are the caller's mistake too; malformed infill fields (`prompt`
    that is no string, `input_extra` that is no array or holds a chunk without text) are refused as
    upstream's `/infill` refuses them instead of being dropped.
  - `jllama_tokenize_json` with pieces on a `--vocab-only` model rendered special tokens as `""`.
  - A device list or projector setting given through the environment (`LLAMA_ARG_DEVICE`,
    `LLAMA_ARG_MMPROJ_OFFLOAD` off) was overridden by the stale-RPC device selection.
  - The name of an importance matrix recorded in a quantized GGUF was cut inside a character when
    longer than 127 bytes.
  - The per-thread numeric locale of every C API call leaked a locale object per call on macOS
    (Apple's `newlocale` copies its base) and did nothing useful on Android (bionic); it no longer
    copies the base on macOS and is a no-op on Android (`CApiLocale.TheNumericLocaleGuardLeaksNothing`,
    red on a macOS job).
  - `ModelParameters` split every value at U+001F into several arguments, so a chat template, an
    alias or a path holding that character injected options into the argv of JNI and FFM; only the
    values of an option of several values (`--control-vector-layer-range`) are several arguments
    now (`CliParametersTest`). The split came with the layer-range fix of the same snapshot and was in
    no release.
  - New tests besides: a chunked request body over the limit is `413`; two natives directories that
    ship one file name fail the load by name (`BackendLoadTest`, which now also runs with
    `net.ladenthin.llama.lib.path` set); the Responses and Anthropic translators' remaining branches;
    `OpenAiServerCli`'s model options; a load-progress or imatrix callback that throws reaches the
    caller unchanged and the next load works; the speech pipelines refuse or speak `cfgScale` /
    `flowSteps` as the request's fault, and an LFM3-Audio raw prompt speaks as the template does; an
    attach to a closed model is refused over JNI and FFM; and the natives load from an extraction
    directory named with `ä` (in a child JVM).
  - Windows: `--grammar-file`, `--chat-template-file`, `-jf`, `--api-key-file` and the lookup caches
    under a path outside ASCII were opened in the active code page (`patches/0039`).
- **Found by the test-gap round of 2026-11-19, each red before its fix:**
  - An OpenAI-shaped embeddings answer named `"gpt-3.5-turbo"` as its model when the request named
    none; it names the server's model or alias, as upstream's route does (`CApiAlias`, `CApiBert`).
  - `"stop": ""` on a raw completion with `messages` replaced the `-r` stop words instead of being
    dropped like an empty entry of a stop array (`CApiTemplateStops`).
  - `decode` / `jllama_detokenize` of a token id outside the vocabulary was a `LlamaException` with
    the C++ library's `vector::_M_range_check`; it is an `InvalidRequestException` naming the id and
    the vocabulary size (`DecodeOutOfVocabularyIntegrationTest`).
  - `jllama_finetune` / `LlamaTrainer` ended the process on a corpus shorter than one training
    window (an assertion in ggml) and on a `val_split` outside [0, 1) given to the C API, and wrote the
    untouched model as a success for a split that left no training window; all three are refused by
    name.
  - `--lora-init-without-apply` (`ModelParameters.setLoraInitWithoutApply`) did nothing: upstream's
    server applies the loaded adapters at their scales to every batch. Such adapters start at scale 0
    now, until `setLoraAdapters` / `jllama_set_lora_adapters` sets one.
  - `--no-log-prefix` / `--no-log-timestamps` had no effect in a load or the embedded server:
    `common_init()`, which turns both on, ran after the parse (`patches/0006`'s `llama_server_parsed`
    no longer calls it; the host calls it before its parse, as `llama_server()` does).
  - A synthesis asking for a delivery and for guidance from a model that refuses either was refused
    as if the guidance alone were the cause; the message names both.
  - A negative slot id named some slot (upstream takes the id modulo the slot count in `size_t`); a
    slot action refuses it (`JLLAMA_STATUS_INVALID_REQUEST`). An id at or above the slot count is
    refused since llama.cpp b13643 (see "Changed").
- **`ModelParameters.setControlVectorLayerRange` failed every load.** It wrote `"START,END"` as one
  argument, while llama.cpp reads `--control-vector-layer-range START END` as two: the parser took
  the next argument as END. The builder renders the two values as two arguments now (`putValues`);
  `ControlVectorLayerRangeIntegrationTest` loads a model with it through JNI. No test had loaded a
  control vector at all: `CApiControlVector` applies one the generator writes, over every layer of
  its range or none.
- **A control vector llama.cpp cannot apply is refused by the load.** One whose width or layer count
  does not fit the model was logged by `common_init_from_params()`, which then returned the context
  without the vector and without the steps after it (the LoRA adapters, the warmup): the model ran
  unsteered and the caller never heard. The load names the vector and the mismatch now.
- **Chat templates read and write their numbers with a decimal point under any locale.** llama.cpp's
  Jinja parses a float literal and the `float` filter with `std::stod` and prints a float through the
  C library, both of which follow `LC_NUMERIC`, which a JVM takes from its environment: under `de_DE`
  `{{ 0.5 }}` rendered as `0,`. Every C API call, the load and the server's worker thread run under
  the "C" numeric locale of their own thread now (`numeric_locale.hpp`), and the process's locale stays
  as it is (`CApiLocale.AChatTemplateReadsAndWritesItsNumbersWithADecimalPointUnderADecimalCommaLocale`,
  red before).
- **`LlamaModel` downloads its model files, and reads a draft's type from it.** The load parses its
  argv as llama.cpp's server example, whose parse leaves the model files to `llama_server()`
  (`common_models_handler_apply`), and the load is no `llama_server()`: `setModelUrl`, `setHfRepo`
  and the draft and projector repositories downloaded nothing, and the load failed on a path nobody
  had written; and a draft's type was never read from its file (an MTP head, a DFlash family draft)
  or its repository's sidecars, so every draft without `--spec-type` ran as `draft-simple`. The load
  runs the handler now, outside the log lock (`CApiDownload`, a model served by a loopback HTTP
  server; `CApiMtp.ADraftWithAnMtpBlockIsReadAsDraftMtpWithoutASpecType`; both red without it).
  `NativeServer` ran it all along.
- **An EAGLE-3 draft without a speculative type drafts as EAGLE-3.** A draft model without
  `--spec-type` (`ModelParameters.setModelDraft` alone) is used as `draft-simple`, which ran an
  EAGLE-3 draft's decoder without the target's layer inputs it reads: it proposed tokens from a
  compute buffer nobody had written, which the target then refused. A draft whose GGUF names the
  architecture `eagle3` is used as `draft-eagle3` now (`CApiEagle3`, over an EAGLE-3 draft the
  generator writes for a llama and a Qwen3-VL target).
- **A speech pipeline with a model of its own speaks after an RPC server went away**
  (`patches/0037`). tiny-voca's stacks, VoxCPM2's residual LM and YuE2's NAR layers are llama models
  the projector builds itself; kept on the CPU they took every registered device, and an RPC server
  a load had registered stays registered, so once it was gone every synthesis with such a pipeline
  failed ("failed to initialize RPC0 backend"). They take the CPU alone now.
- **Voice cloning for Chatterbox, Fish Audio S2, ZONOS3 and VoxCPM2.** `TextToSpeech`,
  `FfmTextToSpeech` and `jllama_tts_supports_speaker_reference` took llama.cpp's
  `mtmd_helper_cap::audio_gen_spk_ref`, which names only Qwen3-TTS and Pocket TTS, so a reference
  clip was refused (`InvalidRequestException`) for four pipelines that clone from one -- among them
  CI's Chatterbox and ZONOS3 pairs, whose projectors carry the speaker encoder. The engine now
  decides by the pipeline and by whether the projector takes audio in, as upstream's `/tts` route
  does (`tts_params.hpp`, `pair_takes_speaker_reference`); the speech contract pins the answer of
  every pair in CI's set, since its cloning case took whatever the pair reported.
- **A slot file carries the LoRA config its state was computed with** (`patches/0021`, renamed
  `0021-server-a-slot-file-carries-the-lora-config-its-state-was-computed-with.patch`). The server
  kept the scales of the files it had saved in a map by path, so a model loaded again -- the next
  process -- or a copy of a file counted every state as computed under no adapters, and the first
  request with adapters cleared it. The config is a section of the file now, after the checkpoints
  and the draft state (`SLRA`, version 1: each adapter's path and scale), and a restore labels the
  state with it on the adapters loaded then, matched by path. A state computed under no adapters
  writes no section and a file without one counts as computed under none, so upstream's format is
  read and written as before for a server without adapters; llama.cpp's own reader ignores the
  section. A section that cannot be read, or that names an adapter at a scale other than 0 which
  the model has not loaded, refuses the restore by the adapter's path (`InvalidRequestException`,
  `JLLAMA_STATUS_INVALID_REQUEST`) and leaves the slot empty, and so does data after the state that
  no section reads -- a checkpoint or draft section that was cut, behind which the config cannot be
  found (`LoraCacheFiles`, `LoraCacheFreshSlot`, red against the previous form).
- **A decoder without causal attention no longer ends the process at its first long prompt**
  (`patches/0036`). Without causal attention a call must fit one ubatch, while the context's batch
  was `--batch-size`: with the defaults (`-b 2048 -ub 512`) a prompt longer than 512 tokens, and
  with `-ub 1` already the load's memory probe, asserted in `llama_context::decode`. Such a
  context's batch is its ubatch now, and the server evaluates a longer input a ubatch at a time
  (`CApiBatchSize.ADecoderWithoutCausalAttentionEvaluatesItsInputAUbatchAtATime`, a random GGUF with
  `attention.causal = false`; an abort without the patch).
- **A cut slot file fails its restore instead of ending the process** (`patches/0035`). llama.cpp's
  file reader does not fail a read past the end of a file on POSIX (it stops short and counts the
  whole length), so `llama_state_seq_load_file` read a truncated slot file -- an interrupted save, a
  full disk -- as a state larger than the file and asserted. The restore is an invalid slot file now and the slot is left empty
  (`CApiSlotFiles.ASlotFileCutInsideItsStateIsRefusedAndTheModelGoesOn`, an abort without the patch). Since
  2026-12-07 every read of the file is checked against the bytes left before it is made: the first form
  checked the size after the state was read, and the values the short reads left behind (a token count, a
  cell count, positions; valgrind: uninitialised values) steered the restore until then. The refusal names
  the end of the file now.
- **RPC servers are registered before the parse, never under the log lock.** The engine parses an
  argv under the lock of the process-wide log, and llama.cpp's `--rpc` handler registers -- connects
  to -- every server it sees: `patches/0015` re-checked a cached registration inside
  `ggml_backend_rpc_add_server`, so the endpoint the engine had just registered was connected to
  again under the lock, and `LLAMA_ARG_RPC`'s servers were registered there for the first time. A
  slow server held every `setLogger` call and every other load for as long as its connect took.
  The servers of `--rpc` and `LLAMA_ARG_RPC` are registered first now (an unreachable one of the
  variable fails the load by name too), the parse sees the argv without its `--rpc` pairs, and a
  previously registered endpoint is asked for its device count outside the lock
  (`ggml_backend_rpc_get_device_count`, which `patches/0015` exposes instead). The same holds for a
  server attached to a loaded model (`NativeServer(model, ...)`), whose `--rpc` servers were
  registered by its parse before. Every registration and read of ggml's device registry by this
  library holds a mutex of its own, which a parse takes before the log lock, so two loads that
  register servers at once no longer race on it. An empty entry (`--rpc a:1,`) is refused, as the
  parse refused it. Measured with a TCP
  proxy delaying every connection by 400 ms: a logger swap during a load with `--rpc`, with
  `LLAMA_ARG_RPC`, during `NativeServer`'s start and during an attach waited about as long as the
  connect before, a few ms now (`CApiRpc.ALoadWithASlowRpcServerDoesNotHoldTheLogLockWhileItConnects`,
  POSIX).
- **A blocking call with `"stream": true` in its body no longer ends the process.** The raw JSON
  calls (`LlamaModel.handleCompletions` / `handleCompletionsOai`, `FfmLlamaModel.completions` /
  `chatCompletions`, `jllama_completions` & co.) passed the body's `stream` on, the server then sent
  the answer in chunks with the same index, and the blocking wait aborted at the second one
  (`GGML_ASSERT "duplicate result received"`). A blocking call answers the whole result now
  (`CApi.ABlockingCallAnswersAStreamRequestWhole`, `ResponseJsonStructureTest`, red without the fix).
- **An embedded server reads its argv once.** `NativeServer` parsed it in the engine and again inside
  llama.cpp, so an option that reads a file which gives its contents once -- `--api-key-file` from a
  pipe or `/dev/stdin` -- was read empty the second time, and the server ran without its key,
  answering every request. Patches `0006` and `0007` add `llama_server_parsed` /
  `llama_server_attach_parsed`, which run on the engine's parameters, and the parse runs under the
  log lock, so a `--log-disable` or `LLAMA_ARG_LOG_FILE` there no longer pauses the log worker
  without it (`CApiServer.AnApiKeyFileThatCanBeReadOnlyOnceProtectsTheServer`, red without the fix).
- **Numbers on the command line are read with a decimal point whatever the locale.** llama.cpp's
  option handlers read them with `std::stof`, which follows `LC_NUMERIC`, and a JVM keeps the locale
  of its environment: under `de_DE` `ModelParameters.setTemp(0.25f)` loaded the model at temperature
  0 and `setRepeatPenalty(0.9f)` refused the load. The engine parses under the "C" numeric locale of the
  calling thread, the process's stays as it was (`CApiLocale`, red without the fix; the Linux C++ job
  generates `de_DE.UTF-8` for it).
- **What `configureParallelInference` / `jllama_configure` set holds after the idle sleep.** The wake
  of `--sleep-idle-seconds` built the context from the load's threads and the slot scheduler took the
  load's similarity; the engine applies the configured values after every wake, wherever they
  differ from the context's (`EngineTuning`, red without the fix).
- **An interrupted stream answers `JLLAMA_STATUS_INTERRUPTED`.** After `jllama_model_interrupt` (and
  therefore during `jllama_model_free`) a receive of a stream in flight answered "Task not found", an
  error that reads as the caller's mistake, and a stream asked for afterwards got a task nobody would
  answer; both are `JLLAMA_STATUS_INTERRUPTED` now (`CApiInterrupt`).
- **A load refused after its parse leaves the log files alone.** A batch of no tokens (below 2 until `patches/0032`) and rank pooling on
  a model without a classification head are refused after llama.cpp accepted the argv, and the
  load's `--log-file` had been opened by then -- closing the file another model logged into. The
  refusal is decided before the file is opened (`CApiLogFile`); a `LLAMA_ARG_LOG_FILE` the refused
  parse opened is closed at once, as after a free or a refused server argv.
- **A second `FfmLlamaModel.close()` returns only once the model is freed.** It returned at once
  while the first was still waiting for the calls in flight, so the weights could still be loaded
  after a `close()` had returned (`FfmLlamaModelIntegrationTest`).
- **The C functions that free or stop catch every exception** (`jllama_model_free`,
  `jllama_server_stop`, `jllama_rpc_server_stop`): one that is no `std::exception` no longer unwinds
  into a C caller.
- **A model woken from its idle sleep no longer calls the load-progress callback of its first load.**
  The server keeps the caller's callback and runs the model load again when `--sleep-idle-seconds`
  woke it -- on its own thread, long after the load returned and its user data was gone (the stack
  object of `LlamaModel`'s constructor, an upcall stub of `llama-ffm` whose arena was closed), which
  could crash the process. The engine forwards to the host during the first load only
  (`CApiSleep`, red without the fix).
- **`FfmLlamaModel.close()` interrupts and waits for the calls in flight, and a call after it is
  refused.** A call that had checked the model was open and then called into the C API while
  another thread closed it used the freed handle -- `FfmNativeServer.startAttached` included. Every
  call holds a read lock now and `close()` the write lock, as `FfmTextToSpeech` and `FfmNativeServer`
  do; `close()` first calls the new `jllama_model_interrupt`, so a blocking completion throws
  within about a second, as with `LlamaModel`, instead of the close waiting for its whole generation
  (`FfmLlamaModelIntegrationTest`, red without the lock and without the interrupt).
- **A speech synthesis that failed no longer leaks its sampler** (`TextToSpeech`, `jllama_tts_*`).
- **An embedded server closes the `--log-file` it opened when it stops.** `NativeServer` parses its
  argv inside llama.cpp, where `--log-file` opens the process-wide log file, and nothing closed it:
  every later line of the process, from any model, went into the stopped server's file, and Windows
  could not delete it while the JVM ran. The server now owns the file as a model load does, in the
  classic and the attached mode (`CApiLogFile`, red without the fix).
- **A text the vocabulary cannot spell is refused with the cause.** A SentencePiece-style vocabulary
  without byte tokens has nothing for a character it has no token for, and llama.cpp's lookup threw
  the bare `unordered_map::at`; tokenization, completions, embeddings, infill, reranking and the
  reasoning budget's message now say that the vocabulary has no token and no byte tokens for a
  character of the text (`CApiTokenizers`).
- **A chat template llama.cpp cannot parse fails the load instead of ending the process**, and every
  refused load parameter names its reason. `common_params_parse` called `exit(1)` for any error that
  was not an invalid argument -- the chat template check of `setChatTemplate` among them -- so the JVM
  ended with the reason on stderr; for the others it answered `false` and the reason reached stderr
  only, while the `LlamaException` said "Failed to parse model parameters". Patch `0031` returns
  `false` there too and keeps the reason (`common_params_parse_error()`), which the load appends:
  "Failed to parse model parameters: the supplied chat template is not supported: ...", or
  `error while handling argument "--override-kv": ...` without the usage text
  (`CApiParseErrors`, `LoadRefusalTest`). The requests of a command line -- `--help`,
  `--completion-bash`, `--version`, `--list-devices`, `--cache-list` -- still end the process with
  status 0, as upstream intends; none of them is a `ModelParameters` setter.
- **A quantized model no longer carries the path of its importance matrix.**
  `LlamaQuantizer` / `jllama_quantize_imatrix` wrote the path they were given into
  `quantize.imatrix.file` (and passed on a path a matrix carried as its dataset), so a published
  GGUF named the directories of the machine it was made on. Both keys hold the file name now, as
  upstream's `llama-quantize` writes them since #32000.
- **Windows: slot files under a non-ASCII path.** Inside `java.exe` llama.cpp read the slot
  directory and the checkpoint / draft-state appendix of a slot file in the ANSI code page: a
  directory outside ASCII failed the model load ("not a directory"), and a file name outside ASCII
  put the draft state into a second, mis-named file, after which save and restore both reported
  success without it. Patches `0024` and `0025` read both as UTF-8. The calibration text of an
  importance matrix, the legacy output of a merge and the trainer's `training_file` are read and
  written as UTF-8 there too, and a legacy importance matrix is read from such a path (patch `0026`).
  A speaker reference of `POST /tts` crosses to the engine in a temporary file created for its
  owner alone: POSIX permissions `rw-------`, on Windows an access control list naming the owner
  (where the user name resolves to no principal, the request fails rather than writing a file its directory's rules would open to others). Still ASCII-only on Windows: a download target (README).
- **`TextToSpeech.synthesize()` works more than once per instance.** Every call after the first failed
  with `prompt processing failed` (llama.cpp: "inconsistent sequence positions"): the Qwen3-TTS
  pipeline numbers each prompt from position 0 and leaves the KV cache to the caller, and the engine
  never cleared it, so the previous synthesis was still there. It now clears the sequence before each
  synthesis, as upstream's server does (`prompt_clear` before `set_input`); `FfmTextToSpeech` and the
  C function `jllama_tts_synthesize` share the fix. Unseen until now because the integration test
  loaded a fresh instance for its one synthesis; `TtsIntegrationTest` now shares one instance and
  synthesizes on it repeatedly.
- **`cpu-linux-s390x` loads on glibc 2.28, like the other Linux CPU jars** (RHEL 8, Ubuntu 20.04,
  Debian 10 and later, z13 or newer). The 6.0.0 jar was cross-compiled against the
  ubuntu runner's glibc 2.39 sysroot and needed `GLIBC_2.38`, `GLIBCXX_3.4.32` and `CXXABI_1.3.13`, so
  it failed on RHEL 8/9 and Ubuntu 22.04 with `GLIBC_2.38 not found`. `build-linux-s390x` now
  cross-compiles with clang against the manylinux_2_28 s390x image unpacked as a sysroot
  (`.github/manylinux/manylinux_2_28-s390x-sysroot`, `s390x-toolchain.cmake`: glibc 2.28,
  gcc-toolset-14's libstdc++ treatment); the library references `GLIBC_2.27`, `GLIBCXX_3.4.25` and
  `CXXABI_1.3.11`, and its C++ suite runs under qemu against that runtime. Mixing clang's objects with
  the toolset's GCC-built `libstdc++_nonshared.a` needs one linker script
  (`.github/manylinux/s390x-typeinfo-names.ld`): clang aligns typeinfo name strings like `char`,
  GCC loads them with `LARL`, which needs an even address, and the link failed whenever the layout put
  the one it kept on an odd one (`misaligned symbol _ZTSSt19_Sp_make_shared_tag`). `-fdata-sections`
  puts every typeinfo name within the script's reach, and `verify-native-deps.py` fails an s390x
  library with a typeinfo name at an odd address -- in every build, not only in the one whose layout
  happens to come out odd.
- **The Android AAR poms no longer carry `checker-qual`.** The 6.0.0 `llama-android` and
  `llama-android-opencl` poms listed `org.checkerframework:checker-qual:4.3.1` at `compile` scope,
  which the core keeps `provided`, so it was in every Android consumer's dependency graph. Not a crash
  on Android (D8 consumes its major 55 classes), an avoidable dependency. The AAR poms now take their
  dependency list from `llama/pom.xml`, scopes included, instead of a hand-kept one, and the consumer
  R8 rules gain `-dontwarn org.checkerframework.**` for the checker's qualifiers in the class files.
  An app that used checker-qual's annotations itself through the AAR has to declare it.

### Added
- **`json.ChatStreamAssembler`: a streamed chat completion becomes the answer of the same request
  without `stream`.** It reads a Server-Sent Events body (`parseStream`, or line by line with
  `acceptLine`) or the chunk strings `LlamaModel.streamChatCompletion` hands its sink (`acceptChunk`),
  joins content and `reasoning_content` per choice, rebuilds the tool calls, keeps the last finish
  reason, `usage` and `timings`, and hands the result to `ChatResponseParser` (`toResponse`) or out as
  the non-streaming JSON (`toCompletionJson`). A data line that is not JSON, a chunk with an `error` and
  a body without `data: [DONE]` throw `ChatStreamAssembler.InvalidStreamException` instead of passing
  for a short answer; heartbeat comments are skipped. Tested against `OpenAiCompatServer`'s own
  stream, and with Qwen3-0.6B: a greedy request streamed and not streamed gives the same text,
  reasoning, finish reason and token counts. `ToolCallDeltaAccumulator` moved from the `server` to the
  `json` package and is public, so the server's protocol translators and the assembler share it.
- **`/v1/realtime` of the embedded server tested end to end** (`RealtimeNativeServerIntegrationTest`, with
  LFM3-Audio, property-gated): the session's audio formats, a text and a spoken answer, spoken input, a
  transcription session and a tool call (llama.cpp b11946 / b11960), over the JDK's WebSocket client.
- **Text to speech with LFM3-Audio, and a voice.** A model whose GGUF carries a `"tts"` chat template
  (LiquidAI's LFM3-Audio, llama.cpp b11941) speaks the prompt rendered from that template, as
  llama.cpp's own `/tts` route and `llama-tts` do; before, `TextToSpeech` handed it the raw text. New
  `TextToSpeech.synthesize(text, speakerReferenceAudioPath, language, voice, maxFrames, topK, seed)`
  (and the same on `FfmTextToSpeech`, over the new C function `jllama_tts_synthesize_voice`) takes the
  voice preset (`"female"` or `"male"` for LFM3-Audio); for such a model an empty language leaves the
  template's default (`en`), Qwen3-TTS keeps `"english"`. Covered by `TtsChatTemplateIntegrationTest`
  against `LiquidAI/LFM3-Audio-2B-GGUF` (property-gated, not in the CI set).
- **Deferred tools** (llama.cpp b11940): `new ToolDefinition(name, description, schema, true)` sends
  `"defer_loading": true`, `ContentPart.toolReference(name)` a `tool_reference` part, and
  `ChatMessage.toolResult(callId, parts...)` a tool result made of parts, so a tool-search tool can
  reveal deferred tools one at a time; a template that supports it (LFM3's) renders a tool's definition
  only where a reference names it.
- **`ModelMeta.supportsReasoningEffort()` and `getReasoningEffortLevels()`**: the model meta carries the
  chat template's capabilities (`chat_template_caps`, as upstream's `/props`), including the reasoning
  effort levels the template renders differently (llama.cpp b11944).
- **Router memory accounting in the JVM** (`--models-memory-margin`, llama.cpp b11930) works with
  `NativeServer.setWorkerCommand`: the router's measure child is a worker JVM too and reports the
  model's memory before it loads (`RouterModeMemoryMarginIntegrationTest`).
- **Faster prompt processing for MoE models on the CPU** (`llama/patches/0022`): the expert matmuls
  over repacked weights batch the tokens of an expert through `gemm` and hand their work out
  dynamically, instead of one gemv per token on a fixed thread split. With trained weights
  (gpt-oss-20b MXFP4, Qwen3-30B-A3B Q4_K_M, OLMoE-1B-7B Q4_0) prompt processing is +13 % to +66 %
  on a Zen 3, a Neoverse-N1 and an IBM z16, generation unchanged
  ([`docs/benchmarks/moe-repack-real-weights.md`](docs/benchmarks/moe-repack-real-weights.md)).
  `LlamaModel.setCpuMoeBatched(false)` (or `GGML_CPU_REPACK_MMID_BATCHED=0`) restores upstream's
  path for a comparison on one's own machine.
- **`TextToSpeech.supportsSpeakerReference()`** (and `FfmTextToSpeech.supportsSpeakerReference()`,
  C API `jllama_tts_supports_speaker_reference()`): whether the loaded pair clones a voice from a
  speaker reference clip, llama.cpp's `mtmd_helper_cap::audio_gen_spk_ref` (b11901, #31183) --
  Qwen3-TTS and Pocket TTS do, Soprano does not. A pair that does not now refuses a reference clip
  with a `LlamaException` naming it, instead of the generic "TTS input rejected" it failed with.
- **Capabilities in `getModelMeta()`**: `ModelMeta.supportsChat()` (false only for a
  text-to-speech-only model), `supportsAudioGeneration()` (speech output, the embedded server's
  `POST /tts`) and `supportsAudioStream()` (realtime transcription, `/v1/realtime`), from a new
  `capabilities` object of the meta JSON (`chat`, `audio_gen`, `audio_stream`) that llama.cpp's
  server derives from the loaded projector. Absent, and therefore `false`, for a vocab-only load.
- **The post-release check runs by itself** (`.github/workflows/post-release.yml`, after the Publish
  run of a `v*` tag, or by hand with a tag). It audits the published release from the outside:
  - through bernardladenthin/actions' new `java/audit-publication`: the run and its jobs, the files
    against the contract, Maven Central, the signatures, every file's provenance, the bytecode
    floors and the next version;
  - through `.github/post-release-check.py`: the natives jars, their provenance with the patch hash
    recomputed from the tag, the source archive, the AARs and the cache-free tag build;
  - through a consumer on Java 8 per platform: `llama-platform` resolved from Central into an empty
    local repository, the server smoke and the embedded WebUI.

  Run against 6.0.0 it reports exactly the one known finding, checker-qual in the AAR poms.
- **`verify-aar-poms.py`: the published AAR poms are checked against the core pom** in
  `package-android-aar` -- exactly the core's compile-scope dependencies, at its versions and at
  `compile`.
- **`smoke-glibc-floor`: every Linux CPU jar is loaded on RHEL 8.10 in CI**, on its own architecture
  (x86-64 and aarch64 natively, s390x under qemu), from the published jars, in Red Hat's UBI 8 OpenJDK
  21 runtime image (glibc 2.28, GCC 8's libstdc++). The set is derived from the glibc floors
  (`check-natives.py floor-set`), and `check-natives.py` fails when the job's rows differ from it.
- **`verify-native-deps.py` also holds the libstdc++ floor**: the directories with a glibc floor may
  not reference a version above `GLIBCXX_3.4.25` / `CXXABI_1.3.11`, and `Linux/s390x/cpu` is held to
  `GLIBC_2.28` like the other manylinux directories. Its output names the highest `GLIBC`, `GLIBCXX`
  and `CXXABI` version of every library.

## [6.0.0] - 2026-10-26

### Upgrading from 5.1

Everything a 5.1 consumer has to change, in one place; the bullets below record each change where it
happened. Nothing was published between 5.1.0 (2026-08-29) and this release, which is 6.0.0 because
the first two items break every existing consumer at upgrade.

1. **The natives are separate jars.** `net.ladenthin:llama` is the Java classes only; a 5.1-style
   `<dependency>` on it alone resolves to a jar without natives and fails at the first load with
   `UnsatisfiedLinkError`. Depend on **`net.ladenthin:llama-platform`** with `<type>pom</type>`
   (Gradle: `implementation("net.ladenthin:llama-platform:6.0.0")`) -- the classes plus the CPU
   natives jar of every desktop platform -- or name the natives jars you need by classifier
   (`cpu-linux-x86-64`, `metal-macos-aarch64`, ...). A GPU is one **more** jar next to them
   (`cuda13-linux-x86-64`, `vulkan-windows-x86-64`, ...: one ggml backend module each, loaded when
   its driver is installed, skipped otherwise); the 5.1 GPU classifiers were complete replacement
   jars, and the `-jar-with-dependencies` fat jars are gone. The natives need the library jar of
   the **same version**: mixing a 6.0.0 module jar with another build's library jar fails the load
   before anything is extracted. Without Maven: a natives jar is a zip of one directory, and
   `-Dnet.ladenthin.llama.lib.path=<that directory>` loads it (README, "Natives outside Maven").
2. **The shipped SLF4J binding is `slf4j-simple`, not `logback-classic`.** `logback.xml` is no
   longer read; configure with `simplelogger.properties` or `-Dorg.slf4j.simpleLogger.*`, or
   exclude `org.slf4j:slf4j-simple` and declare your own binding. `checker-qual` no longer reaches
   your classpath at all (`provided` scope).
3. **Builder methods renamed or removed.** `setTensorReadLazy` / `TensorReadLazyMode` are
   `setLazyMode` / `LazyMode`; `enableFlashAttn()` and `ModelFlag.FLASH_ATTN` are gone, use
   `setFlashAttn(FlashAttn)`; twelve methods that wrote a name llama.cpp no longer reads are
   deleted without a deprecation window (`withTfsZ`, `withPenalizeNl`, `withPenaltyPrompt`,
   `withUseChatTemplate`, `withChatTemplate`, `setGrpAttnN`/`-W`, `enableDumpKvCache`,
   `setHfRepoV`/`setHfFileV`, `enableMlock`, `disableMmap` -- the Removed section names the
   replacement where one exists, e.g. `setLoadMode(LoadMode)`). The attach-mode server reads the
   endpoint toggles from `ModelParameters` now (`enableMetricsEndpoint()` & co.), not from its argv.
4. **Both servers listen on 9931 when no port is given**, llama.cpp's default since b11521:
   `NativeServer` follows llama-server, and `OpenAiCompatServer` (`OpenAiServerConfig.DEFAULT_PORT`,
   the `--port` default of its command line) moved from 8080 to the same port. Pass `--port` (or
   `OpenAiServerConfig.Builder.port(int)`) where a fixed port matters, and point clients that were
   configured for `http://localhost:8080` at the new port.
5. **Platform floors:** Windows 10 or newer (Universal CRT), macOS 15.0, glibc 2.28 on Linux
   x86-64 and aarch64 (RHEL 8, Ubuntu 20.04, Debian 10 and later), Android API 28. The s390x jar is
   the exception: glibc 2.38 and the libstdc++ of GCC 13 (Ubuntu 24.04, SLES 15 SP6, Debian 13; not
   RHEL 8/9, not Ubuntu 22.04), because it is cross-compiled on `ubuntu-latest`. The ROCm jars
   need a ROCm 10 runtime, the CUDA jars CUDA 13. 32-bit Windows and the `msvc-windows-x86-64` jar
   no longer ship.
6. **Rejected requests** come back as `InvalidRequestException` (a `LlamaException`, so existing
   handlers still match) with the bare reason as the message; the OpenAI-compatible server answers
   `400` for them.
7. **The Java floor is still 8.** The C API (`jllama_api.h` in every natives directory), the
   provenance record (`jllama-build.txt`, `LlamaModel.getJllamaBuildInfo()`) and upstream's own
   `libllama` next to `libjllama` are additions; nothing else about loading or calling changed.
8. **Values that were ignored or misread are refused when they are set** (`IllegalArgumentException`,
   see Changed): `TrainingParameters` -- and with it both `LlamaTrainer.finetune` overloads -- checks
   its documented bounds (`epochs` at least 1, `valSplit` in `[0, 1)`, exactly one of `trainingText` /
   `trainingFile`, `modelPath` and `outputPath` set); `ModelParameters.setPredict` refuses values below
   `-1` (`-2` stopped every request after one token; `0` behaves like `1`);
   `addLoraScaledAdapter` / `addControlVectorScaled` refuse a path containing a colon, i.e. every
   absolute Windows path, which llama.cpp's `FNAME:SCALE` format cannot express (load the adapter with
   `addLoraAdapter` and set its scale with `LlamaModel.setLoraAdapter`, or use a relative path); an
   empty or blank JSON fragment (`withJsonSchema("")`, `withToolsJson("")`, ...) and a `NaN` or
   `+Infinity` token bias are refused instead of being sent as `null` or dropped; so are a
   `ToolDefinition` parameter schema that is not exactly one JSON value (it was sent as a string,
   which llama.cpp then refused without naming the tool) and an empty path for `addLoraAdapter` /
   `addControlVector`.
9. **The repeatable adapter options add up.** A second `addLoraAdapter`, `addLoraScaledAdapter`,
   `addControlVector` or `addControlVectorScaled` call adds to the first instead of replacing it, as
   their Javadoc always said; code that relied on the last call winning now loads every adapter.
10. **One request, one prompt, one completion.** Several prompts in one request
    (`"prompt": ["a", "b"]`) and an `"n"` other than 1 are refused as invalid requests
    (`InvalidRequestException`, `400` in the servers) on every native path -- `LlamaModel.handle*` and
    the streams, the C API, `llama-ffm` and every route of `OpenAiCompatServer` -- where the first prompt
    and a single choice used to be answered without a word. Send separate requests; a token array is
    still one prompt.
11. **`ServerMetrics.getCumulativeUsage()` counts the cached prompt tokens**: `getPromptTokens()` is now
    evaluated + cached tokens, like the `usage` of a response. Read `getProcessedPromptTokens()` (or
    `getCumulativeProcessedPromptTokens()`) where the evaluated tokens alone were meant.
12. **`LlamaModel.chatBatch` runs at most 64 requests at once** on threads of its own, and
    `completeBatch` / `completeBatchWithStats` submit every request from the calling thread; neither
    uses the common `ForkJoinPool` any more.
13. **`OpenAiCompatServer`**: `--model-id` / `--model-alias` refuse a comma, an empty value and
    leading or trailing whitespace, and a model file name with a comma is advertised with `_` in its
    place; `/api/generate` without `"raw": true` applies the model's chat template, as Ollama does
    (send `raw: true` for a bare completion); a route answers its own path only, so a sub-path such as
    `/v1/messages/batches` is `404` (upstream's token-count routes are served, see Added); a negative
    rerank `top_n` is `400`. Values the translations used to replace or drop without a word are
    refused with `400`, as upstream or the protocol does (see Fixed): a `max_tokens` below `-1`, a
    number field of the wrong type on every chat route (`"max_tokens": "100"` ran without a limit; a
    boolean is refused too), `top_logprobs` without `logprobs: true`, `logprobs: true` on a streamed
    request with tools, a `tool_choice` naming a tool the request does not carry or an object of a type
    other than `function` (Anthropic: other than `auto`, `any`, `tool`, `none`), an Anthropic image
    source other than `base64` or `url`, and on `/v1/responses` an input item of an unknown type, an
    `input_image` without a URL and a `function_call` whose `arguments` is not a string; on
    `/api/generate` a `prompt` that is not a string (it was answered as a preload, see Changed), a
    `format` that is neither `"json"` nor a schema object (on `/api/chat` too), and without `raw` a
    `template` or a `context`, which the chat template cannot apply. Anthropic's named
    `tool_choice` (`{"type": "tool", "name": ...}`) now forces that one tool instead of allowing any.
    A failure after a stream has started is reported as the route's error event (a `data:` error
    object, an Ollama `{"error": ...}` line, Anthropic `event: error`, Responses `response.failed`)
    and logged at WARN, where it ended the stream as if the answer were complete.
14. **Infill fields and messages on the raw completion paths take effect or are refused.**
    `complete` / `completeWithStats` / `generate` with `withInputPrefix` or `withInputSuffix` now
    infill and need both fields and a model with FIM tokens; with `withMessages(...)` they render the
    messages through the chat template, stop at the template's own stop strings, apply a reasoning
    budget through the template's thinking tags, and refuse a non-empty prompt, the infill fields or
    a chat-only field (`response_format`, `tools`, `tool_choice`, `parallel_tool_calls`,
    `top_logprobs`, `thinking_budget_tokens`) next to them (see Fixed). All of them used to be
    dropped without a word. Without messages, a reasoning budget needs its tags from the request
    (`withReasoningBudgetStartTag` / `withReasoningBudgetEndTags`, see Added).
15. **Slot files are file names inside `--slot-save-path`.** `LlamaModel.saveSlot` / `restoreSlot`,
    `Session.save` / `restore` / `checkpoint` / `fork`, the C API's `jllama_slot_action` and
    `llama-ffm` take a file name, which the library resolves inside the directory
    `ModelParameters.setSlotSavePath(...)` names, as llama.cpp's own slot route does; up to 5.1 the
    argument was the path itself and the directory had no effect. Without the directory saving and
    restoring are a `LlamaException`, and a name with a directory part, `..` or nothing is an
    `InvalidRequestException`; `eraseSlot` needs neither. `SessionCheckpoint.getFilepath()` is
    `getFilename()`. Load with `setSlotSavePath(dir)` and pass `"slot0.bin"` where you passed
    `dir + "/slot0.bin"`. Slot files written by 5.1 do not restore at all (llama.cpp's state format
    moved on, see Changed); regenerate them.
16. **`LlamaLoader.initialize()` loads once per JVM.** A second call after a successful load returns
    without searching again; a `net.ladenthin.llama.lib.path` or `net.ladenthin.llama.backend` changed
    in between takes effect only in a new JVM, which the loader says once on stderr. It used to load a
    second copy of the library and replace the build info, although the JVM keeps using the first.
17. **A malformed stream envelope is an error, not the end of the stream.** `ChatStreamChunkParser.feed`
    throws `ChatStreamChunkParser.MalformedEnvelopeException` (an `IllegalArgumentException`) for an
    envelope that is not `{"data": <object or array>, "stop": <boolean>}` -- an empty one included,
    which used to end the stream; through `LlamaModel`'s streams it is a `LlamaException` (`500` in
    the server).
18. **`llama-langchain4j` streams tool calls in a different order.** `onCompleteToolCall` of a call
    fires when the next call starts, not at the end of the stream, and arguments that arrived before
    a call's name are reported through `onPartialToolCall` once the name is known, so the partial calls
    add up to the complete arguments; a fragment that would change a call already reported complete
    fails the stream through `onError`.

### Added
- **llama.cpp b11887** (from b11639, in thirteen steps: b11760, b11761, b11799, b11800, b11803, b11809, b11814, b11815, b11820, b11827, b11881, b11883, b11887). What the
  range brings to a consumer: `POST /tts` (llama.cpp b11781, #26603, speech from a TTS-capable model through the
  embedded server) and the realtime transcription WebSocket `/v1/realtime` (b11780, #30636), both served by
  `NativeServer` -- classic and attach mode -- and not by the Java transport or `LlamaModel` yet; a
  TTS-capable model lists `"audio"` in `ModelMeta.getOutputModalities()`; `HTTP_PROXY` / `HTTPS_PROXY` /
  `NO_PROXY` honoured by the model download (b11699, #21752); logprobs with speculative decoding (b11776);
  Kolibri-1 as upstream's own architecture (b11709, see its entry); the NEON fp32->fp16 selection upstream
  (b11761, this project's #30505); two architectures from the last step, Flint (`FlintForCausalLM`, b11803,
  #30928) and SenseNova U1 (text plus its vision projector in mtmd, #28919), and a jinja fix (#30941: a
  `namespace` attribute is no longer shadowed by a dict method of the same name, so `ns.items` is the
  attribute again, as in jinja2). The b11809 step (2026-10-22): LoRA adapters on prism.hadamard
  folded matmul weights load now (#30910; an adapter on a latent lookup table such as `token_embd` is
  still refused), dflash reads an optional `fc.input_scale`, OpenCL gets an F32-to-I32 ARGMAX kernel
  (#30897, embedded in the three OpenCL module jars) and WebGPU Q2_0 -- nothing here changed. The b11814
  step (2026-10-22): `tokenizer.ggml.clean_spaces` is a GGUF key (#30940; the converter writes it from
  `tokenizer_config.json`, and the pre-tokenizer defaults turn the clean-up of spaces before punctuation
  off for `lfm2`, `glm4`/`glm5`, `dbrx`, `exaone4`, `mellum2`, `minicpm5`, `gemma-4`,
  `granite-embed-multi-311m` and `chatglm-bpe` models, whose detokenized text keeps that space now), Pixtral GGUFs tokenize with the Tekken
  pre-tokenizer (#30960), KleidiAI v1.32.0 with SVE Q8_0 kernels (#30808, not built here) -- nothing
  here changed. The b11815 step (2026-10-22, one commit): the SYCL `CONV_2D` kernel accepts the
  channel-fastest CWHN layout instead of aborting (#30363), which reaches the two SYCL module jars.
  The b11820 step (2026-10-22): llama.cpp's rerank route takes typed items (#29625) -- the query and each
  document a string or `{"text": ..., "image": ...}`, the images ranked through the projector -- which
  `NativeServer` serves; `OpenAiCompatServer` reads the text half (see "Reranking" under Fixed) and
  `LlamaModel.rerank` stays text-only. Also Nemotron models with more Q heads than `n_embd / head_dim`,
  the `domyn-small` pre-tokenizer and a `tokenizer.ggml.metaspace.prepend_scheme` GGUF key (#23343), and
  `posix_memalign` in the Vulkan buffers (#30828). The b11827 step (2026-10-22): `--mlock` locks the
  parts of a split host buffer too (a CUDA pinned host buffer above 4 GB, which it skipped before), SYCL
  mat-vec kernels on the Intel XMX engines for short batches (#29864, `GGML_SYCL_ENABLE_XMX_ESIMD`), an
  OpenCL depthwise `CONV_2D_DW` (#30900), the MiniCPM-OCR 1.0 projector (#30979), a DFlash drafter
  fix for qwen4exp (#30927) and fewer graph inputs for glm5-next (#30932) -- nothing here changed.
  The b11887 step (2026-10-25, 4 commits, tagged): a request's `dry_sequence_breakers` (`InferenceParameters
  .withDrySequenceBreakers`) lose their duplicates and more than 64 distinct ones are refused as an invalid
  request -- each costs a scan of the vocabulary when the sampler is built, so a long list exhausted CPU and
  memory (#31035; the sampler itself stops at 64 for `--dry-sequence-breaker` with a warning); Qwen4-exp
  models with merged tensors (#31028). No patch changed.
  The b11883 step (2026-10-25, 2 commits, tagged): a grammar nested deeper than upstream's new limit is
  refused instead of overflowing the stack while it is parsed (#29755, for #29495), and quantizing 4D
  tensors counts their rows with `ggml_nrows()` and finds MoE experts by name (#30820). No patch changed.
  The b11881 step (2026-10-25, 54 commits; upstream had not tagged the number yet, so the pin names the
  commit `fa3645feb`): llama.cpp's server entry point is one function per role now (#31113), which
  `NativeServer` does not show -- `0006` and `0007` were rewritten onto it, and attach mode registers
  upstream's own route table instead of a copy; JSON nested more than 128 levels deep (tools, tool-call
  arguments, `chat_template_kwargs`, `json_schema`, the `/v1/systemone` body) is refused as an invalid
  request instead of overflowing the stack of the thread that walks it (#30242); `-hf` downloads of one file
  from several processes are serialized by a lock shared with the hf CLI (#29312); DeepSeek V4.1 Flash
  (#31086), Soprano TTS in mtmd (#28607, not tried with `TextToSpeech` here), a `MUL_MAT_ID` index of -1
  that skips the slot (#26631), `-sm tensor` refused for architectures with MoE amax rescaling (#31081),
  jinja's `select`/`selectattr` arguments (#31059), Nemotron-3.5-Embed tokenization (#30974) and an
  overflow in `ggml_time_us` (#30969).
  Two patches dropped (`0016`, `0019`), `0006` rewritten, `0007` refreshed and rewritten.
- **`RouterModel.Status.INCOMPLETE`** (llama.cpp b11714): a router download that never finished is listed
  as `"incomplete"` without a worker; it was `UNKNOWN` here.
- **`/v1/messages` passes `id_slot` through and merges `extra_params`** like upstream (llama.cpp b11756 and
  b11795, #30856): llama.cpp's own sampling parameters (`seed`, `min_p`, `repeat_penalty`, ...) travel in an
  `extra_params` object and win over a translated key; the two keys the translation reserves for its own
  answer (`verbose`, `response_fields`) stay its own.
- **The C API of `libjllama` (`jllama_api.h`, shipped in every natives directory).** Every operation
  of `LlamaModel`, `LlamaQuantizer`, `NativeServer` (classic, attach and the router's worker
  command), `RpcServer`, `TextToSpeech` and `LlamaTrainer` is a plain C function with an opaque
  handle, JSON text in and out, status codes with a thread-local `jllama_last_error()`, typed
  `*_free` functions for what the library returns, and C function pointers for the load-progress
  and log callbacks -- callable from C, C++, Python's ctypes or Rust without a JVM. The JNI entry
  points are thin shells over the same functions, so one implementation serves both call paths
  (`jllama_engine.{hpp,cpp}` holds it; the JNI files hold no server logic any more).
  `jllama_api_version()` is the library's Maven version, and a function present in `x.y.z` keeps
  its semantics in every later `x.y.*`. On Windows the linker's import library `jllama.lib` ships
  next to the header. `test_c_api.cpp` drives the whole surface inside `jllama_test` over a tiny
  random GGUF it writes itself, in every `C++ Tests` job; `docs/c-api.md` is the consumer page.
- **`net.ladenthin:llama-ffm`: Java 22+ without JNI.** The C API through the Foreign Function and
  Memory API -- `FfmLlamaModel`, `FfmTaskStream`, `FfmNativeServer`, `FfmRpcServer`,
  `FfmTextToSpeech`, `Jllama` -- over the same natives jars, loaded by the core's `LlamaLoader` (so
  `llama-platform`, the GPU module jars and `lib.path` apply unchanged), JSON in and out, the core's
  exceptions. Java floor 22 for this module only; the core stays Java 8. Built with a JDK 25 toolchain
  next to the reactor's JDK 21 (`maven-toolchains-plugin`), tested model-backed in CI
  (`test-java-llama-ffm`, gating both publish jobs). Not for Android.
- **Upstream's own C API ships next to `libjllama` (layer A).** On every modular platform (Linux
  x86-64 / aarch64, Android, Windows x86-64 / arm64) `libllama` and `libmtmd` are shared libraries
  of their own in the natives directory, exporting exactly upstream's `llama.h` / `mtmd.h` from the
  patched source -- the same file names and symbols as upstream's release zips. A plain-C test
  program (`src/test/c/test_c_abi.c`, `ctest c_abi`) links them in every modular build job, the
  first `ctest` those jobs run. macOS and s390x stay one static library.
- **Build provenance in every natives directory.** `jllama-build.txt` names the fetched llama.cpp
  commit, the classifier, the `net.ladenthin:llama` version and commit, the carried patches and one
  hash over them, the compiler, the vendor toolkit and the signature state, next to a CycloneDX
  `jllama-sbom.json`; `LlamaModel.getJllamaBuildInfo()` returns the keys and `Diagnose` prints them.
  `docs/patches.md` is generated from the patch headers and held current by CI. The `package` and
  publish jobs attest build provenance through Sigstore (`gh attestation verify --owner
  bernardladenthin <file>` proves a jar, a natives jar, a pom or an AAR came out of this workflow
  at a given commit, which the `.asc` alone cannot), and every Maven module attaches a CycloneDX BOM.
- **The natives directory is a contract, loaded from `lib.path` with the jar branch's logic.**
  `-Dnet.ladenthin.llama.lib.path=<dir>` (and `java.library.path`) now preloads what the
  directory's `jllama-extras.txt` names -- which is what makes the modular Windows build loadable
  from a directory at all, since Windows does not resolve `jllama.dll`'s imports next to the DLL --
  reads `jllama-build.txt`, reports listed files that are missing, recognises the GPU modules next
  to the library and prints the same loader line as the jar branch; the backend filter and the
  temp-directory cleanup run only when the jars are reached, so a stale filter cannot fail a
  `lib.path` start, and a failed load names its reason. `LlamaModel` warns when the loaded natives
  name another llama.cpp tag than the classes jar pins. `NativeLibraryLoadSmokeTest` launches a
  fresh JVM through `lib.path` on every Java test job, and every natives smoke unpacks the published
  jars into a directory and starts from it with no natives jar on the classpath. README, "Natives
  outside Maven", documents the directory, how to fetch a natives jar without Maven and the WDAC /
  AppLocker case.
- **The patched llama.cpp source of a release is an asset of its own.**
  `archive-llama-source` packs the pinned commit with the patches applied, reproducibly, as
  `llama.cpp-b<nnnn>-jllama-<version>-src.tar.gz`, signed and attached with the Maven artifacts;
  `test-source-archive` builds the C++ suite from that archive before either publish job runs, and a
  consumer rebuilds a release with `-DFETCHCONTENT_SOURCE_DIR_LLAMA.CPP=<unpacked>`.
- **Modular natives: the GPU backends are additive module jars, and every platform a GPU can join is
  built modular.** A GPU natives jar (`cuda13-linux-x86-64`, `vulkan-windows-aarch64`, ... -- 15 of
  them) now holds **only** ggml's backend module for that GPU (`libggml-cuda.so`, `ggml-vulkan.dll`,
  ...; CMake option `JLLAMA_MODULE_ONLY`), and the library jar of the platform (`cpu-<os>-<arch>`,
  `metal-macos-aarch64` -- 8, what `llama-platform` collects) holds `libjllama` with ggml's shared
  libraries and the CPU backend modules (`JLLAMA_BACKEND_DL`; Linux x86-64 / aarch64, Windows x86-64
  / arm64 and Android x86-64 / aarch64 are modular, s390x and macOS stay static). `LlamaLoader` puts
  every GPU module jar of the platform it finds on the classpath next to the library, and ggml loads
  each module whose vendor runtime is installed; a module without its runtime is skipped (the loader
  logs `native backend '<lib>' loaded ... with GPU module(s) a, b`, `JNI_OnLoad` logs the backends and
  devices ggml registered) and the model runs on the CPU modules. Several GPU jars on one classpath
  are fine (llama.cpp dedups devices by `device_id`). A module jar alone is not enough: it needs the
  library jar of its platform **from the same build** -- every natives directory carries
  `jllama-build.txt` (the llama.cpp tag, written by CMake), and the loader refuses a module whose tag
  differs from the library's before extracting anything (`UnsatisfiedLinkError` naming both jars).
  Consumers: `llama-platform` + the GPU module jar(s), or
  `jbang --deps net.ladenthin:llama:<v>:<classifier> net.ladenthin:llama:<v>` (the classes jar's
  `Main-Class` is `ServerLauncher`). The GPU jars are built like upstream's GPU release zips
  (`ggml-cuda` & co. as the only target); the CPU jars like upstream's `win-cpu` / `ubuntu-cpu`.
- **`examples/server/pom.xml`**: the llama.cpp server from Maven Central with Maven -- `mvn exec:java
  -Dexec.args="-m model.gguf"` on the CPU of every desktop platform (`llama-platform`), one profile
  per GPU module jar named after its classifier (`-P cuda13-linux-x86-64`), and `-P assembly package`
  for a local `jar-with-dependencies` of exactly that combination. `check-natives.py` holds its
  version and profiles to `natives.csv` and the README.
- **Windows on ARM is modular too** (`cpu-windows-aarch64`: `jllama.dll`, `ggml.dll`, `ggml-base.dll`,
  `ggml-rpc.dll` and one `ggml-cpu.dll` -- ggml builds no ARM variant set for Windows), so the
  `vulkan-windows-aarch64` and `opencl-windows-aarch64` module jars join it; its C++ suite moved to a
  job of its own, `test-cpp-windows-arm64` (a static `clang-cl` build with the tests), as on every
  modular platform.
- **The Android AARs are modular too.** `llama-android` carries `libjllama.so`, `libggml.so`,
  `libggml-base.so`, `libggml-rpc.so` and one `libggml-cpu-<variant>.so` per ARM feature level
  (ggml's Android list, `android_armv8.0_1` ... `android_armv9.2_2`: dotprod, fp16, i8mm, SVE/SVE2,
  SME; x86-64 the 14 desktop levels) under `jni/<abi>/`, of which `JNI_OnLoad` scores and loads the
  best **by soname** (an app's libraries may stay inside the APK, so there is no directory to scan;
  the libraries carry no run path either -- bionic's search path is the app's native-library
  directory, and CMake's Android platform emits none); `llama-android-opencl` holds
  `libggml-opencl.so` alone and **depends on `llama-android`** (type `aar`), so declaring the OpenCL
  AAR is enough and AGP merges the two `jni/` trees -- additive, like the module jars on the desktop.
  A device without an OpenCL ICD runs on the CPU modules with a log line instead of needing the other
  flavor.
- **`net.ladenthin.llama.backend` is a filter over the GPU module jars**: `vulkan`, `cuda13,vulkan`,
  or `cpu` for none; a named module whose jar is not on the classpath, or an unknown name, fails the
  load with a message naming the jar to add. Unset, every module jar on the classpath is used.
- **The smoke sets.** `package` assembles, per desktop platform, the classpath a consumer gets --
  the classes jar, its runtime dependencies, the library jar and every GPU module jar of the platform
  (`package-smoke-sets.sh`, the jar list from `check-natives.py smoke-set`) -- and the `smoke-natives`
  matrix (Linux x86-64 / aarch64, Windows x86-64 / arm64), `smoke-natives-macos` and
  `smoke-agent-linux` launch the published jars from it: the loader line must name every GPU module
  of the platform, so each module put in place and skipped by ggml on the GPU-less runner is proven
  on the jars that go to Central. `check-natives.py` derives the targets from `natives.csv` and fails
  on one without a smoke job.
- **The loaded backends and devices are logged at start-up.** `JNI_OnLoad` logs, after loading the CPU
  modules next to the library, how many backends ggml registered and which devices they report (reaches
  `LlamaModel.setLogger`), and `LlamaLoader` prints how many module files it extracted for a backend:
  a module ggml cannot load fails silently (`GGML_LOG_DEBUG` only, no dialog on Windows), and without
  these lines a GPU module with a missing runtime was indistinguishable from one that was never there.
- **README: Windows clients under WDAC / AppLocker.** The DLLs are not Authenticode-signed and are
  extracted to `%TEMP%`; the troubleshooting section names the way out (`net.ladenthin.llama.lib.path`
  pointing at an allow-listed directory) and why the OpenPGP release key cannot sign them.
- **`ModelParameters.enableMetricsEndpoint()` / `enablePropsEndpoint()` / `enableSlotsEndpoint()` /
  `disableSlotsEndpoint()`** (`--metrics`, `--props`, `--slots`, `--no-slots`): the HTTP frontend's
  endpoint toggles, needed since `NativeServer` attach mode serves the model's own routes (see Fixed).
- **`test-cpp-windows-x86_64`**: the C++ suite on Windows x86-64 with plain clang (a static build with
  the tests), the compiler the shipped `cpu-windows-x86-64` natives are built with now; the two MSVC
  jobs keep running it with `cl.exe`. Gates both publish jobs like every other job.
- **`-D` overrides for the four shipped test models.** `net.ladenthin.llama.text.model`, `.draft.model`,
  `.reasoning.model` and `.rerank.model` override `TestConstants.MODEL_PATH`, `DRAFT_MODEL_PATH`,
  `REASONING_MODEL_PATH` and `RERANKING_MODEL_PATH` the way every capability-specific model already had
  one, so a developer can run the suite against models already on the machine (README "System
  Properties Reference"). The defaults stay the CI model set, which `TestConstantsTest` pins over the
  `DEFAULT_*` constants.
- **`InvalidRequestException`** (`net.ladenthin.llama.exception`, a `LlamaException`): the JNI layer now
  throws it wherever llama.cpp's own HTTP server answers `400` (`invalid_request_error`) -- a body that is
  not valid JSON, a missing `"prompt"` / `"messages"` / `"input_prefix"`, an empty embedding input, an
  unknown `encoding_format`, a parameter outside its hard limits, a prompt over the context size, and a
  `std::invalid_argument` or `common_json_error` out of tokenization, prompt formatting or the
  `/v1/systemone` handler (the same rule as upstream's `ex_wrapper`). Everything else stays a plain
  `LlamaException`. A `catch (LlamaException)` keeps catching both.
- **`RouterModel.getContextLength()`** (llama.cpp b11538, #30228): the context length a model was
  trained with, which the router now reads offline from the GGUF for `GET /models` (`context_length`,
  `<arch>.context_length`) -- known before the first load, like the modalities; `0` from a server before
  b11538 or for a file without the key.
- **CI proves HTTPS in both directions on the published jars.** The natives smokes (Linux x86-64 /
  aarch64, Windows x86-64 / arm64) and the macOS smoke each start the server behind a self-signed
  certificate (`--ssl-key-file` / `--ssl-cert-file`; a plain-HTTP request to the port must be refused)
  serving a model it downloaded itself from an `https://` URL (the 1 MB `stories260K.gguf` of
  `models.csv`) with the operating system's certificate store -- the check that would have caught the
  Linux defect below, and the only one that can see the macOS one (the runner has Homebrew's OpenSSL).
- **`examples/jbang/Chat.java`**, a one-file console chat that [JBang](https://www.jbang.dev) runs without a
  checkout or a build (`jbang https://github.com/bernardladenthin/java-llama.cpp/blob/main/examples/jbang/Chat.java
  model.gguf`). Its `//DEPS` lines name the classes jar and the CPU natives jar of every desktop platform
  themselves -- JBang treats a `pom` dependency such as `llama-platform` as a BOM and puts nothing of it on the
  classpath -- and `check-natives.py` holds them to the `platform=yes` rows of `natives.csv` and to the README's
  release version.
- **`ModelParameters.setMoeCacheMib(int)`** (`--moe-cache-mib`, llama.cpp b11480, EXPERIMENTAL upstream): a
  GPU cache for the MoE expert weights a `setCpuMoeLayers` / `--cpu-moe` setup keeps in host memory,
  split among several GPUs like the layers; `0` (the default) disables it.
- **Kolibri-1 support** (Aleph Alpha, architecture `kolibri1`, 78B German/English reasoning MoE): upstream's own
  implementation since llama.cpp b11709 ([ggml-org/llama.cpp#30673](https://github.com/ggml-org/llama.cpp/pull/30673)),
  which this library carries from the b11760 bump on; before it the patch `0016-model-kolibri1.patch` (dropped at
  that bump, see `docs/history/dropped-llama-patches.md`). The patch also loaded the GGUFs of the two community
  converters; upstream does not -- it requires the keys its own converter writes and knows no pre-tokenizer
  `kolibri1` -- so those files must be reconverted with upstream's `convert_hf_to_gguf.py` (b11709 or later).
  Guarded by `test_kolibri1.cpp`, which compares tiny random models with an independent reference written from
  Aleph Alpha's vLLM implementation, now against upstream's code.
- **`GpuSplitMode.TENSOR`** (`--split-mode tensor`, tensor parallelism, EXPERIMENTAL upstream). The mode
  existed upstream before; since llama.cpp b11450 (#26610) it also works across RPC servers.
- **Input/output modalities on `RouterModel` and `ModelMeta`** (llama.cpp b11429, #29987):
  `getInputModalities()`, `getOutputModalities()` and `isDecisionModel()`, from upstream's new
  `architecture` object of `GET /models` (the router computes it offline, so a decision model is
  recognisable before its first load) and, for a loaded `LlamaModel`, from the same metadata in
  `getModelMeta()`. Empty against a server before b11429.
- **`vulkan-windows-aarch64` natives jar** (Windows on ARM with a Vulkan 1.2+ driver), following
  upstream's new Windows arm64 Vulkan release (llama.cpp b11395, #29954). Built natively on
  `windows-11-arm` with `clang-cl`; a module jar, additive to `cpu-windows-aarch64` like
  `opencl-windows-aarch64`.
- **`ModelParameters.setDraftSampling(DraftSampling)`** (`--spec-draft-sampling`, llama.cpp b11368):
  `PROBABILISTIC` samples the speculative draft and has the target verify it by rejection sampling,
  which accepts more drafted tokens at a temperature above zero; `GREEDY` is upstream's default. Applies
  to a draft model and to a model's own MTP heads.
- **Decision models: `LlamaModel.handleSystemOne(String)`**, llama.cpp's TypeSafe-compatible
  `/v1/systemone` API (upstream b11361): typed `choice` / `score` / `noul` questions about a state,
  answered with probabilities in one forward pass, for the decision models upstream supports (laya,
  julia-1, lev, openjev, kev, ...). The JNI method forwards to upstream's own route handler, so the
  request and response are exactly the HTTP endpoint's; `NativeServer` serves `POST /v1/systemone` in
  classic and attach mode. A model that is not a decision model throws a `LlamaException`.
- **`net.ladenthin:llama-atmosphere-agent` on Maven Central**, at the core's version: the agent's thin jar
  (with `Main-Class`), sources and javadoc, published right after the reactor. Its pom names
  `llama-platform` as a runtime dependency, so `jbang net.ladenthin:llama-atmosphere-agent:<version>`
  starts it with the CPU natives of every desktop platform, no checkout and no download by hand. The
  release-asset jar without the core stays on the GitHub release. The agent's version now moves with the
  core's; `check-natives.py` fails when they differ.
- **`InferenceParameters.withLogitBiasJson(String)`**: `logit_bias` as one checked JSON value in either
  form llama.cpp's request schema reads -- an array of `[token, bias]` pairs or OpenAI's object of
  token ids to biases, `false` banning a token. The OpenAI request mapper forwards a client's
  `logit_bias` with it, and `n_probs` with `withNProbs`, on every chat route.
- **`InferenceParameters.withResponseFields(String...)`** (request field `response_fields`,
  `RequestField.RESPONSE_FIELDS`): upstream's projection of the native answer, and with `withVerbose`
  of the `__verbose` object of an OpenAI answer, onto slash-separated paths (`timings/predicted_n`);
  the projected key is the whole path, and a path the result lacks is dropped without an error, as
  upstream does. The OpenAI mapper forwards a client's `response_fields` and answers `400` for
  anything but an array of strings.
- **`RouterModel.getAliases()` and `isNamed(String)`**: the aliases `GET /models` lists for a model
  (`--alias` of a preset), parsed by `RouterModelsResponseParser`; `RouterClient.findModel` and
  `awaitModelLoaded` match a model by its id or any alias, as the router resolves the name of a
  request.
- **`OpenAiServerConfig.Builder.totalSlots(int)` / `getTotalSlots()`** (advertised as `total_slots` in
  `GET /props`) and the `OpenAiServerCli.Options.toServerConfig` overloads taking the context size
  of one slot and the slot count of the loaded model, which `OpenAiCompatServer.main` now passes.
- **`RerankResponseParser.toDocumentScores(...)`**: the document-to-score map of a rerank result in
  the order of the documents (see Fixed).
- **`ModelParameters.enableContextShift()`** (`--context-shift`, `ModelFlag.CONTEXT_SHIFT`): llama.cpp
  has context shifting off by default, so a slot stops when its context is full; this turns it on.
  `disableContextShift()` said the default was "enabled"; its Javadoc now names upstream's default, and
  each of the two methods replaces an earlier call of the other, so the later call wins.
- **`OpenAiCompatServer` serves upstream's token-count routes**: `POST /v1/messages/count_tokens`
  (Anthropic, `{"input_tokens": N}`; Claude Code asks there), `/v1/responses/input_tokens` and
  `/v1/chat/completions/input_tokens` (`"object": "response.input_tokens"`), each also without the
  `/v1` prefix. The body is translated as on the generating route, rendered by the model's chat
  template and tokenized as llama.cpp counts it; a refused translation is `400` in the route's error
  form. Content that only the multimodal projector can count (image, audio, video) is `501` naming
  the part, where upstream counts it -- a count that left it out would be too low. The new default
  method `OpenAiBackend.countTokens(JsonNode)` (`501` unless overridden) carries it;
  `LlamaModelBackend` implements it.
- **The reasoning budget's tags in the builder**: `InferenceParameters.withReasoningBudgetStartTag`,
  `withReasoningBudgetEndTags` and `withReasoningBudgetMessage` (`reasoning_budget_start_tag`,
  `reasoning_budget_end_tags`, `reasoning_budget_message` of llama.cpp's completion schema), so
  `withReasoningBudgetTokens` takes effect on `complete()` / `generate()` without messages too. An
  empty tag or no end tag is an `IllegalArgumentException`; with messages, and on the chat paths, the
  template's own thinking tags win where it has some. The budget starts counting at a start tag the
  model generates (one at the end of the prompt is not seen, as upstream; use messages there), and a
  tag the vocabulary holds as a special token shows as text only with `preserved_tokens`.
  `reasoning_control` gets no builder method: it arms the sampler for llama.cpp's runtime
  `reasoning_end` action, which this library does not offer.
- **Images on the raw completion paths.** The raw completion requests over JSON
  (`LlamaModel.handleCompletions` / `handleCompletionsOai` / `streamCompletionsOai`), the C API and
  `llama-ffm` take upstream's multimodal prompt object, `"prompt": {"prompt_string": "... <marker>
  ...", "multimodal_data": ["<base64>"]}`, on a model loaded with `--mmproj`; it was refused as if
  the model had no projector. `ModelMeta.getMediaMarker()` (`media_marker` of the model meta, as
  upstream's `/props`) names the marker, which llama.cpp draws per process unless
  `LLAMA_MEDIA_MARKER` pins it. Markers that do not match the images, data that is not base64 and a
  prompt that ends on the image are invalid requests -- the last one aborted the process inside
  llama.cpp. The default method `OpenAiBackend.mediaMarker()` passes the marker to the Ollama
  translation.

### Changed
- **`bernardladenthin/actions` pinned at v1.0.3.** v1.0.3 makes the snapshot publication survive
  GitHub: the Central snapshot transfer lists the jobs of older runs 50 per page and repeats GitHub
  reads on a server error, and a refused move of the `snapshot` tag deletes and re-creates it (both
  failed in java-llama.cpp's first snapshot dispatch on v1.0.1). v1.0.2 before it carried a
  documentation change only:
  the license collector's `python3 -c` guard must use single-quoted Python string literals, because
  `exec-maven-plugin` drops a double quote out of an argument on Windows. This repository does not use
  that construct, so nothing changes here; the pin moves so all four repositories stay on the same tag.
- **The shared CI code moved to [bernardladenthin/actions](https://github.com/bernardladenthin/actions).**
  The build-check library, the publication gate and its consumers, the signing-key checks and the
  shared scripts and workflows are actions and reusable workflows there, pinned by commit; the
  `shared-files` job and `.github/shared-files.sha256` are replaced by the `repository-checks` job,
  configured in `.github/actions-config.json`: the files this repository must carry are compared with
  the templates there, and the publication wiring and a dry run of the release asset contract are
  checked in every pull request. This repository's own checks (`.github/buildcheck/`: natives,
  patches, native dependencies, HIP offload, WebUI licenses) stay here and build on its library.
- **README corrected against the code** (an audit of every section, 63 findings): no 32-bit Windows
  natives; the snapshot channel is a manual Publish run, not every push; OpenVINO is opt-in wherever
  the loader's additive rule is described; the static library jars (macOS, s390x) and the single
  Windows-arm64 CPU module; the release assets (AARs, the agent jar, the signed source archive); the
  build options the configure overrides; GPU backends are module builds, not a `-DGGML_CUDA=ON` of
  the library, and `-DLLAMA_CURL` is gone; the loader's search order and the four Windows extras; the
  `jllama-files.txt` rule when a module is added to a natives directory; `handleTokenize` /
  `handleDetokenize` take plain arguments; `/v1/completions` streams; `OpenAiServerConfig.builder()`
  and the `x-api-key` header; `--rpc` in the CLI list; the `INCOMPLETE` / `UNKNOWN` router statuses;
  RPC ships in the library jars; the LangChain4j streaming adapter and its mapped features; the agent's
  prompt and status line; `chatWithTools` stops at `withMaxToolRounds`; the infill prompt position;
  the mmproj device-offload table; video input takes `data:` URIs and URLs; the reactive sections'
  cancellation semantics (a reader released cancels the generation; an unclosed one runs to its natural
  stop), the Kotlin wrappers' cancellation, the Akka snippet; the logging verbosity split; the Android
  AAR's ABIs, the emulator coverage, the from-source recipe (paths, Gradle 9, dependencies, ProGuard);
  the Windows import table; the PIT scope; three test properties added to the reference table.
- **The SYCL natives jobs install upstream's toolchain**, as llama.cpp's `ubuntu-24-sycl` / `windows-sycl`
  release jobs do: Intel's Deep Learning Essentials 2026.1.4 and oneDNN 2026.0.2 offline installers (upstream
  since b11654, #30131), pinned by URL, instead of the unpinned apt packages on Linux and the 2025.3.3 bundle on
  Windows; and the Level Zero loader/SDK upstream's jobs have had since #21597 / #29273. **Two consequences
  for the shipped modules:** both now import the Level Zero loader (`libze_loader.so.1`, `ze_loader.dll`; the
  Intel GPU driver's) and carry ggml-sycl's Level Zero allocation path (`GGML_SYCL_SUPPORT_LEVEL_ZERO_API`),
  which the modules built so far never had -- their import lists carried no loader; and the Windows module
  needs the oneAPI **2026** runtime (`sycl9.dll`, `mkl_sycl_blas.6.dll`) where the 2025.3 build needed
  `sycl8.dll` / `mkl_sycl_blas.5.dll` -- with the older runtime on `PATH` the module no longer loads, and
  ggml skips it silently (the CPU modules run). README names the runtime per jar.
- `TextToSpeech` follows llama.cpp b11796 (#30902): `mtmd_helper::gen_audio` is initialised explicitly and
  the synthesis input starts from upstream's defaults (a `stream` flag joined the struct, off here). No
  change to the Java API; a projector without audio generation is refused with a message, as before.
- Build tooling bumped in step with the sibling repositories: `anthropics/claude-code-action` v1.0.258,
  `github/codeql-action` v4.39.1 and `actions/setup-python` v7.1.0 (clang-format workflow).
  maven-clean-plugin 3.5.0, maven-install-plugin 3.2.0, maven-deploy-plugin 3.2.0 and
  maven-dependency-plugin 3.11.0 are now declared in the reactor's pluginManagement and in
  `llama-atmosphere-agent`: no POM named them, so their versions came from whichever Maven ran the build.
  Maven 3.9 runs clean 3.2.0, install and deploy 3.1.x and dependency 3.7.0; the Ubuntu runners' Maven
  3.10.0 already matches, except that it leaves the dependency plugin to the newest release.
  `dependency:build-classpath` and `copy-dependencies` give the same output under 3.7.0 and 3.11.0.
- Dependencies and build tooling bumped in step with the sibling repositories: Jackson 2.22.3 ->
  2.22.4 (`jackson.version`, which the `jackson-bom` and the AAR pom follow), LogCaptor 2.12.7 ->
  2.13.0 (test; still requests log4j 2.26.1, so the log4j floor guard is unchanged); in the agent
  Atmosphere 4.0.72 -> 4.0.75 and central-publishing-maven-plugin 0.11.0 -> 0.12.0 (the reactor
  already had it); jsign 7.2 -> 7.6 for the Windows code signing (`sign-windows-natives.sh`, new
  SHA-256; same options, same eSigner authentication path); Gradle 9.8.1 -> 9.8.2 (`GRADLE_VERSION`
  and the shared `verify-signing-key-gradle` job).
- **Values that were ignored, misread or left to fail at load time are refused when they are set,
  with an `IllegalArgumentException` naming the value:**
  - `TrainingParameters.toJson()` (and so `LlamaTrainer.finetune`) checks the documented bounds before
    the JNI call: `epochs(0)` ran no epoch and wrote the unchanged model to `outputPath` as a silent
    success, both corpus fields set let `trainingFile` win, a `valSplit` outside `[0, 1)` (`NaN`
    included) reached ggml unchecked, and a missing `modelPath` / `outputPath` was a bare
    `NullPointerException`.
  - `ModelParameters.setPredict` refuses values below `-1`. Its Javadoc promised `-2` = "until
    context filled", which is a setting of llama.cpp's completion tool: in the server a slot counts
    only `-1` as unlimited, so every request stopped after its first token without an error
    (measured). The Javadoc of `setPredict` and `InferenceParameters.withNPredict` now says that `0`
    behaves like `1`, and that the server answers a per-request `n_predict` of `-2` as an invalid
    request.
  - `setRopeScaling(LONGROPE)` and `setRopeScaling(MAX_VALUE)` throw, where they made the model
    unloadable (llama.cpp's parser takes only `none`, `linear` and `yarn`); `UNSPECIFIED` removes the
    option and leaves the model's default, as `setPoolingType(UNSPECIFIED)` now does too (it left an
    earlier `--pooling` in place).
  - A token bias of `NaN` or `+Infinity` (`withTokenIdBias`, `withTokenBias`) is refused, and
    `-Infinity` bans the token: Jackson wrote non-finite floats as strings, which llama.cpp skips, so
    banning a token that way had no effect.
  - `JsonParameters` refuses an empty or blank fragment (`withJsonSchema("")`,
    `withResponseFormat("")`, `withToolsJson("")`, ...), which the strict reader parsed to nothing and
    the request carried as `"key": null`, i.e. generation ran without the schema the caller set.
  - `ModelParameters.addLoraAdapter("")` and `addControlVector("")` are refused ("`--lora` needs a
    non-empty file path"): an empty path was silently overwritten by the next call, or reached
    llama.cpp, which failed the load with a message that did not name the option.
  - `OpenAiServerConfig.Builder.heartbeatMillis` refuses a value of `0` or below: as the period of the
    heartbeat timer it made every streamed request fail with `200` and an
    `IllegalArgumentException` error event, reported as the client's fault.
  - `OpenAiServerCli` refuses a `--port` outside 0..65535 as a usage error before the model loads;
    `OpenAiCompatServer.main` used to load the model, which can take minutes, and then die with an
    uncaught "port out of range".
- **`LlamaModel.completeBatch`, `completeBatchWithStats` and `chatBatch` no longer run on the common
  `ForkJoinPool`**, whose `availableProcessors() - 1` threads the application shares: 8 requests on
  8 slots ran 3 at a time on a 4-core machine (measured). `completeBatch` and
  `completeBatchWithStats` submit every request from the calling thread and then receive the results
  in order, releasing the requests already submitted when a submission fails; `chatBatch`, whose
  native call submits and waits in one, runs each request on a daemon thread of its own, at most 64
  at once, and throws the first failure of any kind only after every request has finished (an
  `Error` used to end the wait while other requests still ran). In all three, an `Error` -- an
  `OutOfMemoryError` while a large request is rendered or its result read -- no longer skips the
  release of the requests already submitted or the receiving of the others, and every failure after
  the first is attached to it as a suppressed exception instead of being dropped.
- **`llama-langchain4j` reports a streamed tool call complete when the next one starts.**
  `onCompleteToolCall` of every call came only at the end of the stream, after the partial calls of
  the following ones; it now fires for the earlier calls as soon as a call with a higher index
  arrives, as langchain4j's own OpenAI integration does, so a handler can run a tool while the model
  still streams the next. A call that has no name yet stays open until the stream ends, and a
  fragment that would change a call already reported complete fails the stream through `onError`
  (an `IllegalStateException` naming the index) instead of silently diverging from the reported call.
- **Ollama `/api/generate` follows Ollama's semantics.** It completed every prompt raw; now a request
  with `suffix` is fill-in-the-middle as before, one with `"raw": true` a bare completion (a `system`,
  `template` or `context` next to it is refused with 400, as Ollama does), and any other goes through
  the model's chat template with `system` as the system message and the prompt's `images`, `format`
  and `think` honoured, answering `thinking` next to `response`. A request with neither a prompt nor
  a suffix -- how clients preload a model -- is answered at once with Ollama's load response
  (`done: true`, empty `response`, `done_reason` `"load"`; a single object even when streamed)
  instead of answering an empty user turn. A `prompt` that is not a string (an array, an object, a
  number) is refused with `400` and Ollama's error body, as Ollama does when it binds the request,
  before any of these branches; it was taken for a preload or for an empty prompt. Three deliberate
  differences from Ollama remain: a request with a suffix but no prompt stays fill-in-the-middle at
  the start of the file (Ollama answers it with the load response), an empty `"suffix": ""` counts as
  a suffix, and `keep_alive: 0` does not unload the model and is answered `"load"` (Ollama unloads
  and answers `"unload"`). `/api/chat`
  without messages is answered the same way, as Ollama preloads with it; it was refused with `400`.
- **`OpenAiCompatServer --model-id` / `--model-alias` take a value llama.cpp keeps as one alias.**
  llama.cpp splits `--alias` at commas and strips every part, so `--model-id my,model` was advertised
  as `my,model` in `/v1/models` and named `model` in every answer, and a blank id fell back to the
  model path. A comma, an empty value and leading or trailing whitespace are a usage error now; an id
  derived from a file name replaces a comma with `_` and is trimmed (blank: the default id).
- **`libjllama` exports only its interface.** Hidden visibility for the project's own translation
  units, a version script on ELF and an exported-symbols list on macOS keep the statically linked
  llama, llama-common, mtmd, cpp-httplib and BoringSSL symbols local: the Linux library exported
  14,220 symbols, 47 of them JNI -- an accidental C++ ABI with no header contract -- and exports
  `JNI_OnLoad`, `JNI_OnUnload`, `Java_*` and `jllama_*` now, which `verify-native-deps.py` holds it
  to (ELF `.dynsym`, PE export directory, Mach-O symbol table) in `package`.
- **Every build input is pinned by content.** All `uses:` of the workflows carry the action's commit
  SHA (Dependabot keeps them current); CI refuses a llama.cpp fetch by tag name
  (`JLLAMA_REQUIRE_COMMIT`), and `JLLAMA_GIT_COMMIT` stays set after upstream publishes the tag;
  googletest is pinned by commit; the sccache archives are checked against mozilla's SHA-256s, the
  CUDA redist archives against NVIDIA's manifest, the OpenVINO archives and the Vulkan arm64
  installer against the checksum each vendor publishes next to the file.
- **The Windows DLLs are Authenticode-signed with the project's SSL.com certificate (eSigner) on a
  publish run started with the new `sign_windows` switch**, snapshot or release alike -- the job
  `sign-windows-natives` (`.github/sign-windows-natives.sh`: jsign, the secrets of the `maven-central`
  environment, an RFC 3161 timestamp) re-uploads the Windows natives artifacts signed, `signed=yes`
  in each directory's `jllama-build.txt`, and `verify-native-deps.py` refuses an unsigned DLL on such a
  run. Without the switch every build says `signed=no`, as before, and the job runs as a no-op in
  the unprotected environment `unsigned` rather than being skipped: a skipped job skips every job
  behind `package` with it (GitHub's dependency-chain rule), which is what the first form did -- the
  smoke sets, the report and both publish jobs of every run from 2026-10-16 to 2026-10-22 were
  skipped behind a green `package`, with the run concluding "success". (Azure Trusted Signing, the
  first choice, takes no individual in Germany and was dropped before it ever ran.) The first run to
  reach `package`'s natives-jar load step after that (39763815465) died in `smoke-natives-jars.sh` on
  `path: unbound variable`: the F269 commit had replaced the script's classpath line with the
  Main-Class check, and `bash -n` cannot see an unbound variable. The line is back, proven with a
  stub `java` that records the classpath it is given.
- **A `v*` tag release is built without the shared compiler cache.** `USE_CACHE` is `false` on every
  tag ref whatever the dispatch input says, so each natives build of a release compiles every object
  in the job that ships it; snapshots and PR builds keep the sccache/Depot cache. The cache provider
  is thereby out of a release's trust chain.
- **Lombok-generated code carries JSpecify nullness** (`lombok.addNullAnnotations = jspecify` in the
  shared `lombok.config`): the generated `equals(Object)` / `canEqual` parameter is `@Nullable`, as
  `Object.equals` promises. Under the `@NullMarked` packages it read as non-null before, which
  SpotBugs 4.10.5 (JSpecify-aware since this release) reported as
  `NP_METHOD_PARAMETER_TIGHTENS_ANNOTATION` on 27 value and parameter classes, and which told a
  consumer's nullness checker the same wrong contract about the published bytecode. Build tooling:
  spotbugs-maven-plugin 4.10.4.1 -> 4.10.5.0, JLine 4.4.7 -> 4.4.8 (the agent).
- **The local agent speaks ACP through SDK 0.80.0** (`com.agentclientprotocol:acp-core` +
  `acp-json-jackson2`, from 0.18.0 -- upstream's binary-incompatible release of 2026-10-08). The wire
  format is unchanged, so `AcpServerTest`, which drives the server with plain JSON, is unchanged too; the
  port is mechanical: session updates go out through `sendSessionUpdate` without the discriminator
  argument the records now write themselves, `session/request_permission` is a call on the prompt
  context's `client()`, `awaitTermination()` replaces `await()`, and the constructors that gained the
  protocol's new tool-call `name` carry the agent's tool name there (`read_file`, `shell`, ...), so an
  editor can show it next to the title.
- **Build tooling in step with the sibling repositories:** Spotless 3.10.4, Checker Framework 4.3.1,
  `exec-maven-plugin` 3.6.4 in `examples/server/pom.xml` -- which `check-versions.py` reads now, so the
  drift it had (3.6.2 against the reactor's 3.6.4) can no longer go unseen -- and the Compose compiler
  plugin 2.4.21, the Kotlin the POMs already used. `check-versions.py` compares the Kotlin Gradle
  plugins of every `*.gradle.kts` with the POMs' Kotlin from now on: Dependabot bumps `kotlin.version`
  and never sees the Gradle files.
- **`print-host-info.sh` is a shared file** (`.github/shared-files.sha256`, in all four repositories):
  the runner's CPU at the top of every test job, which is how a chosen CPU module or a timing is read
  against the hardware the job drew.
- **Upgraded the pinned llama.cpp from b11538 to b11556**, one reviewed step (18 commits, 96 files, no
  `tools/ui` change, so the WebUI is unchanged). All twelve patches apply unchanged and every drop-check
  still finds its defect. In the range: a request pinned to a **busy** slot (`id_slot`,
  `InferenceParameters.withSlotId`) no longer runs the prompt-cache update on that slot while another
  generation uses it -- a RAM-cache match used to be loaded under the running generation, which then
  continued on the wrong context (#30295); AVX2 CPUs with F16C convert fp16 in hardware (#30270 -- the
  `haswell` CPU module and every x86 module below AVX-512); a race in the CUDA/HIP flash-attention tile is
  fixed (#30103); upstream's **vendored nlohmann/json carries a backport of the deep-nesting fix**
  (#30253, nlohmann/json#5387: copying, `dump()` and comparing a value nested deep enough crashed) -- and
  every TU of `libjllama` compiles against that vendored copy, measured from the include order, so the
  FetchContent `v3.12.0` is shadowed (CLAUDE.md, `TODO.md`); `common_batch` gained a per-token `state`
  embedding for MTP drafting (#30257, no project code builds those tokens); `--slot-save-path` reads
  `LLAMA_ARG_SLOT_SAVE_PATH` (#30272); new model support (Prism Bonsai 2 27B #29600, MiniCPM-V 4.7 #29416)
  and backend work (Vulkan `mul_mat_id`, SYCL MXFP4 MoE, OpenCL MoE kernels, MMVQ on sm_60) need nothing on
  the Java side. Per-step record: `docs/history/llama-cpp-breaking-changes.md`.
- **Upgraded the pinned llama.cpp from b11556 to b11558**, one reviewed step (2 commits, 7 files, no
  `tools/ui` change, so the WebUI is unchanged). In the range: the RPC backend's logging is one header
  with **`GGML_RPC_DEBUG` as a verbosity level 0-3** instead of an on/off flag (#29544), and its server
  lines (`Starting RPC server`, `Accepted client connection`, `Client connection closed`) go through
  ggml's log callback instead of `printf` -- stderr by default, and a `LlamaModel.setLogger` sink sees
  them at verbosity 4 like every ggml INFO line; the OpenCL module's Adreno kernel selection respects the
  image size limit and the weights' batch dimensions (#30310). Patch `0015` (embeddable RPC) is
  refreshed onto the rewritten logging context with the same changes; the other eleven apply unchanged
  and every drop-check still finds its defect. Per-step record:
  `docs/history/llama-cpp-breaking-changes.md`.
- **Upgraded the pinned llama.cpp from b11558 to b11574**, in 5 reviewed steps, each ending at a tag
  (b11559, b11560, b11570, b11573, b11574; 16 commits, 69 files; one `tools/ui` fix, which the
  auto-followed WebUI picks up). What reaches this project: **ggml's shared libraries hide their
  symbols by default** (#30014, under `BUILD_SHARED_LIBS` only, i.e. the modular library jars) --
  everything `libjllama` and the modules take from `ggml` / `ggml-base` is public API, verified by a
  local modular build and the Java native-load smoke over it; `llama_perf_context_data` reports
  **compute-graph reallocations** (#30329: two appended fields and a `graph reallocs` log line per
  slot, no JSON change, so `Timings` and `getMetrics()` are untouched); two new **decision model
  types** for `/v1/systemone` (#30378 vllm-decision2 with a strict payload, #30383 vllm-d3 with
  non-causal attention) behind an unchanged contract for the existing ones; `--kv-unified` reaches the
  speculative example (#30095). Patch `0012` is refreshed onto #30299's `tests/CMakeLists.txt`
  (`LINK llama`); the other eleven apply unchanged and every drop-check still finds its defect.
  Per-step record: `docs/history/llama-cpp-breaking-changes.md`.
- **No fat jars, no release assets beyond the Maven artifacts.** The all-backends
  `llama-<v>-all-<os>-<arch>-jar-with-dependencies.jar`, the default CPU fat jar and the agent's
  `llama-atmosphere-agent-<v>-jar-with-dependencies.jar` are gone (see Removed): with modular natives
  a jar of every backend of every platform is the opposite of the point, and a consumer's classpath is
  what Maven resolves. The GitHub Release and the rolling `snapshot` pre-release attach the Maven
  artifacts -- classes jar, natives jars, poms, sources, javadoc, the AARs -- with the `.asc`
  maven-gpg wrote for Central, and nothing else; `github-release-signed` / `github-snapshot` sign
  nothing themselves any more. Replacements: `jbang --deps net.ladenthin:llama:<v>:<classifier>
  net.ladenthin:llama:<v> …` and `examples/server/pom.xml` (above); the agent through
  `jbang net.ladenthin:llama-atmosphere-agent:<v>`, a GPU as one more `--deps` jar.
- **The two Linux CPU jars and `cpu-windows-x86-64` keep their modular layout, now built by
  `-DJLLAMA_BACKEND_DL=ON`** (the option replaced `JLLAMA_CPU_VARIANTS`, whose only difference was
  that no GPU module could join it); `ggml` / `ggml-base` are built unversioned, and the extraction
  directory is keyed by the library's jar entry **and** the module set, so a classpath with other GPU
  jars never shares a directory with one without them.
- **SYCL is one jar per OS, fp16** (`sycl-linux-x86-64`, `sycl-windows-x86-64`; `GGML_SYCL_F16=ON`
  on both, as upstream's SYCL release builds): `sycl-fp16-linux-x86-64` is renamed, `sycl-fp32`
  dropped (see Removed).
- **The MSVC build no longer ships** (`msvc-windows-x86-64`): `build-windows-x86_64-msvc` still
  builds with the Visual Studio generator + `cl.exe`, runs `ctest` and the full model-backed Java
  suite (`test-java-windows-x86_64-msvc`) as the second, independent toolchain, but uploads no
  natives jar -- a second static CPU library next to the clang one was only a second CPU library.
- **The extracted natives are reused across JVM starts.** `LlamaLoader` used to delete every extracted
  file at exit and every `jllama*` entry of the temp directory at the next start, so each JVM copied
  the whole backend directory again (18 files for a CPU-variants build, ~1 s with an on-access scanner
  on Windows, for every surefire fork too). The per-build extraction directory
  (`jllama-backend-<backend>-<key>`) now stays: a later start of the same build compares each file
  with the jar byte for byte and writes only what differs; a directory of a build that is not on the
  classpath is removed once it is 10 minutes old (a JVM that is still starting touches its directory
  first). `net.ladenthin.llama.tmpdir` still chooses the location.
- **The log sink attaches llama.cpp's log worker to the JVM once per thread, not once per line.**
  `LlamaModel.setLogger`'s trampoline used to `AttachCurrentThread` + `DetachCurrentThread` for every
  log line, i.e. one `java.lang.Thread` object and a pair of JVMTI thread events per line (13 lines of a
  failed load, 13 `Thread` objects). A `thread_local` guard now keeps the attach (as a daemon thread
  named `jllama-log-worker`, visible in thread dumps) until the worker thread exits, which
  `common_log::pause()` makes a normal exit; each delivery runs in its own local-reference frame.
  `LlamaLoggerTest` pins both.
- **`cpu-windows-x86-64` is the modular CPU build, built with clang** (`build-windows-x86_64`,
  `-DJLLAMA_BACKEND_DL=ON`): like the two Linux CPU jars since 6.0.0, the directory holds
  `jllama.dll`, `ggml.dll`, `ggml-base.dll`, `ggml-rpc.dll` and one `ggml-cpu-<level>.dll` per
  instruction-set level (14), of which ggml loads the best for the running CPU -- an AVX-512 / AVX-VNNI
  / AMX machine uses its kernels and a CPU without AVX2 works, where the one static library was built
  for one level. Plain clang because only the GNU driver yields all 14 variants (`clang-cl` and
  `cl.exe` lose five, CLAUDE.md "Modular natives"); same hybrid CRT, no new runtime dependency
  (`verify-native-deps.py` holds the directory to the OS imports). `LlamaLoader` pre-loads
  `ggml-base.dll` and `ggml.dll` by full path from `jllama-extras.txt` before `jllama.dll`, so the
  import never resolves against a foreign llama.cpp install on `PATH`. The job no longer installs
  sccache (sccache 0.18.0 refuses the `-Xclang` CMake puts on every plain-clang Windows TU, so every
  TU is a cache miss) and no longer runs `ctest` (the option refuses `BUILD_TESTING`; see
  `test-cpp-windows-x86_64` under Added).
- **The message of a rejected request is the bare reason** (`"prompt" must not be empty`), no longer the
  JSON object `{"code":400,"message":…,"type":"invalid_request_error"}` the old `throw_invalid_request`
  wrapped it in: the type is the exception class now (`InvalidRequestException`), as it is for every
  other `LlamaException`.
- **`NativeServer` binds port 9931 when no `--port` is given** (llama.cpp b11521,
  [#30159](https://github.com/ggml-org/llama.cpp/pull/30159) moved the server default off 8080), in classic and
  attach mode alike; `NativeServer.getPort()` reports 9931 accordingly. **`OpenAiCompatServer` follows**:
  `OpenAiServerConfig.DEFAULT_PORT` and the `--port` default of its command line are 9931 instead of 8080,
  so both servers of the library default to llama.cpp's port; the agent's documentation, the CLI help and
  the Javadoc examples name it. Pass `--port` explicitly where a fixed port matters; every README example
  already does.
- **Slot files are resolved inside `--slot-save-path`, as llama.cpp's slot route does.**
  `LlamaModel.saveSlot` / `restoreSlot`, `Session.save` / `restore` / `checkpoint` / `fork`, the C API's
  `jllama_slot_action` and `llama-ffm` used their argument as the path itself, so
  `ModelParameters.setSlotSavePath(...)` had no effect, `../x.bin` or an absolute path was written
  wherever it pointed, and a model without the directory saved anyway. The argument is a file name now:
  without the directory, saving and restoring are a `LlamaException` naming the option; a name with a
  directory part, `..` or nothing is an `InvalidRequestException` (`JLLAMA_STATUS_INVALID_REQUEST`);
  erasing a slot needs no directory. The parameters are called `filename`, and
  `SessionCheckpoint.getFilepath()` is `getFilename()`.
- **`LlamaLoader.initialize()` is idempotent after the first successful load.** Every call searched
  again (only the nested call from `JNI_OnLoad` returned early), so a call after `lib.path` or the
  backend filter had changed loaded a second copy of the library, or extracted a second module set, and
  replaced the build info while the JVM kept using the first library. A further call now loads nothing
  and names a property changed since the load once on stderr; a failed attempt is retried.
- **CI: sccache 0.19.0, and the Linux CUDA job caches nvcc again.** `SCCACHE_DL_VERSION` and the Windows
  install action move to 0.19.0 (SHA-256 pins as mozilla publishes them, checked against the downloads),
  which reports a failing compiler's exit code instead of "Compiler killed by signal <n>" -- a fix this
  project contributed (mozilla/sccache#2932). nvcc goes through sccache by default again
  (`SCCACHE_WRAP_NVCC=false` opts out): the CUDA 13.4 failures that made it opt-in on 2026-10-09 came from
  ggml's default arch list (`90-virtual`, mozilla/sccache#2862), which this project stopped building on
  2026-10-11; measured with that list, sccache caches the device passes (108/108 hits warm). `build.sh`'s
  uncached-retry pattern matches `fatbinary fatal` and `Missing "cubin"` instead of relying on the old
  signal line, and the CUDA job forwards `SCCACHE_WRAP_NVCC` into its container, so the opt-out works.
- **The natives jars and the Android AARs carry the license texts of the code compiled into them.**
  `llama/legal/natives/` (index `NOTICE.md`): java-llama.cpp's own license, llama.cpp/ggml and every
  library it vendors or derives code from, BoringSSL, the GPU vendors' header libraries (CCCL, HIP,
  oneDNN, Vulkan/SPIR-V, OpenCL, OpenVINO) and the npm packages of the embedded WebUI, each taken
  from its upstream byte for byte. Every natives jar has them under `META-INF/third-party/natives/`,
  the AARs inside `classes.jar`; before, none of the 23 natives jars carried any license text.
  `build-webui` checks the WebUI list against the pinned `package-lock.json`. The agent folder
  carries its own `LICENSE` and `THIRD_PARTY.md` (it is copied out and run on its own).
- **CI: the Windows C++ test jobs run their tests.** `ctest` ran without `-C Release` against the
  multi-config build trees of `test-cpp-windows-x86_64`, `test-cpp-windows-arm64` and the MSVC
  build-and-test job, found no test and exited 0, so none of the C++ suite ever ran on Windows. Every
  `ctest` step also passes `--no-tests=error` now.
- **CI: a publication is checked against its tag and staged exactly before anything is uploaded.**
  `check-tag` refuses a release whose version is not the tag's (`v<version>`, no `-SNAPSHOT`),
  `check-snapshot` a snapshot dispatch of a release version, and the gate repeats both. Unknown files
  in a Central staging directory fail the gate instead of being left out, signatures pair by name,
  and the Android AARs' snapshot names, which Gradle writes timestamped even into a local repository,
  are mapped back to `-SNAPSHOT` (without that the first snapshot after the merge would have failed
  the gate). Central snapshot transfers are serialized and skip a commit another run already
  superseded. The `windows-aarch64` smoke row runs on Microsoft's build of JDK 25, since Temurin
  publishes none for Windows on arm64.
- **CI: both ROCm jobs and the Windows plain-clang CPU job compile through sccache again.** On Windows,
  CMake's runtime-library flags for plain clang carry `-Xclang -flto-visibility-public-std`, which
  sccache refuses, so every TU of `build-windows-x86_64` and of the ROCm module (TheRock's clang, ~150
  HIP TUs for 23 GPU targets, the pipeline's critical path at 2:40-4:15 h) was a miss; a make-rules
  override (`llama/cmake/msvc-runtime-gnu-clang.cmake`) selects the same runtime with the driver flag
  `-fms-runtime-lib=static` instead. On Linux the HIP TUs are the CMake language HIP, which the C/C++
  launchers never reached; `build.sh` adds `CMAKE_HIP_COMPILER_LAUNCHER`. Measured with one GPU target
  before the change: 325 s -> 25 s (Windows) and 310 s -> 10 s (Linux) on a warm cache, objects
  identical (the duplicate `/DEFAULTLIB:libcmt.lib` CMake wrote is gone; HIP objects built through
  sccache differ from uncached ones in the per-TU CUID symbol name only). A cold run -- the first after
  this, and a llama.cpp bump that touches the HIP headers -- takes as long as before. `build.sh` and
  `build.bat` also keep the sccache server alive for the whole job, so the job summary's statistics
  count every request.
- **CI: the Linux CUDA build no longer routes nvcc through sccache by default** (`SCCACHE_WRAP_NVCC=true`
  in `build.sh` opts back in). With CUDA 13.4 and sccache 0.18.0 the nvcc launcher failed on the first `.cu`
  files in two confirmed runs (`Missing "cubin" file output`, `Compiler killed by signal 126`), and the
  uncached retry that followed made those jobs slower than a cold build; the C/C++ objects stay cached.
- **Upgraded the pinned llama.cpp from b11534 to b11538**, one reviewed step. All eleven patches apply
  unchanged and every drop-check still finds its defect. In the range: the router's `GET /models` carries
  `context_length` per model (#30228, the `RouterModel` getter above; `common_get_decision_type(fname)`
  became `common_get_gguf_info()`, which no project code called), the embedding `get_rows` is built after
  the inputs (#30160), a CUDA rounding mismatch between CPU and GPU under MSVC is fixed (#30229), and
  `llama-bench` respects `-fitc` (#28331). Per-step record: `docs/history/llama-cpp-breaking-changes.md`.
- **CI: the three dockcross images are pinned by digest** (`android-arm64`, `android-x86_64`,
  `manylinux_2_28-x64`, all tag `20260712-79e54f9`), as the manylinux aarch64 image already was.
- **Upgraded the pinned llama.cpp from b11529 to b11534**, in 3 reviewed steps, each ending at a tag. No
  carried patch needed a refresh, and every drop-check still finds its defect. The one step with project
  code is b11531, **#30210 "chat : refactor API"**: the prompt and the parser state of a chat generation now
  live in a `common_chat_session` that `oaicompat_chat_params_parse` fills and the server task applies,
  replacing the `chat_format` / `chat_parser` / `generation_prompt` / `parse_tool_calls` request fields
  (none was a `RequestField`, so the Java wire surface is unchanged); `jllama.cpp` threads a session through
  its four chat entry points and the C++ tests follow the new signatures. Also in the range: OpenCL kernels
  that compile on Adreno A6x (#30176, the `opencl-android-aarch64` jar and the `llama-android-opencl` AAR on
  that family), exact GELU for ModernBERT encoders (#30108), and no redundant CUDA copies after `SSM_SCAN`
  (#29807). Per-step record: `docs/history/llama-cpp-breaking-changes.md`.
- **CI: every `test-java-*` job now requires at least 1800 tests *executed*** (`verify-test-counts.sh
  --min-executed`, run minus skipped), where it required 1500 *run* before. The run count cannot see the
  other shape of the muted-suite failure -- method-level assumptions skipping in bulk -- while the executed
  count does: the jobs execute 1856 (Windows) to 1865 (Linux) tests, a checkout without the models 1589.
- **Upgraded the pinned llama.cpp from b11512 to b11529**, in 5 reviewed steps, each ending at a tag. No
  carried patch needed a refresh, and every drop-check still finds its defect. In the range: the server's
  default port moves from 8080 to 9931 (#30159, the `NativeServer` entry above); CUDA top-k selection is
  reworked (#28713) and the MMQ config helpers take the `src1` precision (#30168); SYCL gains a Q5_K
  reorder-layout MMVQ and a fused GLU (#29375); Metal gets flash-attention kernels for the 128/96 head-size
  pair (#30209); Vulkan's `rms_norm` no longer overflows its workgroup count (#30145); `ggml_acc` no longer
  writes out of bounds for a large offset (#30135); the meta backend handles host views under
  `--split-mode tensor` (#30217); the WebUI gains a models manager (#29583, auto-followed by `build-webui`).
  Per-step record: `docs/history/llama-cpp-breaking-changes.md`.
- **Windows natives: no Visual C++ redistributable, and `ucrtbase.dll` stays serviceable — but
  Windows 10 or newer is now required.** The Windows CPU jars (`cpu-windows-x86-64`,
  `cpu-windows-aarch64`) and the GPU module jars use the **hybrid CRT**: the C++
  standard library and vcruntime are linked statically, so `msvcp140.dll` / `vcruntime140.dll` / `vcruntime140_1.dll` are not needed on the
  target machine, while the Universal CRT remains the operating system's. A plain `/MT` would link
  the UCRT in as well and freeze a copy of it inside `jllama.dll`, where Microsoft's UCRT security
  updates could never reach it — for a library that parses network data and untrusted GGUF files
  that is the deciding argument (it is also Microsoft's own recommendation for self-contained
  binaries, and the library shrinks slightly: 10.1 MB → 9.8 MB). **The one cost is the new
  floor:** the UCRT is an OS component from Windows 10 on, so the Windows natives no longer run on
  Windows 7 / 8.1 without the Universal CRT update. `.github/buildcheck/nativedeps.py` enforces
  both halves per release — `msvcp140` appearing fails the build, and the `api-ms-win-crt-*`
  forwarders disappearing fails it too. **The SYCL and OpenVINO jars are the exception** and keep
  the dynamic `/MD` runtime, because `icx -fsycl` rejects `/MT` outright and the OpenVINO import
  libraries are built `/MD`; they require their vendor runtime on the host anyway, so the
  self-contained-library argument does not apply to them.
- **Windows CPU inference generates tokens about twice as fast** (`-DGGML_OPENMP=OFF` on all four
  Windows x86-64/x86 CPU build jobs, which the arm64 jobs already used for a dependency reason).
  Measured on a Ryzen 7 5800H with Qwen3-0.6B Q4_0 at 8 threads, four static builds from one
  source tree with the runs interleaved: token generation 41.7 → 79.9 t/s with MSVC (1.9×) and
  30.2 → 82.3 t/s with clang (2.7×), prompt processing unchanged within error (359.8 → 371.0 and
  390.6 → 391.6). ggml uses OpenMP only to manage threads, never for the arithmetic: with it every
  graph computation enters a `#pragma omp parallel` region, and one generated token *is* one graph
  computation, so the per-region barrier cost is paid per token and grows with the thread count
  (37.6 → 29.1 → 21.5 t/s at 4/8/16 threads), while prompt processing amortises it over 512 tokens
  of work. ggml's own `std::thread` pool is persistent and does not pay it. `vcomp140.dll` leaves
  the dependency list as a side effect. **Linux keeps OpenMP deliberately** — measured in the
  project's own manylinux image, libgomp does not show the effect (72.8 → 77.3 t/s, inside the
  spread), so the Windows result must not be generalised there.
- **`cpu-linux-x86-64` and `cpu-linux-aarch64` ship CPU backend variants** -- upstream's
  `GGML_BACKEND_DL` + `GGML_CPU_ALL_VARIANTS`, the way its own release binaries are built: one
  `libggml-cpu-<level>.so` per instruction-set level (x86-64: baseline, SSE4.2, AVX, AVX2, AVX-512,
  AVX-VNNI, AMX -- 14 modules; aarch64: `armv8.0_1` to `armv9.2_2` with dotprod, fp16, SVE, i8mm, SVE2,
  SME -- 8) next to `libjllama.so`, `libggml.so`, `libggml-base.so` and `libggml-rpc.so`, of which ggml
  loads the best for the running CPU at start-up. Before, each jar was one library for one level
  (x86-64: the Haswell/AVX2 baseline; aarch64: plain ARMv8): a CPU without AVX2 crashed the JVM with
  SIGILL, and AVX-512/VNNI/AMX stayed unused. Measured with upstream's binaries, the plain x86-64
  module alone is 10x slower at prompt processing than the AVX2 one, and the 14 modules cost ~20 MB
  per jar. `LlamaLoader` extracts the modules next to the library without loading them (a new
  `jllama-files.txt` per backend directory), into a directory keyed by the library's build so that two
  JVMs running different jllama versions never share one; the RPC entry points are resolved through
  ggml's proc-address table in every build. Build option `-DJLLAMA_CPU_VARIANTS=ON`; the other
  platforms still ship the single static library.
- **The Linux glibc floors meet at 2.28 (manylinux_2_28).** `cpu-linux-x86-64` rises from 2.17
  (manylinux2014, whose GCC 10 cannot build the AVX-VNNI/AMX variants) to 2.28 -- RHEL 8, Ubuntu 20.04,
  Debian 10 and later; `cpu-linux-aarch64` falls from ~2.39 (the native Ubuntu 24.04 build) to 2.28,
  built in the pypa manylinux_2_28 aarch64 image on the arm64 runner, with the C++ tests moved to a job
  of their own (`test-cpp-linux-aarch64`). `verify-native-deps.py` now checks every library of a
  natives directory, allows a sibling as a dependency only through run path `$ORIGIN`, and holds the
  manylinux builds (both CPU jars and CUDA) to `GLIBC_2.28` by reading each library's version-needs
  table. The `dockcross-manylinux2014-x64` wrapper is gone.
- **The macOS library now names macOS 15.0 as its minimum, explicitly.** Nothing set a deployment
  target before, so `libjllama.dylib` required whatever macOS the build runner had; moving a build
  job to a newer image would have dropped the older release unnoticed. `CMAKE_OSX_DEPLOYMENT_TARGET`
  is now `15.0`, every macOS build logs the dylib's `minos`, and the macOS smoke fails a shipped
  library above 15.0.
- **CI: the host-native macOS Metal build and its Java tests moved from `macos-14` to `macos-26`.**
  GitHub retires the `macos-14` image by 2026-11-02 and fails every `macos-14` job during its October
  brownouts. The label is pinned rather than `macos-latest`, and it is not `macos-15`, which the
  shipped Metal build and the no-Metal build already run on.
- **CI: every hunk of `llama/patches/*.patch` is checked as text** (`.github/check-patches.py`,
  `code-style` job): the header must declare exactly the lines the body carries. `git apply --check`
  cannot see a header that undercounts -- it skips the surplus lines and writes a truncated file -- which
  is how two comment lines added to `prefetch.h` in patch `0017` cut the header off inside its function
  and reddened 24 jobs before the count was corrected. The check needs no llama.cpp source and runs in
  the first minutes of a run; the historic broken patch text is its pinned negative case.
- **Upgraded the pinned llama.cpp from b11476 to b11512**, in 7 reviewed steps, each ending at a tag.
  No carried patch needed a refresh, and every drop-check still finds its defect. The chat parser now
  receives the generated tokens next to the text (#29876, `common_chat_input`) -- a change in the C++
  tests here, not on the wire: request fields, their bounds and the response keys are identical across
  the range. Two things a user can notice: the embedded server speaks cpp-httplib 0.60.1 (b11505), and
  a slot state file written from b11512 on carries the context checkpoints (#26004) in an appendix an
  older file simply lacks, so files from earlier releases still restore. The new `--moe-cache-mib` is
  under *Added*. Per-step record: `docs/history/llama-cpp-breaking-changes.md`.
- **Upgraded the pinned llama.cpp from b11320 to b11476**, in 25 reviewed steps, each ending at a tag.
  Every carried patch that broke was traced to the one upstream commit that broke it, and the step
  containing that commit ends at the first tag after it: `0007` at #29818 (b11361) and #29895 (b11401), `0014` at #29895, `0008`
  at #29987 (the commit just before b11429), `0015` at #26610 (b11450). Each refresh moved context only,
  and every patch is still needed. The new
  upstream features this binding now exposes are listed under *Added*; the build follows upstream's
  CUDA CCCL pin (v3.4.3) and OpenVINO 2026.4.1. Per-step record:
  `docs/history/llama-cpp-breaking-changes.md`.
- **RPC protocol 8** (llama.cpp b11450, #26610): `RPC_PROTO_MAJOR_VERSION` 7 → 8. An `RpcServer` or
  `--rpc` client of this release talks only to RPC peers of the same protocol -- upgrade the
  `rpc-server`s and every JVM using `RpcServer` together.
- **Slot state files from earlier releases no longer restore** (llama.cpp b11411, #28498): upstream
  now stores the exact KV-cache rotation in a state file and rejects one restored under a mismatched
  rotation, which bumps `LLAMA_SESSION_VERSION` 10 → 11 and `LLAMA_STATE_SEQ_VERSION` 3 → 4. A file
  written by `LlamaModel.saveSlot` (or the server's `/slots/{id}?action=save`) with an earlier jar is
  rejected by `restoreSlot` with upstream's generic "invalid slot save file" message; regenerate it.
  `Session` snapshots taken and restored within one process are not affected.
- **`ProcessRunner` rewritten on `ProcessBuilder`** (the helper `OSInfo` runs `uname` with): the timeout
  is now real -- a command that does not end in time is killed and reported as an `IOException`, where
  the old timeout overload ignored the result of `waitFor` and then blocked reading the output -- and the
  plain call waits at most 10 s instead of forever. `ProcessRunnerTest` pins both.
- **`models/README.md` describes the current setup**: nothing downloads models automatically on a local
  checkout; the list is `.github/models.csv`, which CI's `download-models` job and the tests' defaults
  share.
- **The model-backed tests default to CI's model set** (`.github/models.csv`): the vision, TTS, nomic
  and trainer tests read `models/<file>` unless a `-Dnet.ladenthin.llama.*` property names another file,
  so a model downloaded into `models/` needs no property (new: `net.ladenthin.llama.train.model`
  defaults to `models/stories260K.gguf`). `TestConstantsTest` asserts the defaults and the list are the
  same set.
- **Build checks are a tested Python library** (`.github/buildcheck/`) and check more: that `package`
  waits for every natives build, that the smoke sets derived from `natives.csv` are each
  launched and every classifier documented in the README (`package-smoke-sets.sh` asks the check
  for the sets instead of hard-coding them), CMake's backend names, the dependency allowlists, and that
  every job gates both publish jobs unless `.github/release-gate-exemptions.txt` says why (`vmlens`
  gated nothing; it now gates). The Android AAR libraries are held to the same allowlist and 16 KB
  alignment check as every natives jar.
- **Files shared with the sibling repositories are checksummed** in `.github/shared-files.sha256` and
  checked by a `shared-files` job (crash-log printing, the signing-key preflight and the build-check
  library are now such shared scripts). The workflow lost ~760 lines to two composite actions
  (`restore-models`, `install-sccache-windows`) and `print-host-info.sh`; `validate-models.bat` is gone
  (Windows runs the bash script).
- **Workflow jobs kept identical across the repositories are checked too**: a
  `.github/shared-files.sha256` entry `.github/workflows/publish.yml#<job>` hashes one job (`startgate`,
  `shared-files`, `verify-signing-key`, `check-snapshot`, `check-tag`, and where present
  `verify-signing-key-gradle`, `github-snapshot`, `github-release`).
- **The dockcross wrappers are attributed to dockcross** in `REUSE.toml` (MIT, its copyright holders):
  they are the generated output of dockcross's wrapper template, not this project's code.
- **Unused dockcross wrappers removed**: `dockcross-linux-arm64-lts` (Linux aarch64 builds natively on
  `ubuntu-24.04-arm` with GCC 14) and `dockcross-android-arm` (32-bit Android was never built in CI
  and is not published). With them went the `stdc++fs` link for GCC < 9 in `llama/CMakeLists.txt`:
  llama.cpp needs GCC >= 12 since b9789, so no compiler that could use it builds the project.
- **`.github/dockcross/update.sh` removed**: it regenerated wrappers that no longer exist
  (`manylinux2014-x86`, `android-x86`) from unpinned images, while the wrappers in use are pinned to
  a dockcross tag. A wrapper is regenerated with `docker run --rm dockcross/<image>:<tag> > dockcross-<image>`
  (the command each wrapper prints at its end).
- **`LlamaModel`, `CliParameters` and `ModelFlag` rewritten where they still held upstream text**: the
  class and method documentation of `LlamaModel` now describes the current API (chat, structured output,
  embeddings, reranking, `Session`) instead of the original four-item list, its code examples use
  `ChatMessage`, and `rerank`/`decode` were rewritten; `CliParameters` builds argv and `toString` from one
  `arguments()` method and keeps the options in a `LinkedHashMap`, so argv comes out in the order the
  options were set rather than in hash order; `ModelFlag`'s eight inherited one-line descriptions say
  what the flag actually does. What remains in common with upstream is the public API and the JNI
  declarations, so the upstream copyright line went from these three files. `LICENSE` names the current
  holder first.
- **`.clang-format` is a short file of our own, `.clang-tidy` llama.cpp's current one**: the style is
  `BasedOnStyle: LLVM` plus the four options that differ (column limit 120, indent 4, attributes on the
  same line, no include sorting) instead of a 230-line `--dump-config`; clang-format 23.1.1 resolves it to
  the same configuration and leaves all 27 C++ files unchanged. `.clang-tidy`, an older copy of
  llama.cpp's, is now its current version and attributed to the ggml authors.
- **The four examples are rewritten for the current API and run in CI**: `MainExample` (blocking
  completion with token counts and speed, then streaming), `ChatExample` (a multi-turn console chat on
  `Session`, streamed), `GrammarExample` (a GBNF grammar, and a JSON schema bound to a Java object with
  `completeAsJson`) and `InfillExample` (fill-in-the-middle). Each defaults to a model of
  `.github/models.csv` and takes another GGUF as its argument; `ExamplesTest` runs all four on every Java
  test job, so an example can no longer go stale unnoticed (the old `ChatExample` was `@Disabled`).
- **Copyright lines checked against the upstream code that is actually left**: the upstream author's
  `SPDX-FileCopyrightText` line had been stamped onto every file when REUSE was introduced. Each file
  was compared with the upstream source tree at its last upstream commit (`49be664`, token sequences,
  robust to reformatting and moves); 80 files whose upstream share is nil or only generic boilerplate
  (enum and value-class skeletons, separator comments, API calls every example makes, Maven/`.gitignore`
  templates) no longer carry it. It stays on the 20 files that still hold upstream code or text (the
  JNI layer, `LlamaModel`, `LlamaLoader`, `ModelParameters`, the examples, the clang configs, ...),
  on `README.md`, `models/README.md` and `llama/CMakeLists.txt`, and in `LICENSE`.
- **More shared files, and files identical up to the repository name**: a shared-files entry ending
  in `?repo` is hashed with the repository's name replaced by `{repo}`. Added: `.editorconfig`,
  `.gitattributes` (now with `*.gguf binary` everywhere), `FUNDING.yml`, `CODEOWNERS`, the license texts,
  `SUPPORT.md`, `ISSUE_TEMPLATE/config.yml` and further files listed in `.github/shared-files.sha256`;
  the signing self-test now runs on Gradle 9.8.0 in all four repositories.
  The skip-flag list of the core build (9 jobs) and the CPU-AAR staging (3 jobs) are composite actions
  now (`build-core`, `publish-cpu-aar-local`).
- **The JDK is named once, in `.java-version`**: every workflow reads it through setup-java's
  `java-version-file` (the `JAVA_VERSION` env and the literal `21`s are gone); `.java-version` and
  `codeql.yml` are now byte-identical in all four sibling repositories and in the shared-files manifest.
- **CI files are licensed `MIT OR Apache-2.0`**: every own `.github` file now has the same license
  header in all four sibling repositories, so the shared ones are byte-identical. The upstream
  copyright line stamped onto the redesigned CI files was dropped. `CODE_OF_CONDUCT.md`, `claude.yml`,
  `claude-code-review.yml`, `scorecard.yml`, `reuse.yml`, `osv-scanner.yml` and `dependabot.yml` joined
  the shared-files manifest.
- **Workflow run scripts are parsed in the `shared-files` job**: `check-run-scripts.py` runs `bash -n`
  over every `run:` script of the workflows and composite actions that runs in bash (shell decided as
  the runner does), so a broken script fails within minutes instead of in the job that runs it.
- **Maven versions are compared with the sibling repositories**: `check-versions.py` (in the
  `shared-files` job) warns where a dependency or plugin -- incl. annotation-processor paths and the
  Spotless formatter version -- is used in another version than in a sibling's default branch.
- **Fewer copies of the same job in the workflow.** The four natives smoke jobs are one `smoke-natives`
  matrix (its rows checked against the targets `natives.csv` derives; the per-platform artifacts are
  `llama-smoke-<target>`), the macOS and Windows Java test jobs call one reusable workflow
  (`.github/workflows/java-tests.yml`), and the JDK version is `.java-version`, read by every
  `setup-java` step. Check names of those jobs changed (`<name> / Java tests`, `Smoke test natives
  jars (<target>)`); no required status check referred to them.
- **Dependency updates in the published side artifacts**: `llama-langchain4j` builds against
  `langchain4j-core` 1.21.0; `llama-atmosphere-agent` against Atmosphere 4.0.72, Jetty 12.1.14 and JLine
  4.4.7 (none of the files the agent's carried JLine fixes touch changed between 4.4.6 and 4.4.7).

### Removed
- **The fat jars** -- `llama-<v>-jar-with-dependencies.jar`, the four
  `llama-<v>-all-<os>-<arch>-jar-with-dependencies.jar` and
  `llama-atmosphere-agent-<v>-jar-with-dependencies.jar` (with its manifest `Class-Path` into the core
  fat jars and the agent's `assembly` profile / `src/assembly/agent-jar.xml`), their `.sha256` /
  `.asc`, the `assembly` profile of the core, `package-fatjars.sh`, `sign-fatjars.sh`,
  `check-natives.py fatjar-targets` and the `smoke-fatjar` jobs (now `smoke-natives`,
  `smoke-natives-macos`, `smoke-agent-linux` on the smoke sets). See Changed.
- **32-bit Windows**: the `cpu-windows-x86` and `msvc-windows-x86` natives jars and their build jobs
  (`build-windows-x86`, `build-windows-x86-msvc`), untested by anyone; `llama-platform` no longer
  names `cpu-windows-x86`, and the `examples/jbang/Chat.java` `//DEPS` line for it is gone. The
  32-bit x86 compatibility shim (`compat/ggml_x86_compat.c`) went with it.
- **`msvc-windows-x86-64`** as a natives jar (the build and its tests stay, see Changed) and
  **`sycl-fp32-linux-x86-64`** (fp32 accumulation; `sycl-fp16-linux-x86-64` is `sycl-linux-x86-64`
  now).
- **The backend priority order** (`LlamaLoader.BACKEND_PRIORITY`): there is nothing to order any more
  -- the one library jar of the platform is loaded, every GPU module jar on the classpath is put
  next to it, and ggml, not the loader, decides which backends come up. `net.ladenthin.llama.backend`
  changed meaning accordingly (see Added).

### Fixed

- **Embedded RPC peer setup respects loopback binding and can be stopped.** A protocol-v8
  `COMM_INIT` request no longer opens a wildcard listener behind `RpcServer.startLocal`.
  Stop interrupts a missing peer or an incomplete capability handshake in either rank and frees
  the sockets for restart. Listener/connection waits observe cancellation; stop no longer opens
  repeated wake-up connections that can themselves block behind a full accept backlog.
  Six model-free C-API regression scenarios cover binding, shutdown, normal setup and port reuse.
- **The Android OpenCL AAR no longer duplicates its CPU AAR dependency's Java classes.**
  Its `classes.jar` is empty; the CPU AAR supplies the API. Both dependency graphs now pass
  through the CI R8 consumer build, including the OpenCL POM's transitive CPU dependency.
- **GitHub snapshot and release downloads include `llama-ffm` and the reactor's CycloneDX JSONs.**
  Artifact collection follows the reactor POMs and native classifier list, reports missing outputs
  and signatures, and includes the JSONs in provenance attestations.
- **The rolling snapshot's source tag and notes follow the uploaded build.** Updates are serialized;
  older commits/runs cannot overwrite a newer snapshot, and an incomplete artifact collection changes
  nothing: no upload, no prune, no move of the source tag.
- **`jllama_rpc_server_stop()` (C API, `llama-ffm`) is for the serve calls in progress when it is made.**
  It waited for the count of serves to reach zero and reset the stop request only then, so a serve
  that took over right after the one it targeted had ended (a restart from another thread, which
  `FfmRpcServer` allows) was ended too: it returned without binding, or lost its listener once bound.
  Every serve call has an id now; the stop records the newest as its target, waits for the serves up
  to it, and issues ggml's stop under the mutex a new serve's registration takes first (F271). The
  Java `RpcServer` was not affected: its single-instance slot stays taken until `close()` has returned.
- **The classes jar carries `Main-Class: net.ladenthin.llama.server.ServerLauncher` again.** The entry
  had gone with the fat-jar assembly, so `java -jar llama-<v>.jar` and the README's
  `jbang --deps <natives jar> net.ladenthin:llama:<v>` lines, which run a GAV through its manifest,
  had no entry point ("no main class deduced") although the README, CLAUDE.md and the launcher class
  all described one. The default jar execution names it now (the natives jars keep their
  Automatic-Module-Name manifests), and `smoke-natives-jars.sh` reads it back from the built jar in the
  `package` job (F269).
- **`OpenAiCompatServer`: what every surface shares.**
  - **`--api-key` accepts Anthropic clients.** Only `Authorization: Bearer <key>` with a capital
    `Bearer` passed, so every Anthropic SDK -- which sends `x-api-key` -- got `401` on `/v1/messages`
    once a key was set; `x-api-key` is accepted now and the scheme compared case-insensitively
    (RFC 7235), both still in constant time.
  - **The CORS preflight allows the headers the browser asks for.** With `corsAllowOrigin` set it
    always answered `Access-Control-Allow-Headers: Content-Type, Authorization`, so a browser dropped
    the requests of the Anthropic SDK (`x-api-key`, `anthropic-version`, `x-stainless-*`). It mirrors
    `Access-Control-Request-Headers` now (the origin stays the gate), and without one allows
    `Content-Type, Authorization, x-api-key, anthropic-version`.
  - **A route answers its own path only.** `com.sun.net.httpserver` dispatches by longest prefix, so
    `POST /v1/messages/count_tokens` (Claude Code counts tokens there) ran a full generation and
    `/v1/modelsXYZ` listed the models; every other path is `404` now, as upstream, and `/v1/reranking`
    is registered as the alias of `/v1/rerank` it only was by prefix. The token-count routes are
    served since (see Added).
  - **The advertised context matches what a request can use** (`maxInputTokens` / `maxOutputTokens`,
    the context length of `/api/show` and `/props`, which Copilot & co. size their prompts by). The
    input budget was `-c` minus 2048 whatever the output budget was (`-c 2048` advertised 1 input
    token); with `--parallel N` the whole `-c` was advertised although each slot holds `-c / N`; and
    without `-c` the fixed defaults 8192 + 2048 were advertised whatever the model loaded with (10240
    for slots of 2048, measured). The server now advertises the context of one slot of the loaded
    model, else `-c` divided by an explicit `--parallel`, and splits it between input and output.
  - **`/props` reports the slot count** of the loaded model (else `--parallel`, else 1) as
    `total_slots`, where it was always 1.
  - **`/v1/models` carries `created`**, one of the four required fields of OpenAI's model object;
    strictly typed clients (Rust's `async-openai`, schema validators) could not read the list.
  - **A heartbeat no longer swallows the opening event of a stream.** The heartbeat timer was
    scheduled before the opening of `/v1/messages` and `/v1/responses` was set, so a heartbeat that
    fired first started the stream without `message_start` / `response.created`, which Anthropic SDKs
    reject. The opening is now always the first event.
- **`OpenAiCompatServer`: the chat request mapping**, which every chat request goes through -- OpenAI
  directly and the Ollama, Anthropic and Responses routes after their translation:
  - **The reasoning controls reach the model.** `chat_template_kwargs` (Qwen3's `enable_thinking`),
    `reasoning_effort` (`"none"` switches thinking off through `enable_thinking: false`, another value
    becomes the template variable `reasoning_effort`) and `reasoning_budget_tokens` /
    `thinking_budget_tokens` were dropped; they follow the rules of upstream's chat parser now.
  - **llama.cpp's own sampling fields are forwarded**: `min_p`, `typical_p`, `repeat_penalty`,
    `repeat_last_n`, `top_n_sigma`, `xtc_*`, `dynatemp_*`, `min_keep`, `n_keep`, `ignore_eos`,
    `grammar` and `json_schema` (both together are refused with upstream's `400`, as llama-server
    does; the schema used to be dropped next to a grammar), and `n_predict`, which wins over
    `max_tokens` / `max_completion_tokens` as upstream; so are `logit_bias` and `n_probs`.
  - **`logprobs` is read as upstream's chat parser reads it**: `logprobs: true` becomes `n_probs`
    (`top_logprobs`, else 20), a number is `n_probs` itself (`"logprobs": 2` asked for 20 and
    overrode an `n_probs` next to it), and `top_logprobs` without `logprobs: true` is `400` with
    upstream's message, as is a `logprobs` that is neither a boolean nor a number; both were dropped
    or misread without a word.
  - **A number field of the wrong type is `400`**, as upstream's schema answers it (`Field 'max_tokens':
    type must be number, but is string`), on every chat route: the mapper read only numbers and left
    everything else out, so `"max_tokens": "100"` ran without a limit and a decimal `n_probs` or
    `repeat_last_n` was dropped. `null` still means "not set" and a decimal in an integer field is cut
    as upstream does; a boolean is refused, where llama.cpp would read it as 0 or 1. The Anthropic
    (`max_tokens`, `temperature`, `top_p`, `top_k`), Responses (`temperature`, `top_p`,
    `max_output_tokens`) and Ollama translations (every number option) read their numbers the same way.
  - **`logprobs: true` on a streamed request with tools is `400`** with upstream's message
    (`logprobs is not supported with tools + stream`); the mapper turned it into `n_probs`, so the
    refusal was unreachable. A number `logprobs`, a blocking request and one without tools stay allowed.
  - **`id_slot: -1` means any slot**, upstream's default, instead of a `400`; and `max_tokens: 0` is
    passed on as upstream reads it instead of meaning "no limit". A `max_tokens` (or `n_predict`,
    `max_completion_tokens`) below `-1` is answered with upstream's `400` and an `n` other than 1 is
    `400`; both ran with the defaults (no limit, one answer) without a word.
  - **A `tool_choice` naming a function** (`{"type": "function", ...}`, also the Responses form) became
    `auto`, so the model could answer without calling it, or any other tool. Only the named tool is
    passed on now, with `required`, so the model must call exactly that one (llama.cpp knows no
    named choice; the template therefore no longer shows the model the other tools). A name no tool
    of the request carries, and a `function` choice without a name, are `400`. A `tool_choice` object
    of another type (`allowed_tools`, `custom`, `mcp`, a hosted tool) ran as `auto`, so the requested
    restriction vanished; it is `400` naming the type, here and on `/v1/responses`.
- **Ollama routes (`/api/*`).**
  - **Images reach the model.** `/api/chat` ignored a message's `images`, although `/api/show`
    advertises `vision` with `--mmproj`; they become `image_url` parts (the MIME type from the magic
    bytes).
  - **The second turn of a conversation with tools works.** Ollama sends earlier tool calls without
    `type`, which llama.cpp's parser requires, so every request carrying one was refused with `400`;
    `"function"` is set now. A tool result's `tool_name` becomes the `name` llama.cpp reads, and a
    tool call without arguments is answered with `"arguments": {}` instead of `null`.
  - **`think` works**: `false` switches thinking off, `true` switches it on even on a server started with
    thinking disabled (as `enable_thinking: true` does on the OpenAI route), a level string (`"low"`,
    ...) is passed as `reasoning_effort`. The thinking itself is answered as `message.thinking`, blocking
    and per stream line, and `thinking` in the history goes back to the model as `reasoning_content`;
    both were lost.
  - **The sampling options are forwarded on all three routes** (`/api/chat`, `/api/generate`, and
    fill-in-the-middle with `suffix`, which took only `temperature` and `num_predict`):
    `temperature`, `top_p`, `top_k`, `seed`, `stop`, `repeat_penalty`, `repeat_last_n`, `min_p`,
    `typical_p`, `presence_penalty`, `frequency_penalty` and `num_keep` (as `n_keep`). Ollama's
    `num_predict: -2` ("fill the context") is passed as `-1` instead of being refused, and
    `repeat_last_n: -1` is left to the server default.
  - **`done_reason` and the token counts are right.** `done_reason` is `length` for an answer cut off
    by `num_predict` and `stop` otherwise on all four ways (the blocking chat passed OpenAI's
    `tool_calls` through, the others always said `stop`); the streamed `/api/chat` done line and both
    `/api/generate` forms report `prompt_eval_count` / `eval_count`.
  - **`/api/version` reports `0.9.0`.** VS Code Copilot's Ollama provider refuses a server below
    0.6.4, and the route said `0.1.0`, so the whole Copilot path failed at that check.
  - **`/api/show` names the context length where Continue reads it**: `parameters` carries
    `num_ctx <n>`.
  - **`/api/generate` with `raw: true` keeps `format` and `images`**, as Ollama does: `format` becomes a
    JSON schema (`"json"` an object schema) on the raw and the fill-in-the-middle way, and each
    `[img-N]` marker of the raw prompt is replaced by the server's media marker, image `N` passed as
    multimodal data; both were dropped. A `format` that is neither `"json"` nor a schema object is
    `400` on every way (`/api/chat` included), as Ollama answers it, and so are a marker without its
    image, an image without its marker (Ollama drops it) and an image beside `suffix`.
  - **A backend that takes no images answers a raw `/api/generate` with images `501`, not `500`.** The
    default `OpenAiBackend.mediaMarker()` throws `UnsupportedOperationException`, which the route took
    for a server fault; it is upstream's answer for a capability the server lacks now, with the
    exception's message in Ollama's error shape. `LlamaModelBackend` is not affected.
  - **`/api/generate` without `raw` refuses `template` and `context`** with `400`: the model's chat
    template renders the prompt and token contexts cannot be replayed, so both were ignored and the
    request was answered as an ordinary chat turn. Empty values count as not set, as in Ollama.
  - **A malformed `/api/chat` is answered with `400`.** A `messages` element that is not an object
    (a string, `null`, an array) ended the request with a closed connection and no status line, and
    a `messages` that is not an array was read as "no messages"; both are refused with upstream's
    message and the element's index now.
- **Anthropic Messages (`/v1/messages`).**
  - **Images reach the model**: `image` blocks of a message (`base64` or `url` source) and of a
    `tool_result` become `image_url` parts; both were dropped. A `base64` image without `media_type`
    is named by its bytes (PNG, JPEG, GIF, WebP), else `image/jpeg` as upstream; it was always
    `image/png`. An image source of another type -- the Files API's `file`, which a local server cannot
    fetch -- and a `base64` or `url` source without its string are `400` naming the problem; upstream
    drops such a block, and the message went on as text without the image.
  - **Several text blocks of one message are joined with a newline**, as upstream does for a template
    that takes text only; `first` + `second` became `firstsecond`.
  - **Thinking works in both directions.** `thinking.budget_tokens` becomes the reasoning budget
    (upstream's default 10000 without one), so a thinking block can no longer use up the whole answer;
    the answer carries the reasoning as a `thinking` block first, and streams it as `thinking_delta`s
    closed with a `signature_delta`; `thinking` blocks of earlier turns go back to the model as
    `reasoning_content`.
  - **A request without `max_tokens` is capped at 4096**, as upstream, instead of running to the end
    of the context, and `chat_template_kwargs` is passed on.
  - **`tool_choice: {"type": "none"}` forbids tool calls**; it ran as `auto`. **`{"type": "tool",
    "name": ...}` forces that tool**: it became `required` over every tool, as in upstream's
    translation, so the model could call another one; it is passed on as OpenAI's named choice now. A
    name the request does not carry, a `tool` choice without a name and any other type are `400`.
  - **Tool calls without arguments**: `tool_use.input` is `{}` instead of `null`, and a `tool_use`
    without `input` in the history is sent as `"{}"` -- `""` or `"null"` made llama.cpp refuse the whole
    follow-up request.
  - **Claude Code's prompt cache hits.** Its system prompt starts with a billing header whose `cch`
    stamp changes on every request, so no prefix ever matched and every turn re-evaluated the whole
    prompt; the stamp is normalized as upstream does.
  - **A server error is an `api_error`**, a rejected request an `invalid_request_error`; every error
    was called `invalid_request_error`, so a client deciding by the type whether to retry took a
    server fault for its own.
  - **The stop word is fetched alone**: the translated request asks for
    `response_fields: ["stopping_word"]` with `verbose`, instead of upstream's whole debug object with
    the rendered prompt.
  - **A streamed answer opens one content block at a time.** When the model thought again after
    text, the new `thinking` block was opened while the text block was still open, and the text that
    followed was sent to the earlier block after the later one had stopped; the text block is closed
    first now, so thinking and text alternate as separate blocks, as Claude itself streams them.
  - **A `max_tokens` that is not a number is `400`** (the Messages API types it as an integer, and
    upstream's schema refuses it); `"max_tokens": "100"` ran with the default 4096. A missing or
    `null` value still gets 4096, and the refusal comes before a stream starts.
- **OpenAI Responses (`/v1/responses`).**
  - **Images and tool output parts reach the model**: `input_image` parts of a message and an
    array-valued `function_call_output` (`input_text` / `input_image`) were flattened to their text or
    to nothing.
  - **The history is rebuilt the way upstream does**: text parts of one item are joined with a
    newline; `reasoning` items become the `reasoning_content` of the assistant turn, where they were
    turned into **user** messages; consecutive `function_call` items and a following assistant
    `message` join the preceding assistant turn instead of opening one each; a `function_call`
    without `arguments` is sent as `"{}"`; and a `refusal` part is kept as text instead of being
    dropped.
  - **Reasoning works in both directions**: `reasoning.effort` is passed on (`"none"` switches
    thinking off), and the answer carries the reasoning as a `reasoning` item first, streamed as
    `response.reasoning_text.delta`s.
  - **The request fields the chat path reads are passed on** -- `top_k`, `seed`, `stop`, the penalties,
    `chat_template_kwargs`, `response_format`, the cache fields, llama.cpp's sampling fields and
    `logit_bias` / `n_probs`; only `temperature`, `top_p` and `max_output_tokens` got through.
    **`text.format` (structured output) becomes `response_format`**, so a JSON schema constrains the
    answer.
  - **What cannot be served is refused with `400`** instead of answered as if it were absent:
    `previous_response_id` (there is no response store; send the earlier turns in `input`),
    `input_file` parts, an `input_image` without a URL (a `file_id` only), a tool output part that
    is neither `input_text` nor `input_image`, a `function_call` whose `arguments` is not a string
    (an object became `"{}"`), and an input item of an unknown type (`custom_tool_call`,
    `item_reference`, ..., which became an empty user message), each with upstream's message but the
    `function_call` one, which names the call where upstream says "Cannot determine type of 'item'".
  - **An answer cut off by `max_output_tokens` is `incomplete`**, blocking and streamed: `status`
    `incomplete` with `incomplete_details.reason` `max_output_tokens`, the message item `incomplete`
    and `response.incomplete` as the last event, where it was reported `completed`. llama.cpp
    reports a full context the same way, so the reason is the closest the API defines.
  - **A streamed failure ends with `response.failed`** (with `error.code` / `error.message`) before
    the `error` event; Responses clients such as Codex read the message only from there and reported
    "stream closed before response.completed".
  - **`created_at` is the current time**, not `0`, and a response that only calls tools has no empty
    `message` item in front of the `function_call` items, as upstream and the streamed answer.
- **Reranking.** `/rerank` accepts Hugging Face text-embeddings-inference requests (`texts` instead of
  `documents`) and answers them in TEI's form, as upstream; `top_n: 0` returns no result instead of
  all, a negative `top_n` is `400`, and the OpenAI-shaped answer carries `usage` (the native rerank
  result passes `tokens_evaluated` on). A `top_n` written as a decimal (`2.0`, as a Python client
  sends `len(docs) / 2`) is read like upstream's integer cast instead of keeping every result, so a
  negative one is `400` in both spellings; `"documents": null` next to `texts` is served from
  `texts`; and a native answer that is not a JSON array is a `500` with the reason instead of an
  empty result list. `LlamaModel.rerank(String, String...)` returns its map in the order of the
  documents instead of hash order. The query and each document are read as llama.cpp reads them since
  b11820 (#29625): a string or `{"text": string or [strings]}` (an object query is accepted, a text array
  concatenated, a missing or `null` `text` empty), and an item with an `image` -- which upstream ranks
  through the projector -- is `400` instead of being ranked by its text alone (a `null` or empty `image`
  is none, there as here); `video` / `fps` / `max_frames` are refused, as upstream refuses them.
  `NativeServer` serves upstream's route, images included.
- **Java API.**
  - **`InferenceParameters.withMessages(List<ChatMessage>)` keeps `tool_calls` and `tool_call_id`**,
    which only `ChatRequest` added, so a tool round built through it sent an assistant turn without
    its calls and a result without its id. Empty tool-call arguments are written as `"{}"`, which
    llama.cpp parses (`""` failed the whole follow-up request with `400`).
  - **Five "`null` clears" withers clear.** `withPrompt`, `withInputPrefix`, `withInputSuffix`,
    `withGrammar` and `withToolChoice` returned the request unchanged for `null`, so
    `withGrammar(g).withGrammar(null)` still sent the grammar.
  - **Infilling through `complete()`, `completeWithStats()` and `generate()` works as documented.**
    `withInputPrefix` / `withInputSuffix` -- the way the README describes infilling -- only switched
    the task type: prefix and suffix were dropped without a word and the (mostly empty) prompt was
    completed, and the blocking `handleCompletions` did not look at the two fields at all. The raw
    completion paths now build the prompt around the model's fill-in-the-middle tokens exactly as
    `handleInfill` does (an optional prompt is the text after the middle); a request with only one of
    the two fields is an `InvalidRequestException`, a model without FIM tokens a `LlamaException`, as
    on `handleInfill`. The same for the C API (`jllama_completions` and the raw stream) and
    `llama-ffm`.
  - **`withMessages(...)` takes effect on `generate()`, `complete()` and `completeWithStats()`.** Only
    the chat paths read `messages`, so the raw paths completed the prompt next to them -- mostly the
    empty one -- or failed with "key 'prompt' not found" without one. The messages are now rendered
    through the model's chat template, as `applyTemplate` renders them, and that prompt is completed;
    the other fields stay completion fields, and the media of array-form content reach the model. A
    non-empty prompt or the infill fields next to the messages are an `InvalidRequestException`
    instead of one of them being dropped. So is a chat field next to them that only the chat parser
    reads and a raw completion cannot apply -- `response_format`, `tools`, `tool_choice`,
    `parallel_tool_calls`, `top_logprobs`, `thinking_budget_tokens` (`withResponseFormat`,
    `withToolsJson`, `withToolChoice`, `withParallelToolCalls`) -- with a message that names the field
    and points to the chat path; `json_schema`, `grammar` and `chat_template_kwargs` stay allowed. The
    completion also stops at the stop strings a chat template adds of its own (`</assistant>`,
    `<|role_end|>`), next to the request's `stop`, as a chat completion does; it ran past them. And a
    reasoning budget next to the messages (`withReasoningBudgetTokens`, `reasoning_budget_tokens`)
    takes effect through the template's thinking tags, as on the chat paths: once it is spent, the
    model is made to close its thinking block with the template's end tag (`</think>`); without the
    tags, which the raw paths dropped, the budget did nothing. A template without thinking tags leaves
    the request unchanged, as a chat completion does. The tokens a template preserves come along too:
    an end tag the vocabulary holds as a special token (Qwen3's `</think>`) reads as text in the
    content, where it was an empty piece; a request's own `preserved_tokens` stay in force beside
    them. Without messages the tags come from the request (see Added); a budget given tags but no
    `reasoning_budget_message` now forces the end tag behind the server's default message, as the
    chat path does -- before, it counted and forced nothing. The same for the C API and `llama-ffm`.
  - **JSON values are taken as given or refused, never cut short.** A `ToolDefinition` schema with
    trailing content (`{"type":"object"} {"required":["x"]}`) was sent as its first value, and a
    `chat_template_kwargs` value holding two JSON values as the first of them. A schema that is not
    exactly one JSON value -- trailing content, an empty or an unparsable string -- is refused now
    with an `IllegalArgumentException` naming the tool (a tool without parameters declares
    `{"type":"object","properties":{}}`); a `chat_template_kwargs` value that is not one JSON value,
    an empty one included, is passed on as a string, where an empty value became `null`.
  - **`LlamaIterator` stays finished after `cancel()` from another thread**; a result that arrived
    afterwards revived it, and the next `next()` failed with "Task not found".
  - **`TextToSpeech.close()` waits for a running `synthesize()`** instead of freeing the engine under
    it (a use-after-free, i.e. a JVM crash); syntheses still run side by side.
  - **`NativeServer` start, `isRunning()` and `close()` are serialized**: two `close()` calls at once
    (a shutdown hook and try-with-resources) could stop and free the native server twice, and
    `isRunning()` could read a freed handle.
  - **A failed `RpcServer.start` stops the server.** A stop that arrived before the native server bound
    its socket was lost, so after a start timeout or an interrupt the server kept listening on a daemon
    thread although `start` had thrown; the stop is now repeated until the thread ends. If the thread
    still lives 30 s after the stop, `start` says so (instead of "could not listen ... is the port
    already in use?") and the single-instance slot stays taken until the thread ends -- it used to be
    freed, so a second server could start on the same process-wide state. `close()` holds it the same
    way; it throws a `LlamaException` when the native server has not ended 30 s after the stop, and logs
    a warning when only the thread is still alive then. The C API and `llama-ffm` keep such a stop as
    well: `jllama_rpc_server_stop` / `FfmRpcServer.stop` during a running serve hold the request until
    the serve returns (failing after 30 s), and a stop with no serve running stays a no-op.
  - **`RouterClient`**: `awaitModelLoaded` with `Long.MAX_VALUE` overflowed into an immediate timeout,
    and with `0` reported a timeout without asking; it polls at least once now, counts a `sleeping`
    model as loaded (as the router itself does), and finds a model by its alias; an IPv6 literal host
    (`"::1"`) is bracketed in the URL instead of failing with `MalformedURLException`, and in
    `toString()` too.
  - **`LlamaTrainer.finetune` accepts any Unicode**: a character outside the Basic Multilingual Plane
    (an emoji) in the training text or a path failed the whole run with "invalid training config".
  - **`GgufInspector.read` rejects nested arrays with an `IOException`**, as llama.cpp's reader does; a
    crafted file ended it with a `StackOverflowError`.
  - **`Session.fork` refuses a negative slot id before touching the model**, with the constructor's
    `IllegalArgumentException`, instead of writing the slot file and failing in `restoreSlot`.
  - **An offline load (`--offline`) of a path the file system cannot represent** throws the documented
    `ModelUnavailableException` instead of an `InvalidPathException`; a path the JVM cannot encode in
    its file-name charset -- a non-ASCII model name in a JVM running with the POSIX locale
    (`LC_ALL=C`) -- is no longer reported as missing although the file exists, but left to the native
    loader, which reads paths as UTF-8 and loads it.
  - **A malformed stream envelope fails the stream instead of ending it.** `ChatStreamChunkParser.feed`
    took an unparsable, empty or blank envelope for the end of the stream and one without `stop` for
    "continue" (a polling loop that would never end), so a transport fault looked like a short answer,
    also through `llama-langchain4j`. It reads the envelope strictly now and throws
    `ChatStreamChunkParser.MalformedEnvelopeException` naming the reason and an excerpt; `LlamaModel`'s
    streams turn it into a `LlamaException`, which `OpenAiCompatServer` answers with `500`.
  - **A vocab-only model refuses what it cannot answer instead of ending the JVM.** A model loaded with
    `ModelParameters.setVocabOnly()` has the tokenizer and no inference server, but only the model
    meta, `encode`/`decode` and `/v1/systemone` knew it: `applyTemplate`, `complete`, `chatComplete`
    and the other completion paths crashed the JVM (`SIGSEGV` in `llama_vocab::token_bos()`),
    `getMetrics`, the slot actions and the LoRA calls waited forever. Every other operation now throws
    a `LlamaException` "`<operation>` is not available in vocab-only mode", decided once in the C API,
    so `llama-ffm` and C callers get the same `JLLAMA_STATUS_ERROR`.
- **`LlamaLoader` deletes only its own files from the temp directory.** The clean-up of the pre-6.0.0
  layout deleted, recursively, every entry of `java.io.tmpdir` (or `net.ladenthin.llama.tmpdir`) whose
  name starts with `jllama`, `llama` or `ggml` -- a `/tmp/llama.cpp` checkout, a `/tmp/ggml-models/`
  folder, a downloaded `/tmp/llama-2-7b.Q4_K_M.gguf`. It removes the regular files the old layout
  wrote now -- the library names with a library suffix (`.so`, `.dll`, `.dylib`, `.jnilib`, `.metal`)
  and, once they are ten minutes old, the `<name>.<digits>.tmp` copies an interrupted extraction of
  that layout left -- and nothing else.
- **`llama-ffm`.** `FfmTextToSpeech.close()` waits for a running `synthesize()` and
  `FfmNativeServer.close()` for a running `isRunning()`, as their JNI twins do, instead of freeing the
  native object under them; and an empty, non-null string array returned by the library is freed.
- **`llama-langchain4j`.** The blocking `JllamaChatModel` carries the reasoning as
  `AiMessage.thinking()` like the streaming model; the streamed response carries the token usage (the
  request now asks for the usage chunk); a streamed tool call no longer fails at its first fragment
  without arguments or without a name (langchain4j's `PartialToolCall` refuses both, the fragment
  still joins the assembled call); and several `TextContent`s of a user message are joined with a
  newline instead of being glued together. Arguments that arrive before a call's name are reported
  through `onPartialToolCall` once the name is known, so the partial calls of a tool call add up to
  its complete arguments (`ty":1}` arrived where `{"city":1}` was sent).
- **A scaled LoRA adapter or control vector loads at all.** `ModelParameters.addLoraScaledAdapter` and
  `addControlVectorScaled` rendered their value as `FNAME,SCALE`, while llama.cpp has read these options
  as `FNAME:SCALE,...` since b7448 (#18056): the comma is the list separator, the colon the field
  separator. Every value they emitted was rejected by the argv parser (`invalid stof argument`), so the
  model did not load and the caller saw only `Failed to parse model parameters`. They now render
  `FNAME:SCALE`. One upstream limit comes with it and is refused loudly rather than silently: the parser
  splits each item on *every* colon and demands exactly two parts, so an absolute Windows path cannot be
  expressed — `addLoraScaledAdapter` throws `IllegalArgumentException` naming the cause and the two ways
  out (a relative path, or `addLoraAdapter` plus `LlamaModel.setLoraAdapter` after the load).
- **The repeatable adapter options accumulate instead of replacing.** `addLoraAdapter`,
  `addLoraScaledAdapter`, `addControlVector` and `addControlVectorScaled` all say "can be repeated" and
  all four silently dropped everything but the last call, because the parameter set is keyed by the wire
  string. They now append to one comma-separated value, as llama.cpp reads these options, and a value
  carrying a comma or a quote is written as a quoted CSV field.
- **`/v1/models` and the answers name the model the same without `--model-id` too.** The id was passed on
  as llama.cpp's `--alias` only when the flag was given; without it `/v1/models` reported the model's file
  name while every answer and stream chunk reported the full model path, because upstream's fallback for
  the model name resolves to the path for a local file. `OpenAiCompatServer` now always sets the alias
  from the advertised id, so the two agree and no local path reaches an answer. An embedding caller that
  loads its own `LlamaModel` still has to set `ModelParameters.setAlias(…)` itself — the server cannot,
  the model is already loaded; `OpenAiServerConfig.getModelId()` says so. The Atmosphere agent's
  in-process server had the same gap: its answers named the absolute model path while `/v1/models`
  listed `--model-id` (default `local-model`); it sets the alias now, and with `--model` refuses a
  `--model-id` with a comma, an empty one and one with leading or trailing whitespace, as
  `OpenAiServerCli` does.
- **A streamed `/v1/completions` is upstream's stream.** `OpenAiCompatServer` built the chunks of a
  streamed completion itself from the Java generator: no `usage` on the last chunk, no probabilities
  (a request for them was refused with a pointer to `stream: false`), and a prompt given as a token
  array refused
  while the same request without `stream` was accepted. The body now goes to llama.cpp verbatim, as
  the blocking request does, and the chunks are upstream's own `text_completion` events. New
  `LlamaModel.streamCompletionsOai(String, Consumer<String>)`, the C function
  `jllama_completions_oai_stream_request` (received with `jllama_chat_completions_stream_receive`)
  and `FfmLlamaModel.completionsOaiStream`.
- **OpenAI answers carry an id and the model name.** Every native OpenAI answer and stream chunk had
  `"id": ""` and `"model": ""`; upstream gives each completion a `chatcmpl-` id (one per stream) and
  names the model it runs (the alias, else the model's name). They do now. New
  `ModelParameters.setAlias(String)` (`--alias`), and `OpenAiCompatServer --model-id` passes the id on
  as the alias, so the answers name the model `/v1/models` lists.
- **Several prompts in one request are refused instead of answered with the first.** A task carries
  one prompt, and `/v1/completions` (and `handleCompletions`, the raw stream) took the first of
  `"prompt": ["a", "b"]` and dropped the rest without a word -- two prompts, one choice. Upstream
  answers each; here the request is now an invalid request (`400`) naming the count. A token array is
  one prompt and stays accepted. **The same for `"n"` above 1:** llama.cpp's schema accepts up to the
  slot count and answers the further completions in child tasks its server creates, which this
  library's engine never did, so `n: 2` came back as one choice on every native path -- the C API,
  `llama-ffm`, `LlamaModel.handle*`, both `/v1/completions` routes and the chat paths; the server's
  request mapper had dropped `n` on the chat routes as well. It is an invalid request now, checked in
  one place for the blocking, streamed and chat paths.
- **`/v1/messages` reports the matched stop word as `stop_sequence`**, blocking and streamed, and
  `stop_reason` is `"stop_sequence"` then, as the Messages API specifies (upstream reports `end_turn`
  there); the word was always `null`, and an answer stopped by it said `end_turn`. The OpenAI answer the
  route translates from does not carry the word, so the translated request asks for llama.cpp's `verbose`
  answer and reads `__verbose.stopping_word`, which never reaches the client. New
  `InferenceParameters.withVerbose(boolean)` (`RequestField.VERBOSE`), and the OpenAI mapper forwards a
  client's `verbose`.
- **A streamed request that fails before its first chunk is answered with the error status.**
  `OpenAiCompatServer` sent `200` and the stream's headers before the engine ran, so a request
  llama.cpp refused at once arrived as `200` with an error event -- on all five streaming routes
  (`/v1/chat/completions`, `/v1/completions`, `/api/chat`, `/v1/messages`, `/v1/responses`). Upstream's
  server reads the first result before it starts a stream; this one now does the same: the response
  starts with the first write (a chunk, the protocol's opening events or a heartbeat), and a failure
  before it is `400` or `500` with the route's own error body, as without `stream` -- an `IOException`
  an `OpenAiBackend` reports before the first chunk included, which was taken for a client that had
  gone away and ended the request with a closed connection and no status line. One visible effect:
  the Atmosphere agent now reports such a failure instead of ending the turn with an empty answer.
  **After the stream started**, an `IOException` of the backend still counted as the client having
  gone away: no error event, the stream simply ended and only a DEBUG line was logged. Only the
  server's own failed write counts as a disconnect now; every other failure is logged at WARN and
  ends the stream with the route's error event (a `data:` error object, an Ollama `{"error": ...}`
  line, Anthropic `event: error`, Responses `response.failed` and `event: error`).
- **Error messages with a 4-byte character reach Java intact.** The JNI shells handed messages to
  `ThrowNew` and `NewStringUTF`, which read Modified UTF-8; a message quoting a path or request text
  with a supplementary-plane character (an emoji) was mangled on HotSpot -- a trainer message for
  `missing-😀.gguf` came back as `missing-`, four wrong characters and `.g` -- and aborts the process under
  Android's CheckJNI. A non-ASCII message now crosses as bytes through `String(byte[], "UTF-8")`
  (`jni_utf8.hpp`), on every path that carries llama.cpp's text: the C API status, the model load,
  the JNI exception boundary, `NativeServer`, `RpcServer` and `LlamaTrainer`. Called while a Java
  exception is already pending (after a failed `GetStringUTFChars`, say), both helpers leave that
  exception in place, as the JNI exception boundary already did, instead of replacing it with a less
  precise one or calling JNI functions the specification forbids in that state, which Android's
  CheckJNI aborts on.
- **A LoRA adapter change no longer answers from the old cache** (`patches/0021`). After
  `setLoraAdapter(s)` -- and after a request with its own adapters -- a slot reused the prompt cache it
  had computed under the previous scales and answered like neither adapter set (measured with
  llama.cpp's own LoRA test pair: a third, unrelated text until the slot was erased). Upstream clears
  the cache when a request names its own adapters but not when the server's adapters change; the patch
  applies the same rule there, which also fixes upstream's `POST /lora-adapters` on the embedded
  server. Every slot starts with the server's adapters, so a slot's first request on a server
  started with `--lora` keeps a prompt restored into it (`restoreSlot`) or loaded from the prompt
  cache instead of treating it as computed without adapters and throwing it away.
  `setLoraAdapters`' Javadoc no longer tells callers to erase the slots; it names the one cache
  that still does not record adapters, the host-memory prompt cache (`setCacheRamMib(0)` disables it).
- **`ServerMetrics.getCumulativeUsage()` counts the cached prompt tokens.** It returned
  `Usage(processed, predicted)`, so `getPromptTokens()` was the evaluated tokens only and
  `getCachedTokens()` always `0`, against `Usage`'s own contract (prompt tokens include the cached
  ones, which are their subset). The method's Javadoc gave the reason "upstream exposes no cumulative
  cached total", which stopped being true when `getMetrics()` started carrying
  `n_prompt_tokens_cached_total`. Now `getPromptTokens()` is evaluated + cached,
  `getCachedTokens()` the cached ones and `getProcessedPromptTokens()` the evaluated ones -- read the
  same way as the `usage` of a response. A caller who read `getPromptTokens()` as "evaluated" reads
  `getProcessedPromptTokens()` or `getCumulativeProcessedPromptTokens()` now. `getWindowUsage()` is
  unchanged: upstream keeps no cache count for the window.
- **The GitHub `snapshot` pre-release and the versioned releases carry what Maven Central carries,
  and the `snapshot` release no longer accumulates.** The collect steps copied `*.jar` / `*.jar.asc`
  and the bare AARs, so every `.pom` with its `.pom.asc` was missing, `llama-platform` (a pom-only
  module, the artifact consumers are told to depend on) was absent from the release entirely, the
  AARs were attached **unsigned** although Gradle had written their `.asc` next to them, and the
  agent's thin jar was never attached; the signature check globbed `*.jar` only, so the unsigned AARs
  never turned the job red. Now every module's jars and poms (`llama-parent` and `llama-platform`
  included), the AARs with their signatures, poms and sources/javadoc jars, and the agent's thin jar
  are collected in both the snapshot and the release job, the check counts jars, AARs and poms, and
  `github-snapshot` deletes every asset the run did not upload, after the upload and each printed by
  name -- `gh release upload --clobber` never removed anything, so the release held 208 assets, 109 of
  them from 5.0.x and 43 in shapes that no longer exist (`msvc-windows`,
  `all-*-jar-with-dependencies`), plus three SpotBugs plugin jars an old collect step attached in
  2026-05. The prune refuses an empty upload, treats an asset that is already gone as removed and
  fails only after trying every deletion (asset by asset on purpose: the job's first form deleted
  and recreated the release, and failed in every burst of main pushes in May 2026). Versioned
  releases are never pruned; the next snapshot run clears the backlog by itself
  (`workspace/policies/fat-jar-release-assets.md`).
- **A Windows build on an AMX CPU (Sapphire, Emerald or Granite Rapids) crashed the JVM with
  `STATUS_HEAP_CORRUPTION` when a model was unloaded.** ggml's AMX weight buffer -- used by the
  `sapphirerapids` CPU module for Q4_0/Q4_1/Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS weights -- is allocated with
  `_aligned_malloc()` on Windows and was freed with `free()`; `patches/0018` frees it with
  `ggml_aligned_free()`, as the plain CPU buffer does (no change on Linux). Never shipped: the
  5.1.0 Windows jar was a static Haswell-level build that carried no AMX code. Found by the second
  full CI run of the modular natives, whose Windows Java test job landed on an Intel Xeon 6973P-C
  runner; the first run's AMD EPYC 7763 never reached the code (the Windows runners are a CPU
  lottery, CLAUDE.md "Modular natives"). Of the six callers of `ggml_aligned_malloc` upstream this
  was the only mismatched pair. Reproduced deliberately afterwards on a rented Granite Rapids
  machine with one CPU module staged at a time: `sapphirerapids` crashed 6 of 6 runs and
  `cooperlake`, `icelake` and `haswell` none, it reproduces at a **single thread** (so it is no data
  race), and the same matrix with the patch applied is clean in all twelve runs. A configure-time
  check (`llama/cmake/check-aligned-free-pairing.cmake`) now fails the build on **every** platform
  when a ggml source allocates aligned and frees plain, because a machine without AMX cannot observe
  the defect at run time -- which is exactly how it survived.
- **`NativeServer` attach mode no longer leaves a sleep callback into freed memory behind.**
  `llama_server_attach` (`patches/0007`) built a `server_routes` on its own stack frame; its
  constructor registers a sleeping-state callback on the model's task queue, which has no unregister,
  so after `NativeServer.close()` the model's next idle sleep (`--sleep-idle-seconds`) ran the callback
  on a destroyed object. The attached server now serves the model's own `server_routes`
  (`jllama_context::routes`, alive as long as the model); pinned by
  `NativeServerAttachSleepIntegrationTest`. **Behaviour change:** route-level settings therefore come
  from the model's `ModelParameters` -- the endpoint toggles `--metrics` / `--props` / `--slots` (new
  setters, see Added), `--slot-save-path`, the slot count, the sampling defaults -- and an attach
  argument of that kind is parsed and ignored; the attach argv keeps the HTTP side (`--host`, `--port`,
  `--api-key`, `--ssl-*`, `--threads-http`, ...).
- **`GGML_CUDA_GRAPHS_DEFAULT` is repeated in the CPU-variants CMake path.** That path adds ggml before
  llama.cpp and therefore skips the block in which llama.cpp changes two ggml defaults; it repeated
  only `GGML_LLAMAFILE_DEFAULT`. Latent for the shipped CPU jars, but a CUDA backend built as a module
  in this path ran without CUDA graphs and lost two thirds of its token generation (measured at b11538
  on an RTX 3070, `docs/handover/local-agent-report-b11538-windows.md`). The CMake comment now states
  the rule: every `*_DEFAULT` llama.cpp sets before its own `add_subdirectory(ggml)` is repeated.
- **A Windows `JLLAMA_CPU_VARIANTS` build is loadable without the CI merge step.** `CMakeLists.txt`
  writes `jllama-extras.txt` (`ggml-base.dll`, `ggml.dll`, the two libraries `jllama.dll` links) next to
  the library, byte-identical to what `merge-native-artifacts.sh` derives in CI; without it
  `LlamaLoader` extracted `jllama.dll` alone, Windows resolved its `ggml.dll` import from `java.exe`'s
  directory or `PATH`, and every model-backed test of a local variants build failed on the load.
- **`OpenAiCompatServer` answers `400`, not `500`, for a request the native layer rejects** -- an empty
  `input` array for `/v1/embeddings`, a `/v1/completions` body without a `prompt`, a malformed body, a
  message the chat template cannot take, a prompt over the context size -- on every surface (OpenAI,
  Ollama, Anthropic, Responses; as an `invalid_request_error` SSE event once a stream has started).
  Upstream's server has answered these with `400` since b11337 (#29060); the Java transport reported them
  as `server_error`, because the JNI layer threw the same `LlamaException` for a rejected request and a
  failed inference. The server now maps `InvalidRequestException` like the `IllegalArgumentException` of
  its own validation, without matching on message text; a plain `LlamaException` stays `500`.
- **HTTPS works out of every desktop natives jar, and the macOS dylib no longer needs Homebrew's OpenSSL.**
  `jllama` compiled cpp-httplib itself, without SSL, next to the SSL-enabled copy upstream's `llama-common`
  (the download code) links -- two incompatible copies of the same classes in one link, and which one the
  linker took was decided per platform: on Linux `--model-url https://…` and `-hf` threw
  "HTTPS is not supported", and on macOS the dylib came to depend on `/opt/homebrew/opt/openssl@3`
  and failed to load on a Mac without that formula (`verify-native-deps.py` carried the two paths as a
  known defect). Now `jllama` links upstream's `cpp-httplib` target, and BoringSSL is built from source
  and linked statically on Linux x86-64 / aarch64, macOS and Windows (where it already was), as
  upstream's own release builds do; Android, s390x and the Linux SYCL jars stay without SSL
  (`LLAMA_OPENSSL=OFF`, as upstream's `ubuntu-24-sycl` job). The
  embedded server's `--ssl-key-file` / `--ssl-cert-file` work as a result. Certificates are verified
  against the OS store: crypt32 on Windows (the one new import of `jllama.dll`, allowlisted),
  Security.framework on macOS, `/etc/ssl/certs` and `/etc/ssl/cert.pem` on Linux (`SSL_CERT_FILE` /
  `SSL_CERT_DIR` override). The library grows by about 2.5 MB, the code of BoringSSL's two static libraries.
- **`LlamaLoader` prints its two diagnostic lines to stderr**, `[jllama] using native backend '…'` and
  `[jllama] extracted '…'`, where they went to stdout before. A router worker JVM
  (`NativeServer.setWorkerCommand`) printed them onto the router's command pipe, which since llama.cpp b11401
  the router reports as `unexpected output on the command pipe` (harmless, misleading); and the stdout of a
  `java -jar` server is otherwise the upstream server's. The CI smokes read both streams already.
- **`llama/patches/0017`** fixes two defects in the four `_mm_prefetch` calls of ggml's x86
  `quants.c` (the SSSE3-without-AVX branch of `ggml_vec_dot_q4_0_q8_0`, and the only
  `_mm_prefetch` calls in the whole ggml tree), both by routing the address through one new
  `static inline` helper. **(1)** MSVC declares the intrinsic as `void _mm_prefetch(char const *,
  int)` and clang's own casting macro sits behind `#ifndef _MSC_VER`, so a typed pointer is
  `-Wincompatible-pointer-types` — which clang 22 promoted to an error by default
  ([llvm-project #157364](https://github.com/llvm/llvm-project/pull/157364)). Measured on the real
  file at `-msse4.2`: 4 warnings with clang 20.1.8, 4 errors with 22.1.3 and 23.1.3. This is what
  stops `GGML_CPU_ALL_VARIANTS=ON` from building with a current plain clang on Windows, which is
  the only toolchain that produces all 14 CPU variants. **(2)** `&x[ib] + sizeof(block_q4_0)` adds
  `sizeof()` *elements* rather than bytes, so the prefetch targets +324 and +1156 bytes instead of
  +18 and +34 — wrong on every platform, including those where the call compiles. Measured as
  having no effect on throughput, so this half is a correctness fix rather than a performance one.
  Runnable guard: `src/test/cpp/test_prefetch.cpp` (598 → 603 C++ tests). Upstream-submittable and
  not yet filed.
- **CI: snapshot deploy failed with HTTP 401 on Maven 3.10.** The runners moved to Maven 3.10, which
  sends a `<server>`'s credentials only to the origins declared for it; for the id `central` that is
  `https://repo.maven.apache.org`, so the upload to `central.sonatype.com/repository/maven-snapshots/`
  went out without credentials ("Not using credentials of server 'central'"). Every `deploy` step now
  passes `-Dmaven.repository.credentialScope=id`, Maven's own switch back to id-only matching, until a
  setup-java release can write `<repositoryOrigins>` (`mvn-server-repository-origins`, merged upstream
  but not yet released).
- **`NativeLibraryLoadSmokeTest` reported the real library as llama.cpp `bTEST` (or as `{}`) when the
  Java suite ran in one Surefire fork**, depending on the class order. `LlamaModel.getJllamaBuildInfo()`
  returns the build file of the last successful load, and two loader test classes load fixtures:
  `BackendLoadTest` really loads its dummy library, `LlamaLoaderTest` reports loads from directories
  with a fixture build file or none. Run after a real load, they left the fixture's record standing for
  the real library. Both classes now put back the record they found (`LlamaLoader.restoreBuildInfo`,
  package-private, for the loader tests only). The shipped library behaves as before: only a
  successful `System.load` sets the record, a refused or failed `initialize()` leaves it as it was.
- **`SessionConcurrencyTest` timed out on `Java Tests macOS 15 arm64 (Metal)` from llama.cpp b11457 on**
  (green through b11320, red in both runs since). Only this class slowed down -- about 130x, from
  0.45 s to 57-110 s per token, while every other class ran as fast as before. It is the one test
  that loads the 7B model with a 4096-token context onto the GPU without `--fit`, so the weights
  (~2.7 GB) plus the F16 KV cache (~2 GB) over-commit the runner's 4.7 GB Metal device. The context
  is now 2048, which the longest transcript of the class (under 200 tokens) is far from. Which upstream
  change made the over-commit expensive was not bisected.
- **Both CUDA build jobs failed** after the CCCL pin: CCCL calls `include(CTest)`, which turned our
  later `option(BUILD_TESTING ... OFF)` into a no-op, so the GPU-less runners built `jllama_test` and
  its test discovery could not load the CUDA driver. The option is now declared before any subproject.
- **`ToolCallingIntegrationTest#requiredToolCallIsParsedFromStreamingResponse` failed on both Windows
  x86-64 jobs after the b11211 bump** (the Ubuntu run and the blocking twin stayed green). The streamed
  request generated its full 512 tokens without a tool call. The prompt ("Write an example") never asked
  for the tool, so the grammar-constrained answer was a fragile ~90-token call even when it worked, and a
  numerically different CPU path on those runners (most likely upstream's new tiled k-quant matmul,
  which picks its microkernel by ISA) tipped greedy decoding over. The test pins how a tool call is
  parsed and streamed, not whether a 1.5B model infers one, so the user message now asks for the call
  outright; both assertions carry the streamed content, `finish_reason` and chunk count, so a future
  failure says what the model did instead of `but: was ""`.
- **`LlamaModel.setLogger` was silently overridden by every model load, and never saw the server's own
  log lines.** llama.cpp's `common_init()` — run on each load — re-points `llama_log_set()` at its own
  default callback, so a logger set *before* `new LlamaModel(…)` (the natural order) stopped receiving
  anything; and the `srv …` / `slot …` lines (per-request timings, slot state) are written by the server
  macros straight into `common_log`, which `llama_log_set()` never carried, so they went to stderr no
  matter what Java configured. The logger is now a sink on `common_log` itself
  (`patches/0014-common-log-callback-sink.patch`, `common_log_set_callback`): it survives loads, it
  receives every line — the server's and llama/ggml's — and it replaces the console output instead of
  duplicating it (a `setLogFile` file keeps being written). Messages are delivered from llama.cpp's log
  worker thread; replacing or removing the logger flushes what is queued to the previous callback first,
  so `setLogger(format, null)` is a synchronous drain. Behaviour change to know: the verbosity threshold
  now applies before the callback (as on the console), so llama/ggml INFO lines reach the logger only
  from `setLogVerbosity(4)` on. `LlamaModelTest#testLogText/testLogJSON` are re-enabled (they were
  `@Disabled` because of exactly this), `#testLoggerSetBeforeLoadSurvivesTheLoad` pins the ordering, and
  the model-free `LlamaLoggerTest` plus six C++ tests guard the sink on every platform.
- The `setLogger` Javadoc and the README "Logging" section claimed JSON to stdout as the default; the
  default is llama.cpp's text format on stderr. `enableLogPrefix()` / `enableLogTimestamps()` are
  documented as the no-ops they are (`common_init()` forces both on), `setLogFile` as additive.

### Added
- **Distributed inference over llama.cpp RPC**, client and server, in every artifact with no new
  runtime dependency. `ModelParameters.setRpcServers(RpcEndpoint...)` (and `--rpc host:port[,…]` on
  both HTTP servers) offloads layers to RPC servers on other machines; `RpcServer` serves this
  machine's devices (every GPU found, else the CPU), loopback-only unless `startOnNetwork` is used,
  also runnable as `java -cp <jar> net.ladenthin.llama.RpcServer`. `value.RpcEndpoint` validates
  endpoints (IPv4 or host name; the transport has no IPv6). Upstream aborts the whole process on
  every client-side connection problem; the new `patches/0015` turns an unreachable, malformed or
  non-RPC endpoint into a `LlamaException` naming it, makes the server stoppable, and keeps a
  stopped server's registered device from aborting later loads. Because llama.cpp never forgets a
  registered RPC server, a load that does not ask for one gets an explicit device list without it —
  including the multimodal projector's device, and `TextToSpeech` / `LlamaTrainer` loads.
  A server lost in the middle of inference still terminates the process (upstream limitation).
  The served devices can be chosen by name (`RpcServer.startLocal(…, List<String> devices)`,
  `--device CPU`), because a served device that cannot run an operation terminates the server
  (llama.cpp's RPC client reports every operation as supported).
- **`LlamaLoader` no longer loads the native library twice** when the first class to load it is not
  `LlamaModel` (e.g. `TextToSpeech`, `LlamaQuantizer`, `RpcServer`): `JNI_OnLoad` initializes
  `LlamaModel`, whose static block re-entered the loader and ran a second full load — with every
  GPU jar on the classpath that meant re-extracting every backend over the library being loaded.
- **`.github/verify-native-deps.py`** holds every shipped native library to its known runtime
  dependencies (ELF, PE incl. Windows arm64, Mach-O). It found that the macOS dylib has always
  linked Homebrew's `openssl@3` (see `TODO.md`).
- **The published agent is smoked on the published core.** The thin jar on Maven Central carries
  **no core**: its pom resolves `net.ladenthin:llama` and the natives through `llama-platform`. A new
  CI job, `smoke-agent-linux`, puts the agent's jar with its own dependencies (what JBang resolves for
  `jbang net.ladenthin:llama-atmosphere-agent:<v>`) on one classpath with the Linux x86-64 smoke set of
  the core and launches that (bytecode ≤ Java 21, the agent alone must fail for the missing core, `--help`, a one-shot answer and
  a `read_file` round on the cached tool model), and it, the model-free agent job and the model-backed
  agent integration test now gate both publish jobs.
- **`llama-atmosphere-agent`: `--log-verbosity <n>` (default `2`) and `--verbose`** for the in-process
  `--model` mode. llama.cpp's per-request INFO lines go to stderr, the console the streamed answer is
  printed to, and interleaved with it; the agent now loads the model with warnings-and-errors only. A
  `.mvn/jvm.config` pins `-Dstdout.encoding=UTF-8 -Dstderr.encoding=UTF-8` for the `mvn exec:java`
  JVM, because on Windows `common_init()` switches the console to UTF-8 after the JVM fixed its stdout
  encoding from the old code page (umlauts/emoji in answers rendered as `�`/`?`).
- **`llama-atmosphere-agent/` — a local, offline JVM coding agent** (Claude Code / OpenCode reduced to
  the essentials) that drives [Atmosphere](https://github.com/Atmosphere/atmosphere)'s built-in
  OpenAI-compatible agent runtime **headless** (no Spring Boot, no servlet container) against this
  project's `OpenAiCompatServer`: streaming, the model→tool→model loop, Atmosphere's workspace-confined
  file tools and an opt-in `run_command` tool. Standalone Maven project (not a reactor module, not
  published): `mvn compile exec:java -Dexec.args="--base-url http://127.0.0.1:8080/v1 …"` against a
  running java-llama.cpp / llama-server, or `--model x.gguf` to host the model in-process. Verified two
  ways and wired into CI: model-free wire-contract tests drive the *real* `OpenAiCompatServer` with a
  scripted engine (tool-call deltas by index, parallel calls, four consecutive rounds with full history,
  401 handling, the one known Atmosphere gap on in-stream errors), and a model-backed job runs the loop
  against the Qwen2.5-1.5B tool model. Result: Atmosphere works **unchanged** (verdict A).
- `OpenAiBackend`, `ChunkSink` and `OpenAiCompatServer(OpenAiBackend, OpenAiServerConfig)` are now
  **public** — the inference-engine seam behind the OpenAI-compatible server, previously package-private
  and used only by the core's own tests, so that sibling projects can drive the real HTTP surface
  without a native library or model.

### Changed
- **llama.cpp `b11214` → `b11222`.** Eight upstream commits. Two touch argument parsing:
  **#29518** makes `string_split<T>` throw `invalid value: "…"` for a list element that does not parse
  (only the benchmark options `-npp`/`-ntg`/`-npl` use a numeric split, so nothing a server or `jllama`
  argument reaches changes); and **#29537** registers `--rpc`
  in every build and rejects it at parse time with `RPC not supported in this build` (this project builds
  with `GGML_RPC=OFF`), where before the option did not exist at all. The rest is CUDA/SYCL/OpenCL kernel
  work, a Jinja `dict` builtin and conversion scripts. `patches/0001` and `0006` were refreshed for a
  moved log line in `tools/server/server.cpp`; their content is unchanged.
- **llama.cpp `b11211` → `b11214`.** Three upstream commits, version-only from this project's side:
  a HIP flash-attention kernel choice for CDNA (#28907), a Vulkan argsort fix for Adreno (#29469), and
  **#29516**, which makes `common_sampler_init` *throw* `failed to parse grammar: llguidance is not
  enabled` instead of calling `GGML_ABORT` when a `%llguidance` grammar reaches a build without
  llguidance. That one matters in a JVM: these builds do not enable llguidance, so such a grammar used
  to abort the whole process; it now surfaces as an ordinary request error. All patches apply unchanged.
- **BREAKING (runtime): the shipped SLF4J binding is now `slf4j-simple`, not `logback-classic`.**
  Two independent reasons, and the first is a hard failure rather than a preference:

  1. **This artifact targets Java 8 and logback no longer does.** Every logback release from 1.4.0 on
     is class-file major 55 (Java 11). SLF4J's `ServiceLoader` loads `LogbackServiceProvider` at JVM
     startup, so a Java 8 consumer got `UnsupportedClassVersionError` before a single line of library
     code ran. Measured: all 181 classes of logback-classic 1.6.3 are major 55.
  2. **The Java 8 logback line is end-of-life with unfixed CVEs.** 1.3.16 (2025-10-29) is its last
     release; CVE-2026-1225, CVE-2026-9828 and CVE-2026-10532 were fixed only in 1.5.x, and
     CVE-2026-19880 only in 1.6.3 — which is Java 11 bytecode and therefore unreachable from here.
     Downgrading would have traded a crash for permanent unpatchability.

  `slf4j-simple` is six classes from the same release train as `slf4j-api`, with no configuration
  parser, socket server or deserialization — the subsystems essentially every logback CVE lives in.

  **What changes for you:** `logback.xml` is no longer read. Configure with a classpath
  `simplelogger.properties` or `-Dorg.slf4j.simpleLogger.*`. With no configuration at all, output is
  quieter than before (logback defaulted the root logger to DEBUG; slf4j-simple defaults to INFO).
  To keep logback, exclude `org.slf4j:slf4j-simple` and declare your own binding — which is what the
  SLF4J api/binding split is for.

  **The library jar deliberately carries no logging defaults.** A `simplelogger.properties` under
  `src/main/resources` would be published inside the library jar and land on every consumer's
  classpath: slf4j-simple reads whichever file the classloader hands it first, so a consumer with
  their own configuration would get a coin flip. A library must not decide that. (The runnable fat
  jar used to carry one -- INFO, stdout, timestamps -- from `src/main/assembly-resources/`; it went
  with the fat jars, see Removed. A server started with `jbang` or `examples/server/pom.xml` logs
  slf4j-simple's defaults, INFO to stderr, unless `-Dorg.slf4j.simpleLogger.*` says otherwise.)

- **`checker-qual` is `provided` scope and ships to nobody.** 4.x is major 55 and its annotations are
  `@Retention(RUNTIME)`, so a Java 8 JVM throws `UnsupportedClassVersionError` the moment anything
  reflects over an annotated element (Jackson does). A first version pinned the shipped copy to the
  last Java 8 line, 3.55.1, which broke every build -- the Nullness Checker resolves its qualifiers
  through the compile classpath, so processor and qualifiers must share a major version. `provided`
  satisfies both: the 4.x qualifiers where the checker needs them, and nothing of any version in a
  consumer's dependency graph or fat jar (`jar-with-dependencies` takes scope `runtime`).

### Added
- **`ModelParameters.setFlashAttn(FlashAttn)` — the only way to express `--flash-attn` correctly.**
  llama.cpp turned that option from a bare flag into a value-taking one in **b10273**: the
  `on|off|auto` value is mandatory, so emitting the key alone makes the parser consume whatever argv
  token happens to follow it. The failure is as misleading as it sounds — the load dies naming a flag
  the caller never set, e.g. `error: unknown value for --flash-attn: '--reasoning-format'`.

  The new `args.FlashAttn` enum follows the existing `CacheType` / `TensorReadLazyMode` pattern, so
  the option is now expressible: `AUTO` is upstream's own default, `ON` forces it and fails the load
  where the backend cannot provide it, `OFF` disables it.

### Changed
- **llama.cpp `b11080` → `b11211`, in six steps sized by what they change here.** 131 upstream
  commits. Five steps are version-only from this project's side (`b11103`, `b11160`, `b11163`,
  `b11209`, `b11211`); the one incompatible change got a step of its own: **`b11104`** (llama.cpp #28690)
  lets `--host` take a comma-separated list of addresses and removed `server_http_context::thread`
  and `::listening_address`. `patches/0007` still applied cleanly there but named both members, so
  it was refreshed to upstream's new `join()` / `listening_addresses` shape; and
  `NativeServer` gains **`getHosts()`**, with `getHost()` now returning the first address instead
  of the raw comma-separated string. New upstream surface that needs no project change: the
  extended batch API (`llama_batch_ext` + `llama_process`, #24669, additive), `input_image` accepted
  as a Responses-API `function_call_output` and OpenAI's `video_url` as an alias of `input_video`
  on the native server (#22575, #27921), cleanup of K/V and recurrent state after a failed state
  restore (#27530), and new model support (Ling 3.0 VL, Gemma 4 DSpark draft, MiMo-V2.6).
  cpp-httplib moves to 0.58.0. All eight local patches are still required.
- **BREAKING (runtime): the ROCm classifiers are built against ROCm 10.0 (TheRock), not 6.3.**
  AMD now releases ROCm through [TheRock](https://github.com/ROCm/TheRock); both `rocm-*` jobs install
  its wheels the way upstream llama.cpp's own release jobs do, replacing the `repo.radeon.com` 6.3.4 apt
  repo (Linux) and the HIP SDK 26.Q1 installer (Windows). The GPU target lists are now every target
  TheRock builds per OS — a superset of upstream llama.cpp's: Linux adds gfx90c, gfx942/gfx950, RDNA1,
  the rest of RDNA2/RDNA3, RDNA3.5 (gfx1150–1153) and RDNA4 (gfx1200/1201) to the previous eight;
  Windows goes from four RDNA2/3 targets to 23, gfx900 through RDNA4. The extras upstream omits
  (gfx900/gfx906/gfx90c/gfx1153, build-passing only in TheRock) are kept as long as they build
  without patches. Consumers need a ROCm 10 runtime.
- **CUDA 13.3 → 13.4** for both `cuda13-*` classifiers, matching upstream llama.cpp. Linux installs
  `cuda-toolkit-13-4`; Windows assembles the toolkit from NVIDIA's redist archives (upstream's
  component list) because `Jimver/cuda-toolkit` never shipped 13.4. Classifier names are unchanged.
- **llama.cpp `b11069` → `b11080`, and local patch `0010` dropped — upstream fixed the
  enum-to-JSON-boolean trap at its root.** Eleven upstream commits, 1244 KiB, no project-source
  change. The size is one commit that does not concern this project (llama.cpp #29197 rewrites 46
  files under `ggml/src/ggml-hexagon/`; no hexagon classifier is built here); the rest of `ggml/src`
  is additive ARM repack kernels, a Metal fusion-list simplification and a SYCL softmax tweak, and
  `ggml/include` is byte-identical. The one that matters is llama.cpp #28518 ("json: Fixed json enum
  handling"): `common_json_value` gains an `std::is_enum`-gated constructor delegating to the
  underlying type, so an unscoped enum no longer binds to `common_json_value(bool)` and serialises
  as `true`/`false`. That is exactly the defect `patches/0010` cast around in upstream's own
  `get_res_model_info()`, so the patch became a redundant carry and was dropped rather than kept
  (the `0009`/`0011`/`0013` precedent). **Nothing observable changes for consumers** —
  `GET /models` and `GET /v1/models` reported a numeric `vocab_type` with the patch and still do
  without it — but the drop is worth flagging because `0010` *still applied cleanly*: the fail-loud
  applier can only detect "does not apply", never "upstream already fixed this", which is why that
  patch carries a by-hand drop-check on every bump. Its guard was kept and re-pointed: the
  `CommonJsonEnumTrap` pair in `test_json_helpers.cpp` is now the `CommonJsonEnum` trio and pins
  upstream's contract (uncast enum is numeric, an explicit cast is equivalent, a real `bool` is
  still a boolean), so a bump that loses the constructor reds `C++ Tests` everywhere instead of
  shipping a boolean. `jllama.cpp` keeps its own two `"vocab_type"` casts — correct either way.
  Also in range: six existing sampling flags gained environment defaults (#27380 —
  `LLAMA_ARG_TEMPERATURE`, `_TOP_P`, `_MIN_P`, `_REPEAT_PENALTY`, `_PRESENCE_PENALTY`,
  `_FREQUENCY_PENALTY`), which adds no option but does mean a host with those variables set now
  inherits them; and a router no longer forwards `LLAMA_ARG_API_KEY_FILE` to spawned children
  (#28938). `tools/server/`'s schema, task and context translation units are byte-identical, and
  the request-field set (68), bounded-field set (23) and response-key set (142) were all verified
  unchanged mechanically, so the server wire contract cannot have moved. The other eight patches
  apply unchanged and all four remaining drop-checks still say "still required".
- **llama.cpp `b11062` → `b11069`, and local patch `0011` dropped — malformed UTF-8 in a
  completion is now replaced, not truncated.** Seven upstream commits, 57 KiB, no project-source
  change; the one that matters is llama.cpp #29161 ("common/peg : handle invalid utf-8 sequences in
  the AST", first tagged b11063). It fixes the failure `0011` had carried since 5.1.0 — a single
  undecodable byte in the model's output made the content-only parse `FAIL` and the request 500 —
  independently and more broadly than the patch did, so the patch no longer applies and was dropped
  rather than refreshed (the `0009`/`0013` precedent). The observable difference: `0011` returned the
  text *up to* the bad byte, whereas upstream consumes every undecodable run and substitutes exactly
  one U+FFFD for it (the Unicode "maximal subpart" rule — `\xE4\xB8` followed by `c` is one run,
  `\xFF\xFE` is two), so the text *after* the byte is now delivered too. A trailing sequence that is
  still incomplete at the end of the input keeps being withheld, as before. The `ContentOnlyParseUtf8`
  C++ tests that guarded the patch now pin upstream's replacement contract on every platform. The
  rest of the range is CUDA/Metal/WebGPU kernel tuning and a converter flag; `tools/server/`,
  `common/arg.*`, `src/llama-model.*` and `ggml/include` are byte-identical across it, so the other
  eight patches apply unchanged and the server wire contract cannot have moved.
- **llama.cpp `b10731` → `b10850`.** No project-source change: every header move in the range is
  additive or a **widening** const-qualification, and the server wire contract is byte-identical
  (request-field set, `set_hard_limits` bounds and response keys all verified mechanically, which is
  the check that catches the contract-behind-a-stable-signature breaks a header diff cannot see).
  All 8 local patches still apply.

  Two upstream changes are worth knowing even though nothing broke:

  1. **`preserve_reasoning` now defaults to enabled** (llama.cpp #28174). `common_params_parse_ex`
     sets it when the caller did not, where it previously followed the chat template's own default.
     On a template advertising `supports_preserve_reasoning`, the full history now carries reasoning
     traces instead of only the last assistant message — better continuity, **more prompt tokens**.
     It applies to every entry point that parses argv, so `NativeServer` in both modes and
     `LlamaModel`'s own parameter parse. Pass `--no-reasoning-preserve` to restore the old behaviour.
  2. **`data:` URLs are now accepted for `input_audio` and `input_video`**, not only images
     (llama.cpp #27735) — so an OpenAI-style request may inline base64 audio/video the same way it
     could already inline an image.

  Also picked up: a fix for **Qwen3-TTS-0.6b** (llama.cpp #28231), where an F16 `ffn_down` overflowed
  on intermediate peaks past the 65504 ceiling and turned the residual into NaN. That is on the
  `TextToSpeech` path this project ships.

  The final `b10792` → `b10797` step touches **nothing** the project links against — not one file
  under `common/`, `include/`, `tools/server/`, `tools/mtmd/` or `ggml/include/`. It carries a
  **big-endian correctness fix** that does matter to a platform this project ships in the default
  JAR: `ggml-cpu`'s s390x `q5_1` path used an uninitialized `v_acc` accumulator (llama.cpp #28332),
  so `Q5_1`-quantised inference on IBM Z could return garbage. There is also an upstream build
  change (#28278) that moves `LLAMA_VERSION`/`LLAMA_COMMIT` from compile definitions into a
  generated `llama-version.h`; it does not reach `getLlamaCppBuildInfo()`, which reads
  `llama_build_info()` from `common/build-info.cpp` instead — verified by the smoke test that
  cross-checks the pin against the linked binary.

  The final `b10797` → `b10817` step touches seven files across the paths this project links
  against, `+12 / −13` in total, and none of them needs a source change here:

  - `common/build-info.h` gains an optional `FILE *` on `llama_print_build_info` (llama.cpp
    #28322) — a **default argument**, so every existing one-argument call still compiles. The
    project does not call it; it uses `llama_build_info()`, which is unchanged.
  - `ggml/include/ggml-backend.h` **removes** `ggml_backend_op_alloc_size_may_expand` (the ggml
    sync, #28379). No source here references it, so the removal is inert — checked, not assumed,
    because a deletion from a public header is the one shape that breaks a build silently.
  - `tools/mtmd/mtmd.cpp` corrects Gemma-4V causal-attention handling for the E2B/E4B embedding
    sizes and `clip.cpp` raises an image-token limit (#28335) — both model behaviour inside
    upstream translation units, no API movement.
  - The remaining three are upstream's own version bump, a `LLAMA_VERSION_MINOR` change and a
    BoringSSL pin that only applies with `LLAMA_BUILD_BORINGSSL`, which this project leaves off.

  The final `b10817` → `b10819` step is two commits over three files, none of which this project
  links against: a **Metal memory-leak fix** on an early-return path
  (`ggml-metal-context.m`, llama.cpp #28399), a SYCL Kronecker-product/FWHT restore (#28254) and
  the matching upstream test. Nothing in the review surface, nothing in the server contract.

  The `b10819` → `b10850` step is 31 commits and 466 KB in total, but **10 files / +181 / −98**
  across the paths this project links against — `common/arg.cpp`, `common/jinja/{caps,runtime}.cpp`,
  `common/log.{cpp,h}` and `tools/server/server-models.{cpp,h}` plus that tool's CMake, README and
  a router test. Everything else is GPU backends, the WebUI, docs and upstream CI. Two of those
  files are patch targets (`common/arg.cpp` for `0001`, `tools/server/server-models.cpp` for
  `0008`, the latter with 159 lines rewritten), so the intersection was **not** empty this time and
  the applier had to prove it rather than the file list implying it: a fresh configure applied all
  eight patches clean and stamped them at head `f114f91f`. The server wire contract was re-checked
  mechanically and is byte-identical — request-field set, `set_hard_limits` bounds, and response
  keys in **both** emit forms.

- **llama.cpp `b10682` → `b10731`.** One project-source change came out of it, and it is the kind a
  header diff does not surface: upstream renamed `--tensor-read-lazy` to `-lzm` / `--lazy-mode`
  (env `LLAMA_ARG_TENSOR_READ_LAZY` → `LLAMA_ARG_LAZY_MODE`) **with no alias**. The binding emitted
  the old spelling, so every model load with the knob set would have failed on an unknown argument —
  a contract change behind an unchanged signature.

  Everything else in the range was ruled out mechanically: `common/speculative.h` is byte-unchanged
  (only the `.cpp` moved), the two touched ggml headers have **zero deletions**, and the 42 files the
  eight patches touch were intersected against the changed-file list — the sole hit is
  `common/arg.cpp`, whose change sits at line ~2729 while patch `0001`'s hunks there are at
  1201/1242. Confirmed by the real fail-loud applier: fresh `cmake -B build-b10731` configured clean,
  `ggml commit: 0eadefebd`, stamp written over all eight patches.

- **`TensorReadLazyMode` → `LazyMode`, `setTensorReadLazy` → `setLazyMode` — breaking.** The binding
  follows upstream's rename rather than papering over it; keeping the old names would leave the API
  describing a flag that no longer exists.

### Added
- **Wire-name registries with a declared contract, checked in CI against the real receiver.** The
  three surfaces that leave this library as names on a wire — CLI options, request keys, trainer
  configuration keys — are now enum constants (`args.ModelOption` + `args.ModelFlag`,
  `parameters.RequestField`, `parameters.TrainingField`), each declaring the contract it satisfies.
  The parameter base classes accept nothing else, so an undeclared name cannot reach the wire at
  all. CMake extracts the declarations at configure time and three C++ test files feed them to the
  actual receivers — llama.cpp's server argument parser, its completion-request schema, and the
  trainer's own key list — on **every** platform, which is the only place these can be checked: the
  request schema and the trainer both ignore an unknown key silently. `WireNameRegistryTest` checks
  the other direction, that every declared constant is still reachable from a public builder method.

  This found the twelve dead names removed below. It also found one that a schema check alone could
  not: a key exempted as "consumed by the OpenAI layer before the schema" is only proven *absent*
  from the schema, which a key nothing reads at all satisfies equally well. That exemption now
  additionally requires a reader upstream, and `chat_template` was the one key that had none.

### Removed
- **Twelve builder methods that wrote a name no llama.cpp receiver reads — breaking, no
  deprecation window.** Each one looked like configuration and behaved as a no-op, or worse:

  | Removed | Why |
  |---|---|
  | `InferenceParameters.withTfsZ` | `tfs_z` — upstream deleted the tail-free sampler |
  | `InferenceParameters.withPenalizeNl` | `penalize_nl` — deleted upstream |
  | `InferenceParameters.withPenaltyPrompt(String)` / `(int...)` | `penalty_prompt` — deleted upstream |
  | `InferenceParameters.withUseChatTemplate` | `use_jinja` is a **server start** flag, never a request key |
  | `InferenceParameters.withChatTemplate` | `chat_template` is a **load-time** option; the server only ever *emits* that name, in `/props` |
  | `ModelParameters.setGrpAttnN` / `setGrpAttnW` | `--grp-attn-n`/`-w` exist in `arg.cpp` but are `set_examples()`-scoped away from the server, so the parser rejects them |
  | `ModelParameters.enableDumpKvCache` | `--dump-kv-cache` — deleted upstream |
  | `ModelParameters.setHfRepoV` / `setHfFileV` | `--hf-repo-v`/`--hf-file-v` — deleted upstream |
  | `ModelParameters.enableMlock` / `disableMmap` | `--mlock`/`--no-mmap` — deleted at b10878 in favour of `--load-mode` |

  The two failure modes differ and neither was visible from Java. A dead **CLI** name is a hard parse
  error, so `loadModel()` throws `"Failed to parse model parameters"` and the model does not load. A
  dead **request** key is discarded by llama.cpp's schema without a word, so the parameter simply
  stops having an effect. Either way the Java tests asserting the string mapping
  (`hasKey("--mlock")`) stayed green. Replacements where one exists: `setLoadMode(LoadMode)` for the
  last row, `ModelParameters.setChatTemplate(String)` for `withChatTemplate`, and `--jinja` at server
  start for `withUseChatTemplate`.

  Deprecating was considered and rejected for the same reason as `enableFlashAttn` below: a method
  that keeps writing a name nothing reads is a trap with a warning label on it.

- **`ModelParameters.enableFlashAttn()` and `ModelFlag.FLASH_ATTN` — breaking.** Both modelled
  `--flash-attn` as a valueless flag, which it has not been since b10273. Keeping either would leave
  the broken argv reachable: the method directly, the enum constant through the public
  `setFlag(ModelFlag)`. Replacement: `setFlashAttn(FlashAttn)`.

  Deprecating instead was considered and dropped. A deprecated method that still emits an argv
  llama.cpp misparses is a trap with a warning label on it, and this is a major-version window.

### Fixed
- **Every streaming generation sent the native parser an unparseable body.** Splitting the parameter
  object's single renderer into `toJson()` (the wire form) and `toString()` (a redacted debug view,
  deliberately not valid JSON) turned every surviving `toString()` payload call site into a silent
  trap. Six were repointed; `LlamaIterator` was missed, so `generate()`, `generateChat()`, the
  `LlamaIterable` paths and the Kotlin `generateFlow` / `generateChatFlow` all shipped
  `InferenceParameters{keys=[…], values=redacted}` where a request body belonged. It is caught by an
  ArchUnit rule now — no class outside the `parameters` package may call a parameter object's
  `toString()` at all — and the stale class javadoc that described `toString` as "consumed by the
  native server" is corrected.

  Nothing local could see it: every test that exercises streaming is model-gated and self-skips
  without a GGUF, so a green `mvn test` with 269 skips said nothing about it. It surfaced on the
  first full-matrix CI run, on all five model-backed test jobs at once — which is the behaviour the
  redacted form was designed for, an unparseable body failing loudly at the parser rather than a
  plausible-looking one succeeding with different values.
- **A caller-supplied JSON fragment could inject sibling fields into a request body.**
  `InferenceParameters` stored every value as a raw string and built the request by concatenating
  `"key": value` pairs, so a fragment passed to `withJsonSchema` / `withResponseFormat` /
  `withStreamOptions` / `withMessagesJson` / `withToolsJson` — anywhere a caller supplies JSON text —
  could close its own object and append arbitrary keys. Duplicate keys resolve last-wins in the
  native parser, so an injected `n_predict` or `grammar` silently beat the one the builder wrote.
  The body is now built as a real JSON tree, and every stored value is parsed and required to be
  **exactly one well-formed JSON value** at write time — a fragment with a trailing sibling is
  rejected with the offending key named. `toString()` on a parameter object is now a redacted debug
  view (keys only) and deliberately not valid JSON; use `toJson()` for the wire form.
- **The Android "LLM Service" app applied its chat-template override per request**, where llama.cpp
  discarded it. It is now set at model load (`ModelParameters.setChatTemplate`), which is where
  upstream reads it. Only the `CHAT_TEMPLATE` test hook set it, so no shipped UI path changed
  behaviour — but the on-device test was proving less than it looked.
- **A test pinned the broken argv shape as correct.** `ModelParametersExtendedTest`'s
  complex-combination case asserted a 9-token argv built with `enableFlashAttn()` — i.e. it encoded
  the valueless emission as the expected contract, which is why no gate ever flagged it. It now uses
  `setFlashAttn(FlashAttn.ON)` and asserts 10 tokens, and a separate test pins the deprecated
  method's emission explicitly as the defect it is, so the two cannot be confused again.

## [5.1.0] - 2026-08-29

> The entries below also cover the **b9917 → b10456** window (PRs #341–#394), which went unrecorded
> here while it happened; they were reconstructed from the git history and from
> [`docs/history/llama-cpp-breaking-changes.md`](docs/history/llama-cpp-breaking-changes.md), which
> has a row per upgrade range and stays authoritative for the per-range detail.

### Fixed
- **JVM crash (SIGSEGV) on the first request after an idle-sleep window.** With
  `--sleep-idle-seconds` set, upstream's `handle_sleeping_state(true)` calls `destroy()`, which frees
  the model and context and nulls `ctx_tgt`/`model_tgt`. Two things in the JNI layer assumed they
  outlived that: `server_context::get_meta()`, read on every request before the task is posted, and
  the `jctx->vocab` pointer captured once after the initial load — dangling after the reload replaces
  the model. The first was a null dereference that aborted the JVM at `llama_context::get_model()`;
  the second a use-after-free on every tokenize/detokenize/rerank path. Both now go through a single
  `wake_server()` choke point that waits out the sleep and re-reads the vocab, called from every entry
  point that touches the model. The earlier `wake_and_post()` fix was necessary but not sufficient:
  it woke at *post* time, and these reads happen before the post.
  Fixing that exposed a third, latent defect in our own `patches/0002`: it guarded upstream's
  progress-callback install on `== nullptr`, but `load_progress_text` is a **local** of
  `load_model()` whose address upstream re-assigns on every call. On resume the guard saw our own
  callback from the first load, skipped the re-assignment, and left `user_data` pointing into a dead
  stack frame — a second SIGSEGV, this time inside `load_progress_callback()`. The guard now also
  accepts its own callback, so our `user_data` is refreshed on every load while a caller-supplied
  callback still survives.
- **`ModelParameters.setSleepIdleSeconds`** now rejects `0` and values below `-1`, which upstream's
  own handler throws on. Emitting them aborted the whole argv parse and surfaced only as
  `"Failed to parse model parameters"`, naming neither the flag nor the reason. Its Javadoc also said
  the server "shuts down" after the idle window; it does not — it releases the model and reloads it on
  the next request.

### Added
- **`ModelParameters.setCpuMoeLayers(int)` / `setCpuFfnLayers(int)`** — keep the first N layers'
  Mixture-of-Experts weights, or dense FFN weights, on the CPU (upstream `--n-cpu-moe` / `-ncmoe` and
  `--n-cpu-ffn` / `-ncffn`). The companions to `setGpuLayers`: where that moves whole layers, these move
  only the weight class that dominates a model's size, usually fitting a much larger model into the same
  VRAM at a smaller speed cost. Only `--n-cpu-ffn` is new (llama.cpp b10645); `--n-cpu-moe` has existed
  upstream since b6089 but had never been exposed here.
- **`ModelParameters.setVideoFps(float)` / `setVideoTimestampInterval(long)` / `setVideoFfmpegDir(String)`**
  — the video-decoding knobs upstream added in llama.cpp b10647 (`--video-fps`,
  `--video-timestamp-interval`, `--video-ffmpeg-dir`). They apply to any media attached to a request
  once a projector is loaded: `server_context` copies them into the `mtmd_helper_init_opt` it passes
  to `process_mtmd_prompt`, and video decoding is compiled into the shipped library (`MTMD_VIDEO`
  defaults on). `setVideoFfmpegDir` is the significant one — upstream otherwise looks `ffmpeg` and
  `ffprobe` up on `PATH`, which a JVM process often does not have them on.
- **`ModelParameters.setKvUnifiedPerSlot(int)`** — caps the context each parallel slot may use
  (upstream `--kv-unified-per-slot`, new in llama.cpp b10662). The cap reaches this binding through
  `server_context_meta::slot_n_ctx`: it becomes every `slot.n_ctx` and is the context budget passed to
  `format_prompt_infill`. Upstream's second effect — sizing the
  shared KV pool to `n_parallel * N` when no context size is given — lives in `llama_server()` and
  therefore applies to `NativeServer` only, not to a model loaded from `ModelParameters`; the
  Javadoc says so.
- **`ModelParameters.setTensorReadLazy(TensorReadLazyMode)`** and the new
  **`net.ladenthin.llama.args.TensorReadLazyMode`** enum (`OFF` / `AUTO` / `ON`) — on-demand reading
  of tensors the model architecture marks as lazy-loadable, such as per-layer embeddings (upstream
  `--tensor-read-lazy`, new in llama.cpp b10653, mapping to `llama_lazy_mode`). Trades resident
  memory for disk reads and requires mmap. It reaches the plain `LlamaModel` load path too, because
  `common_model_params_to_llama` copies `lazy_mode` into `llama_model_params`.
- **`ServerMetrics.getWindowPromptProcessingMillis()` / `getWindowTokenGenerationMillis()` /
  `getWindowTimings()`** — typed access to the current-window timing keys `t_prompt_processing` and
  `t_tokens_generation`. Both were always emitted; only the cumulative `_total` variants had accessors.
- **`ModelMeta.supportsVideo()`**, and `getModelMeta()` now emits `modalities.video`. Upstream has
  tracked `has_inp_video` on `server_context_meta` for releases and emits all three modalities from its
  own `/props`; this binding emitted only vision and audio, so feature detection concluded no model
  ever accepts video.
- `QuantizationType.Q2_0` — maps the new upstream `LLAMA_FTYPE_MOSTLY_Q2_0` (llama.cpp b9916) for `LlamaQuantizer`.
- **Voice cloning and language selection for `TextToSpeech`**: `synthesize(String text, String speakerReferenceAudioPath, String language, int maxFrames, int topK, int seed)` — a speaker-reference clip makes the model imitate that voice. Part of the Qwen3-TTS rework (see Changed).
- **`ModelParameters.setMmprojDevice(String)`** — places the multimodal projector on a device of its own
  (llama.cpp `--mmproj-device`, added upstream in b10541), independently of `setDevices(...)`. Exactly one
  device may be named; the literal `"none"` keeps the projector on the CPU. `OpenAiCompatServer`'s CLI
  accepts the same flag as `-mmdev`/`--mmproj-device`; `NativeServer` already forwarded it verbatim.
- **`RouterClient` API-key constructors** (`RouterClient(int, String)`, `RouterClient(String, int, String)`) —
  send `Authorization: Bearer <key>`, which a router started with `--api-key` requires for *every* call:
  `/models/load` and `/models/unload` were always gated, and since b10519 (upstream #26347) the listing
  endpoints are too. An empty key behaves like none, and `toString()` never prints it.
- **`ServerMetrics` cache and speculative-decoding counters** — `getCumulativeCachedPromptTokens()`,
  `getDraftTokensTotal()`, `getDraftAcceptedTotal()`, `getDraftVerifyStepsTotal()`,
  `getDraftAcceptedPerPosition()` and the derived `getDraftAcceptanceRate()`. Upstream exposes these only
  as Prometheus text; they now arrive in the JSON payload.

### Changed
- **Upgraded the pinned llama.cpp from b10679 to b10682.** No project-source change, and the range
  cannot require one: the whole delta is ten files (575 insertions / 59 deletions, 53 KB) confined to
  `ggml/src/` backend implementations — Metal flash-attention vec tunings for M1 Max
  ([ggml-org/llama.cpp#27932](https://github.com/ggml-org/llama.cpp/pull/27932)) and a Vulkan
  `mul_mat_id` change that pads K rather than N
  ([ggml-org/llama.cpp#27925](https://github.com/ggml-org/llama.cpp/pull/27925)) — plus the Snapdragon
  Windows SDK scripts ([ggml-org/llama.cpp#27903](https://github.com/ggml-org/llama.cpp/pull/27903)),
  documentation, and one upstream test that this project never compiles. Nothing under `common/`,
  `include/`, `tools/server/`, `tools/mtmd/` or `ggml/include/` moved, and the 42 files the eight
  local patches touch have an empty intersection with the changed-file list, so all eight apply
  unchanged. The Metal and Vulkan classifier artifacts pick the backend work up by rebuilding.
- **Deprecated `InferenceParameters.withTfsZ`, `withPenalizeNl` and both `withPenaltyPrompt` overloads.**
  `tfs_z`, `penalize_nl` and `penalty_prompt` appear nowhere in upstream `common/` or `tools/server/`
  at the pinned build, and the request schema discards unknown fields rather than rejecting them — so
  these have been silently doing nothing. Kept compiling for now; they will be removed.
- `ModelParameters.setMmprojDevice` and `setMmprojOffload` now clear each other. Both write upstream's
  single `mmproj_use_gpu` field, and the rendered argv comes out of a `HashMap`, so leaving both present
  left the winner to hash order. Clearing in only one direction still lost the race whenever
  `setMmprojOffload` was called second; the contract is now simply "the last of the two calls wins".
- **Deprecated `InferenceParameters.withUseChatTemplate` and `withChatTemplate`.** Both are load-time
  settings upstream, not per-request ones: `common_params::use_jinja` is set only by `--jinja` /
  `--no-jinja`, and the only `"chat_template"` string in upstream `common/` or `tools/server/` is the one
  the server *emits* from `/props`. Neither key is ever read from a request body, so both calls were
  silently doing nothing — including at three call sites in this library that used
  `withUseChatTemplate(true)` to "enable jinja for tools", which those calls could not do. Use
  `ModelParameters.enableJinja()` / `setChatTemplate(String)` instead. Tool calling was unaffected in
  practice only because upstream defaults `use_jinja` to true.
- `ch.qos.logback:logback-classic` bumped 1.6.2 → 1.6.3 (test/runtime binding only).
- CI actions bumped to latest: `actions/setup-java` v5 → v6.
- Upgraded llama.cpp from **b9894 to b9917** (all eight local patches re-verified across the range).
- **BREAKING — `TextToSpeech` was reworked onto Qwen3-TTS** (llama.cpp **b10270**, upstream #26254, which
  upstream itself labels a breaking change). llama.cpp deleted the OuteTTS pipeline outright:
  `tools/tts/tts.cpp` shrank from ~1450 to 205 lines and `mtmd_gen_audio_type` has only
  `NONE`/`QWEN3TTS`, so there is no OuteTTS code path left anywhere upstream and no compatibility shim
  was possible. The two-argument constructor keeps its **signature** but changes **meaning**:
  `(ttcModelPath, vocoderModelPath)` → `(modelPath, mmprojPath)`, i.e. a Qwen3-TTS backbone plus the
  mmproj that bundles speaker encoder, code predictor and code2wav decoder — an OuteTTS + WavTokenizer
  pair no longer works and fails at load, not at compile time. `synthesize`'s `maxCodeTokens` parameter
  became `maxFrames`, and the single-argument overload's default dropped 4096 → 512.
- **BREAKING — `-1` is no longer accepted for the repetition-penalty windows** (llama.cpp **b10273**).
  `repeat_last_n` and `dry_penalty_last_n` used to take `-1` for "the whole context"; upstream removed
  the sentinel, moving the request schema's hard limits to `[0, INT32_MAX]` and making
  `common_params_parse` throw on a negative value. `ModelParameters.setRepeatLastN` /
  `setDryPenaltyLastN` and `InferenceParameters.withRepeatLastN` / `withDryPenaltyLastN` had kept
  advertising and accepting `-1`, so the value reached llama.cpp and failed there — at model load for
  the launch flags, as a rejected request for the per-request withers. All four now reject a negative
  value with a message naming the change; pass the context size explicitly for the old behaviour.
  (Verified exhaustively: these are the **only** two request-field limits that moved in the whole
  b9994 → b10618 range.)
- Upgraded llama.cpp from **b9917 to b10456** across PRs #341–#394. Local patches `0005` (b9981) and
  `0004` (b9982) were dropped after upstream merged equivalent — and broader — fixes, and `0009`
  (`subprocess.h` old-glibc build break) was dropped at b10280 once upstream vendored the same fix.
- `server-mcp.cpp` is compiled into `libjllama` (llama.cpp **b10154** added upstream MCP-server
  support; `server.cpp` and `server-tools.cpp` reference `server_mcp`, so omitting it is latent on
  Linux but a hard link error on macOS/ld64 and Windows/MSVC). The `subprocess.h` `addchdir_np` use is
  guarded for old glibc in the same change.
- Android/Gradle toolchain: Gradle pins moved 8.14.3 → 9.6.1 and the dockcross cross-compile images
  were bumped, alongside the AGP/Compose pin updates the Android builds needed.
- **Post-upgrade audit of the whole b10456→b10644 range** — three independent sweeps over the
  upstream diff (completeness, adaptation correctness, test integrity) against the files the binding
  actually consumes. No missed adaptation was found: the request-field set, their bounds and the
  emitted response keys are identical at both ends of the range, and `libjllama` links with zero
  undefined upstream symbols. The audit did surface documentation and coverage gaps, fixed here:
  - The `-1` context-size sentinel was dropped upstream at **b10273** (#26524), not b10275 — corrected
    in 4 Javadoc blocks, 4 exception messages and every doc that cited it. The `server-schema.h`
    signature break is **the same** upstream commit, not an unrelated one: #26524 at b10273 dropped
    `eval_llama_cmpl_schema`'s `n_ctx_slot` parameter in the same change that removed the sentinel
    (`git diff b10273 b10275 -- tools/server/server-schema.h` is empty).
  - `LlamaModel.saveSlot`/`restoreSlot` now document that the on-disk format is version-locked to the
    linked llama.cpp build, and that a mismatch surfaces as upstream's misleading
    `"No available space in KV cache or invalid slot save file"`.
  - `getMetrics()` documents that the merged payload is not an atomic snapshot and that it defers
    idle-sleep, which upstream's own `/metrics` stopped doing at b10519 (#27376, which introduced
    `task_resets_idle_timer`). It cannot have been b10644: `git diff --name-only b10639 b10644 --
    tools/server/` is empty.
  - **`--tools get_datetime` no longer starts.** Upstream deleted that built-in tool in this range and
    an unknown name is fatal (`server_tools::setup` throws), so a `NativeServer` command line carrying
    it now fails at startup. Same block: `server_tool::type()` reports `"server"` instead of
    `"builtin"`, changing the `/tools` payload in full `NativeServer` mode.
  - The four `t_*` keys in `getMetrics()` are now fractional rather than whole milliseconds, because
    the merge divides upstream's microseconds. `ServerMetrics` reads them as doubles; a consumer
    parsing the raw JSON with an integer parser sees a type change.

- Upgraded llama.cpp from **b10649 to b10679**. No project-source change: all twelve
  `tools/server/*.h` headers, `server-schema.cpp`, `server-task.cpp`, `server-common.cpp`,
  `common/chat.h` and `tools/mtmd/mtmd-helper.h` are byte-identical across the range (compared by blob
  SHA), so the request-field set, its bounds and the emitted response keys cannot have moved and the
  three mechanical contract checks are moot. The whole in-scope delta is 8 files, 172 insertions and
  15 deletions — the rest of the 159-file range is `tools/ui` (rebuilt from `GIT_TAG` by CI), the ggml
  backends, and `conversion/`, `gguf-py/`, `tests/`, `.github/`, `docs/`, `scripts/` and the standalone
  `tools/` binaries, none of which this project compiles.
  Two additive upstream features are new and both are now exposed (see Added):
  `--kv-unified-per-slot` and `--tensor-read-lazy` / `llama_lazy_mode`. Three patch-target files were
  touched (`common/arg.cpp`, `tools/server/server-context.cpp`, `tools/server/server.cpp`) and all
  eight patches still apply with zero fuzz; patch `0007`'s invariant holds because the new
  KV-pool-sizing block in `llama_server()` sits before the extracted route table, not inside it.
  `llama_model_quantize_params` gained `max_buf_size`, which needs no adaptation because
  `LlamaQuantizer` builds its params from `llama_model_quantize_default_params()`. Upstream's private
  `get_slot_n_ctx()` → `n_ctx_slot()` rename is invisible here — the project reads the value through
  the unchanged `server_context_meta::slot_n_ctx`.
  Patch `0001` shrank from 37 to 36 files: upstream rewrote `tests/test-save-load-state.cpp`'s
  `main()` to build its own filtered argv, so by the patch's own rule that call site now wants
  `common_params_parse` and no longer the `_main()` flip. The patch itself is still required —
  `common_params_parse` at b10679 still carries the count-guarded `GetCommandLineW` override and
  `common_params_parse_main` does not exist upstream.
- Upgraded llama.cpp from **b10644 to b10649**. The first range in this bump to break the project's own
  compile: upstream threaded a new `mtmd_helper_init_opt` (video-decode settings) through every helper
  that can ingest media, changing the signature of `mtmd_helper_bitmap_init_from_file`,
  `tokenize_input_prompts` and `format_prompt_rerank`. Four call sites were adapted — all of them pass
  `mctx = nullptr` or handle audio, so each now passes upstream's own `mtmd_helper_init_opt_default()`.
  The wire contract is unchanged: 68 request fields and 23 bounds identical across the range, and
  the emitted response-key set identical for every server TU the project compiles (the exact key count
  depends on which TUs are swept — the load-bearing half is that it does not move). Zero CLI flags were
  removed or renamed, and all eight local patches apply unchanged even though six patch-target files
  were touched.
  Of the 6 new upstream flags, four are now exposed (see Added): `--n-cpu-ffn` and the three
  `--video-*` knobs. `--n-cpu-moe` is exposed alongside them but is not new — it has existed upstream
  since b6089 and had simply never been surfaced here. The two `--spec-synth-*` flags stay unexposed:
  upstream marks them "benchmarking only" — they synthesise fake acceptance probabilities to measure
  llama.cpp's own speculative harness. The `--video-*` trio was initially refused as inert without a
  `ContentPart` video factory; a follow-up audit showed that was wrong on both counts (they reach the
  task path this binding drives, and `MTMD_VIDEO` is compiled into the shipped library), so they are
  exposed. The content part itself — upstream's `input_video`, which takes raw base64 rather than a
  `data:` URI — remains in `TODO.md`.
- Upgraded llama.cpp from **b10639 to b10644**. No project-source change, and the only file on the
  priority API-review list that the range touches is `include/llama.h`, whose entire diff is two
  constants: `LLAMA_SESSION_VERSION` 9 → 10 and `LLAMA_STATE_SEQ_VERSION` 2 → 3. They follow from a new
  `tok` field on `llama_kv_cell_ext` (n-gram input embeddings) that has to survive a state save/restore.
  Everything else is the Snapdragon/Hexagon backend rework, a one-line fix in the nanbeige model graph,
  and the WebUI. Nothing under `common/`, `tools/server/` or `tools/mtmd/` changed, so no request field,
  no bound and no response key can have moved, and all eight local patches apply unchanged.
  **One consumer-visible consequence:** the version bumps are a *state-file format* break. A slot state
  saved by an earlier build — via the public `LlamaModel.saveSlot(int, String)`, or the server's
  `/slots/{id}?action=save` — is rejected by `LlamaModel.restoreSlot` after this upgrade and has to be
  regenerated. No Java or native signature changed. The rejection is graceful but its message is
  upstream's misleading `"No available space in KV cache or invalid slot save file"`, which does not
  name the version mismatch; `saveSlot`'s Javadoc now spells this out. Slot state files are a cache to
  regenerate on upgrade, not durable storage. The in-memory `Session` snapshot/fork feature is
  unaffected — it never writes a file.
- Upgraded llama.cpp from **b10631 to b10639**, in two reviewed steps. Neither range changes any
  project source. b10631→b10636 is ggml-cuda quantised-matmul configs for Pascal, ggml-metal
  SSM/Mamba kernels, an upstream `LLAMA_BUILD_UI` default flip that is inert here (this project
  compiles its own `webui-generated/ui.cpp`), and the WebUI. b10636→b10639 is the RPC backend's
  event/async APIs (#18626, protocol 5.1 → 6.0 — `GGML_RPC` is never enabled in this project, so
  `ggml-rpc.cpp` is not compiled) plus Vulkan `cross_entropy_loss` kernels (#27216) and a warptile
  clamp for warp sizes > 64 (#27726). Neither range touches `common/`, `include/llama.h`,
  `tools/server/` or `tools/mtmd/`, so no request field, no bound and no response key can have
  moved. All seven local patches apply unchanged.
- Upgraded llama.cpp from **b10618 to b10631**. No project-source change. The only **project-relevant** edits in the
  range are a narrowing input validation in `oaicompat_chat_params_parse` (continuing a final
  assistant message that carries `tool_calls` now throws), a Qwen3-Coder-only grammar refinement
  in `common_chat_params_init_qwen3_coder`, a cosmetic `LLAMA_VERSION_MINOR` bump, and the WebUI.
  `server-schema.cpp`, `server-task.cpp`, `server-context.cpp`, the `tools/server/*.h` headers,
  `common/common.h`, `include/llama.h` and `mtmd-helper.h` are byte-identical across the range, so
  neither the request-field set and its bounds nor the emitted response keys can have moved. All
  seven local patches re-verified against a clean b10631 checkout; C++ suite 499/499.
- Upgraded llama.cpp from **b10456 to b10618**, in 25 reviewed steps. Patch `0007` refreshed (upstream
  #26347 deleted comments inside its removal block, breaking `git apply` at every tag from b10519 on) and
  a new patch `0010` carries a one-line upstream fix: `GET /models` emitted `vocab_type` as a JSON boolean
  after the `common_json` switch (#27511), because an unscoped enum binds to the `bool` constructor.
  The project's own C++ moved to `common_json` in the same range.
- **`apply-llama-patches.cmake` is now genuinely idempotent**, via a stamp file (llama.cpp commit plus each
  patch's SHA-256) gated on git's clean/dirty state. Reconfiguring an existing build directory is a no-op
  instead of aborting with a misleading "does not apply cleanly"; a real mismatch fails with an accurate
  message. A source tree supplied via `-DFETCHCONTENT_SOURCE_DIR_LLAMA.CPP` that is not a git work tree
  keeps the previous per-patch behaviour.
- `ServerMetrics.getStartTimestamp()` is documented correctly: `t_start` is a monotonic-clock **microsecond**
  reading (`ggml_time_us()`), not milliseconds since the epoch. The value is unchanged.

### Fixed
- **With `setSleepIdleSeconds(> 0)`, the model became permanently unusable after the first idle
  period.** Once llama.cpp's task queue enters its sleeping state, posting a task does not leave it:
  `server_queue::post()` only notifies the condition variable, whose sleeping predicate tests
  `req_stop_sleeping`, so the loop woke, re-tested, and went straight back to sleep with the task
  still queued. Upstream performs the wake on the caller's behalf in `server_res_generator`'s
  constructor (`wait_until_no_sleep()`), but only for readers built through `create_response()`;
  this binding builds its readers with the CLI-facing `get_response_reader()`, which does not, and
  nothing in the JNI layer called `wait_until_no_sleep()` at all. Every subsequent call then either
  blocked until `close()` (completions, embeddings, rerank, infill) or threw `"No result"`
  (`getMetrics`, LoRA and slot operations), for the lifetime of the process. All six post sites now
  wake the queue first. Idle-sleep is off by default (`-1`), so a default configuration was never
  affected.
- **A single malformed UTF-8 byte in a model's output turned a finished generation into an HTTP 500.**
  The server parses *every* completion through `common_chat_parse()`; with no chat parser configured
  (plain `/completion`) that is llama.cpp's content-only fallback, whose scan tolerates an incomplete
  trailing UTF-8 sequence in lenient mode — which is the only mode the chat parser ever uses — but
  rejected an *invalid* byte outright. The request then failed with `"The model produced output that
  does not match the expected Content-only format"` even though generation had completed normally.
  Carried as local patch `0011`, which makes the invalid-byte branch respect leniency the same way
  (keeping the text up to the bad byte); strict-mode parsing is unchanged. Upstream-submittable.
- **`TextToSpeech` crashed the JVM on every platform when loading a model.** A hand-built
  `common_params` never passes through `common_params_parse`, and `common/arg.cpp` is upstream's
  only caller of `postprocess_cpu_params` — `common_init_from_params` does not call it. So
  `cpuparams_batch.n_threads` kept its `-1` default, `common_threadpools::init` created a second
  threadpool with -1 threads, and `ggml_threadpool_new` sized its worker array as
  `sizeof(ggml_compute_state) * -1` — a huge `size_t`, so the allocation returned `NULL` and the
  unchecked `memset` that follows it faulted at address 0. `tts_engine.cpp` and `train_engine.cpp` now mirror `arg.cpp`'s two
  calls; the `LlamaModel` paths were never affected because their params are parsed. Guarded by
  five model-free C++ tests over the extracted `build_tts_params`.
- **`LlamaQuantizer` never worked in any published jar — every call threw `UnsatisfiedLinkError`.**
  The `extern "C"` declarations that give the JNI entry points C linkage come from the
  javac-generated `jllama.h`, which covers **only** `LlamaModel`; a JNI function for any other class
  has to declare its own (as `train_engine.cpp` and `native_server.cpp` do).
  `Java_net_ladenthin_llama_LlamaQuantizer_quantizeNative` did not, so it was exported under its
  C++-mangled name and the JVM could never resolve it — on every platform, not just the two Windows
  jobs that reported it. The only coverage was `QuantizerIntegrationTest`, which gates on a GGUF and
  so skipped in CI for as long as the model paths resolved to the wrong directory. Fixed, and guarded
  model-free by `NativeLibraryLoadSmokeTest.quantizerNativeEntryPointResolves` so a future entry point
  that forgets `extern "C"` fails a test that runs wherever the library exists.
- **The macOS arm64 native library shipped corrupt in 5.0.6 and in several 5.0.7 snapshots.** All three
  macOS arm64 build jobs uploaded their dylib under a `*-libraries` artifact name, and the packaging
  job collects those with one globbed download — so three builds landed on the same
  `Mac/aarch64/libjllama.dylib` and the survivor could be a byte-level hybrid of two of them rather
  than either input. Its ad-hoc signature then no longer matched its own `__TEXT` pages (66/4078 and
  1141/4097 code pages failed their stored hashes) and macOS **SIGKILLed every process that loaded
  it**. Fixed by naming the test-only variants outside the glob and selecting the shipped variant by
  an explicit download step (thanks to **@linking12**, #388), plus two guards so it cannot recur:
  `merge-native-artifacts.sh` fails the build when any relative path is claimed by more than one
  artifact — checked *before* the merge, since a collision leaves exactly one file behind and is
  invisible afterwards — and the new `smoke-fatjar-macos` job runs `codesign --verify --strict` and a
  real JVM load of the dylib extracted from the **packaged** fat jar (#390).
- **`LlamaModel.getMetrics()` returned the wrong shape.** Upstream reduced the payload to a bare slot array
  at b10408 (#26920) and split the task in two at b10519 (#27376), so the counter getters on
  `value.ServerMetrics`, `LlamaModelTest#testGetMetrics` and `OpenAiCompatServer`'s metrics routes had all
  been reading keys that no longer existed. The JNI layer now posts both tasks and merges them, restoring the
  documented object rather than following upstream's transport split.
- **`GET /slots` answered HTTP 200 with a zero-length body** whenever the metrics payload carried no `slots`
  key (`MissingNode.toString()` is `""`). It now always answers with a JSON array.
- **Model-gated Java tests silently self-skipped in CI.** Surefire's working directory is the module basedir
  while the shared GGUF cache is restored to the reactor root, so every `models/…` path resolved to nothing,
  every such class aborted in its `@BeforeAll`, and the job still reported success — which is why the stale
  `getMetrics()` assertions above never failed. Test paths now resolve against either layout.
  `llama-langchain4j` had the identical defect.
- **`RouterClient.awaitModelLoaded` misdiagnosed hidden router models.** A cache model deduplicated by a
  preset with `dedup-cache-models` (b10505, #27346) is omitted from `GET /models` although it still loads and
  serves by name; the error now names that cause instead of sending callers to re-check `--models-dir`.
- **CVE-2026-49844** (GHSA-qv9r-c865-cp47, moderate): `org.apache.logging.log4j:log4j-api`
  2.25.3 arrives as a **test-scope** transitive of `io.github.hakky54:logcaptor` 2.12.6, and
  Dependabot could not update it on its own. Pinned `log4j-api` **and** `log4j-to-slf4j` to
  **2.26.1** in `dependencyManagement` — both together, since `log4j-to-slf4j` requires a
  matching `log4j-api` and the two must not skew. Neither reaches a published artifact.

## [5.0.6] - 2026-07-07

Feature release. Headline additions are the Android AAR + Kotlin coroutines
façade, the `NativeServer` attach and in-JVM router modes, GGUF tooling
(quantizer + inspector), and all-backends server fat jars as GitHub release
assets. Tracks llama.cpp **b9870 → b9894**.

### Added
- **Android AARs** (`net.ladenthin:llama-android`, `net.ladenthin:llama-android-opencl`): consumable Android artifacts carrying the core classes + CI-built `libjllama.so` natives — the CPU AAR is multi-ABI (`arm64-v8a` devices + `x86_64` emulators/Chromebooks), minSdk 28, with consumer R8/ProGuard rules. Built by a standalone Gradle build (version-locked to the Maven reactor); validated in CI by an AGP consumer smoke test (full R8 `assembleRelease`) and an on-emulator job running real native inference (release gate).
- **Kotlin coroutines façade** (`net.ladenthin:llama-kotlin`, new reactor module): `generateFlow`/`generateChatFlow` cold `Flow`s plus `completeSuspend`/`chatSuspend`/`chatCompleteTextSuspend`/`embedSuspend`, with coroutine cancellation wired into the cooperative `CancellationToken`.
- **`NativeServer` attach mode** (`NativeServer(LlamaModel, String...)`, patch `0007`): serve an **already-loaded** `LlamaModel` over the full upstream HTTP frontend — one copy of the weights, no second model load.
- **In-JVM router mode** (patch `0008` + `NativeServer.setWorkerCommand(...)`): `--models-dir` multi-model routing with per-request model selection, worker processes relaunched as fresh JVMs; typed `server.RouterClient` + `value.RouterModel` API for the model-management endpoints.
- **GGUF tooling**: `LlamaQuantizer` (native GGUF quantization) and `GgufInspector` (metadata reader; works on Android).
- **Session fork/rewind**, **runtime LoRA control**, and **batch embeddings** on the core API.
- **LangChain4j**: blocking tool calling (`ToolSpecification` round-trip), JSON mode (`json_object` + `json_schema` structured output), multimodal user input (`ImageContent`/`AudioContent`), and full streaming via `StreamingChunkAssembler` — streamed tool calls, per-token thinking events, real finish reason and token usage.
- **All-backends server fat jars** attached to GitHub releases (never Maven Central): `llama-<version>-all-<os>-<arch>-jar-with-dependencies.jar` for Linux/Windows x86-64 + aarch64, each bundling every GPU backend's natives with a priority manifest. `LlamaLoader` tries each backend in order and falls back to CPU; the `net.ladenthin.llama.backend` system property forces one. Smoke-tested via real `java -jar` runs on Linux + Windows.
- Committed audio prompt fixture (`src/test/resources/audios/sample.wav`) for `AudioInputIntegrationTest`.

### Fixed
- **Android `System.loadLibrary("jllama")` failure on every device**: the cross-clang emitted `DT_NEEDED` on `libomp.so` and `libc++_shared.so`, which don't exist on stock Android — fixed by disabling OpenMP and linking `-static-libstdc++` (the released 5.0.5 arm64 lib carried this latent defect). A per-`.so` `DT_NEEDED` whitelist and the 16 KB page-size alignment are now CI-enforced.
- **UTF-8-safe JNI strings**: payload text no longer goes through `NewStringUTF` (which expects *Modified* UTF-8), so supplementary-plane characters (emoji) are preserved and Android CheckJNI no longer aborts.
- Stale Windows docs claiming three co-located DLLs corrected (a single monolithic `jllama.dll` ships per arch); leftover extracted `ggml-metal.metal` cleanup.

### Changed
- Upgraded llama.cpp from **b9870 to b9894** (all local patches refreshed across the range).
- CI model downloads single-sourced from `.github/models.csv`: one download job is the only cache writer, the cache entry is cross-OS, and a 3-OS verification gate proves it restorable and complete before any model-consuming job starts.

## [5.0.5] - 2026-07-04

Feature release. Headline addition is `NativeServer` — the full upstream
llama.cpp server (embedded WebUI included) running in-process over JNI — plus
a large native-artifact matrix expansion (Linux Vulkan, Windows arm64, eight
ROCm/SYCL/OpenVINO/OpenCL classifiers, Linux s390x). Tracks llama.cpp
**b9859 → b9870**.

### Added
- **`server.NativeServer`**: runs the full upstream `llama_server` — WebUI and all — inside `libjllama` via JNI (patch `0006`), forwarding the raw llama-server argv verbatim, so every llama-server flag works with no separate `llama-server` executable. The fat jar's `Main-Class` is now `server.ServerLauncher`: `NativeServer` by default, `--jllama-openai-compat` selects the Java-transport `OpenAiCompatServer`.
- **Linux Vulkan classifiers** (`vulkan-linux-x86-64`, `vulkan-linux-aarch64`): vendor-neutral GPU jars for NVIDIA/AMD/Intel without a CUDA toolkit.
- **Windows arm64 CPU natives** in the default JAR (built natively on `windows-11-arm` with clang-cl; self-contained `/MT` CRT, OpenMP off).
- **Eight further GPU-backend classifiers**: `rocm-linux-x86-64`, `rocm-windows-x86-64`, `sycl-fp16-linux-x86-64`, `sycl-fp32-linux-x86-64`, `sycl-windows-x86-64`, `opencl-windows-aarch64`, `openvino-linux-x86-64`, `openvino-windows-x86-64`.
- **Linux s390x (big-endian) natives** in the default JAR, cross-compiled and gated by the full C++ unit suite under `qemu-user` (real big-endian correctness check for the byte-order-sensitive surface).
- `sse_ping_interval` and further audited completion parameters on `InferenceParameters`; model ftype/quantization surfaced through the Java API and `/v1/models`; additional `OpenAiServerCli` flags (`-b`/`-ub`/`-tb`/`-ctk`/`-ctv`/`--jinja`/`--chat-template-kwargs`).
- llama.cpp version-bump automation: `.github/scripts/llama-next-version.sh` + the runbook `docs/upgrade/llama-cpp-version-bump.md`.

### Fixed
- **Multi-turn tool-calling checkpoint starvation** for recurrent/hybrid models (e.g. Granite-4), patch `0005`: agentic conversations no longer re-prefill the whole conversation tail every turn — prefill is constant per turn (≈5.4× less prefill by turn 6, growing with conversation length), validated output-identical.

### Changed
- Upgraded llama.cpp from **b9859 to b9870**.
- CI: per-job sccache statistics table appended to GitHub job summaries.
- Bumped checker-qual 4.2.0 → 4.2.1 and spotless-maven-plugin 3.7.0 → 3.8.0.

## [5.0.4] - 2026-07-02

Feature release. Adds in-process LangChain4j adapters, an experimental
fine-tuning API, and richer model introspection, and restructures the build
into a Maven reactor (published coordinates unchanged). Tracks llama.cpp
**b9842 → b9859**.

### Added
- **LangChain4j integration** (`llama-langchain4j` module): in-process adapters for LangChain4j's `ChatModel`, `StreamingChatModel`, `EmbeddingModel`, and `ScoringModel` over JNI (no HTTP hop). Shipped as a separate artifact `net.ladenthin:llama-langchain4j` (Java 17), versioned and released in lockstep with the core so a Java-8 `net.ladenthin:llama` consumer is unaffected.
- **In-process fine-tuning** (`LlamaTrainer`): an experimental training API with configurable `TrainingParameters` and `Optimizer` (`args.Optimizer`) driving llama.cpp's optimizer through the JNI binding.
- **Model introspection via `ModelMeta`** (`value.ModelMeta`): exposes the model's chat template, special tokens, and full key/value metadata.

### Changed
- Restructured the build into a **Maven reactor**: the native JNI core moved into the `llama/` module under a new aggregator parent POM (`net.ladenthin:llama-parent`, `packaging=pom`), alongside the `llama-langchain4j` module. Both modules inherit a single version, so all artifacts ship in lockstep. Published coordinates (`net.ladenthin:llama`) are **unchanged** — no consumer action required.
- Upgraded llama.cpp from **b9842 to b9859**. All four local patches (`0001`–`0004`) apply unchanged across the range.
- CI: the GGUF model set is now downloaded once upfront by a dedicated job and restored (not re-fetched) by every test job, de-duplicating the pipeline.
- Bumped `palantir-java-format` 2.92.0 → 2.94.0.

## [5.0.3] - 2026-06-29

Feature release. Headline addition is a full OpenAI-compatible embedded HTTP
server with multi-protocol surfaces, plus end-to-end multimodal (vision, audio
input, text-to-speech) and slot-bound sessions. Tracks llama.cpp **b9555 → b9842**.

### Added
- **OpenAI-compatible HTTP server** (`server` package, built on the JDK's `com.sun.net.httpserver` — no new runtime dependency; embeddable and the fat-jar `Main-Class`). Serves `POST /v1/chat/completions` (streaming SSE + non-streaming), `/v1/completions` (token-by-token streaming), `/v1/embeddings`, `/v1/rerank`, `/infill`, `GET /v1/models`, `GET /health`, and `GET /props` (every route also reachable without the `/v1` prefix), with optional bearer auth and CORS — drives editor clients such as VS Code Copilot, Cline, Roo Code, and Continue.
- **Multi-protocol surfaces** over the same inference core (pure translation, no second inference path): **Ollama-native** (`/api/version`, `/api/tags`, `/api/show`, `/api/chat` NDJSON, `/api/generate`), **Anthropic Messages** (`POST /v1/messages`, SSE), and **OpenAI Responses** (`POST /v1/responses`, SSE).
- **Agentic tool-calling**: `parallel_tool_calls` support (`ChatRequest.withParallelToolCalls(Boolean)`, `InferenceParameters.withParallelToolCalls(boolean)`, server-mapper pass-through), the `ToolCallingAgent` chat loop (JSON-serialized tool-result errors), and `ToolCallDeltaAccumulator` for reconstructing streamed tool calls; real-model integration tests (`ToolCallingIntegrationTest`, Qwen2.5-1.5B-Instruct).
- **Text-to-speech** (`TextToSpeech`): OuteTTS (text-to-codes) + WavTokenizer (codes-to-speech) pipeline; `synthesize(text)` returns a 24 kHz mono 16-bit WAV byte stream. The OuteTTS DSP is derived at build time from upstream `tts.cpp` rather than hand-copied.
- **Audio input** via OpenAI `input_audio` content parts (`ContentPart.audioFile`), for Ultravox / Qwen2.5-Omni-class models.
- **End-to-end vision input** across blocking, typed `ChatRequest`, streaming, and OpenAI-compatible request mapping; real-model tests verify distinct red/blue images produce the correct semantic answers. Explicit `setMmprojAuto(boolean)` / `setMmprojOffload(boolean)` controls (`--no-mmproj-auto` / `--no-mmproj-offload`).
- Per-request KV controls: `InferenceParameters.withSlotId(int)` and `withCacheReuse(int)`.
- Per-request DRY sampling on `InferenceParameters` (`dry_multiplier` / `dry_base` / `dry_allowed_length` / `dry_penalty_last_n` / `dry_sequence_breakers`).
- `ModelParameters.enableSwaFull()` (`--swa-full`): keep a full-size SWA KV cache to enable cross-request prompt-prefix reuse.
- Typed cache observability: `Usage.getCachedTokens()`, `Usage.getProcessedPromptTokens()`, `SlotMetrics`, `ServerMetrics.getSlotMetrics()`, plus authenticated JSON `GET /metrics` and `GET /slots`.
- **Windows GPU native classifiers**: `cuda13-windows-x86-64`, `vulkan-windows-x86-64`, `opencl-windows-x86-64`, and the `msvc-windows` CPU classifier (the default Windows CPU JAR flipped to the Ninja Multi-Config generator).
- `log_helpers.hpp` — pure, unit-tested log-formatting helpers (`log_level_name`, `format_log_as_json`).

### Changed
- Upgraded llama.cpp from **b9555 to b9842** across eleven incremental upgrades. Notable upstream features now reachable: DRY sampling, `--swa-full`, DFlash block-diffusion speculative decoding (`--spec-type draft-dflash`), the MiniCPM5 XML tool-call chat template, the server `--reasoning-preserve` flag, Jinja `min`/`max` array filters, and the **DeepSeek-V4** architecture (b9840). The b9829 bump additionally compiles the new upstream `server-stream.cpp` (resumable-streaming SSE replay buffer) into `libjllama`. The final b9840→b9842 step is internal-only (preset INI section-tag canonicalization in `common/preset.cpp`; a Vulkan graph-submission heuristic switched from weight-matrix bytes to estimated FLOPs) — no project source changes, no API impact, all four local patches (`0001`–`0004`) apply unchanged across the range.
- Replaced the `--skip-download` flag with `--offline` (llama.cpp b9803).
- `Session` now pins every inference request to its configured slot, so generation and slot save/restore/erase target the same KV state (`SessionState` extracted as a testable concurrency contract).
- `configureParallelInference` now applies `slot_prompt_similarity` live via `server_context::set_slot_prompt_similarity()` (upstream PR ggml-org/llama.cpp#22393, carried as `patches/0003`), instead of validating and discarding the value.
- **Android minimum API level raised from 24 to 28** (Android 9.0 Pie), satisfied via bionic's weak-symbol mechanism rather than `__ANDROID_API__`.
- CI: rolled out the sccache → Depot shared compiler cache across all native build jobs (incl. nvcc wrapping for full-arch CUDA and the Windows Ninja path), fork-PR token-gating, and a shared GGUF model cache.
- `LlamaLoader` native-library extraction is now race-safe (atomic write) and uses a private lock object instead of `synchronized` methods.
- SpotBugs (effort=Max, threshold=Low) made clean and wired into CI; C++ unit suite grown to 459 tests.

### Fixed
- Per-request `reasoning_budget_tokens` is now honored (via `patches/0004`, upstream PR ggml-org/llama.cpp#23116): `reasoning_budget_tokens=0` suppresses thinking.
- Preserved decoded image buffers across the JNI chat boundary and submitted media requests through llama.cpp's multimodal task path instead of silently tokenizing them as text-only prompts; preserved multipart image content in the typed `ChatRequest` serializer.
- The standalone OpenAI-compatible server now advertises vision only when the loaded model confirms usable vision support.
- Cached-token usage is preserved through typed Java responses and the OpenAI Responses / Anthropic blocking and streaming adapters.
- Stabilized flaky reasoning-budget tests on Metal by using greedy sampling.

## [5.0.2] - 2026-06-08

Tracks llama.cpp **b9151 → b9555**.

### Added
- `CODE_OF_CONDUCT.md` (Contributor Covenant 2.0).
- `docs/RELEASE.md` capturing the maintainer-facing release procedure (moved out of CHANGELOG).
- OpenSSF Best Practices badge (project 12862) on README.
- Reasoning-budget tests (Qwen3-0.6B).

### Changed
- **Reorganized the Java API into subpackages** — `parameters` (`ModelParameters`, `InferenceParameters`, …), `value` (`LogLevel`, …), `callback`, `exception` (`LlamaException`, …), and `loader` (`LlamaLoader`, `OSInfo`). Source-incompatible for consumers: import statements for the moved types must be updated.
- Unified `CONTRIBUTING.md` and `SECURITY.md` structure with sibling repositories, and migrated cross-repo `CLAUDE.md` sections to `workspace` pointers.
- Reconciled Java baseline to **11+** across `pom.xml`, README badge, `CLAUDE.md`, and `CONTRIBUTING.md`.
- README license badge corrected from "Apache 2.0" to "MIT" (matches `LICENSE` file and `pom.xml`).
- `pom.xml` SCM URL: `tree/master` → `tree/main` (default branch renamed).
- Upgraded Maven dependencies (incl. `logback-classic` 1.5.32 → 1.5.33).
- Upgraded llama.cpp from **b9151 to b9555** across multiple incremental upgrades.

## [5.0.1] - 2026-05-14

### Added
- `InferenceParameters.setContinueFinalMessage(boolean)` for the vLLM/transformers-compatible prefill-assistant heuristic (llama.cpp b9134+).
- Tests for `setContinueFinalMessage`.
- Comprehensive Javadoc on public APIs (PR #129).
- Maven Central badge on README (PR #130).

### Changed
- Bumped project version to 5.0.1-SNAPSHOT (PR #127), then released as 5.0.1 (PR #135).
- Refactored GitHub release workflow to parallelise snapshot and release jobs (PR #128).
- Removed snapshot build documentation and badge (PR #131).
- Upgraded Windows CI to `windows-2025` with Visual Studio 2026 (PR #132).
- Switched Windows MSVC runtime from dynamic (`/MD`) to static (`/MT`) to eliminate the `msvcp140.dll` runtime dependency (PR #133).
- Upgraded llama.cpp from b9106 to b9134 (PR #134), then to b9150 (PR #136), then to b9151 (PR #139).
- Refactored CI workflow with explicit snapshot/tag check gates (PR #137).
- Removed `setCtxSizeDraft()` — the underlying CLI flag was deleted upstream in llama.cpp b9106.

### Fixed
- `fix(publish):` quoted gate job names to avoid YAML colon-in-scalar parse errors (PR #138).
- Release routing in the publish workflow now correctly distinguishes snapshot vs. tag pushes.

## [5.0.0] - 2026-05-11

First release of the fork under the `net.ladenthin:llama` Maven coordinates. ~100 merged pull requests since baseline `49be664` (the last pre-fork upstream commit).

### Added
- First publish to Maven Central under `net.ladenthin:llama`.
- Pre-built native libraries for Linux (x86-64, aarch64), macOS (x86-64, arm64), and Windows (x86-64, x86).
- Java API surface: `LlamaModel`, `ModelParameters`, `InferenceParameters`, `LlamaIterator` / `LlamaIterable` for streaming, chat completion (`chatComplete`, `generateChat`, `chatCompleteText`), embeddings, reranking, infilling, raw JSON endpoint handlers, slot management (`saveSlot`, `restoreSlot`, `eraseSlot`), and `getModelMeta()`.
- `chatComplete()` for OpenAI-compatible chat completions, re-implemented from scratch based on a patch by @vaiju1981 (PR #61; see `docs/history/CHAT_INTEGRATION_SUMMARY.md`).
- `mmproj`, reasoning-budget, sigma, and sleep-idle parameters added to `ModelParameters`.
- JaCoCo code-coverage reporting integrated with Coveralls and Codecov (PR #124).
- CodeQL static-analysis workflow on push, PR, and a weekly schedule.
- Automated Claude Code review workflow on pull requests.
- Dependabot for Maven and GitHub Actions dependency updates.
- Automatic snapshot release workflow on `main` push (PR #105) publishing to the Sonatype Central snapshot repository.
- CUDA, Metal, and Vulkan build support via local CMake build.
- Android integration documented in README.
- All system properties (`net.ladenthin.llama.*`) and `LogLevel` values documented.
- `CLAUDE.md` maintainer guide covering upstream upgrade procedure and the b5022→b9172 breaking-change table.

### Changed
- Migrated Maven group and artifact from `de.kherud:java-llama.cpp` to `net.ladenthin:llama` (PR #101).
- Migrated Maven Central publishing from OSSRH (Legacy) to the Sonatype Central Publisher Portal.
- Deleted the hand-ported `server.hpp` fork (~3,780 lines) and linked the upstream `llama.cpp` server source files directly into `jllama`. ~4,100 C++ lines removed in total; future upstream upgrades become a CMake version bump. **The Java API is unchanged.** See `docs/history/REFACTORING.md`.
- Compiled upstream server-context / queue / task / models directly into jllama (PR #96).
- Unified CI into a single `publish.yml` workflow with cross-compilation, testing, coverage, and release stages.
- Upgraded CUDA from 12.1 to 13.2 (PR #50).
- Upgraded llama.cpp from b8913 through b9106 across multiple incremental upgrades.
- `setDraftMax` / `setDraftMin` now emit the canonical `--spec-draft-n-max` / `--spec-draft-n-min` flags (llama.cpp b9016 removed the old aliases).
- Bumped CI GitHub Actions: `actions/checkout` v4 → v6, `actions/upload-artifact` v6 → v7, `actions/download-artifact` v6 → v8, `codeql-action` v3 → v4.

### Fixed
- Javadoc warnings resolved across the public API by adding missing comments.
- `cache_idle_slots` slot-parameter handling aligned with the upstream rename (b8841 → b8854).

## Pre-fork history (kherud/java-llama.cpp 1.x–4.2.0)

Releases `1.1.1` through `4.2.0` were authored by [@kherud](https://github.com/kherud) on the upstream repository. The full upstream release notes are at
<https://github.com/kherud/java-llama.cpp/releases>. The fork's baseline is upstream commit `49be664` (tagged `v4.2.0`, 2025-06-20).

For an architecture-level diff between the pre-fork baseline (`49be664`) and the first 5.0.0 candidate (`24918e4`), see [`docs/history/49be664_24918e4.md`](docs/history/49be664_24918e4.md). For the server-fork-deletion refactor that culminated in 5.0.0, see [`docs/history/REFACTORING.md`](docs/history/REFACTORING.md). For the chat-completion integration that landed in 5.0.0, see [`docs/history/CHAT_INTEGRATION_SUMMARY.md`](docs/history/CHAT_INTEGRATION_SUMMARY.md).

[Unreleased]: https://github.com/bernardladenthin/java-llama.cpp/compare/v6.0.0...HEAD
[6.0.0]: https://github.com/bernardladenthin/java-llama.cpp/compare/v5.1.0...v6.0.0
[5.1.0]: https://github.com/bernardladenthin/java-llama.cpp/compare/v5.0.6...v5.1.0
[5.0.6]: https://github.com/bernardladenthin/java-llama.cpp/compare/v5.0.5...v5.0.6
[5.0.5]: https://github.com/bernardladenthin/java-llama.cpp/compare/v5.0.4...v5.0.5
[5.0.4]: https://github.com/bernardladenthin/java-llama.cpp/compare/v5.0.3...v5.0.4
[5.0.3]: https://github.com/bernardladenthin/java-llama.cpp/compare/v5.0.2...v5.0.3
[5.0.2]: https://github.com/bernardladenthin/java-llama.cpp/compare/v5.0.1...v5.0.2
[5.0.1]: https://github.com/bernardladenthin/java-llama.cpp/compare/v5.0.0...v5.0.1
[5.0.0]: https://github.com/bernardladenthin/java-llama.cpp/releases/tag/v5.0.0
