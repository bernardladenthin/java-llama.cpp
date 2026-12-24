<!--
SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>

SPDX-License-Identifier: MIT
-->

# The C API of libjllama (`jllama_api.h`)

Every natives directory of this project (CLAUDE.md, "Natives jars") holds two layers a program
without a JVM can use:

| Layer | Files next to `libjllama` | Header | Who defines it |
|---|---|---|---|
| A, upstream's own | `libllama.so` / `llama.dll`, `libmtmd.so` / `mtmd.dll`, `libggml*.so` / `ggml*.dll` | upstream's `llama.h`, `mtmd.h`, `ggml.h` (at the pinned tag, with [this project's patches](patches.md)) | ggml-org/llama.cpp |
| B, this project's | `libjllama.so` / `jllama.dll` / `libjllama.dylib` | `jllama_api.h`, shipped in the directory | this repository |

Layer A is the drop-in surface: the same file names and symbols as upstream's release zips, built
from the patched source. The patches add functions to it and change no struct that crosses it by value
(`CApiMtmdAbi` holds `mtmd_helper_video_init_params`, to which `patches/0097` once appended a member). Layer B is what upstream will never offer in that form -- llama.cpp's
*server* core (OpenAI chat completions with templates, tool calls and reasoning, streaming by task
id, the log sink) as plain C functions over an opaque handle, with JSON text in and out. The Java
entry points of `LlamaModel` are a thin shell over the same functions, so what is tested here is
what Java gets. A Java 22+ program can call this API without JNI through
[`net.ladenthin:llama-ffm`](../llama-ffm/README.md), the Foreign Function and Memory API over the
same natives.

## Status of the surface

Every operation of `LlamaModel` and `LlamaQuantizer` is in it (the roadmap's "B.2 spike" and the
`LlamaModel` half of "B.3", TODO.md item 7):

| Function | What it does |
|---|---|
| `jllama_api_version()` | the `net.ladenthin:llama` version this library was built as, e.g. `6.0.0`; the C API is versioned with the library (a function present in `x.y.z` keeps its semantics in every later `x.y.*`) |
| `jllama_build_info()` | the llama.cpp build inside, `b<number>-<commit>` |
| `jllama_build_record()` | the provenance record the build wrote next to the library as `jllama-build.txt` (`llama.cpp`, `llama.cpp.commit`, `classifier`, `jllama.version`, `jllama.commit`, `patches`, `patches.sha256`, ...), compiled into it, as `key=value` lines -- without `signed`, which the signing after the build decides; for a library loaded without that file (Android loads it by soname, a natives directory put together by hand may lack it); a static string |
| `jllama_last_error()` | the message of the last failed call on this thread (thread-local) |
| `jllama_string_free()`, `jllama_floats_free()`, `jllama_tokens_free()` | release what the library returned through an out-parameter |
| `jllama_model_load()` / `jllama_model_free()` | a model from llama-server's command line (`-m`, `-c`, `-ngl`, ... and `--vocab-only`, which loads the tokenizer only: such a model answers the meta, tokenize and detokenize calls and refuses every other with `JLLAMA_STATUS_ERROR`), with an optional load-progress callback |
| `jllama_model_interrupt()` | the first half of `jllama_model_free`, on its own: every call that waits for the model's inference loop, in flight or later, returns within about a second with `JLLAMA_STATUS_INTERRUPTED` unless its answer arrives first -- a stream's receive included, and a stream asked for afterwards is refused with it; nothing is released and the model must still be freed. For a host that waits for its calls in flight before it frees (`llama-ffm`'s `close()`) |
| `jllama_model_load_video()` | `jllama_model_load()` with a `jllama_video_decoder` of the application: the videos of the model's requests are then decoded by its functions (`open`, `read_frame`, `close`; optional `start`, `read_audio`, `release`) and not by the `ffmpeg` program -- for hosts that cannot run one. Its first field, `struct_size`, is `sizeof(jllama_video_decoder)` of the caller's header (the library reads no further, so later fields can be appended). Called on a thread of the library, not the caller's |
| `jllama_model_meta()` | the model's metadata object (vocab, context, modalities, the `capabilities` `chat` / `audio_gen` / `audio_stream` llama.cpp derives from the loaded projector, the `media_marker` a raw multimodal prompt places, chat template, the GGUF key/value map) |
| `jllama_chat_completions()` | one OpenAI chat completion, blocking |
| `jllama_transcriptions()` | a transcription of an audio clip (WAV, MP3, FLAC), blocking: llama.cpp's `/v1/audio/transcriptions` without HTTP. The request is the route's form fields as a JSON object (null for none; numbers as JSON numbers or strings); the template's ASR preset decides the prompt; the answer is `{"type": "transcript.text.done", "text", "usage"}`. `JLLAMA_STATUS_ERROR` for a model without audio input |
| `jllama_transcriptions_stream_request()` | the same transcription streamed, as the route streams it with `"stream": true`: returns a task id; `jllama_chat_completions_stream_receive` hands out envelopes whose `data` is an array of `{"type": "transcript.text.delta", "delta"}` events (empty when a result adds no text) and, last, the `transcript.text.done` object. Release a task not received to its end with `jllama_task_release` |
| `jllama_chat_completions_stream_request()` / `_receive()` / `jllama_task_release()` | a streamed one (whatever the body's `"stream"` says): a task id, then one `{"data": [<chunk>, ...], "stop": <bool>}` envelope per call until `stop`; an envelope's array may be empty (a token that adds nothing to the message yet). A release on another thread ends a receive in flight with `JLLAMA_STATUS_INTERRUPTED` within about a second, also one that waits for the first result |
| `jllama_chat_completions_request()` | a streamed chat completion whose results are llama.cpp's raw result objects (received with `jllama_completions_stream_receive`) |
| `jllama_completions()`, `jllama_completions_oai()`, `jllama_infill()` | a raw `/completion` (an infill one when the body has the infill fields, the chat template rendered into the prompt when it has `messages`, with the template's own stop strings and, for a template with thinking tags, `reasoning_budget_tokens` kept to those tags as on the chat paths, the tokens the template preserves rendered as text beside the request's own `preserved_tokens`; without `messages` the request names the budget's tags itself, and a missing `reasoning_budget_message` is the server's default as on the chat paths, so the first end tag is forced; a chat field it cannot apply beside them -- `response_format`, `tools`, `tool_choice`, `parallel_tool_calls`, `top_logprobs`, `thinking_budget_tokens`, `reasoning_format`, `echo: true` -- is `JLLAMA_STATUS_INVALID_REQUEST`, and `logprobs: true` asks for 20 candidates per token as on the chat path), an OpenAI `/v1/completions`, a fill-in-the-middle request, blocking |
| `jllama_completions_oai_stream_request()` | a streamed OpenAI `/v1/completions` (the body as for `jllama_completions_oai()`), received with `jllama_chat_completions_stream_receive()`: `text_completion` chunks, the last with `usage` |
| `jllama_completions_stream_request()` / `jllama_completions_stream_receive()` | a raw completion posted without waiting for it (infill fields and `messages` as for `jllama_completions()`): streamed when the body's `"stream"` is true, each result object with a `"stop"` key; otherwise one result holding the whole answer |
| `jllama_apply_template()` | the chat template applied to a messages body: the prompt text, each image, clip or video named by the model's `media_marker` (so the text is a raw multimodal prompt; a chat request itself marks its media with a marker of its own since llama.cpp b13000, and the `media_marker` typed into a message stays text there) |
| `jllama_embed()`, `jllama_embeddings()` | one embedding vector; an `/embeddings` or `/v1/embeddings` request (`--embedding`), whose inputs may be typed content (`{"content": [{"type": "text"}, {"type": "image_url"}, ...]}`) or a raw multimodal prompt object, media through the projector; `pool_groups` answers one row per group of token or byte ranges of one text |
| `jllama_rerank()` | documents scored against a query (`--reranking`) |
| `jllama_tokenize()`, `jllama_tokenize_json()`, `jllama_tokenize_request()`, `jllama_detokenize()`, `jllama_detokenize_json()` | ids or the `/tokenize` response (with pieces on request); `jllama_tokenize_request()` takes the body of llama-server's `POST /tokenize` (`content`, `add_special`, `parse_special`, `with_pieces`) -- with `parse_special` false the text of a control token stays text, which the other two cannot do; bytes with their length, or the `/detokenize` response |
| `jllama_metrics()` | the counters plus the `slots` array (`LlamaModel.getMetrics()`) |
| `jllama_slot_action()` | save, restore or erase a slot's KV cache; the file of a save or restore is a file name inside the `--slot-save-path` directory, as upstream's `/slots` route takes it (a slot id outside the model's slots and a name with a directory part or `..` are `JLLAMA_STATUS_INVALID_REQUEST`, a model without the directory `JLLAMA_STATUS_ERROR`) |
| `jllama_lora_adapters()`, `jllama_set_lora_adapters()` | the LoRA list; the scales from `[{"id", "scale"}]` (an adapter not named gets 0; the answer is `{"success": true}`) |
| `jllama_configure()` | `n_threads`, `n_threads_batch`, `slot_prompt_similarity` at run time |
| `jllama_systemone()` | a `/v1/systemone` request to a decision model |
| `jllama_json_schema_to_grammar()` | a JSON schema as GBNF (no model needed), read as the raw path reads `json_schema`: `{}` and `true` admit any JSON value, `false` is refused; a chat request reads an empty schema and `true` as any object |
| `jllama_quantize()`, `jllama_quantize_imatrix()` | `llama_model_quantize` over a GGUF file (no model needed), the second with an importance matrix |
| `jllama_quantize_target()` | `llama_model_quantize` to a target, average bits per weight or a file size (b12669): llama.cpp picks every tensor's type from the importance matrix, which is required; a target out of range is `JLLAMA_STATUS_INVALID_ARGUMENT` |
| `jllama_quantize_watched()`, `jllama_quantize_target_watched()` | the two above with a report on the calling thread: 0 first, then at least every 100 ms the fraction of the tensors started (0 during a target's search), 1 once the file is complete; a `false` stops the run with `JLLAMA_STATUS_INTERRUPTED`, no file written and the old output kept |
| `jllama_imatrix()` | computes that importance matrix from a calibration text, as `llama-imatrix` does (loads the model itself) |
| `jllama_imatrix_merge()` | adds up importance matrices of one model (GGUF or the legacy format in, either out; one input converts) |
| `jllama_set_log_callback()` | every log line of llama.cpp, ggml and the server to a callback; null restores the console after a synchronous flush |
| `jllama_set_cpu_moe_batched()`, `jllama_get_cpu_moe_batched()` | how the CPU backend runs the expert matmuls of a MoE model over repacked weights: batched per expert with the work handed out dynamically (the default), or upstream's one gemv per token over a static split (`llama/patches/0022`); process-wide, `GGML_CPU_REPACK_MMID_BATCHED=0` in the environment starts it off |
| `jllama_server_start()`, `jllama_server_start_attached()`, `jllama_server_stop()`, `jllama_server_is_running()`, `jllama_server_exit_code()`, `jllama_server_listening_addresses()`, `jllama_server_set_worker_argv()`, `jllama_server_set_worker_command()` | the embedded llama-server (`NativeServer`): the full upstream server from an argv, WebUI included, or the HTTP frontend attached to a loaded model; what its worker returned (llama-server's exit code, -1 while it runs); where it listens (a JSON array of `http://<host>:<port>` / `unix://<path>`, with the port the system picked for `--port 0`); router mode's worker command. Not on Android (server.cpp does not build there) |
| `jllama_rpc_server_serve()`, `jllama_rpc_server_stop()`, `jllama_rpc_server_listening()`, `jllama_rpc_server_port()`, `jllama_rpc_server_devices()`, `jllama_strings_free()` | the RPC server (`RpcServer`): this process's devices served to llama.cpp RPC clients, one per process; `jllama_rpc_server_port()` names the port it listens on, the one the system picked for a port of 0 |
| `jllama_tts_load()`, `jllama_tts_synthesize()`, `jllama_tts_synthesize_voice()`, `jllama_tts_synthesize_temperature()`, `jllama_tts_options_init()` (a static inline over `jllama_tts_options_init_size()`, which writes no more than the caller's struct holds), `jllama_tts_synthesize_options()`, `jllama_tts_supports_speaker_reference()`, `jllama_tts_voices()`, `jllama_tts_free()`, `jllama_bytes_free()` | text to speech (`TextToSpeech`): a speech backbone and its mmproj (Qwen3-TTS, Pocket TTS, Chatterbox, ZONOS3, LFM3-Audio, ...), a WAV per call at the pipeline's own rate (24 kHz for most, 44.1 kHz for ZONOS3 and MiniMax Music 3, 48 kHz for VoxCPM2 and YuE2); every option of llama.cpp's `/tts` in a `jllama_tts_options` (top-p, repetition penalty, `speed` / `loudness` for a model with delivery control, ZONOS3, since b12453 the speaker reference's transcript for Fish Audio S2, and since b12459 `cfg_scale` / `flow_steps` for YuE2, which is stereo -- the WAV header then says two channels; `raw_prompt`, the text without the `tts` template); whether the pair clones a voice from a speaker reference (a pair that does not refuses one) |
| `jllama_finetune()` | fine-tuning (`LlamaTrainer`): one training run from its JSON configuration |

That is every native entry point of the Java API: `LlamaModel`, `LlamaQuantizer`, `NativeServer`,
`RpcServer`, `TextToSpeech` and `LlamaTrainer` are all shells over these functions.

And the `jllama_api.h` header ships in every natives directory, so a consumer of a natives jar
(or of `net.ladenthin.llama.lib.path`'s directory) has the declarations next to the library.

## Contract

- **Handle.** `jllama_model` is opaque. One handle may be used from several threads; `jllama_model_free`
  waits for the calls in flight on it and must not race a new call -- the caller owns the lifetime.
- **Strings.** Requests and responses are JSON text, the bodies llama.cpp's own HTTP server reads
  and writes (an OpenAI chat-completion request in, a `chat.completion` object out; for a stream,
  `chat.completion.chunk` objects). Strings the caller passes are read during the call only. Strings
  returned through an out-parameter are the caller's and go to `jllama_string_free`. Every string is
  UTF-8 in both directions -- text, JSON, the argv and file paths alike; a Windows host converts its
  UTF-16 names (`WideCharToMultiByte` with `CP_UTF8`), and the library opens files by their UTF-16
  form, except the few paths the README names as read in the ANSI code page.
- **Status.** Every call that can fail returns a `jllama_status` (the free functions, the version and
  the getters of plain values do not): `OK`, `ERROR` (server side), `INVALID_REQUEST`
  (the request's fault -- what the HTTP server answers with 400), `INVALID_ARGUMENT` (an argument
  the call cannot take whatever the model: a null handle or out-parameter, an argv without a program
  name, an unknown slot action, an RPC port outside 1..65535, a `struct_size` of no version of the
  header, a quantization target out of range), `INTERRUPTED` (the model is being stopped by
  `jllama_model_interrupt` or `jllama_model_free`: a wait in flight was cut short, or a call on the
  handle after the interrupt was refused before it began). On anything but `OK`,
  `jllama_last_error()` has the message. The JNI side maps `INVALID_REQUEST` to
  `InvalidRequestException` and the rest to `LlamaException`; `llama-ffm` maps `INVALID_ARGUMENT`
  to `IllegalArgumentException` as well.
- **One request, one answer.** A completion or chat request takes one prompt and asks for one
  choice: several prompts in one request (an array of strings or of token arrays) and `"n"` greater
  than 1 are `INVALID_REQUEST` on the blocking, raw and streamed paths. llama.cpp's HTTP server
  answers them with several choices from child tasks, which this engine does not create; answering
  with one would drop the rest silently. Send separate requests (several slots, `-np`, run them at
  once).
- **Logging.** `jllama_set_log_callback(cb, user_data)` is process-wide and routes *every* line
  (llama.cpp, ggml, the server's `srv`/`slot` lines) to `cb` instead of the console, on the logger's
  worker thread. `jllama_set_log_callback()` hands the lines queued before it to the previous
  callback and returns once that callback is called no more, so its `user_data` may be released
  afterwards (with `NULL` it is a synchronous drain); a line another thread logs meanwhile is kept and
  reaches the new callback. The verbosity threshold
  is process-wide and set by every load that succeeds (`-lv` on the argv, else 3); a load or server start
  that fails puts back the log as it found it (the threshold, `--log-disable`, `--log-jsonl`, the prefix and
  timestamps), as for Java.

## Example

```c
#include "jllama_api.h"
#include <stdio.h>

int main(void) {
    const char *argv[] = {"jllama", "-m", "model.gguf", "-c", "4096", "-ngl", "99"};
    jllama_model *model = NULL;
    if (jllama_model_load(7, argv, NULL, NULL, &model) != JLLAMA_STATUS_OK) {
        fprintf(stderr, "load failed: %s\n", jllama_last_error());
        return 1;
    }
    char *response = NULL;
    const char *request = "{\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}],\"max_tokens\":64}";
    if (jllama_chat_completions(model, request, &response) == JLLAMA_STATUS_OK) {
        puts(response); /* an OpenAI chat.completion object */
        jllama_string_free(response);
    } else {
        fprintf(stderr, "%s\n", jllama_last_error());
    }
    jllama_model_free(model);
    return 0;
}
```

Build it against the natives directory (a library jar unpacked, or `net.ladenthin.llama.lib.path`'s
directory; README "Natives outside Maven"):

```sh
cc -I<natives dir> example.c -L<natives dir> -ljllama -Wl,-rpath,<natives dir> -o example
```

On Windows the import library `jllama.lib` ships next to `jllama.dll` in the same directory (named
in `jllama-files.txt`, extracted and never loaded), so `cl example.c /I<natives dir> <natives
dir>\jllama.lib` links the entry points directly; `LoadLibrary` + `GetProcAddress` works as well.
Windows has no `-rpath`: `jllama.dll` imports `ggml-base.dll`, `ggml.dll`, `llama.dll` and `mtmd.dll`
from the natives directory, and Windows looks for a DLL's imports in the program's directory, the
system directories and `PATH` -- not in the directory of the DLL that imports them. So either put the
natives directory on `PATH` (or the program into it), or load the library with
`LoadLibraryExW(L"<natives dir>\\jllama.dll", NULL, LOAD_WITH_ALTERED_SEARCH_PATH)`, which searches the
imports next to it, or load the four by their full paths first, in that order -- what `LlamaLoader` does
through `jllama-extras.txt`. Otherwise a foreign llama.cpp on `PATH` can answer an import.

The library jars of Linux, Android and Windows are modular: the CPU variants, `ggml-rpc` and every GPU
module lie as files next to `libjllama`. The first C API call that needs a backend (`jllama_model_load`,
the quantizer, `jllama_imatrix`, `jllama_finetune`, `jllama_tts_load`, the RPC and embedded servers)
loads them from that directory, once per process; a program need not call
`ggml_backend_load_all_from_path()` itself (it may, before). Until 2026-11-19 only the JVM's
`JNI_OnLoad` did, and a C program found no backend.

One embedded server runs at a time: `jllama_server_start()` / `_attached()` while another server runs
is `JLLAMA_STATUS_ERROR`. The server sets the "C" numeric locale for the whole process, as
`llama-server` does; every other call sets it for its own thread only.
Streaming:

```c
int task = 0;
const char *request = "{\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}],\"stream\":true}";
if (jllama_chat_completions_stream_request(model, request, &task) == JLLAMA_STATUS_OK) {
    bool stop = false;
    while (!stop) {
        char *envelope = NULL; /* {"data": [<chunk>, ...], "stop": <bool>} */
        if (jllama_chat_completions_stream_receive(model, task, &envelope, &stop) != JLLAMA_STATUS_OK) {
            fprintf(stderr, "%s\n", jllama_last_error());
            jllama_task_release(model, task); /* a task not received to its end is released by hand */
            break;
        }
        puts(envelope);
        jllama_string_free(envelope);
    }
}
```

## How it is held

- `src/test/cpp/test_c_api.cpp` (gtest, `C++ Tests` on every desktop platform): a model is loaded
  from a tiny random llama-architecture GGUF the test writes itself (hermetic: no download, no
  network), a chat completion answered with a `chat.completion` object, a stream received to its
  stop and found released, the log sink fed with the server's lines and flushed synchronously, the
  status codes of a malformed body, a refused body, a missing model and null arguments pinned;
  then the model meta, raw and OpenAI completions, raw streaming (and the chat-template variant),
  the template, a tokenize/detokenize round trip, metrics, slot erase, the LoRA list, configure,
  the refusals of a model loaded without `--embedding`/`--reranking` and without FIM tokens, the
  grammar conversion, and a quantisation of the random model to Q8_0 that loads again; the
  embedded server started in router mode and stopped, the frontend attached to the random model
  and the model still answering after the server stopped, the RPC server serving the CPU over
  loopback and stopped, text to speech refusing missing models, and a fine-tuning run over the
  random F32 model that writes a GGUF.
- `src/test/cpp/test_rpc_comm.cpp`: protocol-v11 TCP clients drive the C API with CPU only,
  without a model. Ten subprocess scenarios hold loopback/network binding, stop with no peer,
  both incomplete peer capability handshakes, successful setup and reuse of the released ports,
  three ranks connecting in reverse order, a stop during the wait for a second peer, and the
  server's refusal of a request outside its tensor or of an element count that overflows.
  Test deadlines turn blocked shutdown into a failure without leaving threads in the test runner.
- `src/test/c/test_c_abi.c` (the ctest `c_abi` of every modular build job): plain C11 linking the
  shipped `libjllama` and `libllama`; it compiles the header as C and resolves `jllama_api_version`
  and `jllama_build_info` through the library's exports, next to its layer-A checks.
- `.github/verify-native-deps.py` (`package`): `libjllama` exports `JNI_OnLoad`, `JNI_OnUnload`,
  `Java_*` and `jllama_*`, nothing else.
- The Java suite: every native method of the Java API calls these functions (no JNI file holds
  engine logic any more), so every model-backed Java test runs through the C API -- including
  the ones the random model cannot exercise here (embeddings, rerank, infill, a decision model,
  real speech, the router with workers), which CI runs against the real models.

## Implementation notes

`src/main/cpp/jllama_engine.{hpp,cpp}` is the implementation both shells share for the model: C++
over `server_context`, exceptions for errors (`jllama_invalid_request` for the request's fault,
`jllama_interrupted` for a wait cut by a free, `std::runtime_error` otherwise), no JNI in it. The
embedded server has its own engine (`native_server_engine.{hpp,cpp}`), as the RPC support
(`rpc_support.hpp`), text to speech (`tts_engine.{h,cpp}`) and the trainer (`train_engine.{h,cpp}`)
already had; `jllama_api.cpp` is the one C shell over all of them.
`jllama_api.cpp` turns that into status codes, a thread-local error string and malloc'd strings, and
runs every call inside the user-reference guard (`jllama_context.hpp`) so `jllama_model_free` can
wait for the calls in flight -- the same protocol `LlamaModel.close()` relies on. The inference loop
is a plain thread: it attaches to nothing, so the same loop serves a C caller without a JVM.
