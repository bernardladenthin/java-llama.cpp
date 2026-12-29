<!--
SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>

SPDX-License-Identifier: MIT
-->

# Dropped llama.cpp patches

The local patches under `llama/patches/` that were retired because upstream fixed the defect
themselves. Moved here from `CLAUDE.md`, which lists only the patches still carried. Each note
records why the patch went and what guard, if any, stays behind -- read the matching note before
reintroducing a patch for the same defect.

**`0018` was dropped at the b13800 bump.** Upstream [#34909](https://github.com/ggml-org/llama.cpp/pull/34909) frees
the AMX weight buffer with `ggml_aligned_free(buffer->context, buffer->size)`, the line of the patch. On Windows it was
allocated with `_aligned_malloc()` and freed with `free()`, which corrupted the heap and ended the process
(`STATUS_HEAP_CORRUPTION`) when a model was unloaded on a CPU with AMX -- measured on a rented Granite Rapids machine:
the `sapphirerapids` module 6 of 6 runs, every other module none, and none of twelve with the patch. The guard stays:
`llama/cmake/check-aligned-free-pairing.cmake` fails the configure on every platform when a ggml source allocates with
`ggml_aligned_malloc` and does not free with `ggml_aligned_free`, since no machine without AMX can show it.

**`0082` was dropped at the b13269 bump** (the first number that carries the check is b13234). Upstream
[#29286](https://github.com/ggml-org/llama.cpp/pull/29286) checks every target layer an EAGLE-3 or DFlash draft
names, and the draft's encoder width, in `llama_context`'s constructor, before the speculative state is built, so
the patch's checks in `common/speculative.cpp` could no longer be reached. The behaviour changed with it: a draft
built for another target fails the load naming the layer ("eagle3 target layer id 6 is out of range [0, 3]")
where the patch let the model run without it. The patch's two guards were rewritten to that contract
(`CApiEagle3.ADraftForATargetOfMoreLayersFailsTheLoadByItsReason`,
`CApiInkling2.ADFlashDraftForATargetOfMoreLayersFailsTheLoadByItsReason`); with upstream's check reverted the
process ends at the abort the patch was written for.

**`0061` was dropped at the b13206 bump.** llama.cpp replaced stb_image with Wuffs for mtmd's images
([#34268](https://github.com/ggml-org/llama.cpp/pull/34268)) and deleted `vendor/stb/stb_image.h`, the file the
patch changed (the unsigned height check of stb_image 2.34 that refused every top-down BMP). Wuffs' BMP decoder
reads a negative height as rows stored from the top: `CApiVision.ATopDownBmpIsTheSamePictureAsABottomUpOne`, the
patch's guard, passes unchanged without it. The same bump brought `0110`: Wuffs leaves the pixels of a JPEG frame
without a scan unwritten, which stb_image had refused.

**`0062` and `0086` were dropped on 2026-12-07, replaced by `0094`.** Both changed the server's CLI task
path, `tokenize_cli_input()`, through which the engine handed a request's media to the inference thread:
`0062` carried the chat session in the task (`cli_session`), so that the worker tokenized a chat prompt
with media through `process_mtmd_chat_prompt()` and the request's own media marker (b13000, #33555), and
`0086` cleared `task.cli` with the fields, so that a task deferred for want of a slot was not tokenized
again into an empty prompt. `0094` gives `server_context` the method `tokenize_media_prompt()`, which the
engine calls on the requesting thread, as llama-server's routes tokenize media -- the worker no longer
decodes media (TODO MM3) and a chat task's message spans are found in its tokens (CT2). The engine posts no
CLI task any more, so neither patch has anything left to change. Their guards stay and pass through the new
path: `CApiVision.TheMarkerTypedIntoAChatMessageIsText`, `CApiVision.ARawCompletionWhoseMessagesCarryAnImageEvaluatesItsPatches`,
`CApiVisionTemplate.AChatPromptThatEndsWithItsMediaIsRefusedAndTheModelGoesOn`, the chat cases with media of
`CApiAudio`, and `CApiVisionDeferred.AMultimodalRequestThatWaitsForTheSlotIsEvaluatedWhole` (the deferred
task carries its tokens from the start). Reintroduce neither for an engine that sends media through the
CLI fields again -- send them through `tokenize_media_prompt()` instead.

**`0043` was dropped at the b12818 bump.** llama.cpp loads the weight scales of every architecture in
one generic pass (`<matrix>.scale`, `<matrix>.input_scale`), and until b12818 it loaded one only next to a
weight it had. Without `--spec-type draft-mtp` the weights of an MTP block are created with `TENSOR_SKIP`
(null), so their scales were loaded by nobody and counted as tensors of the file nobody loaded: a model of
the 18 architectures that skip an MTP block that does not draft (17 through `nextn_flags`, xing4-0 in its
own loader) whose block carries scales failed to load ("wrong number of tensors; expected 62, got 57" for
the generator's HY-V3). The patch made the loader skip a skipped weight's scales with it and count a
skipped tensor once. Upstream [#28898](https://github.com/ggml-org/llama.cpp/pull/28898) ("ggml: support
quant scales for fp8 and nvfp4", `a38695013`, b12818) rewrote the scale pass as a map of scale tensors next
to their weights and creates each scale with `TENSOR_NOT_REQUIRED | (flags & (TENSOR_SKIP |
TENSOR_DUPLICATED))` -- the skip of the weight passes to its scales -- and no longer reads a scale whose
weight is null and not skipped. The patch no longer applied there (its hunks were in the code that commit
replaced), so the applier fired; the drop-check of its row (the skip branch of `create_tensor` and the
generic scale pass) reads `scale_flags` in `src/llama-model.cpp` (line 2523 at b12818). **Guard that stays:**
`CApiWeightScales.AScaledModelWithAnMtpBlockLoadsWithoutMtpDrafting` (the scaled and the folded HY-V3 answer
the same without MTP drafting) and `AnMtpBlockDraftsWithTheScaleOfItsProjection`, both green against
upstream's version unchanged. The same commit makes a scale **required** for a type that cannot be computed
without one (FP8 E4M3 and NVFP4, `ggml_need_scale`): such a weight without its `<matrix>.scale` fails the
load ("requires a weight scale ... re-convert the model"), held by `CApiFp8Weights`.

**`0047` was dropped at the b12677 bump**, eight numbers after it came in. b12669 (#15550, the quantizer to a
target) declared `constexpr float eps_eig = EPSILON;` inside a `[&]` lambda of `target_bpw_type()`, with
`EPSILON` a `constexpr` *automatic* local of the enclosing function; MSVC 14.52 refused reading it in a
constant expression there (`C2131`), so `build-windows-x86_64-msvc` failed (run 45233019300), and the patch
made `eps_eig` a plain `const`. Upstream [#32902](https://github.com/ggml-org/llama.cpp/pull/32902)
("quantize : make local const static for MSVC", `38b9cad71`, b12677) fixed the cause instead: `EPSILON` and
the other constants of that function are `static constexpr` now, a variable with static storage, which a
lambda reads without a capture. The line the patch changed is still there, so **the applier would not have
fired** -- the patch still applied cleanly -- and the drop-check its row named (a hit of `constexpr float
eps_eig` with `EPSILON` as its initializer meant "still needed") read the wrong line: the defect was in how
`EPSILON` was declared, not in `eps_eig`. Read at b12677: `grep -n "static constexpr double EPSILON"
src/llama-quant.cpp` is a hit (line 912). **Guard that stays:** the MSVC build itself
(`build-windows-x86_64-msvc`, release-gating), the only compiler that refused the old form; none of the
others can tell the two apart.

**`0001` was dropped at the b12014 bump.** Upstream [#31417](https://github.com/ggml-org/llama.cpp/pull/31417)
("common : drop the Windows argv reconstruction", `aa588a346`, 2026-10-30, "Fixes #26416" -- the issue this
project filed) deleted the 61 lines of `common/arg.cpp` that re-derived `argv` from `GetCommandLineW` and
adopted it whenever the element counts matched; since #31329 (b12010) every Windows executable of llama.cpp
embeds an app manifest that makes its `argv` UTF-8, so the standalone tools no longer need the recovery, and
`common_params_parse` parses exactly the argv it is given on every platform -- direction (1) of the two the
issue offered, without the `common_params_parse_main()` wrapper the patch added for the tools. **Here the
applier fired** (the patch's `common/arg.cpp` hunk has nothing left to change, and its call-site flips in the tools name a
function upstream does not have). The drop-check, read rather than counted: `git show b12014:common/arg.cpp |
grep -n GetCommandLineW` prints nothing, and the only `_WIN32` block left in the file (line 712) is unrelated
to parsing; at b12013 the count-guarded `argv = utf8.ptrs.data()` was still there. `0006` lost its
forwarded-argv hunk at the same bump (its embedded mode chose `common_params_parse` over
`common_params_parse_main`, which no longer exists). **Guard that stays:** the model-backed Windows Java
jobs load every model through an argv built in the JVM (`java.exe`'s own command line has another length
and other content), which is what failed when the substitution struck; no C++ guard existed for the patch,
since its regression case lived in upstream's `tests/test-arg-parser.cpp`, which a FetchContent subproject
never compiles. A manifest is a property of an *executable*: `libjllama` inside `java.exe` gets none and
needs none, because the JNI layer hands over UTF-8 bytes it converted itself.

**`0019` was dropped at the b11761 bump** (the first number that carries the fix is b11761). Upstream merged
this project's own [ggml-org/llama.cpp#30505](https://github.com/ggml-org/llama.cpp/pull/30505) (commit
[`119f68d7d`](https://github.com/ggml-org/llama.cpp/commit/119f68d7d441d66bdf8ebd117ca0deee2119fbcc),
"ggml-cpu : select the NEON fp32->fp16 conversion", 2026-10-20, first tagged at **b11761**) -- the change the
patch carried: the `__ARM_NEON` branch of `ggml/src/ggml-cpu/simd-mappings.h` selects `GGML_CPU_FP32_TO_FP16` as
`GGML_CPU_COMPUTE_FP32_TO_FP16` (one `fcvt` instead of the portable bit manipulation: 2.45x-13.3x on five ARM
core types, bit-exact over all 2^32 inputs, [`docs/benchmarks/arm-fp16-conversion.md`](../benchmarks/arm-fp16-conversion.md)),
plus the `#error` pair that refuses a branch defining a `GGML_CPU_COMPUTE_*` macro without selecting it, with the
`&& !defined(__F16C__)` carve-out for the exception #30343 documents. The merged commit carries the submitted code
lines; the maintainers shortened the three comments, which is why the drop-check, and not a byte comparison, was
the right test. **Here the applier fired**: the patch's `+` lines are in the tree, so its one hunk "does not
apply" at b11761 -- the drop-check's one printed line (`git show b11761:ggml/src/ggml-cpu/simd-mappings.h | sed -n
'/^#if defined(__ARM_NEON)/,/^#elif/p' | grep -n GGML_CPU_FP32_TO_FP16` prints line 37; at b11760 it printed
nothing). Dropped, not refreshed, as its row said.

**No guard stayed behind, and none was needed.** The patch added no callable: it changed a preprocessor
selection, and the `#error` guard it introduced is upstream's own now, so a branch that defines a COMPUTE macro
without selecting it fails to compile in upstream's tree. What stays is the measurement record (the benchmark
page, with the merge noted at its head) and the TODO entry; the `0019` row of `CLAUDE.md`'s patch table went.

**`0016` was dropped at the b11760 bump** (the first number that carries the architecture is b11709). Upstream
merged [ggml-org/llama.cpp#30673](https://github.com/ggml-org/llama.cpp/pull/30673) (commit
[`62318cd57`](https://github.com/ggml-org/llama.cpp/commit/62318cd57dc63900ecb153272c0b10f78550855d),
"model : add Kolibri-1 (Aleph-Alpha) support", 2026-10-17, first tagged at **b11709**; b11765, #30865, then
dropped two redundant precision overrides from its router): `src/models/kolibri1.cpp`, the `kolibri1` arch, its
NEOX rope entry, a converter (`conversion/kolibri1.py` over `AfmoeModel`, registering the 128k vocabulary as the
`qwen2` pre-tokenizer by hash) and a `test-llama-archs` row. It is the architecture the patch had: GQA with
QK-RMSNorm, sliding-window layers with NEOX RoPE between full-attention layers without positional encoding,
sandwich norms, one ungated shared expert, and the router that selects on `logits + expert_bias` and weights by
the unbiased sigmoid (`ggml_argsort_top_k` over the biased logits, handed to `build_moe_ffn` as the selection).
**Here the applier fired on a collision, not on shifted context:** the patch creates `src/models/kolibri1.cpp`,
and `git apply` refuses a new-file hunk for a path that exists ("already exists in working directory") -- a patch
that cannot be refreshed, only dropped. Upstream is not a copy of the patch; it was written from the same
reference and the same community ports.

**What upstream does not load, recorded so the decision is visible:** its loader reads `expert_gating_func`,
`expert_weights_norm`, `expert_shared_count`, `expert_shared_feed_forward_length` and
`attention.sliding_window_pattern` as **required** keys, requires `output.weight`, and knows no pre-tokenizer
`kolibri1` (`llama-vocab.cpp` throws `unknown pre-tokenizer type`). The patch took all of that loosely because the
two community converters disagreed -- gating 2 (AFMoE-based, Eliasfpv28) against 5 (Qwen3-MoE-based,
Hob-forge / mjwsolo/localcode#101), `qwen2` against `kolibri1`, an explicit against a tied output, the norm key
present or absent. So the GGUFs of the Qwen3-MoE-based port **do not load** from b11709 on, and those of the
AFMoE-based port load only if they carry every required key, which this sandbox cannot check (no model
download). **The answer is reconversion** with upstream's `convert_hf_to_gguf.py` at b11709 or later, not a
compatibility patch: `0016` was a temporary carry until upstream registered the architecture (its own row said
so), a shim for pre-release community metadata would be a patch forever, and upstream's converter is the format
of record now. README ("Kolibri-1") says so to consumers.

**The runnable guard stays, re-pointed at upstream's code:** `test_kolibri1.cpp` keeps the numerical comparison
against Aleph Alpha's reference -- one batch and token by token through the iSWA cache, in upstream's converter
format, with `norm_topk_prob` off and on -- and the DeepSeek-router control. The two format rows of the dropped
dialects went: `Qwen3MoeDialectWithTiedOutputMatchesTheReference` (gating 5, pre `kolibri1`, tied output: three
things upstream refuses) and `AnotherGatingFunctionIsRejected`, which assumed a rejection upstream does not make
(it passes an unknown value on to `build_moe_ffn`, where gating 1 is softmax). 5 -> 3 tests. Verified against
upstream's implementation at b11799, the end of this bump series: the three remaining tests green on the first
run, no tolerance changed. `REUSE.toml`'s `MIT AND Apache-2.0` annotation for the patch file went with it
(Eliasfpv28's Apache-2.0 additions are no longer in the tree). **GPU backends remain unverified for the model**,
as they were with the patch.

**`0012` was dropped at the b11632 bump** (the first number that carries the fix is b11626). Upstream merged
[ggml-org/llama.cpp#29677](https://github.com/ggml-org/llama.cpp/pull/29677) (commit
[`df18bee11`](https://github.com/ggml-org/llama.cpp/commit/df18bee11e96557b07aa7b12db0976f3c7ac9165),
"model: split layers evenly when no device reports free memory", 2026-10-14, first tagged at
**b11626**): one line in `llama_model_base::load_tensors()`,
`splits[i] = split_sum != 0.0f ? splits[i] / split_sum : float(i + 1) / n_devices();` -- the same
even-split fallback `0012` carried in `llama_model_splits_normalize()`, for the same two triggers (a
device reporting zero free memory, the over-committed Metal case of b10797, and a `--tensor-split`
that cancels out, `-ts 1,-1`, on any backend). **Here the applier did fire**, unlike for `0010`: the
fixed line sits inside the block `0012` lifted out of `load_tensors()`, so the patch stopped applying
at exactly the commit that made it redundant. Dropped, not refreshed.

**What went with it, deliberately:** the `LLAMA_LOG_WARN` naming the cause (upstream splits evenly
without a word), the bounds check in `llama_model_splits_select_device()` whose message named the
layer, the device index and the split points (upstream keeps `devices.at()`, so a malformed split
still reads as libc++'s bare `"vector"`), and the never-compiled upstream `tests/test-model-split.cpp`.
None of that is worth a patch on its own. One input upstream's line does **not** cover, for the
record: a NaN weight (`-ts nan,1` -- `std::stof` accepts it, and `NaN != 0.0f` is true) still produces
NaN split points and the bare `"vector"`. If that ever matters it is a separate upstream issue.

**The runnable guard went with the patch, and no guard replaced it -- the one drop note in this file
that says so.** `src/test/cpp/test_model_split.cpp` drove `llama_model_splits_normalize` and
`llama_model_splits_select_device`, two free functions that existed only through the patch, so it
could not link without it; and the fixed line is inside a member function with no seam, so there is
nothing upstream to point a unit test at. The end-to-end route (`llama_model_load` with two GPU-type
devices and `-ts 1,-1`) was examined and is not reachable from `jllama_test` on a GPU-less runner: it
needs **two** devices of type GPU, and the only in-process source of one is the RPC backend, whose
server state is global (`0015`'s `g_rpc_server_*`), so a second loopback server cannot coexist with
the first. What remains possible is a CI smoke on the `linux-x86-64` row -- two `RpcServer` JVMs and
a third load with `--tensor-split 1,-1` -- one platform, one row, and not taken: the fix is one line
of upstream's that every GPU build now exercises on every load, and the macOS Java test jobs, where
the defect was found, run it on Metal every time. Should the line regress, that is where it shows,
as it did at b10797.

**`0010` was dropped at the b11080 bump.** Upstream merged
[ggml-org/llama.cpp#28518](https://github.com/ggml-org/llama.cpp/pull/28518)
("json: Fixed json enum handling", first tagged at **b11080**), which fixes the defect at its
root instead of at the emit site: `common_json_value` gains an `std::is_enum`-gated constructor
that delegates to `std::underlying_type`, and `common_json_is_value` now accepts enums. So an
unscoped enum no longer binds to `common_json_value(bool)` anywhere, and the one-line `(int)`
cast `0010` added to upstream's `get_res_model_info()` became a **redundant carry**.

**This is the drop-check firing, and it is the case that makes the check worth running by hand.**
`0010` still applied cleanly at b11080 — upstream never touched the emit site — so the fail-loud
applier said nothing, exactly as `CLAUDE.md` warned it could not ("the applier detects 'does not
apply', never 'upstream already fixed this'"). The standing check is phrased as *"did upstream
cast the value themselves?"*; the honest reading is *"is the defect still there?"*, and it was
not. Dropped, not refreshed, per the `0009`/`0011`/`0013` precedent.

**The runnable guard stays, re-pointed** (the `0011` precedent again): the `CommonJsonEnumTrap`
pair in `src/test/cpp/test_json_helpers.cpp` is now the `CommonJsonEnum` trio, and it pins
upstream's contract — an **uncast** enum serialises as its numeric value, an explicit
`static_cast<int>` is equivalent, and a real `bool` is still a boolean (the new constructor sits
next to `common_json_value(bool)`, so that one is worth pinning too). A future bump that loses
the enum constructor reds `C++ Tests` on every platform, and the response is to reinstate both
the cast and the patch. `jllama.cpp` keeps the explicit casts at its own two `"vocab_type"`
sites: they are correct either way and survive such a revert.

`.github/verify-patches-applied.sh` lost its third check with the patch — `0010` was the only
patch with no runnable guard, which is what that check existed for. The script keeps its two
generic assertions (every patch on disk is in the stamp; the patched tree is dirty), so it still
catches an applier that never ran or a tree reverted after the fact.

**`0011` was dropped at the b11069 bump.** Upstream merged
[ggml-org/llama.cpp#29161](https://github.com/ggml-org/llama.cpp/pull/29161)
("common/peg : handle invalid utf-8 sequences in the AST", commit `3d82ef62d`, first tagged at
**b11063**) — an independent and broader fix for the same defect; the patch itself had never been
filed upstream. Where `0011` made the until-parser's `INVALID` branch honour `ctx.is_lenient()` by
returning what was scanned *before* the bad byte (so the text after it was lost), upstream now
**consumes** every undecodable run, in strict mode too, records its `{pos, len}` on the AST node
(`common_peg_invalid_utf8`, carried up through `common_peg_parse_result`), and
`common_chat_peg_mapper` emits `node.sanitized_text()`, which substitutes exactly one U+FFFD per run
(the Unicode "maximal subpart" rule: `\xE4\xB8` followed by `c` is one run, `\xFF\xFE` is two).
`common/unicode.cpp` now reports the valid-prefix length in `bytes_consumed` for `INVALID` /
`INCOMPLETE` results to make that possible. The lenient incomplete-at-end-of-input branch (withhold
the trailing bytes, more may arrive on a stream) is unchanged. The applier failed loud with "does not
apply" at `common/peg-parser.cpp:680` exactly as designed — the `INVALID` branch it patched no longer
exists. Dropped, not refreshed, per the `0009`/`0013` precedent. **The runnable guard stays,
re-pointed:** the `ContentOnlyParseUtf8` tests in `src/test/cpp/test_utils.cpp` now pin upstream's
replacement contract (invalid byte → U+FFFD with the text after it kept; a trailing incomplete
sequence still withheld), so a future upstream revert to `FAIL`, or a change to the replacement rule,
still reds `C++ Tests` on every platform. The strict-mode `FAIL` on invalid UTF-8 that `0011`
deliberately preserved is gone upstream as well — `tests/peg-parser/test-unicode.cpp`'s
`malformed UTF-8` block now asserts `SUCCESS` plus the sanitized text. **Behavioural note for
consumers:** a completion containing a stray byte now returns the *full* text with U+FFFD in place of
the byte, where the patched builds returned the text up to the byte.

**`0013` was dropped at the b10948 bump.** Upstream merged this project's own PR
[ggml-org/llama.cpp#28775](https://github.com/ggml-org/llama.cpp/pull/28775)
("ggml-cpu(s390x): guard VXE-only repack helpers", commit `6978052`, first tagged at **b10948**):
`ggml/src/ggml-cpu/arch/s390/repack.cpp` now wraps `vxe_dot_acc` / `vxe_splat_granule` / `vxe_fold`
in the same `#if defined(__VXE__) || defined(__VXE2__)` guard the patch added — byte-identical apart
from the trailing `// __VXE__ || __VXE2__` comment the patch put on the `#endif`. So the non-VXE
s390x compile break the patch fixed (three `does not name a type` errors before any skipped code is
reached) no longer exists upstream, and the applier failed loud with "does not apply cleanly" at
configure time exactly as designed — the guard it wants to add is already there. Dropped, not
refreshed, per the `0009` precedent.

**The s390x configuration this leaves in place is still ours to know, because it is what made the
patch necessary and it did not change.** `ggml/CMakeLists.txt` declares
`option(GGML_VXE "ggml: enable vxe" ${GGML_NATIVE})`, so the `build-linux-s390x` job's
`-DGGML_NATIVE=OFF` (correct for a cross-build — an x86 host must not bake `-march=native` into an
s390x artifact) silently switches VXE off too: no `-mvx -mzvector`, `__VEC__` undefined, and
`ggml-cpu-impl.h`'s `#if defined(__s390x__) && defined(__VEC__)` self-define of `__VXE__`/`__VXE2__`
never fires. The job therefore ships a **scalar** s390x binary, which is right for what it is (a
big-endian *correctness* gate for this project's own layer, not a performance target). **Do not
"fix" a future VXE-related compile error with `-DGGML_VXE=ON`** — measured, not assumed: that
self-define sets `__VXE__` *and* `__VXE2__` together while `-march` stays at the toolchain default
`arch11`, so a handful of errors becomes dozens of `'__builtin_s390_vec_*' matching variant requires
z14 or higher`. The only flag-side alternative is `-DGGML_VXE=ON` **plus** `-march=z15`, which
compiles but raises the artifact's hardware floor to z15 and makes the qemu `ctest` gate depend on
VXE2 emulation. If a comparable break resurfaces, re-check upstream's guard against this description
before reintroducing a local patch.

**`0009` was dropped at the b10280 bump.** Upstream merged
[sheredom/subprocess.h#104](https://github.com/sheredom/subprocess.h/pull/104) — the exact fix this
patch submitted — via [ggml-org/llama.cpp#26606](https://github.com/ggml-org/llama.cpp/pull/26606)
("vendor: apply patches for subprocess.h"): `vendor/sheredom/subprocess.h` at b10280 already defines
the `SUBPROCESS_HAVE_CWD` compile-time probe and the `ENOSYS` fallback our patch added, so the
old-glibc build break `0009` fixed no longer exists upstream. The applier's idempotent
`git apply --reverse --check` could **not** auto-skip this one (unlike a byte-identical carry): the
same PR also rewrote the neighboring Windows argv-quoting logic and added a `__NetBSD__` branch next
to the `process_cwd` guard, shifting the patch's second hunk's context, so it failed loud with "does
not apply cleanly" at configure time exactly as designed — confirming the patch needed to be dropped,
not refreshed. Also folded into that PR: a fix for `-std=c++20` unknown to GCC 8
([#105](https://github.com/sheredom/subprocess.h/pull/105)) and a `posix_spawn` exec-failure
reporting fix pre-glibc-2.24 ([#106](https://github.com/sheredom/subprocess.h/pull/106)) — neither
affects this project. If a regression surfaces on old-glibc builds (manylinux2014/manylinux_2_28),
re-check `vendor/sheredom/subprocess.h`'s `SUBPROCESS_HAVE_CWD` guard against this description before
reintroducing a local patch.

**`0005` was dropped at the b9981 bump.** Upstream's own `server-context.cpp` picked up an
equivalent — and broader — fix for the same checkpoint-starvation problem: `create_checkpoint`
now tracks `id_task` and evicts a stale checkpoint that sits within `checkpoint_min_step` of a
newer one (instead of our pre-creation duplicate-position check), and the `do_checkpoint` gate
now exempts **every** near-prompt-end checkpoint from the min-step spacing (`near_prompt_end`,
unconditionally) rather than only recurrent/hybrid (`ctx_tgt_seq_rm_type` `FULL`/`RS`) models as
our patch scoped it. The upstream version is a strict superset of what `0005` did, so it applies
cleanly with the patch removed and needs no replacement. If a regression in agentic multi-turn
prefill behavior shows up, re-check `tools/server/server-context.cpp`'s `create_checkpoint` /
`do_checkpoint` logic against this description before reintroducing a local patch.

**`0004` was dropped at the b9982 bump.** Upstream merged
[ggml-org/llama.cpp#23116](https://github.com/ggml-org/llama.cpp/pull/23116) verbatim: the
`b9981...b9982` diff carries the exact same `oaicompat_chat_params_parse` precedence change
(`reasoning_budget_tokens` > `thinking_budget_tokens` alias > server default, plus the per-request
`reasoning_budget_message` override) and the same two `tests/test-chat.cpp` regression cases
(`test_reasoning_budget_tokens_per_request` / `test_reasoning_budget_message_per_request`,
byte-identical body). No local patch needed — the tree already matches what `0004` used to add.
