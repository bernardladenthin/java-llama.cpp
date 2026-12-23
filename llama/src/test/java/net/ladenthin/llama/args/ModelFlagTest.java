// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.args;

import static org.junit.jupiter.api.Assertions.*;

import java.util.Arrays;
import java.util.Collection;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

public class ModelFlagTest {

    public static Collection<Object[]> data() {
        return Arrays.asList(new Object[][] {
            {ModelFlag.NO_CONTEXT_SHIFT, "--no-context-shift"},
            {ModelFlag.CONTEXT_SHIFT, "--context-shift"},
            {ModelFlag.SWA_FULL, "--swa-full"},
            {ModelFlag.NO_PERF, "--no-perf"},
            {ModelFlag.ESCAPE, "--escape"},
            {ModelFlag.NO_ESCAPE, "--no-escape"},
            {ModelFlag.SPECIAL, "--special"},
            {ModelFlag.NO_WARMUP, "--no-warmup"},
            {ModelFlag.SPM_INFILL, "--spm-infill"},
            {ModelFlag.IGNORE_EOS, "--ignore-eos"},
            {ModelFlag.NO_KV_OFFLOAD, "--no-kv-offload"},
            {ModelFlag.CONT_BATCHING, "--cont-batching"},
            {ModelFlag.NO_CONT_BATCHING, "--no-cont-batching"},
            {ModelFlag.CHECK_TENSORS, "--check-tensors"},
            {ModelFlag.EMBEDDING, "--embedding"},
            {ModelFlag.RERANKING, "--reranking"},
            {ModelFlag.LORA_INIT_WITHOUT_APPLY, "--lora-init-without-apply"},
            {ModelFlag.LOG_DISABLE, "--log-disable"},
            {ModelFlag.VERBOSE, "--verbose"},
            {ModelFlag.LOG_PREFIX, "--log-prefix"},
            {ModelFlag.LOG_TIMESTAMPS, "--log-timestamps"},
            {ModelFlag.NO_LOG_PREFIX, "--no-log-prefix"},
            {ModelFlag.NO_LOG_TIMESTAMPS, "--no-log-timestamps"},
            {ModelFlag.JINJA, "--jinja"},
            {ModelFlag.REASONING_PRESERVE, "--reasoning-preserve"},
            {ModelFlag.NO_REASONING_PRESERVE, "--no-reasoning-preserve"},
            {ModelFlag.SKIP_CHAT_PARSING, "--skip-chat-parsing"},
            {ModelFlag.NO_PREFILL_ASSISTANT, "--no-prefill-assistant"},
            {ModelFlag.NO_CHAT_INPUT_SPECIAL, "--no-chat-input-special"},
            {ModelFlag.VOCAB_ONLY, "--vocab-only"},
            {ModelFlag.KV_UNIFIED, "--kv-unified"},
            {ModelFlag.NO_KV_UNIFIED, "--no-kv-unified"},
            {ModelFlag.KV_UNIFIED_PREEMPT, "--kv-unified-preempt"},
            {ModelFlag.NO_KV_UNIFIED_PREEMPT, "--no-kv-unified-preempt"},
            {ModelFlag.CLEAR_IDLE, "--cache-idle-slots"},
            {ModelFlag.NO_CLEAR_IDLE, "--no-cache-idle-slots"},
            {ModelFlag.MMPROJ_AUTO, "--mmproj-auto"},
            {ModelFlag.NO_MMPROJ_AUTO, "--no-mmproj-auto"},
            {ModelFlag.MMPROJ_OFFLOAD, "--mmproj-offload"},
            {ModelFlag.NO_MMPROJ_OFFLOAD, "--no-mmproj-offload"},
            {ModelFlag.MEDIA_ALLOW_PRIVATE_URLS, "--media-allow-private-urls"},
            {ModelFlag.ALLOW_UNAUTHENTICATED_TOOLS, "--allow-unauthenticated-tools"},
            {ModelFlag.UI_AGENT, "--ui-agent"},
            {ModelFlag.OFFLINE, "--offline"},
            {ModelFlag.METRICS, "--metrics"},
            {ModelFlag.PROPS, "--props"},
            {ModelFlag.SLOTS, "--slots"},
            {ModelFlag.NO_SLOTS, "--no-slots"},
            {ModelFlag.SPEC_DRAFT_BACKEND_SAMPLING, "--spec-draft-backend-sampling"},
            {ModelFlag.NO_SPEC_DRAFT_BACKEND_SAMPLING, "--no-spec-draft-backend-sampling"},
            {ModelFlag.CPU_MOE, "--cpu-moe"},
            {ModelFlag.MOE_CACHE_FIT, "--moe-cache-fit"},
            {ModelFlag.SPEC_DRAFT_CPU_MOE, "--spec-draft-cpu-moe"},
            {ModelFlag.NO_HOST, "--no-host"},
            {ModelFlag.REPACK, "--repack"},
            {ModelFlag.NO_REPACK, "--no-repack"},
            {ModelFlag.OP_OFFLOAD, "--op-offload"},
            {ModelFlag.NO_OP_OFFLOAD, "--no-op-offload"},
            {ModelFlag.BACKEND_SAMPLING, "--backend-sampling"},
        });
    }

    @ParameterizedTest(name = "{0} -> {1}")
    @MethodSource("data")
    public void testGetCliFlag(ModelFlag flag, String expectedCliFlag) {
        assertEquals(expectedCliFlag, flag.getCliFlag());
    }

    // ------------------------------------------------------------------
    // Structural invariants
    // ------------------------------------------------------------------

    @Test
    public void testEnumCount() {
        // 40, after four removals, all for the same reason: llama.cpp's server arg parser rejects an
        // option it does not register, so a stale constant does not merely have no effect -- it makes
        // every setFlag caller's model unloadable.
        //   FLASH_ATTN     -- --flash-attn stopped being valueless at b10273 (on|off|auto is
        //                     mandatory), so emitting the key alone consumed the next argv token.
        //                     Use ModelParameters#setFlashAttn.
        //   MLOCK, NO_MMAP -- deprecated at b10092, deleted at b10878.
        //                     Use ModelParameters#setLoadMode.
        //   DUMP_KV_CACHE  -- removed upstream with no replacement.
        // NO_LOG_PREFIX / NO_LOG_TIMESTAMPS (2026-12-06, the opposites of LOG_PREFIX / LOG_TIMESTAMPS); the
        // last four added: REASONING_PRESERVE / NO_REASONING_PRESERVE, SKIP_CHAT_PARSING and NO_PREFILL_ASSISTANT
        // (2026-12-07, TODO AB4); then CPU_MOE, SPEC_DRAFT_CPU_MOE, NO_HOST, REPACK / NO_REPACK, OP_OFFLOAD /
        // NO_OP_OFFLOAD and BACKEND_SAMPLING (2026-12-07, TODO AB5); NO_CHAT_INPUT_SPECIAL (llama.cpp b13229);
        // KV_UNIFIED_PREEMPT / NO_KV_UNIFIED_PREEMPT (b13482) and MOE_CACHE_FIT (b13435).
        // src/test/cpp/test_model_flags.cpp enforces this against the real option table.
        assertEquals(59, ModelFlag.values().length);
    }

    @ParameterizedTest(name = "{0} -> {1}")
    @MethodSource("data")
    public void testCliFlagStartsWithDoubleDash(ModelFlag flag, String expectedCliFlag) {
        assertTrue(flag.getCliFlag().startsWith("--"), "Flag " + flag + " must start with --");
    }

    @ParameterizedTest(name = "{0} -> {1}")
    @MethodSource("data")
    public void testCliFlagNonEmpty(ModelFlag flag, String expectedCliFlag) {
        assertFalse(flag.getCliFlag().isEmpty(), "Flag " + flag + " has empty CLI string");
    }
}
