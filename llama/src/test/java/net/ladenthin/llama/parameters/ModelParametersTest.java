// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.parameters;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.arrayWithSize;
import static org.hamcrest.Matchers.containsString;
import static org.hamcrest.Matchers.hasItem;
import static org.hamcrest.Matchers.hasKey;
import static org.hamcrest.Matchers.is;
import static org.hamcrest.Matchers.not;
import static org.hamcrest.Matchers.sameInstance;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.Arrays;
import java.util.List;
import net.ladenthin.llama.ClaudeGenerated;
import net.ladenthin.llama.args.CacheType;
import net.ladenthin.llama.args.DraftSampling;
import net.ladenthin.llama.args.GpuSplitMode;
import net.ladenthin.llama.args.LazyMode;
import net.ladenthin.llama.args.MiroStat;
import net.ladenthin.llama.args.ModelFlag;
import net.ladenthin.llama.args.ModelOption;
import net.ladenthin.llama.args.NumaStrategy;
import net.ladenthin.llama.args.PoolingType;
import net.ladenthin.llama.args.Reasoning;
import net.ladenthin.llama.args.RopeScalingType;
import net.ladenthin.llama.args.Sampler;
import net.ladenthin.llama.args.SpecType;
import org.junit.jupiter.api.Test;

@ClaudeGenerated(
        purpose = "Verify ModelParameters input validation (priority 0-3, repeatLastN/dryPenaltyLastN >= -1), "
                + "correct CLI argument formatting for enum-based setters (PoolingType, RopeScalingType, "
                + "CacheType, GpuSplitMode, NumaStrategy, MiroStat) and composite-value setters "
                + "(loraScaled, controlVectorScaled, controlVectorLayerRange), semicolon-separated "
                + "lowercase sampler list, isUnset key-presence check, and the CliParameters base "
                + "behaviour: toString omits 'null' for flag-only entries, toArray always prepends an "
                + "empty argv[0] string and omits values for null-valued flags.")
public class ModelParametersTest {

    // -------------------------------------------------------------------------
    // setPriority — validation (-1 to 3)
    // -------------------------------------------------------------------------

    @Test
    public void testSetPriorityValid0() {
        ModelParameters p = new ModelParameters().setPriority(0);
        assertThat(p.parameters.get("--prio"), is("0"));
    }

    @Test
    public void testSetPriorityValid3() {
        ModelParameters p = new ModelParameters().setPriority(3);
        assertThat(p.parameters.get("--prio"), is("3"));
    }

    @Test
    public void testSetPriorityLowIsUpstreamsMinusOne() {
        // upstream's --prio takes low(-1) since GGML_SCHED_PRIO_LOW; --prio-batch does not
        ModelParameters p = new ModelParameters().setPriority(-1);
        assertThat(p.parameters.get("--prio"), is("-1"));
    }

    @Test
    public void testSetPriorityBelowLow() {
        assertThrows(IllegalArgumentException.class, () -> new ModelParameters().setPriority(-2));
    }

    @Test
    public void testSetPriorityTooHigh() {
        assertThrows(IllegalArgumentException.class, () -> new ModelParameters().setPriority(4));
    }

    // -------------------------------------------------------------------------
    // setPriorityBatch — validation (0-3 only)
    // -------------------------------------------------------------------------

    @Test
    public void testSetPriorityBatchValid1() {
        ModelParameters p = new ModelParameters().setPriorityBatch(1);
        assertThat(p.parameters.get("--prio-batch"), is("1"));
    }

    @Test
    public void testSetPriorityBatchNegative() {
        assertThrows(IllegalArgumentException.class, () -> new ModelParameters().setPriorityBatch(-1));
    }

    @Test
    public void testSetPriorityBatchTooHigh() {
        assertThrows(IllegalArgumentException.class, () -> new ModelParameters().setPriorityBatch(4));
    }

    // -------------------------------------------------------------------------
    // setCpuMoeLayers / setCpuFfnLayers — the CPU-offload pair. --n-cpu-ffn is new in llama.cpp
    // b10649; --n-cpu-moe has existed upstream since b6089 but was never exposed here until now.
    // -------------------------------------------------------------------------

    @Test
    public void testSetCpuMoeLayersRendersTheUpstreamFlag() {
        ModelParameters p = new ModelParameters().setCpuMoeLayers(12);
        assertThat(p.parameters.get("--n-cpu-moe"), is("12"));
    }

    @Test
    public void testSetCpuFfnLayersRendersTheUpstreamFlag() {
        ModelParameters p = new ModelParameters().setCpuFfnLayers(8);
        assertThat(p.parameters.get("--n-cpu-ffn"), is("8"));
    }

    @Test
    public void testCpuOffloadLayersAcceptZeroMeaningKeepEverythingOnTheGpu() {
        ModelParameters p = new ModelParameters().setCpuMoeLayers(0).setCpuFfnLayers(0);
        assertThat(p.parameters.get("--n-cpu-moe"), is("0"));
        assertThat(p.parameters.get("--n-cpu-ffn"), is("0"));
    }

    @Test
    public void testCpuOffloadLayersRejectNegative() {
        // Upstream throws invalid_argument on a negative value, which would surface as a model-load
        // failure with no indication of the cause; reject it here where the message can name it.
        assertThrows(IllegalArgumentException.class, () -> new ModelParameters().setCpuMoeLayers(-1));
        assertThrows(IllegalArgumentException.class, () -> new ModelParameters().setCpuFfnLayers(-1));
    }

    @Test
    public void testCpuOffloadLayersAreIndependentOfEachOther() {
        // They target different weight sets (MoE experts vs dense FFN) and write different flags, so
        // setting one must not disturb the other -- unlike the mmproj device/offload pair.
        ModelParameters p = new ModelParameters().setCpuMoeLayers(4).setCpuFfnLayers(9);
        assertThat(p.parameters.get("--n-cpu-moe"), is("4"));
        assertThat(p.parameters.get("--n-cpu-ffn"), is("9"));
    }

    // -------------------------------------------------------------------------
    // setRepeatLastN — validation (>= 0)
    // -------------------------------------------------------------------------

    @Test
    public void testSetRepeatLastNValidZero() {
        ModelParameters p = new ModelParameters().setRepeatLastN(0);
        assertThat(p.parameters.get("--repeat-last-n"), is("0"));
    }

    @Test
    public void testSetRepeatLastNRejectsMinusOne() {
        // llama.cpp b10273 dropped the -1 = ctx_size sentinel; common_params_parse now throws on a
        // negative value, so the model would fail to load. Reject it here where the message can say why.
        assertThrows(IllegalArgumentException.class, () -> new ModelParameters().setRepeatLastN(-1));
    }

    @Test
    public void testSetRepeatLastNValid64() {
        ModelParameters p = new ModelParameters().setRepeatLastN(64);
        assertThat(p.parameters.get("--repeat-last-n"), is("64"));
    }

    @Test
    public void testSetRepeatLastNTooLow() {
        assertThrows(IllegalArgumentException.class, () -> new ModelParameters().setRepeatLastN(-2));
    }

    // -------------------------------------------------------------------------
    // setDryPenaltyLastN — validation (>= 0 since llama.cpp b10273)
    // -------------------------------------------------------------------------

    @Test
    public void testSetDryPenaltyLastNRejectsMinusOne() {
        // Same b10273 change as setRepeatLastN: --dry-penalty-last-n -1 makes common_params_parse throw.
        assertThrows(IllegalArgumentException.class, () -> new ModelParameters().setDryPenaltyLastN(-1));
    }

    @Test
    public void testSetDryPenaltyLastNValidPositive() {
        ModelParameters p = new ModelParameters().setDryPenaltyLastN(256);
        assertThat(p.parameters.get("--dry-penalty-last-n"), is("256"));
    }

    @Test
    public void testSetDryPenaltyLastNValidZero() {
        ModelParameters p = new ModelParameters().setDryPenaltyLastN(0);
        assertThat(p.parameters.get("--dry-penalty-last-n"), is("0"));
    }

    @Test
    public void testSetDryPenaltyLastNTooLow() {
        assertThrows(IllegalArgumentException.class, () -> new ModelParameters().setDryPenaltyLastN(-2));
    }

    // -------------------------------------------------------------------------
    // setSamplers — semicolon-separated lowercase names
    // -------------------------------------------------------------------------

    @Test
    public void testSetSamplersSingle() {
        ModelParameters p = new ModelParameters().setSamplers(Sampler.TOP_K);
        assertThat(p.parameters.get("--samplers"), is("top_k"));
    }

    @Test
    public void testSetSamplersMultiple() {
        ModelParameters p = new ModelParameters().setSamplers(Sampler.TOP_K, Sampler.TOP_P, Sampler.TEMPERATURE);
        assertThat(p.parameters.get("--samplers"), is("top_k;top_p;temperature"));
    }

    @Test
    public void testSetSamplersEmpty() {
        ModelParameters p = new ModelParameters().setSamplers();
        assertThat(p.parameters, not(hasKey("--samplers")));
    }

    @Test
    public void testSetSamplersAllLowercase() {
        for (Sampler s : Sampler.values()) {
            ModelParameters p = new ModelParameters().setSamplers(s);
            assertThat(p.parameters.get("--samplers"), is(s.name().toLowerCase()));
        }
    }

    // -------------------------------------------------------------------------
    // addLoraScaledAdapter / addControlVectorScaled — "FNAME:SCALE,..." format
    //
    // These rendered "FNAME,SCALE" and every value was rejected by the argv parser: the comma has
    // been the LIST separator since llama.cpp #18056 (b7448) while the field separator is a colon, so
    // `--lora-scaled <path>,1.0` fails with `invalid stof argument` and the model does not load at
    // all. Only ModelParametersTest covered it, pinning the broken format -- a string-mapping test
    // that stays green while the flag is dead. Measured against the real parser at b11639.
    // -------------------------------------------------------------------------

    @Test
    public void testAddLoraScaledAdapter() {
        ModelParameters p = new ModelParameters().addLoraScaledAdapter("adapter.bin", 0.5f);
        assertThat(p.parameters.get("--lora-scaled"), is("adapter.bin:0.5"));
    }

    @Test
    public void testAddControlVectorScaled() {
        ModelParameters p = new ModelParameters().addControlVectorScaled("vec.bin", 1.5f);
        assertThat(p.parameters.get("--control-vector-scaled"), is("vec.bin:1.5"));
    }

    /**
     * All four say "can be repeated" in their javadoc, and all four replaced instead: the parameter
     * set is a map keyed by the wire string. Upstream reads them as one comma-separated value, so
     * appending is what accumulates.
     */
    @Test
    public void theRepeatableAdapterOptionsAccumulateInsteadOfReplacing() {
        ModelParameters p = new ModelParameters()
                .addLoraAdapter("a.gguf")
                .addLoraAdapter("b.gguf")
                .addLoraScaledAdapter("c.gguf", 0.5f)
                .addLoraScaledAdapter("d.gguf", 1f)
                .addControlVector("v1.gguf")
                .addControlVector("v2.gguf")
                .addControlVectorScaled("v3.gguf", 0.25f)
                .addControlVectorScaled("v4.gguf", 2f);
        assertThat(p.parameters.get("--lora"), is("a.gguf,b.gguf"));
        assertThat(p.parameters.get("--lora-scaled"), is("c.gguf:0.5,d.gguf:1.0"));
        assertThat(p.parameters.get("--control-vector"), is("v1.gguf,v2.gguf"));
        assertThat(p.parameters.get("--control-vector-scaled"), is("v3.gguf:0.25,v4.gguf:2.0"));
    }

    /**
     * A path carrying the list separator has to be a quoted CSV field, because upstream's
     * {@code parse_csv_row} recognises an opening quote only at the start of a field.
     */
    @Test
    public void aValueCarryingACommaOrAQuoteIsWrittenAsAQuotedCsvField() {
        assertThat(new ModelParameters().addLoraAdapter("a,b.gguf").parameters.get("--lora"), is("\"a,b.gguf\""));
        assertThat(
                new ModelParameters()
                        .addLoraAdapter("say\"hi\".gguf")
                        .parameters
                        .get("--lora"),
                is("\"say\"\"hi\"\".gguf\""));
        assertThat(
                new ModelParameters()
                        .addLoraAdapter("plain.gguf")
                        .addLoraAdapter("a,b.gguf")
                        .parameters
                        .get("--lora"),
                is("plain.gguf,\"a,b.gguf\""));
    }

    /**
     * An empty path used to be dropped without a word by the next value of the same option
     * ({@code addLoraAdapter("").addLoraAdapter("b.gguf")} rendered {@code --lora b.gguf}), while
     * alone it reached the load and failed there. Refusing it at build time names the option.
     */
    @Test
    public void anEmptyAdapterPathIsRefusedInsteadOfDropped() {
        IllegalArgumentException lora = assertThrows(
                IllegalArgumentException.class,
                () -> new ModelParameters().addLoraAdapter("").addLoraAdapter("b.gguf"));
        assertThat(lora.getMessage(), is("--lora needs a non-empty file path"));
        IllegalArgumentException controlVector =
                assertThrows(IllegalArgumentException.class, () -> new ModelParameters().addControlVector(""));
        assertThat(controlVector.getMessage(), is("--control-vector needs a non-empty file path"));
        ModelParameters p = new ModelParameters().addLoraAdapter("a.gguf");
        assertThrows(IllegalArgumentException.class, () -> p.addLoraAdapter(""));
        assertThat("a refused value leaves the earlier one in place", p.parameters.get("--lora"), is("a.gguf"));
    }

    /**
     * The colon is the field separator, and upstream splits at every one of them, demanding exactly
     * two parts -- so no absolute Windows path could be expressed, and this builder refused a path
     * with a colon. patches/0045 splits at the last colon (the scale has none); the path is written
     * as it is, and the parser's half is held by {@code ScaledFiles} in {@code test_model_flags.cpp}.
     */
    @Test
    public void aScaledPathContainingAColonIsWrittenAsItIs() {
        assertThat(
                new ModelParameters()
                        .addLoraScaledAdapter("X:\\models\\a.gguf", 1f)
                        .parameters
                        .get("--lora-scaled"),
                is("X:\\models\\a.gguf:1.0"));
        assertThat(
                new ModelParameters()
                        .addControlVectorScaled("C:/vec.gguf", 0.5f)
                        .parameters
                        .get("--control-vector-scaled"),
                is("C:/vec.gguf:0.5"));
        IllegalArgumentException empty =
                assertThrows(IllegalArgumentException.class, () -> new ModelParameters().addLoraScaledAdapter("", 1f));
        assertThat(empty.getMessage(), is("--lora-scaled needs a non-empty file path"));
    }

    // -------------------------------------------------------------------------
    // setControlVectorLayerRange — two arguments, START and END
    // -------------------------------------------------------------------------

    /** The option and the arguments after it in {@code p.toArray()}. */
    private static java.util.List<String> rangeArguments(ModelParameters p, int count) {
        java.util.List<String> argv = java.util.Arrays.asList(p.toArray());
        int at = argv.indexOf("--control-vector-layer-range");
        return argv.subList(at, Math.min(argv.size(), at + 1 + count));
    }

    @Test
    public void testSetControlVectorLayerRangeIsTwoArguments() {
        // upstream reads START and END as two arguments; "2,10" as one made every load fail
        ModelParameters p =
                new ModelParameters().setControlVectorLayerRange(2, 10).setCtxSize(64);
        assertThat(
                rangeArguments(p, 3),
                is(java.util.Arrays.asList("--control-vector-layer-range", "2", "10", "--ctx-size")));
        assertThat(p.toString().contains("--control-vector-layer-range 2 10 --ctx-size 64 "), is(true));
    }

    @Test
    public void testSetControlVectorLayerRangeSameStartEnd() {
        ModelParameters p = new ModelParameters().setControlVectorLayerRange(5, 5);
        assertThat(rangeArguments(p, 2), is(java.util.Arrays.asList("--control-vector-layer-range", "5", "5")));
    }

    @Test
    public void testSetControlVectorLayerRangeReplacesTheEarlierRange() {
        ModelParameters p =
                new ModelParameters().setControlVectorLayerRange(1, 2).setControlVectorLayerRange(3, 4);
        assertThat(rangeArguments(p, 3), is(java.util.Arrays.asList("--control-vector-layer-range", "3", "4")));
    }

    // -------------------------------------------------------------------------
    // isUnset
    // -------------------------------------------------------------------------

    @Test
    public void testIsDefaultTrueWhenNotSet() {
        ModelParameters p = new ModelParameters();
        assertThat(p.isUnset(ModelOption.THREADS), is(true));
    }

    @Test
    public void testIsDefaultFalseWhenSet() {
        ModelParameters p = new ModelParameters().setThreads(4);
        assertThat(p.isUnset(ModelOption.THREADS), is(false));
    }

    @Test
    public void testIsDefaultFalseAfterFlagOnly() {
        ModelParameters p = new ModelParameters().enableEmbedding();
        assertThat(p.isUnset(ModelFlag.EMBEDDING), is(false));
    }

    // -------------------------------------------------------------------------
    // Enum-based setters (PoolingType, RopeScalingType, CacheType, etc.)
    // -------------------------------------------------------------------------

    @Test
    public void testSetPoolingTypeMean() {
        ModelParameters p = new ModelParameters().setPoolingType(PoolingType.MEAN);
        assertThat(p.parameters.get(ModelOption.POOLING.getCliOption()), is(PoolingType.MEAN.getArgValue()));
    }

    @Test
    public void testSetPoolingTypeNone() {
        ModelParameters p = new ModelParameters().setPoolingType(PoolingType.NONE);
        assertThat(p.parameters.get(ModelOption.POOLING.getCliOption()), is(PoolingType.NONE.getArgValue()));
    }

    @Test
    public void testSetPoolingTypeCls() {
        ModelParameters p = new ModelParameters().setPoolingType(PoolingType.CLS);
        assertThat(p.parameters.get(ModelOption.POOLING.getCliOption()), is(PoolingType.CLS.getArgValue()));
    }

    @Test
    public void testSetPoolingTypeLast() {
        ModelParameters p = new ModelParameters().setPoolingType(PoolingType.LAST);
        assertThat(p.parameters.get(ModelOption.POOLING.getCliOption()), is(PoolingType.LAST.getArgValue()));
    }

    @Test
    public void testSetPoolingTypeRank() {
        ModelParameters p = new ModelParameters().setPoolingType(PoolingType.RANK);
        assertThat(p.parameters.get(ModelOption.POOLING.getCliOption()), is(PoolingType.RANK.getArgValue()));
    }

    @Test
    public void testAFreshModelHasNoPoolingType() {
        // the model's own pooling type applies until a type is set; there is no constant for "unset"
        assertThat(new ModelParameters().parameters, not(hasKey(ModelOption.POOLING.getCliOption())));
    }

    @Test
    public void testSetSpecTypesSingle() {
        ModelParameters p = new ModelParameters().setSpecTypes(SpecType.DRAFT_SIMPLE);
        assertThat(p.parameters.get("--spec-type"), is("draft-simple"));
    }

    @Test
    public void testSetSpecTypesSeveralAreCommaJoinedInOrder() {
        ModelParameters p = new ModelParameters().setSpecTypes(SpecType.NGRAM_MOD, SpecType.DRAFT_SIMPLE);
        assertThat(p.parameters.get("--spec-type"), is("ngram-mod,draft-simple"));
    }

    @Test
    public void testSetSpecTypesReplacesAnEarlierCall() {
        ModelParameters p =
                new ModelParameters().setSpecTypes(SpecType.NGRAM_CACHE).setSpecTypes(SpecType.NONE);
        assertThat(p.parameters.get("--spec-type"), is("none"));
    }

    @Test
    public void testSetRopeScaling() {
        ModelParameters p = new ModelParameters().setRopeScaling(RopeScalingType.YARN);
        assertThat(p.parameters.get("--rope-scaling"), is("yarn"));
    }

    @Test
    public void testSetCacheTypeKLowercase() {
        ModelParameters p = new ModelParameters().setCacheTypeK(CacheType.F16);
        assertThat(p.parameters.get("--cache-type-k"), is("f16"));
    }

    @Test
    public void testSetCacheTypeVLowercase() {
        ModelParameters p = new ModelParameters().setCacheTypeV(CacheType.Q8_0);
        assertThat(p.parameters.get("--cache-type-v"), is("q8_0"));
    }

    @Test
    public void testSetSplitModeLowercase() {
        ModelParameters p = new ModelParameters().setSplitMode(GpuSplitMode.LAYER);
        assertThat(p.parameters.get("--split-mode"), is("layer"));
    }

    @Test
    public void testSetNumaLowercase() {
        ModelParameters p = new ModelParameters().setNuma(NumaStrategy.DISTRIBUTE);
        assertThat(p.parameters.get("--numa"), is("distribute"));
    }

    @Test
    public void testSetMirostatOrdinal() {
        ModelParameters p = new ModelParameters().setMirostat(MiroStat.V2);
        assertThat(p.parameters.get("--mirostat"), is("2"));
    }

    // -------------------------------------------------------------------------
    // CliParameters.toString() — space-separated key[space value] pairs
    // -------------------------------------------------------------------------

    @Test
    public void testToStringContainsKey() {
        ModelParameters p = new ModelParameters().setThreads(4);
        assertThat(p.toString(), containsString("--threads"));
        assertThat(p.toString(), containsString("4"));
    }

    @Test
    public void testToStringFlagOnlyNoValue() {
        ModelParameters p = new ModelParameters().enableEmbedding();
        String s = p.toString();
        assertThat(s, containsString("--embedding"));
        // Flag-only: value is null, so no "null" text should appear
        assertThat(s, not(containsString("null")));
    }

    @Test
    public void testFitValueTrueReturnsFitOn() {
        assertThat(ModelParameters.fitValue(true), is(ModelParameters.FIT_ON));
    }

    @Test
    public void testFitValueFalseReturnsFitOff() {
        assertThat(ModelParameters.fitValue(false), is(ModelParameters.FIT_OFF));
    }

    @Test
    public void testToStringDefaultContainsFit() {
        ModelParameters p = new ModelParameters();
        String s = p.toString();
        assertThat(s, containsString("--fit"));
        assertThat(s, containsString(ModelParameters.DEFAULT_FIT_VALUE));
    }

    // -------------------------------------------------------------------------
    // CliParameters.toArray() — leading empty string + key/value pairs
    // -------------------------------------------------------------------------

    @Test
    public void testToArrayDefaultParametersHasFit() {
        // toArray() = ["", "--fit", DEFAULT_FIT_VALUE]
        ModelParameters p = new ModelParameters();
        String[] arr = p.toArray();
        assertThat(arr, arrayWithSize(3));
        assertThat(arr[0], is(""));
        List<String> list = Arrays.asList(arr);
        assertThat(list, hasItem("--fit"));
        assertThat(list, hasItem(ModelParameters.DEFAULT_FIT_VALUE));
    }

    @Test
    public void testToArrayScalarParameterHasFiveElements() {
        // argv[0]="" + "--fit" + DEFAULT_FIT_VALUE + "--threads" + "4" = 5
        ModelParameters p = new ModelParameters().setThreads(4);
        String[] arr = p.toArray();
        assertThat(arr, arrayWithSize(5));
        assertThat(arr[0], is(""));
        List<String> list = Arrays.asList(arr);
        assertThat(list, hasItem("--threads"));
        assertThat(list, hasItem("4"));
        assertThat(list, hasItem("--fit"));
        assertThat(list, hasItem(ModelParameters.DEFAULT_FIT_VALUE));
    }

    @Test
    public void testToArrayFlagOnlyHasFourElements() {
        // argv[0]="" + "--fit" + DEFAULT_FIT_VALUE + "--embedding" (no value) = 4
        ModelParameters p = new ModelParameters().enableEmbedding();
        String[] arr = p.toArray();
        assertThat(arr, arrayWithSize(4));
        assertThat(arr[0], is(""));
        List<String> list = Arrays.asList(arr);
        assertThat(list, hasItem("--embedding"));
        assertThat(list, hasItem("--fit"));
        assertThat(list, hasItem(ModelParameters.DEFAULT_FIT_VALUE));
    }

    @Test
    public void testToArrayMultipleParameters() {
        ModelParameters p = new ModelParameters().setThreads(4).enableEmbedding();
        String[] arr = p.toArray();
        // 1 (argv[0]) + 2 (--fit DEFAULT_FIT_VALUE) + 2 (--threads 4) + 1 (--embedding) = 6
        assertThat(arr, arrayWithSize(6));
        assertThat(arr[0], is(""));
        List<String> list = Arrays.asList(arr);
        assertThat(list, hasItem("--threads"));
        assertThat(list, hasItem("4"));
        assertThat(list, hasItem("--embedding"));
        assertThat(list, hasItem("--fit"));
        assertThat(list, hasItem(ModelParameters.DEFAULT_FIT_VALUE));
    }

    // -------------------------------------------------------------------------
    // Builder chaining returns same instance
    // -------------------------------------------------------------------------

    @Test
    public void testBuilderChainingReturnsSameInstance() {
        ModelParameters p = new ModelParameters();
        assertThat(p.setThreads(4), is(sameInstance(p)));
        assertThat(p.setGpuLayers(10), is(sameInstance(p)));
        assertThat(p.enableEmbedding(), is(sameInstance(p)));
    }

    // -------------------------------------------------------------------------
    // mmproj — vision model projection file/url
    // -------------------------------------------------------------------------

    @Test
    public void testSetMmproj() {
        ModelParameters p = new ModelParameters().setMmproj("/models/mmproj.gguf");
        assertThat(p.parameters.get("--mmproj"), is("/models/mmproj.gguf"));
    }

    @Test
    public void testSetMmprojUrl() {
        ModelParameters p = new ModelParameters().setMmprojUrl("https://example.com/mmproj.gguf");
        assertThat(p.parameters.get("--mmproj-url"), is("https://example.com/mmproj.gguf"));
    }

    @Test
    public void testEnableMmprojAuto() {
        ModelParameters p = new ModelParameters().enableMmprojAuto();
        assertThat(p.parameters, hasKey("--mmproj-auto"));
    }

    @Test
    public void testDisableMmprojAuto() {
        ModelParameters p = new ModelParameters().enableMmprojAuto().setMmprojAuto(false);
        assertThat(p.parameters, hasKey("--no-mmproj-auto"));
        assertThat(p.parameters, not(hasKey("--mmproj-auto")));
    }

    // TODO AB4: chat options llama-server reads at load that had no setter
    @Test
    public void theChatOptionsOfLlamaServerHaveSetters() {
        ModelParameters p = new ModelParameters()
                .setReasoning(Reasoning.OFF)
                .enableSkipChatParsing()
                .disablePrefillAssistant()
                .disableChatInputSpecial()
                .setPromptHints(false)
                .setLogPromptsDir("/tmp/prompts");
        assertThat(p.parameters.get("--reasoning"), is("off"));
        assertThat(p.parameters, hasKey("--skip-chat-parsing"));
        assertThat(p.parameters, hasKey("--no-prefill-assistant"));
        assertThat(p.parameters, hasKey("--no-chat-input-special"));
        assertThat(p.parameters.get("--prompt-hints"), is("off"));
        assertThat(new ModelParameters().setPromptHints(true).parameters.get("--prompt-hints"), is("on"));
        assertThat(p.parameters.get("--log-prompts-dir"), is("/tmp/prompts"));
        assertThat(new ModelParameters().setReasoning(Reasoning.AUTO).parameters.get("--reasoning"), is("auto"));
        assertThat(new ModelParameters().setReasoning(Reasoning.ON).parameters.get("--reasoning"), is("on"));
    }

    @Test
    public void reasoningPreserveIsOneOfTheTwoFlags() {
        ModelParameters dropped =
                new ModelParameters().setReasoningPreserve(true).setReasoningPreserve(false);
        assertThat(dropped.parameters, hasKey("--no-reasoning-preserve"));
        assertThat(dropped.parameters, not(hasKey("--reasoning-preserve")));
        ModelParameters kept = new ModelParameters().setReasoningPreserve(false).setReasoningPreserve(true);
        assertThat(kept.parameters, hasKey("--reasoning-preserve"));
        assertThat(kept.parameters, not(hasKey("--no-reasoning-preserve")));
    }

    // TODO AB4: the WebUI's default settings of the model, which llama-server reads at load and an attached
    // NativeServer reports in /props where its own argv names none (patches/0084)
    @Test
    public void aUiConfigAndAUiConfigFileReplaceEachOther() {
        ModelParameters file = new ModelParameters().setUiConfig("{\"a\":1}").setUiConfigFile("/ui.json");
        assertThat(file.parameters.get("--ui-config-file"), is("/ui.json"));
        assertThat(file.parameters, not(hasKey("--ui-config")));
        ModelParameters inline =
                new ModelParameters().setUiConfigFile("/ui.json").setUiConfig("{\"a\":1}");
        assertThat(inline.parameters.get("--ui-config"), is("{\"a\":1}"));
        assertThat(inline.parameters, not(hasKey("--ui-config-file")));
    }

    @Test
    public void aChatTemplateAndAChatTemplateFileReplaceEachOther() {
        // both set the same template upstream; the later setter wins, whatever order the argv has
        ModelParameters file = new ModelParameters().setChatTemplate("{{ x }}").setChatTemplateFile("/t.jinja");
        assertThat(file.parameters.get("--chat-template-file"), is("/t.jinja"));
        assertThat(file.parameters, not(hasKey("--chat-template")));
        ModelParameters inline =
                new ModelParameters().setChatTemplateFile("/t.jinja").setChatTemplate("{{ x }}");
        assertThat(inline.parameters.get("--chat-template"), is("{{ x }}"));
        assertThat(inline.parameters, not(hasKey("--chat-template-file")));
    }

    @Test
    public void testSetAlias() {
        // the name every OpenAI answer and chunk carries in "model" (F185)
        ModelParameters p = new ModelParameters().setAlias("local-model");
        assertThat(p.parameters.get("--alias"), is("local-model"));
    }

    @Test
    public void testSetMmprojDevice() {
        ModelParameters p = new ModelParameters().setMmprojDevice("CUDA1");
        assertThat(p.parameters.get("--mmproj-device"), is("CUDA1"));
    }

    @Test
    public void testSetMmprojDeviceNoneIsPassedThroughVerbatim() {
        // "none" is upstream's sentinel for "do not offload the projector"; it must reach the
        // native parser as-is rather than being translated into --no-mmproj-offload here.
        ModelParameters p = new ModelParameters().setMmprojDevice("none");
        assertThat(p.parameters.get("--mmproj-device"), is("none"));
        assertThat(p.parameters, not(hasKey("--no-mmproj-offload")));
    }

    // -------------------------------------------------------------------------
    // Image token budget — llama.cpp b13013 caps large images by default
    // -------------------------------------------------------------------------

    @Test
    public void testImageTokenBudgetRendersTheUpstreamNames() {
        ModelParameters p = new ModelParameters()
                .setImageMinTokens(256)
                .setImageMaxTokens(4096)
                .setMtmdBatchMaxTokens(2048);
        assertThat(p.parameters.get("--image-min-tokens"), is("256"));
        assertThat(p.parameters.get("--image-max-tokens"), is("4096"));
        assertThat(p.parameters.get("--mtmd-batch-max-tokens"), is("2048"));
    }

    @Test
    public void testImageTokenBudgetRejectsNonPositiveValues() {
        // upstream reads 0 and below as "unset" (mtmd's custom_image_*_tokens <= 0), so a caller that
        // passes one asked for something the option does not do
        assertThrows(IllegalArgumentException.class, () -> new ModelParameters().setImageMinTokens(0));
        assertThrows(IllegalArgumentException.class, () -> new ModelParameters().setImageMaxTokens(-1));
        assertThrows(IllegalArgumentException.class, () -> new ModelParameters().setMtmdBatchMaxTokens(0));
        assertThat(new ModelParameters().setImageMaxTokens(1).parameters.get("--image-max-tokens"), is("1"));
    }

    // -------------------------------------------------------------------------
    // Video decoding — the mmproj-gated knobs added in llama.cpp b10649
    // -------------------------------------------------------------------------

    @Test
    public void testVideoDecodingFlagsRenderTheUpstreamNames() {
        ModelParameters p = new ModelParameters()
                .setVideoFps(2.5f)
                .setVideoTimestampInterval(1500L)
                .setVideoFfmpegDir("/opt/ffmpeg/bin");
        assertThat(p.parameters.get("--video-fps"), is("2.5"));
        assertThat(p.parameters.get("--video-timestamp-interval"), is("1500"));
        assertThat(p.parameters.get("--video-ffmpeg-dir"), is("/opt/ffmpeg/bin"));
    }

    @Test
    public void testMediaPathRendersTheUpstreamName() {
        // TODO AB3: ContentPart's file:// URLs need the directory, which Java could not set
        ModelParameters p = new ModelParameters().setMediaPath("/srv/media");
        assertThat(p.parameters.get("--media-path"), is("/srv/media"));
    }

    @Test
    public void testVideoFpsNonPositiveSelectsUpstreamNativeFpsSentinel() {
        // mtmd-helper.h documents fps_target as "<= 0 means use the video's native fps", and the
        // decoder resolves it as `fps_target = arg > 0 ? arg : orig_fps`. Rejecting it here would
        // delete the only way to say "match this clip's own rate" -- the target is fixed when the
        // projector loads, long before a clip is attached. Same rule as --mmproj-device "none": an
        // upstream sentinel is passed through verbatim.
        assertThat(new ModelParameters().setVideoFps(0.0f).parameters.get("--video-fps"), is("0.0"));
        assertThat(new ModelParameters().setVideoFps(-1.0f).parameters.get("--video-fps"), is("-1.0"));
    }

    @Test
    public void testVideoFpsRejectsNonFiniteValues() {
        // Infinity survives std::stof and passes the decoder's `> 0` test, then reaches ffmpeg as
        // the filter string "fps=inf". NaN takes the native-fps branch harmlessly but is always a
        // caller bug.
        assertThrows(IllegalArgumentException.class, () -> new ModelParameters().setVideoFps(Float.NaN));
        assertThrows(IllegalArgumentException.class, () -> new ModelParameters().setVideoFps(Float.POSITIVE_INFINITY));
        assertThrows(IllegalArgumentException.class, () -> new ModelParameters().setVideoFps(Float.NEGATIVE_INFINITY));
    }

    @Test
    public void testVideoTimestampIntervalRejectsNegativeValues() {
        assertThrows(IllegalArgumentException.class, () -> new ModelParameters().setVideoTimestampInterval(-1L));
        // Zero is legal and is upstream's "no timestamps" sentinel (mtmd-helper.h: "<= 0 means no
        // timestamp"); the decoder gates emission on `timestamp_interval_ms > 0`. Negative is
        // behaviourally identical upstream, so refusing it costs nothing and keeps the API honest.
        ModelParameters p = new ModelParameters().setVideoTimestampInterval(0L);
        assertThat(p.parameters.get("--video-timestamp-interval"), is("0"));
    }

    @Test
    public void testVideoTimestampIntervalRejectsValuesAboveIntMax() {
        // The upstream field is int64_t but the flag is registered with an int handler, dispatched
        // through std::stoi -- so a larger value throws out_of_range, common_params_parse returns
        // false, and the load fails long after the setter was called (until patch 0031 with
        // "Failed to parse model parameters" alone, naming neither the flag nor the reason).
        assertThrows(
                IllegalArgumentException.class,
                () -> new ModelParameters().setVideoTimestampInterval(Integer.MAX_VALUE + 1L));
        // INT_MAX itself is the largest value std::stoi accepts, so it must still render; without
        // this the bound could be tightened to >= and still pass.
        ModelParameters p = new ModelParameters().setVideoTimestampInterval(Integer.MAX_VALUE);
        assertThat(p.parameters.get("--video-timestamp-interval"), is("2147483647"));
    }

    @Test
    public void testMmprojDeviceClearsOnlyTheContradictoryOffloadFlag() {
        // --mmproj-device <named> sets (use_gpu=true, device=named); --no-mmproj-offload sets
        // use_gpu=false. Together the result depends on argv order, and ours is HashMap-rendered,
        // so the flag must go.
        ModelParameters deviceLast =
                new ModelParameters().setMmprojOffload(false).setMmprojDevice("CUDA1");
        assertThat(deviceLast.parameters.get("--mmproj-device"), is("CUDA1"));
        assertThat(deviceLast.parameters, not(hasKey("--no-mmproj-offload")));

        // ... but --mmproj-offload agrees with a named device: both orders give (true, CUDA1), so
        // dropping either would discard a real multi-GPU pin for no reason.
        ModelParameters agreeing = new ModelParameters().setMmprojOffload(true).setMmprojDevice("CUDA1");
        assertThat(agreeing.parameters.get("--mmproj-device"), is("CUDA1"));
        assertThat(agreeing.parameters, hasKey("--mmproj-offload"));

        // "none" is the exception: it sets use_gpu=false, so it does contradict --mmproj-offload.
        ModelParameters none = new ModelParameters().setMmprojOffload(true).setMmprojDevice("none");
        assertThat(none.parameters.get("--mmproj-device"), is("none"));
        assertThat(none.parameters, not(hasKey("--mmproj-offload")));

        // ... but "none" AGREES with --no-mmproj-offload: (false, null) in either order. This is the
        // fourth combination, and it must survive -- exactly one flag is contradicted by each device
        // value, never both.
        ModelParameters noneAgreeing =
                new ModelParameters().setMmprojOffload(false).setMmprojDevice("none");
        assertThat(noneAgreeing.parameters.get("--mmproj-device"), is("none"));
        assertThat(noneAgreeing.parameters, hasKey("--no-mmproj-offload"));
    }

    @Test
    public void testMmprojOffloadClearsOnlyAContradictoryDevice() {
        // Disabling offload contradicts any device name -> last call wins, device goes.
        ModelParameters disabled =
                new ModelParameters().setMmprojDevice("CUDA1").setMmprojOffload(false);
        assertThat(disabled.parameters, hasKey("--no-mmproj-offload"));
        assertThat(disabled.parameters, not(hasKey("--mmproj-device")));

        // Enabling it does NOT: (true, CUDA1) either way, so the pin survives.
        ModelParameters enabled = new ModelParameters().setMmprojDevice("CUDA1").setMmprojOffload(true);
        assertThat(enabled.parameters, hasKey("--mmproj-offload"));
        assertThat(enabled.parameters.get("--mmproj-device"), is("CUDA1"));

        // Except against "none", which means use_gpu=false.
        ModelParameters noneThenEnable =
                new ModelParameters().setMmprojDevice("none").setMmprojOffload(true);
        assertThat(noneThenEnable.parameters, hasKey("--mmproj-offload"));
        assertThat(noneThenEnable.parameters, not(hasKey("--mmproj-device")));
    }

    @Test
    public void testSetMmprojDeviceIsIndependentOfTheMainModelDevices() {
        ModelParameters p = new ModelParameters().setDevices("CUDA0").setMmprojDevice("CUDA1");
        assertThat(p.parameters.get("--device"), is("CUDA0"));
        assertThat(p.parameters.get("--mmproj-device"), is("CUDA1"));
    }

    @Test
    public void testEnableMmprojOffload() {
        ModelParameters p = new ModelParameters().enableMmprojOffload();
        assertThat(p.parameters, hasKey("--mmproj-offload"));
    }

    @Test
    public void testDisableMmprojOffload() {
        ModelParameters p = new ModelParameters().enableMmprojOffload().setMmprojOffload(false);
        assertThat(p.parameters, hasKey("--no-mmproj-offload"));
        assertThat(p.parameters, not(hasKey("--mmproj-offload")));
    }

    // -------------------------------------------------------------------------
    // Reasoning format / budget — model-level defaults for thinking models
    // -------------------------------------------------------------------------

    @Test
    public void testSetReasoningFormatNone() {
        ModelParameters p = new ModelParameters().setReasoningFormat(net.ladenthin.llama.args.ReasoningFormat.NONE);
        assertThat(p.parameters.get("--reasoning-format"), is("none"));
    }

    @Test
    public void testSetReasoningFormatAuto() {
        ModelParameters p = new ModelParameters().setReasoningFormat(net.ladenthin.llama.args.ReasoningFormat.AUTO);
        assertThat(p.parameters.get("--reasoning-format"), is("auto"));
    }

    @Test
    public void testSetReasoningFormatDeepseek() {
        ModelParameters p = new ModelParameters().setReasoningFormat(net.ladenthin.llama.args.ReasoningFormat.DEEPSEEK);
        assertThat(p.parameters.get("--reasoning-format"), is("deepseek"));
    }

    @Test
    public void testSetReasoningFormatDeepseekLegacy() {
        ModelParameters p =
                new ModelParameters().setReasoningFormat(net.ladenthin.llama.args.ReasoningFormat.DEEPSEEK_LEGACY);
        assertThat(p.parameters.get("--reasoning-format"), is("deepseek-legacy"));
    }

    @Test
    public void testSetReasoningBudgetPositive() {
        ModelParameters p = new ModelParameters().setReasoningBudget(1024);
        assertThat(p.parameters.get("--reasoning-budget"), is("1024"));
    }

    @Test
    public void testSetReasoningBudgetDisabled() {
        ModelParameters p = new ModelParameters().setReasoningBudget(-1);
        assertThat(p.parameters.get("--reasoning-budget"), is("-1"));
    }

    // -------------------------------------------------------------------------
    // setSleepIdleSeconds
    // -------------------------------------------------------------------------

    @Test
    public void testSetSleepIdleSeconds() {
        ModelParameters p = new ModelParameters().setSleepIdleSeconds(60);
        assertThat(p.parameters.get("--sleep-idle-seconds"), is("60"));
    }

    @Test
    public void testSetSleepIdleSecondsDisabled() {
        // -1 is upstream's documented "disabled" value and must pass through.
        ModelParameters p = new ModelParameters().setSleepIdleSeconds(-1);
        assertThat(p.parameters.get("--sleep-idle-seconds"), is("-1"));
    }

    @Test
    public void testSetSleepIdleSecondsRejectsTheValuesUpstreamRejects() {
        // Upstream's handler throws on 0 and on anything below -1, which aborts the whole argv parse
        // and fails the load (until patch 0031 as "Failed to parse model parameters" alone). Reject
        // here instead, at the setter. This test replaced one that asserted 0 serialises to "0" --
        // it pinned a value the server cannot accept.
        assertThrows(IllegalArgumentException.class, () -> new ModelParameters().setSleepIdleSeconds(0));
        assertThrows(IllegalArgumentException.class, () -> new ModelParameters().setSleepIdleSeconds(-2));
        // The boundary itself must stay valid, so the guard cannot drift to `< 0`.
        assertThat(new ModelParameters().setSleepIdleSeconds(-1).parameters.get("--sleep-idle-seconds"), is("-1"));
    }

    // -------------------------------------------------------------------------
    // setClearIdle / setKvUnified — correct flag names (regression)
    // -------------------------------------------------------------------------

    @Test
    public void testSetClearIdleTrue_usesCacheIdleSlotsFlag() {
        ModelParameters p = new ModelParameters().setClearIdle(true);
        assertThat(p.parameters, hasKey("--cache-idle-slots"));
        assertThat(p.parameters, not(hasKey("--no-cache-idle-slots")));
    }

    @Test
    public void testSetClearIdleFalse_usesNoCacheIdleSlotsFlag() {
        ModelParameters p = new ModelParameters().setClearIdle(false);
        assertThat(p.parameters, hasKey("--no-cache-idle-slots"));
        assertThat(p.parameters, not(hasKey("--cache-idle-slots")));
    }

    @Test
    public void testSetSpecDraftBackendSamplingTrue_writesTheFlagAndClearsItsNegation() {
        ModelParameters p =
                new ModelParameters().setSpecDraftBackendSampling(false).setSpecDraftBackendSampling(true);
        assertThat(p.parameters, hasKey("--spec-draft-backend-sampling"));
        assertThat(p.parameters, not(hasKey("--no-spec-draft-backend-sampling")));
    }

    @Test
    public void testSetSpecDraftBackendSamplingFalse_writesTheNegationAndClearsTheFlag() {
        ModelParameters p =
                new ModelParameters().setSpecDraftBackendSampling(true).setSpecDraftBackendSampling(false);
        assertThat(p.parameters, hasKey("--no-spec-draft-backend-sampling"));
        assertThat(p.parameters, not(hasKey("--spec-draft-backend-sampling")));
    }

    // -------------------------------------------------------------------------
    // setKvUnifiedPerSlot / setLazyMode (llama.cpp b10679)
    // -------------------------------------------------------------------------

    @Test
    public void testSetKvUnifiedPerSlot() {
        ModelParameters p = new ModelParameters().setKvUnifiedPerSlot(4096);
        assertThat(p.parameters.get("--kv-unified-per-slot"), is("4096"));
    }

    @Test
    public void testSetKvUnifiedPerSlotZeroThrows() {
        IllegalArgumentException ex =
                assertThrows(IllegalArgumentException.class, () -> new ModelParameters().setKvUnifiedPerSlot(0));
        assertThat(ex.getMessage(), containsString("kv-unified-per-slot"));
    }

    @Test
    public void testSetKvUnifiedPerSlotNegativeThrows() {
        assertThrows(IllegalArgumentException.class, () -> new ModelParameters().setKvUnifiedPerSlot(-1));
    }

    @Test
    public void testSetLazyModeOff() {
        ModelParameters p = new ModelParameters().setLazyMode(LazyMode.OFF);
        assertThat(p.parameters.get("--lazy-mode"), is("off"));
    }

    @Test
    public void testSetLazyModeAuto() {
        ModelParameters p = new ModelParameters().setLazyMode(LazyMode.AUTO);
        assertThat(p.parameters.get("--lazy-mode"), is("auto"));
    }

    @Test
    public void testSetLazyModeOn() {
        ModelParameters p = new ModelParameters().setLazyMode(LazyMode.ON);
        assertThat(p.parameters.get("--lazy-mode"), is("on"));
    }

    // -------------------------------------------------------------------------
    // setDraftSampling (llama.cpp b11368)
    // -------------------------------------------------------------------------

    @Test
    public void testSetDraftSamplingGreedy() {
        ModelParameters p = new ModelParameters().setDraftSampling(DraftSampling.GREEDY);
        assertThat(p.parameters.get("--spec-draft-sampling"), is("greedy"));
    }

    @Test
    public void testSetDraftSamplingProbabilistic() {
        ModelParameters p = new ModelParameters().setDraftSampling(DraftSampling.PROBABILISTIC);
        assertThat(p.parameters.get("--spec-draft-sampling"), is("probabilistic"));
    }

    // -------------------------------------------------------------------------
    // setMoeCacheMib (llama.cpp b11480)
    // -------------------------------------------------------------------------

    @Test
    public void testSetMoeCacheMib() {
        ModelParameters p = new ModelParameters().setMoeCacheMib(2048);
        assertThat(p.parameters.get("--moe-cache-mib"), is("2048"));
    }

    @Test
    public void testSetMoeCacheMibZeroDisables() {
        ModelParameters p = new ModelParameters().setMoeCacheMib(0);
        assertThat(p.parameters.get("--moe-cache-mib"), is("0"));
    }

    @Test
    public void testSetMoeCacheMibRejectsNegative() {
        assertThrows(IllegalArgumentException.class, () -> new ModelParameters().setMoeCacheMib(-1));
    }

    // -------------------------------------------------------------------------
    // setMoeCacheHostMib (llama.cpp b13758)
    // -------------------------------------------------------------------------

    @Test
    public void testSetMoeCacheHostMib() {
        assertThat(new ModelParameters().setMoeCacheHostMib(4096).parameters.get("--moe-cache-host-mib"), is("4096"));
        assertThat(new ModelParameters().setMoeCacheHostMib(0).parameters.get("--moe-cache-host-mib"), is("0"));
    }

    @Test
    public void testSetMoeCacheHostMibRejectsNegative() {
        assertThrows(IllegalArgumentException.class, () -> new ModelParameters().setMoeCacheHostMib(-1));
    }

    // -------------------------------------------------------------------------
    // setMoeCacheCpuShare (llama.cpp b12191)
    // -------------------------------------------------------------------------

    @Test
    public void testSetMoeCacheCpuShare() {
        ModelParameters p = new ModelParameters().setMoeCacheCpuShare(0.25f);
        assertThat(p.parameters.get("--moe-cache-cpu-share"), is("0.25"));
    }

    @Test
    public void testSetMoeCacheCpuShareAcceptsBothEnds() {
        assertThat(new ModelParameters().setMoeCacheCpuShare(0.0f).parameters.get("--moe-cache-cpu-share"), is("0.0"));
        assertThat(new ModelParameters().setMoeCacheCpuShare(1.0f).parameters.get("--moe-cache-cpu-share"), is("1.0"));
    }

    @Test
    public void testSetMoeCacheCpuShareRejectsValuesOutsideTheRange() {
        assertThrows(IllegalArgumentException.class, () -> new ModelParameters().setMoeCacheCpuShare(-0.01f));
        assertThrows(IllegalArgumentException.class, () -> new ModelParameters().setMoeCacheCpuShare(1.01f));
        assertThrows(IllegalArgumentException.class, () -> new ModelParameters().setMoeCacheCpuShare(Float.NaN));
    }

    // -------------------------------------------------------------------------
    // addShard (llama.cpp b12233)
    // -------------------------------------------------------------------------

    @Test
    public void testAddShard() {
        ModelParameters p = new ModelParameters().addShard("/models/a-00002-of-00002.gguf");
        assertThat(p.parameters.get("--shard"), is("/models/a-00002-of-00002.gguf"));
    }

    @Test
    public void testAddShardTwiceKeepsBoth() {
        ModelParameters p = new ModelParameters().addShard("b.gguf").addShard("c.gguf");
        assertThat(p.parameters.get("--shard"), is("b.gguf,c.gguf"));
    }

    @Test
    public void testAddShardRejectsAnEmptyPath() {
        assertThrows(IllegalArgumentException.class, () -> new ModelParameters().addShard(""));
    }

    @Test
    public void testToStringRedactsTheHuggingFaceTokenAndToArrayKeepsIt() {
        // toString() ends up in log lines and exception messages; toArray() is what the parser gets
        ModelParameters p = new ModelParameters().setModel("m.gguf").setHfToken("hf_secret_token");
        assertThat(p.toString(), not(containsString("hf_secret_token")));
        assertThat(p.toString(), containsString("--hf-token <redacted>"));
        assertThat(p.toString(), containsString("m.gguf"));
        assertThat(Arrays.asList(p.toArray()), hasItem("hf_secret_token"));
    }

    // -------------------------------------------------------------------------
    // Server options exposed 2026-12-07 (TODO AB5): tensor placement, the fit, the draft's
    // context, reverse prompts and the lookup caches.
    // -------------------------------------------------------------------------

    /** Every value {@code p.toArray()} renders after {@code option}, in order. */
    private static List<String> valuesOf(ModelParameters p, String option) {
        List<String> argv = Arrays.asList(p.toArray());
        List<String> values = new java.util.ArrayList<>();
        for (int i = 0; i < argv.size() - 1; i++) {
            if (argv.get(i).equals(option)) {
                values.add(argv.get(i + 1));
            }
        }
        return values;
    }

    @Test
    public void aTensorOverrideIsOneOptionPerCallForTheModelAndTheDraft() {
        ModelParameters p = new ModelParameters()
                .addTensorOverride("blk\\.[0-9]+\\.ffn_.*_exps", "CPU")
                .addTensorOverride("token_embd", "CUDA0")
                .addDraftTensorOverride("output", "CPU");
        assertThat(
                valuesOf(p, "--override-tensor"),
                is(Arrays.asList("blk\\.[0-9]+\\.ffn_.*_exps=CPU", "token_embd=CUDA0")));
        assertThat(valuesOf(p, "--spec-draft-override-tensor"), is(Arrays.asList("output=CPU")));
    }

    @Test
    public void aTensorOverrideThatUpstreamWouldSplitOrReadWrongIsRefused() {
        // llama.cpp splits the value at every comma and the pattern from the type at the first '='
        for (String[] bad :
                new String[][] {{"", "CPU"}, {"x", ""}, {"a{1,2}", "CPU"}, {"x", "CPU,CUDA0"}, {"a=b", "CPU"}}) {
            IllegalArgumentException e = assertThrows(
                    IllegalArgumentException.class, () -> new ModelParameters().addTensorOverride(bad[0], bad[1]));
            assertThat(e.getMessage(), containsString("--override-tensor"));
            assertThrows(
                    IllegalArgumentException.class, () -> new ModelParameters().addDraftTensorOverride(bad[0], bad[1]));
        }
    }

    @Test
    public void theMoeWeightsOfTheModelAndTheDraftStayOnTheCpu() {
        ModelParameters p =
                new ModelParameters().enableCpuMoe().enableDraftCpuMoe().setDraftCpuMoeLayers(3);
        assertThat(p.parameters, hasKey("--cpu-moe"));
        assertThat(p.parameters, hasKey("--spec-draft-cpu-moe"));
        assertThat(p.parameters.get("--spec-draft-n-cpu-moe"), is("3"));
        assertThrows(IllegalArgumentException.class, () -> new ModelParameters().setDraftCpuMoeLayers(-1));
    }

    @Test
    public void theFitTargetIsOneMarginPerDeviceAndTheFitContextAMinimum() {
        assertThat(new ModelParameters().setFitTarget(1024).parameters.get("--fit-target"), is("1024"));
        assertThat(new ModelParameters().setFitTarget(512, 0, 2048).parameters.get("--fit-target"), is("512,0,2048"));
        assertThat(new ModelParameters().setFitContext(4096).parameters.get("--fit-ctx"), is("4096"));
        assertThrows(IllegalArgumentException.class, () -> new ModelParameters().setFitTarget());
        assertThrows(IllegalArgumentException.class, () -> new ModelParameters().setFitTarget(512, -1));
        assertThrows(IllegalArgumentException.class, () -> new ModelParameters().setFitContext(-1));
    }

    @Test
    public void theHostBufferRepackingAndOpOffloadAreSwitchedAndTheLastCallWins() {
        ModelParameters p =
                new ModelParameters().disableHostBuffer().setRepack(true).setOpOffload(false);
        assertThat(p.parameters, hasKey("--no-host"));
        assertThat(p.parameters, hasKey("--repack"));
        assertThat(p.parameters, not(hasKey("--no-repack")));
        assertThat(p.parameters, hasKey("--no-op-offload"));
        assertThat(p.parameters, not(hasKey("--op-offload")));
        p.setRepack(false).setOpOffload(true);
        assertThat(p.parameters, hasKey("--no-repack"));
        assertThat(p.parameters, not(hasKey("--repack")));
        assertThat(p.parameters, hasKey("--op-offload"));
        assertThat(p.parameters, not(hasKey("--no-op-offload")));
    }

    @Test
    public void backendSamplingIsTheDefaultOfEveryRequest() {
        assertThat(new ModelParameters().enableBackendSampling().parameters, hasKey("--backend-sampling"));
    }

    @Test
    public void theDraftContextTakesItsOwnCacheTypesThreadsUbatchAndSplitProbability() {
        ModelParameters p = new ModelParameters()
                .setDraftCacheTypeK(CacheType.Q8_0)
                .setDraftCacheTypeV(CacheType.Q4_0)
                .setDraftThreads(2)
                .setDraftThreadsBatch(4)
                .setDraftUbatchSize(16);
        assertThat(p.parameters.get("--spec-draft-type-k"), is("q8_0"));
        assertThat(p.parameters.get("--spec-draft-type-v"), is("q4_0"));
        assertThat(p.parameters.get("--spec-draft-threads"), is("2"));
        assertThat(p.parameters.get("--spec-draft-threads-batch"), is("4"));
        assertThat(p.parameters.get("--spec-draft-n-ubatch"), is("16"));
        assertThrows(IllegalArgumentException.class, () -> new ModelParameters().setDraftUbatchSize(-1));
    }

    @Test
    public void aReversePromptIsOneOptionPerCall() {
        ModelParameters p = new ModelParameters().addReversePrompt("User:").addReversePrompt("a b");
        assertThat(valuesOf(p, "--reverse-prompt"), is(Arrays.asList("User:", "a b")));
        assertThrows(IllegalArgumentException.class, () -> new ModelParameters().addReversePrompt(""));
    }

    @Test
    public void theLookupCachesAreFiles() {
        ModelParameters p = new ModelParameters().setLookupCacheStatic("/s.bin").setLookupCacheDynamic("/d.bin");
        assertThat(p.parameters.get("--lookup-cache-static"), is("/s.bin"));
        assertThat(p.parameters.get("--lookup-cache-dynamic"), is("/d.bin"));
        assertThrows(IllegalArgumentException.class, () -> new ModelParameters().setLookupCacheStatic(""));
        assertThrows(IllegalArgumentException.class, () -> new ModelParameters().setLookupCacheDynamic(""));
    }
}
