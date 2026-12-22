// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.parameters;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.containsString;
import static org.hamcrest.Matchers.endsWith;
import static org.hamcrest.Matchers.hasKey;
import static org.hamcrest.Matchers.is;
import static org.hamcrest.Matchers.not;
import static org.hamcrest.Matchers.notNullValue;
import static org.hamcrest.Matchers.nullValue;
import static org.hamcrest.Matchers.sameInstance;
import static org.hamcrest.Matchers.startsWith;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import net.ladenthin.llama.ClaudeGenerated;
import net.ladenthin.llama.args.ContinuationMode;
import net.ladenthin.llama.args.MiroStat;
import net.ladenthin.llama.args.ReasoningFormat;
import net.ladenthin.llama.args.Sampler;
import net.ladenthin.llama.value.Pair;
import org.junit.jupiter.api.Test;

@ClaudeGenerated(
        purpose = "Verify that every InferenceParameters wither correctly stores its value in the "
                + "internal JSON parameter map, that the toJsonString helper properly escapes all "
                + "special characters (backslash, double-quote, newline, tab, CR, '</' sequence), "
                + "that collection-based withers (logit bias, disable tokens, stop strings, samplers) "
                + "produce correctly formatted JSON arrays, and that withMessages enforces the "
                + "'user'/'assistant'-only role contract.")
public class InferenceParametersTest {

    // -------------------------------------------------------------------------
    // Constructor / prompt
    // -------------------------------------------------------------------------

    @Test
    public void testConstructorSetsPrompt() {
        InferenceParameters params = new InferenceParameters("hello");
        assertThat(params.parameters, hasKey("prompt"));
        assertThat(params.parameters.get("prompt"), is("\"hello\""));
    }

    @Test
    public void testConstructorWithEmptyPrompt() {
        InferenceParameters params = new InferenceParameters("");
        assertThat(params.parameters.get("prompt"), is("\"\""));
    }

    @Test
    public void testSetPromptOverrides() {
        InferenceParameters params = new InferenceParameters("first");
        params = params.withPrompt("second");
        assertThat(params.parameters.get("prompt"), is("\"second\""));
    }

    // -------------------------------------------------------------------------
    // Basic scalar setters
    // -------------------------------------------------------------------------

    @Test
    public void testSetNPredict() {
        InferenceParameters params = new InferenceParameters("").withNPredict(42);
        assertThat(params.parameters.get("n_predict"), is("42"));
    }

    @Test
    public void testSetSsePingInterval() {
        InferenceParameters params = new InferenceParameters("").withSsePingInterval(1);
        assertThat(params.parameters.get("sse_ping_interval"), is("1"));
        // -1 disables pings and must be accepted (the schema's hard lower bound is -1).
        assertThat(
                InferenceParameters.empty().withSsePingInterval(-1).parameters.get("sse_ping_interval"), is("-1"));
    }

    @Test
    public void testAdditionalCompletionScalarsFromB9864Audit() {
        // Plain scalars honored by eval_llama_cmpl_schema but previously not surfaced as withers.
        assertThat(
                InferenceParameters.empty().withXtcProbability(0.5f).parameters.get("xtc_probability"), is("0.5"));
        assertThat(InferenceParameters.empty().withXtcThreshold(0.1f).parameters.get("xtc_threshold"), is("0.1"));
        assertThat(InferenceParameters.empty().withNDiscard(64).parameters.get("n_discard"), is("64"));
        assertThat(InferenceParameters.empty().withNIndent(4).parameters.get("n_indent"), is("4"));
        assertThat(
                InferenceParameters.empty().withTMaxPredictMs(2000).parameters.get("t_max_predict_ms"), is("2000"));
        assertThat(
                InferenceParameters.empty()
                        .withPostSamplingProbs(true)
                        .parameters
                        .get("post_sampling_probs"),
                is("true"));
        assertThat(
                InferenceParameters.empty().withTimingsPerToken(true).parameters.get("timings_per_token"), is("true"));
        assertThat(InferenceParameters.empty().withReturnTokens(true).parameters.get("return_tokens"), is("true"));
        assertThat(InferenceParameters.empty().withVerbose(true).parameters.get("verbose"), is("true"));
    }

    @Test
    public void withResponseFieldsWritesTheProjectionAsAStringArray() {
        assertThat(
                InferenceParameters.empty()
                        .withResponseFields("stopping_word", "timings/predicted_n")
                        .parameters
                        .get("response_fields"),
                is("[\"stopping_word\",\"timings/predicted_n\"]"));
        InferenceParameters empty = InferenceParameters.empty();
        assertThat(empty.withResponseFields(), is(empty));
    }

    @Test
    public void testSetCacheReuse() {
        InferenceParameters params = InferenceParameters.empty().withCacheReuse(256);
        assertThat(params.parameters.get("n_cache_reuse"), is("256"));
        assertThrows(IllegalArgumentException.class, () -> params.withCacheReuse(-1));
    }

    @Test
    public void testSetSlotId() {
        InferenceParameters params = InferenceParameters.empty().withSlotId(2);
        assertThat(params.parameters.get("id_slot"), is("2"));
        assertThrows(IllegalArgumentException.class, () -> params.withSlotId(-1));
    }

    @Test
    public void testNaNFloatRejected() {
        // NaN/Infinity would serialize to "NaN"/"Infinity" — invalid JSON the native parser rejects.
        assertThrows(IllegalArgumentException.class, () -> new InferenceParameters("").withTemperature(Float.NaN));
    }

    @Test
    public void testInfiniteFloatRejected() {
        assertThrows(
                IllegalArgumentException.class, () -> new InferenceParameters("").withTopP(Float.POSITIVE_INFINITY));
    }

    @Test
    public void testWithPromptHints() {
        assertThat(new InferenceParameters("").withPromptHints(false).parameters.get("prompt_hints"), is("false"));
        assertThat(new InferenceParameters("").withPromptHints(true).parameters.get("prompt_hints"), is("true"));
    }

    @Test
    public void testSetParallelToolCalls() {
        InferenceParameters params = new InferenceParameters("").withParallelToolCalls(false);
        assertThat(params.parameters.get("parallel_tool_calls"), is("false"));
    }

    @Test
    public void testSetTemperature() {
        InferenceParameters params = new InferenceParameters("").withTemperature(0.5f);
        assertThat(params.parameters.get("temperature"), is("0.5"));
    }

    @Test
    public void testSetTopK() {
        InferenceParameters params = new InferenceParameters("").withTopK(10);
        assertThat(params.parameters.get("top_k"), is("10"));
    }

    @Test
    public void testSetTopP() {
        InferenceParameters params = new InferenceParameters("").withTopP(0.9f);
        assertThat(params.parameters.get("top_p"), is("0.9"));
    }

    @Test
    public void testSetMinP() {
        InferenceParameters params = new InferenceParameters("").withMinP(0.1f);
        assertThat(params.parameters.get("min_p"), is("0.1"));
    }

    @Test
    public void testSetTypicalP() {
        InferenceParameters params = new InferenceParameters("").withTypicalP(0.8f);
        assertThat(params.parameters.get("typical_p"), is("0.8"));
    }

    @Test
    public void testSetRepeatLastN() {
        InferenceParameters params = new InferenceParameters("").withRepeatLastN(64);
        assertThat(params.parameters.get("repeat_last_n"), is("64"));
    }

    @Test
    public void testSetRepeatPenalty() {
        InferenceParameters params = new InferenceParameters("").withRepeatPenalty(1.1f);
        assertThat(params.parameters.get("repeat_penalty"), is("1.1"));
    }

    @Test
    public void testSetFrequencyPenalty() {
        InferenceParameters params = new InferenceParameters("").withFrequencyPenalty(0.2f);
        assertThat(params.parameters.get("frequency_penalty"), is("0.2"));
    }

    @Test
    public void testSetPresencePenalty() {
        InferenceParameters params = new InferenceParameters("").withPresencePenalty(0.3f);
        assertThat(params.parameters.get("presence_penalty"), is("0.3"));
    }

    @Test
    public void testSetSeed() {
        InferenceParameters params = new InferenceParameters("").withSeed(1234);
        assertThat(params.parameters.get("seed"), is("1234"));
    }

    @Test
    public void testSetNProbs() {
        InferenceParameters params = new InferenceParameters("").withNProbs(5);
        assertThat(params.parameters.get("n_probs"), is("5"));
    }

    @Test
    public void testSetMinKeep() {
        InferenceParameters params = new InferenceParameters("").withMinKeep(2);
        assertThat(params.parameters.get("min_keep"), is("2"));
    }

    @Test
    public void testSetAdaptiveTargetAndDecay() {
        InferenceParameters params = new InferenceParameters("")
                .withSamplers(Sampler.TOP_K, Sampler.ADAPTIVE_P)
                .withAdaptiveTarget(0.5f)
                .withAdaptiveDecay(0.9f);
        assertThat(params.parameters.get("samplers"), is("[\"top_k\",\"adaptive_p\"]"));
        assertThat(params.parameters.get("adaptive_target"), is("0.5"));
        assertThat(params.parameters.get("adaptive_decay"), is("0.9"));
        // negative disables the sampler, the upper end and both ends of the decay are allowed
        assertThat(
                new InferenceParameters("").withAdaptiveTarget(-1.0f).parameters.get("adaptive_target"), is("-1.0"));
        assertThat(
                new InferenceParameters("").withAdaptiveTarget(1.0f).parameters.get("adaptive_target"), is("1.0"));
        assertThat(
                new InferenceParameters("").withAdaptiveDecay(0.0f).parameters.get("adaptive_decay"), is("0.0"));
        assertThat(
                new InferenceParameters("").withAdaptiveDecay(0.99f).parameters.get("adaptive_decay"), is("0.99"));
    }

    @Test
    public void testSetAdaptiveTargetAndDecayRefuseWhatTheServerRefuses() {
        InferenceParameters base = new InferenceParameters("");
        assertThrows(IllegalArgumentException.class, () -> base.withAdaptiveTarget(1.01f));
        assertThrows(IllegalArgumentException.class, () -> base.withAdaptiveTarget(Float.NaN));
        assertThrows(IllegalArgumentException.class, () -> base.withAdaptiveDecay(-0.01f));
        assertThrows(IllegalArgumentException.class, () -> base.withAdaptiveDecay(0.995f));
        assertThrows(IllegalArgumentException.class, () -> base.withAdaptiveDecay(Float.NaN));
    }

    @Test
    public void testSetBackendSampling() {
        assertThat(
                new InferenceParameters("").withBackendSampling(true).parameters.get("backend_sampling"), is("true"));
        assertThat(
                new InferenceParameters("")
                        .withBackendSampling(false)
                        .parameters
                        .get("backend_sampling"),
                is("false"));
    }

    @Test
    public void testSetLoraAdaptersInIdOrder() {
        Map<Integer, Float> scales = new HashMap<>();
        scales.put(2, 0.25f);
        scales.put(0, 1.0f);
        InferenceParameters params = new InferenceParameters("").withLoraAdapters(scales);
        assertThat(params.parameters.get("lora"), is("[{\"id\":0,\"scale\":1.0},{\"id\":2,\"scale\":0.25}]"));
    }

    @Test
    public void testSetLoraAdaptersEmptyIsANoOp() {
        InferenceParameters params = new InferenceParameters("");
        assertThat(params.withLoraAdapters(Collections.emptyMap()), sameInstance(params));
    }

    @Test
    public void testSetLoraAdaptersRefusesANegativeIdAndAScaleThatIsNotFinite() {
        InferenceParameters base = new InferenceParameters("");
        assertThrows(IllegalArgumentException.class, () -> base.withLoraAdapters(Collections.singletonMap(-1, 1.0f)));
        assertThrows(
                IllegalArgumentException.class, () -> base.withLoraAdapters(Collections.singletonMap(0, Float.NaN)));
        assertThrows(
                IllegalArgumentException.class,
                () -> base.withLoraAdapters(Collections.singletonMap(0, Float.POSITIVE_INFINITY)));
    }

    @Test
    public void testSetPreservedTokens() {
        InferenceParameters params = new InferenceParameters("").withPreservedTokens("<tool_call>", "</tool_call>");
        assertThat(params.parameters.get("preserved_tokens"), is("[\"<tool_call>\",\"</tool_call>\"]"));
        assertThat(params.withPreservedTokens(), sameInstance(params));
    }

    @Test
    public void testSetNKeep() {
        InferenceParameters params = new InferenceParameters("").withNKeep(-1);
        assertThat(params.parameters.get("n_keep"), is("-1"));
    }

    @Test
    public void testSetCachePrompt() {
        InferenceParameters params = new InferenceParameters("").withCachePrompt(true);
        assertThat(params.parameters.get("cache_prompt"), is("true"));
    }

    @Test
    public void testSetIgnoreEos() {
        InferenceParameters params = new InferenceParameters("").withIgnoreEos(true);
        assertThat(params.parameters.get("ignore_eos"), is("true"));
    }

    @Test
    public void testSetDynamicTemperatureRange() {
        InferenceParameters params = new InferenceParameters("").withDynamicTemperatureRange(0.5f);
        assertThat(params.parameters.get("dynatemp_range"), is("0.5"));
    }

    @Test
    public void testSetDynamicTemperatureExponent() {
        InferenceParameters params = new InferenceParameters("").withDynamicTemperatureExponent(2.0f);
        assertThat(params.parameters.get("dynatemp_exponent"), is("2.0"));
    }

    // -------------------------------------------------------------------------
    // String setters (JSON-escaped)
    // -------------------------------------------------------------------------

    @Test
    public void testSetInputPrefix() {
        InferenceParameters params = new InferenceParameters("").withInputPrefix("prefix");
        assertThat(params.parameters.get("input_prefix"), is("\"prefix\""));
    }

    @Test
    public void testSetInputSuffix() {
        InferenceParameters params = new InferenceParameters("").withInputSuffix("suffix");
        assertThat(params.parameters.get("input_suffix"), is("\"suffix\""));
    }

    @Test
    public void testSetGrammar() {
        InferenceParameters params = new InferenceParameters("").withGrammar("root ::= \"a\"");
        assertThat(params.parameters.get("grammar"), is("\"root ::= \\\"a\\\"\""));
    }

    @Test
    public void testSetJsonSchemaStoresVerbatim() {
        String schema = "{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\"}},\"required\":[\"name\"]}";
        InferenceParameters params = new InferenceParameters("").withJsonSchema(schema);
        assertThat(params.parameters.get("json_schema"), is(schema));
        assertThat(params.toJson(), containsString("\"json_schema\":" + schema));
    }

    // -------------------------------------------------------------------------
    // Raw-JSON entry points reject a fragment that is not exactly one JSON value
    // -------------------------------------------------------------------------

    /**
     * The request body used to be assembled by string concatenation over the parameter map, so a
     * caller-supplied fragment was spliced in verbatim. A fragment carrying a top-level comma
     * therefore injected SIBLING fields, and because the native parser resolves duplicate keys
     * last-wins, the injected value won over one the application had already set:
     *
     * <pre>
     * withNPredict(16).withResponseFormat("{\"type\":\"json_object\"}, \"n_predict\": 999999")
     *   -&gt; {"n_predict": 16, "response_format": {...}, "n_predict": 999999}
     *   -&gt; the server reads n_predict = 999999
     * </pre>
     *
     * <p>Every fragment is now parsed with FAIL_ON_TRAILING_TOKENS, so this fails at the call site
     * that introduced it. Plain readTree would NOT be enough: it parses the first value and ignores
     * the rest, which would silently truncate the fragment instead of rejecting it.
     */
    @Test
    public void rawJsonEntryPointsRejectTrailingTokens() {
        String injection = "{\"type\":\"json_object\"}, \"n_predict\": 999999";
        assertThrows(
                IllegalArgumentException.class,
                () -> InferenceParameters.empty().withResponseFormat(injection));
        assertThrows(
                IllegalArgumentException.class,
                () -> InferenceParameters.empty().withJsonSchema(injection));
        assertThrows(
                IllegalArgumentException.class,
                () -> InferenceParameters.empty().withStreamOptions(injection));
        assertThrows(
                IllegalArgumentException.class,
                () -> InferenceParameters.empty().withMessagesJson("[], \"n_predict\": 999999"));
        assertThrows(
                IllegalArgumentException.class,
                () -> InferenceParameters.empty().withToolsJson("[], \"n_predict\": 999999"));
    }

    /** The rejection names the offending key, so the caller knows which argument to fix. */
    @Test
    public void rawJsonRejectionNamesTheKey() {
        IllegalArgumentException e = assertThrows(
                IllegalArgumentException.class,
                () -> InferenceParameters.empty().withResponseFormat("{} , 1"));
        assertThat(e.getMessage(), containsString("response_format"));
    }

    /** A malformed fragment is rejected too, not only a well-formed one with trailing text. */
    @Test
    public void rawJsonEntryPointsRejectMalformedFragments() {
        assertThrows(
                IllegalArgumentException.class,
                () -> InferenceParameters.empty().withJsonSchema("{unclosed"));
    }

    /** A legitimate fragment still round-trips unchanged -- the guard must not cost functionality. */
    @Test
    public void rawJsonEntryPointsAcceptWellFormedFragments() {
        String schema = "{\"type\":\"object\"}";
        InferenceParameters params = InferenceParameters.empty().withJsonSchema(schema);
        assertThat(params.parameters.get("json_schema"), is(schema));
    }

    @Test
    public void testSetChatTemplateKwargs() {
        java.util.Map<String, String> kwargs = new java.util.LinkedHashMap<>();
        kwargs.put("enable_thinking", "true");
        kwargs.put("max_tokens", "1024");
        InferenceParameters params = new InferenceParameters("").withChatTemplateKwargs(kwargs);
        String value = params.parameters.get("chat_template_kwargs");
        assertThat(value, is(notNullValue()));
        assertThat(value, containsString("\"enable_thinking\":true"));
        assertThat(value, containsString("\"max_tokens\":1024"));
    }

    @Test
    public void aChatTemplateKwargHoldingTwoValuesIsKeptAsText() {
        // used to become its first value: "true false" reached the template as true
        java.util.Map<String, String> kwargs = java.util.Collections.singletonMap("enable_thinking", "true false");
        assertThat(
                new InferenceParameters("")
                        .withChatTemplateKwargs(kwargs)
                        .parameters
                        .get("chat_template_kwargs"),
                is("{\"enable_thinking\":\"true false\"}"));
        assertThat(
                new ModelParameters().setChatTemplateKwargs(kwargs).parameters.get("--chat-template-kwargs"),
                is("{\"enable_thinking\":\"true false\"}"));
    }

    @Test
    public void testSetChatTemplateKwargsEmpty() {
        java.util.Map<String, String> kwargs = new java.util.LinkedHashMap<>();
        InferenceParameters params = new InferenceParameters("").withChatTemplateKwargs(kwargs);
        assertThat(params.parameters.get("chat_template_kwargs"), is("{}"));
    }

    // -------------------------------------------------------------------------
    // setTopNSigma
    // -------------------------------------------------------------------------

    @Test
    public void testSetTopNSigmaEnabled() {
        InferenceParameters params = new InferenceParameters("").withTopNSigma(2.0f);
        assertThat(params.parameters.get("top_n_sigma"), is("2.0"));
    }

    @Test
    public void testSetTopNSigmaDisabled() {
        InferenceParameters params = new InferenceParameters("").withTopNSigma(-1.0f);
        assertThat(params.parameters.get("top_n_sigma"), is("-1.0"));
    }

    // -------------------------------------------------------------------------
    // ReasoningFormat / ReasoningBudgetTokens
    // -------------------------------------------------------------------------

    @Test
    public void testSetReasoningEffortWritesTheOpenAiField() {
        InferenceParameters params = new InferenceParameters("").withReasoningEffort("none");
        assertThat(params.parameters.get("reasoning_effort"), is("\"none\""));
        assertThat(params.parameters.containsKey("chat_template_kwargs"), is(false));
    }

    @Test
    public void testSetReasoningEffortReplacesTheLevelAndKeepsTheOriginal() {
        InferenceParameters low = new InferenceParameters("").withReasoningEffort("low");
        InferenceParameters high = low.withReasoningEffort("high");
        assertThat(high.parameters.get("reasoning_effort"), is("\"high\""));
        assertThat(low.parameters.get("reasoning_effort"), is("\"low\""));
    }

    @Test
    public void testSetReasoningFormatNone() {
        InferenceParameters params = new InferenceParameters("").withReasoningFormat(ReasoningFormat.NONE);
        assertThat(params.parameters.get("reasoning_format"), is("\"none\""));
    }

    @Test
    public void testSetReasoningFormatAuto() {
        InferenceParameters params = new InferenceParameters("").withReasoningFormat(ReasoningFormat.AUTO);
        assertThat(params.parameters.get("reasoning_format"), is("\"auto\""));
    }

    @Test
    public void testSetReasoningFormatDeepseek() {
        InferenceParameters params = new InferenceParameters("").withReasoningFormat(ReasoningFormat.DEEPSEEK);
        assertThat(params.parameters.get("reasoning_format"), is("\"deepseek\""));
    }

    @Test
    public void testSetReasoningFormatDeepseekLegacy() {
        InferenceParameters params = new InferenceParameters("").withReasoningFormat(ReasoningFormat.DEEPSEEK_LEGACY);
        assertThat(params.parameters.get("reasoning_format"), is("\"deepseek-legacy\""));
    }

    @Test
    public void testSetReasoningBudgetTokensPositive() {
        InferenceParameters params = new InferenceParameters("").withReasoningBudgetTokens(512);
        assertThat(params.parameters.get("reasoning_budget_tokens"), is("512"));
    }

    @Test
    public void testSetReasoningBudgetTokensZero() {
        InferenceParameters params = new InferenceParameters("").withReasoningBudgetTokens(0);
        assertThat(params.parameters.get("reasoning_budget_tokens"), is("0"));
    }

    @Test
    public void testSetReasoningBudgetTokensDisabled() {
        InferenceParameters params = new InferenceParameters("").withReasoningBudgetTokens(-1);
        assertThat(params.parameters.get("reasoning_budget_tokens"), is("-1"));
    }

    @Test
    public void testSetReasoningBudgetStartTag() {
        InferenceParameters params = new InferenceParameters("").withReasoningBudgetStartTag("<think>");
        assertThat(params.parameters.get("reasoning_budget_start_tag"), is("\"<think>\""));
    }

    @Test
    public void testSetReasoningBudgetEndTags() {
        InferenceParameters params = new InferenceParameters("").withReasoningBudgetEndTags("</think>", "\"done\"");
        assertThat(params.parameters.get("reasoning_budget_end_tags"), is("[\"</think>\",\"\\\"done\\\"\"]"));
    }

    @Test
    public void testSetReasoningBudgetMessage() {
        InferenceParameters params = new InferenceParameters("").withReasoningBudgetMessage("Time is up.");
        assertThat(params.parameters.get("reasoning_budget_message"), is("\"Time is up.\""));
    }

    @Test
    public void testAnEmptyMessageForcesTheBareEndTag() {
        InferenceParameters params = new InferenceParameters("").withReasoningBudgetMessage("");
        assertThat(params.parameters.get("reasoning_budget_message"), is("\"\""));
    }

    @Test
    public void testReasoningBudgetTagsMustNotBeEmpty() {
        InferenceParameters params = new InferenceParameters("");
        assertThrows(IllegalArgumentException.class, () -> params.withReasoningBudgetStartTag(""));
        assertThrows(IllegalArgumentException.class, () -> params.withReasoningBudgetEndTags());
        assertThrows(IllegalArgumentException.class, () -> params.withReasoningBudgetEndTags("</think>", ""));
        assertThat(params.parameters, not(hasKey("reasoning_budget_start_tag")));
        assertThat(params.parameters, not(hasKey("reasoning_budget_end_tags")));
    }

    @Test
    public void testReasoningBudgetTagWithersReturnNewInstance() {
        InferenceParameters params = new InferenceParameters("");
        assertThat(params.withReasoningBudgetStartTag("<think>"), is(not(sameInstance(params))));
        assertThat(params.withReasoningBudgetEndTags("</think>"), is(not(sameInstance(params))));
        assertThat(params.withReasoningBudgetMessage("m"), is(not(sameInstance(params))));
        assertThat(params.parameters, not(hasKey("reasoning_budget_message")));
    }

    @Test
    public void testSetContinueFinalMessageTrue() {
        InferenceParameters params = new InferenceParameters("").withContinueFinalMessage(true);
        assertThat(params.parameters.get("continue_final_message"), is("true"));
    }

    @Test
    public void testSetContinueFinalMessageFalse() {
        InferenceParameters params = new InferenceParameters("").withContinueFinalMessage(false);
        assertThat(params.parameters.get("continue_final_message"), is("false"));
        // nothing to continue: the generation prompt stays the server's default
        assertThat(params.parameters, not(hasKey("add_generation_prompt")));
    }

    /**
     * llama.cpp refuses a request that continues the final message and adds a generation prompt
     * ("Cannot set both add_generation_prompt and continue_final_message to true."), and the generation
     * prompt is on unless the request turns it off: a continuation set through this API failed every
     * chat request until it turned the prompt off too.
     */
    @Test
    public void continuingTheFinalMessageTurnsTheGenerationPromptOff() {
        assertThat(
                new InferenceParameters("")
                        .withContinueFinalMessage(true)
                        .parameters
                        .get("add_generation_prompt"),
                is("false"));
        assertThat(
                new InferenceParameters("")
                        .withContinueFinalMessage(ContinuationMode.CONTENT)
                        .parameters
                        .get("add_generation_prompt"),
                is("false"));
        assertThat(
                new InferenceParameters("")
                        .withContinueFinalMessage(ContinuationMode.REASONING_CONTENT)
                        .parameters
                        .get("add_generation_prompt"),
                is("false"));
    }

    @Test
    public void theGenerationPromptCanBeSetOnItsOwn() {
        assertThat(
                new InferenceParameters("")
                        .withAddGenerationPrompt(false)
                        .parameters
                        .get("add_generation_prompt"),
                is("false"));
        assertThat(
                new InferenceParameters("")
                        .withAddGenerationPrompt(true)
                        .parameters
                        .get("add_generation_prompt"),
                is("true"));
    }

    @Test
    public void testSetContinueFinalMessageReasoningContent() {
        InferenceParameters params =
                new InferenceParameters("").withContinueFinalMessage(ContinuationMode.REASONING_CONTENT);
        assertThat(params.parameters.get("continue_final_message"), is("\"reasoning_content\""));
    }

    @Test
    public void testSetContinueFinalMessageContent() {
        InferenceParameters params = new InferenceParameters("").withContinueFinalMessage(ContinuationMode.CONTENT);
        assertThat(params.parameters.get("continue_final_message"), is("\"content\""));
    }

    // -------------------------------------------------------------------------
    // MiroStat
    // -------------------------------------------------------------------------

    @Test
    public void testSetMiroStatDisabled() {
        InferenceParameters params = new InferenceParameters("").withMiroStat(MiroStat.DISABLED);
        assertThat(params.parameters.get("mirostat"), is("0"));
    }

    @Test
    public void testSetMiroStatV1() {
        InferenceParameters params = new InferenceParameters("").withMiroStat(MiroStat.V1);
        assertThat(params.parameters.get("mirostat"), is("1"));
    }

    @Test
    public void testSetMiroStatV2() {
        InferenceParameters params = new InferenceParameters("").withMiroStat(MiroStat.V2);
        assertThat(params.parameters.get("mirostat"), is("2"));
    }

    @Test
    public void testSetMiroStatTau() {
        InferenceParameters params = new InferenceParameters("").withMiroStatTau(5.0f);
        assertThat(params.parameters.get("mirostat_tau"), is("5.0"));
    }

    @Test
    public void testSetMiroStatEta() {
        InferenceParameters params = new InferenceParameters("").withMiroStatEta(0.1f);
        assertThat(params.parameters.get("mirostat_eta"), is("0.1"));
    }

    // -------------------------------------------------------------------------
    // Stop strings
    // -------------------------------------------------------------------------

    @Test
    public void testSetStopStringsSingle() {
        InferenceParameters params = new InferenceParameters("").withStopStrings("stop");
        assertThat(params.parameters.get("stop"), is("[\"stop\"]"));
    }

    @Test
    public void testSetStopStringsMultiple() {
        InferenceParameters params = new InferenceParameters("").withStopStrings("stop1", "stop2");
        assertThat(params.parameters.get("stop"), is("[\"stop1\",\"stop2\"]"));
    }

    @Test
    public void testSetStopStringsEmpty() {
        InferenceParameters params = new InferenceParameters("");
        params = params.withStopStrings();
        assertThat(params.parameters, not(hasKey("stop")));
    }

    // -------------------------------------------------------------------------
    // Samplers
    // -------------------------------------------------------------------------

    @Test
    public void testSetSamplersSingle() {
        InferenceParameters params = new InferenceParameters("").withSamplers(Sampler.TOP_K);
        assertThat(params.parameters.get("samplers"), is("[\"top_k\"]"));
    }

    @Test
    public void testSetSamplersMultiple() {
        InferenceParameters params =
                new InferenceParameters("").withSamplers(Sampler.TOP_K, Sampler.TOP_P, Sampler.TEMPERATURE);
        assertThat(params.parameters.get("samplers"), is("[\"top_k\",\"top_p\",\"temperature\"]"));
    }

    @Test
    public void testSetSamplersMinP() {
        InferenceParameters params = new InferenceParameters("").withSamplers(Sampler.MIN_P);
        assertThat(params.parameters.get("samplers"), is("[\"min_p\"]"));
    }

    @Test
    public void testSetSamplersEmpty() {
        InferenceParameters params = new InferenceParameters("");
        params = params.withSamplers();
        assertThat(params.parameters, not(hasKey("samplers")));
    }

    // -------------------------------------------------------------------------
    // Token ID bias
    // -------------------------------------------------------------------------

    @Test
    public void testSetTokenIdBias() {
        Map<Integer, Float> bias = Collections.singletonMap(15043, 1.0f);
        InferenceParameters params = new InferenceParameters("").withTokenIdBias(bias);
        String value = params.parameters.get("logit_bias");
        assertThat(value, is(notNullValue()));
        assertThat(value, containsString("15043"));
        assertThat(value, containsString("1.0"));
    }

    @Test
    public void testSetTokenIdBiasEmpty() {
        InferenceParameters params = new InferenceParameters("").withTokenIdBias(Collections.emptyMap());
        assertThat(params.parameters, not(hasKey("logit_bias")));
    }

    // -------------------------------------------------------------------------
    // Token string bias
    // -------------------------------------------------------------------------

    @Test
    public void testSetTokenBias() {
        Map<String, Float> bias = Collections.singletonMap(" Hello", 1.0f);
        InferenceParameters params = new InferenceParameters("").withTokenBias(bias);
        String value = params.parameters.get("logit_bias");
        assertThat(value, is(notNullValue()));
        assertThat(value, containsString("Hello"));
        assertThat(value, containsString("1.0"));
    }

    @Test
    public void testSetTokenBiasEmpty() {
        InferenceParameters params = new InferenceParameters("").withTokenBias(Collections.emptyMap());
        assertThat(params.parameters, not(hasKey("logit_bias")));
    }

    // -------------------------------------------------------------------------
    // Disable tokens
    // -------------------------------------------------------------------------

    @Test
    public void testDisableTokenIds() {
        InferenceParameters params = new InferenceParameters("").withDisabledTokenIds(Arrays.asList(1, 2, 3));
        String value = params.parameters.get("logit_bias");
        assertThat(value, is(notNullValue()));
        assertThat(value, containsString("false"));
        assertThat(value, containsString("1"));
    }

    @Test
    public void testDisableTokenIdsEmpty() {
        InferenceParameters params = new InferenceParameters("").withDisabledTokenIds(Collections.emptyList());
        assertThat(params.parameters, not(hasKey("logit_bias")));
    }

    @Test
    public void testDisableTokens() {
        InferenceParameters params = new InferenceParameters("").withDisabledTokens(Arrays.asList("bad", "word"));
        String value = params.parameters.get("logit_bias");
        assertThat(value, is(notNullValue()));
        assertThat(value, containsString("false"));
        assertThat(value, containsString("bad"));
    }

    @Test
    public void testDisableTokensEmpty() {
        InferenceParameters params = new InferenceParameters("").withDisabledTokens(Collections.emptyList());
        assertThat(params.parameters, not(hasKey("logit_bias")));
    }

    // -------------------------------------------------------------------------
    // setMessages
    // -------------------------------------------------------------------------

    @Test
    public void withChatMessagesKeepsToolCallsAndToolCallIds() {
        // ChatMessage.assistantToolCalls / toolResult carry the fields a tool-calling round trip needs.
        // ChatRequest added them itself, but the shared serializer behind withMessages(List<ChatMessage>)
        // wrote only role and content, so the model saw a tool turn it could not pair with its call.
        List<net.ladenthin.llama.value.ChatMessage> messages = Arrays.asList(
                net.ladenthin.llama.value.ChatMessage.assistantToolCalls(
                        "", Collections.singletonList(new net.ladenthin.llama.value.ToolCall("call_1", "f", "{}"))),
                net.ladenthin.llama.value.ChatMessage.toolResult("call_1", "42"));
        String value =
                InferenceParameters.empty().withMessages(messages).parameters.get("messages");
        assertThat(value, containsString("\"tool_calls\""));
        assertThat(value, containsString("\"tool_call_id\":\"call_1\""));
    }

    @Test
    public void testSetMessagesWithSystemAndUserMessages() {
        List<Pair<String, String>> messages = Collections.singletonList(new Pair<>("user", "Hi"));
        InferenceParameters params = new InferenceParameters("").withMessages("System msg", messages);
        String value = params.parameters.get("messages");
        assertThat(value, is(notNullValue()));
        assertThat(value, containsString("system"));
        assertThat(value, containsString("System msg"));
        assertThat(value, containsString("user"));
        assertThat(value, containsString("Hi"));
    }

    @Test
    public void testSetMessagesWithAssistantRole() {
        List<Pair<String, String>> messages =
                Arrays.asList(new Pair<>("user", "Hello"), new Pair<>("assistant", "Hi there"));
        InferenceParameters params = new InferenceParameters("").withMessages(null, messages);
        String value = params.parameters.get("messages");
        assertThat(value, is(notNullValue()));
        assertThat(value, containsString("assistant"));
        assertThat(value, containsString("Hi there"));
    }

    @Test
    public void testSetMessagesNoSystemMessage() {
        List<Pair<String, String>> messages = Collections.singletonList(new Pair<>("user", "Hello"));
        InferenceParameters params = new InferenceParameters("").withMessages(null, messages);
        String value = params.parameters.get("messages");
        assertThat(value, is(notNullValue()));
        assertThat(value, not(containsString("system")));
        assertThat(value, containsString("user"));
    }

    @Test
    public void testSetMessagesEmptySystemMessage() {
        List<Pair<String, String>> messages = Collections.singletonList(new Pair<>("user", "Hello"));
        InferenceParameters params = new InferenceParameters("").withMessages("", messages);
        String value = params.parameters.get("messages");
        assertThat(value, not(containsString("system")));
    }

    @Test
    public void testSetMessagesInvalidRole() {
        List<Pair<String, String>> messages = Collections.singletonList(new Pair<>("system", "Bad"));
        assertThrows(IllegalArgumentException.class, () -> new InferenceParameters("").withMessages(null, messages));
    }

    @Test
    public void testSetMessagesInvalidRoleOther() {
        List<Pair<String, String>> messages = Collections.singletonList(new Pair<>("admin", "Hack"));
        assertThrows(IllegalArgumentException.class, () -> new InferenceParameters("").withMessages(null, messages));
    }

    // -------------------------------------------------------------------------
    // toString (JSON output)
    // -------------------------------------------------------------------------

    @Test
    public void testToJsonContainsPrompt() {
        InferenceParameters params = new InferenceParameters("test prompt");
        String json = params.toJson();
        assertThat(json, startsWith("{"));
        assertThat(json, endsWith("}"));
        assertThat(json, containsString("\"prompt\""));
        assertThat(json, containsString("\"test prompt\""));
    }

    /**
     * toString() is a debug view, not the wire document: it must name the keys that are set and
     * must NOT carry their values, so a log line built from a parameter set cannot leak the prompt,
     * the message history or the tool definitions. It must also not be valid JSON, so a caller who
     * used to hand toString() to the native layer fails at the parser instead of silently sending
     * a different body.
     */
    @Test
    public void testToStringRedactsValuesAndIsNotJson() {
        InferenceParameters params = new InferenceParameters("a very secret prompt").withTopK(20);
        String debug = params.toString();
        assertThat(debug, containsString("prompt"));
        assertThat(debug, containsString("top_k"));
        assertThat(debug, containsString("redacted"));
        assertThat(debug, not(containsString("a very secret prompt")));
        assertThat(debug, not(startsWith("{")));
    }

    @Test
    public void testToJsonWithMultipleParams() {
        InferenceParameters params =
                new InferenceParameters("p").withTemperature(0.7f).withTopK(20);
        String json = params.toJson();
        assertThat(json, containsString("\"temperature\""));
        assertThat(json, containsString("\"top_k\""));
    }

    // -------------------------------------------------------------------------
    // toJsonString special character escaping
    // -------------------------------------------------------------------------

    @Test
    public void testToJsonStringEscapesBackslash() {
        InferenceParameters params = new InferenceParameters("path\\to\\file");
        assertThat(params.parameters.get("prompt"), is("\"path\\\\to\\\\file\""));
    }

    @Test
    public void testToJsonStringEscapesDoubleQuote() {
        InferenceParameters params = new InferenceParameters("say \"hi\"");
        assertThat(params.parameters.get("prompt"), is("\"say \\\"hi\\\"\""));
    }

    @Test
    public void testToJsonStringEscapesNewline() {
        InferenceParameters params = new InferenceParameters("line1\nline2");
        assertThat(params.parameters.get("prompt"), is("\"line1\\nline2\""));
    }

    @Test
    public void testToJsonStringEscapesTab() {
        InferenceParameters params = new InferenceParameters("col1\tcol2");
        assertThat(params.parameters.get("prompt"), is("\"col1\\tcol2\""));
    }

    @Test
    public void testToJsonStringEscapesCarriageReturn() {
        InferenceParameters params = new InferenceParameters("a\rb");
        assertThat(params.parameters.get("prompt"), is("\"a\\rb\""));
    }

    @Test
    public void testPromptNullClearsAnEarlierValue() {
        InferenceParameters params = InferenceParameters.empty().withPrompt("x").withPrompt(null);
        assertThat(params.parameters, not(hasKey("prompt")));
    }

    @Test
    public void testInputPrefixNullClearsAnEarlierValue() {
        InferenceParameters params =
                InferenceParameters.empty().withInputPrefix("x").withInputPrefix(null);
        assertThat(params.parameters, not(hasKey("input_prefix")));
    }

    @Test
    public void testInputSuffixNullClearsAnEarlierValue() {
        InferenceParameters params =
                InferenceParameters.empty().withInputSuffix("x").withInputSuffix(null);
        assertThat(params.parameters, not(hasKey("input_suffix")));
    }

    @Test
    public void testGrammarNullClearsAnEarlierValue() {
        InferenceParameters params =
                InferenceParameters.empty().withGrammar("x").withGrammar(null);
        assertThat(params.parameters, not(hasKey("grammar")));
    }

    @Test
    public void aNamedFunctionIsTheChatApisToolChoiceObject() {
        // llama.cpp reads the object since b12731 (#31564); the name is JSON-escaped
        InferenceParameters params = InferenceParameters.empty().withToolChoiceFunction("get_\"time\"");
        assertThat(
                params.parameters.get("tool_choice"),
                is("{\"type\":\"function\",\"function\":{\"name\":\"get_\\\"time\\\"\"}}"));
        // it replaces the hint, and the hint replaces it
        assertThat(
                InferenceParameters.empty()
                        .withToolChoice("auto")
                        .withToolChoiceFunction("f")
                        .parameters
                        .get("tool_choice"),
                is("{\"type\":\"function\",\"function\":{\"name\":\"f\"}}"));
        assertThat(params.withToolChoice("none").parameters.get("tool_choice"), is("\"none\""));
        IllegalArgumentException e = assertThrows(
                IllegalArgumentException.class,
                () -> InferenceParameters.empty().withToolChoiceFunction(""));
        assertThat(e.getMessage(), is("tool_choice of type 'function' needs the function's name (got '')"));
    }

    @Test
    public void allowedToolsIsTheChatApisAllowedToolsObject() {
        assertThat(
                InferenceParameters.empty()
                        .withAllowedTools("required", "f", "g")
                        .parameters
                        .get("tool_choice"),
                is("{\"type\":\"allowed_tools\",\"allowed_tools\":{\"mode\":\"required\",\"tools\":["
                        + "{\"type\":\"function\",\"function\":{\"name\":\"f\"}},"
                        + "{\"type\":\"function\",\"function\":{\"name\":\"g\"}}]}}"));
        // an empty auto set is upstream's "none"; it is sent as given
        assertThat(
                InferenceParameters.empty().withAllowedTools("auto").parameters.get("tool_choice"),
                is("{\"type\":\"allowed_tools\",\"allowed_tools\":{\"mode\":\"auto\",\"tools\":[]}}"));
        String[][] refused = {
            {"none", "f", "allowed_tools mode must be auto or required (got none)"},
            {
                "required",
                null,
                "Required allowed_tools must contain at least one function (got mode required and no names)"
            },
            {"auto", "", "allowed_tools entries need the function's name (got [])"},
        };
        for (String[] c : refused) {
            String[] names = c[1] == null ? new String[0] : new String[] {c[1]};
            IllegalArgumentException e = assertThrows(
                    IllegalArgumentException.class,
                    () -> InferenceParameters.empty().withAllowedTools(c[0], names));
            assertThat(e.getMessage(), is(c[2]));
        }
    }

    @Test
    public void testToolChoiceNullClearsAnEarlierValue() {
        InferenceParameters params =
                InferenceParameters.empty().withToolChoice("x").withToolChoice(null);
        assertThat(params.parameters, not(hasKey("tool_choice")));
    }

    @Test
    public void testToJsonStringNull() {
        // toJsonString(null) returns null — only used internally but verify via grammar
        InferenceParameters params = new InferenceParameters("");
        params = params.withGrammar(null);
        assertThat(params.parameters.get("grammar"), is(nullValue()));
    }

    @Test
    public void testToJsonStringSlashNotEscaped() {
        // Jackson does not escape '/' — forward slashes are passed through verbatim
        InferenceParameters params = new InferenceParameters("</script>");
        String value = params.parameters.get("prompt");
        assertThat(value, containsString("</script>"));
        assertThat(value, not(containsString("<\\/")));
    }

    // -------------------------------------------------------------------------
    // Builder chaining returns a new instance (immutable wither semantics)
    // -------------------------------------------------------------------------

    @Test
    public void testBuilderChainingReturnsNewInstance() {
        InferenceParameters params = new InferenceParameters("");
        assertThat(params.withTemperature(0.5f), is(not(sameInstance(params))));
        assertThat(params.withTopK(10), is(not(sameInstance(params))));
        assertThat(params.withNPredict(5), is(not(sameInstance(params))));
    }

    // -------------------------------------------------------------------------
    // Stream (package-private)
    // -------------------------------------------------------------------------

    @Test
    public void testSetStreamTrue() {
        InferenceParameters params = new InferenceParameters("").withStream(true);
        assertThat(params.parameters.get("stream"), is("true"));
    }

    @Test
    public void testSetStreamFalse() {
        InferenceParameters params = new InferenceParameters("").withStream(false);
        assertThat(params.parameters.get("stream"), is("false"));
    }

    // -------------------------------------------------------------------------
    // Multiple logit bias entries (ordering independent check)
    // -------------------------------------------------------------------------

    @Test
    public void testSetTokenIdBiasMultiple() {
        Map<Integer, Float> bias = new HashMap<>();
        bias.put(1, 0.5f);
        bias.put(2, -1.0f);
        InferenceParameters params = new InferenceParameters("").withTokenIdBias(bias);
        String value = params.parameters.get("logit_bias");
        assertThat(value, is(notNullValue()));
        assertThat(value, startsWith("["));
        assertThat(value, endsWith("]"));
        assertThat(value, containsString("1"));
        assertThat(value, containsString("2"));
    }

    // -------------------------------------------------------------------------
    // DRY (Don't Repeat Yourself) sampling
    // -------------------------------------------------------------------------

    @Test
    public void testSetDryMultiplier() {
        InferenceParameters params = new InferenceParameters("").withDryMultiplier(0.8f);
        assertThat(params.parameters.get("dry_multiplier"), is("0.8"));
    }

    @Test
    public void testSetDryBase() {
        InferenceParameters params = new InferenceParameters("").withDryBase(1.75f);
        assertThat(params.parameters.get("dry_base"), is("1.75"));
    }

    @Test
    public void testSetDryAllowedLength() {
        InferenceParameters params = new InferenceParameters("").withDryAllowedLength(2);
        assertThat(params.parameters.get("dry_allowed_length"), is("2"));
    }

    @Test
    public void testSetDryPenaltyLastN() {
        InferenceParameters params = new InferenceParameters("").withDryPenaltyLastN(512);
        assertThat(params.parameters.get("dry_penalty_last_n"), is("512"));
    }

    @Test
    public void testSetDryPenaltyLastNRejectsMinusOne() {
        // llama.cpp b10273 set the request schema's hard limits to [0, INT32_MAX]; -1 no longer means
        // "the whole context", it makes the server reject the request.
        assertThrows(IllegalArgumentException.class, () -> new InferenceParameters("").withDryPenaltyLastN(-1));
    }

    @Test
    public void testWithRepeatLastNRejectsMinusOne() {
        assertThrows(IllegalArgumentException.class, () -> new InferenceParameters("").withRepeatLastN(-1));
    }

    @Test
    public void testWithRepeatLastNAcceptsZeroAndPositive() {
        assertThat(new InferenceParameters("").withRepeatLastN(0).parameters.get("repeat_last_n"), is("0"));
        assertThat(new InferenceParameters("").withRepeatLastN(64).parameters.get("repeat_last_n"), is("64"));
    }

    @Test
    public void testSetDryPenaltyLastNDisabled() {
        InferenceParameters params = new InferenceParameters("").withDryPenaltyLastN(0);
        assertThat(params.parameters.get("dry_penalty_last_n"), is("0"));
    }

    @Test
    public void testSetDryPenaltyLastNBelowMinusOneRejected() {
        InferenceParameters params = new InferenceParameters("");
        assertThrows(IllegalArgumentException.class, () -> params.withDryPenaltyLastN(-2));
    }

    @Test
    public void testSetDrySequenceBreakersSingle() {
        InferenceParameters params = new InferenceParameters("").withDrySequenceBreakers("\n");
        assertThat(params.parameters.get("dry_sequence_breakers"), is("[\"\\n\"]"));
    }

    @Test
    public void testSetDrySequenceBreakersMultiple() {
        InferenceParameters params = new InferenceParameters("").withDrySequenceBreakers("\n", ":", "\"", "*");
        assertThat(params.parameters.get("dry_sequence_breakers"), is("[\"\\n\",\":\",\"\\\"\",\"*\"]"));
    }

    @Test
    public void testSetDrySequenceBreakersEmpty() {
        InferenceParameters params = new InferenceParameters("");
        InferenceParameters result = params.withDrySequenceBreakers();
        assertThat(params.parameters, not(hasKey("dry_sequence_breakers")));
        assertThat(result, is(sameInstance(params)));
    }

    @Test
    public void testDryDefaultsEmitNothing() {
        InferenceParameters params = new InferenceParameters("prompt");
        assertThat(params.parameters, not(hasKey("dry_multiplier")));
        assertThat(params.parameters, not(hasKey("dry_base")));
        assertThat(params.parameters, not(hasKey("dry_allowed_length")));
        assertThat(params.parameters, not(hasKey("dry_penalty_last_n")));
        assertThat(params.parameters, not(hasKey("dry_sequence_breakers")));
    }

    @Test
    public void testDryWithersReturnNewInstance() {
        InferenceParameters params = new InferenceParameters("");
        assertThat(params.withDryMultiplier(0.8f), is(not(sameInstance(params))));
        assertThat(params.withDryBase(1.75f), is(not(sameInstance(params))));
        assertThat(params.withDryAllowedLength(2), is(not(sameInstance(params))));
        assertThat(params.withDryPenaltyLastN(512), is(not(sameInstance(params))));
        assertThat(params.withDrySequenceBreakers("\n"), is(not(sameInstance(params))));
    }

    @Test
    public void withLogitBiasJson_storesTheValueAndRefusesASecondOne() throws Exception {
        String json = InferenceParameters.empty()
                .withLogitBiasJson("{\"15043\":-100}")
                .toJson();
        assertThat(
                new com.fasterxml.jackson.databind.ObjectMapper()
                        .readTree(json)
                        .path("logit_bias")
                        .path("15043")
                        .asInt(),
                is(-100));
        // one JSON value only: a sibling field cannot be injected through the fragment
        assertThrows(
                IllegalArgumentException.class,
                () -> InferenceParameters.empty().withLogitBiasJson("{}, \"n_predict\": 999999"));
    }
}
