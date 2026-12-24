// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.server;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.JsonNodeFactory;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.function.BiFunction;
import net.ladenthin.llama.args.CliArg;
import net.ladenthin.llama.args.ContinuationMode;
import net.ladenthin.llama.args.MiroStat;
import net.ladenthin.llama.args.ReasoningFormat;
import net.ladenthin.llama.args.Sampler;
import net.ladenthin.llama.parameters.InferenceParameters;
import org.jspecify.annotations.Nullable;

/**
 * Pure mapping from an OpenAI {@code /v1/chat/completions} request body to {@link InferenceParameters}.
 *
 * <p>The structural fields {@code messages} and {@code tools} are forwarded <em>verbatim</em> as raw JSON
 * so the full OpenAI shape (assistant {@code tool_calls}, {@code role:"tool"} results with
 * {@code tool_call_id}, and vision {@code image_url} content parts) round-trips untouched into the native
 * chat-template parser. {@code tool_choice} is forwarded in its string form ({@code auto}, {@code none},
 * {@code required}); a {@code tool_choice} naming one function, or OpenAI's {@code allowed_tools}, becomes
 * its mode with only the tools it allows forwarded, and any other object form ({@code custom},
 * {@code mcp}, ...) is refused (see {@link ToolChoiceRestriction}).
 * {@code parallel_tool_calls} and llama.cpp's {@code prompt_hints} are read as booleans. Sampling fields are translated to the
 * matching {@code InferenceParameters.with*} setter, as are the llama.cpp sampling extensions upstream's
 * request schema reads ({@code min_p}, {@code repeat_penalty}, {@code grammar}, ...) and the reasoning
 * controls upstream's chat
 * parser reads ({@code chat_template_kwargs}, {@code reasoning_effort}, the reasoning budget); unknown
 * fields are ignored. A number field holding anything but a JSON number is refused as upstream's request
 * schema refuses it ({@code Field 'max_tokens': type must be number, but is string}, see
 * {@link #optionalNumber}); {@code null} is the default, as there.
 *
 * <p>The {@code stream} flag is intentionally not mapped here — streaming is selected by the caller
 * ({@link net.ladenthin.llama.LlamaModel#chatComplete} forces it off,
 * {@link net.ladenthin.llama.LlamaModel#streamChatCompletion} forces it on). It is read for one check
 * only, read the way the server picks the streaming path: upstream's refusal of {@code logprobs} on a
 * streamed request with tools (see {@link #applyLogprobs}). Stateless and free of JNI and model
 * dependencies, so it is unit-testable with JSON literals alone.
 */
final class OpenAiRequestMapper {

    /** The names of the output-token cap in the order upstream's schema reads them (see {@link #readMaxTokens}). */
    private static final String[] TOKEN_CAP_FIELDS = {"n_predict", "max_completion_tokens", "max_tokens"};

    /** Upstream's {@code n_probs} for a chat request with {@code logprobs} but no {@code top_logprobs}. */
    private static final int DEFAULT_TOP_LOGPROBS = 20;

    OpenAiRequestMapper() {}

    /**
     * Translate an OpenAI chat request into {@link InferenceParameters}.
     *
     * @param request the parsed OpenAI request object
     * @return inference parameters carrying the verbatim messages and mapped sampling options
     * @throws IllegalArgumentException if {@code messages} is missing or not a non-empty array
     */
    InferenceParameters toInferenceParameters(JsonNode request) {
        JsonNode messages = request.path("messages");
        if (!messages.isArray() || messages.size() == 0) {
            throw new IllegalArgumentException("'messages' must be a non-empty array");
        }

        // cache_prompt=true reuses the slot's KV prefix across turns — the standard llama.cpp-server
        // default and what IDE clients rely on for acceptable repeated-prefix latency. OpenAI requests
        // never carry this llama.cpp-specific flag, so defaulting it here is safe.
        InferenceParameters params = InferenceParameters.empty()
                .withMessagesJson(messages.toString())
                .withCachePrompt(true);

        params = applyCommonFields(params, request);
        params = applyReasoningControls(params, request);

        params = applyLogprobs(params, request);

        // Tools are chat-only.
        JsonNode tools = request.path("tools");
        if (tools.isArray() && tools.size() > 0) {
            JsonNode toolChoice = request.path("tool_choice");
            ToolChoiceRestriction restriction =
                    ToolChoiceRestriction.parse(toolChoice, ToolChoiceRestriction.Shape.CHAT);
            if (restriction == null) {
                params = params.withToolsJson(tools.toString());
                if (toolChoice.isTextual()) {
                    params = params.withToolChoice(toolChoice.asText());
                }
            } else {
                List<String> names = new ArrayList<>();
                for (JsonNode tool : tools) {
                    names.add(tool.path("function").path("name").asText(""));
                }
                restriction.checkAgainst(names);
                ArrayNode forwarded = JsonNodeFactory.instance.arrayNode();
                for (JsonNode tool : tools) {
                    if (restriction.forwards(tool.path("function").path("name").asText(""))) {
                        forwarded.add(tool);
                    }
                }
                params = params.withToolsJson(forwarded.toString()).withToolChoice(restriction.mode());
            }
            JsonNode parallelToolCalls = request.path("parallel_tool_calls");
            if (parallelToolCalls.isBoolean()) {
                params = params.withParallelToolCalls(parallelToolCalls.asBoolean());
            }
            JsonNode promptHints = request.path("prompt_hints");
            if (promptHints.isBoolean()) {
                params = params.withPromptHints(promptHints.asBoolean());
            }
        } else {
            // without tools a choice that names any names an unknown one, which llama.cpp refuses too
            ToolChoiceRestriction restriction =
                    ToolChoiceRestriction.parse(request.path("tool_choice"), ToolChoiceRestriction.Shape.CHAT);
            if (restriction != null) {
                restriction.checkAgainst(Collections.<String>emptyList());
            }
        }

        return params;
    }

    /**
     * Apply {@code logprobs} / {@code top_logprobs} as upstream's chat parser and request schema read
     * them ({@code oaicompat_chat_params_parse} and {@code server-schema.cpp}, b11639): {@code logprobs:
     * true} is the chat form and becomes {@code n_probs = top_logprobs} (20 without it); a
     * {@code top_logprobs} without it is refused with upstream's message; a number is the schema's alias
     * of {@code n_probs} (the legacy completions form), read only without an {@code n_probs}, and any
     * other non-null value read there is refused, as upstream's schema refuses it. {@code logprobs: true}
     * on a streamed request with tools is refused with upstream's message, as upstream refuses it.
     *
     * @param params the parameters to extend
     * @param request the parsed OpenAI request object
     * @return a new instance with the probabilities applied
     * @throws IllegalArgumentException for a request upstream refuses
     */
    private static InferenceParameters applyLogprobs(InferenceParameters params, JsonNode request) {
        JsonNode logprobs = request.path("logprobs");
        JsonNode topLogprobs = request.path("top_logprobs");
        if (logprobs.isBoolean() && logprobs.asBoolean()) {
            JsonNode tools = request.path("tools");
            if (tools.isArray() && tools.size() > 0 && request.path("stream").asBoolean(false)) {
                throw new IllegalArgumentException("logprobs is not supported with tools + stream");
            }
            JsonNode count = optionalNumber(request, "top_logprobs");
            return params.withNProbs(count != null ? count.asInt() : DEFAULT_TOP_LOGPROBS);
        }
        if (!topLogprobs.isMissingNode() && !topLogprobs.isNull()) {
            throw new IllegalArgumentException("top_logprobs requires logprobs to be set to true");
        }
        JsonNode nProbs = request.path("n_probs");
        if (logprobs.isMissingNode()
                || logprobs.isNull()
                || logprobs.isBoolean()
                || (!nProbs.isMissingNode() && !nProbs.isNull())) {
            // the schema reads n_probs first, its alias only without it
            return params;
        }
        if (!logprobs.isNumber()) {
            throw new IllegalArgumentException("'logprobs' must be a boolean or a number");
        }
        return params.withNProbs(logprobs.asInt());
    }

    /**
     * Apply the sampling / KV-cache / output-shaping fields of a chat request (temperature, top_p/top_k, seed, penalties, max tokens, stop, stream_options, response_format,
     * plus the llama.cpp cache extensions). Tools and messages are handled by the caller.
     *
     * @param params the parameters to extend
     * @param request the parsed OpenAI request object
     * @return a new instance with the recognised fields applied
     */
    private InferenceParameters applyCommonFields(InferenceParameters params, JsonNode request) {
        // Upstream reads "n" as n_cmpl (several answers, hard limits [1, n_parallel]); these paths return
        // one and "n" never reaches upstream from here, so every other value is refused rather than
        // silently answered once.
        JsonNode choices = optionalNumber(request, "n");
        int answers = choices != null ? choices.asInt() : 1;
        if (answers != 1) {
            throw new IllegalArgumentException("'n' must be 1 (one answer is returned) but was " + answers);
        }
        // logit_bias as upstream's schema reads it: [token, bias] pairs or OpenAI's object form.
        JsonNode logitBias = request.path("logit_bias");
        if (logitBias.isObject() || logitBias.isArray()) {
            params = params.withLogitBiasJson(logitBias.toString());
        }
        params = withInt(params, request, "n_probs", InferenceParameters::withNProbs);
        JsonNode verbose = request.path("verbose");
        if (verbose.isBoolean()) {
            params = params.withVerbose(verbose.asBoolean());
        }
        JsonNode responseFields = request.path("response_fields");
        if (!responseFields.isMissingNode() && !responseFields.isNull()) {
            params = params.withResponseFields(stringArray(responseFields, "response_fields"));
        }
        // Preserve llama.cpp extensions when advanced clients opt into them.
        JsonNode cachePrompt = request.path("cache_prompt");
        if (cachePrompt.isBoolean()) {
            params = params.withCachePrompt(cachePrompt.asBoolean());
        }
        params = withInt(params, request, "n_cache_reuse", InferenceParameters::withCacheReuse);
        // upstream's default -1 means "any slot"; leaving the field unset is the same request.
        JsonNode slotId = optionalNumber(request, "id_slot");
        int slot = slotId != null ? slotId.asInt() : -1;
        if (slot >= 0) {
            params = params.withSlotId(slot);
        }

        params = withFloat(params, request, "temperature", InferenceParameters::withTemperature);
        params = withFloat(params, request, "top_p", InferenceParameters::withTopP);
        params = withInt(params, request, "top_k", InferenceParameters::withTopK);
        params = withInt(params, request, "seed", InferenceParameters::withSeed);
        params = withFloat(params, request, "presence_penalty", InferenceParameters::withPresencePenalty);
        params = withFloat(params, request, "frequency_penalty", InferenceParameters::withFrequencyPenalty);

        // -1 is upstream's default (the server's --predict), the same as no field, so it stays unset. Every
        // other value is forwarded: upstream's hard limits [-1, INT32_MAX] refuse -2 and below with 400, as
        // on the verbatim /v1/completions. A 0 is forwarded as upstream reads it, and the server then
        // generates one token (see withNPredict): its budget check runs only after the first token.
        int maxTokens = readMaxTokens(request);
        if (maxTokens != -1) {
            params = params.withNPredict(maxTokens);
        }

        String[] stops = readStops(request);
        if (stops.length > 0) {
            params = params.withStopStrings(stops);
        }

        params = applyLlamaCppSampling(params, request);

        // Forward stream_options verbatim (e.g. {"include_usage":true}) so the native server emits the
        // trailing usage chunk the OpenAI streaming protocol — and the Copilot custom endpoint — expect.
        JsonNode streamOptions = request.path("stream_options");
        if (streamOptions.isObject()) {
            params = params.withStreamOptions(streamOptions.toString());
        }

        // Forward response_format verbatim (json_object / json_schema) so the native server applies the
        // matching grammar constraint — the OpenAI "structured outputs" feature used by strict clients.
        JsonNode responseFormat = request.path("response_format");
        if (responseFormat.isObject()) {
            params = params.withResponseFormat(responseFormat.toString());
        }

        return params;
    }

    /**
     * Apply the llama.cpp sampling extensions upstream's request schema ({@code server-schema.cpp},
     * b11639) reads next to the OpenAI fields. {@code /v1/completions} forwards its body to that schema
     * verbatim, streamed or not; the chat paths are built here, so without these fields a chat request
     * would sample differently from a completion carrying the same fields. {@code json_schema} and
     * {@code grammar} are both forwarded: upstream's chat parser refuses a request carrying both
     * ({@code Cannot use both json_schema and grammar}, 400), the answer llama-server gives, so the mapper
     * does not decide for it.
     *
     * @param params the parameters to extend
     * @param request the parsed request object
     * @return a new instance with the recognised extensions applied
     */
    private InferenceParameters applyLlamaCppSampling(InferenceParameters params, JsonNode request) {
        params = withFloat(params, request, "min_p", InferenceParameters::withMinP);
        params = withFloat(params, request, "typical_p", InferenceParameters::withTypicalP);
        // repetition_penalty is upstream's alias (b12903), read when repeat_penalty is absent or null
        params = withFloat(
                params,
                request,
                request.hasNonNull("repeat_penalty") ? "repeat_penalty" : "repetition_penalty",
                InferenceParameters::withRepeatPenalty);
        params = withFloat(params, request, "top_n_sigma", InferenceParameters::withTopNSigma);
        params = withFloat(params, request, "xtc_probability", InferenceParameters::withXtcProbability);
        params = withFloat(params, request, "xtc_threshold", InferenceParameters::withXtcThreshold);
        params = withFloat(params, request, "dynatemp_range", InferenceParameters::withDynamicTemperatureRange);
        params = withFloat(params, request, "dynatemp_exponent", InferenceParameters::withDynamicTemperatureExponent);
        params = withInt(params, request, "repeat_last_n", InferenceParameters::withRepeatLastN);
        params = withInt(params, request, "min_keep", InferenceParameters::withMinKeep);
        params = withInt(params, request, "n_keep", InferenceParameters::withNKeep);
        JsonNode ignoreEos = request.path("ignore_eos");
        if (ignoreEos.isBoolean()) {
            params = params.withIgnoreEos(ignoreEos.asBoolean());
        }
        JsonNode grammar = request.path("grammar");
        if (grammar.isTextual()) {
            params = params.withGrammar(grammar.asText());
        }
        JsonNode jsonSchema = request.path("json_schema");
        // a boolean schema (JSON Schema 2020-12) too: true is any object on the chat path, false refused
        if (jsonSchema.isObject() || jsonSchema.isBoolean()) {
            params = params.withJsonSchema(jsonSchema.toString());
        }
        return applyLlamaCppRequestFields(params, request);
    }

    /**
     * Apply the other llama.cpp fields upstream's chat parser copies from an OpenAI chat body into the
     * request ({@code oaicompat_chat_params_parse}: "This allows user to use llama.cpp-specific params
     * like mirostat via OAI endpoint"), each through its typed setter, so a request samples here as on
     * llama-server. A value upstream refuses (mirostat outside 0..2, an unknown reasoning format, an
     * empty breaker list, a lora that is no array) is refused here; so are a sampler name this library
     * has no constant for and the samplers string form, which the typed setter cannot carry.
     *
     * @param params the parameters to extend
     * @param request the parsed request object
     * @return a new instance with the fields applied
     * @throws IllegalArgumentException for a value that cannot be applied
     */
    private static InferenceParameters applyLlamaCppRequestFields(InferenceParameters params, JsonNode request) {
        JsonNode mirostat = optionalNumber(request, "mirostat");
        if (mirostat != null) {
            // upstream's hard limits [0, 2]; the constants' wire values are "0", "1" and "2"
            params = params.withMiroStat(enumOf(MiroStat.values(), Integer.toString(mirostat.asInt()), "mirostat"));
        }
        params = withFloat(params, request, "mirostat_tau", InferenceParameters::withMiroStatTau);
        params = withFloat(params, request, "mirostat_eta", InferenceParameters::withMiroStatEta);
        params = withFloat(params, request, "dry_multiplier", InferenceParameters::withDryMultiplier);
        params = withFloat(params, request, "dry_base", InferenceParameters::withDryBase);
        params = withInt(params, request, "dry_allowed_length", InferenceParameters::withDryAllowedLength);
        params = withInt(params, request, "dry_penalty_last_n", InferenceParameters::withDryPenaltyLastN);
        JsonNode breakers = request.path("dry_sequence_breakers");
        if (!breakers.isMissingNode() && !breakers.isNull()) {
            String[] values = stringArray(breakers, "dry_sequence_breakers");
            if (values.length == 0) {
                throw new IllegalArgumentException(
                        "dry_sequence_breakers must be a non-empty array of strings but was " + breakers);
            }
            params = params.withDrySequenceBreakers(values);
        }
        JsonNode samplers = request.path("samplers");
        if (!samplers.isMissingNode() && !samplers.isNull()) {
            params = params.withSamplers(samplersOf(samplers));
        }
        params = withFloat(params, request, "adaptive_target", InferenceParameters::withAdaptiveTarget);
        params = withFloat(params, request, "adaptive_decay", InferenceParameters::withAdaptiveDecay);
        params = withBoolean(params, request, "backend_sampling", InferenceParameters::withBackendSampling);
        params = withBoolean(params, request, "post_sampling_probs", InferenceParameters::withPostSamplingProbs);
        params = withBoolean(params, request, "return_tokens", InferenceParameters::withReturnTokens);
        params = withBoolean(params, request, "timings_per_token", InferenceParameters::withTimingsPerToken);
        params = withBoolean(params, request, "add_generation_prompt", InferenceParameters::withAddGenerationPrompt);
        params = withInt(params, request, "t_max_predict_ms", InferenceParameters::withTMaxPredictMs);
        params = withInt(params, request, "n_discard", InferenceParameters::withNDiscard);
        params = withInt(params, request, "n_indent", InferenceParameters::withNIndent);
        params = withInt(params, request, "sse_ping_interval", InferenceParameters::withSsePingInterval);
        JsonNode reasoningFormat = request.path("reasoning_format");
        if (reasoningFormat.isTextual()) {
            params = params.withReasoningFormat(
                    enumOf(ReasoningFormat.values(), reasoningFormat.asText(), "reasoning_format"));
        }
        JsonNode continueFinal = request.path("continue_final_message");
        if (continueFinal.isBoolean()) {
            params = params.withContinueFinalMessage(continueFinal.asBoolean());
        } else if (continueFinal.isTextual()) {
            params = params.withContinueFinalMessage(continuationOf(continueFinal.asText()));
        }
        JsonNode preserved = request.path("preserved_tokens");
        if (!preserved.isMissingNode() && !preserved.isNull()) {
            params = params.withPreservedTokens(stringArray(preserved, "preserved_tokens"));
        }
        JsonNode lora = request.path("lora");
        if (!lora.isMissingNode() && !lora.isNull()) {
            params = params.withLoraAdapters(loraOf(lora));
        }
        return params;
    }

    /** The samplers of a request's array of names; the string form of sampler characters is refused. */
    private static Sampler[] samplersOf(JsonNode samplers) {
        if (!samplers.isArray()) {
            throw new IllegalArgumentException(
                    "'samplers' must be an array of sampler names on this server but was " + samplers);
        }
        String[] names = stringArray(samplers, "samplers");
        Sampler[] result = new Sampler[names.length];
        for (int i = 0; i < names.length; i++) {
            result[i] = enumOf(Sampler.values(), names[i], "samplers");
        }
        return result;
    }

    /** The LoRA scales of a request's {@code [{"id": n, "scale": f}, ...]}. */
    private static Map<Integer, Float> loraOf(JsonNode lora) {
        if (!lora.isArray()) {
            throw new IllegalArgumentException(
                    "'lora' must be an array of objects with 'id' and 'scale' fields but was " + lora);
        }
        Map<Integer, Float> scales = new LinkedHashMap<>();
        for (JsonNode entry : lora) {
            JsonNode id = entry.path("id");
            JsonNode scale = entry.path("scale");
            if (!id.isIntegralNumber() || !scale.isNumber()) {
                throw new IllegalArgumentException(
                        "'lora' must be an array of objects with 'id' and 'scale' fields but has " + entry);
            }
            scales.put(id.asInt(), (float) scale.asDouble());
        }
        return scales;
    }

    /** The continuation mode a request names, or a refusal. */
    private static ContinuationMode continuationOf(String text) {
        for (ContinuationMode mode : ContinuationMode.values()) {
            if (mode.getValue().equals(text)) {
                return mode;
            }
        }
        throw new IllegalArgumentException("'continue_final_message' has an unknown value: " + text);
    }

    /** The constant of {@code values} whose wire value is {@code text}, or a refusal naming the field. */
    private static <E extends Enum<E> & CliArg> E enumOf(E[] values, String text, String field) {
        for (E value : values) {
            if (value.getArgValue().equals(text)) {
                return value;
            }
        }
        throw new IllegalArgumentException("'" + field + "' has an unknown value: " + text);
    }

    /**
     * Apply {@code setter} with the request's boolean {@code field}.
     *
     * @param params the parameters to extend
     * @param request the parsed request object
     * @param field the request field
     * @param setter the matching setter
     * @return the extended parameters, or {@code params} when the field is no boolean
     */
    private static InferenceParameters withBoolean(
            InferenceParameters params,
            JsonNode request,
            String field,
            BiFunction<InferenceParameters, Boolean, InferenceParameters> setter) {
        JsonNode value = request.path(field);
        return value.isBoolean() ? setter.apply(params, value.asBoolean()) : params;
    }

    /**
     * Apply {@code setter} with the request's number {@code field}.
     *
     * @param params the parameters to extend
     * @param request the parsed request object
     * @param field the request field
     * @param setter the matching setter
     * @return the extended parameters, or {@code params} when the field is absent or {@code null}
     * @throws IllegalArgumentException when the field holds anything but a number (see {@link #optionalNumber})
     */
    private static InferenceParameters withFloat(
            InferenceParameters params,
            JsonNode request,
            String field,
            BiFunction<InferenceParameters, Float, InferenceParameters> setter) {
        JsonNode value = optionalNumber(request, field);
        return value != null ? setter.apply(params, (float) value.asDouble()) : params;
    }

    /**
     * The request's number {@code field}, read as upstream's request schema reads a number field
     * ({@code field_num::eval}, {@code server-schema.cpp}, b11639): absent or {@code null} is the server's
     * default, a number is the value (an integer field truncates a fraction, as upstream's conversion
     * does), and anything else is refused with upstream's message. Stricter than upstream in one case:
     * a boolean is refused, where upstream's JSON conversion reads it as 0 or 1. The Anthropic, Ollama
     * and Responses translations check their own number fields with it, so every chat route answers a
     * mistyped number the same way.
     *
     * @param request the object holding the field
     * @param field the field name
     * @return the number node, or {@code null} when the field is absent or {@code null}
     * @throws IllegalArgumentException when the field holds anything but a number
     */
    static @Nullable JsonNode optionalNumber(JsonNode request, String field) {
        JsonNode value = request.path(field);
        if (value.isMissingNode() || value.isNull()) {
            return null;
        }
        if (!value.isNumber()) {
            throw new IllegalArgumentException("Field '" + field + "': type must be number, but is "
                    + value.getNodeType().name().toLowerCase(Locale.ROOT));
        }
        return value;
    }

    /**
     * Read a field that must be an array of strings, as upstream's schema reads it; anything else is
     * an invalid request rather than a field silently left out.
     *
     * @param value the field's value
     * @param field the field name, for the message
     * @return the strings
     */
    private static String[] stringArray(JsonNode value, String field) {
        if (!value.isArray()) {
            throw new IllegalArgumentException("'" + field + "' must be an array of strings");
        }
        List<String> strings = new ArrayList<>(value.size());
        for (JsonNode entry : value) {
            if (!entry.isTextual()) {
                throw new IllegalArgumentException("'" + field + "' must be an array of strings");
            }
            strings.add(entry.asText());
        }
        return strings.toArray(new String[0]);
    }

    /**
     * Apply {@code setter} with the request's integer {@code field}; a fraction is truncated, as
     * upstream's conversion to the field's integer type truncates it.
     *
     * @param params the parameters to extend
     * @param request the parsed request object
     * @param field the request field
     * @param setter the matching setter
     * @return the extended parameters, or {@code params} when the field is absent or {@code null}
     * @throws IllegalArgumentException when the field holds anything but a number (see {@link #optionalNumber})
     */
    private static InferenceParameters withInt(
            InferenceParameters params,
            JsonNode request,
            String field,
            BiFunction<InferenceParameters, Integer, InferenceParameters> setter) {
        JsonNode value = optionalNumber(request, field);
        return value != null ? setter.apply(params, value.asInt()) : params;
    }

    /**
     * Read the output-token cap: upstream's {@code n_predict}, else the newer {@code
     * max_completion_tokens}, else the legacy {@code max_tokens} (upstream reads the latter two as
     * aliases of the first and stops at the first one present, without looking at the others).
     *
     * @param request the parsed OpenAI request object
     * @return the requested cap, or {@code -1} when none of the fields is present
     * @throws IllegalArgumentException when the first field present is not a number
     */
    private int readMaxTokens(JsonNode request) {
        for (String field : TOKEN_CAP_FIELDS) {
            JsonNode value = optionalNumber(request, field);
            if (value != null) {
                return value.asInt();
            }
        }
        return -1;
    }

    /**
     * Read the {@code stop} field, which OpenAI permits as either a single string or an array of
     * strings.
     *
     * @param request the parsed OpenAI request object
     * @return the stop strings (possibly empty, never {@code null})
     */
    private String[] readStops(JsonNode request) {
        JsonNode stop = request.path("stop");
        List<String> stops = new ArrayList<>();
        if (stop.isTextual()) {
            stops.add(stop.asText());
        } else if (stop.isArray()) {
            for (JsonNode entry : stop) {
                if (entry.isTextual()) {
                    stops.add(entry.asText());
                }
            }
        }
        return stops.toArray(new String[0]);
    }

    /**
     * Forward the reasoning controls that upstream's chat parser ({@code oaicompat_chat_params_parse})
     * reads from a chat request: the request's {@code chat_template_kwargs}, {@code reasoning_effort} and
     * the reasoning budget ({@code reasoning_budget_tokens}, else {@code thinking_budget_tokens}) with the
     * text forced before the thought is closed ({@code reasoning_budget_message}; without it the model's
     * {@code --reasoning-budget-message} applies, while an empty one overrides that). The
     * Anthropic, Responses and Ollama translations produce the effort and the budget. {@code reasoning_effort}
     * travels as the field itself, so the parser applies its own rules to it: {@code "none"} turns
     * thinking off and reaches a template that renders it (b12624), a level the template raises on is
     * refused (b12431). Until 2026-11-22 this method translated it into {@code chat_template_kwargs}
     * itself, after the parser's rule of b11639, so neither of the two later rules applied to this server:
     * {@code "none"} never reached a template, and a level the template raises on was refused with the
     * template's own exception instead of the supported levels.
     *
     * @param params the parameters built so far
     * @param request the parsed chat request
     * @return a new instance with the reasoning controls applied
     */
    private InferenceParameters applyReasoningControls(InferenceParameters params, JsonNode request) {
        Map<String, String> kwargs = new LinkedHashMap<>();
        JsonNode requestKwargs = request.path("chat_template_kwargs");
        if (requestKwargs.isObject()) {
            for (Map.Entry<String, JsonNode> entry : requestKwargs.properties()) {
                kwargs.put(entry.getKey(), entry.getValue().toString());
            }
        }
        if (!kwargs.isEmpty()) {
            params = params.withChatTemplateKwargs(kwargs);
        }
        JsonNode effort = request.path("reasoning_effort");
        if (effort.isTextual() && !effort.asText().isEmpty()) {
            params = params.withReasoningEffort(effort.asText());
        }
        JsonNode budget = optionalNumber(request, "reasoning_budget_tokens");
        if (budget == null) {
            budget = optionalNumber(request, "thinking_budget_tokens");
        }
        if (budget != null) {
            params = params.withReasoningBudgetTokens(budget.asInt());
        }
        JsonNode budgetMessage = request.path("reasoning_budget_message");
        if (budgetMessage.isTextual()) {
            params = params.withReasoningBudgetMessage(budgetMessage.asText());
        }
        return params;
    }
}
