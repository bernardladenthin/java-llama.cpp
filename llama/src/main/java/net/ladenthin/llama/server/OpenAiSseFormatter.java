// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.server;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;
import java.io.IOException;
import org.jspecify.annotations.Nullable;

/**
 * Pure formatting helpers for the OpenAI HTTP surface: Server-Sent-Events framing, the {@code [DONE]}
 * terminator, heartbeat comments, the {@code GET /v1/models} body, and the OpenAI error envelope.
 *
 * <p>Stateless and free of JNI / model dependencies, so each helper is unit-testable with literals.
 */
final class OpenAiSseFormatter {

    /** Shared Jackson mapper; thread-safe and reused. */
    static final ObjectMapper OBJECT_MAPPER = new ObjectMapper();

    private OpenAiSseFormatter() {}

    /**
     * Frame a chunk's JSON as one SSE {@code data:} event.
     *
     * @param json the chunk JSON to send
     * @return the SSE event text, terminated by a blank line
     */
    static String sseData(String json) {
        return "data: " + json + "\n\n";
    }

    /**
     * The terminating SSE event that marks the end of an OpenAI stream.
     *
     * @return {@code "data: [DONE]\n\n"}
     */
    static String sseDone() {
        return "data: [DONE]\n\n";
    }

    /**
     * An SSE comment line used as a keep-alive heartbeat. OpenAI clients ignore comment lines, but the
     * bytes reset the client's stream-inactivity timer during long prompt prefill.
     *
     * @return {@code ": ping\n\n"}
     */
    static String heartbeat() {
        return ": ping\n\n";
    }

    /**
     * The two messages llama.cpp's server refuses a prompt larger than the context with
     * ({@code server-context.cpp}, {@code ERROR_TYPE_EXCEED_CONTEXT_SIZE}): the request's tokens, then
     * the slot's context. A count has at most 18 digits, which every {@code long} holds: llama.cpp's counts
     * are 32-bit, and a refusal that quotes the request (an unknown input item's type) lets a client write
     * any number into the message, whose envelope must not fail on it.
     */
    private static final java.util.regex.Pattern EXCEEDS_CONTEXT = java.util.regex.Pattern.compile(
            "(?:request|input) \\((\\d{1,18}) tokens\\) (?:exceeds the available context size|is larger than the max"
                    + " context size) \\((\\d{1,18}) tokens\\)");

    /** Upstream's type of a refused request. */
    private static final String TYPE_INVALID_REQUEST = "invalid_request_error";

    /**
     * Build the error envelope llama.cpp's server answers with ({@code format_error_response}):
     * {@code {"error":{"code":…,"message":…,"type":…}}}, the HTTP status as the integer {@code code}. A
     * request refused for a prompt larger than the context is upstream's
     * {@code exceed_context_size_error} with {@code n_prompt_tokens} and {@code n_ctx}, read from the
     * message the native layer passes on.
     *
     * @param message human-readable error message
     * @param type error type (e.g. {@code "invalid_request_error"}, {@code "server_error"})
     * @param code the HTTP status of the answer
     * @return the error envelope serialized as JSON
     */
    static String errorJson(String message, String type, int code) {
        ObjectNode error = OBJECT_MAPPER.createObjectNode();
        error.put("code", code);
        error.put("message", message);
        java.util.regex.Matcher exceeds = EXCEEDS_CONTEXT.matcher(message);
        if (TYPE_INVALID_REQUEST.equals(type) && exceeds.find()) {
            error.put("type", "exceed_context_size_error");
            error.put("n_prompt_tokens", number(exceeds.group(1)));
            error.put("n_ctx", number(exceeds.group(2)));
        } else {
            error.put("type", type);
        }
        ObjectNode root = OBJECT_MAPPER.createObjectNode();
        root.set("error", error);
        return root.toString();
    }

    /**
     * A number group of {@link #EXCEEDS_CONTEXT}: at most 18 digits, so the sum never leaves a {@code long}
     * and there is no parse that could throw.
     */
    private static long number(@Nullable String digits) {
        long value = 0L;
        if (digits != null) {
            for (int i = 0; i < digits.length(); i++) {
                value = value * 10 + Character.digit(digits.charAt(i), 10);
            }
        }
        return value;
    }

    /**
     * Guarantee a streamed chunk's usage object carries {@code usage.prompt_tokens_details.cached_tokens}.
     *
     * <p>When {@code stream_options.include_usage} is set, the OpenAI streaming protocol emits a trailing
     * usage chunk. The VS&nbsp;Code Copilot custom endpoint throws
     * {@code Cannot read properties of undefined (reading 'cached_tokens')} (microsoft/vscode #273482) if
     * {@code usage.prompt_tokens_details.cached_tokens} is missing, and upstream llama.cpp does not always
     * populate it. This fills a default of {@code 0} when absent. Token-delta chunks (which carry no
     * non-null usage object) are returned unchanged and unparsed, so the streaming hot path is untouched.
     *
     * @param chunkJson one {@code chat.completion.chunk} serialized as JSON
     * @return the chunk JSON with {@code cached_tokens} guaranteed present inside any non-null usage object
     */
    static String ensureUsageCachedTokens(String chunkJson) {
        // Fast path: only the trailing usage chunk carries a non-null usage object — skip the rest unparsed.
        if (!chunkJson.contains("\"usage\"") || chunkJson.contains("\"usage\":null")) {
            return chunkJson;
        }
        try {
            JsonNode root = OBJECT_MAPPER.readTree(chunkJson);
            if (!root.isObject() || !root.path("usage").isObject()) {
                return chunkJson;
            }
            ObjectNode usage = (ObjectNode) root.get("usage");
            JsonNode details = usage.path("prompt_tokens_details");
            if (details.isObject()) {
                if (details.has("cached_tokens")) {
                    return chunkJson; // already correct — emit verbatim
                }
                ((ObjectNode) details).put("cached_tokens", 0);
            } else {
                usage.putObject("prompt_tokens_details").put("cached_tokens", 0);
            }
            return root.toString();
        } catch (IOException e) {
            // Never break a live stream over a formatting nicety.
            return chunkJson;
        }
    }

    /**
     * Build the {@code GET /v1/models} body advertising a single model.
     *
     * @param modelId the model id to advertise
     * @return an OpenAI model-list object serialized as JSON
     */
    static String modelsJson(String modelId) {
        return modelsJson(modelId, "");
    }

    /**
     * Build the {@code GET /v1/models} body advertising a single model, including the model's file
     * type (quantization) as a {@code data[].ftype} field when known — mirroring the upstream
     * llama.cpp server's {@code get_model_info()}.
     *
     * @param modelId the model id to advertise
     * @param ftype the model's file-type (quantization) label, or {@code ""}/{@code null} to omit it
     * @return an OpenAI model-list object serialized as JSON
     */
    static String modelsJson(String modelId, @Nullable String ftype) {
        ObjectNode model = OBJECT_MAPPER.createObjectNode();
        model.put("id", modelId);
        model.put("object", "model");
        // Required by the OpenAI model object; upstream's get_res_model_info sends the current time.
        model.put("created", System.currentTimeMillis() / 1000L);
        model.put("owned_by", "llama.cpp");
        if (ftype != null && !ftype.isEmpty()) {
            model.put("ftype", ftype);
        }
        ArrayNode data = OBJECT_MAPPER.createArrayNode();
        data.add(model);
        ObjectNode root = OBJECT_MAPPER.createObjectNode();
        root.put("object", "list");
        root.set("data", data);
        return root.toString();
    }

    /**
     * Build the llama.cpp-native {@code GET /props} body. Autocomplete clients (e.g. llama.vscode) read
     * {@code default_generation_settings.n_ctx} from here to size their context window, and newer clients
     * read the {@code modalities} block to gate image input.
     *
     * <p>All three modality keys upstream emits are present, so a client that gates on
     * {@code modalities.video} sees an explicit {@code false} rather than a missing key.
     * {@code audio} is hard-coded {@code false} because this server exposes no configuration for
     * it; this overload reports no video either.</p>
     *
     * @param modelId the served model id
     * @param nCtx the advertised context length
     * @param vision whether image input is supported
     * @param totalSlots the number of inference slots ({@code total_slots}, upstream's {@code n_parallel})
     * @return the props object serialized as JSON
     */
    static String propsJson(String modelId, int nCtx, boolean vision, int totalSlots) {
        return propsJson(modelId, nCtx, vision, totalSlots, java.util.Collections.<String>emptyList());
    }

    /**
     * {@link #propsJson(String, int, boolean, int)} with the predefined voices of the speech engine:
     * {@code voices}, present only when there are some, as upstream's {@code /props} has it.
     *
     * @param modelId the served model id
     * @param nCtx the advertised context length
     * @param vision whether image input is supported
     * @param totalSlots the number of inference slots
     * @param voices the voice names a speech request can name; empty for none
     * @return the props object serialized as JSON
     */
    static String propsJson(String modelId, int nCtx, boolean vision, int totalSlots, java.util.List<String> voices) {
        return propsJson(modelId, nCtx, vision, false, totalSlots, voices);
    }

    /**
     * {@link #propsJson(String, int, boolean, int, java.util.List)} with the model's video input.
     *
     * @param modelId the served model id
     * @param nCtx the advertised context length
     * @param vision whether image input is supported
     * @param video whether video input is supported
     * @param totalSlots the number of inference slots
     * @param voices the voice names a speech request can name; empty for none
     * @return the props object serialized as JSON
     */
    static String propsJson(
            String modelId, int nCtx, boolean vision, boolean video, int totalSlots, java.util.List<String> voices) {
        ObjectNode root = OBJECT_MAPPER.createObjectNode();
        if (!voices.isEmpty()) {
            com.fasterxml.jackson.databind.node.ArrayNode names = root.putArray("voices");
            for (String voice : voices) {
                names.add(voice);
            }
        }
        ObjectNode defaults = root.putObject("default_generation_settings");
        defaults.put("n_ctx", nCtx);
        defaults.put("model", modelId);
        root.put("total_slots", totalSlots);
        root.put("model_alias", modelId);
        root.put("chat_template", "");
        ObjectNode modalities = root.putObject("modalities");
        modalities.put("vision", vision);
        modalities.put("audio", false);
        modalities.put("video", video);
        return root.toString();
    }

    /**
     * The llama.cpp {@code timings} object of an OpenAI answer or chunk, if it carries one.
     *
     * @param openAiAnswer an OpenAI completion or chunk
     * @return the timings, or {@code null}
     */
    static @Nullable JsonNode timingsOf(JsonNode openAiAnswer) {
        JsonNode timings = openAiAnswer.path("timings");
        return timings.isObject() ? timings : null;
    }
}
