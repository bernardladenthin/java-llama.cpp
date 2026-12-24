// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.server;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;
import com.fasterxml.jackson.databind.node.TextNode;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import org.jspecify.annotations.Nullable;

/**
 * Pure translators between the OpenAI Responses API ({@code POST /v1/responses}) and the internal OpenAI
 * chat shape, plus builders for the Responses streaming SSE events. Lets clients/editors that use the
 * newer Responses protocol (e.g. Copilot's {@code responses} apiType) drive the local model.
 *
 * <p>Request mapping: {@code instructions} becomes a system message; {@code input} (a string, or an array
 * of {@code message} / {@code function_call} / {@code function_call_output} / {@code reasoning} items; an
 * item without {@code type} is a message, any other type is refused with 400 as upstream refuses it) is
 * flattened to OpenAI messages; Responses function tools ({@code {type:"function",name,description,parameters}}) become OpenAI
 * function tools. Responses replies wrap the assistant turn in a {@code response} object whose
 * {@code output} array holds, in this order, a {@code reasoning} item (only when the model reasoned, with
 * {@code reasoning_text} content), a {@code message} item (only when there is text, with
 * {@code output_text} content) and one {@code function_call} item per tool call; the order and the
 * omission of an empty message follow upstream's {@code to_json_oaicompat_resp}.
 *
 * <p>Stateless and free of JNI / model dependencies; unit-testable with JSON literals. Streaming state is
 * held by {@link ResponsesStreamTranslator}.
 */
final class ResponsesApiSupport {

    private static final ObjectMapper OBJECT_MAPPER = new ObjectMapper();

    /** The status of a finished response and of its message item. */
    static final String STATUS_COMPLETED = "completed";

    /** The status of a response (and its message item) cut off by a limit, see {@link #isTruncated}. */
    static final String STATUS_INCOMPLETE = "incomplete";

    /**
     * Request fields handed on to the chat request unchanged. Upstream's {@code
     * convert_responses_to_chatcmpl} copies the whole body; these are the fields the shared chat mapper
     * reads (OpenAI sampling and llama.cpp's extensions) whose effect can reach a Responses client.
     * Left out on purpose: the structural fields translated in {@link #toOpenAiChatRequest} ({@code
     * input}, {@code instructions}, {@code tools}, {@code tool_choice}, {@code parallel_tool_calls},
     * {@code max_output_tokens}, {@code reasoning}, {@code text.format}); {@code verbose} and {@code
     * response_fields}, because the Responses output (here as upstream's {@code to_json_oaicompat_resp})
     * carries neither the debug object nor a projection, so forwarding them would only pull the debug
     * object through JNI to be discarded; and chat's {@code logprobs} / {@code top_logprobs}, because
     * the Responses form of probabilities ({@code top_logprobs} with {@code include}) is not produced:
     * the output carries no logprobs, here or upstream. {@code n_probs} is forwarded as upstream would
     * accept it, although the output does not show the probabilities either. Of the mapper's other
     * llama.cpp fields, {@code post_sampling_probs}, {@code return_tokens} and {@code timings_per_token}
     * stay out because the Responses output does not show them, {@code preserved_tokens} because the chat
     * parser sets its own over it, and {@code sse_ping_interval} because this server has its own heartbeat.
     */
    private static final List<String> CHAT_PASSTHROUGH_FIELDS = Collections.unmodifiableList(Arrays.asList(
            "top_k",
            "seed",
            "presence_penalty",
            "frequency_penalty",
            "stop",
            "chat_template_kwargs",
            "prompt_hints",
            "response_format",
            "cache_prompt",
            "n_cache_reuse",
            "id_slot",
            "min_p",
            "typical_p",
            "repeat_penalty",
            "repetition_penalty",
            "repeat_last_n",
            "top_n_sigma",
            "xtc_probability",
            "xtc_threshold",
            "dynatemp_range",
            "dynatemp_exponent",
            "min_keep",
            "n_keep",
            "ignore_eos",
            "grammar",
            "json_schema",
            "n_predict",
            "reasoning_budget_tokens",
            "thinking_budget_tokens",
            "logit_bias",
            "n_probs",
            "mirostat",
            "mirostat_tau",
            "mirostat_eta",
            "dry_multiplier",
            "dry_base",
            "dry_allowed_length",
            "dry_penalty_last_n",
            "dry_sequence_breakers",
            "samplers",
            "adaptive_target",
            "adaptive_decay",
            "backend_sampling",
            "t_max_predict_ms",
            "n_discard",
            "n_indent",
            "reasoning_effort",
            "reasoning_budget_message",
            "reasoning_format",
            "add_generation_prompt",
            "continue_final_message",
            "lora"));

    private ResponsesApiSupport() {}

    /**
     * Whether the Responses request asks for a streamed response ({@code "stream"} defaults to false).
     *
     * @param request the parsed Responses request
     * @return {@code true} if {@code "stream"} is explicitly true
     */
    static boolean isStreaming(JsonNode request) {
        return request.path("stream").asBoolean(false);
    }

    /**
     * Translate an OpenAI Responses request into the internal OpenAI chat request shape.
     *
     * @param request the parsed Responses request
     * @return an OpenAI {@code /v1/chat/completions} request object
     * @throws IllegalArgumentException if the request continues an earlier response by {@code previous_response_id},
     *     names an unknown tool in {@code tool_choice}, carries input this translation refuses as upstream does, or
     *     holds anything but a number in {@code temperature}, {@code top_p} or {@code max_output_tokens}
     */
    static ObjectNode toOpenAiChatRequest(JsonNode request) {
        // As upstream's convert_responses_to_chatcmpl: there is no response store, so a turn that refers
        // to an earlier one by id would be answered without its history.
        String previousResponseId = request.path("previous_response_id").asText("");
        if (!previousResponseId.isEmpty()) {
            throw new IllegalArgumentException("llama.cpp does not support 'previous_response_id' (got "
                    + previousResponseId + "); send the earlier turns in 'input' instead");
        }
        ObjectNode openAi = OBJECT_MAPPER.createObjectNode();
        if (request.path("model").isTextual()) {
            openAi.put("model", request.path("model").asText());
        }

        ArrayNode messages = openAi.putArray("messages");
        if (request.path("instructions").isTextual()) {
            ObjectNode system = messages.addObject();
            system.put("role", "system");
            system.put("content", request.path("instructions").asText());
        }
        appendInput(messages, request.path("input"));

        JsonNode tools = request.path("tools");
        if (tools.isArray() && tools.size() > 0) {
            JsonNode toolChoice = request.path("tool_choice");
            // A named function or allowed_tools: checked against the tools, and forwarded in the chat shape
            // next to every tool (see ToolChoiceRestriction).
            ToolChoiceRestriction restriction =
                    ToolChoiceRestriction.parse(toolChoice, ToolChoiceRestriction.Shape.RESPONSES);
            if (restriction != null) {
                List<String> names = new ArrayList<>();
                for (JsonNode tool : tools) {
                    if ("function".equals(tool.path("type").asText(""))) {
                        names.add(tool.path("name").asText(""));
                    }
                }
                restriction.checkAgainst(names);
            }
            ArrayNode openAiTools = openAi.putArray("tools");
            for (JsonNode tool : tools) {
                if (!"function".equals(tool.path("type").asText(""))) {
                    continue;
                }
                ObjectNode openAiTool = openAiTools.addObject();
                openAiTool.put("type", "function");
                ObjectNode function = openAiTool.putObject("function");
                function.put("name", tool.path("name").asText(""));
                JsonNode description = tool.path("description");
                if (description.isTextual()) {
                    function.put("description", description.asText());
                }
                if (tool.path("parameters").isObject()) {
                    function.set("parameters", tool.path("parameters").deepCopy());
                }
                // a tool the model learns of only through a tool search; upstream's convert_responses_tools
                // copies every field of the tool into the function, where the chat parser reads it
                if (tool.has("defer_loading")) {
                    function.set("defer_loading", tool.get("defer_loading").deepCopy());
                }
            }
            // The Responses API uses the same tool_choice + parallel_tool_calls fields as chat; forward
            // them so the shared chat core honors them. The string form (auto/none/required) goes as is,
            // an object in the chat shape, which nests a function's name.
            if (toolChoice.isTextual()) {
                openAi.put("tool_choice", toolChoice.asText());
            } else if (restriction != null) {
                openAi.set("tool_choice", restriction.toChatToolChoice());
            }
            if (request.path("parallel_tool_calls").isBoolean()) {
                openAi.put(
                        "parallel_tool_calls",
                        request.path("parallel_tool_calls").asBoolean());
            }
        } else {
            // without tools a choice that names any names an unknown one, which llama.cpp refuses too
            ToolChoiceRestriction restriction =
                    ToolChoiceRestriction.parse(request.path("tool_choice"), ToolChoiceRestriction.Shape.RESPONSES);
            if (restriction != null) {
                restriction.checkAgainst(Collections.<String>emptyList());
            }
        }

        copyNumber(request, "temperature", openAi, "temperature");
        copyNumber(request, "top_p", openAi, "top_p");
        copyNumber(request, "max_output_tokens", openAi, "max_tokens");
        for (String field : CHAT_PASSTHROUGH_FIELDS) {
            JsonNode value = request.path(field);
            if (!value.isMissingNode() && !value.isNull()) {
                openAi.set(field, value.deepCopy());
            }
        }
        appendResponseFormat(openAi, request.path("text"));
        // Upstream's converter maps reasoning.effort to the chat field reasoning_effort ("none" turns
        // the model's thinking off); the other reasoning settings have no chat equivalent there either.
        if (request.path("reasoning").path("effort").isTextual()) {
            openAi.put(
                    "reasoning_effort", request.path("reasoning").path("effort").asText());
        }
        // llama.cpp parameters the Responses API has no field for ({"seed": 42, "min_p": 0.05}) go
        // under extra_params and are merged into the chat request last, over whatever the translation
        // set, as upstream's converter does; a value that is not an object is dropped.
        JsonNode extraParams = request.path("extra_params");
        if (extraParams.isObject()) {
            java.util.Iterator<String> names = extraParams.fieldNames();
            while (names.hasNext()) {
                String name = names.next();
                openAi.set(name, extraParams.get(name).deepCopy());
            }
        }
        return openAi;
    }

    /**
     * Translate Responses' structured-output setting {@code text.format} into chat's {@code
     * response_format}, as upstream's converter does since llama.cpp b12240: {@code json_schema}
     * keeps every key but its type (name, schema, strict flag, description), now nested under {@code
     * json_schema}; {@code json_object} carries over; {@code text} needs nothing. It replaces a
     * {@code response_format} the request carries beside it.
     *
     * @param openAi the chat request being built
     * @param text the request's {@code text}
     * @throws IllegalArgumentException if {@code text} or {@code text.format} is not an object, or the
     *     format's type is none of the three
     */
    private static void appendResponseFormat(ObjectNode openAi, JsonNode text) {
        if (text.isMissingNode() || text.isNull()) {
            return;
        }
        if (!text.isObject()) {
            throw new IllegalArgumentException("'text' must be an object");
        }
        JsonNode format = text.path("format");
        if (format.isMissingNode() || format.isNull()) {
            return;
        }
        if (!format.isObject()) {
            throw new IllegalArgumentException("'text.format' must be an object");
        }
        String type = format.path("type").asText("");
        if ("json_object".equals(type)) {
            openAi.putObject("response_format").put("type", "json_object");
        } else if ("json_schema".equals(type)) {
            ObjectNode responseFormat = openAi.putObject("response_format");
            responseFormat.put("type", "json_schema");
            ObjectNode jsonSchema = (ObjectNode) format.deepCopy();
            jsonSchema.remove("type");
            responseFormat.set("json_schema", jsonSchema);
        } else if ("text".equals(type)) {
            openAi.remove("response_format");
        } else if (!type.isEmpty()) {
            throw new IllegalArgumentException(
                    "'text.format.type' must be one of 'text', 'json_object', or 'json_schema'");
        }
    }

    private static void appendInput(ArrayNode messages, JsonNode input) {
        if (input.isTextual()) {
            ObjectNode message = messages.addObject();
            message.put("role", "user");
            message.put("content", input.asText());
            return;
        }
        if (!input.isArray()) {
            return;
        }
        for (JsonNode item : input) {
            String type = item.path("type").asText("message");
            switch (type) {
                case "function_call":
                    ObjectNode toolCall = assistantToolCalls(messages).addObject();
                    toolCall.put(
                            "id", item.path("call_id").asText(item.path("id").asText("")));
                    toolCall.put("type", "function");
                    ObjectNode function = toolCall.putObject("function");
                    function.put("name", item.path("name").asText(""));
                    // upstream json::parse()s every arguments string of the history, so an empty one
                    // fails the whole request; a call without arguments is "{}" (F166). Arguments are a
                    // JSON string: upstream answers 400 for any other value, and read as text an object
                    // was "" and became "{}", a call the model never made that way.
                    JsonNode argumentsNode = item.path("arguments");
                    if (!argumentsNode.isMissingNode() && !argumentsNode.isNull() && !argumentsNode.isTextual()) {
                        throw new IllegalArgumentException("'arguments' of a function_call must be a JSON string (got "
                                + argumentsNode.getNodeType() + ", call_id "
                                + item.path("call_id").asText("") + ")");
                    }
                    String arguments = argumentsNode.asText("");
                    function.put("arguments", arguments.trim().isEmpty() ? "{}" : arguments);
                    break;
                case "function_call_output":
                    ObjectNode toolMessage = messages.addObject();
                    toolMessage.put("role", "tool");
                    toolMessage.put("tool_call_id", item.path("call_id").asText(""));
                    JsonNode output = item.path("output");
                    if (output.isArray()) {
                        toolMessage.set(
                                "content",
                                toolOutputParts(output, item.path("call_id").asText("")));
                    } else {
                        toolMessage.put("content", output.asText(""));
                    }
                    break;
                case "reasoning":
                    appendReasoningItem(messages, item);
                    break;
                case "message":
                    String role = item.path("role").asText("user");
                    checkContentParts(item.path("content"), "assistant".equals(role));
                    JsonNode imageContent = inputContentWithImages(item.path("content"));
                    JsonNode content =
                            imageContent != null ? imageContent : new TextNode(inputContentText(item.path("content")));
                    ObjectNode previous = "assistant".equals(role) ? lastAssistant(messages) : null;
                    if (previous != null) {
                        previous.set("content", joinContent(previous.path("content"), content));
                    } else {
                        ObjectNode message = messages.addObject();
                        message.put("role", role);
                        message.set("content", content);
                    }
                    break;
                default:
                    // As upstream's convert_responses_to_chatcmpl: an item this translation cannot
                    // serve (custom_tool_call, item_reference, mcp_call, ...) became an empty user turn.
                    throw new IllegalArgumentException("Cannot determine type of 'item' (" + type + ")");
            }
        }
    }

    /**
     * The OpenAI content-part array for a Responses content array that carries {@code input_image}
     * parts, or {@code null} when it carries none. The OpenAI parser reads images only from
     * {@code image_url} parts, so flattening such a message to its text dropped the image and a
     * vision model answered as if none had been sent. An {@code input_image} without a URL (one given
     * by {@code file_id}) is refused as upstream refuses it; dropping it answered the text alone.
     *
     * @throws IllegalArgumentException for an {@code input_image} part without a URL
     */
    private static @Nullable ArrayNode inputContentWithImages(JsonNode content) {
        if (!content.isArray()) {
            return null;
        }
        ArrayNode parts = OBJECT_MAPPER.createArrayNode();
        boolean hasImage = false;
        for (JsonNode part : content) {
            if ("input_image".equals(part.path("type").asText(""))) {
                String url = imageUrl(part);
                if (url.isEmpty()) {
                    throw new IllegalArgumentException("'image_url' is required (input_image with file_id "
                            + part.path("file_id").asText("") + " is not supported)");
                }
                parts.addObject()
                        .put("type", "image_url")
                        .putObject("image_url")
                        .put("url", url);
                hasImage = true;
            } else {
                String text = partText(part);
                if (text != null) {
                    parts.addObject().put("type", "text").put("text", text);
                }
            }
        }
        return hasImage ? parts : null;
    }

    /**
     * The {@code tool_calls} array a {@code function_call} item joins: the preceding assistant message's
     * (created if it has none), as upstream's {@code convert_responses_to_chatcmpl} merges parallel calls
     * into one assistant turn, else a new assistant message with {@code null} content.
     */
    private static ArrayNode assistantToolCalls(ArrayNode messages) {
        int size = messages.size();
        JsonNode last = size > 0 ? messages.get(size - 1) : null;
        if (last instanceof ObjectNode && "assistant".equals(last.path("role").asText(""))) {
            JsonNode existing = last.path("tool_calls");
            return existing instanceof ArrayNode ? (ArrayNode) existing : ((ObjectNode) last).putArray("tool_calls");
        }
        ObjectNode assistant = messages.addObject();
        assistant.put("role", "assistant");
        assistant.putNull("content");
        return assistant.putArray("tool_calls");
    }

    /**
     * The content parts of a {@code function_call_output} whose {@code output} is an array: {@code
     * input_text} becomes a {@code text} part, {@code input_image} an {@code image_url} part, as in
     * upstream's {@code convert_responses_to_chatcmpl}. Reading such an output as text gave the tool
     * message an empty content. A part without a type, of another type, or an image without a URL is
     * refused with upstream's messages; skipping it handed the model an incomplete tool result.
     *
     * @param output the {@code output} array
     * @param callId the {@code call_id} of the item, named in a refusal
     * @return the content parts of the tool message
     * @throws IllegalArgumentException for a part upstream refuses
     */
    private static ArrayNode toolOutputParts(JsonNode output, String callId) {
        ArrayNode parts = OBJECT_MAPPER.createArrayNode();
        for (JsonNode part : output) {
            if (!part.has("type")) {
                throw new IllegalArgumentException("Output of tool call missing 'type' field (call_id " + callId + ")");
            }
            String type = part.path("type").asText("");
            if ("input_text".equals(type)) {
                parts.addObject()
                        .put("type", "text")
                        .put("text", part.path("text").asText(""));
            } else if ("input_image".equals(type)) {
                String url = imageUrl(part);
                if (url.isEmpty()) {
                    throw new IllegalArgumentException(
                            "'image_url' is required (call_id " + callId + ", input_image with file_id "
                                    + part.path("file_id").asText("") + " is not supported)");
                }
                parts.addObject()
                        .put("type", "image_url")
                        .putObject("image_url")
                        .put("url", url);
            } else {
                throw new IllegalArgumentException("Output of tool call should be 'Input text' or 'Input image' (got '"
                        + type + "', call_id " + callId + ")");
            }
        }
        return parts;
    }

    /**
     * The URL of an {@code input_image} part: {@code image_url} as the string the Responses API defines,
     * or as {@code {"url": ...}} (accepted on both paths alike); {@code ""} when there is none.
     */
    private static String imageUrl(JsonNode part) {
        JsonNode imageUrl = part.path("image_url");
        return imageUrl.isTextual() ? imageUrl.asText() : imageUrl.path("url").asText("");
    }

    /** The last message if it is an assistant message, else {@code null} (upstream's {@code merge_prev}). */
    private static @Nullable ObjectNode lastAssistant(ArrayNode messages) {
        int size = messages.size();
        JsonNode last = size > 0 ? messages.get(size - 1) : null;
        return last instanceof ObjectNode
                        && "assistant".equals(last.path("role").asText(""))
                ? (ObjectNode) last
                : null;
    }

    /**
     * The content of an assistant message after an assistant message item joined it, as upstream's
     * {@code convert_responses_to_chatcmpl} appends the item's content to the preceding assistant
     * message: an empty or {@code null} content is replaced, two texts are joined with a newline (as
     * {@code concat_content_parts} joins text parts), otherwise the parts are concatenated.
     */
    private static JsonNode joinContent(JsonNode previous, JsonNode added) {
        if (previous.isNull()
                || previous.isMissingNode()
                || (previous.isTextual() && previous.asText().isEmpty())) {
            return added;
        }
        if (previous.isTextual() && added.isTextual()) {
            return added.asText().isEmpty() ? previous : new TextNode(previous.asText() + "\n" + added.asText());
        }
        ArrayNode parts = OBJECT_MAPPER.createArrayNode();
        for (JsonNode node : new JsonNode[] {previous, added}) {
            if (node.isArray()) {
                parts.addAll((ArrayNode) node);
            } else if (node.isTextual() && !node.asText().isEmpty()) {
                parts.addObject().put("type", "text").put("text", node.asText());
            }
        }
        return parts;
    }

    /**
     * Checks every content part of a message the way upstream's {@code convert_responses_to_chatcmpl}
     * does (400 with its message): a user, system or developer message takes {@code input_text} with a
     * {@code text}, {@code input_image} and (refused, "not supported") {@code input_file}; an assistant
     * message {@code output_text} or {@code input_text} with a {@code text} and {@code refusal} with a
     * {@code refusal} -- and, where upstream refuses it, an {@code input_image}, which the chat parser
     * reads from any role. Read as text, every other part was dropped, and the model answered the rest.
     */
    private static void checkContentParts(JsonNode content, boolean assistant) {
        if (!content.isArray()) {
            return;
        }
        for (JsonNode part : content) {
            String type = part.path("type").asText("");
            if ("input_file".equals(type)) {
                throw new IllegalArgumentException("'input_file' is not supported by llamacpp at this moment (file "
                        + part.path("file_id").asText(part.path("filename").asText("")) + ")");
            }
            if ("input_image".equals(type)) {
                continue;
            }
            if (assistant) {
                if ("output_text".equals(type) || "input_text".equals(type)) {
                    requireText(part, "text", "'Output text' requires 'text'");
                } else if ("refusal".equals(type)) {
                    requireText(part, "refusal", "'Refusal' requires 'refusal'");
                } else {
                    throw new IllegalArgumentException(
                            "'type' must be one of 'output_text', 'refusal' or 'input_image' (got '" + type + "')");
                }
            } else if ("input_text".equals(type)) {
                requireText(part, "text", "'Input text' requires 'text'");
            } else {
                throw new IllegalArgumentException(
                        "'type' must be one of 'input_text', 'input_image', or 'input_file' (got '" + type + "')");
            }
        }
    }

    private static void requireText(JsonNode part, String field, String message) {
        if (!part.path(field).isTextual()) {
            throw new IllegalArgumentException(message);
        }
    }

    /**
     * A {@code reasoning} input item (an earlier answer's reasoning, sent back by the client) becomes
     * {@code reasoning_content} of the preceding assistant message, or of a new one, as in upstream's
     * {@code convert_responses_to_chatcmpl}. The item has no role, so reading it as a message made the
     * model's own reasoning a user turn. An item without readable text (only {@code summary} or
     * {@code encrypted_content}) is skipped; upstream rejects it.
     */
    private static void appendReasoningItem(ArrayNode messages, JsonNode item) {
        JsonNode text = item.path("content").path(0).path("text");
        if (!text.isTextual()) {
            return;
        }
        String reasoning = text.asText();
        int size = messages.size();
        JsonNode last = size > 0 ? messages.get(size - 1) : null;
        if (last instanceof ObjectNode && "assistant".equals(last.path("role").asText(""))) {
            ((ObjectNode) last).put("reasoning_content", reasoning);
            return;
        }
        ObjectNode assistant = messages.addObject();
        assistant.put("role", "assistant");
        assistant.put("content", "");
        assistant.put("reasoning_content", reasoning);
    }

    /**
     * The text of a content part, or {@code null} for a part without one. A {@code refusal} part of an
     * assistant message carries its text under {@code refusal}; upstream turns it into a part of type
     * {@code refusal}, which its own chat parser then rejects with 400 (it accepts text and media only),
     * so as text it is what the assistant said.
     */
    private static @Nullable String partText(JsonNode part) {
        if (part.path("text").isTextual()) {
            return part.path("text").asText();
        }
        if ("refusal".equals(part.path("type").asText(""))
                && part.path("refusal").isTextual()) {
            return part.path("refusal").asText();
        }
        return null;
    }

    private static String inputContentText(JsonNode content) {
        if (content.isTextual()) {
            return content.asText();
        }
        if (content.isArray()) {
            StringBuilder sb = new StringBuilder();
            for (JsonNode part : content) {
                String text = partText(part);
                if (text != null) {
                    // Joined with a newline, as llama.cpp's concat_content_parts joins text parts.
                    if (sb.length() > 0) {
                        sb.append('\n');
                    }
                    sb.append(text);
                }
            }
            return sb.toString();
        }
        return "";
    }

    private static void copyNumber(JsonNode from, String fromKey, ObjectNode to, String toKey) {
        JsonNode value = OpenAiRequestMapper.optionalNumber(from, fromKey);
        if (value != null) {
            to.set(toKey, value);
        }
    }

    /**
     * Translate a non-streaming OpenAI {@code chat.completion} into a Responses API response object. A
     * cut-off answer ({@code finish_reason} {@code "length"}) is {@code incomplete}, as is the item the
     * cut fell into (see {@link #terminate}): the last tool call, else the message, else the reasoning.
     *
     * @param openAiCompletionJson the OpenAI completion body
     * @param model the model id to echo
     * @param responseId the response id to assign
     * @return the Responses object serialized as JSON
     */
    static String toResponsesResponse(String openAiCompletionJson, String model, String responseId) {
        ObjectNode root = newResponseShell(model, responseId, STATUS_COMPLETED);
        terminate(root, false);
        ArrayNode output = root.putArray("output");
        ObjectNode usage = root.putObject("usage");
        usage.put("input_tokens", 0);
        usage.put("output_tokens", 0);
        usage.put("total_tokens", 0);
        ObjectNode inputTokenDetails = usage.putObject("input_tokens_details");
        inputTokenDetails.put("cached_tokens", 0);
        try {
            JsonNode completion = OBJECT_MAPPER.readTree(openAiCompletionJson);
            JsonNode message = completion.path("choices").path(0).path("message");
            boolean truncated = isTruncated(
                    completion.path("choices").path(0).path("finish_reason").asText(""));
            if (truncated) {
                terminate(root, true);
            }
            JsonNode toolCalls = message.path("tool_calls");
            String text = message.path("content").asText("");
            boolean messageCut = truncated && toolCalls.size() == 0;
            // As upstream's to_json_oaicompat_resp: the reasoning comes first, as a reasoning item.
            String reasoning = message.path("reasoning_content").asText("");
            if (!reasoning.isEmpty()) {
                ObjectNode reasoningItem = output.addObject();
                reasoningItem.put("type", "reasoning");
                reasoningItem.put("id", "rs_" + responseId);
                reasoningItem.putArray("summary");
                ObjectNode reasoningText = reasoningItem.putArray("content").addObject();
                reasoningText.put("type", "reasoning_text");
                reasoningText.put("text", reasoning);
                reasoningItem.put("encrypted_content", "");
                reasoningItem.put("status", itemStatus(messageCut && text.isEmpty()));
            }
            // As upstream (and the streamed form): a message item only when there is text.
            if (!text.isEmpty()) {
                ObjectNode messageItem = output.addObject();
                messageItem.put("type", "message");
                messageItem.put("id", "msg_" + responseId);
                messageItem.put("status", itemStatus(messageCut));
                messageItem.put("role", "assistant");
                ArrayNode content = messageItem.putArray("content");
                ObjectNode textPart = content.addObject();
                textPart.put("type", "output_text");
                textPart.put("text", text);
                textPart.putArray("annotations");
            }
            for (int i = 0; i < toolCalls.size(); i++) {
                output.add(functionCallItem(toolCalls.get(i), itemStatus(truncated && i + 1 == toolCalls.size())));
            }
            JsonNode openAiUsage = completion.path("usage");
            if (openAiUsage.isObject()) {
                long in = openAiUsage.path("prompt_tokens").asLong(0);
                long out = openAiUsage.path("completion_tokens").asLong(0);
                usage.put("input_tokens", in);
                usage.put("output_tokens", out);
                usage.put("total_tokens", in + out);
                inputTokenDetails.put(
                        "cached_tokens",
                        openAiUsage
                                .path("prompt_tokens_details")
                                .path("cached_tokens")
                                .asLong(0));
            }
        } catch (IOException e) {
            // Defensive: an unexpected body still yields a valid, empty completed response.
            output.removeAll();
        }
        return root.toString();
    }

    /**
     * The status of an output item.
     *
     * @param cut whether a limit cut the answer off inside the item
     * @return {@code incomplete} or {@code completed}
     */
    static String itemStatus(boolean cut) {
        return cut ? STATUS_INCOMPLETE : STATUS_COMPLETED;
    }

    /** Build a Responses {@code function_call} output item from an OpenAI tool call. */
    static ObjectNode functionCallItem(JsonNode openAiToolCall, String status) {
        JsonNode function = openAiToolCall.path("function");
        ObjectNode item = OBJECT_MAPPER.createObjectNode();
        item.put("type", "function_call");
        item.put("id", "fc_" + openAiToolCall.path("id").asText(""));
        item.put("call_id", openAiToolCall.path("id").asText(""));
        item.put("name", function.path("name").asText(""));
        item.put("arguments", function.path("arguments").asText(""));
        item.put("status", status);
        return item;
    }

    /**
     * Whether a chat {@code finish_reason} is a cut-off answer: llama.cpp's {@code "length"}
     * ({@code STOP_TYPE_LIMIT_*}). Besides {@code max_output_tokens} it also covers a full context without
     * context shift and the {@code n_indent} / {@code t_max_predict_ms} limits, which the chat answer does
     * not tell apart; {@code max_output_tokens} is the closest of the reasons the Responses API defines, so
     * the report is coarse rather than silent. Upstream's own {@code /v1/responses} names the four reasons
     * since llama.cpp b13236 ({@code context_limit}, {@code indentation_limit}, {@code time_limit}).
     *
     * @param finishReason the chat {@code finish_reason}, {@code ""} if none was seen
     * @return {@code true} for a truncated answer
     */
    static boolean isTruncated(String finishReason) {
        return "length".equals(finishReason);
    }

    /**
     * Write how a response ended, as upstream's {@code /v1/responses} since llama.cpp b13236: a cut-off
     * one is {@code incomplete} with {@code incomplete_details.reason} {@code max_output_tokens} (see
     * {@link #isTruncated}) and no {@code completed_at}, a complete one {@code completed} with its time
     * and {@code incomplete_details} null.
     *
     * @param response the response object to write into
     * @param truncated whether a limit cut the answer off
     */
    static void terminate(ObjectNode response, boolean truncated) {
        response.put("status", itemStatus(truncated));
        if (truncated) {
            response.putNull("completed_at");
            response.putObject("incomplete_details").put("reason", "max_output_tokens");
        } else {
            response.put("completed_at", System.currentTimeMillis() / 1000L);
            response.putNull("incomplete_details");
        }
    }

    /** A bare Responses API object shell (no output/usage), used by both the final reply and events. */
    static ObjectNode newResponseShell(String model, String responseId, String status) {
        ObjectNode root = OBJECT_MAPPER.createObjectNode();
        root.put("id", responseId);
        root.put("object", "response");
        root.put("created_at", System.currentTimeMillis() / 1000L);
        root.put("status", status);
        root.put("model", model);
        return root;
    }

    // ----- streaming SSE event builders -----

    /**
     * Frame a Responses SSE event: {@code event: <type>\ndata: <json>\n\n}, where the data object carries
     * the event {@code type} and {@code sequence_number}.
     *
     * @param type the event type (e.g. {@code response.output_text.delta})
     * @param sequenceNumber the monotonic event sequence number
     * @param data the event payload (the {@code type}/{@code sequence_number} are added here)
     * @return the framed SSE event
     */
    static String sseEvent(String type, int sequenceNumber, ObjectNode data) {
        data.put("type", type);
        data.put("sequence_number", sequenceNumber);
        return "event: " + type + "\ndata: " + data + "\n\n";
    }

    /** New empty data object for an event payload. */
    static ObjectNode dataObject() {
        return OBJECT_MAPPER.createObjectNode();
    }
}
