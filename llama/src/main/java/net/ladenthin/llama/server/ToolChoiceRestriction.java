// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.server;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.JsonNodeFactory;
import com.fasterxml.jackson.databind.node.ObjectNode;
import com.fasterxml.jackson.databind.node.TextNode;
import java.util.Collections;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import lombok.EqualsAndHashCode;
import lombok.ToString;
import net.ladenthin.llama.parameters.InferenceParameters;
import org.jspecify.annotations.Nullable;

/**
 * The tools a {@code tool_choice} object lets the model call, and whether it must call one: a named
 * function ({@code required}, that tool) or OpenAI's {@code allowed_tools} ({@code auto} or
 * {@code required}, a subset). Shared by the chat mapping and the Responses translation, which write the
 * same choice in two shapes ({@link Shape}).
 *
 * <p>The choice goes to llama.cpp as the chat API writes it ({@link #applyTo}, {@link #toChatToolChoice}),
 * next to every tool of the request: llama.cpp restricts the call to the named tools for every chat format
 * ({@code llama/patches/0048}; upstream's specialized parsers took every tool offered), renders all of them,
 * so that a conversation whose turns name different tools keeps its cached prefix, and tells the model in
 * the prompt what the choice allows (b13625, {@code prompt_hints}). Until 2026-12-24 the allowed tools were
 * forwarded alone with the mode as a string, which had neither.
 *
 * <p>The validation is upstream's, with a message per defect: the mode is {@code auto} or
 * {@code required}, every entry a function that names exactly one supplied tool, a required set not empty,
 * and an empty {@code auto} set is {@code none}.
 */
@EqualsAndHashCode
@ToString
final class ToolChoiceRestriction {

    /** Where a request writes a function's name. */
    enum Shape {
        /** {@code /v1/chat/completions}: {@code {"type":"function","function":{"name":...}}}. */
        CHAT,
        /** {@code /v1/responses}: {@code {"type":"function","name":...}}. */
        RESPONSES
    }

    /** Whether the request names one function rather than a set of {@code allowed_tools}. */
    private final boolean function;

    private final String mode;
    /** The names the choice allows, in the request's order; empty when it allows none. */
    private final Set<String> allowed;

    private ToolChoiceRestriction(boolean function, String mode, Set<String> allowed) {
        this.function = function;
        this.mode = mode;
        this.allowed = Collections.unmodifiableSet(allowed);
    }

    /**
     * The restriction of a {@code tool_choice}, or {@code null} for an absent, {@code null} or string
     * one (the string goes on as it is; upstream's chat parser refuses one it does not know).
     *
     * @param toolChoice the request's {@code tool_choice}
     * @param shape where the request writes a function's name
     * @return the restriction, or {@code null}
     * @throws IllegalArgumentException for a value that is neither a string nor an object, a function
     *     without a name, a malformed {@code allowed_tools}, and an object of any other type
     */
    static @Nullable ToolChoiceRestriction parse(JsonNode toolChoice, Shape shape) {
        if (toolChoice.isMissingNode() || toolChoice.isNull() || toolChoice.isTextual()) {
            return null;
        }
        if (!toolChoice.isObject()) {
            throw new IllegalArgumentException("'tool_choice' must be a string or an object (got " + toolChoice + ")");
        }
        String type = toolChoice.path("type").asText("");
        if ("function".equals(type)) {
            JsonNode name = functionName(toolChoice, shape);
            if (!name.isTextual() || name.asText().isEmpty()) {
                throw new IllegalArgumentException(
                        "tool_choice of type 'function' needs the function's 'name' (got " + toolChoice + ")");
            }
            Set<String> named = new LinkedHashSet<>();
            named.add(name.asText());
            return new ToolChoiceRestriction(true, "required", named);
        }
        if (!"allowed_tools".equals(type)) {
            throw new IllegalArgumentException("tool_choice type '" + type
                    + "' is not supported; use auto, none, required, a function or allowed_tools");
        }
        JsonNode allowedTools = shape == Shape.CHAT ? toolChoice.path("allowed_tools") : toolChoice;
        String mode = allowedTools.path("mode").asText("");
        JsonNode tools = allowedTools.path("tools");
        if (!allowedTools.path("mode").isTextual()
                || (!"auto".equals(mode) && !"required".equals(mode))
                || !tools.isArray()) {
            throw new IllegalArgumentException(
                    "allowed_tools requires mode auto or required and a tools array (got " + toolChoice + ")");
        }
        Set<String> names = new LinkedHashSet<>();
        for (JsonNode tool : tools) {
            if (!"function".equals(tool.path("type").asText(""))) {
                throw new IllegalArgumentException("allowed_tools entries must have type function (got " + tool + ")");
            }
            JsonNode name = functionName(tool, shape);
            if (!name.isTextual() || name.asText().isEmpty()) {
                throw new IllegalArgumentException(
                        "allowed_tools entries need the function's 'name' (got " + tool + ")");
            }
            names.add(name.asText());
        }
        if (names.isEmpty()) {
            if ("required".equals(mode)) {
                throw new IllegalArgumentException(
                        "Required allowed_tools must contain at least one function (got " + toolChoice + ")");
            }
            return new ToolChoiceRestriction(false, "none", names);
        }
        return new ToolChoiceRestriction(false, mode, names);
    }

    private static JsonNode functionName(JsonNode function, Shape shape) {
        return shape == Shape.CHAT ? function.path("function").path("name") : function.path("name");
    }

    /**
     * The choice as the chat API writes it: {@code "none"} for an empty set, a named function, or
     * {@code allowed_tools} with its mode.
     *
     * @return the {@code tool_choice} of a chat request
     */
    JsonNode toChatToolChoice() {
        if (allowed.isEmpty()) {
            return new TextNode(mode);
        }
        ObjectNode choice = JsonNodeFactory.instance.objectNode();
        if (function) {
            choice.put("type", "function");
            choice.putObject("function").put("name", allowed.iterator().next());
            return choice;
        }
        choice.put("type", "allowed_tools");
        ObjectNode allowedTools = choice.putObject("allowed_tools");
        allowedTools.put("mode", mode);
        ArrayNode tools = allowedTools.putArray("tools");
        for (String name : allowed) {
            ObjectNode tool = tools.addObject();
            tool.put("type", "function");
            tool.putObject("function").put("name", name);
        }
        return choice;
    }

    /**
     * The parameters with this choice as their {@code tool_choice} (see {@link #toChatToolChoice}).
     *
     * @param params the parameters to extend
     * @return a new instance with the choice applied
     */
    InferenceParameters applyTo(InferenceParameters params) {
        if (allowed.isEmpty()) {
            return params.withToolChoice(mode);
        }
        if (function) {
            return params.withToolChoiceFunction(allowed.iterator().next());
        }
        return params.withAllowedTools(mode, allowed.toArray(new String[0]));
    }

    /**
     * Check every name of the choice against the tools of the request: each must name exactly one.
     *
     * @param toolNames the names of the request's tools, in order
     * @throws IllegalArgumentException for a name no tool has, or more than one
     */
    void checkAgainst(List<String> toolNames) {
        for (String name : allowed) {
            int matching = Collections.frequency(toolNames, name);
            if (matching == 0) {
                throw new IllegalArgumentException("tool_choice names unknown tool '" + name + "'");
            }
            if (matching > 1) {
                throw new IllegalArgumentException(
                        "tool_choice names tool '" + name + "', which more than one supplied tool has");
            }
        }
    }
}
