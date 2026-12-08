// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.json;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.IOException;
import net.ladenthin.llama.value.RouterModelEvent;

/**
 * Pure JSON transform for one event of a llama.cpp server's {@code GET /models/sse} stream: the text after
 * {@code data:}, {@code {"model": "...", "event": "...", "data": {...}}} ({@code server_models_sse::notify} in
 * upstream {@code tools/server/server-models.cpp}).
 *
 * <p>Stateless; no dependency on JNI, native libraries or model state (see {@code
 * RouterModelEventParserTest}).
 */
public class RouterModelEventParser {

    /** Shared Jackson mapper; thread-safe. */
    private static final ObjectMapper OBJECT_MAPPER = new ObjectMapper();

    /** Creates a new {@link RouterModelEventParser}. */
    public RouterModelEventParser() {}

    /**
     * Parses one event.
     *
     * @param json the event's JSON text
     * @return the event; its status is {@code data.status} when that is a string, its exit code {@code
     *     data.exit_code} when that is a number
     * @throws IOException if the text is no JSON object or has no string {@code model} or {@code event}; the
     *     message names the text
     */
    public RouterModelEvent parse(String json) throws IOException {
        JsonNode root;
        try {
            root = OBJECT_MAPPER.readTree(json);
        } catch (IOException e) {
            throw new IOException("the model event is no JSON: " + json, e);
        }
        if (root == null || !root.isObject()) {
            throw new IOException("the model event is no JSON object: " + json);
        }
        JsonNode model = root.path("model");
        if (!model.isTextual()) {
            throw new IOException("the model event names no model: " + json);
        }
        JsonNode event = root.path("event");
        if (!event.isTextual()) {
            throw new IOException("the model event names no event: " + json);
        }
        JsonNode data = root.path("data");
        JsonNode status = data.path("status");
        JsonNode exitCode = data.path("exit_code");
        return new RouterModelEvent(
                model.asText(),
                event.asText(),
                status.isTextual() ? status.asText() : "",
                exitCode.isInt() ? exitCode.asInt() : 0,
                data.isObject() ? data.toString() : "{}");
    }
}
