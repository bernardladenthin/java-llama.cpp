// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
package net.ladenthin.llama.langchain4j;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.hasItem;

import dev.langchain4j.model.chat.Capability;
import org.junit.jupiter.api.Test;

/**
 * Both adapters say they take a JSON schema as the response format: without it langchain4j's
 * AiServices put the schema of a structured output into the prompt only and never sent it, so the
 * answer was not held to it (TODO K3). The adapters map {@code responseFormat()} with a schema to
 * llama.cpp's {@code json_schema} constraint.
 */
class JllamaCapabilitiesTest {

    @Test
    void theChatModelTakesAJsonSchema() {
        JllamaChatModel model = new JllamaChatModel(request -> {
            throw new AssertionError("no chat in this test");
        });
        assertThat(model.supportedCapabilities(), hasItem(Capability.RESPONSE_FORMAT_JSON_SCHEMA));
    }

    @Test
    void theStreamingChatModelTakesAJsonSchema() {
        JllamaStreamingChatModel model = new JllamaStreamingChatModel((parameters, sink) -> {
            throw new AssertionError("no chat in this test");
        });
        assertThat(model.supportedCapabilities(), hasItem(Capability.RESPONSE_FORMAT_JSON_SCHEMA));
    }
}
