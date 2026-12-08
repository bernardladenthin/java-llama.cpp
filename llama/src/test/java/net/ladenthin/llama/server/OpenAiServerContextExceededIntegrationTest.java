// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.server;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.greaterThan;
import static org.hamcrest.Matchers.is;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ObjectNode;
import java.io.File;
import java.io.IOException;
import net.ladenthin.llama.ClaudeGenerated;
import net.ladenthin.llama.LlamaModel;
import net.ladenthin.llama.TestConstants;
import net.ladenthin.llama.parameters.ModelParameters;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

/**
 * A prompt larger than the context, refused by the native layer, reaches the client as llama.cpp's own
 * server answers it: {@code exceed_context_size_error} with the request's tokens and the slot's context,
 * the status as the integer {@code code} (TODO O7). The numbers are read from upstream's message, so this
 * test is what notices when upstream words it differently.
 */
@ClaudeGenerated(
        purpose = "Pin that OpenAiCompatServer answers a prompt larger than the context with upstream's "
                + "exceed_context_size_error, n_prompt_tokens and n_ctx, through the real native refusal.")
public class OpenAiServerContextExceededIntegrationTest extends OpenAiServerTestSupport {

    private static final ObjectMapper JSON = new ObjectMapper();

    @Test
    public void aPromptLargerThanTheContextIsAnsweredWithItsNumbers() throws IOException {
        Assumptions.assumeTrue(
                new File(TestConstants.DRAFT_MODEL_PATH).exists(),
                "Draft model not found, skipping OpenAiServerContextExceededIntegrationTest");
        ModelParameters parameters = new ModelParameters()
                .setModel(TestConstants.DRAFT_MODEL_PATH)
                .setCtxSize(64)
                .setGpuLayers(Integer.getInteger(TestConstants.PROP_TEST_NGL, TestConstants.DEFAULT_TEST_NGL))
                .setFit(false)
                .setParallel(1);
        StringBuilder longText = new StringBuilder();
        for (int i = 0; i < 300; i++) {
            longText.append("word ").append(i).append(' ');
        }
        try (LlamaModel model = new LlamaModel(parameters);
                OpenAiCompatServer server = new OpenAiCompatServer(
                                model, OpenAiServerConfig.builder().port(0).build())
                        .start()) {
            ObjectNode body = JSON.createObjectNode();
            body.putArray("messages").addObject().put("role", "user").put("content", longText.toString());
            body.put("max_tokens", 2);
            Response response = post(server.getPort(), "/v1/chat/completions", body.toString(), "");
            assertThat(response.body, response.code, is(400));
            JsonNode error = JSON.readTree(response.body).path("error");
            assertThat(response.body, error.path("type").asText(), is("exceed_context_size_error"));
            assertThat(error.path("code").asInt(), is(400));
            // llama.cpp pads the context to a multiple of 256
            assertThat(error.path("n_ctx").asInt(), is(256));
            assertThat(error.path("n_prompt_tokens").asInt(), greaterThan(256));

            // the model answers the next request
            Response next = post(
                    server.getPort(),
                    "/v1/chat/completions",
                    "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"max_tokens\":2}",
                    "");
            assertThat(next.body, next.code, is(200));
        }
    }
}
