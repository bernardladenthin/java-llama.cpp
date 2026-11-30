// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.anyOf;
import static org.hamcrest.Matchers.is;

import java.io.File;
import net.ladenthin.llama.parameters.ChatRequest;
import net.ladenthin.llama.parameters.InferenceParameters;
import net.ladenthin.llama.parameters.ModelParameters;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

/**
 * {@link ModelParameters#setJsonSchema(String)} holds every answer of the model to the schema: a chat
 * answer since llama.cpp b12853 (#31862), which applies it through the chat template, and a raw
 * completion as before. Until b12852 every chat request of a model loaded with it failed ("Failed to
 * initialize samplers": the schema's grammar refused the template's generation prompt), and so did
 * every chat request with a response format on this model until {@code patches/0059}: its Llama
 * vocabulary joins the space prefix with the {@code <} of {@code <|im_start|>}.
 */
class ServerJsonSchemaIntegrationTest {

    private static final String YES_OR_NO = "{\"enum\":[\"yes\",\"no\"]}";

    @Test
    void theModelsJsonSchemaHoldsAChatAnswerAndARawCompletion() {
        Assumptions.assumeTrue(new File(TestConstants.DRAFT_MODEL_PATH).exists(), "Draft model not found");
        ModelParameters parameters = new ModelParameters()
                .setModel(TestConstants.DRAFT_MODEL_PATH)
                .setCtxSize(256)
                .setGpuLayers(Integer.getInteger(TestConstants.PROP_TEST_NGL, TestConstants.DEFAULT_TEST_NGL))
                .setFit(false)
                .setJsonSchema(YES_OR_NO);
        try (LlamaModel model = new LlamaModel(parameters)) {
            String chat = model.chat(ChatRequest.empty()
                            .appendMessage("user", "Is water wet?")
                            .withInferenceCustomizer(p -> p.withNPredict(64).withTemperature(0.0f)))
                    .getFirstMessage()
                    .orElseThrow(AssertionError::new)
                    .getContent();
            // the chat template's grammar lets the answer start with up to two runs of white space
            assertThat(chat.trim(), anyOf(is("\"yes\""), is("\"no\"")));
            String raw = model.complete(
                    new InferenceParameters("Is water wet? ").withNPredict(8).withTemperature(0.0f));
            assertThat(raw, anyOf(is("\"yes\""), is("\"no\"")));
        }
    }
}
