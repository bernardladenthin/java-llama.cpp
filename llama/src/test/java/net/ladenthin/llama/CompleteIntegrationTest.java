// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.greaterThan;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.File;
import java.util.Arrays;
import java.util.List;
import net.ladenthin.llama.parameters.InferenceParameters;
import net.ladenthin.llama.parameters.ModelParameters;
import net.ladenthin.llama.value.CompletionResult;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

/**
 * {@link LlamaModel#complete(InferenceParameters)}, {@link LlamaModel#completeWithStats(InferenceParameters)} and
 * the batch forms post a task that is not streamed and receive its one result later. When the C API's raw stream
 * request streamed every body (2026-12-06, TODO CT6 taken too far), they returned the first chunk of the answer
 * -- a JSON reply cut after its first token. Each answer here is the whole answer the blocking call gives
 * ({@code cache_prompt} off, greedy).
 */
@ClaudeGenerated(
        purpose = "Guard that the non-streamed completion paths return the whole answer, as the blocking native "
                + "call does, also when the answer is many tokens long.")
class CompleteIntegrationTest {

    private static final ObjectMapper JSON = new ObjectMapper();
    private static LlamaModel model;

    @BeforeAll
    static void load() {
        assumeTrue(new File(TestConstants.DRAFT_MODEL_PATH).exists(), "draft model missing");
        model = new LlamaModel(new ModelParameters()
                .setModel(TestConstants.DRAFT_MODEL_PATH)
                .setCtxSize(256)
                .setParallel(2)
                .setGpuLayers(Integer.getInteger(TestConstants.PROP_TEST_NGL, TestConstants.DEFAULT_TEST_NGL)));
    }

    @AfterAll
    static void close() {
        if (model != null) {
            model.close();
        }
    }

    private static InferenceParameters request(String prompt) {
        return InferenceParameters.of(prompt)
                .withNPredict(16)
                .withSeed(42)
                .withTemperature(0.0f)
                .withCachePrompt(false);
    }

    private static String blocking(InferenceParameters parameters) throws Exception {
        return JSON.readTree(model.handleCompletions(parameters.toJson()))
                .path("content")
                .asText();
    }

    @Test
    void completeReturnsTheWholeAnswer() throws Exception {
        InferenceParameters parameters = request("def fibonacci(n):");
        String whole = blocking(parameters);
        assertThat(model.handleTokenize(whole, false, false).length(), greaterThan(10));
        assertEquals(whole, model.complete(parameters));
        CompletionResult stats = model.completeWithStats(parameters);
        assertEquals(whole, stats.getText());
    }

    @Test
    void theBatchFormsReturnEveryWholeAnswer() throws Exception {
        List<InferenceParameters> requests =
                Arrays.asList(request("def fibonacci(n):"), request("public static void main("));
        List<String> expected = Arrays.asList(blocking(requests.get(0)), blocking(requests.get(1)));
        assertEquals(expected, model.completeBatch(requests));
        List<InferenceParameters> again =
                Arrays.asList(request("def fibonacci(n):"), request("public static void main("));
        List<CompletionResult> results = model.completeBatchWithStats(again);
        assertEquals(expected.get(0), results.get(0).getText());
        assertEquals(expected.get(1), results.get(1).getText());
    }
}
