// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
package net.ladenthin.llama.ffm;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.greaterThan;
import static org.hamcrest.Matchers.greaterThanOrEqualTo;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.IOException;
import java.nio.file.Path;
import net.ladenthin.llama.parameters.ModelParameters;
import org.junit.jupiter.api.Test;

/**
 * A successful fill-in-the-middle request through the C API ({@code jllama_infill}), which needs a model
 * with FIM tokens: CI's draft model has none, its MTP model ({@code small-test-f16.gguf}, 95 MB, a Qwen3.5
 * vocabulary with {@code <|fim_prefix|>}, {@code <|fim_suffix|>} and {@code <|fim_middle|>}) has them
 * ({@code .github/models.csv}, feature {@code mtp}). The refusal of a model without them is
 * FfmLlamaModelIntegrationTest's. Self-skips without the model.
 */
class FfmInfillIntegrationTest {

    private static final ObjectMapper JSON = new ObjectMapper();

    static final String FIM_MODEL_PROPERTY = "net.ladenthin.llama.ffm.fim.model";
    static final String DEFAULT_FIM_MODEL = "models/small-test-f16.gguf";

    private static final String PREFIX = "def add(a, b):\n    ";
    private static final String SUFFIX = "\n\nprint(add(1, 2))\n";

    /** Greedy, four tokens, the whole prompt evaluated: two requests can be compared token for token. */
    private static String request() {
        return "{\"input_prefix\": " + quote(PREFIX) + ", \"input_suffix\": " + quote(SUFFIX)
                + ", \"n_predict\": 4, \"top_k\": 1, \"seed\": 1, \"cache_prompt\": false}";
    }

    private static String quote(String text) {
        try {
            return JSON.writeValueAsString(text);
        } catch (IOException e) {
            throw new IllegalStateException(e);
        }
    }

    @Test
    void anInfillEvaluatesThePrefixTheSuffixAndTheFimTokensAndTheRawPathEvaluatesTheSame() throws IOException {
        Path path = FfmTestSupport.assumeFile(FIM_MODEL_PROPERTY, DEFAULT_FIM_MODEL);
        try (FfmLlamaModel model = FfmLlamaModel.load(new ModelParameters()
                .setModel(path.toString())
                .setCtxSize(256)
                .setGpuLayers(0)
                .setThreads(2)
                .setFit(false))) {
            JsonNode infill = JSON.readTree(model.infill(request()));
            assertTrue(infill.get("content").isTextual(), infill.toString());
            assertThat(infill.get("tokens_predicted").asInt(), greaterThan(0));
            int evaluated = infill.get("tokens_evaluated").asInt();
            // the prefix, the suffix and the three FIM tokens at least
            int text = model.tokenize(PREFIX, false).length + model.tokenize(SUFFIX, false).length;
            assertThat(evaluated, greaterThanOrEqualTo(text + 3));

            // the same fields on the raw completion path build the same prompt (F246) and, greedy,
            // answer the same tokens
            JsonNode raw = JSON.readTree(model.completions(request()));
            assertEquals(evaluated, raw.get("tokens_evaluated").asInt(), raw.toString());
            assertEquals(infill.get("content").asText(), raw.get("content").asText());

            // and the same infill again gives the same answer
            assertEquals(infill.get("content").asText(), JSON.readTree(model.infill(request())).get("content").asText());
        }
    }
}
