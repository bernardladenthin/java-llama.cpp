// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
package net.ladenthin.llama.ffm;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.closeTo;
import static org.hamcrest.Matchers.contains;
import static org.hamcrest.Matchers.greaterThan;
import static org.hamcrest.Matchers.is;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import net.ladenthin.llama.args.PoolingType;
import net.ladenthin.llama.parameters.ModelParameters;
import org.junit.jupiter.api.Test;

/**
 * The answers of a model loaded for embeddings, reranking or decisions, through the C API: the float
 * vector {@code jllama_embed} hands over (read and released by {@code takeFloats} /
 * {@code jllama_floats_free}), the embeddings, rerank and {@code /v1/systemone} objects. The other
 * integration test covers the refusals of a model loaded for none of them. Each part self-skips without
 * its model: CI's draft model (loaded with {@code --embedding}), its reranker and its decision model
 * ({@code .github/models.csv}, features {@code draft rerank decision}).
 */
class FfmEmbeddingRerankDecisionIntegrationTest {

    private static final ObjectMapper JSON = new ObjectMapper();

    static final String RERANK_MODEL_PROPERTY = "net.ladenthin.llama.ffm.rerank.model";
    static final String DEFAULT_RERANK_MODEL = "models/jina-reranker-v1-tiny-en-Q4_0.gguf";
    static final String DECISION_MODEL_PROPERTY = "net.ladenthin.llama.ffm.decision.model";
    static final String DEFAULT_DECISION_MODEL = "models/tinylaya-for-testing-Q8_0.gguf";

    /** The request of upstream's own {@code test_systemone.py}: one question of each type. */
    private static final String DECISION_REQUEST = "{"
            + "\"state\":\"I was charged twice for my order last week and nobody has replied.\","
            + "\"questions\":{"
            + "\"route\":{\"type\":\"choice\",\"instructions\":\"Which team should handle this?\","
            + "\"criteria\":{\"billing\":\"payments and refunds\",\"shipping\":null,\"technical\":null}},"
            + "\"urgency\":{\"type\":\"score\",\"instructions\":\"How urgent is this?\","
            + "\"criteria\":[\"can wait\",\"this week\",\"today\",\"right now\"]},"
            + "\"angry\":{\"type\":\"noul\",\"instructions\":\"Is the customer angry?\"}"
            + "}}";

    private static ModelParameters base(Path model, int ctx) {
        return new ModelParameters()
                .setModel(model.toString())
                .setCtxSize(ctx)
                .setGpuLayers(0)
                .setThreads(2)
                .setFit(false);
    }

    @Test
    void anEmbeddingIsTheModelsWidthOfFiniteValuesAndTheSameForTheSameText() throws IOException {
        Path path = FfmTestSupport.assumeModel();
        try (FfmLlamaModel model =
                FfmLlamaModel.load(base(path, 256).enableEmbedding().setPoolingType(PoolingType.MEAN))) {
            int width = JSON.readTree(model.meta()).get("n_embd").asInt();
            assertThat(width, greaterThan(0));

            float[] hello = model.embed("Hello world");
            assertEquals(width, hello.length);
            double norm = 0;
            for (float v : hello) {
                assertTrue(Float.isFinite(v), "a value is not finite: " + v);
                norm += v * (double) v;
            }
            assertThat(norm, greaterThan(0.0));
            assertArrayEquals(hello, model.embed("Hello world"), "the same text embedded twice");

            float[] other = model.embed("A completely different sentence about trains.");
            assertEquals(width, other.length);
            boolean differs = false;
            for (int i = 0; i < width; i++) {
                differs |= other[i] != hello[i];
            }
            assertTrue(differs, "two different texts have the same embedding");
        }
    }

    @Test
    void theEmbeddingsRequestAnswersOneVectorPerInputInBothShapes() throws IOException {
        Path path = FfmTestSupport.assumeModel();
        try (FfmLlamaModel model =
                FfmLlamaModel.load(base(path, 256).enableEmbedding().setPoolingType(PoolingType.MEAN))) {
            int width = JSON.readTree(model.meta()).get("n_embd").asInt();
            String request = "{\"input\": [\"first\", \"second\"]}";

            JsonNode oai = JSON.readTree(model.embeddings(request, true));
            assertThat(oai.get("object").asText(), is("list"));
            assertEquals(2, oai.get("data").size());
            for (int i = 0; i < 2; i++) {
                JsonNode entry = oai.get("data").get(i);
                assertEquals(i, entry.get("index").asInt());
                assertEquals(width, entry.get("embedding").size());
            }
            assertThat(oai.get("usage").get("prompt_tokens").asInt(), greaterThan(0));

            JsonNode own = JSON.readTree(model.embeddings(request, false));
            assertTrue(own.isArray(), own.toString());
            assertEquals(2, own.size());
        }
    }

    @Test
    void aRerankScoresEveryDocumentOnceByItsIndex() throws IOException {
        Path path = FfmTestSupport.assumeFile(RERANK_MODEL_PROPERTY, DEFAULT_RERANK_MODEL);
        try (FfmLlamaModel model = FfmLlamaModel.load(base(path, 512).enableReranking())) {
            String[] documents = {
                "Paris is the capital of France.", "Bananas are yellow.", "The Eiffel Tower is in Paris."
            };
            JsonNode results = JSON.readTree(model.rerank("Where is the Eiffel Tower?", documents));
            assertTrue(results.isArray(), results.toString());
            assertEquals(documents.length, results.size());
            List<Integer> indices = new ArrayList<>();
            double[] scores = new double[documents.length];
            for (JsonNode result : results) {
                int index = result.get("index").asInt();
                indices.add(index);
                scores[index] = result.get("score").asDouble();
                assertTrue(Double.isFinite(scores[index]), result.toString());
            }
            indices.sort(null);
            assertThat(indices, contains(0, 1, 2));
            // the reranker is a real one: the banana is the least relevant document
            assertThat(scores[1] < scores[2] && scores[1] < scores[0], is(true));
        }
    }

    @Test
    void aDecisionModelAnswersEveryQuestionType() throws IOException {
        Path path = FfmTestSupport.assumeFile(DECISION_MODEL_PROPERTY, DEFAULT_DECISION_MODEL);
        try (FfmLlamaModel model = FfmLlamaModel.load(base(path, 1024))) {
            JsonNode response = JSON.readTree(model.systemOne(DECISION_REQUEST));
            JsonNode answers = response.get("answers");
            List<String> names = new ArrayList<>();
            answers.fieldNames().forEachRemaining(names::add);
            assertThat(names, contains("route", "urgency", "angry"));
            assertThat(sum(answers.get("route").get("probabilities")), closeTo(1.0, 1e-3));
            assertThat(sum(answers.get("urgency").get("probabilities")), closeTo(1.0, 1e-3));
            assertThat(answers.get("angry").get("noul").asDouble(), closeTo(0.5, 0.5));
            assertThat(response.get("usage").get("input_tokens").asInt(), greaterThan(0));
        }
    }

    private static double sum(JsonNode probabilities) {
        double total = 0;
        if (probabilities.isArray()) {
            for (JsonNode p : probabilities) {
                total += p.asDouble();
            }
        } else {
            for (JsonNode p : (Iterable<JsonNode>) probabilities::elements) {
                total += p.asDouble();
            }
        }
        return total;
    }
}
