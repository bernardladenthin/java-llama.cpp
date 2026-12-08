// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.langchain4j;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.greaterThan;
import static org.hamcrest.Matchers.is;
import static org.hamcrest.Matchers.notNullValue;

import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.output.Response;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import net.ladenthin.llama.LlamaModel;
import net.ladenthin.llama.parameters.ModelParameters;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

/**
 * End-to-end smoke test for {@link JllamaEmbeddingModel} over a real embedding model. Self-skips
 * unless {@code -Dnet.ladenthin.llama.langchain4j.embedding.model=/abs/path/to/embedding.gguf}
 * points at a GGUF loadable in embedding mode (and the native library is present), mirroring the
 * core project's model-gated tests. CI fetches the nomic embedding model of
 * {@code .github/models.csv} (feature {@code embedding}) for the integration job.
 */
class JllamaEmbeddingModelIntegrationTest {

    private static Path modelPath() {
        Path resolved = TestModelPaths.fromProperty("net.ladenthin.llama.langchain4j.embedding.model");
        Assumptions.assumeTrue(resolved != null, "embedding model path property not set");
        Assumptions.assumeTrue(Files.exists(resolved), "embedding model file not present: " + resolved);
        return resolved;
    }

    @Test
    void embedsAllSegmentsInInputOrder() {
        Path model = modelPath();
        try (LlamaModel llama =
                new LlamaModel(new ModelParameters().setModel(model.toString()).enableEmbedding())) {
            JllamaEmbeddingModel embeddingModel = new JllamaEmbeddingModel(llama);

            List<TextSegment> segments = Arrays.asList(
                    TextSegment.from("The cat sleeps on the sofa."),
                    TextSegment.from("Quarterly revenue grew by five percent."),
                    TextSegment.from("A kitten is napping on the couch."));
            Response<List<Embedding>> response = embeddingModel.embedAll(segments);

            assertThat(response, is(notNullValue()));
            List<Embedding> vectors = response.content();
            assertThat(vectors.size(), is(3));
            assertThat(vectors.get(0).vector().length, is(greaterThan(0)));
            // the order of the inputs, and what an embedding is for (TODO K8): the two sentences about a
            // cat on a sofa are closer to each other than either is to the one about revenue
            double cats = cosine(vectors.get(0), vectors.get(2));
            assertThat(cats, is(greaterThan(cosine(vectors.get(0), vectors.get(1)))));
            assertThat(cats, is(greaterThan(cosine(vectors.get(2), vectors.get(1)))));
            // the same text alone is the same vector as in the batch
            float[] alone = embeddingModel.embed(segments.get(1)).content().vector();
            assertThat(cosine(Embedding.from(alone), vectors.get(1)), is(greaterThan(0.999)));
        }
    }

    private static double cosine(Embedding a, Embedding b) {
        float[] x = a.vector();
        float[] y = b.vector();
        double dot = 0;
        double nx = 0;
        double ny = 0;
        for (int i = 0; i < x.length; i++) {
            dot += (double) x[i] * y[i];
            nx += (double) x[i] * x[i];
            ny += (double) y[i] * y[i];
        }
        return dot / Math.sqrt(nx * ny);
    }
}
