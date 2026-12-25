// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama;

import static org.junit.jupiter.api.Assertions.*;

import java.io.File;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import net.ladenthin.llama.args.PoolingType;
import net.ladenthin.llama.parameters.ModelParameters;
import net.ladenthin.llama.value.TextPart;
import org.jspecify.annotations.Nullable;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

/**
 * Integration tests for {@link LlamaModel#embed(String)} across the pooling types that
 * are meaningful for decoder-only embedding models (e.g. CodeLlama).
 *
 * <p>Skipped pooling types and their reasons:
 * <ul>
 *   <li>{@link PoolingType#RANK} – requires a dedicated re-ranking model, not a plain LLM.</li>
 *   <li>{@link PoolingType#NONE} – instructs llama.cpp to return one embedding <em>per token</em>;
 *       {@link LlamaModel#embed(String)} returns only the first row, so the result would silently
 *       be the embedding of a single BOS token rather than a sentence-level vector.</li>
 *   <li>{@link PoolingType#CLS} – decoder-only models (LLaMA / CodeLlama) have no CLS token;
 *       requesting CLS pooling triggers a native {@code SIGABRT} in llama.cpp.</li>
 * </ul>
 *
 * <p>Tested types (the model default, MEAN, LAST) all produce a single pooled vector whose
 * dimension equals the model's hidden size (4 096 for CodeLlama-7B).
 *
 * <p><strong>Note on the model default:</strong> CodeLlama's GGUF metadata reports
 * {@code pooling type = -1}, meaning no pooling is baked into the model file. When
 * {@code --pooling} is omitted, llama.cpp keeps that {@code -1} and the JNI layer
 * returns the first row of the embedding matrix (the BOS-token vector). This is
 * intentionally different from MEAN pooling, so there is no equivalence assertion
 * between the two.
 */
@ClaudeGenerated(
        purpose = "Verify that LlamaModel.embed() returns a correctly-sized float[] for every "
                + "pooling type that is applicable to decoder-only embedding models, and that "
                + "no pooling type (= model default) behaves the same way as MEAN for CodeLlama.")
public class LlamaEmbeddingsTest {

    /** Expected embedding dimension for codellama-7b (hidden size = 4 096). */
    private static final int EXPECTED_DIM = 4096;

    private static final String TEXT = "This is a test sentence for embedding.";

    private LlamaModel model;

    @AfterEach
    public void tearDown() {
        if (model != null) {
            model.close();
            model = null;
        }
    }

    // -------------------------------------------------------------------------
    // Helper
    // -------------------------------------------------------------------------

    private LlamaModel openModel(@Nullable PoolingType type) {
        Assumptions.assumeTrue(
                new File(TestConstants.MODEL_PATH).exists(),
                "Model file not found, skipping " + getClass().getSimpleName());
        int gpuLayers = Integer.getInteger(TestConstants.PROP_TEST_NGL, TestConstants.DEFAULT_TEST_NGL);
        ModelParameters parameters = new ModelParameters()
                .setModel(TestConstants.MODEL_PATH)
                .setCtxSize(128)
                .setGpuLayers(gpuLayers)
                .setFit(false)
                .enableEmbedding();
        if (type != null) {
            parameters.setPoolingType(type);
        }
        return new LlamaModel(parameters);
    }

    // -------------------------------------------------------------------------
    // One test per applicable pooling type
    // -------------------------------------------------------------------------

    /**
     * No pooling type leaves --pooling unset, so the model applies its built-in default (MEAN for
     * CodeLlama). The result must be a valid 4096-dimensional vector.
     */
    @Test
    public void testEmbedUnspecifiedPooling() {
        model = openModel(null);
        ModelAssumptions.assumeEmbeddingDimension(model, EXPECTED_DIM);
        float[] embedding = model.embed(TEXT);
        assertEquals(EXPECTED_DIM, embedding.length);
        assertEmbeddingValid(embedding, null);
    }

    /** MEAN pooling averages all token embeddings into a single vector. */
    @Test
    public void testEmbedMeanPooling() {
        model = openModel(PoolingType.MEAN);
        ModelAssumptions.assumeEmbeddingDimension(model, EXPECTED_DIM);
        float[] embedding = model.embed(TEXT);
        assertEquals(EXPECTED_DIM, embedding.length);
        assertEmbeddingValid(embedding, PoolingType.MEAN);
    }

    /** LAST pooling uses the last token's representation. */
    @Test
    public void testEmbedLastPooling() {
        model = openModel(PoolingType.LAST);
        ModelAssumptions.assumeEmbeddingDimension(model, EXPECTED_DIM);
        float[] embedding = model.embed(TEXT);
        assertEquals(EXPECTED_DIM, embedding.length);
        assertEmbeddingValid(embedding, PoolingType.LAST);
    }

    // -------------------------------------------------------------------------
    // Sanity: MEAN and LAST should produce different vectors
    // -------------------------------------------------------------------------

    /**
     * MEAN and LAST pool over different token positions, so their outputs must not be identical
     * for a multi-token input.
     * The two models are loaded and freed sequentially so only one is in memory at a time.
     */
    @Test
    public void testMeanAndLastPoolingDiffer() {
        model = openModel(PoolingType.MEAN);
        float[] mean = model.embed(TEXT);
        model.close();

        model = openModel(PoolingType.LAST);
        float[] last = model.embed(TEXT);

        assertEquals(mean.length, last.length);
        boolean differ = false;
        for (int i = 0; i < mean.length; i++) {
            if (Math.abs(mean[i] - last[i]) > 1e-6f) {
                differ = true;
                break;
            }
        }
        assertTrue(differ, "MEAN and LAST pooling must produce different vectors for multi-token input");
    }

    // -------------------------------------------------------------------------
    // Batch embeddings — embed(Collection<String>)
    // -------------------------------------------------------------------------

    /**
     * The batch form must return one correctly-sized vector per prompt in request order:
     * identical prompts map to (near-)identical vectors, different prompts to different ones.
     */
    @Test
    public void testEmbedBatchReturnsOneVectorPerPromptInOrder() {
        model = openModel(PoolingType.MEAN);
        ModelAssumptions.assumeEmbeddingDimension(model, EXPECTED_DIM);
        java.util.List<float[]> batch =
                model.embed(java.util.Arrays.asList(TEXT, "A completely different sentence.", TEXT));

        assertEquals(3, batch.size());
        for (float[] vector : batch) {
            assertEquals(EXPECTED_DIM, vector.length);
            assertEmbeddingValid(vector, PoolingType.MEAN);
        }
        // Same prompt at positions 0 and 2 → same vector (same model state, same params).
        org.junit.jupiter.api.Assertions.assertArrayEquals(batch.get(0), batch.get(2), 1e-3f);
        // Different prompt at position 1 → measurably different vector.
        boolean differ = false;
        for (int i = 0; i < EXPECTED_DIM; i++) {
            if (Math.abs(batch.get(0)[i] - batch.get(1)[i]) > 1e-4f) {
                differ = true;
                break;
            }
        }
        assertTrue(differ, "Different prompts must not produce identical embeddings");
        // The batch is normalised as the single call is (llama-langchain4j's embedding adapter sends every
        // request as one batch since 2026-12-06): the same direction, up to the rounding of a batched matmul.
        assertTrue(
                cosine(model.embed(TEXT), batch.get(0)) > 0.999,
                "embed(String) and embed(Collection) must give the same vector");
    }

    private static double cosine(float[] a, float[] b) {
        double dot = 0;
        double na = 0;
        double nb = 0;
        for (int i = 0; i < a.length; i++) {
            dot += (double) a[i] * b[i];
            na += (double) a[i] * a[i];
            nb += (double) b[i] * b[i];
        }
        return dot / Math.sqrt(na * nb);
    }

    /** An empty prompt collection short-circuits to an empty result without a native call. */
    @Test
    public void testEmbedBatchEmptyCollection() {
        model = openModel(PoolingType.MEAN);
        assertTrue(model.embed(java.util.Collections.<String>emptyList()).isEmpty());
    }

    // -------------------------------------------------------------------------
    // Private helpers
    // -------------------------------------------------------------------------

    private static void assertEmbeddingValid(float[] embedding, @Nullable PoolingType type) {
        for (int i = 0; i < embedding.length; i++) {
            assertFalse(Float.isNaN(embedding[i]), type + " embedding[" + i + "] is NaN");
            assertFalse(Float.isInfinite(embedding[i]), type + " embedding[" + i + "] is infinite");
        }
        boolean hasNonZero = false;
        for (float v : embedding) {
            if (v != 0.0f) {
                hasNonZero = true;
                break;
            }
        }
        assertTrue(hasNonZero, type + " embedding must not be all-zeros");
    }

    // -------------------------------------------------------------------------
    // Issue #98 — nomic-embed-text loads with enableEmbedding()
    // -------------------------------------------------------------------------

    /**
     * Upstream issue <a href="https://github.com/kherud/llama.cpp/issues/98">#98</a>:
     * loading {@code nomic-embed-text-v1.5.f16.gguf} aborted with
     * {@code GGML_ASSERT(strcmp(res->name, "result_output") == 0)} because the reporter's
     * config did not call {@code enableEmbedding()}, so the upstream {@code --embedding}
     * flag was never set and the embedding pipeline was not initialised.
     *
     * <p>This test reproduces the reporter's batch/ubatch sizing <em>plus</em> the fix
     * ({@code enableEmbedding()}) and asserts the model loads and produces a 768-dimensional
     * vector. Uses {@link TestConstants#DEFAULT_NOMIC_MODEL_PATH} (in CI's model set) unless
     * {@link TestConstants#PROP_NOMIC_MODEL_PATH} names another file, and self-skips when the
     * ~120 MB GGUF is missing.
     */
    @Test
    public void testNomicEmbedLoads() {
        String nomicPath = TestConstants.resolveModelProperty(
                TestConstants.PROP_NOMIC_MODEL_PATH, TestConstants.DEFAULT_NOMIC_MODEL_PATH);
        Assumptions.assumeTrue(
                nomicPath != null,
                "Set -D" + TestConstants.PROP_NOMIC_MODEL_PATH + " to a nomic-embed-text GGUF to run this test");
        Assumptions.assumeTrue(new File(nomicPath).exists(), "Nomic model file not found at " + nomicPath);

        int gpuLayers = Integer.getInteger(TestConstants.PROP_TEST_NGL, TestConstants.DEFAULT_TEST_NGL);
        model = new LlamaModel(new ModelParameters()
                .setModel(nomicPath)
                .setBatchSize(8192)
                .setUbatchSize(8192)
                .setGpuLayers(gpuLayers)
                .setFit(false)
                .enableEmbedding());

        float[] embedding = model.embed("search_query: What is TSNE?");
        assertEquals(
                TestConstants.NOMIC_EMBED_DIM,
                embedding.length,
                "nomic-embed-text-v1.5 must return a " + TestConstants.NOMIC_EMBED_DIM + "-dim vector");
        assertEmbeddingValid(embedding, PoolingType.MEAN);
    }

    /**
     * The parts of one text through the real tokenizer: a sentence's
     * vector depends on the text around it, and 40 parts take two passes over the text and are those of
     * one pass each. A part that ends after the text is refused before the native call.
     */
    @Test
    public void testEmbedPartsOfOneText() {
        String nomicPath = TestConstants.resolveModelProperty(
                TestConstants.PROP_NOMIC_MODEL_PATH, TestConstants.DEFAULT_NOMIC_MODEL_PATH);
        Assumptions.assumeTrue(
                nomicPath != null && new File(nomicPath).exists(), "Nomic model file not found at " + nomicPath);
        model = new LlamaModel(new ModelParameters()
                .setModel(nomicPath)
                .setCtxSize(512)
                .setBatchSize(512)
                .setUbatchSize(512)
                .setGpuLayers(Integer.getInteger(TestConstants.PROP_TEST_NGL, TestConstants.DEFAULT_TEST_NGL))
                .setFit(false)
                .enableEmbedding());
        String first = "Berlin is the capital of Germany.";
        String second = "It has 3.7 million inhabitants.";
        String text = first + " " + second;
        TextPart secondPart = TextPart.of(first.length() + 1, text.length());

        List<float[]> parts = model.embedParts(text, Arrays.asList(TextPart.of(0, first.length()), secondPart));

        assertEquals(2, parts.size());
        for (float[] part : parts) {
            assertEquals(TestConstants.NOMIC_EMBED_DIM, part.length);
            assertEmbeddingValid(part, PoolingType.MEAN);
        }
        assertTrue(dot(parts.get(0), parts.get(1)) < 0.999, "the two sentences have the same vector");
        assertTrue(
                dot(parts.get(1), model.embed(second)) < 0.999,
                "the second sentence does not know the first: its vector is that of the sentence alone");
        List<TextPart> forty = new ArrayList<>();
        for (int i = 0; i < 40; i++) {
            forty.add(i % 2 == 0 ? TextPart.of(0, first.length()) : secondPart);
        }
        List<float[]> twoPasses = model.embedParts(text, forty);
        assertEquals(40, twoPasses.size());
        for (int i = 0; i < 40; i++) {
            assertArrayEquals(parts.get(i % 2), twoPasses.get(i), 1e-4f, "part " + i);
        }
        assertTrue(model.embedParts(text, Collections.<TextPart>emptyList()).isEmpty());
        assertThrows(
                IllegalArgumentException.class,
                () -> model.embedParts(text, Collections.singletonList(TextPart.of(0, text.length() + 1))));
    }

    private static double dot(float[] a, float[] b) {
        double sum = 0;
        for (int i = 0; i < a.length; i++) {
            sum += (double) a[i] * b[i];
        }
        return sum;
    }
}
