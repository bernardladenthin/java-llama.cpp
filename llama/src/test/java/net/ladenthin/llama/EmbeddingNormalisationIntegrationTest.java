// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.File;
import java.util.Arrays;
import java.util.List;
import net.ladenthin.llama.args.PoolingType;
import net.ladenthin.llama.parameters.ModelParameters;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

/**
 * {@link ModelParameters#setEmbeddingNormalisation(int)} reaches {@link LlamaModel#embed(String)} and
 * {@link LlamaModel#embed(java.util.Collection)}. Both engine paths built their tasks with the default
 * normalisation (Euclidean), whatever the load said, until 2026-12-06 (found with TODO K11). The C API test is
 * {@code CApiBert.TheNormalisationOfTheLoadReachesEverySingleEmbedding}.
 */
@ClaudeGenerated(
        purpose = "Pin that the load's embedding normalisation (taxicab) reaches the single and the batch "
                + "embedding of the draft model, and that both agree.")
public class EmbeddingNormalisationIntegrationTest {

    private static final String TEXT = "The quick brown fox jumps over the lazy dog.";

    @BeforeAll
    static void needsTheDraftModel() {
        Assumptions.assumeTrue(
                new File(TestConstants.DRAFT_MODEL_PATH).exists(),
                "Draft model not found, skipping EmbeddingNormalisationIntegrationTest");
    }

    @Test
    public void theNormalisationOfTheLoadReachesTheSingleAndTheBatchEmbedding() {
        try (LlamaModel model = new LlamaModel(new ModelParameters()
                .setModel(TestConstants.DRAFT_MODEL_PATH)
                .setCtxSize(128)
                .setGpuLayers(0)
                .setFit(false)
                .enableEmbedding()
                .setPoolingType(PoolingType.MEAN)
                .setEmbeddingNormalisation(1))) {
            float[] single = model.embed(TEXT);
            double taxicab = 0;
            for (float v : single) {
                taxicab += Math.abs(v);
            }
            assertEquals(1.0, taxicab, 1e-3, "the taxicab norm of a taxicab-normalised vector");
            List<float[]> batch = model.embed(Arrays.asList(TEXT, "Another sentence."));
            assertEquals(2, batch.size());
            assertArrayEquals(single, batch.get(0), 1e-4f);
            double batchTaxicab = 0;
            for (float v : batch.get(1)) {
                batchTaxicab += Math.abs(v);
            }
            assertTrue(Math.abs(batchTaxicab - 1.0) < 1e-3, "the second text of the batch: " + batchTaxicab);
        }
    }
}
