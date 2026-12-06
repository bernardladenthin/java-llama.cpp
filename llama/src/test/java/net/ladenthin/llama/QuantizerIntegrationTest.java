// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import net.ladenthin.llama.args.QuantizationType;
import net.ladenthin.llama.exception.LlamaException;
import net.ladenthin.llama.parameters.InferenceParameters;
import net.ladenthin.llama.parameters.ModelParameters;
import net.ladenthin.llama.value.ModelMeta;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * Integration tests for {@link LlamaQuantizer} against a real GGUF. Uses the small draft model
 * (AMD-Llama-135m, Q2_K) so the re-quantization round trip stays fast; the produced Q4_0 file is
 * then loaded and asked for a short completion, proving the output is a valid, loadable model.
 */
@ClaudeGenerated(
        purpose = "Exercise llama_model_quantize end to end over the JNI surface: successful "
                + "re-quantization producing a loadable GGUF, the default refusal to requantize "
                + "an already-quantized input, and the missing-input error path.")
public class QuantizerIntegrationTest {

    @TempDir
    static Path tempDir;

    private static void assumeDraftModel() {
        Assumptions.assumeTrue(
                new File(TestConstants.DRAFT_MODEL_PATH).exists(),
                "Draft model not found, skipping QuantizerIntegrationTest");
    }

    /**
     * Below this the Q4_0 output can be under the 10 MB the round trip asserts: Q4_0 stores 4.5 bits a
     * weight, so 100 M parameters are about 56 MB. CI's draft model, AMD-Llama-135m, has about 134 M.
     */
    private static final long MIN_PARAMETERS_FOR_SIZE_CHECK = 100_000_000L;

    /**
     * What a GGUF file holds besides its tensors -- the vocabulary and the other metadata -- which a
     * target of bits per weight does not count; the draft model's is about 1 MB.
     */
    private static final long METADATA_SLACK_BYTES = 4_000_000L;

    /** The file types llama.cpp does not count as quantized ({@code llama_ftype_name}); the rest are. */
    private static final java.util.List<String> UNQUANTIZED_FTYPES = java.util.Arrays.asList("all F32", "F16", "BF16");

    /**
     * The metadata of the draft model as llama.cpp loads it: parameter count and file type, which a
     * GGUF need not declare in its key/value table (llama.cpp guesses the file type from the tensors).
     */
    private static ModelMeta draftModelMeta() {
        int gpuLayers = Integer.getInteger(TestConstants.PROP_TEST_NGL, TestConstants.DEFAULT_TEST_NGL);
        try (LlamaModel model = new LlamaModel(new ModelParameters()
                .setModel(TestConstants.DRAFT_MODEL_PATH)
                .setCtxSize(128)
                .setGpuLayers(gpuLayers)
                .setFit(false))) {
            return model.getModelMeta();
        }
    }

    private static boolean isQuantized(String ftype) {
        return !UNQUANTIZED_FTYPES.contains(ftype.replace("(guessed) ", ""));
    }

    @Test
    public void quantize_producesLoadableModel() throws Exception {
        assumeDraftModel();
        long parameters = draftModelMeta().getNParams();
        Assumptions.assumeTrue(
                parameters >= MIN_PARAMETERS_FOR_SIZE_CHECK,
                "needs CI's AMD-Llama-135m: the test asserts a Q4_0 output above 10 MB, this model has " + parameters
                        + " parameters");
        Path output = tempDir.resolve("draft-q4_0.gguf");

        LlamaQuantizer.quantize(TestConstants.DRAFT_MODEL_PATH, output.toString(), QuantizationType.Q4_0, 0, true);

        assertTrue(Files.exists(output), "quantized output must exist");
        assertTrue(Files.size(output) > 10_000_000L, "quantized 135M model should be well above 10 MB");

        int gpuLayers = Integer.getInteger(TestConstants.PROP_TEST_NGL, TestConstants.DEFAULT_TEST_NGL);
        try (LlamaModel model = new LlamaModel(new ModelParameters()
                .setModel(output.toString())
                .setCtxSize(128)
                .setGpuLayers(gpuLayers)
                .setFit(false))) {
            String completion = model.complete(
                    new InferenceParameters("def main():").withNPredict(4).withTemperature(0.0f));
            assertNotNull(completion, "quantized model must be able to complete");
        }
    }

    /**
     * A quantization with a report: it starts at 0, never goes back and ends at 1; a callback that
     * says no cancels the run and keeps the output that was there, and an exception the callback
     * throws is rethrown unchanged.
     */
    @Test
    public void quantize_reportsProgressAndACallbackThatSaysNoCancels() throws Exception {
        assumeDraftModel();
        Path output = tempDir.resolve("draft-q8_0-watched.gguf");
        List<Float> fractions = new ArrayList<>();
        LlamaQuantizer.quantize(
                TestConstants.DRAFT_MODEL_PATH, output.toString(), QuantizationType.Q8_0, 0, true, null, fraction -> {
                    fractions.add(fraction);
                    return true;
                });
        assertTrue(fractions.size() >= 2, "a report at the start and at the end, got " + fractions);
        assertEquals(0.0f, fractions.get(0), "the first report");
        assertEquals(1.0f, fractions.get(fractions.size() - 1), "the last report");
        for (int i = 1; i < fractions.size(); i++) {
            assertTrue(fractions.get(i) >= fractions.get(i - 1), "the report went back: " + fractions);
        }
        assertTrue(Files.size(output) > 0, "the quantized model is empty");

        byte[] old = "the file that was there".getBytes(StandardCharsets.UTF_8);
        Files.write(output, old);
        LlamaException stopped = assertThrows(
                LlamaException.class,
                () -> LlamaQuantizer.quantize(
                        TestConstants.DRAFT_MODEL_PATH,
                        output.toString(),
                        QuantizationType.Q8_0,
                        0,
                        true,
                        null,
                        fraction -> false));
        assertTrue(stopped.getMessage().contains("cancelled"), stopped.getMessage());
        assertTrue(Arrays.equals(old, Files.readAllBytes(output)), "a cancelled run replaced the output");

        IllegalStateException thrown = assertThrows(
                IllegalStateException.class,
                () -> LlamaQuantizer.quantize(
                        TestConstants.DRAFT_MODEL_PATH,
                        output.toString(),
                        QuantizationType.Q8_0,
                        0,
                        true,
                        null,
                        fraction -> {
                            throw new IllegalStateException("stop here");
                        }));
        assertEquals("stop here", thrown.getMessage());
        assertTrue(Arrays.equals(old, Files.readAllBytes(output)), "a cancelled run replaced the output");
    }

    /** Re-quantizing an already-quantized GGUF without the explicit opt-in must fail loudly. */
    @Test
    public void quantize_requantizeWithoutOptIn_throws() {
        assumeDraftModel();
        String ftype = draftModelMeta().getFtype();
        Assumptions.assumeTrue(
                isQuantized(ftype),
                "needs CI's quantized draft model (Q2_K): the test asserts the refusal to requantize, and this "
                        + "model's file type is " + ftype);
        Path output = tempDir.resolve("draft-requant-refused.gguf");
        assertThrows(
                LlamaException.class,
                () -> LlamaQuantizer.quantize(
                        TestConstants.DRAFT_MODEL_PATH, output.toString(), QuantizationType.Q4_0));
    }

    @Test
    public void quantize_missingInput_throws() {
        assumeDraftModel(); // gates on the native lib being present in this environment
        Path output = tempDir.resolve("never-written.gguf");
        assertThrows(
                LlamaException.class,
                () -> LlamaQuantizer.quantize(
                        "models/does-not-exist.gguf", output.toString(), QuantizationType.Q8_0, 0, true));
    }

    @Test
    public void quantize_typeThatNeedsAnImportanceMatrix_isRefusedBeforeTheNativeCall() {
        assumeDraftModel(); // gates on the native lib being present in this environment
        Path output = tempDir.resolve("iq2.gguf");
        IllegalArgumentException e = assertThrows(
                IllegalArgumentException.class,
                () -> LlamaQuantizer.quantize(
                        TestConstants.DRAFT_MODEL_PATH, output.toString(), QuantizationType.IQ2_XXS, 0, true));
        assertTrue(e.getMessage().contains("importance matrix"), e.getMessage());
        assertTrue(!Files.exists(output), "a refused quantization left a file behind");
    }

    @Test
    public void quantize_blankImportanceMatrixPath_isRefusedBeforeTheNativeCall() {
        assumeDraftModel(); // gates on the native lib being present in this environment
        Path output = tempDir.resolve("blank-imatrix.gguf");
        for (String blank : new String[] {"", "  "}) {
            IllegalArgumentException e = assertThrows(
                    IllegalArgumentException.class,
                    () -> LlamaQuantizer.quantize(
                            TestConstants.DRAFT_MODEL_PATH, output.toString(), QuantizationType.Q4_0, 0, true, blank));
            assertTrue(e.getMessage().contains("importanceMatrixPath"), e.getMessage());
            e = assertThrows(
                    IllegalArgumentException.class,
                    () -> LlamaQuantizer.quantizeToBitsPerWeight(
                            TestConstants.DRAFT_MODEL_PATH, output.toString(), 4.0, blank));
            assertTrue(e.getMessage().contains("importanceMatrixPath"), e.getMessage());
            e = assertThrows(
                    IllegalArgumentException.class,
                    () -> LlamaQuantizer.quantizeToSize(
                            TestConstants.DRAFT_MODEL_PATH, output.toString(), 1_000_000L, blank));
            assertTrue(e.getMessage().contains("importanceMatrixPath"), e.getMessage());
        }
        assertTrue(!Files.exists(output), "a refused quantization left a file behind");
    }

    @Test
    public void quantize_missingImportanceMatrix_throwsNamingIt() {
        assumeDraftModel();
        Path output = tempDir.resolve("iq2-missing-imatrix.gguf");
        LlamaException e = assertThrows(
                LlamaException.class,
                () -> LlamaQuantizer.quantize(
                        TestConstants.DRAFT_MODEL_PATH,
                        output.toString(),
                        QuantizationType.IQ2_XXS,
                        0,
                        true,
                        tempDir.resolve("no-such-imatrix.gguf").toString()));
        assertTrue(e.getMessage().contains("importance matrix"), e.getMessage());
    }

    /**
     * The whole route a small quantization takes: an importance matrix computed over a text, then a
     * type that cannot be written without one, then the result loaded and asked.
     */
    @Test
    public void computeImportanceMatrix_thenQuantizeToATypeThatNeedsIt() throws Exception {
        assumeDraftModel();
        Path text = tempDir.resolve("calibration.txt");
        StringBuilder words = new StringBuilder();
        for (int i = 0; i < 400; i++) {
            words.append("def add(a, b):\n    return a + b\n\nfor value in range(")
                    .append(i)
                    .append("):\n    print(add(value, 1))\n\n");
        }
        Files.write(text, words.toString().getBytes(java.nio.charset.StandardCharsets.UTF_8));
        Path imatrix = tempDir.resolve("draft.imatrix.gguf");

        java.util.List<Float> fractions = new java.util.ArrayList<>();
        int chunks = LlamaQuantizer.computeImportanceMatrix(
                TestConstants.DRAFT_MODEL_PATH, text.toString(), imatrix.toString(), 64, 4, 0, 0, fraction -> {
                    fractions.add(fraction);
                    return true;
                });
        assertTrue(chunks == 4, "expected the four chunks asked for, got " + chunks);
        assertTrue(fractions.size() == 4 && fractions.get(3) == 1.0f, "progress per chunk, got " + fractions);

        // a callback that says no cancels the run, and nothing is written
        Path cancelled = tempDir.resolve("cancelled.imatrix.gguf");
        LlamaException stopped = assertThrows(
                LlamaException.class,
                () -> LlamaQuantizer.computeImportanceMatrix(
                        TestConstants.DRAFT_MODEL_PATH,
                        text.toString(),
                        cancelled.toString(),
                        64,
                        4,
                        0,
                        0,
                        fraction -> false));
        assertTrue(stopped.getMessage().contains("cancelled"), stopped.getMessage());
        assertTrue(!Files.exists(cancelled), "a cancelled run left a file behind");
        assertTrue(Files.size(imatrix) > 0, "the importance matrix is empty");

        Path output = tempDir.resolve("draft-q2_k_s.gguf");
        LlamaQuantizer.quantize(
                TestConstants.DRAFT_MODEL_PATH,
                output.toString(),
                QuantizationType.Q2_K_S,
                0,
                true,
                imatrix.toString());
        int gpuLayers = Integer.getInteger(TestConstants.PROP_TEST_NGL, TestConstants.DEFAULT_TEST_NGL);
        try (LlamaModel model = new LlamaModel(new ModelParameters()
                .setModel(output.toString())
                .setCtxSize(128)
                .setGpuLayers(gpuLayers)
                .setFit(false))) {
            assertNotNull(model.complete(new InferenceParameters("def main():").withNPredict(4)));
        }

        // the same matrix twice stands for twice the chunks; one matrix converts to the legacy format
        // and back, and the quantizer reads the legacy file as it reads the GGUF one
        Path doubled = tempDir.resolve("draft.doubled.imatrix.gguf");
        assertEquals(
                2 * chunks,
                LlamaQuantizer.mergeImportanceMatrices(
                        Arrays.asList(imatrix.toString(), imatrix.toString()), doubled.toString()));
        Path legacy = tempDir.resolve("draft.imatrix.dat");
        assertEquals(
                chunks,
                LlamaQuantizer.mergeImportanceMatrices(
                        Collections.singletonList(imatrix.toString()), legacy.toString(), true));
        byte[] head = Arrays.copyOf(Files.readAllBytes(legacy), 4);
        assertTrue(!Arrays.equals(head, new byte[] {'G', 'G', 'U', 'F'}), "the legacy format is not GGUF");
        Path back = tempDir.resolve("draft.back.imatrix.gguf");
        assertEquals(
                chunks,
                LlamaQuantizer.mergeImportanceMatrices(Collections.singletonList(legacy.toString()), back.toString()));
        LlamaQuantizer.quantize(
                TestConstants.DRAFT_MODEL_PATH,
                tempDir.resolve("draft-q2_k_s-legacy.gguf").toString(),
                QuantizationType.Q2_K_S,
                0,
                true,
                legacy.toString());
    }

    /** A small importance matrix of the draft model: four chunks of 64 tokens of a short program. */
    private static Path draftImportanceMatrix(String name) throws Exception {
        Path text = tempDir.resolve(name + ".txt");
        StringBuilder words = new StringBuilder();
        for (int i = 0; i < 100; i++) {
            words.append("def add(a, b):\n    return a + b\n\nprint(add(")
                    .append(i)
                    .append(", 1))\n\n");
        }
        Files.write(text, words.toString().getBytes(java.nio.charset.StandardCharsets.UTF_8));
        Path imatrix = tempDir.resolve(name + ".imatrix.gguf");
        LlamaQuantizer.computeImportanceMatrix(
                TestConstants.DRAFT_MODEL_PATH, text.toString(), imatrix.toString(), 64, 4, 0, 0, null);
        return imatrix;
    }

    /**
     * llama.cpp b12669: a target instead of a type. The file is held to the bits per weight asked for
     * (with the slack of its metadata, which the target does not count), and to the size asked for,
     * and both load and answer.
     */
    @Test
    public void quantizeToATarget_reachesItAndTheModelLoads() throws Exception {
        assumeDraftModel();
        long parameters = draftModelMeta().getNParams();
        Path imatrix = draftImportanceMatrix("target");

        Path byBits = tempDir.resolve("draft-3.5bpw.gguf");
        LlamaQuantizer.quantizeToBitsPerWeight(
                TestConstants.DRAFT_MODEL_PATH, byBits.toString(), 3.5, imatrix.toString(), 0, true);
        long weightBytes = parameters * 35L / 80L;
        long bitsSize = Files.size(byBits);
        assertTrue(
                bitsSize <= weightBytes + METADATA_SLACK_BYTES && bitsSize >= weightBytes * 4 / 5,
                "3.5 bits per weight of " + parameters + " parameters are about " + weightBytes
                        + " bytes, the file has " + bitsSize);

        long target = bitsSize * 4 / 5;
        Path bySize = tempDir.resolve("draft-by-size.gguf");
        LlamaQuantizer.quantizeToSize(
                TestConstants.DRAFT_MODEL_PATH, bySize.toString(), target, imatrix.toString(), 0, true);
        long size = Files.size(bySize);
        assertTrue(
                size <= target + target / 100 && size >= target * 4 / 5, "asked for " + target + " bytes, got " + size);

        int gpuLayers = Integer.getInteger(TestConstants.PROP_TEST_NGL, TestConstants.DEFAULT_TEST_NGL);
        for (Path output : Arrays.asList(byBits, bySize)) {
            try (LlamaModel model = new LlamaModel(new ModelParameters()
                    .setModel(output.toString())
                    .setCtxSize(128)
                    .setGpuLayers(gpuLayers)
                    .setFit(false))) {
                assertNotNull(model.complete(new InferenceParameters("def main():").withNPredict(4)));
            }
        }
    }

    /** A target's search reports 0 and is cancelled by the report after the first 100 ms. */
    @Test
    public void quantizeToATarget_isCancelledDuringTheSearch() throws Exception {
        assumeDraftModel();
        Path imatrix = draftImportanceMatrix("cancelled-target");
        Path output = tempDir.resolve("draft-cancelled-target.gguf");
        List<Float> fractions = new ArrayList<>();
        LlamaException stopped = assertThrows(
                LlamaException.class,
                () -> LlamaQuantizer.quantizeToBitsPerWeight(
                        TestConstants.DRAFT_MODEL_PATH,
                        output.toString(),
                        3.5,
                        imatrix.toString(),
                        0,
                        true,
                        fraction -> {
                            fractions.add(fraction);
                            return fractions.size() < 2;
                        }));
        assertTrue(stopped.getMessage().contains("cancelled"), stopped.getMessage());
        assertEquals(2, fractions.size(), "no report after the false: " + fractions);
        assertTrue(!Files.exists(output), "a cancelled run left a file behind");
    }

    @Test
    public void quantizeToATarget_outOfRangeOrWithoutAMatrix_isRefusedBeforeTheNativeCall() {
        assumeDraftModel(); // gates on the native lib being present in this environment
        String output = tempDir.resolve("never-target.gguf").toString();
        String imatrix = tempDir.resolve("unused.imatrix.gguf").toString();
        for (double bits : new double[] {0.0, -1.0, 16.5, Double.NaN, Double.POSITIVE_INFINITY}) {
            IllegalArgumentException e = assertThrows(
                    IllegalArgumentException.class,
                    () -> LlamaQuantizer.quantizeToBitsPerWeight(
                            TestConstants.DRAFT_MODEL_PATH, output, bits, imatrix));
            assertTrue(e.getMessage().contains("bitsPerWeight"), e.getMessage());
        }
        for (long bytes : new long[] {0L, -1L}) {
            IllegalArgumentException e = assertThrows(
                    IllegalArgumentException.class,
                    () -> LlamaQuantizer.quantizeToSize(TestConstants.DRAFT_MODEL_PATH, output, bytes, imatrix));
            assertTrue(e.getMessage().contains("sizeBytes"), e.getMessage());
        }
        assertThrows(
                NullPointerException.class,
                () -> LlamaQuantizer.quantizeToBitsPerWeight(
                        TestConstants.DRAFT_MODEL_PATH, output, 4.0, (String) null));
        // the native side names a matrix it cannot read
        LlamaException e = assertThrows(
                LlamaException.class,
                () -> LlamaQuantizer.quantizeToSize(
                        TestConstants.DRAFT_MODEL_PATH, output, 1_000_000L, imatrix, 0, true));
        assertTrue(e.getMessage().contains("importance matrix"), e.getMessage());
        assertTrue(!Files.exists(tempDir.resolve("never-target.gguf")), "a refused quantization left a file behind");
    }

    @Test
    public void mergeImportanceMatrices_refusesNothingAndNamesAMissingFile() {
        assumeDraftModel();
        assertThrows(
                IllegalArgumentException.class,
                () -> LlamaQuantizer.mergeImportanceMatrices(
                        Collections.<String>emptyList(),
                        tempDir.resolve("never.gguf").toString()));
        String missing = tempDir.resolve("no-such.imatrix.gguf").toString();
        LlamaException e = assertThrows(
                LlamaException.class,
                () -> LlamaQuantizer.mergeImportanceMatrices(
                        Collections.singletonList(missing),
                        tempDir.resolve("never.gguf").toString()));
        assertTrue(e.getMessage().contains(missing), e.getMessage());
    }

    @Test
    public void computeImportanceMatrix_missingText_throwsNamingIt() {
        assumeDraftModel();
        LlamaException e = assertThrows(
                LlamaException.class,
                () -> LlamaQuantizer.computeImportanceMatrix(
                        TestConstants.DRAFT_MODEL_PATH,
                        tempDir.resolve("no-such-text.txt").toString(),
                        tempDir.resolve("never.gguf").toString()));
        assertTrue(e.getMessage().contains("calibration text"), e.getMessage());
    }
}
