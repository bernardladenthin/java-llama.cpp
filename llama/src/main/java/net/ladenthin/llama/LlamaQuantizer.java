// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama;

import java.util.List;
import java.util.Objects;
import net.ladenthin.llama.args.QuantizationType;
import net.ladenthin.llama.callback.LoadProgressCallback;
import net.ladenthin.llama.loader.LlamaLoader;
import org.jspecify.annotations.Nullable;

/**
 * In-JVM GGUF model quantization over llama.cpp's {@code llama_model_quantize} — the Java
 * counterpart of the {@code llama-quantize} CLI tool. Converts a GGUF file to another
 * {@linkplain QuantizationType quantization scheme} without leaving the JVM or shelling out.
 *
 * <pre>{@code
 * LlamaQuantizer.quantize("model-f16.gguf", "model-q4_k_m.gguf", QuantizationType.Q4_K_M);
 * }</pre>
 *
 * <p>Quantizing an <em>already-quantized</em> input (re-quantization) is refused by llama.cpp by
 * default because it degrades quality; opt in explicitly via
 * {@link #quantize(String, String, QuantizationType, int, boolean)} with
 * {@code allowRequantize = true}.</p>
 *
 * <p>An importance matrix ({@code llama-imatrix}'s output) is passed with
 * {@link #quantize(String, String, QuantizationType, int, boolean, String)}; the IQ1 and IQ2
 * types, IQ3_XS, IQ3_XXS and Q2_K_S cannot be written without one.</p>
 *
 * <p>Instead of a type, the file can be quantized to a target, an average number of bits per weight
 * ({@link #quantizeToBitsPerWeight(String, String, double, String)}) or a file size
 * ({@link #quantizeToSize(String, String, long, String)}): llama.cpp then picks the type of every
 * tensor from the importance matrix, which these methods require.</p>
 *
 * <p>Every file these methods write -- a quantized model, an importance matrix -- is written under a
 * name of its own next to the output and renamed over it once it is whole: a run that fails leaves
 * no partial file and keeps a file of that name that was there before. A symbolic link as the output
 * is written through (the file it names is replaced, the link stays), and the replaced file keeps its
 * permission bits. An output that is the same file as one the run reads (the input model, the
 * importance matrix, the calibration text) is refused with a {@code LlamaException}.</p>
 *
 * <p>Quantization is CPU-bound and can take minutes for large models; it initializes the shared
 * llama backend (a no-op if a {@link LlamaModel} is already loaded) and may safely run while
 * models are loaded in the same JVM.</p>
 */
public final class LlamaQuantizer {

    private static final String OUTPUT_PATH = "outputPath";
    private static final String IMPORTANCE_MATRIX_PATH = "importanceMatrixPath";

    static {
        LlamaLoader.initialize();
    }

    private LlamaQuantizer() {}

    /**
     * Refuse an importance matrix path that names no file: the native side read an empty one as no
     * matrix at all and quantized without it.
     *
     * @param importanceMatrixPath the path the caller gave
     * @throws IllegalArgumentException if the path is empty or only white space
     */
    private static void requireNonBlankImportanceMatrixPath(String importanceMatrixPath) {
        if (importanceMatrixPath.trim().isEmpty()) {
            throw new IllegalArgumentException(IMPORTANCE_MATRIX_PATH + " is blank ('" + importanceMatrixPath
                    + "'); pass null for no importance matrix");
        }
    }

    /**
     * Quantize {@code inputPath} to {@code outputPath} with default settings (all available
     * hardware threads, no re-quantization of already-quantized inputs).
     *
     * @param inputPath  the source GGUF (typically F32/F16/BF16)
     * @param outputPath the destination GGUF to write
     * @param type       the target quantization scheme
     * @throws net.ladenthin.llama.exception.LlamaException if quantization fails (missing input,
     *         unwritable output, re-quantization without opt-in, unsupported tensor layout, …)
     */
    public static void quantize(String inputPath, String outputPath, QuantizationType type) {
        quantize(inputPath, outputPath, type, 0, false);
    }

    /**
     * Quantize {@code inputPath} to {@code outputPath} with explicit thread count and
     * re-quantization opt-in.
     *
     * @param inputPath       the source GGUF
     * @param outputPath      the destination GGUF to write
     * @param type            the target quantization scheme
     * @param threads         quantization threads; {@code <= 0} uses all hardware threads
     * @param allowRequantize permit quantizing tensors that are not F32/F16 (re-quantizing an
     *                        already-quantized model — lossy on top of lossy, quality degrades)
     * @throws net.ladenthin.llama.exception.LlamaException if quantization fails
     */
    public static void quantize(
            String inputPath, String outputPath, QuantizationType type, int threads, boolean allowRequantize) {
        Objects.requireNonNull(inputPath, "inputPath");
        Objects.requireNonNull(outputPath, OUTPUT_PATH);
        quantize(inputPath, outputPath, type, threads, allowRequantize, null);
    }

    /**
     * Quantize a GGUF model file with an importance matrix: the file {@code llama-imatrix} computed
     * for this model from a calibration text. It tells the quantizer which weights matter, which
     * improves every type below Q8 and is required by the smallest ones
     * ({@link QuantizationType#requiresImportanceMatrix()}). The written model records the file
     * under {@code quantize.imatrix.*}, as {@code llama-quantize} does.
     *
     * @param inputPath path to the source GGUF file
     * @param outputPath path the quantized GGUF file is written to
     * @param type the target quantization scheme
     * @param threads number of threads to use; {@code <= 0} lets llama.cpp pick
     *     ({@code std::thread::hardware_concurrency()})
     * @param allowRequantize whether to permit quantizing an already-quantized input
     * @param importanceMatrixPath path of the importance matrix (GGUF or the legacy format), or
     *     {@code null} for none
     * @throws IllegalArgumentException if {@code type} requires an importance matrix and none is
     *     given, or if {@code importanceMatrixPath} is blank
     * @throws net.ladenthin.llama.exception.LlamaException if quantization fails
     */
    public static void quantize(
            String inputPath,
            String outputPath,
            QuantizationType type,
            int threads,
            boolean allowRequantize,
            @Nullable String importanceMatrixPath) {
        quantize(inputPath, outputPath, type, threads, allowRequantize, importanceMatrixPath, null);
    }

    /**
     * Quantize a GGUF model file with an importance matrix, reporting progress: the callback is called
     * on the calling thread first with {@code 0}, then at least every 100 ms with the fraction of the
     * input's tensors the quantizer has started, and with {@code 1} once the file is complete, before it
     * replaces the output. Returning {@code false} cancels the run, which then throws, writes nothing
     * and keeps the output that was there. An exception the callback throws cancels it too and is
     * rethrown unchanged. The quantization itself runs on a native thread of its own meanwhile.
     *
     * @param inputPath path to the source GGUF file
     * @param outputPath path the quantized GGUF file is written to
     * @param type the target quantization scheme
     * @param threads number of threads to use; {@code <= 0} lets llama.cpp pick
     * @param allowRequantize whether to permit quantizing an already-quantized input
     * @param importanceMatrixPath path of the importance matrix, or {@code null} for none
     * @param progress the report, or {@code null}
     * @throws IllegalArgumentException if {@code type} requires an importance matrix and none is
     *     given, or if {@code importanceMatrixPath} is blank
     * @throws net.ladenthin.llama.exception.LlamaException if quantization fails or the callback
     *     cancelled it
     */
    public static void quantize(
            String inputPath,
            String outputPath,
            QuantizationType type,
            int threads,
            boolean allowRequantize,
            @Nullable String importanceMatrixPath,
            @Nullable LoadProgressCallback progress) {
        Objects.requireNonNull(inputPath, "inputPath");
        Objects.requireNonNull(outputPath, OUTPUT_PATH);
        Objects.requireNonNull(type, "type");
        if (importanceMatrixPath != null) {
            requireNonBlankImportanceMatrixPath(importanceMatrixPath);
        }
        if (importanceMatrixPath == null && type.requiresImportanceMatrix()) {
            throw new IllegalArgumentException(type + " cannot be quantized to without an importance matrix");
        }
        quantizeNative(
                inputPath, outputPath, type.getFtypeValue(), threads, allowRequantize, importanceMatrixPath, progress);
    }

    /** The largest average bits per weight a target may ask for, as {@code llama-quantize} allows. */
    public static final double MAX_TARGET_BITS_PER_WEIGHT = 16.0;

    /**
     * Quantize a GGUF model file to an average number of bits per weight, as
     * {@code llama-quantize --target-bpw} does: llama.cpp picks the type of every tensor so that the
     * whole file reaches {@code bitsPerWeight} at the lowest error it estimates from the importance
     * matrix, on all hardware threads, without re-quantizing a quantized input.
     *
     * @param inputPath path to the source GGUF file
     * @param outputPath path the quantized GGUF file is written to
     * @param bitsPerWeight the average bits per weight, above 0 and at most
     *     {@value #MAX_TARGET_BITS_PER_WEIGHT}
     * @param importanceMatrixPath path of the importance matrix of this model (GGUF or the legacy
     *     format); required
     * @throws IllegalArgumentException if {@code bitsPerWeight} is out of range or
     *     {@code importanceMatrixPath} is blank
     * @throws net.ladenthin.llama.exception.LlamaException if quantization fails, also when the
     *     tensors of a fixed type leave too little room for the others
     * @see #quantizeToBitsPerWeight(String, String, double, String, int, boolean)
     */
    public static void quantizeToBitsPerWeight(
            String inputPath, String outputPath, double bitsPerWeight, String importanceMatrixPath) {
        quantizeToBitsPerWeight(inputPath, outputPath, bitsPerWeight, importanceMatrixPath, 0, false);
    }

    /**
     * Quantize a GGUF model file to an average number of bits per weight with explicit thread
     * count and re-quantization opt-in. The search for the tensor types runs on the CPU and takes
     * longer than a quantization to a {@link QuantizationType}; the written file names the type
     * {@code llama-quantize} starts from, the first one whose bits per weight are not below the
     * target.
     *
     * @param inputPath path to the source GGUF file
     * @param outputPath path the quantized GGUF file is written to
     * @param bitsPerWeight the average bits per weight, above 0 and at most
     *     {@value #MAX_TARGET_BITS_PER_WEIGHT}
     * @param importanceMatrixPath path of the importance matrix of this model; required
     * @param threads number of threads to use; {@code <= 0} lets llama.cpp pick
     * @param allowRequantize whether to permit quantizing an already-quantized input
     * @throws IllegalArgumentException if {@code bitsPerWeight} is out of range or
     *     {@code importanceMatrixPath} is blank
     * @throws net.ladenthin.llama.exception.LlamaException if quantization fails
     */
    public static void quantizeToBitsPerWeight(
            String inputPath,
            String outputPath,
            double bitsPerWeight,
            String importanceMatrixPath,
            int threads,
            boolean allowRequantize) {
        quantizeToBitsPerWeight(
                inputPath, outputPath, bitsPerWeight, importanceMatrixPath, threads, allowRequantize, null);
    }

    /**
     * Quantize a GGUF model file to an average number of bits per weight, reporting progress as
     * {@link #quantize(String, String, QuantizationType, int, boolean, String, LoadProgressCallback)}
     * does. While llama.cpp searches the types of the tensors, which takes most of the run, the
     * fraction stays at {@code 0} and the callback is still called every 100 ms, so the search can be
     * cancelled too.
     *
     * @param inputPath path to the source GGUF file
     * @param outputPath path the quantized GGUF file is written to
     * @param bitsPerWeight the average bits per weight, above 0 and at most
     *     {@value #MAX_TARGET_BITS_PER_WEIGHT}
     * @param importanceMatrixPath path of the importance matrix of this model; required
     * @param threads number of threads to use; {@code <= 0} lets llama.cpp pick
     * @param allowRequantize whether to permit quantizing an already-quantized input
     * @param progress the report, or {@code null}
     * @throws IllegalArgumentException if {@code bitsPerWeight} is out of range or
     *     {@code importanceMatrixPath} is blank
     * @throws net.ladenthin.llama.exception.LlamaException if quantization fails or the callback
     *     cancelled it
     */
    public static void quantizeToBitsPerWeight(
            String inputPath,
            String outputPath,
            double bitsPerWeight,
            String importanceMatrixPath,
            int threads,
            boolean allowRequantize,
            @Nullable LoadProgressCallback progress) {
        Objects.requireNonNull(inputPath, "inputPath");
        Objects.requireNonNull(outputPath, OUTPUT_PATH);
        requireNonBlankImportanceMatrixPath(Objects.requireNonNull(importanceMatrixPath, IMPORTANCE_MATRIX_PATH));
        if (!(bitsPerWeight > 0.0 && bitsPerWeight <= MAX_TARGET_BITS_PER_WEIGHT)) {
            throw new IllegalArgumentException("bitsPerWeight must be above 0 and at most " + MAX_TARGET_BITS_PER_WEIGHT
                    + ", not " + bitsPerWeight);
        }
        quantizeTargetNative(
                inputPath, outputPath, threads, allowRequantize, importanceMatrixPath, bitsPerWeight, -1L, progress);
    }

    /**
     * Quantize a GGUF model file to a file size, as {@code llama-quantize --target-size} does:
     * llama.cpp picks the type of every tensor so that the written file holds at most about
     * {@code sizeBytes} bytes at the lowest error it estimates from the importance matrix, on all
     * hardware threads, without re-quantizing a quantized input.
     *
     * @param inputPath path to the source GGUF file
     * @param outputPath path the quantized GGUF file is written to
     * @param sizeBytes the file size in bytes, above 0
     * @param importanceMatrixPath path of the importance matrix of this model; required
     * @throws IllegalArgumentException if {@code sizeBytes} is not above 0 or
     *     {@code importanceMatrixPath} is blank
     * @throws net.ladenthin.llama.exception.LlamaException if quantization fails, also when the size
     *     leaves too little room for the tensors of a fixed type
     * @see #quantizeToSize(String, String, long, String, int, boolean)
     */
    public static void quantizeToSize(
            String inputPath, String outputPath, long sizeBytes, String importanceMatrixPath) {
        quantizeToSize(inputPath, outputPath, sizeBytes, importanceMatrixPath, 0, false);
    }

    /**
     * Quantize a GGUF model file to a file size with explicit thread count and re-quantization
     * opt-in. The written file names F16 as its file type, as {@code llama-quantize} does for a
     * size target; the tensors carry the types the search chose.
     *
     * @param inputPath path to the source GGUF file
     * @param outputPath path the quantized GGUF file is written to
     * @param sizeBytes the file size in bytes, above 0
     * @param importanceMatrixPath path of the importance matrix of this model; required
     * @param threads number of threads to use; {@code <= 0} lets llama.cpp pick
     * @param allowRequantize whether to permit quantizing an already-quantized input
     * @throws IllegalArgumentException if {@code sizeBytes} is not above 0 or
     *     {@code importanceMatrixPath} is blank
     * @throws net.ladenthin.llama.exception.LlamaException if quantization fails
     */
    public static void quantizeToSize(
            String inputPath,
            String outputPath,
            long sizeBytes,
            String importanceMatrixPath,
            int threads,
            boolean allowRequantize) {
        quantizeToSize(inputPath, outputPath, sizeBytes, importanceMatrixPath, threads, allowRequantize, null);
    }

    /**
     * Quantize a GGUF model file to a file size, reporting progress as
     * {@link #quantizeToBitsPerWeight(String, String, double, String, int, boolean, LoadProgressCallback)}
     * does.
     *
     * @param inputPath path to the source GGUF file
     * @param outputPath path the quantized GGUF file is written to
     * @param sizeBytes the file size in bytes, above 0
     * @param importanceMatrixPath path of the importance matrix of this model; required
     * @param threads number of threads to use; {@code <= 0} lets llama.cpp pick
     * @param allowRequantize whether to permit quantizing an already-quantized input
     * @param progress the report, or {@code null}
     * @throws IllegalArgumentException if {@code sizeBytes} is not above 0 or
     *     {@code importanceMatrixPath} is blank
     * @throws net.ladenthin.llama.exception.LlamaException if quantization fails or the callback
     *     cancelled it
     */
    public static void quantizeToSize(
            String inputPath,
            String outputPath,
            long sizeBytes,
            String importanceMatrixPath,
            int threads,
            boolean allowRequantize,
            @Nullable LoadProgressCallback progress) {
        Objects.requireNonNull(inputPath, "inputPath");
        Objects.requireNonNull(outputPath, OUTPUT_PATH);
        requireNonBlankImportanceMatrixPath(Objects.requireNonNull(importanceMatrixPath, IMPORTANCE_MATRIX_PATH));
        if (sizeBytes <= 0) {
            throw new IllegalArgumentException("sizeBytes must be above 0, not " + sizeBytes);
        }
        quantizeTargetNative(
                inputPath, outputPath, threads, allowRequantize, importanceMatrixPath, -1.0, sizeBytes, progress);
    }

    /**
     * Compute the importance matrix of a model over a calibration text, as the {@code llama-imatrix}
     * tool does, with chunks of 512 tokens over the whole text on the CPU.
     *
     * @param modelPath path to the model, best the unquantized one
     * @param textPath path to the calibration text (plain UTF-8 text)
     * @param outputPath path the importance matrix is written to (GGUF)
     * @return the number of chunks the matrix was computed over
     * @throws net.ladenthin.llama.exception.LlamaException if the model or the text cannot be read,
     *     or the text is shorter than one chunk
     * @see #computeImportanceMatrix(String, String, String, int, int, int, int)
     */
    public static int computeImportanceMatrix(String modelPath, String textPath, String outputPath) {
        return computeImportanceMatrix(modelPath, textPath, outputPath, 0, 0, 0, 0);
    }

    /**
     * Compute the importance matrix of a model over a calibration text: the model reads the text
     * chunk by chunk, and for every weight matrix of its layers the squared activations entering it
     * are summed per column. Pass the result to
     * {@link #quantize(String, String, QuantizationType, int, boolean, String)}; the file is the
     * one {@code llama-imatrix} writes, so either tool's output works with either quantizer.
     *
     * <p>The run loads the model itself and frees it again; it takes about as long as evaluating
     * the text once. A few hundred chunks of text close to what the model will be used for is the
     * usual amount.</p>
     *
     * @param modelPath path to the model, best the unquantized one
     * @param textPath path to the calibration text (plain UTF-8 text)
     * @param outputPath path the importance matrix is written to (GGUF)
     * @param chunkSize tokens per chunk, at least 16; {@code 0} for 512
     * @param maxChunks the most chunks to evaluate; {@code 0} for every whole chunk of the text
     * @param threads number of threads; {@code <= 0} for the physical cores, as {@code llama-imatrix}
     *     takes them
     * @param gpuLayers layers to offload to a GPU; {@code 0} for none
     * @return the number of chunks the matrix was computed over
     * @throws net.ladenthin.llama.exception.LlamaException if the model or the text cannot be read,
     *     the chunk size is below 16, or the text is shorter than one chunk
     */
    public static int computeImportanceMatrix(
            String modelPath,
            String textPath,
            String outputPath,
            int chunkSize,
            int maxChunks,
            int threads,
            int gpuLayers) {
        return computeImportanceMatrix(modelPath, textPath, outputPath, chunkSize, maxChunks, threads, gpuLayers, null);
    }

    /**
     * Compute the importance matrix of a model over a calibration text, reporting progress: the
     * callback is called on the calling thread after every chunk with the fraction of the chunks
     * done, and returning {@code false} cancels the run, which then throws and writes nothing. An
     * exception the callback throws cancels it too and is rethrown unchanged.
     *
     * @param modelPath path to the model, best the unquantized one
     * @param textPath path to the calibration text (plain UTF-8 text)
     * @param outputPath path the importance matrix is written to (GGUF)
     * @param chunkSize tokens per chunk, at least 16; {@code 0} for 512
     * @param maxChunks the most chunks to evaluate; {@code 0} for every whole chunk of the text
     * @param threads number of threads; {@code <= 0} for the physical cores, as {@code llama-imatrix}
     *     takes them
     * @param gpuLayers layers to offload to a GPU; {@code 0} for none
     * @param progress called after every chunk, or {@code null}
     * @return the number of chunks the matrix was computed over
     * @throws net.ladenthin.llama.exception.LlamaException if the model or the text cannot be read,
     *     the chunk size is below 16, the text is shorter than one chunk, or the callback cancelled
     */
    public static int computeImportanceMatrix(
            String modelPath,
            String textPath,
            String outputPath,
            int chunkSize,
            int maxChunks,
            int threads,
            int gpuLayers,
            @Nullable LoadProgressCallback progress) {
        Objects.requireNonNull(modelPath, "modelPath");
        Objects.requireNonNull(textPath, "textPath");
        Objects.requireNonNull(outputPath, OUTPUT_PATH);
        return computeImportanceMatrixNative(
                modelPath, textPath, outputPath, chunkSize, maxChunks, threads, gpuLayers, progress);
    }

    /**
     * Add up importance matrices of one model, computed over different texts, into one GGUF file --
     * what {@code llama-imatrix} does with several {@code --in-file} and no text.
     *
     * @param inputPaths the matrices to add up, GGUF or the legacy binary format
     * @param outputPath path the result is written to (GGUF)
     * @return the number of chunks the result stands for
     * @throws net.ladenthin.llama.exception.LlamaException if a file cannot be read, or the matrices
     *     are not of the same model or were computed with different chunk sizes
     * @see #mergeImportanceMatrices(List, String, boolean)
     */
    public static int mergeImportanceMatrices(List<String> inputPaths, String outputPath) {
        return mergeImportanceMatrices(inputPaths, outputPath, false);
    }

    /**
     * Add up importance matrices of one model into one file, in GGUF or in the legacy binary format
     * {@code llama-imatrix} wrote before GGUF. With one input this converts a matrix between the two
     * formats. A legacy file records no chunk size; it takes that of the GGUF files next to it, 512
     * without any.
     *
     * @param inputPaths the matrices to add up, GGUF or the legacy binary format; at least one
     * @param outputPath path the result is written to
     * @param legacyFormat {@code true} to write the legacy binary format instead of GGUF
     * @return the number of chunks the result stands for
     * @throws IllegalArgumentException if {@code inputPaths} is empty
     * @throws net.ladenthin.llama.exception.LlamaException if a file cannot be read, or the matrices
     *     are not of the same model or were computed with different chunk sizes
     */
    public static int mergeImportanceMatrices(List<String> inputPaths, String outputPath, boolean legacyFormat) {
        Objects.requireNonNull(inputPaths, "inputPaths");
        Objects.requireNonNull(outputPath, OUTPUT_PATH);
        if (inputPaths.isEmpty()) {
            throw new IllegalArgumentException("no importance matrix to write to " + outputPath);
        }
        String[] inputs = inputPaths.toArray(new String[0]);
        for (String input : inputs) {
            Objects.requireNonNull(input, "inputPaths element");
        }
        return mergeImportanceMatricesNative(inputs, outputPath, legacyFormat);
    }

    private static native int mergeImportanceMatricesNative(String[] inputPaths, String outputPath, boolean legacy);

    private static native int computeImportanceMatrixNative(
            String modelPath,
            String textPath,
            String outputPath,
            int chunkSize,
            int maxChunks,
            int threads,
            int gpuLayers,
            @Nullable LoadProgressCallback progress);

    private static native void quantizeNative(
            String inputPath,
            String outputPath,
            int ftype,
            int threads,
            boolean allowRequantize,
            @Nullable String importanceMatrixPath,
            @Nullable LoadProgressCallback progress);

    private static native void quantizeTargetNative(
            String inputPath,
            String outputPath,
            int threads,
            boolean allowRequantize,
            String importanceMatrixPath,
            double targetBitsPerWeight,
            long targetSizeBytes,
            @Nullable LoadProgressCallback progress);
}
