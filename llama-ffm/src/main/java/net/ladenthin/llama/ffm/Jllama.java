// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
package net.ladenthin.llama.ffm;

import static java.lang.foreign.ValueLayout.JAVA_BOOLEAN;
import static java.lang.foreign.ValueLayout.JAVA_INT;
import static net.ladenthin.llama.ffm.JllamaNative.call;
import static net.ladenthin.llama.ffm.JllamaNative.cString;
import static net.ladenthin.llama.ffm.JllamaNative.invoke;
import static net.ladenthin.llama.ffm.JllamaNative.pointerSlot;
import static net.ladenthin.llama.ffm.JllamaNative.readString;
import static net.ladenthin.llama.ffm.JllamaNative.takeString;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.function.BiConsumer;
import net.ladenthin.llama.callback.LoadProgressCallback;
import net.ladenthin.llama.exception.LlamaException;
import net.ladenthin.llama.value.LogLevel;

/**
 * The model-free calls of the C API: version and build information, the process-wide log callback,
 * the JSON-schema-to-grammar conversion, quantisation and fine-tuning.
 */
public final class Jllama {

    /** The upcall stub of the current log callback, kept alive until the next swap. */
    private static Arena logArena;
    /** Whether this thread runs the log callback (the logger's own thread, inside {@link #onLog}). */
    private static final ThreadLocal<Boolean> IN_LOG_CALLBACK = ThreadLocal.withInitial(() -> Boolean.FALSE);

    private Jllama() {}

    /**
     * The {@code net.ladenthin:llama} version the loaded library was built as ({@code x.y.z} or
     * {@code x.y.z-SNAPSHOT}); the C API is versioned with the library.
     *
     * @return the version string of {@code jllama_api_version()}
     */
    public static String apiVersion() {
        return readString((MemorySegment) invoke(JllamaNative.API_VERSION));
    }

    /**
     * The llama.cpp build inside the loaded library, {@code b<number>-<commit>}.
     *
     * @return the build string of {@code jllama_build_info()}
     */
    public static String buildInfo() {
        return readString((MemorySegment) invoke(JllamaNative.BUILD_INFO));
    }

    /**
     * What this project's build wrote next to the library as {@code jllama-build.txt}, compiled into it:
     * the llama.cpp tag and commit, the {@code net.ladenthin:llama} version and commit, the carried patches
     * and their hash, the compiler and the toolkit (every key of the file but {@code signed}).
     *
     * @return the keys and values of {@code jllama_build_record()}, in record order, unmodifiable
     */
    public static Map<String, String> buildRecord() {
        // the lines of jllama-build.txt, read as the core's loader reads the file (its package is not exported)
        final Map<String, String> record = new LinkedHashMap<>();
        for (String line : readString((MemorySegment) invoke(JllamaNative.BUILD_RECORD)).split("\n", -1)) {
            final int separator = line.indexOf('=');
            if (!line.startsWith("#") && separator > 0) {
                record.put(line.substring(0, separator).trim(), line.substring(separator + 1).trim());
            }
        }
        return Collections.unmodifiableMap(record);
    }

    /**
     * Routes every log line of the library (llama.cpp, ggml, the server) to {@code callback} instead of
     * the console; {@code null} restores the console after flushing the lines queued for the previous
     * callback, synchronously. Process-wide, and the same sink as {@code LlamaModel.setLogger} of the
     * core: the two replace each other, so a later {@code setLogger} silently detaches this callback. The
     * callback runs on the logger's own worker thread, never on the thread that logged, and gets the bare
     * formatted message (no prefix, no timestamp; a {@code CONT} line arrives as {@link LogLevel#INFO}).
     * Anything it throws, an {@code Error} included, is swallowed: an exception crossing an FFM upcall
     * would end the JVM. A callback must not set the callback, load a model or start a server: those
     * calls stop or fill the logger's thread the callback runs on, and are refused from it with a
     * {@link LlamaException}; closing a model from it frees the model on a thread of its own.
     *
     * @param callback the sink, or {@code null} for the console
     * @throws LlamaException when called from a log callback
     */
    public static void setLogCallback(BiConsumer<LogLevel, String> callback) {
        // Before the lock: a swap on another thread holds it while it waits for the callbacks in flight,
        // and a callback that waited for it here would wait for itself.
        if (IN_LOG_CALLBACK.get()) {
            throw new LlamaException("setLogCallback cannot be called from a log callback: the callback runs on "
                    + "the logger's own thread, which this call would have to stop or wait for");
        }
        swapLogCallback(callback);
    }

    private static synchronized void swapLogCallback(BiConsumer<LogLevel, String> callback) {
        Arena previous = logArena;
        if (callback == null) {
            call(JllamaNative.SET_LOG_CALLBACK, MemorySegment.NULL, MemorySegment.NULL);
            logArena = null;
        } else {
            Arena arena = Arena.ofShared();
            try {
                MethodHandle target = MethodHandles.lookup()
                        .findStatic(Jllama.class, "onLog", MethodType.methodType(void.class, BiConsumer.class,
                                int.class, MemorySegment.class, MemorySegment.class))
                        .bindTo(callback);
                MemorySegment stub = JllamaNative.LINKER.upcallStub(target, JllamaNative.LOG_FN, arena);
                call(JllamaNative.SET_LOG_CALLBACK, stub, MemorySegment.NULL);
            } catch (NoSuchMethodException | IllegalAccessException e) {
                arena.close();
                throw new IllegalStateException(e);
            } catch (RuntimeException e) {
                arena.close();
                throw e;
            }
            logArena = arena;
        }
        // The swap drained the previous sink before returning, so its stub is no longer reachable.
        if (previous != null) {
            previous.close();
        }
    }

    /**
     * Chooses how the CPU backend runs the expert matrix multiplications of a mixture-of-experts model
     * over repacked weights: batched per expert with the work handed out dynamically ({@code true}, the
     * default) or as upstream llama.cpp does, one multiplication per token over a fixed split
     * ({@code false}). Process-wide and the same switch as {@code LlamaModel.setCpuMoeBatched} of the
     * core, whose documentation has the details; {@code GGML_CPU_REPACK_MMID_BATCHED} set to
     * {@code 0}, {@code false}, {@code off} or {@code no} in the environment makes {@code false} the
     * initial value.
     *
     * @param batched {@code true} for the batched path, {@code false} for upstream's
     * @throws LlamaException if the loaded library was built without the switch
     */
    public static void setCpuMoeBatched(boolean batched) {
        call(JllamaNative.SET_CPU_MOE_BATCHED, batched);
    }

    /**
     * Whether the CPU backend runs the expert matrix multiplications batched; see
     * {@link #setCpuMoeBatched(boolean)}.
     *
     * @return {@code true} for the batched path (the default), {@code false} for upstream's
     * @throws LlamaException if the loaded library was built without the switch
     */
    public static boolean isCpuMoeBatched() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(JAVA_BOOLEAN);
            call(JllamaNative.GET_CPU_MOE_BATCHED, out);
            return out.get(JAVA_BOOLEAN, 0);
        }
    }

    @SuppressWarnings("unused") // the upcall target of setLogCallback
    private static void onLog(BiConsumer<LogLevel, String> callback, int level, MemorySegment text,
            MemorySegment userData) {
        IN_LOG_CALLBACK.set(Boolean.TRUE);
        try {
            callback.accept(logLevel(level), readString(text));
        } catch (Throwable ignored) {
            // Nothing may cross the upcall boundary: a RuntimeException or an Error alike would end the JVM.
        } finally {
            IN_LOG_CALLBACK.set(Boolean.FALSE);
        }
    }

    /** The core's {@link LogLevel} for a {@code jllama_log_level} value. */
    static LogLevel logLevel(int level) {
        return switch (level) {
            case 1 -> LogLevel.DEBUG;
            case 3 -> LogLevel.WARN;
            case 4 -> LogLevel.ERROR;
            default -> LogLevel.INFO;
        };
    }

    /**
     * Converts a JSON schema to a GBNF grammar, as llama.cpp's own converter does.
     *
     * @param schemaJson the JSON schema
     * @return the grammar text
     * @throws LlamaException when the schema cannot be converted
     */
    public static String jsonSchemaToGrammar(String schemaJson) {
        Objects.requireNonNull(schemaJson, "schemaJson");
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = pointerSlot(arena);
            call(JllamaNative.JSON_SCHEMA_TO_GRAMMAR, cString(arena, schemaJson), out);
            return takeString(out);
        }
    }

    /**
     * Computes the importance matrix of a model over a calibration text, as
     * {@code LlamaQuantizer.computeImportanceMatrix} does.
     *
     * @param modelPath the model, best the unquantized one
     * @param textPath the calibration text (plain UTF-8 text)
     * @param outputPath the importance matrix to write (GGUF)
     * @param chunkSize tokens per chunk, at least 16; {@code 0} for 512
     * @param maxChunks the most chunks to evaluate, {@code 0} for all
     * @param nthread the threads to use, {@code 0} for the default
     * @param gpuLayers layers to offload, {@code 0} for none
     * @param progress called on this thread after every chunk with the fraction done; returning
     *     {@code false} (or throwing) cancels the run. May be {@code null}
     * @return the number of chunks the matrix was computed over
     * @throws LlamaException when the computation fails or was cancelled
     */
    public static int computeImportanceMatrix(
            String modelPath,
            String textPath,
            String outputPath,
            int chunkSize,
            int maxChunks,
            int nthread,
            int gpuLayers,
            LoadProgressCallback progress) {
        Objects.requireNonNull(modelPath, "modelPath");
        Objects.requireNonNull(textPath, "textPath");
        Objects.requireNonNull(outputPath, "outputPath");
        try (Arena arena = Arena.ofConfined()) {
            // the callback runs on this thread, so the confined arena of the call holds its stub
            MemorySegment stub = FfmLlamaModel.progressStub(arena, progress);
            MemorySegment chunks = arena.allocate(JAVA_INT);
            call(
                    JllamaNative.IMATRIX,
                    cString(arena, modelPath),
                    cString(arena, textPath),
                    cString(arena, outputPath),
                    chunkSize,
                    maxChunks,
                    nthread,
                    gpuLayers,
                    stub,
                    MemorySegment.NULL,
                    chunks);
            return chunks.get(JAVA_INT, 0);
        }
    }

    /**
     * Adds up importance matrices of one model into one file (the C API's
     * {@code jllama_imatrix_merge}), in GGUF or the legacy binary format; with one input it converts
     * between the two.
     *
     * @param inputPaths the matrices to add up, GGUF or the legacy binary format; at least one
     * @param outputPath where the result is written
     * @param legacyFormat {@code true} for the legacy binary format instead of GGUF
     * @return the number of chunks the result stands for
     * @throws LlamaException when a file cannot be read or the matrices do not fit together
     */
    public static int mergeImportanceMatrices(List<String> inputPaths, String outputPath, boolean legacyFormat) {
        Objects.requireNonNull(inputPaths, "inputPaths");
        Objects.requireNonNull(outputPath, "outputPath");
        if (inputPaths.isEmpty()) {
            throw new IllegalArgumentException("mergeImportanceMatrices needs at least one importance matrix");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment chunks = arena.allocate(JAVA_INT);
            call(
                    JllamaNative.IMATRIX_MERGE,
                    JllamaNative.cStrings(arena, inputPaths.toArray(new String[0])),
                    (long) inputPaths.size(),
                    cString(arena, outputPath),
                    legacyFormat,
                    chunks);
            return chunks.get(JAVA_INT, 0);
        }
    }

    /**
     * Quantises a GGUF file, as {@code LlamaQuantizer} does.
     *
     * @param inputPath the model to read
     * @param outputPath the model to write
     * @param ftype the target {@code llama_ftype} value (e.g. 7 for Q8_0)
     * @param nthread the threads to use, {@code 0} for the default
     * @param allowRequantize whether an already quantised tensor may be quantised again
     * @throws LlamaException when the quantisation fails
     */
    public static void quantize(String inputPath, String outputPath, int ftype, int nthread, boolean allowRequantize) {
        quantize(inputPath, outputPath, ftype, nthread, allowRequantize, null);
    }

    /**
     * Quantises a GGUF file with an importance matrix ({@code llama-imatrix}'s output), which the
     * IQ1 and IQ2 file types, IQ3_XS, IQ3_XXS and Q2_K_S need.
     *
     * @param inputPath the model to read
     * @param outputPath the model to write
     * @param ftype the target {@code llama_ftype} value (e.g. 7 for Q8_0)
     * @param nthread the threads to use, {@code 0} for the default
     * @param allowRequantize whether an already quantised tensor may be quantised again
     * @param importanceMatrixPath the importance matrix, or {@code null} for none
     * @throws LlamaException when the quantisation fails
     */
    public static void quantize(
            String inputPath,
            String outputPath,
            int ftype,
            int nthread,
            boolean allowRequantize,
            String importanceMatrixPath) {
        quantize(inputPath, outputPath, ftype, nthread, allowRequantize, importanceMatrixPath, null);
    }

    /**
     * Quantises a GGUF file with a report (the C API's {@code jllama_quantize_watched}), as
     * {@code LlamaQuantizer.quantize} with a callback does: called on this thread first with
     * {@code 0}, then at least every 100 ms with the fraction of the input's tensors started, and
     * with {@code 1} once the file is complete, before it replaces the output.
     *
     * @param inputPath the model to read
     * @param outputPath the model to write
     * @param ftype the target {@code llama_ftype} value (e.g. 7 for Q8_0)
     * @param nthread the threads to use, {@code 0} for the default
     * @param allowRequantize whether an already quantised tensor may be quantised again
     * @param importanceMatrixPath the importance matrix, or {@code null} for none
     * @param progress the report; returning {@code false} (or throwing) cancels the run, which then
     *     leaves the output as it was. May be {@code null}
     * @throws LlamaException when the quantisation fails or was cancelled
     */
    public static void quantize(
            String inputPath,
            String outputPath,
            int ftype,
            int nthread,
            boolean allowRequantize,
            String importanceMatrixPath,
            LoadProgressCallback progress) {
        Objects.requireNonNull(inputPath, "inputPath");
        Objects.requireNonNull(outputPath, "outputPath");
        try (Arena arena = Arena.ofConfined()) {
            // the report runs on this thread, so the confined arena of the call holds its stub
            call(
                    JllamaNative.QUANTIZE_WATCHED,
                    cString(arena, inputPath),
                    cString(arena, outputPath),
                    ftype,
                    nthread,
                    allowRequantize,
                    importanceMatrixPath != null ? cString(arena, importanceMatrixPath) : MemorySegment.NULL,
                    FfmLlamaModel.progressStub(arena, progress),
                    MemorySegment.NULL);
        }
    }

    /**
     * Quantises a GGUF file to an average number of bits per weight, as
     * {@code LlamaQuantizer.quantizeToBitsPerWeight} does: llama.cpp picks the type of every tensor
     * from the importance matrix, which is required.
     *
     * @param inputPath the model to read
     * @param outputPath the model to write
     * @param bitsPerWeight the average bits per weight, above 0 and at most 16
     * @param importanceMatrixPath the importance matrix of this model
     * @param nthread the threads to use, {@code 0} for the default
     * @param allowRequantize whether an already quantised tensor may be quantised again
     * @throws IllegalArgumentException when the target is out of range
     * @throws LlamaException when the quantisation fails
     */
    public static void quantizeToBitsPerWeight(
            String inputPath,
            String outputPath,
            double bitsPerWeight,
            String importanceMatrixPath,
            int nthread,
            boolean allowRequantize) {
        quantizeToBitsPerWeight(
                inputPath, outputPath, bitsPerWeight, importanceMatrixPath, nthread, allowRequantize, null);
    }

    /**
     * {@link #quantizeToBitsPerWeight(String, String, double, String, int, boolean)} with the report
     * of {@link #quantize(String, String, int, int, boolean, String, LoadProgressCallback)}; during the
     * search for the types of the tensors the fraction stays at {@code 0}.
     *
     * @param inputPath the model to read
     * @param outputPath the model to write
     * @param bitsPerWeight the average bits per weight, above 0 and at most 16
     * @param importanceMatrixPath the importance matrix of this model
     * @param nthread the threads to use, {@code 0} for the default
     * @param allowRequantize whether an already quantised tensor may be quantised again
     * @param progress the report, or {@code null}
     * @throws IllegalArgumentException when the target is out of range
     * @throws LlamaException when the quantisation fails or was cancelled
     */
    public static void quantizeToBitsPerWeight(
            String inputPath,
            String outputPath,
            double bitsPerWeight,
            String importanceMatrixPath,
            int nthread,
            boolean allowRequantize,
            LoadProgressCallback progress) {
        quantizeTarget(
                inputPath, outputPath, importanceMatrixPath, nthread, allowRequantize, bitsPerWeight, -1L, progress);
    }

    /**
     * Quantises a GGUF file to a file size in bytes, as {@code LlamaQuantizer.quantizeToSize} does:
     * llama.cpp picks the type of every tensor from the importance matrix, which is required.
     *
     * @param inputPath the model to read
     * @param outputPath the model to write
     * @param sizeBytes the file size, above 0
     * @param importanceMatrixPath the importance matrix of this model
     * @param nthread the threads to use, {@code 0} for the default
     * @param allowRequantize whether an already quantised tensor may be quantised again
     * @throws IllegalArgumentException when the target is not above 0
     * @throws LlamaException when the quantisation fails
     */
    public static void quantizeToSize(
            String inputPath,
            String outputPath,
            long sizeBytes,
            String importanceMatrixPath,
            int nthread,
            boolean allowRequantize) {
        quantizeToSize(inputPath, outputPath, sizeBytes, importanceMatrixPath, nthread, allowRequantize, null);
    }

    /**
     * {@link #quantizeToSize(String, String, long, String, int, boolean)} with the report of
     * {@link #quantize(String, String, int, int, boolean, String, LoadProgressCallback)}.
     *
     * @param inputPath the model to read
     * @param outputPath the model to write
     * @param sizeBytes the file size, above 0
     * @param importanceMatrixPath the importance matrix of this model
     * @param nthread the threads to use, {@code 0} for the default
     * @param allowRequantize whether an already quantised tensor may be quantised again
     * @param progress the report, or {@code null}
     * @throws IllegalArgumentException when the target is not above 0
     * @throws LlamaException when the quantisation fails or was cancelled
     */
    public static void quantizeToSize(
            String inputPath,
            String outputPath,
            long sizeBytes,
            String importanceMatrixPath,
            int nthread,
            boolean allowRequantize,
            LoadProgressCallback progress) {
        quantizeTarget(inputPath, outputPath, importanceMatrixPath, nthread, allowRequantize, -1.0, sizeBytes, progress);
    }

    private static void quantizeTarget(
            String inputPath,
            String outputPath,
            String importanceMatrixPath,
            int nthread,
            boolean allowRequantize,
            double bitsPerWeight,
            long sizeBytes,
            LoadProgressCallback progress) {
        Objects.requireNonNull(inputPath, "inputPath");
        Objects.requireNonNull(outputPath, "outputPath");
        Objects.requireNonNull(importanceMatrixPath, "importanceMatrixPath");
        try (Arena arena = Arena.ofConfined()) {
            call(
                    JllamaNative.QUANTIZE_TARGET_WATCHED,
                    cString(arena, inputPath),
                    cString(arena, outputPath),
                    nthread,
                    allowRequantize,
                    cString(arena, importanceMatrixPath),
                    bitsPerWeight,
                    sizeBytes,
                    FfmLlamaModel.progressStub(arena, progress),
                    MemorySegment.NULL);
        }
    }

    /**
     * Runs a fine-tuning job from the trainer's JSON configuration (the keys {@code LlamaTrainer}
     * writes, see the core's {@code TrainingParameters#toJson()}).
     *
     * @param configJson the configuration object
     * @throws IllegalArgumentException when the configuration is refused before anything is read: it
     *     does not parse, or a value is out of its range ({@code jllama_finetune} names it)
     * @throws LlamaException when the run fails
     */
    public static void finetune(String configJson) {
        Objects.requireNonNull(configJson, "configJson");
        try (Arena arena = Arena.ofConfined()) {
            call(JllamaNative.FINETUNE, cString(arena, configJson));
        }
    }
}
