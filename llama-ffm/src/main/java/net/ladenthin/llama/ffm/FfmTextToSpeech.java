// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
package net.ladenthin.llama.ffm;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_BOOLEAN;
import static net.ladenthin.llama.ffm.JllamaNative.booleanSlot;
import static net.ladenthin.llama.ffm.JllamaNative.cString;
import static net.ladenthin.llama.ffm.JllamaNative.invoke;
import static net.ladenthin.llama.ffm.JllamaNative.longSlot;
import static net.ladenthin.llama.ffm.JllamaNative.pointerSlot;
import static net.ladenthin.llama.ffm.JllamaNative.takeBytes;
import static net.ladenthin.llama.ffm.JllamaNative.takeStrings;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.locks.ReentrantReadWriteLock;
import net.ladenthin.llama.TextToSpeech;
import net.ladenthin.llama.exception.LlamaException;
import net.ladenthin.llama.parameters.SpeechParameters;

/**
 * Speech synthesis ({@code TextToSpeech}): a backbone GGUF plus an mmproj GGUF, text in, a 16-bit WAV
 * out at the pipeline's sample rate and channel count (24 kHz mono for most pipelines). Syntheses on
 * one instance run one after another.
 */
public final class FfmTextToSpeech implements AutoCloseable {

    /** The native calls on a loaded pair's handle; a seam so the locking is testable without it. */
    interface Backend {

        /**
         * Synthesises {@code text} on {@code handle}.
         *
         * @param handle the loaded pair
         * @param text the text to speak
         * @param parameters everything else the synthesis reads
         * @return the WAV bytes
         */
        byte[] synthesize(MemorySegment handle, String text, SpeechParameters parameters);

        /**
         * Whether the pair on {@code handle} clones a voice from a speaker reference.
         *
         * @param handle the loaded pair
         * @return {@code true} if a speaker reference is accepted
         */
        boolean supportsSpeakerReference(MemorySegment handle);

        /**
         * The names of the predefined voices of the pair on {@code handle}.
         *
         * @param handle the loaded pair
         * @return the names, empty for a model without predefined voices
         */
        List<String> voices(MemorySegment handle);

        /**
         * Frees {@code handle}, the engine with it.
         *
         * @param handle the loaded pair
         */
        void free(MemorySegment handle);
    }

    /** The real calls into the library. */
    private static final Backend NATIVE = new Backend() {
        @Override
        public byte[] synthesize(MemorySegment handle, String text, SpeechParameters parameters) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment wav = pointerSlot(arena);
                MemorySegment length = longSlot(arena);
                JllamaNative.call(JllamaNative.TTS_SYNTHESIZE, handle, cString(arena, text),
                        JllamaNative.ttsOptions(arena, parameters), wav, length);
                return takeBytes(wav, length);
            }
        }

        @Override
        public boolean supportsSpeakerReference(MemorySegment handle) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment supported = booleanSlot(arena);
                JllamaNative.call(JllamaNative.TTS_SUPPORTS_SPEAKER_REFERENCE, handle, supported);
                return supported.get(JAVA_BOOLEAN, 0);
            }
        }

        @Override
        public List<String> voices(MemorySegment handle) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment names = pointerSlot(arena);
                MemorySegment count = longSlot(arena);
                JllamaNative.call(JllamaNative.TTS_VOICES, handle, names, count);
                return takeStrings(names, count);
            }
        }

        @Override
        public void free(MemorySegment handle) {
            invoke(JllamaNative.TTS_FREE, handle);
        }
    };

    private final MemorySegment handle;
    private final Backend backend;

    /**
     * Serializes {@link #close()} against {@link #synthesize}, as in the JNI {@code TextToSpeech}
     * (F16): the native free deletes the engine, and nothing on the native side counts the threads
     * still inside a call on it, so a free during a synthesis left that synthesis on freed memory.
     * Syntheses share the read lock (the engine serializes them itself); close takes the write lock
     * and so waits for every synthesis in progress.
     */
    private final ReentrantReadWriteLock lifecycleLock = new ReentrantReadWriteLock();

    /** Set by {@link #close()} under the write lock. */
    private boolean closed;

    private FfmTextToSpeech(MemorySegment handle) {
        this(handle, NATIVE);
    }

    /**
     * A pair over {@code handle} that calls {@code backend}; for tests.
     *
     * @param handle the loaded pair
     * @param backend the native calls
     */
    FfmTextToSpeech(MemorySegment handle, Backend backend) {
        this.handle = handle;
        this.backend = backend;
    }

    /**
     * Loads the backbone and the mmproj.
     *
     * @param modelPath the backbone GGUF
     * @param mmprojPath the mmproj GGUF (speaker encoder, code predictor, decoder)
     * @param gpuLayers the layers to offload, {@code -1} for automatic
     * @param threads the CPU threads, {@code 0} or less for the default
     * @return the loaded pair
     * @throws LlamaException when a model does not load
     */
    public static FfmTextToSpeech load(String modelPath, String mmprojPath, int gpuLayers, int threads) {
        Objects.requireNonNull(modelPath, "modelPath");
        Objects.requireNonNull(mmprojPath, "mmprojPath");
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = pointerSlot(arena);
            JllamaNative.call(JllamaNative.TTS_LOAD, cString(arena, modelPath), cString(arena, mmprojPath), gpuLayers,
                    threads, out);
            return new FfmTextToSpeech(out.get(ADDRESS, 0));
        }
    }

    /**
     * Whether this pair clones a voice from a speaker reference, i.e. whether {@link #synthesize}
     * accepts a {@code speakerReferencePath}: a pipeline that encodes a reference clip (Qwen3-TTS,
     * Pocket TTS, Chatterbox, Fish Audio S2, ZONOS3, VoxCPM2, Drama-3) with a projector that carries the
     * encoder; Soprano does not.
     *
     * @return {@code true} if a speaker reference is accepted
     * @throws IllegalStateException when the pair is closed
     */
    public boolean supportsSpeakerReference() {
        lifecycleLock.readLock().lock();
        try {
            if (closed) {
                throw new IllegalStateException("the model is closed");
            }
            return backend.supportsSpeakerReference(handle);
        } finally {
            lifecycleLock.readLock().unlock();
        }
    }

    /**
     * The predefined voices of this pair, to pass as {@code voice} to {@link #synthesize}: a model
     * that ships voices in its projector (Pocket TTS without voice cloning, LFM3-Audio; llama.cpp
     * b12061) only speaks with one of them, and with the first when a synthesis names neither a
     * voice nor a speaker reference.
     *
     * @return the voice names in the model's order, unmodifiable; empty for a model without
     *     predefined voices
     * @throws IllegalStateException when the pair is closed
     */
    public List<String> getVoices() {
        lifecycleLock.readLock().lock();
        try {
            if (closed) {
                throw new IllegalStateException("the model is closed");
            }
            return List.copyOf(backend.voices(handle));
        } finally {
            lifecycleLock.readLock().unlock();
        }
    }

    /**
     * Synthesises text.
     *
     * @param text the text to speak
     * @param speakerReferencePath a WAV to clone the voice from, or {@code null}; refused with a
     *     {@link LlamaException} when {@link #supportsSpeakerReference()} is {@code false}
     * @param language the language ({@code "english"}, {@code "chinese"}, ...), or {@code null}
     * @param maxFrames the bound on the generated frames
     * @param topK the sampling top-k
     * @param seed the sampling seed
     * @return the WAV bytes
     * @throws LlamaException when the synthesis fails
     */
    public byte[] synthesize(String text, String speakerReferencePath, String language, int maxFrames, int topK,
            int seed) {
        return synthesize(text, speakerReferencePath, language, null, maxFrames, topK, seed);
    }

    /**
     * Synthesises text with a voice preset. A model with a {@code "tts"} chat template (LFM3-Audio)
     * speaks the prompt rendered from it with {@code text}, {@code language} and {@code voice}; the
     * other pipelines speak {@code text} itself (the C API's {@code jllama_tts_synthesize_voice}).
     *
     * @param text the text to speak
     * @param speakerReferencePath a WAV to clone the voice from, or {@code null}; refused with a
     *     {@link LlamaException} when {@link #supportsSpeakerReference()} is {@code false}
     * @param language the language: a name for Qwen3-TTS ({@code "english"}, ...), a code for
     *     LFM3-Audio ({@code "en"}, {@code "de"}, ...), or {@code null} for the model's default
     * @param voice a model-dependent preset ({@code "female"} or {@code "male"} for LFM3-Audio), or
     *     {@code null} for the model's default
     * @param maxFrames the bound on the generated frames
     * @param topK the sampling top-k
     * @param seed the sampling seed
     * @return the WAV bytes
     * @throws LlamaException when the synthesis fails
     */
    public byte[] synthesize(String text, String speakerReferencePath, String language, String voice, int maxFrames,
            int topK, int seed) {
        return synthesize(text, speakerReferencePath, language, voice, maxFrames, topK, seed,
                TextToSpeech.MODEL_DEFAULT_TEMPERATURE);
    }

    /**
     * Synthesises text with a voice preset and the temperature the audio frames are sampled at (the
     * C API's {@code jllama_tts_synthesize_temperature}). Only a pipeline that samples its audio
     * frames reads the temperature (llama.cpp b12233: Pocket TTS, LFM3-Audio, ZONOS3, YuE2, MiniMax
     * Music 3, VoxCPM2).
     *
     * @param text the text to speak
     * @param speakerReferencePath a WAV to clone the voice from, or {@code null}
     * @param language the model's language, or {@code null} for its default
     * @param voice a model-dependent preset, or {@code null} for the model's default
     * @param maxFrames the bound on the generated frames
     * @param topK the sampling top-k
     * @param seed the sampling seed
     * @param temperature the temperature of the audio frames (for a model that samples them) and of the
     *     backbone's tokens: {@code 0} is greedy, a negative value the model's default
     * @return the WAV bytes
     * @throws LlamaException when the synthesis fails
     */
    public byte[] synthesize(String text, String speakerReferencePath, String language, String voice, int maxFrames,
            int topK, int seed, float temperature) {
        return synthesize(text, SpeechParameters.builder()
                .speakerReferenceAudioPath(speakerReferencePath)
                .language(language)
                .voice(voice)
                .maxFrames(maxFrames)
                .topK(topK)
                .seed(seed)
                .temperature(temperature)
                .build());
    }

    /**
     * Synthesises text with every option of llama.cpp's {@code /tts} route (the C API's
     * {@code jllama_tts_synthesize_options}): the sampling ({@code topK}, {@code topP},
     * {@code repeatPenalty}, {@code seed}, {@code temperature}) and the delivery ({@code speed},
     * {@code loudness}; llama.cpp b12431: a speed for ZONOS3, Kokoro and tiny-voca, a loudness for
     * ZONOS3). A model that does not take one, and values out of range, are refused with an {@link net.ladenthin.llama.exception.InvalidRequestException}; see
     * {@link TextToSpeech#synthesize(String, SpeechParameters)}.
     *
     * @param text the text to speak
     * @param parameters the options of this synthesis
     * @return the WAV bytes
     * @throws LlamaException when the synthesis fails
     */
    public byte[] synthesize(String text, SpeechParameters parameters) {
        Objects.requireNonNull(text, "text");
        Objects.requireNonNull(parameters, "parameters");
        lifecycleLock.readLock().lock();
        try {
            if (closed) {
                throw new IllegalStateException("the model is closed");
            }
            return backend.synthesize(handle, text, parameters);
        } finally {
            lifecycleLock.readLock().unlock();
        }
    }

    /** Frees the model pair once every synthesis in progress has returned; a second call is a no-op. */
    @Override
    public void close() {
        lifecycleLock.writeLock().lock();
        try {
            if (!closed) {
                closed = true;
                backend.free(handle);
            }
        } finally {
            lifecycleLock.writeLock().unlock();
        }
    }
}
