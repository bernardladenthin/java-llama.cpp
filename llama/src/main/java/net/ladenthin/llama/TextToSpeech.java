// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.locks.ReentrantReadWriteLock;
import net.ladenthin.llama.loader.LlamaLoader;
import net.ladenthin.llama.parameters.SpeechParameters;
import org.jspecify.annotations.Nullable;

/**
 * Text-to-speech synthesis over llama.cpp's upstream Qwen3-TTS audio-generation pipeline. Loads a
 * backbone text model plus an mmproj GGUF (speaker encoder + code predictor + code2wav decoder,
 * all bundled in one file) and turns text into a 16-bit WAV byte stream at the pipeline's sample rate
 * and channel count (24&nbsp;kHz mono for Qwen3-TTS and most others; 44.1 or 48&nbsp;kHz, and stereo,
 * for some, see {@link #synthesize(String, SpeechParameters)}).
 *
 * <p>This is a separate native type from {@link LlamaModel} because TTS uses its own model pair
 * and does not go through the chat/completion server path. Native memory is not GC-managed: use
 * try-with-resources or call {@link #close()} explicitly.
 *
 * <pre>{@code
 * try (TextToSpeech tts = new TextToSpeech(
 *         "models/qwen3-tts-backbone.gguf", "models/qwen3-tts-mmproj.gguf")) {
 *     byte[] wav = tts.synthesize("Hello from llama dot c p p.");
 *     Files.write(Paths.get("out.wav"), wav);
 * }
 * }</pre>
 */
public final class TextToSpeech implements AutoCloseable {

    /**
     * The audio frame temperature that leaves the choice to the model: what every {@code synthesize}
     * overload without a temperature passes.
     */
    public static final float MODEL_DEFAULT_TEMPERATURE = SpeechParameters.MODEL_DEFAULT_TEMPERATURE;

    /**
     * The native calls behind {@link TextToSpeech}. The JNI methods stay in this class (their symbol
     * names are bound to it); this seam exists so the lifecycle can be tested with a fake that never
     * hands a made-up handle to libjllama.
     */
    interface Backend {
        /**
         * Loads the pipeline.
         *
         * @param modelPath  path to the backbone GGUF
         * @param mmprojPath path to the mmproj GGUF
         * @param gpuLayers  layers to offload to the GPU
         * @param threads    CPU threads for the backbone and the projector
         * @return the native handle
         */
        long load(String modelPath, String mmprojPath, int gpuLayers, int threads);

        /**
         * Synthesizes speech.
         *
         * @param handle     a handle returned by {@link #load}
         * @param text       the text to speak
         * @param parameters everything else the synthesis reads
         * @return the WAV bytes
         */
        byte[] synthesize(long handle, String text, SpeechParameters parameters);

        /**
         * Whether the loaded pair clones a voice from a speaker reference.
         *
         * @param handle a handle returned by {@link #load}
         * @return {@code true} if a speaker reference is accepted
         */
        boolean supportsSpeakerReference(long handle);

        /**
         * The names of the predefined voices of the loaded pair.
         *
         * @param handle a handle returned by {@link #load}
         * @return the names, empty for a model without predefined voices
         */
        String[] voices(long handle);

        /**
         * Frees the pipeline.
         *
         * @param handle a handle returned by {@link #load}
         */
        void delete(long handle);
    }

    /** The real backend: loads libjllama on the first load, then calls the JNI methods of this class. */
    private static final Backend NATIVE_BACKEND = new Backend() {
        @Override
        public long load(String modelPath, String mmprojPath, int gpuLayers, int threads) {
            LlamaLoader.initialize();
            return loadNative(modelPath, mmprojPath, gpuLayers, threads);
        }

        @Override
        public byte[] synthesize(long handle, String text, SpeechParameters parameters) {
            return synthesizeNative(
                    handle,
                    text,
                    parameters.getSpeakerReferenceAudioPath(),
                    parameters.getLanguage(),
                    parameters.getVoice(),
                    parameters.getMaxFrames(),
                    parameters.getTopK(),
                    parameters.getSeed(),
                    parameters.getTemperature(),
                    parameters.getTopP(),
                    parameters.getRepeatPenalty(),
                    parameters.getSpeed(),
                    parameters.getLoudness(),
                    parameters.getSpeakerReferenceText(),
                    parameters.getCfgScale(),
                    parameters.getFlowSteps(),
                    parameters.isRawPrompt());
        }

        @Override
        public boolean supportsSpeakerReference(long handle) {
            return supportsSpeakerReferenceNative(handle);
        }

        @Override
        public String[] voices(long handle) {
            return voicesNative(handle);
        }

        @Override
        public void delete(long handle) {
            deleteNative(handle);
        }
    };

    private final Backend backend;

    /**
     * Guards {@link #handle}: {@code synthesize} holds the read lock for the whole native call and
     * {@code close} the write lock, so the engine is never freed while a synthesis still runs in it
     * (its own mutex is part of the freed memory). Concurrent syntheses stay possible; the engine
     * orders them itself.
     */
    private final ReentrantReadWriteLock lifecycleLock = new ReentrantReadWriteLock();

    private long handle;

    /**
     * Load the TTS pipeline CPU-only.
     *
     * @param modelPath path to the backbone (text) GGUF
     * @param mmprojPath path to the mmproj GGUF (speaker encoder + code predictor + code2wav)
     */
    public TextToSpeech(String modelPath, String mmprojPath) {
        this(modelPath, mmprojPath, 0, 0);
    }

    /**
     * Load the TTS pipeline.
     *
     * @param modelPath path to the backbone (text) GGUF
     * @param mmprojPath path to the mmproj GGUF (speaker encoder + code predictor + code2wav)
     * @param gpuLayers number of layers to offload to the GPU (0 = CPU only)
     * @param threads CPU threads for the backbone and the projector (0 = a small default)
     */
    public TextToSpeech(String modelPath, String mmprojPath, int gpuLayers, int threads) {
        this(NATIVE_BACKEND, modelPath, mmprojPath, gpuLayers, threads);
    }

    /**
     * Load the TTS pipeline through the given backend (tests use a fake one).
     *
     * @param backend    the native entry points
     * @param modelPath  path to the backbone (text) GGUF
     * @param mmprojPath path to the mmproj GGUF
     * @param gpuLayers  number of layers to offload to the GPU
     * @param threads    CPU threads for the backbone and the projector
     */
    TextToSpeech(Backend backend, String modelPath, String mmprojPath, int gpuLayers, int threads) {
        this.backend = backend;
        this.handle = backend.load(modelPath, mmprojPath, gpuLayers, threads);
    }

    /**
     * Synthesize speech with the model's default voice and default sampling (top-k 4, seed 0, up
     * to 512 audio frames).
     *
     * @param text the text to speak
     * @return a 16-bit WAV byte stream at the pipeline's sample rate and channel count
     */
    public byte[] synthesize(String text) {
        return synthesize(text, SpeechParameters.defaults());
    }

    /**
     * Synthesize speech with the model's default voice and explicit sampling parameters.
     *
     * @param text the text to speak
     * @param maxFrames cap on generated audio frames (longer = longer audio)
     * @param topK top-k cutoff of the backbone's token sampling and of the pipeline's own code sampling (the Qwen3-TTS
     *     code predictor)
     * @param seed sampler seed
     * @return a 16-bit WAV byte stream at the pipeline's sample rate and channel count
     */
    public byte[] synthesize(String text, int maxFrames, int topK, int seed) {
        return synthesize(text, null, null, maxFrames, topK, seed);
    }

    /**
     * Whether this model pair clones a voice from a speaker reference clip, i.e. whether
     * {@link #synthesize(String, String, String, int, int, int)} accepts a
     * {@code speakerReferenceAudioPath}. It depends on the pipeline: Qwen3-TTS, Pocket TTS,
     * Chatterbox, Fish Audio S2, ZONOS3, VoxCPM2 and Drama-3 encode a reference clip, the others
     * (Soprano, Kokoro, tiny-voca, LFM3-Audio) do not. A projector of such a pipeline that was
     * converted without the encoder (Pocket TTS "without voice cloning", which ships predefined
     * voices instead) takes no audio in and reports {@code false} as well.
     *
     * @return {@code true} if a speaker reference is accepted
     * @throws IllegalStateException if this instance is closed
     */
    public boolean supportsSpeakerReference() {
        lifecycleLock.readLock().lock();
        try {
            requireOpen();
            return backend.supportsSpeakerReference(handle);
        } finally {
            lifecycleLock.readLock().unlock();
        }
    }

    /**
     * The predefined voices of this model pair, to pass as {@code voice} to
     * {@link #synthesize(String, String, String, String, int, int, int)}. A model that ships voices
     * in its projector (Pocket TTS without voice cloning, LFM3-Audio; llama.cpp b12061) only speaks
     * with one of them, and uses the first of this list when a synthesis names neither a voice nor
     * a speaker reference. llama.cpp's own server lists the same names as {@code voices} in
     * {@code GET /props}.
     *
     * @return the voice names in the model's order, unmodifiable; empty for a model without
     *     predefined voices (Qwen3-TTS, Soprano)
     * @throws IllegalStateException if this instance is closed
     */
    public List<String> getVoices() {
        lifecycleLock.readLock().lock();
        try {
            requireOpen();
            return Collections.unmodifiableList(
                    Arrays.asList(backend.voices(handle).clone()));
        } finally {
            lifecycleLock.readLock().unlock();
        }
    }

    /**
     * Synthesize speech with an optional cloned voice and language.
     *
     * @param text the text to speak
     * @param speakerReferenceAudioPath path to a reference audio clip (wav/mp3) whose voice is
     *     cloned, or {@code null}/empty for the model's default voice; a model pair that cannot clone
     *     a voice ({@link #supportsSpeakerReference()} is {@code false}) refuses it with a
     *     {@link net.ladenthin.llama.exception.LlamaException}
     * @param language ISO 639-1-ish language name understood by the model (e.g. {@code "english"},
     *     {@code "chinese"} — see the model's own documentation for the supported set), or
     *     {@code null}/empty for the model's default
     * @param maxFrames cap on generated audio frames (longer = longer audio)
     * @param topK top-k cutoff of the backbone's token sampling and of the pipeline's own code sampling (the Qwen3-TTS
     *     code predictor)
     * @param seed sampler seed
     * @return a 16-bit WAV byte stream at the pipeline's sample rate and channel count
     */
    public byte[] synthesize(
            String text,
            @Nullable String speakerReferenceAudioPath,
            @Nullable String language,
            int maxFrames,
            int topK,
            int seed) {
        return synthesize(text, speakerReferenceAudioPath, language, null, maxFrames, topK, seed);
    }

    /**
     * Synthesize speech with an optional cloned voice, language and voice preset.
     *
     * <p>A model whose GGUF carries a {@code "tts"} chat template (LFM3-Audio) speaks the prompt
     * rendered from that template with {@code text}, {@code language} and {@code voice}, as llama.cpp's
     * own {@code /tts} route and {@code llama-tts} do (b11941); the pipelines without such a template
     * and without predefined voices (Qwen3-TTS, Soprano) speak {@code text} itself and ignore
     * {@code voice}.</p>
     *
     * <p>A model that ships predefined voices in its projector (Pocket TTS without voice cloning,
     * llama.cpp b12061) only speaks with one of them: {@code voice} names it, an unknown name fails
     * with the list of the model's voices, a voice next to a speaker reference is refused, and
     * without either the model's first voice is used.</p>
     *
     * @param text the text to speak
     * @param speakerReferenceAudioPath path to a reference audio clip whose voice is cloned, or
     *     {@code null}/empty for the model's default voice; refused by a model pair that cannot clone
     *     a voice ({@link #supportsSpeakerReference()} is {@code false}, e.g. LFM3-Audio)
     * @param language the model's language: Qwen3-TTS takes names ({@code "english"}, {@code
     *     "chinese"}, ...; for {@code null}/empty llama.cpp takes {@code "english"}), LFM3-Audio codes
     *     ({@code "en"}, {@code "de"}, ...; {@code null}/empty is its template's default, {@code "en"}),
     *     Chatterbox Multilingual codes ({@code "fr"}, ...; {@code null}/empty for no language tag),
     *     Phonon {@code "ja"} for Japanese (its text is spaced as the model was trained; a checkpoint of one
     *     language defaults to it, and a GGUF converted before llama.cpp b13701 has to be converted again)
     * @param voice a model-dependent voice preset, e.g. {@code "female"} (the default) or {@code
     *     "male"} for LFM3-Audio, or {@code null}/empty for the model's default
     * @param maxFrames cap on generated audio frames (longer = longer audio)
     * @param topK top-k cutoff of the backbone's token sampling and of the pipeline's own code sampling (the Qwen3-TTS
     *     code predictor); LFM3-Audio samples
     *     its frames with the settings of its model card instead
     * @param seed sampler seed
     * @return a 16-bit WAV byte stream at the pipeline's sample rate and channel count
     */
    public byte[] synthesize(
            String text,
            @Nullable String speakerReferenceAudioPath,
            @Nullable String language,
            @Nullable String voice,
            int maxFrames,
            int topK,
            int seed) {
        return synthesize(
                text, speakerReferenceAudioPath, language, voice, maxFrames, topK, seed, MODEL_DEFAULT_TEMPERATURE);
    }

    /**
     * Synthesize speech like {@link #synthesize(String, String, String, String, int, int, int)}, with
     * the temperature the audio frames are sampled at.
     *
     * <p>Only a pipeline that samples its audio frames reads it (Pocket TTS, llama.cpp b12233); the
     * others (Qwen3-TTS, LFM3-Audio) ignore it.</p>
     *
     * @param text the text to speak
     * @param speakerReferenceAudioPath path to a reference audio clip whose voice is cloned, or
     *     {@code null}/empty for the model's default voice
     * @param language the model's language, or {@code null}/empty for its default
     * @param voice a model-dependent voice preset, or {@code null}/empty for the model's default
     * @param maxFrames cap on generated audio frames (longer = longer audio)
     * @param topK top-k cutoff of the backbone's token sampling and of the pipeline's own code sampling (the Qwen3-TTS
     *     code predictor)
     * @param seed sampler seed
     * @param temperature the temperature of the audio frames (for a model that samples them) and of the
     *     backbone's tokens: {@code 0} is greedy, a negative value ({@link #MODEL_DEFAULT_TEMPERATURE}) the
     *     model's default
     * @return a 16-bit WAV byte stream at the pipeline's sample rate and channel count
     */
    public byte[] synthesize(
            String text,
            @Nullable String speakerReferenceAudioPath,
            @Nullable String language,
            @Nullable String voice,
            int maxFrames,
            int topK,
            int seed,
            float temperature) {
        return synthesize(
                text,
                SpeechParameters.builder()
                        .speakerReferenceAudioPath(speakerReferenceAudioPath)
                        .language(language)
                        .voice(voice)
                        .maxFrames(maxFrames)
                        .topK(topK)
                        .seed(seed)
                        .temperature(temperature)
                        .build());
    }

    /**
     * Synthesize speech with every option llama.cpp's own {@code /tts} route reads: the voice, the
     * sampling ({@code topK}, {@code topP}, {@code repeatPenalty}, {@code seed}, {@code temperature})
     * and the delivery ({@code speed}, {@code loudness}; llama.cpp b12431). The other overloads are
     * this one with their arguments and the defaults of {@link SpeechParameters}. The WAV is 16-bit at
     * the pipeline's sample rate and channel count: 24&nbsp;kHz mono for most pipelines, 44.1&nbsp;kHz
     * for ZONOS3 and MiniMax Music 3, 48&nbsp;kHz for YuE2 and VoxCPM2, and stereo for YuE2 and MiniMax
     * Music 3. A pipeline that samples its audio frames reads the temperature (Pocket TTS, LFM3-Audio,
     * ZONOS3, YuE2, MiniMax Music 3, VoxCPM2).
     *
     * <p>Refused as an {@link net.ladenthin.llama.exception.InvalidRequestException}: a speed other
     * than {@code 1} for a model that does not take one (all but ZONOS3, Kokoro and tiny-voca), a
     * loudness other than {@code 0} for one but ZONOS3, values out of range (a top-p outside {@code [0, 1]}, a repetition penalty or
     * speed {@code <= 0}, a loudness {@code > 0}), and the voice and speaker-reference cases the
     * other overloads describe.</p>
     *
     * @param text the text to speak
     * @param parameters the options of this synthesis
     * @return a 16-bit WAV byte stream at the pipeline's sample rate and channel count
     * @throws IllegalStateException if this instance is closed
     */
    public byte[] synthesize(String text, SpeechParameters parameters) {
        lifecycleLock.readLock().lock();
        try {
            requireOpen();
            return backend.synthesize(handle, text, parameters);
        } finally {
            lifecycleLock.readLock().unlock();
        }
    }

    /** Throws when {@link #close()} has freed the engine; called with the read lock held. */
    private void requireOpen() {
        if (handle == 0L) {
            throw new IllegalStateException("TextToSpeech is closed");
        }
    }

    @Override
    public void close() {
        lifecycleLock.writeLock().lock();
        try {
            if (handle != 0L) {
                backend.delete(handle);
                handle = 0L;
            }
        } finally {
            lifecycleLock.writeLock().unlock();
        }
    }

    private static native long loadNative(String modelPath, String mmprojPath, int gpuLayers, int threads);

    private static native byte[] synthesizeNative(
            long handle,
            String text,
            @Nullable String speakerReferenceAudioPath,
            @Nullable String language,
            @Nullable String voice,
            int maxFrames,
            int topK,
            int seed,
            float temperature,
            float topP,
            float repeatPenalty,
            float speed,
            float loudness,
            @Nullable String speakerReferenceText,
            float cfgScale,
            int flowSteps,
            boolean rawPrompt);

    private static native boolean supportsSpeakerReferenceNative(long handle);

    private static native String[] voicesNative(long handle);

    private static native void deleteNative(long handle);
}
