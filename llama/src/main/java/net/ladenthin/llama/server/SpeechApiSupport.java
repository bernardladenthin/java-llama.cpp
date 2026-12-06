// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.server;

import com.fasterxml.jackson.databind.JsonNode;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.Base64;
import org.jspecify.annotations.Nullable;

/**
 * The request and response shaping of OpenAI's speech route ({@code POST /v1/audio/speech}), with
 * the rules of llama.cpp's own route (b12238, {@code convert_speech_to_tts}): {@code input} is the
 * text, {@code voice} a name or {@code {"id": name}}, {@code response_format} {@code wav} (the
 * default here, where OpenAI's is {@code mp3}) or {@code pcm} (raw signed 16-bit little-endian mono
 * samples), {@code instructions} ignored, and every other field read as {@code /tts} reads it --
 * upstream converts the request into a {@code /tts} body and keeps all its fields, {@code speed}
 * included since b12431 (#32020; refused before for any value but {@code 1}). Pure: no HTTP, no model.
 */
final class SpeechApiSupport {

    /** {@code response_format} of a whole WAV file. */
    static final String FORMAT_WAV = "wav";

    /** {@code response_format} of the samples alone, without the WAV header. */
    static final String FORMAT_PCM = "pcm";

    /** {@code response_format} of {@code /tts} for signed 16-bit samples. */
    static final String FORMAT_PCM16 = "pcm16";

    /** One past the largest magnitude of a signed 16-bit sample. */
    private static final String FIELD_N_PREDICT = "n_predict";

    private static final float PCM16_SCALE = 32768.0f;

    /** The {@code Content-Type} of a WAV answer. */
    static final String CONTENT_TYPE_WAV = "audio/wav";

    /** The size of the header {@link net.ladenthin.llama.TextToSpeech} writes: RIFF, fmt, data. */
    static final int WAV_HEADER_BYTES = 44;

    /** Where a canonical WAV header carries its sample rate, as a little-endian 32-bit integer. */
    private static final int WAV_SAMPLE_RATE_OFFSET = 24;

    private static final int WAV_CHANNELS_OFFSET = 22;

    private SpeechApiSupport() {}

    /** What a request asked the audio to be answered as. */
    enum Format {
        /** A whole WAV file. */
        WAV,
        /** Signed 16-bit little-endian mono samples. */
        PCM16,
        /** 32-bit float little-endian mono samples. */
        PCM_FLOAT
    }

    /** One parsed speech request. */
    static final class Request {
        private final String input;
        private final @Nullable String voice;
        private final @Nullable String language;
        private final Format format;
        private final SpeechOptions options;

        Request(String input, @Nullable String voice, @Nullable String language, Format format, SpeechOptions options) {
            this.input = input;
            this.voice = voice;
            this.language = language;
            this.format = format;
            this.options = options;
        }

        String input() {
            return input;
        }

        @Nullable
        String voice() {
            return voice;
        }

        @Nullable
        String language() {
            return language;
        }

        Format format() {
            return format;
        }

        SpeechOptions options() {
            return options;
        }

        boolean pcm() {
            return format == Format.PCM16;
        }

        /**
         * The language to speak in: the request's, else the server's default.
         *
         * @param serverDefault the server's default language, or {@code null}
         * @return the language, or {@code null} for the model's own default
         */
        @Nullable
        String languageOr(@Nullable String serverDefault) {
            return language != null ? language : serverDefault;
        }

        /**
         * The voice to speak with: the request's, else the server's default -- which a speaker
         * reference in the request overrides, as in llama.cpp's server (b12283).
         *
         * @param serverDefault the server's default voice, or {@code null}
         * @return the voice, or {@code null} for the model's own default
         */
        @Nullable
        String voiceOr(@Nullable String serverDefault) {
            if (voice != null || options.getSpeakerReference() != null) {
                return voice;
            }
            return serverDefault;
        }
    }

    /**
     * Parse a speech request.
     *
     * @param request the request body
     * @return the parsed request
     * @throws IllegalArgumentException if the request is one this route does not serve
     */
    static Request parse(JsonNode request) {
        JsonNode input = request.path("input");
        if (!input.isTextual() || input.asText().isEmpty()) {
            throw new IllegalArgumentException("'input' must be a non-empty string");
        }
        String format = request.path("response_format").asText(FORMAT_WAV);
        if (!FORMAT_WAV.equals(format) && !FORMAT_PCM.equals(format)) {
            throw new IllegalArgumentException("Only 'wav' and 'pcm' response_format are supported for speech");
        }
        // "audio" asks for the answer as it becomes available; this server answers it in one piece,
        // which is the same bytes. "sse" is another protocol and refused, as upstream does.
        String streamFormat = request.path("stream_format").asText("");
        if (!streamFormat.isEmpty() && !"audio".equals(streamFormat)) {
            throw new IllegalArgumentException("Only 'audio' stream_format is supported for speech");
        }
        JsonNode voice = request.path("voice");
        String voiceName = voice.isObject() ? voice.path("id").asText("") : voice.asText("");
        String language = request.path("lang").asText("");
        return new Request(
                input.asText(),
                voiceName.isEmpty() ? null : voiceName,
                language.isEmpty() ? null : language,
                FORMAT_PCM.equals(format) ? Format.PCM16 : Format.WAV,
                parseOptions(request));
    }

    /**
     * Parse a request of llama.cpp's own speech route, {@code POST /tts}: {@code input} (or
     * {@code prompt}) is the text, {@code voice} and {@code lang} as the model names them,
     * {@code response_format} {@code wav}, {@code pcm} (32-bit float samples) or {@code pcm16},
     * {@code speaker_ref_b64} an audio file to clone the voice from and {@code speaker_ref_text} its
     * transcript (b12453, for a model that puts it into its prompt), {@code n_predict} (or
     * {@code max_tokens}) the frame cap, {@code top_k}, {@code top_p}, {@code repeat_penalty},
     * {@code seed} and {@code temperature} the sampling, {@code speed} and {@code loudness} the
     * delivery of a model that supports it (b12431), {@code cfg_scale} and {@code flow_steps} the
     * guidance and solver steps of a flow-matching model (b12459: YuE2, MiniMax Music 3, VoxCPM2),
     * {@code raw_prompt} the text as it is,
     * without the model's {@code "tts"} template (b12494); {@code stream} is refused, this server answers
     * the audio in one piece.
     *
     * @param request the request body
     * @return the parsed request
     * @throws IllegalArgumentException if the request is one this route does not serve
     */
    static Request parseTts(JsonNode request) {
        // upstream's alias "prompt" stands in for an absent input; neither is coerced from another type
        JsonNode text = request.path("input");
        if (text.isMissingNode() || text.isNull()) {
            text = request.path("prompt");
        }
        if (!text.isTextual() || text.asText().isEmpty()) {
            throw new IllegalArgumentException("\"input\" must be a non-empty string");
        }
        String input = text.asText();
        if (request.path("stream").asBoolean(false)) {
            throw new IllegalArgumentException("\"stream\" is not supported for /tts on this server");
        }
        String name = request.path("response_format").asText(FORMAT_WAV);
        final Format format;
        if (FORMAT_WAV.equals(name)) {
            format = Format.WAV;
        } else if (FORMAT_PCM.equals(name)) {
            format = Format.PCM_FLOAT;
        } else if (FORMAT_PCM16.equals(name)) {
            format = Format.PCM16;
        } else {
            throw new IllegalArgumentException("\"response_format\" must be \"wav\", \"pcm\" or \"pcm16\"");
        }
        String voice = request.path("voice").asText("");
        String language = request.path("lang").asText("");
        return new Request(
                input,
                voice.isEmpty() ? null : voice,
                language.isEmpty() ? null : language,
                format,
                parseOptions(request));
    }

    /** The /tts fields besides the text, voice, language and format, shared by both routes. */
    private static SpeechOptions parseOptions(JsonNode request) {
        byte[] reference = null;
        String encoded = request.path("speaker_ref_b64").asText("");
        if (!encoded.isEmpty()) {
            try {
                reference = Base64.getDecoder().decode(encoded);
            } catch (IllegalArgumentException e) {
                throw new IllegalArgumentException("\"speaker_ref_b64\" is not valid base64", e);
            }
        }
        // as upstream's make_tts_schema reads them: n_predict refused below -1 (set_hard_limits), top_k,
        // temperature and top_p clamped into their range (set_limits)
        JsonNode frames = request.path(request.hasNonNull(FIELD_N_PREDICT) ? FIELD_N_PREDICT : "max_tokens");
        Integer maxFrames = integerOrNull(frames, FIELD_N_PREDICT);
        if (maxFrames != null && maxFrames < -1) {
            throw new IllegalArgumentException("Field 'n_predict': must be -1 or more");
        }
        Integer topK = integerOrNull(request.path("top_k"), "top_k");
        Float temperature = floatOrNull(request.path("temperature"), "temperature");
        Float topP = floatOrNull(request.path("top_p"), "top_p");
        return new SpeechOptions(
                        reference,
                        maxFrames,
                        topK == null ? null : Math.max(0, topK),
                        seedOrNull(request.path("seed")),
                        temperature == null ? null : Math.max(0.0f, temperature),
                        topP == null ? null : Math.min(1.0f, Math.max(0.0f, topP)),
                        repeatPenaltyOrNull(request),
                        floatOrNull(request.path("speed"), "speed"),
                        floatOrNull(request.path("loudness"), "loudness"))
                .withSpeakerReferenceText(textOrNull(request.path("speaker_ref_text")))
                .withGenerationControl(
                        floatOrNull(request.path("cfg_scale"), "cfg_scale"),
                        integerOrNull(request.path("flow_steps"), "flow_steps"))
                .withRawPrompt(booleanOrFalse(request.path("raw_prompt"), "raw_prompt"));
    }

    /** A boolean field: absent or null is false, any other type the request's fault. */
    private static boolean booleanOrFalse(JsonNode node, String field) {
        if (node.isMissingNode() || node.isNull()) {
            return false;
        }
        if (!node.isBoolean()) {
            throw new IllegalArgumentException("Field '" + field + "': must be a boolean");
        }
        return node.asBoolean();
    }

    /** A string field as upstream reads it with {@code json_value}: absent or empty is unset. */
    private static @Nullable String textOrNull(JsonNode node) {
        String text = node.asText("");
        return text.isEmpty() ? null : text;
    }

    /**
     * The repetition penalty: {@code repeat_penalty}, or upstream's alias {@code repetition_penalty}
     * (b12903) when the first is absent or null.
     */
    private static @Nullable Float repeatPenaltyOrNull(JsonNode request) {
        String name = request.hasNonNull("repeat_penalty") ? "repeat_penalty" : "repetition_penalty";
        return floatOrNull(request.path(name), name);
    }

    /**
     * An absent or null field is unset; anything but a number is the request's fault. A number
     * given as a string is read as one, as upstream reads the fields of a multipart form.
     */
    private static @Nullable Float floatOrNull(JsonNode node, String name) {
        if (node.isMissingNode() || node.isNull()) {
            return null;
        }
        float value;
        if (node.isNumber()) {
            value = (float) node.asDouble();
        } else if (node.isTextual()) {
            try {
                value = Float.parseFloat(node.asText().trim());
            } catch (NumberFormatException e) {
                throw new IllegalArgumentException("Field '" + name + "': must be a number", e);
            }
        } else {
            throw new IllegalArgumentException("Field '" + name + "': must be a number");
        }
        if (Float.isNaN(value)) {
            throw new IllegalArgumentException("Field '" + name + "': must be a number");
        }
        return value;
    }

    /**
     * An absent or null field is unset; anything but an integer is the request's fault. An integer
     * given as a string is read as one, as {@link #floatOrNull} reads a number.
     */
    private static @Nullable Integer integerOrNull(JsonNode node, String name) {
        Long value = longOrNull(node, name);
        if (value == null) {
            return null;
        }
        if (value < Integer.MIN_VALUE || value > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("Field '" + name + "': must be an integer");
        }
        return value.intValue();
    }

    /**
     * The seed: upstream's is a {@code uint32_t}, so 4294967295 is the random seed as -1 is; the
     * engine takes the same 32 bits as a Java {@code int}.
     */
    private static @Nullable Integer seedOrNull(JsonNode node) {
        Long value = longOrNull(node, "seed");
        if (value == null) {
            return null;
        }
        if (value < -1 || value > 0xFFFFFFFFL) {
            throw new IllegalArgumentException("Field 'seed': must be between -1 and 4294967295, got " + value);
        }
        return (int) value.longValue();
    }

    private static @Nullable Long longOrNull(JsonNode node, String name) {
        if (node.isMissingNode() || node.isNull()) {
            return null;
        }
        if (node.isIntegralNumber() && node.canConvertToLong()) {
            return node.asLong();
        }
        if (node.isTextual()) {
            try {
                return Long.valueOf(node.asText().trim());
            } catch (NumberFormatException e) {
                throw new IllegalArgumentException("Field '" + name + "': must be an integer", e);
            }
        }
        throw new IllegalArgumentException("Field '" + name + "': must be an integer");
    }

    /**
     * The body a request's format asks for.
     *
     * @param wav the engine's WAV file
     * @param format the format the request named
     * @return the file itself, or its samples as that format has them
     */
    static byte[] body(byte[] wav, Format format) {
        switch (format) {
            case PCM16:
                return pcm(wav);
            case PCM_FLOAT:
                return pcmFloat(wav);
            default:
                return wav;
        }
    }

    /**
     * The {@code Content-Type} of {@link #body}.
     *
     * @param wav the engine's WAV file
     * @param format the format the request named
     * @return the content type, which for raw samples carries their rate and encoding
     */
    static String contentType(byte[] wav, Format format) {
        switch (format) {
            case PCM16:
                return pcmContentType(sampleRate(wav), channels(wav));
            case PCM_FLOAT:
                return pcmType(sampleRate(wav), channels(wav)) + ";encoding=float;bits=32";
            default:
                return CONTENT_TYPE_WAV;
        }
    }

    /**
     * The samples of a WAV file as 32-bit floats in [-1, 1), little-endian: what {@code /tts}
     * answers for {@code response_format: pcm}.
     *
     * @param wav a 16-bit WAV file with the canonical 44-byte header (stereo samples stay interleaved)
     * @return four bytes per sample
     */
    static byte[] pcmFloat(byte[] wav) {
        byte[] samples = pcm(wav);
        ByteBuffer in = ByteBuffer.wrap(samples).order(ByteOrder.LITTLE_ENDIAN);
        ByteBuffer out = ByteBuffer.allocate(samples.length / 2 * 4).order(ByteOrder.LITTLE_ENDIAN);
        while (in.remaining() >= 2) {
            out.putFloat(in.getShort() / PCM16_SCALE);
        }
        return out.array();
    }

    /**
     * The sample rate a WAV file declares.
     *
     * @param wav a WAV file with the canonical 44-byte header
     * @return its sample rate in Hz
     * @throws IllegalArgumentException if the bytes are no such file
     */
    static int sampleRate(byte[] wav) {
        if (wav.length < WAV_HEADER_BYTES || wav[0] != 'R' || wav[1] != 'I' || wav[2] != 'F' || wav[3] != 'F') {
            throw new IllegalArgumentException("the speech engine did not return a WAV file");
        }
        return (wav[WAV_SAMPLE_RATE_OFFSET] & 0xFF)
                | (wav[WAV_SAMPLE_RATE_OFFSET + 1] & 0xFF) << 8
                | (wav[WAV_SAMPLE_RATE_OFFSET + 2] & 0xFF) << 16
                | (wav[WAV_SAMPLE_RATE_OFFSET + 3] & 0xFF) << 24;
    }

    /**
     * The channel count a WAV file declares: 2 for a stereo model (YuE2, b12459), whose samples are
     * interleaved, 1 for every other.
     *
     * @param wav a WAV file with the canonical 44-byte header
     * @return its channel count
     * @throws IllegalArgumentException if the bytes are no such file
     */
    static int channels(byte[] wav) {
        sampleRate(wav); // validates the header
        return (wav[WAV_CHANNELS_OFFSET] & 0xFF) | (wav[WAV_CHANNELS_OFFSET + 1] & 0xFF) << 8;
    }

    /**
     * The samples of a WAV file without its header: what {@code response_format: pcm} answers.
     *
     * @param wav a WAV file with the canonical 44-byte header
     * @return the signed 16-bit little-endian samples
     */
    static byte[] pcm(byte[] wav) {
        sampleRate(wav); // validates the header
        return Arrays.copyOfRange(wav, WAV_HEADER_BYTES, wav.length);
    }

    /**
     * The {@code Content-Type} of a {@code pcm} answer, which carries what the missing header would
     * have said, as upstream's does: the rate, and the channel count for more than one channel
     * (b12459), whose samples are interleaved.
     *
     * @param sampleRate the sample rate in Hz
     * @param channels the channel count
     * @return the content type
     */
    static String pcmContentType(int sampleRate, int channels) {
        return pcmType(sampleRate, channels) + ";encoding=signed-int;bits=16";
    }

    /** {@code audio/pcm} with the rate and, for more than one channel, the channel count. */
    private static String pcmType(int sampleRate, int channels) {
        return "audio/pcm;rate=" + sampleRate + (channels > 1 ? ";channels=" + channels : "");
    }
}
