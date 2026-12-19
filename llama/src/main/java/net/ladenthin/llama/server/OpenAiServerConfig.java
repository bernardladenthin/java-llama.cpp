// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.server;

import lombok.EqualsAndHashCode;
import org.jspecify.annotations.Nullable;

/**
 * Immutable configuration for {@link OpenAiCompatServer}.
 *
 * <p>Sensible localhost defaults are provided; build instances with {@link #builder()}. The API key is
 * deliberately excluded from {@link #toString()} so it is never written to logs (but it <em>is</em> part
 * of {@link #equals(Object)}/{@link #hashCode()}, which are never logged).
 */
@EqualsAndHashCode
public final class OpenAiServerConfig {

    /** Default bind address: loopback only, so the endpoint is not exposed off-host. */
    public static final String DEFAULT_HOST = "127.0.0.1";

    /**
     * Default TCP port: llama.cpp's own (9931 since b11521, upstream #30159), so that both servers of
     * this library -- this one and {@link NativeServer} -- listen on the same port unless told otherwise.
     */
    public static final int DEFAULT_PORT = 9931;

    /** Default advertised model id (the {@code id} echoed by {@code GET /v1/models}). */
    public static final String DEFAULT_MODEL_ID = "local-model";

    /** Default advertised maximum input tokens. */
    public static final int DEFAULT_MAX_INPUT_TOKENS = 8192;

    /** Default advertised maximum output tokens. */
    public static final int DEFAULT_MAX_OUTPUT_TOKENS = 2048;

    /** Default Server-Sent-Events heartbeat interval, in milliseconds. */
    public static final long DEFAULT_HEARTBEAT_MILLIS = 15_000L;

    /**
     * Default time one write of a streamed response may take, in milliseconds (one minute): a client that
     * stops reading fills the socket's buffers, and its stream ends once a write has waited this long.
     */
    public static final long DEFAULT_WRITE_TIMEOUT_MILLIS = 60_000L;

    /**
     * Default time the body of a request may take to arrive, in milliseconds (one minute): a client that
     * stops sending it is disconnected once this has passed.
     */
    public static final long DEFAULT_READ_TIMEOUT_MILLIS = 60_000L;

    /**
     * Default {@code Access-Control-Allow-Origin} value: {@code "*"}. Browser- and webview-based clients
     * send a CORS preflight and require this header; {@code "*"} is the pragmatic default for a server
     * that binds loopback and authenticates with a bearer token (not cookies).
     */
    public static final String DEFAULT_CORS_ALLOW_ORIGIN = "*";

    /** Default maximum accepted request-body size, in bytes (16 MiB). */
    public static final int DEFAULT_MAX_REQUEST_BODY_BYTES = 16 * 1024 * 1024;

    private final String host;
    private final int port;
    private final @Nullable String apiKey;
    private final String modelId;
    private final int maxInputTokens;
    private final int maxOutputTokens;
    private final long heartbeatMillis;
    private final long writeTimeoutMillis;
    private final long readTimeoutMillis;
    private final String corsAllowOrigin;
    private final boolean supportsVision;
    private final boolean supportsVideo;
    private final int maxRequestBodyBytes;
    private final String modelFtype;
    private final int totalSlots;
    private final @Nullable String speechLanguage;
    private final @Nullable String speechVoice;

    private OpenAiServerConfig(Builder builder) {
        this.host = builder.host;
        this.port = builder.port;
        this.apiKey = builder.apiKey;
        this.modelId = builder.modelId;
        this.maxInputTokens = builder.maxInputTokens;
        this.maxOutputTokens = builder.maxOutputTokens;
        this.heartbeatMillis = builder.heartbeatMillis;
        this.writeTimeoutMillis = builder.writeTimeoutMillis;
        this.readTimeoutMillis = builder.readTimeoutMillis;
        this.corsAllowOrigin = builder.corsAllowOrigin;
        this.supportsVision = builder.supportsVision;
        this.supportsVideo = builder.supportsVideo;
        this.maxRequestBodyBytes = builder.maxRequestBodyBytes;
        this.modelFtype = builder.modelFtype;
        this.totalSlots = builder.totalSlots;
        this.speechLanguage = builder.speechLanguage;
        this.speechVoice = builder.speechVoice;
    }

    /**
     * Returns a new builder seeded with the localhost defaults.
     *
     * @return a fresh {@link Builder}
     */
    public static Builder builder() {
        return new Builder();
    }

    /**
     * The bind address (loopback by default).
     *
     * @return the host the server binds to
     */
    public String getHost() {
        return host;
    }

    /**
     * The TCP port.
     *
     * @return the port the server listens on
     */
    public int getPort() {
        return port;
    }

    /**
     * The optional bearer API key. When {@code null}, no {@code Authorization} header is required.
     *
     * @return the configured API key, or {@code null} when authentication is disabled
     */
    public @Nullable String getApiKey() {
        return apiKey;
    }

    /**
     * The advertised model id.
     *
     * <p>This is what {@code GET /v1/models} (and the Ollama {@code /api/tags} / {@code /api/show})
     * reports, and the default {@code model} for a request that names none. It does <b>not</b> reach
     * the {@code model} field of an answer: that comes from llama.cpp, which takes the first
     * {@code --alias} and falls back to the model path for a local file. For the two to agree, the
     * model has to be loaded with {@link net.ladenthin.llama.parameters.ModelParameters#setAlias(String)}
     * set to the same name — which {@link OpenAiServerCli} does for you, and an embedding caller that
     * loads its own {@code LlamaModel} has to do itself.
     *
     * @return the model id reported by {@code GET /v1/models}
     */
    public String getModelId() {
        return modelId;
    }

    /**
     * The advertised maximum input-token budget.
     *
     * @return the advertised max input tokens
     */
    public int getMaxInputTokens() {
        return maxInputTokens;
    }

    /**
     * The advertised maximum output-token budget.
     *
     * @return the advertised max output tokens
     */
    public int getMaxOutputTokens() {
        return maxOutputTokens;
    }

    /**
     * The Server-Sent-Events heartbeat interval.
     *
     * @return the heartbeat interval in milliseconds
     */
    public long getHeartbeatMillis() {
        return heartbeatMillis;
    }

    /**
     * How long one write of a streamed response may take before the stream ends: a client that stopped
     * reading leaves the write waiting for room in the socket's buffers.
     *
     * @return the write timeout in milliseconds
     */
    public long getWriteTimeoutMillis() {
        return writeTimeoutMillis;
    }

    /**
     * How long the body of a request may take to arrive before the connection is closed.
     *
     * @return the read timeout in milliseconds
     */
    public long getReadTimeoutMillis() {
        return readTimeoutMillis;
    }

    /**
     * The origins browser pages may call the server from: {@code "*"}, {@code "localhost"} or a
     * comma-separated list. See {@link Builder#corsAllowOrigin(String)} for what a value other than
     * {@code "*"} refuses.
     *
     * @return the allowed CORS origin
     */
    public String getCorsAllowOrigin() {
        return corsAllowOrigin;
    }

    /**
     * Maximum accepted request-body size, in bytes. Bodies larger than this are rejected with HTTP 413.
     *
     * @return the request-body cap in bytes
     */
    public int getMaxRequestBodyBytes() {
        return maxRequestBodyBytes;
    }

    /**
     * Whether the served model supports image input (a multimodal projector was configured). Advertised
     * to clients that gate on a vision capability (e.g. Copilot's Ollama provider via {@code /api/show}).
     *
     * @return {@code true} if vision/image input is available
     */
    public boolean isSupportsVision() {
        return supportsVision;
    }

    /**
     * Whether the served model takes video input (see
     * {@link net.ladenthin.llama.value.ModelMeta#supportsVideo()}). Advertised as
     * {@code modalities.video} of {@code GET /props}; a chat request carries a video as an
     * {@code input_video} or {@code video_url} content part, which is forwarded to the model as it is.
     *
     * @return {@code true} if video input is available
     */
    public boolean isSupportsVideo() {
        return supportsVideo;
    }

    /**
     * The served model's file type (quantization) as a human-readable string, e.g. {@code "Q8_0"}
     * or {@code "Q4_K - Medium"}, advertised in the {@code GET /v1/models} {@code data[].ftype} field
     * (matching the upstream llama.cpp server). Empty when unknown.
     *
     * @return the quantization file-type label, or {@code ""} if unknown
     */
    public String getModelFtype() {
        return modelFtype;
    }

    /**
     * The number of inference slots of the served model, advertised in {@code GET /props}
     * ({@code total_slots}) as upstream's server does ({@code n_parallel}).
     *
     * @return the slot count, at least {@code 1}
     */
    public int getTotalSlots() {
        return totalSlots;
    }

    /**
     * The language the speech routes speak in when a request names none, as llama.cpp's
     * {@code --tts-lang} (b12283).
     *
     * @return the default language, or {@code null} for the model's own default
     */
    public @Nullable String getSpeechLanguage() {
        return speechLanguage;
    }

    /**
     * The voice the speech routes speak with when a request names none and carries no speaker
     * reference, as llama.cpp's {@code --tts-voice} (b12283).
     *
     * @return the default voice, or {@code null} for the model's own default
     */
    public @Nullable String getSpeechVoice() {
        return speechVoice;
    }

    /**
     * Whether bearer-token authentication is enabled (an API key is configured).
     *
     * @return {@code true} if requests must present a matching bearer token
     */
    public boolean isAuthenticationEnabled() {
        return apiKey != null && !apiKey.isEmpty();
    }

    /**
     * Renders the configuration without exposing the API key.
     *
     * @return a log-safe description of this configuration
     */
    @Override
    public String toString() {
        return "OpenAiServerConfig{host="
                + host
                + ", port="
                + port
                + ", authEnabled="
                + isAuthenticationEnabled()
                + ", modelId="
                + modelId
                + ", maxInputTokens="
                + maxInputTokens
                + ", maxOutputTokens="
                + maxOutputTokens
                + ", heartbeatMillis="
                + heartbeatMillis
                + ", writeTimeoutMillis="
                + writeTimeoutMillis
                + ", readTimeoutMillis="
                + readTimeoutMillis
                + ", corsAllowOrigin="
                + corsAllowOrigin
                + '}';
    }

    /** Mutable builder for {@link OpenAiServerConfig}; not thread-safe. */
    public static final class Builder {

        private String host = DEFAULT_HOST;
        private int port = DEFAULT_PORT;
        private @Nullable String apiKey;
        private String modelId = DEFAULT_MODEL_ID;
        private int maxInputTokens = DEFAULT_MAX_INPUT_TOKENS;
        private int maxOutputTokens = DEFAULT_MAX_OUTPUT_TOKENS;
        private long heartbeatMillis = DEFAULT_HEARTBEAT_MILLIS;
        private long writeTimeoutMillis = DEFAULT_WRITE_TIMEOUT_MILLIS;
        private long readTimeoutMillis = DEFAULT_READ_TIMEOUT_MILLIS;
        private String corsAllowOrigin = DEFAULT_CORS_ALLOW_ORIGIN;
        private boolean supportsVision;
        private boolean supportsVideo;
        private int maxRequestBodyBytes = DEFAULT_MAX_REQUEST_BODY_BYTES;
        private String modelFtype = "";
        private int totalSlots = 1;
        private @Nullable String speechLanguage;
        private @Nullable String speechVoice;

        private Builder() {}

        /**
         * Sets the bind address.
         *
         * @param host the host to bind (e.g. {@code "127.0.0.1"})
         * @return this builder
         */
        public Builder host(String host) {
            this.host = host;
            return this;
        }

        /**
         * Sets the TCP port.
         *
         * @param port the port to listen on
         * @return this builder
         */
        public Builder port(int port) {
            this.port = port;
            return this;
        }

        /**
         * Sets the optional bearer API key. Pass {@code null} (the default) to disable authentication.
         *
         * @param apiKey the required bearer token, or {@code null} for no authentication
         * @return this builder
         */
        public Builder apiKey(@Nullable String apiKey) {
            this.apiKey = apiKey;
            return this;
        }

        /**
         * Sets the advertised model id.
         *
         * @param modelId the model id to advertise
         * @return this builder
         */
        public Builder modelId(String modelId) {
            this.modelId = modelId;
            return this;
        }

        /**
         * Sets the advertised maximum input tokens.
         *
         * @param maxInputTokens the advertised max input tokens
         * @return this builder
         */
        public Builder maxInputTokens(int maxInputTokens) {
            this.maxInputTokens = maxInputTokens;
            return this;
        }

        /**
         * Sets the advertised maximum output tokens.
         *
         * @param maxOutputTokens the advertised max output tokens
         * @return this builder
         */
        public Builder maxOutputTokens(int maxOutputTokens) {
            this.maxOutputTokens = maxOutputTokens;
            return this;
        }

        /**
         * Sets the Server-Sent-Events heartbeat interval.
         *
         * @param heartbeatMillis the heartbeat interval in milliseconds; must be positive
         * @return this builder
         * @throws IllegalArgumentException if {@code heartbeatMillis} is not positive
         */
        public Builder heartbeatMillis(long heartbeatMillis) {
            // the interval is a scheduleAtFixedRate period; a non-positive one would make every
            // streaming request fail with an IllegalArgumentException reported as the client's error
            if (heartbeatMillis <= 0L) {
                throw new IllegalArgumentException("heartbeatMillis must be positive, was " + heartbeatMillis);
            }
            this.heartbeatMillis = heartbeatMillis;
            return this;
        }

        /**
         * Sets how long one write of a streamed response may take before the stream ends. A client that
         * stops reading -- a stalled connection, a reader that went to sleep -- leaves the write waiting
         * for room in the socket's buffers; the generation then stops as for a client that went away.
         *
         * @param writeTimeoutMillis the write timeout in milliseconds; must be positive
         * @return this builder
         * @throws IllegalArgumentException if {@code writeTimeoutMillis} is not positive
         */
        public Builder writeTimeoutMillis(long writeTimeoutMillis) {
            if (writeTimeoutMillis <= 0L) {
                throw new IllegalArgumentException("writeTimeoutMillis must be positive, was " + writeTimeoutMillis);
            }
            this.writeTimeoutMillis = writeTimeoutMillis;
            return this;
        }

        /**
         * Sets how long the body of a request may take to arrive. A client that sends its headers and then
         * stops -- slowly or for good -- held a request thread for as long as it kept the connection open;
         * the connection is closed once this has passed.
         *
         * @param readTimeoutMillis the read timeout in milliseconds; must be positive
         * @return this builder
         * @throws IllegalArgumentException if {@code readTimeoutMillis} is not positive
         */
        public Builder readTimeoutMillis(long readTimeoutMillis) {
            if (readTimeoutMillis <= 0L) {
                throw new IllegalArgumentException("readTimeoutMillis must be positive, was " + readTimeoutMillis);
            }
            this.readTimeoutMillis = readTimeoutMillis;
            return this;
        }

        /**
         * Sets the origins browser pages may call the server from (CORS).
         *
         * <p>{@code "*"} (the default) serves every origin and checks nothing. Any other value also
         * <em>refuses</em> a request from somewhere else with {@code 403}, by the rules of llama.cpp's
         * {@code --cors-origins}: a foreign {@code Origin} or {@code Sec-Fetch-Site}, and on a loopback
         * connection a {@code Host} that names neither loopback nor the host of an allowed origin (DNS
         * rebinding). A client that is no browser sends none of these headers and is served as before.
         *
         * @param corsAllowOrigin {@code "*"}, {@code "localhost"} (this machine's clients, and of a browser's
         *     origins the server's own only: another port of the machine is refused) or a comma-separated
         *     list of origins ({@code scheme://host[:port]})
         * @return this builder
         */
        public Builder corsAllowOrigin(String corsAllowOrigin) {
            this.corsAllowOrigin = corsAllowOrigin;
            return this;
        }

        /**
         * Sets whether the served model supports image input (a multimodal projector is configured).
         *
         * @param supportsVision {@code true} if vision/image input is available
         * @return this builder
         */
        public Builder supportsVision(boolean supportsVision) {
            this.supportsVision = supportsVision;
            return this;
        }

        /**
         * Sets whether the served model takes video input (a vision projector, on a build that
         * decodes video).
         *
         * @param supportsVideo {@code true} if video input is available
         * @return this builder
         */
        public Builder supportsVideo(boolean supportsVideo) {
            this.supportsVideo = supportsVideo;
            return this;
        }

        /**
         * Sets the served model's file type (quantization) label to advertise in {@code /v1/models}.
         *
         * @param modelFtype the quantization file-type label (e.g. {@code "Q4_K - Medium"}); {@code null}
         *     is treated as empty (unknown)
         * @return this builder
         */
        public Builder modelFtype(@Nullable String modelFtype) {
            this.modelFtype = modelFtype == null ? "" : modelFtype;
            return this;
        }

        /**
         * Sets the language the speech routes speak in when a request names none.
         *
         * @param speechLanguage the language as the model names it, or {@code null} for its default
         * @return this builder
         */
        public Builder speechLanguage(@Nullable String speechLanguage) {
            this.speechLanguage = speechLanguage;
            return this;
        }

        /**
         * Sets the voice the speech routes speak with when a request names none and carries no
         * speaker reference.
         *
         * @param speechVoice one of the model's predefined voices, or {@code null} for its default
         * @return this builder
         */
        public Builder speechVoice(@Nullable String speechVoice) {
            this.speechVoice = speechVoice;
            return this;
        }

        /**
         * Sets the number of inference slots of the served model, advertised in {@code GET /props}.
         *
         * @param totalSlots the slot count, at least {@code 1}
         * @return this builder
         * @throws IllegalArgumentException if {@code totalSlots} is less than {@code 1}
         */
        public Builder totalSlots(int totalSlots) {
            if (totalSlots < 1) {
                throw new IllegalArgumentException("totalSlots must be at least 1 but was " + totalSlots);
            }
            this.totalSlots = totalSlots;
            return this;
        }

        /**
         * Sets the maximum accepted request-body size in bytes. Bodies larger than this are rejected
         * with HTTP 413 before being buffered.
         *
         * @param maxRequestBodyBytes the request-body cap in bytes
         * @return this builder
         */
        public Builder maxRequestBodyBytes(int maxRequestBodyBytes) {
            this.maxRequestBodyBytes = maxRequestBodyBytes;
            return this;
        }

        /**
         * Builds the immutable configuration.
         *
         * @return a new {@link OpenAiServerConfig}
         */
        public OpenAiServerConfig build() {
            return new OpenAiServerConfig(this);
        }
    }
}
