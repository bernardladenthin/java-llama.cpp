// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.server;

import com.fasterxml.jackson.core.JsonFactory;
import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.core.StreamReadConstraints;
import com.fasterxml.jackson.core.exc.StreamConstraintsException;
import com.fasterxml.jackson.databind.DeserializationFeature;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.ObjectReader;
import com.fasterxml.jackson.databind.node.ObjectNode;
import com.sun.net.httpserver.Filter;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpHandler;
import com.sun.net.httpserver.HttpServer;
import java.io.ByteArrayOutputStream;
import java.io.FilterInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.ScheduledFuture;
import java.util.concurrent.ThreadFactory;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Function;
import java.util.function.Supplier;
import java.util.function.UnaryOperator;
import net.ladenthin.llama.LlamaModel;
import net.ladenthin.llama.TextToSpeech;
import net.ladenthin.llama.callback.CancellationToken;
import net.ladenthin.llama.exception.InvalidRequestException;
import net.ladenthin.llama.json.ToolCallDeltaAccumulator;
import net.ladenthin.llama.value.SlotMetrics;
import org.jspecify.annotations.Nullable;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * An OpenAI-compatible HTTP endpoint over a loaded {@link LlamaModel}, built only on the JDK's
 * {@code com.sun.net.httpserver.HttpServer} (no new runtime dependency). It is both embeddable and
 * runnable from the command line ({@link ServerLauncher} with {@code --jllama-openai-compat}, or its
 * own {@code main}).
 *
 * <p>Routes:
 * <ul>
 *   <li>{@code POST /v1/chat/completions} — streaming (Server-Sent Events) and non-streaming chat
 *       completions, forwarded faithfully (messages/tools verbatim; streamed {@code delta.tool_calls}
 *       preserved).</li>
 *   <li>{@code POST /v1/completions} — text completion, the body forwarded to llama.cpp verbatim:
 *       streaming (Server-Sent Events, upstream's own {@code text_completion} chunks with {@code usage}
 *       on the last) when {@code stream:true} and non-streaming otherwise.</li>
 *   <li>{@code POST /v1/embeddings} — embeddings (requires the model to be loaded in embedding
 *       mode); {@code POST /embedding} answers in llama.cpp's own shape and takes {@code pool_groups}.</li>
 *   <li>{@code POST /v1/messages/count_tokens}, {@code POST /v1/responses/input_tokens} and
 *       {@code POST /v1/chat/completions/input_tokens} — the prompt tokens of the request of the route
 *       before them, counted without generating ({@link OpenAiBackend#countTokens}).</li>
 *   <li>{@code GET /v1/models} — advertises the single configured model.</li>
 *   <li>{@code GET /metrics} — server and per-slot token/cache counters as JSON.</li>
 *   <li>{@code GET /slots} — the per-slot metrics array as JSON.</li>
 *   <li>{@code GET /health} — liveness probe returning {@code {"status":"ok"}} (no authentication).</li>
 * </ul>
 *
 * <p>During streaming, the server emits SSE comment heartbeats on a timer so a long prompt prefill on
 * CPU does not trip a client's stream-inactivity timeout before the first token. It binds to loopback by
 * default and can require a bearer API key. The endpoint is a pass-through: tools are provided and
 * executed by the client, not here.
 *
 * <p>Typical use:
 * <pre>{@code
 * try (LlamaModel model = new LlamaModel(new ModelParameters().setModel("models/model.gguf"));
 *      OpenAiCompatServer server = new OpenAiCompatServer(
 *              model, OpenAiServerConfig.builder().port(9931).modelId("local").build()).start()) {
 *     Thread.currentThread().join();
 * }
 * }</pre>
 */
public final class OpenAiCompatServer implements AutoCloseable {

    private static final Logger LOG = LoggerFactory.getLogger(OpenAiCompatServer.class);
    private static final ObjectMapper OBJECT_MAPPER = new ObjectMapper();

    /**
     * The most JSON tokens a request body may hold (an empty object is two). The size limit counts bytes:
     * 15 MB of empty objects was a Jackson tree of about 500 MB. A base64 image is one token, a chat with
     * long tool histories some thousands, a prompt given as token ids one per id.
     */
    static final long MAX_REQUEST_JSON_TOKENS = 2_000_000L;

    /** Reads a request body, refusing data after its JSON value and more than MAX_REQUEST_JSON_TOKENS tokens. */
    private static final ObjectReader BODY_READER = new ObjectMapper(JsonFactory.builder()
                    .streamReadConstraints(StreamReadConstraints.builder()
                            .maxTokenCount(MAX_REQUEST_JSON_TOKENS)
                            .build())
                    .build())
            .reader()
            .with(DeserializationFeature.FAIL_ON_TRAILING_TOKENS);

    /** The chat-completions route. */
    public static final String PATH_CHAT_COMPLETIONS = "/v1/chat/completions";

    /** The text-completions route. */
    public static final String PATH_COMPLETIONS = "/v1/completions";

    /** llama.cpp's own embeddings route, which answers its raw result array. */
    public static final String PATH_EMBEDDING = "/embedding";

    /** The embeddings route. */
    public static final String PATH_EMBEDDINGS = "/v1/embeddings";

    /** The rerank route (requires the model loaded in reranking mode). */
    public static final String PATH_RERANK = "/v1/rerank";

    /** The Anthropic Messages API route. */
    public static final String PATH_MESSAGES = "/v1/messages";

    /** The OpenAI Responses API route. */
    public static final String PATH_RESPONSES = "/v1/responses";

    /**
     * The fill-in-the-middle (autocomplete) route. Deliberately the llama.cpp-native bare path (no
     * {@code /v1}) so ghost-text clients such as llama.vscode and Tabby reach it unchanged.
     */
    public static final String PATH_INFILL = "/infill";

    /** OpenAI's speech route: text to audio, served when the server was given a speech engine. */
    public static final String PATH_AUDIO_SPEECH = "/v1/audio/speech";

    /** llama.cpp's own speech route, with its sampling fields and a speaker reference. */
    public static final String PATH_TTS = "/tts";

    /** OpenAI's (and llama.cpp's) transcription route: a multipart form with the clip as {@code file}. */
    public static final String PATH_AUDIO_TRANSCRIPTIONS = "/v1/audio/transcriptions";

    /** Anthropic's token count of a {@code /v1/messages} request, without generating. */
    public static final String PATH_MESSAGES_COUNT_TOKENS = "/v1/messages/count_tokens";

    /** The token count of a {@code /v1/responses} request, without generating (upstream's route). */
    public static final String PATH_RESPONSES_INPUT_TOKENS = "/v1/responses/input_tokens";

    /** The token count of a {@code /v1/chat/completions} request, without generating (upstream's route). */
    public static final String PATH_CHAT_COMPLETIONS_INPUT_TOKENS = "/v1/chat/completions/input_tokens";

    /** The model-list route. */
    public static final String PATH_MODELS = "/v1/models";

    /** The liveness-probe route. */
    public static final String PATH_HEALTH = "/health";

    /** The llama.cpp-native server-properties route (context length + modalities). */
    public static final String PATH_PROPS = "/props";

    /** llama.cpp server metrics as JSON, including per-slot token/cache counters. */
    public static final String PATH_METRICS = "/metrics";

    /** llama.cpp slot state array as JSON. */
    public static final String PATH_SLOTS = "/slots";

    /** Ollama-native discovery route (version). */
    public static final String PATH_OLLAMA_VERSION = "/api/version";

    /** Ollama-native discovery route (model list). */
    public static final String PATH_OLLAMA_TAGS = "/api/tags";

    /** Ollama-native discovery route (model capabilities). */
    public static final String PATH_OLLAMA_SHOW = "/api/show";

    /** Ollama-native chat route. */
    public static final String PATH_OLLAMA_CHAT = "/api/chat";

    /** Ollama-native generate route (prompt completion / fill-in-the-middle). */
    public static final String PATH_OLLAMA_GENERATE = "/api/generate";

    private static final String HEADER_CONTENT_TYPE = "Content-Type";
    private static final String CONTENT_TYPE_NDJSON = "application/x-ndjson";

    private static final int HTTP_OK = 200;
    private static final int HTTP_BAD_REQUEST = 400;
    private static final int HTTP_UNAUTHORIZED = 401;
    private static final int HTTP_FORBIDDEN = 403;
    private static final int HTTP_NOT_FOUND = 404;
    private static final int HTTP_METHOD_NOT_ALLOWED = 405;
    private static final int HTTP_SERVER_ERROR = 500;
    private static final int HTTP_NOT_IMPLEMENTED = 501;
    private static final int HTTP_PAYLOAD_TOO_LARGE = 413;

    private static final String CONTENT_TYPE_JSON = "application/json; charset=utf-8";
    private static final String CONTENT_TYPE_SSE = "text/event-stream; charset=utf-8";
    private static final String BEARER_PREFIX = "Bearer ";

    /** Header the Anthropic Messages API authenticates with. */
    private static final String API_KEY_HEADER = "x-api-key";

    /** Headers a preflight allows when the browser names none: the ones the routes read. */
    private static final String DEFAULT_CORS_ALLOW_HEADERS =
            "Content-Type, Authorization, x-api-key, anthropic-version";

    private static final String ERROR_TYPE_REQUEST = "invalid_request_error";

    /** The message of a {@code 405} answer to a route that takes {@code POST} only. */
    private static final String ONLY_POST = "Only POST is supported";

    private static final String ERROR_TYPE_SERVER = "server_error";
    private static final String ERROR_TYPE_PERMISSION = "permission_error";
    /** Upstream's type of a request without a valid API key ({@code ERROR_TYPE_AUTHENTICATION}). */
    private static final String ERROR_TYPE_AUTHENTICATION = "authentication_error";
    /** upstream's error type for a capability the server lacks (HTTP 501). */
    private static final String ERROR_TYPE_NOT_SUPPORTED = "not_supported_error";
    /** Anthropic's error type for a request that is the client's fault (HTTP 400). */
    private static final String ANTHROPIC_ERROR_REQUEST = "invalid_request_error";
    /** Anthropic's error type for an unexpected server-side failure (HTTP 500). */
    private static final String ANTHROPIC_ERROR_SERVER = "api_error";

    private static final String HEALTH_BODY = "{\"status\":\"ok\"}";

    private final OpenAiServerConfig config;
    private final OpenAiBackend backend;

    /** The speech engine behind {@link #PATH_AUDIO_SPEECH}, or {@code null} for a server without one. */
    private final @Nullable SpeechBackend speech;

    private final HttpServer http;
    private final Filter corsFilter;
    private final ExecutorService requestExecutor;
    private final ScheduledExecutorService heartbeatExecutor;

    /**
     * Create a server backed by a loaded model.
     *
     * @param model the model to serve completions from (owned by the caller; not closed by the server)
     * @param config the server configuration
     * @throws IOException if the listening socket cannot be bound
     */
    public OpenAiCompatServer(LlamaModel model, OpenAiServerConfig config) throws IOException {
        this(new LlamaModelBackend(model, new OpenAiRequestMapper()), config);
    }

    /**
     * Create a server backed by an arbitrary {@link OpenAiBackend}. Used by tests — this module's and
     * sibling modules' (see {@code llama-atmosphere-agent}) — to drive the full HTTP surface without a
     * native library or model.
     *
     * @param backend the inference engine seam
     * @param config the server configuration
     * @throws IOException if the listening socket cannot be bound
     */
    public OpenAiCompatServer(OpenAiBackend backend, OpenAiServerConfig config) throws IOException {
        this(backend, config, (SpeechBackend) null);
    }

    /**
     * Create a server backed by a loaded model that also speaks: {@code POST /v1/audio/speech}
     * (OpenAI's speech route, as llama.cpp's own server answers it) is served by {@code speech}.
     * One synthesis runs at a time, like the engine itself.
     *
     * @param model the model to serve completions from (owned by the caller; not closed by the server)
     * @param config the server configuration
     * @param speech the text-to-speech engine (owned by the caller; not closed by the server)
     * @throws IOException if the listening socket cannot be bound
     */
    public OpenAiCompatServer(LlamaModel model, OpenAiServerConfig config, TextToSpeech speech) throws IOException {
        this(new LlamaModelBackend(model, new OpenAiRequestMapper()), config, new TextToSpeechBackend(speech));
    }

    /**
     * Create a server backed by an arbitrary {@link OpenAiBackend} and, optionally, a
     * {@link SpeechBackend}. Without one the speech route answers {@code 501}.
     *
     * @param backend the inference engine seam
     * @param config the server configuration
     * @param speech the speech engine seam, or {@code null} for none
     * @throws IOException if the listening socket cannot be bound
     */
    public OpenAiCompatServer(OpenAiBackend backend, OpenAiServerConfig config, @Nullable SpeechBackend speech)
            throws IOException {
        this.config = config;
        this.backend = backend;
        this.speech = speech;
        this.requestExecutor = Executors.newCachedThreadPool(namedFactory("jllama-openai-http"));
        // Sized for concurrency: a heartbeat write blocks on a slow/stalled client, so a single
        // shared thread would let one such client starve every other stream's keep-alives. Bound
        // the impact to roughly one stalled client per thread.
        this.heartbeatExecutor = Executors.newScheduledThreadPool(
                Math.max(2, Runtime.getRuntime().availableProcessors()), namedFactory("jllama-openai-hb"));
        this.http = HttpServer.create(new InetSocketAddress(config.getHost(), config.getPort()), 0);
        this.corsFilter = buildCorsFilter(config.getCorsAllowOrigin());
        register("/", this::handleNotFound);
        register(PATH_HEALTH, this::handleHealth);
        register(PATH_PROPS, this::handleProps);
        register(PATH_METRICS, this::handleMetrics);
        register(PATH_SLOTS, this::handleSlots);
        // Each route is registered under its canonical path and a bare alias (clients disagree on
        // whether to include the /v1 prefix), so both forms resolve to the same handler.
        register(PATH_MODELS, this::handleModels);
        register("/models", this::handleModels);
        register(PATH_CHAT_COMPLETIONS, this::handleChatCompletions);
        register("/chat/completions", this::handleChatCompletions);
        register(PATH_COMPLETIONS, this::handleCompletions);
        register("/completions", this::handleCompletions);
        register(PATH_EMBEDDINGS, this::handleEmbeddings);
        register("/embeddings", this::handleEmbeddings);
        register(PATH_EMBEDDING, this::handleNativeEmbedding);
        register(PATH_RERANK, this::handleRerank);
        register("/rerank", this::handleRerank);
        register("/reranking", this::handleRerank);
        register("/v1/reranking", this::handleRerank);
        register(PATH_INFILL, this::handleInfill);
        register("/v1/infill", this::handleInfill);
        register(PATH_AUDIO_SPEECH, exchange -> handleSpeech(exchange, SpeechApiSupport::parse));
        register("/audio/speech", exchange -> handleSpeech(exchange, SpeechApiSupport::parse));
        register(PATH_TTS, exchange -> handleSpeech(exchange, SpeechApiSupport::parseTts));
        register(PATH_AUDIO_TRANSCRIPTIONS, this::handleTranscriptions);
        register("/audio/transcriptions", this::handleTranscriptions);
        register(PATH_MESSAGES, this::handleAnthropicMessages);
        register("/messages", this::handleAnthropicMessages);
        register(PATH_RESPONSES, this::handleResponses);
        register("/responses", this::handleResponses);
        // upstream's token counts: the request of the route above, counted without generating
        register(PATH_MESSAGES_COUNT_TOKENS, this::handleAnthropicCountTokens);
        register("/messages/count_tokens", this::handleAnthropicCountTokens);
        register(PATH_RESPONSES_INPUT_TOKENS, this::handleResponsesInputTokens);
        register("/responses/input_tokens", this::handleResponsesInputTokens);
        register(PATH_CHAT_COMPLETIONS_INPUT_TOKENS, this::handleChatInputTokens);
        register("/chat/completions/input_tokens", this::handleChatInputTokens);
        // Ollama-native surface (Copilot's built-in Ollama provider + Ollama-hardcoded tools).
        register(PATH_OLLAMA_VERSION, this::handleOllamaVersion);
        register(PATH_OLLAMA_TAGS, this::handleOllamaTags);
        register(PATH_OLLAMA_SHOW, this::handleOllamaShow);
        register(PATH_OLLAMA_CHAT, this::handleOllamaChat);
        register(PATH_OLLAMA_GENERATE, this::handleOllamaGenerate);
        http.setExecutor(requestExecutor);
    }

    /**
     * Start accepting connections.
     *
     * @return this server, for chaining
     */
    public OpenAiCompatServer start() {
        http.start();
        LOG.info("OpenAI-compatible server listening on http://{}:{}", config.getHost(), getPort());
        return this;
    }

    /**
     * The actual bound port (useful when configured with port {@code 0} for an ephemeral port).
     *
     * @return the port the server is listening on
     */
    public int getPort() {
        return http.getAddress().getPort();
    }

    /** Stop the server and release its thread pools. The backing model is not closed. */
    @Override
    public void close() {
        http.stop(0);
        requestExecutor.shutdownNow();
        heartbeatExecutor.shutdownNow();
    }

    /**
     * Register {@code handler} for {@code path} with the CORS filter attached. Centralised so the
     * cross-cutting CORS/preflight wiring applies uniformly to every route (including the catch-all).
     */
    private void register(String path, HttpHandler handler) {
        http.createContext(path, "/".equals(path) ? handler : exactPath(path, handler))
                .getFilters()
                .add(corsFilter);
    }

    /**
     * Let {@code handler} answer only {@code path} itself (and {@code path} with one trailing slash). The
     * JDK server matches a context by prefix, so without this {@code /v1/messages/count_tokens} ran a whole
     * generation through the {@code /v1/messages} handler; upstream routes match exactly.
     */
    private HttpHandler exactPath(String path, HttpHandler handler) {
        return exchange -> {
            String requested = exchange.getRequestURI().getPath();
            if (path.equals(requested) || (path + "/").equals(requested)) {
                handler.handle(exchange);
            } else {
                handleNotFound(exchange);
            }
        };
    }

    /**
     * Build a CORS filter that stamps {@code Access-Control-Allow-Origin} on every response, answers
     * {@code OPTIONS} preflights with {@code 204} + the allowed methods/headers — so browser- and
     * webview-based clients (which preflight {@code Authorization}, {@code x-api-key} and their SDK's own
     * headers) are not blocked — and, for every configured value but {@code "*"}, refuses a request from
     * somewhere else with {@code 403} ({@link OriginGuard}): the header alone only hides the response
     * from a foreign page, the request would still run.
     */
    private static Filter buildCorsFilter(String allowOrigin) {
        return new Filter() {
            @Override
            public void doFilter(HttpExchange exchange, Chain chain) throws IOException {
                final String origin = exchange.getRequestHeaders().getFirst("Origin");
                final String allowHeader = OriginGuard.allowOriginHeader(allowOrigin, origin);
                if (allowHeader != null) {
                    exchange.getResponseHeaders().set("Access-Control-Allow-Origin", allowHeader);
                }
                if (!OriginGuard.ANY.equals(allowOrigin)) {
                    // the answer depends on who asks, so a cache must not hand it to somebody else
                    exchange.getResponseHeaders().add("Vary", "Origin");
                }
                if ("OPTIONS".equalsIgnoreCase(exchange.getRequestMethod())) {
                    exchange.getResponseHeaders().set("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
                    // Allow what the browser asks for: browser SDKs send their own headers (Anthropic's
                    // x-api-key and anthropic-version, the x-stainless-* family), and a preflight that
                    // lists fewer makes the browser drop the request. The origin still gates access.
                    String requested = exchange.getRequestHeaders().getFirst("Access-Control-Request-Headers");
                    exchange.getResponseHeaders()
                            .set(
                                    "Access-Control-Allow-Headers",
                                    requested != null && !requested.trim().isEmpty()
                                            ? requested
                                            : DEFAULT_CORS_ALLOW_HEADERS);
                    exchange.getResponseHeaders().set("Access-Control-Max-Age", "86400");
                    exchange.sendResponseHeaders(204, -1);
                    exchange.close();
                    return;
                }
                final InetSocketAddress local = exchange.getLocalAddress();
                final InetAddress localAddress = local == null ? null : local.getAddress();
                final boolean loopback = localAddress != null && localAddress.isLoopbackAddress();
                if (!OriginGuard.isAllowed(
                        allowOrigin,
                        loopback,
                        exchange.getRequestHeaders().getFirst("Host"),
                        origin,
                        exchange.getRequestHeaders().getFirst("Sec-Fetch-Site"))) {
                    final byte[] body = OpenAiSseFormatter.errorJson(
                                    "Cross-origin request not allowed (see corsAllowOrigin / --cors-origins)",
                                    ERROR_TYPE_PERMISSION,
                                    HTTP_FORBIDDEN)
                            .getBytes(StandardCharsets.UTF_8);
                    exchange.getResponseHeaders().set(HEADER_CONTENT_TYPE, CONTENT_TYPE_JSON);
                    exchange.sendResponseHeaders(HTTP_FORBIDDEN, body.length);
                    try (OutputStream out = exchange.getResponseBody()) {
                        out.write(body);
                    }
                    return;
                }
                chain.doFilter(exchange);
            }

            @Override
            public String description() {
                return "CORS preflight + Access-Control-Allow-Origin";
            }
        };
    }

    // ----- handlers -----

    private void handleChatCompletions(HttpExchange exchange) throws IOException {
        try {
            JsonNode request = requirePostJson(exchange);
            if (request == null) {
                return;
            }
            JsonNode messages = request.path("messages");
            if (!messages.isArray() || messages.size() == 0) {
                sendError(exchange, HTTP_BAD_REQUEST, ERROR_TYPE_REQUEST, "'messages' must be a non-empty array");
                return;
            }
            if (request.path("stream").asBoolean(false)) {
                streamChat(exchange, request);
            } else {
                completeNonStreaming(exchange, request, backend::complete);
            }
        } finally {
            exchange.close();
        }
    }

    private void handleCompletions(HttpExchange exchange) throws IOException {
        try {
            JsonNode request = requirePostJson(exchange);
            if (request != null) {
                if (request.path("stream").asBoolean(false)) {
                    streamCompletions(exchange, request);
                } else {
                    completeNonStreaming(exchange, request, backend::completions);
                }
            }
        } finally {
            exchange.close();
        }
    }

    private void streamCompletions(HttpExchange exchange, JsonNode request) throws IOException {
        streamOaiEvents(exchange, "streaming completion", sink -> backend.streamCompletions(request, sink));
    }

    /** A backend call that hands the events of a stream to the sink it is given. */
    @FunctionalInterface
    private interface EventProducer {
        void produce(ChunkSink sink) throws IOException;
    }

    /**
     * Stream the events {@code producer} hands over as one {@code data:} line each, then {@code data: [DONE]}, as
     * upstream frames {@code /v1/completions} and {@code /v1/audio/transcriptions}; a failure before the first
     * event is answered as a plain error, one after it as an error event.
     */
    private void streamOaiEvents(HttpExchange exchange, String what, EventProducer producer) throws IOException {
        try (ResponseStream out = newStream(exchange, CONTENT_TYPE_SSE)) {
            ScheduledFuture<?> heartbeat = null;
            try {
                heartbeat = heartbeatExecutor.scheduleAtFixedRate(
                        () -> out.heartbeat(OpenAiSseFormatter.heartbeat()),
                        config.getHeartbeatMillis(),
                        config.getHeartbeatMillis(),
                        TimeUnit.MILLISECONDS);
                producer.produce(out.sink(chunkJson -> out.writeStrict(OpenAiSseFormatter.sseData(chunkJson))));
                out.writeStrict(OpenAiSseFormatter.sseDone());
            } catch (IllegalArgumentException | InvalidRequestException e) {
                if (!out.answerIfNotStarted(
                        HTTP_BAD_REQUEST,
                        OpenAiSseFormatter.errorJson(message(e), ERROR_TYPE_REQUEST, HTTP_BAD_REQUEST))) {
                    out.writeQuietly(OpenAiSseFormatter.sseData(
                            OpenAiSseFormatter.errorJson(message(e), ERROR_TYPE_REQUEST, HTTP_BAD_REQUEST)));
                }
            } catch (UnsupportedOperationException e) {
                // the backend's default: a capability it lacks, upstream's 501
                String error = OpenAiSseFormatter.errorJson(message(e), ERROR_TYPE_NOT_SUPPORTED, HTTP_NOT_IMPLEMENTED);
                if (!out.answerIfNotStarted(HTTP_NOT_IMPLEMENTED, error)) {
                    out.writeQuietly(OpenAiSseFormatter.sseData(error));
                }
            } catch (IOException | RuntimeException e) {
                String error = OpenAiSseFormatter.errorJson(message(e), ERROR_TYPE_SERVER, HTTP_SERVER_ERROR);
                failStream(out, e, what, error, () -> OpenAiSseFormatter.sseData(error));
            } finally {
                if (heartbeat != null) {
                    heartbeat.cancel(false);
                }
            }
        }
    }

    private void handleEmbeddings(HttpExchange exchange) throws IOException {
        try {
            JsonNode request = requirePostJson(exchange);
            if (request != null) {
                completeNonStreaming(exchange, request, backend::embeddings);
            }
        } finally {
            exchange.close();
        }
    }

    /**
     * llama.cpp's {@code /embedding}: the same request, answered in llama.cpp's shape whichever field names the
     * text, and the route that takes {@code pool_groups}, which the OpenAI shape has no place for. The backend
     * answers a request with {@code content} in that shape; {@code input} wins when both are there, as there.
     */
    private void handleNativeEmbedding(HttpExchange exchange) throws IOException {
        try {
            JsonNode request = requirePostJson(exchange);
            if (request != null) {
                if (request.isObject() && request.has("input")) {
                    ObjectNode body = (ObjectNode) request;
                    body.set("content", body.remove("input"));
                }
                completeNonStreaming(exchange, request, backend::embeddings);
            }
        } finally {
            exchange.close();
        }
    }

    private void handleInfill(HttpExchange exchange) throws IOException {
        try {
            JsonNode request = requirePostJson(exchange);
            if (request != null && request.path("stream").asBoolean(false)) {
                // llama.cpp's /infill streams; this server answers an infill whole, and one object where the
                // client reads a stream of events is no answer it can read
                sendError(
                        exchange,
                        HTTP_BAD_REQUEST,
                        ERROR_TYPE_REQUEST,
                        "streaming is not supported for /infill; send \"stream\": false");
            } else if (request != null) {
                completeNonStreaming(exchange, request, backend::infill);
            }
        } finally {
            exchange.close();
        }
    }

    private void handleRerank(HttpExchange exchange) throws IOException {
        try {
            JsonNode request = requirePostJson(exchange);
            if (request != null) {
                completeNonStreaming(exchange, withServerModel(request), backend::rerank);
            }
        } finally {
            exchange.close();
        }
    }

    /**
     * The request with the server's model id as its {@code model} when it names none (or no string), as
     * llama.cpp's rerank answer names the request's model, else the server's
     * ({@code json_value(request, "model", model_name)}).
     */
    private JsonNode withServerModel(JsonNode request) {
        if (!request.isObject() || request.path("model").isTextual()) {
            return request;
        }
        final ObjectNode copy = ((ObjectNode) request).deepCopy();
        copy.put("model", config.getModelId());
        return copy;
    }

    /**
     * OpenAI's {@code POST /v1/audio/speech}: the text of {@code input} as a WAV file, or with
     * {@code response_format: pcm} as its samples alone. A server without a speech engine answers
     * {@code 501}, as llama.cpp's does for a model that generates no audio.
     */
    private void handleSpeech(HttpExchange exchange, Function<JsonNode, SpeechApiSupport.Request> parser)
            throws IOException {
        try {
            JsonNode request = requirePostJson(exchange);
            if (request == null) {
                return;
            }
            SpeechBackend engine = speech;
            if (engine == null) {
                sendError(
                        exchange,
                        HTTP_NOT_IMPLEMENTED,
                        ERROR_TYPE_NOT_SUPPORTED,
                        "This server does not support speech generation. Start it with a text-to-speech model");
                return;
            }
            final byte[] audio;
            final String contentType;
            final SpeechApiSupport.Request parsed;
            final byte[] wav;
            try {
                parsed = parser.apply(request);
                wav = engine.synthesize(
                        parsed.input(),
                        parsed.voiceOr(config.getSpeechVoice()),
                        parsed.languageOr(config.getSpeechLanguage()),
                        parsed.options());
            } catch (IllegalArgumentException | InvalidRequestException e) {
                sendError(exchange, HTTP_BAD_REQUEST, ERROR_TYPE_REQUEST, message(e));
                return;
            } catch (IOException | RuntimeException e) {
                LOG.warn("speech request failed", e);
                sendError(exchange, HTTP_SERVER_ERROR, ERROR_TYPE_SERVER, message(e));
                return;
            }
            try {
                // bytes the engine answered that are no WAV file are the engine's fault, not the request's
                contentType = SpeechApiSupport.contentType(wav, parsed.format());
                audio = SpeechApiSupport.body(wav, parsed.format());
            } catch (RuntimeException e) {
                LOG.warn("speech engine answered no WAV file", e);
                sendError(exchange, HTTP_SERVER_ERROR, ERROR_TYPE_SERVER, message(e));
                return;
            }
            exchange.getResponseHeaders().set(HEADER_CONTENT_TYPE, contentType);
            exchange.sendResponseHeaders(HTTP_OK, audio.length);
            try (OutputStream os = exchange.getResponseBody()) {
                os.write(audio);
            }
        } finally {
            exchange.close();
        }
    }

    /**
     * OpenAI's (and llama.cpp's) {@code POST /v1/audio/transcriptions}: a {@code multipart/form-data} body with the
     * clip as the part {@code file} and the other options as text fields, which reach the backend as a JSON object
     * of strings, as upstream's server builds it. The answer is the backend's transcript object, or with the field
     * {@code stream} {@code true} upstream's events ({@code transcript.text.delta}, then {@code transcript.text.done})
     * as server-sent events ending with {@code data: [DONE]}.
     */
    private void handleTranscriptions(HttpExchange exchange) throws IOException {
        try {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                sendError(exchange, HTTP_METHOD_NOT_ALLOWED, ERROR_TYPE_REQUEST, ONLY_POST);
                return;
            }
            if (!authorized(exchange)) {
                sendError(exchange, HTTP_UNAUTHORIZED, ERROR_TYPE_AUTHENTICATION, "Missing or invalid API key");
                return;
            }
            final byte[] body;
            try {
                body = readRawBody(exchange);
            } catch (RequestBodyTooLargeException e) {
                sendError(exchange, HTTP_PAYLOAD_TOO_LARGE, ERROR_TYPE_REQUEST, "Request body too large");
                return;
            }
            final MultipartFormData form;
            try {
                form = MultipartFormData.parse(
                        body, exchange.getRequestHeaders().getFirst(HEADER_CONTENT_TYPE));
            } catch (IllegalArgumentException e) {
                sendError(exchange, HTTP_BAD_REQUEST, ERROR_TYPE_REQUEST, message(e));
                return;
            }
            MultipartFormData.FilePart file = form.file("file");
            if (file == null) {
                sendError(exchange, HTTP_BAD_REQUEST, ERROR_TYPE_REQUEST, "No input file found for transcription");
                return;
            }
            JsonNode fields = form.fields();
            if ("true".equals(fields.path("stream").asText())) {
                byte[] audio = file.data();
                streamOaiEvents(
                        exchange, "streaming transcription", sink -> backend.streamTranscriptions(audio, fields, sink));
                return;
            }
            final String answer;
            try {
                answer = backend.transcriptions(file.data(), fields);
            } catch (IllegalArgumentException | InvalidRequestException e) {
                sendError(exchange, HTTP_BAD_REQUEST, ERROR_TYPE_REQUEST, message(e));
                return;
            } catch (UnsupportedOperationException e) {
                sendError(exchange, HTTP_NOT_IMPLEMENTED, ERROR_TYPE_NOT_SUPPORTED, message(e));
                return;
            } catch (IOException | RuntimeException e) {
                LOG.warn("transcription failed", e);
                sendError(exchange, HTTP_SERVER_ERROR, ERROR_TYPE_SERVER, message(e));
                return;
            }
            sendJson(exchange, HTTP_OK, answer);
        } finally {
            exchange.close();
        }
    }

    /**
     * Run a non-streaming request through {@code producer} and write its JSON body, translating an
     * {@link IllegalArgumentException} (a request this layer rejected) or an
     * {@link InvalidRequestException} (one the native layer rejected, where upstream's server answers
     * {@code 400}) to {@code 400} and any other failure to {@code 500}. The streaming routes answer the
     * same way while their stream has not started, and make the same distinction for the error event
     * they write once it has.
     */
    private void completeNonStreaming(HttpExchange exchange, JsonNode request, BodyProducer producer)
            throws IOException {
        final String body;
        try {
            body = producer.produce(request);
        } catch (IllegalArgumentException | InvalidRequestException e) {
            sendError(exchange, HTTP_BAD_REQUEST, ERROR_TYPE_REQUEST, message(e));
            return;
        } catch (IOException | RuntimeException e) {
            LOG.warn("request failed", e);
            sendError(exchange, HTTP_SERVER_ERROR, ERROR_TYPE_SERVER, message(e));
            return;
        }
        sendJson(exchange, HTTP_OK, body);
    }

    private void streamChat(HttpExchange exchange, JsonNode request) throws IOException {
        try (ResponseStream out = newStream(exchange, CONTENT_TYPE_SSE)) {
            ScheduledFuture<?> heartbeat = null;
            try {
                heartbeat = heartbeatExecutor.scheduleAtFixedRate(
                        () -> out.heartbeat(OpenAiSseFormatter.heartbeat()),
                        config.getHeartbeatMillis(),
                        config.getHeartbeatMillis(),
                        TimeUnit.MILLISECONDS);
                backend.stream(
                        request,
                        out.sink(chunkJson -> out.writeStrict(
                                OpenAiSseFormatter.sseData(OpenAiSseFormatter.ensureUsageCachedTokens(chunkJson)))));
                out.writeStrict(OpenAiSseFormatter.sseDone());
            } catch (IllegalArgumentException | InvalidRequestException e) {
                if (!out.answerIfNotStarted(
                        HTTP_BAD_REQUEST,
                        OpenAiSseFormatter.errorJson(message(e), ERROR_TYPE_REQUEST, HTTP_BAD_REQUEST))) {
                    out.writeQuietly(OpenAiSseFormatter.sseData(
                            OpenAiSseFormatter.errorJson(message(e), ERROR_TYPE_REQUEST, HTTP_BAD_REQUEST)));
                }
            } catch (IOException | RuntimeException e) {
                String error = OpenAiSseFormatter.errorJson(message(e), ERROR_TYPE_SERVER, HTTP_SERVER_ERROR);
                failStream(out, e, "streaming chat completion", error, () -> OpenAiSseFormatter.sseData(error));
            } finally {
                // try-with-resources closes the stream (under its lock) after the heartbeat is cancelled,
                // so the close never races a still-in-flight heartbeat write.
                if (heartbeat != null) {
                    heartbeat.cancel(false);
                }
            }
        }
    }

    // ----- Ollama-native surface -----

    private void handleOllamaVersion(HttpExchange exchange) throws IOException {
        try {
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                sendError(exchange, HTTP_METHOD_NOT_ALLOWED, ERROR_TYPE_REQUEST, "Only GET is supported");
                return;
            }
            sendJson(exchange, HTTP_OK, OllamaApiSupport.versionJson());
        } finally {
            exchange.close();
        }
    }

    private void handleOllamaTags(HttpExchange exchange) throws IOException {
        try {
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                sendError(exchange, HTTP_METHOD_NOT_ALLOWED, ERROR_TYPE_REQUEST, "Only GET is supported");
                return;
            }
            sendJson(exchange, HTTP_OK, OllamaApiSupport.tagsJson(config.getModelId()));
        } finally {
            exchange.close();
        }
    }

    private void handleOllamaShow(HttpExchange exchange) throws IOException {
        try {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                sendError(exchange, HTTP_METHOD_NOT_ALLOWED, ERROR_TYPE_REQUEST, ONLY_POST);
                return;
            }
            // The request body (optionally {"model":...}) is ignored: this server serves one model.
            int contextLength = config.getMaxInputTokens() + config.getMaxOutputTokens();
            sendJson(
                    exchange,
                    HTTP_OK,
                    OllamaApiSupport.showJson(config.getModelId(), contextLength, config.isSupportsVision()));
        } finally {
            exchange.close();
        }
    }

    private void handleOllamaChat(HttpExchange exchange) throws IOException {
        try {
            JsonNode request = requirePostJson(exchange);
            if (request == null) {
                return;
            }
            if (OllamaApiSupport.isChatLoadOnly(request)) {
                // Ollama's preload through the chat route: no messages means "load the model"
                sendJson(
                        exchange,
                        HTTP_OK,
                        OllamaApiSupport.toOllamaChatLoadResponse(
                                request.path("model").asText(config.getModelId())));
                return;
            }
            final JsonNode openAiRequest;
            try {
                openAiRequest = OllamaApiSupport.toOpenAiChatRequest(request);
            } catch (IllegalArgumentException e) {
                // A request the translation rejects (a message that is no object), answered like upstream.
                sendJson(exchange, HTTP_BAD_REQUEST, ollamaError(message(e)));
                return;
            }
            String model = request.path("model").asText(config.getModelId());
            if (OllamaApiSupport.isStreaming(request)) {
                streamOllamaChat(exchange, openAiRequest, model);
            } else {
                final String body;
                try {
                    body = backend.complete(openAiRequest);
                } catch (IllegalArgumentException | InvalidRequestException e) {
                    sendJson(exchange, HTTP_BAD_REQUEST, ollamaError(message(e)));
                    return;
                } catch (IOException | RuntimeException e) {
                    LOG.warn("ollama chat failed", e);
                    sendJson(exchange, HTTP_SERVER_ERROR, ollamaError(message(e)));
                    return;
                }
                sendJson(exchange, HTTP_OK, OllamaApiSupport.toOllamaChatResponse(body, model));
            }
        } finally {
            exchange.close();
        }
    }

    /** Stream an Ollama {@code /api/chat} response as newline-delimited JSON, ending with a done line. */
    private void streamOllamaChat(HttpExchange exchange, JsonNode openAiRequest, String model) throws IOException {
        final ToolCallDeltaAccumulator accumulator = new ToolCallDeltaAccumulator();
        // The done line reports the token counts, as the blocking answer does; they arrive in the
        // stream's usage chunk.
        final AtomicReference<JsonNode> usage = new AtomicReference<>();
        // and the done_reason, which the chunk ending the answer carries
        final AtomicReference<String> finishReason = new AtomicReference<>();
        try (ResponseStream out = newStream(exchange, CONTENT_TYPE_NDJSON)) {
            try {
                backend.stream(withUsageChunk(openAiRequest), chunkJson -> {
                    accumulator.accept(chunkJson);
                    JsonNode chunkUsage = OllamaApiSupport.usageOf(chunkJson);
                    if (chunkUsage != null) {
                        usage.set(chunkUsage);
                    }
                    String chunkFinishReason = OllamaApiSupport.finishReasonOf(chunkJson);
                    if (chunkFinishReason != null) {
                        finishReason.set(chunkFinishReason);
                    }
                    String line = OllamaApiSupport.toOllamaContentLine(chunkJson, model);
                    if (line != null) {
                        out.writeStrict(line);
                    }
                });
                out.writeStrict(OllamaApiSupport.toOllamaDoneLine(model, accumulator, usage.get(), finishReason.get()));
            } catch (IllegalArgumentException | InvalidRequestException e) {
                if (!out.answerIfNotStarted(HTTP_BAD_REQUEST, ollamaError(message(e)))) {
                    out.writeQuietly(ollamaError(message(e)) + "\n");
                }
            } catch (IOException | RuntimeException e) {
                String error = ollamaError(message(e));
                failStream(out, e, "ollama streaming chat", error, () -> error + "\n");
            }
        }
    }

    private void handleOllamaGenerate(HttpExchange exchange) throws IOException {
        try {
            JsonNode request = requirePostJson(exchange);
            if (request == null) {
                return;
            }
            try {
                // Ollama refuses a non-string prompt when it binds the body, before anything else
                OllamaApiSupport.requireTextualPrompt(request);
            } catch (IllegalArgumentException e) {
                sendJson(exchange, HTTP_BAD_REQUEST, ollamaError(message(e)));
                return;
            }
            if (OllamaApiSupport.hasRawConflict(request)) {
                // refused before the load answer and fill-in-the-middle, in Ollama's order
                sendJson(exchange, HTTP_BAD_REQUEST, ollamaError(OllamaApiSupport.RAW_CONFLICT_MESSAGE));
                return;
            }
            String model = request.path("model").asText(config.getModelId());
            if (OllamaApiSupport.isLoadOnly(request)) {
                // Ollama's preload: no prompt means "load the model", answered at once
                sendJson(exchange, HTTP_OK, OllamaApiSupport.toOllamaLoadResponse(model));
                return;
            }
            // Generation runs to completion first, then the text is wrapped -- as a single NDJSON content
            // line + done line when stream is requested. A suffix is fill-in-the-middle, raw the bare
            // prompt, anything else goes through the chat template as Ollama does.
            final OllamaApiSupport.Generated generated;
            try {
                if (!OllamaApiSupport.isRaw(request)) {
                    // a raw request refused both above, in Ollama's order; without raw neither can be kept
                    OllamaApiSupport.refuseTemplateAndContext(request);
                }
                if (OllamaApiSupport.hasSuffix(request)) {
                    generated = OllamaApiSupport.Generated.fromInfill(
                            backend.infill(OllamaApiSupport.toInfillRequest(request)));
                } else if (OllamaApiSupport.isRaw(request)) {
                    // the marker the raw prompt's images go to is the server's, asked only when there are any
                    String marker = null;
                    if (OllamaApiSupport.hasImages(request)) {
                        try {
                            marker = backend.mediaMarker();
                        } catch (UnsupportedOperationException e) {
                            // a backend that takes no images lacks a capability: upstream's 501, not a 500
                            sendJson(exchange, HTTP_NOT_IMPLEMENTED, ollamaError(message(e)));
                            return;
                        }
                    }
                    generated = OllamaApiSupport.Generated.fromCompletion(
                            backend.completions(OllamaApiSupport.toOpenAiCompletionRequest(request, marker)));
                } else {
                    // Ollama applies the chat template unless raw is true
                    generated = OllamaApiSupport.Generated.fromChat(
                            backend.complete(OllamaApiSupport.toOpenAiChatRequestFromGenerate(request)));
                }
            } catch (IllegalArgumentException | InvalidRequestException e) {
                sendJson(exchange, HTTP_BAD_REQUEST, ollamaError(message(e)));
                return;
            } catch (IOException | RuntimeException e) {
                LOG.warn("ollama generate failed", e);
                sendJson(exchange, HTTP_SERVER_ERROR, ollamaError(message(e)));
                return;
            }
            if (OllamaApiSupport.isStreaming(request)) {
                byte[] bytes = OllamaApiSupport.toOllamaGenerateStream(generated, model)
                        .getBytes(StandardCharsets.UTF_8);
                exchange.getResponseHeaders().set(HEADER_CONTENT_TYPE, CONTENT_TYPE_NDJSON);
                exchange.sendResponseHeaders(HTTP_OK, bytes.length);
                try (OutputStream os = exchange.getResponseBody()) {
                    os.write(bytes);
                }
            } else {
                sendJson(exchange, HTTP_OK, OllamaApiSupport.toOllamaGenerateResponse(generated, model));
            }
        } finally {
            exchange.close();
        }
    }

    private static String ollamaError(String message) {
        return OBJECT_MAPPER.createObjectNode().put("error", message).toString();
    }

    // ----- Anthropic Messages API -----

    private void handleAnthropicMessages(HttpExchange exchange) throws IOException {
        try {
            JsonNode request = requirePostJson(exchange);
            if (request == null) {
                return;
            }
            final JsonNode openAiRequest;
            try {
                openAiRequest = AnthropicApiSupport.toOpenAiChatRequest(request);
            } catch (IllegalArgumentException e) {
                // A request the translation refuses (a max_tokens that is not a number), answered before
                // any stream starts, like upstream.
                sendJson(exchange, HTTP_BAD_REQUEST, anthropicError(message(e), ANTHROPIC_ERROR_REQUEST));
                return;
            }
            String model = request.path("model").asText(config.getModelId());
            if (AnthropicApiSupport.isStreaming(request)) {
                streamAnthropic(exchange, openAiRequest, model);
            } else {
                final String body;
                try {
                    body = backend.complete(openAiRequest);
                } catch (IllegalArgumentException | InvalidRequestException e) {
                    sendJson(exchange, HTTP_BAD_REQUEST, anthropicError(message(e), ANTHROPIC_ERROR_REQUEST));
                    return;
                } catch (IOException | RuntimeException e) {
                    LOG.warn("anthropic messages failed", e);
                    sendJson(exchange, HTTP_SERVER_ERROR, anthropicError(message(e), ANTHROPIC_ERROR_SERVER));
                    return;
                }
                sendJson(exchange, HTTP_OK, AnthropicApiSupport.toAnthropicResponse(body, model));
            }
        } finally {
            exchange.close();
        }
    }

    /** Stream an Anthropic {@code /v1/messages} response as the Anthropic SSE event sequence. */
    private void streamAnthropic(HttpExchange exchange, JsonNode openAiRequest, String model) throws IOException {
        final AnthropicStreamTranslator translator =
                new AnthropicStreamTranslator("msg_" + Long.toHexString(System.nanoTime()), model);
        try (ResponseStream out = newStream(exchange, CONTENT_TYPE_SSE)) {
            ScheduledFuture<?> heartbeat = null;
            try {
                // the opening first: a heartbeat starts the stream, and the opening event must precede
                // every other event
                out.startWith(translator.begin());
                heartbeat = heartbeatExecutor.scheduleAtFixedRate(
                        () -> out.heartbeat(OpenAiSseFormatter.heartbeat()),
                        config.getHeartbeatMillis(),
                        config.getHeartbeatMillis(),
                        TimeUnit.MILLISECONDS);
                backend.stream(withUsageChunk(openAiRequest), out.sink(chunkJson -> {
                    String events = translator.onChunk(chunkJson);
                    if (!events.isEmpty()) {
                        out.writeStrict(events);
                    }
                }));
                out.writeStrict(translator.end());
            } catch (IllegalArgumentException | InvalidRequestException e) {
                String error = anthropicError(message(e), ANTHROPIC_ERROR_REQUEST);
                if (!out.answerIfNotStarted(HTTP_BAD_REQUEST, error)) {
                    out.writeQuietly(AnthropicApiSupport.sseEvent("error", error));
                }
            } catch (IOException | RuntimeException e) {
                String error = anthropicError(message(e), ANTHROPIC_ERROR_SERVER);
                failStream(out, e, "anthropic streaming", error, () -> AnthropicApiSupport.sseEvent("error", error));
            } finally {
                if (heartbeat != null) {
                    heartbeat.cancel(false);
                }
            }
        }
    }

    /** Ensure protocol translators receive the native stream's trailing usage chunk. */
    private static JsonNode withUsageChunk(JsonNode request) {
        ObjectNode copy = request.deepCopy();
        JsonNode existing = copy.path("stream_options");
        ObjectNode streamOptions = existing.isObject() ? (ObjectNode) existing : copy.putObject("stream_options");
        streamOptions.put("include_usage", true);
        return copy;
    }

    private static String anthropicError(String message, String type) {
        ObjectNode root = OBJECT_MAPPER.createObjectNode();
        root.put("type", "error");
        ObjectNode error = root.putObject("error");
        error.put("type", type);
        error.put("message", message);
        return root.toString();
    }

    // ----- OpenAI Responses API -----

    private void handleResponses(HttpExchange exchange) throws IOException {
        try {
            JsonNode request = requirePostJson(exchange);
            if (request == null) {
                return;
            }
            final JsonNode openAiRequest;
            try {
                openAiRequest = ResponsesApiSupport.toOpenAiChatRequest(request);
            } catch (IllegalArgumentException e) {
                // A request the translation rejects (e.g. an input_file part), answered like upstream.
                sendError(exchange, HTTP_BAD_REQUEST, ERROR_TYPE_REQUEST, message(e));
                return;
            }
            String model = request.path("model").asText(config.getModelId());
            String responseId = "resp_" + Long.toHexString(System.nanoTime());
            if (ResponsesApiSupport.isStreaming(request)) {
                streamResponses(exchange, openAiRequest, model, responseId);
            } else {
                final String body;
                try {
                    body = backend.complete(openAiRequest);
                } catch (IllegalArgumentException | InvalidRequestException e) {
                    sendError(exchange, HTTP_BAD_REQUEST, ERROR_TYPE_REQUEST, message(e));
                    return;
                } catch (IOException | RuntimeException e) {
                    LOG.warn("responses failed", e);
                    sendError(exchange, HTTP_SERVER_ERROR, ERROR_TYPE_SERVER, message(e));
                    return;
                }
                sendJson(exchange, HTTP_OK, ResponsesApiSupport.toResponsesResponse(body, model, responseId));
            }
        } finally {
            exchange.close();
        }
    }

    // ----- token counts (upstream's handle_count_tokens) -----

    private void handleAnthropicCountTokens(HttpExchange exchange) throws IOException {
        handleCountTokens(exchange, true, AnthropicApiSupport::toOpenAiChatRequest);
    }

    private void handleResponsesInputTokens(HttpExchange exchange) throws IOException {
        handleCountTokens(exchange, false, ResponsesApiSupport::toOpenAiChatRequest);
    }

    private void handleChatInputTokens(HttpExchange exchange) throws IOException {
        handleCountTokens(exchange, false, UnaryOperator.identity());
    }

    /**
     * Count the prompt tokens of a request without generating, as upstream's {@code handle_count_tokens}:
     * the body is translated as its generating route translates it, and the answer is
     * {@code {"input_tokens": N}}, with {@code "object": "response.input_tokens"} on the OpenAI routes.
     * A request the translation or the count refuses is {@code 400}, a backend that cannot count
     * {@code 501}, both in the route's error shape.
     */
    private void handleCountTokens(HttpExchange exchange, boolean anthropic, UnaryOperator<JsonNode> toChatRequest)
            throws IOException {
        try {
            JsonNode request = requirePostJson(exchange);
            if (request == null) {
                return;
            }
            final int count;
            try {
                count = backend.countTokens(toChatRequest.apply(request));
            } catch (IllegalArgumentException | InvalidRequestException e) {
                sendCountError(exchange, anthropic, HTTP_BAD_REQUEST, message(e));
                return;
            } catch (UnsupportedOperationException e) {
                sendCountError(exchange, anthropic, HTTP_NOT_IMPLEMENTED, message(e));
                return;
            } catch (IOException | RuntimeException e) {
                LOG.warn("token count failed", e);
                sendCountError(exchange, anthropic, HTTP_SERVER_ERROR, message(e));
                return;
            }
            ObjectNode body = OBJECT_MAPPER.createObjectNode().put("input_tokens", count);
            if (!anthropic) {
                body.put("object", "response.input_tokens");
            }
            sendJson(exchange, HTTP_OK, body.toString());
        } finally {
            exchange.close();
        }
    }

    private void sendCountError(HttpExchange exchange, boolean anthropic, int status, String message)
            throws IOException {
        if (anthropic) {
            sendJson(
                    exchange,
                    status,
                    anthropicError(
                            message, status == HTTP_BAD_REQUEST ? ANTHROPIC_ERROR_REQUEST : ANTHROPIC_ERROR_SERVER));
        } else if (status == HTTP_BAD_REQUEST) {
            sendError(exchange, status, ERROR_TYPE_REQUEST, message);
        } else {
            sendError(
                    exchange,
                    status,
                    status == HTTP_NOT_IMPLEMENTED ? ERROR_TYPE_NOT_SUPPORTED : ERROR_TYPE_SERVER,
                    message);
        }
    }

    /** Stream a Responses {@code /v1/responses} reply as the Responses SSE event sequence. */
    private void streamResponses(HttpExchange exchange, JsonNode openAiRequest, String model, String responseId)
            throws IOException {
        final ResponsesStreamTranslator translator = new ResponsesStreamTranslator(model, responseId);
        try (ResponseStream out = newStream(exchange, CONTENT_TYPE_SSE)) {
            ScheduledFuture<?> heartbeat = null;
            try {
                // the opening first: a heartbeat starts the stream, and the opening event must precede
                // every other event
                out.startWith(translator.begin());
                heartbeat = heartbeatExecutor.scheduleAtFixedRate(
                        () -> out.heartbeat(OpenAiSseFormatter.heartbeat()),
                        config.getHeartbeatMillis(),
                        config.getHeartbeatMillis(),
                        TimeUnit.MILLISECONDS);
                backend.stream(withUsageChunk(openAiRequest), out.sink(chunkJson -> {
                    String events = translator.onChunk(chunkJson);
                    if (!events.isEmpty()) {
                        out.writeStrict(events);
                    }
                }));
                out.writeStrict(translator.end());
            } catch (IllegalArgumentException | InvalidRequestException e) {
                String error = OpenAiSseFormatter.errorJson(message(e), ERROR_TYPE_REQUEST, HTTP_BAD_REQUEST);
                if (!out.answerIfNotStarted(HTTP_BAD_REQUEST, error)) {
                    out.writeQuietly(translator.failed(message(e), ERROR_TYPE_REQUEST) + "event: error\ndata: " + error
                            + "\n\n");
                }
            } catch (IOException | RuntimeException e) {
                String error = OpenAiSseFormatter.errorJson(message(e), ERROR_TYPE_SERVER, HTTP_SERVER_ERROR);
                failStream(
                        out,
                        e,
                        "responses streaming",
                        error,
                        () -> translator.failed(message(e), ERROR_TYPE_SERVER) + "event: error\ndata: " + error
                                + "\n\n");
            } finally {
                if (heartbeat != null) {
                    heartbeat.cancel(false);
                }
            }
        }
    }

    private void handleModels(HttpExchange exchange) throws IOException {
        try {
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                sendError(exchange, HTTP_METHOD_NOT_ALLOWED, ERROR_TYPE_REQUEST, "Only GET is supported");
                return;
            }
            if (!authorized(exchange)) {
                sendError(exchange, HTTP_UNAUTHORIZED, ERROR_TYPE_AUTHENTICATION, "Missing or invalid API key");
                return;
            }
            sendJson(exchange, HTTP_OK, OpenAiSseFormatter.modelsJson(config.getModelId(), config.getModelFtype()));
        } finally {
            exchange.close();
        }
    }

    private void handleHealth(HttpExchange exchange) throws IOException {
        try {
            // Liveness probe: deliberately unauthenticated so orchestrators can poll it without a key.
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                sendError(exchange, HTTP_METHOD_NOT_ALLOWED, ERROR_TYPE_REQUEST, "Only GET is supported");
                return;
            }
            sendJson(exchange, HTTP_OK, HEALTH_BODY);
        } finally {
            exchange.close();
        }
    }

    private void handleMetrics(HttpExchange exchange) throws IOException {
        handleMetricsView(exchange, false);
    }

    private void handleSlots(HttpExchange exchange) throws IOException {
        handleMetricsView(exchange, true);
    }

    private void handleMetricsView(HttpExchange exchange, boolean slotsOnly) throws IOException {
        try {
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                sendError(exchange, HTTP_METHOD_NOT_ALLOWED, ERROR_TYPE_REQUEST, "Only GET is supported");
                return;
            }
            if (!authorized(exchange)) {
                sendError(exchange, HTTP_UNAUTHORIZED, ERROR_TYPE_AUTHENTICATION, "Missing or invalid API key");
                return;
            }
            String metrics = backend.metrics();
            if (slotsOnly) {
                // path() yields a MissingNode when "slots" is absent, and MissingNode.toString()
                // is the empty string — which would answer 200 with a zero-length body, i.e. not
                // JSON at all. Fall back to an empty array so the route always answers in shape.
                JsonNode slots = OBJECT_MAPPER.readTree(metrics).path("slots");
                metrics = slots.isArray() ? slots.toString() : "[]";
            }
            sendJson(exchange, HTTP_OK, metrics);
        } catch (IOException | RuntimeException e) {
            LOG.warn("metrics request failed", e);
            sendError(exchange, HTTP_SERVER_ERROR, ERROR_TYPE_SERVER, message(e));
        } finally {
            exchange.close();
        }
    }

    private void handleProps(HttpExchange exchange) throws IOException {
        // Deliberately unauthenticated, like the Ollama discovery routes (/api/version, /api/tags,
        // /api/show): autocomplete/agent clients read context length + capabilities here before they
        // have (or to discover whether they need) a key. It exposes only public model metadata —
        // no inference, no secrets — so it intentionally bypasses authorized().
        try {
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                sendError(exchange, HTTP_METHOD_NOT_ALLOWED, ERROR_TYPE_REQUEST, "Only GET is supported");
                return;
            }
            int contextLength = config.getMaxInputTokens() + config.getMaxOutputTokens();
            sendJson(
                    exchange,
                    HTTP_OK,
                    OpenAiSseFormatter.propsJson(
                            config.getModelId(),
                            contextLength,
                            config.isSupportsVision(),
                            config.isSupportsVideo(),
                            config.getTotalSlots(),
                            speech != null ? speech.voices() : Collections.<String>emptyList()));
        } finally {
            exchange.close();
        }
    }

    private void handleNotFound(HttpExchange exchange) throws IOException {
        try {
            sendError(exchange, HTTP_NOT_FOUND, ERROR_TYPE_REQUEST, "Not found: " + exchange.getRequestURI());
        } finally {
            exchange.close();
        }
    }

    // ----- helpers -----

    /**
     * Shared preamble for the {@code POST} JSON routes: enforce the method, authentication and a JSON
     * object body, sending the matching error and returning {@code null} when any precondition fails.
     */
    private @Nullable JsonNode requirePostJson(HttpExchange exchange) throws IOException {
        if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
            sendError(exchange, HTTP_METHOD_NOT_ALLOWED, ERROR_TYPE_REQUEST, ONLY_POST);
            return null;
        }
        if (!authorized(exchange)) {
            sendError(exchange, HTTP_UNAUTHORIZED, ERROR_TYPE_AUTHENTICATION, "Missing or invalid API key");
            return null;
        }
        String contentLength = exchange.getRequestHeaders().getFirst("Content-Length");
        if (contentLength != null) {
            try {
                if (Long.parseLong(contentLength.trim()) > config.getMaxRequestBodyBytes()) {
                    sendError(exchange, HTTP_PAYLOAD_TOO_LARGE, ERROR_TYPE_REQUEST, "Request body too large");
                    return null;
                }
            } catch (NumberFormatException ignored) {
                // Unparseable header — the bounded read below still caps the body.
            }
        }
        JsonNode request;
        try {
            request = readBody(exchange);
        } catch (RequestBodyTooLargeException e) {
            sendError(exchange, HTTP_PAYLOAD_TOO_LARGE, ERROR_TYPE_REQUEST, "Request body too large");
            return null;
        } catch (StreamConstraintsException e) {
            sendError(
                    exchange,
                    HTTP_PAYLOAD_TOO_LARGE,
                    ERROR_TYPE_REQUEST,
                    "Request body has more than " + MAX_REQUEST_JSON_TOKENS + " JSON tokens");
            return null;
        }
        if (request == null || !request.isObject()) {
            sendError(exchange, HTTP_BAD_REQUEST, ERROR_TYPE_REQUEST, "Request body must be a JSON object");
            return null;
        }
        return request;
    }

    private boolean authorized(HttpExchange exchange) {
        if (!config.isAuthenticationEnabled()) {
            return true;
        }
        String expected = config.getApiKey();
        if (expected == null) {
            return true;
        }
        byte[] expectedBytes = expected.getBytes(StandardCharsets.UTF_8);
        // Anthropic clients (the /v1/messages surface) authenticate with x-api-key, not a bearer token.
        String apiKeyHeader = exchange.getRequestHeaders().getFirst(API_KEY_HEADER);
        if (apiKeyHeader != null
                && MessageDigest.isEqual(expectedBytes, apiKeyHeader.getBytes(StandardCharsets.UTF_8))) {
            return true;
        }
        String header = exchange.getRequestHeaders().getFirst("Authorization");
        // The scheme name is case-insensitive (RFC 7235), so "bearer <key>" is the same credential.
        if (header == null || !header.regionMatches(true, 0, BEARER_PREFIX, 0, BEARER_PREFIX.length())) {
            return false;
        }
        // Constant-time comparison so response timing does not leak how many leading bytes
        // of the bearer token matched.
        byte[] presentedBytes = header.substring(BEARER_PREFIX.length()).getBytes(StandardCharsets.UTF_8);
        return MessageDigest.isEqual(expectedBytes, presentedBytes);
    }

    /** The request body as bytes, at most {@link OpenAiServerConfig#getMaxRequestBodyBytes()} of them. */
    private byte[] readRawBody(HttpExchange exchange) throws IOException {
        ReadDeadline deadline = ReadDeadline.start(heartbeatExecutor, config.getReadTimeoutMillis());
        try (InputStream is = new BoundedInputStream(exchange.getRequestBody(), config.getMaxRequestBodyBytes())) {
            ByteArrayOutputStream bytes = new ByteArrayOutputStream();
            byte[] buffer = new byte[8192];
            int n;
            while ((n = is.read(buffer)) > 0) {
                bytes.write(buffer, 0, n);
            }
            return bytes.toByteArray();
        } finally {
            deadline.close();
        }
    }

    private @Nullable JsonNode readBody(HttpExchange exchange) throws IOException {
        // a client that stops sending its body is disconnected once the read timeout passed
        ReadDeadline deadline = ReadDeadline.start(heartbeatExecutor, config.getReadTimeoutMillis());
        try (InputStream is = new BoundedInputStream(exchange.getRequestBody(), config.getMaxRequestBodyBytes())) {
            // a body with data after its value is no JSON document; readTree alone reads the first value
            return BODY_READER.readTree(is);
        } catch (StreamConstraintsException e) {
            throw e;
        } catch (JsonProcessingException e) {
            LOG.debug("malformed request body", e);
            return null;
        } finally {
            deadline.close();
        }
    }

    /**
     * Ends a read of the calling thread that has not finished when the time is up: the thread is
     * interrupted, which closes the connection's channel, and the read throws. The interrupt is cleared
     * when the deadline is closed, so it is never left for what the thread does next.
     */
    private static final class ReadDeadline implements AutoCloseable {
        private final Thread reader = Thread.currentThread();
        /** Guards {@link #done} and {@link #fired}; the interrupt happens under it. */
        private final Object guard = new Object();

        private boolean done;
        private boolean fired;
        private @Nullable ScheduledFuture<?> timer;

        private ReadDeadline() {}

        static ReadDeadline start(ScheduledExecutorService executor, long millis) {
            ReadDeadline deadline = new ReadDeadline();
            deadline.timer = executor.schedule(deadline::fire, millis, TimeUnit.MILLISECONDS);
            return deadline;
        }

        private void fire() {
            synchronized (guard) {
                if (!done) {
                    fired = true;
                    reader.interrupt();
                }
            }
        }

        @Override
        public void close() {
            ScheduledFuture<?> t = timer;
            if (t != null) {
                t.cancel(false);
            }
            synchronized (guard) {
                done = true;
                if (fired) {
                    Thread.interrupted();
                }
            }
        }
    }

    /** Signals that the request body exceeded the configured cap. */
    private static final class RequestBodyTooLargeException extends IOException {
        private static final long serialVersionUID = 1L;

        RequestBodyTooLargeException(long limit) {
            super("Request body exceeds " + limit + " bytes");
        }
    }

    /** Wraps a stream so reading past {@code limit} bytes throws instead of buffering unboundedly. */
    private static final class BoundedInputStream extends FilterInputStream {
        private final long limit;
        private long count;

        BoundedInputStream(InputStream in, long limit) {
            super(in);
            this.limit = limit;
        }

        @Override
        public int read() throws IOException {
            int b = super.read();
            if (b != -1 && ++count > limit) {
                throw new RequestBodyTooLargeException(limit);
            }
            return b;
        }

        @Override
        public int read(byte[] buffer, int off, int len) throws IOException {
            int n = super.read(buffer, off, len);
            if (n > 0) {
                count += n;
                if (count > limit) {
                    throw new RequestBodyTooLargeException(limit);
                }
            }
            return n;
        }
    }

    private void sendJson(HttpExchange exchange, int status, String json) throws IOException {
        byte[] bytes = json.getBytes(StandardCharsets.UTF_8);
        exchange.getResponseHeaders().set(HEADER_CONTENT_TYPE, CONTENT_TYPE_JSON);
        exchange.sendResponseHeaders(status, bytes.length);
        try (OutputStream os = exchange.getResponseBody()) {
            os.write(bytes);
        }
    }

    /**
     * A response stream whose writes are watched: one that waits longer than the configured write timeout
     * -- a client that stopped reading -- ends the stream.
     */
    private ResponseStream newStream(HttpExchange exchange, String contentType) {
        return new ResponseStream(exchange, contentType).watchWrites(heartbeatExecutor, config.getWriteTimeoutMillis());
    }

    private void sendError(HttpExchange exchange, int status, String type, String message) throws IOException {
        sendJson(exchange, status, OpenAiSseFormatter.errorJson(message, type, status));
    }

    /**
     * Per-request, thread-safe wrapper over a streaming HTTP response. Every write and the close are
     * serialized on a {@code private final} lock, so the generation thread and the heartbeat-timer task
     * never write to (or close) the same stream concurrently. The lock is owned by this per-request
     * instance rather than shared, so independent concurrent streams never serialize against each other.
     * It is {@link AutoCloseable} so callers drive it with try-with-resources, which closes the stream
     * (under the lock) on every exit path.
     *
     * <p>The response starts with the first write: only then are {@code 200} and the stream's headers
     * sent, followed by the text set with {@link #startWith(String)}. Until then
     * {@link #answerIfNotStarted(int, String)} can still answer the request with an error status and a
     * JSON body, which is what upstream's server does with a request it refuses before the first result.
     */
    // package-private for ResponseStreamTest
    static final class ResponseStream implements AutoCloseable {

        /** How many causes {@link #isOwnWriteFailure(Throwable)} follows. */
        private static final int MAX_CAUSE_DEPTH = 16;

        private final HttpExchange exchange;
        private final String contentType;
        private final Object lock = new Object();
        private String prelude = "";
        private @Nullable OutputStream os;
        /**
         * Set before the headers are written: once a start was attempted the request cannot be answered
         * any more, even when the header write failed (a client that went away is often noticed there).
         */
        private boolean started;

        private boolean answered;

        /** The last exception a strict write threw: the stream's own failure, i.e. a client that went away. */
        private @Nullable IOException writeFailure;

        /**
         * Guards the write in progress ({@link #writer}, {@link #writeStart}) and {@link #writeAborted}; held
         * only for a moment, never across a write, so {@link #abortStalledWrite(long)} never waits for one.
         */
        private final Object writeGuard = new Object();

        private @Nullable Thread writer;
        private long writeStart;
        /** Set once a write was ended for waiting too long: the connection is gone, every later write fails. */
        private boolean writeAborted;

        private @Nullable ScheduledFuture<?> watchdog;

        /**
         * Cancelled once a heartbeat could not be written: the client went away while the generation had
         * nothing to write. The backend's sink hands it out ({@link #sink(ChunkSink)}), so the generation
         * ends without waiting for its first chunk.
         */
        private final CancellationToken clientGone = new CancellationToken();

        ResponseStream(HttpExchange exchange, String contentType) {
            this.exchange = exchange;
            this.contentType = contentType;
        }

        /**
         * Watches the writes of this stream on {@code executor}: a write that waits longer than
         * {@code timeoutMillis} -- a client that stopped reading fills the socket's buffers -- is ended by
         * interrupting its thread, which closes the connection's channel; the write throws, and every later
         * write of the stream fails at once. Until then the writing thread held the stream's lock for ever,
         * and each heartbeat of the stream waited for it on a thread of the shared heartbeat pool.
         *
         * @param executor where the check runs, every quarter of the timeout
         * @param timeoutMillis how long one write may take
         * @return this stream
         */
        ResponseStream watchWrites(ScheduledExecutorService executor, long timeoutMillis) {
            long timeoutNanos = TimeUnit.MILLISECONDS.toNanos(timeoutMillis);
            long period = Math.max(1L, timeoutMillis / 4);
            watchdog = executor.scheduleAtFixedRate(
                    () -> abortStalledWrite(timeoutNanos), period, period, TimeUnit.MILLISECONDS);
            return this;
        }

        /** Ends the write in progress when it has waited longer than {@code timeoutNanos}. */
        void abortStalledWrite(long timeoutNanos) {
            synchronized (writeGuard) {
                Thread w = writer;
                if (w != null && !writeAborted && System.nanoTime() - writeStart > timeoutNanos) {
                    writeAborted = true;
                    // under the guard: the writer clears its interrupt in endWrite, which takes the guard after this
                    w.interrupt();
                }
            }
        }

        /** Whether a write of this stream is in progress. */
        boolean isWriting() {
            synchronized (writeGuard) {
                return writer != null;
            }
        }

        /**
         * Writes a heartbeat unless a write is in progress: that write carries the stream, and one that
         * stalled is ended by the watch, so a heartbeat thread never waits for it.
         */
        void heartbeat(String text) {
            if (!isWriting()) {
                // a failed heartbeat: the client went away while the generation has no chunk yet (TODO O3)
                write(text, clientGone::cancel);
            }
        }

        /**
         * The sink a backend writes this stream's chunks through: {@code writer}, plus the token a failed
         * heartbeat cancels ({@link ChunkSink#cancellation()}).
         *
         * @param writer how a chunk is written
         * @return the sink
         */
        ChunkSink sink(ChunkSink writer) {
            return new ChunkSink() {
                @Override
                public void accept(String chunkJson) throws IOException {
                    writer.accept(chunkJson);
                }

                @Override
                public CancellationToken cancellation() {
                    return clientGone;
                }
            };
        }

        private void beginWrite() throws IOException {
            synchronized (writeGuard) {
                if (writeAborted) {
                    throw new IOException("the " + contentType + " stream ended: a write waited longer than the write"
                            + " timeout (the client stopped reading)");
                }
                writer = Thread.currentThread();
                writeStart = System.nanoTime();
            }
        }

        private void endWrite() {
            synchronized (writeGuard) {
                writer = null;
                if (writeAborted) {
                    // the interrupt that ended the write is not for whatever the thread does next
                    Thread.interrupted();
                }
            }
        }

        /** Writes and flushes {@code bytes} as the stream's watched write. */
        private void send(OutputStream out, byte[] bytes) throws IOException {
            beginWrite();
            try {
                out.write(bytes);
                out.flush();
            } finally {
                endWrite();
            }
        }

        /**
         * Text the stream opens with once it starts (a protocol's opening events). Set after the stream
         * already started (a heartbeat came first), it is written at once, so it is never lost.
         */
        void startWith(String text) {
            synchronized (lock) {
                prelude = text;
                OutputStream out = os;
                if (out != null && !answered && !text.isEmpty()) {
                    try {
                        send(out, text.getBytes(StandardCharsets.UTF_8));
                    } catch (IOException e) {
                        LOG.trace("stream write failed (client likely disconnected)", e);
                    }
                }
            }
        }

        /** The started stream, starting it if needed; null once the request was answered without one. */
        private @Nullable OutputStream body() throws IOException {
            if (answered) {
                return null;
            }
            OutputStream out = os;
            if (out == null) {
                if (started) {
                    throw new IOException("the " + contentType + " stream failed to start");
                }
                started = true;
                exchange.getResponseHeaders().set(HEADER_CONTENT_TYPE, contentType);
                exchange.getResponseHeaders().set("Cache-Control", "no-cache");
                exchange.sendResponseHeaders(HTTP_OK, 0);
                out = exchange.getResponseBody();
                os = out;
                if (!prelude.isEmpty()) {
                    send(out, prelude.getBytes(StandardCharsets.UTF_8));
                }
            }
            return out;
        }

        /** Write under the lock, propagating failures so a streaming generation can be cancelled. */
        void writeStrict(String text) throws IOException {
            synchronized (lock) {
                try {
                    OutputStream out = body();
                    if (out == null) {
                        throw new IOException("the request was already answered without a stream; " + text.length()
                                + " characters dropped");
                    }
                    send(out, text.getBytes(StandardCharsets.UTF_8));
                } catch (IOException e) {
                    writeFailure = e;
                    throw e;
                }
            }
        }

        /**
         * Whether {@code failure} is, or was caused by, the exception a strict write of this stream threw
         * -- the client going away rather than the backend failing.
         *
         * @param failure the exception a route caught
         * @return {@code true} if a strict write threw it, also when it arrives wrapped
         */
        // identity is the point: the very exception a write threw, not an equal one
        @SuppressWarnings("ReferenceEquality")
        boolean isOwnWriteFailure(Throwable failure) {
            synchronized (lock) {
                IOException own = writeFailure;
                Throwable t = failure;
                // bounded, so a cause chain with a cycle cannot loop
                for (int depth = 0; own != null && t != null && depth < MAX_CAUSE_DEPTH; depth++) {
                    if (t == own) {
                        return true;
                    }
                    t = t.getCause();
                }
                return false;
            }
        }

        /** Write under the lock, swallowing failures (used for heartbeats and best-effort events). */
        void writeQuietly(String text) {
            write(text, () -> {
                // best effort: the stream's own end reports the failure
            });
        }

        /**
         * Write under the lock; a failure is logged and {@code onFailure} runs after the lock is released
         * (the client likely went away).
         */
        private void write(String text, Runnable onFailure) {
            IOException failure = null;
            synchronized (lock) {
                try {
                    OutputStream out = body();
                    if (out != null) {
                        send(out, text.getBytes(StandardCharsets.UTF_8));
                    }
                } catch (IOException e) {
                    failure = e;
                }
            }
            if (failure != null) {
                LOG.trace("stream write failed (client likely disconnected)", failure);
                onFailure.run();
            }
        }

        /**
         * Answer the request with {@code status} and a JSON body instead of a stream, if the stream has
         * not started yet.
         *
         * @return {@code false} when the stream had already started (or failed to start), or the request
         *     was already answered; the caller then reports the error as an event of the stream, which is
         *     dropped once the request was answered
         */
        boolean answerIfNotStarted(int status, String json) {
            synchronized (lock) {
                if (started || answered) {
                    return false;
                }
                answered = true;
                byte[] bytes = json.getBytes(StandardCharsets.UTF_8);
                try {
                    exchange.getResponseHeaders().set(HEADER_CONTENT_TYPE, CONTENT_TYPE_JSON);
                    exchange.sendResponseHeaders(status, bytes.length);
                    try (OutputStream out = exchange.getResponseBody()) {
                        send(out, bytes);
                    }
                } catch (IOException e) {
                    LOG.trace("error response failed (client likely disconnected)", e);
                }
                return true;
            }
        }

        @Override
        public void close() {
            try {
                synchronized (lock) {
                    OutputStream out = os;
                    if (out == null) {
                        return;
                    }
                    try {
                        // the end of a chunked stream is a write too, which a client that stopped reading stalls
                        beginWrite();
                        try {
                            out.close();
                        } finally {
                            endWrite();
                        }
                    } catch (IOException e) {
                        LOG.trace("stream close failed", e);
                    }
                }
            } finally {
                ScheduledFuture<?> w = watchdog;
                if (w != null) {
                    w.cancel(false);
                }
            }
        }
    }

    /**
     * Report a failure of a streaming route that is not the request's fault. A failed write of the
     * stream itself is the client going away: nothing can reach it any more, so it is a DEBUG line. Any
     * other failure -- a {@link RuntimeException}, or an {@link IOException} of the backend's own, which
     * {@link OpenAiBackend} allows -- is a WARN naming the exception, answered with {@code 500} and
     * {@code errorBody} while the stream has not started, and with {@code errorEvent} on the stream once
     * it has. A backend {@link IOException} after the start used to be taken for a disconnect too, so a
     * client that was still connected saw its stream end as if the answer were complete.
     *
     * @param out the route's response stream
     * @param e the failure
     * @param what the route, for the log line
     * @param errorBody the route's error body for a {@code 500}
     * @param errorEvent the route's error event, written best-effort into the started stream
     */
    private static void failStream(
            ResponseStream out, Exception e, String what, String errorBody, Supplier<String> errorEvent) {
        if (out.isOwnWriteFailure(e)) {
            // the same line for every route, which operators and the integration tests look for
            LOG.debug("client disconnected during stream", e);
            return;
        }
        LOG.warn("{} failed: {}: {}", what, e.getClass().getSimpleName(), message(e), e);
        if (!out.answerIfNotStarted(HTTP_SERVER_ERROR, errorBody)) {
            out.writeQuietly(errorEvent.get());
        }
    }

    private static String message(Throwable t) {
        String m = t.getMessage();
        return m != null ? m : t.getClass().getSimpleName();
    }

    private static ThreadFactory namedFactory(String prefix) {
        AtomicInteger counter = new AtomicInteger();
        return runnable -> {
            Thread thread = new Thread(runnable, prefix + "-" + counter.incrementAndGet());
            thread.setDaemon(true);
            return thread;
        };
    }

    /** Produces a non-streaming response body from a parsed request; may fail with {@link IOException}. */
    @FunctionalInterface
    private interface BodyProducer {
        String produce(JsonNode request) throws IOException;
    }

    // ----- standalone launcher -----

    /**
     * Command-line launcher: load a GGUF model and serve it over the OpenAI-compatible endpoint. This is
     * what {@link ServerLauncher} runs with {@code --jllama-openai-compat}.
     *
     * <p>Parsing, validation and the option list live in {@link OpenAiServerCli}; run with
     * {@code --help} for the full usage text. No {@code System.exit} is used (the {@code noSystemExit}
     * architecture rule forbids it): a usage error prints to stderr and returns.
     *
     * @param args command-line options
     * @throws IOException if the listening socket cannot be bound
     */
    public static void main(String[] args) throws IOException {
        if (OpenAiServerCli.isHelpRequested(args)) {
            System.out.println(OpenAiServerCli.usage());
            return;
        }

        final OpenAiServerCli.Options options;
        try {
            options = OpenAiServerCli.parse(args);
        } catch (IllegalArgumentException e) {
            System.err.println(e.getMessage());
            return;
        }

        // The server runs on daemon threads, so the main thread blocks until the JVM is asked to
        // shut down (Ctrl-C / SIGTERM); the try-with-resources then closes the server and model.
        // Two latches keep that shutdown graceful and race-free: the hook signals stopRequested and
        // then waits on cleanedUp, so the JVM — which blocks until shutdown hooks return — does not
        // halt until the close has actually run.
        final CountDownLatch stopRequested = new CountDownLatch(1);
        final CountDownLatch cleanedUp = new CountDownLatch(1);
        Runtime.getRuntime()
                .addShutdownHook(new Thread(
                        () -> {
                            stopRequested.countDown();
                            try {
                                cleanedUp.await();
                            } catch (InterruptedException e) {
                                Thread.currentThread().interrupt();
                            }
                        },
                        "jllama-openai-shutdown"));

        try (LlamaModel model = new LlamaModel(options.toModelParameters())) {
            final List<SlotMetrics> slots = model.getMetricsTyped().getSlotMetrics();
            OpenAiServerConfig config = options.toServerConfig(
                    model.supportsVision(),
                    model.supportsVideo(),
                    model.getModelFtype(),
                    slotContextSize(slots),
                    slots.size());
            // the speech model, when one was named: loaded next to the model, closed after the server
            final String ttsModel = options.getTtsModel();
            final String ttsMmproj = options.getTtsMmproj();
            try (TextToSpeech speech = ttsModel != null && ttsMmproj != null
                            ? new TextToSpeech(ttsModel, ttsMmproj, options.getGpuLayers(), options.getThreads())
                            : null;
                    OpenAiCompatServer server = speech != null
                            ? new OpenAiCompatServer(model, config, speech)
                            : new OpenAiCompatServer(model, config)) {
                server.start();
                printReady(config, server.getPort());
                try {
                    stopRequested.await();
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
            }
        } finally {
            cleanedUp.countDown();
        }
    }

    /**
     * The context window one slot of the loaded model has, for the advertised token budgets.
     *
     * @param slots the slot metrics of the loaded model
     * @return {@code n_ctx} of the first slot, or {@code 0} if the model reports none
     */
    private static int slotContextSize(List<SlotMetrics> slots) {
        return slots.isEmpty() ? 0 : slots.get(0).getContextSize();
    }

    private static void printReady(OpenAiServerConfig config, int port) {
        String url = "http://" + config.getHost() + ":" + port + PATH_CHAT_COMPLETIONS;
        System.out.println();
        System.out.println("OpenAI-compatible endpoint ready: " + url);
        System.out.println("Add this to VS Code's chatLanguageModels.json (Chat: Manage Language Models):");
        System.out.println('[');
        System.out.println("  {");
        System.out.println("    \"name\": \"Local llama.cpp (java-llama.cpp)\",");
        System.out.println("    \"vendor\": \"customendpoint\",");
        System.out.println(
                "    \"apiKey\": \"" + (config.isAuthenticationEnabled() ? "<your key>" : "local-dummy-key") + "\",");
        System.out.println("    \"apiType\": \"chat-completions\",");
        System.out.println("    \"models\": [");
        System.out.println("      {");
        System.out.println("        \"id\": \"" + config.getModelId() + "\",");
        System.out.println("        \"name\": \"" + config.getModelId() + "\",");
        System.out.println("        \"url\": \"" + url + "\",");
        System.out.println("        \"toolCalling\": true,");
        System.out.println("        \"vision\": false,");
        System.out.println("        \"maxInputTokens\": " + config.getMaxInputTokens() + ",");
        System.out.println("        \"maxOutputTokens\": " + config.getMaxOutputTokens());
        System.out.println("      }");
        System.out.println("    ]");
        System.out.println("  }");
        System.out.println(']');
    }
}
