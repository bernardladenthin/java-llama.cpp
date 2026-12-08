// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.server;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ObjectNode;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.function.Consumer;
import net.ladenthin.llama.LlamaModel;
import net.ladenthin.llama.parameters.InferenceParameters;
import org.jspecify.annotations.Nullable;

/**
 * Production {@link OpenAiBackend} that runs requests against a loaded {@link LlamaModel}.
 *
 * <p>Non-streaming chat reuses {@link LlamaModel#chatComplete(InferenceParameters)}, whose return value
 * is already a verbatim OpenAI {@code chat.completion} body. Streaming chat uses
 * {@link LlamaModel#streamChatCompletion(InferenceParameters, java.util.function.Consumer)}, which emits
 * OpenAI {@code chat.completion.chunk} objects (including {@code delta.tool_calls}). Text completions and
 * embeddings forward the request body verbatim to {@link LlamaModel#handleCompletionsOai(String)} /
 * {@link LlamaModel#handleEmbeddings(String, boolean)}, which already return OpenAI-shaped JSON.
 *
 * <p>The streaming sink may fail with {@link IOException} (client disconnect); because the underlying
 * model API takes a {@link java.util.function.Consumer} (no checked exceptions), that failure is
 * relayed across the boundary via {@link UncheckedIOException} and unwrapped here so the
 * in-flight native task is cancelled ({@link #relay}). A client that goes away before the first chunk --
 * the request queued for a slot, a long prompt being evaluated -- is noticed by the server's heartbeat,
 * which cancels the sink's {@link ChunkSink#cancellation()}; the model call releases its task on that
 * cancel and returns.
 *
 * <p>A request the native layer rejects -- a body that is not valid JSON, a missing field, an empty
 * embedding input, a prompt over the context size -- arrives as
 * {@link net.ladenthin.llama.exception.InvalidRequestException} and is left untouched: the server maps
 * that type to {@code 400}, as upstream's HTTP server does for the same failures. Every other
 * {@link net.ladenthin.llama.exception.LlamaException} stays a {@code 500}.
 */
final class LlamaModelBackend implements OpenAiBackend {

    private static final ObjectMapper OBJECT_MAPPER = new ObjectMapper();

    private final LlamaModel model;
    private final OpenAiRequestMapper mapper;

    /**
     * Create a backend over the given model.
     *
     * @param model the loaded model to run completions against
     * @param mapper the OpenAI-request to {@link InferenceParameters} mapper
     */
    LlamaModelBackend(LlamaModel model, OpenAiRequestMapper mapper) {
        this.model = model;
        this.mapper = mapper;
    }

    @Override
    public String metrics() {
        return model.getMetrics();
    }

    @Override
    public String complete(JsonNode request) {
        return model.chatComplete(mapper.toInferenceParameters(request));
    }

    @Override
    public void stream(JsonNode request, ChunkSink sink) throws IOException {
        InferenceParameters params = mapper.toInferenceParameters(request);
        relay(chunkConsumer -> model.streamChatCompletion(params, chunkConsumer, sink.cancellation()), sink);
    }

    @Override
    public String completions(JsonNode request) {
        // The native /v1/completions handler parses the OpenAI body itself; forward it verbatim.
        return model.handleCompletionsOai(request.toString());
    }

    @Override
    public void streamCompletions(JsonNode request, ChunkSink sink) throws IOException {
        // The native handler parses the OpenAI body itself, as for the blocking request; forward it.
        ObjectNode body = request.deepCopy();
        body.put("stream", true);
        relay(chunkConsumer -> model.streamCompletionsOai(body.toString(), chunkConsumer, sink.cancellation()), sink);
    }

    /**
     * Run a streaming model call, handing its chunks to {@code sink}, and give back an
     * {@link IOException} of the sink as that same exception.
     *
     * <p>The model API takes a {@link Consumer}, which cannot throw a checked exception, so the sink's
     * {@link IOException} (a client that disconnected) crosses it as an {@link UncheckedIOException}.
     * The model call cancels its native task when that exception unwinds it; afterwards the original
     * {@link IOException} is rethrown, so that the server takes its disconnect path rather than the one
     * for a failed completion. An {@link UncheckedIOException} the sink did not cause, and every other
     * exception of the model call, propagate unchanged.
     *
     * @param modelCall the model call, given the consumer its chunks go to
     * @param sink where each chunk is written
     * @throws IOException the sink's own exception, if it threw one
     */
    static void relay(Consumer<Consumer<String>> modelCall, ChunkSink sink) throws IOException {
        // Holds an IOException thrown by the sink so it can be rethrown after the model API (which
        // only understands unchecked exceptions) unwinds and cancels the native task.
        final IOException[] sinkFailure = new IOException[1];
        try {
            modelCall.accept(chunkJson -> {
                try {
                    sink.accept(chunkJson);
                } catch (IOException e) {
                    sinkFailure[0] = e;
                    throw new UncheckedIOException(e);
                }
            });
        } catch (UncheckedIOException e) {
            IOException cause = sinkFailure[0];
            if (cause != null) {
                throw cause;
            }
            throw e;
        }
    }

    @Override
    public int countTokens(JsonNode request) throws IOException {
        String mediaType = mediaPartType(request);
        if (mediaType != null) {
            // upstream counts an image's embeddings with the projector, which only its worker reaches
            throw new UnsupportedOperationException("counting the tokens of a '" + mediaType
                    + "' content part is not supported; image, audio and video input is counted by the projector");
        }
        // the prompt a generation evaluates: the chat template rendered over the request, tokenized with
        // the special tokens added and parsed, as upstream's handle_count_tokens does
        String prompt = model.applyTemplate(mapper.toInferenceParameters(request));
        String answer = model.handleTokenize(prompt, true, false);
        JsonNode tokens = OBJECT_MAPPER.readTree(answer).path("tokens");
        if (!tokens.isArray()) {
            throw new IOException("the tokenizer answered without a token array: " + answer);
        }
        return tokens.size();
    }

    /**
     * The type of the first content part of a chat request that is not text (an image, audio or a
     * video), which the token count cannot see.
     *
     * @param request the OpenAI chat request
     * @return the part's {@code type}, or {@code null} if every message's content is text
     */
    static @Nullable String mediaPartType(JsonNode request) {
        for (JsonNode message : request.path("messages")) {
            for (JsonNode part : message.path("content")) {
                String type = part.path("type").asText("");
                if (part.isObject() && !"text".equals(type)) {
                    return type;
                }
            }
        }
        return null;
    }

    @Override
    public String mediaMarker() {
        return model.getModelMeta().getMediaMarker();
    }

    @Override
    public String transcriptions(byte[] audio, JsonNode request) {
        requireAudioInput();
        return model.handleTranscriptions(audio, request.toString());
    }

    @Override
    public void streamTranscriptions(byte[] audio, JsonNode request, ChunkSink sink) throws IOException {
        requireAudioInput();
        relay(
                eventConsumer ->
                        model.streamTranscriptions(audio, request.toString(), eventConsumer, sink.cancellation()),
                sink);
    }

    /**
     * Refuses a transcription on a model that does not hear, as llama.cpp's route does: a capability the server
     * lacks ({@code 501}), not a failure of the request or of the server.
     */
    private void requireAudioInput() {
        if (!model.getModelMeta().supportsAudio()) {
            throw new UnsupportedOperationException("The current model does not support audio input.");
        }
    }

    @Override
    public String embeddings(JsonNode request) {
        // oaiCompat=true so the response uses the OpenAI {"object":"list","data":[{embedding}]} shape.
        return model.handleEmbeddings(request.toString(), true);
    }

    @Override
    public String infill(JsonNode request) {
        // The native /infill handler parses the body itself (input_prefix/input_suffix/...) and applies
        // the model's FIM tokens from GGUF metadata; forward verbatim.
        return model.handleInfill(request.toString());
    }

    @Override
    public String rerank(JsonNode request) throws IOException {
        final String query = OaiRerankSupport.readQuery(request);
        final String[] documents = OaiRerankSupport.readDocuments(request);
        OaiRerankSupport.readTopN(request); // a negative top_n is refused before anything is evaluated
        final String requestModel = request.path("model").asText("");
        final String nativeJson = model.handleRerank(query, documents);
        return OaiRerankSupport.toResponse(request, nativeJson, requestModel);
    }
}
