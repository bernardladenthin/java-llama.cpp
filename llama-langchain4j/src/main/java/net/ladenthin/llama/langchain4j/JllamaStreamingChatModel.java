// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.langchain4j;

import dev.langchain4j.model.chat.Capability;
import dev.langchain4j.model.chat.StreamingChatModel;
import dev.langchain4j.model.chat.request.ChatRequest;
import dev.langchain4j.model.chat.response.ChatModelStreamingEvent;
import dev.langchain4j.model.chat.response.ChatResponse;
import dev.langchain4j.model.chat.response.StreamingChatResponseHandler;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.Flow;
import java.util.function.Consumer;
import net.ladenthin.llama.LlamaModel;
import net.ladenthin.llama.parameters.InferenceParameters;

/**
 * langchain4j {@link StreamingChatModel} backed by an in-process java-llama.cpp model.
 *
 * <p>Streams over the native OpenAI {@code chat.completion.chunk} path
 * ({@code LlamaModel.streamChatCompletion}), so the full event surface is forwarded:
 * assistant text via {@link StreamingChatResponseHandler#onPartialResponse(String)}, reasoning
 * deltas via {@link StreamingChatResponseHandler#onPartialThinking}, and <b>streamed tool
 * calls</b> — {@code delta.tool_calls} fragments are forwarded as
 * {@link StreamingChatResponseHandler#onPartialToolCall} events, completed via
 * {@link StreamingChatResponseHandler#onCompleteToolCall}, and carried on the final
 * {@link ChatResponse} as {@code AiMessage.toolExecutionRequests()} (finish reason
 * {@code TOOL_EXECUTION}). JSON {@code responseFormat()} and multimodal user content are
 * forwarded like in the blocking adapter. Any failure during generation is reported via
 * {@link StreamingChatResponseHandler#onError}, and so is an exception a handler method throws, as
 * langchain4j's own providers do: the stream goes on after a partial callback that threw. An exception
 * of {@code onError} itself does not end the stream either; as the stream runs on the calling thread,
 * langchain4j (since 1.25.0) throws the first one from {@code chat()} once the stream is over.
 *
 * <p>The model is <em>borrowed</em> (never closed here) — see {@link JllamaChatModel}.
 */
public final class JllamaStreamingChatModel implements StreamingChatModel {

    /** The native stream the adapter reads: {@code LlamaModel::streamChatCompletion}, or a test's chunks. */
    @FunctionalInterface
    interface ChunkStream {
        /**
         * Streams one chat completion.
         *
         * @param parameters the request
         * @param chunkSink receives every {@code chat.completion.chunk} JSON in order
         */
        void stream(InferenceParameters parameters, Consumer<String> chunkSink);
    }

    private final ChunkStream stream;

    /**
     * Creates a streaming chat model over a borrowed {@link LlamaModel}.
     *
     * @param model the loaded model to drive; not closed by this adapter
     */
    public JllamaStreamingChatModel(LlamaModel model) {
        this(Objects.requireNonNull(model, "model")::streamChatCompletion);
    }

    /**
     * Creates a streaming chat model over any chunk stream, which the tests use without a model.
     *
     * @param stream the stream to read
     */
    JllamaStreamingChatModel(ChunkStream stream) {
        this.stream = Objects.requireNonNull(stream, "stream");
    }

    /**
     * {@inheritDoc}
     *
     * <p>A JSON schema as the response format, which llama.cpp holds the answer to through a grammar:
     * without it langchain4j's AiServices put the schema of a structured output into the prompt only.
     *
     * @return {@link Capability#RESPONSE_FORMAT_JSON_SCHEMA}
     */
    @Override
    public Set<Capability> supportedCapabilities() {
        return LangChain4jMapping.SUPPORTED_CAPABILITIES;
    }

    /**
     * {@inheritDoc}
     *
     * <p>The {@code Flow.Publisher} form, which {@code chat(ChatRequest)} and langchain4j's
     * {@code StreamingChatModelHelper.chatAsync} subscribe to: every subscriber starts a generation of its
     * own on a daemon thread, gets the events as far as it requested them and stops the generation with a
     * cancel.
     *
     * @param chatRequest the request
     * @return a cold publisher of the request's events
     */
    @Override
    public Flow.Publisher<ChatModelStreamingEvent> doChat(ChatRequest chatRequest) {
        Objects.requireNonNull(chatRequest, "chatRequest");
        return new ChatEventPublisher(handler -> doChat(chatRequest, handler));
    }

    @Override
    public void doChat(ChatRequest chatRequest, StreamingChatResponseHandler handler) {
        StreamingChunkAssembler assembler = new StreamingChunkAssembler(handler);
        ChatResponse response;
        try {
            stream.stream(LangChain4jMapping.toStreamingParameters(chatRequest), assembler::accept);
            // assembling the final response can fail on a broken stream too, which goes to onError
            response = assembler.complete();
        } catch (StreamingChunkAssembler.Cancelled e) {
            // the handler cancelled the stream through its StreamingHandle: no event after that
            return;
        } catch (Exception e) {
            if (!assembler.isCancelled()) {
                StreamingChunkAssembler.reportError(handler, e);
            }
            return;
        }
        if (assembler.isCancelled()) {
            // cancelled in the onCompleteToolCall the final assembly sent
            return;
        }
        // as langchain4j's own providers: an exception of the handler goes to its onError, not to the caller
        StreamingChunkAssembler.callHandler(handler, () -> handler.onCompleteResponse(response));
    }
}
