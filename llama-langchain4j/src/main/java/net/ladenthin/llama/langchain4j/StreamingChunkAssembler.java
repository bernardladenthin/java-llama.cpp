// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.langchain4j;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import dev.langchain4j.agent.tool.ToolExecutionRequest;
import dev.langchain4j.data.message.AiMessage;
import dev.langchain4j.model.chat.response.ChatResponse;
import dev.langchain4j.model.chat.response.CompleteToolCall;
import dev.langchain4j.model.chat.response.PartialResponse;
import dev.langchain4j.model.chat.response.PartialResponseContext;
import dev.langchain4j.model.chat.response.PartialThinking;
import dev.langchain4j.model.chat.response.PartialThinkingContext;
import dev.langchain4j.model.chat.response.PartialToolCall;
import dev.langchain4j.model.chat.response.PartialToolCallContext;
import dev.langchain4j.model.chat.response.StreamingChatResponseHandler;
import dev.langchain4j.model.chat.response.StreamingHandle;
import dev.langchain4j.model.output.TokenUsage;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.concurrent.atomic.AtomicBoolean;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Assembles the native OpenAI {@code chat.completion.chunk} stream
 * ({@code LlamaModel.streamChatCompletion}) into langchain4j streaming events and the final
 * {@link ChatResponse}:
 *
 * <ul>
 *   <li>{@code delta.content} → {@link StreamingChatResponseHandler#onPartialResponse(String)}
 *   <li>{@code delta.reasoning_content} →
 *       {@link StreamingChatResponseHandler#onPartialThinking(PartialThinking)}
 *   <li>{@code delta.tool_calls[*]} fragments → accumulated per OpenAI {@code index} (id and
 *       name usually arrive on the first fragment, arguments split across fragments). The argument
 *       text is forwarded as {@link StreamingChatResponseHandler#onPartialToolCall(PartialToolCall)}
 *       once its call has a name ({@code PartialToolCall} refuses empty arguments and a blank name):
 *       an id/name-only header is reported with the first argument fragment, and arguments that
 *       arrive before the name are reported together with the fragment that brings the name, so the
 *       partials of a call always make up its complete arguments. Every call is
 *       completed as {@link StreamingChatResponseHandler#onCompleteToolCall(CompleteToolCall)}
 *       as soon as a call with a higher index starts (llama.cpp only ever extends the last call of
 *       a message), the last one, and any call that had no name yet at that point, by
 *       {@link #complete()}
 *   <li>{@code finish_reason} / trailing {@code usage} chunk → finish reason and
 *       {@link TokenUsage} on the final response
 * </ul>
 *
 * <p>Pure data transform over chunk JSON strings — no JNI, no model — so the whole state
 * machine is unit-testable with canned chunks (see {@code StreamingChunkAssemblerTest}).
 * Not thread-safe; one instance per streamed request (chunks arrive in order on one thread).</p>
 */
final class StreamingChunkAssembler {

    private static final ObjectMapper MAPPER = new ObjectMapper();

    private static final Logger LOGGER = LoggerFactory.getLogger(StreamingChunkAssembler.class);

    /**
     * Calls one handler method the way langchain4j's own providers do
     * ({@code InternalStreamingChatResponseHandlerUtils}): an exception it throws is reported to the
     * handler's {@code onError}, and the stream goes on.
     *
     * @param handler the handler whose method {@code call} invokes
     * @param call the invocation
     */
    static void callHandler(StreamingChatResponseHandler handler, Runnable call) {
        try {
            call.run();
        } catch (RuntimeException e) {
            reportError(handler, e);
        }
    }

    /**
     * Hands an error to the handler's {@code onError}; an exception {@code onError} throws in turn is
     * logged and dropped, as langchain4j's own providers do.
     *
     * @param handler the handler to tell
     * @param error the error
     */
    static void reportError(StreamingChatResponseHandler handler, Throwable error) {
        try {
            handler.onError(error);
        } catch (RuntimeException e) {
            LOGGER.warn("StreamingChatResponseHandler.onError threw; the exception is ignored", e);
        }
    }

    /** Per-index accumulation state for one streamed tool call. */
    private static final class PartialTool {
        String id = "";
        String name = "";
        final StringBuilder arguments = new StringBuilder();
        /** How many characters of {@link #arguments} were already reported as partials. */
        int reportedLength;
        /** Whether {@code onCompleteToolCall} was already sent for this call. */
        boolean completed;

        ToolExecutionRequest toRequest() {
            return ToolExecutionRequest.builder()
                    .id(id)
                    .name(name)
                    .arguments(arguments.toString())
                    .build();
        }
    }

    /**
     * Thrown by {@link #accept(String)} once the handler cancelled the stream through its
     * {@link StreamingHandle}: the chunk sink throws, which leaves the native stream (it cancels its
     * task), and the adapter tells the handler nothing more.
     */
    static final class Cancelled extends RuntimeException {
        private static final long serialVersionUID = 1L;

        Cancelled() {
            super("the stream was cancelled through its StreamingHandle", null, false, false);
        }
    }

    /** The handle every partial event's context carries; cancel() ends the stream at the next chunk. */
    private static final class Handle implements StreamingHandle {
        private final AtomicBoolean cancelled = new AtomicBoolean();

        @Override
        public void cancel() {
            cancelled.set(true);
        }

        @Override
        public boolean isCancelled() {
            return cancelled.get();
        }
    }

    private final StreamingChatResponseHandler handler;
    private final Handle handle = new Handle();
    private final StringBuilder text = new StringBuilder();
    private final StringBuilder thinking = new StringBuilder();
    private final Map<Integer, PartialTool> toolsByIndex = new TreeMap<>();
    private int highestIndex = -1;
    private String finishReason = "";
    private TokenUsage tokenUsage;

    /**
     * Creates an assembler forwarding intermediate events to {@code handler}.
     *
     * @param handler the langchain4j streaming handler to notify per chunk
     */
    StreamingChunkAssembler(StreamingChatResponseHandler handler) {
        this.handler = handler;
    }

    /**
     * Consume one {@code chat.completion.chunk} JSON string, forwarding the matching
     * streaming events.
     *
     * @param chunkJson the chunk as emitted by {@code streamChatCompletion}
     * @throws UncheckedIOException if the chunk is not parseable JSON (native contract
     *     violation — surfaces via {@code onError} in the adapter)
     */
    void accept(String chunkJson) {
        JsonNode chunk;
        try {
            chunk = MAPPER.readTree(chunkJson);
        } catch (IOException e) {
            throw new UncheckedIOException("Unparseable chat.completion.chunk: " + chunkJson, e);
        }
        JsonNode usage = chunk.path("usage");
        if (usage.isObject()) {
            tokenUsage = new TokenUsage(
                    usage.path("prompt_tokens").asInt(0), usage.path("completion_tokens").asInt(0));
        }
        JsonNode choice = chunk.path("choices").path(0);
        if (choice.path("finish_reason").isTextual()) {
            finishReason = choice.path("finish_reason").asText();
        }
        JsonNode delta = choice.path("delta");
        JsonNode content = delta.path("content");
        if (content.isTextual() && !content.asText().isEmpty()) {
            text.append(content.asText());
            callHandler(
                    handler,
                    () -> handler.onPartialResponse(
                            new PartialResponse(content.asText()), new PartialResponseContext(handle)));
            stopIfCancelled();
        }
        JsonNode reasoning = delta.path("reasoning_content");
        if (reasoning.isTextual() && !reasoning.asText().isEmpty()) {
            thinking.append(reasoning.asText());
            callHandler(
                    handler,
                    () -> handler.onPartialThinking(
                            new PartialThinking(reasoning.asText()), new PartialThinkingContext(handle)));
            stopIfCancelled();
        }
        JsonNode toolCalls = delta.path("tool_calls");
        if (toolCalls.isArray()) {
            for (JsonNode fragment : toolCalls) {
                acceptToolCallFragment(fragment);
            }
        }
    }

    /** Whether the handler cancelled the stream through the handle of an event's context. */
    boolean isCancelled() {
        return handle.isCancelled();
    }

    private void stopIfCancelled() {
        if (handle.isCancelled()) {
            throw new Cancelled();
        }
    }

    private void acceptToolCallFragment(JsonNode fragment) {
        int index = fragment.path("index").asInt(0);
        JsonNode function = fragment.path("function");
        String idFragment = fragment.path("id").isTextual() ? fragment.path("id").asText() : "";
        String nameFragment = function.path("name").isTextual() ? function.path("name").asText() : "";
        String argumentsFragment =
                function.path("arguments").isTextual() ? function.path("arguments").asText() : "";
        PartialTool tool = toolsByIndex.get(index);
        if (tool != null && tool.completed) {
            // The handler already holds this call's CompleteToolCall; merging a change would make the
            // final request differ from it.
            if (!argumentsFragment.isEmpty()
                    || (!nameFragment.isEmpty() && !nameFragment.equals(tool.name))
                    || (!idFragment.isEmpty() && !idFragment.equals(tool.id))) {
                throw new IllegalStateException("A delta changes tool call " + index
                        + ", which was already reported complete (the highest tool call index seen is "
                        + highestIndex + "): " + fragment);
            }
            return;
        }
        if (index > highestIndex) {
            completeCallsBelow(index);
            highestIndex = index;
        }
        if (tool == null) {
            tool = new PartialTool();
            toolsByIndex.put(index, tool);
        }
        if (!idFragment.isEmpty()) {
            tool.id = idFragment;
        }
        if (!nameFragment.isEmpty()) {
            tool.name = nameFragment;
        }
        tool.arguments.append(argumentsFragment);
        // PartialToolCall refuses empty arguments and a blank name, and llama.cpp sends both: the
        // first delta of a call usually carries id and name only, and its incremental parser may
        // report a call before its name. Such a delta only feeds the assembled call; what it held
        // back is reported with the first delta that can be, so no argument text is lost.
        if (tool.name.isEmpty() || tool.arguments.length() == tool.reportedLength) {
            return;
        }
        String unreported = tool.arguments.substring(tool.reportedLength);
        tool.reportedLength = tool.arguments.length();
        PartialToolCall partial = PartialToolCall.builder()
                .index(index)
                .id(tool.id)
                .name(tool.name)
                .partialArguments(unreported)
                .build();
        callHandler(handler, () -> handler.onPartialToolCall(partial, new PartialToolCallContext(handle)));
        stopIfCancelled();
    }

    /**
     * Completes every call below {@code index} that is still open and has a name, in index order:
     * llama.cpp's {@code compute_diffs} only ever extends the last tool call of a message, so a call
     * is final once one with a higher index starts. A call without a name stays open for
     * {@link #complete()}, so that no {@link CompleteToolCall} with a blank name is sent.
     */
    private void completeCallsBelow(int index) {
        for (Map.Entry<Integer, PartialTool> entry : toolsByIndex.entrySet()) {
            if (entry.getKey() >= index) {
                break;
            }
            PartialTool tool = entry.getValue();
            if (!tool.completed && !tool.name.isEmpty()) {
                tool.completed = true;
                CompleteToolCall call = new CompleteToolCall(entry.getKey(), tool.toRequest());
                callHandler(handler, () -> handler.onCompleteToolCall(call));
                stopIfCancelled();
            }
        }
    }

    /**
     * Finalize the stream: emit {@code onCompleteToolCall} for every accumulated call not yet
     * reported complete, in index order, and build the final {@link ChatResponse} (text and/or
     * tool execution requests, thinking, finish reason, token usage when the stream carried a
     * usage chunk).
     *
     * @return the assembled final response for {@code onCompleteResponse}
     * @throws IllegalStateException if a tool call never got a name
     */
    ChatResponse complete() {
        AiMessage.Builder message = AiMessage.builder();
        if (text.length() > 0 || toolsByIndex.isEmpty()) {
            // an answer without text and without calls has the blocking adapter's "", one with calls only null
            message.text(text.toString());
        }
        if (thinking.length() > 0) {
            message.thinking(thinking.toString());
        }
        if (!toolsByIndex.isEmpty()) {
            for (Map.Entry<Integer, PartialTool> entry : toolsByIndex.entrySet()) {
                if (entry.getValue().name.isEmpty()) {
                    // a native contract violation: nobody can execute a call without a name
                    throw new IllegalStateException("The stream ended with tool call " + entry.getKey()
                            + " still without a name (arguments: " + entry.getValue().arguments + ")");
                }
            }
            List<ToolExecutionRequest> requests = new ArrayList<>(toolsByIndex.size());
            for (Map.Entry<Integer, PartialTool> entry : toolsByIndex.entrySet()) {
                PartialTool tool = entry.getValue();
                ToolExecutionRequest request = tool.toRequest();
                if (!tool.completed) {
                    tool.completed = true;
                    CompleteToolCall call = new CompleteToolCall(entry.getKey(), request);
                    callHandler(handler, () -> handler.onCompleteToolCall(call));
                }
                requests.add(request);
            }
            message.toolExecutionRequests(requests);
        }
        ChatResponse.Builder response = ChatResponse.builder()
                .aiMessage(message.build())
                .finishReason(LangChain4jMapping.toFinishReason(finishReason.isEmpty() ? null : finishReason));
        if (tokenUsage != null) {
            response.tokenUsage(tokenUsage);
        }
        return response.build();
    }
}
