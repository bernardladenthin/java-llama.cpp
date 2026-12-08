// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.langchain4j;

import dev.langchain4j.model.chat.Capability;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.chat.request.ChatRequest;
import dev.langchain4j.model.chat.response.ChatResponse;
import java.util.Objects;
import java.util.Set;
import java.util.function.Function;
import net.ladenthin.llama.LlamaModel;

/**
 * langchain4j {@link ChatModel} backed by an in-process java-llama.cpp model (over JNI, no HTTP).
 *
 * <p>The model is <em>borrowed</em>: this adapter never loads or closes it. Construct it from a
 * {@link LlamaModel} you already own and keep managing that model's lifecycle (try-with-resources or
 * an explicit {@code close()}). One {@code LlamaModel} can back several adapters at once.
 *
 * <p>Mapped today: messages (system/user/assistant-with-tool-calls/tool-result), multimodal user
 * content (text + image/audio parts, routed through the mtmd pipeline when the model was loaded
 * with an {@code mmproj}), tool specifications ({@code toolSpecifications()} + {@code toolChoice()}
 * — a response with {@code tool_calls} comes back as {@link dev.langchain4j.data.message.AiMessage
 * AiMessage}{@code .toolExecutionRequests()} with finish reason {@code TOOL_EXECUTION}), JSON
 * {@code responseFormat()} (plain JSON mode and JSON-schema-constrained structured output), and the
 * sampling parameters {@code temperature}/{@code topP}/{@code topK}/{@code maxOutputTokens}/{@code
 * frequencyPenalty}/{@code presencePenalty}/{@code stopSequences}.
 */
public final class JllamaChatModel implements ChatModel {

    private final Function<net.ladenthin.llama.parameters.ChatRequest, net.ladenthin.llama.value.ChatResponse> chat;

    /**
     * Creates a chat model over a borrowed {@link LlamaModel}.
     *
     * @param model the loaded model to drive; not closed by this adapter
     */
    public JllamaChatModel(LlamaModel model) {
        this(Objects.requireNonNull(model, "model")::chat);
    }

    /**
     * Creates a chat model over any chat call, which the tests use without a model.
     *
     * @param chat the call that answers a request
     */
    JllamaChatModel(Function<net.ladenthin.llama.parameters.ChatRequest, net.ladenthin.llama.value.ChatResponse> chat) {
        this.chat = Objects.requireNonNull(chat, "chat");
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

    @Override
    public ChatResponse doChat(ChatRequest chatRequest) {
        return LangChain4jMapping.toLangChainResponse(chat.apply(LangChain4jMapping.toJllamaRequest(chatRequest)));
    }
}
