// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.containsString;
import static org.hamcrest.Matchers.hasSize;
import static org.hamcrest.Matchers.is;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import net.ladenthin.llama.exception.InvalidRequestException;
import net.ladenthin.llama.parameters.ChatRequest;
import net.ladenthin.llama.parameters.InferenceParameters;
import net.ladenthin.llama.parameters.ModelParameters;
import net.ladenthin.llama.value.ChatMessage;
import net.ladenthin.llama.value.ChatResponse;
import net.ladenthin.llama.value.ContentPart;
import net.ladenthin.llama.value.ToolCall;
import net.ladenthin.llama.value.ToolDefinition;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

/** Real-model coverage for the blocking and streaming tool-call paths. */
public class ToolCallingIntegrationTest {

    private static final ObjectMapper MAPPER = new ObjectMapper();
    private static final ToolDefinition TEST_TOOL = new ToolDefinition(
            "test",
            "",
            "{\"type\":\"object\",\"properties\":{\"success\":{\"type\":\"boolean\",\"const\":true}},"
                    + "\"required\":[\"success\"]}");

    private static LlamaModel model;

    @BeforeAll
    public static void loadModel() {
        String modelPath = TestConstants.resolveModelProperty(
                TestConstants.PROP_TOOL_MODEL_PATH, TestConstants.DEFAULT_TOOL_MODEL_PATH);
        Assumptions.assumeTrue(new File(modelPath).exists(), "Tool-calling model missing: " + modelPath);
        int gpuLayers = Integer.getInteger(TestConstants.PROP_TEST_NGL, 0);
        ModelParameters parameters = new ModelParameters()
                .setModel(modelPath)
                .setCtxSize(8192)
                .setGpuLayers(gpuLayers)
                .setFit(false)
                .enableJinja();
        if (gpuLayers == 0) {
            parameters.setDevices("none");
        }
        model = new LlamaModel(parameters);
    }

    @AfterAll
    public static void closeModel() {
        if (model != null) {
            model.close();
        }
    }

    /**
     * Deferred tools and tool references (llama.cpp b11940, #31256) reach the native chat parser as
     * this library sends them: a {@code defer_loading} tool and a tool result whose content is a
     * {@code tool_reference} part. Before b11940 the parser refused that part ("Unsupported content
     * part type"); this pins that the request is accepted and rendered. Whether the template keeps the
     * deferred tool out of the system prompt is the template's business (LFM3's does, Qwen2.5's has no
     * notion of it), so only the referencing tool turn is asserted.
     */
    @Test
    public void aDeferredToolAndAToolReferenceAreAcceptedByTheChatParser() {
        ChatRequest request = ChatRequest.empty()
                .appendTool(new ToolDefinition(
                        "tool_search",
                        "Search for tools",
                        "{\"type\":\"object\",\"properties\":{\"query\":{\"type\":\"string\"}}}"))
                .appendTool(new ToolDefinition(
                        "buy",
                        "Buy an item",
                        "{\"type\":\"object\",\"properties\":{\"id\":{\"type\":\"string\"}}}",
                        true))
                .appendMessage("user", "Buy the blue one")
                .appendMessage(ChatMessage.assistantToolCalls(
                        "", List.of(new ToolCall("c0", "tool_search", "{\"query\":\"buy\"}"))))
                .appendMessage(ChatMessage.toolResult("c0", ContentPart.toolReference("buy")));
        InferenceParameters parameters = InferenceParameters.empty()
                .withMessagesJson(request.buildMessagesJson())
                .withToolsJson(request.buildToolsJson().orElseThrow());

        String prompt = model.applyTemplate(parameters);

        assertThat(prompt, containsString("Buy the blue one"));
        assertThat(prompt, containsString("tool_search"));
    }

    @Test
    public void aNamedFunctionIsTheToolTheModelCalls() {
        // b12731 (#31564): a choice naming one of two tools of the same shape decides which one the model
        // calls. CI's Hermes-style model goes through llama.cpp's automatic parser, which honours the name
        // itself; the specialized parsers need patches/0048, which CApiChatTokens holds in C++. The request
        // asks for the call outright without naming the tool: llama.cpp's grammar of a required call admits
        // text before it, and to "Call a tool ..." the 1.5B model answered with a question it repeated
        // until the token limit (the first CI run with this model, 2026-12-05).
        ToolDefinition other = new ToolDefinition("other", "", TEST_TOOL.getParametersSchemaJson());
        for (String name : new String[] {"test", "other"}) {
            ChatRequest request = ChatRequest.empty()
                    .appendMessage("system", "You are a coding assistant.")
                    .appendMessage("user", "Call the tool with success set to true.")
                    .appendTool(TEST_TOOL)
                    .appendTool(other)
                    .withToolChoiceFunction(name)
                    .withParallelToolCalls(Boolean.FALSE)
                    .withInferenceCustomizer(params -> params.withNPredict(512)
                            .withTemperature(0.0f)
                            .withTopK(1)
                            .withTopP(1.0f));
            ChatResponse response = model.chat(request);
            List<ToolCall> calls = response.getFirstMessage().orElseThrow().getToolCalls();
            assertThat("tool calls of " + response, calls, hasSize(1));
            assertThat(calls.get(0).getName(), is(name));
        }
    }

    @Test
    public void requiredToolCallIsParsedFromBlockingResponse() throws IOException {
        ChatResponse response = model.chat(toolRequest());

        List<ToolCall> calls = response.getFirstMessage().orElseThrow().getToolCalls();
        assertThat("tool calls of " + response, calls, hasSize(1));
        assertThat(calls.get(0).getName(), is("test"));
        assertThat(
                MAPPER.readTree(calls.get(0).getArgumentsJson()).path("success").asBoolean(), is(true));
    }

    @Test
    public void requiredToolCallIsParsedFromStreamingResponse() throws IOException {
        ChatRequest request = toolRequest();
        InferenceParameters params = request.applyCustomizer(InferenceParameters.empty()
                .withMessagesJson(request.buildMessagesJson())
                .withToolsJson(request.buildToolsJson().orElseThrow())
                .withToolChoice(request.getToolChoice().orElseThrow())
                .withParallelToolCalls(request.getParallelToolCalls().orElseThrow()));
        List<String> chunks = new ArrayList<String>();

        model.streamChatCompletion(params, chunks::add);

        StringBuilder name = new StringBuilder();
        StringBuilder arguments = new StringBuilder();
        StringBuilder content = new StringBuilder();
        String finishReason = null;
        for (String chunk : chunks) {
            JsonNode choice = MAPPER.readTree(chunk).path("choices").path(0);
            if (choice.path("delta").path("content").isTextual()) {
                content.append(choice.path("delta").path("content").asText());
            }
            if (choice.path("finish_reason").isTextual()) {
                finishReason = choice.path("finish_reason").asText();
            }
            JsonNode toolCalls = choice.path("delta").path("tool_calls");
            if (!toolCalls.isArray()) {
                continue;
            }
            for (JsonNode call : toolCalls) {
                JsonNode function = call.path("function");
                if (function.path("name").isTextual()) {
                    name.append(function.path("name").asText());
                }
                if (function.path("arguments").isTextual()) {
                    arguments.append(function.path("arguments").asText());
                }
            }
        }

        // Everything the stream carried, so a failure says what the model did instead of only that
        // no tool name arrived (the first Windows failure after the b11211 bump reported just "").
        String diagnostics = chunks.size() + " chunks, finish_reason=" + finishReason + ", arguments=" + arguments
                + ", content=" + content;
        assertThat(diagnostics, name.toString(), is("test"));
        assertThat(
                diagnostics,
                MAPPER.readTree(arguments.toString()).path("success").asBoolean(),
                is(true));
    }

    /**
     * A {@code response_format} next to {@code tools} the model may call is refused (llama.cpp b12853,
     * #31862: "only a few models natively support response_format and tools, but none have support
     * yet"), as a custom grammar next to them always was. With {@code tool_choice} {@code none} the
     * tools are no call to make, and the schema holds the answer -- a question the model would answer
     * in a sentence is answered with one of the two words. From b12242 (#31956) to b12852 the schema
     * held the whole answer next to tools, which were then never called.
     */
    @Test
    public void aResponseFormatNextToToolsIsRefusedAndHoldsTheAnswerWithoutACallToMake() throws IOException {
        String yesOrNo = "{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"answer\","
                + "\"schema\":{\"enum\":[\"yes\",\"no\"]}}}";
        ChatRequest refused = ChatRequest.empty()
                .appendMessage("system", "You are a helpful assistant.")
                .appendMessage("user", "Is water wet? Explain your reasoning in two sentences.")
                .appendTool(TEST_TOOL)
                .withInferenceCustomizer(params -> params.withNPredict(64).withResponseFormat(yesOrNo));
        InvalidRequestException error = assertThrows(InvalidRequestException.class, () -> model.chat(refused));
        assertThat(error.getMessage(), containsString("Cannot use response_format or json_schema with tools"));

        ChatRequest request = ChatRequest.empty()
                .appendMessage("system", "You are a helpful assistant.")
                .appendMessage("user", "Is water wet? Explain your reasoning in two sentences.")
                .appendTool(TEST_TOOL)
                .withToolChoice("none")
                .withInferenceCustomizer(params -> params.withNPredict(64)
                        .withTemperature(0.0f)
                        .withTopK(1)
                        .withTopP(1.0f)
                        .withResponseFormat(yesOrNo));
        ChatResponse response = model.chat(request);
        ChatMessage message = response.getFirstMessage().orElseThrow();
        assertThat("tool calls of " + response, message.getToolCalls(), hasSize(0));
        String answer = MAPPER.readTree(message.getContent()).asText();
        assertThat("content of " + response, answer.equals("yes") || answer.equals("no"), is(true));
    }

    private static ChatRequest toolRequest() {
        return ChatRequest.empty()
                .appendMessage("system", "You are a coding assistant.")
                // Ask for the call outright. This test pins how a tool call is parsed and streamed,
                // not whether a 1.5B model infers one from a vague request: with "Write an example"
                // the constrained output was a whitespace-heavy ~90-token call that, under greedy
                // decoding, a numerically different CPU path (b11211 on the Windows runners) turned
                // into 512 tokens with no tool call at all.
                .appendMessage("user", "Call the test tool with success set to true.")
                .appendTool(TEST_TOOL)
                .withToolChoice("required")
                .withParallelToolCalls(Boolean.FALSE)
                .withInferenceCustomizer(params -> params.withNPredict(512)
                        .withTemperature(0.0f)
                        .withTopK(1)
                        .withTopP(1.0f));
    }
}
