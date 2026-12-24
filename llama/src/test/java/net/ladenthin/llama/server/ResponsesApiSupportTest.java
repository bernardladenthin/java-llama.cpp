// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.server;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.both;
import static org.hamcrest.Matchers.containsString;
import static org.hamcrest.Matchers.greaterThanOrEqualTo;
import static org.hamcrest.Matchers.is;
import static org.hamcrest.Matchers.lessThanOrEqualTo;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ObjectNode;
import java.io.IOException;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

/**
 * Unit tests for {@link ResponsesApiSupport}: the OpenAI Responses &harr; OpenAI chat request/response
 * translation (input items, instructions, function tools, function_call output items). Pure — no model.
 */
public class ResponsesApiSupportTest {

    private static final ObjectMapper MAPPER = new ObjectMapper();

    private static JsonNode read(String json) throws IOException {
        return MAPPER.readTree(json);
    }

    /**
     * The text parts of one input item must stay separate words. llama.cpp's own {@code /v1/responses}
     * keeps them as content parts, which are joined with a newline ({@code concat_content_parts} in
     * {@code common/chat.cpp}); concatenated without a separator, {@code "first"} and {@code "second"}
     * reached the model as {@code "firstsecond"}.
     */
    @Test
    public void requestJoinsTheTextPartsOfOneInputItemWithANewline() throws IOException {
        JsonNode openAi = ResponsesApiSupport.toOpenAiChatRequest(read("{\"input\":[{\"type\":\"message\","
                + "\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"first\"},"
                + "{\"type\":\"input_text\",\"text\":\"second\"}]}]}"));

        assertThat(openAi.path("messages").path(0).path("content").asText(), is("first\nsecond"));
    }

    /**
     * {@code created_at} is the Unix time the response was created, as in the Responses API and in
     * llama.cpp's own {@code /v1/responses} ({@code to_json_oaicompat_resp}). It was the constant
     * {@code 0}, so clients showed every response as created on 1 January 1970.
     */
    @Test
    public void reasoningInputItemsBecomeAssistantReasoningNotUserTextLikeUpstream() throws IOException {
        // A reasoning item carries no role; read as a message it became a user turn holding the model's
        // own earlier reasoning. Upstream's convert_responses_to_chatcmpl attaches it as
        // reasoning_content to the preceding assistant message, or to a new assistant message. The
        // sequence is a tool loop as a Responses client sends it back.
        JsonNode messages = ResponsesApiSupport.toOpenAiChatRequest(
                        read(
                                "{\"input\":["
                                        + "{\"type\":\"message\",\"role\":\"user\",\"content\":\"q\"},"
                                        + "{\"type\":\"reasoning\",\"summary\":[],\"content\":[{\"type\":\"reasoning_text\",\"text\":\"plan\"}]},"
                                        + "{\"type\":\"function_call\",\"call_id\":\"c1\",\"name\":\"f\",\"arguments\":\"{}\"},"
                                        + "{\"type\":\"function_call_output\",\"call_id\":\"c1\",\"output\":\"r\"},"
                                        + "{\"type\":\"reasoning\",\"summary\":[],\"content\":[{\"type\":\"reasoning_text\",\"text\":\"more\"}]},"
                                        + "{\"type\":\"reasoning\",\"summary\":[],\"encrypted_content\":\"x\"},"
                                        + "{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"42\"}]}]}"))
                .path("messages");
        for (JsonNode message : messages) {
            if ("user".equals(message.path("role").asText())) {
                assertThat(message.path("content").asText(), is("q"));
            }
        }
        assertThat(messages.size(), is(4));
        assertThat(messages.path(1).path("role").asText(), is("assistant"));
        assertThat(messages.path(1).path("reasoning_content").asText(), is("plan"));
        assertThat(messages.path(1).path("tool_calls").size(), is(1));
        assertThat(messages.path(2).path("role").asText(), is("tool"));
        assertThat(messages.path(3).path("role").asText(), is("assistant"));
        assertThat(messages.path(3).path("reasoning_content").asText(), is("more"));
        assertThat(messages.path(3).path("content").asText(), is("42"));
    }

    @Test
    public void functionCallWithoutArgumentsBecomesAnEmptyArgumentsObject() throws IOException {
        // Upstream parses every function.arguments of the history with json::parse, so an empty string
        // fails the whole request with 400; a call without arguments is "{}" (F166).
        for (String arguments :
                new String[] {"", ",\"arguments\":\"\"", ",\"arguments\":\"  \"", ",\"arguments\":null"}) {
            JsonNode messages = ResponsesApiSupport.toOpenAiChatRequest(read("{\"input\":["
                            + "{\"type\":\"function_call\",\"call_id\":\"c1\",\"name\":\"now\""
                            + arguments + "}]}"))
                    .path("messages");
            assertThat(
                    arguments,
                    messages.path(0)
                            .path("tool_calls")
                            .path(0)
                            .path("function")
                            .path("arguments")
                            .asText(),
                    is("{}"));
        }
    }

    @Test
    public void functionCallWithArgumentsThatAreNotAStringIsRejectedLikeUpstream() throws IOException {
        // arguments is a JSON string; an object read as text was "" and became "{}", so the model saw a
        // call without the arguments it was made with. upstream accepts a function_call only with string
        // arguments and answers 400 otherwise.
        for (String arguments : new String[] {"{\"city\":\"Paris\"}", "[1]", "3", "true"}) {
            IllegalArgumentException e = assertThrows(
                    IllegalArgumentException.class,
                    () -> ResponsesApiSupport.toOpenAiChatRequest(read("{\"input\":["
                            + "{\"type\":\"function_call\",\"call_id\":\"c1\",\"name\":\"f\",\"arguments\":"
                            + arguments + "}]}")),
                    arguments);
            assertThat(arguments, e.getMessage(), containsString("'arguments'"));
            assertThat(arguments, e.getMessage(), containsString("c1"));
        }
    }

    @Test
    public void inputItemOfAnUnknownTypeIsRejectedLikeUpstream() throws IOException {
        // An item type the translation does not know (Codex's custom_tool_call, item_reference, ...)
        // became an empty user message, so the model saw empty turns where its own calls had been.
        // upstream's convert_responses_to_chatcmpl answers 400 "Cannot determine type of 'item'".
        IllegalArgumentException e = assertThrows(
                IllegalArgumentException.class,
                () -> ResponsesApiSupport.toOpenAiChatRequest(read("{\"input\":["
                        + "{\"type\":\"message\",\"role\":\"user\",\"content\":\"q\"},"
                        + "{\"type\":\"custom_tool_call\",\"call_id\":\"c1\",\"name\":\"apply_patch\","
                        + "\"input\":\"*** Begin Patch\"}]}")));
        assertThat(e.getMessage(), containsString("Cannot determine type of 'item'"));
        assertThat(e.getMessage(), containsString("custom_tool_call"));
    }

    @Test
    public void inputItemWithoutATypeStillMapsToAMessage() throws IOException {
        // An input message may leave out its type (EasyInputMessage); it stays a chat message.
        JsonNode messages = ResponsesApiSupport.toOpenAiChatRequest(
                        read("{\"input\":[{\"role\":\"user\",\"content\":\"q\"}]}"))
                .path("messages");
        assertThat(messages.size(), is(1));
        assertThat(messages.path(0).path("role").asText(), is("user"));
        assertThat(messages.path(0).path("content").asText(), is("q"));
    }

    @Test
    public void refusalPartsOfTheHistoryAreKeptAsText() throws IOException {
        // A refusal part carries "refusal", not "text"; it was dropped, so the model never saw that it
        // had refused. Upstream turns it into a part its own parser rejects with 400 (common/chat.cpp
        // accepts only text and media markers); as text it is what the assistant said.
        JsonNode messages = ResponsesApiSupport.toOpenAiChatRequest(read("{\"input\":["
                        + "{\"type\":\"message\",\"role\":\"user\",\"content\":\"q\"},"
                        + "{\"type\":\"message\",\"role\":\"assistant\",\"content\":["
                        + "{\"type\":\"output_text\",\"text\":\"a\"},"
                        + "{\"type\":\"refusal\",\"refusal\":\"no\"}]},"
                        + "{\"type\":\"message\",\"role\":\"user\",\"content\":\"q2\"},"
                        + "{\"type\":\"message\",\"role\":\"assistant\",\"content\":["
                        + "{\"type\":\"refusal\",\"refusal\":\"never\"}]}]}"))
                .path("messages");

        assertThat(messages.path(1).path("content").asText(), is("a\nno"));
        assertThat(messages.path(3).path("content").asText(), is("never"));
    }

    @Test
    public void refusalPartsNextToAnImageAreKeptAsTextParts() throws IOException {
        JsonNode content = ResponsesApiSupport.toOpenAiChatRequest(read("{\"input\":["
                        + "{\"type\":\"message\",\"role\":\"assistant\",\"content\":["
                        + "{\"type\":\"input_image\",\"image_url\":\"data:image/png;base64,AA==\"},"
                        + "{\"type\":\"refusal\",\"refusal\":\"no\"}]}]}"))
                .path("messages")
                .path(0)
                .path("content");

        assertThat(content.path(1).path("type").asText(), is("text"));
        assertThat(content.path(1).path("text").asText(), is("no"));
    }

    @Test
    public void functionCallOutputArrayKeepsItsPartsLikeUpstream() throws IOException {
        // A tool result may be an array of input_text / input_image parts; upstream's
        // convert_responses_to_chatcmpl turns them into text / image_url parts of the tool message.
        JsonNode messages = ResponsesApiSupport.toOpenAiChatRequest(read("{\"input\":["
                        + "{\"type\":\"function_call\",\"call_id\":\"c1\",\"name\":\"f\",\"arguments\":\"{}\"},"
                        + "{\"type\":\"function_call_output\",\"call_id\":\"c1\",\"output\":["
                        + "{\"type\":\"input_text\",\"text\":\"sunny\"},"
                        + "{\"type\":\"input_image\",\"image_url\":\"data:image/png;base64,AA==\"}]}]}"))
                .path("messages");
        JsonNode tool = messages.get(1);
        assertThat(tool.path("role").asText(), is("tool"));
        assertThat(tool.path("tool_call_id").asText(), is("c1"));
        assertThat(tool.path("content").path(0).path("type").asText(), is("text"));
        assertThat(tool.path("content").path(0).path("text").asText(), is("sunny"));
        assertThat(tool.path("content").path(1).path("type").asText(), is("image_url"));
        assertThat(
                tool.path("content").path(1).path("image_url").path("url").asText(), is("data:image/png;base64,AA=="));
    }

    @Test
    public void inputImageWithoutAUrlIsRejectedLikeUpstream() throws IOException {
        // An input_image given by file_id carries no URL; it used to be dropped, so the model answered
        // the text as if no image had been sent. upstream's convert_responses_to_chatcmpl answers 400.
        IllegalArgumentException e = assertThrows(
                IllegalArgumentException.class,
                () -> ResponsesApiSupport.toOpenAiChatRequest(read("{\"input\":["
                        + "{\"type\":\"message\",\"role\":\"user\",\"content\":["
                        + "{\"type\":\"input_text\",\"text\":\"what\"},"
                        + "{\"type\":\"input_image\",\"file_id\":\"file-1\"}]}]}")));
        assertThat(e.getMessage(), containsString("'image_url' is required"));
        assertThat(e.getMessage(), containsString("file-1"));
    }

    /**
     * A content part of a message is one of the types upstream's {@code convert_responses_to_chatcmpl}
     * reads, with the field that type carries; anything else is refused with its message. Kept only
     * when it had a textual {@code text}, such a part was dropped, and the model answered the rest.
     */
    @Test
    public void aMessagePartOfAnotherTypeOrWithoutItsFieldIsRejectedLikeUpstream() throws IOException {
        String[][] refused = {
            {
                "user",
                "{\"type\":\"text\",\"text\":\"x\"}",
                "'type' must be one of 'input_text', 'input_image', or 'input_file'"
            },
            {"user", "{\"text\":\"x\"}", "'type' must be one of 'input_text', 'input_image', or 'input_file'"},
            {"system", "{\"type\":\"output_text\",\"text\":\"x\"}", "'type' must be one of 'input_text'"},
            {"user", "{\"type\":\"input_text\"}", "'Input text' requires 'text'"},
            {"developer", "{\"type\":\"input_text\",\"text\":1}", "'Input text' requires 'text'"},
            {"assistant", "{\"type\":\"summary_text\",\"text\":\"x\"}", "'type' must be one of 'output_text', 'refusal'"
            },
            {"assistant", "{\"type\":\"output_text\"}", "'Output text' requires 'text'"},
            {"assistant", "{\"type\":\"refusal\",\"text\":\"no\"}", "'Refusal' requires 'refusal'"},
        };
        for (String[] c : refused) {
            IllegalArgumentException e = assertThrows(
                    IllegalArgumentException.class,
                    () -> ResponsesApiSupport.toOpenAiChatRequest(read("{\"input\":[{\"type\":\"message\",\"role\":\""
                            + c[0] + "\",\"content\":[" + c[1] + "]}]}")),
                    c[0] + " " + c[1]);
            assertThat(c[0] + " " + c[1], e.getMessage(), containsString(c[2]));
        }
        // the types each role takes still pass: input_text for a user, output_text, input_text and
        // refusal for the assistant (and an image, which this translation keeps where upstream refuses)
        JsonNode messages = ResponsesApiSupport.toOpenAiChatRequest(read("{\"input\":["
                        + "{\"type\":\"message\",\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"q\"}]},"
                        + "{\"type\":\"message\",\"role\":\"assistant\",\"content\":["
                        + "{\"type\":\"output_text\",\"text\":\"a\"},{\"type\":\"input_text\",\"text\":\"b\"},"
                        + "{\"type\":\"refusal\",\"refusal\":\"c\"}]}]}"))
                .path("messages");
        assertThat(
                messages,
                is(read("[{\"role\":\"user\",\"content\":\"q\"},{\"role\":\"assistant\",\"content\":\"a\\nb\\nc\"}]")));
    }

    @Test
    public void toolOutputPartOfAnotherTypeIsRejectedLikeUpstream() throws IOException {
        // A tool result part other than input_text / input_image was skipped, so the tool message
        // reached the model empty; upstream refuses it with 400.
        IllegalArgumentException e = assertThrows(
                IllegalArgumentException.class,
                () -> ResponsesApiSupport.toOpenAiChatRequest(read("{\"input\":["
                        + "{\"type\":\"function_call_output\",\"call_id\":\"c1\",\"output\":["
                        + "{\"type\":\"output_text\",\"text\":\"x\"}]}]}")));
        assertThat(e.getMessage(), containsString("Output of tool call should be 'Input text' or 'Input image'"));
        assertThat(e.getMessage(), containsString("output_text"));
    }

    @Test
    public void toolOutputPartWithoutATypeIsRejectedLikeUpstream() throws IOException {
        IllegalArgumentException e = assertThrows(
                IllegalArgumentException.class,
                () -> ResponsesApiSupport.toOpenAiChatRequest(read("{\"input\":["
                        + "{\"type\":\"function_call_output\",\"call_id\":\"c1\",\"output\":["
                        + "{\"text\":\"x\"}]}]}")));
        assertThat(e.getMessage(), containsString("Output of tool call missing 'type' field"));
    }

    @Test
    public void toolOutputImageWithoutAUrlIsRejectedLikeUpstream() throws IOException {
        IllegalArgumentException e = assertThrows(
                IllegalArgumentException.class,
                () -> ResponsesApiSupport.toOpenAiChatRequest(read("{\"input\":["
                        + "{\"type\":\"function_call_output\",\"call_id\":\"c1\",\"output\":["
                        + "{\"type\":\"input_image\",\"file_id\":\"file-2\"}]}]}")));
        assertThat(e.getMessage(), containsString("'image_url' is required"));
        assertThat(e.getMessage(), containsString("file-2"));
    }

    @Test
    public void toolOutputImageInObjectFormKeepsItsUrl() throws IOException {
        // The message branch reads image_url as a string or as {url}; the tool-output branch read only
        // the string and dropped the object form. Both read it the same way now.
        JsonNode content = ResponsesApiSupport.toOpenAiChatRequest(read("{\"input\":["
                        + "{\"type\":\"function_call_output\",\"call_id\":\"c1\",\"output\":["
                        + "{\"type\":\"input_image\",\"image_url\":{\"url\":\"data:image/png;base64,AA==\"}}]}]}"))
                .path("messages")
                .path(0)
                .path("content");
        assertThat(content.path(0).path("type").asText(), is("image_url"));
        assertThat(content.path(0).path("image_url").path("url").asText(), is("data:image/png;base64,AA=="));
    }

    @Test
    public void consecutiveFunctionCallsJoinThePrecedingAssistantMessageLikeUpstream() throws IOException {
        // Parallel tool calls follow the assistant's text as separate items; upstream's
        // convert_responses_to_chatcmpl appends each to the preceding assistant message (merge_prev),
        // so the template sees one assistant turn with two tool calls.
        JsonNode messages = ResponsesApiSupport.toOpenAiChatRequest(read("{\"input\":["
                        + "{\"type\":\"message\",\"role\":\"user\",\"content\":\"weather?\"},"
                        + "{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"checking\"}]},"
                        + "{\"type\":\"function_call\",\"call_id\":\"c1\",\"name\":\"f\",\"arguments\":\"{}\"},"
                        + "{\"type\":\"function_call\",\"call_id\":\"c2\",\"name\":\"g\",\"arguments\":\"{}\"},"
                        + "{\"type\":\"function_call_output\",\"call_id\":\"c1\",\"output\":\"a\"},"
                        + "{\"type\":\"function_call_output\",\"call_id\":\"c2\",\"output\":\"b\"}]}"))
                .path("messages");
        assertThat(messages.size(), is(4));
        assertThat(messages.path(1).path("content").asText(), is("checking"));
        assertThat(messages.path(1).path("tool_calls").size(), is(2));
        assertThat(messages.path(1).path("tool_calls").path(1).path("id").asText(), is("c2"));
        assertThat(messages.path(2).path("role").asText(), is("tool"));
        assertThat(messages.path(3).path("role").asText(), is("tool"));
    }

    @Test
    public void anAssistantMessageJoinsThePrecedingAssistantTurnLikeUpstream() throws IOException {
        // Each earlier turn comes back as a reasoning item followed by the assistant's message item;
        // upstream's convert_responses_to_chatcmpl merges the message into the preceding assistant
        // message (merge_prev), so the template sees one turn with reasoning and answer.
        JsonNode messages = ResponsesApiSupport.toOpenAiChatRequest(read("{\"input\":["
                        + "{\"type\":\"message\",\"role\":\"user\",\"content\":\"q\"},"
                        + "{\"type\":\"reasoning\",\"summary\":[],\"content\":[{\"type\":\"reasoning_text\",\"text\":\"plan\"}]},"
                        + "{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"42\"}]},"
                        + "{\"type\":\"message\",\"role\":\"user\",\"content\":\"and?\"}]}"))
                .path("messages");
        assertThat(messages.size(), is(3));
        assertThat(messages.path(1).path("role").asText(), is("assistant"));
        assertThat(messages.path(1).path("reasoning_content").asText(), is("plan"));
        assertThat(messages.path(1).path("content").asText(), is("42"));
        assertThat(messages.path(2).path("content").asText(), is("and?"));
    }

    @Test
    public void requestMapsTheReasoningEffortLikeUpstream() throws IOException {
        // Upstream's Responses converter maps reasoning.effort to reasoning_effort, which the chat
        // parser reads ("none" switches the model's thinking off).
        JsonNode openAi =
                ResponsesApiSupport.toOpenAiChatRequest(read("{\"input\":\"hi\",\"reasoning\":{\"effort\":\"none\"}}"));
        assertThat(openAi.path("reasoning_effort").asText(), is("none"));
    }

    @Test
    public void responseCarriesTheReasoningAsAReasoningItemFirstLikeUpstream() throws IOException {
        // Upstream's to_json_oaicompat_resp emits the reasoning as the first output item,
        // {"type":"reasoning","content":[{"type":"reasoning_text","text":...}],"summary":[]}.
        JsonNode output = read(ResponsesApiSupport.toResponsesResponse(
                        "{\"choices\":[{\"message\":{\"content\":\"42\",\"reasoning_content\":\"6 times 7\"}}]}",
                        "m",
                        "resp_1"))
                .path("output");
        assertThat(output.size(), is(2));
        assertThat(output.get(0).path("type").asText(), is("reasoning"));
        assertThat(output.get(0).path("content").get(0).path("type").asText(), is("reasoning_text"));
        assertThat(output.get(0).path("content").get(0).path("text").asText(), is("6 times 7"));
        assertThat(output.get(0).path("summary").isArray(), is(true));
        assertThat(output.get(1).path("type").asText(), is("message"));
    }

    @Test
    public void toolCallOnlyResponseHasNoEmptyMessageItemLikeUpstreamAndTheStream() throws IOException {
        // upstream's to_json_oaicompat_resp adds a message item only when there is text, and the
        // streamed form (ResponsesStreamTranslator) opens one only on the first text delta; an empty
        // message beside the function calls made the blocking answer differ from both.
        String openAi = "{\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":\"\","
                + "\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"f\","
                + "\"arguments\":\"{}\"}}]},\"finish_reason\":\"tool_calls\"}]}";
        JsonNode output = read(ResponsesApiSupport.toResponsesResponse(openAi, "m", "resp_1"))
                .path("output");
        assertThat(output.size(), is(1));
        assertThat(output.get(0).path("type").asText(), is("function_call"));
    }

    @ParameterizedTest
    @CsvSource(
            delimiter = '|',
            value = {
                "top_k|40",
                "seed|7",
                "presence_penalty|0.2",
                "frequency_penalty|0.3",
                "stop|[\"END\"]",
                "chat_template_kwargs|{\"enable_thinking\":false}",
                "response_format|{\"type\":\"json_object\"}",
                "cache_prompt|false",
                "n_cache_reuse|64",
                "id_slot|1",
                "min_p|0.05",
                "typical_p|0.9",
                "repeat_penalty|1.1",
                "repetition_penalty|1.1",
                "repeat_last_n|32",
                "top_n_sigma|1.5",
                "xtc_probability|0.3",
                "xtc_threshold|0.2",
                "dynatemp_range|0.4",
                "dynatemp_exponent|1.2",
                "min_keep|2",
                "n_keep|8",
                "ignore_eos|true",
                "grammar|\"root ::= x\"",
                "json_schema|{\"type\":\"object\"}",
                "n_predict|16",
                "reasoning_budget_tokens|100",
                "thinking_budget_tokens|100",
                "logit_bias|{\"42\":-100}",
                "n_probs|3",
                "mirostat|2",
                "mirostat_tau|4.5",
                "mirostat_eta|0.2",
                "dry_multiplier|0.8",
                "dry_base|1.5",
                "dry_allowed_length|3",
                "dry_penalty_last_n|64",
                "dry_sequence_breakers|[\"END\"]",
                "samplers|[\"top_k\"]",
                "adaptive_target|0.6",
                "adaptive_decay|0.5",
                "backend_sampling|true",
                "t_max_predict_ms|1500",
                "n_discard|4",
                "n_indent|2",
                "reasoning_effort|\"low\"",
                "reasoning_budget_message|\"Time is up.\"",
                "reasoning_format|\"none\"",
                "add_generation_prompt|false",
                "continue_final_message|true",
                "lora|[{\"id\":0,\"scale\":0.5}]"
            })
    public void requestFieldsTheChatMapperReadsPassThroughLikeUpstream(String field, String json) throws IOException {
        // upstream's convert_responses_to_chatcmpl copies the whole body into the chat request; the
        // shared chat mapper reads these fields, so dropping them here changed the sampling silently.
        JsonNode value = read(json);
        com.fasterxml.jackson.databind.node.ObjectNode request =
                (com.fasterxml.jackson.databind.node.ObjectNode) read("{\"model\":\"m\",\"input\":\"hi\"}");
        request.set(field, value);
        assertThat(ResponsesApiSupport.toOpenAiChatRequest(request).path(field), is(value));
    }

    @Test
    public void theLlamaCppFieldsReachTheInferenceParametersAsOnTheChatRoute() throws IOException {
        // the allowlist and the shared chat mapper are two lists: until 2026-12-24 a Responses request with
        // mirostat, DRY, samplers, a time limit or a LoRA scale at its top level lost them without a word
        com.fasterxml.jackson.databind.node.ObjectNode chat = (com.fasterxml.jackson.databind.node.ObjectNode)
                read("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
                        + OpenAiRequestMapperTest.LLAMA_CPP_CHAT_FIELDS + "}");
        com.fasterxml.jackson.databind.node.ObjectNode responses = (com.fasterxml.jackson.databind.node.ObjectNode)
                read("{\"input\":\"hi\"," + OpenAiRequestMapperTest.LLAMA_CPP_CHAT_FIELDS + "}");
        chat.remove(java.util.Arrays.asList(
                "post_sampling_probs", "return_tokens", "timings_per_token", "sse_ping_interval", "preserved_tokens"));

        OpenAiRequestMapper mapper = new OpenAiRequestMapper();
        assertThat(
                read(mapper.toInferenceParameters(ResponsesApiSupport.toOpenAiChatRequest(responses))
                        .toJson()),
                is(read(mapper.toInferenceParameters(chat).toJson())));
    }

    @Test
    public void theReasoningObjectWinsOverTheChatField() throws IOException {
        // as upstream, whose converter writes reasoning.effort over the copied body
        assertThat(
                ResponsesApiSupport.toOpenAiChatRequest(read(
                                "{\"input\":\"hi\",\"reasoning_effort\":\"low\",\"reasoning\":{\"effort\":\"high\"}}"))
                        .path("reasoning_effort")
                        .asText(),
                is("high"));
    }

    @Test
    public void textFormatJsonSchemaBecomesTheChatResponseFormat() throws IOException {
        // Responses carries structured output in text.format, chat in response_format with the schema
        // nested under json_schema; without the translation the schema was ignored.
        JsonNode openAi = ResponsesApiSupport.toOpenAiChatRequest(read("{\"model\":\"m\",\"input\":\"hi\","
                + "\"text\":{\"format\":{\"type\":\"json_schema\",\"name\":\"answer\",\"strict\":true,"
                + "\"schema\":{\"type\":\"object\"}}}}"));
        JsonNode responseFormat = openAi.path("response_format");
        assertThat(responseFormat.path("type").asText(), is("json_schema"));
        assertThat(responseFormat.path("json_schema").path("name").asText(), is("answer"));
        assertThat(
                responseFormat.path("json_schema").path("schema").path("type").asText(), is("object"));
        assertThat(responseFormat.path("json_schema").path("strict").asBoolean(false), is(true));
    }

    @Test
    public void textFormatJsonObjectBecomesTheChatResponseFormat() throws IOException {
        JsonNode openAi = ResponsesApiSupport.toOpenAiChatRequest(
                read("{\"model\":\"m\",\"input\":\"hi\",\"text\":{\"format\":{\"type\":\"json_object\"}}}"));
        assertThat(openAi.path("response_format").path("type").asText(), is("json_object"));
    }

    @Test
    public void textFormatTextLeavesTheResponseFormatOut() throws IOException {
        JsonNode openAi = ResponsesApiSupport.toOpenAiChatRequest(
                read("{\"model\":\"m\",\"input\":\"hi\",\"text\":{\"format\":{\"type\":\"text\"}}}"));
        assertThat(openAi.has("response_format"), is(false));
    }

    @Test
    public void textFormatJsonSchemaKeepsEveryKeyButItsType() throws IOException {
        // upstream nests the whole format object (llama.cpp b12240), so a key this code does not know
        // reaches the chat parser as it would there
        JsonNode jsonSchema = ResponsesApiSupport.toOpenAiChatRequest(read("{\"model\":\"m\",\"input\":\"hi\","
                        + "\"text\":{\"format\":{\"type\":\"json_schema\",\"name\":\"answer\","
                        + "\"description\":\"d\",\"future_key\":1,\"schema\":{\"type\":\"object\"}}}}"))
                .path("response_format")
                .path("json_schema");
        assertThat(jsonSchema.has("type"), is(false));
        assertThat(jsonSchema.path("description").asText(), is("d"));
        assertThat(jsonSchema.path("future_key").asInt(), is(1));
    }

    @Test
    public void textFormatReplacesAResponseFormatBesideIt() throws IOException {
        JsonNode openAi = ResponsesApiSupport.toOpenAiChatRequest(read("{\"model\":\"m\",\"input\":\"hi\","
                + "\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"other\"}},"
                + "\"text\":{\"format\":{\"type\":\"json_object\"}}}"));
        assertThat(openAi.path("response_format").path("type").asText(), is("json_object"));
        assertThat(openAi.path("response_format").has("json_schema"), is(false));
    }

    @Test
    public void aTextOrFormatThatIsNoObjectAndAnUnknownFormatTypeAreRefused() {
        for (String text : new String[] {"\"plain\"", "{\"format\":\"json\"}", "{\"format\":{\"type\":\"xml\"}}"}) {
            IllegalArgumentException e = assertThrows(
                    IllegalArgumentException.class,
                    () -> ResponsesApiSupport.toOpenAiChatRequest(
                            read("{\"model\":\"m\",\"input\":\"hi\",\"text\":" + text + "}")),
                    text);
            assertThat(e.getMessage(), containsString("text"));
        }
    }

    @Test
    public void extraParamsAreMergedIntoTheChatRequestLast() throws IOException {
        // llama.cpp parameters the Responses API has no field for (llama.cpp b12022)
        JsonNode openAi = ResponsesApiSupport.toOpenAiChatRequest(read("{\"model\":\"m\",\"input\":\"hi\","
                + "\"temperature\":0.9,\"max_output_tokens\":7,"
                + "\"extra_params\":{\"seed\":42,\"mirostat\":2,\"temperature\":0.1,\"max_tokens\":3}}"));
        assertThat(openAi.path("seed").asInt(), is(42));
        assertThat(openAi.path("mirostat").asInt(), is(2));
        assertThat(openAi.path("temperature").asDouble(), is(0.1));
        assertThat(openAi.path("max_tokens").asInt(), is(3));
        assertThat(openAi.has("extra_params"), is(false));
    }

    @Test
    public void extraParamsThatAreNoObjectAreDropped() throws IOException {
        JsonNode openAi = ResponsesApiSupport.toOpenAiChatRequest(
                read("{\"model\":\"m\",\"input\":\"hi\",\"extra_params\":[1,2]}"));
        assertThat(openAi.has("extra_params"), is(false));
    }

    @Test
    public void toolChoiceNamingAFunctionIsForwardedInTheChatShapeNextToEveryTool() throws IOException {
        // Responses names a tool as {"type":"function","name":...}; the chat side nests the name. Every tool
        // goes along (see OpenAiRequestMapperTest).
        JsonNode openAi = ResponsesApiSupport.toOpenAiChatRequest(read("{\"model\":\"m\",\"input\":\"hi\","
                + "\"tools\":[{\"type\":\"function\",\"name\":\"f\",\"parameters\":{\"type\":\"object\"}},"
                + "{\"type\":\"function\",\"name\":\"g\",\"parameters\":{\"type\":\"object\"}}],"
                + "\"tool_choice\":{\"type\":\"function\",\"name\":\"g\"}}"));
        assertThat(openAi.path("tools").size(), is(2));
        assertThat(openAi.path("tool_choice").toString(), is("{\"type\":\"function\",\"function\":{\"name\":\"g\"}}"));
    }

    @Test
    public void toolChoiceNamingAnUnknownFunctionIsRejected() throws IOException {
        IllegalArgumentException e = assertThrows(
                IllegalArgumentException.class,
                () -> ResponsesApiSupport.toOpenAiChatRequest(read("{\"model\":\"m\",\"input\":\"hi\","
                        + "\"tools\":[{\"type\":\"function\",\"name\":\"f\"}],"
                        + "\"tool_choice\":{\"type\":\"function\",\"name\":\"g\"}}")));
        assertThat(e.getMessage(), containsString("tool_choice names unknown tool 'g'"));
    }

    @Test
    public void toolChoiceOfTypeFunctionWithoutANameIsRejected() throws IOException {
        IllegalArgumentException e = assertThrows(
                IllegalArgumentException.class,
                () -> ResponsesApiSupport.toOpenAiChatRequest(read("{\"model\":\"m\",\"input\":\"hi\","
                        + "\"tools\":[{\"type\":\"function\",\"name\":\"f\"}],"
                        + "\"tool_choice\":{\"type\":\"function\"}}")));
        assertThat(e.getMessage(), containsString("tool_choice of type 'function' needs the function's 'name'"));
    }

    @Test
    public void aToolChoiceObjectOfAnotherTypeIsRefused() {
        // mcp and the hosted tools cannot be expressed as a set of the request's functions; the object
        // was dropped and the request ran as "auto".
        for (String type : new String[] {"mcp", "file_search", "custom"}) {
            IllegalArgumentException e = assertThrows(
                    IllegalArgumentException.class,
                    () -> ResponsesApiSupport.toOpenAiChatRequest(read("{\"model\":\"m\",\"input\":\"hi\","
                            + "\"tools\":[{\"type\":\"function\",\"name\":\"f\"}],"
                            + "\"tool_choice\":{\"type\":\"" + type + "\"}}")),
                    type);
            assertThat(
                    e.getMessage(),
                    is("tool_choice type '" + type
                            + "' is not supported; use auto, none, required, a function or allowed_tools"));
        }
    }

    @Test
    public void allowedToolsIsForwardedInTheChatShapeNextToEveryTool() throws IOException {
        // The Responses shape of allowed_tools: mode and tools at the top level, a tool named by "name".
        JsonNode openAi = ResponsesApiSupport.toOpenAiChatRequest(read("{\"model\":\"m\",\"input\":\"hi\","
                + "\"tools\":[{\"type\":\"function\",\"name\":\"f\"},{\"type\":\"function\",\"name\":\"g\"},"
                + "{\"type\":\"function\",\"name\":\"h\"}],"
                + "\"tool_choice\":{\"type\":\"allowed_tools\",\"mode\":\"auto\","
                + "\"tools\":[{\"type\":\"function\",\"name\":\"h\"},{\"type\":\"function\",\"name\":\"f\"}]}}"));
        assertThat(openAi.path("tools").size(), is(3));
        assertThat(
                openAi.path("tool_choice").toString(),
                is("{\"type\":\"allowed_tools\",\"allowed_tools\":{\"mode\":\"auto\",\"tools\":["
                        + "{\"type\":\"function\",\"function\":{\"name\":\"h\"}},"
                        + "{\"type\":\"function\",\"function\":{\"name\":\"f\"}}]}}"));
    }

    @Test
    public void allowedToolsNamingAnUnknownFunctionIsRejected() throws IOException {
        IllegalArgumentException e = assertThrows(
                IllegalArgumentException.class,
                () -> ResponsesApiSupport.toOpenAiChatRequest(read("{\"model\":\"m\",\"input\":\"hi\","
                        + "\"tools\":[{\"type\":\"function\",\"name\":\"f\"}],"
                        + "\"tool_choice\":{\"type\":\"allowed_tools\",\"mode\":\"required\","
                        + "\"tools\":[{\"type\":\"function\",\"name\":\"g\"}]}}")));
        assertThat(e.getMessage(), is("tool_choice names unknown tool 'g'"));
    }

    @Test
    public void aToolChoiceThatNamesToolsIsRefusedWithoutFunctionTools() throws IOException {
        // llama.cpp refuses a named choice no supplied tool matches; without tools the translation dropped it
        for (String tools : new String[] {"", ",\"tools\":[]", ",\"tools\":[{\"type\":\"web_search\"}]"}) {
            String request = "{\"model\":\"m\",\"input\":\"hi\"" + tools
                    + ",\"tool_choice\":{\"type\":\"function\",\"name\":\"f\"}}";
            IllegalArgumentException e = assertThrows(
                    IllegalArgumentException.class,
                    () -> ResponsesApiSupport.toOpenAiChatRequest(read(request)),
                    request);
            assertThat(request, e.getMessage(), is("tool_choice names unknown tool 'f'"));
        }
        JsonNode openAi = ResponsesApiSupport.toOpenAiChatRequest(
                read("{\"model\":\"m\",\"input\":\"hi\",\"tool_choice\":\"required\"}"));
        assertThat(openAi.has("tool_choice"), is(false));
    }

    @Test
    public void previousResponseIdIsRejectedLikeUpstream() throws IOException {
        // There is no response store: answering a turn that continues by previous_response_id without
        // its history would silently answer something else. upstream rejects it with a 400.
        IllegalArgumentException e = assertThrows(
                IllegalArgumentException.class,
                () -> ResponsesApiSupport.toOpenAiChatRequest(
                        read("{\"model\":\"m\",\"input\":\"and then?\",\"previous_response_id\":\"resp_1\"}")));
        assertThat(e.getMessage(), containsString("previous_response_id"));
    }

    @Test
    public void responseCarriesTheCurrentUnixTimeAsCreatedAt() throws IOException {
        long before = System.currentTimeMillis() / 1000L;

        JsonNode response = read(ResponsesApiSupport.toResponsesResponse("{}", "m", "resp_1"));

        long createdAt = response.path("created_at").asLong();
        long after = System.currentTimeMillis() / 1000L;
        assertThat(createdAt, both(greaterThanOrEqualTo(before)).and(lessThanOrEqualTo(after)));
    }

    @Test
    public void isStreamingDefaultsFalse() throws IOException {
        assertThat(ResponsesApiSupport.isStreaming(read("{}")), is(false));
        assertThat(ResponsesApiSupport.isStreaming(read("{\"stream\":true}")), is(true));
    }

    @Test
    public void requestMapsInstructionsStringInputAndTools() throws IOException {
        JsonNode openAi = ResponsesApiSupport.toOpenAiChatRequest(read("{\"model\":\"m\","
                + "\"instructions\":\"be brief\",\"input\":\"hi\",\"max_output_tokens\":32,"
                + "\"tools\":[{\"type\":\"function\",\"name\":\"f\",\"parameters\":{\"type\":\"object\"}}]}"));
        assertThat(openAi.path("messages").get(0).path("role").asText(), is("system"));
        assertThat(openAi.path("messages").get(0).path("content").asText(), is("be brief"));
        assertThat(openAi.path("messages").get(1).path("role").asText(), is("user"));
        assertThat(openAi.path("messages").get(1).path("content").asText(), is("hi"));
        // max_output_tokens -> max_tokens.
        assertThat(openAi.path("max_tokens").asInt(), is(32));
        // Responses function tool (flat) -> OpenAI nested function tool.
        assertThat(openAi.path("tools").get(0).path("function").path("name").asText(), is("f"));
        assertThat(
                openAi.path("tools")
                        .get(0)
                        .path("function")
                        .path("parameters")
                        .path("type")
                        .asText(),
                is("object"));
    }

    @Test
    public void requestMapsInputArrayMessageAndFunctionCallItems() throws IOException {
        String responses = "{\"input\":["
                + "{\"type\":\"message\",\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"q\"}]},"
                + "{\"type\":\"function_call\",\"call_id\":\"c1\",\"name\":\"f\",\"arguments\":\"{}\"},"
                + "{\"type\":\"function_call_output\",\"call_id\":\"c1\",\"output\":\"ok\"}]}";
        JsonNode openAi = ResponsesApiSupport.toOpenAiChatRequest(read(responses));
        assertThat(openAi.path("messages").get(0).path("content").asText(), is("q"));
        // function_call -> assistant tool_calls
        JsonNode toolCall = openAi.path("messages").get(1).path("tool_calls").get(0);
        assertThat(toolCall.path("id").asText(), is("c1"));
        assertThat(toolCall.path("function").path("name").asText(), is("f"));
        // function_call_output -> role:"tool" message
        assertThat(openAi.path("messages").get(2).path("role").asText(), is("tool"));
        assertThat(openAi.path("messages").get(2).path("tool_call_id").asText(), is("c1"));
        assertThat(openAi.path("messages").get(2).path("content").asText(), is("ok"));
    }

    @Test
    public void requestTurnsInputImagePartsIntoImageUrlParts() throws IOException {
        String responses = "{\"input\":[{\"type\":\"message\",\"role\":\"user\",\"content\":["
                + "{\"type\":\"input_text\",\"text\":\"what is this?\"},"
                + "{\"type\":\"input_image\",\"image_url\":\"data:image/png;base64,iVBORw0K\"}]}]}";
        JsonNode content = ResponsesApiSupport.toOpenAiChatRequest(read(responses))
                .path("messages")
                .get(0)
                .path("content");
        assertThat(content.isArray(), is(true));
        assertThat(content.get(0).path("type").asText(), is("text"));
        assertThat(content.get(0).path("text").asText(), is("what is this?"));
        assertThat(content.get(1).path("type").asText(), is("image_url"));
        assertThat(content.get(1).path("image_url").path("url").asText(), is("data:image/png;base64,iVBORw0K"));
    }

    @Test
    public void requestWithoutInstructionsHasNoSystemMessage() throws IOException {
        JsonNode openAi = ResponsesApiSupport.toOpenAiChatRequest(read("{\"input\":\"hi\"}"));
        // First (and only) message is the user input — no leading system message.
        assertThat(openAi.path("messages").size(), is(1));
        assertThat(openAi.path("messages").get(0).path("role").asText(), is("user"));
        assertThat(openAi.path("messages").get(0).path("content").asText(), is("hi"));
    }

    @Test
    public void requestMapsAssistantMessageItemAndSkipsNonFunctionTools() throws IOException {
        JsonNode openAi = ResponsesApiSupport.toOpenAiChatRequest(read("{\"input\":["
                + "{\"type\":\"message\",\"role\":\"assistant\","
                + "\"content\":[{\"type\":\"output_text\",\"text\":\"prior\"}]}],"
                + "\"tools\":[{\"type\":\"web_search\"},{\"type\":\"function\",\"name\":\"f\"}]}"));
        assertThat(openAi.path("messages").get(0).path("role").asText(), is("assistant"));
        assertThat(openAi.path("messages").get(0).path("content").asText(), is("prior"));
        // Only the function tool survives; the non-function (web_search) tool is dropped.
        assertThat(openAi.path("tools").size(), is(1));
        assertThat(openAi.path("tools").get(0).path("function").path("name").asText(), is("f"));
    }

    @Test
    public void responseCutOffAtTheTokenLimitIsIncomplete() throws IOException {
        // finish_reason "length" is a cut-off answer; it was reported as "completed", so a client that hit
        // max_output_tokens could not tell. The Responses status for it is "incomplete".
        String openAi = "{\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":\"hel\"},"
                + "\"finish_reason\":\"length\"}]}";
        JsonNode out = read(ResponsesApiSupport.toResponsesResponse(openAi, "m", "resp_1"));
        assertThat(out.path("status").asText(), is("incomplete"));
        assertThat(out.path("incomplete_details").path("reason").asText(), is("max_output_tokens"));
        assertThat(out.path("output").path(0).path("status").asText(), is("incomplete"));
        assertThat(out.has("completed_at") && out.path("completed_at").isNull(), is(true));
    }

    /** One tool call of a chat message. */
    private static String toolCall(String id) {
        return "{\"id\":\"" + id + "\",\"type\":\"function\",\"function\":{\"name\":\"f\",\"arguments\":\"{\"}}";
    }

    @Test
    public void theItemACutFellIntoIsIncompleteAndTheOnesBeforeItAreCompleted() throws IOException {
        // As upstream since b13236 (#31638): the message was incomplete also with tool calls after it, a tool
        // call never and the reasoning never.
        String[][] cases = {
            {"\"reasoning_content\":\"r\"", "incomplete"},
            {"\"reasoning_content\":\"r\",\"content\":\"hel\"", "completed incomplete"},
            {
                "\"reasoning_content\":\"r\",\"content\":\"hel\",\"tool_calls\":[" + toolCall("a") + "," + toolCall("b")
                        + "]",
                "completed completed completed incomplete"
            }
        };
        for (String[] c : cases) {
            for (String finish : new String[] {"length", "stop"}) {
                JsonNode out = read(ResponsesApiSupport.toResponsesResponse(
                        "{\"choices\":[{\"message\":{\"role\":\"assistant\"," + c[0] + "},\"finish_reason\":\"" + finish
                                + "\"}]}",
                        "m",
                        "resp_1"));
                StringBuilder statuses = new StringBuilder();
                for (JsonNode item : out.path("output")) {
                    statuses.append(statuses.length() == 0 ? "" : " ")
                            .append(item.path("status").asText());
                }
                String expected = "length".equals(finish) ? c[1] : c[1].replace("incomplete", "completed");
                assertThat(c[0] + " " + finish, statuses.toString(), is(expected));
            }
        }
    }

    @Test
    public void responseWrapsOutputMessageWithOutputTextAndUsage() throws IOException {
        String openAi = "{\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":\"hello\"},"
                + "\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":1,"
                + "\"prompt_tokens_details\":{\"cached_tokens\":3}}}";
        JsonNode out = read(ResponsesApiSupport.toResponsesResponse(openAi, "m", "resp_1"));
        assertThat(out.path("object").asText(), is("response"));
        assertThat(out.path("status").asText(), is("completed"));
        assertThat(
                out.has("incomplete_details") && out.path("incomplete_details").isNull(), is(true));
        assertThat(
                out.path("completed_at").asLong(),
                greaterThanOrEqualTo(out.path("created_at").asLong()));
        JsonNode messageItem = out.path("output").get(0);
        assertThat(messageItem.path("type").asText(), is("message"));
        assertThat(messageItem.path("content").get(0).path("type").asText(), is("output_text"));
        assertThat(messageItem.path("content").get(0).path("text").asText(), is("hello"));
        assertThat(out.path("usage").path("input_tokens").asInt(), is(4));
        assertThat(out.path("usage").path("total_tokens").asInt(), is(5));
        assertThat(
                out.path("usage")
                        .path("input_tokens_details")
                        .path("cached_tokens")
                        .asInt(),
                is(3));
    }

    @Test
    public void responseEmitsFunctionCallItemsForToolCalls() throws IOException {
        String openAi = "{\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":\"\","
                + "\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"f\","
                + "\"arguments\":\"{\\\"a\\\":1}\"}}]},\"finish_reason\":\"tool_calls\"}]}";
        JsonNode out = read(ResponsesApiSupport.toResponsesResponse(openAi, "m", "resp_1"));
        // The function_call item is the only output item: upstream adds a message item only for text.
        JsonNode functionCall = out.path("output").get(0);
        assertThat(functionCall.path("type").asText(), is("function_call"));
        assertThat(functionCall.path("call_id").asText(), is("c1"));
        assertThat(functionCall.path("name").asText(), is("f"));
        assertThat(functionCall.path("arguments").asText(), is("{\"a\":1}"));
    }

    @Test
    public void requestForwardsToolChoiceAndParallelToolCalls() throws IOException {
        // The Responses API uses the same tool_choice + parallel_tool_calls fields as chat.
        JsonNode openAi = ResponsesApiSupport.toOpenAiChatRequest(read("{\"model\":\"m\",\"input\":\"hi\","
                + "\"tools\":[{\"type\":\"function\",\"name\":\"f\",\"parameters\":{\"type\":\"object\"}}],"
                + "\"tool_choice\":\"required\",\"parallel_tool_calls\":false,\"prompt_hints\":false}"));
        assertThat(openAi.path("tool_choice").asText(), is("required"));
        assertThat(openAi.path("parallel_tool_calls").isBoolean(), is(true));
        assertThat(openAi.path("parallel_tool_calls").asBoolean(), is(false));
        // llama.cpp's own field next to them (b13625), which its converter keeps on this route too
        assertThat(openAi.path("prompt_hints").asBoolean(true), is(false));
    }

    @Test
    public void requestOmitsToolChoiceAndParallelToolCallsWhenAbsent() throws IOException {
        JsonNode openAi = ResponsesApiSupport.toOpenAiChatRequest(read("{\"model\":\"m\",\"input\":\"hi\","
                + "\"tools\":[{\"type\":\"function\",\"name\":\"f\",\"parameters\":{\"type\":\"object\"}}]}"));
        assertThat(openAi.has("tool_choice"), is(false));
        assertThat(openAi.has("parallel_tool_calls"), is(false));
    }

    @Test
    public void aSamplingFieldThatIsNotANumberIsRefused() throws IOException {
        // upstream's converter copies the whole body and its schema refuses a string in a number field
        // (Field 'temperature': type must be number); the translation dropped temperature, top_p and
        // max_output_tokens without a word, so the request ran with the server's defaults and no cap.
        String[][] fields = {{"temperature", "temperature"}, {"top_p", "top_p"}, {"max_output_tokens", "max_tokens"}};
        for (String[] field : fields) {
            JsonNode request = MAPPER.readTree("{\"input\":\"hi\",\"" + field[0] + "\":\"1\"}");
            IllegalArgumentException e = assertThrows(
                    IllegalArgumentException.class, () -> ResponsesApiSupport.toOpenAiChatRequest(request), field[0]);
            assertThat(e.getMessage(), is("Field '" + field[0] + "': type must be number, but is string"));
        }
    }

    /**
     * An assistant message item with an image after an assistant text message: the item joins the
     * preceding assistant message (upstream's {@code merge_prev}), whose text becomes the first part
     * of the joined content array, followed by the item's parts in order.
     *
     * <p>Upstream's {@code convert_responses_to_chatcmpl} refuses an {@code input_image} in an
     * assistant message ("'type' must be one of 'output_text' or 'refusal'"); this translation keeps
     * it, and the chat parser loads media from every message. The shape of the merge is upstream's.
     */
    @Test
    public void anAssistantImageItemJoinsThePrecedingAssistantTextAsParts() throws IOException {
        // arrange
        JsonNode request = read("{\"input\":["
                + "{\"type\":\"message\",\"role\":\"user\",\"content\":\"q\"},"
                + "{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"a\"}]},"
                + "{\"type\":\"message\",\"role\":\"assistant\",\"content\":["
                + "{\"type\":\"input_image\",\"image_url\":\"data:image/png;base64,AA==\"},"
                + "{\"type\":\"output_text\",\"text\":\"b\"}]}]}");

        // act
        JsonNode messages = ResponsesApiSupport.toOpenAiChatRequest(request).path("messages");

        // assert
        assertThat(
                messages,
                is(read("[{\"role\":\"user\",\"content\":\"q\"},"
                        + "{\"role\":\"assistant\",\"content\":["
                        + "{\"type\":\"text\",\"text\":\"a\"},"
                        + "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,AA==\"}},"
                        + "{\"type\":\"text\",\"text\":\"b\"}]}]")));
    }

    /**
     * The other order: an assistant text item after an assistant message whose content is already a
     * part array appends its text as one more part.
     */
    @Test
    public void anAssistantTextItemJoinsThePrecedingAssistantPartsAsOneMorePart() throws IOException {
        // arrange
        JsonNode request = read(
                "{\"input\":["
                        + "{\"type\":\"message\",\"role\":\"assistant\",\"content\":["
                        + "{\"type\":\"input_image\",\"image_url\":{\"url\":\"https://example.com/a.png\"}}]},"
                        + "{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"b\"}]}]}");

        // act
        JsonNode messages = ResponsesApiSupport.toOpenAiChatRequest(request).path("messages");

        // assert
        assertThat(
                messages,
                is(read("[{\"role\":\"assistant\",\"content\":["
                        + "{\"type\":\"image_url\",\"image_url\":{\"url\":\"https://example.com/a.png\"}},"
                        + "{\"type\":\"text\",\"text\":\"b\"}]}]")));
    }

    /** An assistant item without text adds no empty text part to a preceding part array. */
    @Test
    public void anEmptyAssistantItemAddsNoPartToAPrecedingPartArray() throws IOException {
        // arrange
        JsonNode request = read("{\"input\":["
                + "{\"type\":\"message\",\"role\":\"assistant\",\"content\":["
                + "{\"type\":\"input_image\",\"image_url\":\"data:image/png;base64,AA==\"}]},"
                + "{\"type\":\"message\",\"role\":\"assistant\",\"content\":[]}]}");

        // act
        JsonNode messages = ResponsesApiSupport.toOpenAiChatRequest(request).path("messages");

        // assert
        assertThat(
                messages,
                is(read("[{\"role\":\"assistant\",\"content\":["
                        + "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,AA==\"}}]}]")));
    }

    /**
     * A reasoning item after an assistant message becomes that message's {@code reasoning_content},
     * as upstream's {@code merge_prev} sets it on the preceding assistant message, rather than a new
     * assistant turn.
     */
    @Test
    public void aReasoningItemAfterAnAssistantMessageJoinsItLikeUpstream() throws IOException {
        // arrange
        JsonNode request = read("{\"input\":["
                + "{\"type\":\"message\",\"role\":\"user\",\"content\":\"q\"},"
                + "{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"42\"}]},"
                + "{\"type\":\"reasoning\",\"summary\":[],\"content\":[{\"type\":\"reasoning_text\",\"text\":\"plan\"}]},"
                + "{\"type\":\"message\",\"role\":\"user\",\"content\":\"and?\"}]}");

        // act
        JsonNode messages = ResponsesApiSupport.toOpenAiChatRequest(request).path("messages");

        // assert
        assertThat(
                messages,
                is(read("[{\"role\":\"user\",\"content\":\"q\"},"
                        + "{\"role\":\"assistant\",\"content\":\"42\",\"reasoning_content\":\"plan\"},"
                        + "{\"role\":\"user\",\"content\":\"and?\"}]")));
    }

    /** As upstream, a second reasoning item on the same assistant message replaces the first. */
    @Test
    public void aSecondReasoningItemOnTheSameAssistantMessageReplacesTheFirstLikeUpstream() throws IOException {
        // arrange
        JsonNode request = read(
                "{\"input\":["
                        + "{\"type\":\"message\",\"role\":\"assistant\",\"content\":\"42\"},"
                        + "{\"type\":\"reasoning\",\"summary\":[],\"content\":[{\"type\":\"reasoning_text\",\"text\":\"first\"}]},"
                        + "{\"type\":\"reasoning\",\"summary\":[],\"content\":[{\"type\":\"reasoning_text\",\"text\":\"second\"}]}]}");

        // act
        JsonNode messages = ResponsesApiSupport.toOpenAiChatRequest(request).path("messages");

        // assert
        assertThat(
                messages, is(read("[{\"role\":\"assistant\",\"content\":\"42\",\"reasoning_content\":\"second\"}]")));
    }

    /**
     * A function tool with {@code defer_loading} keeps it in its function, where upstream's
     * convert_responses_tools puts every field of the tool and the chat parser reads it (TODO O5).
     */
    @Test
    void aDeferredFunctionToolKeepsDeferLoading() throws IOException {
        ObjectNode openAi = ResponsesApiSupport.toOpenAiChatRequest(MAPPER.readTree("{\"input\":\"hi\","
                + "\"tools\":[{\"type\":\"function\",\"name\":\"search\",\"parameters\":{\"type\":\"object\"}},"
                + "{\"type\":\"function\",\"name\":\"weather\",\"parameters\":{\"type\":\"object\"},"
                + "\"defer_loading\":true}]}"));
        assertThat(openAi.path("tools").path(0).path("function").has("defer_loading"), is(false));
        assertThat(
                openAi.path("tools")
                        .path(1)
                        .path("function")
                        .path("defer_loading")
                        .asBoolean(false),
                is(true));
    }
}
