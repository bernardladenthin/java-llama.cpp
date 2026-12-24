// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.server;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.closeTo;
import static org.hamcrest.Matchers.containsString;
import static org.hamcrest.Matchers.is;
import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.IOException;
import net.ladenthin.llama.parameters.InferenceParameters;
import org.junit.jupiter.api.Test;

/**
 * Unit tests for {@link OpenAiRequestMapper}. Pure mapping — no model or native library.
 *
 * <p>Assertions parse {@link InferenceParameters#toString()} (the JSON sent to native) and check the
 * field names the binding actually reads.
 */
public class OpenAiRequestMapperTest {

    private static final ObjectMapper MAPPER = new ObjectMapper();
    private final OpenAiRequestMapper mapper = new OpenAiRequestMapper();

    private JsonNode mapAndSerialize(String requestJson) throws IOException {
        InferenceParameters params = mapper.toInferenceParameters(MAPPER.readTree(requestJson));
        return MAPPER.readTree(params.toJson());
    }

    @Test
    public void logitBiasAndNProbsAreForwarded() throws IOException {
        // Upstream reads logit_bias (OpenAI's object form included) and n_probs from the request; the
        // mapper dropped them, so a client's banned token was generated anyway.
        JsonNode chat = mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
                + "\"logit_bias\":{\"15043\":-100,\"2\":false},\"n_probs\":3}");
        assertThat(chat.path("logit_bias").path("15043").asInt(), is(-100));
        assertThat(chat.path("logit_bias").path("2").asBoolean(true), is(false));
        assertThat(chat.path("n_probs").asInt(), is(3));

        JsonNode pairs =
                mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"logit_bias\":[[7,1.5]]}");
        assertThat(pairs.path("logit_bias").path(0).path(1).asDouble(), closeTo(1.5, 1e-9));
    }

    @Test
    public void verboseIsForwarded() throws IOException {
        // upstream's "verbose" adds __verbose to the answer, which carries the matched stop word (F183)
        JsonNode chat = mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"verbose\":true}");
        assertThat(chat.path("verbose").asBoolean(false), is(true));
        JsonNode without = mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
        assertThat(without.has("verbose"), is(false));
    }

    @Test
    public void responseFieldsAreForwarded() throws IOException {
        // upstream's projection of the native result, which also narrows __verbose
        JsonNode chat = mapAndSerialize(
                "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"response_fields\":[\"stopping_word\"]}");
        assertThat(chat.path("response_fields").size(), is(1));
        assertThat(chat.path("response_fields").path(0).asText(), is("stopping_word"));
        JsonNode without = mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
        assertThat(without.has("response_fields"), is(false));
    }

    @Test
    public void responseFieldsThatAreNotStringsAreRefused() {
        assertThrows(
                IllegalArgumentException.class,
                () -> mapAndSerialize(
                        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"response_fields\":[1]}"));
        assertThrows(
                IllegalArgumentException.class,
                () -> mapAndSerialize(
                        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"response_fields\":\"stopping_word\"}"));
    }

    @Test
    public void moreThanOneChoiceIsRefusedBecauseOneAnswerComesBack() throws IOException {
        // Upstream reads "n" as n_cmpl; the chat paths return one answer, so n > 1 silently gave one.
        assertThrows(
                IllegalArgumentException.class,
                () -> mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"n\":2}"));
        assertDoesNotThrow(() -> mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"n\":1}"));
    }

    @Test
    public void zeroOrNegativeChoicesAreRefusedLikeUpstream() {
        // upstream's n_cmpl (alias "n") has the hard limits [1, n_parallel] (server-schema.cpp, b11639);
        // "n" never reaches it from here, so 0 and -1 ran silently with one answer.
        IllegalArgumentException zero = assertThrows(
                IllegalArgumentException.class,
                () -> mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"n\":0}"));
        assertThat(zero.getMessage(), is("'n' must be 1 (one answer is returned) but was 0"));
        assertThrows(
                IllegalArgumentException.class,
                () -> mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"n\":-1}"));
    }

    @Test
    public void chatTemplateKwargsAreForwarded() throws IOException {
        // Qwen3 clients switch thinking off with chat_template_kwargs; upstream's chat parser merges the
        // request's kwargs into the template variables.
        JsonNode out = mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
                + "\"chat_template_kwargs\":{\"enable_thinking\":false}}");
        assertThat(out.path("chat_template_kwargs").path("enable_thinking").isBoolean(), is(true));
        assertThat(out.path("chat_template_kwargs").path("enable_thinking").asBoolean(), is(false));
    }

    @Test
    public void reasoningEffortNoneIsForwardedToUpstreamsChatParser() throws IOException {
        // The parser turns thinking off for "none" and, since llama.cpp b12624, passes it to a template
        // that renders it; until 2026-11-22 the mapper translated it into enable_thinking itself, and a
        // template that renders "none" never saw it.
        JsonNode out = mapAndSerialize(
                "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":\"none\"}");
        assertThat(out.path("reasoning_effort").asText(), is("none"));
        assertThat(out.has("chat_template_kwargs"), is(false));
    }

    @Test
    public void reasoningEffortLevelIsForwardedToUpstreamsChatParser() throws IOException {
        // The parser refuses a level the template raises on (b12431), which it can only do with the field
        // itself: as a template variable the level reached the template unchecked.
        JsonNode out =
                mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":\"low\"}");
        assertThat(out.path("reasoning_effort").asText(), is("low"));
        assertThat(out.has("chat_template_kwargs"), is(false));
    }

    @Test
    public void anEmptyReasoningEffortIsNotForwarded() throws IOException {
        JsonNode out =
                mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":\"\"}");
        assertThat(out.has("reasoning_effort"), is(false));
    }

    @Test
    public void reasoningEffortAndTemplateKwargsAreForwardedSideBySide() throws IOException {
        // upstream merges the kwargs first and sets the level from the field after them
        JsonNode out = mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
                + "\"chat_template_kwargs\":{\"enable_thinking\":true},\"reasoning_effort\":\"high\"}");
        assertThat(out.path("reasoning_effort").asText(), is("high"));
        assertThat(out.path("chat_template_kwargs").path("enable_thinking").asBoolean(false), is(true));
        assertThat(out.path("chat_template_kwargs").has("reasoning_effort"), is(false));
    }

    @Test
    public void reasoningBudgetIsForwardedUnderEitherUpstreamName() throws IOException {
        JsonNode thinking = mapAndSerialize(
                "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"thinking_budget_tokens\":512}");
        assertThat(thinking.path("reasoning_budget_tokens").asInt(), is(512));
        JsonNode reasoning = mapAndSerialize(
                "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_budget_tokens\":256}");
        assertThat(reasoning.path("reasoning_budget_tokens").asInt(), is(256));
    }

    @Test
    public void anthropicAndResponsesReasoningControlsReachTheInferenceParameters() throws IOException {
        // The translation layers produce these fields (F75, F76); they only take effect if the chat
        // mapper carries them on into the request the native side parses.
        InferenceParameters anthropic = mapper.toInferenceParameters(AnthropicApiSupport.toOpenAiChatRequest(
                MAPPER.readTree("{\"max_tokens\":64,\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":1024},"
                        + "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}")));
        assertThat(
                MAPPER.readTree(anthropic.toJson())
                        .path("reasoning_budget_tokens")
                        .asInt(),
                is(1024));
        InferenceParameters responses = mapper.toInferenceParameters(ResponsesApiSupport.toOpenAiChatRequest(
                MAPPER.readTree("{\"input\":\"hi\",\"reasoning\":{\"effort\":\"none\"}}")));
        assertThat(MAPPER.readTree(responses.toJson()).path("reasoning_effort").asText(), is("none"));
    }

    @Test
    public void messagesForwardedVerbatim() throws IOException {
        JsonNode out = mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
        assertThat(out.path("messages").isArray(), is(true));
        assertThat(out.path("messages").get(0).path("role").asText(), is("user"));
        assertThat(out.path("messages").get(0).path("content").asText(), is("hi"));
    }

    @Test
    public void multimodalContentPartsForwardedVerbatim() throws IOException {
        String request = "{\"messages\":[{\"role\":\"user\",\"content\":["
                + "{\"type\":\"text\",\"text\":\"What color?\"},"
                + "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,AA==\"}}]}]}";
        JsonNode expectedMessages = MAPPER.readTree(request).path("messages");

        JsonNode out = mapAndSerialize(request);

        assertThat(out.path("messages"), is(expectedMessages));
    }

    @Test
    public void toolMessageHistoryRoundTripsVerbatim() throws IOException {
        // A full agent-loop history: assistant tool_calls + a role:"tool" result with tool_call_id.
        String request = "{\"messages\":["
                + "{\"role\":\"user\",\"content\":\"weather?\"},"
                + "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\","
                + "\"function\":{\"name\":\"get_weather\",\"arguments\":\"{}\"}}]},"
                + "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"sunny\"}]}";
        JsonNode out = mapAndSerialize(request);
        JsonNode messages = out.path("messages");
        assertThat(messages.size(), is(3));
        assertThat(messages.get(1).path("tool_calls").get(0).path("id").asText(), is("c1"));
        assertThat(messages.get(2).path("role").asText(), is("tool"));
        assertThat(messages.get(2).path("tool_call_id").asText(), is("c1"));
    }

    @Test
    public void missingMessagesThrows() throws IOException {
        JsonNode request = MAPPER.readTree("{\"temperature\":0.5}");
        assertThrows(IllegalArgumentException.class, () -> mapper.toInferenceParameters(request));
    }

    @Test
    public void emptyMessagesThrows() throws IOException {
        JsonNode request = MAPPER.readTree("{\"messages\":[]}");
        assertThrows(IllegalArgumentException.class, () -> mapper.toInferenceParameters(request));
    }

    @Test
    public void samplingFieldsMapped() throws IOException {
        JsonNode out = mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],"
                + "\"temperature\":0.7,\"top_p\":0.9,\"top_k\":40,\"seed\":42,\"max_tokens\":128}");
        assertThat(out.path("temperature").asDouble(), is(closeTo(0.7, 1e-4)));
        assertThat(out.path("top_p").asDouble(), is(closeTo(0.9, 1e-4)));
        assertThat(out.path("top_k").asInt(), is(40));
        assertThat(out.path("seed").asInt(), is(42));
        assertThat(out.path("n_predict").asInt(), is(128));
    }

    // Upstream's oaicompat_chat_params_parse (server-common.cpp, b11639) turns logprobs=true into
    // n_probs = top_logprobs, 20 when top_logprobs is absent; the native layer then reports them.

    @Test
    public void logprobsWithTopLogprobsBecomesNProbs() throws IOException {
        JsonNode out = mapAndSerialize(
                "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]," + "\"logprobs\":true,\"top_logprobs\":3}");
        assertThat(out.path("n_probs").asInt(-1), is(3));
    }

    @Test
    public void logprobsWithoutTopLogprobsDefaultsToTwentyLikeUpstream() throws IOException {
        JsonNode out = mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"logprobs\":true}");
        assertThat(out.path("n_probs").asInt(-1), is(20));
    }

    @Test
    public void logprobsFalseLeavesNProbsUnset() throws IOException {
        JsonNode out = mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"logprobs\":false}");
        assertThat(out.has("n_probs"), is(false));
    }

    @Test
    public void topLogprobsWithoutLogprobsIsRefusedLikeUpstream() {
        // upstream's chat parser: "top_logprobs requires logprobs to be set to true" (400); the mapper
        // dropped top_logprobs, so that refusal could never fire.
        IllegalArgumentException absent = assertThrows(
                IllegalArgumentException.class,
                () -> mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"top_logprobs\":3}"));
        assertThat(absent.getMessage(), is("top_logprobs requires logprobs to be set to true"));
        assertThrows(
                IllegalArgumentException.class,
                () -> mapAndSerialize(
                        "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"logprobs\":false,\"top_logprobs\":3}"));
        assertThrows(
                IllegalArgumentException.class,
                () -> mapAndSerialize(
                        "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"logprobs\":null,\"top_logprobs\":3}"));
        // an integer logprobs is not the chat form, so upstream refuses top_logprobs next to it too
        assertThrows(
                IllegalArgumentException.class,
                () -> mapAndSerialize(
                        "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"logprobs\":2,\"top_logprobs\":3}"));
    }

    @Test
    public void topLogprobsNullWithoutLogprobsIsTheDefault() throws IOException {
        // upstream refuses only a non-null top_logprobs
        JsonNode out = mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"top_logprobs\":null}");
        assertThat(out.has("n_probs"), is(false));
    }

    @Test
    public void anIntegerLogprobsMapsToNProbsLikeUpstreamsSchemaAlias() throws IOException {
        // upstream's chat parser reads only a boolean logprobs, copies the rest of the body through, and its
        // schema reads "logprobs" as an alias of n_probs: an integer is n_probs, not the chat form's 20.
        JsonNode out = mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"logprobs\":2}");
        assertThat(out.path("n_probs").asInt(-1), is(2));
    }

    @Test
    public void nProbsWinsOverAnIntegerLogprobsLikeUpstream() throws IOException {
        // the schema reads n_probs first and its alias only without it
        JsonNode out =
                mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"n_probs\":5,\"logprobs\":2}");
        assertThat(out.path("n_probs").asInt(-1), is(5));
    }

    @Test
    public void aLogprobsThatIsNeitherBooleanNorNumberIsRefused() throws IOException {
        // upstream's schema reads the copied "logprobs" as a number and answers 400 for anything else;
        // Jackson's asBoolean read the string "true" as the chat form.
        IllegalArgumentException e = assertThrows(
                IllegalArgumentException.class,
                () -> mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"logprobs\":\"true\"}"));
        assertThat(e.getMessage(), is("'logprobs' must be a boolean or a number"));
        // with n_probs the schema never reads the alias, so upstream does not refuse it either
        JsonNode out = mapAndSerialize(
                "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"n_probs\":4,\"logprobs\":\"true\"}");
        assertThat(out.path("n_probs").asInt(-1), is(4));
    }

    private static final String TOOLS = "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\"}}]";

    @Test
    public void logprobsWithToolsAndStreamIsRefusedLikeUpstream() {
        // upstream's oaicompat_chat_params_parse (server-common.cpp:1457-1461, b11639): "logprobs is not
        // supported with tools + stream" (400); the mapper turned logprobs into n_probs and never refused it.
        IllegalArgumentException e = assertThrows(
                IllegalArgumentException.class,
                () -> mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stream\":true,"
                        + "\"logprobs\":true," + TOOLS + "}"));
        assertThat(e.getMessage(), is("logprobs is not supported with tools + stream"));
    }

    @Test
    public void logprobsWithToolsOrStreamAloneIsAccepted() throws IOException {
        // the refusal needs all three, as upstream's: without stream, without tools, or with an integer
        // logprobs (the schema's n_probs alias, which upstream's chat parser does not read as the chat form)
        JsonNode blocking = mapAndSerialize(
                "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"logprobs\":true," + TOOLS + "}");
        assertThat(blocking.path("n_probs").asInt(-1), is(20));
        JsonNode noTools = mapAndSerialize(
                "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stream\":true,\"logprobs\":true}");
        assertThat(noTools.path("n_probs").asInt(-1), is(20));
        JsonNode emptyTools = mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],"
                + "\"stream\":true,\"logprobs\":true,\"tools\":[]}");
        assertThat(emptyTools.path("n_probs").asInt(-1), is(20));
        JsonNode alias = mapAndSerialize(
                "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stream\":true,\"logprobs\":2," + TOOLS + "}");
        assertThat(alias.path("n_probs").asInt(-1), is(2));
    }

    @Test
    public void maxCompletionTokensPreferredOverMaxTokens() throws IOException {
        JsonNode out = mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],"
                + "\"max_tokens\":50,\"max_completion_tokens\":200}");
        assertThat(out.path("n_predict").asInt(), is(200));
    }

    @Test
    public void toolsEnableChatTemplateAndForwardChoice() throws IOException {
        JsonNode out = mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],"
                + "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"read_file\"}}],"
                + "\"tool_choice\":\"auto\"}");
        assertThat(out.path("tools").isArray(), is(true));
        assertThat(out.path("tools").get(0).path("function").path("name").asText(), is("read_file"));
        assertThat(out.path("tool_choice").asText(), is("auto"));
        // No "use_jinja" is sent: jinja is a load-time option (ModelParameters.enableJinja() /
        // --jinja), and upstream never reads a "use_jinja" key from a request body -- it would be
        // discarded silently. Native tool-call parsing depends on how the model was loaded.
        assertThat(out.has("use_jinja"), is(false));
    }

    @Test
    public void toolChoiceNamingAFunctionRequiresAToolCall() throws IOException {
        // {"type":"function","function":{"name":...}} asks for that tool: "required", with that tool
        // alone (next case), as for Anthropic's {"type":"tool"}.
        JsonNode out = mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],"
                + "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\"}}],"
                + "\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"f\"}}}");
        assertThat(out.path("tool_choice").asText(), is("required"));
    }

    @Test
    public void toolChoiceNamingAFunctionForwardsOnlyThatTool() throws IOException {
        // "required" over every tool lets the model call another one than the one named, and llama.cpp's
        // specialized parsers (Qwen3-Coder, Inkling, Harmony, measured at b12731) do not restrict a named
        // choice, so it is enforced by forwarding the tool alone.
        JsonNode out = mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],"
                + "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\"}},"
                + "{\"type\":\"function\",\"function\":{\"name\":\"g\",\"description\":\"gee\"}}],"
                + "\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"g\"}}}");
        assertThat(out.path("tools").size(), is(1));
        assertThat(out.path("tools").path(0).path("function").path("name").asText(), is("g"));
        assertThat(
                out.path("tools").path(0).path("function").path("description").asText(), is("gee"));
        assertThat(out.path("tool_choice").asText(), is("required"));
    }

    @Test
    public void toolChoiceNamingAnUnknownFunctionIsRejected() {
        IllegalArgumentException e = assertThrows(
                IllegalArgumentException.class,
                () -> mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],"
                        + "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\"}}],"
                        + "\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"g\"}}}"));
        assertThat(e.getMessage(), containsString("tool_choice names unknown tool 'g'"));
    }

    @Test
    public void toolChoiceOfTypeFunctionWithoutANameIsRejected() {
        IllegalArgumentException e = assertThrows(
                IllegalArgumentException.class,
                () -> mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],"
                        + "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\"}}],"
                        + "\"tool_choice\":{\"type\":\"function\"}}"));
        assertThat(e.getMessage(), containsString("tool_choice of type 'function' needs the function's 'name'"));
    }

    @Test
    public void aToolChoiceObjectOfAnotherTypeIsRefused() {
        // custom, mcp and the like cannot be expressed as a set of the request's functions; upstream
        // refuses them too ("Invalid tool_choice") since b12731, and read them as "auto" before.
        for (String type : new String[] {"custom", "mcp", ""}) {
            String request = "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],"
                    + "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\"}}],"
                    + "\"tool_choice\":{\"type\":\"" + type + "\",\"name\":\"f\"}}";
            IllegalArgumentException e =
                    assertThrows(IllegalArgumentException.class, () -> mapAndSerialize(request), request);
            assertThat(
                    request,
                    e.getMessage(),
                    is("tool_choice type '" + type
                            + "' is not supported; use auto, none, required, a function or allowed_tools"));
        }
    }

    private static String allowedToolsRequest(String mode, String... names) {
        StringBuilder tools = new StringBuilder();
        for (String name : names) {
            tools.append(tools.length() == 0 ? "" : ",")
                    .append("{\"type\":\"function\",\"function\":{\"name\":\"")
                    .append(name)
                    .append("\"}}");
        }
        return "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],"
                + "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\"}},"
                + "{\"type\":\"function\",\"function\":{\"name\":\"g\"}},"
                + "{\"type\":\"function\",\"function\":{\"name\":\"h\"}}],"
                + "\"tool_choice\":{\"type\":\"allowed_tools\",\"allowed_tools\":{\"mode\":\"" + mode
                + "\",\"tools\":[" + tools + "]}}}";
    }

    @Test
    public void allowedToolsForwardsTheToolsItNamesWithItsMode() throws IOException {
        // OpenAI's allowed_tools (llama.cpp reads it since b12731): the subset goes to the model, in the
        // order of the request's tools, with the mode as tool_choice.
        for (String mode : new String[] {"auto", "required"}) {
            JsonNode out = mapAndSerialize(allowedToolsRequest(mode, "h", "f"));
            assertThat(mode, out.path("tools").size(), is(2));
            assertThat(
                    mode,
                    out.path("tools").path(0).path("function").path("name").asText(),
                    is("f"));
            assertThat(
                    mode,
                    out.path("tools").path(1).path("function").path("name").asText(),
                    is("h"));
            assertThat(mode, out.path("tool_choice").asText(), is(mode));
        }
    }

    @Test
    public void anEmptyAutoAllowedToolsSetIsNone() throws IOException {
        // as upstream: no tool may be called; the tools stay, as with tool_choice "none"
        JsonNode out = mapAndSerialize(allowedToolsRequest("auto"));
        assertThat(out.path("tools").size(), is(3));
        assertThat(out.path("tool_choice").asText(), is("none"));
    }

    @Test
    public void aMalformedAllowedToolsChoiceIsRefusedWithUpstreamsReason() {
        String[][] cases = {
            {allowedToolsRequest("required"), "Required allowed_tools must contain at least one function"},
            {allowedToolsRequest("none", "f"), "allowed_tools requires mode auto or required and a tools array"},
            {allowedToolsRequest("required", "g", "k"), "tool_choice names unknown tool 'k'"},
            {
                "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],"
                        + "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\"}}],"
                        + "\"tool_choice\":{\"type\":\"allowed_tools\",\"allowed_tools\":{\"mode\":\"auto\","
                        + "\"tools\":[{\"type\":\"custom\",\"custom\":{\"name\":\"f\"}}]}}}",
                "allowed_tools entries must have type function"
            },
            {
                "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],"
                        + "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\"}}],"
                        + "\"tool_choice\":{\"type\":\"allowed_tools\",\"allowed_tools\":{\"mode\":\"auto\","
                        + "\"tools\":[{\"type\":\"function\"}]}}}",
                "allowed_tools entries need the function's 'name'"
            },
            {
                "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],"
                        + "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\"}},"
                        + "{\"type\":\"function\",\"function\":{\"name\":\"f\"}}],"
                        + "\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"f\"}}}",
                "tool_choice names tool 'f', which more than one supplied tool has"
            },
        };
        for (String[] c : cases) {
            IllegalArgumentException e =
                    assertThrows(IllegalArgumentException.class, () -> mapAndSerialize(c[0]), c[0]);
            assertThat(c[0], e.getMessage(), containsString(c[1]));
        }
    }

    @Test
    public void aToolChoiceThatNamesToolsIsRefusedWithoutTools() throws IOException {
        // llama.cpp refuses a named choice no supplied tool matches; without tools the mapper dropped it
        String[][] cases = {
            {"{\"type\":\"function\",\"function\":{\"name\":\"f\"}}", "tool_choice names unknown tool 'f'"},
            {
                "{\"type\":\"allowed_tools\",\"allowed_tools\":{\"mode\":\"auto\",\"tools\":"
                        + "[{\"type\":\"function\",\"function\":{\"name\":\"g\"}}]}}",
                "tool_choice names unknown tool 'g'"
            },
            {"{\"type\":\"custom\"}", "tool_choice type 'custom' is not supported"},
        };
        for (String[] c : cases) {
            for (String tools : new String[] {"", ",\"tools\":[]"}) {
                String request = "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]" + tools + ",\"tool_choice\":"
                        + c[0] + "}";
                IllegalArgumentException e =
                        assertThrows(IllegalArgumentException.class, () -> mapAndSerialize(request), request);
                assertThat(request, e.getMessage(), containsString(c[1]));
            }
        }
        // what names no tool goes on without one, as before
        for (String choice : new String[] {
            "\"required\"",
            "\"none\"",
            "{\"type\":\"allowed_tools\",\"allowed_tools\":{\"mode\":\"auto\",\"tools\":[]}}"
        }) {
            JsonNode out = mapAndSerialize(
                    "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"tool_choice\":" + choice + "}");
            assertThat(choice, out.has("tool_choice"), is(false));
        }
    }

    @Test
    public void aToolChoiceThatIsNeitherAStringNorAnObjectIsRefused() {
        for (String value : new String[] {"3", "true", "[\"auto\"]"}) {
            String request = "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],"
                    + "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\"}}],"
                    + "\"tool_choice\":" + value + "}";
            IllegalArgumentException e =
                    assertThrows(IllegalArgumentException.class, () -> mapAndSerialize(request), request);
            assertThat(request, e.getMessage(), is("'tool_choice' must be a string or an object (got " + value + ")"));
        }
    }

    @Test
    public void promptHintsForwardedAsABoolean() throws IOException {
        // llama.cpp b13625: the request's own prompt_hints, read next to the tools it speaks of
        String tools = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
                + "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\"}}],\"prompt_hints\":";
        assertThat(mapAndSerialize(tools + "false}").path("prompt_hints").asBoolean(true), is(false));
        assertThat(mapAndSerialize(tools + "true}").path("prompt_hints").asBoolean(false), is(true));
        assertThat(mapAndSerialize(tools + "null}").has("prompt_hints"), is(false));
    }

    @Test
    public void parallelToolCallsForwarded() throws IOException {
        JsonNode out = mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],"
                + "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"a\"}}],"
                + "\"parallel_tool_calls\":false}");
        assertThat(out.path("parallel_tool_calls").asBoolean(), is(false));
    }

    @Test
    public void stopAsSingleStringMapped() throws IOException {
        JsonNode out = mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stop\":\"END\"}");
        assertThat(out.path("stop").isArray(), is(true));
        assertThat(out.path("stop").get(0).asText(), is("END"));
    }

    @Test
    public void stopAsArrayMapped() throws IOException {
        JsonNode out = mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stop\":[\"A\",\"B\"]}");
        assertThat(out.path("stop").size(), is(2));
    }

    @Test
    public void streamOptionsForwardedVerbatim() throws IOException {
        // include_usage must reach the native layer so the trailing usage chunk is emitted.
        JsonNode out = mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],"
                + "\"stream_options\":{\"include_usage\":true}}");
        assertThat(out.path("stream_options").path("include_usage").asBoolean(), is(true));
    }

    @Test
    public void responseFormatWithTheSchemaAtTheTopLevelIsForwardedVerbatim() throws IOException {
        // llama.cpp b12229 also reads {"type":"json_schema","schema":{...}} without the json_schema
        // wrapper; the mapper must hand either form on untouched, or one of them stops constraining.
        JsonNode out = mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],"
                + "\"response_format\":{\"type\":\"json_schema\",\"schema\":{\"enum\":[\"yes\",\"no\"]}}}");
        assertThat(out.path("response_format").path("type").asText(), is("json_schema"));
        assertThat(out.path("response_format").path("schema").path("enum").size(), is(2));
        assertThat(out.path("response_format").has("json_schema"), is(false));
    }

    @Test
    public void responseFormatForwardedVerbatim() throws IOException {
        // Structured outputs: json_object / json_schema must reach the native grammar constraint.
        JsonNode out = mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],"
                + "\"response_format\":{\"type\":\"json_object\"}}");
        assertThat(out.path("response_format").path("type").asText(), is("json_object"));
    }

    @Test
    public void cachePromptDefaultedTrue() throws IOException {
        // The mapper defaults cache_prompt=true so the slot KV prefix is reused across IDE turns.
        JsonNode out = mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
        assertThat(out.path("cache_prompt").asBoolean(), is(true));
    }

    @Test
    public void cacheAndSlotExtensionsForwarded() throws IOException {
        JsonNode out = mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
                + "\"cache_prompt\":false,\"n_cache_reuse\":128,\"id_slot\":2}");
        assertThat(out.path("cache_prompt").asBoolean(), is(false));
        assertThat(out.path("n_cache_reuse").asInt(), is(128));
        assertThat(out.path("id_slot").asInt(), is(2));
    }

    @Test
    public void slotMinusOneMeansAnySlotLikeUpstream() throws IOException {
        // upstream reads id_slot with -1 as its default ("any slot"); a client echoing that default must
        // not get a 400 here, which the non-streamed /v1/completions (forwarded verbatim) never gives.
        JsonNode request = MAPPER.readTree("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"id_slot\":-1}");
        InferenceParameters params = assertDoesNotThrow(() -> mapper.toInferenceParameters(request));
        assertThat(MAPPER.readTree(params.toJson()).path("id_slot").asInt(-1), is(-1));
    }

    @Test
    public void zeroTokenCapIsForwardedAsUpstreamReadsIt() throws IOException {
        // Dropping a 0 made the mapped routes generate without a cap, while the verbatim /v1/completions
        // forwarded it. The server then generates one token (withNPredict), not none: upstream's README
        // ("When 0, no tokens will be generated") is older than the budget check that replaced it.
        JsonNode out = mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":0}");
        assertThat(out.path("n_predict").asInt(-1), is(0));
    }

    @Test
    public void tokenCapBelowMinusOneReachesUpstreamsRefusal() throws IOException {
        // upstream's n_predict has the hard limits [-1, INT32_MAX] and refuses -2 with 400, as the verbatim
        // /v1/completions does; dropping it here ran the mapped routes without a cap.
        JsonNode out = mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":-2}");
        assertThat(out.path("n_predict").asInt(-1), is(-2));
    }

    @Test
    public void explicitTokenCapMinusOneLeavesTheServerDefault() throws IOException {
        // upstream treats -1 as "use the server's --predict" (server-context.cpp), the same as no field.
        JsonNode out = mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":-1}");
        assertThat(out.has("n_predict"), is(false));
    }

    @Test
    public void llamaCppSamplingExtensionsReachTheMappedRequest() throws IOException {
        // Upstream's schema reads these fields from a chat body too; the mapped chat routes must not
        // answer the same request with other sampling.
        JsonNode out = MAPPER.readTree(
                mapper.toInferenceParameters(MAPPER.readTree("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
                                + "\"min_p\":0.05,\"typical_p\":0.9,\"repeat_penalty\":1.1,\"repeat_last_n\":32,"
                                + "\"top_n_sigma\":1.5,\"xtc_probability\":0.3,\"xtc_threshold\":0.2,"
                                + "\"dynatemp_range\":0.4,\"dynatemp_exponent\":1.2,\"min_keep\":2,\"n_keep\":8,"
                                + "\"ignore_eos\":true,\"grammar\":\"root ::= \\\"a\\\"\"}"))
                        .toJson());
        assertThat(out.path("min_p").asDouble(), is(closeTo(0.05, 1e-4)));
        assertThat(out.path("typical_p").asDouble(), is(closeTo(0.9, 1e-4)));
        assertThat(out.path("repeat_penalty").asDouble(), is(closeTo(1.1, 1e-4)));
        assertThat(out.path("repeat_last_n").asInt(), is(32));
        assertThat(out.path("top_n_sigma").asDouble(), is(closeTo(1.5, 1e-4)));
        assertThat(out.path("xtc_probability").asDouble(), is(closeTo(0.3, 1e-4)));
        assertThat(out.path("xtc_threshold").asDouble(), is(closeTo(0.2, 1e-4)));
        assertThat(out.path("dynatemp_range").asDouble(), is(closeTo(0.4, 1e-4)));
        assertThat(out.path("dynatemp_exponent").asDouble(), is(closeTo(1.2, 1e-4)));
        assertThat(out.path("min_keep").asInt(), is(2));
        assertThat(out.path("n_keep").asInt(), is(8));
        assertThat(out.path("ignore_eos").asBoolean(false), is(true));
        assertThat(out.path("grammar").asText(), is("root ::= \"a\""));
    }

    @Test
    public void repetitionPenaltyIsAnAliasOfRepeatPenaltyLikeUpstream() throws IOException {
        // upstream reads repeat_penalty with repetition_penalty as an alias (b12903, #33439), the name
        // Hugging Face's generation config and vLLM use; repeat_penalty first when both are present.
        JsonNode alias =
                mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"repetition_penalty\":1.3}");
        assertThat(alias.path("repeat_penalty").asDouble(), is(closeTo(1.3, 1e-4)));
        JsonNode both = mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
                + "\"repetition_penalty\":1.3,\"repeat_penalty\":1.1}");
        assertThat(both.path("repeat_penalty").asDouble(), is(closeTo(1.1, 1e-4)));
    }

    @Test
    public void nPredictWinsOverMaxTokensLikeUpstream() throws IOException {
        // upstream reads n_predict with max_completion_tokens and max_tokens as aliases, n_predict first.
        JsonNode out = mapAndSerialize(
                "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":50,\"n_predict\":7}");
        assertThat(out.path("n_predict").asInt(), is(7));
    }

    @Test
    public void jsonSchemaReachesTheMappedRequest() throws IOException {
        JsonNode schema = mapAndSerialize(
                "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"json_schema\":{\"type\":\"object\"}}");
        assertThat(schema.path("json_schema").path("type").asText(), is("object"));
    }

    @Test
    public void aBooleanJsonSchemaReachesTheMappedRequest() throws IOException {
        // A JSON schema may be a boolean (JSON Schema 2020-12): true is any object on the chat path, false
        // is refused there (patches/0083). The mapper dropped both, so false answered unconstrained.
        for (boolean value : new boolean[] {true, false}) {
            JsonNode out = mapAndSerialize(
                    "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"json_schema\":" + value + "}");
            assertThat(out.path("json_schema").isBoolean(), is(true));
            assertThat(out.path("json_schema").asBoolean(), is(value));
        }
    }

    @Test
    public void jsonSchemaAndGrammarAreBothForwardedSoUpstreamCanRefuseThePair() throws IOException {
        // upstream's chat parser answers a body carrying both with 400 "Cannot use both json_schema and
        // grammar" (server-common.cpp, b11639); dropping the schema here answered 200 without it.
        JsonNode both = mapAndSerialize(
                "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"grammar\":\"root ::= \\\"a\\\"\",\"json_schema\":{\"type\":\"object\"}}");
        assertThat(both.path("json_schema").path("type").asText(), is("object"));
        assertThat(both.path("grammar").asText(), is("root ::= \"a\""));
    }

    /** Every number field the mapper reads, as upstream's request schema or chat parser reads it. */
    private static final String[] NUMBER_FIELDS = {
        "n_predict",
        "max_completion_tokens",
        "max_tokens",
        "n",
        "n_probs",
        "n_cache_reuse",
        "id_slot",
        "temperature",
        "top_p",
        "top_k",
        "seed",
        "presence_penalty",
        "frequency_penalty",
        "min_p",
        "typical_p",
        "repeat_penalty",
        "top_n_sigma",
        "xtc_probability",
        "xtc_threshold",
        "dynatemp_range",
        "dynatemp_exponent",
        "repeat_last_n",
        "min_keep",
        "n_keep",
        "reasoning_budget_tokens",
        "thinking_budget_tokens"
    };

    @Test
    public void aStringMaxTokensIsRefusedRatherThanReadAsNoLimit() {
        // upstream's schema reads max_tokens as a number (field_num::eval, server-schema.cpp, b11639) and
        // answers "Field 'max_tokens': ... type must be number, but is string" with 400; the mapper read
        // the string as no field at all, so the request ran without a cap.
        IllegalArgumentException e = assertThrows(
                IllegalArgumentException.class,
                () -> mapAndSerialize(
                        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":\"100\"}"));
        assertThat(e.getMessage(), is("Field 'max_tokens': type must be number, but is string"));
    }

    @Test
    public void everyNumberFieldThatIsNotANumberIsRefusedLikeUpstreamsSchema() {
        // A string, a boolean, an object or an array in a number field was skipped without a word (n:"2"
        // answered once, n_probs:"3" returned no probabilities); upstream answers 400. A boolean is
        // refused too, where upstream's nlohmann conversion would read it as 0 or 1.
        String[][] values = {{"\"3\"", "string"}, {"true", "boolean"}, {"{}", "object"}, {"[3]", "array"}};
        for (String field : NUMBER_FIELDS) {
            for (String[] value : values) {
                String request =
                        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"" + field + "\":" + value[0] + "}";
                IllegalArgumentException e =
                        assertThrows(IllegalArgumentException.class, () -> mapAndSerialize(request), request);
                assertThat(
                        request, e.getMessage(), is("Field '" + field + "': type must be number, but is " + value[1]));
            }
        }
    }

    @Test
    public void aTopLogprobsThatIsNotANumberIsRefused() {
        // upstream's chat parser falls back to 20 with a log warning; a wrong type is the client's mistake
        IllegalArgumentException e = assertThrows(
                IllegalArgumentException.class,
                () -> mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
                        + "\"logprobs\":true,\"top_logprobs\":\"3\"}"));
        assertThat(e.getMessage(), is("Field 'top_logprobs': type must be number, but is string"));
    }

    @Test
    public void aNullNumberFieldIsTheDefaultLikeUpstream() throws IOException {
        // upstream's schema treats null as absent ("clients can send null to request the server default")
        StringBuilder request = new StringBuilder("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]");
        for (String field : NUMBER_FIELDS) {
            request.append(",\"").append(field).append("\":null");
        }
        JsonNode out = mapAndSerialize(request.append('}').toString());
        assertThat(out.has("n_predict"), is(false));
        assertThat(out.has("temperature"), is(false));
        assertThat(out.has("repeat_last_n"), is(false));
    }

    @Test
    public void aFractionalIntegerFieldIsTruncatedLikeUpstream() throws IOException {
        // upstream converts a JSON float to the field's integer type; repeat_last_n 32.7 was dropped here
        JsonNode out = mapAndSerialize("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
                + "\"max_tokens\":100.5,\"repeat_last_n\":32.7,\"n_probs\":3.9}");
        assertThat(out.path("n_predict").asInt(), is(100));
        assertThat(out.path("repeat_last_n").asInt(-1), is(32));
        assertThat(out.path("n_probs").asInt(-1), is(3));
    }

    @Test
    public void onlyTheFirstPresentTokenCapAliasIsReadLikeUpstream() throws IOException {
        // upstream's schema reads n_predict, then max_completion_tokens, then max_tokens, and stops at the
        // first one present; a later alias is not looked at
        JsonNode out = mapAndSerialize(
                "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"n_predict\":7,\"max_tokens\":\"x\"}");
        assertThat(out.path("n_predict").asInt(), is(7));
    }

    @Test
    public void unknownFieldsIgnored() throws IOException {
        JsonNode out = mapAndSerialize(
                // "n" is not unknown: anything but one answer is refused (moreThanOneChoiceIsRefused...)
                "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]," + "\"some_future_field\":true}");
        assertThat(out.path("messages").isArray(), is(true));
        assertThat(out.has("some_future_field"), is(false));
    }

    @Test
    public void theReasoningBudgetMessageIsForwarded() throws IOException {
        String head = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_budget_tokens\":1";
        assertThat(
                mapAndSerialize(head + ",\"reasoning_budget_message\":\"Time is up.\"}")
                        .path("reasoning_budget_message")
                        .asText(),
                is("Time is up."));
        // an empty one is a value: it overrides the model's --reasoning-budget-message
        JsonNode empty =
                mapAndSerialize(head + ",\"reasoning_budget_message\":\"\"}").path("reasoning_budget_message");
        assertThat(empty.isTextual(), is(true));
        assertThat(empty.asText(), is(""));
        // null leaves the model's own
        assertThat(
                mapAndSerialize(head + ",\"reasoning_budget_message\":null}").has("reasoning_budget_message"),
                is(false));
    }

    /** Every llama.cpp field {@code applyLlamaCppRequestFields} reads, each at a value of its own; the Responses test sends them too. */
    static final String LLAMA_CPP_CHAT_FIELDS = "\"mirostat\":2,\"mirostat_tau\":4.5,\"mirostat_eta\":0.2,"
            + "\"dry_multiplier\":0.8,\"dry_base\":1.5,\"dry_allowed_length\":3,\"dry_penalty_last_n\":64,"
            + "\"dry_sequence_breakers\":[\"\\n\",\":\"],"
            + "\"samplers\":[\"top_k\",\"temperature\"],"
            + "\"adaptive_target\":0.6,\"adaptive_decay\":0.5,"
            + "\"backend_sampling\":true,\"post_sampling_probs\":true,\"return_tokens\":true,"
            + "\"timings_per_token\":true,"
            + "\"t_max_predict_ms\":1500,\"n_discard\":4,\"n_indent\":2,\"sse_ping_interval\":7,"
            + "\"reasoning_format\":\"deepseek\",\"continue_final_message\":true,"
            + "\"add_generation_prompt\":false,\"preserved_tokens\":[\"<tool>\"],"
            + "\"lora\":[{\"id\":0,\"scale\":0.5}]";

    /**
     * The llama.cpp fields upstream's chat parser copies from an OpenAI chat body into the request
     * (oaicompat_chat_params_parse: "This allows user to use llama.cpp-specific params like mirostat via
     * OAI endpoint") reach it through this server too (TODO O4: the mapper dropped about 25 of them, so
     * a request sampled differently here than on llama-server).
     */
    @Test
    public void theLlamaCppFieldsOfAChatRequestAreForwarded() throws IOException {
        JsonNode chat = mapAndSerialize(
                "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]," + LLAMA_CPP_CHAT_FIELDS + "}");
        assertThat(chat.path("mirostat").asInt(), is(2));
        assertThat(chat.path("mirostat_tau").asDouble(), closeTo(4.5, 1e-6));
        assertThat(chat.path("mirostat_eta").asDouble(), closeTo(0.2, 1e-6));
        assertThat(chat.path("dry_multiplier").asDouble(), closeTo(0.8, 1e-6));
        assertThat(chat.path("dry_base").asDouble(), closeTo(1.5, 1e-6));
        assertThat(chat.path("dry_allowed_length").asInt(), is(3));
        assertThat(chat.path("dry_penalty_last_n").asInt(), is(64));
        assertThat(chat.path("dry_sequence_breakers").toString(), is("[\"\\n\",\":\"]"));
        assertThat(chat.path("samplers").toString(), is("[\"top_k\",\"temperature\"]"));
        assertThat(chat.path("adaptive_target").asDouble(), closeTo(0.6, 1e-6));
        assertThat(chat.path("adaptive_decay").asDouble(), closeTo(0.5, 1e-6));
        assertThat(chat.path("backend_sampling").asBoolean(false), is(true));
        assertThat(chat.path("post_sampling_probs").asBoolean(false), is(true));
        assertThat(chat.path("return_tokens").asBoolean(false), is(true));
        assertThat(chat.path("timings_per_token").asBoolean(false), is(true));
        assertThat(chat.path("t_max_predict_ms").asInt(), is(1500));
        assertThat(chat.path("n_discard").asInt(), is(4));
        assertThat(chat.path("n_indent").asInt(), is(2));
        assertThat(chat.path("sse_ping_interval").asInt(), is(7));
        assertThat(chat.path("reasoning_format").asText(), is("deepseek"));
        assertThat(chat.path("continue_final_message").asBoolean(false), is(true));
        assertThat(chat.path("add_generation_prompt").asBoolean(true), is(false));
        assertThat(chat.path("preserved_tokens").toString(), is("[\"<tool>\"]"));
        assertThat(chat.path("lora").path(0).path("id").asInt(), is(0));
        assertThat(chat.path("lora").path(0).path("scale").asDouble(), closeTo(0.5, 1e-6));
    }

    /**
     * A value of those fields upstream refuses, or one this mapper cannot carry, is the client's fault
     * here as well: mirostat outside 0..2, a reasoning format upstream does not know, an empty list of
     * DRY breakers, a sampler name the server does not know or the sampler string form, a lora that is no
     * array, and a continuation mode that is none.
     */
    @Test
    public void aLlamaCppFieldUpstreamRefusesIsRefused() {
        String[] refused = {
            "\"mirostat\":3",
            "\"reasoning_format\":\"bogus\"",
            "\"dry_sequence_breakers\":[]",
            "\"samplers\":[\"top_k\",\"warp\"]",
            "\"samplers\":\"kt\"",
            "\"lora\":{\"id\":0}",
            "\"continue_final_message\":\"bogus\"",
        };
        for (String field : refused) {
            assertThrows(
                    IllegalArgumentException.class,
                    () -> mapper.toInferenceParameters(
                            MAPPER.readTree("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]," + field + "}")),
                    field);
        }
    }
}
