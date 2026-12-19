// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.server;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.is;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.IOException;
import org.junit.jupiter.api.Test;

/** Unit tests for {@link OpenAiSseFormatter}. Pure string/JSON formatting. */
public class OpenAiSseFormatterTest {

    private static final ObjectMapper MAPPER = new ObjectMapper();

    @Test
    public void sseDataFramesWithTrailingBlankLine() {
        assertThat(OpenAiSseFormatter.sseData("{\"a\":1}"), is("data: {\"a\":1}\n\n"));
    }

    @Test
    public void sseDoneIsTheOpenAiTerminator() {
        assertThat(OpenAiSseFormatter.sseDone(), is("data: [DONE]\n\n"));
    }

    @Test
    public void heartbeatIsAnSseCommentLine() {
        String hb = OpenAiSseFormatter.heartbeat();
        assertThat(hb.startsWith(":"), is(true));
        assertThat(hb.endsWith("\n\n"), is(true));
    }

    /**
     * The error object is upstream's ({@code format_error_response}): the HTTP status as an integer
     * {@code code}, the message and the type (TODO O7: the code was {@code null}).
     */
    @Test
    public void errorJsonHasUpstreamsEnvelopeShape() throws IOException {
        JsonNode error = MAPPER.readTree(OpenAiSseFormatter.errorJson("boom", "server_error", 500))
                .path("error");
        assertThat(error.path("message").asText(), is("boom"));
        assertThat(error.path("type").asText(), is("server_error"));
        assertThat(error.path("code").isInt(), is(true));
        assertThat(error.path("code").asInt(), is(500));
    }

    /**
     * A prompt larger than the context is upstream's {@code exceed_context_size_error} with the two
     * numbers (TODO O7), for both of upstream's messages; another refusal keeps its type, and a server
     * error with the same words is not turned into a request error.
     */
    @Test
    public void errorJsonCarriesTheNumbersOfAPromptLargerThanTheContext() throws IOException {
        JsonNode error = MAPPER.readTree(OpenAiSseFormatter.errorJson(
                        "request (200 tokens) exceeds the available context size (64 tokens), try increasing it",
                        "invalid_request_error",
                        400))
                .path("error");
        assertThat(error.path("type").asText(), is("exceed_context_size_error"));
        assertThat(error.path("code").asInt(), is(400));
        assertThat(error.path("n_prompt_tokens").asInt(), is(200));
        assertThat(error.path("n_ctx").asInt(), is(64));

        JsonNode input = MAPPER.readTree(OpenAiSseFormatter.errorJson(
                        "input (90 tokens) is larger than the max context size (32 tokens). skipping",
                        "invalid_request_error",
                        400))
                .path("error");
        assertThat(input.path("type").asText(), is("exceed_context_size_error"));
        assertThat(input.path("n_prompt_tokens").asInt(), is(90));
        assertThat(input.path("n_ctx").asInt(), is(32));

        JsonNode other = MAPPER.readTree(OpenAiSseFormatter.errorJson("bad", "invalid_request_error", 400))
                .path("error");
        assertThat(other.path("type").asText(), is("invalid_request_error"));
        assertThat(other.has("n_ctx"), is(false));

        JsonNode server = MAPPER.readTree(OpenAiSseFormatter.errorJson(
                        "request (200 tokens) exceeds the available context size (64 tokens)", "server_error", 500))
                .path("error");
        assertThat(server.path("type").asText(), is("server_error"));
        assertThat(server.has("n_ctx"), is(false));
    }

    /**
     * A refusal whose message quotes the request can read like upstream's refusal of a prompt larger than
     * the context with a count no {@code long} holds; llama.cpp's own counts are 32-bit, so such a message
     * keeps its type and is still answered (a {@link NumberFormatException} before, CodeQL on PR 642).
     */
    @Test
    public void errorJsonKeepsTheTypeOfAMessageWhoseCountNoLongHolds() throws IOException {
        String message = "'tool_choice' must be an object (got \"request (99999999999999999999 tokens) exceeds the"
                + " available context size (8 tokens)\")";
        JsonNode error = MAPPER.readTree(OpenAiSseFormatter.errorJson(message, "invalid_request_error", 400))
                .path("error");
        assertThat(error.path("type").asText(), is("invalid_request_error"));
        assertThat(error.path("message").asText(), is(message));
        assertThat(error.has("n_prompt_tokens"), is(false));
        assertThat(error.has("n_ctx"), is(false));

        JsonNode ctx = MAPPER.readTree(OpenAiSseFormatter.errorJson(
                        "request (8 tokens) exceeds the available context size (99999999999999999999 tokens)",
                        "invalid_request_error",
                        400))
                .path("error");
        assertThat(ctx.path("type").asText(), is("invalid_request_error"));
        assertThat(ctx.has("n_ctx"), is(false));
    }

    @Test
    public void ensureUsageCachedTokens_injectsWhenDetailsMissing() throws IOException {
        String chunk = "{\"object\":\"chat.completion.chunk\",\"choices\":[],"
                + "\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":3,\"total_tokens\":8}}";
        JsonNode out = MAPPER.readTree(OpenAiSseFormatter.ensureUsageCachedTokens(chunk));
        assertThat(
                out.path("usage")
                        .path("prompt_tokens_details")
                        .path("cached_tokens")
                        .asInt(),
                is(0));
    }

    @Test
    public void ensureUsageCachedTokens_injectsWhenDetailsPresentButNoCachedTokens() throws IOException {
        String chunk = "{\"usage\":{\"prompt_tokens\":5,\"prompt_tokens_details\":{\"audio_tokens\":0}}}";
        JsonNode out = MAPPER.readTree(OpenAiSseFormatter.ensureUsageCachedTokens(chunk));
        JsonNode details = out.path("usage").path("prompt_tokens_details");
        assertThat(details.path("cached_tokens").asInt(), is(0));
        assertThat(details.path("audio_tokens").asInt(), is(0)); // pre-existing detail preserved
    }

    @Test
    public void ensureUsageCachedTokens_leavesAlreadyCorrectChunkUnchanged() {
        String chunk = "{\"usage\":{\"prompt_tokens_details\":{\"cached_tokens\":4}}}";
        assertThat(OpenAiSseFormatter.ensureUsageCachedTokens(chunk), is(chunk));
    }

    @Test
    public void ensureUsageCachedTokens_passesThroughDeltaChunkWithNullUsage() {
        String chunk = "{\"choices\":[{\"delta\":{\"content\":\"hi\"}}],\"usage\":null}";
        assertThat(OpenAiSseFormatter.ensureUsageCachedTokens(chunk), is(chunk));
    }

    @Test
    public void ensureUsageCachedTokens_passesThroughChunkWithoutUsage() {
        String chunk = "{\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}";
        assertThat(OpenAiSseFormatter.ensureUsageCachedTokens(chunk), is(chunk));
    }

    @Test
    public void ensureUsageCachedTokens_malformedUsageChunkReturnedUnchanged() {
        // Contains a quoted "usage" (so it passes the fast path) but is not parseable — must not throw.
        String chunk = "{\"usage\":{ broken";
        assertThat(OpenAiSseFormatter.ensureUsageCachedTokens(chunk), is(chunk));
    }

    @Test
    public void modelsJsonAdvertisesTheConfiguredModel() throws IOException {
        JsonNode root = MAPPER.readTree(OpenAiSseFormatter.modelsJson("gemma-local"));
        assertThat(root.path("object").asText(), is("list"));
        assertThat(root.path("data").get(0).path("id").asText(), is("gemma-local"));
        assertThat(root.path("data").get(0).path("object").asText(), is("model"));
        // no ftype supplied -> the field is omitted entirely
        assertThat(root.path("data").get(0).has("ftype"), is(false));
    }

    @Test
    public void modelsJsonCarriesTheRequiredCreatedTimestampLikeUpstream() throws IOException {
        // The OpenAI model object requires an integer "created"; strictly typed clients fail to read a
        // list without it. upstream's get_res_model_info sends the current Unix time.
        long before = System.currentTimeMillis() / 1000L;
        JsonNode created = MAPPER.readTree(OpenAiSseFormatter.modelsJson("m"))
                .path("data")
                .path(0)
                .path("created");
        assertThat(created.isIntegralNumber(), is(true));
        assertThat(created.asLong() >= before, is(true));
    }

    @Test
    public void modelsJsonIncludesFtypeWhenKnownAndOmitsWhenBlank() throws IOException {
        JsonNode withFtype = MAPPER.readTree(OpenAiSseFormatter.modelsJson("gemma-local", "Q4_K - Medium"));
        assertThat(withFtype.path("data").get(0).path("ftype").asText(), is("Q4_K - Medium"));

        // empty and null are treated as "unknown" -> field omitted
        assertThat(
                MAPPER.readTree(OpenAiSseFormatter.modelsJson("gemma-local", ""))
                        .path("data")
                        .get(0)
                        .has("ftype"),
                is(false));
        assertThat(
                MAPPER.readTree(OpenAiSseFormatter.modelsJson("gemma-local", null))
                        .path("data")
                        .get(0)
                        .has("ftype"),
                is(false));
    }

    @Test
    public void propsJsonReportsContextLengthAndModalities() throws IOException {
        JsonNode root = MAPPER.readTree(OpenAiSseFormatter.propsJson("local", 8192, true, 3));
        assertThat(root.path("total_slots").asInt(), is(3));
        assertThat(root.path("default_generation_settings").path("n_ctx").asInt(), is(8192));
        assertThat(root.path("model_alias").asText(), is("local"));
        assertThat(root.path("modalities").path("vision").asBoolean(), is(true));
        assertThat(root.path("modalities").path("audio").asBoolean(), is(false));
        // All three keys upstream emits must be present: a missing key and an explicit false are not
        // the same thing to a client that checks for the field before trusting the value.
        assertThat(root.path("modalities").has("video"), is(true));
        assertThat(root.path("modalities").path("video").asBoolean(), is(false));
    }

    @Test
    public void propsJsonReportsVideoInputWhenTheModelTakesIt() throws IOException {
        JsonNode with = MAPPER.readTree(
                OpenAiSseFormatter.propsJson("local", 8192, true, true, 1, java.util.Collections.<String>emptyList()));
        assertThat(with.path("modalities").path("video").asBoolean(), is(true));
        assertThat(with.path("modalities").path("vision").asBoolean(), is(true));
        JsonNode without = MAPPER.readTree(
                OpenAiSseFormatter.propsJson("local", 8192, true, false, 1, java.util.Collections.<String>emptyList()));
        assertThat(without.path("modalities").path("video").asBoolean(), is(false));
        assertThat(without.path("modalities").path("vision").asBoolean(), is(true));
    }
}
