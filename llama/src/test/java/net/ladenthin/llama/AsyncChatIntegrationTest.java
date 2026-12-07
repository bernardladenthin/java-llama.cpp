// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.instanceOf;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.io.File;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeUnit;
import net.ladenthin.llama.exception.InvalidRequestException;
import net.ladenthin.llama.json.ChatResponseParser;
import net.ladenthin.llama.parameters.InferenceParameters;
import net.ladenthin.llama.parameters.ModelParameters;
import net.ladenthin.llama.value.Pair;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

/**
 * {@link LlamaModel#chatCompleteAsync(InferenceParameters)} and
 * {@link LlamaModel#chatCompleteTextAsync(InferenceParameters)} complete with what their blocking forms answer
 * (TODO AB12). Every request evaluates its whole prompt ({@code cache_prompt} false), so the greedy answers
 * compare.
 */
@ClaudeGenerated(
        purpose = "Coverage of the two async chat methods: same answer as the blocking calls, a refused request "
                + "completes the future exceptionally with the same exception type.")
class AsyncChatIntegrationTest {

    private static LlamaModel model;

    @BeforeAll
    static void load() {
        assumeTrue(new File(TestConstants.DRAFT_MODEL_PATH).exists(), "draft model missing");
        model = new LlamaModel(new ModelParameters()
                .setModel(TestConstants.DRAFT_MODEL_PATH)
                .setCtxSize(256)
                .setGpuLayers(Integer.getInteger(TestConstants.PROP_TEST_NGL, TestConstants.DEFAULT_TEST_NGL)));
    }

    @AfterAll
    static void close() {
        if (model != null) {
            model.close();
        }
    }

    private static InferenceParameters chat(String question) {
        List<Pair<String, String>> messages = new ArrayList<>();
        messages.add(new Pair<>("user", question));
        return new InferenceParameters("")
                .withMessages(null, messages)
                .withNPredict(8)
                .withSeed(42)
                .withTemperature(0.0f)
                .withCachePrompt(false);
    }

    @Test
    void theAsyncCallsAnswerWhatTheBlockingCallsAnswer() throws Exception {
        InferenceParameters params = chat("Say the word OK.");
        String text = model.chatCompleteText(params);
        assertEquals(text, model.chatCompleteTextAsync(params).get(60, TimeUnit.SECONDS));
        String asyncJson = model.chatCompleteAsync(params).get(60, TimeUnit.SECONDS);
        assertEquals(text, new ChatResponseParser().extractChoiceContent(asyncJson));
    }

    @Test
    void aRefusedRequestCompletesTheFutureExceptionally() {
        InferenceParameters refused = chat("Hi.").withJsonSchema("false");
        ExecutionException plain = assertThrows(
                ExecutionException.class, () -> model.chatCompleteAsync(refused).get(60, TimeUnit.SECONDS));
        assertThat(plain.getCause(), instanceOf(InvalidRequestException.class));
        ExecutionException text = assertThrows(
                ExecutionException.class,
                () -> model.chatCompleteTextAsync(refused).get(60, TimeUnit.SECONDS));
        assertThat(text.getCause(), instanceOf(InvalidRequestException.class));
    }
}
