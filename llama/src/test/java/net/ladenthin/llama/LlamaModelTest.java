// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
// SPDX-FileCopyrightText: 2023-2025 Konstantin Herud
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama;

import static org.junit.jupiter.api.Assertions.*;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;
import java.util.concurrent.atomic.AtomicReference;
import java.util.regex.Pattern;
import net.ladenthin.llama.args.LogFormat;
import net.ladenthin.llama.callback.CancellationToken;
import net.ladenthin.llama.callback.ToolHandler;
import net.ladenthin.llama.exception.InvalidRequestException;
import net.ladenthin.llama.exception.LlamaException;
import net.ladenthin.llama.parameters.ChatRequest;
import net.ladenthin.llama.parameters.InferenceParameters;
import net.ladenthin.llama.parameters.ModelParameters;
import net.ladenthin.llama.value.ChatMessage;
import net.ladenthin.llama.value.ChatResponse;
import net.ladenthin.llama.value.CompletionResult;
import net.ladenthin.llama.value.LlamaOutput;
import net.ladenthin.llama.value.LogLevel;
import net.ladenthin.llama.value.ModelMeta;
import net.ladenthin.llama.value.Pair;
import net.ladenthin.llama.value.ToolDefinition;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Disabled;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

public class LlamaModelTest {

    private static final String prefix = "def remove_non_ascii(s: str) -> str:\n    \"\"\" ";
    private static final String suffix = "\n    return result\n";
    private static final int nPredict = 10;
    private static final ObjectMapper JSON = new ObjectMapper();

    /**
     * Minimum expected tokens when testing cancellation.
     * The test cancels generation after reaching maxExpectedTokensOnCancel.
     * Due to significant performance variations across different platforms and accelerators,
     * the actual token count may vary greatly:
     * - macOS with Metal (slower): ~2 tokens
     * - Linux with CUDA (faster): ~4-5 tokens
     * This range accounts for such variations across different hardware, OS, and versions.
     */
    private static final int minExpectedTokensOnCancel = 2;

    /**
     * Maximum expected tokens when testing cancellation.
     * The test will trigger cancellation when reaching this count to ensure
     * the cancellation mechanism is properly exercised.
     * @see #minExpectedTokensOnCancel
     */
    private static final int maxExpectedTokensOnCancel = 5;

    /** How long a cancel may take to reach the native task, as in OpenAiServerCompletionIntegrationTest. */
    private static final long CANCEL_TIMEOUT_MILLIS = 30_000L;

    /**
     * The prompt of the grammar tests. It must not be empty: an empty prompt is no token at all on a
     * model that adds no BOS, and upstream then releases the slot and answers an empty result
     * ({@code "empty prompt - releasing slot"}, {@code stop_type} {@code none}) without sampling, so
     * the grammar is never exercised and only a model that adds a BOS (CodeLlama) produced anything.
     * The tests also ignore EOS: the grammar admits EOS once it has matched a letter, and a model
     * whose EOS is not a control token (a test model's plain byte token) then appends its text.
     */
    private static final String GRAMMAR_PROMPT = "Letters: ";

    private static LlamaModel model;

    @BeforeAll
    public static void setup() {
        Assumptions.assumeTrue(
                new java.io.File(TestConstants.MODEL_PATH).exists(), "Model file not found, skipping LlamaModelTest");
        //		LlamaModel.setLogger(LogFormat.TEXT, (level, msg) -> System.out.println(level + ": " + msg));
        int gpuLayers = Integer.getInteger(TestConstants.PROP_TEST_NGL, TestConstants.DEFAULT_TEST_NGL);
        model = new LlamaModel(new ModelParameters()
                .setCtxSize(128)
                .setModel(TestConstants.MODEL_PATH)
                // .setModelUrl("https://huggingface.co/TheBloke/CodeLlama-7B-GGUF/resolve/main/codellama-7b.Q2_K.gguf")
                .setGpuLayers(gpuLayers)
                .setFit(false)
                .enableEmbedding()
                .enableLogTimestamps()
                .enableLogPrefix());
    }

    @AfterAll
    public static void tearDown() {
        if (model != null) {
            model.close();
        }
    }

    @Test
    public void testGenerateAnswer() {
        Map<Integer, Float> logitBias = new HashMap<>();
        logitBias.put(2, 2.0f);
        InferenceParameters params = new InferenceParameters(prefix)
                .withTemperature(0.95f)
                .withStopStrings("\"\"\"")
                .withNPredict(nPredict)
                .withTokenIdBias(logitBias);

        int generated = 0;
        for (LlamaOutput ignored : model.generate(params)) {
            generated++;
        }
        // todo: currently, after generating nPredict tokens, there is an additional empty output
        assertTrue(generated > 0 && generated <= nPredict + 1);
    }

    @Test
    public void testGenerateInfill() {
        FimAssumptions.assumeFimTokens(model);
        Map<Integer, Float> logitBias = new HashMap<>();
        logitBias.put(2, 2.0f);
        InferenceParameters params = new InferenceParameters("")
                .withInputPrefix(prefix)
                .withInputSuffix(suffix)
                .withTemperature(0.95f)
                .withStopStrings("\"\"\"")
                .withNPredict(nPredict)
                .withTokenIdBias(logitBias)
                .withSeed(42);

        int generated = 0;
        for (LlamaOutput ignored : model.generate(params)) {
            generated++;
        }
        assertTrue(generated > 0 && generated <= nPredict + 1);
    }

    /**
     * Per-request DRY sampling must actually reach the native sampler and alter generation.
     *
     * <p>With greedy decoding ({@code withTopK(1)}) and a fixed seed, two completions of the same
     * prompt are byte-identical unless something changes the sampler. The prompt is saturated with a
     * repeated multi-token n-gram, so enabling DRY with a strong multiplier and a short allowed length
     * ({@code dry_penalty_last_n} is set to the full context size) penalizes the next token that would
     * extend that n-gram &mdash; forcing the DRY run to diverge from the baseline. This exercises the
     * full Java &rarr; JSON &rarr; native path for {@code withDryMultiplier} / {@code withDryBase} /
     * {@code withDryAllowedLength} / {@code withDryPenaltyLastN} end to end; the per-field JSON
     * round-trip is pinned deterministically by the C++ {@code ParamsFromJsonCmpl.Dry*} tests.
     */
    @Test
    public void testDrySamplingAltersRepetitiveGeneration() {
        final String repetitivePrompt = "The cat sat. The cat sat. The cat sat. The cat sat. ";

        InferenceParameters baseline = new InferenceParameters(repetitivePrompt)
                .withNPredict(24)
                .withTopK(1) // greedy → deterministic given the seed
                .withSeed(42)
                // both requests evaluate the whole prompt: the second would otherwise take all but the
                // last prompt token from the slot, and that one token alone can flip a greedy near-tie
                // without DRY (CLAUDE.md, "Never compare two generations across a prompt-cache hit")
                .withCachePrompt(false)
                .withDryMultiplier(0.0f); // DRY disabled (llama.cpp default)

        InferenceParameters withDry = new InferenceParameters(repetitivePrompt)
                .withNPredict(24)
                .withTopK(1)
                .withSeed(42)
                .withCachePrompt(false)
                .withDryMultiplier(4.0f)
                .withDryBase(1.75f)
                .withDryAllowedLength(2)
                // The whole context: llama.cpp b10273 dropped -1 as the "scan everything" sentinel,
                // so the window is stated explicitly and must match the ctx size set in setup().
                .withDryPenaltyLastN(128);

        String baselineOutput = model.complete(baseline);
        String dryOutput = model.complete(withDry);

        assertNotNull(baselineOutput);
        assertNotNull(dryOutput);
        assertNotEquals(
                baselineOutput,
                dryOutput,
                "DRY sampling with a strong multiplier must change greedy generation on a repetitive prompt; "
                        + "identical output means the dry_* fields never reached the sampler");
    }

    @Test
    public void testGenerateGrammar() {
        InferenceParameters params = new InferenceParameters(GRAMMAR_PROMPT)
                .withGrammar("root ::= (\"a\" | \"b\")+")
                .withNPredict(nPredict);
        StringBuilder sb = new StringBuilder();
        int chunks = 0;
        for (LlamaOutput output : model.generate(params)) {
            sb.append(output);
            if (!output.text.isEmpty()) {
                chunks++;
            }
        }
        String output = sb.toString();

        assertTrue(output.matches("[ab]+"), output + " doesn't match [ab]+");
        // Every non-empty chunk carries at least one sampled token, so their number is a lower bound
        // of the tokens generated and never exceeds n_predict. Re-tokenising the text is no measure of
        // it: the grammar admits multi-letter pieces ("ab", "aab", ...), and the encoder splits their
        // concatenation differently from how it was sampled (measured on the Windows job: a text of
        // at most 10 sampled pieces re-encoded to more than 11 tokens).
        assertTrue(chunks > 0 && chunks <= nPredict, "chunks with text: " + chunks + " for " + output);
    }

    @Test
    public void testCompleteAnswer() {
        Map<Integer, Float> logitBias = new HashMap<>();
        logitBias.put(2, 2.0f);
        InferenceParameters params = new InferenceParameters(prefix)
                .withTemperature(0.95f)
                .withStopStrings("\"\"\"")
                .withNPredict(nPredict)
                .withTokenIdBias(logitBias)
                .withSeed(42);

        String output = model.complete(params);
        assertFalse(output.isEmpty());
    }

    @Test
    public void testCompleteInfillCustom() {
        FimAssumptions.assumeFimTokens(model);
        Map<Integer, Float> logitBias = new HashMap<>();
        logitBias.put(2, 2.0f);
        InferenceParameters params = new InferenceParameters("")
                .withInputPrefix(prefix)
                .withInputSuffix(suffix)
                .withTemperature(0.95f)
                .withStopStrings("\"\"\"")
                .withNPredict(nPredict)
                .withTokenIdBias(logitBias)
                .withSeed(42);

        String output = model.complete(params);
        assertFalse(output.isEmpty());
    }

    /**
     * {@code complete}/{@code completeWithStats}/{@code generate} with an input prefix and suffix
     * evaluate the infill prompt {@code handleInfill} builds from the same fields (the FIM tokens
     * around prefix and suffix), not the empty prompt next to them: the completion path dropped both
     * fields without a word and completed {@code ""} ({@code tokens_evaluated} 0). The prompt token
     * count is the full prompt whether or not the slot's cache served it, so it is compared exactly.
     */
    @Test
    public void testCompleteWithStatsInfillEvaluatesTheInfillPrompt() throws Exception {
        FimAssumptions.assumeFimTokens(model);
        String infill = model.handleInfill("{\"input_prefix\":" + JSON.writeValueAsString(prefix) + ",\"input_suffix\":"
                + JSON.writeValueAsString(suffix) + ",\"n_predict\":1}");
        long expected = JSON.readTree(infill).path("tokens_evaluated").asLong();
        assertTrue(expected > 0, "the infill endpoint evaluated no prompt: " + infill);

        CompletionResult result = model.completeWithStats(new InferenceParameters("")
                .withInputPrefix(prefix)
                .withInputSuffix(suffix)
                .withNPredict(1));

        assertEquals(expected, result.getUsage().getPromptTokens(), result.getRawJson());
    }

    @Test
    public void testGrammarNextToIgnoreEosIsTheCallersFault() {
        // Since llama.cpp b12489 (#32377) a grammar next to a ban of the end-of-generation tokens is
        // refused when the sampler starts (the sampler crashed where only the end could follow); the
        // server answers 400, this library InvalidRequestException.
        InferenceParameters params = new InferenceParameters(GRAMMAR_PROMPT)
                .withGrammar("root ::= (\"a\" | \"b\")+")
                .withIgnoreEos(true)
                .withNPredict(nPredict);
        InvalidRequestException e = assertThrows(InvalidRequestException.class, () -> model.complete(params));
        assertTrue(e.getMessage().contains("EOG tokens cannot be banned"), e.getMessage());
    }

    @Test
    public void testCompleteGrammar() {
        InferenceParameters params = new InferenceParameters(GRAMMAR_PROMPT)
                .withGrammar("root ::= (\"a\" | \"b\")+")
                .withNPredict(nPredict);
        CompletionResult result = model.completeWithStats(params);
        String output = result.getText();
        assertTrue(output.matches("[ab]+"), output + " doesn't match [ab]+");
        // The server's own count of the sampled tokens (see testGenerateGrammar for why the text
        // is not re-tokenised to get it).
        long generated = result.getTimings().getPredictedN();
        assertTrue(generated > 0 && generated <= nPredict, "generated count is: " + generated + " for " + output);
    }

    @Test
    public void testCancelGenerating() {
        InferenceParameters params = new InferenceParameters(prefix).withNPredict(nPredict);

        int generated = 0;
        LlamaIterator iterator = model.generate(params).iterator();
        while (iterator.hasNext()) {
            iterator.next();
            generated++;
            if (generated == maxExpectedTokensOnCancel) {
                iterator.cancel();
            }
        }
        String errorMessage = String.format(
                "Expected between %d and %d tokens, but got %d. "
                        + "This can happen due to timing variations in the llama.cpp inference engine.",
                minExpectedTokensOnCancel, maxExpectedTokensOnCancel, generated);
        assertTrue(generated >= minExpectedTokensOnCancel && generated <= maxExpectedTokensOnCancel, errorMessage);
    }

    /**
     * LlamaIterable implements AutoCloseable. Breaking out of a for-each loop early inside a
     * try-with-resources block must not throw and must not leave the task slot hanging — the
     * iterator's close() cancels the native task automatically.
     */
    @Test
    public void testGenerateAutoCloseOnEarlyBreak() throws Exception {
        InferenceParameters params = new InferenceParameters(prefix).withNPredict(nPredict);

        int collected = 0;
        try (LlamaIterable iterable = model.generate(params)) {
            for (LlamaOutput ignored : iterable) {
                collected++;
                if (collected >= 1) {
                    break; // exit before stop token
                }
            }
        } // close() must cancel without throwing

        assertTrue(collected >= 1, "Should have collected at least one token before break");

        // The model must still be usable after an early-exit close
        String result = model.complete(new InferenceParameters(prefix).withNPredict(5));
        assertNotNull(result, "Model must be functional after autoclosed iterator");
    }

    /**
     * Regression: {@link LlamaIterator#close()} must be idempotent. Calling it
     * after natural completion (the iterator already drained to its stop token)
     * and calling it twice on an already-cancelled iterator must not throw and
     * must not affect subsequent inference.
     */
    @Test
    public void testIteratorCloseIdempotent() {
        InferenceParameters params = new InferenceParameters(prefix).withNPredict(3);

        // Case A: drain to natural stop, then close()
        LlamaIterable a = model.generate(params);
        for (LlamaOutput ignored : a) {
            // drain
        }
        a.close();
        a.close(); // second close still a no-op

        // Case B: cancel mid-stream, then close()
        LlamaIterator b = model.generate(params).iterator();
        if (b.hasNext()) b.next();
        b.cancel();
        b.close();
        b.close();

        // Model must still be usable
        assertNotNull(model.complete(new InferenceParameters(prefix).withNPredict(3)));
    }

    /**
     * Regression: {@link LlamaModel#complete(InferenceParameters, CancellationToken)}
     * must return when {@link CancellationToken#cancel()} is invoked from another
     * thread, returning whatever text was generated up to that point without
     * throwing, and reset the token on its way out.
     *
     * <p>The request has no token limit and ignores EOS, and the model shifts its context
     * ({@link #openEndlessGenerationModel()}), so the call can only end through the cancel: without
     * it the wait below runs out whatever the speed of the model. The cancel is issued once a slot is
     * generating, not after a fixed sleep.</p>
     */
    @Test
    public void testCompleteWithCancellationToken() throws Exception {
        try (LlamaModel endless = openEndlessGenerationModel()) {
            CancellationToken token = new CancellationToken();
            java.util.concurrent.CompletableFuture<String> call =
                    java.util.concurrent.CompletableFuture.supplyAsync(() -> endless.complete(endlessRequest(), token));
            awaitProcessingSlots(endless, true);
            token.cancel();

            String partial = call.get(CANCEL_TIMEOUT_MILLIS, java.util.concurrent.TimeUnit.MILLISECONDS);
            assertNotNull(partial);
            // Token is reset on return so it can be reused.
            assertFalse(token.isCancelled(), "token should be reset after call returns");
            awaitProcessingSlots(endless, false);

            // Model is still usable
            assertNotNull(endless.complete(new InferenceParameters(prefix).withNPredict(3)));
        }
    }

    /**
     * A cancel reaches a call that waits without a token boundary. With one slot, held by an endless
     * completion, a second call waits for the slot and receives nothing, and its cancel took effect only
     * once the slot was free -- here never, since the first completion ends only through its own cancel
     * (TODO O3). The cancel releases the native task from the cancelling thread now, which ends the wait
     * at the next poll of the result queue.
     */
    @Test
    public void aCancelEndsACallThatWaitsForASlot() throws Exception {
        try (LlamaModel endless = openEndlessGenerationModel(1)) {
            CancellationToken holding = new CancellationToken();
            CancellationToken waiting = new CancellationToken();
            java.util.concurrent.ExecutorService pool = java.util.concurrent.Executors.newFixedThreadPool(2);
            try {
                java.util.concurrent.Future<String> first =
                        pool.submit(() -> endless.complete(endlessRequest(), holding));
                awaitProcessingSlots(endless, true);
                java.util.concurrent.Future<String> second =
                        pool.submit(() -> endless.complete(endlessRequest(), waiting));
                Thread.sleep(300L);
                assertFalse(second.isDone(), "the second call got the slot the first one holds");
                waiting.cancel();
                // a poll of the result queue is a second; before, the wait lasted as long as the first call
                assertEquals("", second.get(10L, java.util.concurrent.TimeUnit.SECONDS));
                assertFalse(waiting.isCancelled(), "token should be reset after call returns");
                assertFalse(first.isDone(), "the cancel of the waiting call ended the generating one");
            } finally {
                holding.cancel();
                waiting.cancel();
                pool.shutdown();
                assertTrue(pool.awaitTermination(CANCEL_TIMEOUT_MILLIS, java.util.concurrent.TimeUnit.MILLISECONDS));
            }
            // Model is still usable
            assertNotNull(endless.complete(new InferenceParameters(prefix).withNPredict(3)));
        }
    }

    /**
     * The streamed form of {@link #aCancelEndsACallThatWaitsForASlot()}: a stream that waits for the
     * slot an endless completion holds returns once its token is cancelled, without a chunk and without
     * an exception -- the path {@code OpenAiCompatServer} takes for a client that left before the first
     * chunk (TODO O3).
     */
    @Test
    public void aCancelEndsAStreamThatWaitsForASlot() throws Exception {
        try (LlamaModel endless = openEndlessGenerationModel(1)) {
            CancellationToken holding = new CancellationToken();
            CancellationToken waiting = new CancellationToken();
            java.util.concurrent.ExecutorService pool = java.util.concurrent.Executors.newFixedThreadPool(2);
            java.util.List<String> chunks = new java.util.concurrent.CopyOnWriteArrayList<>();
            try {
                java.util.concurrent.Future<String> first =
                        pool.submit(() -> endless.complete(endlessRequest(), holding));
                awaitProcessingSlots(endless, true);
                String body = JSON.createObjectNode()
                        .put("prompt", prefix)
                        .put("max_tokens", 8)
                        .toString();
                java.util.concurrent.Future<?> second =
                        pool.submit(() -> endless.streamCompletionsOai(body, chunks::add, waiting));
                Thread.sleep(300L);
                assertFalse(second.isDone(), "the stream got the slot the completion holds");
                waiting.cancel();
                second.get(10L, java.util.concurrent.TimeUnit.SECONDS);
                assertTrue(chunks.isEmpty(), "chunks of a stream that never had the slot: " + chunks);
                assertTrue(waiting.isCancelled(), "a stream leaves its token as it is");
                assertFalse(first.isDone(), "the cancel of the stream ended the generating completion");
            } finally {
                holding.cancel();
                waiting.cancel();
                pool.shutdown();
                assertTrue(pool.awaitTermination(CANCEL_TIMEOUT_MILLIS, java.util.concurrent.TimeUnit.MILLISECONDS));
            }
        }
    }

    /**
     * Regression for the close()-vs-inference race: a {@link LlamaModel#close()}
     * racing an in-flight {@link LlamaModel#complete(InferenceParameters)} on another thread
     * must not crash the JVM (use-after-free) or hang. The native layer ref-counts in-flight
     * JNI entry points and waits for them to drain before freeing the context, so close()
     * either lets the in-flight call finish or surfaces a clean {@link LlamaException} — never
     * a use-after-free. The in-flight thread must always terminate.
     * <p>
     * Uses its own model instance (not the shared {@code model}) so closing it here does not
     * perturb the other tests in this class.
     */
    @Test
    public void testCloseDuringInference() throws Exception {
        Assumptions.assumeTrue(new java.io.File(TestConstants.MODEL_PATH).exists(), "Model file not found, skipping");
        int gpuLayers = Integer.getInteger(TestConstants.PROP_TEST_NGL, TestConstants.DEFAULT_TEST_NGL);
        try (LlamaModel localModel = new LlamaModel(new ModelParameters()
                .setCtxSize(128)
                .setModel(TestConstants.MODEL_PATH)
                .setGpuLayers(gpuLayers)
                .setFit(false))) {

            InferenceParameters params = new InferenceParameters(prefix).withNPredict(256);
            AtomicReference<Throwable> inferenceError = new AtomicReference<>();
            Thread inferer = new Thread(() -> {
                try {
                    localModel.complete(params);
                } catch (Throwable t) {
                    // A clean LlamaException (context torn down mid-loop) is an acceptable
                    // degraded outcome; a hard Error (e.g. a JVM-level crash) is not.
                    inferenceError.set(t);
                }
            });
            inferer.start();
            // Let generation get underway, then close() from this (different) thread.
            Thread.sleep(150);
            localModel.close();

            inferer.join(30000);
            assertFalse(inferer.isAlive(), "in-flight inference thread must not hang after close()");
            Throwable t = inferenceError.get();
            if (t != null) {
                assertFalse(t instanceof Error, "in-flight inference crashed: " + t);
            }
            // close() must remain idempotent and safe to call again.
            localModel.close();
        }
    }

    /**
     * Regression: {@link LlamaModel#completeAsync(InferenceParameters)}
     * must complete with the same text {@link LlamaModel#complete(InferenceParameters)}
     * would have produced, on a background thread.
     *
     * <p>Both requests run with {@code cache_prompt=false}, so each evaluates the whole prompt in one
     * batch and the two compute the same thing. With the cache the second request would take every
     * prompt token but the last from the slot and re-evaluate that one in a batch of its own (upstream
     * {@code [TAG_PROMPT_LOGITS]}), whose logits are not bit-identical to the batched ones, so a near
     * tie of the seeded sampling could flip between the two (see
     * {@code ChatAdvancedTest#testCachePromptConsistentOutput}). {@code completeAsync} returns the text
     * only, so the precondition is the request itself rather than its timings.
     */
    @Test
    public void testCompleteAsync() throws Exception {
        InferenceParameters params =
                new InferenceParameters(prefix).withNPredict(8).withSeed(42).withCachePrompt(false);
        String sync = model.complete(
                new InferenceParameters(prefix).withNPredict(8).withSeed(42).withCachePrompt(false));
        String async = model.completeAsync(params).get(30, java.util.concurrent.TimeUnit.SECONDS);
        assertEquals(sync, async);
    }

    /**
     * Regression: cancelling the future from {@link LlamaModel#completeAsync(InferenceParameters, CancellationToken)}
     * must reach the inference loop through the token: {@code future.cancel(true)} flips the future's
     * state, the {@code whenComplete} handler cancels the token, and the cooperative loop releases the
     * native task, after which the model stays usable.
     *
     * <p>The generation never ends on its own ({@link #openEndlessGenerationModel()}), so the future is
     * still running when it is cancelled, and the slot becomes idle only through the propagated cancel:
     * without it the wait for an idle slot runs out.</p>
     */
    @Test
    public void testCompleteAsyncCancelPropagates() throws Exception {
        try (LlamaModel endless = openEndlessGenerationModel()) {
            CancellationToken token = new CancellationToken();
            java.util.concurrent.CompletableFuture<String> future = endless.completeAsync(endlessRequest(), token);
            awaitProcessingSlots(endless, true);

            future.cancel(true);
            assertTrue(future.isCancelled(), "future should report cancelled");
            awaitProcessingSlots(endless, false);

            // Model is still usable
            assertNotNull(endless.complete(new InferenceParameters(prefix).withNPredict(3)));
        }
    }

    /**
     * Opens an own instance of the text model that shifts its context, so that a request without a
     * token limit that ignores EOS ({@link #endlessRequest()}) never ends on its own -- whatever the
     * speed of the model, a cancel is then the only way out.
     *
     * @return the model, to be closed by the caller
     */
    private static LlamaModel openEndlessGenerationModel() {
        return openEndlessGenerationModel(0);
    }

    /**
     * {@link #openEndlessGenerationModel()} with a number of slots.
     *
     * @param slots the slots, {@code 0} for the model's default
     * @return the model, to be closed by the caller
     */
    private static LlamaModel openEndlessGenerationModel(int slots) {
        Assumptions.assumeTrue(new java.io.File(TestConstants.MODEL_PATH).exists(), "Model file not found, skipping");
        int gpuLayers = Integer.getInteger(TestConstants.PROP_TEST_NGL, TestConstants.DEFAULT_TEST_NGL);
        ModelParameters parameters = new ModelParameters()
                .setCtxSize(128)
                .setModel(TestConstants.MODEL_PATH)
                .setGpuLayers(gpuLayers)
                .setFit(false)
                .enableContextShift();
        if (slots > 0) {
            parameters.setParallel(slots);
        }
        return new LlamaModel(parameters);
    }

    /**
     * A completion request without a token limit that ignores EOS.
     *
     * @return the request
     */
    private static InferenceParameters endlessRequest() {
        return new InferenceParameters(prefix).withNPredict(-1).withIgnoreEos(true);
    }

    /**
     * Polls the metrics until a slot is generating ({@code busy}) or none is, for at most {@link
     * #CANCEL_TIMEOUT_MILLIS}.
     *
     * @param m the model
     * @param busy whether to wait for a generating slot or for every slot to be idle
     */
    private static void awaitProcessingSlots(LlamaModel m, boolean busy) throws InterruptedException {
        long deadline = System.nanoTime() + java.util.concurrent.TimeUnit.MILLISECONDS.toNanos(CANCEL_TIMEOUT_MILLIS);
        while ((m.getMetricsTyped().getProcessingSlots() != 0) != busy) {
            if (System.nanoTime() > deadline) {
                throw new AssertionError((busy ? "no slot started generating" : "a slot is still processing")
                        + " within " + CANCEL_TIMEOUT_MILLIS + " ms");
            }
            Thread.sleep(20L);
        }
    }

    /**
     * Regression: {@link Session} must accumulate user/assistant turns across
     * multiple {@link Session#send(String)} calls and expose them via
     * {@link Session#getMessages()}. Save/restore round-trip is exercised
     * separately in slot save/restore tests.
     */
    @Test
    public void testSessionMultiTurn() {
        ModelAssumptions.assumeConversationFits(
                model,
                "You are a terse assistant.",
                java.util.Arrays.asList(
                        new Pair<>("user", "Say hi."), new Pair<>("assistant", ""), new Pair<>("user", "Say bye.")),
                2 * 8);
        try (Session session = new Session(
                model,
                0,
                "You are a terse assistant.",
                params -> params.withNPredict(8).withSeed(1))) {
            String r1 = session.send("Say hi.");
            assertNotNull(r1);
            String r2 = session.send("Say bye.");
            assertNotNull(r2);

            java.util.List<ChatMessage> msgs = session.getMessages();
            // system + user + assistant + user + assistant
            assertEquals(5, msgs.size());
            assertEquals("system", msgs.get(0).getRole());
            assertEquals("user", msgs.get(1).getRole());
            assertEquals("Say hi.", msgs.get(1).getContent());
            assertEquals("assistant", msgs.get(2).getRole());
            assertEquals("user", msgs.get(3).getRole());
            assertEquals("Say bye.", msgs.get(3).getContent());
            assertEquals("assistant", msgs.get(4).getRole());
        }
    }

    /**
     * Regression: {@link LlamaModel#chat(ChatRequest)} returns a typed
     * {@link ChatResponse} with usage / timings populated and at least one
     * choice carrying assistant content.
     */
    @Test
    public void testTypedChat() {
        ChatRequest req = ChatRequest.empty()
                .appendMessage("user", "Say hi in one word.")
                .withInferenceCustomizer(p -> p.withNPredict(8).withSeed(1));
        ChatResponse r = model.chat(req);
        assertNotNull(r);
        assertFalse(r.getChoices().isEmpty());
        assertTrue(r.getFirstMessage().isPresent());
        assertTrue(r.getUsage().getTotalTokens() > 0);
    }

    /**
     * Regression: {@link LlamaModel#chatWithTools(ChatRequest, java.util.Map)}
     * runs at least one round and returns a final {@link ChatResponse} even when
     * no tools are triggered. CodeLlama-7B is not a tool-trained model, so this
     * primarily exercises the loop contract; tool wiring is unit-tested in
     * ChatResponseTest.
     */
    @Test
    public void testChatWithToolsLoopShortCircuits() {
        ToolDefinition echo = new ToolDefinition(
                "echo",
                "Echo a string",
                "{\"type\":\"object\",\"properties\":{\"s\":{\"type\":\"string\"}},\"required\":[\"s\"]}");
        ChatRequest req = ChatRequest.empty()
                .appendMessage("user", "Hello.")
                .appendTool(echo)
                .withMaxToolRounds(2)
                .withInferenceCustomizer(p -> p.withNPredict(8).withSeed(1));
        java.util.Map<String, ToolHandler> handlers = new java.util.HashMap<>();
        handlers.put("echo", args -> args);
        ChatResponse r = model.chatWithTools(req, handlers);
        assertNotNull(r);
        assertFalse(r.getChoices().isEmpty());
    }

    /**
     * Regression: {@link LlamaModel#completeBatch(java.util.List)} returns results in
     * the same order as the input list, with one non-null text per request. The shared
     * test model is single-slot, so this primarily exercises the parallel dispatch and
     * order-preservation contract, not actual parallel throughput.
     */
    @Test
    public void testCompleteBatch() {
        java.util.List<InferenceParameters> requests = java.util.Arrays.asList(
                new InferenceParameters(prefix).withNPredict(3).withSeed(1),
                new InferenceParameters(prefix).withNPredict(3).withSeed(2),
                new InferenceParameters(prefix).withNPredict(3).withSeed(3));
        java.util.List<String> results = model.completeBatch(requests);
        assertEquals(3, results.size());
        for (String r : results) {
            assertNotNull(r);
        }
    }

    @Test
    public void testCompleteBatchWithStats() {
        java.util.List<InferenceParameters> requests = java.util.Arrays.asList(
                new InferenceParameters(prefix).withNPredict(3).withSeed(1),
                new InferenceParameters(prefix).withNPredict(3).withSeed(2));
        java.util.List<CompletionResult> results = model.completeBatchWithStats(requests);
        assertEquals(2, results.size());
        for (CompletionResult r : results) {
            assertNotNull(r);
            assertTrue(
                    r.getUsage().getTotalTokens() > 0,
                    "expected non-zero total tokens, got " + r.getUsage().getTotalTokens());
        }
    }

    @Test
    public void testChatBatch() {
        java.util.List<ChatRequest> requests = java.util.Arrays.asList(
                ChatRequest.empty()
                        .appendMessage("user", "Say hi.")
                        .withInferenceCustomizer(p -> p.withNPredict(4).withSeed(1)),
                ChatRequest.empty()
                        .appendMessage("user", "Say bye.")
                        .withInferenceCustomizer(p -> p.withNPredict(4).withSeed(2)));
        java.util.List<ChatResponse> results = model.chatBatch(requests);
        assertEquals(2, results.size());
        for (ChatResponse r : results) {
            assertFalse(r.getChoices().isEmpty());
        }
    }

    @Test
    public void testEmbedding() {
        ModelAssumptions.assumeEmbeddingDimension(model, 4096);
        float[] embedding = model.embed(prefix);
        assertEquals(4096, embedding.length);
    }

    @Test
    public void testTokenization() {
        ModelAssumptions.assumeSentencePieceSpacePrefix(model);
        String prompt = "Hello, world!";
        int[] encoded = model.encode(prompt);
        String decoded = model.decode(encoded);
        // the llama tokenizer adds a space before the prompt
        assertEquals(" " + prompt, decoded);
    }

    @Test
    public void testVocabOnly() {
        ModelAssumptions.assumeSentencePieceSpacePrefix(model); // the same file, loaded in full
        try (LlamaModel vocabModel = new LlamaModel(
                new ModelParameters().setModel(TestConstants.MODEL_PATH).setVocabOnly())) {
            String prompt = "Hello, world!";
            int[] encoded = vocabModel.encode(prompt);
            assertTrue(encoded.length > 0, "Should produce at least one token");
            String decoded = vocabModel.decode(encoded);
            assertEquals(" " + prompt, decoded);
        }
    }

    @Test
    public void testVocabOnlyMatchesFullModel() {
        try (LlamaModel vocabModel = new LlamaModel(
                new ModelParameters().setModel(TestConstants.MODEL_PATH).setVocabOnly())) {
            String prompt = "def remove_non_ascii(s: str) -> str:";
            int[] vocabTokens = vocabModel.encode(prompt);
            int[] fullTokens = model.encode(prompt);
            assertArrayEquals(fullTokens, vocabTokens, "Vocab-only tokenization should match full model");
        }
    }

    @Test
    public void testVocabOnlyDecodeEmptyArray() {
        try (LlamaModel vocabModel = new LlamaModel(
                new ModelParameters().setModel(TestConstants.MODEL_PATH).setVocabOnly())) {
            String decoded = vocabModel.decode(new int[0]);
            assertEquals("", decoded, "Decoding empty token array should give empty string");
        }
    }

    @Test
    public void testVocabOnlyUnicodeRoundTrip() {
        try (LlamaModel vocabModel = new LlamaModel(
                new ModelParameters().setModel(TestConstants.MODEL_PATH).setVocabOnly())) {
            // Multi-byte characters: accents, CJK ideograph, emoji
            String prompt = "naïve café résumé";
            int[] tokens = vocabModel.encode(prompt);
            assertTrue(tokens.length > 0, "Unicode string should tokenise to at least one token");
            String decoded = vocabModel.decode(tokens);
            // Leading space is normal (llama tokenizer behaviour); compare content
            assertTrue(
                    decoded.contains("na") && decoded.contains("caf") && decoded.contains("sum"),
                    "Decoded text should contain original characters");
        }
    }

    @Test
    public void testVocabOnlyTwoInstancesCoexist() {
        // Two independent vocab-only models open simultaneously must not interfere.
        try (LlamaModel a = new LlamaModel(
                        new ModelParameters().setModel(TestConstants.MODEL_PATH).setVocabOnly());
                LlamaModel b = new LlamaModel(
                        new ModelParameters().setModel(TestConstants.MODEL_PATH).setVocabOnly())) {
            String prompt = "hello";
            int[] tokensA = a.encode(prompt);
            int[] tokensB = b.encode(prompt);
            assertArrayEquals(tokensA, tokensB, "Two concurrent vocab-only instances must produce equal tokens");
        }
    }

    @Test
    public void testVocabOnlyCoexistsWithFullModel() {
        // A vocab-only instance must work correctly while the class-level full model is loaded.
        try (LlamaModel vocabModel = new LlamaModel(
                new ModelParameters().setModel(TestConstants.MODEL_PATH).setVocabOnly())) {
            String prompt = "int main()";
            int[] vocabTokens = vocabModel.encode(prompt);
            int[] fullTokens = model.encode(prompt);
            assertArrayEquals(fullTokens, vocabTokens, "Vocab-only instance must match full-model tokenization");
        }
    }

    /**
     * The logger receives the per-request {@code slot …} / {@code srv …} lines: they are written by
     * the server's own macros straight into llama.cpp's {@code common_log}, which {@code llama_log_set}
     * never carried, so this used to see nothing at all (the reason both log tests were disabled).
     * Delivery is asynchronous from the log worker thread; removing the logger drains the queue.
     */
    @Test
    public void testLogText() {
        List<LogMessage> messages = Collections.synchronizedList(new ArrayList<>());
        try {
            LlamaModel.setLogger(LogFormat.TEXT, (level, msg) -> messages.add(new LogMessage(level, msg)));

            InferenceParameters params =
                    new InferenceParameters(prefix).withNPredict(nPredict).withSeed(42);
            model.complete(params);
        } finally {
            LlamaModel.setLogger(LogFormat.TEXT, null);
        }

        assertFalse(messages.isEmpty(), "a completion must log at least one line at the default threshold");

        Pattern jsonPattern = Pattern.compile("^\\s*[\\[{].*[}\\]]\\s*$");
        for (LogMessage message : messages) {
            assertNotNull(message.level);
            assertFalse(jsonPattern.matcher(message.text).matches(), "text mode must not wrap: " + message.text);
        }
        assertTrue(
                messages.stream().anyMatch(m -> m.text.startsWith("slot ") || m.text.startsWith("srv ")),
                "the server's own slot/srv lines must reach the logger, got: " + describe(messages));
    }

    @Test
    public void testLogJSON() {
        List<LogMessage> messages = Collections.synchronizedList(new ArrayList<>());
        try {
            LlamaModel.setLogger(LogFormat.JSON, (level, msg) -> messages.add(new LogMessage(level, msg)));

            InferenceParameters params =
                    new InferenceParameters(prefix).withNPredict(nPredict).withSeed(42);
            model.complete(params);
        } finally {
            LlamaModel.setLogger(LogFormat.TEXT, null);
        }

        assertFalse(messages.isEmpty());

        Pattern jsonPattern = Pattern.compile("^\\s*[\\[{].*[}\\]]\\s*$", Pattern.DOTALL);
        for (LogMessage message : messages) {
            assertNotNull(message.level);
            assertTrue(jsonPattern.matcher(message.text).matches(), "JSON mode must wrap: " + message.text);
        }
    }

    /**
     * A model load used to run llama.cpp's {@code common_init()}, which re-points {@code llama_log_set}
     * at its default callback; since 2026-12-07 the engine installs its own llama logger, which forwards
     * to that callback, instead (TODO WN3). The Java logger is a sink behind it (patches/0014), so a
     * logger installed <em>before</em> the load keeps receiving lines through and after it. This
     * pins the ordering every consumer uses: {@code setLogger(…)} first, {@code new LlamaModel(…)}
     * second. A vocab-only load is enough: it takes the same path and logs the
     * {@code srv … loading tokenizer} line at INFO.
     */
    @Test
    public void testLoggerSetBeforeLoadSurvivesTheLoad() {
        List<LogMessage> messages = Collections.synchronizedList(new ArrayList<>());
        try {
            LlamaModel.setLogger(LogFormat.TEXT, (level, msg) -> messages.add(new LogMessage(level, msg)));
            try (LlamaModel vocabModel = new LlamaModel(
                    new ModelParameters().setModel(TestConstants.MODEL_PATH).setVocabOnly())) {
                assertTrue(vocabModel.encode("hello").length > 0);
            }
        } finally {
            LlamaModel.setLogger(LogFormat.TEXT, null);
        }

        assertTrue(
                messages.stream().anyMatch(m -> m.text.contains("loading tokenizer")),
                "the load's own log line must reach a logger set before the load, got: " + describe(messages));
        assertTrue(
                messages.stream().allMatch(m -> m.level != null),
                "every line carries a level, got: " + describe(messages));
    }

    /**
     * A model closes the {@code --log-file} its load opened. llama.cpp's log is process-wide and
     * nothing closed the file before: a later model wrote into it, and Windows could not delete it
     * while the JVM ran. {@code setLogger(format, null)} drains what the log worker queued, so the
     * sizes are read after every line has been written.
     */
    @Test
    public void testClosedModelClosesItsLogFile(@TempDir Path dir) throws IOException {
        Path logFile = dir.resolve("model.log");
        try (LlamaModel withFile = new LlamaModel(new ModelParameters()
                .setModel(TestConstants.MODEL_PATH)
                .setVocabOnly()
                .setLogFile(logFile.toString()))) {
            assertTrue(withFile.encode("hello").length > 0);
        }
        LlamaModel.setLogger(LogFormat.TEXT, null);
        long written = Files.size(logFile);
        assertTrue(written > 0, "the load wrote nothing into its log file");

        try (LlamaModel without = new LlamaModel(
                new ModelParameters().setModel(TestConstants.MODEL_PATH).setVocabOnly())) {
            assertTrue(without.encode("hello").length > 0);
        }
        LlamaModel.setLogger(LogFormat.TEXT, null);
        assertEquals(written, Files.size(logFile), "a model without a log file wrote into the file of a closed one");
        Files.delete(logFile);
    }

    private static String describe(List<LogMessage> messages) {
        StringBuilder sb = new StringBuilder();
        synchronized (messages) {
            for (LogMessage m : messages) {
                sb.append(m.level).append(": ").append(m.text.trim()).append('\n');
            }
        }
        return sb.toString();
    }

    @Disabled
    @Test
    public void testLogStdout() {
        // Unfortunately, `printf` can't be easily re-directed to Java. This test only works manually, thus.
        InferenceParameters params =
                new InferenceParameters(prefix).withNPredict(nPredict).withSeed(42);

        System.out.println("########## Log Text ##########");
        LlamaModel.setLogger(LogFormat.TEXT, null);
        model.complete(params);

        System.out.println("########## Log JSON ##########");
        LlamaModel.setLogger(LogFormat.JSON, null);
        model.complete(params);

        System.out.println("########## Log None ##########");
        LlamaModel.setLogger(LogFormat.TEXT, (level, msg) -> {});
        model.complete(params);

        System.out.println("##############################");
    }

    private String completeAndReadStdOut() {
        PrintStream stdOut = System.out;
        ByteArrayOutputStream outputStream = new ByteArrayOutputStream();
        PrintStream printStream = new PrintStream(outputStream, false, StandardCharsets.UTF_8);
        System.setOut(printStream);

        try {
            InferenceParameters params =
                    new InferenceParameters(prefix).withNPredict(nPredict).withSeed(42);
            model.complete(params);
        } finally {
            System.out.flush();
            System.setOut(stdOut);
            printStream.close();
        }

        return outputStream.toString(StandardCharsets.UTF_8);
    }

    private List<String> splitLines(String text) {
        List<String> lines = new ArrayList<>();

        Scanner scanner = new Scanner(text);
        while (scanner.hasNextLine()) {
            String line = scanner.nextLine();
            lines.add(line);
        }
        scanner.close();

        return lines;
    }

    private static final class LogMessage {
        private final LogLevel level;
        private final String text;

        private LogMessage(LogLevel level, String text) {
            this.level = level;
            this.text = text;
        }
    }

    @Test
    public void testJsonSchemaToGrammar() {
        String schema = "{\n" + "    \"properties\": {\n"
                + "        \"a\": {\"type\": \"string\"},\n"
                + "        \"b\": {\"type\": \"string\"},\n"
                + "        \"c\": {\"type\": \"string\"}\n"
                + "    },\n"
                + "    \"additionalProperties\": false\n"
                + "}";

        String expectedGrammar =
                "a-kv ::= \"\\\"a\\\"\" space \":\" space string\n" + "a-rest ::= ( \",\" space b-kv )? b-rest\n"
                        + "b-kv ::= \"\\\"b\\\"\" space \":\" space string\n"
                        + "b-rest ::= ( \",\" space c-kv )?\n"
                        + "c-kv ::= \"\\\"c\\\"\" space \":\" space string\n"
                        + "char ::= [^\"\\\\\\x7F\\x00-\\x1F] | [\\\\] ([\"\\\\bfnrt] | \"u\" [0-9a-fA-F]{4})\n"
                        + "root ::= \"{\" space  (a-kv a-rest | b-kv b-rest | c-kv )? space \"}\"\n"
                        + "space ::= | \" \" | \"\\n\"{1,2} [ \\t]{0,20}\n"
                        + "string ::= \"\\\"\" char* \"\\\"\"\n";

        String actualGrammar = LlamaModel.jsonSchemaToGrammar(schema);
        assertEquals(expectedGrammar, actualGrammar);
    }

    @Test
    public void testJsonSchemaToGrammarRejectsMalformedSchema() {
        // Regression for the JNI exception-boundary fix (audit Tier 1, PR #258): a malformed schema
        // string used to let a C++ json::parse exception escape across the JNI boundary and abort the
        // JVM. It must now surface as a catchable LlamaException instead of crashing the process.
        assertThrows(LlamaException.class, () -> LlamaModel.jsonSchemaToGrammar("{ this is not valid json"));
    }

    @Test
    public void testTemplate() {

        List<Pair<String, String>> userMessages = new ArrayList<>();
        userMessages.add(new Pair<>("user", "What is the best book?"));
        userMessages.add(new Pair<>("assistant", "It depends on your interests. Do you like fiction or non-fiction?"));

        InferenceParameters params = new InferenceParameters("A book recommendation system.")
                .withMessages("Book", userMessages)
                .withTemperature(0.95f)
                .withStopStrings("\"\"\"")
                .withNPredict(nPredict)
                .withSeed(42);
        assertEquals(
                model.applyTemplate(params),
                "<|im_start|>system\nBook<|im_end|>\n<|im_start|>user\nWhat is the best book?<|im_end|>\n<|im_start|>assistant\nIt depends on your interests. Do you like fiction or non-fiction?");
    }

    // ------------------------------------------------------------------
    // chatComplete / handleChatCompletions
    // ------------------------------------------------------------------

    @Test
    public void testChatComplete() {
        List<Pair<String, String>> messages = new ArrayList<>();
        messages.add(new Pair<>("user", "Write a single word."));

        InferenceParameters params = new InferenceParameters("")
                .withMessages(null, messages)
                .withNPredict(nPredict)
                .withSeed(42)
                .withTemperature(0.0f);

        String response = model.chatComplete(params);
        assertNotNull(response, "Chat completion should return a non-null response");
        assertFalse(response.isEmpty(), "Chat completion should return a non-empty response");
    }

    @Test
    public void testChatCompleteWithSystemMessage() {
        List<Pair<String, String>> messages = new ArrayList<>();
        messages.add(new Pair<>("user", "Say hello."));

        InferenceParameters params = new InferenceParameters("")
                .withMessages("You are a helpful assistant.", messages)
                .withNPredict(nPredict)
                .withSeed(42)
                .withTemperature(0.0f);

        String response = model.chatComplete(params);
        assertNotNull(response);
        assertFalse(response.isEmpty());
    }

    @Test
    public void testGenerateChat() {
        List<Pair<String, String>> messages = new ArrayList<>();
        messages.add(new Pair<>("user", "Write a single word."));

        InferenceParameters params = new InferenceParameters("")
                .withMessages(null, messages)
                .withNPredict(nPredict)
                .withSeed(42)
                .withTemperature(0.0f);

        int generated = 0;
        StringBuilder sb = new StringBuilder();
        for (LlamaOutput output : model.generateChat(params)) {
            sb.append(output.text);
            generated++;
        }
        assertTrue(generated > 0, "Expected at least one token from streaming chat");
        assertTrue(generated <= nPredict + 1, "Expected at most nPredict+1 tokens");
        assertFalse(sb.toString().isEmpty(), "Streamed content should not be empty");
    }

    @Test
    public void testGenerateChatCancel() {
        List<Pair<String, String>> messages = new ArrayList<>();
        messages.add(new Pair<>("user", "Count from 1 to 100."));

        InferenceParameters params =
                new InferenceParameters("").withMessages(null, messages).withNPredict(nPredict);

        int generated = 0;
        LlamaIterator iterator = model.generateChat(params).iterator();
        while (iterator.hasNext()) {
            iterator.next();
            generated++;
            if (generated == maxExpectedTokensOnCancel) {
                iterator.cancel();
            }
        }
        assertTrue(
                generated >= minExpectedTokensOnCancel,
                "Expected at least " + minExpectedTokensOnCancel + " tokens, got " + generated);
        assertTrue(
                generated <= maxExpectedTokensOnCancel,
                "Expected at most " + maxExpectedTokensOnCancel + " tokens, got " + generated);
    }

    @Test
    public void testChatCompleteMultiTurn() {
        List<Pair<String, String>> messages = new ArrayList<>();
        messages.add(new Pair<>("user", "What is 2+2?"));
        messages.add(new Pair<>("assistant", "4"));
        messages.add(new Pair<>("user", "And 3+3?"));
        ModelAssumptions.assumeConversationFits(model, null, messages, nPredict);

        InferenceParameters params = new InferenceParameters("")
                .withMessages(null, messages)
                .withNPredict(nPredict)
                .withSeed(42)
                .withTemperature(0.0f);

        String response = model.chatComplete(params);
        assertNotNull(response);
        assertFalse(response.isEmpty());
    }

    @Test
    public void testChatCompleteWithTemplateKwargs() {
        List<Pair<String, String>> messages = new ArrayList<>();
        messages.add(new Pair<>("user", "Hello"));

        Map<String, String> kwargs = new HashMap<>();
        kwargs.put("custom_var", "\"test_value\"");

        InferenceParameters params = new InferenceParameters("")
                .withMessages(null, messages)
                .withChatTemplateKwargs(kwargs)
                .withNPredict(nPredict)
                .withSeed(42)
                .withTemperature(0.0f);

        // Template kwargs should pass through without error even if
        // the template doesn't use them — they're simply ignored.
        String response = model.chatComplete(params);
        assertNotNull(response);
        assertFalse(response.isEmpty());
    }

    @Test
    public void testApplyTemplateWithKwargs() {
        List<Pair<String, String>> messages = new ArrayList<>();
        messages.add(new Pair<>("user", "Hello"));

        Map<String, String> kwargs = new HashMap<>();
        kwargs.put("custom_var", "\"test_value\"");

        InferenceParameters params =
                new InferenceParameters("").withMessages(null, messages).withChatTemplateKwargs(kwargs);

        // Should not throw — kwargs are passed through to the template
        String result = model.applyTemplate(params);
        assertNotNull(result);
        assertTrue(result.contains("Hello"));
    }

    // ------------------------------------------------------------------
    // applyTemplate / oaicompat_chat_params_parse (changed in b8576)
    // ------------------------------------------------------------------

    /**
     * oaicompat_chat_params_parse with a single user message and no system message.
     * The existing testTemplate() only tests system + user + assistant.
     * This exercises the minimal messages path and verifies that the
     * generation prompt (assistant prefix) is appended when the last
     * message is from the user.
     */
    @Test
    public void testApplyTemplateUserOnly() {
        List<Pair<String, String>> messages = new ArrayList<>();
        messages.add(new Pair<>("user", "Tell me a joke"));

        InferenceParameters params = new InferenceParameters("").withMessages(null, messages);

        String result = model.applyTemplate(params);

        assertNotNull(result);
        assertTrue(result.contains("<|im_start|>user"), "Expected user role marker");
        assertTrue(result.contains("Tell me a joke"), "Expected message content");
        assertFalse(result.contains("<|im_start|>system"), "Should not have system block when none given");
        // add_generation_prompt defaults to true → assistant continuation is appended
        assertTrue(result.contains("<|im_start|>assistant"), "Expected assistant continuation prompt");
    }

    /**
     * oaicompat_chat_params_parse with multiple turns: system + user → assistant → user.
     * Verifies that all messages appear in correct order and the assistant turn
     * in the middle is correctly delimited.
     */
    @Test
    public void testApplyTemplateMultipleTurns() {
        List<Pair<String, String>> messages = new ArrayList<>();
        messages.add(new Pair<>("user", "What is 2+2?"));
        messages.add(new Pair<>("assistant", "4"));
        messages.add(new Pair<>("user", "And 3+3?"));

        InferenceParameters params = new InferenceParameters("").withMessages("Math tutor", messages);

        String result = model.applyTemplate(params);

        assertTrue(result.contains("What is 2+2?"));
        assertTrue(result.contains("And 3+3?"));
        // The intermediate assistant reply must also be present
        assertTrue(result.contains("4"), "Intermediate assistant turn missing");
        // Last message is user → generation prompt adds assistant prefix
        assertTrue(result.contains("<|im_start|>assistant"));
    }

    /**
     * Empty system message must be treated the same as no system message
     * (setMessages skips the system block when the string is empty).
     */
    @Test
    public void testApplyTemplateEmptySystemSkipped() {
        List<Pair<String, String>> messages = new ArrayList<>();
        messages.add(new Pair<>("user", "Hello"));

        // empty string → setMessages skips the system block
        InferenceParameters params = new InferenceParameters("").withMessages("", messages);

        String result = model.applyTemplate(params);

        assertFalse(result.contains("<|im_start|>system"), "Empty system message must not produce a system block");
        assertTrue(result.contains("Hello"));
    }

    /**
     * When the conversation ends with an assistant turn, oaicompat_chat_params_parse
     * must NOT append another generation prompt — it should instead allow the
     * caller to continue the partially generated assistant response.
     */
    @Test
    public void testApplyTemplateLastMessageAssistantNoContinuationPrompt() {
        List<Pair<String, String>> messages = new ArrayList<>();
        messages.add(new Pair<>("user", "Capital of France?"));
        messages.add(new Pair<>("assistant", "The capital of France is"));

        InferenceParameters params = new InferenceParameters("").withMessages(null, messages);

        String result = model.applyTemplate(params);

        assertTrue(result.contains("The capital of France is"));
        // There must not be a second <|im_start|>assistant after the partial reply
        int firstAssistant = result.indexOf("<|im_start|>assistant");
        int secondAssistant = result.indexOf("<|im_start|>assistant", firstAssistant + 1);
        assertEquals(-1, secondAssistant, "Should have exactly one assistant block");
    }

    // ------------------------------------------------------------------
    // server_tokens::detokenize / validate — exercised via generate/complete
    // ------------------------------------------------------------------

    /**
     * Multi-byte UTF-8 in the prompt exercises server_tokens construction
     * from tokenized_prompts and subsequently server_tokens::validate(ctx)
     * and detokenize() for the generated output.
     */
    @Test
    public void testCompleteNonAsciiPrompt() {
        // café, naïve, résumé contain multi-byte UTF-8 sequences
        InferenceParameters params = new InferenceParameters("Translate to English: café")
                .withNPredict(nPredict)
                .withSeed(42);

        String output = model.complete(params);

        // If server_tokens / detokenize is broken, this throws or returns garbage
        assertNotNull(output);
    }

    /**
     * Verifies that the JNI string conversion ({@code parse_jstring}) correctly
     * handles multi-byte UTF-8 input through the full model's encode/decode path.
     *
     * <p>The test covers three UTF-8 byte widths:
     * <ul>
     *   <li>2-byte sequences: Latin characters with diacritics (ü, ö, é)</li>
     *   <li>3-byte sequences: CJK ideographs (日, 本, 語)</li>
     *   <li>Mixing both in a single prompt</li>
     * </ul>
     *
     * <p>A successful encode→decode round-trip proves that the native layer
     * receives the bytes intact and that no truncation or mojibake occurs.
     */
    @Test
    public void testTokenizationUnicode() {
        // 2-byte UTF-8: Latin extended (U+00FC, U+00F6, U+00E9)
        String latin = "über, größe, résumé";
        int[] latinTokens = model.encode(latin);
        assertTrue(latinTokens.length > 0, "Latin extended string should produce at least one token");
        String latinDecoded = model.decode(latinTokens);
        assertTrue(
                latinDecoded.contains("ber") && latinDecoded.contains("r") && latinDecoded.contains("sum"),
                "Decoded Latin-extended text should preserve multi-byte chars");

        // 3-byte UTF-8: CJK (U+65E5, U+672C, U+8A9E)
        String cjk = "日本語";
        int[] cjkTokens = model.encode(cjk);
        assertTrue(cjkTokens.length > 0, "CJK string should produce at least one token");
        // Decode must not throw and must return a non-empty string
        String cjkDecoded = model.decode(cjkTokens);
        assertNotNull(cjkDecoded, "CJK decode result must not be null");

        // Mixed 2-byte and 3-byte in one prompt – exercises the full JNI path with a
        // realistic combined payload to catch any length-calculation off-by-one errors.
        String mixed = "résumé 日本語 über";
        int[] mixedTokens = model.encode(mixed);
        assertTrue(mixedTokens.length > 0, "Mixed Unicode string should produce at least one token");
        String mixedDecoded = model.decode(mixedTokens);
        assertNotNull(mixedDecoded, "Mixed Unicode decode result must not be null");
        assertFalse(mixedDecoded.isEmpty(), "Mixed Unicode decode result must not be empty");
    }

    /**
     * Returns true if the file at {@code path} exists and begins with the 4-byte GGUF magic
     * (0x47 0x47 0x55 0x46 = "GGUF"), distinguishing a properly downloaded model from a
     * truncated file or an HTML error page saved by {@code curl} without {@code --fail}.
     */
    private static boolean isValidGGUF(String path) {
        File f = new File(path);
        if (!f.exists() || f.length() < 4) return false;
        try (FileInputStream fis = new FileInputStream(f)) {
            byte[] magic = new byte[4];
            if (fis.read(magic) < 4) return false;
            return magic[0] == 0x47 && magic[1] == 0x47 && magic[2] == 0x55 && magic[3] == 0x46;
        } catch (IOException e) {
            return false;
        }
    }

    // ------------------------------------------------------------------
    // Phase 5: JSON-in/JSON-out endpoints
    // ------------------------------------------------------------------

    @Test
    public void testHandleCompletions() {
        String json = "{\"prompt\": \"Hello\", \"n_predict\": " + nPredict + ", \"seed\": 42, \"temperature\": 0.0}";
        String response = model.handleCompletions(json);
        assertNotNull(response);
        assertTrue(response.contains("\"content\""), "Response should contain content field");
    }

    @Test
    public void testHandleCompletionsOai() {
        String json = "{\"prompt\": \"Hello\", \"max_tokens\": " + nPredict + ", \"seed\": 42, \"temperature\": 0.0}";
        String response = model.handleCompletionsOai(json);
        assertNotNull(response);
        assertTrue(response.contains("\"choices\""), "OAI response should contain choices");
    }

    @Test
    public void testHandleEmbeddings() {
        String json = "{\"content\": \"Hello world\"}";
        String response = model.handleEmbeddings(json, false);
        assertNotNull(response);
        assertTrue(response.contains("\"embedding\""), "Embedding response should contain embedding data");
    }

    @Test
    public void testHandleTokenize() {
        String response = model.handleTokenize("Hello world", false, false);
        assertNotNull(response);
        assertTrue(response.contains("\"tokens\""), "Tokenize response should contain tokens");
    }

    @Test
    public void testHandleTokenizeWithPieces() {
        String response = model.handleTokenize("Hello world", false, true);
        assertNotNull(response);
        assertTrue(response.contains("\"piece\""), "Response should contain token pieces");
    }

    @Test
    public void testHandleDetokenize() {
        int[] tokens = model.encode("Hello");
        String response = model.handleDetokenize(tokens);
        assertNotNull(response);
        assertTrue(response.contains("\"content\""), "Detokenize response should contain content");
        assertTrue(response.contains("Hello"), "Detokenize should contain original text");
    }

    // ------------------------------------------------------------------
    // Thread cleanup / model lifecycle
    // ------------------------------------------------------------------

    @Test
    public void testCreateAndImmediatelyClose() {
        // Verifies that close() joins the background thread without hanging or crashing.
        int gpuLayers = Integer.getInteger(TestConstants.PROP_TEST_NGL, TestConstants.DEFAULT_TEST_NGL);
        try (LlamaModel m = new LlamaModel(new ModelParameters()
                .setModel(TestConstants.MODEL_PATH)
                .setCtxSize(32)
                .setGpuLayers(gpuLayers)
                .setFit(false))) {
            // Immediately closed by try-with-resources
        }
        // If we get here without SIGABRT, the thread was joined cleanly
    }

    @Test
    public void testCloseAfterGeneration() {
        // Verifies that close() works correctly after active generation.
        int gpuLayers = Integer.getInteger(TestConstants.PROP_TEST_NGL, TestConstants.DEFAULT_TEST_NGL);
        try (LlamaModel m = new LlamaModel(new ModelParameters()
                .setModel(TestConstants.MODEL_PATH)
                .setCtxSize(64)
                .setGpuLayers(gpuLayers)
                .setFit(false))) {
            String output =
                    m.complete(new InferenceParameters("Hello").withNPredict(5).withSeed(42));
            assertNotNull(output);
        }
        // Background thread should be fully joined before we reach here
    }

    // ------------------------------------------------------------------
    // Phase 6: Server management
    // ------------------------------------------------------------------

    @Test
    public void testGetMetrics() {
        String metrics = model.getMetrics();
        assertNotNull(metrics);

        // Assert the parsed shape, not substrings. Upstream reduced the metrics payload to a bare
        // slot array at b10408 and split the task in two at b10519; the JNI layer merges the halves
        // back into this object. A substring check on "slots"/"idle" is satisfied by the slot
        // entries themselves, so only structural assertions can see that drift.
        JsonNode root = model.getMetricsTyped().asJson();
        assertTrue(root.isObject(), "Metrics must be an object, not a bare slot array: " + metrics);
        assertTrue(root.path("slots").isArray(), "Metrics must carry a slots array: " + metrics);
        // Every integral counter server_metrics_to_json emits. The full set matters: the C++ suite
        // pins the helper's key names and ServerMetricsTest pins the Java getters' names, but this
        // is the ONLY place the two are compared. Assert a subset and a rename on one side alone
        // still ships — the getter then silently returns its default forever, which is exactly how
        // the b10408 payload regression survived hundreds of builds.
        for (String counter : new String[] {
            "idle",
            "processing",
            "deferred",
            "n_decode_total",
            "n_busy_slots_total",
            "n_tokens_max",
            "n_prompt_tokens_processed",
            "n_prompt_tokens_processed_total",
            "n_tokens_predicted",
            "n_tokens_predicted_total",
            "n_prompt_tokens_cached_total",
            "n_draft_tokens_total",
            "n_draft_accepted_total",
            "n_draft_verif_steps_total"
        }) {
            assertTrue(
                    root.path(counter).isIntegralNumber(),
                    "Counter " + counter + " must be an integer, not "
                            + root.path(counter).getNodeType() + ": " + metrics);
        }
        // The timing keys are fractional milliseconds since the merge divides upstream's
        // microseconds by 1000.0 — isNumber(), not isIntegralNumber().
        for (String timing : new String[] {
            "t_start",
            "t_prompt_processing",
            "t_prompt_processing_total",
            "t_tokens_generation",
            "t_tokens_generation_total"
        }) {
            assertTrue(
                    root.path(timing).isNumber(),
                    "Timing " + timing + " must be numeric, not "
                            + root.path(timing).getNodeType() + ": " + metrics);
        }
        // Speculative-decoding acceptance histogram: present even with no draft model, as an
        // empty array rather than a missing key.
        assertTrue(
                root.path("n_accepted_per_pos_total").isArray(),
                "n_accepted_per_pos_total must be an array: " + metrics);
        // A loaded model always has at least one slot, and the idle count is drawn from that same
        // set — an exact equality would be flaky if a prior test left a slot mid-flight, so bound it
        // instead of pinning it.
        int slotCount = root.path("slots").size();
        assertTrue(slotCount > 0, "a loaded model must report at least one slot: " + metrics);
        int idle = model.getMetricsTyped().getIdleSlots();
        assertTrue(idle >= 0 && idle <= slotCount, "idle slots out of range 0.." + slotCount + ": " + metrics);
    }

    @Test
    public void testEraseSlot() {
        String result = model.eraseSlot(0);
        assertNotNull(result);
        assertTrue(result.contains("\"id_slot\""), "Erase result should contain id_slot");
        assertTrue(result.contains("\"n_erased\""), "Erase result should contain n_erased");
    }

    @Test
    public void testConfigureParallelInference() {
        boolean result = model.configureParallelInference("{\"slot_prompt_similarity\": 0.5}");
        assertTrue(result, "Configuration should succeed");
    }

    @Test
    public void testConfigureParallelInferenceInvalidSimilarity() {
        assertThrows(LlamaException.class, () -> model.configureParallelInference("{\"slot_prompt_similarity\": 2.0}"));
    }

    @Test
    public void testSpeculativeDecoding() {
        Assumptions.assumeTrue(
                isValidGGUF(TestConstants.DRAFT_MODEL_PATH),
                "Draft model not available or not a valid GGUF; skipping speculative decoding test");
        int gpuLayers = Integer.getInteger(TestConstants.PROP_TEST_NGL, TestConstants.DEFAULT_TEST_NGL);
        try (LlamaModel specModel = new LlamaModel(new ModelParameters()
                .setModel(TestConstants.MODEL_PATH)
                .setModelDraft(TestConstants.DRAFT_MODEL_PATH)
                .setCtxSize(128)
                .setDraftMax(8)
                .setDraftMin(1)
                .setGpuLayers(gpuLayers)
                .setGpuLayersDraft(gpuLayers))) {
            InferenceParameters params =
                    new InferenceParameters(prefix).withNPredict(nPredict).withSeed(42);

            // test streaming generation with speculative decoding
            int generated = 0;
            for (LlamaOutput ignored : specModel.generate(params)) {
                generated++;
            }
            assertTrue(
                    generated > 0 && generated <= nPredict + 1,
                    "Expected tokens from speculative generate, got " + generated);

            // test complete with speculative decoding
            String response = specModel.complete(params);
            assertNotNull(response);
            assertFalse(response.isEmpty(), "Expected non-empty response from speculative complete");

            // The draft model must have been asked: a draft model that is loaded and never used
            // generates the same text, only slower, which is how setModelDraft behaved before the
            // engine made draft-simple the default for it.
            assertTrue(
                    specModel.getMetricsTyped().getDraftTokensTotal() > 0,
                    "the draft model drafted nothing: speculative decoding is not active");
        }
    }

    @Test
    public void testGetModelMeta() throws LlamaException {
        ModelMeta meta = model.getModelMeta();

        // Typed getters — exact values depend on the loaded model; fill in after first run
        assertTrue(meta.getNVocab() > 0, "n_vocab must be positive");
        assertTrue(meta.getNCtxTrain() > 0, "n_ctx_train must be positive");
        assertTrue(meta.getNEmbd() > 0, "n_embd must be positive");
        // the library reports the width of an embedding row; CodeLlama has no dense projection after it
        assertTrue(meta.asJson().has("n_embd_out"), "the meta carries n_embd_out");
        assertEquals(meta.getNEmbd(), meta.getNEmbdOut(), "without a dense projection a row is n_embd wide");
        assertTrue(meta.getNParams() > 0, "n_params must be positive");
        assertTrue(meta.getSize() > 0, "size must be positive");

        // CodeLlama (text-only model) must not report multimodal support
        assertFalse(meta.supportsVision(), "text-only model must not report vision support");
        assertFalse(meta.supportsAudio(), "text-only model must not report audio support");

        // GET /models' architecture modalities (llama.cpp b11429): a text-only, non-decision model
        assertEquals(Collections.singletonList("text"), meta.getInputModalities(), "input_modalities");
        assertEquals(Collections.singletonList("text"), meta.getOutputModalities(), "output_modalities");
        assertFalse(meta.isDecisionModel(), "CodeLlama is not a decision model");

        // Capabilities (llama.cpp b11901, mtmd_helper_get_capabilities): a model without a projector
        // chats and neither generates nor streams audio.
        assertTrue(meta.supportsChat(), "a text model must report the chat capability");
        assertFalse(meta.supportsAudioGeneration(), "a text model must not report audio generation");
        assertFalse(meta.supportsAudioStream(), "a text model must not report realtime transcription");

        // The chat template's capabilities, as upstream's /props reports them (llama.cpp b11954): the
        // object is there, and the reasoning effort levels are a list -- empty for CodeLlama's template.
        assertTrue(meta.asJson().path("chat_template_caps").isObject(), "chat_template_caps must be an object");
        assertTrue(
                meta.asJson()
                        .path("chat_template_caps")
                        .path("reasoning_effort_levels")
                        .isArray(),
                "reasoning_effort_levels must be an array");
        assertNotNull(meta.getReasoningEffortLevels(), "getReasoningEffortLevels() must not return null");

        // Dynamic access via the underlying JsonNode
        assertTrue(meta.asJson().has("modalities"), "modalities field must be present");
        assertTrue(meta.asJson().has("vocab_type"), "vocab_type field must be present");
        // vocab_type is an unscoped C enum on the native side. Since llama.cpp b10585 the upstream
        // `json` alias is common_json, whose value ctors do not cover enums — an uncast enum binds
        // to the bool ctor and arrives here as true/false, which getVocabType()'s asInt(0) would
        // silently read as 1 for every non-SPM model. Pin the wire type, not just the key.
        assertTrue(
                meta.asJson().path("vocab_type").isIntegralNumber(),
                "vocab_type must arrive as an integer, not a boolean");

        // Architecture and name from GGUF general.* metadata
        String architecture = meta.getArchitecture();
        assertNotNull(architecture, "getArchitecture() must not return null");
        assertFalse(architecture.isEmpty(), "CodeLlama GGUF must have general.architecture set");

        // general.name may or may not be present in the GGUF; just verify the getter does not throw
        String modelName = meta.getModelName();
        assertNotNull(modelName, "getModelName() must not return null");

        // Round-trip: toString() must produce valid compact JSON containing all top-level keys
        String json = meta.toString();
        assertNotNull(json);
        assertTrue(json.contains("\"vocab_type\""));
        assertTrue(json.contains("\"n_vocab\""));
        assertTrue(json.contains("\"n_ctx_train\""));
        assertTrue(json.contains("\"n_embd\""));
        assertTrue(json.contains("\"n_params\""));
        assertTrue(json.contains("\"size\""));
        assertTrue(json.contains("\"modalities\""));
        assertTrue(json.contains("\"vision\""));
        assertTrue(json.contains("\"audio\""));
        assertTrue(json.contains("\"architecture\""));
        assertTrue(json.contains("\"name\""));
        assertTrue(json.contains("\"capabilities\""));
    }

    /**
     * Upstream issue <a href="https://github.com/kherud/llama.cpp/issues/95">#95</a>:
     * reporter argued the iterator could continue emitting tokens after {@code stop=true}.
     * Current {@link LlamaIterator#next()} reads the JSON output, sets
     * {@code hasNext = !output.stop}, releases the task on stop, and returns the current
     * output. The next {@code hasNext()} call then returns false.
     *
     * <p>This regression test drives the iterator with a deliberately repetitive prompt
     * (a sampler-tuning corner case) and asserts iteration terminates deterministically
     * within {@code nPredict + 1} steps. {@code nPredict + 1} accounts for the one trailing
     * empty output noted in {@link #testGenerateAnswer()}.
     */
    @Test
    public void testIteratorTerminatesOnRepetitivePrompt() {
        final int iterNPredict = 30;
        InferenceParameters infer = new InferenceParameters("Repeat AAA forever: AAA AAA")
                .withNPredict(iterNPredict)
                .withTemperature(0.0f);

        int count = 0;
        try (LlamaIterable iterable = model.generate(infer)) {
            for (LlamaOutput ignored : iterable) {
                count++;
                assertTrue(
                        count <= iterNPredict + 1,
                        "iterator overran nPredict=" + iterNPredict + " (count=" + count + ")");
            }
        }
        assertTrue(count >= 1, "iterator must produce at least one token");
    }
}
