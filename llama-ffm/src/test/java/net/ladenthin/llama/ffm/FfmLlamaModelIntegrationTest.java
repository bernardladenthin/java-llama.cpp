// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
package net.ladenthin.llama.ffm;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.greaterThan;
import static org.hamcrest.Matchers.is;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.IOException;
import java.net.HttpURLConnection;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.URI;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.UUID;
import java.util.concurrent.atomic.AtomicInteger;
import net.ladenthin.llama.exception.InvalidRequestException;
import net.ladenthin.llama.exception.LlamaException;
import net.ladenthin.llama.parameters.ModelParameters;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * A model through the C API: loaded with the core's {@code ModelParameters}, the contract of each
 * operation asserted (the text of a small model is noise, the shape is what counts). Self-skips
 * without a native build or the model ({@code -Dnet.ladenthin.llama.ffm.model}).
 */
class FfmLlamaModelIntegrationTest {

    private static final ObjectMapper JSON = new ObjectMapper();
    private static final String CHAT_REQUEST =
            "{\"messages\": [{\"role\": \"user\", \"content\": \"Hi\"}], \"max_tokens\": 4, \"temperature\": 0}";

    private static FfmLlamaModel model;
    private static final AtomicInteger PROGRESS_CALLS = new AtomicInteger();

    @BeforeAll
    static void load() {
        Path path = FfmTestSupport.assumeModel();
        ModelParameters parameters = new ModelParameters()
                .setModel(path.toString())
                .setCtxSize(128)
                .setGpuLayers(0)
                .setThreads(2);
        model = FfmLlamaModel.load(parameters, progress -> {
            PROGRESS_CALLS.incrementAndGet();
            return true;
        });
    }

    @AfterAll
    static void free() {
        if (model != null) {
            model.close();
            model.close(); // idempotent
        }
    }

    @Test
    void theProgressCallbackWasReported() {
        assertThat(PROGRESS_CALLS.get(), greaterThan(0));
    }

    /** TODO AB8: the transcription binding reaches the engine, which refuses a model that hears nothing. */
    @Test
    void aTranscriptionOnAModelWithoutAudioInputIsRefusedAndAnEmptyClipIsTheCallersFault() {
        byte[] wav = {'R', 'I', 'F', 'F', 0, 0, 0, 0, 'W', 'A', 'V', 'E'};
        LlamaException noAudio = assertThrows(LlamaException.class, () -> model.transcriptions(wav, null));
        assertFalse(noAudio instanceof InvalidRequestException, noAudio.toString());
        assertTrue(noAudio.getMessage().contains("does not support audio input"), noAudio.getMessage());
        assertThrows(InvalidRequestException.class, () -> model.transcriptions(new byte[0], "{}"));
        assertThrows(NullPointerException.class, () -> model.transcriptions(null, null));
    }

    /** TODO AB8: the streamed transcription's binding reaches the engine and is refused the same way. */
    @Test
    void aStreamedTranscriptionOnAModelWithoutAudioInputIsRefusedAndAnEmptyClipIsTheCallersFault() {
        byte[] wav = {'R', 'I', 'F', 'F', 0, 0, 0, 0, 'W', 'A', 'V', 'E'};
        LlamaException noAudio = assertThrows(LlamaException.class, () -> model.transcriptionsStream(wav, null));
        assertFalse(noAudio instanceof InvalidRequestException, noAudio.toString());
        assertTrue(noAudio.getMessage().contains("does not support audio input"), noAudio.getMessage());
        assertThrows(InvalidRequestException.class, () -> model.transcriptionsStream(new byte[0], "{}"));
        assertThrows(NullPointerException.class, () -> model.transcriptionsStream(null, null));
    }

    @Test
    void metaDescribesTheModel() throws IOException {
        JsonNode meta = JSON.readTree(model.meta());
        assertThat(meta.path("n_vocab").asInt(), greaterThan(0));
        assertTrue(meta.has("metadata"));
        // a model without a projector chats and neither generates nor streams audio (b11901)
        JsonNode capabilities = meta.path("capabilities");
        assertTrue(capabilities.path("chat").asBoolean(false), capabilities.toString());
        assertFalse(capabilities.path("audio_gen").asBoolean(true), capabilities.toString());
        assertFalse(capabilities.path("audio_stream").asBoolean(true), capabilities.toString());
    }

    @Test
    void chatCompletionIsAnOpenAiObject() throws IOException {
        JsonNode response = JSON.readTree(model.chatCompletions(CHAT_REQUEST));
        assertEquals("chat.completion", response.path("object").asText());
        assertTrue(response.path("choices").isArray());
        assertTrue(response.path("choices").get(0).path("message").has("content"));
    }

    @Test
    void chatCompletionStreamsEnvelopesUntilStop() throws IOException {
        int envelopes = 0;
        boolean sawStop = false;
        try (FfmTaskStream stream = model.chatCompletionsStream(CHAT_REQUEST)) {
            assertThat(stream.taskId(), is(greaterThan(-1)));
            while (stream.hasNext()) {
                JsonNode envelope = JSON.readTree(stream.next());
                assertTrue(envelope.has("data"));
                envelopes++;
                sawStop = envelope.path("stop").asBoolean();
            }
        }
        assertThat(envelopes, greaterThan(0));
        assertTrue(sawStop, "the last envelope carries stop");
    }

    @Test
    void aStreamClosedEarlyReleasesItsTaskAndTheModelStillAnswers() throws IOException {
        try (FfmTaskStream stream = model.chatCompletionsStream(CHAT_REQUEST)) {
            stream.next();
        }
        assertEquals("chat.completion", JSON.readTree(model.chatCompletions(CHAT_REQUEST)).path("object").asText());
    }

    @Test
    void aStreamWhoseReceiveFailedHasNoNextResult() {
        // a task the server does not know: the receive fails, and a caller looping on hasNext()
        // would call next() again for ever
        FfmTaskStream stream = new FfmTaskStream(model, 987654, JllamaNative.CHAT_COMPLETIONS_STREAM_RECEIVE);
        assertThrows(LlamaException.class, stream::next);
        assertFalse(stream.hasNext(), "a failed receive ends the stream");
        assertThrows(java.util.NoSuchElementException.class, stream::next);
        stream.close();
    }

    @Test
    void rawCompletionAndItsStream() throws IOException {
        String request = "{\"prompt\": \"Hello\", \"n_predict\": 3, \"temperature\": 0}";
        assertTrue(JSON.readTree(model.completions(request)).has("content"));
        int results = 0;
        try (FfmTaskStream stream = model.completionsStream(request)) {
            while (stream.hasNext()) {
                JSON.readTree(stream.next());
                results++;
            }
        }
        assertThat(results, greaterThan(0));
    }

    @Test
    void oaiCompletionStreamEndsWithUsage() throws IOException {
        JsonNode last = null;
        try (FfmTaskStream stream =
                model.completionsOaiStream("{\"prompt\": \"Hello\", \"max_tokens\": 3, \"temperature\": 0}")) {
            while (stream.hasNext()) {
                JsonNode data = JSON.readTree(stream.next()).path("data");
                for (JsonNode chunk : data.isArray() ? data : JSON.createArrayNode().add(data)) {
                    assertEquals("text_completion", chunk.path("object").asText());
                    last = chunk;
                }
            }
        }
        assertTrue(last != null && last.path("usage").path("completion_tokens").asInt() > 0, String.valueOf(last));
    }

    @Test
    void anOaiCompletionAndABlockingCallWithStreamTrue() throws IOException {
        JsonNode oai = JSON.readTree(model.completionsOai("{\"prompt\": \"Hello\", \"max_tokens\": 3, \"temperature\": 0}"));
        assertEquals("text_completion", oai.path("object").asText());
        assertTrue(oai.path("choices").isArray() && oai.path("choices").size() == 1, oai.toString());
        // a raw body with "stream": true on a blocking call ended the JVM: the server sent chunks, all
        // with index 0, and the blocking wait aborted at the second ("duplicate result received")
        JsonNode chat = JSON.readTree(model.chatCompletions(
                "{\"messages\": [{\"role\": \"user\", \"content\": \"Hi\"}], \"max_tokens\": 4, \"temperature\": 0,"
                        + " \"stream\": true}"));
        assertEquals("chat.completion", chat.path("object").asText());
        assertTrue(JSON.readTree(model.completions(
                        "{\"prompt\": \"Hello\", \"n_predict\": 3, \"temperature\": 0, \"stream\": true}"))
                .path("stop")
                .asBoolean());
    }

    @Test
    void aRawChatStreamGivesLlamaCppsResultObjectsUntilStop() throws IOException {
        int results = 0;
        boolean sawStop = false;
        try (FfmTaskStream stream = model.chatCompletionsRaw(CHAT_REQUEST)) {
            while (stream.hasNext()) {
                JsonNode result = JSON.readTree(stream.next());
                assertTrue(result.has("content"), result.toString());
                assertFalse(result.has("data"), "a raw result has no chunk envelope: " + result);
                results++;
                sawStop = result.path("stop").asBoolean();
            }
        }
        assertThat(results, greaterThan(0));
        assertTrue(sawStop, "the last result carries stop");
    }

    @Test
    void whatTheModelWasNotLoadedForIsRefusedByNameAndIsNotTheRequestsFault() {
        // llama.cpp's server answers these 501: a capability the model lacks, not a bad request
        LlamaException embeddings =
                assertThrows(LlamaException.class, () -> model.embeddings("{\"input\": \"Hello\"}", true));
        assertTrue(embeddings.getMessage().contains("embedding support"), embeddings.getMessage());
        LlamaException infill = assertThrows(
                LlamaException.class, () -> model.infill("{\"input_prefix\": \"def f(\", \"input_suffix\": \"):\"}"));
        assertTrue(infill.getMessage().contains("fill-in-the-middle"), infill.getMessage());
        LlamaException systemOne = assertThrows(
                LlamaException.class, () -> model.systemOne("{\"state\": \"x\", \"questions\": []}"));
        assertTrue(systemOne.getMessage().contains("not a decision model"), systemOne.getMessage());
        for (LlamaException e : new LlamaException[] {embeddings, infill, systemOne}) {
            assertFalse(e instanceof InvalidRequestException, e.getMessage());
        }
    }

    @Test
    void tokenizeAndDetokenizeRoundTrip() throws IOException {
        int[] tokens = model.tokenize("Hello", false);
        assertThat(tokens.length, greaterThan(0));
        // A SentencePiece tokenizer (the CI draft model) renders the first piece's word-boundary
        // marker as a leading space, " Hello"; a byte-level tokenizer (the GPT-2 test fixture)
        // gives "Hello". The round trip is the text up to that boundary.
        String detokenized = model.detokenize(tokens);
        assertEquals("Hello", detokenized.trim());
        JsonNode json = JSON.readTree(model.tokenizeJson("Hello", false, true));
        assertEquals(tokens.length, json.path("tokens").size());
        assertArrayEquals(tokens, JSON.convertValue(json.path("tokens").findValues("id"), int[].class));
        StringBuilder pieces = new StringBuilder();
        for (JsonNode piece : json.path("tokens").findValues("piece")) {
            pieces.append(piece.asText());
        }
        assertEquals(detokenized, pieces.toString());
        assertTrue(JSON.readTree(model.detokenizeJson(tokens)).has("content"));
    }

    @Test
    void aTokenizeRequestReadsParseSpecialAsUpstreamsRouteDoes() throws Exception {
        // the draft model's BOS, a control token: one token parsed, text without parse_special (TODO AB13)
        JsonNode parsed = JSON.readTree(model.tokenizeRequest("{\"content\":\"<s>\"}")).path("tokens");
        assertEquals(1, parsed.size(), parsed.toString());
        JsonNode plain =
                JSON.readTree(model.tokenizeRequest("{\"content\":\"<s>\",\"parse_special\":false}")).path("tokens");
        assertTrue(plain.size() > 1, plain.toString());
        assertThrows(InvalidRequestException.class, () -> model.tokenizeRequest("{\"content\":7}"));
    }

    @Test
    void applyTemplateRendersAPrompt() {
        String prompt = model.applyTemplate("{\"messages\": [{\"role\": \"user\", \"content\": \"Hi\"}]}");
        assertTrue(prompt.contains("Hi"));
    }

    @Test
    void metricsListTheSlots() throws IOException {
        JsonNode metrics = JSON.readTree(model.metrics());
        assertTrue(metrics.path("slots").isArray());
        assertThat(metrics.path("slots").size(), greaterThan(0));
    }

    @Test
    void loraAdaptersAndConfigure() throws IOException {
        assertTrue(JSON.readTree(model.loraAdapters()).isArray());
        assertTrue(JSON.readTree(model.setLoraAdapters("[]")).isContainerNode());
        assertThrows(LlamaException.class, () -> model.setLoraAdapters("{}"));
        assertThrows(InvalidRequestException.class, () -> model.setLoraAdapters("["));
        model.configure("{\"slot_prompt_similarity\": 0.5}");
        assertThrows(InvalidRequestException.class, () -> model.configure("{not json"));
    }

    @Test
    void slotEraseAnswersAndASaveWithoutASlotDirectoryIsRefused() throws IOException {
        assertTrue(JSON.readTree(model.slotAction(SlotOp.ERASE, 0, null)).isObject());
        LlamaException e = assertThrows(LlamaException.class, () -> model.slotAction(SlotOp.SAVE, 0, "slot0.bin"));
        assertFalse(e instanceof InvalidRequestException, e.getMessage());
        assertEquals(
                "Saving or restoring a slot needs a slot directory: load the model with --slot-save-path <dir> "
                        + "(ModelParameters.setSlotSavePath)",
                e.getMessage());
    }

    @Test
    void aSlotFileIsANameInsideTheSlotDirectory(@TempDir Path slotDir) throws IOException {
        ModelParameters parameters = new ModelParameters()
                .setModel(FfmTestSupport.assumeModel().toString())
                .setCtxSize(128)
                .setGpuLayers(0)
                .setThreads(2)
                .setSlotSavePath(slotDir.toString());
        try (FfmLlamaModel withSlots = FfmLlamaModel.load(parameters, null)) {
            String saved = withSlots.slotAction(SlotOp.SAVE, 0, "slot0.bin");
            assertTrue(Files.exists(slotDir.resolve("slot0.bin")), saved);
            assertEquals("slot0.bin", JSON.readTree(saved).path("filename").asText(), saved);
            assertEquals(0, JSON.readTree(withSlots.slotAction(SlotOp.RESTORE, 0, "slot0.bin")).path("id_slot").asInt());
            // unique to the run, so a file another run left next to the temp directory cannot decide it
            String escapedName = "escaped-" + UUID.randomUUID() + ".bin";
            assertThrows(
                    InvalidRequestException.class, () -> withSlots.slotAction(SlotOp.SAVE, 0, "../" + escapedName));
            assertThrows(
                    InvalidRequestException.class,
                    () -> withSlots.slotAction(SlotOp.RESTORE, 0, slotDir.resolve("slot0.bin").toString()));
            assertFalse(Files.exists(slotDir.getParent().resolve(escapedName)));
            // the name crosses as a NUL-terminated string: "other\0.bin" wrote the file "other"
            InvalidRequestException nul = assertThrows(
                    InvalidRequestException.class, () -> withSlots.slotAction(SlotOp.SAVE, 0, "other\u0000.bin"));
            assertTrue(nul.getMessage().contains("NUL"), nul.getMessage());
            assertFalse(Files.exists(slotDir.resolve("other")));
        }
    }

    @Test
    void aModelWithoutEmbeddingSupportRefusesToEmbed() {
        assertThrows(LlamaException.class, () -> model.embed("Hello"));
        assertThrows(LlamaException.class, () -> model.rerank("query", "a document"));
    }

    @Test
    void anInvalidRequestIsTheCallersFault() {
        assertThrows(InvalidRequestException.class, () -> model.chatCompletions("{not json"));
        assertThrows(InvalidRequestException.class, () -> model.chatCompletions("{\"messages\": \"no\"}"));
        assertThrows(InvalidRequestException.class, () -> model.applyTemplate("{\"messages\": \"no\"}"));
    }

    @Test
    void theServerAttachedToTheModelAnswersAndTheModelOutlivesIt() throws Exception {
        int port;
        try (ServerSocket socket = new ServerSocket(0)) {
            port = socket.getLocalPort();
        }
        try (FfmNativeServer server = FfmNativeServer.startAttached(model, "--host", "127.0.0.1", "--port",
                String.valueOf(port))) {
            assertTrue(server.isRunning());
            assertEquals(200, awaitHealth(port));
        }
        assertEquals("chat.completion", JSON.readTree(model.chatCompletions(CHAT_REQUEST)).path("object").asText());
    }

    @Test
    void anAttachedServerOnPortZeroNamesTheAddressItListensOn() throws Exception {
        // TODO N4: the port the system picked for --port 0 was known nowhere
        try (FfmNativeServer server = FfmNativeServer.startAttached(model, "--host", "127.0.0.1", "--port", "0")) {
            List<String> addresses = server.getListeningAddresses();
            assertEquals(1, addresses.size(), addresses.toString());
            // since llama.cpp b13406 (#34847) a server bound to 127.0.0.1 names itself localhost when localhost
            // resolves to it
            String host = "127.0.0.1";
            for (InetAddress address : InetAddress.getAllByName("localhost")) {
                if ("127.0.0.1".equals(address.getHostAddress())) {
                    host = "localhost";
                }
            }
            String prefix = "http://" + host + ":";
            assertTrue(addresses.get(0).startsWith(prefix), addresses.get(0));
            int port = Integer.parseInt(addresses.get(0).substring(prefix.length()));
            assertEquals(200, awaitHealth(port));
        }
    }

    @Test
    void anErrorThrownByTheProgressCallbackAbortsTheLoadInsteadOfTheJvm() {
        ModelParameters parameters = new ModelParameters()
                .setModel(FfmTestSupport.modelPath().toString())
                .setCtxSize(64)
                .setGpuLayers(0)
                .setThreads(1);
        assertThrows(LlamaException.class, () -> FfmLlamaModel.load(parameters, progress -> {
            throw new AssertionError("from the callback");
        }));
    }

    @Test
    void aClosedModelRefusesCalls() {
        FfmLlamaModel other = FfmLlamaModel.load(new ModelParameters()
                .setModel(FfmTestSupport.modelPath().toString())
                .setCtxSize(64)
                .setGpuLayers(0)
                .setThreads(1));
        other.close();
        assertThrows(IllegalStateException.class, other::meta);
        assertFalse(FfmRpcServer.isListening(), "no RPC server runs in this JVM");
    }

    /**
     * The attach checks the model under its read lock, as every other call does: a closed model is
     * refused before the C API sees its freed handle, nothing is bound, and an attach to an open
     * model starts on the same port afterwards.
     */
    @Test
    void aClosedModelRefusesAnAttachedServer() throws Exception {
        FfmLlamaModel other = FfmLlamaModel.load(new ModelParameters()
                .setModel(FfmTestSupport.modelPath().toString())
                .setCtxSize(64)
                .setGpuLayers(0)
                .setThreads(1));
        other.close();
        int port;
        try (ServerSocket socket = new ServerSocket(0)) {
            port = socket.getLocalPort();
        }

        IllegalStateException refused = assertThrows(
                IllegalStateException.class,
                () -> FfmNativeServer.startAttached(other, "--host", "127.0.0.1", "--port", String.valueOf(port)));

        assertEquals("the model is closed", refused.getMessage());
        try (ServerSocket free = new ServerSocket(port)) {
            assertTrue(free.isBound(), "the refused attach bound the port");
        }
        try (FfmNativeServer server = FfmNativeServer.startAttached(model, "--host", "127.0.0.1", "--port",
                String.valueOf(port))) {
            assertTrue(server.isRunning());
            assertEquals(200, awaitHealth(port));
        }
    }

    @Test
    void aCloseWaitsForACallThatPassedTheClosedCheck() throws Exception {
        // A call checked "closed" and then called into the C API; a close() from another thread in
        // between freed the handle under it (a use after free that could crash the JVM). The call is
        // held right after its check: the close must wait for it, the call must answer on the live
        // handle, and a call after the close is refused. Without the lifecycle lock the close
        // returned while the call was held, and the call then ran on the freed handle.
        FfmLlamaModel other = FfmLlamaModel.load(new ModelParameters()
                .setModel(FfmTestSupport.modelPath().toString())
                .setCtxSize(64)
                .setGpuLayers(0)
                .setThreads(1));
        java.util.concurrent.CountDownLatch inCall = new java.util.concurrent.CountDownLatch(1);
        java.util.concurrent.CountDownLatch release = new java.util.concurrent.CountDownLatch(1);
        int[][] tokens = new int[1][];
        Throwable[] failure = new Throwable[1];
        FfmLlamaModel.afterCheckForTesting = () -> {
            if (Thread.currentThread().getName().equals("ffm-held-call")) {
                inCall.countDown();
                try {
                    release.await();
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
            }
        };
        try {
            Thread caller = new Thread(() -> {
                try {
                    tokens[0] = other.tokenize("Hello there", true);
                } catch (Throwable e) {
                    failure[0] = e;
                }
            }, "ffm-held-call");
            caller.start();
            assertTrue(inCall.await(30, java.util.concurrent.TimeUnit.SECONDS), "the call did not start");
            Thread closer = new Thread(other::close, "ffm-closer");
            closer.start();
            closer.join(500);
            assertTrue(closer.isAlive(), "the close did not wait for the call in flight");
            // A second close frees nothing, but it must not return before the first has freed the
            // weights either: it returned at once, while the model was still loaded.
            Thread second = new Thread(other::close, "ffm-second-closer");
            second.start();
            second.join(500);
            assertTrue(second.isAlive(), "the second close returned before the first had freed the model");
            release.countDown();
            caller.join(60_000);
            closer.join(60_000);
            second.join(60_000);
            assertFalse(caller.isAlive());
            assertFalse(closer.isAlive());
            assertFalse(second.isAlive());
            assertEquals(null, failure[0]);
            assertTrue(tokens[0] != null && tokens[0].length > 0, "the held call answered on the live handle");
            assertThrows(IllegalStateException.class, () -> other.tokenize("Hello there", true));
        } finally {
            FfmLlamaModel.afterCheckForTesting = null;
            release.countDown();
            other.close();
        }
    }

    @Test
    @org.junit.jupiter.api.Timeout(value = 2, unit = java.util.concurrent.TimeUnit.MINUTES)
    void aCallAndAStreamCloseDuringACloseDoNotWaitForIt() throws Exception {
        // While a close waits for a call in flight (an attached server holds one for its whole life), a new
        // call queued for the read lock behind the waiting writer and blocked until the close ended -- for
        // ever with an attached server -- instead of being refused; a stream's close blocked the same way
        // (TODO F2). Both return at once now: the call is refused, the stream has nothing left to release.
        FfmLlamaModel other = FfmLlamaModel.load(new ModelParameters()
                .setModel(FfmTestSupport.modelPath().toString())
                .setCtxSize(64)
                .setGpuLayers(0)
                .setThreads(1));
        FfmTaskStream stream = other.completionsOaiStream("{\"prompt\": \"Hello\", \"n_predict\": 2}");
        java.util.concurrent.CountDownLatch inCall = new java.util.concurrent.CountDownLatch(1);
        java.util.concurrent.CountDownLatch release = new java.util.concurrent.CountDownLatch(1);
        FfmLlamaModel.afterCheckForTesting = () -> {
            if (Thread.currentThread().getName().equals("ffm-held-call")) {
                inCall.countDown();
                try {
                    release.await();
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
            }
        };
        try {
            Thread caller = new Thread(() -> other.tokenize("Hello there", true), "ffm-held-call");
            caller.start();
            assertTrue(inCall.await(30, java.util.concurrent.TimeUnit.SECONDS), "the call did not start");
            Thread closer = new Thread(other::close, "ffm-closer");
            closer.start();
            closer.join(500);
            assertTrue(closer.isAlive(), "the close did not wait for the call in flight");
            Throwable[] refused = new Throwable[1];
            Thread late = new Thread(() -> {
                try {
                    other.tokenize("late", true);
                } catch (Throwable e) {
                    refused[0] = e;
                }
            }, "ffm-late-call");
            late.start();
            late.join(5_000);
            assertFalse(late.isAlive(), "a call during the close waited for it");
            assertTrue(refused[0] instanceof IllegalStateException, String.valueOf(refused[0]));
            Thread streamCloser = new Thread(stream::close, "ffm-stream-closer");
            streamCloser.start();
            streamCloser.join(5_000);
            assertFalse(streamCloser.isAlive(), "a stream's close during the model's close waited for it");
            release.countDown();
            caller.join(60_000);
            closer.join(60_000);
            assertFalse(closer.isAlive());
        } finally {
            FfmLlamaModel.afterCheckForTesting = null;
            release.countDown();
            other.close();
        }
    }

    @Test
    @org.junit.jupiter.api.Timeout(value = 2, unit = java.util.concurrent.TimeUnit.MINUTES)
    void aCloseInterruptsABlockingCompletionInsteadOfWaitingForItsEnd() throws Exception {
        // The lifecycle lock makes close() wait for the calls in flight; without an interrupt first it
        // waited for the whole generation, and for one that never ends (context shift, no token limit,
        // the end-of-generation token ignored) forever. close() interrupts them now, as LlamaModel's
        // close does: the completion throws, and the close returns.
        FfmLlamaModel other = FfmLlamaModel.load(
                new String[] {"", "-m", FfmTestSupport.modelPath().toString(), "-c", "128", "-ngl", "0", "-t", "1",
                    "--context-shift"},
                null);
        Throwable[] failure = new Throwable[1];
        Thread caller = new Thread(() -> {
            try {
                other.completions("{\"prompt\": \"Hello\", \"n_predict\": -1, \"ignore_eos\": true}");
            } catch (Throwable e) {
                failure[0] = e;
            }
        }, "ffm-endless-completion");
        caller.start();
        Thread.sleep(500);
        assertTrue(caller.isAlive(), "the endless completion ended by itself");
        long start = System.nanoTime();
        other.close();
        caller.join(30_000);
        assertFalse(caller.isAlive(), "the completion was not interrupted");
        assertThat(java.util.concurrent.TimeUnit.NANOSECONDS.toSeconds(System.nanoTime() - start) < 30, is(true));
        assertTrue(failure[0] instanceof LlamaException, String.valueOf(failure[0]));
        assertThrows(IllegalStateException.class, other::meta);
    }

    @Test
    void aQuantizationReportsUpToOneAndACallbackThatSaysNoKeepsTheOutput(@TempDir Path dir) throws IOException {
        // jllama_quantize_watched: the report starts at 0 and ends at 1; a false cancels the run and
        // keeps the output that was there
        Path out = dir.resolve("q8_0.gguf");
        java.util.List<Float> fractions = new java.util.ArrayList<>();
        Jllama.quantize(FfmTestSupport.modelPath().toString(), out.toString(), 7, 0, true, null, fraction -> {
            fractions.add(fraction);
            return true;
        });
        assertEquals(0.0f, fractions.get(0), "the first report");
        assertEquals(1.0f, fractions.get(fractions.size() - 1), "the last report");
        assertThat(Files.size(out), greaterThan(0L));
        byte[] old = "the file that was there".getBytes(java.nio.charset.StandardCharsets.UTF_8);
        Files.write(out, old);
        LlamaException stopped = assertThrows(
                LlamaException.class,
                () -> Jllama.quantize(
                        FfmTestSupport.modelPath().toString(), out.toString(), 7, 0, true, null, fraction -> false));
        assertTrue(stopped.getMessage().contains("cancelled"), stopped.getMessage());
        assertArrayEquals(old, Files.readAllBytes(out));
    }

    private static int awaitHealth(int port) throws Exception {
        URI health = URI.create("http://127.0.0.1:" + port + "/health");
        int last = -1;
        for (int attempt = 0; attempt < 200; attempt++) {
            try {
                HttpURLConnection connection = (HttpURLConnection) health.toURL().openConnection();
                connection.setConnectTimeout(500);
                connection.setReadTimeout(2000);
                last = connection.getResponseCode();
                connection.disconnect();
                if (last == 200) {
                    return last;
                }
            } catch (IOException e) {
                // not listening yet
            }
            Thread.sleep(50);
        }
        return last;
    }
}
