// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
package net.ladenthin.llama.ffm;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.containsString;
import static org.hamcrest.Matchers.greaterThan;
import static org.hamcrest.Matchers.hasItem;
import static org.hamcrest.Matchers.is;
import static org.hamcrest.Matchers.not;
import static org.hamcrest.Matchers.startsWith;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTimeoutPreemptively;
import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_FLOAT;
import static java.lang.foreign.ValueLayout.JAVA_INT;
import static java.lang.foreign.ValueLayout.JAVA_LONG;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;
import net.ladenthin.llama.exception.LlamaException;
import net.ladenthin.llama.parameters.SpeechParameters;
import net.ladenthin.llama.LlamaModel;
import net.ladenthin.llama.value.LlamaCppVersion;
import net.ladenthin.llama.value.LogLevel;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * The model-free half of the C API through FFM: the library loads through the core's loader, the
 * symbols resolve, the version and build facts match the build, a failure arrives as the core's
 * exception with the C API's message, and the log callback is reached from the logger's worker.
 */
class JllamaNativeTest {

    @BeforeAll
    static void nativesLoadable() {
        FfmTestSupport.assumeNativesLoadable();
    }

    /**
     * {@code jllama_rpc_server_devices} allocates an array for zero entries too; returning early for
     * {@code count == 0} never freed it (measured: a deliberately invalid pointer that glibc's
     * {@code free()} aborts on passed through without a call).
     */
    @Test
    void cStringsRefusesANullElementInsteadOfPassingAnEmptyString() {
        // a null document or argument became "" and was ranked, or parsed, as if it were one
        try (Arena arena = Arena.ofConfined()) {
            NullPointerException e = assertThrows(
                    NullPointerException.class, () -> JllamaNative.cStrings(arena, new String[] {"a", null}));
            assertTrue(e.getMessage().contains("1"), e.getMessage());
            assertEquals(2, JllamaNative.cStrings(arena, new String[] {"a", ""}).byteSize() / ADDRESS.byteSize());
        }
    }

    @Test
    void takeStringsFreesANonNullArrayEvenWhenItIsEmpty() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment array = arena.allocate(ADDRESS);
            MemorySegment out = JllamaNative.pointerSlot(arena);
            out.set(ADDRESS, 0, array);
            MemorySegment length = arena.allocate(JAVA_LONG);
            length.set(JAVA_LONG, 0, 0L);
            List<String> freed = new ArrayList<>();

            List<String> strings = JllamaNative.takeStrings(
                    out, length, (pointer, count) -> freed.add(pointer.address() + "/" + count));

            assertThat(strings, is(List.of()));
            assertThat(freed, is(List.of(array.address() + "/0")));
        }
    }

    /**
     * A populated array is read entry by entry in order and freed with its element count: a wrong
     * count only leaks the element strings inside {@code jllama_strings_free}, which the JVM cannot
     * see, and the one native caller with a test returns a single entry, which hides the order.
     */
    @Test
    void takeStringsReadsEveryEntryInOrderAndFreesTheArrayWithItsCount() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment array = arena.allocate(ADDRESS, 2);
            array.setAtIndex(ADDRESS, 0, arena.allocateFrom("alpha", StandardCharsets.UTF_8));
            array.setAtIndex(ADDRESS, 1, arena.allocateFrom("beta", StandardCharsets.UTF_8));
            MemorySegment out = JllamaNative.pointerSlot(arena);
            out.set(ADDRESS, 0, array);
            MemorySegment length = arena.allocate(JAVA_LONG);
            length.set(JAVA_LONG, 0, 2L);
            List<String> freed = new ArrayList<>();

            List<String> strings = JllamaNative.takeStrings(
                    out, length, (pointer, count) -> freed.add(pointer.address() + "/" + count));

            assertThat(strings, is(List.of("alpha", "beta")));
            assertThat(freed, is(List.of(array.address() + "/2")));
        }
    }

    @Test
    void takeStringsDoesNotFreeANullArray() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = JllamaNative.pointerSlot(arena);
            out.set(ADDRESS, 0, MemorySegment.NULL);
            MemorySegment length = arena.allocate(JAVA_LONG);
            length.set(JAVA_LONG, 0, 0L);
            List<String> freed = new ArrayList<>();

            List<String> strings = JllamaNative.takeStrings(out, length, (pointer, count) -> freed.add("freed"));

            assertThat(strings, is(List.of()));
            assertThat(freed, is(List.of()));
        }
    }

    /**
     * llama/patches/0022's switch through the FFM binding: it reaches the CPU backend's entry points
     * (the same process-wide switch as {@code LlamaModel.setCpuMoeBatched}) and round-trips.
     */
    @Test
    void cpuMoeBatchedSwitchRoundTrips() {
        boolean initial = Jllama.isCpuMoeBatched();
        try {
            Jllama.setCpuMoeBatched(false);
            assertThat(Jllama.isCpuMoeBatched(), is(false));
            Jllama.setCpuMoeBatched(true);
            assertThat(Jllama.isCpuMoeBatched(), is(true));
        } finally {
            Jllama.setCpuMoeBatched(initial);
        }
    }

    @Test
    void apiVersionIsTheVersionThisModuleWasBuiltAs() {
        String expected = System.getProperty("net.ladenthin.llama.ffm.expected.version");
        assertTrue(expected != null && !expected.isEmpty(), "surefire passes the pom version");
        assertEquals(expected, Jllama.apiVersion());
    }

    @Test
    void buildInfoNamesThePinnedLlamaCppTag() {
        assertThat(Jllama.buildInfo(), startsWith(LlamaCppVersion.LLAMA_CPP_VERSION + "-"));
    }

    @Test
    void buildRecordIsWhatTheCoreReadsAsTheBuildInfo() {
        // jllama_build_record(): the jllama-build.txt the library's directory carries, compiled in, without `signed`
        java.util.Map<String, String> expected = new java.util.LinkedHashMap<>(LlamaModel.getJllamaBuildInfo());
        expected.remove("signed");
        assertEquals(expected, Jllama.buildRecord());
        assertEquals(LlamaCppVersion.LLAMA_CPP_VERSION, Jllama.buildRecord().get("llama.cpp"));
    }

    @Test
    void jsonSchemaToGrammarRendersARootRule() {
        String grammar = Jllama.jsonSchemaToGrammar("{\"type\": \"object\"}");
        assertThat(grammar, containsString("root ::="));
    }

    @Test
    void aModelThatDoesNotExistFailsWithTheLibrarysMessage() {
        LlamaException e = assertThrows(LlamaException.class,
                () -> FfmLlamaModel.load(new String[] {"jllama", "-m", "/nonexistent/model.gguf", "--no-warmup"}, null));
        assertThat(e.getMessage(), not(is("")));
    }

    @Test
    void logCallbackSeesTheLinesOfAFailingLoadAndNullRestoresTheConsole() {
        List<String> lines = new CopyOnWriteArrayList<>();
        Jllama.setLogCallback((level, text) -> lines.add(level + " " + text));
        try {
            assertThrows(LlamaException.class, () -> FfmLlamaModel.load(
                    new String[] {"jllama", "-m", "/nonexistent/model.gguf", "--no-warmup"}, null));
        } finally {
            Jllama.setLogCallback(null); // flushes synchronously before returning
        }
        assertThat(lines, not(org.hamcrest.Matchers.empty()));
        assertThat(lines.toString(), containsString(LogLevel.ERROR.name()));
    }

    /**
     * The callback runs on the logger's own thread. setLogCallback from there is refused by the library
     * (the swap would stop that thread from itself); but the swap is {@code synchronized}, and while
     * another thread swapped -- holding the lock and waiting for the callbacks in flight to finish -- a
     * callback that called it waited for that lock: both waited for ever. It is refused before the lock.
     */
    @Test
    void aCallbackThatSetsTheCallbackIsRefusedWhileAnotherThreadSwapsIt() {
        AtomicBoolean first = new AtomicBoolean(true);
        AtomicReference<Throwable> fromCallback = new AtomicReference<>();
        assertTimeoutPreemptively(Duration.ofSeconds(60), () -> {
            Jllama.setLogCallback((level, text) -> {
                if (!first.getAndSet(false)) {
                    return;
                }
                try {
                    Thread.sleep(300); // the main thread is in its swap by now
                    Jllama.setLogCallback(null);
                } catch (Throwable t) {
                    fromCallback.set(t);
                }
            });
            assertThrows(LlamaException.class, () -> FfmLlamaModel.load(
                    new String[] {"jllama", "-m", "/nonexistent/model.gguf", "--no-warmup"}, null));
            Jllama.setLogCallback(null);
        });
        assertThat(String.valueOf(fromCallback.get()), containsString("cannot be called from a log callback"));
        assertTrue(fromCallback.get() instanceof LlamaException, String.valueOf(fromCallback.get()));
    }

    /**
     * A swap from one callback straight to another (not through null): the first sees its load's lines
     * and none after the swap returned -- its upcall stub is freed then, so a line that still reached it
     * would end the JVM --, the second sees the next load's.
     */
    @Test
    void aSwapFromOneCallbackToAnotherDrainsTheFirstAndFreesItsStub() {
        List<String> first = new CopyOnWriteArrayList<>();
        List<String> second = new CopyOnWriteArrayList<>();
        String[] failing = {"jllama", "-m", "/nonexistent/model.gguf", "--no-warmup"};
        try {
            Jllama.setLogCallback((level, text) -> first.add(text));
            assertThrows(LlamaException.class, () -> FfmLlamaModel.load(failing, null));
            Jllama.setLogCallback((level, text) -> second.add(text)); // drains to the first before it returns
            int linesOfTheFirst = first.size();
            assertThat(linesOfTheFirst, greaterThan(0));
            assertThrows(LlamaException.class, () -> FfmLlamaModel.load(failing, null));
            Jllama.setLogCallback((level, text) -> second.add(text)); // a swap to a callback of the same shape
            assertThat(second, not(org.hamcrest.Matchers.empty()));
            assertEquals(linesOfTheFirst, first.size(), "the first callback saw a line after it was replaced");
        } finally {
            Jllama.setLogCallback(null);
        }
    }

    @Test
    void anErrorThrownByTheLogCallbackLosesTheLineAndNothingElse() {
        // An Error crossing an FFM upcall would end the JVM; the bridge swallows it like a RuntimeException.
        List<String> lines = new CopyOnWriteArrayList<>();
        Jllama.setLogCallback((level, text) -> {
            lines.add(text);
            throw new AssertionError("from the callback");
        });
        try {
            assertThrows(LlamaException.class, () -> FfmLlamaModel.load(
                    new String[] {"jllama", "-m", "/nonexistent/model.gguf", "--no-warmup"}, null));
        } finally {
            Jllama.setLogCallback(null);
        }
        assertThat(lines, not(org.hamcrest.Matchers.empty()));
    }

    @Test
    void rpcServerDevicesResolveTheCpuAndRefuseAnUnknownName() {
        assertThat(FfmRpcServer.devices("CPU"), hasItem("CPU"));
        LlamaException e = assertThrows(LlamaException.class, () -> FfmRpcServer.devices("NoSuchDevice9"));
        assertThat(e.getMessage(), containsString("CPU"));
    }

    /**
     * The speaker-reference query resolves and reaches the library without a TTS model: a null
     * handle is the caller's mistake, refused before the out-slot is written. The answer for a real
     * pair is FfmTextToSpeechIntegrationTest's.
     */
    @Test
    void ttsSupportsSpeakerReferenceRefusesANullHandle() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment supported = JllamaNative.booleanSlot(arena);
            IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
                    () -> JllamaNative.call(JllamaNative.TTS_SUPPORTS_SPEAKER_REFERENCE, MemorySegment.NULL, supported));
            assertThat(e.getMessage(), containsString("TextToSpeech handle is null"));
        }
    }

    /** The voices query resolves and reaches the library without a TTS model, like the one above. */
    @Test
    void ttsVoicesRefusesANullHandle() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment names = JllamaNative.pointerSlot(arena);
            MemorySegment count = JllamaNative.longSlot(arena);
            IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
                    () -> JllamaNative.call(JllamaNative.TTS_VOICES, MemorySegment.NULL, names, count));
            assertThat(e.getMessage(), containsString("TextToSpeech handle is null"));
        }
    }

    /**
     * {@code jllama_tts_options} as the library lays it out: asked to fill more than it knows,
     * jllama_tts_options_init_size writes its own sizeof into struct_size, which must be this
     * module's layout, and leaves the bytes behind it alone; the defaults land where the layout reads
     * them. A field the header gains without the layout fails here, not as a corrupt struct in a
     * synthesis.
     */
    @Test
    void ttsOptionsLayoutIsTheLibrarysAndItsDefaultsLeaveEverythingToTheModel() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment options = arena.allocate(256, 8);
            options.fill((byte) 0x5a);
            JllamaNative.invoke(JllamaNative.TTS_OPTIONS_INIT, options, 256L);
            assertThat(options.get(JAVA_LONG, 0), is(JllamaNative.TTS_OPTIONS.byteSize()));
            for (long i = JllamaNative.TTS_OPTIONS.byteSize(); i < 256; i++) {
                assertThat("byte " + i, options.get(ValueLayout.JAVA_BYTE, i), is((byte) 0x5a));
            }
            assertThat(options.get(JAVA_FLOAT, JllamaNative.offset("temperature")), is(-1.0f));
            assertThat(options.get(JAVA_FLOAT, JllamaNative.offset("top_p")), is(1.0f));
            assertThat(options.get(JAVA_FLOAT, JllamaNative.offset("repeat_penalty")), is(1.0f));
            assertThat(options.get(JAVA_FLOAT, JllamaNative.offset("speed")), is(1.0f));
            assertThat(options.get(JAVA_FLOAT, JllamaNative.offset("loudness")), is(0.0f));
            assertThat(JllamaNative.TTS_OPTIONS.byteSize(), is(88L));
            assertThat(JllamaNative.offset("speaker_reference_text"), is(64L));
            assertThat(JllamaNative.offset("cfg_scale"), is(72L));
            assertThat(JllamaNative.offset("flow_steps"), is(76L));
            assertThat(JllamaNative.offset("raw_prompt"), is(80L));
            assertThat(options.get(JAVA_INT, JllamaNative.offset("raw_prompt")), is(0));
            assertThat(options.get(JAVA_FLOAT, JllamaNative.offset("cfg_scale")), is(0.0f));
            assertThat(options.get(JAVA_INT, JllamaNative.offset("flow_steps")), is(0));
            assertThat(options.get(ADDRESS, JllamaNative.offset("speaker_reference_text")), is(MemorySegment.NULL));

            MemorySegment filled = JllamaNative.ttsOptions(arena,
                    SpeechParameters.builder().voice("alba").maxFrames(9).speed(1.5f).loudness(-20f).build());
            assertThat(filled.get(JAVA_INT, JllamaNative.offset("max_frames")), is(9));
            assertThat(filled.get(JAVA_FLOAT, JllamaNative.offset("speed")), is(1.5f));
            assertThat(filled.get(JAVA_FLOAT, JllamaNative.offset("loudness")), is(-20f));
            assertThat(filled.get(ADDRESS, JllamaNative.offset("voice")).reinterpret(16).getString(0), is("alba"));
            assertThat(filled.get(ADDRESS, JllamaNative.offset("lang")), is(MemorySegment.NULL));
            assertThat(filled.get(ADDRESS, JllamaNative.offset("speaker_reference_text")), is(MemorySegment.NULL));

            MemorySegment transcribed = JllamaNative.ttsOptions(
                    arena,
                    SpeechParameters.builder()
                            .speakerReferenceText("Hello there.")
                            .cfgScale(1.5f)
                            .flowSteps(16)
                            .rawPrompt(true)
                            .build());
            assertThat(transcribed.get(JAVA_FLOAT, JllamaNative.offset("cfg_scale")), is(1.5f));
            assertThat(transcribed.get(JAVA_INT, JllamaNative.offset("flow_steps")), is(16));
            assertThat(transcribed.get(JAVA_INT, JllamaNative.offset("raw_prompt")), is(1));
            assertThat(transcribed.get(ADDRESS, JllamaNative.offset("speaker_reference_text"))
                    .reinterpret(16).getString(0), is("Hello there."));
        }
    }

    /**
     * A caller of an older header (64 bytes: up to {@code loudness}) gets exactly those bytes:
     * {@code struct_size} 64 and nothing written behind it, so a library that grew never writes past
     * an older caller's struct.
     */
    @Test
    void ttsOptionsInitWritesNoMoreThanTheCallerDeclares() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment options = arena.allocate(JllamaNative.TTS_OPTIONS);
            options.fill((byte) 0x5a);
            JllamaNative.invoke(JllamaNative.TTS_OPTIONS_INIT, options, 64L);
            assertThat(options.get(JAVA_LONG, 0), is(64L));
            assertThat(options.get(JAVA_FLOAT, JllamaNative.offset("loudness")), is(0.0f));
            for (long i = 64; i < JllamaNative.TTS_OPTIONS.byteSize(); i++) {
                assertThat("byte " + i, options.get(ValueLayout.JAVA_BYTE, i), is((byte) 0x5a));
            }
            // a size that does not hold struct_size is ignored
            options.fill((byte) 0x5a);
            JllamaNative.invoke(JllamaNative.TTS_OPTIONS_INIT, options, 4L);
            assertThat(options.get(ValueLayout.JAVA_BYTE, 0), is((byte) 0x5a));
        }
    }

    /** The options call resolves and refuses a null handle before it reads the options. */
    @Test
    void ttsSynthesizeOptionsRefusesANullHandle() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment wav = JllamaNative.pointerSlot(arena);
            MemorySegment length = JllamaNative.longSlot(arena);
            IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
                    () -> JllamaNative.call(JllamaNative.TTS_SYNTHESIZE, MemorySegment.NULL,
                            JllamaNative.cString(arena, "hi"), JllamaNative.ttsOptions(arena, SpeechParameters.defaults()),
                            wav, length));
            assertThat(e.getMessage(), containsString("TextToSpeech handle is null"));
        }
    }

    @Test
    void finetuneReportsAMissingTrainingFileAndRefusesABrokenConfiguration() {
        LlamaException missing = assertThrows(LlamaException.class, () -> Jllama.finetune(
                "{\"model_path\": \"/nonexistent/m.gguf\", \"training_file\": \"/nonexistent/t.txt\","
                        + " \"output_path\": \"/nonexistent/out.gguf\"}"));
        assertThat(missing.getMessage(), containsString("/nonexistent/t.txt"));
        // what the configuration itself refuses is an IllegalArgumentException, as TrainingParameters
        // throws it before a JNI run (JLLAMA_STATUS_INVALID_ARGUMENT, TODO T7)
        IllegalArgumentException broken =
                assertThrows(IllegalArgumentException.class, () -> Jllama.finetune("{not json"));
        assertThat(broken.getMessage(), containsString("invalid training config"));
        IllegalArgumentException rate = assertThrows(IllegalArgumentException.class, () -> Jllama.finetune(
                "{\"model_path\": \"/nonexistent/m.gguf\", \"training_text\": \"a b c\","
                        + " \"output_path\": \"/nonexistent/out.gguf\", \"learning_rate\": 0}"));
        assertThat(rate.getMessage(), containsString("learning_rate must be a finite number above 0"));
    }

    @Test
    void theClassicServerStartsInRouterModeAndARefusedArgvFailsTheStart(@TempDir Path models) {
        // router mode: no model argument, an empty models directory -- the worker runs without a model
        try (FfmNativeServer server = FfmNativeServer.start(
                "--host", "127.0.0.1", "--port", "0", "--models-dir", models.toString())) {
            assertTrue(server.isRunning());
        }
        // the argv is parsed before the worker starts, so a refused one is the start's exception
        LlamaException refused = assertThrows(
                LlamaException.class, () -> FfmNativeServer.start("--no-such-option", "--port", "0"));
        assertThat(refused.getMessage(), containsString("Failed to parse server parameters"));
    }

    @Test
    void quantizeReportsAMissingInputAndAMissingImportanceMatrix() {
        // both overloads reach the library (jllama_quantize_imatrix; a null matrix is "none")
        assertThrows(
                LlamaException.class,
                () -> Jllama.quantize("/nonexistent/in.gguf", "/nonexistent/out.gguf", 7, 1, false));
        LlamaException e = assertThrows(
                LlamaException.class,
                () -> Jllama.quantize(
                        "/nonexistent/in.gguf", "/nonexistent/out.gguf", 19, 1, false, "/nonexistent/imatrix.gguf"));
        assertThat(e.getMessage(), containsString("importance matrix"));
    }

    @Test
    void quantizeToATargetPassesTheTargetAndRefusesOneOutOfRange() {
        // jllama_quantize_target (b12669): a refused target is IllegalArgumentException with the C
        // API's reason; a target in range reaches the quantizer, which fails on the missing matrix.
        // 16.0 against 16.5 and 1 byte against 0 hold the double and the long of the downcall.
        String in = "/nonexistent/in.gguf";
        String out = "/nonexistent/out.gguf";
        String imatrix = "/nonexistent/imatrix.gguf";
        IllegalArgumentException tooMany = assertThrows(
                IllegalArgumentException.class, () -> Jllama.quantizeToBitsPerWeight(in, out, 16.5, imatrix, 1, false));
        assertThat(tooMany.getMessage(), containsString("at most 16"));
        IllegalArgumentException empty =
                assertThrows(IllegalArgumentException.class, () -> Jllama.quantizeToSize(in, out, 0L, imatrix, 1, false));
        assertThat(empty.getMessage(), containsString("above 0 bytes"));
        LlamaException byBits = assertThrows(
                LlamaException.class, () -> Jllama.quantizeToBitsPerWeight(in, out, 16.0, imatrix, 1, false));
        assertThat(byBits.getMessage(), containsString("importance matrix"));
        LlamaException bySize =
                assertThrows(LlamaException.class, () -> Jllama.quantizeToSize(in, out, 1L, imatrix, 1, false));
        assertThat(bySize.getMessage(), containsString("importance matrix"));
    }

    @Test
    void computeImportanceMatrixReportsAMissingModel() {
        LlamaException e = assertThrows(
                LlamaException.class,
                () -> Jllama.computeImportanceMatrix(
                        "/nonexistent/model.gguf", "/nonexistent/text.txt", "/nonexistent/out.gguf", 0, 0, 1, 0, null));
        assertThat(e.getMessage(), containsString("calibration text"));
    }

    @Test
    void mergeImportanceMatricesNamesAMissingFileAndRefusesNone() {
        LlamaException e = assertThrows(
                LlamaException.class,
                () -> Jllama.mergeImportanceMatrices(
                        List.of("/nonexistent/a.imatrix.gguf"), "/nonexistent/out.gguf", false));
        assertThat(e.getMessage(), containsString("/nonexistent/a.imatrix.gguf"));
        assertThrows(
                IllegalArgumentException.class,
                () -> Jllama.mergeImportanceMatrices(List.of(), "/nonexistent/out.gguf", true));
    }

    /**
     * The worker command is a list of tokens, each as it is (TODO N8); an empty token is refused before
     * the native call. (That the library keeps it out of the environment is the C++ suite's to check:
     * System.getenv is the JVM's snapshot of its start.)
     */
    @Test
    public void theWorkerCommandTakesTokensWithSpaces() {
        try {
            FfmNativeServer.setWorkerCommand(List.of("C:\\Program Files\\Java\\bin\\java.exe", "-cp", "a b.jar"));
            assertThrows(IllegalArgumentException.class, () -> FfmNativeServer.setWorkerCommand(List.of("java", "")));
            FfmNativeServer.setWorkerCommand("java -cp app.jar Main");
        } finally {
            FfmNativeServer.setWorkerCommand(List.of());
        }
    }
}
