// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.server;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.containsString;
import static org.hamcrest.Matchers.is;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Base64;
import java.util.List;
import net.ladenthin.llama.exception.InvalidRequestException;
import org.jspecify.annotations.Nullable;
import org.junit.jupiter.api.Test;

/**
 * {@code POST /v1/audio/speech} of {@link OpenAiCompatServer} over a real socket with a fake
 * {@link SpeechBackend}, and the pure rules of {@link SpeechApiSupport}. No native library, no model.
 */
public class OpenAiCompatServerSpeechTest {

    private static final ObjectMapper MAPPER = new ObjectMapper();

    private static OpenAiServerConfig config() {
        return OpenAiServerConfig.builder().host("127.0.0.1").port(0).build();
    }

    /** A canonical 44-byte WAV header for 16-bit mono at {@code rate}, followed by {@code samples}. */
    private static byte[] wav(int rate, byte[] samples) {
        byte[] out = new byte[SpeechApiSupport.WAV_HEADER_BYTES + samples.length];
        byte[] riff = "RIFF".getBytes(StandardCharsets.US_ASCII);
        System.arraycopy(riff, 0, out, 0, 4);
        out[24] = (byte) rate;
        out[25] = (byte) (rate >>> 8);
        out[26] = (byte) (rate >>> 16);
        out[27] = (byte) (rate >>> 24);
        System.arraycopy(samples, 0, out, SpeechApiSupport.WAV_HEADER_BYTES, samples.length);
        return out;
    }

    /** Records what it was asked and answers a fixed WAV file with bytes no text encoding survives. */
    private static final class FakeSpeech implements SpeechBackend {
        final List<String> calls = new ArrayList<>();
        final byte[] samples = {(byte) 0x00, (byte) 0x80, (byte) 0xFF, (byte) 0x7F, (byte) 0xC3, (byte) 0x28};

        @Override
        public byte[] synthesize(String text, @Nullable String voice, @Nullable String language) {
            calls.add(text + "|" + voice + "|" + language);
            if ("nobody".equals(voice)) {
                throw new InvalidRequestException("unknown voice 'nobody'");
            }
            if ("broken".equals(text)) {
                throw new IllegalStateException("the engine failed");
            }
            if ("no wav".equals(text)) {
                return "not a RIFF file at all, but long enough to be read as one".getBytes(StandardCharsets.US_ASCII);
            }
            return wav(24000, samples);
        }

        final List<SpeechOptions> options = new ArrayList<>();

        @Override
        public byte[] synthesize(String text, @Nullable String voice, @Nullable String language, SpeechOptions set) {
            options.add(set);
            return synthesize(text, voice, language);
        }

        @Override
        public List<String> voices() {
            return Arrays.asList("female", "male");
        }
    }

    private static final class Answer {
        final int code;
        final byte[] body;
        final @Nullable String contentType;

        Answer(int code, byte[] body, @Nullable String contentType) {
            this.code = code;
            this.body = body;
            this.contentType = contentType;
        }

        String text() {
            return new String(body, StandardCharsets.UTF_8);
        }
    }

    private static Answer send(int port, String method, String path, @Nullable String json) throws IOException {
        HttpURLConnection conn = (HttpURLConnection) new URL("http://127.0.0.1:" + port + path).openConnection();
        conn.setRequestMethod(method);
        if (json != null) {
            conn.setDoOutput(true);
            conn.setRequestProperty("Content-Type", "application/json");
            try (OutputStream os = conn.getOutputStream()) {
                os.write(json.getBytes(StandardCharsets.UTF_8));
            }
        }
        int code = conn.getResponseCode();
        InputStream is = code >= 400 ? conn.getErrorStream() : conn.getInputStream();
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        if (is != null) {
            byte[] buffer = new byte[4096];
            int n;
            while ((n = is.read(buffer)) > 0) {
                bytes.write(buffer, 0, n);
            }
            is.close();
        }
        return new Answer(code, bytes.toByteArray(), conn.getContentType());
    }

    private static OpenAiCompatServer server(@Nullable SpeechBackend speech) throws IOException {
        return new OpenAiCompatServer(new OpenAiCompatServerHttpTest.FakeBackend(), config(), speech).start();
    }

    /**
     * The server's default language and voice stand in for what a request leaves out (llama.cpp
     * b12283, {@code --tts-lang} / {@code --tts-voice}); a speaker reference in the request
     * overrides the default voice, and what the request names wins.
     */
    @Test
    public void theServersDefaultLanguageAndVoiceApplyWhereARequestNamesNone() throws IOException {
        FakeSpeech speech = new FakeSpeech();
        OpenAiServerConfig config = OpenAiServerConfig.builder()
                .host("127.0.0.1")
                .port(0)
                .speechLanguage("de")
                .speechVoice("female")
                .build();
        try (OpenAiCompatServer server =
                new OpenAiCompatServer(new OpenAiCompatServerHttpTest.FakeBackend(), config, speech).start()) {
            assertThat(send(server.getPort(), "POST", "/v1/audio/speech", "{\"input\":\"a\"}").code, is(200));
            assertThat(send(server.getPort(), "POST", "/tts", "{\"input\":\"b\"}").code, is(200));
            assertThat(
                    send(server.getPort(), "POST", "/tts", "{\"input\":\"c\",\"voice\":\"male\",\"lang\":\"en\"}").code,
                    is(200));
            String reference = Base64.getEncoder().encodeToString(new byte[] {1, 2, 3});
            assertThat(
                    send(
                                    server.getPort(),
                                    "POST",
                                    "/tts",
                                    "{\"input\":\"d\",\"speaker_ref_b64\":\"" + reference + "\"}")
                            .code,
                    is(200));
        }
        assertThat(speech.calls, is(Arrays.asList("a|female|de", "b|female|de", "c|male|en", "d|null|de")));
    }

    @Test
    public void aSpeechRequestAnswersTheWavFileByteForByte() throws IOException {
        FakeSpeech speech = new FakeSpeech();
        try (OpenAiCompatServer server = server(speech)) {
            for (String path : new String[] {"/v1/audio/speech", "/audio/speech"}) {
                Answer answer = send(
                        server.getPort(),
                        "POST",
                        path,
                        "{\"model\":\"tts\",\"input\":\"Hello there.\",\"voice\":\"male\",\"lang\":\"en\"}");
                assertThat(path, answer.code, is(200));
                assertThat(answer.contentType, is("audio/wav"));
                assertArrayEquals(wav(24000, speech.samples), answer.body, path);
            }
            assertThat(speech.calls, is(Arrays.asList("Hello there.|male|en", "Hello there.|male|en")));
        }
    }

    @Test
    public void ttsReadsRepetitionPenaltyAsAnAliasOfRepeatPenalty() throws IOException {
        // upstream's /tts schema reads repeat_penalty with repetition_penalty as an alias (b12903, #33439),
        // repeat_penalty first when both are present
        FakeSpeech speech = new FakeSpeech();
        try (OpenAiCompatServer server = server(speech)) {
            Answer alias = send(server.getPort(), "POST", "/tts", "{\"input\":\"Hi.\",\"repetition_penalty\":1.3}");
            assertThat(alias.text(), alias.code, is(200));
            Answer both = send(
                    server.getPort(),
                    "POST",
                    "/tts",
                    "{\"input\":\"Hi.\",\"repetition_penalty\":1.3,\"repeat_penalty\":1.1}");
            assertThat(both.text(), both.code, is(200));
            assertThat(speech.options.get(0).getRepeatPenalty(), is(1.3f));
            assertThat(speech.options.get(1).getRepeatPenalty(), is(1.1f));
        }
    }

    @Test
    public void ttsHandsTheSamplingAndTheSpeakerReferenceToTheEngine() throws IOException {
        FakeSpeech speech = new FakeSpeech();
        byte[] reference = {(byte) 0x52, (byte) 0x00, (byte) 0xFF, (byte) 0x80};
        try (OpenAiCompatServer server = server(speech)) {
            Answer answer = send(
                    server.getPort(),
                    "POST",
                    "/tts",
                    "{\"input\":\"Guten Morgen.\",\"voice\":\"male\",\"lang\":\"de\",\"n_predict\":200,"
                            + "\"top_k\":7,\"seed\":42,\"temperature\":0.5,\"top_p\":0.9,\"repeat_penalty\":1.1,"
                            + "\"speed\":1.25,\"loudness\":\"-20\",\"speaker_ref_text\":\"Guten Tag.\",\"cfg_scale\":1.5,\"flow_steps\":16,\"raw_prompt\":true,"
                            + "\"speaker_ref_b64\":\""
                            + Base64.getEncoder().encodeToString(reference) + "\"}");
            assertThat(answer.text(), answer.code, is(200));
            assertThat(answer.contentType, is("audio/wav"));
            assertArrayEquals(wav(24000, speech.samples), answer.body);
            assertThat(speech.calls, is(Arrays.asList("Guten Morgen.|male|de")));
            SpeechOptions set = speech.options.get(0);
            assertThat(set.getMaxFrames(), is(200));
            assertThat(set.getTopK(), is(7));
            assertThat(set.getSeed(), is(42));
            assertThat(set.getTemperature(), is(0.5f));
            assertThat(set.getTopP(), is(0.9f));
            assertThat(set.getRepeatPenalty(), is(1.1f));
            assertThat(set.getSpeed(), is(1.25f));
            // a multipart form sends every field as a string; upstream reads it as the number
            assertThat(set.getLoudness(), is(-20.0f));
            assertArrayEquals(reference, set.getSpeakerReference());
            assertThat(set.getSpeakerReferenceText(), is("Guten Tag."));
            assertThat(set.getCfgScale(), is(1.5f));
            assertThat(set.getFlowSteps(), is(16));
            assertThat(set.isRawPrompt(), is(true));
        }
    }

    @Test
    public void ttsTakesPromptAndMaxTokensAsUpstreamsAliasesAndLeavesTheRestUnset() throws IOException {
        FakeSpeech speech = new FakeSpeech();
        try (OpenAiCompatServer server = server(speech)) {
            Answer answer =
                    send(server.getPort(), "POST", "/tts", "{\"prompt\":\"Hi\",\"max_tokens\":64,\"seed\":null}");
            assertThat(answer.text(), answer.code, is(200));
            assertThat(speech.calls, is(Arrays.asList("Hi|null|null")));
            SpeechOptions set = speech.options.get(0);
            assertThat(set.getMaxFrames(), is(64));
            assertThat(set.getTopK(), is((Integer) null));
            assertThat(set.getSeed(), is((Integer) null));
            assertThat(set.getTemperature(), is((Float) null));
            assertThat(set.getSpeakerReference() == null, is(true));
            assertThat(set.getSpeakerReferenceText(), is((String) null));
            assertThat(set.getCfgScale(), is((Float) null));
            assertThat(set.getFlowSteps(), is((Integer) null));
            assertThat(set.isRawPrompt(), is(false));

            // a null "n_predict" is an absent one: the alias still counts
            answer = send(server.getPort(), "POST", "/tts", "{\"input\":\"Hi\",\"n_predict\":null,\"max_tokens\":32}");
            assertThat(answer.text(), answer.code, is(200));
            assertThat(speech.options.get(1).getMaxFrames(), is(32));
        }
    }

    @Test
    public void ttsAnswersFloatSamplesForPcmAndSixteenBitOnesForPcm16() throws IOException {
        FakeSpeech speech = new FakeSpeech();
        try (OpenAiCompatServer server = server(speech)) {
            Answer floats = send(server.getPort(), "POST", "/tts", "{\"input\":\"Hi\",\"response_format\":\"pcm\"}");
            assertThat(floats.code, is(200));
            assertThat(floats.contentType, is("audio/pcm;rate=24000;encoding=float;bits=32"));
            ByteBuffer read = ByteBuffer.wrap(floats.body).order(ByteOrder.LITTLE_ENDIAN);
            // the fake's samples: 0x8000 = -32768, 0x7FFF = 32767, 0x28C3 = 10435
            assertThat(floats.body.length, is(12));
            assertThat(read.getFloat(), is(-1.0f));
            assertThat(read.getFloat(), is(32767 / 32768.0f));
            assertThat(read.getFloat(), is(10435 / 32768.0f));

            Answer ints = send(server.getPort(), "POST", "/tts", "{\"input\":\"Hi\",\"response_format\":\"pcm16\"}");
            assertThat(ints.contentType, is("audio/pcm;rate=24000;encoding=signed-int;bits=16"));
            assertArrayEquals(speech.samples, ints.body);
        }
    }

    @Test
    public void aTtsRequestThisRouteDoesNotServeIs400AndNeverReachesTheEngine() throws IOException {
        FakeSpeech speech = new FakeSpeech();
        try (OpenAiCompatServer server = server(speech)) {
            String[] refused = {
                "{}",
                "{\"input\":\"\"}",
                "{\"input\":42}",
                "{\"prompt\":true}",
                "{\"input\":\"Hi\",\"stream\":true}",
                "{\"input\":\"Hi\",\"response_format\":\"mp3\"}",
                "{\"input\":\"Hi\",\"speaker_ref_b64\":\"not base64!\"}",
                "{\"input\":\"Hi\",\"top_k\":\"many\"}",
                "{\"input\":\"Hi\",\"n_predict\":1.5}",
                "{\"input\":\"Hi\",\"n_predict\":-2}",
                "{\"input\":\"Hi\",\"seed\":4294967296}",
                "{\"input\":\"Hi\",\"seed\":-2}",
                "{\"input\":\"Hi\",\"speed\":\"fast\"}",
                "{\"input\":\"Hi\",\"loudness\":true}",
                "{\"input\":\"Hi\",\"cfg_scale\":\"strong\"}",
                "{\"input\":\"Hi\",\"flow_steps\":2.5}",
                "{\"input\":\"Hi\",\"raw_prompt\":\"yes\"}"
            };
            for (String body : refused) {
                Answer answer = send(server.getPort(), "POST", "/tts", body);
                assertThat(body + " -> " + answer.text(), answer.code, is(400));
            }
            assertThat(speech.calls, is(new ArrayList<String>()));
        }
        try (OpenAiCompatServer server = server(null)) {
            assertThat(send(server.getPort(), "POST", "/tts", "{\"input\":\"Hi\"}").code, is(501));
        }
    }

    @Test
    public void aBackendThatAnswersNoWavFileIsAServerErrorNotTheRequestsFault() throws IOException {
        // a custom SpeechBackend whose bytes are no WAV file failed the conversion to raw samples with
        // an IllegalArgumentException, which the route answered as the request's fault (TODO S12)
        FakeSpeech speech = new FakeSpeech();
        try (OpenAiCompatServer server = server(speech)) {
            for (String[] route : new String[][] {
                {"/tts", "{\"input\":\"no wav\",\"response_format\":\"pcm16\"}"},
                {"/tts", "{\"input\":\"no wav\",\"response_format\":\"pcm\"}"},
                {"/v1/audio/speech", "{\"input\":\"no wav\",\"response_format\":\"pcm\"}"}
            }) {
                Answer answer = send(server.getPort(), "POST", route[0], route[1]);
                assertThat(route[0] + " " + route[1] + " -> " + answer.text(), answer.code, is(500));
            }
        }
    }

    @Test
    public void aBackendThatKnowsNoOptionsIsAskedWithoutThem() throws IOException {
        List<String> calls = new ArrayList<>();
        SpeechBackend plain = (text, voice, language) -> {
            calls.add(text + "|" + voice + "|" + language);
            return wav(16000, new byte[] {1, 0});
        };
        try (OpenAiCompatServer server = server(plain)) {
            Answer answer = send(server.getPort(), "POST", "/tts", "{\"input\":\"Hi\",\"top_k\":3,\"voice\":\"alba\"}");
            assertThat(answer.code, is(200));
            assertThat(calls, is(Arrays.asList("Hi|alba|null")));
        }
        assertThat(
                SpeechOptions.defaults().toString(),
                is(
                        "SpeechOptions{speakerReference=none, maxFrames=null, topK=null, seed=null, temperature=null,"
                                + " topP=null, repeatPenalty=null, speed=null, loudness=null, speakerReferenceText=none, cfgScale=null, flowSteps=null, rawPrompt=false}"));
        assertThat(
                new SpeechOptions(new byte[3], 1, 2, 3, 0.25f).toString(),
                is(
                        "SpeechOptions{speakerReference=3 bytes, maxFrames=1, topK=2, seed=3, temperature=0.25,"
                                + " topP=null, repeatPenalty=null, speed=null, loudness=null, speakerReferenceText=none, cfgScale=null, flowSteps=null, rawPrompt=false}"));
        assertThat(
                new SpeechOptions(null, null, null, null, null, 0.5f, 1.2f, 0.8f, -18.0f).toString(),
                is(
                        "SpeechOptions{speakerReference=none, maxFrames=null, topK=null, seed=null, temperature=null,"
                                + " topP=0.5, repeatPenalty=1.2, speed=0.8, loudness=-18.0, speakerReferenceText=none, cfgScale=null, flowSteps=null, rawPrompt=false}"));
        // the transcript is named by its length, like the reference by its size
        assertThat(
                SpeechOptions.defaults().withSpeakerReferenceText("Hi there.").toString(),
                containsString("speakerReferenceText=9 chars"));
    }

    @Test
    public void pcmAnswersTheSamplesAloneAndNamesTheirRate() throws IOException {
        FakeSpeech speech = new FakeSpeech();
        try (OpenAiCompatServer server = server(speech)) {
            Answer answer = send(
                    server.getPort(),
                    "POST",
                    "/v1/audio/speech",
                    "{\"input\":\"Hi\",\"voice\":{\"id\":\"female\"},\"response_format\":\"pcm\"}");
            assertThat(answer.code, is(200));
            assertThat(answer.contentType, is("audio/pcm;rate=24000;encoding=signed-int;bits=16"));
            assertArrayEquals(speech.samples, answer.body);
            assertThat(speech.calls, is(Arrays.asList("Hi|female|null")));
        }
    }

    @Test
    public void aServerWithoutASpeechEngineAnswers501() throws IOException {
        try (OpenAiCompatServer server = server(null)) {
            Answer answer = send(server.getPort(), "POST", "/v1/audio/speech", "{\"input\":\"Hi\"}");
            assertThat(answer.code, is(501));
            assertThat(answer.text(), containsString("does not support speech generation"));
            assertThat(answer.text(), containsString("not_supported_error"));
        }
    }

    @Test
    public void aRequestThisRouteDoesNotServeIs400AndNeverReachesTheEngine() throws IOException {
        FakeSpeech speech = new FakeSpeech();
        try (OpenAiCompatServer server = server(speech)) {
            String[][] refused = {
                {"{}", "'input'"},
                {"{\"input\":\"\"}", "'input'"},
                {"{\"input\":\"Hi\",\"response_format\":\"mp3\"}", "response_format"},
                {"{\"input\":\"Hi\",\"stream_format\":\"sse\"}", "stream_format"},
                {"{\"input\":\"Hi\",\"speed\":\"fast\"}", "'speed'"},
                {"{\"input\":\"Hi\",\"top_p\":\"high\"}", "'top_p'"},
            };
            for (String[] row : refused) {
                Answer answer = send(server.getPort(), "POST", "/v1/audio/speech", row[0]);
                assertThat(row[0], answer.code, is(400));
                assertThat(row[0], answer.text(), containsString(row[1]));
            }
            assertThat(speech.calls.size(), is(0));
        }
    }

    @Test
    public void aSpeechRequestHandsSpeedLoudnessAndTheTtsFieldsToTheEngineAsUpstreamDoes() throws IOException {
        // b12431 (#32020): upstream's /v1/audio/speech keeps every field of the request, speed included
        FakeSpeech speech = new FakeSpeech();
        try (OpenAiCompatServer server = server(speech)) {
            Answer answer = send(
                    server.getPort(),
                    "POST",
                    "/v1/audio/speech",
                    "{\"input\":\"Hi\",\"voice\":{\"id\":\"male\"},\"speed\":0.75,\"loudness\":-23,"
                            + "\"top_k\":5,\"top_p\":0.8,\"seed\":9}");
            assertThat(answer.text(), answer.code, is(200));
            SpeechOptions set = speech.options.get(0);
            assertThat(set.getSpeed(), is(0.75f));
            assertThat(set.getLoudness(), is(-23.0f));
            assertThat(set.getTopK(), is(5));
            assertThat(set.getTopP(), is(0.8f));
            assertThat(set.getSeed(), is(9));
            assertThat(set.getRepeatPenalty(), is((Float) null));
        }
    }

    @Test
    public void whatTheEngineRefusesIs400AndWhatItFailsAtIs500() throws IOException {
        try (OpenAiCompatServer server = server(new FakeSpeech())) {
            Answer unknownVoice =
                    send(server.getPort(), "POST", "/v1/audio/speech", "{\"input\":\"Hi\",\"voice\":\"nobody\"}");
            assertThat(unknownVoice.code, is(400));
            assertThat(unknownVoice.text(), containsString("unknown voice 'nobody'"));
            Answer failed = send(server.getPort(), "POST", "/v1/audio/speech", "{\"input\":\"broken\"}");
            assertThat(failed.code, is(500));
            assertThat(failed.text(), containsString("the engine failed"));
        }
    }

    @Test
    public void onlyPostIsServed() throws IOException {
        try (OpenAiCompatServer server = server(new FakeSpeech())) {
            assertThat(send(server.getPort(), "GET", "/v1/audio/speech", null).code, is(405));
        }
    }

    @Test
    public void propsListTheVoicesOfTheSpeechEngineAndNoneWithoutOne() throws IOException {
        try (OpenAiCompatServer server = server(new FakeSpeech())) {
            JsonNode props = MAPPER.readTree(
                    send(server.getPort(), "GET", "/props", null).text());
            assertThat(props.path("voices").size(), is(2));
            assertThat(props.path("voices").get(1).asText(), is("male"));
        }
        try (OpenAiCompatServer server = server(null)) {
            JsonNode props = MAPPER.readTree(
                    send(server.getPort(), "GET", "/props", null).text());
            assertThat(props.has("voices"), is(false));
        }
    }

    // ----- SpeechApiSupport, without a server -----

    private static SpeechApiSupport.Request parse(String json) throws IOException {
        return SpeechApiSupport.parse(MAPPER.readTree(json));
    }

    @Test
    public void theDefaultsAreAWavFileInTheModelsVoiceAndLanguage() throws IOException {
        SpeechApiSupport.Request request = parse("{\"input\":\"Hi\",\"instructions\":\"cheerful\",\"speed\":1.0}");
        assertThat(request.input(), is("Hi"));
        assertThat(request.voice() == null, is(true));
        assertThat(request.language() == null, is(true));
        assertThat(request.pcm(), is(false));
        assertThat(
                parse("{\"input\":\"Hi\",\"stream_format\":\"audio\",\"speed\":1}")
                        .pcm(),
                is(false));
        assertThat(parse("{\"input\":\"Hi\",\"response_format\":\"wav\"}").pcm(), is(false));
    }

    @Test
    public void theTtsFieldsAreReadAsUpstreamsSchemaReadsThem() throws IOException {
        // upstream's make_tts_schema clamps temperature, top_p and top_k into their range (set_limits)
        // and refuses an n_predict below -1 (set_hard_limits); its seed is a uint32_t, 4294967295 the
        // random seed; and a multipart form sends every field as a string (TODO S9)
        SpeechOptions clamped = SpeechApiSupport.parseTts(MAPPER.readTree(
                        "{\"input\":\"Hi\",\"temperature\":-1,\"top_p\":1.5,\"top_k\":-3,\"n_predict\":-1}"))
                .options();
        assertThat(clamped.getTemperature(), is(0.0f));
        assertThat(clamped.getTopP(), is(1.0f));
        assertThat(clamped.getTopK(), is(0));
        assertThat(clamped.getMaxFrames(), is(-1));
        assertThat(
                SpeechApiSupport.parseTts(MAPPER.readTree("{\"input\":\"Hi\",\"top_p\":-0.5}"))
                        .options()
                        .getTopP(),
                is(0.0f));
        assertThat(
                SpeechApiSupport.parseTts(MAPPER.readTree("{\"input\":\"Hi\",\"seed\":4294967295}"))
                        .options()
                        .getSeed(),
                is(-1));
        SpeechOptions strings = SpeechApiSupport.parseTts(MAPPER.readTree(
                        "{\"input\":\"Hi\",\"top_k\":\"5\",\"n_predict\":\"64\",\"seed\":\"7\",\"flow_steps\":\"4\"}"))
                .options();
        assertThat(strings.getTopK(), is(5));
        assertThat(strings.getMaxFrames(), is(64));
        assertThat(strings.getSeed(), is(7));
        assertThat(strings.getFlowSteps(), is(4));
        assertThrows(
                IllegalArgumentException.class,
                () -> SpeechApiSupport.parseTts(MAPPER.readTree("{\"input\":\"Hi\",\"n_predict\":-2}")));
        assertThrows(
                IllegalArgumentException.class,
                () -> SpeechApiSupport.parseTts(MAPPER.readTree("{\"input\":\"Hi\",\"top_k\":\"5x\"}")));
    }

    @Test
    public void aSpeedThatIsNoNumberIsRefused() {
        assertThrows(IllegalArgumentException.class, () -> parse("{\"input\":\"Hi\",\"speed\":\"fast\"}"));
        assertThrows(IllegalArgumentException.class, () -> parse("{\"input\":7}"));
    }

    @Test
    public void theSampleRateIsReadLittleEndianAndBytesThatAreNoWavAreRefused() {
        assertThat(SpeechApiSupport.sampleRate(wav(24000, new byte[0])), is(24000));
        assertThat(SpeechApiSupport.sampleRate(wav(0x01020304, new byte[0])), is(0x01020304));
        assertThat(SpeechApiSupport.pcm(wav(16000, new byte[] {1, 2, 3})), is(new byte[] {1, 2, 3}));
        assertThrows(IllegalArgumentException.class, () -> SpeechApiSupport.sampleRate(new byte[43]));
        byte[] notRiff = wav(24000, new byte[4]);
        for (int i = 0; i < 4; i++) {
            byte[] broken = notRiff.clone();
            broken[i] = 'x';
            assertThrows(IllegalArgumentException.class, () -> SpeechApiSupport.pcm(broken));
        }
        assertThat(SpeechApiSupport.pcmContentType(48000, 1), is("audio/pcm;rate=48000;encoding=signed-int;bits=16"));
        // b12459: a stereo model's samples are interleaved, and the type says so, as upstream's does
        assertThat(
                SpeechApiSupport.pcmContentType(44100, 2),
                is("audio/pcm;rate=44100;channels=2;encoding=signed-int;bits=16"));
        byte[] stereo = wav(44100, new byte[] {1, 0, 2, 0});
        stereo[22] = 2;
        assertThat(SpeechApiSupport.channels(stereo), is(2));
        assertThat(
                SpeechApiSupport.contentType(stereo, SpeechApiSupport.Format.PCM_FLOAT),
                is("audio/pcm;rate=44100;channels=2;encoding=float;bits=32"));
        assertThat(SpeechApiSupport.pcm(stereo), is(new byte[] {1, 0, 2, 0}));
        byte[] mono = wav(24000, new byte[0]);
        mono[22] = 1;
        assertThat(SpeechApiSupport.channels(mono), is(1));
        assertThat(
                SpeechApiSupport.contentType(mono, SpeechApiSupport.Format.PCM16),
                is("audio/pcm;rate=24000;encoding=signed-int;bits=16"));
        assertThrows(IllegalArgumentException.class, () -> SpeechApiSupport.channels(new byte[10]));
    }
}
