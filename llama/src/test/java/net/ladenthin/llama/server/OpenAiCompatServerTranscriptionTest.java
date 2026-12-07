// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.server;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.containsString;
import static org.hamcrest.Matchers.is;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;

import com.fasterxml.jackson.databind.JsonNode;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import net.ladenthin.llama.ClaudeGenerated;
import net.ladenthin.llama.exception.InvalidRequestException;
import org.jspecify.annotations.Nullable;
import org.junit.jupiter.api.Test;

/**
 * {@code POST /v1/audio/transcriptions} of {@link OpenAiCompatServer} (TODO AB8) over a real socket with a fake
 * backend: the clip and the form fields reach {@link OpenAiBackend#transcriptions}, the answer is passed through,
 * and what upstream's route refuses is refused the same way. No native library, no model.
 */
@ClaudeGenerated(
        purpose = "Verify the OpenAI transcription route of OpenAiCompatServer against a fake backend: the clip "
                + "and the fields as upstream passes them (strings), the answer passed through, a stream request "
                + "answered with the backend's events and [DONE], 400 for no file, no multipart body or a refused "
                + "request, 501 without a transcribing backend, "
                + "405 for another method and 401 without the key.")
public class OpenAiCompatServerTranscriptionTest {

    private static final String BOUNDARY = "jllama-form-7f3a";

    /** Records the clip and the fields it was asked with and answers a fixed transcript. */
    static final class Transcriber extends OpenAiCompatServerHttpTest.FakeBackend {
        final List<byte[]> clips = new ArrayList<>();
        final List<String> fields = new ArrayList<>();

        @Override
        public String transcriptions(byte[] audio, JsonNode request) {
            clips.add(audio);
            fields.add(request.toString());
            if ("xx".equals(request.path("language").asText())) {
                throw new InvalidRequestException("unknown language 'xx'");
            }
            return "{\"type\":\"transcript.text.done\",\"text\":\"hello\"}";
        }

        @Override
        public void streamTranscriptions(byte[] audio, JsonNode request, ChunkSink sink) throws IOException {
            clips.add(audio);
            fields.add(request.toString());
            if ("xx".equals(request.path("language").asText())) {
                throw new InvalidRequestException("unknown language 'xx'");
            }
            sink.accept("{\"type\":\"transcript.text.delta\",\"delta\":\"hel\"}");
            sink.accept("{\"type\":\"transcript.text.delta\",\"delta\":\"lo\"}");
            sink.accept("{\"type\":\"transcript.text.done\",\"text\":\"hello\"}");
        }
    }

    private static byte[] form(@Nullable byte[] clip, String... fields) {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        StringBuilder head = new StringBuilder();
        for (int i = 0; i + 1 < fields.length; i += 2) {
            head.append("--")
                    .append(BOUNDARY)
                    .append("\r\nContent-Disposition: form-data; name=\"")
                    .append(fields[i])
                    .append("\"\r\n\r\n")
                    .append(fields[i + 1])
                    .append("\r\n");
        }
        byte[] text = head.toString().getBytes(StandardCharsets.UTF_8);
        out.write(text, 0, text.length);
        if (clip != null) {
            byte[] fileHead = ("--" + BOUNDARY + "\r\nContent-Disposition: form-data; name=\"file\"; "
                            + "filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\n")
                    .getBytes(StandardCharsets.UTF_8);
            out.write(fileHead, 0, fileHead.length);
            out.write(clip, 0, clip.length);
            out.write('\r');
            out.write('\n');
        }
        byte[] end = ("--" + BOUNDARY + "--\r\n").getBytes(StandardCharsets.UTF_8);
        out.write(end, 0, end.length);
        return out.toByteArray();
    }

    private static String[] send(
            int port, String method, String path, @Nullable byte[] body, String contentType, @Nullable String key)
            throws IOException {
        HttpURLConnection conn = (HttpURLConnection) new URL("http://127.0.0.1:" + port + path).openConnection();
        conn.setRequestMethod(method);
        if (key != null) {
            conn.setRequestProperty("Authorization", "Bearer " + key);
        }
        if (body != null) {
            conn.setDoOutput(true);
            conn.setRequestProperty("Content-Type", contentType);
            try (OutputStream os = conn.getOutputStream()) {
                os.write(body);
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
        return new String[] {Integer.toString(code), new String(bytes.toByteArray(), StandardCharsets.UTF_8)};
    }

    private static final String MULTIPART = "multipart/form-data; boundary=" + BOUNDARY;

    private static OpenAiCompatServer server(OpenAiBackend backend) throws IOException {
        return new OpenAiCompatServer(
                        backend,
                        OpenAiServerConfig.builder().host("127.0.0.1").port(0).build())
                .start();
    }

    @Test
    public void theClipAndTheFieldsReachTheBackendAndItsAnswerIsPassedThrough() throws IOException {
        Transcriber backend = new Transcriber();
        byte[] clip = {'R', 'I', 'F', 'F', '\r', '\n', '-', '-', 0, (byte) 0x80, (byte) 0xFF};
        try (OpenAiCompatServer server = server(backend)) {
            for (String path : new String[] {"/v1/audio/transcriptions", "/audio/transcriptions"}) {
                String[] answer = send(
                        server.getPort(),
                        "POST",
                        path,
                        form(clip, "language", "de", "temperature", "0", "model", "whisper-1"),
                        MULTIPART,
                        null);
                assertThat(answer[1], answer[0], is("200"));
                assertThat(answer[1], is("{\"type\":\"transcript.text.done\",\"text\":\"hello\"}"));
            }
        }
        assertThat(backend.clips.size(), is(2));
        assertArrayEquals(clip, backend.clips.get(0));
        assertThat(backend.fields.get(0), is("{\"language\":\"de\",\"temperature\":\"0\",\"model\":\"whisper-1\"}"));
    }

    @Test
    public void whatTheRouteRefusesIsABadRequest() throws IOException {
        Transcriber backend = new Transcriber();
        byte[] clip = {'R', 'I', 'F', 'F'};
        try (OpenAiCompatServer server = server(backend)) {
            int port = server.getPort();
            String[] noFile =
                    send(port, "POST", "/v1/audio/transcriptions", form(null, "language", "de"), MULTIPART, null);
            assertThat(noFile[0], is("400"));
            assertThat(noFile[1], containsString("No input file found for transcription"));
            String[] json = send(
                    port,
                    "POST",
                    "/v1/audio/transcriptions",
                    "{\"file\":\"x\"}".getBytes(StandardCharsets.UTF_8),
                    "application/json",
                    null);
            assertThat(json[0], is("400"));
            assertThat(json[1], containsString("multipart/form-data"));
            String[] refused =
                    send(port, "POST", "/v1/audio/transcriptions", form(clip, "language", "xx"), MULTIPART, null);
            assertThat(refused[0], is("400"));
            assertThat(refused[1], containsString("unknown language 'xx'"));
            assertThat(send(port, "GET", "/v1/audio/transcriptions", null, MULTIPART, null)[0], is("405"));
        }
        assertThat(backend.clips.size(), is(1)); // only the refused language reached the backend
    }

    @Test
    public void aStreamRequestIsAnsweredWithUpstreamsEventsAndDone() throws IOException {
        // TODO AB8: with "stream" true the route sends the backend's events as server-sent events, one data line
        // each, and data: [DONE], as upstream frames the route (it answered 400 before); the request's own error
        // before the first event is a plain 400
        Transcriber backend = new Transcriber();
        byte[] clip = {'R', 'I', 'F', 'F'};
        try (OpenAiCompatServer server = server(backend)) {
            int port = server.getPort();
            String[] stream = send(
                    port,
                    "POST",
                    "/v1/audio/transcriptions",
                    form(clip, "stream", "true", "language", "de"),
                    MULTIPART,
                    null);
            assertThat(stream[1], stream[0], is("200"));
            assertThat(
                    stream[1],
                    is("data: {\"type\":\"transcript.text.delta\",\"delta\":\"hel\"}\n\n"
                            + "data: {\"type\":\"transcript.text.delta\",\"delta\":\"lo\"}\n\n"
                            + "data: {\"type\":\"transcript.text.done\",\"text\":\"hello\"}\n\n"
                            + "data: [DONE]\n\n"));
            String[] refused = send(
                    port,
                    "POST",
                    "/v1/audio/transcriptions",
                    form(clip, "stream", "true", "language", "xx"),
                    MULTIPART,
                    null);
            assertThat(refused[0], is("400"));
            assertThat(refused[1], containsString("unknown language 'xx'"));
            // "false" is a blocking request
            String[] blocking =
                    send(port, "POST", "/v1/audio/transcriptions", form(clip, "stream", "false"), MULTIPART, null);
            assertThat(blocking[0], is("200"));
            assertThat(blocking[1], is("{\"type\":\"transcript.text.done\",\"text\":\"hello\"}"));
        }
        assertArrayEquals(clip, backend.clips.get(0));
        assertThat(backend.fields.get(0), is("{\"stream\":\"true\",\"language\":\"de\"}"));
        try (OpenAiCompatServer server = server(new OpenAiCompatServerHttpTest.FakeBackend())) {
            String[] answer = send(
                    server.getPort(),
                    "POST",
                    "/v1/audio/transcriptions",
                    form(clip, "stream", "true"),
                    MULTIPART,
                    null);
            assertThat(answer[0], is("501"));
            assertThat(answer[1], containsString("transcription"));
        }
    }

    @Test
    public void aBackendThatCannotTranscribeIsNotImplemented() throws IOException {
        try (OpenAiCompatServer server = server(new OpenAiCompatServerHttpTest.FakeBackend())) {
            String[] answer = send(
                    server.getPort(),
                    "POST",
                    "/v1/audio/transcriptions",
                    form(new byte[] {'R', 'I', 'F', 'F'}),
                    MULTIPART,
                    null);
            assertThat(answer[0], is("501"));
            assertThat(answer[1], containsString("transcription"));
        }
    }

    @Test
    public void aServerWithAKeyRefusesATranscriptionWithoutIt() throws IOException {
        Transcriber backend = new Transcriber();
        try (OpenAiCompatServer server = new OpenAiCompatServer(
                        backend,
                        OpenAiServerConfig.builder()
                                .host("127.0.0.1")
                                .port(0)
                                .apiKey("k")
                                .build())
                .start()) {
            byte[] body = form(new byte[] {'R', 'I', 'F', 'F'});
            assertThat(send(server.getPort(), "POST", "/v1/audio/transcriptions", body, MULTIPART, null)[0], is("401"));
            assertThat(send(server.getPort(), "POST", "/v1/audio/transcriptions", body, MULTIPART, "k")[0], is("200"));
        }
        assertThat(backend.clips.size(), is(1));
    }
}
