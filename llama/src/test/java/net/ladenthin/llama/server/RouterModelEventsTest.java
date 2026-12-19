// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.server;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.containsString;
import static org.hamcrest.Matchers.is;
import static org.hamcrest.Matchers.nullValue;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.sun.net.httpserver.HttpServer;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;
import net.ladenthin.llama.ClaudeGenerated;
import net.ladenthin.llama.value.RouterModel;
import net.ladenthin.llama.value.RouterModelEvent;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

/**
 * {@link RouterClient#openModelEvents()} reads {@code GET /models/sse} (TODO AB7): the events of the stream
 * in order, whatever the body's transfer coding, ending at the end of the stream, and ending a {@link
 * RouterModelEvents#next()} that waits when another thread closes the stream.
 */
@ClaudeGenerated(
        purpose = "Model-free verification of the router's /models/sse reader against stub servers: the "
                + "request it sends, the server-sent-events framing (comments, fields, multi-line data, CRLF), "
                + "chunked, length-delimited and close-delimited bodies, the end of the stream, a non-2xx answer "
                + "with its body, a malformed event, and close() from another thread ending a waiting next().")
@Timeout(30)
public class RouterModelEventsTest {

    private static final String LOADING =
            "{\"model\":\"qwen\",\"event\":\"status_change\",\"data\":{\"status\":\"loading\"}}";
    private static final String LOADED =
            "{\"model\":\"qwen\",\"event\":\"status_change\",\"data\":{\"status\":\"loaded\"}}";
    private static final String FINISHED = "{\"model\":\"qwen\",\"event\":\"download_finished\"}";

    private final ExecutorService stubThreads = Executors.newCachedThreadPool();
    private final CountDownLatch release = new CountDownLatch(1);

    @AfterEach
    public void releaseStubs() {
        release.countDown();
        stubThreads.shutdownNow();
    }

    /** A stub that accepts one connection, keeps the request head and writes {@code response}. */
    private final class RawStub implements AutoCloseable {
        final ServerSocket socket;
        final AtomicReference<String> requestHead = new AtomicReference<>("");
        final Future<?> served;

        RawStub(byte[] response, boolean holdOpen) throws IOException {
            socket = new ServerSocket(0, 50, InetAddress.getByName("127.0.0.1"));
            served = stubThreads.submit(() -> {
                try (Socket connection = socket.accept()) {
                    requestHead.set(readHead(connection.getInputStream()));
                    OutputStream out = connection.getOutputStream();
                    out.write(response);
                    out.flush();
                    if (holdOpen) {
                        release.await();
                    }
                }
                return null;
            });
        }

        RouterClient client() {
            return new RouterClient("127.0.0.1", socket.getLocalPort());
        }

        @Override
        public void close() throws IOException {
            socket.close();
        }
    }

    private static String readHead(InputStream in) throws IOException {
        ByteArrayOutputStream head = new ByteArrayOutputStream();
        int matched = 0;
        byte[] end = {'\r', '\n', '\r', '\n'};
        while (matched < end.length) {
            int b = in.read();
            if (b < 0) {
                break;
            }
            head.write(b);
            matched = b == end[matched] ? matched + 1 : (b == '\r' ? 1 : 0);
        }
        return new String(head.toByteArray(), StandardCharsets.ISO_8859_1);
    }

    private static byte[] bytes(String text) {
        return text.getBytes(StandardCharsets.UTF_8);
    }

    private static String event(String json) {
        return "data: " + json + "\n\n";
    }

    @Test
    public void theEventsOfAChunkedStreamComeInOrderAndTheEndIsNull() throws Exception {
        AtomicReference<String> accept = new AtomicReference<>("");
        HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext("/models/sse", exchange -> {
            accept.set(String.valueOf(exchange.getRequestHeaders().getFirst("Accept")));
            exchange.getResponseHeaders().set("Content-Type", "text/event-stream");
            exchange.sendResponseHeaders(200, 0); // chunked
            try (OutputStream out = exchange.getResponseBody()) {
                out.write(bytes(": a comment line\n\n"));
                out.flush();
                out.write(bytes(event(LOADING)));
                out.flush();
                // one event in two data lines, CRLF line ends, a field the reader ignores
                out.write(bytes("event: status\r\nid: 7\r\ndata: {\"model\":\"qwen\",\r\n"));
                out.flush();
                out.write(bytes("data: \"event\":\"status_change\",\"data\":{\"status\":\"loaded\"}}\r\n\r\n"));
                out.write(bytes("data:" + FINISHED + "\n\n"));
            }
        });
        server.start();
        try (RouterModelEvents events =
                new RouterClient("127.0.0.1", server.getAddress().getPort()).openModelEvents()) {
            RouterModelEvent first = events.next();
            assertThat(first.getStatus(), is(RouterModel.Status.LOADING));
            RouterModelEvent second = events.next();
            assertThat(second.getModel(), is("qwen"));
            assertThat(second.getStatus(), is(RouterModel.Status.LOADED));
            RouterModelEvent third = events.next();
            assertThat(third.getEvent(), is(RouterModelEvent.DOWNLOAD_FINISHED));
            assertThat(events.next(), is(nullValue()));
            assertThat(events.next(), is(nullValue()));
        } finally {
            server.stop(0);
        }
        assertThat(accept.get(), is("text/event-stream"));
    }

    @Test
    public void theRequestIsAGetOfModelsSseWithTheKeyAndTheHost() throws Exception {
        byte[] response = bytes("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n");
        try (RawStub stub = new RawStub(response, false);
                RouterModelEvents events =
                        new RouterClient("127.0.0.1", stub.socket.getLocalPort(), "secret").openModelEvents()) {
            assertThat(events.next(), is(nullValue()));
            String head = stub.requestHead.get();
            assertThat(head, containsString("GET /models/sse HTTP/1.1\r\n"));
            assertThat(head, containsString("\r\nHost: 127.0.0.1:" + stub.socket.getLocalPort() + "\r\n"));
            assertThat(head, containsString("\r\nAuthorization: Bearer secret\r\n"));
            assertThat(head, containsString("\r\nAccept: text/event-stream\r\n"));
        }
    }

    @Test
    public void aBodyWithoutLengthOrChunksEndsWhenTheServerCloses() throws Exception {
        byte[] response = bytes("HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n" + event(LOADING) + event(LOADED));
        try (RawStub stub = new RawStub(response, false);
                RouterModelEvents events = stub.client().openModelEvents()) {
            assertThat(events.next().getStatus(), is(RouterModel.Status.LOADING));
            assertThat(events.next().getStatus(), is(RouterModel.Status.LOADED));
            assertThat(events.next(), is(nullValue()));
        }
    }

    @Test
    public void aBodyWithALengthEndsAtItsLengthWithoutWaitingForTheClose() throws Exception {
        String body = event(LOADING);
        byte[] response =
                bytes("HTTP/1.1 200 OK\r\ncontent-length: " + bytes(body).length + "\r\n\r\n" + body + event(LOADED));
        try (RawStub stub = new RawStub(response, true);
                RouterModelEvents events = stub.client().openModelEvents()) {
            assertThat(events.next().getStatus(), is(RouterModel.Status.LOADING));
            assertThat(events.next(), is(nullValue()));
        }
    }

    @Test
    public void chunksWithExtensionsAndTrailersAreDecoded() throws Exception {
        String data = event(LOADED);
        byte[] payload = bytes(data);
        String first = data.substring(0, 10);
        String rest = data.substring(10);
        String response = "HTTP/1.1 200 OK\r\nTransfer-Encoding: Chunked\r\n\r\n"
                + Integer.toHexString(bytes(first).length) + ";name=value\r\n" + first + "\r\n"
                + Integer.toHexString(bytes(rest).length).toUpperCase(java.util.Locale.ROOT) + "\r\n" + rest + "\r\n"
                + "0\r\nX-Trailer: 1\r\n\r\n";
        assertThat(payload.length, is(bytes(first).length + bytes(rest).length));
        try (RawStub stub = new RawStub(bytes(response), true);
                RouterModelEvents events = stub.client().openModelEvents()) {
            assertThat(events.next().getStatus(), is(RouterModel.Status.LOADED));
            assertThat(events.next(), is(nullValue()));
        }
    }

    @Test
    public void aChunkSizeThatIsNoNumberFailsTheRead() throws Exception {
        byte[] response = bytes("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\nabc\r\n");
        try (RawStub stub = new RawStub(response, false);
                RouterModelEvents events = stub.client().openModelEvents()) {
            IOException e = assertThrows(IOException.class, events::next);
            assertThat(e.getMessage(), containsString("zz"));
        }
    }

    @Test
    public void aStreamCutInsideAnEventEndsWithoutThatEvent() throws Exception {
        byte[] response = bytes("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
                + Integer.toHexString(bytes(event(LOADING)).length) + "\r\n" + event(LOADING) + "\r\n"
                + "40\r\ndata: {\"model\":\"qwen\"");
        try (RawStub stub = new RawStub(response, false);
                RouterModelEvents events = stub.client().openModelEvents()) {
            assertThat(events.next().getStatus(), is(RouterModel.Status.LOADING));
            assertThat(events.next(), is(nullValue()));
        }
    }

    @Test
    public void aNonOkAnswerFailsTheOpenWithItsStatusAndBody() throws Exception {
        String body = "{\"error\":{\"code\":401,\"message\":\"Invalid API Key\"}}";
        byte[] response =
                bytes("HTTP/1.1 401 Unauthorized\r\nContent-Length: " + bytes(body).length + "\r\n\r\n" + body);
        try (RawStub stub = new RawStub(response, true)) {
            IOException e = assertThrows(IOException.class, () -> stub.client().openModelEvents());
            assertThat(e.getMessage(), containsString("401"));
            assertThat(e.getMessage(), containsString("Invalid API Key"));
        }
    }

    @Test
    public void anAnswerThatIsNoHttpFailsTheOpen() throws Exception {
        try (RawStub stub = new RawStub(bytes("SSH-2.0-OpenSSH\r\n\r\n"), false)) {
            IOException e = assertThrows(IOException.class, () -> stub.client().openModelEvents());
            assertThat(e.getMessage(), containsString("SSH-2.0-OpenSSH"));
        }
    }

    @Test
    public void aServerThatClosesBeforeItAnswersFailsTheOpen() throws Exception {
        try (RawStub stub = new RawStub(new byte[0], false)) {
            IOException e = assertThrows(IOException.class, () -> stub.client().openModelEvents());
            assertThat(e.getMessage(), containsString("127.0.0.1:" + stub.socket.getLocalPort()));
        }
    }

    @Test
    public void theStreamNamesItsUrlAndWhetherItIsClosed() throws Exception {
        byte[] response = bytes("HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n");
        try (RawStub stub = new RawStub(response, true)) {
            RouterModelEvents events = stub.client().openModelEvents();
            String url = "http://127.0.0.1:" + stub.socket.getLocalPort() + "/models/sse";
            assertThat(events.toString(), is("RouterModelEvents(" + url + ")"));
            events.close();
            assertThat(events.toString(), is("RouterModelEvents(" + url + ", closed)"));
            assertThat(events.next(), is(nullValue()));
        }
    }

    @Test
    public void anEventThatIsNoJsonFailsTheRead() throws Exception {
        byte[] response = bytes("HTTP/1.1 200 OK\r\nConnection: close\r\n\r\ndata: {broken\n\n");
        try (RawStub stub = new RawStub(response, false);
                RouterModelEvents events = stub.client().openModelEvents()) {
            IOException e = assertThrows(IOException.class, events::next);
            assertThat(e.getMessage(), containsString("{broken"));
        }
    }

    @Test
    public void closeFromAnotherThreadEndsANextThatWaits() throws Exception {
        byte[] response = bytes("HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n" + event(LOADING));
        ScheduledExecutorService closer = Executors.newSingleThreadScheduledExecutor();
        try (RawStub stub = new RawStub(response, true)) {
            RouterModelEvents events = stub.client().openModelEvents();
            assertThat(events.next().getStatus(), is(RouterModel.Status.LOADING));
            closer.schedule(
                    () -> {
                        events.close();
                        return null;
                    },
                    300,
                    TimeUnit.MILLISECONDS);
            assertThat(events.next(), is(nullValue())); // waited, the stub sends nothing more
            assertThat(events.next(), is(nullValue()));
            events.close();
        } finally {
            closer.shutdownNow();
        }
    }

    @Test
    public void anIpv6LiteralIsBracketedInTheHostHeader() throws Exception {
        assertThat(RouterModelEvents.hostHeader("::1", 9931), is("[::1]:9931"));
        assertThat(RouterModelEvents.hostHeader("[::1]", 9931), is("[::1]:9931"));
        assertThat(RouterModelEvents.hostHeader("example.org", 80), is("example.org:80"));
        assertThat(RouterModelEvents.socketHost("[::1]"), is("::1"));
        assertThat(RouterModelEvents.socketHost("::1"), is("::1"));
        assertThat(RouterModelEvents.socketHost("example.org"), is("example.org"));
    }
}
