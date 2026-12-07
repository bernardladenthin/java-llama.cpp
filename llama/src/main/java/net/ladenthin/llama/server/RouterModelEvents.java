// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.server;

import java.io.BufferedInputStream;
import java.io.BufferedReader;
import java.io.ByteArrayOutputStream;
import java.io.Closeable;
import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.Locale;
import net.ladenthin.llama.json.RouterModelEventParser;
import net.ladenthin.llama.value.RouterModelEvent;
import org.jspecify.annotations.Nullable;

/**
 * The {@code GET /models/sse} stream of a llama.cpp server, opened by {@link RouterClient#openModelEvents()}:
 * the events of its models one at a time, as {@link RouterModelEvent}s.
 *
 * <pre>{@code
 * try (RouterModelEvents events = client.openModelEvents()) {
 *     RouterModelEvent event;
 *     while ((event = events.next()) != null) {
 *         System.out.println(event);
 *     }
 * }
 * }</pre>
 *
 * <p>{@link #next()} waits for the next event as long as it takes; the server sends one only when something
 * happens. {@link #close()} may be called from any thread and ends a {@code next()} that waits, which then
 * returns {@code null}. The stream is read over a socket of its own rather than {@link
 * java.net.HttpURLConnection}, whose {@code disconnect()} does not reliably end a read in progress on another
 * thread; it therefore speaks plain HTTP/1.1 to the server directly and goes through no HTTP proxy.
 *
 * <p>A stream that ends in the middle of an event ends without it, as the server-sent-events format
 * prescribes. Not thread-safe for concurrent {@code next()} calls; {@code close()} is.
 */
public final class RouterModelEvents implements Closeable {

    private static final RouterModelEventParser PARSER = new RouterModelEventParser();

    /** The path of the event stream. */
    static final String PATH = "/models/sse";

    /** The most bytes of an error body a failed open puts into its message. */
    private static final int ERROR_BODY_LIMIT = 64 * 1024;

    private final Socket socket;
    private final BufferedReader lines;
    private final String target;
    private volatile boolean closed;

    private RouterModelEvents(Socket socket, InputStream body, String target) {
        this.socket = socket;
        this.target = target;
        this.lines = new BufferedReader(new InputStreamReader(body, StandardCharsets.UTF_8));
    }

    /**
     * Connects to the server and sends the request; returns once the server answered 2xx.
     *
     * @param host the server's host name or address, an IPv6 literal with or without brackets
     * @param port the server's port
     * @param apiKey sent as {@code Authorization: Bearer <key>}; {@code null} sends none
     * @param timeoutMillis the connect timeout, and how long to wait for the answer's head
     * @return the open stream
     * @throws IOException if the connection fails or the server answers anything but 2xx, whose status and
     *     body the message names
     */
    static RouterModelEvents open(String host, int port, @Nullable String apiKey, int timeoutMillis)
            throws IOException {
        Socket socket = new Socket();
        try {
            socket.connect(new InetSocketAddress(socketHost(host), port), timeoutMillis);
            socket.setSoTimeout(timeoutMillis);
            StringBuilder request = new StringBuilder();
            request.append("GET ").append(PATH).append(" HTTP/1.1\r\n");
            request.append("Host: ").append(hostHeader(host, port)).append("\r\n");
            request.append("Accept: text/event-stream\r\n");
            request.append("Cache-Control: no-cache\r\n");
            request.append("Connection: close\r\n");
            if (apiKey != null) {
                request.append("Authorization: Bearer ").append(apiKey).append("\r\n");
            }
            request.append("\r\n");
            OutputStream out = socket.getOutputStream();
            out.write(request.toString().getBytes(StandardCharsets.UTF_8));
            out.flush();
            InputStream in = new BufferedInputStream(socket.getInputStream());
            String statusLine = readHeadLine(in);
            if (statusLine == null) {
                throw new EOFException("Router GET " + PATH + " at " + hostHeader(host, port)
                        + " closed the connection without an answer");
            }
            int code = statusCode(statusLine);
            boolean chunked = false;
            long length = -1;
            String header;
            while ((header = readHeadLine(in)) != null && !header.isEmpty()) {
                int colon = header.indexOf(':');
                if (colon <= 0) {
                    continue;
                }
                String name = header.substring(0, colon).trim().toLowerCase(Locale.ROOT);
                String value = header.substring(colon + 1).trim();
                if ("transfer-encoding".equals(name)) {
                    chunked = value.toLowerCase(Locale.ROOT).contains("chunked");
                } else if ("content-length".equals(name)) {
                    length = parseLength(value);
                }
            }
            InputStream body = in;
            if (chunked) {
                body = new ChunkedBody(in);
            } else if (length >= 0) {
                body = new LengthBody(in, length);
            }
            if (code < 200 || code >= 300) {
                throw new IOException(
                        "Router GET " + PATH + " answered HTTP " + code + ": " + readLimited(body, ERROR_BODY_LIMIT));
            }
            socket.setSoTimeout(0); // the next event comes when something happens
            return new RouterModelEvents(socket, body, "http://" + hostHeader(host, port) + PATH);
        } catch (IOException | RuntimeException e) {
            closeQuietly(socket);
            throw e;
        }
    }

    /**
     * The next event of the stream; waits until the server sends one.
     *
     * @return the event; {@code null} once the stream ended or was closed
     * @throws IOException if reading fails, or an event is no JSON object naming its model and event (the
     *     message names the text)
     */
    public @Nullable RouterModelEvent next() throws IOException {
        if (closed) {
            return null;
        }
        StringBuilder data = null;
        try {
            String line;
            while ((line = lines.readLine()) != null) {
                if (line.isEmpty()) {
                    if (data != null) {
                        return PARSER.parse(data.toString());
                    }
                    continue;
                }
                if (line.startsWith(":")) {
                    continue; // a comment
                }
                int colon = line.indexOf(':');
                String field = colon < 0 ? line : line.substring(0, colon);
                if (!"data".equals(field)) {
                    continue; // event, id, retry: the server's payload names its event itself
                }
                String value = colon < 0 ? "" : line.substring(colon + 1);
                if (value.startsWith(" ")) {
                    value = value.substring(1);
                }
                if (data == null) {
                    data = new StringBuilder(value);
                } else {
                    data.append('\n').append(value);
                }
            }
            return null; // the end of the stream; an event it cut off is dropped
        } catch (IOException e) {
            if (closed) {
                return null;
            }
            throw e;
        }
    }

    /** Ends the stream; a {@link #next()} that waits on another thread returns {@code null}. */
    @Override
    public void close() {
        closed = true;
        closeQuietly(socket);
    }

    @Override
    public String toString() {
        return "RouterModelEvents(" + target + (closed ? ", closed)" : ")");
    }

    /**
     * {@code host} as the {@code Host} header names it: an IPv6 literal in brackets.
     *
     * @param host the configured host
     * @param port the port
     * @return {@code host:port}
     */
    static String hostHeader(String host, int port) {
        String bare = socketHost(host);
        return (bare.indexOf(':') >= 0 ? "[" + bare + "]" : bare) + ":" + port;
    }

    /**
     * {@code host} as a socket address takes it: an IPv6 literal without brackets.
     *
     * @param host the configured host
     * @return the host without brackets
     */
    static String socketHost(String host) {
        return host.startsWith("[") && host.endsWith("]") ? host.substring(1, host.length() - 1) : host;
    }

    private static int statusCode(String statusLine) throws IOException {
        String[] parts = statusLine.split(" ", 3);
        if (parts.length < 2 || !parts[0].startsWith("HTTP/")) {
            throw new IOException("Router GET " + PATH + " answered no HTTP: " + statusLine);
        }
        try {
            return Integer.parseInt(parts[1]);
        } catch (NumberFormatException e) {
            throw new IOException("Router GET " + PATH + " answered no HTTP: " + statusLine, e);
        }
    }

    private static long parseLength(String value) throws IOException {
        try {
            long length = Long.parseLong(value);
            if (length < 0) {
                throw new IOException("Router GET " + PATH + " answered a negative Content-Length: " + value);
            }
            return length;
        } catch (NumberFormatException e) {
            throw new IOException("Router GET " + PATH + " answered a Content-Length that is no number: " + value, e);
        }
    }

    /**
     * One line of the answer's head, without its CRLF (or LF), read byte by byte so the body stays in the
     * stream; {@code null} at the end of the stream before any byte.
     */
    private static @Nullable String readHeadLine(InputStream in) throws IOException {
        ByteArrayOutputStream line = new ByteArrayOutputStream();
        int b;
        while ((b = in.read()) >= 0) {
            if (b == '\n') {
                byte[] bytes = line.toByteArray();
                int end = bytes.length > 0 && bytes[bytes.length - 1] == '\r' ? bytes.length - 1 : bytes.length;
                return new String(bytes, 0, end, StandardCharsets.ISO_8859_1);
            }
            line.write(b);
        }
        return line.size() == 0 ? null : new String(line.toByteArray(), StandardCharsets.ISO_8859_1);
    }

    private static String readLimited(InputStream body, int limit) throws IOException {
        ByteArrayOutputStream buffer = new ByteArrayOutputStream();
        byte[] chunk = new byte[4096];
        int read;
        while (buffer.size() < limit
                && (read = body.read(chunk, 0, Math.min(chunk.length, limit - buffer.size()))) >= 0) {
            buffer.write(chunk, 0, read);
        }
        return new String(buffer.toByteArray(), StandardCharsets.UTF_8);
    }

    private static void closeQuietly(Closeable closeable) {
        try {
            closeable.close();
        } catch (IOException ignored) {
            // the socket is gone either way
        }
    }

    /** A body of {@code Content-Length} bytes: ends there, without waiting for the server to close. */
    private static final class LengthBody extends InputStream {
        private final InputStream in;
        private long remaining;

        LengthBody(InputStream in, long length) {
            this.in = in;
            this.remaining = length;
        }

        @Override
        public int read() throws IOException {
            if (remaining <= 0) {
                return -1;
            }
            int b = in.read();
            if (b >= 0) {
                remaining--;
            }
            return b;
        }

        @Override
        public int read(byte[] buffer, int offset, int length) throws IOException {
            if (remaining <= 0) {
                return -1;
            }
            int read = in.read(buffer, offset, (int) Math.min(length, remaining));
            if (read > 0) {
                remaining -= read;
            }
            return read;
        }
    }

    /**
     * A body in chunked transfer coding (RFC 9112, 7.1): each chunk a hexadecimal size, optional extensions
     * after {@code ;}, then its bytes and CRLF; a chunk of size 0 and the trailers end it. A connection that
     * ends before that ends the body.
     */
    private static final class ChunkedBody extends InputStream {
        private final InputStream in;
        private long remaining;
        private boolean ended;

        ChunkedBody(InputStream in) {
            this.in = in;
        }

        /** Whether bytes of a chunk are left; reads the next chunk's head when none are. */
        private boolean hasChunkBytes() throws IOException {
            if (ended) {
                return false;
            }
            if (remaining > 0) {
                return true;
            }
            String size = readHeadLine(in);
            if (size == null) {
                ended = true;
                return false;
            }
            int extensions = size.indexOf(';');
            String digits = (extensions >= 0 ? size.substring(0, extensions) : size).trim();
            try {
                remaining = Long.parseLong(digits, 16);
            } catch (NumberFormatException e) {
                throw new IOException("Router GET " + PATH + " sent a chunk size that is no number: " + size, e);
            }
            if (remaining < 0) {
                throw new IOException("Router GET " + PATH + " sent a negative chunk size: " + size);
            }
            if (remaining == 0) {
                String trailer;
                while ((trailer = readHeadLine(in)) != null && !trailer.isEmpty()) {
                    // trailers carry nothing the stream needs
                }
                ended = true;
                return false;
            }
            return true;
        }

        private void chunkRead(int read) throws IOException {
            if (read < 0) {
                ended = true; // the connection ended inside a chunk
                return;
            }
            remaining -= read;
            if (remaining == 0) {
                readHeadLine(in); // the CRLF after the chunk's bytes
            }
        }

        @Override
        public int read() throws IOException {
            if (!hasChunkBytes()) {
                return -1;
            }
            int b = in.read();
            chunkRead(b < 0 ? -1 : 1);
            return b;
        }

        @Override
        public int read(byte[] buffer, int offset, int length) throws IOException {
            if (length == 0) {
                return 0;
            }
            if (!hasChunkBytes()) {
                return -1;
            }
            int read = in.read(buffer, offset, (int) Math.min(length, remaining));
            chunkRead(read);
            return read;
        }
    }
}
