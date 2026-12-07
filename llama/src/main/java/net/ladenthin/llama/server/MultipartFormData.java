// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.server;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import org.jspecify.annotations.Nullable;

/**
 * A {@code multipart/form-data} body (RFC 7578), read the way llama.cpp's server reads one for a route
 * ({@code server_http_context::post} in {@code tools/server/server-http.cpp}): the text fields become a JSON object
 * of strings, a field given more than once an array of them, and the parts with a file name are files.
 *
 * <p>Pure: no I/O, no model. Every malformed body is refused with an {@link IllegalArgumentException} naming what is
 * wrong, which the server answers {@code 400}.
 */
final class MultipartFormData {

    private static final ObjectMapper MAPPER = new ObjectMapper();
    private static final byte[] CRLF = {'\r', '\n'};
    private static final byte[] HEAD_END = {'\r', '\n', '\r', '\n'};
    private static final String MEDIA_TYPE = "multipart/form-data";

    /** The longest boundary RFC 2046 (section 5.1.1) allows. */
    static final int MAX_BOUNDARY_LENGTH = 70;

    /** One uploaded file: its bytes, and the name and type the client gave it. */
    static final class FilePart {
        private final byte[] data;
        private final String filename;
        private final @Nullable String contentType;

        FilePart(byte[] data, String filename, @Nullable String contentType) {
            this.data = data;
            this.filename = filename;
            this.contentType = contentType;
        }

        /** The file's bytes, as the client sent them. */
        byte[] data() {
            return data.clone();
        }

        /** The file name of its Content-Disposition. */
        String filename() {
            return filename;
        }

        /** Its Content-Type, {@code null} when the part names none. */
        @Nullable
        String contentType() {
            return contentType;
        }
    }

    private final ObjectNode fields;
    private final Map<String, FilePart> files;

    private MultipartFormData(ObjectNode fields, Map<String, FilePart> files) {
        this.fields = fields;
        this.files = files;
    }

    /**
     * The text fields, a JSON object of strings; a field given more than once is an array of them.
     *
     * @return a copy of the fields
     */
    ObjectNode fields() {
        return fields.deepCopy();
    }

    /**
     * The file uploaded under {@code name}; of several, the last.
     *
     * @param name the field name
     * @return the file, or {@code null} when the form has none under that name
     */
    @Nullable
    FilePart file(String name) {
        return files.get(name);
    }

    /**
     * Reads a body.
     *
     * @param body the request body
     * @param contentType the request's Content-Type, which names the boundary
     * @return the form
     * @throws IllegalArgumentException if the request is no multipart form, or the body is malformed
     */
    static MultipartFormData parse(byte[] body, @Nullable String contentType) {
        if (contentType == null || !contentType.trim().toLowerCase(Locale.ROOT).startsWith(MEDIA_TYPE)) {
            throw new IllegalArgumentException("the request body must be " + MEDIA_TYPE + ", not " + contentType);
        }
        String boundary = parameter(contentType, "boundary");
        if (boundary == null || boundary.isEmpty()) {
            throw new IllegalArgumentException("the " + MEDIA_TYPE + " content type names no boundary: " + contentType);
        }
        // RFC 2046 allows 70 characters, and the delimiter search costs the boundary's length at every byte of
        // the body: a boundary of 300,000 characters over 16 MiB kept a thread busy for minutes (cpp-httplib
        // refuses a longer one for the same reason)
        int boundaryLength = boundary.length();
        if (boundaryLength > MAX_BOUNDARY_LENGTH) {
            throw new IllegalArgumentException("the boundary of a " + MEDIA_TYPE + " body has at most "
                    + MAX_BOUNDARY_LENGTH + " characters, not " + boundaryLength);
        }
        byte[] delimiter = ("--" + boundary).getBytes(StandardCharsets.ISO_8859_1);
        int start = indexOf(body, delimiter, 0);
        if (start < 0 || (start > 0 && !endsWithCrlf(body, start))) {
            throw new IllegalArgumentException("the body holds no part delimited by --" + boundary);
        }
        byte[] next = concat(CRLF, delimiter);
        ObjectNode fields = MAPPER.createObjectNode();
        Map<String, FilePart> files = new LinkedHashMap<>();
        int position = start + delimiter.length;
        while (true) {
            if (startsWith(body, position, new byte[] {'-', '-'})) {
                return new MultipartFormData(fields, files); // the closing delimiter; an epilogue may follow
            }
            if (!startsWith(body, position, CRLF)) {
                throw new IllegalArgumentException("the delimiter --" + boundary + " at byte "
                        + (position - delimiter.length) + " of the body is not followed by a line break");
            }
            int partStart = position + CRLF.length;
            int partEnd = indexOf(body, next, partStart);
            if (partEnd < 0) {
                throw new IllegalArgumentException("the body ends without the closing delimiter --" + boundary + "--");
            }
            readPart(Arrays.copyOfRange(body, partStart, partEnd), partStart, fields, files);
            position = partEnd + next.length;
        }
    }

    private static void readPart(byte[] part, int offset, ObjectNode fields, Map<String, FilePart> files) {
        int headEnd = part.length >= 2 && part[0] == '\r' && part[1] == '\n' ? 0 : indexOf(part, HEAD_END, 0);
        if (headEnd < 0) {
            throw new IllegalArgumentException(
                    "the part at byte " + offset + " of the body has no blank line after its headers");
        }
        String head = new String(part, 0, headEnd, StandardCharsets.UTF_8);
        byte[] content = Arrays.copyOfRange(part, headEnd == 0 ? 2 : headEnd + HEAD_END.length, part.length);
        String disposition = null;
        String type = null;
        for (String line : head.split("\r\n", -1)) {
            int colon = line.indexOf(':');
            if (colon <= 0) {
                continue;
            }
            String header = line.substring(0, colon).trim().toLowerCase(Locale.ROOT);
            String value = line.substring(colon + 1).trim();
            if ("content-disposition".equals(header)) {
                disposition = value;
            } else if ("content-type".equals(header)) {
                type = value;
            }
        }
        String name = disposition == null ? null : parameter(disposition, "name");
        if (disposition == null || name == null) {
            throw new IllegalArgumentException(
                    "the part at byte " + offset + " of the body has no Content-Disposition with a name: " + head);
        }
        String filename = parameter(disposition, "filename");
        if (filename != null) {
            files.put(name, new FilePart(content, filename, type));
            return;
        }
        String text = new String(content, StandardCharsets.UTF_8);
        JsonNode existing = fields.get(name);
        if (existing == null) {
            fields.put(name, text);
        } else if (existing.isArray()) {
            ((ArrayNode) existing).add(text);
        } else {
            ArrayNode values = fields.putArray(name);
            values.add(existing.asText());
            values.add(text);
        }
    }

    /**
     * The value of {@code name} among the {@code ;}-separated parameters of a header value, unquoted; {@code null}
     * when the value has no such parameter.
     */
    static @Nullable String parameter(String headerValue, String name) {
        final int length = headerValue.length();
        int i = headerValue.indexOf(';');
        while (i >= 0 && i < length) {
            int keyStart = i + 1;
            int equals = headerValue.indexOf('=', keyStart);
            if (equals < 0) {
                return null;
            }
            String key = headerValue.substring(keyStart, equals).trim();
            int valueStart = equals + 1;
            while (valueStart < length && headerValue.charAt(valueStart) == ' ') {
                valueStart++;
            }
            String value;
            int end;
            if (valueStart < length && headerValue.charAt(valueStart) == '"') {
                StringBuilder quoted = new StringBuilder();
                int j = valueStart + 1;
                while (j < length && headerValue.charAt(j) != '"') {
                    char c = headerValue.charAt(j);
                    if (c == '\\' && j + 1 < length) {
                        j++;
                        c = headerValue.charAt(j);
                    }
                    quoted.append(c);
                    j++;
                }
                value = quoted.toString();
                end = headerValue.indexOf(';', j);
            } else {
                end = headerValue.indexOf(';', valueStart);
                value = headerValue
                        .substring(valueStart, end < 0 ? length : end)
                        .trim();
            }
            if (key.equalsIgnoreCase(name)) {
                return value;
            }
            i = end;
        }
        return null;
    }

    @Override
    public String toString() {
        List<String> names = new ArrayList<>();
        fields.fieldNames().forEachRemaining(names::add);
        return "MultipartFormData(fields=" + names + ", files=" + files.keySet() + ")";
    }

    private static boolean endsWithCrlf(byte[] bytes, int end) {
        return end >= 2 && bytes[end - 2] == '\r' && bytes[end - 1] == '\n';
    }

    private static boolean startsWith(byte[] bytes, int offset, byte[] prefix) {
        if (offset + prefix.length > bytes.length) {
            return false;
        }
        for (int i = 0; i < prefix.length; i++) {
            if (bytes[offset + i] != prefix[i]) {
                return false;
            }
        }
        return true;
    }

    private static int indexOf(byte[] bytes, byte[] needle, int from) {
        for (int i = Math.max(from, 0); i + needle.length <= bytes.length; i++) {
            if (startsWith(bytes, i, needle)) {
                return i;
            }
        }
        return -1;
    }

    private static byte[] concat(byte[] a, byte[] b) {
        byte[] out = Arrays.copyOf(a, a.length + b.length);
        System.arraycopy(b, 0, out, a.length, b.length);
        return out;
    }
}
