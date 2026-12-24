// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.json;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Collection;
import java.util.List;
import net.ladenthin.llama.value.TextPart;

/**
 * Pure JSON transforms for the OpenAI-compatible embeddings wire format used by the typed
 * batch-embedding API ({@code net.ladenthin.llama.LlamaModel#embed(java.util.Collection)}).
 *
 * <p>All methods are stateless and have zero dependency on JNI, native libraries, or llama
 * model state — they can be tested with JSON string literals alone (see
 * {@code EmbeddingResponseParserTest}).
 *
 * <p>The native OAI embeddings response has the shape:
 * <pre>{@code
 * {
 *   "object": "list",
 *   "data": [
 *     {"object": "embedding", "embedding": [0.1, 0.2, ...], "index": 0},
 *     {"object": "embedding", "embedding": [0.3, 0.4, ...], "index": 1}
 *   ]
 * }
 * }</pre>
 */
public class EmbeddingResponseParser {

    /** Creates a new {@link EmbeddingResponseParser}. */
    public EmbeddingResponseParser() {}

    /** Shared Jackson mapper; thread-safe and reused across all instances. */
    public static final ObjectMapper OBJECT_MAPPER = new ObjectMapper();

    /**
     * Parse the embedding vectors from a raw OAI-format JSON response string. Delegates to
     * {@link #parse(JsonNode)} after a single {@code readTree} call.
     *
     * @param json raw OAI embeddings response JSON
     * @return one float vector per input, ordered by the response's {@code index} field;
     *         empty list on parse failure
     */
    public List<float[]> parse(String json) {
        try {
            return parse(OBJECT_MAPPER.readTree(json));
        } catch (IOException e) {
            return new ArrayList<>();
        }
    }

    /**
     * Parse the embedding vectors from a pre-parsed OAI-format response node. Entries are
     * ordered by their {@code "index"} field (falling back to array position when absent), so
     * the result lines up with the request's input order. Entries whose {@code "embedding"}
     * is not a numeric array are skipped.
     *
     * @param node pre-parsed OAI embeddings response
     * @return one float vector per parsed entry, ordered by index; empty list when
     *         {@code "data"} is absent or not an array
     */
    public List<float[]> parse(JsonNode node) {
        List<IndexedVector> vectors = new ArrayList<IndexedVector>();
        JsonNode data = node.path("data");
        if (!data.isArray()) {
            return new ArrayList<float[]>();
        }
        int position = 0;
        for (JsonNode entry : data) {
            JsonNode embedding = entry.path("embedding");
            if (!embedding.isArray()) {
                position++;
                continue;
            }
            vectors.add(new IndexedVector(entry.path("index").asInt(position), toVector(embedding)));
            position++;
        }
        // Stable sort by the response's index field so the vectors line up with the
        // request's input order even if the native side reordered completions.
        vectors.sort((a, b) -> Integer.compare(a.index, b.index));
        List<float[]> ordered = new ArrayList<float[]>(vectors.size());
        for (IndexedVector entry : vectors) {
            ordered.add(entry.vector);
        }
        return ordered;
    }

    /** One parsed embedding paired with the response's {@code index} field for reordering. */
    private static final class IndexedVector {
        final int index;
        final float[] vector;

        IndexedVector(int index, float[] vector) {
            this.index = index;
            this.vector = vector;
        }
    }

    /**
     * Build the OAI batch-embedding request body {@code {"input": [prompt, ...]}} for
     * the native embeddings endpoint.
     *
     * @param prompts the strings to embed, in order; must not be empty
     * @return the request JSON string
     */
    public String toBatchRequestJson(Collection<String> prompts) {
        ObjectNode root = OBJECT_MAPPER.createObjectNode();
        ArrayNode input = root.putArray("input");
        for (String prompt : prompts) {
            input.add(prompt);
        }
        return root.toString();
    }

    /**
     * The ranges one request may hold: llama.cpp cuts the text at every bound and takes 64 pieces, and
     * {@code n} ranges have at most {@code 2n} bounds, so {@code 2n - 1} pieces.
     */
    static final int RANGES_PER_PASS = 32;

    /**
     * Splits the parts of {@code net.ladenthin.llama.LlamaModel#embedParts(String, java.util.List)} into the lists
     * one request each takes, in order. A part of more ranges than that goes alone.
     *
     * @param parts the parts
     * @return the lists; empty for no parts
     */
    public List<List<TextPart>> passesOf(Iterable<TextPart> parts) {
        List<List<TextPart>> passes = new ArrayList<List<TextPart>>();
        List<TextPart> pass = new ArrayList<TextPart>();
        int ranges = 0;
        for (TextPart part : parts) {
            if (ranges + part.getRangeCount() > RANGES_PER_PASS && !pass.isEmpty()) {
                passes.add(pass);
                pass = new ArrayList<TextPart>();
                ranges = 0;
            }
            pass.add(part);
            ranges += part.getRangeCount();
        }
        if (!pass.isEmpty()) {
            passes.add(pass);
        }
        return passes;
    }

    /**
     * Build the request of {@code net.ladenthin.llama.LlamaModel#embedParts(String, java.util.List)}:
     * {@code {"content": text, "pool_groups": [...], "pool_unit": "byte"}}, the character ranges of the parts
     * turned into byte ranges of the text's UTF-8. A bound between the two halves of a surrogate pair takes the
     * whole character into the range.
     *
     * @param text the text
     * @param parts its parts; must not be empty
     * @return the request JSON string
     * @throws IllegalArgumentException when a range ends after the text
     */
    public String toPartsRequestJson(String text, Iterable<TextPart> parts) {
        int length = text.length();
        int[] byteOffsets = utf8Offsets(text);
        ObjectNode root = OBJECT_MAPPER.createObjectNode();
        root.put("content", text);
        ArrayNode groups = root.putArray("pool_groups");
        for (TextPart part : parts) {
            ArrayNode group = groups.addArray();
            for (int range = 0; range < part.getRangeCount(); range++) {
                int start = part.getStart(range);
                int end = part.getEnd(range);
                if (end > length) {
                    throw new IllegalArgumentException("the range [" + start + ", " + end
                            + ") ends after the text, which has " + length + " characters");
                }
                group.addArray().add(byteOffsets[start]).add(byteOffsets[splitsAPair(text, end) ? end + 1 : end]);
            }
        }
        root.put("pool_unit", "byte");
        return root.toString();
    }

    /**
     * Parse the rows of a request {@link #toPartsRequestJson(String, Iterable)} built: the raw (not OpenAI) response,
     * {@code [{"index": 0, "embedding": [[...], ...]}]}.
     *
     * @param json the response JSON
     * @return one vector per part, in order; empty when the response has another shape
     */
    public List<float[]> parseParts(String json) {
        List<float[]> vectors = new ArrayList<float[]>();
        try {
            for (JsonNode row : OBJECT_MAPPER.readTree(json).path(0).path("embedding")) {
                vectors.add(toVector(row));
            }
        } catch (IOException e) {
            return new ArrayList<float[]>();
        }
        return vectors;
    }

    private static float[] toVector(JsonNode numbers) {
        float[] vector = new float[numbers.size()];
        for (int i = 0; i < vector.length; i++) {
            vector[i] = (float) numbers.get(i).asDouble(0.0);
        }
        return vector;
    }

    private static boolean splitsAPair(String text, int index) {
        return index < text.length()
                && Character.isLowSurrogate(text.charAt(index))
                && Character.isHighSurrogate(text.charAt(index - 1));
    }

    /**
     * The byte offset in the text's UTF-8 of every character and of its end; the second half of a surrogate pair
     * has the offset of the first. An unpaired surrogate is the one byte {@code '?'} that Java's encoder writes.
     */
    private static int[] utf8Offsets(String text) {
        int length = text.length();
        int[] offsets = new int[length + 1];
        int bytes = 0;
        int i = 0;
        while (i < length) {
            offsets[i] = bytes;
            int codePoint = text.codePointAt(i);
            if (Character.charCount(codePoint) == 2) {
                offsets[i + 1] = bytes;
                bytes += 4;
                i += 2;
            } else {
                bytes += utf8Length(codePoint);
                i++;
            }
        }
        offsets[length] = bytes;
        return offsets;
    }

    /** The UTF-8 length of a code point of one char; an unpaired surrogate becomes {@code '?'}. */
    private static int utf8Length(int codePoint) {
        if (codePoint < 0x80 || Character.isSurrogate((char) codePoint)) {
            return 1;
        }
        return codePoint < 0x800 ? 2 : 3;
    }
}
