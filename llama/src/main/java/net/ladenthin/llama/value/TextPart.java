// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.value;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import lombok.EqualsAndHashCode;
import lombok.ToString;

/**
 * A part of a text that gets an embedding of its own: one or more ranges of its characters, for
 * {@link net.ladenthin.llama.LlamaModel#embedParts(String, java.util.List)}.
 *
 * <p>A range is {@code [start, end)} in {@code char}s, as {@link String#substring(int, int)} counts them. The
 * ranges of a part may be apart -- a sentence and the title above it -- and may overlap those of another part:
 *
 * <pre>{@code
 * TextPart sentence = TextPart.of(40, 95);
 * TextPart sentenceWithTitle = TextPart.of(0, 12).and(40, 95);
 * }</pre>
 */
@EqualsAndHashCode
@ToString
public final class TextPart {

    private final List<Integer> bounds;

    private TextPart(List<Integer> bounds) {
        this.bounds = bounds;
    }

    /**
     * A part of one range.
     *
     * @param start the first character
     * @param end the character after the last one
     * @return the part
     * @throws IllegalArgumentException when {@code start} is negative or {@code end} is not above it
     */
    public static TextPart of(int start, int end) {
        return new TextPart(Collections.<Integer>emptyList()).and(start, end);
    }

    /**
     * This part and one more range.
     *
     * @param start the first character of the range
     * @param end the character after its last one
     * @return a new part; this one stays as it is
     * @throws IllegalArgumentException when {@code start} is negative or {@code end} is not above it
     */
    public TextPart and(int start, int end) {
        if (start < 0 || end <= start) {
            throw new IllegalArgumentException(
                    "a range needs 0 <= start < end, but it is [" + start + ", " + end + ")");
        }
        List<Integer> more = new ArrayList<>(bounds);
        more.add(start);
        more.add(end);
        return new TextPart(Collections.unmodifiableList(more));
    }

    /**
     * The number of ranges.
     *
     * @return at least 1
     */
    public int getRangeCount() {
        return bounds.size() / 2;
    }

    /**
     * The first character of a range.
     *
     * @param range the range's index, from 0
     * @return its start
     */
    public int getStart(int range) {
        return bounds.get(2 * range);
    }

    /**
     * The character after the last one of a range.
     *
     * @param range the range's index, from 0
     * @return its end
     */
    public int getEnd(int range) {
        return bounds.get(2 * range + 1);
    }
}
