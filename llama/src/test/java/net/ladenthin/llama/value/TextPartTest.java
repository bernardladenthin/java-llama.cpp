// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.value;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.is;
import static org.hamcrest.Matchers.not;
import static org.junit.jupiter.api.Assertions.assertThrows;

import net.ladenthin.llama.ClaudeGenerated;
import org.junit.jupiter.api.Test;

/** Unit tests for {@link TextPart}. */
@ClaudeGenerated(purpose = "Verify TextPart keeps its ranges in order, refuses empty and negative ones and is a value.")
public class TextPartTest {

    @Test
    public void aPartKeepsItsRangesInOrder() {
        TextPart part = TextPart.of(40, 95).and(0, 12);
        assertThat(part.getRangeCount(), is(2));
        assertThat(part.getStart(0), is(40));
        assertThat(part.getEnd(0), is(95));
        assertThat(part.getStart(1), is(0));
        assertThat(part.getEnd(1), is(12));
    }

    @Test
    public void andLeavesThePartAsItIs() {
        TextPart one = TextPart.of(0, 1);
        TextPart two = one.and(3, 4);
        assertThat(one.getRangeCount(), is(1));
        assertThat(two.getRangeCount(), is(2));
    }

    @Test
    public void aRangeNeedsACharacterAndNoNegativeStart() {
        assertThat(
                assertThrows(IllegalArgumentException.class, () -> TextPart.of(3, 3))
                        .getMessage(),
                is("a range needs 0 <= start < end, but it is [3, 3)"));
        assertThrows(IllegalArgumentException.class, () -> TextPart.of(4, 3));
        assertThrows(IllegalArgumentException.class, () -> TextPart.of(-1, 3));
        assertThrows(IllegalArgumentException.class, () -> TextPart.of(0, 1).and(2, 2));
    }

    @Test
    public void partsOfTheSameRangesAreEqual() {
        assertThat(TextPart.of(1, 2).and(3, 4), is(TextPart.of(1, 2).and(3, 4)));
        assertThat(
                TextPart.of(1, 2).and(3, 4).hashCode(),
                is(TextPart.of(1, 2).and(3, 4).hashCode()));
        assertThat(TextPart.of(1, 2), is(not(TextPart.of(1, 3))));
        assertThat(TextPart.of(1, 2).toString(), is("TextPart(bounds=[1, 2])"));
    }
}
