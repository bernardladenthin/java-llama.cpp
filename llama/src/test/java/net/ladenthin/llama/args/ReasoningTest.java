// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.args;

import java.util.Arrays;
import java.util.Collection;

/**
 * The three {@code --reasoning} values, the tokens llama.cpp's parser accepts (it also takes the
 * spellings {@code is_truthy}, {@code is_falsey} and {@code is_autoy} read; these are the documented ones).
 */
public class ReasoningTest extends AbstractCliArgEnumTest<Reasoning> {

    public static Collection<Object[]> data() {
        return Arrays.asList(new Object[][] {
            {Reasoning.ON, "on", 3},
            {Reasoning.OFF, "off", 3},
            {Reasoning.AUTO, "auto", 3},
        });
    }
}
