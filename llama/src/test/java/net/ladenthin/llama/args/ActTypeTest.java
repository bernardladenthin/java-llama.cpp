// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.args;

import java.util.Arrays;
import java.util.Collection;

public class ActTypeTest extends AbstractCliArgEnumTest<ActType> {

    public static Collection<Object[]> data() {
        return Arrays.asList(new Object[][] {
            {ActType.F32, "f32", 2},
            {ActType.BF16, "bf16", 2},
        });
    }
}
