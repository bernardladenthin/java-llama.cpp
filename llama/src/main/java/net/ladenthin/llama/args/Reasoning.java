// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.args;

/**
 * Whether the chat uses reasoning (thinking), for {@code --reasoning}: {@link #ON} and {@link #OFF} also
 * set the chat template's {@code enable_thinking}, {@link #AUTO} -- llama.cpp's default -- detects it
 * from the template. See {@link net.ladenthin.llama.parameters.ModelParameters#setReasoning(Reasoning)}.
 */
public enum Reasoning implements CliArg {

    /** Think: the template is rendered with {@code enable_thinking} true. */
    ON("on"),
    /** Do not think: the template is rendered with {@code enable_thinking} false. */
    OFF("off"),
    /** Detect from the chat template, llama.cpp's default. */
    AUTO("auto");

    private final String argValue;

    Reasoning(String argValue) {
        this.argValue = argValue;
    }

    @Override
    public String getArgValue() {
        return argValue;
    }
}
