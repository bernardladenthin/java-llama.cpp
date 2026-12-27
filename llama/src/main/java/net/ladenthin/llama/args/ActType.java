// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.args;

/**
 * Data type of the activations, the values a model passes from one operation to the next
 * ({@code --act-type}, llama.cpp b13733).
 *
 * @see net.ladenthin.llama.parameters.ModelParameters#setActType(ActType)
 */
public enum ActType implements CliArg {

    /** 32-bit floats, llama.cpp's own default. */
    F32("f32"),
    /** 16-bit brain floats, where the model and every device it runs on support them, else {@link #F32}. */
    BF16("bf16");

    private final String argValue;

    ActType(String argValue) {
        this.argValue = argValue;
    }

    @Override
    public String getArgValue() {
        return argValue;
    }
}
