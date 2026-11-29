// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.containsString;
import static org.hamcrest.Matchers.not;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.io.File;
import net.ladenthin.llama.parameters.ModelParameters;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

@ClaudeGenerated(
        purpose = "Pin that a null array handed to a native method of LlamaModel is a NullPointerException: "
                + "decode, handleDetokenize and handleRerank passed it to GetArrayLength, which ended the JVM "
                + "with a SIGSEGV. The model answers afterwards.")
public class NullArrayArgumentIntegrationTest {

    private static LlamaModel model;

    @BeforeAll
    public static void setup() {
        Assumptions.assumeTrue(new File(TestConstants.DRAFT_MODEL_PATH).exists(), "Draft model file not found");
        model = new LlamaModel(new ModelParameters()
                .setCtxSize(256)
                .setModel(TestConstants.DRAFT_MODEL_PATH)
                .setGpuLayers(Integer.getInteger(TestConstants.PROP_TEST_NGL, TestConstants.DEFAULT_TEST_NGL))
                .setFit(false));
    }

    @AfterAll
    public static void tearDown() {
        if (model != null) {
            model.close();
        }
    }

    @Test
    public void aNullTokenArrayIsANullPointerExceptionAndTheModelGoesOn() {
        NullPointerException decode = assertThrows(NullPointerException.class, () -> model.decode((int[]) null));
        assertThat(decode.getMessage(), containsString("tokens"));
        assertThrows(NullPointerException.class, () -> model.handleDetokenize((int[]) null));
        assertThat(model.decode(model.encode("hello")), containsString("hello"));
    }

    @Test
    public void aNullDocumentArrayIsANullPointerExceptionAndTheModelGoesOn() {
        NullPointerException rerank =
                assertThrows(NullPointerException.class, () -> model.handleRerank("query", (String[]) null));
        assertThat(rerank.getMessage(), containsString("documents"));
        assertThat(model.handleDetokenize(model.encode("hello")), not(containsString("error")));
    }
}
