// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.io.File;
import java.util.Collections;
import net.ladenthin.llama.parameters.InferenceParameters;
import net.ladenthin.llama.parameters.ModelParameters;
import net.ladenthin.llama.value.Pair;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

/**
 * Releasing a task of a model that was closed meanwhile: the task went with the model, so there is
 * nothing to release. It threw "Model is not loaded" on every call, so {@link LlamaIterator#cancel()}
 * and {@link LlamaIterator#close()} were not idempotent, and a streaming call whose sink failed lost
 * the sink's exception to the release in its {@code finally}.
 */
class ClosedModelTaskReleaseIntegrationTest {

    // In a @BeforeAll and not in parameters(): `new LlamaModel(parameters())` initializes LlamaModel, which loads
    // the native library, before it evaluates its argument, so an assumption there came too late for a build
    // without the native library (the SonarCloud analysis), which failed instead of skipping
    @BeforeAll
    static void requireTheModel() {
        Assumptions.assumeTrue(new File(TestConstants.DRAFT_MODEL_PATH).exists(), "Draft model not found");
    }

    private static ModelParameters parameters() {
        return new ModelParameters()
                .setModel(TestConstants.DRAFT_MODEL_PATH)
                .setCtxSize(256)
                .setGpuLayers(Integer.getInteger(TestConstants.PROP_TEST_NGL, TestConstants.DEFAULT_TEST_NGL))
                .setFit(false);
    }

    @Test
    void anIteratorOfAClosedModelCancelsAndClosesQuietlyAndMoreThanOnce() {
        LlamaModel model = new LlamaModel(parameters());
        LlamaIterator iterator = model.generate(new InferenceParameters("def main():").withNPredict(64))
                .iterator();
        iterator.next();
        model.close();
        assertDoesNotThrow(iterator::cancel);
        assertDoesNotThrow(iterator::cancel);
        assertDoesNotThrow(iterator::close);
        assertFalse(iterator.hasNext());
    }

    @Test
    void aSinkThatFailsAfterTheModelWasClosedKeepsItsException() {
        LlamaModel model = new LlamaModel(parameters());
        IllegalStateException failure = new IllegalStateException("the sink gave up");
        InferenceParameters chat = new InferenceParameters("")
                .withMessages(null, Collections.singletonList(new Pair<>("user", "Say something long.")))
                .withNPredict(64);
        IllegalStateException thrown = assertThrows(
                IllegalStateException.class,
                () -> model.streamChatCompletion(chat, chunk -> {
                    model.close();
                    throw failure;
                }));
        assertEquals(failure, thrown);
    }
}
