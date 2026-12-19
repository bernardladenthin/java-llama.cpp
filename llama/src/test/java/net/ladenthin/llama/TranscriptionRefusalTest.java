// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.File;
import java.util.ArrayList;
import java.util.List;
import net.ladenthin.llama.exception.InvalidRequestException;
import net.ladenthin.llama.exception.LlamaException;
import net.ladenthin.llama.parameters.ModelParameters;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

/**
 * {@link LlamaModel#handleTranscriptions(byte[], String)} on a model that hears nothing (TODO AB8): a missing
 * capability, as upstream's route answers it (501 there), not a fault of the request.
 */
@ClaudeGenerated(
        purpose = "Pin that a transcription on a text-only model (the draft model, no audio projector) is a "
                + "LlamaException naming the missing audio input, and not an InvalidRequestException.")
public class TranscriptionRefusalTest {

    @Test
    public void aModelWithoutAudioInputCannotTranscribe() {
        File model = new File(TestConstants.DRAFT_MODEL_PATH);
        Assumptions.assumeTrue(model.exists(), "draft model not found: " + model);
        try (LlamaModel llama = new LlamaModel(new ModelParameters()
                .setModel(model.getAbsolutePath())
                .setCtxSize(256)
                .setGpuLayers(0)
                .setFit(false))) {
            byte[] wav = {'R', 'I', 'F', 'F', 0, 0, 0, 0, 'W', 'A', 'V', 'E'};
            LlamaException e = assertThrows(LlamaException.class, () -> llama.handleTranscriptions(wav, null));
            assertFalse(e instanceof InvalidRequestException, e.toString());
            assertTrue(e.getMessage().contains("does not support audio input"), e.getMessage());
            // the streamed transcription the same way, before any event
            List<String> events = new ArrayList<>();
            LlamaException streamed =
                    assertThrows(LlamaException.class, () -> llama.streamTranscriptions(wav, null, events::add));
            assertFalse(streamed instanceof InvalidRequestException, streamed.toString());
            assertTrue(streamed.getMessage().contains("does not support audio input"), streamed.getMessage());
            assertTrue(events.isEmpty(), events.toString());
            assertThrows(NullPointerException.class, () -> llama.streamTranscriptions(null, null, events::add));
        }
    }
}
