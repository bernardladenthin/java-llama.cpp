// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama;

import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.concurrent.TimeUnit;
import net.ladenthin.llama.exception.LlamaException;
import net.ladenthin.llama.parameters.SpeechParameters;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

/**
 * The speech pipeline contract for Kokoro-82M, CI's pair
 * ({@link TestConstants#DEFAULT_KOKORO_MODEL_PATH}): a PL-BERT phoneme encoder and a StyleTTS2 decoder that write
 * the whole utterance from the prompt in one pass, not frame by frame (llama.cpp b12494). Its English voices take
 * the text through the model's {@code tts} template.
 */
public class KokoroTtsIntegrationTest extends AbstractTtsPipelineContract {

    @Override
    protected String modelPath() {
        return TestConstants.resolveModelProperty(
                TestConstants.PROP_KOKORO_MODEL, TestConstants.DEFAULT_KOKORO_MODEL_PATH);
    }

    @Override
    protected String mmprojPath() {
        return TestConstants.resolveModelProperty(
                TestConstants.PROP_KOKORO_MMPROJ, TestConstants.DEFAULT_KOKORO_MMPROJ_PATH);
    }

    @Override
    protected Boolean clonesVoice() {
        // Kokoro speaks only with its predefined voices
        return false;
    }

    @Test
    @Timeout(value = 10, unit = TimeUnit.MINUTES)
    @DisplayName("an utterance longer than the 2048 frames llama.cpp decodes at once is refused naming why")
    public void anUtteranceLongerThanTheFrameLimitIsRefusedNamingWhy() {
        // llama.cpp b13013 (#33377): the projector reserves its decoder for 2048 frames at load, and the
        // helper splits a text by its tokens, not by the frames they take -- so sixty words without a
        // sentence end at a quarter of the speed are one segment of 3597 frames (measured), which llama.cpp
        // refuses ("split the text or raise the speed"; up to b13012 it spoke them). The engine names that
        // reason; before, the message was only "failed to read generated audio output".
        StringBuilder text = new StringBuilder();
        for (int i = 0; i < 60; i++) {
            text.append(i % 2 == 0 ? "morning " : "garden ");
        }
        SpeechParameters slow = SpeechParameters.builder().seed(1).speed(0.25f).build();
        LlamaException refused = assertThrows(LlamaException.class, () -> tts().synthesize(text.toString(), slow));
        assertTrue(refused.getMessage().contains("at most 2048 are allowed"), refused.getMessage());
        // the same text at the model's own speed is spoken, in one segment of fewer frames
        byte[] spoken = tts().synthesize(
                        text.toString(), SpeechParameters.builder().seed(1).build());
        assertTrue(spoken.length > 44, "a WAV with samples");
    }
}
