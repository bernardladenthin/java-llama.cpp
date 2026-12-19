// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama;

/**
 * The speech pipeline contract for Chatterbox (llama.cpp b12097), CI's multilingual pair
 * ({@link TestConstants#DEFAULT_CHATTERBOX_MODEL_PATH}).
 */
public class ChatterboxIntegrationTest extends AbstractTtsPipelineContract {

    @Override
    protected String modelPath() {
        return TestConstants.resolveModelProperty(
                TestConstants.PROP_CHATTERBOX_MODEL, TestConstants.DEFAULT_CHATTERBOX_MODEL_PATH);
    }

    @Override
    protected String mmprojPath() {
        return TestConstants.resolveModelProperty(
                TestConstants.PROP_CHATTERBOX_MMPROJ, TestConstants.DEFAULT_CHATTERBOX_MMPROJ_PATH);
    }

    @Override
    protected Boolean clonesVoice() {
        // its projector carries the speaker encoder (clip.has_audio_encoder, chatterbox_spkenc)
        return true;
    }

    @Override
    protected int speakerReferenceFrames() {
        // the committed reference clip opens with a second of silence and peaks at 8 % of full scale, and
        // Chatterbox's clone keeps both: with seed 4 the speech began after 2.07 s (52 frames), with seed 1
        // on Windows' zen4 module after more than 40, so 40 frames were all zero (run 47664665603). Over
        // eight seeds 150 frames always spoke, and the model mostly ends earlier (measured 2026-12-06).
        return 150;
    }
}
