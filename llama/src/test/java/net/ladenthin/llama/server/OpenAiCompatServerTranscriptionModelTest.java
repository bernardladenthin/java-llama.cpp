// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
package net.ladenthin.llama.server;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.containsString;
import static org.hamcrest.Matchers.is;

import java.io.File;
import java.io.IOException;
import net.ladenthin.llama.ClaudeGenerated;
import net.ladenthin.llama.LlamaModel;
import net.ladenthin.llama.TestConstants;
import net.ladenthin.llama.parameters.ModelParameters;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

/**
 * {@code POST /v1/audio/transcriptions} of {@link OpenAiCompatServer} over a model that does not hear: llama.cpp's
 * route answers {@code 501} ("The current model does not support audio input."), a capability the server lacks,
 * not a server error.
 */
@ClaudeGenerated(
        purpose = "Pin that OpenAiCompatServer answers a transcription on a model without audio input with 501 and "
                + "upstream's message, blocking and streamed, as llama.cpp's own route does.")
public class OpenAiCompatServerTranscriptionModelTest {

    @Test
    public void aModelWithoutAudioInputIsAnswered501AsUpstreamAnswersIt() throws IOException {
        File model = new File(TestConstants.DRAFT_MODEL_PATH);
        Assumptions.assumeTrue(model.exists(), "draft model not found: " + model);
        byte[] wav = {'R', 'I', 'F', 'F', 0, 0, 0, 0, 'W', 'A', 'V', 'E'};
        try (LlamaModel llama = new LlamaModel(new ModelParameters()
                        .setModel(model.getAbsolutePath())
                        .setCtxSize(256)
                        .setGpuLayers(0)
                        .setFit(false));
                OpenAiCompatServer server = new OpenAiCompatServer(
                                llama,
                                OpenAiServerConfig.builder()
                                        .host("127.0.0.1")
                                        .port(0)
                                        .build())
                        .start()) {
            for (String stream : new String[] {"false", "true"}) {
                String[] answer = OpenAiCompatServerTranscriptionTest.send(
                        server.getPort(),
                        "POST",
                        "/v1/audio/transcriptions",
                        OpenAiCompatServerTranscriptionTest.form(wav, "stream", stream),
                        OpenAiCompatServerTranscriptionTest.MULTIPART,
                        null);
                assertThat(stream + ": " + answer[1], answer[0], is("501"));
                assertThat(answer[1], containsString("does not support audio input"));
                assertThat(answer[1], containsString("not_supported_error"));
            }
        }
    }
}
