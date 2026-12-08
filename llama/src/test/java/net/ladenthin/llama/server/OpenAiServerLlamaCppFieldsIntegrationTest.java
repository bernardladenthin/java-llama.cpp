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
 * The llama.cpp fields of a chat request that OpenAiCompatServer now forwards (TODO O4) are accepted by
 * the native request schema as the mapper writes them, and a value upstream refuses is the client's
 * fault on this server too.
 */
@ClaudeGenerated(
        purpose = "Pin that the llama.cpp sampling and output fields of an OpenAI chat request reach the native "
                + "schema in a form it accepts.")
public class OpenAiServerLlamaCppFieldsIntegrationTest extends OpenAiServerTestSupport {

    @Test
    public void theLlamaCppFieldsOfAChatRequestAreAcceptedNatively() throws IOException {
        Assumptions.assumeTrue(
                new File(TestConstants.DRAFT_MODEL_PATH).exists(),
                "Draft model not found, skipping OpenAiServerLlamaCppFieldsIntegrationTest");
        ModelParameters parameters = new ModelParameters()
                .setModel(TestConstants.DRAFT_MODEL_PATH)
                .setCtxSize(256)
                .setGpuLayers(Integer.getInteger(TestConstants.PROP_TEST_NGL, TestConstants.DEFAULT_TEST_NGL))
                .setFit(false)
                .setParallel(1);
        try (LlamaModel model = new LlamaModel(parameters);
                OpenAiCompatServer server = new OpenAiCompatServer(
                                model, OpenAiServerConfig.builder().port(0).build())
                        .start()) {
            String body = "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"max_tokens\":3,"
                    + "\"mirostat\":2,\"mirostat_tau\":4.5,\"mirostat_eta\":0.2,"
                    + "\"dry_multiplier\":0.8,\"dry_base\":1.5,\"dry_allowed_length\":3,\"dry_penalty_last_n\":64,"
                    + "\"dry_sequence_breakers\":[\"\\n\",\":\"],\"samplers\":[\"top_k\",\"temperature\"],"
                    + "\"adaptive_target\":0.6,\"adaptive_decay\":0.5,\"post_sampling_probs\":true,"
                    + "\"return_tokens\":true,\"timings_per_token\":true,\"t_max_predict_ms\":5000,"
                    + "\"n_indent\":0,\"sse_ping_interval\":7,\"reasoning_format\":\"none\","
                    + "\"preserved_tokens\":[\"Hi\"]}";
            Response response = post(server.getPort(), "/v1/chat/completions", body, "");
            assertThat(response.body, response.code, is(200));

            Response refused = post(
                    server.getPort(),
                    "/v1/chat/completions",
                    "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"max_tokens\":2,"
                            + "\"reasoning_format\":\"bogus\"}",
                    "");
            assertThat(refused.body, refused.code, is(400));
            assertThat(refused.body, containsString("reasoning_format"));
        }
    }
}
