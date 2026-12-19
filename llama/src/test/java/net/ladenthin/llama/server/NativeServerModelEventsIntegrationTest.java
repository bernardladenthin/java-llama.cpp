// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.server;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.is;
import static org.hamcrest.Matchers.notNullValue;
import static org.hamcrest.Matchers.nullValue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.io.File;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;
import net.ladenthin.llama.ClaudeGenerated;
import net.ladenthin.llama.TestConstants;
import net.ladenthin.llama.loader.NativeLibraryPresence;
import net.ladenthin.llama.value.RouterModel;
import net.ladenthin.llama.value.RouterModelEvent;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

/**
 * {@link RouterClient#openModelEvents()} against the real {@code GET /models/sse} of a single-model {@link
 * NativeServer} (llama.cpp b12637): the server listens before it loads, replays its last event to a client
 * that connects later, and reports the load as {@code status_change} events, the last one {@code loaded} for
 * the model's alias. What the stub tests cannot show: that cpp-httplib's framing of the stream is what the
 * reader decodes.
 */
@ClaudeGenerated(
        purpose = "End-to-end check of RouterClient.openModelEvents() against the /models/sse stream of a real "
                + "single-model NativeServer loading the draft model: the load arrives as status_change events "
                + "for the model's alias, ending with loaded, and close() from another thread ends the wait for "
                + "the next event.")
@Timeout(240)
public class NativeServerModelEventsIntegrationTest {

    @Test
    public void theLoadOfTheModelArrivesAsStatusChangesEndingWithLoaded() throws Exception {
        assumeTrue(NativeLibraryPresence.onClasspath(), "libjllama not on classpath");
        File model = new File(TestConstants.DRAFT_MODEL_PATH);
        assumeTrue(model.exists(), "draft model not found: " + model);
        int gpuLayers = Integer.getInteger(TestConstants.PROP_TEST_NGL, TestConstants.DEFAULT_TEST_NGL);
        ScheduledExecutorService closer = Executors.newSingleThreadScheduledExecutor();
        try (NativeServer server = new NativeServer(
                        "--host",
                        "127.0.0.1",
                        "--port",
                        "0",
                        "-m",
                        model.getAbsolutePath(),
                        "--alias",
                        "sse-test",
                        "-c",
                        "256",
                        "-ngl",
                        Integer.toString(gpuLayers))
                .start()) {
            RouterClient client = new RouterClient(BoundPort.of(server));
            List<RouterModelEvent> seen = new ArrayList<>();
            try (RouterModelEvents events = client.openModelEvents()) {
                RouterModelEvent event;
                do {
                    event = events.next();
                    assertThat("the stream ended before the model was loaded: " + seen, event, is(notNullValue()));
                    seen.add(event);
                } while (event.getStatus() != RouterModel.Status.LOADED);
                assertThat(event.getModel(), is("sse-test"));
                assertThat(event.getEvent(), is(RouterModelEvent.STATUS_CHANGE));
                for (RouterModelEvent each : seen) {
                    assertThat(each.getModel(), is("sse-test"));
                }
                // nothing more comes while the model is loaded; another thread ends the wait
                closer.schedule(
                        () -> {
                            events.close();
                            return null;
                        },
                        500,
                        TimeUnit.MILLISECONDS);
                assertThat(events.next(), is(nullValue()));
            }
        } finally {
            closer.shutdownNow();
        }
    }
}
