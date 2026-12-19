// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.value;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.is;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;

import net.ladenthin.llama.ClaudeGenerated;
import org.junit.jupiter.api.Test;

@ClaudeGenerated(
        purpose = "Verify the RouterModelEvent value type of GET /models/sse: constructor/getter "
                + "round-trip, the status derived from the raw status string, the event-name "
                + "constants upstream's server-models.cpp sends, the Lombok equals/hashCode "
                + "contract over every field and the handwritten toString shapes.")
public class RouterModelEventTest {

    private static RouterModelEvent unloaded() {
        return new RouterModelEvent(
                "qwen", RouterModelEvent.STATUS_CHANGE, "unloaded", 1, "{\"status\":\"unloaded\",\"exit_code\":1}");
    }

    @Test
    public void gettersRoundTrip() {
        RouterModelEvent event = unloaded();
        assertThat(event.getModel(), is("qwen"));
        assertThat(event.getEvent(), is("status_change"));
        assertThat(event.getStatusValue(), is("unloaded"));
        assertThat(event.getStatus(), is(RouterModel.Status.UNLOADED));
        assertThat(event.getExitCode(), is(1));
        assertThat(event.getData(), is("{\"status\":\"unloaded\",\"exit_code\":1}"));
    }

    @Test
    public void eventNamesAreUpstreamsSpellings() {
        assertThat(RouterModelEvent.STATUS_CHANGE, is("status_change"));
        assertThat(RouterModelEvent.MODEL_STATUS, is("model_status"));
        assertThat(RouterModelEvent.DOWNLOAD_PROGRESS, is("download_progress"));
        assertThat(RouterModelEvent.DOWNLOAD_FINISHED, is("download_finished"));
        assertThat(RouterModelEvent.DOWNLOAD_FAILED, is("download_failed"));
    }

    @Test
    public void anEventWithoutAStatusHasTheUnknownStatus() {
        RouterModelEvent progress =
                new RouterModelEvent("qwen", RouterModelEvent.DOWNLOAD_PROGRESS, "", 0, "{\"progress\":{}}");
        assertThat(progress.getStatus(), is(RouterModel.Status.UNKNOWN));
        assertThat(progress.getStatusValue(), is(""));
    }

    @Test
    public void anUnknownStatusStringIsKeptRaw() {
        RouterModelEvent event = new RouterModelEvent("qwen", RouterModelEvent.STATUS_CHANGE, "hibernating", 0, "{}");
        assertThat(event.getStatus(), is(RouterModel.Status.UNKNOWN));
        assertThat(event.getStatusValue(), is("hibernating"));
    }

    @Test
    public void equalsAndHashCodeCoverEveryField() {
        RouterModelEvent base = unloaded();
        assertEquals(base, unloaded());
        assertEquals(base.hashCode(), unloaded().hashCode());
        assertNotEquals(base, new RouterModelEvent("llama", "status_change", "unloaded", 1, base.getData()));
        assertNotEquals(base, new RouterModelEvent("qwen", "model_status", "unloaded", 1, base.getData()));
        assertNotEquals(base, new RouterModelEvent("qwen", "status_change", "loaded", 1, base.getData()));
        assertNotEquals(base, new RouterModelEvent("qwen", "status_change", "unloaded", 0, base.getData()));
        assertNotEquals(base, new RouterModelEvent("qwen", "status_change", "unloaded", 1, "{}"));
    }

    @Test
    public void toStringNamesTheModelTheEventAndTheStatus() {
        assertThat(unloaded().toString(), is("qwen status_change [unloaded, exit=1]"));
        assertThat(
                new RouterModelEvent("qwen", "status_change", "loaded", 0, "{}").toString(),
                is("qwen status_change [loaded]"));
        assertThat(
                new RouterModelEvent("qwen", "download_finished", "", 0, "{}").toString(),
                is("qwen download_finished"));
    }
}
