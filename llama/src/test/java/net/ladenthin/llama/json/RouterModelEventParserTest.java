// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.json;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.containsString;
import static org.hamcrest.Matchers.is;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.io.IOException;
import net.ladenthin.llama.ClaudeGenerated;
import net.ladenthin.llama.value.RouterModel;
import net.ladenthin.llama.value.RouterModelEvent;
import org.junit.jupiter.api.Test;

@ClaudeGenerated(
        purpose = "Verify the parser of one GET /models/sse event against the shape upstream's "
                + "server_models_sse::notify writes ({model, event, data}): a status change with and "
                + "without an exit code, a download progress, an event without data, and the "
                + "refusal of a payload that is no JSON object or lacks model or event.")
public class RouterModelEventParserTest {

    private final RouterModelEventParser parser = new RouterModelEventParser();

    @Test
    public void aStatusChangeCarriesItsStatusAndExitCode() throws IOException {
        RouterModelEvent event = parser.parse("{\"model\":\"qwen\",\"event\":\"status_change\","
                + "\"data\":{\"status\":\"unloaded\",\"exit_code\":3}}");
        assertThat(event.getModel(), is("qwen"));
        assertThat(event.getEvent(), is(RouterModelEvent.STATUS_CHANGE));
        assertThat(event.getStatus(), is(RouterModel.Status.UNLOADED));
        assertThat(event.getStatusValue(), is("unloaded"));
        assertThat(event.getExitCode(), is(3));
        assertThat(event.getData(), is("{\"status\":\"unloaded\",\"exit_code\":3}"));
    }

    @Test
    public void aStatusWithoutAnExitCodeHasZero() throws IOException {
        RouterModelEvent event =
                parser.parse("{\"model\":\"qwen\",\"event\":\"model_status\",\"data\":{\"status\":\"loading\"}}");
        assertThat(event.getStatus(), is(RouterModel.Status.LOADING));
        assertThat(event.getExitCode(), is(0));
    }

    @Test
    public void aDownloadProgressHasNoStatusAndKeepsItsData() throws IOException {
        String data = "{\"progress\":{\"https://h/m.gguf\":{\"done\":10,\"total\":100}}}";
        RouterModelEvent event =
                parser.parse("{\"model\":\"m\",\"event\":\"download_progress\",\"data\":" + data + "}");
        assertThat(event.getStatus(), is(RouterModel.Status.UNKNOWN));
        assertThat(event.getStatusValue(), is(""));
        assertThat(event.getData(), is(data));
    }

    @Test
    public void anEventWithoutDataHasAnEmptyObject() throws IOException {
        RouterModelEvent event = parser.parse("{\"model\":\"m\",\"event\":\"download_finished\"}");
        assertThat(event.getEvent(), is(RouterModelEvent.DOWNLOAD_FINISHED));
        assertThat(event.getData(), is("{}"));
        assertThat(event.getStatusValue(), is(""));
    }

    @Test
    public void aStatusThatIsNoStringIsNoStatus() throws IOException {
        RouterModelEvent event = parser.parse(
                "{\"model\":\"m\",\"event\":\"status_change\",\"data\":{\"status\":7,\"exit_code\":\"x\"}}");
        assertThat(event.getStatusValue(), is(""));
        assertThat(event.getExitCode(), is(0));
    }

    @Test
    public void aPayloadThatIsNoJsonIsRefused() {
        IOException e = assertThrows(IOException.class, () -> parser.parse("{not json"));
        assertThat(e.getMessage(), containsString("{not json"));
    }

    @Test
    public void aPayloadThatIsNoObjectIsRefused() {
        IOException e = assertThrows(IOException.class, () -> parser.parse("[1,2]"));
        assertThat(e.getMessage(), containsString("[1,2]"));
    }

    @Test
    public void aPayloadWithoutModelOrEventIsRefused() {
        IOException noModel = assertThrows(IOException.class, () -> parser.parse("{\"event\":\"status_change\"}"));
        assertThat(noModel.getMessage(), containsString("model"));
        IOException noEvent = assertThrows(IOException.class, () -> parser.parse("{\"model\":\"m\"}"));
        assertThat(noEvent.getMessage(), containsString("event"));
        IOException modelNoString =
                assertThrows(IOException.class, () -> parser.parse("{\"model\":1,\"event\":\"status_change\"}"));
        assertThat(modelNoString.getMessage(), containsString("model"));
    }
}
