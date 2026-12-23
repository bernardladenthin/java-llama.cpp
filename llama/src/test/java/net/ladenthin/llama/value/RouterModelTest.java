// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.value;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.contains;
import static org.hamcrest.Matchers.empty;
import static org.hamcrest.Matchers.is;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import net.ladenthin.llama.ClaudeGenerated;
import org.junit.jupiter.api.Test;

@ClaudeGenerated(
        purpose = "Verify the RouterModel value type: constructor/getter round-trip, the "
                + "Status.fromValue mapping for every upstream server_model_status string "
                + "(plus null/unknown tolerance), the Lombok equals/hashCode contract, and "
                + "the handwritten toString shapes used in router log traces.")
public class RouterModelTest {

    private static RouterModel sample() {
        return new RouterModel("Qwen3-0.6B-Q4_K_M", RouterModel.Status.LOADED, "loaded", false, 0);
    }

    @Test
    public void gettersRoundTrip() {
        RouterModel model = sample();
        assertThat(model.getId(), is("Qwen3-0.6B-Q4_K_M"));
        assertThat(model.getStatus(), is(RouterModel.Status.LOADED));
        assertThat(model.getStatusValue(), is("loaded"));
        assertThat(model.isFailed(), is(false));
        assertThat(model.getExitCode(), is(0));
    }

    @Test
    public void aliasesDefaultToEmptyAndAreKeptUnmodifiable() {
        assertThat(sample().getAliases(), is(empty()));
        RouterModel aliased = withAliases("coder", "chat");
        assertThat(aliased.getAliases(), contains("coder", "chat"));
        assertThrows(
                UnsupportedOperationException.class, () -> aliased.getAliases().add("x"));
    }

    @Test
    public void isNamed_matchesTheIdAndEveryAliasAndNothingElse() {
        RouterModel aliased = withAliases("coder");
        assertThat(aliased.isNamed("qwen"), is(true));
        assertThat(aliased.isNamed("coder"), is(true));
        assertThat(aliased.isNamed("Coder"), is(false));
        assertThat(aliased.isNamed("other"), is(false));
    }

    private static RouterModel withAliases(String... aliases) {
        return new RouterModel(
                "qwen",
                RouterModel.Status.LOADED,
                "loaded",
                false,
                0,
                Collections.<String>emptyList(),
                Collections.<String>emptyList(),
                0,
                Arrays.asList(aliases));
    }

    @Test
    public void statusFromValue_mapsEveryUpstreamString() {
        // The exact strings emitted by upstream server_model_status_to_string (server-models.h).
        assertThat(RouterModel.Status.fromValue("downloading"), is(RouterModel.Status.DOWNLOADING));
        assertThat(RouterModel.Status.fromValue("incomplete"), is(RouterModel.Status.INCOMPLETE));
        assertThat(RouterModel.Status.fromValue("downloaded"), is(RouterModel.Status.DOWNLOADED));
        assertThat(RouterModel.Status.fromValue("unloaded"), is(RouterModel.Status.UNLOADED));
        assertThat(RouterModel.Status.fromValue("loading"), is(RouterModel.Status.LOADING));
        assertThat(RouterModel.Status.fromValue("loaded"), is(RouterModel.Status.LOADED));
        assertThat(RouterModel.Status.fromValue("sleeping"), is(RouterModel.Status.SLEEPING));
    }

    @Test
    public void statusFromValue_matchesExactlyNotCaseFolded() {
        // Upstream emits exactly lowercase strings; matching is deliberately exact
        // (no Unicode case transformation — findsecbugs IMPROPER_UNICODE).
        assertThat(RouterModel.Status.fromValue("LOADED"), is(RouterModel.Status.UNKNOWN));
    }

    @Test
    public void statusFromValue_toleratesNullAndUnrecognized() {
        assertThat(RouterModel.Status.fromValue(null), is(RouterModel.Status.UNKNOWN));
        assertThat(RouterModel.Status.fromValue(""), is(RouterModel.Status.UNKNOWN));
        assertThat(RouterModel.Status.fromValue("hibernating"), is(RouterModel.Status.UNKNOWN));
    }

    @Test
    public void equalsAndHashCode_sameValues() {
        assertEquals(sample(), sample());
        assertEquals(sample().hashCode(), sample().hashCode());
    }

    @Test
    public void equals_differsPerField() {
        RouterModel base = sample();
        assertNotEquals(base, new RouterModel("other", RouterModel.Status.LOADED, "loaded", false, 0));
        assertNotEquals(base, new RouterModel("Qwen3-0.6B-Q4_K_M", RouterModel.Status.LOADING, "loaded", false, 0));
        assertNotEquals(base, new RouterModel("Qwen3-0.6B-Q4_K_M", RouterModel.Status.LOADED, "loading", false, 0));
        assertNotEquals(base, new RouterModel("Qwen3-0.6B-Q4_K_M", RouterModel.Status.LOADED, "loaded", true, 0));
        assertNotEquals(base, new RouterModel("Qwen3-0.6B-Q4_K_M", RouterModel.Status.LOADED, "loaded", false, 1));
    }

    @Test
    public void toString_healthyShape() {
        assertThat(sample().toString(), is("Qwen3-0.6B-Q4_K_M [loaded]"));
    }

    @Test
    public void toString_failedShapeIncludesExitCode() {
        RouterModel failed = new RouterModel("broken", RouterModel.Status.UNLOADED, "unloaded", true, 137);
        assertThat(failed.toString(), is("broken [unloaded, failed exit=137]"));
    }

    // -------------------------------------------------------------------------
    // status.evicted (llama.cpp b13446)
    // -------------------------------------------------------------------------

    private static RouterModel evicted(boolean evicted) {
        return new RouterModel(
                "pushed-out",
                RouterModel.Status.UNLOADED,
                "unloaded",
                false,
                0,
                Collections.<String>emptyList(),
                Collections.<String>emptyList(),
                0,
                Collections.<String>emptyList(),
                evicted);
    }

    @Test
    public void evictedIsFalseUnlessTheRouterSaysSo() {
        assertThat(sample().isEvicted(), is(false));
        assertThat(evicted(false).isEvicted(), is(false));
        assertThat(evicted(true).isEvicted(), is(true));
    }

    @Test
    public void evictedTakesPartInEquality() {
        assertNotEquals(evicted(false), evicted(true));
        assertEquals(evicted(true), evicted(true));
    }

    @Test
    public void toString_evictedShape() {
        assertThat(evicted(true).toString(), is("pushed-out [unloaded, evicted]"));
        assertThat(evicted(false).toString(), is("pushed-out [unloaded]"));
    }

    // -------------------------------------------------------------------------
    // architecture modalities (llama.cpp b11429, #29987)
    // -------------------------------------------------------------------------

    private static RouterModel withModalities(List<String> input, List<String> output) {
        return new RouterModel("m", RouterModel.Status.UNLOADED, "unloaded", false, 0, input, output);
    }

    @Test
    public void legacyConstructorReportsNoModalities() {
        RouterModel model = sample();
        assertThat(model.getInputModalities(), is(empty()));
        assertThat(model.getOutputModalities(), is(empty()));
        assertThat(model.isDecisionModel(), is(false));
    }

    @Test
    public void modalitiesRoundTrip() {
        RouterModel model = withModalities(Arrays.asList("text", "image"), Collections.singletonList("text"));
        assertThat(model.getInputModalities(), contains("text", "image"));
        assertThat(model.getOutputModalities(), contains("text"));
        assertThat(model.isDecisionModel(), is(false));
    }

    @Test
    public void decisionsOutputMarksADecisionModel() {
        RouterModel model = withModalities(Collections.singletonList("text"), Arrays.asList("text", "decisions"));
        assertThat(model.isDecisionModel(), is(true));
    }

    @Test
    public void modalitiesAreACopyAndUnmodifiable() {
        List<String> input = new ArrayList<>(Collections.singletonList("text"));
        RouterModel model = withModalities(input, Collections.singletonList("decisions"));
        input.add("image");
        assertThat(model.getInputModalities(), contains("text"));
        assertThrows(
                UnsupportedOperationException.class,
                () -> model.getInputModalities().add("x"));
        assertThrows(
                UnsupportedOperationException.class,
                () -> model.getOutputModalities().add("x"));
    }

    @Test
    public void legacyAndModalityConstructorsReportNoContextLength() {
        assertThat(new RouterModel("m", RouterModel.Status.LOADED, "loaded", false, 0).getContextLength(), is(0));
        assertThat(
                withModalities(Collections.singletonList("text"), Collections.singletonList("text"))
                        .getContextLength(),
                is(0));
    }

    @Test
    public void contextLengthRoundTrips() {
        RouterModel model = new RouterModel(
                "m",
                RouterModel.Status.UNLOADED,
                "unloaded",
                false,
                0,
                Collections.singletonList("text"),
                Collections.singletonList("text"),
                40960);
        assertThat(model.getContextLength(), is(40960));
    }

    @Test
    public void equals_differsPerContextLength() {
        RouterModel a = new RouterModel(
                "m",
                RouterModel.Status.UNLOADED,
                "unloaded",
                false,
                0,
                Collections.singletonList("text"),
                Collections.singletonList("text"),
                4096);
        RouterModel b = new RouterModel(
                "m",
                RouterModel.Status.UNLOADED,
                "unloaded",
                false,
                0,
                Collections.singletonList("text"),
                Collections.singletonList("text"),
                8192);
        assertNotEquals(a, b);
        assertNotEquals(a.hashCode(), b.hashCode());
    }

    @Test
    public void equals_differsPerModality() {
        RouterModel base = withModalities(Collections.singletonList("text"), Collections.singletonList("text"));
        assertEquals(base, withModalities(Collections.singletonList("text"), Collections.singletonList("text")));
        assertNotEquals(base, withModalities(Arrays.asList("text", "image"), Collections.singletonList("text")));
        assertNotEquals(
                base, withModalities(Collections.singletonList("text"), Collections.singletonList("decisions")));
    }
}
