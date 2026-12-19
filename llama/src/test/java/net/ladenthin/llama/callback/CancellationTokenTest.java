// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.callback;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.concurrent.atomic.AtomicInteger;
import net.ladenthin.llama.ClaudeGenerated;
import org.junit.jupiter.api.Test;

@ClaudeGenerated(
        purpose = "Verify CancellationToken state transitions (initial, cancel, reset) "
                + "and idempotency of cancel(). Cooperative cancellation behaviour during "
                + "a live inference loop is exercised in LlamaModelTest.")
public class CancellationTokenTest {

    @Test
    public void initiallyNotCancelled() {
        assertFalse(new CancellationToken().isCancelled());
    }

    @Test
    public void cancelFlipsState() {
        CancellationToken t = new CancellationToken();
        t.cancel();
        assertTrue(t.isCancelled());
    }

    @Test
    public void cancelIsIdempotent() {
        CancellationToken t = new CancellationToken();
        t.cancel();
        t.cancel();
        t.cancel();
        assertTrue(t.isCancelled());
    }

    @Test
    public void resetClearsCancelledFlag() {
        CancellationToken t = new CancellationToken();
        t.cancel();
        assertTrue(t.isCancelled());
        t.reset();
        assertFalse(t.isCancelled());
    }

    @Test
    public void cancelBeforeUseIsObserved() {
        // cancel() before any inference loop sees the token should still flip the flag.
        CancellationToken t = new CancellationToken();
        t.cancel();
        assertTrue(t.isCancelled());
    }

    @Test
    public void cancelWithoutRegistrationDoesNotThrow() {
        // No model registered -> no queueCancel attempted, no NPE. The cooperative
        // flag is still flipped. This is the path taken when cancel() races a
        // not-yet-started complete(...) call.
        CancellationToken t = new CancellationToken();
        t.cancel();
        assertTrue(t.isCancelled());
    }

    @Test
    public void anActionRunsOnTheCancellingThreadOnce() {
        CancellationToken t = new CancellationToken();
        AtomicInteger runs = new AtomicInteger();
        CancellationToken.Registration r = t.onCancel(runs::incrementAndGet);
        assertEquals(0, runs.get());
        t.cancel();
        t.cancel();
        assertEquals(1, runs.get());
        t.reset();
        t.cancel();
        assertEquals(1, runs.get(), "an action runs at most once");
        r.close();
    }

    @Test
    public void anActionRegisteredOnACancelledTokenRunsAtOnce() {
        CancellationToken t = new CancellationToken();
        t.cancel();
        AtomicInteger runs = new AtomicInteger();
        CancellationToken.Registration r = t.onCancel(runs::incrementAndGet);
        assertEquals(1, runs.get());
        t.cancel();
        assertEquals(1, runs.get());
        r.close();
    }

    @Test
    public void aClosedRegistrationDoesNotRun() {
        CancellationToken t = new CancellationToken();
        AtomicInteger runs = new AtomicInteger();
        CancellationToken.Registration r = t.onCancel(runs::incrementAndGet);
        r.close();
        r.close();
        t.cancel();
        assertEquals(0, runs.get());
        assertTrue(t.isCancelled());
    }

    @Test
    public void anExceptionOfAnActionReachesTheCanceller() {
        CancellationToken t = new CancellationToken();
        CancellationToken.Registration r = t.onCancel(() -> {
            throw new IllegalStateException("action");
        });
        assertThrows(IllegalStateException.class, t::cancel);
        assertTrue(t.isCancelled(), "the flag is set before the actions run");
        r.close();
    }

    @Test
    public void toStringShowsTheFlagOnly() {
        CancellationToken t = new CancellationToken();
        CancellationToken.Registration r = t.onCancel(() -> {});
        assertEquals("CancellationToken(cancelled=false)", t.toString());
        r.close();
    }
}
