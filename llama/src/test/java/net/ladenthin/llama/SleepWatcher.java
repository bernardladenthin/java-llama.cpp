// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama;

import java.util.concurrent.atomic.AtomicInteger;
import net.ladenthin.llama.args.LogFormat;

/**
 * Counts the idle sleeps and wakes of the server a model runs, from llama.cpp's own log lines
 * ({@code entering sleeping state} / {@code exiting sleeping state} of the task queue), for a test
 * that has to know the model really slept rather than wait an idle window and hope.
 *
 * <p>The logger is process-wide: an instance installs one for its lifetime and {@link #close()} puts
 * back the console. Use it in try-with-resources. The lines arrive on {@code common_log}'s worker
 * thread, so {@link #awaitSleeps(int, long)} polls.</p>
 */
@ClaudeGenerated(
        purpose = "Let the idle-sleep tests assert that the model slept and woke, as CApiSleep does "
                + "with the C API's log callback.")
public final class SleepWatcher implements AutoCloseable {

    /** The task queue's line when the server goes to sleep. */
    private static final String ENTERING = "start_loop: entering sleeping state";

    /** The task queue's line when the server wakes. */
    private static final String EXITING = "start_loop: exiting sleeping state";

    private final AtomicInteger sleeps = new AtomicInteger();
    private final AtomicInteger wakes = new AtomicInteger();

    /** Installs the counting logger. */
    public SleepWatcher() {
        LlamaModel.setLogger(LogFormat.TEXT, (level, text) -> {
            if (text.contains(ENTERING)) {
                sleeps.incrementAndGet();
            } else if (text.contains(EXITING)) {
                wakes.incrementAndGet();
            }
        });
    }

    /**
     * The sleeps seen so far.
     *
     * @return the number of times the server went to sleep
     */
    public int sleeps() {
        return sleeps.get();
    }

    /**
     * The wakes seen so far.
     *
     * @return the number of times the server woke
     */
    public int wakes() {
        return wakes.get();
    }

    /**
     * Waits until the server went to sleep {@code count} times.
     *
     * @param count the number of sleeps to wait for
     * @param timeoutMillis how long to wait at most
     * @return whether that many sleeps were seen in time
     * @throws InterruptedException if the waiting thread is interrupted
     */
    public boolean awaitSleeps(int count, long timeoutMillis) throws InterruptedException {
        long deadline = System.nanoTime() + timeoutMillis * 1_000_000L;
        while (sleeps.get() < count) {
            if (System.nanoTime() - deadline > 0) {
                return false;
            }
            Thread.sleep(50L);
        }
        return true;
    }

    /** Puts back the console logger. */
    @Override
    public void close() {
        LlamaModel.setLogger(LogFormat.TEXT, null);
    }
}
