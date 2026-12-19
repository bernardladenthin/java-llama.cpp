// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.is;

import java.util.ArrayDeque;
import java.util.Queue;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import net.ladenthin.llama.callback.CancellationToken;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

/** The future of {@code LlamaModel.completeAsync(parameters, token)}, without a model. */
public class CancellableAsyncTest {

    @Test
    public void aFutureCancelledBeforeItsWorkStartedLeavesTheTokenUsable() {
        // The work never runs, so nothing resets the token: cancelling it left the reusable token
        // cancelled, and the next call with it returned "" at once.
        Queue<Runnable> held = new ArrayDeque<>();
        CancellationToken token = new CancellationToken();
        AtomicBoolean ran = new AtomicBoolean();

        CompletableFuture<String> future = CancellableAsync.supply(
                () -> {
                    ran.set(true);
                    return "text";
                },
                token,
                held::add);
        future.cancel(true);
        held.forEach(Runnable::run);

        assertThat(ran.get(), is(false));
        assertThat(token.isCancelled(), is(false));
    }

    @Test
    @Timeout(value = 30, unit = TimeUnit.SECONDS)
    public void aFutureCancelledWhileItsWorkRunsStopsTheWorkAndLeavesTheTokenUsable() throws InterruptedException {
        CancellationToken token = new CancellationToken();
        CountDownLatch started = new CountDownLatch(1);
        CountDownLatch finished = new CountDownLatch(1);
        ExecutorService executor = Executors.newSingleThreadExecutor();
        try {
            CompletableFuture<String> future = CancellableAsync.supply(
                    () -> {
                        started.countDown();
                        try {
                            while (!token.isCancelled()) {
                                Thread.onSpinWait();
                            }
                            return "partial";
                        } finally {
                            finished.countDown();
                        }
                    },
                    token,
                    executor);
            started.await();
            future.cancel(true);
            assertThat(finished.await(20, TimeUnit.SECONDS), is(true));
            executor.shutdown();
            assertThat(executor.awaitTermination(20, TimeUnit.SECONDS), is(true));
            assertThat(token.isCancelled(), is(false));
        } finally {
            executor.shutdownNow();
        }
    }

    @Test
    public void aFutureThatIsNotCancelledCompletesWithTheWorksResult() {
        CancellationToken token = new CancellationToken();
        CompletableFuture<String> future = CancellableAsync.supply(() -> "text", token, Runnable::run);
        assertThat(future.join(), is("text"));
        assertThat(token.isCancelled(), is(false));
    }

    @Test
    public void theDefaultExecutorRunsTheWorkAndResetsTheToken() {
        CancellationToken token = new CancellationToken();
        CompletableFuture<String> future = CancellableAsync.supply(
                () -> {
                    token.cancel();
                    return "text";
                },
                token);
        assertThat(future.join(), is("text"));
        assertThat(token.isCancelled(), is(false));
    }
}
