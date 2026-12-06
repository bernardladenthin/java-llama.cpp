// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama;

import java.util.concurrent.CancellationException;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.Executor;
import java.util.function.Supplier;
import net.ladenthin.llama.callback.CancellationToken;

/** The future of {@link LlamaModel#completeAsync(net.ladenthin.llama.parameters.InferenceParameters, CancellationToken)}. */
final class CancellableAsync {

    private CancellableAsync() {}

    /**
     * Runs {@code work} on {@code executor}; cancelling the future while the work runs cancels {@code
     * token}, which the work observes. A future cancelled before its work started skips the work and
     * leaves the token as it was: nothing would reset it, and the next call with the token, which may be
     * reused, returned at once. The token is reset when the work ends, also when the cancel arrived after
     * the work's own reset.
     *
     * @param work the call that observes {@code token}
     * @param token the token the work observes
     * @param executor where the work runs
     * @return the future of the work's result
     */
    static CompletableFuture<String> supply(Supplier<String> work, CancellationToken token, Executor executor) {
        State state = new State();
        return watch(CompletableFuture.supplyAsync(guarded(work, token, state), executor), token, state);
    }

    /**
     * {@link #supply(Supplier, CancellationToken, Executor)} on {@link CompletableFuture}'s default
     * executor (the common pool, or a thread per task where the pool has a single thread).
     *
     * @param work the call that observes {@code token}
     * @param token the token the work observes
     * @return the future of the work's result
     */
    static CompletableFuture<String> supply(Supplier<String> work, CancellationToken token) {
        State state = new State();
        return watch(CompletableFuture.supplyAsync(guarded(work, token, state)), token, state);
    }

    private static Supplier<String> guarded(Supplier<String> work, CancellationToken token, State state) {
        return () -> {
            if (!state.start()) {
                return "";
            }
            try {
                return work.get();
            } finally {
                state.finish(token);
            }
        };
    }

    // the whenComplete stage is a fire-and-forget callback; the caller observes the returned future
    @SuppressWarnings("FutureReturnValueIgnored")
    private static CompletableFuture<String> watch(
            CompletableFuture<String> future, CancellationToken token, State state) {
        future.whenComplete((result, ex) -> {
            if (ex instanceof CancellationException) {
                state.cancel(token);
            }
        });
        return future;
    }

    private enum Phase {
        PENDING,
        RUNNING,
        CANCELLED_BEFORE_START,
        DONE
    }

    /** Where the work is; every transition under the state's own lock. */
    private static final class State {
        private Phase phase = Phase.PENDING;

        /** Whether the work may start: not when the future was cancelled first. */
        synchronized boolean start() {
            if (phase != Phase.PENDING) {
                return false;
            }
            phase = Phase.RUNNING;
            return true;
        }

        /** The work ended: a cancel that arrives now has nothing to stop. */
        synchronized void finish(CancellationToken token) {
            phase = Phase.DONE;
            token.reset();
        }

        /** The future was cancelled: stop the running work, or keep it from starting. */
        synchronized void cancel(CancellationToken token) {
            if (phase == Phase.PENDING) {
                phase = Phase.CANCELLED_BEFORE_START;
            } else if (phase == Phase.RUNNING) {
                token.cancel();
            }
        }
    }
}
