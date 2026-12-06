// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
package net.ladenthin.llama.ffm;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.containsString;
import static org.hamcrest.Matchers.is;
import static org.hamcrest.Matchers.nullValue;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.concurrent.atomic.AtomicReference;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

/**
 * {@link FfmRpcServer} over loopback, serving the CPU: no model. The stop-before-bind case itself
 * needs a seam inside the serve call and is pinned in {@code test_c_api.cpp}; this pins the FFM half of
 * the contract around it.
 */
class FfmRpcServerTest {

    /** Upper bound for the waits below; reaching it is a failure, not a slow machine. */
    private static final long AWAIT_MILLIS = 10_000;

    /**
     * Ports are tried from a range, so parallel jobs on one runner do not collide; below every default
     * ephemeral range (Linux from 32768, Windows and macOS from 49152), where an outgoing connection of
     * another process could hold one.
     */
    private static final int ATTEMPTS = 50;

    @BeforeAll
    static void nativesLoadable() {
        FfmTestSupport.assumeNativesLoadable();
    }

    @Test
    void aStopWhileNoServeRunsDoesNotStopTheNextServeAndAStopEndsIt() throws Exception {
        FfmRpcServer.stop(); // nothing runs: a no-op that must not carry over

        boolean served = false;
        for (int attempt = 0; attempt < ATTEMPTS && !served; attempt++) {
            int port = 20_000 + (int) ((System.nanoTime() / 1000 + attempt * 97L) % 12_000);
            AtomicReference<Throwable> failure = new AtomicReference<>();
            Thread serve = new Thread(
                    () -> {
                        try {
                            // 0 threads: the default, half the hardware threads (the C API refuses 0)
                            FfmRpcServer.serve("127.0.0.1", port, 0, null, "CPU");
                        } catch (Throwable t) {
                            failure.set(t);
                        }
                    },
                    "ffm-rpc-serve-" + port);
            serve.setDaemon(true);
            serve.start();
            long deadline = System.nanoTime() + AWAIT_MILLIS * 1_000_000L;
            while (!FfmRpcServer.isListening() && serve.isAlive() && System.nanoTime() < deadline) {
                serve.join(10);
            }
            if (FfmRpcServer.isListening()) {
                served = true;
                FfmRpcServer.stop();
                serve.join(AWAIT_MILLIS);
                assertThat("serve returned after the stop", serve.isAlive(), is(false));
                assertThat(failure.get(), is(nullValue()));
            } else {
                serve.join(AWAIT_MILLIS); // the port was taken: serve returned at once
            }
        }
        assertThat("listened on a free port of the range", served, is(true));
        assertThat(FfmRpcServer.isListening(), is(false));
    }

    @Test
    void aHostThatIsNoIpv4LiteralAndANegativeThreadCountAreRefused() {
        // ggml-rpc binds with inet_addr: a host name returned at once as a server that never listened
        // (LlamaException), where RpcServer refuses it as the caller's mistake (TODO R9)
        IllegalArgumentException host = assertThrows(
                IllegalArgumentException.class, () -> FfmRpcServer.serve("localhost", 20_000, 1, null, "CPU"));
        assertThat(host.getMessage(), containsString("IPv4 literal"));
        IllegalArgumentException threads = assertThrows(
                IllegalArgumentException.class, () -> FfmRpcServer.serve("127.0.0.1", 20_000, -1, null, "CPU"));
        assertThat(threads.getMessage(), containsString("threads"));
        assertThat(FfmRpcServer.isListening(), is(false));
    }
}
