// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
package net.ladenthin.llama.ffm;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.containsString;
import static org.hamcrest.Matchers.is;
import static org.hamcrest.Matchers.nullValue;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.net.InetSocketAddress;
import java.net.Socket;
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

    @BeforeAll
    static void nativesLoadable() {
        FfmTestSupport.assumeNativesLoadable();
    }

    @Test
    void aStopWhileNoServeRunsDoesNotStopTheNextServeAndAStopEndsIt() throws Exception {
        FfmRpcServer.stop(); // nothing runs: a no-op that must not carry over

        assertThat("no port while nothing listens", FfmRpcServer.port(), is(0));
        AtomicReference<Throwable> failure = new AtomicReference<>();
        Thread serve = new Thread(
                () -> {
                    try {
                        // port 0: the system picks a free one (TODO X1-13); 0 threads: the default, half the
                        // hardware threads (the C API refuses 0)
                        FfmRpcServer.serve("127.0.0.1", 0, 0, null, "CPU");
                    } catch (Throwable t) {
                        failure.set(t);
                    }
                },
                "ffm-rpc-serve");
        serve.setDaemon(true);
        serve.start();
        long deadline = System.nanoTime() + AWAIT_MILLIS * 1_000_000L;
        while (!FfmRpcServer.isListening() && serve.isAlive() && System.nanoTime() < deadline) {
            serve.join(10);
        }
        assertThat("listened on a port the system picked", FfmRpcServer.isListening(), is(true));
        int port = FfmRpcServer.port();
        assertThat("the port it listens on", port > 0, is(true));
        try (Socket client = new Socket()) {
            client.connect(new InetSocketAddress("127.0.0.1", port), (int) AWAIT_MILLIS);
            assertThat("a client reaches the server on that port", client.isConnected(), is(true));
        }
        FfmRpcServer.stop();
        serve.join(AWAIT_MILLIS);
        assertThat("serve returned after the stop", serve.isAlive(), is(false));
        assertThat(failure.get(), is(nullValue()));
        assertThat("no port once stopped", FfmRpcServer.port(), is(0));
        assertThat(FfmRpcServer.isListening(), is(false));
    }

    @Test
    void aHostThatIsNoIpv4LiteralAndANegativeThreadCountAreRefused() {
        // ggml-rpc binds with inet_addr: a host name returned at once as a server that never listened
        // (LlamaException), where RpcServer refuses it as the caller's mistake (TODO R9)
        IllegalArgumentException host = assertThrows(
                IllegalArgumentException.class, () -> FfmRpcServer.serve("localhost", 0, 1, null, "CPU"));
        assertThat(host.getMessage(), containsString("IPv4 literal"));
        IllegalArgumentException threads = assertThrows(
                IllegalArgumentException.class, () -> FfmRpcServer.serve("127.0.0.1", 0, -1, null, "CPU"));
        assertThat(threads.getMessage(), containsString("threads"));
        for (int port : new int[] {-1, 65536}) {
            IllegalArgumentException outside = assertThrows(
                    IllegalArgumentException.class, () -> FfmRpcServer.serve("127.0.0.1", port, 1, null, "CPU"));
            assertThat(outside.getMessage(), containsString("between 0 and 65535"));
        }
        assertThat(FfmRpcServer.isListening(), is(false));
    }
}
