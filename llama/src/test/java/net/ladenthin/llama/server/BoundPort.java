// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.server;

import java.util.List;
import net.ladenthin.llama.ClaudeGenerated;

/**
 * The port a {@link NativeServer} started with {@code --port 0} listens on. The tests start their servers so and
 * read the port back: a port a probe found free could be taken by another program -- a test running in
 * parallel -- before the server bound it (TODO X1-13).
 */
@ClaudeGenerated(
        purpose = "Read the port a NativeServer started with --port 0 bound, so no test races another "
                + "program for a port a probe found free.")
final class BoundPort {

    private BoundPort() {}

    /**
     * The port of the first address the server listens on.
     *
     * @param server a running server
     * @return the port
     */
    static int of(NativeServer server) {
        List<String> addresses = server.getListeningAddresses();
        if (addresses.isEmpty()) {
            throw new IllegalStateException("the server listens on no address");
        }
        String first = addresses.get(0);
        return Integer.parseInt(first.substring(first.lastIndexOf(':') + 1));
    }
}
