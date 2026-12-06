// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.server;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.containsString;
import static org.hamcrest.Matchers.is;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.io.IOException;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.nio.file.Files;
import java.nio.file.Path;
import net.ladenthin.llama.ClaudeGenerated;
import net.ladenthin.llama.exception.LlamaException;
import net.ladenthin.llama.loader.NativeLibraryPresence;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * A {@link NativeServer} whose port another program holds fails its {@link NativeServer#start()}, and the next
 * one starts. Until 2026-12-06 {@code start()} returned before the server had bound its port: the server ended
 * a moment later, {@code isRunning()} said so only afterwards, and the next {@code start()} in the process was
 * refused as "another NativeServer is already running" (TODO N4). Router mode over an empty model directory,
 * so no model is needed.
 */
@ClaudeGenerated(
        purpose = "Pin that NativeServer.start() fails for a port another socket holds, naming the address, "
                + "and that the next start in the same process is not refused as a second server.")
public class NativeServerTakenPortTest {

    @Test
    public void aServerWhosePortIsTakenFailsItsStartAndTheNextOneStarts(@TempDir Path dir) throws IOException {
        assumeTrue(
                NativeLibraryPresence.onClasspath(), "libjllama not on classpath - skipping NativeServerTakenPortTest");
        Path models = Files.createDirectories(dir.resolve("models"));
        int port;
        try (ServerSocket taken = new ServerSocket(0, 50, InetAddress.getByName("127.0.0.1"))) {
            port = taken.getLocalPort();
            NativeServer refused = new NativeServer(
                    "--host", "127.0.0.1", "--port", Integer.toString(port), "--models-dir", models.toString());
            LlamaException e = assertThrows(LlamaException.class, refused::start);
            assertThat(e.getMessage(), containsString("127.0.0.1:" + port));
            assertThat(refused.isRunning(), is(false));
        }
        int freePort;
        try (ServerSocket probe = new ServerSocket(0, 50, InetAddress.getByName("127.0.0.1"))) {
            freePort = probe.getLocalPort();
        }
        try (NativeServer next = new NativeServer(
                        "--host", "127.0.0.1", "--port", Integer.toString(freePort), "--models-dir", models.toString())
                .start()) {
            assertThat(next.isRunning(), is(true));
        }
    }
}
