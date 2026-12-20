// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.server;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.containsString;
import static org.hamcrest.Matchers.empty;
import static org.hamcrest.Matchers.greaterThan;
import static org.hamcrest.Matchers.hasSize;
import static org.hamcrest.Matchers.is;
import static org.hamcrest.Matchers.startsWith;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.io.IOException;
import java.net.HttpURLConnection;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.URL;
import java.net.UnknownHostException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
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

    /**
     * TODO N4: a server started with {@code --port 0} listens on a port the system picked, and nothing said
     * which; a caller had to probe for a free port, which another program can take before the server binds it.
     */
    @Test
    public void aServerStartedOnPortZeroNamesTheAddressItListensOn(@TempDir Path dir) throws IOException {
        assumeTrue(
                NativeLibraryPresence.onClasspath(), "libjllama not on classpath - skipping NativeServerTakenPortTest");
        Path models = Files.createDirectories(dir.resolve("models"));
        NativeServer server = new NativeServer("--host", "127.0.0.1", "--port", "0", "--models-dir", models.toString());
        assertThat(server.getListeningAddresses(), is(empty()));
        try (NativeServer started = server.start()) {
            List<String> addresses = started.getListeningAddresses();
            assertThat(addresses, hasSize(1));
            String prefix = "http://" + loopbackName() + ":";
            assertThat(addresses.get(0), startsWith(prefix));
            int port = Integer.parseInt(addresses.get(0).substring(prefix.length()));
            assertThat(port, greaterThan(0));
            HttpURLConnection health =
                    (HttpURLConnection) new URL("http://127.0.0.1:" + port + "/health").openConnection();
            assertThat(health.getResponseCode(), is(200));
            health.disconnect();
        }
        assertThat(server.getListeningAddresses(), is(empty()));
    }

    /**
     * The host a server bound to 127.0.0.1 names itself by: {@code localhost} when that name resolves to
     * 127.0.0.1, since llama.cpp b13406 (#34847), else the address.
     *
     * @return {@code localhost} or {@code 127.0.0.1}
     */
    static String loopbackName() {
        try {
            for (InetAddress address : InetAddress.getAllByName("localhost")) {
                if ("127.0.0.1".equals(address.getHostAddress())) {
                    return "localhost";
                }
            }
        } catch (UnknownHostException e) {
            return "127.0.0.1";
        }
        return "127.0.0.1";
    }
}
