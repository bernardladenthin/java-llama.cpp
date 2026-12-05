// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.server;

import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.net.ServerSocket;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Properties;
import java.util.concurrent.TimeUnit;
import net.ladenthin.llama.ClaudeGenerated;
import net.ladenthin.llama.loader.LlamaSystemProperties;
import net.ladenthin.llama.loader.NativeLibraryPresence;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.api.io.TempDir;

@ClaudeGenerated(
        purpose = "Pin that NativeServer.main ends its process with a non-zero exit status when llama-server "
                + "fails (a model that does not load): it returned normally, so the JVM exited with 0, and a "
                + "router that started it as a model worker read a clean stop and reported the model "
                + "unloaded instead of failed. A child JVM runs main over a file that is no GGUF.")
public class NativeServerMainExitCodeTest {

    private static String read(InputStream in) throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        byte[] buffer = new byte[8192];
        int n;
        while ((n = in.read(buffer)) > 0) {
            out.write(buffer, 0, n);
        }
        return new String(out.toByteArray(), StandardCharsets.UTF_8);
    }

    @Timeout(value = 300, unit = TimeUnit.SECONDS)
    @Test
    public void aModelThatDoesNotLoadEndsTheProcessWithAnErrorStatus(@TempDir Path dir) throws Exception {
        assumeTrue(NativeLibraryPresence.onClasspath(), "libjllama not on classpath — skipping the exit status check");
        Path broken = Files.write(dir.resolve("broken.gguf"), new byte[4096]);
        int port;
        try (ServerSocket socket = new ServerSocket(0)) {
            port = socket.getLocalPort();
        }
        List<String> command = new ArrayList<>();
        command.add(new File(System.getProperty("java.home"), "bin/java").getPath());
        command.add("-cp");
        command.add(System.getProperty("java.class.path"));
        Properties properties = System.getProperties();
        for (String name : properties.stringPropertyNames()) {
            if (name.startsWith(LlamaSystemProperties.PREFIX + ".")) {
                command.add("-D" + name + "=" + properties.getProperty(name));
            }
        }
        command.add(NativeServer.class.getName());
        command.add("-m");
        command.add(broken.toString());
        command.add("--host");
        command.add("127.0.0.1");
        command.add("--port");
        command.add(String.valueOf(port));
        Process child = new ProcessBuilder(command).redirectErrorStream(true).start();
        final String[] output = {""};
        Thread reader = new Thread(() -> {
            try {
                output[0] = read(child.getInputStream());
            } catch (IOException e) {
                output[0] = "reading the child's output failed: " + e;
            }
        });
        reader.start();
        boolean finished = child.waitFor(120, TimeUnit.SECONDS);
        if (!finished) {
            child.destroyForcibly().waitFor(30, TimeUnit.SECONDS);
        }
        reader.join(TimeUnit.SECONDS.toMillis(30));
        assertTrue(finished, "the child JVM did not end after the failed load:\n" + output[0]);
        assertNotEquals(0, child.exitValue(), "a failed llama-server ended the process with 0:\n" + output[0]);
        assertTrue(output[0].contains("llama-server ended with exit code"), output[0]);
    }
}
