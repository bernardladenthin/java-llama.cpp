// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.server;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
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
                + "unloaded instead of failed. A child JVM runs main over a file that is no GGUF. And that main "
                + "answers llama-server's command-line requests (--version, --help) and ends with 0.")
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

    /** The exit status and the output (stdout and stderr) of a child JVM running {@code mainClass}. */
    private static final class ChildRun {
        private final boolean finished;
        private final int exitValue;
        private final String output;

        private ChildRun(boolean finished, int exitValue, String output) {
            this.finished = finished;
            this.exitValue = exitValue;
            this.output = output;
        }
    }

    private static ChildRun runMain(Class<?> mainClass, String... args) throws Exception {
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
        command.add(mainClass.getName());
        for (String arg : args) {
            command.add(arg);
        }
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
        return new ChildRun(finished, finished ? child.exitValue() : -1, output[0]);
    }

    @Timeout(value = 300, unit = TimeUnit.SECONDS)
    @Test
    public void aModelThatDoesNotLoadEndsTheProcessWithAnErrorStatus(@TempDir Path dir) throws Exception {
        assumeTrue(NativeLibraryPresence.onClasspath(), "libjllama not on classpath — skipping the exit status check");
        Path broken = Files.write(dir.resolve("broken.gguf"), new byte[4096]);
        ChildRun run = runMain(NativeServer.class, "-m", broken.toString(), "--host", "127.0.0.1", "--port", "0");
        assertTrue(run.finished, "the child JVM did not end after the failed load:\n" + run.output);
        assertNotEquals(0, run.exitValue, "a failed llama-server ended the process with 0:\n" + run.output);
        assertTrue(run.output.contains("llama-server ended with exit code"), run.output);
    }

    /**
     * The command line is llama-server's: its requests print their answer and end the process with 0, as
     * {@code llama-server --version} does. The library refuses them in a {@code NativeServer} a program
     * starts (they would end its JVM); {@code main} is the command line and asks for them through
     * {@link NativeServer#COMMAND_LINE_MARKER}.
     */
    @Timeout(value = 300, unit = TimeUnit.SECONDS)
    @Test
    public void theRequestsOfTheCommandLinePrintTheirAnswerAndEndTheProcess() throws Exception {
        assumeTrue(NativeLibraryPresence.onClasspath(), "libjllama not on classpath — skipping the command line check");
        ChildRun version = runMain(NativeServer.class, "--version");
        assertTrue(version.finished, version.output);
        assertEquals(0, version.exitValue, version.output);
        assertTrue(version.output.contains("version: "), version.output);
        ChildRun help = runMain(NativeServer.class, "--help");
        assertTrue(help.finished, help.output);
        assertEquals(0, help.exitValue, help.output);
        assertTrue(help.output.contains("--models-dir"), help.output);
        // the launcher of the classes jar runs NativeServer.main
        ChildRun launched = runMain(ServerLauncher.class, "--version");
        assertTrue(launched.finished, launched.output);
        assertEquals(0, launched.exitValue, launched.output);
        assertTrue(launched.output.contains("version: "), launched.output);
    }
}
