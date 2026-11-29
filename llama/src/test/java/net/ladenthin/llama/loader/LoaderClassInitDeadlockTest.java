// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.loader;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Properties;
import java.util.concurrent.TimeUnit;
import net.ladenthin.llama.ClaudeGenerated;
import net.ladenthin.llama.LlamaModel;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

@ClaudeGenerated(
        purpose = "Pin that loading the library from another class than LlamaModel cannot deadlock against a "
                + "`new LlamaModel` on a second thread: the library's JNI_OnLoad looked up LlamaModel (FindClass "
                + "and GetFieldID, both initialize the class on HotSpot) while the first thread held the loader's "
                + "lock, and LlamaModel's static block on the second thread waited for that lock. A child JVM "
                + "runs the two threads in exactly that order; the parent fails when it does not finish.")
public class LoaderClassInitDeadlockTest {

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
    public void aLoadByAnotherClassDoesNotDeadlockAgainstLlamaModelsStaticBlock() throws Exception {
        assumeTrue(NativeLibraryPresence.onClasspath(), "libjllama not on classpath — skipping the deadlock check");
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
        command.add(Child.class.getName());
        Process child = new ProcessBuilder(command).redirectErrorStream(true).start();
        final String[] collected = {""};
        Thread reader = new Thread(() -> {
            try {
                collected[0] = read(child.getInputStream());
            } catch (IOException e) {
                collected[0] = "reading the child's output failed: " + e;
            }
        });
        reader.start();
        boolean finished = child.waitFor(120, TimeUnit.SECONDS);
        if (!finished) {
            child.destroyForcibly().waitFor(30, TimeUnit.SECONDS);
        }
        reader.join(TimeUnit.SECONDS.toMillis(30));
        String output = collected[0];
        assertTrue(finished, "the child JVM deadlocked (the loading thread and LlamaModel's static block):\n" + output);
        assertEquals(0, child.exitValue(), "the child JVM failed:\n" + output);
        assertTrue(output.contains("secondThreadBlockedOnTheLoader=true"), output);
        assertTrue(output.contains("llamaModelInitialized=true"), output);
    }

    /** What the child JVM runs: the load on this thread, {@code LlamaModel}'s initialization on another. */
    public static final class Child {
        private Child() {}

        private static boolean blockedInTheLoader(Thread thread) {
            if (thread.getState() != Thread.State.BLOCKED) {
                return false;
            }
            for (StackTraceElement frame : thread.getStackTrace()) {
                if (frame.getClassName().equals(LlamaLoader.class.getName())
                        && frame.getMethodName().equals("runOnceOnThisThread")) {
                    return true;
                }
            }
            return false;
        }

        public static void main(String[] args) throws Exception {
            Thread watchdog = new Thread(
                    () -> {
                        try {
                            Thread.sleep(TimeUnit.SECONDS.toMillis(60));
                        } catch (InterruptedException e) {
                            return;
                        }
                        for (java.util.Map.Entry<Thread, StackTraceElement[]> entry :
                                Thread.getAllStackTraces().entrySet()) {
                            System.out.println("thread " + entry.getKey().getName() + " "
                                    + entry.getKey().getState());
                            for (StackTraceElement frame : entry.getValue()) {
                                System.out.println("    at " + frame);
                            }
                        }
                        System.out.flush();
                    },
                    "watchdog");
            watchdog.setDaemon(true);
            watchdog.start();
            final Throwable[] failure = {null};
            Thread second = new Thread(
                    () -> {
                        try {
                            Class.forName("net.ladenthin.llama.LlamaModel");
                        } catch (Throwable t) {
                            failure[0] = t;
                        }
                    },
                    "new-llama-model");
            second.setDaemon(true);
            final boolean[] blocked = {false};
            LlamaLoader.initializeForTesting(() -> {
                second.start();
                long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(30);
                while (!blockedInTheLoader(second) && System.nanoTime() < deadline) {
                    try {
                        Thread.sleep(1);
                    } catch (InterruptedException e) {
                        Thread.currentThread().interrupt();
                        return;
                    }
                }
                blocked[0] = blockedInTheLoader(second);
            });
            System.out.println("secondThreadBlockedOnTheLoader=" + blocked[0]);
            second.join(TimeUnit.SECONDS.toMillis(60));
            if (failure[0] != null) {
                failure[0].printStackTrace(System.out);
            }
            System.out.println("llamaModelInitialized=" + (!second.isAlive() && failure[0] == null));
            System.out.println("linked=" + LlamaModel.getLlamaCppBuildInfo());
        }
    }
}
