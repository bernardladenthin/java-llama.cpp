// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.TimeUnit;
import net.ladenthin.llama.exception.LlamaException;
import net.ladenthin.llama.loader.LlamaSystemProperties;
import net.ladenthin.llama.parameters.ModelParameters;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

@ClaudeGenerated(
        purpose = "Pin that the load-progress trampoline checks for a Java exception after every call into the "
                + "callback: without the check CheckJNI warned once per progress report (112 warnings for one "
                + "load), and a callback that threw left its exception pending while the load made further JNI "
                + "calls. A child JVM runs with -Xcheck:jni and the parent reads its warnings.")
public class LoadProgressCheckJniIntegrationTest {

    /** HotSpot's CheckJNI warning for a call whose possible exception nobody checked. */
    private static final String UNCHECKED_WARNING = "JNI call made without checking exceptions";

    /** HotSpot's CheckJNI warning for a JNI call made while an exception is pending. */
    private static final String PENDING_WARNING = "JNI call made with exception pending";

    private static String read(InputStream in) throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        byte[] buffer = new byte[8192];
        int n;
        while ((n = in.read(buffer)) > 0) {
            out.write(buffer, 0, n);
        }
        return new String(out.toByteArray(), StandardCharsets.UTF_8);
    }

    @Timeout(value = 600, unit = TimeUnit.SECONDS)
    @Test
    public void theTrampolineChecksForAnExceptionAfterEveryProgressReport() throws Exception {
        Assumptions.assumeTrue(new File(TestConstants.DRAFT_MODEL_PATH).exists(), "Draft model not found");
        List<String> command = new ArrayList<>();
        command.add(new File(System.getProperty("java.home"), "bin/java").getPath());
        command.add("-Xcheck:jni");
        command.add("-cp");
        command.add(System.getProperty("java.class.path"));
        java.util.Properties properties = System.getProperties();
        for (String name : properties.stringPropertyNames()) {
            if (name.startsWith(LlamaSystemProperties.PREFIX + ".")) {
                command.add("-D" + name + "=" + properties.getProperty(name));
            }
        }
        command.add(Child.class.getName());
        command.add(new File(TestConstants.DRAFT_MODEL_PATH).getAbsolutePath());
        command.add(String.valueOf(Integer.getInteger(TestConstants.PROP_TEST_NGL, TestConstants.DEFAULT_TEST_NGL)));
        Process child = new ProcessBuilder(command).redirectErrorStream(true).start();
        String output = read(child.getInputStream());
        assertTrue(child.waitFor(5, TimeUnit.MINUTES), "the child JVM did not finish:\n" + output);
        assertEquals(0, child.exitValue(), "the child JVM failed:\n" + output);
        assertTrue(output.contains("reported=true"), output);
        assertTrue(output.contains("throwingLoadRefused=true"), output);
        assertFalse(output.contains(UNCHECKED_WARNING), output);
        assertFalse(output.contains(PENDING_WARNING), output);
    }

    /** What the child JVM runs: a load whose callback answers, and one whose callback throws. */
    public static final class Child {
        private Child() {}

        public static void main(String[] args) {
            ModelParameters parameters = new ModelParameters()
                    .setModel(args[0])
                    .setCtxSize(128)
                    .setGpuLayers(Integer.parseInt(args[1]))
                    .setFit(false);
            final int[] reports = {0};
            try (LlamaModel model = new LlamaModel(parameters, progress -> {
                reports[0]++;
                return true;
            })) {
                System.out.println("reported=" + (reports[0] > 0));
            }
            boolean refused = false;
            try (LlamaModel model = new LlamaModel(parameters, progress -> {
                throw new IllegalStateException("this callback cannot report");
            })) {
                System.out.println("a load whose callback threw went on");
            } catch (LlamaException | IllegalStateException e) {
                refused = true;
            }
            System.out.println("throwingLoadRefused=" + refused);
        }
    }
}
