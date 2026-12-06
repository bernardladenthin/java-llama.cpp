// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.loader;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.TimeUnit;
import net.ladenthin.llama.ClaudeGenerated;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

@ClaudeGenerated(
        purpose = "Pin that the loader on Android names the llama-android AAR when no library could be loaded"
                + " from the app's native-library directory, instead of trying the natives jars: their libjllama"
                + " carries no run path and bionic resolves its siblings and the CPU modules by soname, so an"
                + " extracted copy cannot load (TODO Ld9). A child JVM sets java.runtime.name, which OSInfo reads"
                + " to recognise ART and which cannot be given with -D.")
public class AndroidNativesJarTest {

    private static String read(InputStream in) throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        byte[] buffer = new byte[8192];
        int n;
        while ((n = in.read(buffer)) > 0) {
            out.write(buffer, 0, n);
        }
        return new String(out.toByteArray(), StandardCharsets.UTF_8);
    }

    @Timeout(value = 120, unit = TimeUnit.SECONDS)
    @Test
    public void onAndroidTheLoaderNamesTheAarInsteadOfExtractingANativesJar() throws Exception {
        List<String> command = new ArrayList<>();
        command.add(new File(System.getProperty("java.home"), "bin/java").getPath());
        command.add("-cp");
        command.add(System.getProperty("java.class.path"));
        command.add(Child.class.getName());
        Process child = new ProcessBuilder(command).redirectErrorStream(true).start();
        String output = read(child.getInputStream());
        assertTrue(child.waitFor(60, TimeUnit.SECONDS), output);
        assertEquals(0, child.exitValue(), "the child JVM failed:\n" + output);
        assertTrue(output.contains("refused: "), output);
        assertTrue(output.contains("llama-android AAR"), output);
        assertTrue(output.contains("cannot be loaded from the classpath"), output);
    }

    /** What the child JVM runs: the load as an Android runtime, which has to be refused by name. */
    public static final class Child {
        private Child() {}

        public static void main(String[] args) {
            System.setProperty("java.runtime.name", "Android Runtime");
            try {
                LlamaLoader.initialize();
                System.out.println("loaded: the loader did not see an Android runtime");
            } catch (UnsatisfiedLinkError e) {
                System.out.println("refused: " + e.getMessage());
            }
        }
    }
}
