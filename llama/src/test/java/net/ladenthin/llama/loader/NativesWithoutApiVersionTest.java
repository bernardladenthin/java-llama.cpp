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
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.TimeUnit;
import net.ladenthin.llama.ClaudeGenerated;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.api.io.TempDir;

@ClaudeGenerated(
        purpose = "Pin that LlamaModel initializes over a native library that predates jllama_api_version: its "
                + "static block asked the library for its version unconditionally, and a library without the "
                + "entry point made the class unusable (UnsatisfiedLinkError in the initializer). A stand-in "
                + "library that exports JNI_OnLoad only is loaded through lib.path in a child JVM.")
public class NativesWithoutApiVersionTest {

    private static final String SOURCE =
            "int JNI_OnLoad(void *vm, void *reserved) { (void) vm; (void) reserved; " + "return 0x00010008; }\n";

    private static String read(InputStream in) throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        byte[] buffer = new byte[8192];
        int n;
        while ((n = in.read(buffer)) > 0) {
            out.write(buffer, 0, n);
        }
        return new String(out.toByteArray(), StandardCharsets.UTF_8);
    }

    private static boolean run(List<String> command, StringBuilder output) throws IOException, InterruptedException {
        Process process = new ProcessBuilder(command).redirectErrorStream(true).start();
        String text = read(process.getInputStream());
        output.append(text);
        if (!process.waitFor(120, TimeUnit.SECONDS)) {
            process.destroyForcibly();
            return false;
        }
        return process.exitValue() == 0;
    }

    @Timeout(value = 300, unit = TimeUnit.SECONDS)
    @Test
    public void llamaModelInitializesOverNativesWithoutTheApiVersion(@TempDir Path dir) throws Exception {
        String name = OSInfo.getOSName();
        assumeTrue("Linux".equals(name) || "Mac".equals(name), "builds the stand-in library with cc: " + name);
        Path source = dir.resolve("jllama.c");
        Files.write(source, SOURCE.getBytes(StandardCharsets.US_ASCII));
        Path natives = Files.createDirectory(dir.resolve("natives"));
        String library = "Mac".equals(name) ? "libjllama.dylib" : "libjllama.so";
        StringBuilder compilerOutput = new StringBuilder();
        boolean built;
        try {
            built = run(
                    Arrays.asList(
                            "cc",
                            "Mac".equals(name) ? "-dynamiclib" : "-shared",
                            "-fPIC",
                            "-o",
                            natives.resolve(library).toString(),
                            source.toString()),
                    compilerOutput);
        } catch (IOException e) {
            built = false;
            compilerOutput.append(e);
        }
        assumeTrue(built, "no C compiler to build the stand-in library: " + compilerOutput);

        List<String> command = new ArrayList<>();
        command.add(new File(System.getProperty("java.home"), "bin/java").getPath());
        command.add("-cp");
        command.add(System.getProperty("java.class.path"));
        command.add("-D" + LlamaSystemProperties.PREFIX + ".lib.path=" + natives);
        command.add(Child.class.getName());
        StringBuilder output = new StringBuilder();
        boolean ok = run(command, output);
        assertTrue(ok, "the child JVM failed:\n" + output);
        assertTrue(output.toString().contains("llamaModelInitialized=true"), output.toString());
        assertEquals(-1, output.indexOf("UnsatisfiedLinkError"), output.toString());
    }

    /** What the child JVM runs: initializes {@code LlamaModel} over the stand-in library. */
    public static final class Child {
        private Child() {}

        public static void main(String[] args) throws Exception {
            Class.forName("net.ladenthin.llama.LlamaModel");
            System.out.println("llamaModelInitialized=true");
        }
    }
}
