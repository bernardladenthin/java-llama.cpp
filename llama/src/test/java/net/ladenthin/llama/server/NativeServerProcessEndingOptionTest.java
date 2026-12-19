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
import java.nio.file.Files;
import java.nio.file.Path;
import net.ladenthin.llama.ClaudeGenerated;
import net.ladenthin.llama.exception.LlamaException;
import net.ladenthin.llama.loader.NativeLibraryPresence;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * llama.cpp's parse prints and calls {@code exit(0)} for the requests of its command-line tools; in the argv of a
 * {@link NativeServer} one of them ended the JVM -- this test's fork -- with status 0. The start refuses them by
 * name now, and the process goes on to start the next server. Router mode over an empty model directory, so no
 * model is needed.
 */
@ClaudeGenerated(
        purpose = "Pin that a NativeServer argv with --help, --version, --list-devices, --cache-list or "
                + "--completion-bash fails its start by name instead of ending the JVM, and that the next start works.")
public class NativeServerProcessEndingOptionTest {

    @ParameterizedTest
    @ValueSource(strings = {"--help", "--version", "--list-devices", "--cache-list", "--completion-bash"})
    public void anOptionThatEndsTheProcessIsRefusedAndTheNextServerStarts(String option, @TempDir Path dir)
            throws IOException {
        assumeTrue(
                NativeLibraryPresence.onClasspath(),
                "libjllama not on classpath - skipping NativeServerProcessEndingOptionTest");
        Path models = Files.createDirectories(dir.resolve("models"));
        NativeServer refused =
                new NativeServer("--host", "127.0.0.1", "--port", "0", "--models-dir", models.toString(), option);
        LlamaException e = assertThrows(LlamaException.class, refused::start);
        assertThat(e.getMessage(), containsString(option + " "));
        assertThat(e.getMessage(), containsString("ends the process"));
        assertThat(refused.isRunning(), is(false));
        try (NativeServer next =
                new NativeServer("--host", "127.0.0.1", "--port", "0", "--models-dir", models.toString()).start()) {
            assertThat(next.isRunning(), is(true));
        }
    }
}
