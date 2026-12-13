// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.server;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import net.ladenthin.llama.ClaudeGenerated;
import net.ladenthin.llama.loader.NativeLibraryPresence;
import org.junit.jupiter.api.Test;

/**
 * Model-free unit tests for {@link NativeServer#setWorkerCommand(String...)}. The rejections fire
 * <em>before</em> the native library is loaded, so they run on a pure-Java checkout; the case with
 * whitespace in its tokens needs the library and skips without it. The router's spawn through the
 * command is exercised by {@code RouterModeIntegrationTest} and the C++ suite.
 */
@ClaudeGenerated(
        purpose = "Pin setWorkerCommand's validation: empty tokens, null tokens and a null array are "
                + "rejected before any native call; tokens with whitespace are accepted.")
public class NativeServerWorkerCommandTest {

    /**
     * A token with a space or a tab is a token of its own (a JDK under "Program Files", a classpath
     * entry with spaces): the native library keeps the tokens as they are and no longer splits them at
     * whitespace (TODO N8). That it keeps them out of the environment (N9) is the C++ suite's to check:
     * System.getenv is the JVM's snapshot of its start.
     */
    @Test
    public void tokensWithWhitespaceAreAccepted() {
        assumeTrue(NativeLibraryPresence.onClasspath(), "libjllama not on classpath -- skipping");
        try {
            assertDoesNotThrow(() ->
                    NativeServer.setWorkerCommand("C:\\Program Files\\Java\\bin\\java.exe", "-cp", "a b.jar", "x\ty"));
        } finally {
            NativeServer.setWorkerCommand();
        }
    }

    @Test
    public void emptyTokenRejected() {
        assertThrows(IllegalArgumentException.class, () -> NativeServer.setWorkerCommand("java", ""));
    }

    @Test
    public void nullTokenRejected() {
        assertThrows(IllegalArgumentException.class, () -> NativeServer.setWorkerCommand("java", (String) null));
    }

    @Test
    public void nullArrayRejected() {
        assertThrows(NullPointerException.class, () -> NativeServer.setWorkerCommand((String[]) null));
    }
}
