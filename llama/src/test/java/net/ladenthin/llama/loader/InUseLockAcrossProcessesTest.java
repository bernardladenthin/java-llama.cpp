// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
package net.ladenthin.llama.loader;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.BufferedReader;
import java.io.File;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.nio.channels.FileChannel;
import java.nio.channels.FileLock;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardOpenOption;
import java.nio.file.attribute.FileTime;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.TimeUnit;
import net.ladenthin.llama.ClaudeGenerated;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.api.io.TempDir;

/**
 * The in-use lock across two JVMs (TODO Ld6): a JVM that holds a stale extraction directory keeps another JVM's
 * sweep away from it. Within one JVM the sweep's exclusive lock attempt fails with an
 * {@link java.nio.channels.OverlappingFileLockException} whatever the lock's kind, so only a second process
 * shows that the hold is a shared lock and the sweep's an exclusive one: a shared sweep would take the
 * directory from under the holder, and an exclusive hold would keep every other JVM of the build waiting.
 */
@ClaudeGenerated(
        purpose = "Pin that a stale extraction directory a child JVM holds in use survives a sweep of this JVM, and "
                + "goes once the child exits, and that another JVM can hold it at the same time: the shared hold "
                + "and the exclusive sweep lock across processes.")
public class InUseLockAcrossProcessesTest {

    @Timeout(value = 300, unit = TimeUnit.SECONDS)
    @Test
    public void aDirectoryAnotherJvmHoldsInUseSurvivesTheSweep(@TempDir Path dir) throws Exception {
        Path stale = Files.createDirectory(dir.resolve(LlamaLoader.BACKEND_TEMP_DIR_PREFIX + "cpu-ffff-0007"));
        Files.write(stale.resolve("libjllama.so"), new byte[] {1});
        List<String> command = new ArrayList<>();
        command.add(new File(System.getProperty("java.home"), "bin/java").getPath());
        command.add("-cp");
        command.add(System.getProperty("java.class.path"));
        command.add(Holder.class.getName());
        command.add(stale.toString());
        Process child = new ProcessBuilder(command).redirectErrorStream(true).start();
        try (BufferedReader out =
                        new BufferedReader(new InputStreamReader(child.getInputStream(), StandardCharsets.UTF_8));
                OutputStream in = child.getOutputStream()) {
            String line;
            StringBuilder seen = new StringBuilder();
            while ((line = out.readLine()) != null && !"held".equals(line)) {
                seen.append(line).append('\n');
            }
            assertEquals("held", line, "the child did not hold the directory:\n" + seen);
            // the hold is shared: a second JVM of the build holds the directory next to it (an exclusive hold
            // made every other JVM of the build wait in LlamaLoader.initialize() until the first one exited)
            try (FileChannel channel = FileChannel.open(
                    stale.resolve(LlamaLoader.IN_USE_LOCK), StandardOpenOption.READ, StandardOpenOption.WRITE)) {
                FileLock shared = channel.tryLock(0, Long.MAX_VALUE, true);
                assertNotNull(shared, "the child holds the directory exclusively");
                shared.release();
            }
            Instant now = Instant.now();
            Files.setLastModifiedTime(
                    stale,
                    FileTime.from(now.minus(LlamaLoader.STALE_EXTRACTION_AGE).minusSeconds(1)));
            LlamaLoader.sweep(dir, Collections.<String>emptySet(), now);
            assertTrue(Files.exists(stale.resolve("libjllama.so")), "the sweep deleted a directory in use");
            assertTrue(Files.exists(stale.resolve(LlamaLoader.IN_USE_LOCK)));
            in.write('\n'); // lets the child exit, which releases its lock
            in.flush();
        }
        assertTrue(child.waitFor(120, TimeUnit.SECONDS), "the child did not exit");
        assertEquals(0, child.exitValue());
        LlamaLoader.sweep(dir, Collections.<String>emptySet(), Instant.now());
        assertFalse(Files.exists(stale), "the stale directory stayed after its holder exited");
    }

    /** What the child JVM runs: holds the directory in use until its standard input gives a line. */
    public static final class Holder {
        private Holder() {}

        public static void main(String[] args) throws IOException {
            Path directory = Paths.get(args[0]);
            assertNull(LlamaLoader.holdInUse(directory));
            if (!LlamaLoader.isHeldInUse(directory)) {
                System.out.println("not held");
                System.exit(1);
            }
            System.out.println("held");
            System.out.flush();
            new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8)).readLine();
        }
    }
}
