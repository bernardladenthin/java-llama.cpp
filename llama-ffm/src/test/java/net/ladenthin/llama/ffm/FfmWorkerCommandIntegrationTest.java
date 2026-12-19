// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
package net.ladenthin.llama.ffm;

import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.attribute.PosixFilePermissions;
import java.time.Duration;
import java.util.Arrays;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.DisabledOnOs;
import org.junit.jupiter.api.condition.OS;
import org.junit.jupiter.api.io.TempDir;

/**
 * {@link FfmNativeServer#setWorkerCommand(List)} and {@link FfmNativeServer#setWorkerCommand(String)} reach the
 * router: it spawns its model worker with the command, each token as it is (TODO AB12). The worker is a script
 * under a directory with a space in its name that writes its arguments and exits; POSIX only.
 */
@DisabledOnOs(OS.WINDOWS)
class FfmWorkerCommandIntegrationTest {

    @Test
    void theRouterSpawnsItsWorkerWithTheCommandItWasGiven(@TempDir Path tmp) throws Exception {
        Path model = FfmTestSupport.assumeModel();
        Path dir = Files.createDirectories(tmp.resolve("worker dir"));
        Path models = Files.createDirectories(dir.resolve("models"));
        Files.copy(model, models.resolve("tiny.gguf"));

        Path listArgs = dir.resolve("list-args");
        Path listWorker = script(dir.resolve("the worker.sh"), listArgs);
        FfmNativeServer.setWorkerCommand(Arrays.asList(listWorker.toString(), "--note", "two words"));
        try {
            List<String> args = workerArguments(models, listArgs);
            assertTrue(args.size() >= 2, args.toString());
            assertEquals("--note", args.get(0));
            assertEquals("two words", args.get(1));

            // the string form splits at whitespace, so its script lives under a path without spaces
            Path plainDir = Files.createDirectories(tmp.resolve("plain"));
            Path stringArgs = plainDir.resolve("string-args");
            Path stringWorker = script(plainDir.resolve("worker.sh"), stringArgs);
            FfmNativeServer.setWorkerCommand(stringWorker + " --from string");
            List<String> split = workerArguments(models, stringArgs);
            assertTrue(split.size() >= 2, split.toString());
            assertEquals("--from", split.get(0));
            assertEquals("string", split.get(1));
        } finally {
            FfmNativeServer.setWorkerCommand(List.of());
        }
        assertThrows(IllegalArgumentException.class, () -> FfmNativeServer.setWorkerCommand(Arrays.asList("java", "")));
    }

    private static Path script(Path path, Path args) throws Exception {
        Files.write(
                path,
                ("#!/bin/sh\nfor a in \"$@\"; do echo \"$a\"; done > '" + args + ".part'\nmv '" + args + ".part' '"
                                + args + "'\nexit 1\n")
                        .getBytes(UTF_8));
        Files.setPosixFilePermissions(path, PosixFilePermissions.fromString("rwx------"));
        return path;
    }

    /** Starts a router over {@code models}, asks it to load the model, and reads what its worker wrote. */
    private static List<String> workerArguments(Path models, Path args) throws Exception {
        try (FfmNativeServer server = FfmNativeServer.start(
                "--host", "127.0.0.1", "--port", "0", "--models-dir", models.toString())) {
            String address = server.getListeningAddresses().get(0);
            HttpClient client = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(5)).build();
            HttpRequest load = HttpRequest.newBuilder(URI.create(address + "/models/load"))
                    .timeout(Duration.ofSeconds(30))
                    .POST(HttpRequest.BodyPublishers.ofString("{\"model\":\"tiny\"}"))
                    .header("Content-Type", "application/json")
                    .build();
            long deadline = System.nanoTime() + Duration.ofSeconds(30).toNanos();
            int status = -1;
            while (status != 200 && System.nanoTime() < deadline) {
                status = client.send(load, HttpResponse.BodyHandlers.ofString()).statusCode();
                if (status != 200) {
                    Thread.sleep(50);
                }
            }
            assertEquals(200, status, "the router never took the load");
            while (!Files.exists(args) && System.nanoTime() < deadline) {
                Thread.sleep(20);
            }
        }
        assertTrue(Files.exists(args), "the router did not start the worker");
        return Files.readAllLines(args, UTF_8);
    }
}
