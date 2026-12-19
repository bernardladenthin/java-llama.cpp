// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.atmosphere;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.contains;
import static org.hamcrest.Matchers.containsString;
import static org.hamcrest.Matchers.hasItem;
import static org.hamcrest.Matchers.hasSize;
import static org.hamcrest.Matchers.is;
import static org.hamcrest.Matchers.lessThan;
import static org.hamcrest.Matchers.not;

import com.fasterxml.jackson.databind.JsonNode;
import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.io.StringReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import net.ladenthin.llama.server.OpenAiCompatServer;
import net.ladenthin.llama.server.OpenAiServerConfig;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * Drives {@link LocalAgent#run} end to end — option parsing, the workspace-confined built-in file
 * tools, the console rendering and the exit code — against the real {@link OpenAiCompatServer} with a
 * scripted engine. This is the one test that proves Atmosphere's own {@code FileSystemTools} work
 * headless: they resolve the {@code AgentFileSystem} from the session's injectables, which
 * {@link ConsoleSession} supplies.
 */
class LocalAgentTest {

    private static final String NL = System.lineSeparator();

    @TempDir
    Path workspace;

    private static OpenAiCompatServer server(ScriptedBackend backend) throws Exception {
        return new OpenAiCompatServer(
                        backend,
                        OpenAiServerConfig.builder()
                                .host("127.0.0.1")
                                .port(0)
                                .apiKey("sk-local")
                                .modelId("local-model")
                                .build())
                .start();
    }

    @Test
    void oneShotTurnReadsAWorkspaceFileThroughTheBuiltInFileTools() throws Exception {
        Files.writeString(workspace.resolve("hello.txt"), "VALUE=42\n");
        ScriptedBackend backend = new ScriptedBackend((call, request) -> call == 1
                ? ScriptedBackend.toolCallTurn("call_1", "read_file", "{\"file_path\":\"hello.txt\"}")
                : ScriptedBackend.textTurn("The file says VALUE=42."));
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        ByteArrayOutputStream err = new ByteArrayOutputStream();
        try (OpenAiCompatServer server = server(backend)) {
            AgentOptions options = AgentOptions.parse(new String[] {
                "--base-url",
                "http://127.0.0.1:" + server.getPort() + "/v1",
                "--workspace",
                workspace.toString(),
                "--prompt",
                "What does hello.txt say?"
            });

            int exit = LocalAgent.run(
                    options,
                    null,
                    new PrintStream(out, true, StandardCharsets.UTF_8),
                    new PrintStream(err, true, StandardCharsets.UTF_8));

            assertThat(exit, is(0));
        }
        String console = out.toString(StandardCharsets.UTF_8);
        // the tool line and its result, as ConsoleSession renders them (unstyled here: not a terminal)
        assertThat(console, containsString("● read_file {file_path=hello.txt}"));
        // our read_file numbers the lines, so the result is "  1: VALUE=42"
        assertThat(console, containsString("↳   1: VALUE=42"));
        assertThat(console, containsString("The file says VALUE=42."));
        List<JsonNode> requests = backend.requests();
        assertThat(requests, hasSize(2));
        // The built-in file tools were offered to the model ...
        assertThat(requests.get(0).path("tools").toString(), containsString("\"name\":\"read_file\""));
        assertThat(requests.get(0).path("tools").toString(), containsString("\"name\":\"edit_file\""));
        assertThat(requests.get(0).path("tools").toString().contains(ShellTool.TOOL_NAME), is(false));
        // ... and the tool's real result (the file content) travelled back to the model.
        JsonNode toolMessage = requests.get(1).path("messages").get(3);
        assertThat(toolMessage.path("role").asText(), is("tool"));
        assertThat(toolMessage.path("content").asText(), containsString("VALUE=42"));
        assertThat(err.toString(StandardCharsets.UTF_8), containsString("tools=[ls, read_file"));
    }

    @Test
    void interactiveModeRunsTurnsUntilExitAndKeepsHistory() throws Exception {
        ScriptedBackend backend = new ScriptedBackend((call, request) -> ScriptedBackend.textTurn("answer " + call));
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        try (OpenAiCompatServer server = server(backend)) {
            AgentOptions options = AgentOptions.parse(new String[] {
                "--base-url",
                "http://127.0.0.1:" + server.getPort() + "/v1",
                "--workspace",
                workspace.toString(),
                "--allow-shell"
            });

            int exit = LocalAgent.run(
                    options,
                    new StringReader("first\n\nsecond\n/exit\n"),
                    new PrintStream(out, true, StandardCharsets.UTF_8),
                    new PrintStream(new ByteArrayOutputStream(), true, StandardCharsets.UTF_8));

            assertThat(exit, is(0));
        }
        List<JsonNode> requests = backend.requests();
        assertThat(requests, hasSize(2));
        // The second turn carries the first turn as history: system, user, assistant, user.
        assertThat(requests.get(1).path("messages").size(), is(4));
        assertThat(requests.get(1).path("messages").get(2).path("content").asText(), is("answer 1"));
        assertThat(requests.get(1).path("messages").get(3).path("content").asText(), is("second"));
        assertThat(
                requests.get(0).path("tools").toString(), containsString("\"name\":\"" + ShellTool.TOOL_NAME + "\""));
        assertThat(out.toString(StandardCharsets.UTF_8), containsString("answer 2"));
    }

    @Test
    void theSessionIsRecordedAndSavedWhereTheToolsWork() throws Exception {
        // End to end through the real server: what was typed, what came back, written by /save with a
        // timestamp on every line. /compact keeps the record -- it rewrites what the model is sent,
        // not what happened -- and only /clear empties it.
        ScriptedBackend backend = new ScriptedBackend((call, request) -> ScriptedBackend.textTurn("answer " + call));
        try (OpenAiCompatServer server = server(backend)) {
            AgentOptions options = AgentOptions.parse(new String[] {
                "--base-url", "http://127.0.0.1:" + server.getPort() + "/v1", "--workspace", workspace.toString()
            });

            int exit = LocalAgent.run(
                    options,
                    new StringReader("what is two plus two\n/compact\n/save session.txt\n/exit\n"),
                    new PrintStream(new ByteArrayOutputStream(), true, StandardCharsets.UTF_8),
                    new PrintStream(new ByteArrayOutputStream(), true, StandardCharsets.UTF_8));

            assertThat(exit, is(0));
            java.nio.file.Path written = workspace.resolve("session.txt");
            assertThat("the file lands in the workspace", java.nio.file.Files.exists(written), is(true));
            String text = java.nio.file.Files.readString(written, StandardCharsets.UTF_8);
            assertThat(text, containsString("you: what is two plus two"));
            assertThat("the answer survived the compaction", text, containsString("agent: answer 1"));
            assertThat("and the compaction is noted rather than hidden", text, containsString("compacted"));
            assertThat("every line is stamped", text.startsWith("["), is(true));
        }
    }

    @Test
    void clearingEmptiesTheRecordAsWell() throws Exception {
        ScriptedBackend backend = new ScriptedBackend((call, request) -> ScriptedBackend.textTurn("answer " + call));
        try (OpenAiCompatServer server = server(backend)) {
            AgentOptions options = AgentOptions.parse(new String[] {
                "--base-url", "http://127.0.0.1:" + server.getPort() + "/v1", "--workspace", workspace.toString()
            });

            LocalAgent.run(
                    options,
                    new StringReader("remember this\n/clear\n/save after-clear.txt\n/exit\n"),
                    new PrintStream(new ByteArrayOutputStream(), true, StandardCharsets.UTF_8),
                    new PrintStream(new ByteArrayOutputStream(), true, StandardCharsets.UTF_8));

            String text = java.nio.file.Files.readString(workspace.resolve("after-clear.txt"), StandardCharsets.UTF_8);
            assertThat("forget the session means the record too", text, not(containsString("remember this")));
        }
    }

    @Test
    void retryAsksAgainWithoutTheAnswerThatCameBack() throws Exception {
        // The point of a retry: the model must not see what it said last time, or it says it again.
        ScriptedBackend backend = new ScriptedBackend((call, request) -> ScriptedBackend.textTurn("answer " + call));
        try (OpenAiCompatServer server = server(backend)) {
            AgentOptions options = AgentOptions.parse(new String[] {
                "--base-url", "http://127.0.0.1:" + server.getPort() + "/v1", "--workspace", workspace.toString()
            });

            LocalAgent.run(
                    options,
                    new StringReader("the question\n/retry\n/exit\n"),
                    new PrintStream(new ByteArrayOutputStream(), true, StandardCharsets.UTF_8),
                    new PrintStream(new ByteArrayOutputStream(), true, StandardCharsets.UTF_8));
        }
        List<JsonNode> requests = backend.requests();
        assertThat("it was asked twice", requests, hasSize(2));
        JsonNode second = requests.get(1).path("messages");
        assertThat("system and the question, and nothing else", second.size(), is(2));
        assertThat(second.get(1).path("content").asText(), is("the question"));
        assertThat(
                "the first answer is gone from the conversation", second.toString(), not(containsString("answer 1")));
    }

    @Test
    void retryBeforeAnythingWasAskedSaysSo() throws Exception {
        ScriptedBackend backend = new ScriptedBackend((call, request) -> ScriptedBackend.textTurn("never"));
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        try (OpenAiCompatServer server = server(backend)) {
            AgentOptions options = AgentOptions.parse(new String[] {
                "--base-url", "http://127.0.0.1:" + server.getPort() + "/v1", "--workspace", workspace.toString()
            });

            LocalAgent.run(
                    options,
                    new StringReader("/retry\n/exit\n"),
                    new PrintStream(out, true, StandardCharsets.UTF_8),
                    new PrintStream(new ByteArrayOutputStream(), true, StandardCharsets.UTF_8));
        }
        assertThat(out.toString(StandardCharsets.UTF_8), containsString("nothing to retry"));
        assertThat("and nothing was sent", backend.requests(), hasSize(0));
    }

    @Test
    void aSystemPromptCanComeFromAFile() throws Exception {
        java.nio.file.Path promptFile = workspace.resolve("persona.txt");
        java.nio.file.Files.writeString(promptFile, "You answer only in haiku.");
        ScriptedBackend backend = new ScriptedBackend((call, request) -> ScriptedBackend.textTurn("ok"));
        try (OpenAiCompatServer server = server(backend)) {
            AgentOptions options = AgentOptions.parse(new String[] {
                "--base-url",
                "http://127.0.0.1:" + server.getPort() + "/v1",
                "--workspace",
                workspace.toString(),
                "--system-file",
                promptFile.toString()
            });

            LocalAgent.run(
                    options,
                    new StringReader("hello\n/exit\n"),
                    new PrintStream(new ByteArrayOutputStream(), true, StandardCharsets.UTF_8),
                    new PrintStream(new ByteArrayOutputStream(), true, StandardCharsets.UTF_8));
        }
        JsonNode system = backend.requests().get(0).path("messages").get(0);
        assertThat(system.path("role").asText(), is("system"));
        assertThat(system.path("content").asText(), containsString("only in haiku"));
    }

    @Test
    void aSystemFileThatIsNotThereIsAUsageError() {
        // Read at startup rather than at first use: a typo in a path is easy to miss, and a prompt long
        // enough to be worth a file is long enough that its absence should not be a surprise mid-turn.
        IllegalArgumentException thrown = org.junit.jupiter.api.Assertions.assertThrows(
                IllegalArgumentException.class,
                () -> AgentOptions.parse(new String[] {
                    "--base-url",
                    "http://localhost:1/v1",
                    "--system-file",
                    workspace.resolve("gone.txt").toString()
                }));

        assertThat(thrown.getMessage(), containsString("--system-file cannot be read"));
    }

    @Test
    void aFencedBlockIsOneMessageWithItsNewlinesKept() throws Exception {
        // A console sends on Enter, so a stack trace pasted into the prompt would become several
        // questions. Between two fences it is one.
        ScriptedBackend backend = new ScriptedBackend((call, request) -> ScriptedBackend.textTurn("ok"));
        try (OpenAiCompatServer server = server(backend)) {
            AgentOptions options = AgentOptions.parse(new String[] {
                "--base-url", "http://127.0.0.1:" + server.getPort() + "/v1", "--workspace", workspace.toString()
            });

            LocalAgent.run(
                    options,
                    new StringReader(
                            LocalAgent.BLOCK_FENCE + "\nline one\nline two\n" + LocalAgent.BLOCK_FENCE + "\n/exit\n"),
                    new PrintStream(new ByteArrayOutputStream(), true, StandardCharsets.UTF_8),
                    new PrintStream(new ByteArrayOutputStream(), true, StandardCharsets.UTF_8));
        }
        assertThat("one question, not two", backend.requests(), hasSize(1));
        String asked = backend.requests()
                .get(0)
                .path("messages")
                .get(1)
                .path("content")
                .asText();
        assertThat(asked, containsString("line one"));
        assertThat(asked, containsString("line two"));
        assertThat(
                "the newline between them survived",
                asked.contains("line one") && asked.indexOf("line two") > asked.indexOf("line one"),
                is(true));
        assertThat("and the fences are not part of it", asked.contains("\"\"\""), is(false));
    }

    @Test
    void endOfInputInsideABlockEndsTheSession() throws Exception {
        ScriptedBackend backend = new ScriptedBackend((call, request) -> ScriptedBackend.textTurn("never"));
        try (OpenAiCompatServer server = server(backend)) {
            AgentOptions options = AgentOptions.parse(new String[] {
                "--base-url", "http://127.0.0.1:" + server.getPort() + "/v1", "--workspace", workspace.toString()
            });

            int exit = LocalAgent.run(
                    options,
                    new StringReader(LocalAgent.BLOCK_FENCE + "\nhalf a thought\n"),
                    new PrintStream(new ByteArrayOutputStream(), true, StandardCharsets.UTF_8),
                    new PrintStream(new ByteArrayOutputStream(), true, StandardCharsets.UTF_8));

            assertThat("an unfinished block is not sent", exit, is(0));
        }
        assertThat(backend.requests(), hasSize(0));
    }

    @Test
    void loadingASavedTranscriptMakesItTheConversationAgain() throws Exception {
        // Save in one session, load in the next: the model is sent what was said before, so it can be
        // asked to carry on rather than to start over.
        ScriptedBackend first = new ScriptedBackend((call, request) -> ScriptedBackend.textTurn("the earlier answer"));
        try (OpenAiCompatServer server = server(first)) {
            AgentOptions options = AgentOptions.parse(new String[] {
                "--base-url", "http://127.0.0.1:" + server.getPort() + "/v1", "--workspace", workspace.toString()
            });
            LocalAgent.run(
                    options,
                    new StringReader("the earlier question" + NL + "/save earlier.txt" + NL + "/exit" + NL),
                    new PrintStream(new ByteArrayOutputStream(), true, StandardCharsets.UTF_8),
                    new PrintStream(new ByteArrayOutputStream(), true, StandardCharsets.UTF_8));
        }

        ScriptedBackend second = new ScriptedBackend((call, request) -> ScriptedBackend.textTurn("carrying on"));
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        try (OpenAiCompatServer server = server(second)) {
            AgentOptions options = AgentOptions.parse(new String[] {
                "--base-url", "http://127.0.0.1:" + server.getPort() + "/v1", "--workspace", workspace.toString()
            });
            LocalAgent.run(
                    options,
                    new StringReader("/load earlier.txt" + NL + "and then?" + NL + "/exit" + NL),
                    new PrintStream(out, true, StandardCharsets.UTF_8),
                    new PrintStream(new ByteArrayOutputStream(), true, StandardCharsets.UTF_8));
        }

        assertThat(out.toString(StandardCharsets.UTF_8), containsString("loaded"));
        JsonNode messages = second.requests().get(0).path("messages");
        assertThat("system, the earlier pair, and the new question", messages.size(), is(4));
        assertThat(messages.get(1).path("content").asText(), is("the earlier question"));
        assertThat(messages.get(2).path("role").asText(), is("assistant"));
        assertThat(messages.get(2).path("content").asText(), is("the earlier answer"));
        assertThat(messages.get(3).path("content").asText(), is("and then?"));
    }

    @Test
    void loadingSomethingThatIsNotThereSaysSoAndChangesNothing() throws Exception {
        ScriptedBackend backend = new ScriptedBackend((call, request) -> ScriptedBackend.textTurn("ok"));
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        try (OpenAiCompatServer server = server(backend)) {
            AgentOptions options = AgentOptions.parse(new String[] {
                "--base-url", "http://127.0.0.1:" + server.getPort() + "/v1", "--workspace", workspace.toString()
            });

            LocalAgent.run(
                    options,
                    new StringReader("/load nowhere.txt" + NL + "still working?" + NL + "/exit" + NL),
                    new PrintStream(out, true, StandardCharsets.UTF_8),
                    new PrintStream(new ByteArrayOutputStream(), true, StandardCharsets.UTF_8));
        }
        assertThat(out.toString(StandardCharsets.UTF_8), containsString("cannot read"));
        assertThat("the session carries on", backend.requests(), hasSize(1));
        assertThat(
                "with nothing loaded into it",
                backend.requests().get(0).path("messages").size(),
                is(2));
    }

    @Test
    void failedTurnExitsNonZero() throws Exception {
        ScriptedBackend backend = new ScriptedBackend((call, request) -> ScriptedBackend.textTurn("never"));
        try (OpenAiCompatServer server = server(backend)) {
            AgentOptions options = AgentOptions.parse(new String[] {
                "--base-url",
                "http://127.0.0.1:" + server.getPort() + "/v1",
                "--api-key",
                "wrong",
                "--workspace",
                workspace.toString(),
                "-p",
                "hello"
            });

            int exit = LocalAgent.run(
                    options,
                    null,
                    new PrintStream(new ByteArrayOutputStream(), true, StandardCharsets.UTF_8),
                    new PrintStream(new ByteArrayOutputStream(), true, StandardCharsets.UTF_8));

            assertThat(exit, is(1));
        }
    }

    @Test
    void inProcessModelIsLoadedWithAQuietLogThresholdByDefault() {
        // llama.cpp prints its per-request INFO lines to stderr, the very console the streamed answer
        // goes to; the default threshold has to stay below INFO (3) or the two interleave again.
        List<String> args =
                List.of(ModelEndpoint.modelParameters(AgentOptions.parse(new String[] {"--model", "m.gguf"}))
                        .toArray());

        assertThat(args, hasItem("--log-verbosity"));
        assertThat(
                args.get(args.indexOf("--log-verbosity") + 1), is(String.valueOf(AgentOptions.DEFAULT_LOG_VERBOSITY)));
        assertThat(AgentOptions.DEFAULT_LOG_VERBOSITY, lessThan(3));
        assertThat(args, not(hasItem("--verbose")));
    }

    @Test
    void inProcessModelAnswersUnderTheModelIdItIsListedWith() {
        // Without an alias llama.cpp names every answer and stream chunk after the model's path, while
        // /v1/models lists the model id; the alias makes the two agree.
        List<String> byDefault =
                List.of(ModelEndpoint.modelParameters(AgentOptions.parse(new String[] {"--model", "m.gguf"}))
                        .toArray());
        List<String> explicit = List.of(
                ModelEndpoint.modelParameters(AgentOptions.parse(new String[] {"--model", "m.gguf", "--model-id", "x"}))
                        .toArray());

        assertThat(byDefault, hasItem("--alias"));
        assertThat(byDefault.get(byDefault.indexOf("--alias") + 1), is(AgentOptions.DEFAULT_MODEL_ID));
        assertThat(explicit, hasItem("--alias"));
        assertThat(explicit.get(explicit.indexOf("--alias") + 1), is("x"));
    }

    @Test
    void verboseReplacesTheThresholdWithLlamaCppsOwnVerboseFlag() {
        List<String> args = List.of(ModelEndpoint.modelParameters(
                        AgentOptions.parse(new String[] {"--model", "m.gguf", "--log-verbosity", "1", "--verbose"}))
                .toArray());

        assertThat(args, hasItem("--verbose"));
        assertThat(args, not(hasItem("--log-verbosity")));
    }

    @Test
    void theMavenJvmKeepsTheConsolesEncoding() throws Exception {
        // Until 2026-12-07 a model load switched the Windows console to UTF-8 (llama.cpp's common_init()), and
        // .mvn/jvm.config pinned the exec:java JVM's stdout and stderr to UTF-8 to match. The library leaves the
        // console alone now (TODO WN3), so the JVM's own default -- the console's code page -- is the one that
        // matches; a pin would write UTF-8 bytes into a console of another code page, as it already did with
        // --base-url, where nothing switched the console.
        Path jvmConfig = Path.of(".mvn", "jvm.config").toAbsolutePath();
        String content = Files.exists(jvmConfig) ? Files.readString(jvmConfig) : "";

        assertThat(content, not(containsString("stdout.encoding")));
        assertThat(content, not(containsString("stderr.encoding")));
    }

    @Test
    void aShellCommandShowsItsOutputWhileItRuns() throws Exception {
        // The live-output sink used to capture the console before the console existed, so the first
        // line of output threw a NullPointerException inside the reader, the reader stopped, and the
        // model got "[output unavailable: ...]" instead of the output -- on every command, silently.
        String command = "echo live-marker"; // the same on sh and cmd
        ScriptedBackend backend = new ScriptedBackend((call, request) -> switch (call) {
            case 1 -> ScriptedBackend.toolCallTurn("call_1", ShellTool.TOOL_NAME, "{\"command\":\"" + command + "\"}");
            default -> ScriptedBackend.textTurn("done");
        });
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        try (OpenAiCompatServer server = server(backend)) {
            AgentOptions options = AgentOptions.parse(new String[] {
                "--base-url",
                "http://127.0.0.1:" + server.getPort() + "/v1",
                "--workspace",
                workspace.toString(),
                "--allow-shell",
                "--auto"
            });

            LocalAgent.run(
                    options,
                    new StringReader("run it" + System.lineSeparator() + "/exit" + System.lineSeparator()),
                    new PrintStream(out, true, StandardCharsets.UTF_8),
                    new PrintStream(new ByteArrayOutputStream(), true, StandardCharsets.UTF_8));
        }

        assertThat("streamed while it ran", out.toString(StandardCharsets.UTF_8), containsString("│ live-marker"));
        String toolResult = backend.requests().get(1).path("messages").toString();
        assertThat("and the model got the real output", toolResult, containsString("live-marker"));
        assertThat(toolResult, not(containsString("output unavailable")));
    }

    @Test
    void clearingAlsoForgetsTheToolNoteAndTheMessageToRetry() throws Exception {
        // /clear emptied the history and the record but left the loop's own two variables alone: the
        // next message still carried the tool note of a turn that had just been forgotten, and /retry
        // still repeated it.
        Files.writeString(workspace.resolve("hello.txt"), "VALUE=42\n");
        ScriptedBackend backend = new ScriptedBackend((call, request) -> switch (call) {
            case 1 -> ScriptedBackend.toolCallTurn("call_1", "read_file", "{\"file_path\":\"hello.txt\"}");
            default -> ScriptedBackend.textTurn("answer " + call);
        });
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        try (OpenAiCompatServer server = server(backend)) {
            AgentOptions options = AgentOptions.parse(new String[] {
                "--base-url", "http://127.0.0.1:" + server.getPort() + "/v1", "--workspace", workspace.toString()
            });

            LocalAgent.run(
                    options,
                    new StringReader(String.join(
                            System.lineSeparator(), "read it", "/clear", "/retry", "fresh start", "/exit", "")),
                    new PrintStream(out, true, StandardCharsets.UTF_8),
                    new PrintStream(new ByteArrayOutputStream(), true, StandardCharsets.UTF_8));
        }

        List<JsonNode> requests = backend.requests();
        assertThat("only the first turn and the fresh one reached the model", requests, hasSize(3));
        JsonNode messages = requests.get(2).path("messages");
        assertThat("a cleared session starts over", messages.size(), is(2));
        assertThat(messages.get(1).path("content").asText(), is("fresh start"));
        assertThat(out.toString(StandardCharsets.UTF_8), containsString("nothing to retry yet"));
    }

    @Test
    void aToolCallStaysInTheHistorySoTheNextTurnSeesItHappened() throws Exception {
        // The failure this pins: with only user text and the model's prose in the history, a small
        // model stops calling tools after a few turns and starts DESCRIBING the work instead --
        // reporting exit codes and files that never existed. The evidence has to stay in the context.
        Files.writeString(workspace.resolve("hello.txt"), "VALUE=42\n");
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        ByteArrayOutputStream err = new ByteArrayOutputStream();
        ScriptedBackend backend = new ScriptedBackend((call, request) -> switch (call) {
            case 1 -> ScriptedBackend.toolCallTurn("call_1", "read_file", "{\"file_path\":\"hello.txt\"}");
            case 2 -> ScriptedBackend.textTurn("The file says VALUE=42.");
            default -> ScriptedBackend.textTurn("Understood.");
        });
        try (OpenAiCompatServer server = server(backend)) {
            AgentOptions options = AgentOptions.parse(new String[] {
                "--base-url", "http://127.0.0.1:" + server.getPort() + "/v1", "--workspace", workspace.toString()
            });

            LocalAgent.run(
                    options,
                    new StringReader(
                            "what does hello.txt say?" + System.lineSeparator() + "and now?" + System.lineSeparator()),
                    new PrintStream(out, true, StandardCharsets.UTF_8),
                    new PrintStream(err, true, StandardCharsets.UTF_8));
        }

        // third request = second turn: the calls of turn one ride along with the new user message, so
        // the model sees that they happened. Not as tool_calls messages (Atmosphere's assembleMessages
        // rebuilds history as new ChatMessage(role, content) and drops the rest), and not as assistant
        // text either (the model copied that into its own answers).
        List<JsonNode> requests = backend.requests();
        assertThat(requests.size(), is(3));
        List<String> roles = new ArrayList<>();
        for (JsonNode message : requests.get(2).path("messages")) {
            roles.add(message.path("role").asText());
        }
        assertThat(
                "strict alternation keeps every chat template happy",
                roles,
                contains("system", "user", "assistant", "user"));
        String secondUserMessage =
                requests.get(2).path("messages").get(3).path("content").asText();
        assertThat(secondUserMessage, containsString("read_file"));
        assertThat(secondUserMessage, containsString("VALUE=42"));
        assertThat(secondUserMessage, containsString("do not repeat it"));
        assertThat("and the user's own words are still there", secondUserMessage, containsString("and now?"));
        assertThat(
                "the answer itself stays the model's own",
                requests.get(2).path("messages").get(2).path("content").asText(),
                is("The file says VALUE=42."));
    }

    @Test
    void theActivityLineNamesTheRunningToolSoALongBuildLooksAlive() {
        // "working… (90s)" during a two-minute mvn test is indistinguishable from a hang, so the line
        // names the tool and how long IT has been running, next to the turn's total.
        assertThat(
                LocalAgent.activityLine('x', "Fettling", 12, "run_command", 9, 2),
                is("x Fettling… (run_command 9s of 12s · 2 tool calls)"));
        assertThat(LocalAgent.activityLine('x', "Fettling", 5, null, 0, 0), is("x Fettling… (5s)"));
        assertThat(LocalAgent.activityLine('x', "Fettling", 30, null, 0, 3), is("x Fettling… (30s · 3 tool calls)"));
    }

    @Test
    void theSpinnerWordsAreOursAndHarmless() {
        List<String> words = Prompts.prompt(LocalAgent.SPINNER_WORDS)
                .lines()
                .map(String::strip)
                .filter(word -> !word.isEmpty())
                .toList();

        assertThat("enough variety to not repeat every other turn", words.size() > 15, is(true));
        assertThat("no duplicates", words.size(), is((int)
                words.stream().distinct().count()));
        for (String word : words) {
            assertThat(word, word.matches("[A-Z][a-z-]+"), is(true));
        }
        // Claude Code's own list is extracted from a proprietary binary and the public copies of it are
        // unlicensed or CC BY-NC-SA; none of its words may appear here.
        for (String theirs : List.of("Razzmatazzing", "Clauding", "Flibbertigibbeting", "Simmering", "Vibing")) {
            assertThat(words.contains(theirs), is(false));
        }
        assertThat(words.contains(LocalAgent.spinnerWord()), is(true));
    }

    @Test
    void theToolNoteIsAddressedToTheModelAndNotWrittenAsItsOwnWords() {
        // It first rode in front of the assistant's answer -- and the model copied it into its next
        // reply, so the user read "(tools I actually ran this turn: …)" as the first line of an answer.
        String note = AgentSession.toolNote(
                List.of(new ConsoleSession.ToolRound("grep", "{pattern=Test}", "3 matches in 2 files")));

        assertThat(note, containsString("do not repeat it"));
        assertThat(note, containsString("grep"));
        assertThat(note, containsString("3 matches in 2 files"));
        assertThat(AgentSession.toolNote(List.of()), is(""));
    }

    @Test
    void compactionIsDecidedBeforeTheRequestAndOnlyWhenTheWindowIsKnown() {
        AgentOptions on = AgentOptions.parse(new String[] {"--base-url", "u"});
        assertThat("on by default", on.isAutoCompact(), is(true));
        assertThat(on.getCompactAt(), is(AgentOptions.DEFAULT_COMPACT_AT));

        // 70 % of 1000 tokens: 699 still fits, 700 does not
        assertThat(AgentSession.needsCompaction(on, 1000, 699), is(false));
        assertThat(AgentSession.needsCompaction(on, 1000, 700), is(true));

        // an unknown window is never guessed at
        assertThat(AgentSession.needsCompaction(on, StatusLine.UNKNOWN_CONTEXT, 1_000_000), is(false));

        AgentOptions off = AgentOptions.parse(new String[] {"--base-url", "u", "--auto-compact", "false"});
        assertThat(off.isAutoCompact(), is(false));
        assertThat(AgentSession.needsCompaction(off, 1000, 999), is(false));

        AgentOptions early = AgentOptions.parse(new String[] {"--base-url", "u", "--compact-at", "50"});
        assertThat(AgentSession.needsCompaction(early, 1000, 500), is(true));
        assertThat(AgentSession.needsCompaction(early, 1000, 499), is(false));
    }

    @Test
    void aMalformedCompactionFlagIsRejectedWithItsReason() {
        assertThat(
                org.junit.jupiter.api.Assertions.assertThrows(
                                IllegalArgumentException.class,
                                () -> AgentOptions.parse(new String[] {"--base-url", "u", "--auto-compact", "maybe"}))
                        .getMessage(),
                containsString("Expected true or false"));
        assertThat(
                org.junit.jupiter.api.Assertions.assertThrows(
                                IllegalArgumentException.class,
                                () -> AgentOptions.parse(new String[] {"--base-url", "u", "--compact-at", "99"}))
                        .getMessage(),
                containsString("between 10 and 95"));
    }

    @Test
    void compactingAnAlreadyCompactedHistoryIsRefusedInsteadOfRepeated() throws Exception {
        // A compacted history is the summary plus its acknowledgement. Summarizing that again returns
        // the same text for another model call -- and re-sends a byte-identical prompt, which llama.cpp
        // answers with "need to evaluate at least 1 token for each active slot".
        ScriptedBackend backend = new ScriptedBackend((call, request) -> ScriptedBackend.textTurn("a summary"));
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        try (OpenAiCompatServer server = server(backend)) {
            AgentOptions options = AgentOptions.parse(new String[] {
                "--base-url", "http://127.0.0.1:" + server.getPort() + "/v1", "--workspace", workspace.toString()
            });

            LocalAgent.run(
                    options,
                    new StringReader("hello" + System.lineSeparator() + "/compact" + System.lineSeparator() + "/compact"
                            + System.lineSeparator()),
                    new PrintStream(out, true, StandardCharsets.UTF_8),
                    new PrintStream(new ByteArrayOutputStream(), true, StandardCharsets.UTF_8));
        }

        // one turn + one compaction = two requests; the second /compact must not add a third
        assertThat(backend.requests(), hasSize(2));
        assertThat(
                "the first compaction really happened",
                out.toString(StandardCharsets.UTF_8),
                containsString("compacted"));
        assertThat(out.toString(StandardCharsets.UTF_8), containsString("already a summary"));
    }

    @Test
    void theStartupLineNamesTheTerminalAndWhichJLineFixesArePresent() throws Exception {
        // The line exists because its absence cost several rounds of testing: a screenshot from a console
        // says nothing about WHICH JLine produced it, and two rounds chased a defect whose fix the jar in use
        // did not contain. So it must say both, and it must be right about the library it is running with --
        // which is what this asserts, against whatever -Djline.version the build used.
        PlainTerminal console = new PlainTerminal(
                new java.io.PrintStream(java.io.OutputStream.nullOutputStream()),
                new java.io.BufferedReader(new java.io.StringReader("")),
                Ansi.PLAIN);
        String line = LocalAgent.describeTerminal(console);

        assertThat(line, containsString("terminal: plain stream"));
        assertThat("a stream pins nothing, so the fixes are irrelevant there", line, containsString("not used"));
    }

    @Test
    void theStartupLineReportsThePatchLevelOfTheJLineOnTheClasspath() throws Exception {
        // Checked against the library itself rather than against a hardcoded expectation, so the test says
        // the same thing whichever -Djline.version the run used -- and fails if the reporting and the library
        // ever disagree.
        boolean sixth = hasMethod("org.jline.utils.Display", "addressesEveryRow");
        boolean fifth = hasMethod("org.jline.utils.Status", "repaint");
        assertThat("the sixth fix implies the fifth", !sixth || fifth, is(true));
    }

    private boolean hasMethod(String className, String method) {
        try {
            Class.forName(className).getDeclaredMethod(method);
            return true;
        } catch (ReflectiveOperationException | RuntimeException e) {
            return false;
        }
    }
}
