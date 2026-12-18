<!--
SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>

SPDX-License-Identifier: MIT
-->

# llama-atmosphere-agent — a local, general-purpose JVM agent on java-llama.cpp

A minimal, copy-and-run **general-purpose agent** for the terminal, the browser and your IDE (think
Claude Code / OpenCode, reduced to the essentials): it reads and edits files, and with `--allow-shell` it runs any command on your
machine — `docker`, `git`, build tools, system information. It runs entirely on the JVM and entirely
offline:

- **Model:** any GGUF served by java-llama.cpp's OpenAI-compatible HTTP surface — either a server
  you start yourself, or the GGUF loaded **in this process**.
- **Agent:** [Atmosphere](https://github.com/Atmosphere/atmosphere)'s built-in OpenAI-compatible
  runtime (`org.atmosphere:atmosphere-ai`): streaming, the model→tool→model loop, and its
  workspace-confined file tools (`ls`, `write_file`, `glob`, `delete`, `rename`). Driven directly
  through `BuiltInAgentRuntime` — no Spring Boot, no `@Agent` scanning; only `--web` adds a servlet
  container (an embedded Jetty).
  `read_file`, `edit_file` and `grep` are this project's own (see [Tools](#tools)), on the same
  workspace-confined filesystem.
- **Shell:** an opt-in `run_command` tool (`--allow-shell`) that runs any command line through the
  system shell (`cmd.exe` on Windows, `sh` elsewhere).
- **Front ends:** one agent session, three ways to use it — see
  [Three front ends](#three-front-ends-on-one-session-console-browser-editor):
  - **terminal** (default): a full console with a pinned status block, or `--plain` for a
    line-oriented one that works when piped or logged; both work over SSH/PuTTY;
  - **browser** (`--web`): Atmosphere's AI console on an embedded Jetty, loopback-only with an access
    token by default; from another machine, open an SSH tunnel;
  - **IDE** (`--acp`): the [Agent Client Protocol](https://agentclientprotocol.com) on stdin/stdout, so
    JetBrains IDEs and Zed (and VS Code through an ACP extension) use it as their chat agent, with
    their own permission dialog for writes and commands.

This folder is a **standalone Maven project**, deliberately *not* a reactor module: CI builds and tests
it against the core of the same checkout. Its version moves in lockstep with the core's (**6.0.0**),
and it ships three ways: on **Maven Central** as `net.ladenthin:llama-atmosphere-agent` (run it with
JBang, no download and no checkout, see below), as a ready-built jar on every release, and as this
folder to copy and run. It runs on the core of its own version; pass `-Dllama.version=…` to try
another, e.g. a `-SNAPSHOT` before a release.

> [!WARNING]
> `--allow-shell` lets the model run **any** command with **your** user's rights. By default it asks
> first (`[y]es / [n]o / [a]uto` per call) and only writes and commands are gated — but `--auto`, and
> the `[a]` answer, turn that off for the rest of the session. Point `--workspace` at a copy of a
> project, not your only one.

## Getting started from scratch

You need **JDK 21+** and **Maven** (`mvn -v` must report Java 21 or newer). No C++ toolchain, no
CMake and no separate llama.cpp install: the core jar from Maven Central ships the native libraries
for Windows, Linux and macOS.

**Quickest: straight from Maven Central with [JBang](https://www.jbang.dev).** JBang resolves the agent,
Atmosphere and the core with the CPU natives of every desktop platform (Metal on macOS), then starts it —
no checkout, no build, no jar to download by hand:

```bash
jbang net.ladenthin:llama-atmosphere-agent:6.0.0 \
    --model Qwen3-4B-Instruct-2507-Q4_K_M.gguf --workspace /path/to/project
```

The same coordinates work in any Maven project (`mvn exec:java` with `mainClass`
`net.ladenthin.llama.atmosphere.LocalAgent`). **A GPU is one more natives jar** — the GPU backends are
additive modules the loader puts next to the CPU natives, and a module whose vendor runtime is missing
is skipped with a log line, so the CPU stays the fallback:

```bash
# e.g. Vulkan on Linux x86-64 (any current GPU driver); cuda13-linux-x86-64 needs the CUDA 13 toolkit
jbang --deps net.ladenthin:llama:6.0.0:vulkan-linux-x86-64 net.ladenthin:llama-atmosphere-agent:6.0.0 \
    --model Qwen3-4B-Instruct-2507-Q4_K_M.gguf --ngl 99 --workspace /path/to/project
```

The root README's natives table lists every backend (`<backend>-<os>-<arch>`); several GPU jars may
be on the classpath at once. There is no fat jar to download: the natives are modular, and the
resolved classpath above is exactly what a jar of everything would have had to bundle for every
platform at once. Every option below works the same way; only
`mvn -q compile exec:java -Dexec.args="…"` becomes `jbang net.ladenthin:llama-atmosphere-agent:6.0.0 …`.

**1. Get this folder.** To build it yourself instead, clone the repository (or download it
as a ZIP from GitHub) and work in `llama-atmosphere-agent/`. The folder is self-contained — you can
copy it anywhere:

```bash
git clone --depth 1 https://github.com/bernardladenthin/java-llama.cpp.git
cd java-llama.cpp/llama-atmosphere-agent
```

**2. Get a model.** Any tool-capable instruct GGUF works; a fast default that fits an 8 GB GPU with a
16k context is Qwen3-4B-Instruct-2507 (2.3 GB):

```bash
curl -L --create-dirs -o models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf
```

**3. Start the agent.** The first run downloads `net.ladenthin:llama` and Atmosphere from Maven
Central; then a `you>` prompt appears (`/clear` drops the history, `/exit` quits).

Linux / macOS:

```bash
mvn -q compile exec:java \
    -Dexec.args="--model models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf --ctx-size 16384 --workspace /path/to/project --allow-shell"
```

Windows (PowerShell — quote the whole `-D` argument, no line continuation with `\`):

```powershell
mvn -q compile exec:java "-Dexec.args=--model models\Qwen3-4B-Instruct-2507-Q4_K_M.gguf --ctx-size 16384 --workspace C:\path\to\project --allow-shell"
```

**4. Optional: use the GPU.** Add a natives jar of the core and offload the layers, e.g.
`-Dllama.classifier=vulkan-windows-x86-64` (or `vulkan-linux-x86-64`; any current GPU driver) or
`cuda13-linux-x86-64` (needs the CUDA 13 toolkit), plus `--ngl 99` inside `-Dexec.args`. It comes on
top of the CPU natives, which stay the fallback. macOS uses Metal already. The root README's
natives table lists every backend.

## Quick start

**A. Against a java-llama.cpp server that is already running** (you keep every llama.cpp flag):

1. java-llama.cpp is running, for example started from Maven Central with JBang
   (`--jinja` is required for tool calling: it enables the model's tool-call chat template):

   ```bash
   jbang --main net.ladenthin.llama.server.ServerLauncher \
       --deps net.ladenthin:llama:6.0.0:cpu-linux-x86-64 net.ladenthin:llama:6.0.0 \
       -m models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf --jinja --port 9931
   ```

   The classes jar `net.ladenthin:llama` plus the CPU natives jar of the platform (`cpu-<os>-<arch>`,
   `metal-macos-aarch64` on a Mac) is the whole server; a GPU backend is one more `--deps` jar
   (`cuda13-linux-x86-64`, `vulkan-windows-x86-64`, … -- CUDA, ROCm, SYCL, Vulkan, OpenCL, OpenVINO;
   the root README's table names them all). ggml loads every module whose vendor runtime is present
   and runs the rest on the CPU; `-Dnet.ladenthin.llama.backend=vulkan` (or `cpu`) restricts the
   modules put in place. `examples/server/pom.xml` in the repository is the same thing as a Maven
   project (`mvn -P cuda13-linux-x86-64 exec:java -Dexec.args="…"`). Upstream `llama-server` with the
   same flags works too; any OpenAI-compatible endpoint does.

2. Start the agent from this folder (`llama-atmosphere-agent/`):

   ```bash
   mvn -q compile exec:java \
       -Dexec.args="--base-url http://127.0.0.1:9931/v1 --workspace /path/to/project --allow-shell"
   ```

A `you>` prompt appears, with a status line pinned to the bottom of the window. The answer streams as it is generated, and every
tool call and its result are printed as `● read_file {path=…}` / `↳ …` lines. See
[Commands, approval and the status line](#commands-approval-and-the-status-line).

A single turn without the REPL:

```bash
mvn -q compile exec:java \
    -Dexec.args="--base-url http://127.0.0.1:9931/v1 --workspace /path/to/project --prompt 'Read the README and summarize it'"
```

If the server was started with `--api-key <key>`, add `--api-key <key>` to the agent's arguments.

**B. In-process** (one command, the GGUF is loaded into the agent's JVM and served over a loopback
`OpenAiCompatServer` — no separately running server):

```bash
mvn -q compile exec:java \
    -Dexec.args="--model models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf --ngl 99 --workspace /path/to/project"
```

**Everything at once — shell access and your own system prompt:**

```bash
mvn -q compile exec:java \
    -Dexec.args="--model models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf --ngl 99 --ctx-size 16384 --workspace /path/to/project --allow-shell --system 'You are a local assistant on this machine with full shell access. run_command executes any command line, including docker, git and build tools. When asked about the system, run a command instead of explaining it. Read a file before you edit it. Answer in the language of the user.'"
```

Then ask, for example, *"which docker images are available?"* or *"build the project and fix the
first compiler error"*. On Windows PowerShell, quote the whole argument instead:
`"-Dexec.args=--model C:\models\… --allow-shell --system '…'"`. Inside `--system '…'` avoid the
apostrophe (write *the user* rather than *user's*): the value is already single-quoted.

GPU natives: add a natives jar of the core, e.g. `-Dllama.classifier=cuda13-linux-x86-64` or
`vulkan-windows-x86-64` (the vendor runtime must be installed — see the root README's natives
table). The CPU natives of every desktop platform (`llama-platform`, macOS with Metal) are always
there and stay the fallback. In mode A the natives are irrelevant: inference stays in the running
server, the agent's JVM loads no model.

### Options

| Flag | Meaning | Default |
|---|---|---|
| `--base-url <url>` | OpenAI-compatible base URL of a running server | — |
| `--model <file.gguf>` | load this GGUF in-process instead | — |
| `--ngl <n>` / `--ctx-size <n>` | GPU layers / context size for `--model` | `0` / `8192` |
| `--log-verbosity <n>` / `--verbose` | llama.cpp log threshold for `--model` (1 errors, 2 warnings, 3 info, 4 trace, 5 debug) / log everything | `2` / off |
| `--workspace <dir>` | directory the file tools are confined to, and where `run_command` starts | cwd |
| `--allow-shell` | register `run_command`: any command line, starting in the workspace | off |
| `--auto` | run tools without asking (otherwise every write and command is confirmed) | off |
| `--auto-compact <bool>` / `--compact-at <percent>` | summarize the history before it overflows the context, and how full it may get first | `true` / `70` |
| `--system <text>` | replace the default system prompt | built-in |
| `--prompt <text>`, `-p` | one turn, then exit | interactive |
| `--temperature <t>` / `--max-tokens <n>` | sampling / per-call budget | `0.2` / `2048` |
| `--max-tool-rounds <n>` | tool rounds per turn | `25` |
| `--api-key <key>` / `--model-id <id>` | bearer token / `model` field | `sk-local` / `local-model` |
| `--web` | serve the agent to a browser instead of this console (see [below](#in-the-browser---web)) | off |
| `--web-port <n>` / `--web-host <addr>` | where `--web` listens (`0` = any free port) | `8787` / `127.0.0.1` |
| `--web-token <token>` | access token for `--web` (16+ of `A-Z a-z 0-9 _ -`) | new random one per start |
| `--acp` | speak the Agent Client Protocol on stdin/stdout, for editors (see [below](#in-an-editor---acp)) | off |

Exactly one of `--base-url` / `--model` is required; `--web`, `--acp` and `--prompt` exclude each other. Exit code 0 = turn completed, 1 = the turn
errored, 2 = usage error. Set `-Dorg.slf4j.simpleLogger.defaultLogLevel=debug` to see every request.

**Console output with `--model`.** llama.cpp writes its own log (`slot …`, `srv …`, model loading)
to **stderr**, the same console the streamed answer goes to on stdout, so at llama.cpp's default
threshold (INFO) the per-request timing lines land in the middle of the answer. The agent therefore
loads the in-process model with `--log-verbosity 2` (warnings and errors only); `--log-verbosity 3`
brings the INFO lines back and `--verbose` logs everything. With `--base-url` the server is a separate
process and keeps its own log settings (`-lv` on `llama-server` / `NativeServer`). Two things stay
true whatever the threshold: the agent's own status lines (`Loading …`, `Endpoint …`) also go to
stderr, and `2> llama.log` therefore hides both. On Windows the console keeps its code page: the JVM
encodes stdout and stderr in the code page it finds at startup, and a model load does not change it
(up to 6.0.x it switched the console to UTF-8, and this project pinned the `mvn` JVM to UTF-8 to
match). A character the code page lacks -- an emoji on code page 437 or 850 -- prints as `?`; for every
character, start the agent from a UTF-8 console (`chcp 65001`, or Windows' "Use Unicode UTF-8 for
worldwide language support"), which the JVM then picks up by itself.

### Two consoles: the full one, and `--plain`

There are two, and both stay. The default is the **full console** described below: a block pinned to
the bottom of the window, an input line that is there while the agent works, a spinner, single-key
navigation. It positions the cursor, so it needs a terminal that reports its size and understands the
sequences.

`--plain` chooses the **line-oriented console** instead. It only ever appends lines: the status is
printed as an ordinary line before the prompt and scrolls away with everything else, there is no
pinned block and no spinner, and nothing on screen is ever rewritten. That makes a session readable
when it is piped, logged, recorded, or carried by anything that forwards lines rather than a screen:

```bash
mvn -q compile exec:java -Dexec.args="--base-url http://127.0.0.1:9931/v1 --plain" | tee session.log
```

The same console is what the agent falls back to on its own when there is no usable terminal — a pipe,
a `dumb` terminal, an editor's run window — so `--plain` only *forces* what would otherwise be
detected. Note that a normal SSH session does **not** need it: a remote terminal reports its size and
handles cursor control like a local one. It is for the cases where that is not true.

What the line-oriented console gives up, so the choice is an informed one:

| | full (default) | `--plain` |
|---|---|---|
| input while the agent works | yes, and a typed line stops the turn | no, the prompt appears between turns |
| status | pinned at the bottom | printed once before each prompt |
| activity / spinner | yes | dropped rather than repeated into the log |
| approvals | `y` + Enter | `y` + Enter |
| history, Tab completion, Ctrl-L, Shift+Tab | yes | no |
| correct when the output is a file | — | yes |

### Three front ends on one session: console, browser, editor

The console is one of three ways to talk to the same agent. All three drive one front-end-independent
`AgentSession` — the conversation, the slash commands, the approval mode, `/compact`, `/loop`, the
transcript — so a command or a fix exists once and every front end has it. What differs is only how a
turn is shown and how an approval is asked.

| | console (default / `--plain`) | browser (`--web`) | editor (`--acp`) |
|---|---|---|---|
| where it runs | this terminal | any browser, also through an SSH tunnel | inside JetBrains IDEs, Zed, VS Code (extension) |
| streamed answer | yes | yes | yes, as `agent_message_chunk` |
| tool calls | `⚙ tool {args}` / `↳ result` lines | tool cards | tool call cards with kind and the file they touch |
| approvals | `y` + Enter | Approve / Deny on the card | the editor's own permission dialog |
| slash commands | typed | typed | offered by the editor on `/` |
| stop a turn | type a line | `/stop`, or send the next message | the editor's stop button (`session/cancel`) |
| approval mode | `/mode`, Shift+Tab | `/mode` | the editor's mode picker (`manual` / `auto`) |

#### In the browser (`--web`)

```bash
jbang net.ladenthin:llama-atmosphere-agent:6.0.0 --model model.gguf --allow-shell --web
# Open in a browser: http://127.0.0.1:8787/?token=…
```

The agent runs [Atmosphere](https://github.com/Atmosphere/atmosphere)'s own AI console on an embedded
Jetty: an `@AiEndpoint` on the same `AgentSession`, WebSocket transport, the prebuilt console pages
from `atmosphere-spring-boot-starter` (only those pages are unpacked into the jar — no Spring). Tool
calls appear as cards, a gated call as an Approve / Deny card, a running command's output as progress
lines. A new message while a turn runs stops that turn first, and `/stop` stops it without asking
anything new.

**Security, because this is a shell with a URL.** It listens on `127.0.0.1` by default. The printed
address carries a random token; opening it exchanges the token for an `HttpOnly`, `SameSite=Strict`
cookie and redirects, so the token leaves the address bar at once. Without the cookie (or
`Authorization: Bearer <token>`) every request is `401`. Requests whose `Host` is not loopback while
bound to loopback, and cross-origin requests, are refused, which is what stops DNS rebinding and other
sites from reaching it. There is no TLS. **A cookie is not scoped to a port**: the browser sends it to
every web server on `127.0.0.1` it visits, so another local web server you open in the same browser
receives it and, with it, the agent. Use `--web` while you trust the other servers on that machine, or
close the tab and restart the agent (a new random token each start) afterwards; scripts can send
`Authorization: Bearer <token>` and need no cookie at all.

**From another machine, tunnel — do not bind to the network.** On a server you reach with SSH:

```bash
ssh -L 8787:127.0.0.1:8787 user@server      # PuTTY: Connection > SSH > Tunnels, source 8787, destination 127.0.0.1:8787
```

then open the printed address on your own machine. `--web-host 0.0.0.0` exists and warns loudly: the
token is then all that stands between the network and a shell on that machine, in clear text.

#### In an editor (`--acp`)

With `--acp` the agent speaks the [Agent Client Protocol](https://agentclientprotocol.com) — JSON-RPC
on stdin/stdout — and the editor starts it as a subprocess. Each editor session is one agent session
whose workspace is the project the editor has open (its `cwd`), so the file tools are confined to
that project. JetBrains IDEs (AI Assistant, `~/.jetbrains/acp.json`):

```json
{
  "agent_servers": {
    "Local llama": {
      "command": "jbang",
      "args": ["net.ladenthin:llama-atmosphere-agent:6.0.0",
               "--acp", "--model", "/path/model.gguf", "--allow-shell"]
    }
  }
}
```

Zed takes the same command and arguments as a custom agent server in its settings (`agent_servers`,
see Zed's external-agents documentation); VS Code needs one of the ACP client extensions. The model
loads once per editor process, so several chat sessions share it. `--base-url` works here too, to use
a model server that is already running.

In the editor: the answer streams into the chat; every tool call is a card with its kind (read, edit,
search, execute, …) and a link to the file it touches, and a running command's output updates in the
card; a gated call opens the editor's permission dialog with *Allow*, *Allow all* (switches the
session to `auto`, like `[a]` in the console) and *Reject* — closing the dialog is a no. The slash
commands appear in the editor's `/` menu; `/exit` and `/cls` are left out because there is nothing to
exit or clear there. Nothing but protocol goes to stdout: the agent's own status lines and llama.cpp's
log go to stderr, which editors show in their agent log.

### Asking again, and your own system prompt

`/retry` (`/again`) sends the last question once more and **drops the answer that came back** from the
conversation first. That is the whole point: leaving it in place would show the model what it said
last time, and a model that sees its own answer repeats it. Before anything has been asked it says so
rather than sending an empty turn.

`--system-file <file>` replaces the system prompt with the content of a file — the same as `--system`
but without fighting the shell over quoting and newlines. It is read at startup, so a wrong path is a
usage error immediately instead of a surprise on the first turn.

### Multi-line input

A console sends on Enter, so pasting a stack trace or a function into the prompt would turn it into
several questions. A line that is exactly `"""` opens a block and the next one closes it; everything
between is **one** message, newlines and all:

```
you> """
...  public int add(int a, int b) {
...      return a - b;
...  }
...  """
```

Chosen over a key combination because it works in both consoles, survives a paste — the fences arrive
as part of the pasted text — and asks nothing of the terminal. End of input inside an unfinished block
ends the session without sending it.

### The session transcript

What was said is recorded separately from the conversation the model is sent, because those are two
different things: `/compact` **rewrites** the model's conversation (a summary replaces the turns it
summarises) and it never carried a timestamp at all. The transcript only grows.

- `/save [name]` writes it into the workspace, one stamped line per entry:
  `[2026-09-24 18:41:07] you: what does hello.txt say?`. Without a name the file is named after the
  time.
- `--transcript <file>` appends every entry **as it is said**, so a session that is killed still
  leaves what it had. A failure to write is swallowed on purpose: a record that exists to survive a
  bad ending must not cause one.
- `/compact` keeps the record and notes that it happened. `/clear` empties it, because that command
  means "forget this session" and leaving the text behind would make that untrue.
- `/calls` is the shorter, tool-only receipt and is unchanged.

`/load <file>` (`/resume`) reads one back **as the conversation**: the questions and the answers
become messages again, so the model can be asked to carry on rather than to start over. Tool calls and
session notes stay in the record but are **not** replayed — a tool result outside its round is not
something a chat template has a place for, and inventing one would be worse than letting the model
call the tool again. A path without a directory is resolved in the workspace, so `/load session.txt`
finds what `/save session.txt` wrote; a file that cannot be read, or that is not a transcript, says so
and changes nothing.

It is a list, not a map keyed by the timestamp: a tool result and the answer that follows it regularly
land in the same millisecond, and a map would keep one and drop the other silently. Insertion order
already is time order.

### Commands, approval and the status line

A line that starts with `/` and names a command is answered by the agent itself; anything else — an
unknown `/command` included — goes to the model:

| Command | |
|---|---|
| `/help` (`/?`, `/commands`) | the overview below |
| `/status` | mode, context use, tools, model, workspace, history size |
| `/tools` | the tools offered, and which of them ask first |
| `/calls` (`/log`) | every tool call of this session with its result — the receipt |
| `/mode [manual\|auto]` (`/approve`) | show or set the approval mode (`⏸ manual` / `⏵⏵ auto`) |
| `/compact [focus]` | summarize the conversation and continue from the summary |
| `/loop [--every 5m] [--max 20] [--check '<cmd>'] <task>` | keep working on one task until it is done |
| `/clear` (`/reset`, `/new`) | drop the history, and wipe the screen with it |
| `/cls` (`/clear-screen`) | wipe the screen, keep the conversation — Ctrl-L does the same |
| `/exit` (`/quit`) | leave |

**The prompt.** On a real terminal the agent uses [JLine](https://github.com/jline/jline3): arrow keys
and the usual editing shortcuts work, ↑ recalls earlier lines, Tab completes the commands, Ctrl-C
drops the current line and Ctrl-D leaves. The status line and the rule above it stay at the bottom
while the answer scrolls past, and while a turn runs that line shows what is going on
(`⠙ working… (12s · 2 tool calls)`). With piped input, in one-shot mode and wherever JLine finds no
terminal, everything falls back to plain `println`/`readLine` — same features, no cursor tricks.

**Approval.** In the default `manual` mode every tool that writes or runs a command —
`run_command`, `write_file`, `edit_file`, `delete`, `rename` — asks before it runs:

```
● run_command {command=rm -rf build}
? run_command {command=rm -rf build}
  allow? [y]es / [n]o / [a]uto (no more questions):
```

`[y]` runs it once, `[n]` cancels it *and tells the model*, so it replans instead of assuming the
command ran, `[a]` switches to `auto` for the rest of the session (`/mode manual` switches back). On a
terminal a single key is enough — no Enter; Enter alone also means yes, and Ctrl-C means no.
Reading tools (`ls`, `read_file`, `glob`, `grep`) never ask. **In one-shot mode (`--prompt`) nobody
can answer, so a gated call is denied** — pass `--auto` to run unattended. The gate itself is
Atmosphere's (`ToolApprovalPolicy` + `ApprovalStrategy`); the agent only supplies the question and
the answer.

**`/calls` is the receipt.** It lists every tool call of the session, one line each, with the
arguments and a short result. Use it when an answer sounds too good: a model that has drifted starts
*describing* work — "the tests passed, the jar was created" — while calling nothing at all. The
scrollback reads the same either way; this list only grows when something really ran.

To make that drift less likely, each turn's calls ride along with the **next** message as a short
record. Without it the history holds only the user's messages and the model's own prose, and a small
model then continues the pattern it sees — prose. This is not theoretical: in a real session a 4B
model invented JUnit tests, a Maven build and a `.bat` script it had never written, three turns in a
row.

Two placements were tried and discarded, both visible failures: in front of the assistant's answer
(the model copied it into its next reply, so the record appeared as the first line of an answer), and
as real `tool_calls` messages (impossible — Atmosphere's `assembleMessages` rebuilds every history
entry as `new ChatMessage(role, content)` and drops the rest). A system message mid-history would be
cleaner, but Mistral's template requires strict user/assistant alternation and Gemma has no system
role at all.

**Auto-compaction.** Once the next request would fill more than `--compact-at` percent of the context
(70 by default), the history is summarized **before that request is sent** rather than after it — the
oversized request is the one thing worth avoiding, and afterwards it has already gone out. You see
`(context nearly full — compacting first)`, then your message is answered with the summary as its
context. `--auto-compact false` turns it off; `/compact` remains available at any time. With an
unknown context size — a foreign endpoint whose `/props` answers nothing — nothing is triggered at
all rather than guessed. The threshold sits below the ~85 % a hosted agent uses because our token
number is usually an estimate and the reply still has to fit next to the prompt.

Calling `/compact` twice in a row answers `(the history is already a summary — nothing to compact)`:
after a compaction the history *is* the summary plus its acknowledgement, so summarizing it again
returns the same text for another model call. It also re-sends a byte-identical prompt, which is what
makes llama.cpp log `need to evaluate at least 1 token for each active slot` — a harmless note from
the server about a prompt it has already cached in full, not an error on our side.

**`/compact`** asks the model to summarize the conversation (goal, facts, work done, problems, state,
next step; `/compact <focus>` adds an emphasis), then replaces the history with that summary. Use it
when the context fills up. Note the history only ever held the user texts and the final answers —
tool rounds are not replayed across turns — so nothing else is lost.

**`/loop`** keeps working on one task without you typing anything between steps:

```
/loop --check 'mvn -q test' make ShellToolTest pass on Windows
```

Every step sends the **same** message — the task verbatim plus "read `AGENT-LOOP.md`, do one concrete
step, write down what happened". The conversation history is **dropped between steps**: the file in
the workspace is the memory, so the context never grows and the loop can run for a long time. The
loop ends when a line of the answer is exactly

```
<<TASK_COMPLETE>>
```

A marker *mentioned* inside a sentence does not count, only a line of its own. This is a text marker
rather than a "done" tool on purpose: small local models produce a well-formed tool call far less
reliably than a line of text — mini-SWE-agent reaches its SWE-bench results with a plain sentinel and
no tool-call API at all, and Claude Code's own ralph-wiggum plugin matches an exact string too.

With `--check '<command>'` the marker is only believed when that command succeeds; otherwise its
output goes into the next step. That is the cheapest defence against a small model declaring victory
after one edit. Four limits stop a runaway loop, all enforced by the agent, none of them trusted to
the model: `--max` steps (20 by default), a two-hour wall-clock budget, a stall detector (three steps
in a row that write nothing and call no tool), and `--every <duration>` for a paced run. A loop needs
the `auto` approval mode — it asks once and switches, or leaves you alone if you say no.

**While a turn runs, the pinned line says what is happening**: `⠙ Fettling… (5s)` while the model
generates, and `⠙ Fettling… (run_command 47s of 61s · 2 tool calls)` while a tool is executing. The
word is drawn once per turn from
[`spinner-words.txt`](src/main/resources/net/ladenthin/llama/atmosphere/spinner-words.txt) — our own
two dozen, because Claude Code's list is extracted from a proprietary binary and the public copies of
it are either unlicensed or CC BY-NC-SA, neither of which fits an MIT project. Edit the file to
change them. The numbers stay next to the word on purpose: with a local model, "which tool, for how
long" is worth more than the joke. A build that
takes two minutes is otherwise indistinguishable from a hang. `run_command` additionally prints its
output **line by line while it runs** (dimmed, `│ `-prefixed) instead of dumping it at the end — which
also keeps the pipe drained; a process whose output nobody reads blocks once the buffer is full, and
on Windows that buffer is about 4 KB.

**The bottom of the window is a pinned block**: the input line, then a rule, then what the agent is
doing and the session state.

```
› add a test for the parser
… the answer …
> 
────────────────────────────────────────────────────────────────────
⠙ Fettling… (run_command 47s of 61s · 2 tool calls)
[/path/to/project · ⏸ manual · ctx ~3.1k/16k · 9 tools · local-model]
```

There is no `you>`: the block already says where the input is. On Enter the input line is erased and
echoed above as `› your text`, so the transcript keeps what was asked. (`!` history expansion is
switched off in the same place, or a request like `git commit -m "fixed!"` would be rewritten silently.)

**Why there is no second rule above the input**, although that is what this looked like at first: JLine's
pinned region sits below the prompt and never above it, so a rule above the input can only be part of the
prompt or part of the scrollback — and both were tried and both were wrong. In the prompt it survives
every Enter, because the reader erases exactly one line (hold Enter, get a column of rules). As output it
leaves one rule per turn behind, travelling up the scrollback. One rule, below the input, is the shape
that has neither problem.

**Wiping the screen.** `/cls` clears the window and leaves the input and the block at the bottom, and
Ctrl-L does exactly the same — the key is bound to this command rather than to the line reader's own
clear, because the reader's own leaves the input somewhere else. `/clear` wipes the screen *and* drops the
history: what is still on screen after a `/clear` is a conversation the model no longer has, which reads
as if it were still in play. Neither touches the terminal emulator's own scrollback — what was written
stays where the scrollbar can reach it.

**It clears by scrolling, not by erasing**, and that is the whole implementation: a window's worth of
blank lines, printed above the prompt. Erasing was tried in three shapes and each was reported as a
defect. Erase then print blank rows to push the input back down: erasing clears the *visible* area and
leaves those lines in the scrollback, so scrolling pulls them straight back into view — text above the
prompt. Erase then move the cursor: the reader owns the cursor while it prints above the prompt, so a
cursor move smuggled in there leaves its bookkeeping wrong and stranded a character above the prompt.
Erase and stop: the input then sat at the top left, and worse — the reader redraws its prompt as a
*difference* against what it believes is on screen, an erase invalidates that belief, and the measured
result was no prompt on screen at all. Scrolling has none of those problems, because it is nothing but
output: the screen goes blank, the scrollback keeps everything, the pinned block is never touched, and
the cursor ends on its row because printing is what puts it there.

**A useful side effect**: a screen that has lost rows on its own (see the resize note below) is repaired
by `/cls` or Ctrl-L, because printing walks the cursor back down one row per line. That is the same
recovery as pressing Enter a dozen times, in one keystroke.


**Why the screen is scrolled once at startup.** The line reader draws its prompt where the cursor is,
which is directly after the last thing printed; only the block below it is pinned to the window. On a
half-empty screen that leaves the input floating in the middle with the block far below, and the two
only meet once enough output has scrolled the cursor down by itself — which is why it looks right after
a few turns and wrong at the start. Pushing the cursor to the last row before the first prompt makes
that the state from the beginning. The cost is a screen of blank lines above the session: the
alternative is taking over the whole screen (alternate buffer), which costs the scrollback.

**The status line is icons and values**: `📁` workspace, the mode glyph, `📊` context,
`🔧` tools, and `🤖` for a model this process loaded or `🌐` for one reached over the
network. Each is an icon, a space, its value. Rows are cut by **screen columns** rather than characters,
because an icon is one character and two columns — counting characters lets a row come out wider than
the window, wrap, and push the pinned block out of place.

**Output is folded by the agent, not by the console**, to one column less than the window. That is what
makes dragging the window survivable, and the reason is worth knowing: a line the console wrapped is *one*
logical line over two screen rows, and Windows joins such lines again when the window is widened. The text
above then needs fewer rows and everything below moves **up** — including the pinned block's last-drawn rows,
which end up above the block where nothing writes again. One leftover per drag, which is where the rules
climbing up the screen came from; narrowing does it in reverse and walks the input upwards. A line that was
never soft-wrapped has nothing to join. The price: text keeps the line breaks it was printed with, so widening
the window does not re-flow the conversation — the same trade an append-only console already makes.

**Making the window narrower no longer erases the conversation.** The status bar's own housekeeping used to
clear a band of rows on a geometry change and pulled the start of that band upwards "to account for wrapped
status lines" — six rows above a three-row bar in a halved window, straight through the answers on screen.
Measured: three answers, halve the width, two gone. Since a bar row is padded one column short it cannot wrap at
all, so there was nothing to account for. That was the report "after making it narrower I cannot see it any
more": the output was never scrolled away, it was erased.

**The pinned block never writes the last column of a row**, which is what stopped the stacks of bars. A row
padded to the full reported width wraps when that width is not the screen's real one — a dragged window reports
a width before it has applied it — and a wrapped row takes two screen rows where the bar reserves one, so the
bar's last row wraps past the bottom and scrolls it: the bar moves up and leaves a copy above, one per bad
render. Leaving the last column alone costs nothing, because each row is addressed rather than reached by
wrapping, and it also stops the terminal from marking the row as wrapped at all.

**Changing the window's WIDTH clears the screen once you let go**, in either direction, and that is deliberate. A console reflows when
the width changes: lines it had wrapped are joined again, the text above needs fewer rows, and everything below
moves up — measured on a real console, a 32-row window widened from 86 to 111 columns left the cursor three rows
higher, exactly the rows that joining freed. The pinned block's rows move up with everything else, the next
redraw puts a fresh block at the bottom, and the carried-up copy stays above it: one leftover rule per size
event, and a drag reports one every ~125 ms. It cannot be prevented — the console reflows before the program is
told the size — and nothing can find the copy afterwards, because a program cannot read the screen back.
Scrolling removes it, which is what `/cls` does and why that was always the repair. So the agent does it itself
once the size settles. Narrowing needs the same treatment for the mirror-image reason: there the lines are split
instead of joined, and the block's own rows — built for the old width — no longer fit and are re-wrapped across
several screen rows. And then the conversation is **printed again**, folded for the width the window now has: the console remembers
the lines it printed (the last few hundred, before folding), so after the wipe the recent ones come back and a
paragraph that needed two rows in a narrow window takes one in a wide one. Dragging only the height changes
nothing here, because without a width change nothing re-wraps.

**After a height change the prompt is printed back down to its row.** JLine draws the prompt wherever the
cursor happens to be, and a window whose height changes moves the screen's content by however many rows the
console's buffer gives it — measured: growing a 20-row window to 26 left the input three rows too high, and
shrinking it to 14 left it three rows too *low*, which means inside the pinned block, where it is drawn over
and vanishes. The amount cannot be computed, but it is bounded by the height change, and printing moves the
cursor down one row per line until it reaches its row and then simply scrolls — so the agent prints that many
blank lines once the size settles. A width change costs nothing, because folding means a width change moves no
rows at all. Shrinking is not repaired this way (the prompt would have to move *up*, which nothing can do
without breaking the reader's cursor bookkeeping); `/cls` puts it back.

**Resizing the window.** The pinned region is JLine's, but the rows in it are this project's: a rule built
for a 113-column window stays 113 columns wide until somebody re-makes it, so the block is rebuilt whenever
the window changes size, from a poll. A resize handler of our own was tried and made things worse — the line
reader installs its own for as long as it is reading, so ours only added a second writer while the reader was
redrawing.

**And the redraw after the size settles is a repaint rather than a redraw**, which is what fixed "smaller was
fine, bigger still breaks". The mechanism is worth knowing because it explains a report that survived every
earlier fix. JLine pads each region row to the width the terminal *reports* and writes the rows one after
another, relying on the terminal wrapping at the right margin to start the next one — so a screen that is
**wider** than the reported width never wraps and the next row continues on the same screen line: a rule with
the activity row cut short beside it, and the last row still looking perfectly correct. Windows gets there by
a second route that does not correct itself: it **reflows** its screen buffer when the window is widened,
joining rows it had marked as wrapped, which is every region row. JLine is never told, so its model still
matches what it wrote, every later update computes an empty difference and writes **nothing**, and the joined
rows stay for the rest of the session — which is exactly why holding Enter repaired it and no redraw did.
Once the size stops changing, the block is therefore repainted unconditionally instead of compared.

**The deeper half of that was in the library.** One measurement: a status update sends a single cursor
address and then writes its rows back to back, each padded to the reported width — the second row begins on
a new screen row only because writing the last column of the first one made the terminal *wrap*. So a screen
wider than the reported width does not merely truncate: **every row of the block lands on one screen row,
side by side**. And since the block is reserved from the bottom, what that pushes past the window ends up in
the output area *above* it, where nothing writes again — one fragment per drag, which is why a dozen drags
left a screen full of rule fragments and why `/cls` was the only thing that cleared them. The pinned region
now addresses each of its rows instead of trusting the wrap.
That needs a way to ask for a repaint, which the library did not have — `redraw()` is the same diff under another name, and `reset()` forgets the scroll region as well, so the next update grows the region by scrolling and leaves the old rows *above* the block. So a fifth fix is carried against JLine: a `Status.repaint()` that clears the model and nothing else. It is the only one of the five that adds a method, so it is called reflectively and skipped when absent: the agent must stay buildable with whatever JLine a copy of it finds, and the pom names the released version on purpose.

What that cannot reach: the prompt is drawn by a display of its own with the same difference logic and no way
in from outside, so a reflow that damages the prompt's row is still beyond repair from here. `/cls` or Ctrl-L
cleans that up, because they only print.


**A known JLine defect on Windows.** With a pinned block, typing without pressing Enter and then
widening the window shows the prompt and the typed text once per keystroke, side by side. The repeats
are written *while typing* — clipped past the right edge, so widening merely reveals them. It is
reproducible with plain JLine and a three-row status block and **no** code from this project, is not
fixed in JLine 4.4.6, and is not caused by resize signals; the write-up is in
[`../docs/upstream-investigation-jline-status-windows-redraw.md`](../docs/upstream-investigation-jline-status-windows-redraw.md).
Nothing on this side can honestly fix it. `--plain` pins nothing and is unaffected.

**Three threads write to this console** and all of them had to be brought into line, because a write that
goes around the line reader scrolls the screen without JLine noticing and the pinned block ends up
somewhere else than it believes — first as a stray `1H` drawn into the rule, then as no block at all.
The turn thread and the console thread share a lock; llama.cpp's own log, which with `--model` goes to
stderr and therefore straight past everything, is routed through the console with `LlamaModel.setLogger`.


**On scrolling.** The block stays put while the agent writes: JLine keeps those lines out of the
terminal's scroll region. It cannot stay while *you* scroll the terminal's own scrollback with the
mouse — then the whole viewport moves and no program on this side of the terminal has a say. Staying
visible through that needs the alternate screen buffer, i.e. a full-screen application, which would
trade away the scrollback and the "written once, never redrawn" property this console is built on. The
established terminal agents behave the same way.

On a plain stream (piped input, a one-shot run) nothing can be pinned, so the state line is printed
above the prompt instead and the activity row is dropped rather than repeated into the log.

**The status line** above the prompt reads
`[/path/to/project · ⏸ manual · ctx ~3.1k/16k · 9 tools · local-model]`: the workspace, the approval
mode, the context used out of the window, the number of tools and the model id.

The mode carries a glyph as well as its name — **`⏸ manual`** stops at every gated call, **`⏵⏵ auto`**
runs through — so the one thing that decides whether the next command asks first is findable without
reading the line. **Shift+Tab at the prompt switches it**, without typing `/mode`; the status line
updates on the key. The shortcut needs a real terminal and works between turns (while the prompt is
waiting), which is when the mode matters — during a turn nobody is reading keys. Where the terminal
does not send backtab, the startup line simply does not offer it and `/mode` still works.

The context figure **moves while the turn runs**, not only at the next prompt: every tool round appends
the call and its output to the conversation the next model call of the same turn is sent, so a turn that
reads three files and runs a build can add thousands of tokens before you get the prompt back. A `~`
means the number is an estimate from the text length: llama.cpp reports token counts only to clients
that ask for them (`stream_options.include_usage`), which Atmosphere's client does not. The window size
comes from `--ctx-size` with `--model`, and from the server's `/props` with `--base-url`; when neither
answers, the line shows the count alone.

**The prompt is at the bottom the whole time, and you can type while the agent works.** One thread owns
the keyboard and sits in the line reader for the entire session; everything else is written *above* the
prompt. A line typed **during** a turn **stops that turn** — Atmosphere's cancellable entry point closes
the HTTP stream the model is answering on — and is then sent as the next message, with whatever the model
had already produced kept in the history. That is not quite what Claude Code does (it feeds the message
into the running loop); Atmosphere builds its request once from the message plus the history and has no
place to append to, so stop-and-resend is the honest equivalent, and it is immediate rather than waiting
out a tool loop that may run for minutes.

The cost is one keystroke: the approval question is answered in that same input line, so it is
`y` + Enter rather than a bare `y`. A single-key read needs a second reader on the same keyboard, and two
readers on one terminal take turns at random. While a question is open the typing-interrupts rule is
suspended, so an answer is an answer and not an interruption.

**One printed line is one screen line.** A tool call and its result are shown as
`● write_file {file_path=notes.md, content=# Notes  ## Build  … (4812 chars)}` — every argument is
folded onto one line and cut *on its own* before the whole thing is cut, so a call carrying a whole
file still shows the file *name*. The reason is not tidiness: the block at the bottom is reserved in
*lines*, so a single "line" carrying twenty newlines moves the screen twenty rows further than the
terminal accounted for and the block ends up drawn across the output — which is what a `write_file`
call did. The model still receives every argument and every result in full; only the console is cut.

**Colours and Markdown.** The answer is rendered line by line as it streams: headings, bullets,
fenced code blocks and inline `**bold**` / `` `code` ``. Nothing is ever redrawn, so piping the output
into a file stays correct. Colour is on only on a real terminal and obeys `NO_COLOR`, `TERM=dumb`,
`CLICOLOR=0` and `CLICOLOR_FORCE=1`. On the classic Windows `conhost.exe` escape sequences may show up
literally unless `HKCU\Console\VirtualTerminalLevel` is 1 — Windows Terminal needs nothing.

### Try it

Start the agent with shell access (add `-Dllama.classifier=…` and `--ngl 99` for a GPU; leave both
out to stay on the CPU):

```bash
mvn -q compile exec:java \
    -Dexec.args="--model models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf --ctx-size 16384 --workspace /path/to/project --allow-shell"
```

Then, in this order:

| Type this | What should happen |
|---|---|
| `/help` | the command overview — the agent answers, the model never sees the line |
| `/status` | mode, context use, tools, model, workspace, history size |
| `/tools` | every tool, and which of them ask before running |
| `docker is running locally, list the images` | `? run_command {command=docker images}` and the prompt `[y]es / [n]o / [a]uto` |
| answer `n` | the command does **not** run; the model is told it was cancelled and offers an alternative |
| ask again, answer `y` | the command runs and its output goes back to the model |
| `/mode auto` | the status line flips to `⏵⏵ auto`; nothing asks any more |
| press Shift+Tab at the prompt | the same switch without a command; the status line updates immediately |
| type a sentence while it is still working, press Enter | the turn stops at once and your message is the next one |
| `explain Markdown with a heading, a list, bold text and a code block` | the answer arrives rendered: heading bold, `•` bullets, code in colour |
| press ↑ | the previous line comes back; Tab after `/` completes the commands |
| `/compact` | the conversation is summarized and replaces the history; `ctx` drops |
| `/loop --max 3 add a line with the current date to notes.txt, then stop` | three steps at most, with `AGENT-LOOP.md` appearing in the workspace |
| `/exit` | leave |

`--auto` starts in auto mode, `--verbose` brings llama.cpp's own log back, and `NO_COLOR=1` turns
the styling off.

### Tools

Eight file tools plus the optional shell. Five are Atmosphere's; three are replaced here because what
they return decides how well a model can work:

| Tool | | |
|---|---|---|
| `ls`, `write_file`, `glob`, `delete`, `rename` | Atmosphere | unchanged |
| `read_file(file_path, offset, limit)` | **ours** | a numbered window, `  12: text`, 400 lines at a time, and it says what it left out. Reading whole files costs context and measurably lowers task success (SWE-agent: 12.7 % with whole files against 18.0 % with a 100-line window) |
| `edit_file(file_path, old_string, new_string, replace_all, edits[])` | **ours** | see below |
| `grep(pattern, dir, glob, files_only)` | **ours** | skips `.git`, `target`, `build`, `node_modules` and friends, groups matches by file with line numbers, caps at 100 matches and **says so** when it truncates |
| `run_command` | ours | opt-in via `--allow-shell` |

**Why `edit_file` is not Atmosphere's.** Four things it does that the framework's does not, each for a
measured reason:

1. **Line endings.** The framework compares the raw file content, so a model's LF text never matches a
   CRLF file — on Windows every edit fails silently. Here the file is normalized before matching and
   written back in its own ending (byte-order mark included).
2. **A miss explains itself.** Instead of "not found", it shows the closest lines in the file with
   their numbers. A failed edit is not a free retry: measured on SWE-agent trajectories, an edit
   attempt eventually succeeds in 90.5 % of cases, but only 57.2 % once one edit has failed.
3. **An ambiguous match names the lines** (`occurs 2 times, on lines 1, 3`) instead of asking for
   "more context", and `replace_all` is offered.
4. **Several edits in one call** via `edits: [{old_string, new_string}]`, applied **all or nothing** —
   every shipping agent applies them sequentially and leaves a half-edited file behind.

`edit_file` also **refuses to edit a file that was not read** in this session, so `old_string` comes
from the file rather than from the model's memory.

**Formats that were considered and rejected.** A unified-diff or patch tool: Meta's ablation measures
search-replace at 42–53 % against 26–30 % for unified diff and 20–26 % for line diffs on the same
model, and a 7B model drops from 54 % to 33 % to 14 % across those three. Fuzzy matching (a similarity
threshold instead of an exact match): it turns a loud "not found" into a silent edit in the wrong
place. Whole-file rewriting stays available as `write_file` — for a small model that is often the most
reliable route, and the system prompt says so.

### The system prompt

Without `--system` the agent uses a built-in **general-purpose** prompt: it names the file tools and
the workspace they work on, and — only with `--allow-shell` — states that `run_command` runs *any*
command line on this machine (the shell is named, so the model writes the right syntax) and that the
model should run a command rather than explain one. Without `--allow-shell` it tells the model it
cannot run commands and to suggest the flag, so the model does not invent a limitation of its own.

The wording is plain text, not Java: [`src/main/resources/net/ladenthin/llama/atmosphere/`](src/main/resources/net/ladenthin/llama/atmosphere/)
holds `system-prompt.txt` (placeholders `{workspace}` and `{shell_section}`), `system-prompt-shell.txt` /
`system-prompt-no-shell.txt` (the `{shell_section}` with and without `--allow-shell`; `{shell}` is the
shell's name) and `run-command-tool.txt` (the `run_command` description the model reads). Edit them
there to change the default for everyone; `--system` overrides it per run.

This wording matters more than it looks: an earlier default called the agent a *coding agent* and
described `run_command` as a way to *"build, test or inspect the project"*, and Qwen3-4B then refused
*"list the docker images"* ("my tools are only for files") although the tool was registered and the
command worked. `--system <text>` replaces the default **completely** — include whatever the model
still needs to know (the workspace, the shell, your language) in your own text.

Pick a **tool-capable instruct model** (Qwen2.5/Qwen3-Instruct, Llama-3.x-Instruct, Mistral,
Hermes, …). Quality of the loop is the model's: a 1.5B model calls one tool and reads its result, a
7B–32B model does multi-step edit/build/test work. Qwen3-4B-Instruct-2507 is a good fast default (fits
an 8 GB GPU with a 16k context); Qwen2.5-Coder-7B, in contrast, wrote the call as a JSON code block
into its answer instead of calling the tool.

## What is verified, and where

| Feature | java-llama.cpp | Atmosphere needs it | Test | Change needed |
|---|---|---|---|---|
| `POST /v1/chat/completions` (always `stream:true`) | yes | yes | wire + model | none |
| SSE streaming, `data:`/`[DONE]`, chunk-by-chunk `delta.content` | yes | yes | wire + model | none |
| `system` / `user` / `assistant` / `tool` roles, history replay | yes | yes | wire + model | none |
| `tools` (JSON-Schema function definitions) | forwarded verbatim | yes | wire + model | none |
| streamed `delta.tool_calls` with `index`, `id`, `function.name`, fragmented `arguments` | yes (upstream chunk shape) | yes | wire | none |
| `finish_reason:"tool_calls"` ends the round | yes | yes | wire + model | none |
| assistant `tool_calls` message **without** `content` on the follow-up | accepted (`common_chat_msgs_parse_oaicompat`: `content` *or* `tool_calls`) | sent that way | wire | none |
| `role:"tool"` + `tool_call_id` (+ `name`) | forwarded verbatim | yes | wire + model | none |
| several tool calls in one turn (index 0/1, interleaved fragments) | yes | yes | wire | none |
| 3+ consecutive tool rounds, full history kept | yes | yes | wire (4 rounds) + model (read/write/read) | none |
| `temperature`, `max_tokens` | mapped to `temperature` / `n_predict` | sent | wire | none |
| `tool_choice`, `parallel_tool_calls`, `response_format`, `/v1/responses`, `/v1/embeddings` | available | **not used** by the built-in runtime (Responses API only for `api.openai.com`) | — | none |
| `GET /v1/models` | yes | optional (best-effort enumeration) | wire | none |
| API key | `--api-key` → `401` on mismatch | sends `Authorization: Bearer`; a dummy key is fine | wire | none |
| custom base URL | — | `LLM_BASE_URL` / `AiConfig.configure(...)` | wire + model | none |
| error before the stream starts (401, 413, 500, and an engine error before the first chunk) | HTTP status + JSON error | surfaced as `session.error` (5xx retried) | wire | none |
| **engine error after the stream started** | HTTP 200 already sent → `data: {"error":…}`, no `[DONE]` | **ignored**: the SSE parser reads only `choices[0]`, the turn completes with the text so far | wire (pinned as a known gap) | SHOULD, in Atmosphere's `OpenAiCompatibleClient` |

*wire* = `AtmosphereWireContractTest` / `LocalAgentTest`: the **real** `OpenAiCompatServer` (routing,
bearer auth, `/v1/models`, SSE framing) over a loopback socket with a scripted engine replaying
llama.cpp-shaped chunks; no native library, no model, seconds, on every PR. *model* =
`AtmosphereToolLoopIntegrationTest`: the same loop against the Qwen2.5-1.5B-Instruct tool model in
CI (plain chat, streaming, a tool call whose result is answered, a read→write→read loop that
changes a temp file). It self-skips without the GGUF. Both gate every publish, together with
`smoke-agent-linux`, which starts the **published thin jar** with its dependencies on one classpath
with the published core jars (the classes jar, `cpu-linux-x86-64` and every Linux x86-64 GPU module
jar, as Maven resolves them for a consumer) and runs a one-shot answer and a `read_file` round on the
same model, then starts it with `--web` (token, cookie, console page) and with `--acp`
(handshake, a streamed answer and a `read_file` round the way an editor sends them). The browser and
editor front ends are also covered model-free on every PR: `WebServerTest` drives the real Jetty +
Atmosphere endpoint over a WebSocket speaking the atmosphere.js protocol (streaming, approvals, `/stop`,
the token guard), `AcpServerTest` drives `AcpServer` with the JSON-RPC an editor sends (streaming, tool
cards, allow / reject / allow-all, mode switch, cancel), and `AgentSessionTest` covers the shared
session under all of them:

```bash
mvn -f llama-atmosphere-agent/pom.xml test -Dtest=AtmosphereToolLoopIntegrationTest \
    -Dnet.ladenthin.llama.tool.model=models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf -Dnet.ladenthin.llama.test.ngl=0
```

**Verdict: A — Atmosphere's built-in runtime runs a complete streaming tool-calling agent loop
against java-llama.cpp unchanged.** The only change on the java-llama.cpp side was to make the
existing test seam (`OpenAiBackend`, `ChunkSink`, the backend constructor of `OpenAiCompatServer`)
public so this project can drive the real server without a model.

## How the wiring works (all of it)

```java
AiConfig.LlmSettings settings = AiConfig.configure("local", modelId, apiKey, baseUrl); // LLM_MODE/LLM_MODEL/LLM_API_KEY/LLM_BASE_URL
BuiltInAgentRuntime runtime = new BuiltInAgentRuntime();
runtime.configure(settings);

List<ToolDefinition> tools = new ArrayList<>(FileSystemTools.all());        // Atmosphere's file tools
tools.add(ShellTool.definition(workspace, Duration.ofSeconds(120), 20_000)); // optional

AgentExecutionContext context = new AgentExecutionContext(message, systemPrompt, modelId, null, "console",
        null, null, tools, null, null, List.of(), Map.of(), history, null, null);
context = ToolLoopPolicies.attach(context, ToolLoopPolicy.maxIterations(25));
runtime.execute(context, session); // session.injectables() carries the AgentFileSystem the file tools resolve
```

`AgentRunner` is exactly that. Around it: `AgentSession` holds the conversation, the commands and the
approval mode and runs each turn; a `TurnRecorder` (the `StreamingSession` handed to the runtime)
records the turn and supplies the `WorkspaceAgentFileSystem` (path-confined, size-limited) through
`injectables()`, forwarding every event to the front end's renderer; a `SessionFrontend` — the console,
`WebFrontend` or `AcpFrontend` — shows it and answers approvals. `ModelEndpoint` optionally hosts the
model in-process, and `LocalAgent` parses the options and picks the front end. The `@Agent`/`@AiTool` annotations and the Spring Boot
starter are the *deployment* layer on top of the same runtime — not needed for a local terminal agent.

## Limitations / next steps

- Tool rounds are not kept in the cross-turn history (only `user`/`assistant` text is replayed).
- Approval is per call, not per command prefix: there is no "always allow `git status`" rule yet.
  Atmosphere's `ApprovalResolution` also supports approve-with-edited-arguments, which the console
  does not offer.
- No auto-compaction when the context fills up; `/compact` is manual.
- A small model still drifts into describing instead of doing, especially after several turns;
  `/calls` makes it visible, the note in the history makes it rarer, a bigger model makes it go away.
- `/loop` cannot be interrupted in the middle of a step — Ctrl-C ends the process; the loop file
  survives, so restarting the same `/loop` continues where it left off.
- An engine error after the stream started ends the turn silently (see the table).
- **Two in-process agents share the GPU's memory**: a second 4B model on an 8 GB card can stall
  instead of failing. To run several agents, start one server (mode A) and point each agent at it
  with `--base-url`. (The native library is no longer a limit: since 6.0.0 the core extracts it into
  one directory per build, which the JVMs of that build share, and a second JVM loads the copies
  already there without writing them; two JVMs of one build loaded it at once on Windows
  ([`../docs/benchmarks/native-loading.md`](../docs/benchmarks/native-loading.md)), not measured
  with two agents.)
- `--web` serves one conversation: every browser tab with the token shares it (and sees a turn another
  tab started). A second, separate conversation needs a second agent on another port.
- `--acp` offers neither `session/load` nor MCP servers from the editor; images and audio attached in
  the editor are not passed on (the text of an attached file is).
