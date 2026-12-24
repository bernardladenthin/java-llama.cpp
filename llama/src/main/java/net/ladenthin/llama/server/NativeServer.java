// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.server;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import lombok.ToString;
import net.ladenthin.llama.LlamaModel;
import net.ladenthin.llama.args.SecretArguments;
import net.ladenthin.llama.exception.LlamaException;
import net.ladenthin.llama.loader.LlamaLoader;
import net.ladenthin.llama.loader.OSInfo;
import org.jspecify.annotations.Nullable;

/**
 * Runs the <em>full</em> upstream llama.cpp HTTP server — including its embedded
 * <strong>WebUI</strong> — inside {@code libjllama}, driven over JNI, with no separate
 * {@code llama-server} executable. It is the second of two server modes, the native counterpart to
 * the Java-transport {@link OpenAiCompatServer}.
 *
 * <p>The constructor takes the raw llama-server command-line arguments and hands them to the native
 * entry point, which parses them with llama-server's own parser (the {@code --rpc} servers are
 * registered and the {@code --log-file} opened before that parse), so <em>every</em> llama-server flag
 * is supported
 * ({@code -m}, {@code -c}, {@code -b}, {@code -ub}, {@code -ngl}, {@code -t}, {@code -tb},
 * {@code -ctk}, {@code -ctv}, {@code --jinja}, {@code --chat-template-kwargs}, {@code --host},
 * {@code --port}, {@code --ui}/{@code --no-ui}, …). Unlike {@link OpenAiCompatServer}, no per-flag
 * Java mapping is involved.</p>
 *
 * <p><strong>Two lifecycles.</strong> The classic constructor ({@link #NativeServer(String...)})
 * loads its <em>own</em> model from the forwarded arguments — exactly like running
 * {@code llama-server.exe} — and is unrelated to any {@link LlamaModel} you may also have open;
 * while it runs it owns the process-wide llama backend, and its log lines go where every other
 * llama.cpp line goes: to the logger of {@link LlamaModel#setLogger} when one is set (llama.cpp's
 * {@code common_log}, which patches/0014 gives a callback sink), else to stderr, and to a
 * {@code --log-file} as well. The <em>attach</em>
 * constructor ({@link #NativeServer(LlamaModel, String...)}) instead serves an
 * <strong>already-loaded</strong> {@code LlamaModel} — no second copy of the weights, no second
 * model load: the model's own worker thread keeps driving inference and the HTTP routes post
 * tasks to its queue. In attach mode the arguments carry only the HTTP-side flags
 * ({@code --host}, {@code --port}, {@code --api-key}, {@code --ssl-key-file}, …; no {@code -m});
 * the routes served are the model's own, so route-level settings — the endpoint toggles
 * {@code --metrics} / {@code --props} / {@code --slots}, {@code --slot-save-path}, the slot count,
 * the sampling defaults — are the model's {@link net.ladenthin.llama.parameters.ModelParameters}
 * ({@code enableMetricsEndpoint()}, …), not attach arguments. The caller keeps full ownership of
 * the model: <strong>do not {@code close()} the model while the server is attached</strong> —
 * stop the server first (server before model, like unwinding try-with-resources).</p>
 *
 * <p><strong>Router mode.</strong> Starting without any model argument puts the upstream server
 * in router mode ({@code --models-dir}, {@code GET/POST /models}, per-request model selection).
 * The router serves each model from a <em>worker subprocess</em> that upstream spawns by
 * re-executing its own binary — which, inside a JVM, is {@code java}, not a llama-server. Set
 * {@link #setWorkerCommand(String...)} before starting a router so workers relaunch through this
 * library instead, e.g. {@code setWorkerCommand(javaBin, "-cp", classpath,
 * "net.ladenthin.llama.server.NativeServer")} — each worker is then a fresh JVM running the
 * classic single-model {@code NativeServer}.</p>
 *
 * <p><strong>Single instance per process.</strong> The upstream server keeps its shutdown state in
 * file-scope globals, so only one {@code NativeServer} may run at a time; {@link #start()} throws if
 * another instance is already running.</p>
 *
 * <p><strong>A file of the user.</strong> A classic or router server whose origins are restricted
 * ({@code --cors-origins} with anything but {@code *}, which {@code --tools}, MCP servers and
 * {@code --ui-mcp-proxy} set by themselves) and which listens on loopback or has an API key lets the WebUI
 * keep its settings in {@code ui.json} of llama's config directory of the user running the JVM
 * ({@code $XDG_CONFIG_HOME/llama}, else {@code ~/.config/llama}; {@code %APPDATA%\llama} on Windows). It is
 * written only when the WebUI saves a setting. A server with the default origins, and an attached one,
 * keeps none.</p>
 *
 * <p>Typical use:</p>
 * <pre>{@code
 * try (NativeServer server = new NativeServer(
 *         "-m", "models/model.gguf", "--host", "127.0.0.1", "--port", "9931", "-c", "65536").start()) {
 *     // Server (and WebUI at http://127.0.0.1:9931/) runs on a native worker thread.
 *     // Readiness: poll GET /health until it returns {"status":"ok"}.
 *     Thread.currentThread().join();
 * }
 * }</pre>
 *
 * <p><strong>Platform note.</strong> The native methods are compiled into {@code libjllama} on all
 * platforms except Android (the upstream server pulls in {@code posix_spawn_*}, unavailable there), where
 * {@link #start()} throws a {@link net.ladenthin.llama.exception.LlamaException} saying so. Neither is
 * {@link OpenAiCompatServer} an option there: it needs {@code com.sun.net.httpserver}, which Android's
 * runtime does not have. HTTPS is served with {@code --ssl-key-file} and
 * {@code --ssl-cert-file} (BoringSSL is linked statically on every desktop platform); without them
 * the server is plain HTTP.</p>
 */
@ToString
public final class NativeServer implements AutoCloseable {

    /** Guards the process-wide single-instance invariant (upstream uses file-scope globals). */
    private static final AtomicBoolean RUNNING = new AtomicBoolean(false);

    /** Default bind host reported by {@link #getHost()} when {@code --host} is not passed. */
    private static final String DEFAULT_HOST = "127.0.0.1";

    /** The environment variable the parse reads the bind addresses from when the argv names none. */
    private static final String HOST_ENV = "LLAMA_ARG_HOST";

    /** The environment variable the parse reads the port from when the argv names none. */
    private static final String PORT_ENV = "LLAMA_ARG_PORT";

    /**
     * Default port reported by {@link #getPort()} when no port flag is passed: llama.cpp's own
     * default, 9931 since b11521 (upstream #30159; 8080 before), in classic and attach mode alike.
     */
    private static final int DEFAULT_PORT = 9931;

    /**
     * The first argument with which {@link #main(String[])} tells the native server that it runs as
     * llama-server's command line: its requests ({@code --help}, {@code --version},
     * {@code --list-devices}, ...) then print their answer and end the process with status 0, as
     * {@code llama-server --version} does. Without it the native server refuses them, since they would
     * end the JVM of the program that started the server. The native side takes it out before the parse.
     */
    static final String COMMAND_LINE_MARKER = "--jllama-command-line";

    /**
     * The native calls behind {@link NativeServer}'s lifecycle. The JNI methods themselves stay in
     * this class (their symbol names are bound to it); this seam exists so the lifecycle's locking
     * can be tested with a fake that cannot crash the JVM on a made-up handle.
     */
    interface Backend {
        /**
         * Starts the classic server.
         *
         * @param args the llama-server argument vector
         * @return the native handle
         */
        long start(String[] args);

        /**
         * Starts the attach-mode server over a loaded model.
         *
         * @param model the model to serve
         * @param args  the HTTP-side argument vector
         * @return the native handle
         */
        long startAttached(LlamaModel model, String[] args);

        /**
         * Stops the server and frees the handle.
         *
         * @param handle a handle returned by a start method
         */
        void stop(long handle);

        /**
         * Reports whether the server's worker is still running.
         *
         * @param handle a handle returned by a start method
         * @return whether the worker is running
         */
        boolean isRunning(long handle);

        /**
         * What the server's worker returned once it has: llama-server's exit code.
         *
         * @param handle a handle returned by a start method
         * @return the exit code, or {@code -1} while the worker runs
         */
        default int exitCode(long handle) {
            return -1;
        }

        /**
         * Where the server listens, as llama-server prints it.
         *
         * @param handle a handle returned by a start method
         * @return the addresses, {@code http://<host>:<port>} or {@code unix://<path>}
         */
        default List<String> listeningAddresses(long handle) {
            return Collections.emptyList();
        }
    }

    /**
     * Refuses a start on Android by name: the native server is not compiled into the Android library
     * (the upstream server spawns processes), and the native call failed with an {@link UnsatisfiedLinkError}
     * that did not say why.
     */
    private static void refuseOnAndroid() {
        if (OSInfo.isAndroid()) {
            throw new LlamaException("NativeServer is not available on Android: the Android library is built"
                    + " without llama.cpp's server, which starts processes. Use LlamaModel's calls in the app.");
        }
    }

    /** The real backend: loads libjllama lazily, then calls the JNI methods of this class. */
    private static final Backend NATIVE_BACKEND = new Backend() {
        @Override
        public long start(String[] args) {
            refuseOnAndroid();
            // Load libjllama lazily here (not in a static initializer) so construction, argument
            // parsing and close() stay usable — and unit-testable — without the native library.
            LlamaLoader.initialize();
            return startNativeServer(args);
        }

        @Override
        public long startAttached(LlamaModel model, String[] args) {
            refuseOnAndroid();
            LlamaLoader.initialize();
            return startAttachedNativeServer(model, args);
        }

        @Override
        public void stop(long handle) {
            stopNativeServer(handle);
        }

        @Override
        public boolean isRunning(long handle) {
            return isRunningNative(handle);
        }

        @Override
        public int exitCode(long handle) {
            return exitCodeNative(handle);
        }

        @Override
        public List<String> listeningAddresses(long handle) {
            final String[] addresses = listeningAddressesNative(handle);
            return Collections.unmodifiableList(Arrays.asList(addresses));
        }
    };

    /**
     * The llama-server argument vector, forwarded verbatim to the native entry point. Excluded from
     * {@code toString}, which shows {@link #redactedArgs()} instead: the vector may carry
     * {@code --api-key} or {@code --hf-token}.
     */
    @ToString.Exclude
    private final String[] args;

    /**
     * The already-loaded model this server attaches to, or {@code null} for the classic
     * standalone lifecycle (the server loads its own model from {@link #args}). Excluded from
     * {@code toString} — rendering it would dump the model's own identity block on every log line.
     */
    @ToString.Exclude
    private final @Nullable LlamaModel attachedModel;

    /** Native handle (pointer) while running, or {@code 0} when not started / stopped. */
    private volatile long handle;

    /** Serializes {@link #start()}, {@link #isRunning()} and {@link #close()} over {@link #handle}. */
    @ToString.Exclude
    private final Object lifecycleLock = new Object();

    /** The native entry points; a test replaces them to drive the lifecycle without libjllama. */
    @ToString.Exclude
    private final Backend backend;

    /**
     * Creates a native-server bridge for the given llama-server arguments.
     *
     * <p>Construction performs no native work and binds no socket; it only captures the arguments.
     * Call {@link #start()} to launch the server.</p>
     *
     * @param args the llama-server command-line arguments (e.g. {@code "-m", "model.gguf",
     *             "--port", "9931"}); must not be {@code null} and must not contain {@code null}
     *             elements
     */
    public NativeServer(String... args) {
        this(NATIVE_BACKEND, args);
    }

    /**
     * Creates a classic-lifecycle server over the given backend (tests use a fake one).
     *
     * @param backend the native entry points
     * @param args    the llama-server command-line arguments
     */
    NativeServer(Backend backend, String... args) {
        Objects.requireNonNull(args, "args");
        for (final String arg : args) {
            Objects.requireNonNull(arg, "args element");
        }
        this.args = args.clone();
        this.attachedModel = null;
        this.backend = backend;
    }

    /**
     * Creates a native-server bridge that <em>attaches</em> the full upstream HTTP frontend —
     * route table, WebUI, resumable streaming — to an already-loaded {@link LlamaModel}, instead
     * of loading a second copy of the weights.
     *
     * <p>The arguments carry only the HTTP-side llama-server flags ({@code --host},
     * {@code --port}, {@code --api-key}, {@code --ssl-key-file}, {@code --threads-http}, …); no
     * model argument is needed or used. The HTTP routes are the model's own
     * ({@code server_routes}, built with the model, so that the sleeping-state callback they
     * register on the model's task queue never outlives its object), which is why route-level
     * settings come from the model's {@link net.ladenthin.llama.parameters.ModelParameters}: the
     * endpoint toggles {@code --metrics} / {@code --props} / {@code --slots}
     * ({@link net.ladenthin.llama.parameters.ModelParameters#enableMetricsEndpoint()},
     * {@code enablePropsEndpoint()}, {@code enableSlotsEndpoint()} / {@code disableSlotsEndpoint()}),
     * {@code --slot-save-path}, the slot count and the sampling defaults; such a flag in the attach
     * arguments is parsed and ignored. What {@code /props} tells the WebUI is this frontend's:
     * {@code --no-ui} and {@code --ui-config} of the attach arguments (the model's {@code --ui-config}
     * where they name none), and no CORS proxy, which attach
     * mode does not serve. Because the model is already loaded, the server reports
     * ready on {@code GET /health} as soon as the socket is up.</p>
     *
     * <p><strong>Lifecycle contract:</strong> the caller keeps full ownership of {@code model}.
     * The model must stay open for as long as the server runs — close the server first, then the
     * model. The attached server holds a native usage reference on the model, so a
     * {@link LlamaModel#close()} issued while the server is still running does not free native
     * state out from under the HTTP routes — instead it <em>blocks indefinitely</em> until the
     * server is stopped. Always {@link #close()} this server before closing the model.</p>
     *
     * @param model the loaded model whose native server context this server should serve; must
     *              not be {@code null} and must not be closed while the server runs
     * @param args  the HTTP-side llama-server arguments (e.g. {@code "--host", "127.0.0.1",
     *              "--port", "9931"}); must not be {@code null} or contain {@code null} elements
     */
    public NativeServer(LlamaModel model, String... args) {
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(args, "args");
        for (final String arg : args) {
            Objects.requireNonNull(arg, "args element");
        }
        this.args = args.clone();
        this.attachedModel = model;
        this.backend = NATIVE_BACKEND;
    }

    /**
     * Starts the native HTTP server (and its embedded WebUI) on a background thread and returns once it
     * listens. The server binds and begins serving {@code GET /health} before the model finishes loading;
     * poll {@code /health} for readiness. A worker a router started in a role that never listens (it
     * downloads a model, or measures the memory one needs) returns once it runs; {@link #isRunning()} is
     * {@code true} until the role is done.
     *
     * @return this server instance (for fluent / try-with-resources use)
     * @throws IllegalStateException if this instance was already started, or another
     *                               {@code NativeServer} is already running in this process
     * @throws net.ladenthin.llama.exception.LlamaException if the server could not listen (a port another
     *     program holds; the message names the address), or its arguments are refused
     */
    public NativeServer start() {
        synchronized (lifecycleLock) {
            if (handle != 0) {
                throw new IllegalStateException("NativeServer already started");
            }
            if (!RUNNING.compareAndSet(false, true)) {
                throw new IllegalStateException(
                        "another NativeServer is already running in this process (only one is supported)");
            }
            try {
                handle = attachedModel != null ? backend.startAttached(attachedModel, args) : backend.start(args);
            } catch (final RuntimeException | Error e) {
                RUNNING.set(false);
                throw e;
            }
            return this;
        }
    }

    /**
     * Reports whether the native server worker is currently running.
     *
     * <p>Note: this is {@code true} from the moment {@link #start()} returns, when the server listens, which
     * is before its model has loaded -- use {@code GET /health} to detect readiness.</p>
     *
     * @return {@code true} if the server has been started and its worker has not yet exited
     */
    public boolean isRunning() {
        synchronized (lifecycleLock) {
            final long h = handle;
            return h != 0 && backend.isRunning(h);
        }
    }

    /**
     * What the native server's worker returned once it has returned on its own: llama-server's exit
     * code, {@code 0} for a clean stop and non-zero when it failed -- a model that does not load, a port
     * it cannot bind (its log says why).
     *
     * @return the exit code, or {@code -1} while the worker runs, before {@link #start()} and after
     *     {@link #close()}, which frees the native handle
     */
    public int getExitCode() {
        synchronized (lifecycleLock) {
            final long h = handle;
            return h == 0 ? -1 : backend.exitCode(h);
        }
    }

    /**
     * Where the running server listens, as llama-server prints it: {@code http://<host>:<port>}
     * ({@code https://} behind TLS) or {@code unix://<path>}, one per address of {@code --host}; a server
     * bound to {@code 127.0.0.1} or {@code ::1} names itself {@code localhost} when that name resolves to
     * its address (llama.cpp b13406 and later). Unlike
     * {@link #getPort()}, which reads the arguments, this is the port the server bound -- the one the
     * system picked for {@code --port 0}, so a caller need not probe for a free port first, which another
     * program could take before the server binds it.
     *
     * @return the addresses, empty before {@link #start()} and after {@link #close()}
     */
    public List<String> getListeningAddresses() {
        synchronized (lifecycleLock) {
            final long h = handle;
            return h == 0 ? Collections.<String>emptyList() : backend.listeningAddresses(h);
        }
    }

    /**
     * Returns the bind host parsed from the arguments ({@code --host}), or {@code 127.0.0.1} when
     * absent. Best-effort convenience for logging; the authoritative value is what the native server
     * parsed. When {@code --host} lists several addresses, this is the first of them — see
     * {@link #getHosts()}.
     *
     * @return the configured bind host
     */
    public String getHost() {
        return getHosts().get(0);
    }

    /**
     * Returns every bind address parsed from the arguments (the last {@code --host}), else from
     * {@code LLAMA_ARG_HOST}, or a single {@code 127.0.0.1} when neither names one. Since llama.cpp b11104 {@code --host} takes a comma-separated
     * list (IP addresses and/or UNIX socket paths ending in {@code .sock}) and the server listens on
     * all of them; blanks around the commas are ignored, as upstream does. Best-effort convenience for
     * logging, like {@link #getHost()}.
     *
     * @return the configured bind addresses, never empty
     */
    public List<String> getHosts() {
        return hostsOf(args, System.getenv(HOST_ENV));
    }

    /**
     * The bind addresses of {@code args}: the last {@code --host}, as the parse takes it, else
     * {@code environmentHost} ({@code LLAMA_ARG_HOST}, which the parse applies before the argv), else
     * {@code 127.0.0.1}.
     *
     * @param args the server's arguments
     * @param environmentHost the value of {@code LLAMA_ARG_HOST}, or {@code null}
     * @return the bind addresses, never empty
     */
    static List<String> hostsOf(String[] args, @Nullable String environmentHost) {
        String value = lastValueOf(args, "--host");
        if (value == null) {
            value = environmentHost;
        }
        if (value != null) {
            final List<String> hosts = new ArrayList<>();
            for (final String host : value.split(",", -1)) {
                final String trimmed = host.trim();
                if (!trimmed.isEmpty()) {
                    hosts.add(trimmed);
                }
            }
            if (!hosts.isEmpty()) {
                return Collections.unmodifiableList(hosts);
            }
        }
        return Collections.singletonList(DEFAULT_HOST);
    }

    /** The value after the last {@code flag} of {@code args}, or {@code null}: the parse keeps the last one. */
    private static @Nullable String lastValueOf(String[] args, String flag) {
        // searched from the end: the first match from there is the last one
        for (int i = args.length - 2; i >= 0; i--) {
            if (flag.equals(args[i])) {
                return args[i + 1];
            }
        }
        return null;
    }

    /**
     * Returns the port parsed from the arguments (the last {@code --port}; {@code -p} is
     * {@code --prompt}), else {@code LLAMA_ARG_PORT}, else {@code 9931} (the upstream default since
     * llama.cpp b11521), also when the value is no number. Best-effort convenience for logging.
     *
     * @return the configured port
     */
    public int getPort() {
        return portOf(args, System.getenv(PORT_ENV));
    }

    /**
     * The port of {@code args}: the last {@code --port}, else {@code environmentPort}
     * ({@code LLAMA_ARG_PORT}, which the parse applies before the argv), else {@code 9931}.
     *
     * @param args the server's arguments
     * @param environmentPort the value of {@code LLAMA_ARG_PORT}, or {@code null}
     * @return the port
     */
    static int portOf(String[] args, @Nullable String environmentPort) {
        String value = lastValueOf(args, "--port");
        if (value == null) {
            value = environmentPort;
        }
        if (value == null) {
            return DEFAULT_PORT;
        }
        try {
            return Integer.parseInt(value.trim());
        } catch (final NumberFormatException e) {
            return DEFAULT_PORT;
        }
    }

    /**
     * Stops the native server if it is running and releases the native handle. Blocks until the
     * server has fully shut down. Safe to call more than once and from try-with-resources even if
     * {@link #start()} was never called (no-op then). Serialized with {@link #start()} and
     * {@link #isRunning()}: the native stop frees the handle, so two concurrent calls (a shutdown
     * hook and a try-with-resources, say) must not both pass the zero check, and a concurrent
     * {@link #isRunning()} must not query a handle that is being freed.
     */
    @Override
    public void close() {
        synchronized (lifecycleLock) {
            final long h = handle;
            if (h == 0) {
                return;
            }
            handle = 0;
            try {
                backend.stop(h);
            } finally {
                RUNNING.set(false);
            }
        }
    }

    /**
     * The argument vector as {@code toString} shows it: the value of every secret option
     * ({@link SecretArguments#isSecretOption}) replaced by {@link SecretArguments#REDACTED}.
     *
     * @return the redacted argument vector
     */
    @ToString.Include(name = "args")
    List<String> redactedArgs() {
        return SecretArguments.redact(Arrays.asList(args));
    }

    /**
     * Command-line entry point (what {@link ServerLauncher}, the classes jar's {@code Main-Class},
     * runs by default): starts the full native llama.cpp
     * server — WebUI included — forwarding every argument to it verbatim, and blocks until the
     * server exits or the JVM is asked to shut down (Ctrl-C / SIGTERM), stopping the server cleanly
     * on the way out. On Windows, Ctrl+Break is the JVM's: it prints a thread dump and the server
     * keeps running, where a standalone llama-server shuts down on it (llama.cpp #32080); stop it
     * with Ctrl+C.
     *
     * <p>This is the default runnable server. The Java-transport {@link OpenAiCompatServer} remains
     * available via its own {@code main} — run it explicitly with
     * {@code java -cp <jar> net.ladenthin.llama.server.OpenAiCompatServer …}.</p>
     *
     * @param args the llama-server command-line arguments, forwarded verbatim (e.g. {@code -m
     *             model.gguf --host 127.0.0.1 --port 9931}); pass {@code --help} for the full
     *             llama-server option list
     * @throws InterruptedException if interrupted while waiting for the server to exit
     */
    public static void main(String[] args) throws InterruptedException {
        // Own the server in a try/finally so close() is guaranteed on normal or exceptional exit of
        // the block (satisfies S2095 via the "close in a finally clause" option — try-with-resources
        // is not used because the shutdown hook must also call close() explicitly, which javac flags
        // under -Werror as an "explicit call to close() on an auto-closeable resource"). close() is
        // idempotent and serialized on lifecycleLock (see close()), so the finally block and the
        // shutdown hook may fire concurrently -- shutdown hooks run on their own thread -- and the
        // native server is stopped exactly once.
        final String[] commandLine = new String[args.length + 1];
        commandLine[0] = COMMAND_LINE_MARKER;
        System.arraycopy(args, 0, commandLine, 1, args.length);
        final NativeServer server = new NativeServer(commandLine);
        try {
            // Signalled by the shutdown hook so the main thread wakes immediately on Ctrl-C / SIGTERM
            // rather than waiting out a poll tick — and so the wait uses a bounded latch await instead
            // of Thread.sleep (banned by LlamaArchitectureTest.noThreadSleep).
            final CountDownLatch stopSignal = new CountDownLatch(1);
            // Graceful Ctrl-C / SIGTERM: the embedded server installs no signal handlers of its own
            // (see patches/0006), so the JVM-level shutdown hook is what stops it before exit.
            Runtime.getRuntime()
                    .addShutdownHook(new Thread(
                            () -> {
                                server.close();
                                stopSignal.countDown();
                            },
                            "jllama-native-server-shutdown"));
            server.start();
            // Keep the JVM alive until the native worker exits — on its own (e.g. a fatal startup/model
            // error that llama_server has already logged) or because the shutdown hook stopped it. The
            // bounded await returns early when the hook fires; on timeout we re-check isRunning() to
            // catch a self-terminated worker.
            while (server.isRunning() && !stopSignal.await(200L, TimeUnit.MILLISECONDS)) {
                // wait for the native worker to exit or the shutdown hook to fire
            }
            // A worker that ended on its own with an error (a model that does not load) made this
            // process exit with 0: a router that started it as a model worker read the 0 as a clean
            // stop and reported the model unloaded rather than failed. An uncaught exception is the exit
            // status a main has without System.exit (the noSystemExit rule).
            final int exitCode = server.getExitCode();
            if (exitCode > 0 && stopSignal.getCount() > 0) {
                throw new IllegalStateException(
                        "llama-server ended with exit code " + exitCode + " (its log above says why)");
            }
        } finally {
            server.close();
        }
    }

    /**
     * Sets (or clears) the router-mode <em>worker command</em> for this process — the command
     * line prefix used to spawn each model-worker subprocess when this server runs in router
     * mode. By default the upstream router re-executes its own binary, which inside a JVM is
     * {@code java} itself and cannot serve a model; point it at this library's bootstrap instead:
     *
     * <pre>{@code
     * String javaBin = System.getProperty("java.home") + File.separator + "bin" + File.separator + "java";
     * NativeServer.setWorkerCommand(javaBin, "-cp", System.getProperty("java.class.path"),
     *         "net.ladenthin.llama.server.NativeServer");
     * }</pre>
     *
     * <p>The tokens are kept by the native library, each as it is -- a JDK under
     * {@code C:\Program Files} or a classpath entry with spaces included -- and read by the native
     * router when it spawns a worker; the router's computed worker arguments ({@code --host},
     * {@code --port}, alias, model flags) are appended after them. They are not put into the process
     * environment (before 6.1.0 they were, whitespace-joined, which cut such a token in two and raced
     * with the environment reads of a concurrent load). A router that is already running uses the
     * new command for the workers it spawns afterwards.</p>
     *
     * <p>Calling with no tokens clears the override (workers re-exec the process binary again,
     * the upstream default).</p>
     *
     * @param command the worker command tokens, e.g. {@code "java", "-cp", "app.jar",
     *                "net.ladenthin.llama.server.NativeServer"}; empty clears the override
     * @throws IllegalArgumentException if a token is null or empty
     */
    public static void setWorkerCommand(String... command) {
        Objects.requireNonNull(command, "command");
        for (final String token : command) {
            if (token == null || token.isEmpty()) {
                throw new IllegalArgumentException("worker command tokens must be non-empty, got: " + token);
            }
        }
        LlamaLoader.initialize();
        setWorkerCommandNative(command.clone());
    }

    /**
     * Starts the native server on a worker thread and returns an opaque handle. The argv is
     * forwarded verbatim (with a synthetic {@code argv[0]}).
     */
    private static native long startNativeServer(String[] args);

    /**
     * Starts the attach-mode server (HTTP frontend over the given model's native server context)
     * on a worker thread and returns an opaque handle compatible with
     * {@link #stopNativeServer(long)} / {@link #isRunningNative(long)}.
     */
    private static native long startAttachedNativeServer(LlamaModel model, String[] args);

    /** Sets the router's worker command, each token as it is; no tokens clears it (patches/0008). */
    private static native void setWorkerCommandNative(String[] command);

    /** Signals shutdown, joins the worker thread, and frees the handle. */
    private static native void stopNativeServer(long handle);

    /** Whether the worker thread for the given handle is still running. */
    private static native boolean isRunningNative(long handle);

    /** What the worker of the given handle returned, {@code -1} while it runs. */
    private static native int exitCodeNative(long handle);

    /** Where the server of the given handle listens (jllama_server_listening_addresses). */
    private static native String[] listeningAddressesNative(long handle);
}
