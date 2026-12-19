// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import net.ladenthin.llama.exception.LlamaException;
import net.ladenthin.llama.value.RpcEndpoint;
import org.jspecify.annotations.Nullable;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Serves this machine's devices to llama.cpp RPC clients: the in-JVM counterpart of upstream's
 * {@code rpc-server}. A client offloads model layers here with
 * {@link net.ladenthin.llama.parameters.ModelParameters#setRpcServers(RpcEndpoint...)} (or
 * {@code --rpc host:port} on any llama.cpp tool), so one model can use the GPUs of several
 * machines.
 *
 * <pre>{@code
 * try (RpcServer server = RpcServer.startLocal(RpcEndpoint.DEFAULT_PORT)) {
 *     // clients on this machine can now use --rpc 127.0.0.1:50052
 *     server.awaitTermination();
 * }
 * }</pre>
 *
 * <p>By default the server offers every accelerator this library found (CUDA, Vulkan, Metal, ...),
 * or the CPU when there is none; see {@link #servedDevices()}. The overloads taking a device list
 * choose them by name instead, like upstream's {@code rpc-server --device}. That choice matters
 * more than it looks: llama.cpp's RPC client treats every operation as supported by the remote
 * device, so a served device that cannot run one aborts this process on the first graph that
 * needs it (the paravirtual GPU of a macOS virtual machine cannot multiply matrices, for
 * example). Serve {@code CPU} on such a machine. The server runs on a daemon thread of its own
 * until {@link #close()}.
 *
 * <p><strong>Security.</strong> The RPC protocol has no authentication and no encryption: anyone
 * who reaches the port can use the devices and read or write the tensors on them. The factories
 * therefore bind to loopback; {@link #startOnNetwork} is the explicit opt-in for another interface
 * and logs a warning. Use a trusted network or a tunnel (SSH, WireGuard).
 *
 * <p>Only one server may run per process (ggml keeps the server state in globals); a second
 * {@code start} while one is running throws {@link IllegalStateException}. It is not available on
 * Android builds without the {@code INTERNET} permission, which even a loopback socket needs there.
 */
public final class RpcServer implements AutoCloseable {

    /** Loopback, the only address the non-explicit factories bind to. */
    public static final String LOOPBACK = "127.0.0.1";

    /** How long {@code start} waits for the socket to be bound before it gives up. */
    static final long START_TIMEOUT_MILLIS = 10_000L;

    /** How long {@link #close()} waits for the server thread to end. */
    static final long STOP_TIMEOUT_MILLIS = 30_000L;

    /** How long a failed start waits for the server thread before it repeats the stop. */
    static final long STOP_RETRY_MILLIS = 100L;

    private static final Logger LOGGER = LoggerFactory.getLogger(RpcServer.class);

    /**
     * The single-instance slot. It is held until the server thread has ended <em>and</em> the start
     * failed or {@link #close()} ran: ggml-rpc keeps the server state in process globals, so a second
     * server must not start while the thread of the first can still bind, and a still-open
     * {@code RpcServer} whose {@code close()} would stop the globals must not see a newer server.
     */
    private static final AtomicBoolean ACTIVE = new AtomicBoolean();

    /** The largest TCP port. */
    private static final int MAX_PORT = 65535;

    /**
     * The native server operations. A seam of its own so the lifecycle here -- single instance,
     * bind failure, start timeout, stop -- is testable without the native library; production code
     * always uses {@link RpcServerNative}.
     */
    interface Backend {
        /**
         * Blocks for the life of the server, or returns at once when the socket cannot be bound.
         * {@code devices} is a comma-separated list of device names, empty for the default choice.
         */
        void serve(String host, int port, int threads, @Nullable String cacheDir, String devices);

        /** Makes a running {@link #serve} return. */
        void stop();

        /** Whether {@link #serve} is accepting connections. */
        boolean listening();

        /**
         * The port {@link #serve} listens on -- for port 0 the one the system picked --, 0 while it
         * does not listen.
         */
        int port();

        /**
         * Names of the devices {@link #serve} would offer for the same {@code devices} argument;
         * throws when a name is unknown.
         */
        String @Nullable [] devices(String devices);
    }

    private final RpcEndpoint endpoint;
    private final Thread thread;
    private final Backend backend;
    private final List<String> devices;
    private final long stopTimeoutMillis;
    private final AtomicInteger slotHolders;
    private final AtomicBoolean closed = new AtomicBoolean();

    private RpcServer(
            RpcEndpoint endpoint,
            Thread thread,
            Backend backend,
            List<String> devices,
            long stopTimeoutMillis,
            AtomicInteger slotHolders) {
        this.endpoint = endpoint;
        this.thread = thread;
        this.backend = backend;
        this.devices = devices;
        this.stopTimeoutMillis = stopTimeoutMillis;
        this.slotHolders = slotHolders;
    }

    /**
     * Starts a server on loopback with the default thread count and no tensor cache.
     *
     * @param port the TCP port, e.g. {@link RpcEndpoint#DEFAULT_PORT}; 0 for a free one the system picks,
     *     which {@link #getEndpoint()} names
     * @return the running server
     * @throws LlamaException when the port cannot be bound
     * @throws IllegalArgumentException when the port is outside 0..65535
     * @throws IllegalStateException when a server is already running in this process
     */
    public static RpcServer startLocal(int port) {
        return startLocal(port, Options.defaultThreads(), null);
    }

    /**
     * Starts a server on loopback.
     *
     * @param port the TCP port; 0 for a free one the system picks, which {@link #getEndpoint()} names
     * @param threads CPU threads the served CPU device uses, at least 1
     * @param cacheDir a directory where the server caches large tensors a client uploads, so a
     *     repeated load of the same model sends them only once; {@code null} for no cache
     * @return the running server
     * @throws LlamaException when the port cannot be bound
     * @throws IllegalArgumentException when the port is outside 0..65535 or the thread count below 1
     * @throws java.io.UncheckedIOException when the cache directory cannot be created
     * @throws IllegalStateException when a server is already running in this process
     */
    public static RpcServer startLocal(int port, int threads, @Nullable Path cacheDir) {
        return startLocal(port, threads, cacheDir, Collections.<String>emptyList());
    }

    /**
     * Starts a server on loopback that offers the named devices.
     *
     * @param port the TCP port; 0 for a free one the system picks, which {@link #getEndpoint()} names
     * @param threads CPU threads the served CPU device uses, at least 1
     * @param cacheDir tensor cache directory, or {@code null}
     * @param devices device names as llama.cpp reports them, e.g. {@code [CPU]} or
     *     {@code [CUDA0, CUDA1]}; empty for the default choice
     * @return the running server
     * @throws LlamaException when the port cannot be bound or a device name is unknown
     * @throws IllegalArgumentException when the port is outside 0..65535, or a device name is empty or
     *     contains a comma
     * @throws IllegalStateException when a server is already running in this process
     */
    public static RpcServer startLocal(int port, int threads, @Nullable Path cacheDir, List<String> devices) {
        return start(LOOPBACK, port, threads, cacheDir, devices, RpcServerNative.INSTANCE, START_TIMEOUT_MILLIS);
    }

    /**
     * Starts a server on another interface. The protocol is unauthenticated and unencrypted, so
     * this is the explicit opt-in: expose it only on a trusted network.
     *
     * @param bindAddress an IPv4 address of this machine, or {@code 0.0.0.0} for every interface
     * @param port the TCP port; 0 for a free one the system picks, which {@link #getEndpoint()} names
     * @param threads CPU threads the served CPU device uses, at least 1
     * @param cacheDir tensor cache directory, or {@code null}
     * @return the running server
     * @throws LlamaException when the port cannot be bound
     * @throws IllegalArgumentException when the address is not an IPv4 literal or the port is outside
     *     0..65535
     * @throws IllegalStateException when a server is already running in this process
     */
    public static RpcServer startOnNetwork(String bindAddress, int port, int threads, @Nullable Path cacheDir) {
        return startOnNetwork(bindAddress, port, threads, cacheDir, Collections.<String>emptyList());
    }

    /**
     * Starts a server on another interface that offers the named devices; see
     * {@link #startOnNetwork(String, int, int, Path)} for the security caveat.
     *
     * @param bindAddress an IPv4 address of this machine, or {@code 0.0.0.0} for every interface
     * @param port the TCP port; 0 for a free one the system picks, which {@link #getEndpoint()} names
     * @param threads CPU threads the served CPU device uses, at least 1
     * @param cacheDir tensor cache directory, or {@code null}
     * @param devices device names, e.g. {@code [CPU]}; empty for the default choice
     * @return the running server
     * @throws LlamaException when the port cannot be bound or a device name is unknown
     * @throws IllegalArgumentException when the address is not an IPv4 literal, the port is outside
     *     0..65535, or a device name is empty or contains a comma
     * @throws IllegalStateException when a server is already running in this process
     */
    public static RpcServer startOnNetwork(
            String bindAddress, int port, int threads, @Nullable Path cacheDir, List<String> devices) {
        Options.requireIpv4Literal(bindAddress);
        if (!LOOPBACK.equals(bindAddress)) {
            LOGGER.warn(
                    "RpcServer listens on {}:{}. The RPC protocol has no authentication and no encryption"
                            + " -- never expose it to an untrusted network.",
                    bindAddress,
                    port);
        }
        return start(bindAddress, port, threads, cacheDir, devices, RpcServerNative.INSTANCE, START_TIMEOUT_MILLIS);
    }

    /** The lifecycle of {@link #startLocal}/{@link #startOnNetwork}, on an explicit backend and timeout. */
    static RpcServer start(
            RpcEndpoint endpoint,
            int threads,
            @Nullable Path cacheDir,
            List<String> devices,
            Backend backend,
            long startTimeoutMillis) {
        return start(
                endpoint.getHost(),
                endpoint.getPort(),
                threads,
                cacheDir,
                devices,
                backend,
                startTimeoutMillis,
                STOP_TIMEOUT_MILLIS);
    }

    /** The same with an explicit stop timeout. */
    static RpcServer start(
            RpcEndpoint endpoint,
            int threads,
            @Nullable Path cacheDir,
            List<String> devices,
            Backend backend,
            long startTimeoutMillis,
            long stopTimeoutMillis) {
        return start(
                endpoint.getHost(),
                endpoint.getPort(),
                threads,
                cacheDir,
                devices,
                backend,
                startTimeoutMillis,
                stopTimeoutMillis);
    }

    /** The same on a host and a port, which may be 0 for one the system picks. */
    static RpcServer start(
            String host,
            int port,
            int threads,
            @Nullable Path cacheDir,
            List<String> devices,
            Backend backend,
            long startTimeoutMillis) {
        return start(host, port, threads, cacheDir, devices, backend, startTimeoutMillis, STOP_TIMEOUT_MILLIS);
    }

    /**
     * The lifecycle on an explicit backend, start timeout and stop timeout; the stop timeout bounds
     * the wait of a failed start and of {@link #close()} for the server thread. Port 0 serves on a port
     * the system picks, which the backend names once it listens (TODO X1-13: a port probed for and found
     * free can be taken by another program before the server binds it).
     */
    static RpcServer start(
            String host,
            int port,
            int threads,
            @Nullable Path cacheDir,
            List<String> devices,
            Backend backend,
            long startTimeoutMillis,
            long stopTimeoutMillis) {
        if (port < 0 || port > MAX_PORT) {
            throw new IllegalArgumentException("port must be between 0 and " + MAX_PORT + ", was " + port);
        }
        if (threads < 1) {
            throw new IllegalArgumentException("threads must be at least 1, was " + threads);
        }
        String requested = host + ":" + port;
        String deviceList = joinDevices(devices);
        if (!ACTIVE.compareAndSet(false, true)) {
            throw new IllegalStateException("cannot start an RPC server on " + requested
                    + ": an RpcServer is already running in this process; close it first");
        }
        // two holders of the slot once the thread runs: the thread itself and this start (later the
        // RpcServer, whose close() releases that share); the last one to let go frees the slot
        AtomicInteger slotHolders = new AtomicInteger(2);
        boolean threadStarted = false;
        boolean started = false;
        try {
            // resolved before the thread starts, so an unknown name fails here and not in the thread
            List<String> served = servedDevices(backend, deviceList);
            String cache = cacheDir == null ? null : createDirectories(cacheDir).toString();
            AtomicReference<Throwable> failure = new AtomicReference<>();
            Thread thread = new Thread(
                    () -> {
                        try {
                            backend.serve(host, port, threads, cache, deviceList);
                        } catch (Throwable t) {
                            failure.set(t);
                        } finally {
                            releaseSlotShare(slotHolders);
                        }
                    },
                    "jllama-rpc-server-" + port);
            thread.setDaemon(true);
            thread.start();
            threadStarted = true;
            if (!awaitListening(thread, backend, startTimeoutMillis)) {
                if (!stopAndJoin(thread, backend, stopTimeoutMillis)) {
                    String message = "RPC server on " + requested + " did not come up and its thread did not end"
                            + " within " + stopTimeoutMillis + " ms after the stop; RPC servers stay unavailable"
                            + " in this process until it ends";
                    LOGGER.warn(message);
                    throw new LlamaException(message);
                }
                Throwable cause = failure.get();
                throw new LlamaException("RPC server could not listen on " + requested
                        + (cause == null ? " (is the port already in use?)" : ": " + cause.getMessage()));
            }
            int bound = port != 0 ? port : backend.port();
            if (bound < 1 || bound > MAX_PORT) {
                // stopped like a server that did not come up; a client could not reach it anyway
                if (!stopAndJoin(thread, backend, stopTimeoutMillis)) {
                    LOGGER.warn(
                            "RPC server on {} names no port and its thread did not end within {} ms after the"
                                    + " stop; RPC servers stay unavailable in this process until it ends",
                            requested,
                            stopTimeoutMillis);
                }
                throw new LlamaException("RPC server on " + requested + " listens on a port it does not name");
            }
            RpcEndpoint endpoint = RpcEndpoint.of(host, bound);
            thread.setName("jllama-rpc-server-" + bound);
            RpcServer server = new RpcServer(endpoint, thread, backend, served, stopTimeoutMillis, slotHolders);
            started = true;
            return server;
        } finally {
            if (!threadStarted) {
                ACTIVE.set(false);
            } else if (!started) {
                releaseSlotShare(slotHolders);
            }
        }
    }

    /** Lets go of one share of the single-instance slot; the last share frees it. */
    private static void releaseSlotShare(AtomicInteger slotHolders) {
        if (slotHolders.decrementAndGet() == 0) {
            ACTIVE.set(false);
        }
    }

    /**
     * A short description for logs.
     *
     * @return the endpoint and whether the server still runs
     */
    @Override
    public String toString() {
        return "RpcServer[" + endpoint + (isRunning() ? ", running]" : ", stopped]");
    }

    /**
     * The address clients use for this server.
     *
     * @return {@code host:port}
     */
    public RpcEndpoint getEndpoint() {
        return endpoint;
    }

    /**
     * The devices this server offers.
     *
     * @return device names as llama.cpp reports them, e.g. {@code [CPU]}
     */
    public List<String> getDevices() {
        return Collections.unmodifiableList(devices);
    }

    /**
     * Whether the server still accepts clients.
     *
     * @return {@code false} once closed
     */
    public boolean isRunning() {
        return !closed.get() && thread.isAlive();
    }

    /**
     * Blocks until the server is closed, e.g. by a shutdown hook.
     *
     * @throws InterruptedException when the waiting thread is interrupted
     */
    public void awaitTermination() throws InterruptedException {
        thread.join();
    }

    /**
     * Stops the server: the client being served is disconnected, the port is released. Idempotent.
     * The native stop waits up to 30 seconds for the native server to end and throws when it has not;
     * otherwise this waits up to 30 seconds for the server thread and logs a warning should it still be
     * alive then. Either way no other server can start in this process until that thread has ended.
     *
     * @throws LlamaException when the native server has not ended 30 seconds after the stop
     */
    @Override
    public void close() {
        if (!closed.compareAndSet(false, true)) {
            return;
        }
        try {
            backend.stop();
            joinQuietly(thread, stopTimeoutMillis);
            if (thread.isAlive()) {
                LOGGER.warn(
                        "RPC server thread on {} is still alive {} ms after the stop; RPC servers stay"
                                + " unavailable in this process until it ends",
                        endpoint,
                        stopTimeoutMillis);
            }
        } finally {
            releaseSlotShare(slotHolders);
        }
    }

    /**
     * The devices a server started now would offer: every accelerator, else the CPU.
     *
     * @return device names as llama.cpp reports them, e.g. {@code [CUDA0]} or {@code [CPU]}
     */
    public static List<String> servedDevices() {
        return servedDevices(RpcServerNative.INSTANCE, "");
    }

    static List<String> servedDevices(Backend backend, String deviceList) {
        String[] devices = backend.devices(deviceList);
        return devices == null ? Collections.<String>emptyList() : Collections.unmodifiableList(Arrays.asList(devices));
    }

    /** The comma-separated form the native layer takes; rejects what would split differently. */
    static String joinDevices(List<String> devices) {
        StringBuilder joined = new StringBuilder();
        for (String device : devices) {
            if (device.trim().isEmpty() || device.indexOf(',') >= 0) {
                throw new IllegalArgumentException("invalid device name '" + device + "' in " + devices);
            }
            if (joined.length() > 0) {
                joined.append(',');
            }
            joined.append(device.trim());
        }
        return joined.toString();
    }

    /**
     * Command-line entry: {@code java -cp <jar> net.ladenthin.llama.RpcServer [--host 127.0.0.1]
     * [--port 50052] [--threads N] [--cache DIR] [--device NAME[,NAME...]]}. Runs until the process
     * is stopped.
     *
     * @param args the command line
     * @throws InterruptedException when interrupted while serving
     */
    public static void main(String[] args) throws InterruptedException {
        Options options = Options.parse(args);
        if (options.help) {
            System.out.println(Options.USAGE);
            return;
        }
        RpcServer server = LOOPBACK.equals(options.host)
                ? startLocal(options.port, options.threads, options.cacheDir, options.devices)
                : startOnNetwork(options.host, options.port, options.threads, options.cacheDir, options.devices);
        Runtime.getRuntime().addShutdownHook(new Thread(server::close, "jllama-rpc-server-shutdown"));
        System.out.println("RpcServer listening on " + server.getEndpoint() + ", serving " + server.getDevices());
        server.awaitTermination();
    }

    /** The parsed command line of {@link #main}. */
    static final class Options {

        static final String USAGE = "usage: java -cp <jar> net.ladenthin.llama.RpcServer"
                + " [--host 127.0.0.1] [--port " + RpcEndpoint.DEFAULT_PORT + "] [--threads N] [--cache DIR]"
                + " [--device NAME[,NAME...]]";

        String host = LOOPBACK;
        int port = RpcEndpoint.DEFAULT_PORT;
        int threads = defaultThreads();

        @Nullable
        Path cacheDir;

        List<String> devices = new ArrayList<>();

        boolean help;

        static Options parse(String... args) {
            Options options = new Options();
            for (int i = 0; i < args.length; i++) {
                String arg = args[i];
                switch (longForm(arg)) {
                    case "--help":
                        options.help = true;
                        break;
                    case "--host":
                        options.host = value(args, ++i, arg);
                        requireIpv4Literal(options.host);
                        break;
                    case "--port":
                        options.port = number(value(args, ++i, arg), arg);
                        break;
                    case "--threads":
                        options.threads = number(value(args, ++i, arg), arg);
                        break;
                    case "--cache":
                        options.cacheDir = Paths.get(value(args, ++i, arg));
                        break;
                    case "--device":
                        addDevices(options.devices, value(args, ++i, arg));
                        break;
                    default:
                        throw new IllegalArgumentException("unknown argument: " + arg + "\n" + USAGE);
                }
            }
            return options;
        }

        /** The long spelling of a short option; anything else is returned as it is. */
        private static String longForm(String arg) {
            switch (arg) {
                case "-h":
                    return "--help";
                case "-H":
                    return "--host";
                case "-p":
                    return "--port";
                case "-t":
                    return "--threads";
                case "-c":
                    return "--cache";
                case "-d":
                    return "--device";
                default:
                    return arg;
            }
        }

        /** Adds a comma-separated device list; repeated options accumulate, empty entries are dropped. */
        private static void addDevices(Collection<String> devices, String list) {
            for (String device : list.split(",", -1)) {
                String name = device.trim();
                if (!name.isEmpty()) {
                    devices.add(name);
                }
            }
        }

        /** Upstream's rpc-server default: half the hardware threads, at least one. */
        static int defaultThreads() {
            return Math.max(1, Runtime.getRuntime().availableProcessors() / 2);
        }

        /**
         * The native server binds with {@code inet_addr}, so only a dotted IPv4 literal works; a host
         * name would fail inside the native layer with no indication why.
         */
        static void requireIpv4Literal(String address) {
            String[] parts = address.split("\\.", -1);
            boolean valid = parts.length == 4;
            for (int i = 0; valid && i < parts.length; i++) {
                String part = parts[i];
                valid = !part.isEmpty()
                        && part.length() <= 3
                        && part.chars().allMatch(c -> c >= '0' && c <= '9')
                        && Integer.parseInt(part) <= 255;
            }
            if (!valid) {
                throw new IllegalArgumentException(
                        "bind address '" + address + "' is not an IPv4 literal such as 127.0.0.1 or 0.0.0.0");
            }
        }

        private static String value(String[] args, int index, String flag) {
            if (index >= args.length) {
                throw new IllegalArgumentException(flag + " needs a value");
            }
            return args[index];
        }

        private static int number(String text, String flag) {
            try {
                return Integer.parseInt(text);
            } catch (NumberFormatException e) {
                throw new IllegalArgumentException(flag + " expects a number, got '" + text + "'", e);
            }
        }
    }

    private static boolean awaitListening(Thread thread, Backend backend, long timeoutMillis) {
        long deadline = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(timeoutMillis);
        while (System.nanoTime() < deadline) {
            if (backend.listening()) {
                return true;
            }
            if (!thread.isAlive()) {
                return false;
            }
            try {
                // returns at once when the server thread ends (bind failed), else polls again
                thread.join(10);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                break;
            }
        }
        // still binding after the timeout, or interrupted: the caller stops the thread
        return false;
    }

    /**
     * Stops a server thread that did not come up and waits for it to end. The stop is repeated while
     * the thread lives: the native stop keeps a request that arrives while the serve call runs, also
     * before the bind (a slow device initialization), but one issued before the thread has entered the
     * serve call is a no-op, and the server would go on listening after the start has failed. An
     * interrupt of the calling thread does not cut the wait short; it is restored afterwards.
     *
     * @return whether the thread has ended; when it has not, it keeps the single-instance slot until it
     *     does, and the caller reports that
     */
    private static boolean stopAndJoin(Thread thread, Backend backend, long timeoutMillis) {
        boolean interrupted = Thread.interrupted();
        long deadline = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(timeoutMillis);
        try {
            while (thread.isAlive() && System.nanoTime() < deadline) {
                backend.stop();
                try {
                    thread.join(STOP_RETRY_MILLIS);
                } catch (InterruptedException e) {
                    interrupted = true;
                }
            }
        } finally {
            if (interrupted) {
                Thread.currentThread().interrupt();
            }
        }
        return !thread.isAlive();
    }

    private static void joinQuietly(Thread thread, long millis) {
        try {
            thread.join(millis);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
    }

    private static Path createDirectories(Path dir) {
        try {
            return Files.createDirectories(dir);
        } catch (IOException e) {
            throw new UncheckedIOException("cannot create the RPC tensor cache directory " + dir, e);
        }
    }
}
