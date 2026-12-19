// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
// SPDX-FileCopyrightText: 2023-2025 Konstantin Herud
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.loader;

import java.io.BufferedInputStream;
import java.io.BufferedReader;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.net.URISyntaxException;
import java.net.URL;
import java.nio.channels.FileChannel;
import java.nio.channels.FileLock;
import java.nio.channels.OverlappingFileLockException;
import java.nio.charset.Charset;
import java.nio.charset.StandardCharsets;
import java.nio.file.FileAlreadyExistsException;
import java.nio.file.Files;
import java.nio.file.InvalidPathException;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.nio.file.attribute.BasicFileAttributes;
import java.nio.file.attribute.FileTime;
import java.nio.file.attribute.PosixFileAttributeView;
import java.nio.file.attribute.PosixFilePermission;
import java.nio.file.attribute.PosixFilePermissions;
import java.nio.file.attribute.UserPrincipal;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.Collections;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;
import java.util.jar.JarFile;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import java.util.zip.ZipEntry;
import lombok.ToString;
import org.jspecify.annotations.Nullable;

/**
 * Set the system property {@code net.ladenthin.llama.lib.path} appropriately
 * so that the library can find {@code *.dll}, {@code *.dylib} and
 * {@code *.so} files, according to the current OS (Windows, Linux, macOS).
 *
 * <p>The library files are extracted from the natives jars on the classpath: one directory per
 * backend, {@code net/ladenthin/llama/<os>/<arch>/<backend>/}. The directory of a {@link
 * #LIBRARY_BACKENDS library backend} ({@code cpu}, or {@code metal} on macOS) holds the {@code jllama}
 * library, with ggml's shared libraries and CPU modules next to it in a modular build; the directory
 * of a {@link #MODULE_BACKENDS module backend} (a GPU natives jar) holds one ggml backend module. All
 * of them are extracted into one directory, the library is loaded, and its {@code JNI_OnLoad} has ggml
 * load every module found there -- so adding a GPU natives jar to the classpath adds its backend, and
 * nothing in the jars overlaps. {@code net.ladenthin.llama.backend} narrows the modules (see {@link
 * #selectModules}).
 *
 * <p>Historically the loader also honoured a {@code net.ladenthin.llama.lib.name}
 * property that overrode the resolved library filename. Upstream removed the
 * code path that read it in {@code kherud/java-llama.cpp} commit {@code 6bb63e1}
 * (&quot;add ggml shared library to binding&quot;) when the loader was extended to
 * load multiple shared libraries (ggml + jllama) as separate files &mdash; the
 * single-name-override model is incompatible with that. The Javadoc mention
 * has since been a documentation lie in both upstream and this fork; it has
 * now been removed here, and the corresponding {@code getLibName()} getter
 * has been deleted from {@code LlamaSystemProperties}.
 *
 * <p>usage: call {@link #initialize()} before using the library.
 *
 * @author leo
 */
@SuppressWarnings("UseOfSystemOutOrSystemErr")
@ToString
public class LlamaLoader {

    /**
     * Private monitor guarding {@link #initialize()}. Synchronizing on this
     * dedicated object instead of {@code LlamaLoader.class} keeps the lock
     * private to this class, so untrusted code that can reach the public
     * {@code LlamaLoader} type cannot acquire the same intrinsic lock and
     * interfere with library initialization (SpotBugs
     * {@code USO_UNSAFE_STATIC_METHOD_SYNCHRONIZATION}).
     */
    private static final Object INITIALIZE_LOCK = new Object();

    /**
     * Whether a library was loaded; from then on {@link #initialize()} does nothing. Only read and
     * written under the lock.
     */
    private static boolean loaded = false;

    /** {@code net.ladenthin.llama.lib.path} at the successful load, to name a later change. */
    private static @Nullable String loadedLibPath;

    /** {@code net.ladenthin.llama.backend} at the successful load, to name a later change. */
    private static @Nullable String loadedBackend;

    /** The last ignored change {@link #initialize()} reported, so a repeated call does not repeat it. */
    private static @Nullable String reportedChange;

    /** Whether {@link #initialize()} is running; only read and written under the lock. */
    private static boolean initializing = false;

    private static final LlamaSystemProperties systemProperties = new LlamaSystemProperties();
    private static final NativeLibraryPermissionSetter permissionSetter = new NativeLibraryPermissionSetter(System.err);

    /**
     * The {@code dlopen} / {@code LoadLibrary} reason of the most recent {@link
     * #loadNativeLibrary(Path)} failure, so the error thrown at the end of {@link #initialize()} can
     * name the missing dependency rather than pointing at stderr.
     *
     * <p>Why this is worth a field: "the library is not in the jar" and "the library is there but one
     * of its {@code DT_NEEDED} dependencies is not" are indistinguishable without it, and the second
     * one is what a consumer actually hits -- a plain Ubuntu server image has no {@code libgomp.so.1},
     * which {@code libggml-base.so} declares, so the whole jar fails with a message that reads like a
     * packaging defect (measured; see {@code docs/benchmarks/gpu-module-jars.md}). The Android branch
     * of {@link #initialize()} already carries the reason into its tried-path entry for exactly this
     * argument; the natives-jar branch did not. Written only from {@link #loadNativeLibrary(Path)},
     * which runs under {@code initialize()}'s lock, and {@code volatile} so a later reader on another
     * thread sees it. Package-private so {@code LlamaLoaderTest} can assert that a failed load records
     * a reason at all -- the thrown message is otherwise only observable with a broken natives jar on
     * the classpath.
     */
    static volatile @Nullable String lastLoadFailure;

    /**
     * Classpath root of the bundled native libraries, without a leading slash because it is
     * resolved through the {@link ClassLoader} (see {@link #resource(String)}). Below it every
     * backend has its own directory, {@code <os>/<arch>/<backend>/}, and each natives jar
     * carries exactly one of them, so any combination of natives jars can share one classpath.
     * It must NOT be derived from this loader's own Java package, which moved to
     * {@code net.ladenthin.llama.loader} during the layered restructure.
     */
    static final String NATIVE_RESOURCE_BASE = "net/ladenthin/llama";

    /**
     * The backend directories that hold the {@code jllama} library itself: {@code metal} (the macOS
     * build, with Metal compiled in) and {@code cpu} (every other platform), tried in this order. A
     * classpath has one of them per platform, and everything -- the library, its sibling files and
     * every GPU module -- is extracted into that backend's directory.
     */
    static final Set<String> LIBRARY_BACKENDS =
            Collections.unmodifiableSet(new LinkedHashSet<>(Arrays.asList("metal", "cpu")));

    /**
     * The backend directories that hold a ggml backend module ({@code libggml-cuda.so}, {@code
     * ggml-vulkan.dll}, ...) and nothing the JVM loads itself: a GPU natives jar. Every one present on
     * the classpath is extracted next to the library, where ggml loads it at {@code JNI_OnLoad} in
     * its own fixed order (CUDA, HIP, SYCL, Vulkan, OpenCL, OpenVINO); a module whose vendor runtime
     * is missing loads nothing and registers no device, and llama.cpp counts a GPU that two backends
     * reach only once. The order here is the one of {@code natives.csv} and decides nothing.
     */
    static final Set<String> MODULE_BACKENDS = Collections.unmodifiableSet(
            new LinkedHashSet<>(Arrays.asList("cuda13", "rocm", "sycl", "vulkan", "opencl", "openvino")));

    /**
     * The ggml module each {@link #MODULE_BACKENDS module backend} ships, as the base name
     * {@link System#mapLibraryName} turns into the platform's file name ({@code libggml-cuda.so},
     * {@code ggml-cuda.dll}). The jar branch never needs it (a module jar is recognised by its
     * directory); the directory branch does, because a natives directory a consumer assembled by
     * hand holds the modules flat next to the library and nothing else says which backends they
     * are. Held to the {@code library} column of {@code natives.csv} by {@code check-natives.py}.
     */
    static final Map<String, String> MODULE_LIBRARY_NAMES;

    static {
        Map<String, String> names = new LinkedHashMap<>();
        names.put("cuda13", "ggml-cuda");
        names.put("rocm", "ggml-hip");
        names.put("sycl", "ggml-sycl");
        names.put("vulkan", "ggml-vulkan");
        names.put("opencl", "ggml-opencl");
        names.put("openvino", "ggml-openvino");
        MODULE_LIBRARY_NAMES = Collections.unmodifiableMap(names);
    }

    /**
     * The module backends that are <em>not</em> extracted unless {@code net.ladenthin.llama.backend}
     * names them, even with their jar on the classpath.
     *
     * <p>Every other module jar is additive because the rule holds for it: a module whose vendor
     * runtime is missing does not open, and the model runs on the CPU modules. <b>OpenVINO breaks that
     * rule in both directions</b>, measured 2026-10-11 (see {@code docs/benchmarks/gpu-module-jars.md}).
     * Its CPU plugin opens fine and contributes a <em>device</em>, so llama.cpp's device selection
     * prefers it: on a host without an Intel accelerator the same model on the same machine fell from
     * 490.4 to 29.4 tokens/s of prompt processing and from 34.5 to <b>0.2</b> of generation -- five
     * seconds per token, with inference still reporting success, so a consumer who merely has the jar
     * on the classpath gets a silent 172x regression. And it needs {@code libOpenCL.so.1}, which the
     * OpenVINO runtime archive does not contain, so on a machine without an ICD loader it fails to open
     * and contributes nothing -- the additive premise fails at both ends.
     *
     * <p>Opt-in keeps the jar useful for the hardware it is for (an Intel GPU or NPU) without charging
     * everyone else for having it on the classpath. The loader says so on stderr rather than skipping
     * in silence.
     */
    static final Set<String> OPT_IN_BACKENDS = Collections.singleton("openvino");

    /**
     * Optional file in a backend directory naming sibling files (one per line, {@code #}
     * comments allowed) to extract and load, in order, before that backend's library &mdash;
     * e.g. the OpenCL ICD loader bundled with OpenVINO on Windows, which Windows would not find
     * next to the library on its own.
     */
    static final String BACKEND_EXTRAS_FILE = "jllama-extras.txt";

    /**
     * Optional file in a backend directory naming sibling files (same format as {@link
     * #BACKEND_EXTRAS_FILE}) that are only extracted next to the library, never loaded by Java:
     * the shared ggml libraries the library finds through its {@code $ORIGIN} run path, and the
     * backend modules it loads itself from its own directory: one CPU module per instruction-set
     * level in a {@code JLLAMA_BACKEND_DL} build, of which ggml picks the best for the running CPU,
     * and the GPU module of every module backend on the classpath. Loading them from Java would defeat
     * exactly that choice. A module backend's directory has this file and no library.
     */
    static final String BACKEND_FILES_FILE = "jllama-files.txt";

    /**
     * File every natives directory carries, written by the build ({@code llama/CMakeLists.txt}):
     * {@code key=value} lines naming the build it came from. A module is extracted next to a library
     * of the same {@link #BUILD_KEY_LLAMA_CPP llama.cpp tag} only (see {@link #requireSameBuild}).
     */
    static final String BACKEND_BUILD_FILE = "jllama-build.txt";

    /** The key of {@link #BACKEND_BUILD_FILE} naming the llama.cpp tag the directory was built from. */
    static final String BUILD_KEY_LLAMA_CPP = "llama.cpp";

    /** The upstream commit that was fetched for that tag. */
    static final String BUILD_KEY_LLAMA_CPP_COMMIT = "llama.cpp.commit";

    /** The {@code net.ladenthin:llama} version the directory belongs to. */
    static final String BUILD_KEY_JLLAMA_VERSION = "jllama.version";

    /** The java-llama.cpp commit the directory was built from ({@code -dirty} when the tree had local changes). */
    static final String BUILD_KEY_JLLAMA_COMMIT = "jllama.commit";

    /** The ids of the {@code llama/patches} carried on top of upstream, comma-separated. */
    static final String BUILD_KEY_PATCHES = "patches";

    /** One SHA-256 over the names and contents of the carried patches. */
    static final String BUILD_KEY_PATCHES_SHA256 = "patches.sha256";

    /** The natives jar classifier the directory is published as. */
    static final String BUILD_KEY_CLASSIFIER = "classifier";

    /** The compiler that built the directory. */
    static final String BUILD_KEY_COMPILER = "compiler";

    /** The vendor toolkit a GPU module was built against, or {@code none}. */
    static final String BUILD_KEY_TOOLKIT = "toolkit";

    /** Whether the libraries carry an OS code signature ({@code yes}/{@code no}). */
    static final String BUILD_KEY_SIGNED = "signed";

    /**
     * The keys besides the tag a module must share with its library where the library records them
     * (see {@link #requireSameBuild}): the same tag from another version or patch set is another ggml.
     */
    private static final List<String> SAME_BUILD_KEYS =
            Collections.unmodifiableList(Arrays.asList(BUILD_KEY_JLLAMA_VERSION, BUILD_KEY_PATCHES_SHA256));

    /**
     * The parsed {@link #BACKEND_BUILD_FILE} of the library that was loaded, empty before a load and
     * for a library loaded from a directory that carries none. Set by the branch that loaded it --
     * only after its {@code System.load} succeeded, so a refused or failed start leaves it as it was --
     * once per JVM (after a successful load {@link #initialize()} does nothing), read by {@link
     * #getBuildInfo()}.
     */
    private static final AtomicReference<Map<String, String>> LOADED_BUILD =
            new AtomicReference<>(Collections.<String, String>emptyMap());

    /**
     * Prefix of the per-backend extraction subdirectory below the temp dir,
     * {@code jllama-backend-<backend>-<key>} (see {@link #extractionDirectoryName}). Deliberately
     * starts with {@code jllama} so {@link #shouldCleanPath(Path)} matches it during cleanup.
     */
    static final String BACKEND_TEMP_DIR_PREFIX = "jllama-backend-";

    /**
     * How long an extraction directory of <em>another</em> build is left alone after it was last
     * touched. A JVM touches its directory when it starts extracting into it, so a directory younger
     * than this may belong to a JVM that is still starting; an older one is a leftover of a build that
     * is not on this classpath, and the next start of any build removes it. The directories of the
     * builds on this classpath are never removed (see {@link #cleanup(Set)}).
     */
    static final Duration STALE_EXTRACTION_AGE = Duration.ofMinutes(10);

    /**
     * File-name endings of what the flat layout before 6.0.0 extracted (see
     * {@link #isFlatLayoutLibraryName}). Of those names only {@code jllama.dll}, the older Windows
     * {@code llama*.dll}/{@code ggml*.dll} and {@code ggml-metal.metal} ever carried a cleanup prefix:
     * the Linux and macOS library was {@code libjllama.so}/{@code libjllama.dylib}
     * ({@code System.mapLibraryName}), which no cleanup removed, before 6.0.0 or after.
     */
    private static final List<String> FLAT_LAYOUT_SUFFIXES =
            Collections.unmodifiableList(Arrays.asList(".so", ".dll", ".dylib", ".jnilib", ".metal"));

    /**
     * The tail an interrupted copy of the flat layout left: up to 5.1.0 every file was written through
     * {@code Files.createTempFile(dir, name + ".", ".tmp")}, whose random middle part is a decimal
     * number, and moved into place; a JVM that died mid-copy left {@code <name>.<digits>.tmp}.
     */
    private static final Pattern FLAT_LAYOUT_TEMP_COPY = Pattern.compile("\\.\\d+\\.tmp$");

    /** Static utility holder; not instantiable. */
    private LlamaLoader() {}

    /**
     * Loads the native library: from {@code net.ladenthin.llama.lib.path}, {@code java.library.path} or
     * the natives jars on the classpath (see the class description).
     *
     * <p>Idempotent: after the first successful load every further call returns at once. A JVM cannot
     * unload a library, so a {@code net.ladenthin.llama.lib.path} or {@code net.ladenthin.llama.backend}
     * changed after the load can no longer take effect; such a change is named once on stderr instead
     * of loading a second copy of the library. A load that failed is tried again by the next call.
     *
     * @throws UnsatisfiedLinkError if no library could be loaded; the message names every place tried
     */
    public static void initialize() {
        runOnceOnThisThread(LlamaLoader::loadOnce);
    }

    /**
     * For the loader tests: {@link #initialize()}, with {@code beforeLoad} run under the lock right before
     * the library is searched for, so that a test can start another thread while this one holds the lock.
     *
     * @param beforeLoad what to run before the load
     */
    static void initializeForTesting(Runnable beforeLoad) {
        runOnceOnThisThread(() -> {
            beforeLoad.run();
            loadOnce();
        });
    }

    /**
     * Runs {@code body} under the initialization lock, unless this thread is already inside it.
     *
     * <p>Loading the library re-enters {@link #initialize()} on the same thread: the library's
     * {@code JNI_OnLoad} calls {@code GetFieldID} on {@code LlamaModel}, which initializes that class,
     * whose static block calls {@code initialize()}. The lock is reentrant, so without this guard the
     * nested call ran a second, complete load while the first was still inside {@code System.load}:
     * it deleted the extracted files and, with GPU module jars on the classpath, extracted every one
     * of them again over the library being loaded. Any class but {@code LlamaModel} as the first entry
     * point reached it -- {@code RpcServer} hung its start in the RPC smoke that way. Calls from other threads,
     * and later calls from this one, still run the body; only the nested one returns at once.
     *
     * @param body what to run
     */
    static void runOnceOnThisThread(Runnable body) {
        synchronized (INITIALIZE_LOCK) {
            if (initializing) {
                return;
            }
            initializing = true;
            try {
                body.run();
            } finally {
                initializing = false;
            }
        }
    }

    private static void loadOnce() {
        if (loaded) {
            reportIgnoredChange();
            return;
        }
        String libPath = systemProperties.getLibPath();
        String backend = systemProperties.getBackend();
        loadNativeLibrary("jllama");
        loaded = true;
        loadedLibPath = libPath;
        loadedBackend = backend;
        reportedChange = null;
    }

    /**
     * Names a {@code lib.path} or {@code backend} property that changed after the library was loaded,
     * once per distinct change: it can only take effect in a new JVM.
     */
    private static void reportIgnoredChange() {
        StringBuilder change = new StringBuilder();
        appendChange(change, LlamaSystemProperties.PREFIX + ".lib.path", loadedLibPath, systemProperties.getLibPath());
        appendChange(change, LlamaSystemProperties.PREFIX + ".backend", loadedBackend, systemProperties.getBackend());
        String text = change.toString();
        if (text.isEmpty() || text.equals(reportedChange)) {
            return;
        }
        reportedChange = text;
        System.err.println("[jllama] the native library is already loaded in this JVM, so " + text
                + " takes effect only in a new JVM");
    }

    private static void appendChange(
            StringBuilder change, String property, @Nullable String atLoad, @Nullable String now) {
        if (Objects.equals(atLoad, now)) {
            return;
        }
        if (change.length() > 0) {
            change.append(" and ");
        }
        change.append(property)
                .append('=')
                .append(now == null ? "<unset>" : now)
                .append(" (")
                .append(atLoad == null ? "unset" : atLoad)
                .append(" at the load)");
    }

    /**
     * For the loader tests: forgets the successful load and its build info, so the next
     * {@link #initialize()} searches again (the library already loaded stays loaded -- a JVM cannot
     * unload it). The tests drive {@link #initialize()} against fixture trees in a fork that may
     * already have loaded the real library.
     *
     * @return what puts the state back as it was, which a test runs when it is done
     */
    static Runnable resetForTesting() {
        synchronized (INITIALIZE_LOCK) {
            final boolean wasLoaded = loaded;
            final String libPath = loadedLibPath;
            final String backend = loadedBackend;
            final String reported = reportedChange;
            final Map<String, String> build = LOADED_BUILD.get();
            loaded = false;
            loadedLibPath = null;
            loadedBackend = null;
            reportedChange = null;
            LOADED_BUILD.set(Collections.<String, String>emptyMap());
            return () -> {
                synchronized (INITIALIZE_LOCK) {
                    loaded = wasLoaded;
                    loadedLibPath = libPath;
                    loadedBackend = backend;
                    reportedChange = reported;
                    restoreBuildInfo(build);
                }
            };
        }
    }

    /**
     * Removes what earlier starts left in the temp directory, except what this start is about to
     * reuse: the per-build extraction directories of the natives on this classpath stay, so a second
     * start of the same build finds its files in place (every one is still compared with the jar byte
     * for byte before it is loaded, see {@link #extractFile}) and skips the copy -- 18 files, ~1 s with
     * an on-access scanner on Windows, on every JVM start before. What goes: the flat files of the
     * layout before 6.0.0 that carry a cleanup prefix, directly in the temp dir -- {@code jllama.dll}
     * (and the older {@code llama*.dll}/{@code ggml*.dll}; on Windows a loaded DLL was never removed
     * at VM exit, bug #80) and {@code ggml-metal.metal} at once, the {@code <name>.<digits>.tmp} an
     * interrupted copy of one of them left once it is {@link #STALE_EXTRACTION_AGE} old; the Linux and
     * macOS {@code libjllama.so}/{@code libjllama.dylib} never carried a prefix and stay, as they
     * always did -- and the extraction directories of other builds (the 5.x {@code jllama-backend-*}
     * ones included) once they are {@link #STALE_EXTRACTION_AGE} old -- a younger one may belong to a
     * JVM that is still extracting. Every delete is best-effort: a file a running JVM has loaded is
     * locked on Windows and stays, which is the right outcome.
     *
     * @param keep the extraction directory names this classpath's backends use
     */
    private static void cleanup(Set<String> keep) {
        sweep(getTempDir().toPath(), keep, Instant.now());
    }

    /**
     * The file in an extraction directory that every JVM using the directory holds a shared lock on, from
     * before its first file to its end; {@link #sweep} deletes a directory only when it can lock this file
     * exclusively (TODO Ld6). The age alone let a sweep that had read an old time delete the files of a JVM
     * that started right after it, touched the directory and extracted into it. A directory without the
     * file -- one of a JVM before 6.1.0 -- is decided by its age, as before.
     */
    static final String IN_USE_LOCK = "jllama-in-use.lock";

    /** How often {@link #holdInUse} tries while a sweep holds or removes the lock file, 20 ms apart. */
    private static final int IN_USE_ATTEMPTS = 50;

    /** The lock files this JVM holds, open for its life (their locks go with the JVM). */
    private static final Map<Path, FileChannel> IN_USE = new ConcurrentHashMap<>();

    /**
     * Holds {@code dir} in use for the rest of this JVM: a shared lock on its {@link #IN_USE_LOCK}. Waits
     * while a sweep holds the file, and takes a new one when the sweep removed the file it waited for. A sweep
     * that removed the whole directory before the hold (it was stale when this start prepared it) is answered
     * by making the directory again ({@link #prepareExtractionDirectory}). Best-effort: without the lock the
     * directory's age keeps a sweep away for {@link #STALE_EXTRACTION_AGE}, as before.
     *
     * @param dir an extraction directory of this user
     * @return {@code null} when {@code dir} is there to extract into, else why it is not used (made again by
     *     another user, say)
     */
    static @Nullable String holdInUse(Path dir) {
        Path key = dir.toAbsolutePath().normalize();
        if (IN_USE.containsKey(key)) {
            return null;
        }
        Path lockFile = key.resolve(IN_USE_LOCK);
        for (int attempt = 0; attempt < IN_USE_ATTEMPTS; attempt++) {
            FileChannel channel = null;
            try {
                channel = FileChannel.open(
                        lockFile,
                        StandardOpenOption.CREATE,
                        StandardOpenOption.READ,
                        StandardOpenOption.WRITE,
                        LinkOption.NOFOLLOW_LINKS);
                // shared: every JVM of the build holds it at once; blocks while a sweep holds it exclusively
                channel.lock(0, Long.MAX_VALUE, true);
                if (Files.exists(lockFile, LinkOption.NOFOLLOW_LINKS)) {
                    IN_USE.put(key, channel);
                    return null;
                }
                // a sweep removed the file while this JVM waited for its lock, which then guards nothing
            } catch (IOException | RuntimeException e) {
                // a sweep is removing it (Windows refuses to open a file that waits for its deletion)
            }
            closeQuietly(channel);
            if (!Files.exists(key, LinkOption.NOFOLLOW_LINKS)) {
                // the sweep removed the directory too: made again, it is young, and no sweep takes it
                String unusable = prepareExtractionDirectory(key);
                if (unusable != null) {
                    return unusable;
                }
                continue;
            }
            try {
                // spaces the attempts; a latch that is never counted down is the project's Thread.sleep-free
                // pause (LlamaArchitectureTest#noThreadSleep)
                if (new CountDownLatch(1).await(20, TimeUnit.MILLISECONDS)) {
                    return null; // unreachable: nothing counts the latch down
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                return null;
            }
        }
        return null;
    }

    /**
     * Whether this JVM holds {@code dir} in use ({@link #holdInUse}).
     *
     * @param dir the directory
     * @return whether it does
     */
    static boolean isHeldInUse(Path dir) {
        return IN_USE.containsKey(dir.toAbsolutePath().normalize());
    }

    /**
     * Lets go of a directory {@link #holdInUse} took, for a test that deletes it afterwards.
     *
     * @param dir the directory
     */
    static void releaseInUseForTesting(Path dir) {
        closeQuietly(IN_USE.remove(dir.toAbsolutePath().normalize()));
    }

    private static void releaseQuietly(FileLock lock) {
        try {
            lock.release();
        } catch (IOException e) {
            // closing the channel releases it as well
        }
    }

    private static void closeQuietly(@Nullable FileChannel channel) {
        if (channel != null) {
            try {
                channel.close();
            } catch (IOException e) {
                // nothing to do
            }
        }
    }

    /**
     * The sweep of {@link #cleanup(Set)} over {@code tempDir}.
     *
     * @param tempDir the temp directory
     * @param keep    the extraction directory names this classpath's backends use
     * @param now     the current time
     */
    static void sweep(Path tempDir, Set<String> keep, Instant now) {
        try (Stream<Path> dirList = Files.list(tempDir)) {
            dirList.filter(path -> isStaleExtraction(path, keep, now)).forEach(LlamaLoader::cleanUnlessInUse);
        } catch (IOException e) {
            System.err.println("Failed to open directory: " + e.getMessage());
        }
    }

    /**
     * Deletes a stale entry of the temp directory, an extraction directory only when no JVM holds it in
     * use: with its {@link #IN_USE_LOCK} locked exclusively, its entries first, the lock file last.
     *
     * @param path an entry {@link #isStaleExtraction} chose
     */
    private static void cleanUnlessInUse(Path path) {
        Path lockFile = path.resolve(IN_USE_LOCK);
        if (!Files.isDirectory(path, LinkOption.NOFOLLOW_LINKS) || !Files.exists(lockFile, LinkOption.NOFOLLOW_LINKS)) {
            cleanPath(path);
            return;
        }
        try {
            if (!isOwnedByThisUser(path)) {
                return;
            }
            withoutWriteRightsOfOthers(path);
            try (FileChannel channel = FileChannel.open(
                    lockFile, StandardOpenOption.READ, StandardOpenOption.WRITE, LinkOption.NOFOLLOW_LINKS)) {
                FileLock lock;
                try {
                    lock = channel.tryLock(0, Long.MAX_VALUE, false);
                } catch (OverlappingFileLockException e) {
                    return; // this JVM holds it
                }
                if (lock == null) {
                    return; // another JVM holds it
                }
                try {
                    try (Stream<Path> entries = Files.list(path)) {
                        entries.filter(entry -> !lockFile.equals(entry)).forEach(LlamaLoader::cleanPath);
                    }
                    // POSIX: gone now; Windows: once this channel is closed
                    Files.deleteIfExists(lockFile);
                } finally {
                    releaseQuietly(lock);
                }
            }
            Files.delete(path);
        } catch (IOException | RuntimeException e) {
            System.err.println("Failed to delete old native lib: " + e.getMessage());
        }
    }

    /**
     * Whether {@link #cleanup(Set)} removes {@code path}: a {@link #shouldCleanPath named} regular file
     * with a {@link #isFlatLayoutLibraryName library name} (the pre-6.0.0 flat layout); such a name
     * followed by {@code .<digits>.tmp} (an interrupted copy of that layout) once it is
     * {@link #STALE_EXTRACTION_AGE} old, since a younger one may belong to a pre-6.0.0 JVM that is
     * copying right now; or an extraction directory of a build not in {@code keep} that old. An entry
     * whose modification time cannot be read is left alone.
     *
     * @param path an entry of the temp directory
     * @param keep the extraction directory names this classpath's backends use
     * @param now  the current time
     * @return whether to delete the entry
     */
    static boolean isStaleExtraction(Path path, Set<String> keep, Instant now) {
        if (!shouldCleanPath(path)) {
            return false;
        }
        Path fileNamePath = path.getFileName();
        String name = fileNamePath == null ? "" : fileNamePath.toString();
        if (!name.startsWith(BACKEND_TEMP_DIR_PREFIX) || !Files.isDirectory(path, LinkOption.NOFOLLOW_LINKS)) {
            // The old flat layout extracted single library files. The temp directory is shared with
            // everything else on the machine, so only a regular file named like a native library goes:
            // a llama.cpp checkout or a downloaded model carries the same prefix and is not ours.
            if (!Files.isRegularFile(path, LinkOption.NOFOLLOW_LINKS)) {
                return false;
            }
            Matcher tempCopy = FLAT_LAYOUT_TEMP_COPY.matcher(name);
            if (tempCopy.find()) {
                return isFlatLayoutLibraryName(name.substring(0, tempCopy.start()))
                        && isOlderThanTheStaleAge(path, now);
            }
            return isFlatLayoutLibraryName(name);
        }
        if (keep.contains(name)) {
            return false;
        }
        return isOlderThanTheStaleAge(path, now) && isOwnedByThisUser(path);
    }

    /** Whether {@code path} was last modified more than {@link #STALE_EXTRACTION_AGE} before {@code now}. */
    private static boolean isOlderThanTheStaleAge(Path path, Instant now) {
        try {
            return Files.getLastModifiedTime(path)
                    .toInstant()
                    .plus(STALE_EXTRACTION_AGE)
                    .isBefore(now);
        } catch (IOException e) {
            return false;
        }
    }

    /**
     * Whether a temp-directory file name is one the layout before 6.0.0 extracted: a native library
     * ({@code .so}, {@code .dll}, {@code .dylib}, {@code .jnilib}) or the Metal shader source. With the
     * cleanup prefix that leaves {@code jllama.dll}, the older Windows {@code llama*.dll} and
     * {@code ggml*.dll}, and {@code ggml-metal.metal}; see {@link #FLAT_LAYOUT_SUFFIXES}.
     *
     * @param name the file name, already known to carry a {@link #shouldCleanPath cleanup prefix}
     * @return whether the file is an extracted library of the old layout
     */
    static boolean isFlatLayoutLibraryName(String name) {
        for (String suffix : FLAT_LAYOUT_SUFFIXES) {
            if (name.endsWith(suffix)) {
                return true;
            }
        }
        return false;
    }

    /**
     * The extraction directory names this classpath uses -- one per library backend present, keyed by
     * the library and the modules selected with it -- computed before anything is extracted so the
     * cleanup can spare them.
     *
     * @return the directory names below {@link #getTempDir()}
     */
    static Set<String> extractionDirectoriesOfThisClasspath() {
        Set<String> names = new HashSet<>();
        String nativeResourcePath = getNativeResourcePath();
        List<String> modules = selectModules(presentModules(nativeResourcePath), systemProperties.getBackend());
        for (String backend : LIBRARY_BACKENDS) {
            URL library = resource(nativeResourcePath + "/" + backend + "/" + System.mapLibraryName("jllama"));
            if (library != null) {
                names.add(extractionDirectoryName(backend, library, moduleResources(nativeResourcePath, modules)));
            }
        }
        return names;
    }

    /**
     * The module backends on this classpath: every {@link #MODULE_BACKENDS} directory below {@code
     * nativeResourcePath} that has a {@link #BACKEND_FILES_FILE}.
     *
     * @param nativeResourcePath the platform's resource directory ({@link #getNativeResourcePath()})
     * @return the backend names, in {@link #MODULE_BACKENDS} order
     */
    static List<String> presentModules(String nativeResourcePath) {
        List<String> present = new ArrayList<>();
        for (String backend : MODULE_BACKENDS) {
            if (resource(nativeResourcePath + "/" + backend + "/" + BACKEND_FILES_FILE) != null) {
                present.add(backend);
            }
        }
        return present;
    }

    /**
     * The opt-in module backends on the classpath that {@link #selectModules} leaves out because the
     * {@code net.ladenthin.llama.backend} property is unset: a load names each once on stderr, so
     * a jar that does nothing says why.
     *
     * @param present  the module backends on the classpath ({@link #presentModules})
     * @param property the property value, or {@code null} when unset
     * @return the opt-in backends left out, in the order of {@code present}
     */
    static List<String> optInModulesLeftOut(List<String> present, @Nullable String property) {
        List<String> leftOut = new ArrayList<>();
        if (property == null || property.trim().isEmpty()) {
            for (String backend : present) {
                if (OPT_IN_BACKENDS.contains(backend)) {
                    leftOut.add(backend);
                }
            }
        }
        return leftOut;
    }

    /**
     * Which of the module backends present on the classpath are extracted next to the library: every
     * one, unless the {@code net.ladenthin.llama.backend} property names some. The property is a
     * comma-separated list of backend names. A module name selects that module, and only the named
     * ones are extracted; a library name ({@code cpu}, {@code metal}) stands for no module at all, so
     * {@code cpu} runs a model on the CPU with every GPU jar still on the classpath. Naming a backend
     * that is not on the classpath, or no backend at all, fails loud -- the property exists to pin a
     * configuration, and a pin that cannot hold is an error, not a fallback. (On Android, where the
     * modules are loaded from the APK by name, the property has no effect.)
     *
     * @param present  the module backends on the classpath ({@link #presentModules})
     * @param property the property value, or {@code null} when unset
     * @return the module backends to extract, in {@link #MODULE_BACKENDS} order
     * @throws UnsatisfiedLinkError when the property names an unknown or absent backend
     */
    static List<String> selectModules(List<String> present, @Nullable String property) {
        if (property == null || property.trim().isEmpty()) {
            List<String> additive = new ArrayList<>(present.size());
            for (String backend : present) {
                if (!OPT_IN_BACKENDS.contains(backend)) {
                    additive.add(backend);
                }
            }
            return additive;
        }
        List<String> selected = new ArrayList<>();
        // String.split's "trailing empties dropped" quirk is benign here: empty entries are skipped.
        @SuppressWarnings("StringSplitter")
        final String[] names = property.split(",");
        for (String raw : names) {
            String name = raw.trim();
            if (name.isEmpty()) {
                continue;
            }
            if (LIBRARY_BACKENDS.contains(name)) {
                continue; // the library is always loaded; naming it only says "no module"
            }
            if (!MODULE_BACKENDS.contains(name)) {
                throw new UnsatisfiedLinkError(String.format(
                        "%s.backend names '%s', which is no backend: the library backends are %s, the GPU module"
                                + " backends %s",
                        LlamaSystemProperties.PREFIX, name, LIBRARY_BACKENDS, MODULE_BACKENDS));
            }
            if (!present.contains(name)) {
                throw new UnsatisfiedLinkError(String.format(
                        "%s.backend names '%s', but no natives jar with that backend is on the classpath for"
                                + " os.name=%s, os.arch=%s (present: %s) -- add net.ladenthin:llama:<version>:%s-<os>-<arch>",
                        LlamaSystemProperties.PREFIX, name, OSInfo.getOSName(), OSInfo.getArchName(), present, name));
            }
            if (!selected.contains(name)) {
                selected.add(name);
            }
        }
        List<String> ordered = new ArrayList<>();
        for (String backend : MODULE_BACKENDS) {
            if (selected.contains(backend)) {
                ordered.add(backend);
            }
        }
        return ordered;
    }

    /**
     * The list-file resources of the given modules, in order -- what keys the extraction directory
     * together with the library (see {@link #extractionDirectoryName(String, URL, Collection)}).
     */
    private static List<URL> moduleResources(String nativeResourcePath, Iterable<String> modules) {
        List<URL> resources = new ArrayList<>();
        for (String module : modules) {
            URL list = resource(nativeResourcePath + "/" + module + "/" + BACKEND_FILES_FILE);
            if (list != null) {
                resources.add(list);
            }
        }
        return resources;
    }

    static boolean shouldCleanPath(Path path) {
        Path fileNamePath = path.getFileName();
        if (fileNamePath == null) {
            return false;
        }
        String fileName = fileNamePath.toString();
        // "ggml" covers the ggml-metal.metal file the flat layout extracted on macOS up to 5.1.0 -- it
        // was never matched here, so a stale extracted copy accumulated in the temp dir forever.
        return fileName.startsWith("jllama") || fileName.startsWith("llama") || fileName.startsWith("ggml");
    }

    /**
     * Deletes {@code path}, a directory with what is in it. Backend extractions live in per-backend
     * subdirectories ({@link #BACKEND_TEMP_DIR_PREFIX}), so directories are cleaned recursively, but only
     * those of this user, and each only after the write rights of others are gone: until then another user
     * could swap one of its entries for a link between the check and the delete, and the delete would
     * follow it (TODO Ld2). Each delete stays individually best-effort.
     *
     * @param path an entry of the temp directory, or of a directory below it
     */
    static void cleanPath(Path path) {
        try {
            if (Files.isDirectory(path, LinkOption.NOFOLLOW_LINKS)) {
                if (!isOwnedByThisUser(path)) {
                    return;
                }
                withoutWriteRightsOfOthers(path);
                try (Stream<Path> entries = Files.list(path)) {
                    entries.forEach(LlamaLoader::cleanPath);
                }
            }
            Files.delete(path);
        } catch (IOException | RuntimeException e) {
            System.err.println("Failed to delete old native lib: " + e.getMessage());
        }
    }

    /** The user this JVM runs as, looked up once (POSIX only; {@code null} where the lookup fails). */
    private static final AtomicReference<@Nullable UserPrincipal> THIS_USER = new AtomicReference<>();

    /**
     * The user this JVM runs as: the owner of a file it creates. Looked up by {@code user.name} first, which
     * needs no file; a JVM whose uid has no name (a container started with an arbitrary uid) creates a probe
     * file in {@code dir} instead.
     *
     * @param dir a directory this JVM may create a file in
     * @return the user
     * @throws IOException if neither works
     */
    private static UserPrincipal thisUser(Path dir) throws IOException {
        UserPrincipal known = THIS_USER.get();
        if (known != null) {
            return known;
        }
        UserPrincipal user;
        try {
            user = dir.getFileSystem()
                    .getUserPrincipalLookupService()
                    .lookupPrincipalByName(System.getProperty("user.name", ""));
        } catch (IOException | UnsupportedOperationException e) {
            Path probe = Files.createTempFile(dir, "jllama-owner-", ".probe");
            try {
                user = Files.getOwner(probe, LinkOption.NOFOLLOW_LINKS);
            } finally {
                deleteProbe(probe);
            }
        }
        THIS_USER.set(user);
        return user;
    }

    /** Removes the probe file of {@link #thisUser}; a probe left behind is harmless. */
    private static void deleteProbe(Path probe) {
        try {
            Files.deleteIfExists(probe);
        } catch (IOException e) {
            System.err.println("Failed to delete " + probe + ": " + e.getMessage());
        }
    }

    /**
     * Whether this user owns {@code path} (the entry itself, not what a link names). {@code true} on a file
     * system without POSIX attributes (Windows: the temp directory is the user's own); {@code false} when
     * the owner cannot be read.
     */
    static boolean isOwnedByThisUser(Path path) {
        if (Files.getFileAttributeView(path, PosixFileAttributeView.class, LinkOption.NOFOLLOW_LINKS) == null) {
            return true;
        }
        try {
            Path parent = path.toAbsolutePath().getParent();
            UserPrincipal owner = Files.getOwner(path, LinkOption.NOFOLLOW_LINKS);
            return owner.equals(thisUser(parent != null ? parent : path));
        } catch (IOException | RuntimeException e) {
            return false;
        }
    }

    /**
     * Takes the write rights of group and others from a directory of this user (POSIX only), so that from
     * then on only this user can add, remove or swap its entries.
     *
     * @return whether others could write to it before
     */
    private static boolean withoutWriteRightsOfOthers(Path dir) throws IOException {
        PosixFileAttributeView view =
                Files.getFileAttributeView(dir, PosixFileAttributeView.class, LinkOption.NOFOLLOW_LINKS);
        if (view == null) {
            return false;
        }
        Set<PosixFilePermission> permissions = view.readAttributes().permissions();
        if (!permissions.contains(PosixFilePermission.GROUP_WRITE)
                && !permissions.contains(PosixFilePermission.OTHERS_WRITE)) {
            return false;
        }
        Set<PosixFilePermission> locked = new HashSet<>(permissions);
        locked.remove(PosixFilePermission.GROUP_WRITE);
        locked.remove(PosixFilePermission.OTHERS_WRITE);
        view.setPermissions(locked);
        return true;
    }

    /**
     * Makes {@code dir} the extraction directory, or says why it cannot be. The name is computed from the
     * public jars, so on a machine several users share, another user can put something there first: a link
     * to a directory of theirs (it was followed, and the natives went next to a module they had planted for
     * ggml to load), a directory of their own (its time could not be set, which failed every start of
     * everybody else), a file. A directory of this user that others could write to is locked first and then
     * emptied, so the next start still reuses it (TODO Ld2).
     *
     * @param dir the extraction directory below the temp directory
     * @return {@code null} when {@code dir} is ready, else why it is not used
     */
    static @Nullable String prepareExtractionDirectory(Path dir) {
        try {
            if (!Files.exists(dir, LinkOption.NOFOLLOW_LINKS)) {
                Path parent = dir.toAbsolutePath().getParent();
                if (parent != null) {
                    Files.createDirectories(parent);
                }
                try {
                    if (dir.getFileSystem().supportedFileAttributeViews().contains("posix")) {
                        // created for this user alone whatever the umask (002 is common): nobody else uses it
                        Files.createDirectory(
                                dir,
                                PosixFilePermissions.asFileAttribute(PosixFilePermissions.fromString("rwx------")));
                    } else {
                        Files.createDirectory(dir);
                    }
                } catch (FileAlreadyExistsException e) {
                    // another JVM of this build is starting at the same time; what it made is checked below
                }
            }
            BasicFileAttributes attributes =
                    Files.readAttributes(dir, BasicFileAttributes.class, LinkOption.NOFOLLOW_LINKS);
            if (attributes.isSymbolicLink() || !attributes.isDirectory() || attributes.isOther()) {
                return "it is a link or no directory";
            }
            if (!isOwnedByThisUser(dir)) {
                return "another user owns it";
            }
            if (!withoutWriteRightsOfOthers(dir)) {
                removeStaleTempCopies(dir);
                return null;
            }
            List<Path> left = new ArrayList<>();
            try (Stream<Path> entries = Files.list(dir)) {
                entries.forEach(entry -> {
                    try {
                        Files.delete(entry);
                    } catch (IOException e) {
                        left.add(entry);
                    }
                });
            }
            return left.isEmpty()
                    ? null
                    : "others could write to it, and what they left there cannot be removed: " + left;
        } catch (IOException | RuntimeException e) {
            return "it cannot be created: " + e;
        }
    }

    /**
     * Removes the {@code <name>.<digits>.tmp} copies a JVM that died while it extracted left in a kept
     * extraction directory, once they are {@link #STALE_EXTRACTION_AGE} old (a younger one may be the copy
     * another JVM of this build is writing). The directory is reused by every start of its build and no
     * sweep reaches it, so they piled up (TODO Ld10). Best-effort.
     *
     * @param dir the extraction directory
     */
    private static void removeStaleTempCopies(Path dir) {
        Instant now = Instant.now();
        try (Stream<Path> entries = Files.list(dir)) {
            entries.filter(entry -> {
                        Path name = entry.getFileName();
                        return name != null
                                && FLAT_LAYOUT_TEMP_COPY
                                        .matcher(name.toString())
                                        .find()
                                && Files.isRegularFile(entry, LinkOption.NOFOLLOW_LINKS)
                                && isOlderThanTheStaleAge(entry, now);
                    })
                    .forEach(entry -> {
                        try {
                            Files.deleteIfExists(entry);
                        } catch (IOException e) {
                            // best-effort: a copy that cannot be removed is left for the next start
                        }
                    });
        } catch (IOException | RuntimeException e) {
            // best-effort, like the cleanup of the temp directory
        }
    }

    /**
     * The directory a search entry names, or {@code null} when the entry is no path on this file
     * system: a quote in a Windows {@code PATH} entry, which the JVM copies into
     * {@code java.library.path}, made {@link Paths#get} throw out of {@link #initialize()}, and the
     * jars were never reached. Such an entry is reported with the other places tried.
     *
     * @param entry the entry as given
     * @param triedPaths the places tried so far, which an invalid entry is added to
     * @return the directory, or {@code null} for an entry that is no path
     */
    static @Nullable Path directoryOf(String entry, Collection<String> triedPaths) {
        try {
            return Paths.get(entry);
        } catch (InvalidPathException e) {
            triedPaths.add(entry + " (not a valid path: " + e.getReason() + ")");
            return null;
        }
    }

    private static void loadNativeLibrary(String name) {
        List<String> triedPaths = new ArrayList<>();

        String nativeLibName = System.mapLibraryName(name);
        String nativeLibPath = systemProperties.getLibPath();
        if (nativeLibPath != null) {
            // The natives directory contract (CLAUDE.md, "Natives jars"): a directory a consumer
            // unpacked from the natives jars, loaded with the jar branch's logic minus the extraction.
            Path libPathDirectory = directoryOf(nativeLibPath, triedPaths);
            if (libPathDirectory != null) {
                if (loadFromDirectory(
                        libPathDirectory, LlamaSystemProperties.PREFIX + ".lib.path", LlamaLoader::loadNativeLibrary)) {
                    return;
                }
                if (!Files.isRegularFile(libPathDirectory.resolve(nativeLibName))) {
                    // the property names a library deliberately: falling back without a word ran another one
                    System.err.println("[jllama] " + LlamaSystemProperties.PREFIX + ".lib.path=" + nativeLibPath
                            + " holds no " + nativeLibName + "; looking in java.library.path and the natives jars");
                }
                triedPaths.add(nativeLibPath);
            }
        }

        final boolean android = OSInfo.isAndroid();
        if (android) {
            try {
                // loadLibrary can load directly from packed apk file automatically
                // if java-llama.cpp is added as code source
                System.loadLibrary(name);
                return;
            } catch (UnsatisfiedLinkError e) {
                // Carry the dlopen reason into the final error: "library not in the APK"
                // and "library present but a DT_NEEDED dependency is missing" are
                // indistinguishable without it (the latter shipped once — the Android .so
                // linked libomp.so/libc++_shared.so, which no device has).
                triedPaths.add("Directly from .apk/lib (" + e.getMessage() + ")");
            }
        }

        // Try to load the library from java.library.path
        String javaLibraryPath = System.getProperty("java.library.path", "");
        // String.split's "trailing empties dropped" quirk is benign here because
        // we explicitly skip empty entries with the isEmpty() check below.
        @SuppressWarnings("StringSplitter")
        final String[] ldPaths = javaLibraryPath.split(File.pathSeparator);
        for (String ldPath : ldPaths) {
            if (ldPath.isEmpty()) {
                continue;
            }
            Path directory = directoryOf(ldPath, triedPaths);
            if (directory == null) {
                continue;
            }
            if (loadFromDirectory(directory, "java.library.path", LlamaLoader::loadNativeLibrary)) {
                return;
            } else {
                triedPaths.add(ldPath);
            }
        }

        if (android) {
            // The cpu-android-* natives jars cannot be loaded from the classpath: their libjllama carries no
            // run path (bionic resolves its siblings and JNI_OnLoad the CPU modules by soname, through the
            // app's native-library directory), so an extracted copy finds neither (TODO Ld9).
            throw new UnsatisfiedLinkError(String.format(
                    "No native library found on Android for os.arch=%s, paths=[%s] -- add the llama-android AAR"
                            + " (net.ladenthin:llama-android), whose jni/<abi>/ the app installs into its"
                            + " native-library directory; the cpu-android-* natives jars are its input and cannot"
                            + " be loaded from the classpath",
                    OSInfo.getArchName(), String.join(File.pathSeparator, triedPaths)));
        }

        // The natives jars: one directory per backend below <os>/<arch>/. The library comes from
        // the one library backend present; every selected module backend is extracted next to it.
        // The temp-directory cleanup runs here, before the first extraction, and nowhere earlier:
        // it needs the module selection (the backend filter), which must not be able to fail a
        // start that never reaches the jars -- a lib.path start with a stale filter property.
        // (Only reached while nothing is loaded: initialize() does nothing after a successful load.)
        cleanup(extractionDirectoriesOfThisClasspath());
        String nativeResourcePath = getNativeResourcePath();
        String library = null;
        for (String backend : LIBRARY_BACKENDS) {
            if (resource(nativeResourcePath + "/" + backend + "/" + nativeLibName) != null) {
                library = backend;
                break;
            }
            triedPaths.add(nativeResourcePath + "/" + backend);
        }
        if (library == null) {
            String reason = lastLoadFailure;
            throw new UnsatisfiedLinkError(String.format(
                    "No native library found for os.name=%s, os.arch=%s, paths=[%s]%s -- add the natives jar of"
                            + " this platform (classifier cpu-<os>-<arch>, or metal-macos-aarch64; the pom"
                            + " net.ladenthin:llama-platform names them all) to the classpath, or on the module path"
                            + " together with --add-modules. A GPU natives jar alone is not enough: it holds only its"
                            + " backend module.",
                    OSInfo.getOSName(),
                    OSInfo.getArchName(),
                    String.join(File.pathSeparator, triedPaths),
                    // A directory that held the library but failed to load it has said why; the
                    // reason belongs in the one error the caller sees, not only on stderr.
                    reason == null ? "" : "; the last load attempt failed with: " + reason));
        }
        List<String> presentModules = presentModules(nativeResourcePath);
        String backendProperty = systemProperties.getBackend();
        List<String> modules = selectModules(presentModules, backendProperty);
        for (String backend : optInModulesLeftOut(presentModules, backendProperty)) {
            System.err.println("[jllama] GPU module '" + backend + "' is on the classpath but not"
                    + " used: it is opt-in, because on a host without its accelerator llama.cpp's"
                    + " device selection prefers it and it is far slower than the CPU modules."
                    + " Enable it with -D" + LlamaSystemProperties.PREFIX + ".backend=" + backend);
        }
        if (!loadFromNativesJars(nativeResourcePath, library, modules)) {
            String reason = lastLoadFailure;
            throw new UnsatisfiedLinkError(String.format(
                    "The native library of backend '%s' could not be loaded for os.name=%s, os.arch=%s"
                            + " (GPU modules: %s); reason: %s; paths=[%s]",
                    library,
                    OSInfo.getOSName(),
                    OSInfo.getArchName(),
                    modules.isEmpty() ? "none" : String.join(", ", modules),
                    reason != null ? reason : "none reported -- see the messages above",
                    String.join(File.pathSeparator, triedPaths)));
        }
    }

    /** The one call the directory branch makes to the operating system, replaceable by a test. */
    @FunctionalInterface
    interface LibraryLoader {
        /**
         * Loads one library by its full path.
         *
         * @param library the file
         * @return whether it loaded
         */
        boolean load(Path library);
    }

    /**
     * Loads the library from a natives directory -- what {@code net.ladenthin.llama.lib.path} and
     * every {@code java.library.path} entry name -- with the jar branch's logic minus the extraction.
     *
     * <p>The directory is the content of a library jar's {@code <os>/<arch>/<backend>/} directory,
     * optionally with the files of module jars of the same build copied flat into it. In order: the
     * files its {@value #BACKEND_EXTRAS_FILE} names are loaded by full path first (on Windows {@code
     * ggml-base.dll} and {@code ggml.dll}, which {@code jllama.dll} imports and which the system
     * loader does not look for next to the DLL -- a bare {@code System.load} of the library failed
     * there, which is why this branch exists), then the library itself; ggml loads the modules next to
     * it from {@code JNI_OnLoad}. The {@value #BACKEND_BUILD_FILE} is read for {@link #getBuildInfo()}
     * and the loader line; a {@value #BACKEND_FILES_FILE} naming a file that is not there is reported
     * (ggml would silently run with fewer CPU variants). The {@code net.ladenthin.llama.backend}
     * filter has no effect here -- ggml loads whatever lies in the directory -- and a set filter is
     * said to be ignored rather than silently obeyed by nothing.
     *
     * <p>Package-private, with the operating-system call behind {@link LibraryLoader}, so the order of
     * loads, the failure paths and the loader line are testable without a library to load.
     *
     * @param dir    the natives directory
     * @param origin what named the directory, for the loader line
     * @param loader what loads one file (production: {@link #loadNativeLibrary(Path)})
     * @return whether the library loaded; {@code false} also when the directory holds no library
     */
    static boolean loadFromDirectory(Path dir, String origin, LibraryLoader loader) {
        String libraryFileName = System.mapLibraryName("jllama");
        Path library = dir.resolve(libraryFileName);
        if (!Files.isRegularFile(library)) {
            return false;
        }
        List<String> extras;
        List<String> plainFiles;
        Map<String, String> build;
        try {
            extras = readFileList(dir, BACKEND_EXTRAS_FILE);
            plainFiles = readFileList(dir, BACKEND_FILES_FILE);
            build = readBuild(dir);
        } catch (IOException e) {
            lastLoadFailure = "cannot read the list files of " + dir + ": " + e.getMessage();
            System.err.println("[jllama] " + lastLoadFailure);
            return false;
        }
        for (String extra : extras) {
            Path extraPath = dir.resolve(extra);
            if (!Files.isRegularFile(extraPath)) {
                lastLoadFailure = dir + "/" + BACKEND_EXTRAS_FILE + " names '" + extra + "', which is not there";
                System.err.println("[jllama] " + lastLoadFailure);
                return false;
            }
            if (!loader.load(extraPath)) {
                return false;
            }
        }
        List<String> missing = new ArrayList<>();
        for (String plain : plainFiles) {
            if (!Files.isRegularFile(dir.resolve(plain))) {
                missing.add(plain);
            }
        }
        if (!missing.isEmpty()) {
            System.err.println("[jllama] " + dir + "/" + BACKEND_FILES_FILE + " names " + missing.size()
                    + " file(s) that are not there (ggml will run without them): " + String.join(", ", missing));
        }
        if (!loader.load(library)) {
            return false;
        }
        LOADED_BUILD.set(Collections.unmodifiableMap(new LinkedHashMap<>(build)));
        List<String> modules = new ArrayList<>();
        for (Map.Entry<String, String> module : MODULE_LIBRARY_NAMES.entrySet()) {
            if (Files.isRegularFile(dir.resolve(System.mapLibraryName(module.getValue())))) {
                modules.add(module.getKey());
            }
        }
        String backend = build.get("backend");
        System.err.println("[jllama] native backend '" + (backend != null ? backend : "unknown") + "' loaded from "
                + dir + " with " + (modules.isEmpty() ? "no GPU module" : "GPU module(s) " + String.join(", ", modules))
                + "; the natives directory named by " + origin
                + (build.isEmpty() ? " (no " + BACKEND_BUILD_FILE + ")" : ""));
        String filter = systemProperties.getBackend();
        if (filter != null && !filter.trim().isEmpty()) {
            System.err.println("[jllama] " + LlamaSystemProperties.PREFIX + ".backend=" + filter
                    + " has no effect on a natives directory: ggml loads every module that lies in it");
        }
        return true;
    }

    /**
     * What the loaded library says about its own build: the {@code key=value} lines of the
     * {@value #BACKEND_BUILD_FILE} next to it -- the llama.cpp tag and commit, the
     * {@code net.ladenthin:llama} version and commit, the carried patches and their hash, the
     * compiler, the toolkit (see {@code llama/cmake/jllama-build-info.cmake} for every key).
     *
     * @return the build facts in file order, unmodifiable; empty before a library was loaded and for
     *         a library loaded from a directory that carries no build file
     */
    public static Map<String, String> getBuildInfo() {
        return LOADED_BUILD.get();
    }

    /**
     * Puts back a record {@link #getBuildInfo()} returned earlier. For the loader tests only: their
     * fixtures load a dummy library through {@link #initialize()} or report a load through a fake
     * {@link LibraryLoader}, and both publish the fixture's build file, which in a shared Surefire fork
     * would then stand for the real library a test before them loaded. Each such test class takes the
     * record before a test and puts it back after it.
     *
     * @param build a map {@link #getBuildInfo()} returned (copied)
     */
    static void restoreBuildInfo(Map<String, String> build) {
        LOADED_BUILD.set(Collections.unmodifiableMap(new LinkedHashMap<>(build)));
    }

    /**
     * Loads native library using the given path and name of the library
     *
     * @param path path of the native library
     * @return true for successfully loading, otherwise false
     */
    public static boolean loadNativeLibrary(Path path) {
        if (!Files.exists(path)) {
            return false;
        }
        String absolutePath = path.toAbsolutePath().toString();
        try {
            System.load(absolutePath);
            return true;
        } catch (UnsatisfiedLinkError e) {
            String hint = unencodablePathHint(absolutePath, System.getProperty("sun.jnu.encoding"));
            if (hint == null) {
                hint = otherClassLoaderHint(e.getMessage());
            }
            String message = hint == null ? e.getMessage() : e.getMessage() + " -- " + hint;
            lastLoadFailure = message;
            System.err.println(message);
            System.err.println("Failed to load native library: " + absolutePath + ". osinfo: "
                    + OSInfo.getNativeLibFolderPathForCurrentOS());
            return false;
        }
    }

    /**
     * Explains the JVM's refusal to load a library another class loader of the same JVM has loaded:
     * a JVM gives a native library to one class loader only, so a second web application of a servlet
     * container, or a plugin with a class loader of its own, cannot load jllama next to the first.
     *
     * @param message the message of the {@link UnsatisfiedLinkError} {@code System.load} threw, or null
     * @return the explanation, or {@code null} when the message is about something else
     */
    static @Nullable String otherClassLoaderHint(@Nullable String message) {
        if (message == null || !message.contains("already loaded in another classloader")) {
            return null;
        }
        return "a JVM gives a native library to one class loader only, and another class loader of this JVM"
                + " has loaded jllama: load net.ladenthin:llama from a class loader they share (a parent of the"
                + " application or plugin class loaders, e.g. a servlet container's own lib directory), not once"
                + " per web application or plugin";
    }

    /**
     * Explains a failed load of a path the JVM cannot hand to the operating system.
     *
     * <p>{@code System.load} passes the path in the platform encoding ({@code sun.jnu.encoding}, on
     * Windows the ANSI code page). A character outside it becomes {@code ?}, the path then names a
     * directory that does not exist, and the error reads "Can't find dependent libraries" although
     * every file is in place (measured on Windows, code page 1252, with a CJK character in the
     * extraction directory).
     *
     * @param path the absolute path that failed to load
     * @param encoding the platform encoding's name, or {@code null} when it is not known
     * @return the explanation, or {@code null} when the encoding can represent the path or is unknown
     */
    static @Nullable String unencodablePathHint(String path, @Nullable String encoding) {
        if (encoding == null) {
            return null;
        }
        try {
            if (Charset.forName(encoding).newEncoder().canEncode(path)) {
                return null;
            }
        } catch (IllegalArgumentException | UnsupportedOperationException e) {
            return null;
        }
        return "the path holds a character the platform encoding (" + encoding + ") cannot represent, so the JVM"
                + " cannot pass it to the operating system; move the extraction directory to a path inside that"
                + " encoding with -Dnet.ladenthin.llama.tmpdir=<dir> or -Djava.io.tmpdir=<dir>";
    }

    /**
     * Extracts one file from the classpath into {@code targetDirectory}, reusing a byte-identical
     * copy that is already there and replacing one that differs.
     *
     * <p>The reuse branch is what makes a second start of the same build cheap: {@link #cleanup(Set)}
     * leaves the build's own extraction directory in place, so every file an earlier start wrote is
     * found, compared with the jar byte for byte, and loaded without being written again. Nothing is
     * registered for deletion at exit any more -- the files are the cache of the next start.
     *
     * <p>Package-private rather than private so its reuse-vs-replace decision can be driven
     * directly (see {@code LlamaLoaderTest}) — the same convention the other testable statics in
     * this class follow.
     *
     * @param sourceDirectory the classpath resource folder holding {@code fileName}
     * @param fileName        the file to extract
     * @param targetDirectory the directory to extract into; must already exist
     * @return the extracted file, or {@code null} when the resource is absent or extraction failed
     */
    static @Nullable Path extractFile(String sourceDirectory, String fileName, String targetDirectory) {
        String nativeLibraryFilePath = sourceDirectory + "/" + fileName;

        Path extractedFilePath = Paths.get(targetDirectory, fileName);
        // Resolve the File once and reuse it (avoids repeated Path.toFile() calls).
        File extractedFile = extractedFilePath.toFile();

        try {
            // Fast path: a byte-identical copy already exists — extracted by a previous run or by a
            // concurrent JVM sharing this tmpdir. Reuse it rather than rewriting in place: replacing a
            // file another process has already loaded fails on Windows (the lib is locked), and an
            // in-place rewrite risks a partial file a concurrent loader could observe.
            if (Files.exists(extractedFilePath) && resourceMatchesFile(nativeLibraryFilePath, extractedFilePath)) {
                permissionSetter.apply(extractedFile);
                return extractedFilePath;
            }

            // Otherwise extract into a per-attempt unique temp file, verify it, then atomically move it
            // into place so a concurrent loader never observes a half-written library.
            Path tempFile = Files.createTempFile(Paths.get(targetDirectory), fileName + ".", ".tmp");
            try {
                try (InputStream reader = resourceAsStream(nativeLibraryFilePath)) {
                    if (reader == null) {
                        return null;
                    }
                    Files.copy(reader, tempFile, StandardCopyOption.REPLACE_EXISTING);
                }
                if (!resourceMatchesFile(nativeLibraryFilePath, tempFile)) {
                    System.err.println(String.format("Failed to write a native library file at %s", extractedFilePath));
                    return null;
                }
                try {
                    FILE_MOVER.get().move(tempFile, extractedFilePath);
                } catch (IOException moveFailed) {
                    // another JVM of this build moved the same bytes in first and, on Windows, loaded
                    // them, which locks the file: that copy is the result (TODO Ld5)
                    if (!Files.isRegularFile(extractedFilePath)
                            || !resourceMatchesFile(nativeLibraryFilePath, extractedFilePath)) {
                        throw moveFailed;
                    }
                    permissionSetter.apply(extractedFile);
                    return extractedFilePath;
                }
            } finally {
                // Best-effort cleanup: a no-op once moveIntoPlace consumed it, otherwise it removes the
                // temp file left behind if any step above bailed out. The delete must never throw out of
                // the finally block — that would mask the primary result/exception from the try — so the
                // IOException is swallowed (a leftover .tmp in java.io.tmpdir is harmless).
                try {
                    Files.deleteIfExists(tempFile);
                } catch (IOException ignored) {
                    // ignore: best-effort temp-file cleanup
                }
            }

            // Set executable (x) flag to enable Java to load the native library.
            permissionSetter.apply(extractedFile);

            System.err.println("[jllama] extracted '" + fileName + "' to '" + extractedFilePath + "'");
            return extractedFilePath;
        } catch (IOException e) {
            System.err.println(e.getMessage());
            return null;
        }
    }

    /** Moves a verified temporary file onto its target; a seam for a move another JVM wins. */
    @FunctionalInterface
    interface FileMover {
        /**
         * Moves {@code source} onto {@code target}.
         *
         * @param source the verified temporary file
         * @param target the file it replaces
         * @throws IOException when the move fails
         */
        void move(Path source, Path target) throws IOException;
    }

    /**
     * The move {@link #extractFile} uses; package-private so a test can stand in for another JVM. An
     * {@link AtomicReference}, as {@link #LOADED_BUILD}, so a seam set on one thread is the one another
     * thread's extraction reads.
     */
    static final AtomicReference<FileMover> FILE_MOVER = new AtomicReference<>(LlamaLoader::moveIntoPlace);

    /**
     * Atomically replace {@code target} with {@code source}, falling back to a plain move when the
     * filesystem does not support atomic moves.
     */
    private static void moveIntoPlace(Path source, Path target) throws IOException {
        try {
            Files.move(source, target, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
        } catch (IOException atomicUnsupported) {
            Files.move(source, target, StandardCopyOption.REPLACE_EXISTING);
        }
    }

    /** Whether the classpath resource at {@code resourcePath} is byte-identical to {@code file}. */
    static boolean resourceMatchesFile(String resourcePath, Path file) throws IOException {
        try (InputStream resource = resourceAsStream(resourcePath);
                InputStream onDisk = Files.newInputStream(file)) {
            if (resource == null) {
                return false;
            }
            return contentsEquals(resource, onDisk);
        }
    }

    /**
     * Parses a {@link #BACKEND_EXTRAS_FILE}.
     *
     * @param reader the file content
     * @return the listed file names in order; blank lines and {@code #} comments are skipped
     * @throws IOException when reading fails
     */
    static List<String> parseExtras(BufferedReader reader) throws IOException {
        List<String> extras = new ArrayList<>();
        String line;
        while ((line = reader.readLine()) != null) {
            String trimmed = line.trim();
            if (!trimmed.isEmpty() && !trimmed.startsWith("#")) {
                extras.add(trimmed);
            }
        }
        return extras;
    }

    /**
     * Reads a file list ({@link #BACKEND_EXTRAS_FILE} or {@link #BACKEND_FILES_FILE}) of a backend
     * directory, if it has one.
     *
     * @param backendResourcePath the backend's classpath directory
     * @param listFile            the list's file name
     * @return the listed file names, or an empty list when the backend has no such list
     * @throws IOException when the file exists but cannot be read
     */
    private static List<String> readFileList(String backendResourcePath, String listFile) throws IOException {
        InputStream stream = resourceAsStream(backendResourcePath + "/" + listFile);
        if (stream == null) {
            return Collections.emptyList();
        }
        try (BufferedReader reader = new BufferedReader(new InputStreamReader(stream, StandardCharsets.UTF_8))) {
            return parseExtras(reader);
        }
    }

    /**
     * The same list file read from a natives directory on disk (the directory branch).
     *
     * @param dir      the natives directory
     * @param listFile the list's file name
     * @return the listed file names, or an empty list when the directory has no such list
     * @throws IOException when the file exists but cannot be read
     */
    private static List<String> readFileList(Path dir, String listFile) throws IOException {
        Path file = dir.resolve(listFile);
        if (!Files.isRegularFile(file)) {
            return Collections.emptyList();
        }
        try (BufferedReader reader = Files.newBufferedReader(file, StandardCharsets.UTF_8)) {
            return parseExtras(reader);
        }
    }

    /**
     * The {@link #BACKEND_BUILD_FILE} of a natives directory on disk (the directory branch).
     *
     * @param dir the natives directory
     * @return the parsed file, empty when the directory has none
     * @throws IOException when the file exists but cannot be read
     */
    private static Map<String, String> readBuild(Path dir) throws IOException {
        Path file = dir.resolve(BACKEND_BUILD_FILE);
        if (!Files.isRegularFile(file)) {
            return Collections.emptyMap();
        }
        try (BufferedReader reader = Files.newBufferedReader(file, StandardCharsets.UTF_8)) {
            return parseBuild(reader);
        }
    }

    /**
     * The three list files of one natives directory: what the JVM loads before the library ({@link
     * #BACKEND_EXTRAS_FILE}), what is only put next to it ({@link #BACKEND_FILES_FILE}) and the build it
     * came from ({@link #BACKEND_BUILD_FILE}).
     */
    private static final class NativesDirectory {
        final String backend;
        final String resourcePath;
        final List<String> extraFiles;
        final List<String> plainFiles;
        final Map<String, String> build;

        NativesDirectory(String backend, String resourcePath) throws IOException {
            this.backend = backend;
            this.resourcePath = resourcePath;
            this.extraFiles = readFileList(resourcePath, BACKEND_EXTRAS_FILE);
            this.plainFiles = readFileList(resourcePath, BACKEND_FILES_FILE);
            this.build = readBuild(resourcePath);
        }
    }

    /**
     * Extracts the library backend and the selected modules into one directory and loads the library.
     *
     * <p>Order: the library's extras are loaded first (on Windows {@code ggml-base.dll} and {@code
     * ggml.dll}, which must be resident before anything that imports them), then the modules' extras
     * (a vendor loader a module ships next to itself), then every plain file -- ggml's CPU modules and
     * the GPU modules -- is put in place without being loaded, and last the library, whose {@code
     * JNI_OnLoad} has ggml load the modules from that directory. Before a byte is written, every module
     * must come from the library's build ({@link #requireSameBuild}) and no two directories may ship a
     * file of the same name.
     *
     * @param nativeResourcePath the platform's resource directory
     * @param library            the library backend ({@link #LIBRARY_BACKENDS})
     * @param modules            the module backends to extract next to it ({@link #selectModules})
     * @return whether the library was loaded
     */
    private static boolean loadFromNativesJars(String nativeResourcePath, String library, List<String> modules) {
        String libraryFileName = System.mapLibraryName("jllama");
        NativesDirectory libraryDir;
        List<NativesDirectory> moduleDirs = new ArrayList<>();
        try {
            libraryDir = new NativesDirectory(library, nativeResourcePath + "/" + library);
            for (String module : modules) {
                moduleDirs.add(new NativesDirectory(module, nativeResourcePath + "/" + module));
            }
        } catch (IOException e) {
            // A list file that is on the classpath but cannot be read is a broken natives jar, not a
            // backend to skip: trying the next library backend would hide it.
            UnsatisfiedLinkError error =
                    new UnsatisfiedLinkError("Failed to read a file list of a natives directory of backend '" + library
                            + "': " + e.getMessage());
            error.initCause(e);
            throw error;
        }
        Map<String, String> claimed = new LinkedHashMap<>();
        claimed.put(libraryFileName, library);
        claimDistinct(claimed, libraryDir);
        for (NativesDirectory moduleDir : moduleDirs) {
            requireSameBuild(libraryDir.backend, libraryDir.build, moduleDir.backend, moduleDir.build);
            claimDistinct(claimed, moduleDir);
        }
        final String directoryName = extractionDirectoryName(
                library,
                resource(libraryDir.resourcePath + "/" + libraryFileName),
                moduleResources(nativeResourcePath, modules));
        final Path tempDir = getTempDir().toPath();
        Path targetDirPath = tempDir.resolve(directoryName);
        String unusable = prepareExtractionDirectory(targetDirPath);
        if (unusable == null) {
            // Held for the life of this JVM: the sweep of a JVM running another build deletes no directory a
            // JVM holds (TODO Ld6). Best-effort; the time set below keeps such a sweep away for a while too.
            unusable = holdInUse(targetDirPath);
        }
        if (unusable != null) {
            Path ownDirectory;
            try {
                // A fresh directory of this JVM (POSIX: rwx------), which a later start does not reuse;
                // the cleanup of a later start removes it once it is stale.
                ownDirectory = Files.createTempDirectory(tempDir, directoryName + "-");
            } catch (IOException e) {
                UnsatisfiedLinkError error =
                        new UnsatisfiedLinkError("Failed to create the natives extraction directory " + targetDirPath
                                + " (" + unusable + ") or one of its own: " + e.getMessage());
                error.initCause(e);
                throw error;
            }
            System.err.println("[jllama] not using the natives extraction directory " + targetDirPath + ": " + unusable
                    + "; extracting into " + ownDirectory + " instead, which a later start does not reuse");
            targetDirPath = ownDirectory;
            holdInUse(targetDirPath);
        }
        try {
            // Mark the directory as in use before the first file is touched: cleanup() of a JVM
            // running another build spares a directory younger than STALE_EXTRACTION_AGE, so a start
            // that reuses an old directory is not swept from under it while it compares and loads.
            Files.setLastModifiedTime(targetDirPath, FileTime.from(Instant.now()));
        } catch (IOException e) {
            // The natives jars are the last place the loader looks, so there is nothing to fall back
            // to: say which directory could not be created (net.ladenthin.llama.tmpdir moves it).
            UnsatisfiedLinkError error = new UnsatisfiedLinkError(
                    "Failed to create the natives extraction directory " + targetDirPath + ": " + e.getMessage());
            error.initCause(e);
            throw error;
        }
        // Not registered for deleteOnExit, on purpose: the directory is keyed by the build (and the
        // modules chosen with it) and is reused by the next start of the same configuration, and by
        // other JVMs of it running now; a stale one is removed by a later start's cleanup() instead.
        String targetFolder = targetDirPath.toAbsolutePath().toString();
        List<NativesDirectory> all = new ArrayList<>();
        all.add(libraryDir);
        all.addAll(moduleDirs);
        for (NativesDirectory dir : all) {
            for (String extraFile : dir.extraFiles) {
                Path extraPath = extractFile(dir.resourcePath, extraFile, targetFolder);
                if (extraPath == null || !loadNativeLibrary(extraPath)) {
                    return false;
                }
            }
        }
        int placed = 0;
        for (NativesDirectory dir : all) {
            for (String plainFile : dir.plainFiles) {
                if (extractFile(dir.resourcePath, plainFile, targetFolder) == null) {
                    return false;
                }
                placed++;
            }
        }
        if (!extractAndLoadLibraryFile(libraryDir.resourcePath, libraryFileName, targetFolder)) {
            return false;
        }
        LOADED_BUILD.set(Collections.unmodifiableMap(new LinkedHashMap<>(libraryDir.build)));
        // The modules are extracted, never loaded from here (ggml loads them at JNI_OnLoad), and a
        // module ggml cannot load fails silently -- so at least say what is there (extractFile reports
        // each file it had to write; the others were reused from an earlier start). The native side
        // logs the backends and devices ggml ended up with.
        System.err.println("[jllama] native backend '" + library + "' loaded from " + targetFolder + " with "
                + (modules.isEmpty() ? "no GPU module" : "GPU module(s) " + String.join(", ", modules))
                + (placed == 0 ? "" : "; " + placed + " file(s) in place for ggml to load"));
        return true;
    }

    /**
     * Records the files {@code dir} ships under their owner, refusing a name another directory claimed:
     * all of them land in one extraction directory, so two jars shipping {@code libggml-sycl.so} would
     * overwrite each other.
     */
    private static void claimDistinct(Map<String, String> claimed, NativesDirectory dir) {
        List<String> files = new ArrayList<>(dir.extraFiles);
        files.addAll(dir.plainFiles);
        for (String file : files) {
            String owner = claimed.put(file, dir.backend);
            if (owner != null && !owner.equals(dir.backend)) {
                throw new UnsatisfiedLinkError(String.format(
                        "The natives jars of the backends '%s' and '%s' both ship a file named '%s'; they cannot"
                                + " share one classpath",
                        owner, dir.backend, file));
            }
        }
    }

    /**
     * Refuses to put a module next to a library of another build. The ggml ABI between {@code
     * libggml-base} and a backend module is that of one llama.cpp commit with one set of {@code
     * llama/patches}, so the two must record the same {@link #BUILD_KEY_LLAMA_CPP} tag in their
     * {@link #BACKEND_BUILD_FILE}, and -- where the library records them -- the same {@link
     * #BUILD_KEY_JLLAMA_VERSION} and {@link #BUILD_KEY_PATCHES_SHA256}; a module without the file is
     * refused too. Maven makes this hold by itself when every natives jar is taken at one version of
     * {@code net.ladenthin:llama}; this is the backstop for a classpath assembled by hand.
     *
     * @param library      the library backend
     * @param libraryBuild its build file, parsed
     * @param module       the module backend
     * @param moduleBuild  its build file, parsed
     * @throws UnsatisfiedLinkError when the builds differ or the tag is missing
     */
    static void requireSameBuild(
            String library, Map<String, String> libraryBuild, String module, Map<String, String> moduleBuild) {
        String want = libraryBuild.get(BUILD_KEY_LLAMA_CPP);
        String have = moduleBuild.get(BUILD_KEY_LLAMA_CPP);
        if (want == null || !want.equals(have)) {
            throw new UnsatisfiedLinkError(String.format(
                    "The natives jar of the GPU backend '%s' was built from llama.cpp %s, the library of backend"
                            + " '%s' from llama.cpp %s: a backend module runs only next to the library of the same"
                            + " build -- use one version of net.ladenthin:llama for every natives jar on the classpath",
                    module, describeBuild(have), library, describeBuild(want)));
        }
        // the same tag from another java-llama.cpp version or patch set is another ggml (patches change it)
        for (String key : SAME_BUILD_KEYS) {
            String libraryValue = libraryBuild.get(key);
            String moduleValue = moduleBuild.get(key);
            if (libraryValue != null && !libraryValue.equals(moduleValue)) {
                throw new UnsatisfiedLinkError(String.format(
                        "The natives jar of the GPU backend '%s' records %s=%s, the library of backend '%s' %s=%s:"
                                + " a backend module runs only next to the library of the same build -- use one"
                                + " version of net.ladenthin:llama for every natives jar on the classpath",
                        module, key, moduleValue == null ? "nothing" : moduleValue, library, key, libraryValue));
            }
        }
    }

    private static String describeBuild(@Nullable String tag) {
        return tag == null ? "an unknown build (no " + BACKEND_BUILD_FILE + ")" : tag;
    }

    /**
     * Parses a {@link #BACKEND_BUILD_FILE}: {@code key=value} lines; blank lines, {@code #} comments
     * and lines without {@code =} are skipped.
     *
     * @param reader the file content
     * @return the keys and values, in file order
     * @throws IOException when reading fails
     */
    static Map<String, String> parseBuild(BufferedReader reader) throws IOException {
        Map<String, String> build = new LinkedHashMap<>();
        for (String line : parseExtras(reader)) {
            int separator = line.indexOf('=');
            if (separator > 0) {
                build.put(
                        line.substring(0, separator).trim(),
                        line.substring(separator + 1).trim());
            }
        }
        return build;
    }

    /**
     * Parses the record the library compiled in ({@code jllama_build_record()}): the lines of a
     * {@link #BACKEND_BUILD_FILE}, read as {@link #parseBuild(BufferedReader)} reads the file.
     *
     * @param record the record's text
     * @return the keys and values, in record order, unmodifiable
     */
    public static Map<String, String> parseBuildRecord(String record) {
        Map<String, String> build = new LinkedHashMap<>();
        for (String line : record.split("\r?\n", -1)) {
            String trimmed = line.trim();
            int separator = trimmed.indexOf('=');
            if (separator > 0 && !trimmed.startsWith("#")) {
                build.put(
                        trimmed.substring(0, separator).trim(),
                        trimmed.substring(separator + 1).trim());
            }
        }
        return Collections.unmodifiableMap(build);
    }

    /**
     * Reads the {@link #BACKEND_BUILD_FILE} of a natives directory, if it has one.
     *
     * @param backendResourcePath the backend's classpath directory
     * @return the parsed file, empty when the directory has none
     * @throws IOException when the file exists but cannot be read
     */
    private static Map<String, String> readBuild(String backendResourcePath) throws IOException {
        InputStream stream = resourceAsStream(backendResourcePath + "/" + BACKEND_BUILD_FILE);
        if (stream == null) {
            return Collections.emptyMap();
        }
        try (BufferedReader reader = new BufferedReader(new InputStreamReader(stream, StandardCharsets.UTF_8))) {
            return parseBuild(reader);
        }
    }

    /**
     * Name of the directory a backend is extracted into: {@link #BACKEND_TEMP_DIR_PREFIX}, the
     * backend and a key derived from the build of its library ({@link #extractionKey(URL)}).
     *
     * <p>The directory is shared by every JVM using this temp dir, and a backend is many files
     * since {@link #BACKEND_FILES_FILE}: ggml's libraries and one CPU module per instruction-set
     * level. Keyed only by the backend, a JVM running another build of jllama would write its files
     * into a directory a running JVM loaded from. On Windows that replaces exactly the files the
     * first JVM did <em>not</em> lock -- the modules ggml scored and unloaded again, which modules
     * those are depends on the CPU -- and leaves a mixture of two builds behind for the next
     * start; on Linux the running JVM keeps its mapped files, but the extraction of a JVM that is
     * still starting is overtaken half-way. With the key, two builds never share a directory, and
     * two JVMs of the same build still share one (the byte-identical copy is reused, see
     * {@link #extractFile}).
     *
     * @param backend the backend directory name
     * @param library the backend's library resource, or {@code null} when absent
     * @return the directory name below {@link #getTempDir()}
     */
    static String extractionDirectoryName(String backend, @Nullable URL library) {
        return BACKEND_TEMP_DIR_PREFIX + backend + "-" + extractionKey(library);
    }

    /**
     * The extraction directory of a library backend together with the modules put next to it:
     * {@link #extractionDirectoryName(String, URL)} plus {@code -m<hash>} over the modules' own keys.
     * Keyed by the combination, so a start without a GPU jar that an earlier start had never finds that
     * start's module still lying there -- ggml loads every module in the directory, and a file a running
     * JVM has loaded cannot be removed on Windows. Each combination is extracted once and reused.
     *
     * @param backend the library backend
     * @param library the library resource, or {@code null} when absent
     * @param modules the list-file resources of the modules, in order (empty for none)
     * @return the directory name below {@link #getTempDir()}
     */
    static String extractionDirectoryName(String backend, @Nullable URL library, Collection<URL> modules) {
        if (modules.isEmpty()) {
            return extractionDirectoryName(backend, library);
        }
        StringBuilder keys = new StringBuilder();
        for (URL module : modules) {
            keys.append(module.toExternalForm())
                    .append('=')
                    .append(extractionKey(module))
                    .append(';');
        }
        return extractionDirectoryName(backend, library) + "-m"
                + Integer.toHexString(keys.toString().hashCode());
    }

    /**
     * A short key that changes whenever the build of a library resource changes, without reading
     * the library: for a resource inside a jar on disk its CRC-32 and size from the jar's central
     * directory, followed by the CRC-32 of the {@link #BACKEND_BUILD_FILE} next to it when the jar has
     * one (a build that changed only ggml leaves the library's bytes as they were), for a plain file its
     * modification time and size, otherwise a hash of the URL.
     *
     * <p>Not a security measure -- {@link #extractFile} still compares every extracted file with
     * the resource byte for byte -- only what keeps two builds in two directories.
     *
     * @param library the resource URL, or {@code null}
     * @return the key, hexadecimal, {@code none} for a {@code null} URL
     */
    static String extractionKey(@Nullable URL library) {
        if (library == null) {
            return "none";
        }
        try {
            if ("jar".equals(library.getProtocol())) {
                // jar:<URL of the jar>!/<entry>, taken apart by hand: a JarURLConnection would open the
                // jar through the JVM's jar cache and keep it open.
                String form = library.toExternalForm();
                int separator = form.indexOf("!/");
                if (separator > 0) {
                    URL jarUrl = new URL(form.substring("jar:".length(), separator));
                    String entryName = form.substring(separator + 2);
                    if ("file".equals(jarUrl.getProtocol())) {
                        try (JarFile jar = new JarFile(new File(jarUrl.toURI()))) {
                            ZipEntry entry = jar.getEntry(entryName);
                            if (entry != null && entry.getCrc() >= 0 && entry.getSize() >= 0) {
                                // the directory's build file too: a build that changed only ggml (a patch,
                                // a module) leaves the library's bytes as they were
                                int slash = entryName.lastIndexOf('/');
                                ZipEntry build = jar.getEntry(
                                        (slash < 0 ? "" : entryName.substring(0, slash + 1)) + BACKEND_BUILD_FILE);
                                return Long.toHexString(entry.getCrc()) + "-" + Long.toHexString(entry.getSize())
                                        + (build != null && build.getCrc() >= 0
                                                ? "-b" + Long.toHexString(build.getCrc())
                                                : "");
                            }
                        }
                    }
                }
            } else if ("file".equals(library.getProtocol())) {
                Path file = Paths.get(library.toURI());
                return Long.toHexString(Files.getLastModifiedTime(file).toMillis()) + "-"
                        + Long.toHexString(Files.size(file));
            }
        } catch (IOException | URISyntaxException | RuntimeException e) {
            // fall through: the URL itself still separates one jar from another
        }
        return Integer.toHexString(library.toExternalForm().hashCode());
    }

    /**
     * Extracts and loads the specified library file to the target folder
     *
     * @param libFolderForCurrentOS Library path.
     * @param libraryFileName       Library name.
     * @param targetFolder          Target folder.
     * @return whether the library was successfully loaded
     */
    private static boolean extractAndLoadLibraryFile(
            String libFolderForCurrentOS, String libraryFileName, String targetFolder) {
        Path path = extractFile(libFolderForCurrentOS, libraryFileName, targetFolder);
        if (path == null) {
            return false;
        }
        return loadNativeLibrary(path);
    }

    static boolean contentsEquals(InputStream in1, InputStream in2) throws IOException {
        if (!(in1 instanceof BufferedInputStream)) {
            in1 = new BufferedInputStream(in1);
        }
        if (!(in2 instanceof BufferedInputStream)) {
            in2 = new BufferedInputStream(in2);
        }

        int ch = in1.read();
        while (ch != -1) {
            int ch2 = in2.read();
            if (ch != ch2) {
                return false;
            }
            ch = in1.read();
        }
        int ch2 = in2.read();
        return ch2 == -1;
    }

    static File getTempDir() {
        String _override = systemProperties.getTmpDir();
        return new File(_override != null ? _override : System.getProperty("java.io.tmpdir"));
    }

    static String getNativeResourcePath() {
        return String.format("%s/%s", NATIVE_RESOURCE_BASE, OSInfo.getNativeLibFolderPathForCurrentOS());
    }

    /**
     * Looks a resource up through this class's {@link ClassLoader}, never through
     * {@link Class#getResource(String)}: on the module path the latter only sees this module's
     * own resources, while the natives live in separate jars (automatic modules).
     *
     * @param name the resource name, relative to the classpath root (no leading slash)
     * @return the resource URL, or {@code null} when absent
     */
    static @Nullable URL resource(String name) {
        return classLoader().getResource(name);
    }

    static @Nullable InputStream resourceAsStream(String name) {
        return classLoader().getResourceAsStream(name);
    }

    private static ClassLoader classLoader() {
        ClassLoader loader = LlamaLoader.class.getClassLoader();
        return loader != null ? loader : ClassLoader.getSystemClassLoader();
    }
}
