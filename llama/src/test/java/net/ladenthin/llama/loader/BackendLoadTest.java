// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.loader;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.attribute.PosixFilePermission;
import java.nio.file.attribute.PosixFilePermissions;
import java.nio.file.attribute.UserPrincipal;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.Collectors;
import java.util.stream.Stream;
import net.ladenthin.llama.ClaudeGenerated;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.MethodOrderer;
import org.junit.jupiter.api.Order;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestMethodOrder;
import org.junit.jupiter.api.io.TempDir;

@ClaudeGenerated(
        purpose = "Drive LlamaLoader.initialize() end-to-end against the committed fixture trees "
                + "(src/test/resources/net/ladenthin/llama/Linux/backendtest*/<backend>/) by redirecting the "
                + "arch component via the osinfo.architecture override. backendtest/ holds an unloadable fake "
                + "library in cpu/ (with a fixture CPU module in its jllama-files.txt) and fake GPU modules in "
                + "cuda13/ (plus an unloadable extra), rocm/ (built from another llama.cpp tag) and vulkan/, "
                + "exercising the build check, the module filter, the extraction of every selected module into "
                + "the library's directory, an extra that fails to load, the clean failure of the library load "
                + "and the no-library case; backendtest-ok/ has a trivial real x86-64 ELF dummy as the library "
                + "and as cuda13's extra, so the success path executes too, with and without modules. "
                + "Linux-only (the trees are committed under the Linux OS folder); self-skips elsewhere. "
                + "The dummy loads publish the fixture's jllama-build.txt; every test puts back the build "
                + "info it found, so a real library loaded earlier in the same fork keeps its record.")
@TestMethodOrder(MethodOrderer.OrderAnnotation.class)
public class BackendLoadTest {

    /** Arch-folder override selecting the committed fixture tree {@code Linux/backendtest/}. */
    private static final String FIXTURE_ARCH = "backendtest";

    private static final String ARCH_PROP = LlamaSystemProperties.PREFIX + ".osinfo.architecture";
    private static final String TMPDIR_PROP = LlamaSystemProperties.PREFIX + ".tmpdir";
    private static final String BACKEND_PROP = LlamaSystemProperties.PREFIX + ".backend";

    /** A natives directory the loader tries before the jars; cleared, or no fixture is ever reached. */
    private static final String LIB_PATH_PROP = LlamaSystemProperties.PREFIX + ".lib.path";

    private String previousArch;
    private String previousTmpDir;
    private String previousBackend;
    private String previousLibPath;

    /** What {@link LlamaLoader#getBuildInfo()} reported before the first test of this class. */
    private static Map<String, String> buildInfoBeforeThisClass;

    /** What {@link LlamaLoader#getBuildInfo()} reported at the start of the current test (after the reset). */
    private Map<String, String> buildInfoBeforeThisTest;

    /** Puts back the loader state the reset before the current test found. */
    private Runnable restoreLoaderState;

    @TempDir
    Path tempDir;

    @BeforeAll
    public static void rememberTheBuildInfoOfThisJvm() {
        buildInfoBeforeThisClass = LlamaLoader.getBuildInfo();
    }

    @BeforeEach
    public void redirectLoaderToFixtures() {
        // initialize() does nothing once a library is loaded, and an earlier test class of this fork
        // may have loaded the real one: every test starts from "nothing loaded"
        restoreLoaderState = LlamaLoader.resetForTesting();
        buildInfoBeforeThisTest = LlamaLoader.getBuildInfo();
        previousArch = System.getProperty(ARCH_PROP);
        previousTmpDir = System.getProperty(TMPDIR_PROP);
        previousBackend = System.getProperty(BACKEND_PROP);
        previousLibPath = System.getProperty(LIB_PATH_PROP);
        System.setProperty(ARCH_PROP, FIXTURE_ARCH);
        System.setProperty(TMPDIR_PROP, tempDir.toString());
        System.clearProperty(BACKEND_PROP);
        System.clearProperty(LIB_PATH_PROP);
    }

    @AfterEach
    public void restoreProperties() {
        restoreLoaderState.run();
        restore(ARCH_PROP, previousArch);
        restore(TMPDIR_PROP, previousTmpDir);
        restore(BACKEND_PROP, previousBackend);
        restore(LIB_PATH_PROP, previousLibPath);
    }

    private static void restore(String key, String value) {
        if (value == null) {
            System.clearProperty(key);
        } else {
            System.setProperty(key, value);
        }
    }

    /** The extraction directories below the temp dir (there is one per library-and-modules combination). */
    private List<Path> extractionDirs() throws IOException {
        try (Stream<Path> entries = Files.list(tempDir)) {
            return entries.filter(p -> p.getFileName().toString().startsWith(LlamaLoader.BACKEND_TEMP_DIR_PREFIX))
                    .sorted()
                    .collect(Collectors.toList());
        }
    }

    /** The one extraction directory this start used. */
    private Path theExtractionDir() throws IOException {
        List<Path> dirs = extractionDirs();
        assertEquals(1, dirs.size(), "expected exactly one extraction directory: " + dirs);
        return dirs.get(0);
    }

    private static void assumeLinuxFixtureTree() {
        // The fixture tree is committed under the Linux OS folder; the OS path component
        // cannot be overridden, so these tests are meaningful only on a Linux JVM (which is
        // where the CI coverage run executes).
        assumeTrue("Linux".equals(OSInfo.getOSName()), "backend fixtures are committed for Linux only");
    }

    private static void assumeX86_64() {
        // The loadable dummy libraries in backendtest-ok/ are real ELF shared objects
        // compiled for x86-64 Linux (see their fixture README); loading them anywhere else
        // fails for the wrong reason.
        String osArch = System.getProperty("os.arch", "");
        assumeTrue(
                "amd64".equals(osArch) || "x86_64".equals(osArch),
                "loadable dummy backend libraries are built for x86-64 only");
    }

    /** What the loader extracted into {@code dir}: its entries without the lock file of the JVM using it. */
    private static Set<String> names(Path dir) throws IOException {
        try (Stream<Path> entries = Files.list(dir)) {
            return entries.map(p -> p.getFileName().toString())
                    .filter(name -> !LlamaLoader.IN_USE_LOCK.equals(name))
                    .collect(Collectors.toSet());
        }
    }

    @Test
    public void aModuleOfAnotherBuildIsRefusedBeforeAnythingIsExtracted() throws IOException {
        assumeLinuxFixtureTree();
        // rocm's jllama-build.txt names another llama.cpp tag than cpu's; with every module selected
        // the start must refuse it, and the refusal comes before the first file is written.
        UnsatisfiedLinkError error = assertThrows(UnsatisfiedLinkError.class, LlamaLoader::initialize);
        String message = error.getMessage();
        assertTrue(message.contains("'rocm' was built from llama.cpp bOTHER"), message);
        assertTrue(message.contains("'cpu' from llama.cpp bTEST"), message);
        assertTrue(extractionDirs().isEmpty(), "nothing may be extracted: " + extractionDirs());
        // nothing was loaded either, so the record of whatever this JVM loaded before stays
        assertEquals(buildInfoBeforeThisTest, LlamaLoader.getBuildInfo(), "a refused start touched the build info");
    }

    @Test
    public void theSelectedModulesLandNextToTheLibraryWhichThenFailsToLoadCleanly() throws IOException {
        assumeLinuxFixtureTree();
        System.setProperty(BACKEND_PROP, "vulkan");
        UnsatisfiedLinkError error = assertThrows(UnsatisfiedLinkError.class, LlamaLoader::initialize);
        String message = error.getMessage();
        assertTrue(message.contains("backend 'cpu' could not be loaded"), message);
        assertTrue(message.contains("GPU modules: vulkan"), message);
        // One directory, keyed by the library and the vulkan module: the library's own module file and
        // the GPU module were put in place (never loaded by the JVM -- the fixtures are not libraries),
        // then the fake library failed its load. cuda13 and rocm were not selected: nothing of theirs.
        Path dir = theExtractionDir();
        String base = "net/ladenthin/llama/Linux/" + FIXTURE_ARCH;
        assertEquals(
                LlamaLoader.extractionDirectoryName(
                        "cpu",
                        LlamaLoader.resource(base + "/cpu/libjllama.so"),
                        java.util.Collections.singletonList(LlamaLoader.resource(base + "/vulkan/jllama-files.txt"))),
                dir.getFileName().toString());
        Set<String> files = names(dir);
        assertTrue(files.contains("libggml-cpu-fixture.so"), files.toString());
        assertTrue(files.contains("libggml-vulkan.so"), files.toString());
        assertTrue(files.contains("libjllama.so"), files.toString());
        assertFalse(files.contains("libggml-cuda.so"), files.toString());
        assertFalse(files.contains("libggml-hip.so"), files.toString());
    }

    @Test
    public void aLibraryPathEntryThatIsNoPathIsSkippedAndTheJarsAreStillReached() throws IOException {
        assumeLinuxFixtureTree();
        // A quote in a Windows PATH entry (which the JVM puts into java.library.path) makes
        // Paths.get throw InvalidPathException; on Linux a NUL character does. The entry was a
        // RuntimeException out of initialize() and the jars were never reached.
        String previousLibraryPath = System.getProperty("java.library.path");
        System.setProperty("java.library.path", "not\u0000a path" + java.io.File.pathSeparator);
        System.setProperty(BACKEND_PROP, "vulkan");
        try {
            UnsatisfiedLinkError error = assertThrows(UnsatisfiedLinkError.class, LlamaLoader::initialize);
            String message = error.getMessage();
            // the jars were reached: the fixture library was put in place and failed its load
            assertTrue(message.contains("backend 'cpu' could not be loaded"), message);
            assertTrue(message.contains("not a valid path"), message);
        } finally {
            restore("java.library.path", previousLibraryPath);
        }
    }

    @Test
    public void aLibPathWithoutTheLibraryIsNamedOnStderrBeforeTheJarsAreTried() throws IOException {
        assumeLinuxFixtureTree();
        // lib.path is a deliberate choice of a library; a directory without one fell back to the jars
        // without a word, and the JVM ran another library than the one asked for
        Path empty = java.nio.file.Files.createDirectory(tempDir.resolve("no-library-here"));
        System.setProperty(LIB_PATH_PROP, empty.toString());
        System.setProperty(BACKEND_PROP, "vulkan");
        java.io.PrintStream previous = System.err;
        java.io.ByteArrayOutputStream sink = new java.io.ByteArrayOutputStream();
        System.setErr(new java.io.PrintStream(sink, true));
        try {
            assertThrows(UnsatisfiedLinkError.class, LlamaLoader::initialize);
        } finally {
            System.setErr(previous);
        }
        String stderr = sink.toString();
        assertTrue(stderr.contains(empty.toString()) && stderr.contains("holds no"), stderr);
    }

    @Test
    public void anExtraOfAModuleThatFailsToLoadFailsTheStartBeforeTheLibrary() throws IOException {
        assumeLinuxFixtureTree();
        System.setProperty(BACKEND_PROP, "cuda13,vulkan");
        UnsatisfiedLinkError error = assertThrows(UnsatisfiedLinkError.class, LlamaLoader::initialize);
        assertTrue(error.getMessage().contains("GPU modules: cuda13, vulkan"), error.getMessage());
        // cuda13's jllama-extras.txt names libextra.so, a fake: extracted, its load fails, and the start
        // stops there -- the plain files and the library are never written.
        Set<String> files = names(theExtractionDir());
        assertTrue(files.contains("libextra.so"), files.toString());
        assertFalse(files.contains("libggml-vulkan.so"), files.toString());
        assertFalse(files.contains("libjllama.so"), files.toString());
    }

    @Test
    public void cpuAloneSelectsNoModuleAndUsesTheLibrarysOwnDirectory() throws IOException {
        assumeLinuxFixtureTree();
        System.setProperty(BACKEND_PROP, "cpu");
        UnsatisfiedLinkError error = assertThrows(UnsatisfiedLinkError.class, LlamaLoader::initialize);
        assertTrue(error.getMessage().contains("GPU modules: none"), error.getMessage());
        Path dir = theExtractionDir();
        assertEquals(
                LlamaLoader.extractionDirectoryName(
                        "cpu", LlamaLoader.resource("net/ladenthin/llama/Linux/" + FIXTURE_ARCH + "/cpu/libjllama.so")),
                dir.getFileName().toString());
        Set<String> files = names(dir);
        assertEquals(new java.util.HashSet<>(java.util.Arrays.asList("libggml-cpu-fixture.so", "libjllama.so")), files);
    }

    @Test
    public void aNamedModuleThatIsNotOnTheClasspathFailsLoud() throws IOException {
        assumeLinuxFixtureTree();
        System.setProperty(BACKEND_PROP, "opencl");
        UnsatisfiedLinkError error = assertThrows(UnsatisfiedLinkError.class, LlamaLoader::initialize);
        assertTrue(error.getMessage().contains("names 'opencl', but no natives jar"), error.getMessage());
        assertTrue(extractionDirs().isEmpty(), extractionDirs().toString());
    }

    /**
     * Every natives directory lands in one extraction directory, so a library jar and a module jar
     * that ship a file of the same name would overwrite each other. {@code backendtest-clash/} has
     * {@code libggml-base.so} in the jllama-files.txt of both {@code cpu/} and {@code vulkan/}.
     */
    @Test
    public void aModuleShippingAFileOfTheLibraryJarIsRefusedBeforeAnythingIsExtracted() throws IOException {
        assumeLinuxFixtureTree();
        System.setProperty(ARCH_PROP, "backendtest-clash");
        System.setProperty(BACKEND_PROP, "vulkan");
        UnsatisfiedLinkError error = assertThrows(UnsatisfiedLinkError.class, LlamaLoader::initialize);
        assertEquals(
                "The natives jars of the backends 'cpu' and 'vulkan' both ship a file named 'libggml-base.so';"
                        + " they cannot share one classpath",
                error.getMessage());
        assertTrue(extractionDirs().isEmpty(), "nothing may be extracted: " + extractionDirs());
        assertEquals(buildInfoBeforeThisTest, LlamaLoader.getBuildInfo(), "a refused start touched the build info");
    }

    /** The library's own file name is claimed too: a module may not ship a {@code libjllama.so}. */
    @Test
    public void aModuleShippingAFileNamedLikeTheLibraryIsRefused() throws IOException {
        assumeLinuxFixtureTree();
        System.setProperty(ARCH_PROP, "backendtest-clash");
        System.setProperty(BACKEND_PROP, "cuda13");
        UnsatisfiedLinkError error = assertThrows(UnsatisfiedLinkError.class, LlamaLoader::initialize);
        assertEquals(
                "The natives jars of the backends 'cpu' and 'cuda13' both ship a file named 'libjllama.so';"
                        + " they cannot share one classpath",
                error.getMessage());
        assertTrue(extractionDirs().isEmpty(), "nothing may be extracted: " + extractionDirs());
    }

    /** Without the clashing module, the same library directory goes on to its (failing) load. */
    @Test
    public void theClashFixtureWithoutAModuleReachesTheLibraryLoad() throws IOException {
        assumeLinuxFixtureTree();
        System.setProperty(ARCH_PROP, "backendtest-clash");
        System.setProperty(BACKEND_PROP, "cpu");
        UnsatisfiedLinkError error = assertThrows(UnsatisfiedLinkError.class, LlamaLoader::initialize);
        assertTrue(error.getMessage().contains("backend 'cpu' could not be loaded"), error.getMessage());
        assertEquals(
                new java.util.HashSet<>(java.util.Arrays.asList("libggml-base.so", "libjllama.so")),
                names(theExtractionDir()));
    }

    @Test
    public void withoutAnyLibraryTheErrorNamesTheMissingNativesJar() {
        assumeLinuxFixtureTree();
        System.setProperty(ARCH_PROP, "backendtest-none");
        UnsatisfiedLinkError error = assertThrows(UnsatisfiedLinkError.class, LlamaLoader::initialize);
        String message = error.getMessage();
        assertTrue(message.contains("os.arch=backendtest-none"), message);
        assertTrue(message.contains("cpu-<os>-<arch>"), message);
        assertTrue(message.contains("A GPU natives jar alone is not enough"), message);
    }

    @Test
    @Order(1)
    public void loadsTheLibraryWithEveryModuleNextToIt() throws IOException {
        assumeLinuxFixtureTree();
        assumeX86_64();
        System.setProperty(ARCH_PROP, "backendtest-ok");
        // Pre-create stale extraction artifacts so cleanup()'s recursive directory branch
        // executes on this initialize() call (deletion is not asserted: cleanup is skipped
        // when an earlier test class in the same JVM already loaded a native library).
        Path stale =
                tempDir.resolve(LlamaLoader.BACKEND_TEMP_DIR_PREFIX + "stale").resolve("nested");
        Files.createDirectories(stale);
        Files.write(stale.resolve("libjllama.so"), new byte[] {1});
        // Must succeed: cuda13's real extra library loads, both fake modules are only put in place,
        // and the real dummy library loads (it has no JNI_OnLoad, so nothing looks at the modules).
        LlamaLoader.initialize();
        List<Path> dirs = extractionDirs().stream()
                .filter(p -> !p.getFileName().toString().equals(LlamaLoader.BACKEND_TEMP_DIR_PREFIX + "stale"))
                .collect(Collectors.toList());
        assertEquals(1, dirs.size(), dirs.toString());
        Set<String> files = names(dirs.get(0));
        for (String expected : new String[] {"libjllama.so", "libextra.so", "libggml-cuda.so", "libggml-vulkan.so"}) {
            assertTrue(files.contains(expected), expected + " missing in " + files);
        }
    }

    @Test
    @Order(1)
    public void loadsTheLibraryAloneWhenCpuIsForced() throws IOException {
        assumeLinuxFixtureTree();
        assumeX86_64();
        System.setProperty(ARCH_PROP, "backendtest-ok");
        System.setProperty(BACKEND_PROP, "cpu");
        LlamaLoader.initialize();
        Path dir = theExtractionDir();
        assertEquals(
                LlamaLoader.extractionDirectoryName(
                        "cpu", LlamaLoader.resource("net/ladenthin/llama/Linux/backendtest-ok/cpu/libjllama.so")),
                dir.getFileName().toString());
        assertEquals(java.util.Collections.singleton("libjllama.so"), names(dir));
    }

    /** The extraction directory name the forced-cpu start of {@code backendtest-ok} uses. */
    private static String cpuOnlyExtractionName() {
        return LlamaLoader.extractionDirectoryName(
                "cpu", LlamaLoader.resource("net/ladenthin/llama/Linux/backendtest-ok/cpu/libjllama.so"));
    }

    /** The one real (not linked) extraction directory holding the library after the start. */
    private Path theDirectoryThatHoldsTheLibrary() throws IOException {
        List<Path> dirs = extractionDirs().stream()
                .filter(p -> !Files.isSymbolicLink(p) && Files.isRegularFile(p.resolve("libjllama.so")))
                .collect(Collectors.toList());
        assertEquals(1, dirs.size(), "expected the library in exactly one extraction directory: " + extractionDirs());
        return dirs.get(0);
    }

    /**
     * The extraction directory's name is computed from the public jars, so another user of the machine can
     * put something there first. A link to a directory of theirs was followed: the natives were written into
     * it, next to whatever module they had planted for ggml to load (TODO Ld2).
     */
    @Test
    @Order(1)
    public void aLinkAtTheExtractionDirectoryIsNotFollowed() throws IOException {
        assumeLinuxFixtureTree();
        assumeX86_64();
        System.setProperty(ARCH_PROP, "backendtest-ok");
        System.setProperty(BACKEND_PROP, "cpu");
        Path elsewhere = Files.createDirectory(tempDir.resolve("elsewhere"));
        Files.createSymbolicLink(tempDir.resolve(cpuOnlyExtractionName()), elsewhere);
        LlamaLoader.initialize();
        assertEquals(java.util.Collections.emptySet(), names(elsewhere), "the loader wrote through the link");
        assertTrue(theDirectoryThatHoldsTheLibrary().getFileName().toString().startsWith(cpuOnlyExtractionName()));
    }

    /** A file in the place of the extraction directory failed every start of everybody else (TODO Ld2). */
    @Test
    @Order(1)
    public void aFileInThePlaceOfTheExtractionDirectoryDoesNotFailTheStart() throws IOException {
        assumeLinuxFixtureTree();
        assumeX86_64();
        System.setProperty(ARCH_PROP, "backendtest-ok");
        System.setProperty(BACKEND_PROP, "cpu");
        Files.write(tempDir.resolve(cpuOnlyExtractionName()), new byte[] {1});
        LlamaLoader.initialize();
        theDirectoryThatHoldsTheLibrary();
    }

    /**
     * An extraction directory of this user that others can write to may hold a module somebody else put
     * there, which ggml would load with the CPU modules: it was used as it was. Its write rights for others
     * are taken away and it is emptied before the natives go in, so the next start still reuses it.
     */
    @Test
    @Order(1)
    public void anExtractionDirectoryOthersCanWriteToIsLockedAndEmptiedFirst() throws IOException {
        assumeLinuxFixtureTree();
        assumeX86_64();
        System.setProperty(ARCH_PROP, "backendtest-ok");
        System.setProperty(BACKEND_PROP, "cpu");
        Path planted = Files.createDirectory(tempDir.resolve(cpuOnlyExtractionName()));
        Files.write(planted.resolve("libggml-cpu-planted.so"), new byte[] {1});
        Files.setPosixFilePermissions(planted, PosixFilePermissions.fromString("rwxrwxrwx"));
        LlamaLoader.initialize();
        assertFalse(
                Files.exists(planted.resolve("libggml-cpu-planted.so")), "a planted module stayed next to the library");
        Set<PosixFilePermission> permissions = Files.getPosixFilePermissions(planted);
        assertFalse(permissions.contains(PosixFilePermission.GROUP_WRITE), permissions.toString());
        assertFalse(permissions.contains(PosixFilePermission.OTHERS_WRITE), permissions.toString());
        assertEquals(planted, theDirectoryThatHoldsTheLibrary());
    }

    /**
     * A JVM that died while it copied a file left {@code <name>.<digits>.tmp} in its build's directory, which
     * the next start reuses and no sweep reaches: the copies piled up (TODO Ld10). One older than the stale
     * age goes when the directory is prepared; a younger one may be the copy another JVM is writing, and stays.
     */
    @Test
    @Order(1)
    public void aStaleInterruptedCopyInTheExtractionDirectoryGoesAndAYoungOneStays() throws IOException {
        assumeLinuxFixtureTree();
        assumeX86_64();
        System.setProperty(ARCH_PROP, "backendtest-ok");
        System.setProperty(BACKEND_PROP, "cpu");
        Path dir = Files.createDirectory(tempDir.resolve(cpuOnlyExtractionName()));
        Files.setPosixFilePermissions(dir, PosixFilePermissions.fromString("rwx------"));
        Path stale = Files.write(dir.resolve("libjllama.so.1234567890.tmp"), new byte[] {1});
        Files.setLastModifiedTime(
                stale,
                java.nio.file.attribute.FileTime.from(java.time.Instant.now()
                        .minus(LlamaLoader.STALE_EXTRACTION_AGE)
                        .minus(java.time.Duration.ofMinutes(1))));
        Path young = Files.write(dir.resolve("libggml.so.987654321.tmp"), new byte[] {2});
        LlamaLoader.initialize();
        assertFalse(Files.exists(stale), "an interrupted copy older than the stale age stayed");
        assertTrue(Files.exists(young), "a copy that may be in progress was removed");
        assertEquals(dir, theDirectoryThatHoldsTheLibrary());
    }

    /**
     * An extraction directory another user owns is theirs: it locked everybody else out (its time could
     * not be set) and, to a root JVM, handed whatever that user had put in it to ggml (TODO Ld2).
     */
    @Test
    @Order(1)
    public void anExtractionDirectoryOfAnotherUserIsNotUsed() throws IOException {
        assumeLinuxFixtureTree();
        assumeX86_64();
        assumeTrue("root".equals(System.getProperty("user.name")), "only root can give a directory to another user");
        UserPrincipal nobody;
        try {
            nobody = tempDir.getFileSystem().getUserPrincipalLookupService().lookupPrincipalByName("nobody");
        } catch (IOException e) {
            nobody = null;
        }
        assumeTrue(nobody != null, "no user 'nobody' here");
        System.setProperty(ARCH_PROP, "backendtest-ok");
        System.setProperty(BACKEND_PROP, "cpu");
        Path foreign = Files.createDirectory(tempDir.resolve(cpuOnlyExtractionName()));
        Files.setOwner(foreign, nobody);
        LlamaLoader.initialize();
        assertEquals(
                java.util.Collections.emptySet(), names(foreign), "the loader wrote into another user's directory");
        assertNotEquals(foreign, theDirectoryThatHoldsTheLibrary());
    }

    /**
     * Once a library is loaded, {@link LlamaLoader#initialize()} does nothing: a changed property can
     * no longer take effect (the JVM cannot unload a library), and a second search used to load a
     * second copy and replace the build info. Here the module filter changes between the two calls,
     * which would select another set of modules and therefore another extraction directory.
     */
    @Test
    @Order(1)
    public void aSecondInitializeAfterASuccessfulLoadLoadsNothingAndSaysWhatItIgnores() throws IOException {
        assumeLinuxFixtureTree();
        assumeX86_64();
        System.setProperty(ARCH_PROP, "backendtest-ok");
        System.setProperty(BACKEND_PROP, "cpu");
        LlamaLoader.initialize();
        Path first = theExtractionDir();
        System.setProperty(BACKEND_PROP, "cuda13,vulkan");
        String stderr = captureStderr(LlamaLoader::initialize);
        assertEquals(java.util.Collections.singletonList(first), extractionDirs(), "a second start extracted again");
        assertTrue(stderr.contains(BACKEND_PROP + "=cuda13,vulkan"), stderr);
        assertTrue(stderr.contains("already loaded"), stderr);
    }

    /**
     * Runs after the two dummy loads above: they really load a library and publish the fixture's
     * build file ({@code bTEST}), which must not outlive them. In a shared fork a real library loaded
     * by an earlier test class would otherwise be reported as {@code bTEST} from here on, and
     * {@code NativeLibraryLoadSmokeTest} after it failed on exactly that.
     */
    @Test
    @Order(2)
    public void theDummyLoadsLeaveTheBuildInfoOfThisJvmAsTheyFoundIt() {
        // the reset before this test forgot the state the earlier tests put back: look at that state
        restoreLoaderState.run();
        assertEquals(
                buildInfoBeforeThisClass,
                LlamaLoader.getBuildInfo(),
                "build info after the dummy loads: " + LlamaLoader.getBuildInfo() + ", before: "
                        + buildInfoBeforeThisClass);
    }

    private static String captureStderr(Runnable body) {
        java.io.PrintStream previous = System.err;
        java.io.ByteArrayOutputStream buffer = new java.io.ByteArrayOutputStream();
        try (java.io.PrintStream capture =
                new java.io.PrintStream(buffer, true, java.nio.charset.StandardCharsets.UTF_8.name())) {
            System.setErr(capture);
            body.run();
        } catch (java.io.UnsupportedEncodingException e) {
            throw new IllegalStateException(e);
        } finally {
            System.setErr(previous);
        }
        return new String(buffer.toByteArray(), java.nio.charset.StandardCharsets.UTF_8);
    }
}
