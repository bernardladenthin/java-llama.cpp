// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.loader;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.io.BufferedInputStream;
import java.io.ByteArrayInputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.attribute.FileTime;
import java.time.Duration;
import java.time.Instant;
import java.util.Collections;
import java.util.HashSet;
import java.util.Set;
import java.util.jar.JarOutputStream;
import java.util.zip.CRC32;
import java.util.zip.ZipEntry;
import net.ladenthin.llama.ClaudeGenerated;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

@ClaudeGenerated(
        purpose =
                "Verify the helper statics extracted from LlamaLoader without requiring any "
                        + "native library: shouldCleanPath detects jllama/llama/ggml-prefixed files for "
                        + "cleanup (ggml covers the extracted macOS ggml-metal.metal); "
                        + "contentsEquals performs a correct byte-level stream comparison "
                        + "including BufferedInputStream wrapping and length mismatches; getTempDir "
                        + "honours the 'net.ladenthin.llama.tmpdir' system-property override; and "
                        + "getNativeResourcePath produces the expected classpath resource prefix; parseExtras reads a "
                        + "backend extras file and parseBuild a build file; LIBRARY_BACKENDS tries metal before cpu and MODULE_BACKENDS names the GPU module directories; selectModules applies the net.ladenthin.llama.backend filter and requireSameBuild refuses a module of another llama.cpp tag; and "
                        + "resourceMatchesFile compares a classpath resource to an on-disk file byte-for-byte; extractFile extracts a resource, reuses an already-identical copy without rewriting it, and replaces one whose content differs; and extractionKey derives the per-build key of the extraction directory from a jar entry's CRC and size, a file's size and mtime, or the URL.")
public class LlamaLoaderTest {

    private static final String TMPDIR_PROP = LlamaSystemProperties.PREFIX + ".tmpdir";

    /** A small file present on the test classpath, used as a byte-comparison fixture. */
    private static final String EXISTING_TEST_RESOURCE = "images/test-image.jpg";

    private String previousTmpDir;

    /**
     * What {@link LlamaLoader#getBuildInfo()} reported before the current test. The loadFromDirectory
     * tests report a load through a fake loader, which publishes the fixture's build file (or none);
     * putting the record back keeps a real library loaded earlier in the same fork described as itself.
     */
    private java.util.Map<String, String> previousBuildInfo;

    @BeforeEach
    public void saveTmpDirProp() {
        previousTmpDir = System.getProperty(TMPDIR_PROP);
        previousBuildInfo = LlamaLoader.getBuildInfo();
    }

    @AfterEach
    public void restoreTmpDirProp() {
        LlamaLoader.restoreBuildInfo(previousBuildInfo);
        if (previousTmpDir == null) {
            System.clearProperty(TMPDIR_PROP);
        } else {
            System.setProperty(TMPDIR_PROP, previousTmpDir);
        }
    }

    // -------------------------------------------------------------------------
    // shouldCleanPath
    // -------------------------------------------------------------------------

    @Test
    public void testShouldCleanPathJllamaPrefix() {
        assertTrue(LlamaLoader.shouldCleanPath(Paths.get("/tmp/jllama.so")));
    }

    @Test
    public void testShouldCleanPathJllamaWithSuffix() {
        assertTrue(LlamaLoader.shouldCleanPath(Paths.get("/tmp/jllama-abc123.dylib")));
    }

    @Test
    public void testShouldCleanPathLlamaPrefix() {
        assertTrue(LlamaLoader.shouldCleanPath(Paths.get("/tmp/llama.dll")));
    }

    @Test
    public void testShouldCleanPathLlamaWithSuffix() {
        assertTrue(LlamaLoader.shouldCleanPath(Paths.get("/tmp/llama-model.so")));
    }

    @Test
    public void testShouldCleanPathUnrelatedFile() {
        assertFalse(LlamaLoader.shouldCleanPath(Paths.get("/tmp/somefile.so")));
    }

    @Test
    public void testShouldCleanPathEmptyFilename() {
        assertFalse(LlamaLoader.shouldCleanPath(Paths.get("/tmp/")));
    }

    @Test
    public void testShouldCleanPathPartialMatchInMiddle() {
        // "myJllama" does not start with "jllama" so should not be cleaned
        assertFalse(LlamaLoader.shouldCleanPath(Paths.get("/tmp/myjllama.so")));
    }

    @Test
    public void testShouldCleanPathCaseSensitive() {
        // "Jllama" does not start with lowercase "jllama"
        assertFalse(LlamaLoader.shouldCleanPath(Paths.get("/tmp/Jllama.so")));
    }

    @Test
    public void testShouldCleanPathGgmlMetalFile() {
        // Regression: initialize() extracts ggml-metal.metal on macOS, but cleanup() never
        // matched the "ggml" prefix, so a stale extracted copy was left in the temp dir forever.
        assertTrue(LlamaLoader.shouldCleanPath(Paths.get("/tmp/ggml-metal.metal")));
    }

    @Test
    public void testShouldCleanPathGgmlPrefix() {
        // the prefix predicate only; what cleanup() removes is isStaleExtraction's decision
        assertTrue(LlamaLoader.shouldCleanPath(Paths.get("/tmp/ggml-metal.metal.4711.tmp")));
    }

    // -------------------------------------------------------------------------
    // parseExtras / BACKEND_PRIORITY
    // -------------------------------------------------------------------------

    private static java.util.List<String> parseExtras(String content) throws IOException {
        return LlamaLoader.parseExtras(new java.io.BufferedReader(new java.io.StringReader(content)));
    }

    @Test
    public void testParseExtrasKeepsOrderAndSkipsCommentsBlankLinesAndCrLf() throws IOException {
        assertEquals(
                java.util.Arrays.asList("OpenCL.dll", "second.dll"),
                parseExtras("# loaded first\r\n\n  OpenCL.dll \r\n\tsecond.dll\n# tail\n"));
    }

    @Test
    public void testParseExtrasEmptyContent() throws IOException {
        assertTrue(parseExtras("").isEmpty());
    }

    @Test
    public void testLibraryBackendsAreMetalThenCpuAndModuleBackendsAreTheGpuOnes() {
        assertEquals(java.util.Arrays.asList("metal", "cpu"), new java.util.ArrayList<>(LlamaLoader.LIBRARY_BACKENDS));
        assertEquals(
                java.util.Arrays.asList("cuda13", "rocm", "sycl", "vulkan", "opencl", "openvino"),
                new java.util.ArrayList<>(LlamaLoader.MODULE_BACKENDS));
        for (String module : LlamaLoader.MODULE_BACKENDS) {
            assertFalse(LlamaLoader.LIBRARY_BACKENDS.contains(module), module);
        }
    }

    @Test
    public void testParseBuildReadsKeyValueLinesAndSkipsTheRest() throws IOException {
        java.util.Map<String, String> build =
                LlamaLoader.parseBuild(new java.io.BufferedReader(new java.io.StringReader(
                        "# Written by CMake\r\nllama.cpp = b11538\nbackend=cuda13\nno separator\n\nkind=module\n")));
        assertEquals("b11538", build.get(LlamaLoader.BUILD_KEY_LLAMA_CPP));
        assertEquals("cuda13", build.get("backend"));
        assertEquals("module", build.get("kind"));
        assertEquals(3, build.size());
    }

    // -------------------------------------------------------------------------
    // selectModules / requireSameBuild
    // -------------------------------------------------------------------------

    private static final java.util.List<String> PRESENT = java.util.Arrays.asList("cuda13", "vulkan", "opencl");

    @Test
    public void selectModulesTakesEveryPresentModuleWhenThePropertyIsUnset() {
        assertEquals(PRESENT, LlamaLoader.selectModules(PRESENT, null));
        assertEquals(PRESENT, LlamaLoader.selectModules(PRESENT, "  "));
    }

    @Test
    public void anOptInModuleIsLeftOutUntilThePropertyNamesIt() {
        // OpenVINO is the one module jar that is not additive, and the reason is measured rather than
        // cautious: its CPU plugin opens fine and contributes a *device*, so llama.cpp's device
        // selection prefers it, and on a host without an Intel accelerator the same model on the same
        // machine fell from 490.4 to 29.4 t/s of prompt processing and from 34.5 to 0.2 of generation
        // -- five seconds per token, with inference still reporting success. Having the jar on the
        // classpath must therefore cost nothing by itself.
        final java.util.List<String> withOptIn = java.util.Arrays.asList("cuda13", "vulkan", "openvino");

        assertEquals(
                java.util.Arrays.asList("cuda13", "vulkan"),
                LlamaLoader.selectModules(withOptIn, null),
                "an opt-in module must not be extracted just because its jar is present");
        assertEquals(java.util.Arrays.asList("cuda13", "vulkan"), LlamaLoader.selectModules(withOptIn, " "));

        // Naming it is the opt-in, and then it is the only one -- the property has always been a
        // filter, so this needs no special case.
        assertEquals(java.util.Collections.singletonList("openvino"), LlamaLoader.selectModules(withOptIn, "openvino"));
        assertEquals(
                java.util.Arrays.asList("cuda13", "openvino"),
                LlamaLoader.selectModules(withOptIn, "openvino,cuda13"),
                "naming it alongside another module must select both");

        // And the counterpart that keeps this honest: every other module stays additive. A test that
        // only checked OpenVINO would still pass if someone made the whole list opt-in.
        assertEquals(PRESENT, LlamaLoader.selectModules(PRESENT, null));
        assertTrue(
                LlamaLoader.OPT_IN_BACKENDS.size() < LlamaLoader.MODULE_BACKENDS.size(),
                "opt-in is the exception, not the rule");
    }

    @Test
    public void selectingTheModulesPrintsNothingAndTheOptInModulesLeftOutAreNamedOnce() {
        // A load selects the modules twice (for the cleanup's directory names and for the
        // extraction), so a notice printed by the selection itself appeared twice per load.
        final java.util.List<String> withOptIn = java.util.Arrays.asList("cuda13", "vulkan", "openvino");
        java.io.PrintStream previous = System.err;
        java.io.ByteArrayOutputStream sink = new java.io.ByteArrayOutputStream();
        System.setErr(new java.io.PrintStream(sink, true));
        try {
            LlamaLoader.selectModules(withOptIn, null);
        } finally {
            System.setErr(previous);
        }
        assertEquals("", sink.toString(), "the selection itself must not print");
        assertEquals(java.util.Collections.singletonList("openvino"), LlamaLoader.optInModulesLeftOut(withOptIn, null));
        assertEquals(java.util.Collections.singletonList("openvino"), LlamaLoader.optInModulesLeftOut(withOptIn, " "));
        assertTrue(LlamaLoader.optInModulesLeftOut(withOptIn, "openvino").isEmpty(), "a named module is not left out");
        assertTrue(LlamaLoader.optInModulesLeftOut(withOptIn, "cpu").isEmpty(), "a filter that names none says why");
        assertTrue(LlamaLoader.optInModulesLeftOut(PRESENT, null).isEmpty());
    }

    @Test
    public void selectModulesNarrowsToTheNamedModulesInListOrder() {
        assertEquals(java.util.Arrays.asList("cuda13", "opencl"), LlamaLoader.selectModules(PRESENT, "opencl, cuda13"));
        assertEquals(
                java.util.Collections.singletonList("vulkan"), LlamaLoader.selectModules(PRESENT, "vulkan,vulkan,"));
    }

    @Test
    public void selectModulesWithALibraryBackendAloneMeansNoModule() {
        assertTrue(LlamaLoader.selectModules(PRESENT, "cpu").isEmpty());
        assertTrue(LlamaLoader.selectModules(PRESENT, "metal").isEmpty());
        assertEquals(java.util.Collections.singletonList("vulkan"), LlamaLoader.selectModules(PRESENT, "cpu,vulkan"));
    }

    @Test
    public void selectModulesFailsLoudOnAnUnknownOrAbsentBackend() {
        UnsatisfiedLinkError unknown =
                assertThrows(UnsatisfiedLinkError.class, () -> LlamaLoader.selectModules(PRESENT, "msvc"));
        assertTrue(unknown.getMessage().contains("'msvc'"), unknown.getMessage());
        UnsatisfiedLinkError absent =
                assertThrows(UnsatisfiedLinkError.class, () -> LlamaLoader.selectModules(PRESENT, "rocm"));
        assertTrue(absent.getMessage().contains("rocm-<os>-<arch>"), absent.getMessage());
        assertTrue(absent.getMessage().contains("present: [cuda13, vulkan, opencl]"), absent.getMessage());
    }

    @Test
    public void requireSameBuildAcceptsTheSameTagAndRefusesEverythingElse() {
        java.util.Map<String, String> b1 =
                java.util.Collections.singletonMap(LlamaLoader.BUILD_KEY_LLAMA_CPP, "b11538");
        java.util.Map<String, String> b2 =
                java.util.Collections.singletonMap(LlamaLoader.BUILD_KEY_LLAMA_CPP, "b11600");
        LlamaLoader.requireSameBuild("cpu", b1, "cuda13", new java.util.HashMap<>(b1));
        UnsatisfiedLinkError differs =
                assertThrows(UnsatisfiedLinkError.class, () -> LlamaLoader.requireSameBuild("cpu", b1, "cuda13", b2));
        assertTrue(differs.getMessage().contains("'cuda13' was built from llama.cpp b11600"), differs.getMessage());
        assertTrue(differs.getMessage().contains("'cpu' from llama.cpp b11538"), differs.getMessage());
        UnsatisfiedLinkError missing = assertThrows(
                UnsatisfiedLinkError.class,
                () -> LlamaLoader.requireSameBuild(
                        "cpu", b1, "vulkan", java.util.Collections.<String, String>emptyMap()));
        assertTrue(missing.getMessage().contains("no " + LlamaLoader.BACKEND_BUILD_FILE), missing.getMessage());
        // a library without the file cannot vouch for anything either
        assertThrows(
                UnsatisfiedLinkError.class,
                () -> LlamaLoader.requireSameBuild(
                        "cpu", java.util.Collections.<String, String>emptyMap(), "vulkan", b1));
    }

    /**
     * The tag alone let a module of another java-llama.cpp version or another patch set join the
     * library: the patches change ggml's code (ggml-opt, ggml-cpu), and both builds name the same
     * llama.cpp tag (TODO Ld8). A library that records the version and the patch hash refuses a
     * module that records others or none; a library of the time before those keys compares the tag.
     */
    @Test
    public void requireSameBuildComparesTheVersionAndThePatchesWhereTheLibraryRecordsThem() {
        java.util.Map<String, String> library = new java.util.HashMap<>();
        library.put(LlamaLoader.BUILD_KEY_LLAMA_CPP, "b13019");
        library.put(LlamaLoader.BUILD_KEY_JLLAMA_VERSION, "6.1.0");
        library.put(LlamaLoader.BUILD_KEY_PATCHES_SHA256, "aaaa");
        LlamaLoader.requireSameBuild("cpu", library, "cuda13", new java.util.HashMap<>(library));

        java.util.Map<String, String> otherPatches = new java.util.HashMap<>(library);
        otherPatches.put(LlamaLoader.BUILD_KEY_PATCHES_SHA256, "bbbb");
        UnsatisfiedLinkError patches = assertThrows(
                UnsatisfiedLinkError.class, () -> LlamaLoader.requireSameBuild("cpu", library, "cuda13", otherPatches));
        assertTrue(patches.getMessage().contains(LlamaLoader.BUILD_KEY_PATCHES_SHA256), patches.getMessage());
        assertTrue(patches.getMessage().contains("bbbb"), patches.getMessage());

        java.util.Map<String, String> otherVersion = new java.util.HashMap<>(library);
        otherVersion.put(LlamaLoader.BUILD_KEY_JLLAMA_VERSION, "6.0.0");
        UnsatisfiedLinkError version = assertThrows(
                UnsatisfiedLinkError.class, () -> LlamaLoader.requireSameBuild("cpu", library, "vulkan", otherVersion));
        assertTrue(version.getMessage().contains("6.0.0"), version.getMessage());
        assertTrue(version.getMessage().contains("6.1.0"), version.getMessage());

        java.util.Map<String, String> tagOnly =
                java.util.Collections.singletonMap(LlamaLoader.BUILD_KEY_LLAMA_CPP, "b13019");
        assertThrows(UnsatisfiedLinkError.class, () -> LlamaLoader.requireSameBuild("cpu", library, "rocm", tagOnly));
        // a library that records the tag only cannot vouch for more: the tag decides
        LlamaLoader.requireSameBuild("cpu", tagOnly, "rocm", library);
    }

    @Test
    public void getBuildInfoIsNeverNullAndCannotBeEdited() {
        java.util.Map<String, String> build = LlamaLoader.getBuildInfo();
        assertNotNull(build);
        // Unmodifiable either way: a consumer must not be able to edit the loader's record. (Which
        // build it names depends on what this JVM loaded before; the fake loads of the
        // loadFromDirectory tests put it back afterwards. NativeLibraryLoadSmokeTest pins the real keys.)
        assertThrows(UnsupportedOperationException.class, () -> build.put("x", "y"));
    }

    @Test
    public void testBackendTempDirPrefixMatchesCleanup() {
        // The per-backend extraction directories must be picked up by the temp-dir cleanup.
        assertTrue(
                LlamaLoader.shouldCleanPath(Paths.get("/tmp/" + LlamaLoader.extractionDirectoryName("cuda13", null))));
    }

    // -------------------------------------------------------------------------
    // extractionKey / extractionDirectoryName
    // -------------------------------------------------------------------------

    @Test
    public void testExtractionKeyOfAJarEntryIsItsCrcAndSize(@TempDir Path dir) throws IOException {
        byte[] content = "not really a library".getBytes(StandardCharsets.UTF_8);
        Path jar = dir.resolve("natives.jar");
        try (JarOutputStream out = new JarOutputStream(Files.newOutputStream(jar))) {
            out.putNextEntry(new ZipEntry("net/ladenthin/llama/Linux/x86_64/cpu/libjllama.so"));
            out.write(content);
            out.closeEntry();
        }
        CRC32 crc = new CRC32();
        crc.update(content, 0, content.length);
        URL entry = new URL("jar:" + jar.toUri() + "!/net/ladenthin/llama/Linux/x86_64/cpu/libjllama.so");
        assertEquals(
                Long.toHexString(crc.getValue()) + "-" + Long.toHexString(content.length),
                LlamaLoader.extractionKey(entry));
        // the same bytes in another jar give the same key: the key names the build, not the jar
        Path copy = dir.resolve("copy.jar");
        Files.copy(jar, copy);
        assertEquals(
                LlamaLoader.extractionKey(entry),
                LlamaLoader.extractionKey(
                        new URL("jar:" + copy.toUri() + "!/net/ladenthin/llama/Linux/x86_64/cpu/libjllama.so")));
        // the jar is not left open: it can be deleted (this fails on Windows while it is cached)
        Files.delete(jar);
        Files.delete(copy);
    }

    /**
     * The key named the library's bytes only, and a build that changed only ggml (a patch to
     * ggml-base, a module) left {@code libjllama} as it was: two such builds shared one extraction
     * directory, and the second wrote its files over those a running JVM of the first had loaded
     * (TODO Ld7). The directory's {@code jllama-build.txt} records the build (commit, patch hash),
     * so its CRC is part of the key.
     */
    @Test
    public void testExtractionKeyOfAJarEntryFollowsTheBuildFileNextToIt(@TempDir Path dir) throws IOException {
        String library = "net/ladenthin/llama/Linux/x86_64/cpu/libjllama.so";
        String buildFile = "net/ladenthin/llama/Linux/x86_64/cpu/" + LlamaLoader.BACKEND_BUILD_FILE;
        byte[] content = "the same library".getBytes(StandardCharsets.UTF_8);
        Path[] jars = new Path[3];
        String[] builds = {"jllama.commit=aaaa\n", "jllama.commit=bbbb\n", "jllama.commit=aaaa\n"};
        for (int i = 0; i < jars.length; ++i) {
            jars[i] = dir.resolve("natives-" + i + ".jar");
            try (JarOutputStream out = new JarOutputStream(Files.newOutputStream(jars[i]))) {
                out.putNextEntry(new ZipEntry(library));
                out.write(content);
                out.closeEntry();
                out.putNextEntry(new ZipEntry(buildFile));
                out.write(builds[i].getBytes(StandardCharsets.UTF_8));
                out.closeEntry();
            }
        }
        String first = LlamaLoader.extractionKey(new URL("jar:" + jars[0].toUri() + "!/" + library));
        String other = LlamaLoader.extractionKey(new URL("jar:" + jars[1].toUri() + "!/" + library));
        String same = LlamaLoader.extractionKey(new URL("jar:" + jars[2].toUri() + "!/" + library));
        assertNotEquals(first, other, "two builds with the same library share a directory");
        assertEquals(first, same, "the same build in another jar must reuse its directory");
        for (Path jar : jars) {
            Files.delete(jar); // not left open
        }
    }

    @Test
    public void testExtractionKeyOfAFileFollowsItsSizeAndModificationTime(@TempDir Path dir) throws IOException {
        Path file = dir.resolve("libjllama.so");
        Files.write(file, new byte[] {1, 2, 3});
        Files.setLastModifiedTime(file, FileTime.fromMillis(1_700_000_000_000L));
        assertEquals(
                Long.toHexString(1_700_000_000_000L) + "-3",
                LlamaLoader.extractionKey(file.toUri().toURL()));
        Files.write(file, new byte[] {1, 2, 3, 4});
        Files.setLastModifiedTime(file, FileTime.fromMillis(1_700_000_000_000L));
        assertEquals(
                Long.toHexString(1_700_000_000_000L) + "-4",
                LlamaLoader.extractionKey(file.toUri().toURL()));
    }

    @Test
    public void testExtractionKeyFallsBackToTheUrlAndToNone() throws IOException {
        URL elsewhere = new URL("https://example.invalid/natives.jar!/libjllama.so");
        assertEquals(Integer.toHexString(elsewhere.toExternalForm().hashCode()), LlamaLoader.extractionKey(elsewhere));
        // a jar URL whose entry does not exist
        URL missing = new URL("jar:file:/nonexistent/natives.jar!/libjllama.so");
        assertEquals(Integer.toHexString(missing.toExternalForm().hashCode()), LlamaLoader.extractionKey(missing));
        assertEquals("none", LlamaLoader.extractionKey(null));
    }

    @Test
    public void testExtractionDirectoryNameCarriesBackendAndKey() {
        assertEquals(
                LlamaLoader.BACKEND_TEMP_DIR_PREFIX + "cpu-none", LlamaLoader.extractionDirectoryName("cpu", null));
    }

    @Test
    public void testExtractionDirectoryNameWithModulesAddsAHashOverTheirKeys() throws IOException {
        URL a = new URL("https://example.invalid/a.jar!/net/ladenthin/llama/Linux/x86_64/cuda13/jllama-files.txt");
        URL b = new URL("https://example.invalid/b.jar!/net/ladenthin/llama/Linux/x86_64/vulkan/jllama-files.txt");
        String none = LlamaLoader.extractionDirectoryName("cpu", null, java.util.Collections.<URL>emptyList());
        String withA = LlamaLoader.extractionDirectoryName("cpu", null, java.util.Collections.singletonList(a));
        String withAB = LlamaLoader.extractionDirectoryName("cpu", null, java.util.Arrays.asList(a, b));
        assertEquals(LlamaLoader.extractionDirectoryName("cpu", null), none);
        assertTrue(withA.startsWith(none + "-m"), withA);
        assertNotEquals(none, withA);
        assertNotEquals(withA, withAB);
        // the same modules give the same directory: it is the cache of the next start
        assertEquals(withAB, LlamaLoader.extractionDirectoryName("cpu", null, java.util.Arrays.asList(a, b)));
        assertTrue(LlamaLoader.shouldCleanPath(Paths.get("/tmp/" + withAB)));
    }

    // -------------------------------------------------------------------------
    // contentsEquals
    // -------------------------------------------------------------------------

    @Test
    public void testContentsEqualsIdenticalContent() throws IOException {
        byte[] data = {1, 2, 3, 4, 5};
        assertTrue(LlamaLoader.contentsEquals(new ByteArrayInputStream(data), new ByteArrayInputStream(data)));
    }

    @Test
    public void resourceMatchesFileFalseWhenResourceAbsent() throws IOException {
        java.nio.file.Path tmp = java.nio.file.Files.createTempFile("llama-loader-test", ".bin");
        try {
            java.nio.file.Files.write(tmp, new byte[] {1, 2, 3});
            // A missing classpath resource must compare as "not matching", never throw.
            assertFalse(LlamaLoader.resourceMatchesFile("net/ladenthin/llama/does-not-exist.bin", tmp));
        } finally {
            java.nio.file.Files.deleteIfExists(tmp);
        }
    }

    @Test
    public void resourceMatchesFileTrueWhenBytesIdentical() throws IOException {
        // The fast-path reuse predicate: a present resource and a byte-identical on-disk copy match.
        java.nio.file.Path tmp = java.nio.file.Files.createTempFile("llama-loader-test", ".bin");
        try {
            try (java.io.InputStream in =
                    LlamaLoader.class.getClassLoader().getResourceAsStream(EXISTING_TEST_RESOURCE)) {
                assertNotNull(in, "fixture must be on the test classpath: " + EXISTING_TEST_RESOURCE);
                java.nio.file.Files.copy(in, tmp, java.nio.file.StandardCopyOption.REPLACE_EXISTING);
            }
            assertTrue(LlamaLoader.resourceMatchesFile(EXISTING_TEST_RESOURCE, tmp));
        } finally {
            java.nio.file.Files.deleteIfExists(tmp);
        }
    }

    @Test
    public void resourceMatchesFileFalseWhenContentDiffers() throws IOException {
        // A present resource whose on-disk copy diverges (here: one extra trailing byte) must NOT match,
        // so a stale/partial file is never mistaken for the shipped library on the reuse fast path.
        java.nio.file.Path tmp = java.nio.file.Files.createTempFile("llama-loader-test", ".bin");
        try {
            try (java.io.InputStream in =
                    LlamaLoader.class.getClassLoader().getResourceAsStream(EXISTING_TEST_RESOURCE)) {
                assertNotNull(in, "fixture must be on the test classpath: " + EXISTING_TEST_RESOURCE);
                java.nio.file.Files.copy(in, tmp, java.nio.file.StandardCopyOption.REPLACE_EXISTING);
            }
            java.nio.file.Files.write(tmp, new byte[] {0}, java.nio.file.StandardOpenOption.APPEND);
            assertFalse(LlamaLoader.resourceMatchesFile(EXISTING_TEST_RESOURCE, tmp));
        } finally {
            java.nio.file.Files.deleteIfExists(tmp);
        }
    }

    @Test
    public void testContentsEqualsBothEmpty() throws IOException {
        assertTrue(LlamaLoader.contentsEquals(
                new ByteArrayInputStream(new byte[0]), new ByteArrayInputStream(new byte[0])));
    }

    @Test
    public void testContentsEqualsDifferentContent() throws IOException {
        assertFalse(LlamaLoader.contentsEquals(
                new ByteArrayInputStream(new byte[] {1, 2, 3}), new ByteArrayInputStream(new byte[] {1, 2, 4})));
    }

    @Test
    public void testContentsEqualsFirstLonger() throws IOException {
        assertFalse(LlamaLoader.contentsEquals(
                new ByteArrayInputStream(new byte[] {1, 2, 3}), new ByteArrayInputStream(new byte[] {1, 2})));
    }

    @Test
    public void testContentsEqualsSecondLonger() throws IOException {
        assertFalse(LlamaLoader.contentsEquals(
                new ByteArrayInputStream(new byte[] {1, 2}), new ByteArrayInputStream(new byte[] {1, 2, 3})));
    }

    @Test
    public void testContentsEqualsAlreadyBuffered() throws IOException {
        // Passes BufferedInputStreams directly — should not double-wrap
        byte[] data = {10, 20, 30};
        assertTrue(LlamaLoader.contentsEquals(
                new BufferedInputStream(new ByteArrayInputStream(data)),
                new BufferedInputStream(new ByteArrayInputStream(data))));
    }

    @Test
    public void testContentsEqualsDifferentAtFirstByte() throws IOException {
        assertFalse(LlamaLoader.contentsEquals(
                new ByteArrayInputStream(new byte[] {0}), new ByteArrayInputStream(new byte[] {1})));
    }

    @Test
    public void testContentsEqualsSingleByteMatch() throws IOException {
        assertTrue(LlamaLoader.contentsEquals(
                new ByteArrayInputStream(new byte[] {42}), new ByteArrayInputStream(new byte[] {42})));
    }

    // -------------------------------------------------------------------------
    // getTempDir
    // -------------------------------------------------------------------------

    @Test
    public void testGetTempDirDefaultsToJavaIoTmpdir() {
        System.clearProperty(TMPDIR_PROP);
        File expected = new File(System.getProperty("java.io.tmpdir"));
        assertEquals(expected, LlamaLoader.getTempDir());
    }

    @Test
    public void testGetTempDirUsesOverrideProperty() {
        // Build path with platform separator so File.getPath() round-trips correctly
        String customPath = new File(System.getProperty("java.io.tmpdir"), "llama-test-custom").getPath();
        System.setProperty(TMPDIR_PROP, customPath);
        assertEquals(new File(customPath), LlamaLoader.getTempDir());
    }

    // -------------------------------------------------------------------------
    // getNativeResourcePath
    // -------------------------------------------------------------------------

    @Test
    public void testGetNativeResourcePathIsClassLoaderRelative() {
        // Resolved through the ClassLoader, which rejects a leading slash (see LlamaLoader.resource).
        String path = LlamaLoader.getNativeResourcePath();
        assertFalse(path.startsWith("/"), "Resource path must not start with '/': " + path);
    }

    @Test
    public void testGetNativeResourcePathContainsPackage() {
        String path = LlamaLoader.getNativeResourcePath();
        // Package net.ladenthin.llama maps to net/ladenthin/llama
        assertTrue(path.contains("net/ladenthin/llama"), "Resource path should contain package");
    }

    @Test
    public void testGetNativeResourcePathContainsOsAndArch() {
        String path = LlamaLoader.getNativeResourcePath();
        // Should end with OS/arch from OSInfo
        String osArch = OSInfo.getNativeLibFolderPathForCurrentOS();
        assertTrue(path.endsWith(osArch), "Resource path should end with OS/arch: " + path);
    }

    /**
     * Regression for the layered-restructure bug: the native-library classpath
     * root is fixed at {@code net/ladenthin/llama/<os>/<arch>} by CMakeLists +
     * the publish workflow, so it must NOT track the loader's own Java package
     * (which moved to {@code net.ladenthin.llama.loader}). Deriving it from
     * {@code LlamaLoader.class.getPackage()} produced {@code .../llama/loader/...},
     * one level too deep, so {@code getResource(...)} returned null and every
     * native-backed test failed with "No native library found".
     */
    @Test
    public void testGetNativeResourcePathIsPackageIndependent() {
        String path = LlamaLoader.getNativeResourcePath();
        String osArch = OSInfo.getNativeLibFolderPathForCurrentOS();
        assertEquals("net/ladenthin/llama/" + osArch, path);
        assertFalse(
                path.contains("/loader/"),
                "Resource path must not include the loader subpackage — the native libs live at "
                        + "net/ladenthin/llama/<os>/<arch>, not under the loader package: " + path);
    }

    // -------------------------------------------------------------------------
    @Test
    public void aFailedLoadRecordsTheReasonSoTheFinalErrorCanNameIt() throws IOException {
        // The error initialize() throws used to end in "see the messages above", which is useless to
        // a consumer who has only the stack trace -- and the case that actually happens is the one it
        // could not distinguish: the library is present but one of its DT_NEEDED dependencies is not
        // (a plain Ubuntu server image has no libgomp.so.1, which libggml-base.so declares). So a
        // failed load records the dlopen reason; this pins that it does, on any platform, by handing
        // System.load a file that is certainly not a shared library.
        Path notALibrary = extractDir.resolve("definitely-not-a-library" + System.mapLibraryName("x"));
        Files.write(notALibrary, "this is not an ELF, PE or Mach-O file".getBytes(StandardCharsets.UTF_8));

        LlamaLoader.lastLoadFailure = null;
        assertFalse(LlamaLoader.loadNativeLibrary(notALibrary), "a text file must not load as a library");
        assertNotNull(LlamaLoader.lastLoadFailure, "a failed load must record why, not only print it");

        // and the counterpart: a path that does not exist at all is not a load failure with a reason,
        // it is simply absent -- so the field must stay untouched rather than carry a stale message.
        LlamaLoader.lastLoadFailure = null;
        assertFalse(LlamaLoader.loadNativeLibrary(extractDir.resolve("no-such-file.so")));
        assertNull(LlamaLoader.lastLoadFailure, "an absent file is not a load failure");
    }

    // extractFile
    // -------------------------------------------------------------------------
    //
    // These drive extractFile directly rather than through initialize(): reaching the
    // reuse/replace decision through initialize() needs a loadable library on the classpath, and
    // the directory it would reuse is named after that library's build key.

    @TempDir
    Path extractDir;

    private static byte[] testResourceBytes() throws IOException {
        try (InputStream in = LlamaLoader.class.getClassLoader().getResourceAsStream(EXISTING_TEST_RESOURCE)) {
            assertNotNull(in, "fixture must be on the test classpath: " + EXISTING_TEST_RESOURCE);
            java.io.ByteArrayOutputStream out = new java.io.ByteArrayOutputStream();
            byte[] buffer = new byte[8192];
            int read;
            while ((read = in.read(buffer)) != -1) {
                out.write(buffer, 0, read);
            }
            return out.toByteArray();
        }
    }

    @Test
    public void extractFileWritesTheResourceIntoTheTargetDirectory() throws IOException {
        Path extracted = LlamaLoader.extractFile("images", "test-image.jpg", extractDir.toString());
        assertNotNull(extracted);
        assertEquals(extractDir.resolve("test-image.jpg"), extracted);
        assertArrayEquals(testResourceBytes(), Files.readAllBytes(extracted));
    }

    @Test
    public void extractFileReturnsNullWhenTheResourceIsAbsent() {
        assertNull(LlamaLoader.extractFile("images", "no-such-file.bin", extractDir.toString()));
    }

    @Test
    public void extractFileLeavesNoTemporaryFileBehind() throws IOException {
        LlamaLoader.extractFile("images", "test-image.jpg", extractDir.toString());
        try (java.util.stream.Stream<Path> entries = Files.list(extractDir)) {
            assertEquals(
                    1L,
                    entries.count(),
                    "the per-attempt .tmp file must be consumed by the move or deleted in the finally block");
        }
    }

    @Test
    public void extractFileReusesAnIdenticalCopyWithoutRewritingIt() throws IOException {
        byte[] resourceBytes = testResourceBytes();
        Path target = extractDir.resolve("test-image.jpg");
        Files.write(target, resourceBytes);
        // A rewrite goes through createTempFile + move, which necessarily lands a fresh mtime, so
        // an unchanged distinctive past value is positive evidence the fast path returned the
        // existing file untouched. That matters beyond tidiness: on Windows a library another
        // process has already loaded cannot be replaced at all, and an in-place rewrite would
        // expose a half-written library to a concurrent loader.
        FileTime seeded = FileTime.fromMillis(1_000_000_000L);
        Files.setLastModifiedTime(target, seeded);

        Path extracted = LlamaLoader.extractFile("images", "test-image.jpg", extractDir.toString());

        assertEquals(target, extracted);
        assertEquals(seeded, Files.getLastModifiedTime(target));
        assertArrayEquals(resourceBytes, Files.readAllBytes(target));
    }

    @Test
    public void extractFileReplacesACopyWhoseContentDiffers() throws IOException {
        // A same-named file whose content differs is what a previous release's extraction leaves
        // behind in a shared tmpdir. Reusing it would load a stale library forever.
        Path target = extractDir.resolve("test-image.jpg");
        Files.write(target, "stale content from an older release".getBytes(StandardCharsets.UTF_8));

        Path extracted = LlamaLoader.extractFile("images", "test-image.jpg", extractDir.toString());

        assertEquals(target, extracted);
        assertArrayEquals(testResourceBytes(), Files.readAllBytes(target));
    }

    @Test
    public void otherClassLoaderHintExplainsOnlyTheJvmsClassLoaderRefusal() {
        String hint = LlamaLoader.otherClassLoaderHint(
                "Native Library /tmp/x/libjllama.so already loaded in another classloader");
        assertNotNull(hint);
        assertTrue(hint.contains("one class loader only"), hint);
        assertNull(LlamaLoader.otherClassLoaderHint("libjllama.so: cannot open shared object file"));
        assertNull(LlamaLoader.otherClassLoaderHint(null));
    }

    @Test
    public void extractFileTakesTheCopyAnotherJvmMovedInWhenItsOwnMoveFails() throws IOException {
        // Two JVMs of one build starting on an empty extraction directory both extract and both move;
        // on Windows the second move fails once the first JVM has loaded the library (it is locked), and
        // the second start failed with it. The file in place is the same bytes, so it is the result
        // (TODO Ld5). The seam stands in for the other JVM: it puts the resource in place and fails.
        Path target = extractDir.resolve("test-image.jpg");
        byte[] resourceBytes = testResourceBytes();
        LlamaLoader.FileMover previous = LlamaLoader.FILE_MOVER.get();
        LlamaLoader.FILE_MOVER.set((source, destination) -> {
            Files.write(destination, resourceBytes);
            throw new java.nio.file.AccessDeniedException(destination.toString());
        });
        try {
            assertEquals(target, LlamaLoader.extractFile("images", "test-image.jpg", extractDir.toString()));
            assertArrayEquals(resourceBytes, Files.readAllBytes(target));
            // a failed move that leaves other bytes in place is still a failure
            Files.delete(target);
            LlamaLoader.FILE_MOVER.set((source, destination) -> {
                Files.write(destination, "another build".getBytes(StandardCharsets.UTF_8));
                throw new java.nio.file.AccessDeniedException(destination.toString());
            });
            assertNull(LlamaLoader.extractFile("images", "test-image.jpg", extractDir.toString()));
        } finally {
            LlamaLoader.FILE_MOVER.set(previous);
        }
        try (java.util.stream.Stream<Path> entries = Files.list(extractDir)) {
            assertEquals(1L, entries.count(), "no temporary file is left behind");
        }
    }

    // The nested call is what JNI_OnLoad makes: GetFieldID on LlamaModel initializes it, and its
    // static block calls initialize() again on the loading thread. It must not run a second load
    // (with a multi-backend jar that deleted and re-extracted the library still being loaded).
    @Test
    public void aNestedInitializeOnTheLoadingThreadDoesNotRunTheBodyAgain() {
        java.util.concurrent.atomic.AtomicInteger runs = new java.util.concurrent.atomic.AtomicInteger();
        LlamaLoader.runOnceOnThisThread(() -> {
            runs.incrementAndGet();
            LlamaLoader.runOnceOnThisThread(runs::incrementAndGet);
        });
        assertEquals(1, runs.get());
    }

    @Test
    public void aLaterInitializeStillRunsTheBody() {
        java.util.concurrent.atomic.AtomicInteger runs = new java.util.concurrent.atomic.AtomicInteger();
        LlamaLoader.runOnceOnThisThread(runs::incrementAndGet);
        LlamaLoader.runOnceOnThisThread(runs::incrementAndGet);
        assertEquals(2, runs.get(), "only a nested call is skipped; tests and later classes re-run it");
    }

    @Test
    public void aFailingBodyDoesNotLeaveTheGuardSet() {
        assertThrows(
                IllegalStateException.class,
                () -> LlamaLoader.runOnceOnThisThread(() -> {
                    throw new IllegalStateException("load failed");
                }));
        java.util.concurrent.atomic.AtomicInteger runs = new java.util.concurrent.atomic.AtomicInteger();
        LlamaLoader.runOnceOnThisThread(runs::incrementAndGet);
        assertEquals(1, runs.get(), "a failed load must be retryable");
    }

    // -------------------------------------------------------------------------
    // isStaleExtraction / extractionDirectoriesOfThisClasspath
    // -------------------------------------------------------------------------

    @Test
    public void staleExtractionKeepsThisClasspathsDirectoriesWhateverTheirAge(@TempDir Path dir) throws IOException {
        Path own = Files.createDirectory(dir.resolve(LlamaLoader.BACKEND_TEMP_DIR_PREFIX + "cpu-1a2b-3c4d"));
        Files.setLastModifiedTime(own, FileTime.from(Instant.now().minus(Duration.ofDays(30))));
        Set<String> keep = Collections.singleton(own.getFileName().toString());
        assertFalse(LlamaLoader.isStaleExtraction(own, keep, Instant.now()));
    }

    @Test
    public void staleExtractionRemovesAnotherBuildsDirectoryOnlyOnceItIsOld(@TempDir Path dir) throws IOException {
        Path other = Files.createDirectory(dir.resolve(LlamaLoader.BACKEND_TEMP_DIR_PREFIX + "cpu-ffff-0001"));
        Instant now = Instant.now();
        Files.setLastModifiedTime(other, FileTime.from(now));
        assertFalse(
                LlamaLoader.isStaleExtraction(other, Collections.<String>emptySet(), now),
                "a directory touched just now may belong to a JVM that is still starting");
        Files.setLastModifiedTime(
                other, FileTime.from(now.minus(LlamaLoader.STALE_EXTRACTION_AGE).minusSeconds(1)));
        assertTrue(LlamaLoader.isStaleExtraction(other, Collections.<String>emptySet(), now));
    }

    @Test
    public void staleExtractionRemovesTheFlatFilesOfTheOldLayoutAtOnce(@TempDir Path dir) throws IOException {
        Path flat = Files.write(dir.resolve("jllama-3f2a.so"), new byte[] {1});
        Path metal = Files.write(dir.resolve("ggml-metal.metal"), new byte[] {1});
        Path unrelated = Files.write(dir.resolve("somefile.so"), new byte[] {1});
        Instant now = Instant.now();
        assertTrue(LlamaLoader.isStaleExtraction(flat, Collections.<String>emptySet(), now));
        assertTrue(LlamaLoader.isStaleExtraction(metal, Collections.<String>emptySet(), now));
        assertFalse(LlamaLoader.isStaleExtraction(unrelated, Collections.<String>emptySet(), now));
    }

    @Test
    public void staleExtractionRemovesAnInterruptedCopyOfTheOldLayoutOnceItIsOld(@TempDir Path dir) throws IOException {
        // Up to 5.1.0 every extraction went through Files.createTempFile(tmp, name + ".", ".tmp"), so a
        // copy cut short left <name>.<digits>.tmp at the temp root. The old prefix filter removed it;
        // the library-suffix rule of F09 kept it for good. A young one may belong to a pre-6.0.0 JVM
        // that is copying right now (6.x never writes at the temp root), so it gets the same age as a
        // directory of another build.
        Instant now = Instant.now();
        FileTime old = FileTime.from(now.minus(LlamaLoader.STALE_EXTRACTION_AGE).minusSeconds(1));
        Path dll = Files.write(dir.resolve("jllama.dll.4711.tmp"), new byte[] {1});
        Path metal = Files.write(dir.resolve("ggml-metal.metal.8133917650000000000.tmp"), new byte[] {1});
        Path young = Files.write(dir.resolve("jllama.dll.4712.tmp"), new byte[] {1});
        Path foreign = Files.write(dir.resolve("somefile.so.4711.tmp"), new byte[] {1});
        Path model = Files.write(dir.resolve("jllama.gguf.4711.tmp"), new byte[] {1});
        Path noDigits = Files.write(dir.resolve("jllama.dll.tmp"), new byte[] {1});
        Path directory = Files.createDirectory(dir.resolve("jllama.dll.4713.tmp"));
        for (Path path : new Path[] {dll, metal, foreign, model, noDigits, directory}) {
            Files.setLastModifiedTime(path, old);
        }
        Set<String> keep = Collections.<String>emptySet();

        assertTrue(LlamaLoader.isStaleExtraction(dll, keep, now));
        assertTrue(LlamaLoader.isStaleExtraction(metal, keep, now));
        assertFalse(LlamaLoader.isStaleExtraction(young, keep, now), "may still be copying");
        assertFalse(LlamaLoader.isStaleExtraction(foreign, keep, now), "no cleanup prefix");
        assertFalse(LlamaLoader.isStaleExtraction(model, keep, now), "not a library name");
        assertFalse(LlamaLoader.isStaleExtraction(noDigits, keep, now), "not the createTempFile shape");
        assertFalse(LlamaLoader.isStaleExtraction(directory, keep, now), "not a regular file");
    }

    @Test
    public void staleExtractionLeavesForeignEntriesWithAMatchingPrefixAlone(@TempDir Path dir) throws IOException {
        // The temp directory is shared with everything else on the machine. A llama.cpp checkout or a
        // model downloaded there carries the same prefixes as the old flat layout, but is neither a
        // library nor ours: cleanup() deleted both, the checkout recursively, on every start.
        Path checkout = Files.createDirectory(dir.resolve("llama.cpp"));
        Files.write(checkout.resolve("README.md"), new byte[] {1});
        Path models = Files.createDirectory(dir.resolve("ggml-models"));
        Path model = Files.write(dir.resolve("llama-2-7b.Q4_K_M.gguf"), new byte[] {1});
        Instant now = Instant.now();
        assertFalse(LlamaLoader.isStaleExtraction(checkout, Collections.<String>emptySet(), now));
        assertFalse(LlamaLoader.isStaleExtraction(models, Collections.<String>emptySet(), now));
        assertFalse(LlamaLoader.isStaleExtraction(model, Collections.<String>emptySet(), now));
    }

    @Test
    public void flatLayoutLibraryNamesAreTheLibrarySuffixes() {
        for (String name :
                new String[] {"jllama.dll", "libjllama.dylib", "libjllama.jnilib", "libjllama.so", "ggml-metal.metal"
                }) {
            assertTrue(LlamaLoader.isFlatLayoutLibraryName(name), name);
        }
        for (String name : new String[] {"llama-2-7b.gguf", "llama-server.log", "ggml.tmp", "llama.cpp"}) {
            assertFalse(LlamaLoader.isFlatLayoutLibraryName(name), name);
        }
    }

    @Test
    public void staleExtractionKeepsADirectoryNamedLikeALibrary(@TempDir Path dir) throws IOException {
        // A build output directory such as /tmp/jllama.dll passes the prefix and the suffix check;
        // only the regular-file guard keeps cleanPath from deleting it recursively.
        Path directory = Files.createDirectory(dir.resolve("jllama.dll"));
        Files.write(directory.resolve("README.md"), new byte[] {1});
        assertFalse(LlamaLoader.isStaleExtraction(directory, Collections.<String>emptySet(), Instant.now()));
    }

    @Test
    public void staleExtractionKeepsASymlinkNamedLikeALibrary(@TempDir Path dir) throws IOException {
        // The guard does not follow links: a link named like a library points at something that is
        // not ours, wherever it lives, and a link-following check would hand it to cleanPath.
        Path target = Files.write(dir.resolve("target.bin"), new byte[] {1});
        Path link = dir.resolve("ggml.dll");
        boolean created;
        try {
            Files.createSymbolicLink(link, target);
            created = true;
        } catch (UnsupportedOperationException | IOException | SecurityException e) {
            // Windows refuses symbolic links without the privilege to create them.
            created = false;
        }
        assumeTrue(created, "symbolic links cannot be created here");
        assertFalse(LlamaLoader.isStaleExtraction(link, Collections.<String>emptySet(), Instant.now()));
    }

    @Test
    public void staleExtractionKeepsAnotherUsersDirectory(@TempDir Path dir) throws IOException {
        // Another user's directory is theirs to sweep: a root JVM deleted it, recursively, through
        // paths whose entries that user could swap for links between the check and the delete (TODO Ld2).
        assumeTrue("root".equals(System.getProperty("user.name")), "only root can give a directory to another user");
        java.nio.file.attribute.UserPrincipal nobody;
        try {
            nobody = dir.getFileSystem().getUserPrincipalLookupService().lookupPrincipalByName("nobody");
        } catch (IOException e) {
            nobody = null;
        }
        assumeTrue(nobody != null, "no user 'nobody' here");
        Path other = Files.createDirectory(dir.resolve(LlamaLoader.BACKEND_TEMP_DIR_PREFIX + "cpu-ffff-0002"));
        Files.setOwner(other, nobody);
        Instant now = Instant.now();
        Files.setLastModifiedTime(
                other, FileTime.from(now.minus(LlamaLoader.STALE_EXTRACTION_AGE).minusSeconds(1)));
        assertFalse(LlamaLoader.isStaleExtraction(other, Collections.<String>emptySet(), now));
    }

    @Test
    public void cleanupLocksADirectoryBeforeItDeletesWhatIsInIt(@TempDir Path dir) throws IOException {
        // A stale directory of this user that others can write to: its write rights for others go before
        // its entries are listed, so nobody can swap one for a link while it is emptied.
        assumeTrue(dir.getFileSystem().supportedFileAttributeViews().contains("posix"), "POSIX permissions only");
        Path stale = Files.createDirectory(dir.resolve(LlamaLoader.BACKEND_TEMP_DIR_PREFIX + "cpu-ffff-0003"));
        Path nested = Files.createDirectory(stale.resolve("nested"));
        Files.write(nested.resolve("libjllama.so"), new byte[] {1});
        Files.write(stale.resolve("libjllama.so"), new byte[] {1});
        Files.setPosixFilePermissions(stale, java.nio.file.attribute.PosixFilePermissions.fromString("rwxrwxrwx"));
        LlamaLoader.cleanPath(stale);
        assertFalse(Files.exists(stale), "the stale directory stayed");
    }

    /**
     * A stale directory of another build that a JVM holds in use is not swept (TODO Ld6). The sweep decides
     * by the directory's age, and a JVM of that build that starts right after the age was read touches the
     * directory and extracts into it -- the sweep deleted its files under it. A JVM holds a shared lock on
     * the directory's {@link LlamaLoader#IN_USE_LOCK} from before its first file, and the sweep deletes only
     * what it can lock exclusively. Held here by this JVM, which the sweep's lock attempt sees as well.
     */
    @Test
    public void aStaleDirectoryAJvmHoldsInUseIsNotSwept(@TempDir Path dir) throws IOException {
        Path stale = Files.createDirectory(dir.resolve(LlamaLoader.BACKEND_TEMP_DIR_PREFIX + "cpu-ffff-0004"));
        Files.write(stale.resolve("libjllama.so"), new byte[] {1});
        Instant now = Instant.now();
        try (java.nio.channels.FileChannel held = java.nio.channels.FileChannel.open(
                        stale.resolve(LlamaLoader.IN_USE_LOCK),
                        java.nio.file.StandardOpenOption.CREATE,
                        java.nio.file.StandardOpenOption.READ,
                        java.nio.file.StandardOpenOption.WRITE);
                java.nio.channels.FileLock lock = held.lock(0, Long.MAX_VALUE, true)) {
            Files.setLastModifiedTime(
                    stale,
                    FileTime.from(now.minus(LlamaLoader.STALE_EXTRACTION_AGE).minusSeconds(1)));
            assertTrue(lock.isValid());
            LlamaLoader.sweep(dir, Collections.<String>emptySet(), now);
            assertTrue(Files.exists(stale.resolve("libjllama.so")), "the sweep deleted a directory in use");
        }
        // released: nothing holds it, so it goes, its lock file with it
        LlamaLoader.sweep(dir, Collections.<String>emptySet(), now);
        assertFalse(Files.exists(stale), "the stale directory stayed after it was released");
    }

    @Test
    public void holdingADirectoryInUseLocksItForThisJvm(@TempDir Path dir) throws IOException {
        Path own = Files.createDirectory(dir.resolve(LlamaLoader.BACKEND_TEMP_DIR_PREFIX + "cpu-ffff-0005"));
        try {
            LlamaLoader.holdInUse(own);
            assertTrue(LlamaLoader.isHeldInUse(own), "the lock was not taken");
            LlamaLoader.holdInUse(own); // a second hold of the same directory is the first one
            assertTrue(LlamaLoader.isHeldInUse(own));
            Files.setLastModifiedTime(
                    own,
                    FileTime.from(Instant.now()
                            .minus(LlamaLoader.STALE_EXTRACTION_AGE)
                            .minusSeconds(1)));
            LlamaLoader.sweep(dir, Collections.<String>emptySet(), Instant.now());
            assertTrue(Files.isDirectory(own), "the sweep deleted the directory this JVM holds");
            assertTrue(Files.exists(own.resolve(LlamaLoader.IN_USE_LOCK)));
        } finally {
            LlamaLoader.releaseInUseForTesting(own);
        }
    }

    /**
     * A sweep of a JVM running another build may remove a stale directory between the start that prepared it
     * and the start's hold: the hold then found no directory to put its lock file into, gave up, and the start
     * failed setting the directory's time ("Failed to create the natives extraction directory"). The hold makes
     * the directory again and holds it.
     */
    @Test
    public void aDirectoryASweepRemovedBeforeTheHoldIsMadeAgainAndHeld(@TempDir Path dir) throws IOException {
        Path gone = Files.createDirectory(dir.resolve(LlamaLoader.BACKEND_TEMP_DIR_PREFIX + "cpu-ffff-0006"));
        Files.delete(gone);
        try {
            assertNull(LlamaLoader.holdInUse(gone));
            assertTrue(LlamaLoader.isHeldInUse(gone), "the hold gave up on the removed directory");
            assertTrue(Files.isDirectory(gone, LinkOption.NOFOLLOW_LINKS));
            assertTrue(Files.exists(gone.resolve(LlamaLoader.IN_USE_LOCK)));
        } finally {
            LlamaLoader.releaseInUseForTesting(gone);
        }
    }

    @Test
    public void extractionDirectoriesOfThisClasspathNameTheLibraryWithItsModules() {
        String archProp = LlamaSystemProperties.PREFIX + ".osinfo.architecture";
        String backendProp = LlamaSystemProperties.PREFIX + ".backend";
        String previousArch = System.getProperty(archProp);
        String previousBackend = System.getProperty(backendProp);
        System.setProperty(archProp, "backendtest");
        System.clearProperty(backendProp);
        try {
            assumeTrue("Linux".equals(OSInfo.getOSName()), "backend fixtures are committed for Linux only");
            String base = "net/ladenthin/llama/Linux/backendtest";
            URL library = LlamaLoader.resource(base + "/cpu/libjllama.so");
            // every module present (cuda13, rocm, vulkan): one directory, keyed by all of them
            java.util.List<URL> modules = new java.util.ArrayList<>();
            for (String module : new String[] {"cuda13", "rocm", "vulkan"}) {
                modules.add(LlamaLoader.resource(base + "/" + module + "/jllama-files.txt"));
            }
            assertEquals(
                    new HashSet<>(java.util.Collections.singletonList(
                            LlamaLoader.extractionDirectoryName("cpu", library, modules))),
                    LlamaLoader.extractionDirectoriesOfThisClasspath());
            // the filter changes the directory, so a filtered start never meets the other start's modules
            System.setProperty(backendProp, "cpu");
            assertEquals(
                    new HashSet<>(
                            java.util.Collections.singletonList(LlamaLoader.extractionDirectoryName("cpu", library))),
                    LlamaLoader.extractionDirectoriesOfThisClasspath());
        } finally {
            restore(archProp, previousArch);
            restore(backendProp, previousBackend);
        }
    }

    private static void restore(String key, @org.jspecify.annotations.Nullable String value) {
        if (value == null) {
            System.clearProperty(key);
        } else {
            System.setProperty(key, value);
        }
    }

    // -------------------------------------------------------------------------
    // loadFromDirectory: the natives directory contract (lib.path / java.library.path)

    /** A natives directory with the given files (each holding its own name) and list files. */
    private static Path nativesDirectory(Path root, String extras, String files, String build, String... libraries)
            throws IOException {
        Path dir = root.resolve("natives-"
                + Math.abs(String.valueOf(extras).hashCode()
                        + String.valueOf(files).hashCode()
                        + libraries.length));
        Files.createDirectories(dir);
        for (String library : libraries) {
            Files.write(dir.resolve(library), library.getBytes(StandardCharsets.UTF_8));
        }
        if (extras != null) {
            Files.write(dir.resolve(LlamaLoader.BACKEND_EXTRAS_FILE), extras.getBytes(StandardCharsets.UTF_8));
        }
        if (files != null) {
            Files.write(dir.resolve(LlamaLoader.BACKEND_FILES_FILE), files.getBytes(StandardCharsets.UTF_8));
        }
        if (build != null) {
            Files.write(dir.resolve(LlamaLoader.BACKEND_BUILD_FILE), build.getBytes(StandardCharsets.UTF_8));
        }
        return dir;
    }

    private static String captureStderr(Runnable body) {
        java.io.PrintStream previous = System.err;
        java.io.ByteArrayOutputStream buffer = new java.io.ByteArrayOutputStream();
        try (java.io.PrintStream capture = new java.io.PrintStream(buffer, true)) {
            System.setErr(capture);
            body.run();
        } finally {
            System.setErr(previous);
        }
        return new String(buffer.toByteArray(), StandardCharsets.UTF_8);
    }

    @Test
    public void loadFromDirectoryPreloadsTheExtrasThenTheLibraryAndNamesTheModulesItFinds(@TempDir Path tempDir)
            throws IOException {
        String lib = System.mapLibraryName("jllama");
        String base = System.mapLibraryName("ggml-base");
        String ggml = System.mapLibraryName("ggml");
        String vulkan = System.mapLibraryName("ggml-vulkan");
        String cpuModule = System.mapLibraryName("ggml-cpu-haswell");
        Path dir = nativesDirectory(
                tempDir,
                "# preloaded\n" + base + "\n" + ggml + "\n",
                cpuModule + "\n" + vulkan + "\n",
                "llama.cpp=b11639\nbackend=cpu\nkind=library\njllama.version=5.2.0\n",
                lib,
                base,
                ggml,
                vulkan,
                cpuModule);
        java.util.List<Path> loaded = new java.util.ArrayList<>();
        String err = captureStderr(() -> assertTrue(LlamaLoader.loadFromDirectory(dir, "a-test", path -> {
            loaded.add(path);
            return true;
        })));
        assertEquals(
                java.util.Arrays.asList(dir.resolve(base), dir.resolve(ggml), dir.resolve(lib)),
                loaded,
                "the extras first, in list order, then the library, nothing else");
        assertTrue(
                err.contains("[jllama] native backend 'cpu' loaded from " + dir + " with GPU module(s) vulkan;"), err);
        assertTrue(err.contains("named by a-test"), err);
        assertEquals("b11639", LlamaLoader.getBuildInfo().get(LlamaLoader.BUILD_KEY_LLAMA_CPP));
        assertEquals("5.2.0", LlamaLoader.getBuildInfo().get(LlamaLoader.BUILD_KEY_JLLAMA_VERSION));
    }

    @Test
    public void loadFromDirectoryWithoutListFilesLoadsTheBareLibrary(@TempDir Path tempDir) throws IOException {
        String lib = System.mapLibraryName("jllama");
        Path dir = nativesDirectory(tempDir, null, null, null, lib);
        java.util.List<Path> loaded = new java.util.ArrayList<>();
        String err = captureStderr(() -> assertTrue(LlamaLoader.loadFromDirectory(dir, "lib.path", loaded::add)));
        // a static build (macOS, s390x) ships one file and no lists: that must still load
        assertTrue(err.contains("native backend 'unknown' loaded from " + dir + " with no GPU module;"), err);
        assertTrue(err.contains("(no " + LlamaLoader.BACKEND_BUILD_FILE + ")"), err);
        assertEquals(Collections.singletonList(dir.resolve(lib)), loaded);
    }

    @Test
    public void loadFromDirectoryIsFalseWithoutTheLibraryAndLoadsNothing(@TempDir Path tempDir) throws IOException {
        Path dir = nativesDirectory(tempDir, "x\n", null, null, System.mapLibraryName("ggml-base"));
        java.util.List<Path> loaded = new java.util.ArrayList<>();
        assertFalse(LlamaLoader.loadFromDirectory(dir, "lib.path", loaded::add));
        assertFalse(LlamaLoader.loadFromDirectory(tempDir.resolve("absent"), "lib.path", loaded::add));
        assertTrue(loaded.isEmpty());
    }

    @Test
    public void loadFromDirectoryStopsAtAnExtraThatIsMissingOrFailsToLoad(@TempDir Path tempDir) throws IOException {
        String lib = System.mapLibraryName("jllama");
        String base = System.mapLibraryName("ggml-base");
        Path missing = nativesDirectory(tempDir, base + "\n", null, null, lib);
        java.util.List<Path> loaded = new java.util.ArrayList<>();
        String err = captureStderr(() -> assertFalse(LlamaLoader.loadFromDirectory(missing, "lib.path", loaded::add)));
        assertTrue(loaded.isEmpty(), "the library is not loaded when an extra it imports is missing");
        assertTrue(err.contains("names '" + base + "', which is not there"), err);
        assertTrue(String.valueOf(LlamaLoader.lastLoadFailure).contains(base));

        Path failing = nativesDirectory(tempDir.resolve("b"), base + "\n", null, null, lib, base);
        assertFalse(LlamaLoader.loadFromDirectory(failing, "lib.path", path -> {
            loaded.add(path);
            return false;
        }));
        assertEquals(Collections.singletonList(failing.resolve(base)), loaded, "stops at the extra that failed");
    }

    @Test
    public void loadFromDirectoryReportsListedFilesThatAreNotThereAndAnIgnoredBackendFilter(@TempDir Path tempDir)
            throws IOException {
        String lib = System.mapLibraryName("jllama");
        String module = System.mapLibraryName("ggml-cpu-x64");
        Path dir = nativesDirectory(tempDir, null, module + "\n", "llama.cpp=b11639\nbackend=cpu\n", lib);
        String backendProp = LlamaSystemProperties.PREFIX + ".backend";
        String previous = System.getProperty(backendProp);
        System.setProperty(backendProp, "vulkan");
        try {
            String err = captureStderr(() -> assertTrue(LlamaLoader.loadFromDirectory(dir, "lib.path", path -> true)));
            assertTrue(err.contains("names 1 file(s) that are not there"), err);
            assertTrue(err.contains(module), err);
            assertTrue(err.contains(".backend=vulkan has no effect on a natives directory"), err);
        } finally {
            if (previous == null) {
                System.clearProperty(backendProp);
            } else {
                System.setProperty(backendProp, previous);
            }
        }
    }

    @Test
    public void aPathOutsideThePlatformEncodingIsExplained() {
        String hint = LlamaLoader.unencodablePathHint("C:\\Temp\\tmp-\u65e5\\jllama.dll", "windows-1252");

        assertNotNull(hint);
        assertTrue(hint.contains("windows-1252"), hint);
        assertTrue(hint.contains("net.ladenthin.llama.tmpdir"), hint);
    }

    @Test
    public void aPathInsideThePlatformEncodingGetsNoHint() {
        assertNull(LlamaLoader.unencodablePathHint("C:\\Temp\\Pr\u00fcfung\\jllama.dll", "windows-1252"));
        assertNull(LlamaLoader.unencodablePathHint("/tmp/tmp-\u65e5/libjllama.so", "UTF-8"));
    }

    @Test
    public void anUnknownPlatformEncodingGetsNoHint() {
        assertNull(LlamaLoader.unencodablePathHint("/tmp/tmp-\u65e5/libjllama.so", null));
        assertNull(LlamaLoader.unencodablePathHint("/tmp/tmp-\u65e5/libjllama.so", "no-such-charset"));
    }
}
