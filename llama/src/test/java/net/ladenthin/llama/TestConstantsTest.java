// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.Collectors;
import java.util.stream.Stream;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

@ClaudeGenerated(
        purpose = "Pin TestConstants.resolveModelPath — the fix for model-gated tests silently "
                + "self-skipping in CI because Surefire's working directory is the llama/ module "
                + "while the shared GGUF cache is restored to the reactor root.")
public class TestConstantsTest {

    /**
     * A {@code DEFAULT_...} constant in a value; {@code find} instead of {@code matches(".*...*")}, whose two
     * {@code .*} backtrack over the same characters (SonarCloud S8786).
     */
    private static final java.util.regex.Pattern DEFAULT_CONSTANT = java.util.regex.Pattern.compile("\\bDEFAULT_\\w");

    @Test
    public void nullAndEmptyPassThrough() {
        assertNull(TestConstants.resolveModelPath(null));
        assertEquals("", TestConstants.resolveModelPath(""));
    }

    @Test
    public void absolutePathIsReturnedUnchanged(@TempDir Path tempDir) throws Exception {
        Path file = Files.createFile(tempDir.resolve("model.gguf"));
        String absolute = file.toAbsolutePath().toString();
        assertEquals(absolute, TestConstants.resolveModelPath(absolute));
    }

    @Test
    public void existingRelativePathIsReturnedUnchanged() {
        // pom.xml exists relative to the module basedir, which is Surefire's working directory.
        assertTrue(new File("pom.xml").exists(), "precondition: the working directory is the module basedir");
        assertEquals("pom.xml", TestConstants.resolveModelPath("pom.xml"));
    }

    @Test
    public void pathOnlyPresentInTheParentResolvesToAnExistingAbsolutePath() {
        // The reactor root holds the aggregator pom; the module directory does not hold a
        // "../pom.xml"-shaped sibling of that name, so this is exactly the models/ situation.
        String resolved = TestConstants.resolveModelPath("llama/pom.xml");
        assertTrue(
                new File(resolved).exists(), "a path that only exists from the reactor root must resolve: " + resolved);
        assertTrue(Paths.get(resolved).isAbsolute(), "resolved parent-relative paths are absolute: " + resolved);
    }

    @Test
    public void unresolvablePathIsReturnedUnchangedSoSkipMessagesStayReadable() {
        String missing = "models/definitely-not-present-" + TestConstantsTest.class.getSimpleName() + ".gguf";
        assertEquals(missing, TestConstants.resolveModelPath(missing));
    }

    @Test
    public void propertyLookupResolvesAndHonoursTheDefault() {
        String key = "net.ladenthin.llama.test.resolver.probe";
        assertNull(System.getProperty(key), "precondition: probe property must be unset");
        assertNull(TestConstants.resolveModelProperty(key));
        assertEquals("pom.xml", TestConstants.resolveModelProperty(key, "pom.xml"));

        System.setProperty(key, "llama/pom.xml");
        try {
            assertTrue(new File(TestConstants.resolveModelProperty(key)).exists());
        } finally {
            System.clearProperty(key);
        }
    }

    /**
     * The models the tests default to and the models CI downloads are one set.
     *
     * <p>{@code .github/models.csv} is what fetch-models downloads and checks in CI;
     * every model-gated test defaults to a {@code models/<file>} constant here. A model in the list
     * that no constant names is downloaded for nothing, and a constant naming a model the list lacks
     * makes its test self-skip in CI -- green, and silently. Both directions are asserted, which is
     * also why CI passes no {@code -Dnet.ladenthin.llama.*} model property: the defaults are the CI set.
     *
     * <p>Only the {@code DEFAULT_*} constants count: every shipped model path has a {@code -D} override
     * now, so the resolved constants ({@code MODEL_PATH}, ...) may name whatever a developer passed.
     */
    @Test
    public void theModelDefaultsAreExactlyTheCiModelSet() throws Exception {
        java.util.Set<String> defaults = new java.util.TreeSet<>();
        for (java.lang.reflect.Field field : TestConstants.class.getFields()) {
            Object value = field.get(null);
            if (field.getName().startsWith("DEFAULT_")
                    && value instanceof String
                    && ((String) value).endsWith(".gguf")) {
                defaults.add(Paths.get((String) value).getFileName().toString());
            }
        }
        Path manifest = Paths.get(TestConstants.resolveModelPath(".github/models.csv"));
        assertTrue(Files.exists(manifest), "model manifest not found: " + manifest);
        java.util.Set<String> ci = new java.util.TreeSet<>();
        for (String line : Files.readAllLines(manifest, StandardCharsets.UTF_8)) {
            if (!line.trim().isEmpty() && !line.startsWith("#")) {
                ci.add(line.split(",", 2)[0].trim());
            }
        }
        assertEquals(ci, defaults);
    }

    /**
     * The path constants of a {@code TestConstants} source whose initializer names a model or a test
     * resource without going through the resolver: a {@code public static final String} whose value
     * holds a {@code "models/..."} or {@code "src/test/resources/..."} literal or a {@code DEFAULT_...}
     * constant, and does not start with {@code resolveModelPath(} or {@code resolveModelProperty(}.
     */
    static List<String> constantsBypassingTheResolver(String source) {
        java.util.regex.Matcher declaration = java.util.regex.Pattern.compile(
                        "public\\s+static\\s+final\\s+String\\s+(\\w+)\\s*=([^;]*);")
                .matcher(source);
        List<String> bypassing = new ArrayList<>();
        while (declaration.find()) {
            String value = declaration.group(2).trim();
            boolean namesAPath = value.contains("\"models/")
                    || value.contains("\"src/test/resources/")
                    || DEFAULT_CONSTANT.matcher(value).find();
            if (namesAPath && !value.startsWith("resolveModelPath(") && !value.startsWith("resolveModelProperty(")) {
                bypassing.add(declaration.group(1));
            }
        }
        return bypassing;
    }

    @Test
    public void everyPathConstantGoesThroughTheResolverInTheSource() throws Exception {
        // The structural half of theShippedModelConstantsGoThroughTheResolver below: that test compares
        // values, which cannot tell a dropped wrapper from a present one unless the models sit at the
        // reactor root. Reading the source tells them apart in every layout.
        Path source = Paths.get("src", "test", "java", "net", "ladenthin", "llama", "TestConstants.java");
        assertTrue(Files.exists(source), "run from the llama module: " + source.toAbsolutePath());
        String text = new String(Files.readAllBytes(source), StandardCharsets.UTF_8);
        assertTrue(
                text.contains("DEFAULT_MODEL_PATH = resolveModelPath("),
                "the declarations are not where this check looks for them");
        assertEquals(new ArrayList<String>(), constantsBypassingTheResolver(text));
    }

    @Test
    public void aPathConstantWithoutTheResolverIsFound() {
        String source = "public static final String DEFAULT_A_PATH = resolveModelPath(\"models/a.gguf\");\n"
                + "public static final String DEFAULT_B_PATH = \"models/b.gguf\";\n"
                + "public static final String B_PATH = System.getProperty(PROP_B, DEFAULT_B_PATH);\n"
                + "public static final String C_PATH =\n        resolveModelProperty(PROP_C, DEFAULT_C_PATH);\n"
                + "public static final String D_INPUT = \"src/test/resources/d.wav\";\n"
                + "public static final String PROP_E = LlamaSystemProperties.PREFIX + \".e.model\";\n";
        List<String> expected = new ArrayList<>();
        expected.add("DEFAULT_B_PATH");
        expected.add("B_PATH");
        expected.add("D_INPUT");
        assertEquals(expected, constantsBypassingTheResolver(source));
    }

    @Test
    public void theResolverFindsAFixtureAtTheReactorRootAndLeavesTheLiteralOtherwise() throws Exception {
        // The resolver's whole reason to exist is its second branch -- surefire's working directory is
        // the MODULE basedir while CI restores the GGUF cache to the REACTOR ROOT, so a `models/x`
        // literal has to be retried one level up. That branch is the only one that returns something
        // other than its input, and it is therefore the only one a test can observe. This test plants
        // its own file instead of waiting for a real model, so it says the same thing in every layout.
        final Path rootModels = Paths.get("..", "models");
        final boolean createdDir = !rootModels.toFile().isDirectory();
        final Path planted = rootModels.resolve("jllama-resolver-probe.gguf");
        try {
            Files.createDirectories(rootModels);
            Files.write(planted, "probe".getBytes(StandardCharsets.UTF_8));

            final String resolved = TestConstants.resolveModelPath("models/jllama-resolver-probe.gguf");
            assertTrue(
                    Paths.get(resolved).isAbsolute(),
                    "a fixture at the reactor root must resolve to an absolute path, got: " + resolved);
            assertTrue(
                    resolved.endsWith("jllama-resolver-probe.gguf"),
                    "the resolved path must still name the file, got: " + resolved);
            assertTrue(new File(resolved).exists(), "the resolved path must exist: " + resolved);

            // and the other direction: a name that exists nowhere comes back untouched, which is what
            // lets a model-gated test self-skip instead of blowing up on a mangled path.
            assertEquals(
                    "models/jllama-resolver-absent.gguf",
                    TestConstants.resolveModelPath("models/jllama-resolver-absent.gguf"));
        } finally {
            Files.deleteIfExists(planted);
            if (createdDir) {
                rootModels.toFile().delete();
            }
        }
    }

    @Test
    public void theShippedModelConstantsGoThroughTheResolver() {
        // Only meaningful where the resolver actually changes something, and that is worth stating
        // rather than hiding: the constants are `static final`, so their values are frozen at class
        // load, and `resolveModelPath` returns its input unchanged both when nothing is found AND
        // when the file sits module-relative. In those layouts a dropped wrapper is indistinguishable
        // from a present one -- no assertion can tell them apart, so the honest outcome is a skip with
        // a reason instead of a green test that proves nothing. CI restores the models to the reactor
        // root, which is exactly the layout where this bites, so it runs there.
        // (The two `src/test/resources/...` constants resolve from the module basedir either way, so
        // their wrapper stays undetectable even in CI; the resolver itself is pinned unconditionally
        // by theResolverFindsAFixtureAtTheReactorRootAndLeavesTheLiteralOtherwise above.)
        final String probe = TestConstants.resolveModelPath("models/codellama-7b.Q2_K.gguf");
        Assumptions.assumeTrue(
                !"models/codellama-7b.Q2_K.gguf".equals(probe),
                "no fixture at the reactor root, so a dropped resolveModelPath(...) wrapper would be "
                        + "invisible here -- the value assertions below cannot distinguish the two. "
                        + "Run with the CI model layout (models/ at the reactor root) to exercise this.");

        // Guards the wiring itself: if a future edit drops the resolveModelPath(...) wrapper from a
        // constant, that constant stops matching its resolved literal and every test gated on it
        // silently self-skips again in CI. Holds in both layouts — with the GGUF present the
        // resolver returns the same absolute path on both sides, without it the same literal. The four
        // shipped paths are property-backed since the -D overrides: the default must be the resolved
        // literal, and the constant must be the resolved property -- which holds whether or not the
        // property is set, so a developer's override cannot red this test.
        assertEquals(TestConstants.resolveModelPath("models/codellama-7b.Q2_K.gguf"), TestConstants.DEFAULT_MODEL_PATH);
        assertEquals(
                TestConstants.resolveModelProperty(TestConstants.PROP_MODEL_PATH, "models/codellama-7b.Q2_K.gguf"),
                TestConstants.MODEL_PATH);
        assertEquals(
                TestConstants.resolveModelPath("models/AMD-Llama-135m-code.Q2_K.gguf"),
                TestConstants.DEFAULT_DRAFT_MODEL_PATH);
        assertEquals(
                TestConstants.resolveModelProperty(
                        TestConstants.PROP_DRAFT_MODEL_PATH, "models/AMD-Llama-135m-code.Q2_K.gguf"),
                TestConstants.DRAFT_MODEL_PATH);
        assertEquals(
                TestConstants.resolveModelPath("models/Qwen3-0.6B-Q4_K_M.gguf"),
                TestConstants.DEFAULT_REASONING_MODEL_PATH);
        assertEquals(
                TestConstants.resolveModelProperty(
                        TestConstants.PROP_REASONING_MODEL_PATH, "models/Qwen3-0.6B-Q4_K_M.gguf"),
                TestConstants.REASONING_MODEL_PATH);
        assertEquals(
                TestConstants.resolveModelPath("models/jina-reranker-v1-tiny-en-Q4_0.gguf"),
                TestConstants.DEFAULT_RERANKING_MODEL_PATH);
        assertEquals(
                TestConstants.resolveModelProperty(
                        TestConstants.PROP_RERANKING_MODEL_PATH, "models/jina-reranker-v1-tiny-en-Q4_0.gguf"),
                TestConstants.RERANKING_MODEL_PATH);
        assertEquals(
                TestConstants.resolveModelPath("models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"),
                TestConstants.DEFAULT_TOOL_MODEL_PATH);
        assertEquals(
                TestConstants.resolveModelPath("src/test/resources/images/test-image.jpg"),
                TestConstants.DEFAULT_VISION_IMAGE_PATH);
        assertEquals(
                TestConstants.resolveModelPath("models/nomic-embed-text-v1.5.f16.gguf"),
                TestConstants.DEFAULT_NOMIC_MODEL_PATH);
        assertEquals(
                TestConstants.resolveModelPath("models/SmolVLM-500M-Instruct-Q8_0.gguf"),
                TestConstants.DEFAULT_VISION_MODEL_PATH);
        assertEquals(
                TestConstants.resolveModelPath("models/mmproj-SmolVLM-500M-Instruct-Q8_0.gguf"),
                TestConstants.DEFAULT_VISION_MMPROJ_PATH);
        assertEquals(
                TestConstants.resolveModelPath("models/Qwen3-TTS-12Hz-1.7B-Base-Q4_K_M.gguf"),
                TestConstants.DEFAULT_TTS_MODEL_PATH);
        assertEquals(
                TestConstants.resolveModelPath("models/mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf"),
                TestConstants.DEFAULT_TTS_MMPROJ_PATH);
        assertEquals(TestConstants.resolveModelPath("models/stories260K.gguf"), TestConstants.DEFAULT_TRAIN_MODEL_PATH);
        assertEquals(
                TestConstants.resolveModelPath("src/test/resources/audios/sample.wav"),
                TestConstants.DEFAULT_AUDIO_INPUT_PATH);
    }

    /**
     * The rule that actually prevents the suite from being re-muted.
     *
     * <p>Every model-gated class aborts in its {@code @BeforeAll} when its path does not resolve,
     * and a JUnit assumption failure is reported as <em>skipped</em> with the job still green — which
     * is how the entire model-backed suite went unexecuted on every CI platform for months.
     * {@link TestConstants#resolveModelPath(String)} accepts both the module-relative and the
     * reactor-root layout; reading a path property with a bare {@code System.getProperty} bypasses it
     * and reintroduces the defect for that one class, invisibly.
     *
     * <p>Asserting the current call sites one by one would not help — the next class added is the one
     * that gets it wrong. So this scans the test sources instead and fails with the offending
     * file:line, which is a rule rather than a snapshot.
     */
    @Test
    public void noTestReadsAModelPropertyWithoutTheResolver() throws Exception {
        Path testSources = Paths.get("src/test/java");
        // assert, not assume: a rule against silently skipping must not silently skip itself.
        assertTrue(Files.isDirectory(testSources), "test sources not on disk: " + testSources.toAbsolutePath());

        List<String> offenders = new ArrayList<>();
        try (Stream<Path> paths = Files.walk(testSources)) {
            List<Path> javaFiles = paths.filter(Files::isRegularFile)
                    .filter(f -> f.getFileName().toString().endsWith(".java"))
                    // TestConstants itself is where the raw reads legitimately live, and this file
                    // necessarily contains the very text the rule searches for.
                    .filter(f -> !f.getFileName().toString().equals("TestConstants.java"))
                    .filter(f -> !f.getFileName().toString().equals("TestConstantsTest.java"))
                    .collect(Collectors.toList());
            assertFalse(javaFiles.isEmpty(), "the scan matched no sources under " + testSources.toAbsolutePath());
            for (Path file : javaFiles) {
                String source = new String(Files.readAllBytes(file), StandardCharsets.UTF_8);
                // Inspect each call's own argument list rather than the surrounding line or
                // statement: the house idiom names the property through a TestConstants.PROP_*
                // constant, not a literal, and either form may be wrapped across lines. Scoping to
                // the parenthesised arguments also keeps a neighbouring comment that happens to
                // mention a net.ladenthin.llama class from reading as a violation.
                offenders.addAll(rawModelPropertyReads(file, source));
            }
        }

        assertTrue(
                offenders.isEmpty(),
                "Read net.ladenthin.llama.* path properties through TestConstants.resolveModelProperty(...), "
                        + "not System.getProperty — a bare read resolves against Surefire's module-basedir CWD "
                        + "and silently self-skips in CI. Offending sites:\n" + String.join("\n", offenders));
    }

    /**
     * Finds every {@code System.getProperty(...)} / {@code System.getenv(...)} call in {@code source}
     * whose own argument list names a {@code net.ladenthin.llama.*} property, in any of the three
     * forms this repo actually writes: a bare literal, a {@code TestConstants.PROP_*} constant, or a
     * concatenation onto {@code LlamaSystemProperties.PREFIX}. The last one was added after an audit
     * showed a raw {@code System.getProperty(LlamaSystemProperties.PREFIX + ".tts.model")} slipping
     * past the first two &mdash; a guard against silent skipping that itself silently passed.
     *
     * @param file the file being scanned, used only to label a finding
     * @param source the file's full text
     * @return one entry per offending call site; empty when the file is clean
     */
    private static List<String> rawModelPropertyReads(Path file, String source) {
        List<String> found = new ArrayList<>();
        for (String call : new String[] {"System.getProperty(", "System.getenv("}) {
            int from = 0;
            while (true) {
                int start = source.indexOf(call, from);
                if (start < 0) {
                    break;
                }
                int open = start + call.length() - 1;
                int depth = 0;
                int end = open;
                while (end < source.length()) {
                    char c = source.charAt(end);
                    if (c == '(') {
                        depth++;
                    } else if (c == ')') {
                        depth--;
                        if (depth == 0) {
                            break;
                        }
                    }
                    end++;
                }
                String arguments = source.substring(open, Math.min(end + 1, source.length()));
                if (arguments.contains("net.ladenthin.llama")
                        || arguments.contains("PROP_")
                        || arguments.contains("LlamaSystemProperties.PREFIX")) {
                    found.add(file + "  "
                            + source.substring(start, Math.min(end + 1, source.length()))
                                    .replaceAll("\\s+", " "));
                }
                from = start + call.length();
            }
        }
        return found;
    }
}
