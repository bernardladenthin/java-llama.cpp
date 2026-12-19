// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.server;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.containsString;
import static org.hamcrest.Matchers.is;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import net.ladenthin.llama.args.CacheType;
import net.ladenthin.llama.parameters.ModelParameters;
import net.ladenthin.llama.value.RpcEndpoint;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * Unit tests for {@link OpenAiServerCli}: parsing of long/short/alias flags, defaults, model-id
 * derivation, rejection of bad input, and the {@link OpenAiServerCli.Options#toServerConfig()}
 * projection (auth + context-derived token budgets). Pure — no socket and no native model.
 */
public class OpenAiServerCliTest {

    @Test
    public void minimalArgsApplyDefaults() {
        OpenAiServerCli.Options options = OpenAiServerCli.parse("--model", "models/Qwen3-0.6B.gguf");
        assertThat(options.getModelPath(), is("models/Qwen3-0.6B.gguf"));
        assertThat(options.getHost(), is(OpenAiServerCli.DEFAULT_HOST));
        assertThat(options.getPort(), is(OpenAiServerCli.DEFAULT_PORT));
        assertThat(options.getCtxSize(), is(0));
        assertThat(options.getGpuLayers(), is(0));
        assertThat(options.getThreads(), is(0));
        assertThat(options.getParallel(), is(0));
        assertThat(options.isEmbedding(), is(false));
        assertThat(options.getApiKey(), is((String) null));
        // Model id defaults to the model file name.
        assertThat(options.getModelId(), is("Qwen3-0.6B.gguf"));
    }

    @Test
    public void allLongFlagsParsed() {
        OpenAiServerCli.Options options = OpenAiServerCli.parse(
                "--model",
                "m.gguf",
                "--host",
                "0.0.0.0",
                "--port",
                "9090",
                "--ctx-size",
                "4096",
                "--n-gpu-layers",
                "99",
                "--threads",
                "8",
                "--parallel",
                "2",
                "--model-id",
                "my-model",
                "--api-key",
                "secret",
                "--embedding");
        assertThat(options.getModelPath(), is("m.gguf"));
        assertThat(options.getHost(), is("0.0.0.0"));
        assertThat(options.getPort(), is(9090));
        assertThat(options.getCtxSize(), is(4096));
        assertThat(options.getGpuLayers(), is(99));
        assertThat(options.getThreads(), is(8));
        assertThat(options.getParallel(), is(2));
        assertThat(options.getModelId(), is("my-model"));
        assertThat(options.getApiKey(), is("secret"));
        assertThat(options.isEmbedding(), is(true));
    }

    @Test
    public void anApiKeyFileKeepsTheKeyOffTheCommandLine(@TempDir Path dir) throws IOException {
        // TODO SEC6: a key on the command line is visible to every user of the machine (ps, /proc)
        Path file = dir.resolve("key.txt");
        Files.write(file, "s3cret\n".getBytes(StandardCharsets.UTF_8));
        assertThat(
                OpenAiServerCli.parse("-m", "m.gguf", "--api-key-file", file.toString())
                        .getApiKey(),
                is("s3cret"));
    }

    @Test
    public void anApiKeyFileThatIsMissingEmptyOrHoldsTwoKeysIsRefused(@TempDir Path dir) throws IOException {
        Path empty = dir.resolve("empty.txt");
        Files.write(empty, "\n".getBytes(StandardCharsets.UTF_8));
        Path two = dir.resolve("two.txt");
        Files.write(two, "a\nb\n".getBytes(StandardCharsets.UTF_8));
        for (Path file : new Path[] {dir.resolve("missing.txt"), empty, two}) {
            IllegalArgumentException e = assertThrows(
                    IllegalArgumentException.class,
                    () -> OpenAiServerCli.parse("-m", "m.gguf", "--api-key-file", file.toString()));
            assertThat(e.getMessage(), containsString(file.toString()));
        }
    }

    @Test
    public void anApiKeyAndAnApiKeyFileTogetherAreRefused(@TempDir Path dir) throws IOException {
        Path file = dir.resolve("key.txt");
        Files.write(file, "s3cret".getBytes(StandardCharsets.UTF_8));
        assertThrows(
                IllegalArgumentException.class,
                () -> OpenAiServerCli.parse("-m", "m.gguf", "--api-key", "x", "--api-key-file", file.toString()));
    }

    @Test
    public void llamaApiKeyFromTheEnvironmentIsTheKeyNoOptionNames() {
        // llama-server reads LLAMA_API_KEY for --api-key; an option on the command line wins
        assertThat(
                OpenAiServerCli.parse(Collections.singletonMap("LLAMA_API_KEY", "from-env"), "-m", "m.gguf")
                        .getApiKey(),
                is("from-env"));
        assertThat(
                OpenAiServerCli.parse(
                                Collections.singletonMap("LLAMA_API_KEY", "from-env"),
                                "-m",
                                "m.gguf",
                                "--api-key",
                                "from-argv")
                        .getApiKey(),
                is("from-argv"));
        assertThat(
                OpenAiServerCli.parse(Collections.singletonMap("LLAMA_API_KEY", ""), "-m", "m.gguf")
                        .getApiKey(),
                is((String) null));
    }

    @Test
    public void shortFlagsParsed() {
        OpenAiServerCli.Options options =
                OpenAiServerCli.parse("-m", "m.gguf", "-p", "1234", "-c", "512", "-ngl", "10", "-t", "4");
        assertThat(options.getPort(), is(1234));
        assertThat(options.getCtxSize(), is(512));
        assertThat(options.getGpuLayers(), is(10));
        assertThat(options.getThreads(), is(4));
    }

    @Test
    public void legacyAliasFlagsAccepted() {
        OpenAiServerCli.Options options = OpenAiServerCli.parse(
                "-m", "m.gguf", "--ctx", "256", "--gpu-layers", "5", "--model-alias", "aliased", "--embeddings");
        assertThat(options.getCtxSize(), is(256));
        assertThat(options.getGpuLayers(), is(5));
        assertThat(options.getModelId(), is("aliased"));
        assertThat(options.isEmbedding(), is(true));
    }

    @Test
    public void mmprojFlagParsed() {
        OpenAiServerCli.Options options = OpenAiServerCli.parse("-m", "m.gguf", "--mmproj", "proj.gguf");
        assertThat(options.getMmproj(), is("proj.gguf"));
        assertThat(OpenAiServerCli.parse("-m", "m.gguf").getMmproj(), is((String) null));
    }

    @Test
    public void mmprojDeviceFlagParsedUnderBothSpellings() {
        assertThat(
                OpenAiServerCli.parse("-m", "m.gguf", "--mmproj-device", "CUDA1")
                        .getMmprojDevice(),
                is("CUDA1"));
        assertThat(OpenAiServerCli.parse("-m", "m.gguf", "-mmdev", "CUDA1").getMmprojDevice(), is("CUDA1"));
        assertThat(OpenAiServerCli.parse("-m", "m.gguf").getMmprojDevice(), is((String) null));
    }

    @Test
    public void rpcFlagParsesAListAndIsRepeatable() {
        OpenAiServerCli.Options options =
                OpenAiServerCli.parse("-m", "m.gguf", "--rpc", "10.0.0.2:50052,10.0.0.3:1", "--rpc", "host:2");
        assertThat(
                options.getRpcServers(),
                is(java.util.Arrays.asList(
                        RpcEndpoint.of("10.0.0.2", 50052), RpcEndpoint.of("10.0.0.3", 1), RpcEndpoint.of("host", 2))));
        assertThat(OpenAiServerCli.parse("-m", "m.gguf").getRpcServers().isEmpty(), is(true));
    }

    @Test
    public void rpcFlagReachesModelParameters() {
        assertThat(
                OpenAiServerCli.parse("-m", "m.gguf", "--rpc", "10.0.0.2:50052")
                        .toModelParameters()
                        .toString(),
                containsString("--rpc"));
        assertThat(
                OpenAiServerCli.parse("-m", "m.gguf")
                        .toModelParameters()
                        .toString()
                        .contains("--rpc"),
                is(false));
    }

    @Test
    public void rpcFlagWithAnInvalidEndpointNamesTheFlag() {
        IllegalArgumentException e = assertThrows(
                IllegalArgumentException.class, () -> OpenAiServerCli.parse("-m", "m.gguf", "--rpc", "no-port"));
        assertThat(e.getMessage(), containsString("--rpc"));
        assertThat(e.getMessage(), containsString("no port"));
    }

    @Test
    public void rpcFlagIsInTheUsage() {
        assertThat(OpenAiServerCli.usage(), containsString("--rpc"));
    }

    @Test
    public void mmprojDeviceReachesModelParameters() {
        assertThat(
                OpenAiServerCli.parse("-m", "m.gguf", "--mmproj", "proj.gguf", "-mmdev", "none")
                        .toModelParameters()
                        .toString(),
                containsString("--mmproj-device"));
    }

    @Test
    public void mmprojDeviceDoesNotByItselfEnableVisionCapability() {
        // The vision hint is derived from --mmproj; naming a device without a projector must not
        // make the server advertise image support.
        assertThat(
                OpenAiServerCli.parse("-m", "m.gguf", "-mmdev", "CUDA1")
                        .toServerConfig()
                        .isSupportsVision(),
                is(false));
    }

    @Test
    public void mmprojEnablesVisionCapabilityInServerConfig() {
        assertThat(
                OpenAiServerCli.parse("-m", "m.gguf", "--mmproj", "proj.gguf")
                        .toServerConfig()
                        .isSupportsVision(),
                is(true));
        assertThat(OpenAiServerCli.parse("-m", "m.gguf").toServerConfig().isSupportsVision(), is(false));
    }

    @Test
    public void loadedModelVisionCapabilityOverridesMmprojHint() {
        OpenAiServerCli.Options options = OpenAiServerCli.parse("-m", "m.gguf", "--mmproj", "proj.gguf");
        assertThat(options.toServerConfig(false).isSupportsVision(), is(false));
        assertThat(OpenAiServerCli.parse("-m", "m.gguf").toServerConfig(true).isSupportsVision(), is(true));
    }

    @Test
    public void rerankingFlagParsed() {
        assertThat(OpenAiServerCli.parse("-m", "m.gguf", "--reranking").isReranking(), is(true));
        assertThat(OpenAiServerCli.parse("-m", "m.gguf", "--rerank").isReranking(), is(true));
        assertThat(OpenAiServerCli.parse("-m", "m.gguf").isReranking(), is(false));
    }

    @Test
    public void modelIdDerivedFromNestedPath() {
        OpenAiServerCli.Options options = OpenAiServerCli.parse("-m", "/opt/models/Llama-3.gguf");
        assertThat(options.getModelId(), is("Llama-3.gguf"));
    }

    @Test
    public void explicitModelIdOverridesDerivation() {
        OpenAiServerCli.Options options = OpenAiServerCli.parse("-m", "/opt/models/Llama-3.gguf", "--model-id", "x");
        assertThat(options.getModelId(), is("x"));
    }

    // The answers name the model llama.cpp knows (its alias, else the file); without passing the
    // advertised id on, /v1/models said "x" while every answer said "Llama-3.gguf" (F185).
    //
    // The DEFAULT needs it just as much, which this used to assert the opposite of: with no
    // --model-id no alias was set at all, and llama.cpp's fallback for the model name is
    // alias -> common_params_model::get_name() -> file name, where get_name() returns the PATH for a
    // local file -- so /v1/models reported the file name while every answer reported the absolute
    // path. Measured against b11639 with both servers; the alias is therefore always set, from
    // getModelId(), which is the one name the server advertises.
    @Test
    public void theAdvertisedModelIdBecomesTheModelsAliasWithAndWithoutTheFlag() {
        List<String> explicitId =
                Arrays.asList(OpenAiServerCli.parse("-m", "/opt/models/Llama-3.gguf", "--model-id", "x")
                        .toModelParameters()
                        .toArray());
        assertThat(explicitId.get(explicitId.indexOf("--alias") + 1), is("x"));

        OpenAiServerCli.Options defaulted = OpenAiServerCli.parse("-m", "/opt/models/Llama-3.gguf");
        List<String> argv = Arrays.asList(defaulted.toModelParameters().toArray());
        assertThat(argv.contains("--alias"), is(true));
        assertThat(argv.get(argv.indexOf("--alias") + 1), is("Llama-3.gguf"));
        // the alias and /v1/models are the same string, which is the whole point
        assertThat(argv.get(argv.indexOf("--alias") + 1), is(defaulted.getModelId()));
    }

    // llama.cpp's --alias splits its value at commas and strips each part into a SET of aliases, and
    // the answers name the first of that set: "my,model" made /v1/models say "my,model" while every
    // answer said "model". So an id llama.cpp would change is refused, and a file name it would change
    // is advertised in the form it keeps.
    @Test
    public void aModelIdWithACommaIsRefused() {
        IllegalArgumentException ex = assertThrows(
                IllegalArgumentException.class, () -> OpenAiServerCli.parse("-m", "m.gguf", "--model-id", "my,model"));
        assertThat(ex.getMessage(), containsString("--model-id"));
        assertThat(ex.getMessage(), containsString("comma"));
        assertThrows(
                IllegalArgumentException.class,
                () -> OpenAiServerCli.parse("-m", "m.gguf", "--model-alias", "my,model"));
    }

    @Test
    public void aModelIdLlamaCppWouldStripIsRefused() {
        assertThrows(IllegalArgumentException.class, () -> OpenAiServerCli.parse("-m", "m.gguf", "--model-id", " x"));
        assertThrows(IllegalArgumentException.class, () -> OpenAiServerCli.parse("-m", "m.gguf", "--model-id", ""));
    }

    @Test
    public void aFileNameWithACommaIsAdvertisedAsItsAlias() {
        OpenAiServerCli.Options options = OpenAiServerCli.parse("-m", "/opt/models/a,b.gguf");
        assertThat(options.getModelId(), is("a_b.gguf"));
        List<String> argv = Arrays.asList(options.toModelParameters().toArray());
        assertThat(argv.get(argv.indexOf("--alias") + 1), is("a_b.gguf"));
    }

    @Test
    public void missingModelThrows() {
        IllegalArgumentException ex = assertThrows(IllegalArgumentException.class, OpenAiServerCli::parse);
        assertThat(ex.getMessage(), containsString("--model"));
    }

    @Test
    public void unknownFlagThrows() {
        IllegalArgumentException ex =
                assertThrows(IllegalArgumentException.class, () -> OpenAiServerCli.parse("-m", "m.gguf", "--bogus"));
        assertThat(ex.getMessage(), containsString("Unknown argument: --bogus"));
    }

    @Test
    public void missingValueThrows() {
        IllegalArgumentException ex =
                assertThrows(IllegalArgumentException.class, () -> OpenAiServerCli.parse("-m", "m.gguf", "--port"));
        assertThat(ex.getMessage(), containsString("Missing value for --port"));
    }

    @Test
    public void nonIntegerPortThrows() {
        IllegalArgumentException ex = assertThrows(
                IllegalArgumentException.class, () -> OpenAiServerCli.parse("-m", "m.gguf", "--port", "abc"));
        assertThat(ex.getMessage(), containsString("expects an integer"));
    }

    /**
     * A port outside the TCP range is a usage error like a non-numeric one. Accepted here, it only
     * fails when the server binds, which happens after the model has loaded, and as a stack trace.
     */
    @ParameterizedTest
    @ValueSource(strings = {"-1", "65536", "70000"})
    public void portOutsideTheTcpRangeThrows(String port) {
        IllegalArgumentException ex = assertThrows(
                IllegalArgumentException.class, () -> OpenAiServerCli.parse("-m", "m.gguf", "--port", port));
        assertThat(ex.getMessage(), containsString("--port expects a port in 0..65535"));
    }

    @ParameterizedTest
    @ValueSource(ints = {0, 1, 65535})
    public void portAtTheEndsOfTheTcpRangeIsAccepted(int port) {
        assertThat(
                OpenAiServerCli.parse("-m", "m.gguf", "--port", Integer.toString(port))
                        .getPort(),
                is(port));
    }

    @Test
    public void helpRequestedDetection() {
        assertThat(OpenAiServerCli.isHelpRequested("-h"), is(true));
        assertThat(OpenAiServerCli.isHelpRequested("--help"), is(true));
        assertThat(OpenAiServerCli.isHelpRequested("--model", "m.gguf"), is(false));
    }

    @Test
    public void usageMentionsEndpointsAndRequiredFlag() {
        String usage = OpenAiServerCli.usage();
        assertThat(usage, containsString("--model"));
        assertThat(usage, containsString("/v1/chat/completions"));
        assertThat(usage, containsString("/v1/embeddings"));
        assertThat(usage, containsString("/health"));
        assertThat(usage, containsString("(default: 9931)"));
    }

    @Test
    public void serverConfigCarriesHostPortAndModelId() {
        OpenAiServerConfig config = OpenAiServerCli.parse("-m", "m.gguf", "--host", "0.0.0.0", "-p", "1234")
                .toServerConfig();
        assertThat(config.getHost(), is("0.0.0.0"));
        assertThat(config.getPort(), is(1234));
        assertThat(config.getModelId(), is("m.gguf"));
        assertThat(config.isAuthenticationEnabled(), is(false));
    }

    @Test
    public void corsOriginsReachTheServerConfig() {
        OpenAiServerCli.Options options =
                OpenAiServerCli.parse("-m", "m.gguf", "--cors-origins", "http://app.example,http://b.example");
        assertThat(options.getCorsOrigins(), is("http://app.example,http://b.example"));
        assertThat(options.toServerConfig().getCorsAllowOrigin(), is("http://app.example,http://b.example"));
        // without the option the server's default stays
        OpenAiServerCli.Options plain = OpenAiServerCli.parse("-m", "m.gguf");
        assertThat(plain.getCorsOrigins() == null, is(true));
        assertThat(plain.toServerConfig().getCorsAllowOrigin(), is(OpenAiServerConfig.DEFAULT_CORS_ALLOW_ORIGIN));
    }

    @Test
    public void apiKeyEnablesAuthInServerConfig() {
        OpenAiServerConfig config =
                OpenAiServerCli.parse("-m", "m.gguf", "--api-key", "secret").toServerConfig();
        assertThat(config.isAuthenticationEnabled(), is(true));
        assertThat(config.getApiKey(), is("secret"));
    }

    @Test
    public void contextSizeDerivesAdvertisedTokenBudgets() {
        // ctx 8192 -> output capped at the 2048 default, input = 8192 - 2048 = 6144 (README example).
        OpenAiServerConfig config =
                OpenAiServerCli.parse("-m", "m.gguf", "-c", "8192").toServerConfig();
        assertThat(config.getMaxOutputTokens(), is(2048));
        assertThat(config.getMaxInputTokens(), is(6144));
    }

    @Test
    public void loadedSlotContextIsAdvertisedWithoutContextSize() {
        // Without -c the advertised window was the fixed 8192 + 2048, whatever the model loaded with:
        // a slot of 2048 tokens was advertised as 10240 (measured at b11639).
        OpenAiServerConfig config = OpenAiServerCli.parse("-m", "m.gguf").toServerConfig(false, "", 2048);
        assertThat(config.getMaxOutputTokens(), is(1024));
        assertThat(config.getMaxInputTokens() + config.getMaxOutputTokens(), is(2048));
    }

    @Test
    public void loadedSlotContextWinsOverTheContextSizeArgument() {
        // -c 16384 with 4 slots would be 4096 per slot, but the load can end with less (llama.cpp's
        // --fit shrinks the context to the device memory); what the slot holds is what a request gets.
        OpenAiServerConfig config = OpenAiServerCli.parse("-m", "m.gguf", "-c", "16384", "--parallel", "4")
                .toServerConfig(false, "", 3000);
        assertThat(config.getMaxOutputTokens(), is(1500));
        assertThat(config.getMaxInputTokens(), is(1500));
    }

    @Test
    public void slotCountOfTheLoadedModelIsAdvertised() {
        // Without --parallel llama.cpp picks the slot count itself, so the loaded model is the only
        // source; /props reported a constant 1.
        assertThat(
                OpenAiServerCli.parse("-m", "m.gguf")
                        .toServerConfig(false, "", 0, 4)
                        .getTotalSlots(),
                is(4));
    }

    @Test
    public void unknownSlotCountFallsBackToTheParallelArgumentAndThenToOne() {
        assertThat(
                OpenAiServerCli.parse("-m", "m.gguf", "--parallel", "3")
                        .toServerConfig()
                        .getTotalSlots(),
                is(3));
        assertThat(OpenAiServerCli.parse("-m", "m.gguf").toServerConfig().getTotalSlots(), is(1));
    }

    @Test
    public void unknownSlotContextFallsBackToTheContextSizeArgument() {
        OpenAiServerConfig config =
                OpenAiServerCli.parse("-m", "m.gguf", "-c", "8192").toServerConfig(false, "", 0);
        assertThat(config.getMaxOutputTokens(), is(2048));
        assertThat(config.getMaxInputTokens(), is(6144));
    }

    @Test
    public void smallContextSizeSplitsTheWholeWindowBetweenInputAndOutput() {
        // Below twice the output default the output budget is ctx/2. The input budget must be the rest
        // of the window, not ctx minus the 2048 default: with -c 2048 that advertised a single input
        // token, and clients that size their prompt from it (Copilot's maxInputTokens) send none.
        for (int ctx : new int[] {1024, 2048, 3000}) {
            OpenAiServerConfig config = OpenAiServerCli.parse("-m", "m.gguf", "-c", String.valueOf(ctx))
                    .toServerConfig();
            assertThat(config.getMaxOutputTokens(), is(ctx / 2));
            assertThat(config.getMaxInputTokens() + config.getMaxOutputTokens(), is(ctx));
        }
    }

    @Test
    public void parallelSlotsShareTheContextSoTheBudgetIsPerSlot() {
        // With an explicit --parallel N (and no unified KV cache, which llama.cpp enables only when the
        // slot count is "auto") every slot gets n_ctx / N, and upstream's /props reports that per-slot
        // size. Advertising the whole -c made clients size prompts for 8192 tokens a request cannot hold.
        OpenAiServerConfig config = OpenAiServerCli.parse("-m", "m.gguf", "-c", "8192", "--parallel", "4")
                .toServerConfig();
        assertThat(config.getMaxInputTokens() + config.getMaxOutputTokens(), is(2048));
    }

    @Test
    public void modelParametersIncludeModelPath() {
        String json =
                OpenAiServerCli.parse("-m", "models/m.gguf").toModelParameters().toString();
        assertThat(json, containsString("models/m.gguf"));
    }

    @Test
    public void tuningFlagsDefaultToSentinels() {
        OpenAiServerCli.Options options = OpenAiServerCli.parse("-m", "m.gguf");
        assertThat(options.getBatchSize(), is(0));
        assertThat(options.getUbatchSize(), is(0));
        assertThat(options.getThreadsBatch(), is(0));
        assertThat(options.getCacheTypeK(), is((CacheType) null));
        assertThat(options.getCacheTypeV(), is((CacheType) null));
        assertThat(options.isJinja(), is(false));
        assertThat(options.getChatTemplateKwargs(), is((Object) null));
    }

    @Test
    public void tuningShortFlagsParsed() {
        OpenAiServerCli.Options options = OpenAiServerCli.parse(
                "-m", "m.gguf", "-b", "4096", "-ub", "2048", "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0");
        assertThat(options.getBatchSize(), is(4096));
        assertThat(options.getUbatchSize(), is(2048));
        assertThat(options.getThreadsBatch(), is(16));
        assertThat(options.getCacheTypeK(), is(CacheType.Q8_0));
        assertThat(options.getCacheTypeV(), is(CacheType.Q8_0));
    }

    @Test
    public void tuningLongFlagsParsed() {
        OpenAiServerCli.Options options = OpenAiServerCli.parse(
                "-m",
                "m.gguf",
                "--batch-size",
                "512",
                "--ubatch-size",
                "256",
                "--threads-batch",
                "6",
                "--cache-type-k",
                "f16",
                "--cache-type-v",
                "q4_0",
                "--jinja");
        assertThat(options.getBatchSize(), is(512));
        assertThat(options.getUbatchSize(), is(256));
        assertThat(options.getThreadsBatch(), is(6));
        assertThat(options.getCacheTypeK(), is(CacheType.F16));
        assertThat(options.getCacheTypeV(), is(CacheType.Q4_0));
        assertThat(options.isJinja(), is(true));
    }

    @Test
    public void cacheTypeIsCaseInsensitive() {
        OpenAiServerCli.Options options = OpenAiServerCli.parse("-m", "m.gguf", "-ctk", "Q8_0");
        assertThat(options.getCacheTypeK(), is(CacheType.Q8_0));
    }

    @Test
    public void unknownCacheTypeThrows() {
        IllegalArgumentException ex = assertThrows(
                IllegalArgumentException.class, () -> OpenAiServerCli.parse("-m", "m.gguf", "-ctk", "q3_k"));
        assertThat(ex.getMessage(), containsString("expects one of"));
        assertThat(ex.getMessage(), containsString("q8_0"));
        assertThat(ex.getMessage(), containsString("q3_k"));
    }

    @Test
    public void chatTemplateKwargsParsedToRawJsonValues() {
        OpenAiServerCli.Options options = OpenAiServerCli.parse(
                "-m", "m.gguf", "--chat-template-kwargs", "{\"reasoning_effort\":\"low\",\"enable_thinking\":true}");
        assertThat(options.getChatTemplateKwargs().get("reasoning_effort"), is("\"low\""));
        assertThat(options.getChatTemplateKwargs().get("enable_thinking"), is("true"));
    }

    @Test
    public void chatTemplateKwargsInvalidJsonThrows() {
        IllegalArgumentException ex = assertThrows(
                IllegalArgumentException.class,
                () -> OpenAiServerCli.parse("-m", "m.gguf", "--chat-template-kwargs", "{not json"));
        assertThat(ex.getMessage(), containsString("--chat-template-kwargs expects a JSON object"));
    }

    @Test
    public void chatTemplateKwargsNonObjectThrows() {
        IllegalArgumentException ex = assertThrows(
                IllegalArgumentException.class,
                () -> OpenAiServerCli.parse("-m", "m.gguf", "--chat-template-kwargs", "\"low\""));
        assertThat(ex.getMessage(), containsString("--chat-template-kwargs expects a JSON object"));
    }

    @Test
    public void toModelParametersCarriesTuningFlags() {
        String argv = OpenAiServerCli.parse(
                        "-m",
                        "m.gguf",
                        "-b",
                        "4096",
                        "-ub",
                        "2048",
                        "-tb",
                        "16",
                        "-ctk",
                        "q8_0",
                        "-ctv",
                        "q8_0",
                        "--jinja",
                        "--chat-template-kwargs",
                        "{\"reasoning_effort\":\"low\"}")
                .toModelParameters()
                .toString();
        assertThat(argv, containsString("--batch-size 4096"));
        assertThat(argv, containsString("--ubatch-size 2048"));
        assertThat(argv, containsString("--threads-batch 16"));
        assertThat(argv, containsString("--cache-type-k q8_0"));
        assertThat(argv, containsString("--cache-type-v q8_0"));
        assertThat(argv, containsString("--jinja"));
        assertThat(argv, containsString("--chat-template-kwargs"));
        assertThat(argv, containsString("reasoning_effort"));
    }

    @Test
    public void usageMentionsNewTuningFlags() {
        String usage = OpenAiServerCli.usage();
        assertThat(usage, containsString("--batch-size"));
        assertThat(usage, containsString("--ubatch-size"));
        assertThat(usage, containsString("--threads-batch"));
        assertThat(usage, containsString("--cache-type-k"));
        assertThat(usage, containsString("--jinja"));
        assertThat(usage, containsString("--chat-template-kwargs"));
    }

    @Test
    public void theSpeechModelIsItsTwoFilesAndTheServersDefaults() {
        OpenAiServerCli.Options options = OpenAiServerCli.parse(
                "-m",
                "m.gguf",
                "--tts-model",
                "tts.gguf",
                "--tts-mmproj",
                "tts-mmproj.gguf",
                "--tts-lang",
                "de",
                "--tts-voice",
                "female");
        assertThat(options.getTtsModel(), is("tts.gguf"));
        assertThat(options.getTtsMmproj(), is("tts-mmproj.gguf"));
        assertThat(options.getTtsLang(), is("de"));
        assertThat(options.getTtsVoice(), is("female"));
        OpenAiServerConfig config = options.toServerConfig();
        assertThat(config.getSpeechLanguage(), is("de"));
        assertThat(config.getSpeechVoice(), is("female"));
    }

    @Test
    public void withoutASpeechModelNothingOfItIsSet() {
        OpenAiServerCli.Options options = OpenAiServerCli.parse("-m", "m.gguf");
        assertThat(options.getTtsModel() == null, is(true));
        assertThat(options.getTtsMmproj() == null, is(true));
        assertThat(options.getTtsLang() == null, is(true));
        assertThat(options.getTtsVoice() == null, is(true));
        assertThat(options.toServerConfig().getSpeechLanguage() == null, is(true));
        assertThat(options.toServerConfig().getSpeechVoice() == null, is(true));
    }

    @Test
    public void aSpeechModelNeedsBothOfItsFiles() {
        IllegalArgumentException onlyModel = assertThrows(
                IllegalArgumentException.class, () -> OpenAiServerCli.parse("-m", "m.gguf", "--tts-model", "t.gguf"));
        assertThat(onlyModel.getMessage(), containsString("--tts-mmproj"));
        IllegalArgumentException onlyProjector = assertThrows(
                IllegalArgumentException.class, () -> OpenAiServerCli.parse("-m", "m.gguf", "--tts-mmproj", "p.gguf"));
        assertThat(onlyProjector.getMessage(), containsString("--tts-model"));
    }

    @ParameterizedTest
    @ValueSource(strings = {"--tts-lang", "--tts-voice"})
    public void aSpeechDefaultWithoutASpeechModelIsRefused(String flag) {
        IllegalArgumentException e =
                assertThrows(IllegalArgumentException.class, () -> OpenAiServerCli.parse("-m", "m.gguf", flag, "x"));
        assertThat(e.getMessage(), containsString("need a speech model"));
    }

    @Test
    public void theSpeechFlagsAndRoutesAreInTheUsage() {
        String usage = OpenAiServerCli.usage();
        assertThat(usage, containsString("--tts-model"));
        assertThat(usage, containsString("--tts-mmproj"));
        assertThat(usage, containsString("--tts-lang"));
        assertThat(usage, containsString("--tts-voice"));
        assertThat(usage, containsString("/v1/audio/speech"));
    }

    @Test
    public void theLoadedModelsVideoInputReachesTheServerConfig() {
        OpenAiServerCli.Options options = OpenAiServerCli.parse("-m", "m.gguf", "--mmproj", "proj.gguf");
        assertThat(options.toServerConfig(true, true, "", 0, 0).isSupportsVideo(), is(true));
        assertThat(options.toServerConfig(true, false, "", 0, 0).isSupportsVideo(), is(false));
        // the overloads without the argument know of no video
        assertThat(options.toServerConfig(true, "", 0, 0).isSupportsVideo(), is(false));
        assertThat(options.toServerConfig().isSupportsVideo(), is(false));
        assertThat(OpenAiServerConfig.builder().build().isSupportsVideo(), is(false));
        assertThat(OpenAiServerConfig.builder().supportsVideo(true).build().isSupportsVideo(), is(true));
    }

    /** The arguments after {@code option} in {@code argv}, {@code count} of them. */
    private static List<String> valuesOf(List<String> argv, String option, int count) {
        int at = argv.indexOf(option);
        assertThat(option + " in " + argv, at >= 0, is(true));
        return argv.subList(at + 1, at + 1 + count);
    }

    /**
     * Every model option of the command line lands in the {@link ModelParameters} the server loads
     * with, with its value: the projector, the RPC servers (as one comma-separated list), both thread
     * counts, both cache types, and {@code --embedding} next to {@code --reranking}, which are two
     * flags and both reach the argv.
     */
    @Test
    public void toModelParametersCarriesEveryModelOptionWithItsValue() {
        // arrange
        OpenAiServerCli.Options options = OpenAiServerCli.parse(
                "-m",
                "m.gguf",
                "--mmproj",
                "proj.gguf",
                "--rpc",
                "10.0.0.2:50052,host:2",
                "--rpc",
                "10.0.0.3:1",
                "--threads",
                "8",
                "--threads-batch",
                "6",
                "--cache-type-k",
                "f16",
                "--cache-type-v",
                "q4_0",
                "--embedding",
                "--reranking");

        // act
        ModelParameters params = options.toModelParameters();
        List<String> argv = Arrays.asList(params.toArray());

        // assert
        assertThat(valuesOf(argv, "--mmproj", 1), is(Arrays.asList("proj.gguf")));
        assertThat(valuesOf(argv, "--rpc", 1), is(Arrays.asList("10.0.0.2:50052,host:2,10.0.0.3:1")));
        assertThat(valuesOf(argv, "--threads", 1), is(Arrays.asList("8")));
        assertThat(valuesOf(argv, "--threads-batch", 1), is(Arrays.asList("6")));
        assertThat(valuesOf(argv, "--cache-type-k", 1), is(Arrays.asList("f16")));
        assertThat(valuesOf(argv, "--cache-type-v", 1), is(Arrays.asList("q4_0")));
        assertThat(argv.contains("--embedding"), is(true));
        assertThat(argv.contains("--reranking"), is(true));
        assertThat(
                params,
                is(new ModelParameters()
                        .setModel("m.gguf")
                        .setGpuLayers(0)
                        .setAlias("m.gguf")
                        .setRpcServers(
                                RpcEndpoint.of("10.0.0.2", 50052),
                                RpcEndpoint.of("host", 2),
                                RpcEndpoint.of("10.0.0.3", 1))
                        .setMmproj("proj.gguf")
                        .setThreads(8)
                        .setThreadsBatch(6)
                        .setCacheTypeK(CacheType.F16)
                        .setCacheTypeV(CacheType.Q4_0)
                        .enableEmbedding()
                        .enableReranking()));
    }

    /** {@code --embedding} and {@code --reranking} are independent: each alone sets only its own flag. */
    @Test
    public void embeddingAndRerankingEachSetOnlyTheirOwnFlag() {
        // act
        List<String> embedding = Arrays.asList(OpenAiServerCli.parse("-m", "m.gguf", "--embedding")
                .toModelParameters()
                .toArray());
        List<String> reranking = Arrays.asList(OpenAiServerCli.parse("-m", "m.gguf", "--reranking")
                .toModelParameters()
                .toArray());
        OpenAiServerCli.Options both = OpenAiServerCli.parse("-m", "m.gguf", "--reranking", "--embedding");

        // assert
        assertThat(embedding.contains("--embedding"), is(true));
        assertThat(embedding.contains("--reranking"), is(false));
        assertThat(reranking.contains("--reranking"), is(true));
        assertThat(reranking.contains("--embedding"), is(false));
        assertThat(both.isEmbedding(), is(true));
        assertThat(both.isReranking(), is(true));
    }

    /** A thread count of 0 is the CLI's "unset": the model's own default, no {@code --threads} in the argv. */
    @Test
    public void threadCountsOfZeroLeaveTheModelsDefault() {
        // act
        List<String> argv = Arrays.asList(OpenAiServerCli.parse("-m", "m.gguf", "-t", "0", "-tb", "0")
                .toModelParameters()
                .toArray());

        // assert
        assertThat(argv.contains("--threads"), is(false));
        assertThat(argv.contains("--threads-batch"), is(false));
    }

    /** The projector also makes the server config advertise vision, the embedding modes leave it alone. */
    @Test
    public void theModelOptionsReachTheServerConfigOnlyThroughTheProjector() {
        // arrange
        OpenAiServerCli.Options options =
                OpenAiServerCli.parse("-m", "m.gguf", "--mmproj", "proj.gguf", "--embedding", "--reranking");
        OpenAiServerCli.Options plain = OpenAiServerCli.parse("-m", "m.gguf", "--embedding", "--reranking");

        // act
        OpenAiServerConfig config = options.toServerConfig();

        // assert
        assertThat(config.isSupportsVision(), is(true));
        assertThat(plain.toServerConfig().isSupportsVision(), is(false));
        assertThat(config.getModelId(), is("m.gguf"));
    }
}
