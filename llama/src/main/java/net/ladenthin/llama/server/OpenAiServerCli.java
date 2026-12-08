// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.server;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.InvalidPathException;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import net.ladenthin.llama.args.CacheType;
import net.ladenthin.llama.parameters.ModelParameters;
import net.ladenthin.llama.value.RpcEndpoint;
import org.jspecify.annotations.Nullable;

/**
 * Command-line argument parser for {@link OpenAiCompatServer}'s standalone launcher. Pure and free of
 * any native dependency, so it can be unit-tested in isolation (no socket, no model).
 *
 * <p>{@link #parse(String[])} returns an immutable {@link Options} or throws
 * {@link IllegalArgumentException} (whose message embeds the {@link #usage()} text) for unknown flags,
 * missing values or a missing required {@code --model}. {@code -h}/{@code --help} is detected separately
 * via {@link #isHelpRequested(String[])} so callers can print help without it being treated as an error.
 *
 * <p>Flags mirror llama.cpp's own server where they overlap ({@code -m}, {@code -p}, {@code -c},
 * {@code -b}, {@code -ub}, {@code -ngl}, {@code -t}, {@code -tb}, {@code -ctk}, {@code -ctv},
 * {@code --jinja}, {@code --chat-template-kwargs}, {@code -mmdev}); a few legacy spellings are accepted as aliases so
 * earlier documented invocations keep working. The {@code --chat-template-kwargs} JSON is parsed here
 * (the only JSON this otherwise dependency-light parser touches) so a malformed object fails fast with
 * usage text rather than at native model load.
 */
public final class OpenAiServerCli {

    /** Default bind interface (loopback only; pass {@code --host 0.0.0.0} to expose on the LAN). */
    public static final String DEFAULT_HOST = OpenAiServerConfig.DEFAULT_HOST;

    /** Default TCP port. */
    public static final int DEFAULT_PORT = OpenAiServerConfig.DEFAULT_PORT;

    /** The environment variable llama-server reads the key of {@code --api-key} from. */
    static final String API_KEY_VARIABLE = "LLAMA_API_KEY";

    private OpenAiServerCli() {}

    /**
     * Whether the arguments request the help text.
     *
     * @param args the raw command-line arguments
     * @return {@code true} if {@code -h} or {@code --help} is present
     */
    public static boolean isHelpRequested(String... args) {
        for (final String arg : args) {
            if ("-h".equals(arg) || "--help".equals(arg)) {
                return true;
            }
        }
        return false;
    }

    /**
     * Parse the command-line arguments into validated {@link Options}.
     *
     * @param args the raw command-line arguments
     * @return the parsed options
     * @throws IllegalArgumentException if an argument is unknown, a value is missing or malformed,
     *                                  or the required {@code --model} is absent
     */
    public static Options parse(String... args) {
        return parse(System.getenv(), args);
    }

    /**
     * Parse the command-line arguments with the environment the key of {@code LLAMA_API_KEY} comes from
     * when no option names one (llama-server's variable for {@code --api-key}).
     *
     * @param environment the environment variables
     * @param args the raw command-line arguments
     * @return the parsed options
     */
    static Options parse(Map<String, String> environment, String... args) {
        String host = DEFAULT_HOST;
        int port = DEFAULT_PORT;
        @Nullable String modelPath = null;
        @Nullable String modelId = null;
        @Nullable String apiKey = null;
        @Nullable String apiKeyFile = null;
        @Nullable String corsOrigins = null;
        @Nullable String mmproj = null;
        @Nullable String mmprojDevice = null;
        List<RpcEndpoint> rpcServers = new ArrayList<>();
        int ctxSize = 0;
        int gpuLayers = 0;
        int threads = 0;
        int threadsBatch = 0;
        int parallel = 0;
        int batchSize = 0;
        int ubatchSize = 0;
        @Nullable CacheType cacheTypeK = null;
        @Nullable CacheType cacheTypeV = null;
        boolean jinja = false;
        @Nullable Map<String, String> chatTemplateKwargs = null;
        boolean embedding = false;
        boolean reranking = false;
        @Nullable String ttsModel = null;
        @Nullable String ttsMmproj = null;
        @Nullable String ttsLang = null;
        @Nullable String ttsVoice = null;

        for (int i = 0; i < args.length; i++) {
            final String arg = args[i];
            switch (arg) {
                case "-m":
                case "--model":
                    modelPath = nextValue(args, ++i, arg);
                    break;
                case "--host":
                    host = nextValue(args, ++i, arg);
                    break;
                case "-p":
                case "--port":
                    port = portValue(args, ++i, arg);
                    break;
                case "-c":
                case "--ctx-size":
                case "--ctx":
                    ctxSize = intValue(args, ++i, arg);
                    break;
                case "-ngl":
                case "--n-gpu-layers":
                case "--gpu-layers":
                    gpuLayers = intValue(args, ++i, arg);
                    break;
                case "-t":
                case "--threads":
                    threads = intValue(args, ++i, arg);
                    break;
                case "-tb":
                case "--threads-batch":
                    threadsBatch = intValue(args, ++i, arg);
                    break;
                case "-b":
                case "--batch-size":
                    batchSize = intValue(args, ++i, arg);
                    break;
                case "-ub":
                case "--ubatch-size":
                    ubatchSize = intValue(args, ++i, arg);
                    break;
                case "-ctk":
                case "--cache-type-k":
                    cacheTypeK = cacheTypeValue(args, ++i, arg);
                    break;
                case "-ctv":
                case "--cache-type-v":
                    cacheTypeV = cacheTypeValue(args, ++i, arg);
                    break;
                case "--jinja":
                    jinja = true;
                    break;
                case "--chat-template-kwargs":
                    chatTemplateKwargs = parseChatTemplateKwargs(nextValue(args, ++i, arg), arg);
                    break;
                case "--parallel":
                    parallel = intValue(args, ++i, arg);
                    break;
                case "--model-id":
                case "--model-alias":
                    modelId = modelIdValue(nextValue(args, ++i, arg), arg);
                    break;
                case "--api-key":
                    apiKey = nextValue(args, ++i, arg);
                    break;
                case "--api-key-file":
                    apiKeyFile = nextValue(args, ++i, arg);
                    break;
                case "--cors-origins":
                    corsOrigins = nextValue(args, ++i, arg);
                    break;
                case "--mmproj":
                    mmproj = nextValue(args, ++i, arg);
                    break;
                case "-mmdev":
                case "--mmproj-device":
                    mmprojDevice = nextValue(args, ++i, arg);
                    break;
                case "--rpc":
                    rpcServers.addAll(rpcValue(nextValue(args, ++i, arg), arg));
                    break;
                case "--embedding":
                case "--embeddings":
                    embedding = true;
                    break;
                case "--reranking":
                case "--rerank":
                    reranking = true;
                    break;
                case "--tts-model":
                    ttsModel = nextValue(args, ++i, arg);
                    break;
                case "--tts-mmproj":
                    ttsMmproj = nextValue(args, ++i, arg);
                    break;
                case "--tts-lang":
                    ttsLang = nextValue(args, ++i, arg);
                    break;
                case "--tts-voice":
                    ttsVoice = nextValue(args, ++i, arg);
                    break;
                case "-h":
                case "--help":
                    // Detected by isHelpRequested(); accepted here so parse() still succeeds.
                    break;
                default:
                    throw error("Unknown argument: " + arg);
            }
        }

        if (modelPath == null) {
            throw error("Missing required argument: -m/--model <path-to-gguf>");
        }
        if (apiKey != null && apiKeyFile != null) {
            throw error("--api-key and --api-key-file name the key twice: give one");
        }
        if (apiKeyFile != null) {
            apiKey = readApiKeyFile(apiKeyFile);
        } else if (apiKey == null) {
            String fromEnvironment = environment.get(API_KEY_VARIABLE);
            apiKey = fromEnvironment == null || fromEnvironment.isEmpty() ? null : fromEnvironment;
        }
        if ((ttsModel == null) != (ttsMmproj == null)) {
            throw error("--tts-model and --tts-mmproj name the two files of one speech model: give both");
        }
        if (ttsModel == null && (ttsLang != null || ttsVoice != null)) {
            throw error("--tts-lang and --tts-voice need a speech model (--tts-model, --tts-mmproj)");
        }
        return new Options(
                host,
                port,
                modelPath,
                modelId,
                apiKey,
                corsOrigins,
                mmproj,
                mmprojDevice,
                rpcServers,
                ctxSize,
                gpuLayers,
                threads,
                threadsBatch,
                parallel,
                batchSize,
                ubatchSize,
                cacheTypeK,
                cacheTypeV,
                jinja,
                chatTemplateKwargs,
                embedding,
                reranking,
                ttsModel,
                ttsMmproj,
                ttsLang,
                ttsVoice);
    }

    /**
     * The human-readable usage / help text.
     *
     * @return the usage text
     */
    public static String usage() {
        return String.join(
                System.lineSeparator(),
                "OpenAiCompatServer - OpenAI-compatible HTTP server for java-llama.cpp",
                "",
                "Usage:",
                "  jbang --deps net.ladenthin:llama:<version>:<natives classifier> net.ladenthin:llama:<version> \\",
                "      --jllama-openai-compat --model <path.gguf> [options]",
                "  java -cp <classes jar>:<natives jar(s)>:<deps> net.ladenthin.llama.server.OpenAiCompatServer --model <path.gguf> [options]",
                "",
                "Required:",
                "  -m,  --model <path>        Path to the GGUF model file",
                "",
                "Options:",
                "  --host <host>              Interface to bind (default: " + DEFAULT_HOST + ")",
                "  -p,  --port <port>         TCP port to listen on (default: " + DEFAULT_PORT + ")",
                "  -c,  --ctx-size <n>        Context window size (default: llama.cpp default)",
                "  -b,  --batch-size <n>      Logical (prompt) batch size (default: llama.cpp default)",
                "  -ub, --ubatch-size <n>     Physical (micro) batch size (default: llama.cpp default)",
                "  -ngl,--n-gpu-layers <n>    Layers to offload to GPU (default: 0 = CPU only)",
                "  -t,  --threads <n>         Inference thread count (default: llama.cpp default)",
                "  -tb, --threads-batch <n>   Thread count for batch/prompt processing (default: same as -t)",
                "  -ctk,--cache-type-k <t>    KV cache K quantization: " + cacheTypeChoices() + " (default: f16)",
                "  -ctv,--cache-type-v <t>    KV cache V quantization: " + cacheTypeChoices() + " (default: f16)",
                "  --jinja                    Use the model's Jinja chat template",
                "  --chat-template-kwargs <j> JSON object of chat-template variables (requires --jinja),",
                "                             e.g. {\"reasoning_effort\":\"low\"}",
                "  --parallel <n>             Parallel inference slots (default: llama.cpp default)",
                "  --model-id <name>          Model id reported by /v1/models (default: file name; no comma)",
                "  --api-key <key>            Require an 'Authorization: Bearer <key>' header",
                "  --api-key-file <path>      The same, the key read from a file (not visible in the",
                "                             process list); without either, LLAMA_API_KEY from the",
                "                             environment, as llama-server reads it",
                "  --cors-origins <list>      Origins browser pages may call from: '*' (default), 'localhost'",
                "                             (the server's own origin only) or a comma-separated list;",
                "                             anything but '*' refuses a foreign Origin or Host with 403",
                "  --mmproj <path>            Multimodal projector for vision models (enables image input)",
                "  -mmdev, --mmproj-device <d>  Device for the multimodal projector ('none' = keep on CPU)",
                "  --rpc <host:port,...>      Offload layers to llama.cpp RPC servers (repeatable)",
                "  --embedding                Load in embedding mode (enables POST /v1/embeddings)",
                "  --reranking                Load in reranking mode (enables POST /v1/rerank)",
                "  --tts-model <path>         Speech model, its text GGUF (enables the speech routes;",
                "                             loaded next to the model, with -ngl and -t)",
                "  --tts-mmproj <path>        Speech model, its projector GGUF (required with --tts-model)",
                "  --tts-lang <code>          Language of a speech request that names none",
                "  --tts-voice <name>         Voice of a speech request that names none",
                "  -h,  --help                Show this help and exit",
                "",
                "Endpoints:",
                "  POST /v1/chat/completions  (streaming via SSE + non-streaming)",
                "  POST /v1/completions",
                "  POST /v1/embeddings        (requires --embedding)",
                "  POST /v1/rerank            (requires --reranking)",
                "  POST /infill               (fill-in-the-middle / autocomplete)",
                "  POST /v1/audio/speech      (requires --tts-model)",
                "  POST /tts                  (requires --tts-model)",
                "  GET  /v1/models",
                "  GET  /health");
    }

    /**
     * Reads the key of {@code --api-key-file}: the file holds one key, surrounding white space (a final
     * line break) is not part of it.
     *
     * @param path the file
     * @return the key
     */
    private static String readApiKeyFile(String path) {
        final String content;
        try {
            content = new String(Files.readAllBytes(Paths.get(path)), StandardCharsets.UTF_8).trim();
        } catch (IOException | InvalidPathException e) {
            throw error("--api-key-file " + path + " cannot be read: " + e);
        }
        if (content.isEmpty()) {
            throw error("--api-key-file " + path + " holds no key");
        }
        if (content.indexOf('\n') >= 0 || content.indexOf('\r') >= 0) {
            throw error("--api-key-file " + path + " holds more than one line: give one key");
        }
        return content;
    }

    private static String nextValue(String[] args, int valueIndex, String flag) {
        if (valueIndex >= args.length) {
            throw error("Missing value for " + flag);
        }
        return args[valueIndex];
    }

    /**
     * Reads a model id. It becomes llama.cpp's {@code --alias}, which splits its value at commas and
     * strips each part into a set of aliases, and the answers name the first of that set; an id it
     * would change would make {@code /v1/models} and the answers disagree, so it is refused here.
     *
     * @param value the id
     * @param flag the flag the value belongs to, for the message
     * @return the id
     */
    private static String modelIdValue(String value, String flag) {
        if (value.indexOf(',') >= 0) {
            throw error(flag + " must not contain a comma (llama.cpp reads it as a list of aliases), got: " + value);
        }
        if (value.isEmpty() || !value.equals(value.trim())) {
            throw error(flag + " must be non-empty without leading or trailing whitespace, got: '" + value + "'");
        }
        return value;
    }

    private static List<RpcEndpoint> rpcValue(String value, String flag) {
        try {
            return RpcEndpoint.parseList(value);
        } catch (IllegalArgumentException e) {
            throw error("Invalid value for " + flag + ": " + e.getMessage(), e);
        }
    }

    /**
     * Reads a TCP port. {@code 0} stays allowed (the system picks a free port, which
     * {@code getPort()} of the started server reports); anything outside {@code 0..65535} is a usage
     * error here, not a failure of the bind that only follows the model load.
     *
     * @param args the command line
     * @param valueIndex the index of the value
     * @param flag the flag the value belongs to, for the message
     * @return the port
     */
    private static int portValue(String[] args, int valueIndex, String flag) {
        final int port = intValue(args, valueIndex, flag);
        if (port < 0 || port > 65535) {
            throw error(flag + " expects a port in 0..65535, got: " + port);
        }
        return port;
    }

    private static int intValue(String[] args, int valueIndex, String flag) {
        final String raw = nextValue(args, valueIndex, flag);
        try {
            return Integer.parseInt(raw.trim());
        } catch (NumberFormatException e) {
            throw error(flag + " expects an integer, got: " + raw, e);
        }
    }

    /** Reusable parser for the {@code --chat-template-kwargs} JSON object; no state, thread-safe. */
    private static final ObjectMapper CHAT_TEMPLATE_KWARGS_MAPPER = new ObjectMapper();

    private static CacheType cacheTypeValue(String[] args, int valueIndex, String flag) {
        final String raw = nextValue(args, valueIndex, flag).trim();
        for (final CacheType type : CacheType.values()) {
            if (type.getArgValue().equalsIgnoreCase(raw)) {
                return type;
            }
        }
        throw error(flag + " expects one of " + cacheTypeChoices() + ", got: " + raw);
    }

    private static String cacheTypeChoices() {
        final StringBuilder sb = new StringBuilder();
        for (final CacheType type : CacheType.values()) {
            if (sb.length() > 0) {
                sb.append(", ");
            }
            sb.append(type.getArgValue());
        }
        return sb.toString();
    }

    /**
     * Parse a {@code --chat-template-kwargs} JSON object into the raw-per-value map that
     * {@link ModelParameters#setChatTemplateKwargs(Map)} expects: each entry's value is kept as its
     * raw JSON text (a string stays quoted, a boolean/number stays bare), so the object is
     * reconstructed verbatim for the native flag. Insertion order is preserved.
     */
    private static Map<String, String> parseChatTemplateKwargs(String json, String flag) {
        final JsonNode root;
        try {
            root = CHAT_TEMPLATE_KWARGS_MAPPER.readTree(json);
        } catch (JsonProcessingException e) {
            throw error(flag + " expects a JSON object (e.g. {\"reasoning_effort\":\"low\"}), got: " + json, e);
        }
        if (root == null || !root.isObject()) {
            throw error(flag + " expects a JSON object (e.g. {\"reasoning_effort\":\"low\"}), got: " + json);
        }
        final Map<String, String> kwargs = new LinkedHashMap<>();
        for (final Map.Entry<String, JsonNode> field : root.properties()) {
            kwargs.put(field.getKey(), field.getValue().toString());
        }
        return Collections.unmodifiableMap(kwargs);
    }

    private static IllegalArgumentException error(String message) {
        return error(message, null);
    }

    private static IllegalArgumentException error(String message, @Nullable Throwable cause) {
        return new IllegalArgumentException(message + System.lineSeparator() + System.lineSeparator() + usage(), cause);
    }

    /**
     * Immutable, parsed launcher options. The integer tuning knobs — {@code ctxSize},
     * {@code threads}, {@code threadsBatch}, {@code parallel}, {@code batchSize} and
     * {@code ubatchSize} — use {@code 0} as a sentinel meaning "leave the llama.cpp default", and are
     * only applied to {@link ModelParameters} when positive. {@code cacheTypeK}/{@code cacheTypeV}
     * and {@code chatTemplateKwargs} use {@code null} as the same "leave the default" sentinel.
     * {@code gpuLayers} is always applied (its own default of {@code 0} already means CPU-only).
     */
    public static final class Options {

        private final String host;
        private final int port;
        private final String modelPath;
        private final @Nullable String modelId;
        private final @Nullable String apiKey;
        private final @Nullable String corsOrigins;
        private final @Nullable String mmproj;
        private final @Nullable String mmprojDevice;
        private final List<RpcEndpoint> rpcServers;
        private final int ctxSize;
        private final int gpuLayers;
        private final int threads;
        private final int threadsBatch;
        private final int parallel;
        private final int batchSize;
        private final int ubatchSize;
        private final @Nullable CacheType cacheTypeK;
        private final @Nullable CacheType cacheTypeV;
        private final boolean jinja;
        private final @Nullable Map<String, String> chatTemplateKwargs;
        private final boolean embedding;
        private final boolean reranking;
        private final @Nullable String ttsModel;
        private final @Nullable String ttsMmproj;
        private final @Nullable String ttsLang;
        private final @Nullable String ttsVoice;

        private Options(
                String host,
                int port,
                String modelPath,
                @Nullable String modelId,
                @Nullable String apiKey,
                @Nullable String corsOrigins,
                @Nullable String mmproj,
                @Nullable String mmprojDevice,
                Collection<RpcEndpoint> rpcServers,
                int ctxSize,
                int gpuLayers,
                int threads,
                int threadsBatch,
                int parallel,
                int batchSize,
                int ubatchSize,
                @Nullable CacheType cacheTypeK,
                @Nullable CacheType cacheTypeV,
                boolean jinja,
                @Nullable Map<String, String> chatTemplateKwargs,
                boolean embedding,
                boolean reranking,
                @Nullable String ttsModel,
                @Nullable String ttsMmproj,
                @Nullable String ttsLang,
                @Nullable String ttsVoice) {
            this.host = host;
            this.port = port;
            this.modelPath = modelPath;
            this.modelId = modelId;
            this.apiKey = apiKey;
            this.corsOrigins = corsOrigins;
            this.mmproj = mmproj;
            this.mmprojDevice = mmprojDevice;
            this.rpcServers = Collections.unmodifiableList(new ArrayList<>(rpcServers));
            this.ctxSize = ctxSize;
            this.gpuLayers = gpuLayers;
            this.threads = threads;
            this.threadsBatch = threadsBatch;
            this.parallel = parallel;
            this.batchSize = batchSize;
            this.ubatchSize = ubatchSize;
            this.cacheTypeK = cacheTypeK;
            this.cacheTypeV = cacheTypeV;
            this.jinja = jinja;
            this.chatTemplateKwargs = chatTemplateKwargs;
            this.embedding = embedding;
            this.reranking = reranking;
            this.ttsModel = ttsModel;
            this.ttsMmproj = ttsMmproj;
            this.ttsLang = ttsLang;
            this.ttsVoice = ttsVoice;
        }

        /**
         * The text GGUF of the speech model, which the launcher loads next to the model to serve
         * the speech routes.
         *
         * @return the path, or {@code null} when no speech model was named
         */
        public @Nullable String getTtsModel() {
            return ttsModel;
        }

        /**
         * The projector GGUF of the speech model.
         *
         * @return the path, or {@code null} when no speech model was named
         */
        public @Nullable String getTtsMmproj() {
            return ttsMmproj;
        }

        /**
         * The language of a speech request that names none.
         *
         * @return the language code, or {@code null} for the speech model's own default
         */
        public @Nullable String getTtsLang() {
            return ttsLang;
        }

        /**
         * The voice of a speech request that names none.
         *
         * @return the voice name, or {@code null} for the speech model's own default
         */
        public @Nullable String getTtsVoice() {
            return ttsVoice;
        }

        /**
         * The interface to bind.
         *
         * @return the bind host
         */
        public String getHost() {
            return host;
        }

        /**
         * The TCP port to listen on.
         *
         * @return the port
         */
        public int getPort() {
            return port;
        }

        /**
         * The path to the GGUF model file to load.
         *
         * @return the model path
         */
        public String getModelPath() {
            return modelPath;
        }

        /**
         * The advertised model id, resolved from {@code --model-id} or derived from the model file name
         * (commas replaced by {@code _}, surrounding whitespace removed: the form llama.cpp's alias keeps).
         *
         * @return the model id reported by {@code GET /v1/models}
         */
        public String getModelId() {
            if (modelId != null) {
                return modelId;
            }
            final Path name = Paths.get(modelPath).getFileName();
            // the form llama.cpp's --alias keeps (no comma, stripped), so the advertised id and the
            // name in the answers agree
            final String derived =
                    name != null ? name.toString().replace(',', '_').trim() : "";
            return derived.isEmpty() ? OpenAiServerConfig.DEFAULT_MODEL_ID : derived;
        }

        /**
         * The optional bearer API key.
         *
         * @return the API key, or {@code null} when authentication is disabled
         */
        public @Nullable String getApiKey() {
            return apiKey;
        }

        /**
         * The origins browser pages may call the server from ({@code --cors-origins}).
         *
         * @return the value, or {@code null} for the server's default ({@code "*"})
         */
        public @Nullable String getCorsOrigins() {
            return corsOrigins;
        }

        /**
         * The optional multimodal projector path for vision models.
         *
         * @return the mmproj path, or {@code null} when no vision projector is configured
         */
        public @Nullable String getMmproj() {
            return mmproj;
        }

        /**
         * The device the multimodal projector should run on. Independent of the main model's
         * placement; the literal {@code "none"} keeps the projector on the CPU.
         *
         * @return the projector device name, or {@code null} to let llama.cpp choose
         */
        public @Nullable String getMmprojDevice() {
            return mmprojDevice;
        }

        /**
         * The llama.cpp RPC servers the model offloads layers to, from {@code --rpc}.
         *
         * @return the servers in command-line order; empty when {@code --rpc} was not given
         */
        public List<RpcEndpoint> getRpcServers() {
            return rpcServers;
        }

        /**
         * The context window size, or {@code 0} for the llama.cpp default.
         *
         * @return the context size
         */
        public int getCtxSize() {
            return ctxSize;
        }

        /**
         * The number of layers to offload to the GPU ({@code 0} = CPU-only).
         *
         * @return the GPU layer count
         */
        public int getGpuLayers() {
            return gpuLayers;
        }

        /**
         * The inference thread count, or {@code 0} for the llama.cpp default.
         *
         * @return the thread count
         */
        public int getThreads() {
            return threads;
        }

        /**
         * The number of parallel inference slots, or {@code 0} for the llama.cpp default.
         *
         * @return the parallel slot count
         */
        public int getParallel() {
            return parallel;
        }

        /**
         * The batch/prompt-processing thread count, or {@code 0} for the llama.cpp default (same as
         * {@link #getThreads()}).
         *
         * @return the batch thread count
         */
        public int getThreadsBatch() {
            return threadsBatch;
        }

        /**
         * The logical (prompt) batch size, or {@code 0} for the llama.cpp default.
         *
         * @return the batch size
         */
        public int getBatchSize() {
            return batchSize;
        }

        /**
         * The physical (micro) batch size, or {@code 0} for the llama.cpp default.
         *
         * @return the micro-batch size
         */
        public int getUbatchSize() {
            return ubatchSize;
        }

        /**
         * The KV cache K quantization type, or {@code null} for the llama.cpp default.
         *
         * @return the K cache type, or {@code null} when unset
         */
        public @Nullable CacheType getCacheTypeK() {
            return cacheTypeK;
        }

        /**
         * The KV cache V quantization type, or {@code null} for the llama.cpp default.
         *
         * @return the V cache type, or {@code null} when unset
         */
        public @Nullable CacheType getCacheTypeV() {
            return cacheTypeV;
        }

        /**
         * Whether the model's Jinja chat template is enabled.
         *
         * @return {@code true} if {@code --jinja} was requested
         */
        public boolean isJinja() {
            return jinja;
        }

        /**
         * The parsed {@code --chat-template-kwargs} as a raw-per-value map (see
         * {@link ModelParameters#setChatTemplateKwargs(Map)}), or {@code null} when unset. The map is
         * unmodifiable.
         *
         * @return the chat-template variables, or {@code null} when unset
         */
        public @Nullable Map<String, String> getChatTemplateKwargs() {
            return chatTemplateKwargs;
        }

        /**
         * Whether to load the model in embedding mode.
         *
         * @return {@code true} if embedding mode is requested
         */
        public boolean isEmbedding() {
            return embedding;
        }

        /**
         * Whether to load the model in reranking mode.
         *
         * @return {@code true} if reranking mode is requested
         */
        public boolean isReranking() {
            return reranking;
        }

        /**
         * Build the {@link ModelParameters} for loading the model described by these options.
         *
         * @return the model parameters
         */
        public ModelParameters toModelParameters() {
            final ModelParameters params =
                    new ModelParameters().setModel(modelPath).setGpuLayers(gpuLayers);
            // The answers name the model as llama.cpp knows it, so this keeps them equal to
            // /v1/models -- and it is set from getModelId() rather than from `modelId`, so the
            // DEFAULT carries the same promise as the flag. It used to run only when --model-id was
            // given, and without the flag the two surfaces then disagreed: /v1/models reported the
            // file name (getModelId()) while every answer reported the full model path, because
            // upstream's fallback chain for the model name is alias -> common_params_model::get_name()
            // -> file name, and get_name() returns the PATH for a local file, so the file-name branch
            // upstream's own comment describes is unreachable. Measured at b11639.
            params.setAlias(getModelId());
            if (mmprojDevice != null) {
                params.setMmprojDevice(mmprojDevice);
            }
            if (!rpcServers.isEmpty()) {
                params.setRpcServers(rpcServers.toArray(new RpcEndpoint[0]));
            }
            if (mmproj != null) {
                params.setMmproj(mmproj);
            }
            if (ctxSize > 0) {
                params.setCtxSize(ctxSize);
            }
            if (threads > 0) {
                params.setThreads(threads);
            }
            if (threadsBatch > 0) {
                params.setThreadsBatch(threadsBatch);
            }
            if (parallel > 0) {
                params.setParallel(parallel);
            }
            if (batchSize > 0) {
                params.setBatchSize(batchSize);
            }
            if (ubatchSize > 0) {
                params.setUbatchSize(ubatchSize);
            }
            if (cacheTypeK != null) {
                params.setCacheTypeK(cacheTypeK);
            }
            if (cacheTypeV != null) {
                params.setCacheTypeV(cacheTypeV);
            }
            if (jinja) {
                params.enableJinja();
            }
            if (chatTemplateKwargs != null) {
                params.setChatTemplateKwargs(chatTemplateKwargs);
            }
            if (embedding) {
                params.enableEmbedding();
            }
            if (reranking) {
                params.enableReranking();
            }
            return params;
        }

        /**
         * Build the {@link OpenAiServerConfig} describing the server side of these options. When a
         * context size is given, the advertised input/output token budgets are derived from it (per slot
         * when {@code --parallel} is greater than one).
         *
         * @return the server configuration
         */
        public OpenAiServerConfig toServerConfig() {
            return toServerConfig(mmproj != null, "");
        }

        /**
         * Build the server configuration with a capability value obtained from the loaded model.
         * This overload lets the standalone launcher avoid advertising vision merely because an
         * {@code --mmproj} path was supplied.
         *
         * @param supportsVision whether the loaded model reports usable vision input
         * @return the server configuration
         */
        public OpenAiServerConfig toServerConfig(boolean supportsVision) {
            return toServerConfig(supportsVision, "");
        }

        /**
         * Build the server configuration with capability + metadata values obtained from the loaded
         * model. This overload lets the standalone launcher advertise the model's quantization file
         * type in {@code /v1/models} alongside the vision capability.
         *
         * @param supportsVision whether the loaded model reports usable vision input
         * @param modelFtype the model's file-type (quantization) label, or {@code ""} if unknown
         * @return the server configuration
         */
        public OpenAiServerConfig toServerConfig(boolean supportsVision, String modelFtype) {
            return toServerConfig(supportsVision, modelFtype, 0);
        }

        /**
         * Build the server configuration with the context window a slot of the loaded model really
         * has. Without it the advertised window comes from {@code -c} or, without {@code -c}, from the
         * fixed defaults (8192 + 2048), whatever the model loaded with: measured at b11639, a model
         * whose slots hold 2048 tokens was advertised with 10240 in {@code /props} and
         * {@code /api/show}, and a client sizing its prompt from that sends up to five times too much.
         *
         * @param supportsVision whether the loaded model reports usable vision input
         * @param modelFtype the model's file-type (quantization) label, or {@code ""} if unknown
         * @param slotContextSize the context size of one slot of the loaded model ({@code n_ctx} of
         *     its slot metrics), or {@code 0} if unknown
         * @return the server configuration
         */
        public OpenAiServerConfig toServerConfig(boolean supportsVision, String modelFtype, int slotContextSize) {
            return toServerConfig(supportsVision, modelFtype, slotContextSize, 0);
        }

        /**
         * Build the server configuration with the context window and the slot count the loaded model
         * really has. The slot count is advertised in {@code GET /props} ({@code total_slots}, upstream's
         * {@code n_parallel}); without it {@code --parallel} decides, and without that {@code 1}.
         *
         * @param supportsVision whether the loaded model reports usable vision input
         * @param modelFtype the model's file-type (quantization) label, or {@code ""} if unknown
         * @param slotContextSize the context size of one slot of the loaded model ({@code n_ctx} of
         *     its slot metrics), or {@code 0} if unknown
         * @param totalSlots the number of slots of the loaded model, or {@code 0} if unknown
         * @return the server configuration
         */
        public OpenAiServerConfig toServerConfig(
                boolean supportsVision, String modelFtype, int slotContextSize, int totalSlots) {
            return toServerConfig(supportsVision, false, modelFtype, slotContextSize, totalSlots);
        }

        /**
         * {@link #toServerConfig(boolean, String, int, int)} with the loaded model's video input,
         * advertised as {@code modalities.video} of {@code GET /props}.
         *
         * @param supportsVision whether the loaded model reports usable vision input
         * @param supportsVideo whether the loaded model reports video input
         * @param modelFtype the model's file-type (quantization) label, or {@code ""} if unknown
         * @param slotContextSize the context size of one slot of the loaded model, or {@code 0} if unknown
         * @param totalSlots the number of slots of the loaded model, or {@code 0} if unknown
         * @return the server configuration
         */
        public OpenAiServerConfig toServerConfig(
                boolean supportsVision, boolean supportsVideo, String modelFtype, int slotContextSize, int totalSlots) {
            final OpenAiServerConfig.Builder builder = OpenAiServerConfig.builder()
                    .host(host)
                    .port(port)
                    .modelId(getModelId())
                    .supportsVision(supportsVision)
                    .supportsVideo(supportsVideo)
                    .modelFtype(modelFtype)
                    .totalSlots(totalSlots > 0 ? totalSlots : Math.max(1, parallel));
            if (apiKey != null) {
                builder.apiKey(apiKey);
            }
            if (corsOrigins != null) {
                builder.corsAllowOrigin(corsOrigins);
            }
            if (ttsLang != null) {
                builder.speechLanguage(ttsLang);
            }
            if (ttsVoice != null) {
                builder.speechVoice(ttsVoice);
            }
            final int slotCtx;
            if (slotContextSize > 0) {
                slotCtx = slotContextSize;
            } else if (ctxSize > 0) {
                // An explicit --parallel N splits the context: llama.cpp unifies the KV cache only when
                // the slot count is "auto", so each request gets n_ctx / N (what upstream's /props reports).
                slotCtx = parallel > 1 ? Math.max(1, ctxSize / parallel) : ctxSize;
            } else {
                slotCtx = 0;
            }
            if (slotCtx > 0) {
                final int maxOutputTokens =
                        Math.min(OpenAiServerConfig.DEFAULT_MAX_OUTPUT_TOKENS, Math.max(1, slotCtx / 2));
                builder.maxOutputTokens(maxOutputTokens);
                // The rest of the window, not ctx minus the output default: below twice that default
                // the output budget is ctx/2, and the subtraction of the default left 1 input token.
                builder.maxInputTokens(Math.max(1, slotCtx - maxOutputTokens));
            }
            return builder.build();
        }
    }
}
