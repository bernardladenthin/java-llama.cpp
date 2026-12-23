// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.args;

/**
 * Boolean CLI flags for {@link net.ladenthin.llama.parameters.ModelParameters}.
 *
 * <p>Each constant maps to a single CLI argument that takes no value — its presence
 * alone enables the behaviour. Pass to
 * {@link net.ladenthin.llama.parameters.ModelParameters#setFlag(ModelFlag)} /
 * {@link net.ladenthin.llama.parameters.ModelParameters#clearFlag(ModelFlag)} for programmatic control,
 * or use the named convenience methods (e.g. {@link net.ladenthin.llama.parameters.ModelParameters#enableSwaFull()}).
 *
 * <p><strong>A constant is only listed here while llama.cpp's server argument parser still registers
 * it.</strong> That parser treats an unknown option as a hard error, not a warning, so a stale
 * constant does not merely have no effect — every {@code setFlag} caller gets
 * {@code "Failed to parse model parameters"} instead of a loaded model. Four constants have been
 * dropped for that reason and must not be reintroduced:</p>
 *
 * <ul>
 *   <li>{@code --flash-attn} — looks like a flag and was modelled as one, but llama.cpp has required
 *       a mandatory {@code on|off|auto} value since b10273, so emitting the key alone makes the
 *       parser consume the next argv token. Use
 *       {@link net.ladenthin.llama.parameters.ModelParameters#setFlashAttn(net.ladenthin.llama.args.FlashAttn)}.</li>
 *   <li>{@code --mlock} and {@code --no-mmap} — deprecated at b10092 and <em>deleted</em> at b10878.
 *       Use {@link net.ladenthin.llama.parameters.ModelParameters#setLoadMode(LoadMode)}
 *       ({@link LoadMode#MLOCK} / {@link LoadMode#NONE} are upstream's own replacements).</li>
 *   <li>{@code --dump-kv-cache} — removed upstream with no replacement.</li>
 * </ul>
 *
 * <p>The rule is enforced, not just documented: {@code src/test/cpp/test_model_flags.cpp} feeds every
 * name declared here and in {@link ModelOption} to the real
 * {@code common_params_parser_init(params, LLAMA_EXAMPLE_SERVER)} option table, so adding an
 * unaccepted one reds the {@code C++ Tests} job on every platform. Which table a name has to appear
 * in is stated by its own {@link CliContract} rather than by a list living inside that test, so the
 * exemption for {@code --vocab-only} — a project pseudo-flag stripped from argv before the parse —
 * cannot go stale.</p>
 */
public enum ModelFlag {

    /** Stop generating at the end of the context instead of dropping the oldest tokens to make room. */
    NO_CONTEXT_SHIFT("--no-context-shift"),

    /**
     * Drop the oldest tokens when the context is full and keep generating, instead of stopping
     * (upstream's default is off).
     */
    CONTEXT_SHIFT("--context-shift"),

    /** Keep the full-size sliding-window-attention (SWA) KV cache, enabling cross-request
     *  prompt-prefix reuse (pairs with --cache-reuse) at ~2x the SWA-layer KV RAM. Default off.
     *  Env: LLAMA_ARG_SWA_FULL. */
    SWA_FULL("--swa-full"),

    /** Disable internal libllama performance timings. */
    NO_PERF("--no-perf"),

    /** Process escape sequences (e.g. {@code \\n}, {@code \\t}). */
    ESCAPE("--escape"),

    /** Do not process escape sequences. */
    NO_ESCAPE("--no-escape"),

    /** Enable special tokens in output. */
    SPECIAL("--special"),

    /** Skip the empty decode llama.cpp runs right after loading: a faster start, a slower first request. */
    NO_WARMUP("--no-warmup"),

    /** Use Suffix/Prefix/Middle infill pattern instead of Prefix/Suffix/Middle. */
    SPM_INFILL("--spm-infill"),

    /** Ignore end-of-stream token and continue generating. */
    IGNORE_EOS("--ignore-eos"),

    /** Disable KV offload. */
    NO_KV_OFFLOAD("--no-kv-offload"),

    /** Enable continuous (dynamic) batching. */
    CONT_BATCHING("--cont-batching"),

    /** Disable continuous batching. */
    NO_CONT_BATCHING("--no-cont-batching"),

    /** Check every tensor while loading and refuse a model whose data holds NaN or infinite values. */
    CHECK_TENSORS("--check-tensors"),

    /** Serve embeddings rather than text; meant for models trained to produce them. */
    EMBEDDING("--embedding"),

    /** Serve relevance scores for query/document pairs; needs a reranker model. */
    RERANKING("--reranking"),

    /** Load the LoRA adapters at scale 0, so that each takes effect only once a scale is set for it. */
    LORA_INIT_WITHOUT_APPLY("--lora-init-without-apply"),

    /** Disable logging. */
    LOG_DISABLE("--log-disable"),

    /** Log every message, whatever its level. */
    VERBOSE("--verbose"),

    /** Start every log line with its level. */
    LOG_PREFIX("--log-prefix"),

    /** Start every log line with a timestamp. */
    LOG_TIMESTAMPS("--log-timestamps"),

    /** Write log lines without the level prefix. */
    NO_LOG_PREFIX("--no-log-prefix"),

    /** Write log lines without a timestamp. */
    NO_LOG_TIMESTAMPS("--no-log-timestamps"),

    /** Enable Jinja templating for chat templates. */
    JINJA("--jinja"),

    /** Keep the reasoning of every assistant message in the rendered history (templates that support it). */
    REASONING_PRESERVE("--reasoning-preserve"),

    /** Drop the reasoning of the assistant messages before the last from the rendered history. */
    NO_REASONING_PRESERVE("--no-reasoning-preserve"),

    /** Parse a chat answer as pure content, reasoning and tool calls included, whatever the template. */
    SKIP_CHAT_PARSING("--skip-chat-parsing"),

    /** Treat a last assistant message as a full message instead of the start of the answer. */
    NO_PREFILL_ASSISTANT("--no-prefill-assistant"),

    /** Tokenize special tokens in a chat's user input as plain text (llama.cpp b13229; needs Jinja templates). */
    NO_CHAT_INPUT_SPECIAL("--no-chat-input-special"),

    /** Only load the vocabulary for tokenization; no weights are loaded. */
    VOCAB_ONLY("--vocab-only", CliContract.PROJECT_PSEUDO),

    /** Enable a single unified KV buffer shared across all sequences. */
    KV_UNIFIED("--kv-unified"),

    /** Disable the unified KV buffer. */
    NO_KV_UNIFIED("--no-kv-unified"),

    /** Pause the newest request when the unified KV cache is full and recompute it later (llama.cpp b13482). */
    KV_UNIFIED_PREEMPT("--kv-unified-preempt"),

    /** Fail the request instead when the unified KV cache is full. */
    NO_KV_UNIFIED_PREEMPT("--no-kv-unified-preempt"),

    /** Enable saving and clearing idle slots when a new task starts. */
    CLEAR_IDLE("--cache-idle-slots"),

    /** Disable saving and clearing idle slots. */
    NO_CLEAR_IDLE("--no-cache-idle-slots"),

    /** Automatically detect and load the mmproj vision projection model. */
    MMPROJ_AUTO("--mmproj-auto"),

    /** Disable automatic multimodal-projector detection. */
    NO_MMPROJ_AUTO("--no-mmproj-auto"),

    /** Offload the mmproj vision projection model to the GPU. */
    MMPROJ_OFFLOAD("--mmproj-offload"),

    /** Keep the multimodal projector on the CPU. */
    NO_MMPROJ_OFFLOAD("--no-mmproj-offload"),

    /** Allow http(s) media URLs that point at a local or private address (llama.cpp b12387). */
    MEDIA_ALLOW_PRIVATE_URLS("--media-allow-private-urls"),

    /**
     * Offer the server's built-in tools, MCP servers and MCP proxy on an address that is not
     * loopback without an API key (llama.cpp b12387).
     */
    ALLOW_UNAUTHENTICATED_TOOLS("--allow-unauthenticated-tools"),

    /**
     * Agent mode in the WebUI with nothing enabled on the server (llama.cpp b12724). Since b13110 the
     * option is accepted and has no effect: every chat offers the tools that run in the browser, and
     * {@code GET /props} has no {@code ui_agent} any more.
     */
    UI_AGENT("--ui-agent"),

    /**
     * Run fully offline — never make an outbound network request to download a model. Useful for
     * air-gapped or pre-staged-model deployments where any outbound call is itself a failure mode.
     *
     * <p>Maps to the upstream {@code --offline} flag ({@code common_params::offline}), which the
     * model-download pipeline honors by skipping all download tasks: a model already present on
     * disk (or in the Hugging Face cache) loads normally, while a missing one fails instead of
     * being fetched. When a local model path is configured via
     * {@link net.ladenthin.llama.parameters.ModelParameters#setModel(String)} and that file does
     * not exist, the loader reports a typed
     * {@link net.ladenthin.llama.exception.ModelUnavailableException} so callers can distinguish an
     * air-gapped miss from a genuine misconfiguration.</p>
     */
    OFFLINE("--offline"),

    /**
     * Enable the Prometheus-compatible {@code GET /metrics} endpoint of the HTTP frontend (off by default
     * upstream). Read from the model's parameters in {@code NativeServer} attach mode, since the routes
     * are the model's own.
     */
    METRICS("--metrics"),

    /** Allow changing global properties via {@code POST /props} (off by default upstream; {@code GET} is always on). */
    PROPS("--props"),

    /** Expose the slots monitoring endpoint {@code GET /slots} (upstream's default). */
    SLOTS("--slots"),

    /** Hide the slots monitoring endpoint {@code GET /slots}. */
    NO_SLOTS("--no-slots"),

    /** Sample the speculative draft on the backend (llama.cpp b9261, upstream's default). */
    SPEC_DRAFT_BACKEND_SAMPLING("--spec-draft-backend-sampling"),

    /** Sample the speculative draft on the CPU instead of the backend. */
    NO_SPEC_DRAFT_BACKEND_SAMPLING("--no-spec-draft-backend-sampling"),

    /** Keep every Mixture-of-Experts weight of the model in host memory. */
    CPU_MOE("--cpu-moe"),

    /** Choose the MoE cache arguments not given from the free memory (llama.cpp b13435). */
    MOE_CACHE_FIT("--moe-cache-fit"),

    /** Keep every Mixture-of-Experts weight of the draft model in host memory. */
    SPEC_DRAFT_CPU_MOE("--spec-draft-cpu-moe"),

    /** Bypass the host buffer, so extra buffer types (repacked weights) can be used with a GPU. */
    NO_HOST("--no-host"),

    /** Repack the weights for the CPU's kernels (upstream's default). */
    REPACK("--repack"),

    /** Keep the weights as they are in the file. */
    NO_REPACK("--no-repack"),

    /** Offload host tensor operations to the device (upstream's default). */
    OP_OFFLOAD("--op-offload"),

    /** Run host tensor operations on the host. */
    NO_OP_OFFLOAD("--no-op-offload"),

    /** Sample on the backend by default (experimental upstream; a request's {@code backend_sampling} overrides it). */
    BACKEND_SAMPLING("--backend-sampling");

    private final String cliFlag;
    private final CliContract contract;

    ModelFlag(String cliFlag) {
        this(cliFlag, CliContract.SERVER_PARSER);
    }

    ModelFlag(String cliFlag, CliContract contract) {
        this.cliFlag = cliFlag;
        this.contract = contract;
    }

    /**
     * Returns the CLI argument string for this flag (e.g. {@code "--flash-attn"}).
     *
     * @return the CLI flag string
     */
    public String getCliFlag() {
        return cliFlag;
    }

    /**
     * Returns the contract this flag is required to satisfy.
     *
     * @return the contract kind
     */
    public CliContract getContract() {
        return contract;
    }
}
