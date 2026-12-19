# llama-langchain4j

[LangChain4j](https://github.com/langchain4j/langchain4j) adapters backed by an **in-process**
[java-llama.cpp](https://github.com/bernardladenthin/java-llama.cpp) model over JNI — no HTTP server,
no separate process.

This is a **separate Maven artifact** on purpose: it depends on `langchain4j-core`, but the core
`net.ladenthin:llama` binding does **not** depend on langchain4j, so plain java-llama.cpp users never
pull langchain4j (or its Java 17 floor) transitively.

> **Already have an OpenAI-compatible setup?** java-llama.cpp also ships
> `net.ladenthin.llama.server.OpenAiCompatServer`, so you can point langchain4j's `langchain4j-open-ai`
> client at a running server with zero code from this module. Use *this* module when you want the
> in-process path (no HTTP hop, single process — e.g. desktop/Android/embedded).

## Adapters

| Class | langchain4j interface | java-llama.cpp call |
|-------|-----------------------|---------------------|
| `JllamaChatModel` | `ChatModel` | `LlamaModel.chat(...)` |
| `JllamaStreamingChatModel` | `StreamingChatModel` | `LlamaModel.streamChatCompletion(...)` (OAI chunk streaming: text, thinking, tool calls) |
| `JllamaEmbeddingModel` | `EmbeddingModel` | `LlamaModel.embed(Collection)`: one call per request, spread over the server's slots |
| `JllamaScoringModel` | `ScoringModel` (re-ranking) | `LlamaModel.handleRerank(...)` |

## Lifecycle: the model is *borrowed*

Every adapter takes a `LlamaModel` you already loaded and **keeps owning**. The adapter never loads
or closes the native model — you manage it (try-with-resources or explicit `close()`). One
`LlamaModel` can back several adapters at once.

```java
try (LlamaModel llama = new LlamaModel(new ModelParameters().setModel("models/qwen3-0.6b.gguf"))) {
    ChatModel chat = new JllamaChatModel(llama);

    String reply = chat.chat("Write a haiku about lazy senior devs.");
    System.out.println(reply);
}
```

Streaming:

```java
StreamingChatModel chat = new JllamaStreamingChatModel(llama);
chat.chat("Tell me a story.", new StreamingChatResponseHandler() {
    @Override public void onPartialResponse(String token) { System.out.print(token); }
    @Override public void onCompleteResponse(ChatResponse response) { /* done */ }
    @Override public void onError(Throwable error) { error.printStackTrace(); }
});
```

Embeddings (model loaded with `enableEmbedding()` and a pooling type other than `none`, which has a
vector per token) and re-ranking (`enableReranking()`) plug straight into langchain4j RAG:

```java
EmbeddingModel embeddings = new JllamaEmbeddingModel(embeddingLlama);
ScoringModel reranker     = new JllamaScoringModel(rerankLlama);
```

## Dependency

```xml
<dependency>
    <groupId>net.ladenthin</groupId>
    <artifactId>llama-langchain4j</artifactId>
    <version>6.0.0</version>
</dependency>
```

`langchain4j-core` is pulled transitively. You still supply a java-llama.cpp native library for your
platform: from 6.0.0 on, `net.ladenthin:llama` is the classes only, so add
`net.ladenthin:llama-platform` (`<type>pom</type>`, the CPU natives of every desktop) and/or the
natives jars you need next to this dependency (see the root README, "Choosing the natives jars"),
or put the library on `java.library.path`. Up to 5.1.0 the `net.ladenthin:llama` jar carried it.

## Building

This is a **reactor module** built, versioned and released together with the core (see the root
`pom.xml` `<modules>`). To build/test just this module locally, build it with its ancestors from the
repo root so the core is compiled/installed first:

```bash
# from the repo root: build the core (-am) and this module together
mvn -pl llama-langchain4j -am -DskipTests test

# or install the core first, then build here on its own
mvn -pl llama -am -DskipTests install
cd llama-langchain4j && mvn test
```

The model-backed integration tests self-skip unless you point them at a GGUF. Each adapter has
its own property so you can run them independently (a chat/instruct model, an embedding-mode model,
and a reranking-mode model respectively):

```bash
# chat + streaming (JllamaChatModelIntegrationTest)
mvn test -Dnet.ladenthin.llama.model.path=/abs/path/to/chat.gguf
# embeddings (JllamaEmbeddingModelIntegrationTest)
mvn test -Dnet.ladenthin.llama.langchain4j.embedding.model=/abs/path/to/embedding.gguf
# re-ranking / scoring (JllamaScoringModelIntegrationTest)
mvn test -Dnet.ladenthin.llama.langchain4j.rerank.model=/abs/path/to/reranker.gguf
# tool calling + JSON-schema structured output (JllamaToolCallingIntegrationTest;
# needs a tool-capable instruct model, e.g. Qwen2.5-Instruct)
mvn test -Dnet.ladenthin.llama.langchain4j.tool.model=/abs/path/to/instruct.gguf
```

In CI the `test-java-llama-langchain4j-integration` job fetches the four models of the project's
model list it needs (the reasoning chat model, nomic-embedding, jina-reranker and the tool model;
`fetch-models` with the features `reasoning embedding rerank tools`) and points the tests at the
Linux x86-64 natives artifact.

## Mapped features

- **Tool calling (blocking).** `ChatRequest.toolSpecifications()` and `toolChoice()` are forwarded to
  the native OAI tools path; a response with `tool_calls` comes back as
  `AiMessage.toolExecutionRequests()` with finish reason `TOOL_EXECUTION`. Assistant tool-call turns
  and `ToolExecutionResultMessage`s in the request history round-trip, so langchain4j `AiServices`
  agent loops work against `JllamaChatModel`. `ToolSpecification.parameters()` (the langchain4j
  `JsonSchemaElement` tree, including `$defs`/`$ref` recursion) is serialized to standard JSON Schema
  by this module.
- **`response_format` (JSON mode).** `ResponseFormat.JSON` maps to the native
  `response_format={"type":"json_object"}`; a `ResponseFormat` carrying a `JsonSchema` maps to the
  native `json_schema` grammar constraint (structured output). Works on both adapters, and both report
  `Capability.RESPONSE_FORMAT_JSON_SCHEMA`, so `AiServices` sends the schema of a structured output
  instead of describing it in the prompt only.
- **Tool results with media.** A `ToolExecutionResultMessage` whose contents are an image or several
  parts maps to a tool message with content parts (a single text stays the plain tool message).
- **Multimodal user input.** `ImageContent` (base64 or URL), `VideoContent` (base64 with its MIME type, or
  a URL; decoded by the machine's `ffmpeg`, see the core README) and `AudioContent` (inline wav/mp3) map to
  the OAI array-form `content` parts routed through the compiled-in mtmd pipeline — the model must be
  loaded with a matching `--mmproj` (see the core README's multimodal section). Unsupported media
  (URL-only audio, non-wav/mp3 audio, PDF) fails loud rather than being silently dropped.
- **Sampling parameters:** `temperature`, `topP`, `topK`, `maxOutputTokens`, `frequencyPenalty`,
  `presencePenalty`, `stopSequences`.

- **Streaming tool calls + thinking events.** `JllamaStreamingChatModel` streams over the
  native OpenAI chunk path: the arguments of a `delta.tool_calls` call surface as
  `onPartialToolCall` once the call has a name (arguments that arrived before it are reported then,
  so the partial calls add up to the complete arguments), every assembled call as
  `onCompleteToolCall` as soon as the next call starts or the stream ends, and the calls
  land on the final response as
  `AiMessage.toolExecutionRequests()` (finish reason `TOOL_EXECUTION`); reasoning deltas surface
  as `onPartialThinking` and as `AiMessage.thinking()`; both the blocking and the streamed
  final response carry the model's real finish reason and token usage. The partial events go to the
  overloads with a context, whose `streamingHandle().cancel()` stops the generation (the native task
  is cancelled, and the handler gets no further event, not even `onCompleteResponse`); an answer
  without text and without tool calls has the text `""` on both paths.
- **The `Flow.Publisher` form.** `JllamaStreamingChatModel.chat(ChatRequest)` returns a cold publisher:
  every subscriber starts a generation of its own on a daemon thread, gets the events
  (`PartialThinking`, `PartialResponse`, `PartialToolCall`, `CompleteToolCall`, `CompleteResponse`) as
  far as it requested them, and stops the generation with a cancel. langchain4j's
  `StreamingChatModelHelper.chatAsync(streamingModel, request)` subscribes to it and gives a
  `CompletableFuture<ChatResponse>`.
- **Thinking in the history.** An `AiMessage` with `thinking()` sends it back as
  `reasoning_content`, so a template that renders the thought of an earlier turn (Qwen3 after a
  tool call) renders the prompt the model saw.

## Not mapped yet

- **`modelName()`** is ignored since one model is bound per adapter.
- **`ChatModel.chatAsync` / `doChatAsync`** of the blocking `JllamaChatModel` keep langchain4j's
  default, which fails with `AsyncNotSupportedException`; for a future, use the streaming adapter with
  `StreamingChatModelHelper.chatAsync` (above).

Requires Java 17+ (langchain4j 1.x baseline). Built against `langchain4j-core` 1.24 (the
`langchain4j.version` of this module's pom).

## Logging

The core logs through SLF4J and ships `slf4j-simple` as its runtime binding; this module excludes
it, since a langchain4j application brings its own SLF4J binding (two on one classpath and SLF4J
picks one). Add a binding of your choice, or `slf4j-simple`, to see the library's log lines.
