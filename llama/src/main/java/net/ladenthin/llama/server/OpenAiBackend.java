// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.server;

import com.fasterxml.jackson.databind.JsonNode;
import java.io.IOException;

/**
 * The inference engine seam behind {@link OpenAiCompatServer}.
 *
 * <p>Decoupling the HTTP layer from {@link net.ladenthin.llama.LlamaModel} lets the whole server —
 * routing, authentication, Server-Sent-Events framing, heartbeats — be exercised by tests with a fake
 * backend, with no native library and no model loaded. The production implementation is
 * {@link LlamaModelBackend}.
 *
 * <p>Every method receives the parsed OpenAI request object (already validated as a JSON object by the
 * handler) and returns the OpenAI-shaped response JSON, except {@link #stream} which delivers chunks
 * incrementally. The {@code GET /v1/models} response is built from configuration alone and so is not
 * part of this seam.
 *
 * <p><b>Errors.</b> An {@link IllegalArgumentException} or a
 * {@link net.ladenthin.llama.exception.InvalidRequestException} thrown by any method is answered as the
 * client's fault: {@code 400} with {@code "type":"invalid_request_error"}, or the same error object as
 * an SSE {@code data:} event once a stream has started. Every other exception is {@code 500}
 * ({@code "type":"server_error"}). The production backend lets the native layer's typed exception
 * through untouched; it is thrown exactly where llama.cpp's own server would answer {@code 400}, so
 * the two transports agree without matching on message text.
 *
 * <p>Public so that sibling modules can drive the real HTTP surface with a scripted backend — the
 * {@code llama-atmosphere-agent} wire-contract tests replay llama.cpp-shaped
 * {@code chat.completion.chunk} sequences through {@link OpenAiCompatServer} to prove an OpenAI client's
 * tool-calling loop end to end without a model.
 */
public interface OpenAiBackend {

    /**
     * Return llama.cpp server metrics, including per-slot cache counters.
     * Test backends may rely on the empty default.
     *
     * @return metrics JSON
     * @throws IOException if metrics cannot be read
     */
    default String metrics() throws IOException {
        return "{\"slots\":[]}";
    }

    /**
     * Run a non-streaming chat completion ({@code POST /v1/chat/completions}).
     *
     * @param request the parsed OpenAI {@code /v1/chat/completions} request
     * @return the complete OpenAI {@code chat.completion} response serialized as JSON
     * @throws IOException if generation fails in a way the caller should surface as a server error
     */
    String complete(JsonNode request) throws IOException;

    /**
     * Run a streaming chat completion, delivering each {@code chat.completion.chunk} to {@code sink}
     * in order. Implementations must not emit the terminating {@code [DONE]} marker; the caller adds it.
     *
     * @param request the parsed OpenAI {@code /v1/chat/completions} request
     * @param sink receiver for each streamed chunk's JSON
     * @throws IOException if a chunk cannot be delivered or generation fails
     */
    void stream(JsonNode request, ChunkSink sink) throws IOException;

    /**
     * Run a (non-streaming) text completion ({@code POST /v1/completions}). The request body is
     * forwarded verbatim to the native OpenAI-compatible completion handler.
     *
     * @param request the parsed OpenAI {@code /v1/completions} request (must contain {@code "prompt"})
     * @return the OpenAI {@code text_completion} response serialized as JSON
     * @throws IOException if generation fails in a way the caller should surface as a server error
     */
    String completions(JsonNode request) throws IOException;

    /**
     * Run a <em>streaming</em> text completion ({@code POST /v1/completions} with {@code stream:true}),
     * delivering each OpenAI {@code text_completion} chunk to {@code sink} in order. Implementations must
     * not emit the terminating {@code [DONE]} marker; the caller adds it. The default throws
     * {@link UnsupportedOperationException}, which the server answers {@code 501}; backends that support
     * streaming completions override it.
     *
     * @param request the parsed OpenAI {@code /v1/completions} request (must contain {@code "prompt"})
     * @param sink receiver for each streamed chunk's JSON
     * @throws IOException if a chunk cannot be delivered or generation fails
     */
    default void streamCompletions(JsonNode request, ChunkSink sink) throws IOException {
        throw new UnsupportedOperationException("streaming /v1/completions is not supported by this backend");
    }

    /**
     * Count the prompt tokens of a chat request without generating -- the prompt the chat template
     * renders from it, tokenized as a generation tokenizes it ({@code POST /v1/messages/count_tokens},
     * {@code /v1/responses/input_tokens} and {@code /v1/chat/completions/input_tokens}, each translated
     * to an OpenAI chat request first). The default throws {@link UnsupportedOperationException}, which
     * the server answers {@code 501}; backends that can count override it.
     *
     * @param request the OpenAI {@code /v1/chat/completions} request
     * @return the number of prompt tokens
     * @throws IOException if the count fails in a way the caller should surface as a server error
     */
    default int countTokens(JsonNode request) throws IOException {
        throw new UnsupportedOperationException("token counting is not supported by this backend");
    }

    /**
     * The placeholder a raw multimodal prompt puts where each image goes (llama.cpp's
     * {@code {"prompt_string": ..., "multimodal_data": [...]}} prompt object), which the server draws at
     * random per process. Asked only for a raw request that carries images. The default throws
     * {@link UnsupportedOperationException}, which the server answers {@code 501} with the exception's
     * message (upstream's answer for a capability the server lacks, in the route's error shape);
     * backends that take images override it.
     *
     * @return the media marker
     * @throws IOException if the marker cannot be read
     */
    default String mediaMarker() throws IOException {
        throw new UnsupportedOperationException("raw prompts with images are not supported by this backend");
    }

    /**
     * Transcribe an audio clip ({@code POST /v1/audio/transcriptions}, llama.cpp's route): the model's chat template
     * chooses the prompt (its ASR preset), and the answer is upstream's transcript object. The default throws
     * {@link UnsupportedOperationException}, which the server answers {@code 501}; backends whose model hears
     * override it.
     *
     * @param audio the clip's bytes, as the form's {@code file} part carried them
     * @param request the form's text fields as a JSON object of strings ({@code language}, {@code prompt},
     *     {@code response_format}, {@code temperature}, {@code max_tokens}, ...), as upstream passes them on
     * @return the transcript object serialized as JSON
     * @throws IOException if the transcription fails in a way the caller should surface as a server error
     */
    default String transcriptions(byte[] audio, JsonNode request) throws IOException {
        throw new UnsupportedOperationException("transcription is not supported by this backend");
    }

    /**
     * Transcribe an audio clip <em>streaming</em> ({@code POST /v1/audio/transcriptions} with {@code stream=true}),
     * delivering upstream's events to {@code sink} in order: {@code transcript.text.delta} events and, last,
     * {@code transcript.text.done}. Implementations must not emit the terminating {@code [DONE]} marker; the
     * caller adds it. The default throws {@link UnsupportedOperationException}, which the server answers
     * {@code 501}; backends whose model hears override it.
     *
     * @param audio the clip's bytes, as the form's {@code file} part carried them
     * @param request the form's text fields as a JSON object of strings, as for
     *     {@link #transcriptions(byte[], JsonNode)}
     * @param sink receiver for each event's JSON
     * @throws IOException if an event cannot be delivered or the transcription fails
     */
    default void streamTranscriptions(byte[] audio, JsonNode request, ChunkSink sink) throws IOException {
        throw new UnsupportedOperationException("transcription is not supported by this backend");
    }

    /**
     * Generate embeddings ({@code POST /v1/embeddings} and {@code POST /embedding}). Requires the model to have been loaded in
     * embedding mode; otherwise the native call fails and the caller surfaces a server error.
     *
     * @param request the parsed request; one that names its text {@code "input"} is answered in the OpenAI shape,
     *     one that names it {@code "content"}, as {@code /embedding} passes every request, in llama.cpp's
     * @return the embeddings response serialized as JSON
     * @throws IOException if generation fails in a way the caller should surface as a server error
     */
    String embeddings(JsonNode request) throws IOException;

    /**
     * Rerank documents against a query ({@code POST /v1/rerank}). Requires the model to have been loaded
     * in reranking mode; otherwise the native call fails and the caller surfaces a server error.
     *
     * @param request the parsed rerank request ({@code query} string + {@code documents} array, optional
     *                {@code top_n}; or TEI's {@code texts} array, optional {@code return_text})
     * @return the rerank response serialized as JSON ({@code results}/{@code data} of
     *         {@code {index, relevance_score}} plus {@code usage}; for a request with {@code texts} TEI's
     *         bare array of {@code {index, score}}, with {@code text} on {@code return_text})
     * @throws IOException if reranking fails in a way the caller should surface as a server error
     */
    String rerank(JsonNode request) throws IOException;

    /**
     * Run a (non-streaming) fill-in-the-middle completion ({@code POST /infill}). The request body is
     * forwarded verbatim to the native llama.cpp infill handler, which applies the model's FIM control
     * tokens server-side from GGUF metadata — so callers send raw {@code input_prefix} /
     * {@code input_suffix} (and optional {@code input_extra} / {@code prompt}). This is the endpoint
     * that drives local ghost-text autocomplete clients (llama.vscode, llama.vim, Twinny, Tabby,
     * Continue's {@code llama.cpp} provider).
     *
     * @param request the parsed llama.cpp {@code /infill} request (typically {@code input_prefix} +
     *                {@code input_suffix})
     * @return the infill response serialized as JSON (clients read the {@code "content"} field)
     * @throws IOException if generation fails in a way the caller should surface as a server error
     */
    String infill(JsonNode request) throws IOException;
}
