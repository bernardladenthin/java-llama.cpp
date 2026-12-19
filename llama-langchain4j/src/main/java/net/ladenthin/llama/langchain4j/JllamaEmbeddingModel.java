// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.langchain4j;

import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.request.EmbeddingInput;
import dev.langchain4j.model.embedding.request.EmbeddingRequest;
import dev.langchain4j.model.embedding.response.EmbeddingResponse;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.function.Function;
import net.ladenthin.llama.LlamaModel;

/**
 * langchain4j {@link EmbeddingModel} backed by an in-process java-llama.cpp model.
 *
 * <p>The backing {@link LlamaModel} must be loaded in embedding mode
 * ({@code ModelParameters.enableEmbedding()}) with a pooling type other than {@code none}: every request
 * is one call of {@link LlamaModel#embed(java.util.Collection)}, which the server spreads over its slots and
 * answers with one pooled vector per input. The model is <em>borrowed</em> (never closed here) — see
 * {@link JllamaChatModel}.
 */
public final class JllamaEmbeddingModel implements EmbeddingModel {

    private final Function<List<String>, List<float[]>> embedder;

    /**
     * Creates an embedding model over a borrowed {@link LlamaModel}.
     *
     * @param model the loaded embedding-mode model to drive; not closed by this adapter
     */
    public JllamaEmbeddingModel(LlamaModel model) {
        this(Objects.requireNonNull(model, "model")::embed);
    }

    /**
     * Creates an embedding model over any batch embedder, which the tests use without a model.
     *
     * @param embedder the vectors of several texts, one per text in their order
     */
    JllamaEmbeddingModel(Function<List<String>, List<float[]>> embedder) {
        this.embedder = Objects.requireNonNull(embedder, "embedder");
    }

    /**
     * Embeds the inputs of a request in one call. langchain4j routes {@code embed(String)},
     * {@code embed(TextSegment)} and {@code embedAll} here, through its listeners.
     *
     * @param request the inputs, text only
     * @return one embedding per input, in their order
     */
    @Override
    public EmbeddingResponse doEmbed(EmbeddingRequest request) {
        List<String> texts = new ArrayList<>(request.inputs().size());
        for (EmbeddingInput input : request.inputs()) {
            texts.add(input.text());
        }
        List<float[]> vectors = embedder.apply(texts);
        List<Embedding> embeddings = new ArrayList<>(vectors.size());
        for (float[] vector : vectors) {
            embeddings.add(Embedding.from(vector));
        }
        return EmbeddingResponse.builder().embeddings(embeddings).build();
    }
}
