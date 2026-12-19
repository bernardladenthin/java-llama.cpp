// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.langchain4j;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.contains;
import static org.hamcrest.Matchers.is;

import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.listener.EmbeddingModelListener;
import dev.langchain4j.model.embedding.listener.EmbeddingModelRequestContext;
import dev.langchain4j.model.embedding.listener.EmbeddingModelResponseContext;
import dev.langchain4j.model.embedding.request.EmbeddingInput;
import dev.langchain4j.model.embedding.request.EmbeddingRequest;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;

/**
 * The embedding adapter without a model. It made one native call per segment; it hands every request to
 * {@code LlamaModel.embed(Collection)} now, one batch the server spreads over its slots (TODO K11).
 */
class JllamaEmbeddingModelTest {

    /** The batches the fake embedder was called with. */
    private final List<List<String>> batches = new ArrayList<>();

    /** Embeds each text as its length and first character, so every input has a vector of its own. */
    private List<float[]> fake(List<String> texts) {
        batches.add(new ArrayList<>(texts));
        List<float[]> vectors = new ArrayList<>(texts.size());
        for (String text : texts) {
            vectors.add(new float[] {text.length(), text.isEmpty() ? 0 : text.charAt(0)});
        }
        return vectors;
    }

    private static final class Recorder implements EmbeddingModelListener {
        final List<String> events = new ArrayList<>();

        @Override
        public void onRequest(EmbeddingModelRequestContext context) {
            events.add("request:" + context.embeddingRequest().inputs().size());
        }

        @Override
        public void onResponse(EmbeddingModelResponseContext context) {
            events.add("response:" + context.embeddingResponse().embeddings().size());
        }
    }

    @Test
    void everyRequestIsOneBatchInTheOrderOfItsInputs() {
        EmbeddingModel model = new JllamaEmbeddingModel(this::fake);
        model.embedAll(List.of(TextSegment.from("ab"), TextSegment.from("xyz"), TextSegment.from("q")));
        model.embed("hello");
        model.embed(EmbeddingRequest.builder()
                .inputs(List.of(EmbeddingInput.from("a"), EmbeddingInput.from("bb")))
                .build());
        assertThat(model.embedAll(List.of()).content().size(), is(0));
        assertThat(batches, contains(List.of("ab", "xyz", "q"), List.of("hello"), List.of("a", "bb")));
    }

    @Test
    void everyPathReachesTheListenersAndKeepsTheOrderOfTheInputs() {
        Recorder recorder = new Recorder();
        EmbeddingModel model = new JllamaEmbeddingModel(this::fake).addListener(recorder);

        List<Embedding> all = model.embedAll(List.of(TextSegment.from("ab"), TextSegment.from("xyz")))
                .content();
        assertThat(all.size(), is(2));
        assertThat(all.get(0).vector()[0], is(2.0f));
        assertThat(all.get(1).vector()[1], is((float) 'x'));

        assertThat(model.embed("hello").content().vector()[0], is(5.0f));

        List<Embedding> requested = model.embed(EmbeddingRequest.builder()
                        .inputs(List.of(EmbeddingInput.from("a"), EmbeddingInput.from("bb"), EmbeddingInput.from("ccc")))
                        .build())
                .embeddings();
        assertThat(requested.get(2).vector()[0], is(3.0f));

        assertThat(
                recorder.events,
                contains("request:2", "response:2", "request:1", "response:1", "request:3", "response:3"));
    }
}
