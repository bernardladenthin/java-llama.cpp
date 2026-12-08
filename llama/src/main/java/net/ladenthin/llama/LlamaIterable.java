// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama;

import lombok.ToString;
import net.ladenthin.llama.parameters.InferenceParameters;
import net.ladenthin.llama.value.LlamaOutput;

/**
 * An {@link Iterable} wrapper around {@link LlamaIterator} returned by
 * {@link LlamaModel#generate(InferenceParameters)} and {@link LlamaModel#generateChat(InferenceParameters)}.
 *
 * <p>Implements {@link AutoCloseable} so that a try-with-resources block automatically cancels
 * any in-progress generation when the loop exits early (e.g. via {@code break}), preventing the
 * native task slot from leaking:
 *
 * <pre>{@code
 * try (LlamaIterable it = model.generate(params)) {
 *     for (LlamaOutput o : it) {
 *         if (done) break;   // close() cancels the native task automatically
 *     }
 * }
 * }</pre>
 *
 * <p>The generation starts when {@code generate} returns, not at the first {@link
 * java.util.Iterator#next()}: the model computes the tokens whether or not anyone reads them.
 * An iterable that is neither read to its end nor closed therefore keeps its slot generating until
 * the request's own stop condition (its token limit, a stop string, the end of the context) and
 * holds the slot meanwhile. A plain for-each loop without try-with-resources works as long as it
 * runs to the end; one that may exit early must close the iterable.
 */
@ToString
public final class LlamaIterable implements Iterable<LlamaOutput>, AutoCloseable {

    private final LlamaIterator iterator;

    LlamaIterable(LlamaIterator iterator) {
        this.iterator = iterator;
    }

    @Override
    public LlamaIterator iterator() {
        return iterator;
    }

    /**
     * Cancels any in-progress generation. Delegates to {@link LlamaIterator#close()}.
     * Safe to call multiple times.
     */
    @Override
    public void close() {
        iterator.close();
    }
}
