// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.server;

import java.io.IOException;
import net.ladenthin.llama.callback.CancellationToken;

/**
 * Receiver for the individual {@code chat.completion.chunk} JSON strings produced while a streaming
 * chat completion runs.
 *
 * <p>Distinct from {@link java.util.function.Consumer} because writing a chunk to an HTTP response can
 * fail with {@link IOException} (for example when the client disconnects); a checked exception lets that
 * failure propagate so the in-flight generation can be cancelled.
 */
@FunctionalInterface
public interface ChunkSink {

    /**
     * Accept one streaming chunk's JSON text.
     *
     * @param chunkJson a single {@code chat.completion.chunk} object serialized as JSON
     * @throws IOException if the chunk cannot be delivered (e.g. the client closed the connection)
     */
    void accept(String chunkJson) throws IOException;

    /**
     * The token the receiver cancels once it can take no more chunks: the client of a stream went away,
     * which a server notices from a failed heartbeat while the generation has nothing to write yet (a
     * request queued for a slot, a long prompt being evaluated). A backend that can end its generation
     * from another thread ends it on a cancel, as {@link LlamaModelBackend} does; the default is a token
     * nobody cancels.
     *
     * @return the token, the same one on every call of a receiver that cancels
     */
    default CancellationToken cancellation() {
        return new CancellationToken();
    }
}
