// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.greaterThan;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.File;
import java.io.IOException;
import net.ladenthin.llama.exception.InvalidRequestException;
import net.ladenthin.llama.parameters.ModelParameters;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

/**
 * {@link LlamaModel#handleTokenizeRequest(String)} takes the body of llama-server's
 * {@code POST /tokenize}; with {@code parse_special} false the text of a control token stays text,
 * which {@link LlamaModel#encode(String)} and {@link LlamaModel#handleTokenize(String, boolean, boolean)}
 * cannot do (TODO AB13). The draft model's tokenizer, loaded vocab-only.
 */
@ClaudeGenerated(
        purpose = "Guard that handleTokenizeRequest reads parse_special, add_special and with_pieces as "
                + "upstream's /tokenize does, so untrusted text can be tokenized without control tokens.")
class TokenizeRequestTest {

    private static final ObjectMapper JSON = new ObjectMapper();
    private static LlamaModel model;

    @BeforeAll
    static void load() {
        assumeTrue(new File(TestConstants.DRAFT_MODEL_PATH).exists(), "draft model missing");
        model = new LlamaModel(
                new ModelParameters().setModel(TestConstants.DRAFT_MODEL_PATH).setVocabOnly());
    }

    @AfterAll
    static void close() {
        if (model != null) {
            model.close();
        }
    }

    private static JsonNode tokens(String request) throws IOException {
        return JSON.readTree(model.handleTokenizeRequest(request)).path("tokens");
    }

    @Test
    void parseSpecialDecidesWhetherTheTextOfAControlTokenIsThatToken() throws IOException {
        // "<s>" is the vocabulary's BOS, a control token
        JsonNode parsed = tokens("{\"content\":\"<s>\"}");
        assertEquals(1, parsed.size(), parsed.toString());
        assertEquals(model.encode("<s>")[0], parsed.get(0).asInt());
        JsonNode plain = tokens("{\"content\":\"<s>\",\"parse_special\":false}");
        assertThat(plain.size(), greaterThan(1));
        for (JsonNode id : plain) {
            assertNotEquals(parsed.get(0).asInt(), id.asInt(), plain.toString());
        }
    }

    @Test
    void withPiecesAndAMixedContentArrayAreReadAsUpstreamReadsThem() throws IOException {
        JsonNode pieces = tokens("{\"content\":\"<s>\",\"with_pieces\":true}");
        assertEquals("<s>", pieces.get(0).path("piece").asText());
        JsonNode mixed = tokens("{\"content\":[\"<s>\",42]}");
        assertEquals(2, mixed.size(), mixed.toString());
        assertEquals(42, mixed.get(1).asInt());
        assertEquals(0, tokens("{}").size());
    }

    @Test
    void aRequestOfAnotherShapeIsTheCallersFault() {
        for (String bad : new String[] {"{", "[]", "{\"content\":7}", "{\"content\":[1.5]}"}) {
            assertThrows(InvalidRequestException.class, () -> model.handleTokenizeRequest(bad), bad);
        }
    }
}
