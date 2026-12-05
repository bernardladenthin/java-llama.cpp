// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;
import net.ladenthin.llama.exception.InvalidRequestException;
import net.ladenthin.llama.parameters.ModelParameters;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * A slot file name crosses to C as a NUL-terminated string, so a name with a NUL character in it
 * reached the server cut at that character: {@code saveSlot(0, "slot\0.bin")} wrote the file
 * {@code slot}, another file than the one asked for. Such a name is refused before it crosses.
 */
class SlotFileNameIntegrationTest {

    @Test
    void aSlotFileNameWithANulCharacterIsRefusedAndNoOtherFileIsWritten(@TempDir Path slotDir) throws IOException {
        Assumptions.assumeTrue(new File(TestConstants.DRAFT_MODEL_PATH).exists(), "Draft model not found");
        ModelParameters parameters = new ModelParameters()
                .setModel(TestConstants.DRAFT_MODEL_PATH)
                .setCtxSize(128)
                .setGpuLayers(Integer.getInteger(TestConstants.PROP_TEST_NGL, TestConstants.DEFAULT_TEST_NGL))
                .setFit(false)
                .setSlotSavePath(slotDir.toString());
        try (LlamaModel model = new LlamaModel(parameters)) {
            model.saveSlot(0, "slot");
            InvalidRequestException save =
                    assertThrows(InvalidRequestException.class, () -> model.saveSlot(0, "other\u0000.bin"));
            assertTrue(save.getMessage().contains("NUL"), save.getMessage());
            assertThrows(InvalidRequestException.class, () -> model.restoreSlot(0, "slot\u0000.bin"));
            assertEquals(java.util.Collections.singletonList("slot"), namesIn(slotDir));
        }
    }

    private static List<String> namesIn(Path dir) throws IOException {
        List<String> names = new ArrayList<>();
        try (Stream<Path> files = Files.list(dir)) {
            files.forEach(f -> names.add(f.getFileName().toString()));
        }
        return names;
    }
}
