// @formatter:off
/*
 * Copyright 2026 Bernard Ladenthin bernard.ladenthin@gmail.com
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *    http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
// @formatter:on
package net.ladenthin.llama;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.containsString;
import static org.hamcrest.Matchers.greaterThan;
import static org.hamcrest.Matchers.is;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.concurrent.TimeUnit;
import net.ladenthin.llama.exception.InvalidRequestException;
import net.ladenthin.llama.parameters.ChatRequest;
import net.ladenthin.llama.parameters.ModelParameters;
import net.ladenthin.llama.value.ChatMessage;
import net.ladenthin.llama.value.ContentPart;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.api.io.TempDir;

/**
 * {@code file://} media URLs below {@link ModelParameters#setMediaPath(String)} (upstream {@code --media-path}):
 * {@link ContentPart#imageUrl(String)} and {@link ContentPart#videoUrl(String)} promised them, and Java had no way to
 * set the directory (TODO AB3). CI's vision pair (SmolVLM-500M); self-skips without it.
 */
public class MediaPathIntegrationTest {

    @TempDir
    Path mediaDir;

    private static long promptTokens(LlamaModel model, ContentPart image) {
        ChatMessage message = ChatMessage.userMultimodal(ContentPart.text("What is this?"), image);
        return model.chat(ChatRequest.empty()
                        .appendMessage(message)
                        .withInferenceCustomizer(p -> p.withNPredict(1).withTemperature(0.0f)))
                .getUsage()
                .getPromptTokens();
    }

    @Timeout(value = 240_000, unit = TimeUnit.MILLISECONDS)
    @Test
    public void aFileUrlBelowTheMediaPathIsTheSamePictureAsTheFile() throws Exception {
        String modelPath = TestConstants.resolveModelProperty(
                TestConstants.PROP_VISION_MODEL_PATH, TestConstants.DEFAULT_VISION_MODEL_PATH);
        String mmprojPath = TestConstants.resolveModelProperty(
                TestConstants.PROP_VISION_MMPROJ_PATH, TestConstants.DEFAULT_VISION_MMPROJ_PATH);
        String imagePath = TestConstants.resolveModelProperty(
                TestConstants.PROP_VISION_IMAGE_PATH, TestConstants.DEFAULT_VISION_IMAGE_PATH);
        Assumptions.assumeTrue(new File(modelPath).exists(), "Vision model file missing: " + modelPath);
        Assumptions.assumeTrue(new File(mmprojPath).exists(), "Vision mmproj file missing: " + mmprojPath);
        Files.copy(Paths.get(imagePath), mediaDir.resolve("picture.jpg"));

        int gpuLayers = Integer.getInteger(TestConstants.PROP_TEST_NGL, TestConstants.DEFAULT_TEST_NGL);
        ModelParameters parameters = new ModelParameters()
                .setCtxSize(2048)
                .setModel(modelPath)
                .setMmproj(mmprojPath)
                .setGpuLayers(gpuLayers)
                .setFit(false)
                .setMediaPath(mediaDir.toString());
        if (gpuLayers == 0) {
            parameters.setDevices("none").setMmprojOffload(false);
        }
        try (LlamaModel model = new LlamaModel(parameters)) {
            long fromFile = promptTokens(model, ContentPart.imageFile(Paths.get(imagePath)));
            long fromUrl = promptTokens(model, ContentPart.imageUrl("file://picture.jpg"));
            assertThat("the picture's patches are in the prompt", fromFile, greaterThan(20L));
            assertThat(fromUrl, is(fromFile));
            // a name outside the directory, and a file that is not there, are the request's fault
            InvalidRequestException outside = assertThrows(
                    InvalidRequestException.class,
                    () -> promptTokens(model, ContentPart.imageUrl("file://../picture.jpg")));
            assertThat(outside.getMessage(), containsString("not allowed"));
            assertThrows(
                    InvalidRequestException.class,
                    () -> promptTokens(model, ContentPart.imageUrl("file://missing.jpg")));
        }
    }
}
