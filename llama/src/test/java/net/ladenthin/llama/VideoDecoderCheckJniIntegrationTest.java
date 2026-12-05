// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.TimeUnit;
import net.ladenthin.llama.callback.VideoDecoder;
import net.ladenthin.llama.callback.VideoStream;
import net.ladenthin.llama.exception.InvalidRequestException;
import net.ladenthin.llama.loader.LlamaSystemProperties;
import net.ladenthin.llama.parameters.InferenceParameters;
import net.ladenthin.llama.parameters.ModelParameters;
import net.ladenthin.llama.value.ChatMessage;
import net.ladenthin.llama.value.ContentPart;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

@ClaudeGenerated(
        purpose = "Pin that the JNI video bridge makes no JNI call while a Java exception is pending: a stream "
                + "whose getWidth() throws was asked its other four properties with the exception still pending, "
                + "which CheckJNI reports (and Android's CheckJNI aborts on). A child JVM runs with -Xcheck:jni and "
                + "the parent reads its warnings.")
public class VideoDecoderCheckJniIntegrationTest {

    /** HotSpot's CheckJNI warning for a JNI call made while an exception is pending. */
    private static final String PENDING_WARNING = "JNI call made with exception pending";

    private static String read(InputStream in) throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        byte[] buffer = new byte[8192];
        int n;
        while ((n = in.read(buffer)) > 0) {
            out.write(buffer, 0, n);
        }
        return new String(out.toByteArray(), StandardCharsets.UTF_8);
    }

    @Timeout(value = 600, unit = TimeUnit.SECONDS)
    @Test
    public void aStreamWhoseGetterThrowsIsAskedNothingElseWhileTheExceptionIsPending() throws Exception {
        String model = TestConstants.resolveModelProperty(
                TestConstants.PROP_VISION_MODEL_PATH, TestConstants.DEFAULT_VISION_MODEL_PATH);
        String mmproj = TestConstants.resolveModelProperty(
                TestConstants.PROP_VISION_MMPROJ_PATH, TestConstants.DEFAULT_VISION_MMPROJ_PATH);
        Assumptions.assumeTrue(new File(model).exists(), "Vision model file missing: " + model);
        Assumptions.assumeTrue(new File(mmproj).exists(), "Vision mmproj file missing: " + mmproj);

        List<String> command = new ArrayList<>();
        command.add(new File(System.getProperty("java.home"), "bin/java").getPath());
        command.add("-Xcheck:jni");
        command.add("-cp");
        command.add(System.getProperty("java.class.path"));
        java.util.Properties properties = System.getProperties();
        for (String name : properties.stringPropertyNames()) {
            if (name.startsWith(LlamaSystemProperties.PREFIX + ".")) {
                command.add("-D" + name + "=" + properties.getProperty(name));
            }
        }
        command.add(Child.class.getName());
        command.add(new File(model).getAbsolutePath());
        command.add(new File(mmproj).getAbsolutePath());
        command.add(String.valueOf(Integer.getInteger(TestConstants.PROP_TEST_NGL, TestConstants.DEFAULT_TEST_NGL)));
        Process child = new ProcessBuilder(command).redirectErrorStream(true).start();
        String output = read(child.getInputStream());
        assertTrue(child.waitFor(5, TimeUnit.MINUTES), "the child JVM did not finish:\n" + output);
        assertEquals(0, child.exitValue(), "the child JVM failed:\n" + output);
        assertTrue(output.contains("refused=true"), output);
        assertTrue(output.contains("getterThrew=true"), output);
        assertFalse(output.contains(PENDING_WARNING), output);
    }

    /** What the child JVM runs: one request whose video stream cannot say its width. */
    public static final class Child {
        private Child() {}

        public static void main(String[] args) throws IOException {
            final boolean[] threw = {false};
            VideoDecoder decoder = data -> new VideoStream() {
                @Override
                public int getWidth() {
                    threw[0] = true;
                    throw new IllegalStateException("this stream cannot say its width");
                }

                @Override
                public int getHeight() {
                    return 48;
                }

                @Override
                public float getFramesPerSecond() {
                    return 4.0f;
                }

                @Override
                public int getFrameCount() {
                    return 8;
                }

                @Override
                public float getDurationSeconds() {
                    return 2.0f;
                }

                @Override
                public boolean start(int width, int height, float framesPerSecond) {
                    return false;
                }

                @Override
                public boolean readFrame(ByteBuffer rgb, int width, int height) {
                    return false;
                }

                @Override
                public void close() {}
            };
            int gpuLayers = Integer.parseInt(args[2]);
            ModelParameters parameters = new ModelParameters()
                    .setCtxSize(2048)
                    .setModel(args[0])
                    .setMmproj(args[1])
                    .setGpuLayers(gpuLayers)
                    .setFit(false);
            if (gpuLayers == 0) {
                parameters.setDevices("none").setMmprojOffload(false);
            }
            boolean refused = false;
            try (LlamaModel model = new LlamaModel(parameters, null, decoder)) {
                try {
                    model.chatComplete(new InferenceParameters("")
                            .withMessages(Collections.singletonList(ChatMessage.userMultimodal(
                                    ContentPart.text("What happens in this video?"),
                                    ContentPart.videoBytes(
                                            new byte[] {'J', 'L', 'V', '1', 8, 64, 48, 4}, "video/mp4"))))
                            .withNPredict(2)
                            .withCachePrompt(false));
                } catch (InvalidRequestException expected) {
                    refused = true;
                }
            }
            System.out.println("refused=" + refused);
            System.out.println("getterThrew=" + threw[0]);
        }
    }
}
