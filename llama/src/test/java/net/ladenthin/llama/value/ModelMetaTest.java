// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.value;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.contains;
import static org.hamcrest.Matchers.containsString;
import static org.hamcrest.Matchers.empty;
import static org.hamcrest.Matchers.is;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.fasterxml.jackson.databind.ObjectMapper;
import net.ladenthin.llama.ClaudeGenerated;
import org.junit.jupiter.api.Test;

/**
 * Unit tests for {@link ModelMeta} typed getters.
 * Constructs {@code ModelMeta} directly from JSON strings — no native library or model file required.
 */
@ClaudeGenerated(
        purpose = "Verify that ModelMeta typed getters map correctly from the underlying JsonNode, "
                + "including the new architecture and name fields from GGUF general.* metadata.")
public class ModelMetaTest {

    private static final ObjectMapper MAPPER = new ObjectMapper();

    private ModelMeta parse(String json) throws Exception {
        return new ModelMeta(MAPPER.readTree(json));
    }

    @Test
    public void testNumericGetters() throws Exception {
        ModelMeta meta = parse("{\"vocab_type\":1,\"n_vocab\":32016,\"n_ctx_train\":16384,"
                + "\"n_embd\":4096,\"n_params\":6738546688,\"size\":2825274880,"
                + "\"modalities\":{\"vision\":false,\"audio\":false},"
                + "\"architecture\":\"llama\",\"name\":\"CodeLlama-7B\"}");

        assertThat(meta.getVocabType(), is(1));
        assertThat(meta.getNVocab(), is(32016));
        assertThat(meta.getNCtxTrain(), is(16384));
        assertThat(meta.getNEmbd(), is(4096));
        assertThat(meta.getNParams(), is(6738546688L));
        assertThat(meta.getSize(), is(2825274880L));
    }

    @Test
    public void theEmbeddingWidthIsTheOutputOfTheDenseProjection() throws Exception {
        ModelMeta dense = parse("{\"n_embd\":768,\"n_embd_out\":256}");
        assertThat(dense.getNEmbd(), is(768));
        assertThat(dense.getNEmbdOut(), is(256));
    }

    @Test
    public void aPayloadWithoutAnOutputWidthAnswersTheEmbeddingDimension() throws Exception {
        assertThat(parse("{\"n_embd\":512}").getNEmbdOut(), is(512));
        assertThat(parse("{}").getNEmbdOut(), is(0));
    }

    @Test
    public void testModalityGetters() throws Exception {
        ModelMeta textOnly = parse("{\"vocab_type\":1,\"n_vocab\":100,\"n_ctx_train\":4096,"
                + "\"n_embd\":512,\"n_params\":1000000,\"size\":500000,"
                + "\"modalities\":{\"vision\":false,\"audio\":false,\"video\":false},"
                + "\"architecture\":\"llama\",\"name\":\"\"}");
        assertThat(textOnly.supportsVision(), is(false));
        assertThat(textOnly.supportsAudio(), is(false));
        assertThat(textOnly.supportsVideo(), is(false));

        ModelMeta multimodal = parse("{\"vocab_type\":1,\"n_vocab\":100,\"n_ctx_train\":4096,"
                + "\"n_embd\":512,\"n_params\":1000000,\"size\":500000,"
                + "\"modalities\":{\"vision\":true,\"audio\":true,\"video\":true},"
                + "\"architecture\":\"gemma3\",\"name\":\"Gemma-3\"}");
        assertThat(multimodal.supportsVision(), is(true));
        assertThat(multimodal.supportsAudio(), is(true));
        assertThat(multimodal.supportsVideo(), is(true));
    }

    @Test
    public void eachModalityGetterReadsItsOwnKey() throws Exception {
        // The other modality fixtures set audio and video to the same value throughout, so a getter
        // wired to the wrong sibling key still satisfies them. These three isolate one key each.
        assertThat(parse(modalities("true", "false", "false")).supportsVision(), is(true));
        assertThat(parse(modalities("true", "false", "false")).supportsAudio(), is(false));
        assertThat(parse(modalities("true", "false", "false")).supportsVideo(), is(false));

        assertThat(parse(modalities("false", "true", "false")).supportsVision(), is(false));
        assertThat(parse(modalities("false", "true", "false")).supportsAudio(), is(true));
        assertThat(parse(modalities("false", "true", "false")).supportsVideo(), is(false));

        assertThat(parse(modalities("false", "false", "true")).supportsVision(), is(false));
        assertThat(parse(modalities("false", "false", "true")).supportsAudio(), is(false));
        assertThat(parse(modalities("false", "false", "true")).supportsVideo(), is(true));
    }

    private static String modalities(String vision, String audio, String video) {
        return "{\"vocab_type\":1,\"n_vocab\":100,\"n_ctx_train\":4096,"
                + "\"n_embd\":512,\"n_params\":1000000,\"size\":500000,"
                + "\"modalities\":{\"vision\":" + vision + ",\"audio\":" + audio + ",\"video\":" + video + "},"
                + "\"architecture\":\"llama\",\"name\":\"\"}";
    }

    @Test
    public void voicesAreReadFromTheirKeyAndEmptyWithoutIt() throws Exception {
        ModelMeta with = parse("{\"voices\":[\"female\",\"male\"],\"output_modalities\":[\"audio\"]}");
        assertThat(with.getVoices(), is(java.util.Arrays.asList("female", "male")));
        assertThat(parse("{\"output_modalities\":[\"audio\"]}").getVoices(), is(java.util.Collections.emptyList()));
        assertThrows(UnsupportedOperationException.class, () -> with.getVoices().add("other"));
    }

    @Test
    public void eachCapabilityGetterReadsItsOwnKey() throws Exception {
        // One key true at a time, so a getter wired to a sibling key fails here.
        assertThat(parse(capabilities("true", "false", "false")).supportsChat(), is(true));
        assertThat(parse(capabilities("true", "false", "false")).supportsAudioGeneration(), is(false));
        assertThat(parse(capabilities("true", "false", "false")).supportsAudioStream(), is(false));

        assertThat(parse(capabilities("false", "true", "false")).supportsChat(), is(false));
        assertThat(parse(capabilities("false", "true", "false")).supportsAudioGeneration(), is(true));
        assertThat(parse(capabilities("false", "true", "false")).supportsAudioStream(), is(false));

        assertThat(parse(capabilities("false", "false", "true")).supportsChat(), is(false));
        assertThat(parse(capabilities("false", "false", "true")).supportsAudioGeneration(), is(false));
        assertThat(parse(capabilities("false", "false", "true")).supportsAudioStream(), is(true));
    }

    @Test
    public void reasoningEffortComesFromTheChatTemplateCaps() throws Exception {
        ModelMeta meta = parse("{\"chat_template_caps\":{\"supports_tools\":true,"
                + "\"supports_reasoning_effort\":true,\"reasoning_effort_levels\":[\"low\",\"medium\",\"high\"]}}");
        assertThat(meta.supportsReasoningEffort(), is(true));
        assertThat(meta.getReasoningEffortLevels(), is(java.util.Arrays.asList("low", "medium", "high")));
    }

    @Test
    public void reasoningEffortDefaultsToNoneWithoutTheCaps() throws Exception {
        // A vocab-only load and builds before llama.cpp b11954 emit no "chat_template_caps".
        ModelMeta meta = parse("{\"vocab_type\":1,\"n_vocab\":100}");
        assertThat(meta.supportsReasoningEffort(), is(false));
        assertThat(meta.getReasoningEffortLevels(), is(java.util.Collections.<String>emptyList()));
    }

    @Test
    public void capabilityGettersDefaultToFalseWithoutTheKey() throws Exception {
        // A vocab-only load and builds before llama.cpp b11901 emit no "capabilities" object: every
        // accessor answers false rather than throw, and the modalities are unaffected.
        ModelMeta legacy = parse(modalities("true", "false", "false"));
        assertThat(legacy.supportsChat(), is(false));
        assertThat(legacy.supportsAudioGeneration(), is(false));
        assertThat(legacy.supportsAudioStream(), is(false));
        assertThat(legacy.supportsVision(), is(true));
    }

    private static String capabilities(String chat, String audioGen, String audioStream) {
        return "{\"n_vocab\":100,\"modalities\":{\"vision\":false,\"audio\":false,\"video\":false},"
                + "\"capabilities\":{\"chat\":" + chat + ",\"audio_gen\":" + audioGen + ",\"audio_stream\":"
                + audioStream + "}}";
    }

    @Test
    public void modalityGettersDefaultToFalseOnOlderMetadata() throws Exception {
        // Metadata captured from a build that predates the `video` key: every accessor must answer
        // false rather than throw, so feature detection degrades instead of breaking.
        ModelMeta legacy = parse("{\"vocab_type\":1,\"n_vocab\":100,\"n_ctx_train\":4096,"
                + "\"n_embd\":512,\"n_params\":1000000,\"size\":500000,"
                + "\"modalities\":{\"vision\":true,\"audio\":false},"
                + "\"architecture\":\"llama\",\"name\":\"\"}");
        assertThat(legacy.supportsVision(), is(true));
        assertThat(legacy.supportsAudio(), is(false));
        assertThat(legacy.supportsVideo(), is(false));
    }

    @Test
    public void testGetArchitecture() throws Exception {
        ModelMeta meta = parse("{\"vocab_type\":1,\"n_vocab\":32016,\"n_ctx_train\":16384,"
                + "\"n_embd\":4096,\"n_params\":6738546688,\"size\":2825274880,"
                + "\"modalities\":{\"vision\":false,\"audio\":false},"
                + "\"architecture\":\"llama\",\"name\":\"CodeLlama-7B\"}");

        assertThat(meta.getArchitecture(), is("llama"));
    }

    @Test
    public void testGetModelName() throws Exception {
        ModelMeta meta = parse("{\"vocab_type\":1,\"n_vocab\":32016,\"n_ctx_train\":16384,"
                + "\"n_embd\":4096,\"n_params\":6738546688,\"size\":2825274880,"
                + "\"modalities\":{\"vision\":false,\"audio\":false},"
                + "\"architecture\":\"mistral\",\"name\":\"Mistral-7B-v0.1\"}");

        assertThat(meta.getModelName(), is("Mistral-7B-v0.1"));
    }

    @Test
    public void testGetFtype() throws Exception {
        ModelMeta meta = parse("{\"vocab_type\":1,\"n_vocab\":32016,\"n_ctx_train\":16384,"
                + "\"n_embd\":4096,\"n_params\":6738546688,\"size\":2825274880,"
                + "\"modalities\":{\"vision\":false,\"audio\":false},"
                + "\"architecture\":\"mistral\",\"name\":\"Mistral-7B-v0.1\",\"ftype\":\"Q4_K - Medium\"}");

        assertThat(meta.getFtype(), is("Q4_K - Medium"));
    }

    @Test
    public void testGetFtypeEmptyWhenAbsent() throws Exception {
        ModelMeta meta = parse("{\"vocab_type\":1,\"n_vocab\":100,\"n_ctx_train\":4096,"
                + "\"n_embd\":512,\"n_params\":1000000,\"size\":500000,"
                + "\"modalities\":{\"vision\":false,\"audio\":false}}");

        assertThat(meta.getFtype(), is(""));
    }

    @Test
    public void testGetMediaMarker() throws Exception {
        ModelMeta meta =
                parse("{\"n_vocab\":100,\"modalities\":{\"vision\":true}," + "\"media_marker\":\"<__media_abc__>\"}");

        assertThat(meta.getMediaMarker(), is("<__media_abc__>"));
    }

    @Test
    public void testGetMediaMarkerEmptyWhenAbsent() throws Exception {
        ModelMeta meta = parse("{\"n_vocab\":100,\"modalities\":{\"vision\":false}}");

        assertThat(meta.getMediaMarker(), is(""));
    }

    @Test
    public void testGetArchitectureEmptyWhenAbsent() throws Exception {
        ModelMeta meta = parse("{\"vocab_type\":1,\"n_vocab\":100,\"n_ctx_train\":4096,"
                + "\"n_embd\":512,\"n_params\":1000000,\"size\":500000,"
                + "\"modalities\":{\"vision\":false,\"audio\":false}}");

        assertThat(meta.getArchitecture(), is(""));
    }

    @Test
    public void testGetModelNameEmptyWhenAbsent() throws Exception {
        ModelMeta meta = parse("{\"vocab_type\":1,\"n_vocab\":100,\"n_ctx_train\":4096,"
                + "\"n_embd\":512,\"n_params\":1000000,\"size\":500000,"
                + "\"modalities\":{\"vision\":false,\"audio\":false}}");

        assertThat(meta.getModelName(), is(""));
    }

    @Test
    public void testGetArchitectureVariousModels() throws Exception {
        for (String arch : new String[] {"llama", "gemma3", "mistral", "falcon", "phi3"}) {
            ModelMeta meta = parse("{\"vocab_type\":1,\"n_vocab\":100,\"n_ctx_train\":4096,"
                    + "\"n_embd\":512,\"n_params\":1000000,\"size\":500000,"
                    + "\"modalities\":{\"vision\":false,\"audio\":false},"
                    + "\"architecture\":\""
                    + arch + "\",\"name\":\"\"}");
            assertThat(meta.getArchitecture(), is(arch));
        }
    }

    @Test
    public void testAsJsonReturnsBackingNode() throws Exception {
        ModelMeta meta = parse("{\"vocab_type\":1,\"n_vocab\":32016,\"n_ctx_train\":16384,"
                + "\"n_embd\":4096,\"n_params\":6738546688,\"size\":2825274880,"
                + "\"modalities\":{\"vision\":false,\"audio\":false},"
                + "\"architecture\":\"llama\",\"name\":\"CodeLlama-7B\"}");
        // Dereferencing the returned node kills the "return null" mutant on asJson().
        assertThat(meta.asJson().get("architecture").asText(), is("llama"));
    }

    @Test
    public void testToStringContainsNewFields() throws Exception {
        ModelMeta meta = parse("{\"vocab_type\":1,\"n_vocab\":32016,\"n_ctx_train\":16384,"
                + "\"n_embd\":4096,\"n_params\":6738546688,\"size\":2825274880,"
                + "\"modalities\":{\"vision\":false,\"audio\":false},"
                + "\"architecture\":\"llama\",\"name\":\"CodeLlama-7B\"}");

        String json = meta.toString();
        assertThat(json, containsString("\"architecture\""));
        assertThat(json, containsString("\"name\""));
        assertThat(json, containsString("\"llama\""));
        assertThat(json, containsString("\"CodeLlama-7B\""));
    }

    @Test
    public void testChatTemplateSpecialTokensAndMetadata() throws Exception {
        ModelMeta meta = parse("{\"n_vocab\":32000,"
                + "\"chat_template\":\"{% for m in messages %}{{ m.content }}{% endfor %}\","
                + "\"special_tokens\":{\"bos\":1,\"eos\":2,\"eot\":32000,\"sep\":-1,\"nl\":13,\"pad\":-1},"
                + "\"metadata\":{\"general.architecture\":\"llama\",\"general.quantization_version\":\"2\"}}");

        assertThat(meta.getChatTemplate(), containsString("for m in messages"));
        assertThat(meta.getBosTokenId(), is(1));
        assertThat(meta.getEosTokenId(), is(2));
        assertThat(meta.getEotTokenId(), is(32000));
        assertThat(meta.getMetadata("general.architecture"), is("llama"));
        assertThat(meta.getMetadata("general.quantization_version"), is("2"));
    }

    @Test
    public void testNewGettersDefaultWhenAbsent() throws Exception {
        ModelMeta meta = parse("{\"n_vocab\":100}");

        assertThat(meta.getChatTemplate(), is(""));
        assertThat(meta.getBosTokenId(), is(-1));
        assertThat(meta.getEosTokenId(), is(-1));
        assertThat(meta.getEotTokenId(), is(-1));
        assertThat(meta.getMetadata("general.architecture"), is(""));
    }

    @Test
    public void testModalitiesOfATextModel() throws Exception {
        ModelMeta meta =
                parse("{\"input_modalities\":[\"text\",\"image\",\"audio\"]," + "\"output_modalities\":[\"text\"]}");

        assertThat(meta.getInputModalities(), contains("text", "image", "audio"));
        assertThat(meta.getOutputModalities(), contains("text"));
        assertThat(meta.isDecisionModel(), is(false));
    }

    @Test
    public void testModalitiesOfADecisionModel() throws Exception {
        ModelMeta meta = parse("{\"input_modalities\":[\"text\"],\"output_modalities\":[\"decisions\"]}");

        assertThat(meta.getOutputModalities(), contains(ModelMeta.OUTPUT_MODALITY_DECISIONS));
        assertThat(meta.isDecisionModel(), is(true));
    }

    @Test
    public void testModalitiesAbsentAreEmptyAndUnmodifiable() throws Exception {
        ModelMeta meta = parse("{\"n_vocab\":100}");

        assertThat(meta.getInputModalities(), is(empty()));
        assertThat(meta.getOutputModalities(), is(empty()));
        assertThat(meta.isDecisionModel(), is(false));
        assertThrows(
                UnsupportedOperationException.class,
                () -> meta.getOutputModalities().add("x"));
    }
}
