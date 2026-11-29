// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.parameters;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.containsString;
import static org.hamcrest.Matchers.is;
import static org.hamcrest.Matchers.not;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.nio.file.Paths;
import net.ladenthin.llama.args.Optimizer;
import org.junit.jupiter.api.Test;

/** Model-free tests for {@link TrainingParameters} builder defaults and JSON serialization. */
class TrainingParametersTest {

    private static final ObjectMapper MAPPER = new ObjectMapper();

    private JsonNode json(TrainingParameters parameters) throws Exception {
        return MAPPER.readTree(parameters.toJson());
    }

    @Test
    void defaultsSerializeWithExpectedValues() throws Exception {
        TrainingParameters parameters = TrainingParameters.builder()
                .modelPath(Paths.get("base.gguf"))
                .trainingText("hello world")
                .outputPath(Paths.get("tuned.gguf"))
                .build();

        JsonNode node = json(parameters);
        assertThat(node.get("model_path").asText(), is("base.gguf"));
        assertThat(node.get("training_text").asText(), is("hello world"));
        assertThat(node.get("output_path").asText(), is("tuned.gguf"));
        assertThat(node.get("epochs").asInt(), is(2));
        assertThat(node.get("optimizer").asInt(), is(0)); // ADAMW
        assertThat(node.get("learning_rate").floatValue(), is(1e-5f));
        assertThat(node.get("n_gpu_layers").asInt(), is(-1));
        assertThat(node.get("n_batch").asInt(), is(0));
        assertThat(node.get("n_ubatch").asInt(), is(0));
        assertThat(node.get("n_ctx").asInt(), is(0));
        assertThat(node.get("val_split").floatValue(), is(0.05f));
        assertThat(node.get("weight_decay").floatValue(), is(0f));
        // training_file is omitted when only inline text is given.
        assertThat(node.has("training_file"), is(false));
    }

    @Test
    void nonAsciiTextIsEscapedSoTheJsonCrossesJniIntact() throws Exception {
        // The native trainer takes the JSON through GetStringUTFChars, which yields Modified UTF-8: a
        // character outside the BMP (an emoji) becomes two 3-byte surrogates, which nlohmann rejects
        // as "ill-formed UTF-8" -- the whole run failed with "invalid training config". Only ASCII
        // survives Modified UTF-8 unchanged, so the JSON must carry everything else as \\u escapes.
        String text = "Grüße \uD83D\uDE00 und 中文";
        TrainingParameters parameters = TrainingParameters.builder()
                .modelPath(Paths.get("base.gguf"))
                .trainingText(text)
                .outputPath(Paths.get("tuned.gguf"))
                .build();

        String jsonText = parameters.toJson();

        assertThat(jsonText.chars().filter(c -> c > 0x7F).count(), is(0L));
        assertThat(MAPPER.readTree(jsonText).get("training_text").asText(), is(text));
    }

    @Test
    void customValuesSerialize() throws Exception {
        TrainingParameters parameters = TrainingParameters.builder()
                .modelPath(Paths.get("base.gguf"))
                .trainingFile(Paths.get("corpus.txt"))
                .outputPath(Paths.get("tuned.gguf"))
                .epochs(5)
                .learningRate(3e-4f)
                .optimizer(Optimizer.SGD)
                .nCtx(512)
                .nGpuLayers(0)
                .valSplit(0.1f)
                .nBatch(256)
                .nUbatch(64)
                .build();

        JsonNode node = json(parameters);
        assertThat(node.get("epochs").asInt(), is(5));
        assertThat(node.get("optimizer").asInt(), is(1)); // SGD
        assertThat(node.get("n_ctx").asInt(), is(512));
        assertThat(node.get("n_gpu_layers").asInt(), is(0));
        assertThat(node.get("n_batch").asInt(), is(256));
        assertThat(node.get("n_ubatch").asInt(), is(64));
        assertThat(node.get("training_file").asText(), is("corpus.txt"));
        assertThat(node.get("val_split").floatValue(), is(0.1f));
        // training_text is omitted when a corpus file is given.
        assertThat(node.has("training_text"), is(false));
    }

    /**
     * The LR-schedule and regularization keys. {@code train_engine.cpp} reads these with fallbacks
     * that are byte-identical to this class's own defaults, so a renamed key does not fail loudly --
     * it silently reverts the fine-tune to a schedule the caller never chose. The values below are
     * therefore deliberately non-default and mutually distinct, so both a key rename and a
     * copy-paste value swap fail this test.
     */
    @Test
    void learningScheduleKeysSerialize() throws Exception {
        TrainingParameters parameters = TrainingParameters.builder()
                .modelPath(Paths.get("base.gguf"))
                .trainingText("hello world")
                .outputPath(Paths.get("tuned.gguf"))
                .lrMin(1e-6f)
                .decayEpochs(3.0f)
                .weightDecay(0.01f)
                .valSplit(0.2f)
                .build();

        JsonNode node = json(parameters);
        assertThat(node.get("lr_min").floatValue(), is(1e-6f));
        assertThat(node.get("decay_epochs").floatValue(), is(3.0f));
        assertThat(node.get("weight_decay").floatValue(), is(0.01f));
        assertThat(node.get("val_split").floatValue(), is(0.2f));
    }

    private static TrainingParameters.TrainingParametersBuilder valid() {
        return TrainingParameters.builder()
                .modelPath(Paths.get("base.gguf"))
                .trainingText("hello world")
                .outputPath(Paths.get("tuned.gguf"));
    }

    /** epochs below 1 would train nothing and write the untouched model, a silent success. */
    @Test
    void lessThanOneEpochIsRejected() {
        IllegalArgumentException e = assertThrows(
                IllegalArgumentException.class, () -> valid().epochs(0).build().toJson());
        assertThat(e.getMessage(), containsString("epochs"));
    }

    /** A held-out fraction outside [0, 1) leaves no training data, or a negative split. */
    @Test
    void validationSplitOutsideZeroToOneIsRejected() {
        assertThrows(
                IllegalArgumentException.class,
                () -> valid().valSplit(1f).build().toJson());
        assertThrows(
                IllegalArgumentException.class,
                () -> valid().valSplit(-0.1f).build().toJson());
        assertThrows(
                IllegalArgumentException.class,
                () -> valid().valSplit(Float.NaN).build().toJson());
    }

    /**
     * A finite lrMin or decayEpochs that the decay of llama.cpp's lr_opt halves an infinite number of
     * times per epoch: the first step's learning rate was NaN and ggml_opt_eval ended the JVM
     * (GGML_ASSERT alpha > 0).
     */
    @Test
    void aDecayScheduleThatIsNotFiniteIsRejected() {
        IllegalArgumentException minimum = assertThrows(
                IllegalArgumentException.class,
                () -> valid().lrMin(Float.MIN_VALUE).build().toJson());
        assertThat(minimum.getMessage(), containsString("lrMin"));
        IllegalArgumentException epochs = assertThrows(
                IllegalArgumentException.class,
                () -> valid().lrMin(1e-6f).decayEpochs(1e-39f).build().toJson());
        assertThat(epochs.getMessage(), containsString("decayEpochs"));
        // a schedule that halves a finite number of times trains
        valid().lrMin(1e-6f).decayEpochs(0.5f).build().toJson();
        valid().lrMin(1e-30f).build().toJson();
    }

    /** An empty trainingText is no corpus: next to a file the file is the corpus, alone it is none. */
    @Test
    void anEmptyTrainingTextCountsAsUnset() throws Exception {
        String json = valid().trainingText("")
                .trainingFile(Paths.get("corpus.txt"))
                .build()
                .toJson();
        assertThat(json, not(containsString("training_text")));
        assertThat(json, containsString("corpus.txt"));
        IllegalArgumentException none = assertThrows(
                IllegalArgumentException.class,
                () -> valid().trainingText("").build().toJson());
        assertThat(none.getMessage(), containsString("neither"));
    }

    /** Exactly one corpus: with both set the native layer silently ignored trainingText. */
    @Test
    void bothOrNoCorpusIsRejected() {
        assertThrows(
                IllegalArgumentException.class,
                () -> valid().trainingFile(Paths.get("corpus.txt")).build().toJson());
        assertThrows(
                IllegalArgumentException.class,
                () -> valid().trainingText(null).build().toJson());
    }

    /**
     * A learning rate the optimizer cannot step with, or a weight decay outside [0, 1], passed both sides and
     * ended the JVM at the first step (GGML_ASSERT in ggml_opt_eval); a NaN or an infinity crossed as a JSON
     * string the native parser refused without naming the field.
     */
    @Test
    void aLearningRateOrAWeightDecayTheOptimizerCannotStepWithIsRejected() {
        for (float rate : new float[] {0f, -1e-4f, Float.NaN, Float.POSITIVE_INFINITY}) {
            IllegalArgumentException e = assertThrows(
                    IllegalArgumentException.class,
                    () -> valid().learningRate(rate).build().toJson());
            assertThat(e.getMessage(), containsString("learningRate"));
        }
        for (float decay : new float[] {-0.1f, 1.5f, Float.NaN}) {
            IllegalArgumentException e = assertThrows(
                    IllegalArgumentException.class,
                    () -> valid().weightDecay(decay).build().toJson());
            assertThat(e.getMessage(), containsString("weightDecay"));
        }
        IllegalArgumentException lrMin = assertThrows(
                IllegalArgumentException.class,
                () -> valid().lrMin(Float.NaN).build().toJson());
        assertThat(lrMin.getMessage(), containsString("lrMin"));
        IllegalArgumentException decayEpochs = assertThrows(
                IllegalArgumentException.class,
                () -> valid().decayEpochs(Float.NEGATIVE_INFINITY).build().toJson());
        assertThat(decayEpochs.getMessage(), containsString("decayEpochs"));
        // the bounds themselves train
        valid().learningRate(Float.MIN_VALUE).weightDecay(0f).build().toJson();
        valid().weightDecay(1f).lrMin(-1f).decayEpochs(-1f).build().toJson();
    }

    /** A negative size counted as unset natively, and a context the rounding to 256 overflows lost its default. */
    @Test
    void aNegativeOrOverflowingSizeIsRejected() {
        IllegalArgumentException ctx = assertThrows(
                IllegalArgumentException.class, () -> valid().nCtx(-1).build().toJson());
        assertThat(ctx.getMessage(), containsString("nCtx"));
        assertThrows(
                IllegalArgumentException.class,
                () -> valid().nCtx(Integer.MAX_VALUE).build().toJson());
        assertThrows(
                IllegalArgumentException.class,
                () -> valid().nCtx(TrainingParameters.MAX_N_CTX + 1).build().toJson());
        IllegalArgumentException batch = assertThrows(
                IllegalArgumentException.class, () -> valid().nBatch(-5).build().toJson());
        assertThat(batch.getMessage(), containsString("nBatch"));
        IllegalArgumentException ubatch = assertThrows(
                IllegalArgumentException.class,
                () -> valid().nUbatch(-7).build().toJson());
        assertThat(ubatch.getMessage(), containsString("nUbatch"));
        // the largest context, and 0 for every size, pass
        valid().nCtx(TrainingParameters.MAX_N_CTX).nBatch(0).nUbatch(0).build().toJson();
        assertThat(TrainingParameters.MAX_N_CTX, is(2147483392));
    }

    /** A missing path names the field instead of failing with a bare NullPointerException. */
    @Test
    void missingPathsNameTheField() {
        NullPointerException model = assertThrows(
                NullPointerException.class,
                () -> valid().modelPath(null).build().toJson());
        assertThat(model.getMessage(), is("modelPath"));
        NullPointerException output = assertThrows(
                NullPointerException.class,
                () -> valid().outputPath(null).build().toJson());
        assertThat(output.getMessage(), is("outputPath"));
    }
}
