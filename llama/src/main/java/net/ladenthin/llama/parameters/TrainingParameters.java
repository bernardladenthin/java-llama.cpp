// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.parameters;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ObjectNode;
import java.nio.file.Path;
import java.util.Objects;
import lombok.Builder;
import lombok.Getter;
import lombok.ToString;
import net.ladenthin.llama.args.Optimizer;
import org.jspecify.annotations.Nullable;

/**
 * Immutable configuration for a {@link net.ladenthin.llama.LlamaTrainer} fine-tuning run.
 *
 * <p>Build with {@code builder()}; only {@code modelPath} and {@code outputPath} are required, and
 * exactly one of {@code trainingText} / {@code trainingFile} should be set. All other fields default
 * to values that mirror upstream llama.cpp's fine-tuning defaults, except the batch sizes: they default
 * to the whole context, as upstream's training example runs ({@code -c 512 -b 512 -ub 512}), because
 * only then are the key and value projections trained. The configuration is serialized to
 * JSON via {@link #toJson()} and parsed by the native layer, the same way {@link ModelParameters} and
 * {@link InferenceParameters} cross the JNI boundary.
 */
@Builder
@Getter
@ToString
public final class TrainingParameters {

    // Jackson mapper for JSON serialization. Static field declared before the instance fields
    // to satisfy fb-contrib's IMC_IMMATURE_CLASS_WRONG_FIELD_ORDER (static members come first).
    private static final ObjectMapper MAPPER = new ObjectMapper();

    // The largest nCtx the rounding up to a multiple of 256 keeps in an int (the native trainer's
    // MAX_TRAINING_CONTEXT); a larger one overflowed there.
    static final int MAX_N_CTX = Integer.MAX_VALUE / 256 * 256;

    // Base GGUF model to fine-tune.
    private final Path modelPath;

    // Training corpus supplied inline; mutually exclusive with trainingFile. An empty text is no corpus.
    private final @Nullable String trainingText;

    // Training corpus read from a file by the native layer; mutually exclusive with trainingText.
    private final @Nullable Path trainingFile;

    // Destination path for the fine-tuned GGUF.
    private final Path outputPath;

    // Number of passes over the corpus (at least 1).
    @Builder.Default
    private final int epochs = 2;

    // Learning rate at the first epoch, a finite number above 0.
    @Builder.Default
    private final float learningRate = 1e-5f;

    // Minimum learning rate for decay, or 0 or below to disable decay. Between 0 and learningRate the
    // rate halves its way from learningRate down to lrMin over decayEpochs; at or above learningRate it
    // does not decay (llama.cpp's lr_opt): without decayEpochs the whole run trains at lrMin, with it the
    // first decayEpochs train at learningRate and the rest at lrMin.
    @Builder.Default
    private final float lrMin = -1f;

    // Epochs over which the learning rate decays from learningRate to lrMin (when 0 < lrMin <
    // learningRate); 0 or below, or more than epochs: over the whole run.
    @Builder.Default
    private final float decayEpochs = -1f;

    // Weight decay, in [0, 1] (0 disables it).
    @Builder.Default
    private final float weightDecay = 0f;

    // Optimizer algorithm.
    @Builder.Default
    private final Optimizer optimizer = Optimizer.ADAMW;

    // Context size in tokens, or 0 to use the model's trained context; rounded up to a multiple of
    // 256, the size llama.cpp makes of it and the length of every training window. With the default
    // batch sizes the whole context is one micro-batch, whose memory grows with the context squared:
    // 0 on a model trained for a long context (llama.cpp does not shrink it to fit) needs a lot: a model
    // trained on 32768 positions trains in steps of 32768 tokens (6.0.0 used 512), and the native trainer
    // says so in a warning above 4096.
    @Builder.Default
    private final int nCtx = 0;

    // Layers to offload to the GPU, or -1 for automatic.
    @Builder.Default
    private final int nGpuLayers = -1;

    // Fraction of the corpus held out for validation.
    @Builder.Default
    private final float valSplit = 0.05f;

    // Logical batch size, or 0 for the whole (rounded) context; a larger one is capped at the context,
    // one that does not divide it is refused by the native trainer.
    @Builder.Default
    private final int nBatch = 0;

    // Physical (micro) batch size, or 0 for the logical batch; must divide it. The key and value
    // projections are trained only while one micro-batch is the whole context: a smaller one needs
    // less memory and leaves them as they were.
    @Builder.Default
    private final int nUbatch = 0;

    /**
     * Serialize this configuration to the JSON object the native fine-tuning layer expects.
     *
     * @return a compact JSON string
     * @throws IllegalArgumentException if {@code epochs} is below 1, {@code valSplit} is outside
     *     {@code [0, 1)}, {@code learningRate} is not a finite number above 0, {@code weightDecay} is
     *     outside {@code [0, 1]}, {@code lrMin} or {@code decayEpochs} is not finite or the two give a
     *     decay that is not finite, {@code nCtx} is negative or larger than the rounding to 256 keeps
     *     in an {@code int}, {@code nBatch} or {@code nUbatch} is negative, or not exactly one of a
     *     non-empty {@code trainingText} and {@code trainingFile} is set
     * @throws NullPointerException if {@code modelPath} or {@code outputPath} was left unset on the
     *     builder (the message names the field)
     */
    public String toJson() {
        validate();
        ObjectNode node = MAPPER.createObjectNode();
        node.put(TrainingField.MODEL_PATH.getKey(), modelPath.toString());
        String text = trainingText;
        if (text != null && !text.isEmpty()) {
            node.put(TrainingField.TRAINING_TEXT.getKey(), text);
        }
        if (trainingFile != null) {
            node.put(TrainingField.TRAINING_FILE.getKey(), trainingFile.toString());
        }
        node.put(TrainingField.OUTPUT_PATH.getKey(), outputPath.toString());
        node.put(TrainingField.EPOCHS.getKey(), epochs);
        node.put(TrainingField.LEARNING_RATE.getKey(), learningRate);
        node.put(TrainingField.LR_MIN.getKey(), lrMin);
        node.put(TrainingField.DECAY_EPOCHS.getKey(), decayEpochs);
        node.put(TrainingField.WEIGHT_DECAY.getKey(), weightDecay);
        node.put(TrainingField.OPTIMIZER.getKey(), optimizer.getNativeValue());
        node.put(TrainingField.N_CTX.getKey(), nCtx);
        node.put(TrainingField.N_GPU_LAYERS.getKey(), nGpuLayers);
        node.put(TrainingField.VAL_SPLIT.getKey(), valSplit);
        node.put(TrainingField.N_BATCH.getKey(), nBatch);
        node.put(TrainingField.N_UBATCH.getKey(), nUbatch);
        return escapeNonAscii(node.toString());
    }

    // The native trainer takes the JSON through GetStringUTFChars, which yields Modified UTF-8: a
    // character outside the BMP becomes two 3-byte surrogates, which its JSON parser rejects as
    // ill-formed UTF-8. Only ASCII is the same in both, so everything else travels as a backslash-u escape
    // (outside a string literal JSON has no non-ASCII, so escaping every such char is always valid).
    static String escapeNonAscii(String json) {
        final int length = json.length();
        StringBuilder escaped = new StringBuilder(length);
        for (int i = 0; i < length; i++) {
            char c = json.charAt(i);
            if (c < 0x80) {
                escaped.append(c);
            } else {
                escaped.append(String.format(java.util.Locale.ROOT, "\\u%04x", (int) c));
            }
        }
        return escaped.toString();
    }

    // What the native trainer refuses too (train_params.hpp, training_config_refusal), checked here so
    // that a caller gets an IllegalArgumentException before the native trainer is asked: a learning rate
    // of 0 or below and a weight decay outside [0, 1] ended the process at the first optimizer step, a
    // NaN or infinite rate trained garbage (and crossed as a JSON string the native parser refused
    // without naming the field), a negative batch size counted as unset, epochs below 1 wrote the
    // untouched model as a successful run, both corpora set silently dropped trainingText, and a
    // validation split outside [0, 1) left no training data. A batch that does not divide the context
    // is refused natively, by the context llama.cpp makes.
    private void validate() {
        Objects.requireNonNull(modelPath, "modelPath");
        Objects.requireNonNull(outputPath, "outputPath");
        // an empty text is no corpus, as natively: next to a file the file is the corpus
        String text = trainingText;
        boolean hasText = text != null && !text.isEmpty();
        if (hasText == (trainingFile != null)) {
            throw new IllegalArgumentException("exactly one of trainingText and trainingFile must be set, got "
                    + (hasText ? "both, trainingFile " + trainingFile : "neither"));
        }
        if (epochs < 1) {
            throw new IllegalArgumentException("epochs must be at least 1, was " + epochs);
        }
        if (!(valSplit >= 0f && valSplit < 1f)) {
            throw new IllegalArgumentException("valSplit must be in [0, 1), was " + valSplit);
        }
        if (!(Float.isFinite(learningRate) && learningRate > 0f)) {
            throw new IllegalArgumentException("learningRate must be a finite number above 0, was " + learningRate);
        }
        if (!Float.isFinite(lrMin)) {
            throw new IllegalArgumentException("lrMin must be finite (0 or below: no decay), was " + lrMin);
        }
        if (!Float.isFinite(decayEpochs)) {
            throw new IllegalArgumentException("decayEpochs must be finite (0 or below: no decay), was " + decayEpochs);
        }
        if (lrMin > 0f && lrMin < learningRate) {
            // llama.cpp's lr_opt halves the rate log2(learningRate / lrMin) times over the decay
            // epochs; a schedule that halves infinitely often per epoch made the first rate NaN
            float halvings = (float) (Math.log(learningRate / lrMin) / Math.log(2.0));
            float decay = decayEpochs > 0f && decayEpochs < epochs ? decayEpochs : epochs;
            if (!Float.isFinite(halvings / decay)) {
                throw new IllegalArgumentException("lrMin " + lrMin + " and decayEpochs " + decayEpochs
                        + " give a learning rate schedule that is not finite: " + halvings
                        + " halvings over " + decay + " epochs");
            }
        }
        if (!(weightDecay >= 0f && weightDecay <= 1f)) { // NaN and the infinities fail the comparisons
            throw new IllegalArgumentException("weightDecay must be in [0, 1], was " + weightDecay);
        }
        if (nCtx < 0 || nCtx > MAX_N_CTX) {
            throw new IllegalArgumentException(
                    "nCtx must be in [0, " + MAX_N_CTX + "] (0: the model's trained context), was " + nCtx);
        }
        if (nBatch < 0) {
            throw new IllegalArgumentException("nBatch must not be negative (0: the whole context), was " + nBatch);
        }
        if (nUbatch < 0) {
            throw new IllegalArgumentException("nUbatch must not be negative (0: the batch), was " + nUbatch);
        }
    }
}
