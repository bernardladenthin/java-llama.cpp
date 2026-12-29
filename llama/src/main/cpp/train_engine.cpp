// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

#include "train_engine.h"

#include "common.h"
#include "ggml-opt.h"
#include "gguf.h"
#include "llama.h"
#include "../src/llama-ext.h" // llama_arch_supports_save
#include "log.h"
#include "gguf_file_check.hpp"
#include "output_file.hpp"
#include "rpc_support.hpp"
#include "load_error_scope.hpp"
#include "train_params.hpp"
#include "jllama_api.h"
#include "jni_utf8.hpp"

#include <nlohmann/json.hpp>

#include <jni.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using json = nlohmann::json;

namespace jllama_train {

namespace {

// What a run has to know of its model before it loads it, read from the GGUF: the architecture, "" when the file
// cannot be read, and the trained context (<arch>.context_length), 0 when the file carries none -- an n_ctx of 0
// trains with it, and build_train_params makes the whole context one ubatch.
struct training_model_info {
    std::string architecture;
    int context_length = 0;
};

training_model_info read_training_model_info(const std::string &path) {
    training_model_info info;
    std::error_code ec;
    if (path.empty() || !std::filesystem::is_regular_file(std::filesystem::u8path(path), ec)) {
        return info; // the load names the file
    }
    gguf_init_params ip{};
    ip.no_alloc = true;
    ip.ctx = nullptr;
    gguf_context *gguf = gguf_init_from_file(path.c_str(), ip);
    if (gguf == nullptr) {
        return info;
    }
    int64_t length = 0;
    const int64_t arch = gguf_find_key(gguf, "general.architecture");
    if (arch >= 0 && gguf_get_kv_type(gguf, arch) == GGUF_TYPE_STRING) {
        info.architecture = gguf_get_val_str(gguf, arch);
        const std::string key = info.architecture + ".context_length";
        const int64_t id = gguf_find_key(gguf, key.c_str());
        if (id >= 0) {
            switch (gguf_get_kv_type(gguf, id)) {
            case GGUF_TYPE_UINT32:
                length = gguf_get_val_u32(gguf, id);
                break;
            case GGUF_TYPE_INT32:
                length = gguf_get_val_i32(gguf, id);
                break;
            case GGUF_TYPE_UINT64:
                length = static_cast<int64_t>(std::min<uint64_t>(gguf_get_val_u64(gguf, id), INT32_MAX));
                break;
            case GGUF_TYPE_INT64:
                length = gguf_get_val_i64(gguf, id);
                break;
            default:
                break;
            }
        }
    }
    gguf_free(gguf);
    info.context_length = length > 0 && length <= INT32_MAX ? static_cast<int>(length) : 0;
    return info;
}

} // namespace

namespace {

struct dataset_deleter {
    void operator()(ggml_opt_dataset_t d) const { ggml_opt_dataset_free(d); }
};
struct result_deleter {
    void operator()(ggml_opt_result_t r) const { ggml_opt_result_free(r); }
};
using dataset_ptr = std::unique_ptr<std::remove_pointer_t<ggml_opt_dataset_t>, dataset_deleter>;
using result_ptr = std::unique_ptr<std::remove_pointer_t<ggml_opt_result_t>, result_deleter>;

// The configuration's values read as their types. nlohmann's value() converts silently -- an n_ctx of
// 4294967552 wrapped to 256, 2.5 epochs were 2 and `true` 1, a double beyond a float's range was cast
// (undefined) -- and refused a value of another type without naming its key. An absent key or null is the
// default; an integer is a JSON integer in int's range, a float any JSON number a float holds.
[[nodiscard]] const json *config_value(const json &j, const char *key) {
    const auto it = j.find(key);
    return it == j.end() || it->is_null() ? nullptr : &*it;
}

[[nodiscard]] int config_int(const json &j, const char *key, int fallback) {
    const json *v = config_value(j, key);
    if (v == nullptr) {
        return fallback;
    }
    if (v->is_number_unsigned()) {
        const auto n = v->get<std::uint64_t>();
        if (n <= static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
            return static_cast<int>(n);
        }
    } else if (v->is_number_integer()) {
        const auto n = v->get<std::int64_t>();
        if (n >= std::numeric_limits<int>::min() && n <= std::numeric_limits<int>::max()) {
            return static_cast<int>(n);
        }
    }
    throw std::invalid_argument(std::string(key) + " must be an integer in [" +
                                std::to_string(std::numeric_limits<int>::min()) + ", " +
                                std::to_string(std::numeric_limits<int>::max()) + "], was " + v->dump());
}

[[nodiscard]] float config_float(const json &j, const char *key, float fallback) {
    const json *v = config_value(j, key);
    if (v == nullptr) {
        return fallback;
    }
    if (v->is_number()) {
        const double d = v->get<double>();
        if (std::isfinite(d) && std::fabs(d) <= static_cast<double>(std::numeric_limits<float>::max())) {
            return static_cast<float>(d);
        }
    }
    throw std::invalid_argument(std::string(key) + " must be a number a float holds, was " + v->dump());
}

[[nodiscard]] std::string config_string(const json &j, const char *key) {
    const json *v = config_value(j, key);
    if (v == nullptr) {
        return std::string();
    }
    if (!v->is_string()) {
        throw std::invalid_argument(std::string(key) + " must be a string, was " + v->dump());
    }
    return v->get<std::string>();
}

// The fewest windows of the dataset with which a validation split leaves one to train on, computed as
// opt_epoch splits them (the count times 1 - val_split, cut to an integer).
[[nodiscard]] int64_t windows_for_split(float val_split) {
    int64_t windows = 1;
    while (static_cast<int64_t>(windows * (1.0f - val_split)) < 1 && windows < (int64_t{1} << 40)) {
        ++windows;
    }
    return windows;
}

} // namespace

bool finetune(const finetune_config &cfg, std::string &err) {
    // what TrainingParameters refuses, refused before anything is read or loaded (train_params.hpp)
    if (std::string refusal = training_config_refusal(cfg); !refusal.empty()) {
        err = std::move(refusal);
        return false;
    }
    // a path that exists and is no file (a directory) is refused by name; a missing one is named by the
    // open or the load, as before
    const auto no_file = [](const std::string &path) {
        std::error_code ec;
        const std::filesystem::path p = std::filesystem::u8path(path);
        return std::filesystem::exists(p, ec) && !std::filesystem::is_regular_file(p, ec);
    };
    if (no_file(cfg.model_path)) {
        err = "the model " + cfg.model_path + " is no file";
        return false;
    }
    const training_model_info model_info = read_training_model_info(cfg.model_path);
    // llama.cpp's saver asserts on an architecture it cannot write, which ended the process after the training.
    // An unknown name is refused by the load.
    const llm_arch arch = llama_arch_from_string(model_info.architecture);
    if (arch != LLM_ARCH_UNKNOWN && !llama_arch_supports_save(arch)) {
        err = "cannot train this model: llama.cpp cannot save the architecture " + model_info.architecture;
        return false;
    }
    common_params params = build_train_params(cfg, cfg.n_ctx > 0 ? 0 : model_info.context_length);
    // n_ctx 0 is the model's trained context, and the whole context is one micro-batch (K and V are trained
    // only then): a model trained on 32768 positions is one step of 32768 tokens, with memory in proportion
    // to its square, where 6.0.0 trained in windows of 512. Said before anything is loaded (TODO DL8).
    if (cfg.n_ctx <= 0 && params.n_ctx > AUTOMATIC_CONTEXT_WARNING_TOKENS) {
        LOG_WRN("fine-tuning with n_ctx 0 trains in one step of %d tokens, the model's trained context: memory grows "
                "with its square; a smaller n_ctx trains in windows of that many tokens\n",
                params.n_ctx);
    }

    // The corpus is either read from a file or supplied inline.
    if (!cfg.training_file.empty()) { // training_config_refusal: one of the two, not both
        if (no_file(cfg.training_file)) {
            err = "the training file " + cfg.training_file + " is no file";
            return false;
        }
        // u8path: the path is UTF-8, and a narrow string is read in the ANSI code page on Windows
        std::ifstream in(std::filesystem::u8path(cfg.training_file), std::ios::binary);
        if (!in) {
            err = "cannot open training file: " + cfg.training_file;
            return false;
        }
        try {
            // libstdc++'s filebuf throws on a read error whatever the stream's exception mask
            params.prompt.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        } catch (const std::exception &e) {
            err = "cannot read training file " + cfg.training_file + ": " + e.what();
            return false;
        }
        if (in.bad()) {
            err = "cannot read training file: " + cfg.training_file;
            return false;
        }
    } else {
        params.prompt = cfg.training_text;
    }

    // llama_model_save_to_file() returns nothing and ignores a failed write (upstream's saver drops
    // gguf_write_to_file's bool): a run into a directory that does not exist reported success and left
    // no file. The output is tried after the inputs and before the training, which takes long, and
    // checked after the save.
    // the trained model written over the model it was trained from, or over the corpus, would destroy what
    // the run reads (the model is mapped: its truncation was a SIGBUS)
    if (jllama::same_file(cfg.output_path, cfg.model_path)) {
        err = "the output " + cfg.output_path + " is the model being trained: write the trained model to another file";
        return false;
    }
    if (jllama::same_file(cfg.output_path, cfg.training_file)) {
        err = "the output " + cfg.output_path + " is the training file: write the trained model to another file";
        return false;
    }
    const std::filesystem::path output = std::filesystem::u8path(cfg.output_path);
    {
        std::error_code ec;
        const bool existed = std::filesystem::exists(output, ec);
        std::ofstream probe(output, std::ios::binary | std::ios::app);
        if (!probe) {
            err = "cannot write the output file: " + cfg.output_path;
            return false;
        }
        probe.close();
        if (!existed) {
            std::filesystem::remove(output, ec);
        }
    }

    llama_backend_init();
    llama_numa_init(params.numa);
    // Keep RPC servers another load registered in this JVM out of this one (see rpc_support.hpp);
    // training loads no multimodal projector, so the mmproj half of the answer does not apply.
    (void)jllama::rpc::exclude_stale_devices(params.devices);

    // the loader's reason follows the message (load_error_scope.hpp)
    jllama::engine::keep_llama_log_errors();
    common_init_result_ptr llama_init;
    std::string load_reason;
    {
        jllama::engine::load_error_scope load_error;
        llama_init = common_init_from_params(params);
        load_reason = load_error.suffix();
    }
    llama_model *model = llama_init->model();
    llama_context *ctx = llama_init->context();
    if (model == nullptr) {
        err = "failed to load model for training: " + cfg.model_path + load_reason;
        return false;
    }
    if (ctx == nullptr) {
        // the model loaded and its context did not: llama_init_from_model catches what the context's
        // constructor throws (its KV cache, the reserve of its compute buffers) and returns none
        err = "failed to create the training context of " + std::to_string(params.n_ctx) + " tokens (batch " +
              std::to_string(params.n_batch) + ", ubatch " + std::to_string(params.n_ubatch) + ") for " +
              cfg.model_path + ": not enough memory? A smaller n_ctx needs less";
        return false;
    }
    // checked before the corpus is tokenized and the dataset built, which takes long for a large corpus
    if (const std::string refusal = training_batch_refusal(llama_n_ctx(ctx), llama_n_batch(ctx), llama_n_ubatch(ctx));
        !refusal.empty()) {
        err = refusal;
        return false;
    }

    std::vector<llama_token> tokens = common_tokenize(ctx, params.prompt, true);
    // llama.cpp's dataset (common_opt_dataset_init) cuts the corpus into windows of n_ctx + 1 tokens,
    // one every `stride` tokens, and counts them as (tokens - n_ctx - 1) / stride in size_t: a corpus
    // shorter than one window wrapped to a huge count, and one shorter than a window and a stride gave
    // none -- ggml asserts on either, which ended the process (the JVM). The context is the padded one
    // llama.cpp made (a multiple of 256), not the n_ctx asked for.
    // A validation split holds windows out, so the minimum also has as many windows as the split needs to
    // leave one to train on (two under the default 0.05): naming the one window of a split of 0 named a
    // corpus that was then refused again, for its split.
    const int64_t n_ctx = llama_n_ctx(ctx);
    const int64_t stride = std::max<int64_t>(1, n_ctx / 2);
    const int64_t windows = windows_for_split(params.val_split);
    const int64_t minimum = n_ctx + 1 + windows * stride;
    if (static_cast<int64_t>(tokens.size()) < minimum) {
        err = "training corpus produced too few tokens: " + std::to_string(tokens.size()) + ", need at least " +
              std::to_string(minimum) + " (windows of n_ctx + 1 = " + std::to_string(n_ctx + 1) +
              " tokens, one every " + std::to_string(stride) + " tokens, and " + std::to_string(windows) +
              (windows == 1 ? " window" : " windows") + " so that val_split " + number_text(params.val_split) +
              " leaves one to train on)";
        return false;
    }

    // freed on every way out, an exception of llama_opt_init or of an epoch included
    const dataset_ptr dataset(common_opt_dataset_init(ctx, tokens, stride));
    // a split that holds every window out leaves nothing to train on, and the run wrote the model it
    // was given as a success
    const int64_t n_windows = ggml_opt_dataset_ndata(dataset.get());
    if (static_cast<int64_t>(n_windows * (1.0f - params.val_split)) < 1) {
        err = "val_split " + std::to_string(params.val_split) + " leaves no training window of the " +
              std::to_string(n_windows) + " the corpus gives (" + std::to_string(tokens.size()) + " tokens)";
        return false;
    }

    llama_opt_params lopt_params = {
        /*n_ctx_train     =*/0,
        /*param_filter    =*/llama_opt_param_filter_all,
        /*param_filter_ud =*/nullptr,
        /*get_opt_pars    =*/common_opt_lr_pars,
        /*get_opt_pars_ud =*/&params.lr,
        /*optimizer_type  =*/params.optimizer,
    };
    try {
        llama_opt_init(ctx, model, lopt_params);
    } catch (const std::exception &e) {
        // the reserve of the training graph's compute buffers: without flash attention it holds the
        // attention of the whole context, n_ctx squared per head
        err = "fine-tuning failed: could not prepare the training graph of " + std::to_string(n_ctx) + " tokens (" +
              e.what() + "); not enough memory? A smaller n_ctx needs less";
        return false;
    }

    const int64_t idata_split = ggml_opt_dataset_ndata(dataset.get()) * (1.0f - params.val_split);

    const result_ptr result_train(ggml_opt_result_init());
    const result_ptr result_eval(ggml_opt_result_init());

    // A model whose graph needs a gradient ggml cannot compute (MUL_MAT_ID of a mixture of experts, SSM_SCAN, NORM,
    // GEGLU, ...) ended the process in ggml_build_backward_expand, and one with weight scales trained with gradients
    // off by its scales; patches/0044 stops the epoch before it and names the op through llama_opt_error. Through the
    // same error patches/0050 reports a step that failed: its buffers did not fit (the gradients and optimizer state,
    // or the compute buffers), a batch the memory could not take, an encoder, which keeps no memory.
    std::string refused;
    for (params.lr.epoch = 0; params.lr.epoch < params.lr.epochs; ++params.lr.epoch) {
        llama_opt_epoch(ctx, dataset.get(), result_train.get(), result_eval.get(), idata_split,
                        ggml_opt_epoch_callback_progress_bar, ggml_opt_epoch_callback_progress_bar);
        ggml_opt_result_reset(result_train.get());
        ggml_opt_result_reset(result_eval.get());
        if (const char *error = llama_opt_error(ctx)) {
            refused = error;
            break;
        }
    }

    if (!refused.empty()) {
        err = refused;
        return false;
    }

    // Written next to the output and renamed over it once it is whole (output_file.hpp): a save cut short
    // by the file system reported success (the saver drops gguf_write_to_file's false, and a partial file
    // passed a check for an empty one), and a file of that name that was there before was removed before the
    // save. An output such as /dev/null is written in place and not checked.
    jllama::staged_output staged(cfg.output_path);
    llama_model_save_to_file(model, staged.path().c_str());
    if (!staged.in_place() && !jllama::gguf_file_is_complete(staged.path())) {
        err = "could not write the trained model to " + cfg.output_path + " (a full disk or a file size limit?)";
        return false;
    }
    try {
        staged.commit();
    } catch (const std::exception &e) {
        err = e.what();
        return false;
    }

    // Deliberately NOT calling llama_backend_free(): other live llama contexts in this JVM
    // (e.g. an inference LlamaModel) may still depend on the initialized backend.
    return true;
}

finetune_outcome finetune_json(const std::string &config_json, std::string &err) {
    finetune_config cfg;
    try {
        const json j = json::parse(config_json);
        if (!j.is_object()) {
            throw std::invalid_argument("the configuration must be a JSON object");
        }
        cfg.model_path = config_string(j, keys::MODEL_PATH);
        cfg.training_text = config_string(j, keys::TRAINING_TEXT);
        cfg.training_file = config_string(j, keys::TRAINING_FILE);
        cfg.output_path = config_string(j, keys::OUTPUT_PATH);
        cfg.epochs = config_int(j, keys::EPOCHS, 2);
        cfg.learning_rate = config_float(j, keys::LEARNING_RATE, 1e-5f);
        cfg.lr_min = config_float(j, keys::LR_MIN, -1.0f);
        cfg.decay_epochs = config_float(j, keys::DECAY_EPOCHS, -1.0f);
        cfg.weight_decay = config_float(j, keys::WEIGHT_DECAY, 0.0f);
        cfg.optimizer = config_int(j, keys::OPTIMIZER, 0);
        cfg.n_ctx = config_int(j, keys::N_CTX, 0);
        cfg.n_gpu_layers = config_int(j, keys::N_GPU_LAYERS, -1);
        cfg.val_split = config_float(j, keys::VAL_SPLIT, 0.05f);
        cfg.n_batch = config_int(j, keys::N_BATCH, 0);
        cfg.n_ubatch = config_int(j, keys::N_UBATCH, 0);
    } catch (const std::exception &e) {
        err = std::string("invalid training config: ") + e.what();
        return finetune_outcome::refused;
    }
    if (std::string refusal = training_config_refusal(cfg); !refusal.empty()) {
        err = std::move(refusal);
        return finetune_outcome::refused;
    }
    try {
        return finetune(cfg, err) ? finetune_outcome::done : finetune_outcome::failed;
    } catch (const std::exception &e) {
        err = e.what();
    } catch (...) {
        err = "unknown C++ exception during fine-tuning";
    }
    return finetune_outcome::failed;
}

} // namespace jllama_train

// A shell over the C API (jllama_finetune): the configuration crosses as UTF-8, the outcome comes
// back as this method's return string -- "" for success, the message otherwise (never a Java
// exception, the contract LlamaTrainer relies on). Function-level backstop, not jni_guard_impl:
// this TU deliberately keeps its own nlohmann alias and never includes jni_helpers.hpp.
extern "C" JNIEXPORT jstring JNICALL Java_net_ladenthin_llama_LlamaTrainer_finetuneNative(JNIEnv *env, jclass,
                                                                                          jstring jconfig) try {
    // GetStringUTFChars hands out Modified UTF-8, which differs from UTF-8 only for U+0000 and the
    // supplementary planes. Jackson escapes U+0000 itself (a control character), and
    // TrainingParameters.toJson() escapes every other non-ASCII character as a backslash-u escape
    // (escapeNonAscii -- Jackson's default writes them raw), so the JSON read here is ASCII where
    // the two encodings differ. TrainingParametersTest and LlamaTrainerTest pin that.
    std::string config_json;
    if (jconfig != nullptr) {
        const char *c = env->GetStringUTFChars(jconfig, nullptr);
        if (c != nullptr) {
            config_json = c;
            env->ReleaseStringUTFChars(jconfig, c);
        }
    }
    if (jllama_finetune(config_json.c_str()) == JLLAMA_STATUS_OK) {
        return env->NewStringUTF(""); // empty == success
    }
    // The message quotes paths, so it is standard UTF-8 of any character (see jni_utf8.hpp).
    return new_string_utf8_impl(env, jllama_last_error());
} catch (...) {
    return env->NewStringUTF("unknown C++ exception crossed the JNI boundary");
}
