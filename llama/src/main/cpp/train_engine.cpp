// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

#include "train_engine.h"

#include "common.h"
#include "ggml-opt.h"
#include "gguf.h"
#include "llama.h"
#include "gguf_file_check.hpp"
#include "output_file.hpp"
#include "rpc_support.hpp"
#include "train_params.hpp"
#include "jllama_api.h"
#include "jni_utf8.hpp"

#include <nlohmann/json.hpp>

#include <jni.h>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

using json = nlohmann::json;

namespace jllama_train {

namespace {

// The model's trained context (<arch>.context_length) read from its GGUF, 0 when the file cannot be
// read or carries none: an n_ctx of 0 trains with it, and build_train_params has to know it before
// the load to make the whole context one ubatch.
int gguf_context_length(const std::string &path) {
    std::error_code ec;
    if (path.empty() || !std::filesystem::is_regular_file(std::filesystem::u8path(path), ec)) {
        return 0; // the load names the file
    }
    gguf_init_params ip{};
    ip.no_alloc = true;
    ip.ctx = nullptr;
    gguf_context *gguf = gguf_init_from_file(path.c_str(), ip);
    if (gguf == nullptr) {
        return 0;
    }
    int64_t length = 0;
    const int64_t arch = gguf_find_key(gguf, "general.architecture");
    if (arch >= 0 && gguf_get_kv_type(gguf, arch) == GGUF_TYPE_STRING) {
        const std::string key = std::string(gguf_get_val_str(gguf, arch)) + ".context_length";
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
    return length > 0 && length <= INT32_MAX ? static_cast<int>(length) : 0;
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
    common_params params = build_train_params(cfg, cfg.n_ctx > 0 ? 0 : gguf_context_length(cfg.model_path));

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
    if (cfg.output_path.empty()) {
        err = "output_path is required";
        return false;
    }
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

    common_init_result_ptr llama_init = common_init_from_params(params);
    llama_model *model = llama_init->model();
    llama_context *ctx = llama_init->context();
    if (model == nullptr) {
        err = "failed to load model for training: " + cfg.model_path;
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
    const int64_t n_ctx = llama_n_ctx(ctx);
    const int64_t stride = std::max<int64_t>(1, n_ctx / 2);
    const int64_t minimum = n_ctx + 1 + stride;
    if (static_cast<int64_t>(tokens.size()) < minimum) {
        err = "training corpus produced too few tokens: " + std::to_string(tokens.size()) + ", need at least " +
              std::to_string(minimum) + " (one window of n_ctx + 1 = " + std::to_string(n_ctx + 1) +
              " tokens and a stride of " + std::to_string(stride) + ")";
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

bool finetune_json(const std::string &config_json, std::string &err) {
    finetune_config cfg;
    try {
        const json j = json::parse(config_json);
        cfg.model_path = j.value(keys::MODEL_PATH, std::string());
        cfg.training_text = j.value(keys::TRAINING_TEXT, std::string());
        cfg.training_file = j.value(keys::TRAINING_FILE, std::string());
        cfg.output_path = j.value(keys::OUTPUT_PATH, std::string());
        cfg.epochs = j.value(keys::EPOCHS, 2);
        cfg.learning_rate = j.value(keys::LEARNING_RATE, 1e-5f);
        cfg.lr_min = j.value(keys::LR_MIN, -1.0f);
        cfg.decay_epochs = j.value(keys::DECAY_EPOCHS, -1.0f);
        cfg.weight_decay = j.value(keys::WEIGHT_DECAY, 0.0f);
        cfg.optimizer = j.value(keys::OPTIMIZER, 0);
        cfg.n_ctx = j.value(keys::N_CTX, 0);
        cfg.n_gpu_layers = j.value(keys::N_GPU_LAYERS, -1);
        cfg.val_split = j.value(keys::VAL_SPLIT, 0.05f);
        cfg.n_batch = j.value(keys::N_BATCH, 0);
        cfg.n_ubatch = j.value(keys::N_UBATCH, 0);
    } catch (const std::exception &e) {
        err = std::string("invalid training config: ") + e.what();
        return false;
    }
    try {
        return finetune(cfg, err);
    } catch (const std::exception &e) {
        err = e.what();
    } catch (...) {
        err = "unknown C++ exception during fine-tuning";
    }
    return false;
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
