// SPDX-FileCopyrightText: 2026 Bernard Ladenthin
//
// SPDX-License-Identifier: MIT

#pragma once

// Whether a GGUF file a writer of llama.cpp reported nothing about is whole. llama_model_save_to_file()
// returns nothing (its saver drops gguf_write_to_file's bool), so a write the file system cut short -- a
// full disk, a file size limit -- looked like a success: the header was there, the tensor data was not.
// The reader with no_alloc reads the header and the tensor infos only and does not compare them with the
// file's size, so this does. (llama-quant's stream throws on a failed write: the quantizer needs no check.)

#include "gguf.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <system_error>

namespace jllama {

inline bool gguf_file_is_complete(const std::string &path) {
    gguf_init_params params = {/*no_alloc =*/true, /*ctx =*/nullptr};
    gguf_context *ctx = gguf_init_from_file(path.c_str(), params);
    if (ctx == nullptr) {
        return false;
    }
    uint64_t needed = gguf_get_data_offset(ctx);
    const int64_t n_tensors = gguf_get_n_tensors(ctx);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const uint64_t end = gguf_get_data_offset(ctx) + gguf_get_tensor_offset(ctx, i) + gguf_get_tensor_size(ctx, i);
        needed = end > needed ? end : needed;
    }
    gguf_free(ctx);
    std::error_code ec;
    const auto size = std::filesystem::file_size(std::filesystem::u8path(path), ec);
    return !ec && static_cast<uint64_t>(size) >= needed;
}

} // namespace jllama
