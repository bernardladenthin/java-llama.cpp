// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

struct ggml_tensor;

// Computing an importance matrix: what upstream's llama-imatrix tool does, as a library function.
// The model reads a calibration text chunk by chunk, and for every weight matrix of its layers the
// squared activations that enter it are summed per column. The quantizer (jllama::engine::quantize
// with an imatrix path) weighs its rounding error with those sums; the IQ1, IQ2, IQ3_XS, IQ3_XXS and
// Q2_K_S file types cannot be written without them.
namespace jllama::imatrix {

struct options {
    int chunk_size = 512; // tokens per chunk, the context the model is run with; at least 16
    int max_chunks = 0;   // 0: every whole chunk of the text
    int n_threads = 0;    // <= 0: the physical cores, as llama.cpp's tools take them (thread_count)
    int n_gpu_layers = 0; // layers to offload
    // Called on the calling thread after every chunk with the fraction done; false stops the run,
    // which then throws and writes nothing. Null: no report.
    bool (*progress)(float fraction, void *user_data) = nullptr;
    void *progress_user_data = nullptr;
};

// The threads a run computes on: the requested count, or with none (<= 0) the physical cores, which
// llama.cpp's own tools take (common_cpu_get_num_math through postprocess_cpu_params). A context's
// default, which the run had before, is 4 threads whatever the machine.
inline int thread_count(int requested, int physical_cores) { return requested > 0 ? requested : physical_cores; }

// Writes the importance matrix of the model at model_path over the text in text_path to output_path
// (GGUF, the format llama-imatrix writes and llama-quantize reads) and returns the number of chunks
// it was computed over. Throws std::runtime_error naming what failed.
int compute(const std::string &model_path, const std::string &text_path, const std::string &output_path,
            const options &opts);

// Adds up importance matrices of one model, computed over different texts, into the one at
// output_path (GGUF), as llama-imatrix does with several --in-file and no text. The inputs are GGUF
// or the legacy binary format (which is thereby converted); they must have been computed with the
// same chunk size. With legacy_format the result is written in the legacy binary format instead,
// for a tool that reads only that. Returns the number of chunks the result stands for. Throws
// std::runtime_error naming the file that could not be read or does not fit.
int merge(const std::vector<std::string> &input_paths, const std::string &output_path, bool legacy_format);

// What makes the importance matrix at `path` unreadable for llama.cpp's loader (common_imatrix_load) without
// it failing safely, or "" when nothing does: a GGUF file is read with the metadata only. The loader reads a
// metadata number with gguf_get_val_u32, which ends the process on another type, and the column means
// (.in_sum) as F32 whatever their type (a heap over-read), and an entry whose sums are no whole number of
// matrices made the merge write through a pointer the file chose. Every reader of an importance matrix asks
// this first; a file that is no GGUF (the legacy format) is left to the loader.
std::string file_refusal(const std::string &path);

namespace testing {
// The collection alone, for the tests: hands every node (MUL_MAT or MUL_MAT_ID, its sources in host
// memory) to a collector in order, as the scheduler's callback does, writes the counts it kept per
// weight name and returns its error, "" when there is none.
std::string collect_nodes(const std::vector<ggml_tensor *> &nodes, std::map<std::string, std::vector<int64_t>> &counts);
} // namespace testing

} // namespace jllama::imatrix
