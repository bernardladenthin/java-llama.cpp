// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
//
// Matrix multiplications over weights that carry a scale of their own (llama.cpp b12818, #28898): NVFP4 and
// FP8 E4M3 weights, which ggml multiplies by a weight scale -- a single value, one per output channel, one per
// expert or one per channel of each expert -- after the matmul (ggml_mul_mat_ext, ggml_mul_mat_id_ext).
//
// The model-level tests (CApiInkling2's NVFP4 experts, CApiFp8Weights) compare a file with its scales against
// one with the scales folded into the weights. Such a comparison cannot see an error both files share: a wrong
// decode of the UE4M3 block scale, or a factor in the dot product, is the same for every expert. The tests here
// hold ggml to the format itself instead:
//
//   * the weights are decoded by a decoder of this file, written from the layout llama.cpp's converter writes
//     (conversion/inkling2.py, _repack_nvfp4_rows: four UE4M3 scales per 64 values, then per 16 values 8 bytes
//     whose low nibble is value j and high nibble value 8 + j, E2M1 with the sign in bit 3; FP8 E4M3 as OCP
//     defines it), which must agree with ggml's to_float bit for bit and lie close to the values quantized;
//   * the matmuls are held to a double-precision product of those decoded weights, the activations and the
//     scales. The activations are multiples of 2^-7 below 128 * 2^-7 with one peak of 127 * 2^-7 per 32
//     values, which Q8_0 (NVFP4's activation type) holds exactly, so the reference is exact and the
//     tolerance only covers float summation.

#include "ggml-cpu.h"
#include "ggml.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int64_t K = 256;      // row length: four NVFP4 blocks, eight Q8_0 blocks
constexpr int64_t N = 24;       // output channels per matrix
constexpr int64_t N_EXPERT = 4; // experts

double e4m3(uint8_t b) {
    const int e = (b >> 3) & 0xF;
    const int m = b & 7;
    const double v = e == 0 ? std::ldexp(m / 8.0, -6) : std::ldexp(1.0 + m / 8.0, e - 7);
    return (b & 0x80) != 0 ? -v : v;
}

double e2m1(uint8_t code) {
    static const double values[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    return (code & 8) != 0 ? -values[code & 7] : values[code & 7];
}

// One row of NVFP4 bytes as the converter lays it out.
std::vector<double> decode_nvfp4(const uint8_t *row, int64_t n) {
    std::vector<double> out(n);
    for (int64_t b = 0; b < n / 64; ++b) {
        const uint8_t *block = row + b * 36;
        for (int s = 0; s < 4; ++s) {
            const double scale = e4m3(block[s] & 0x7F); // UE4M3: the converter refuses a sign bit
            for (int j = 0; j < 8; ++j) {
                const uint8_t byte = block[4 + s * 8 + j];
                out[b * 64 + s * 16 + j] = e2m1(byte & 0xF) * scale;
                out[b * 64 + s * 16 + 8 + j] = e2m1(byte >> 4) * scale;
            }
        }
    }
    return out;
}

std::vector<double> decode(ggml_type type, const uint8_t *row, int64_t n) {
    if (type == GGML_TYPE_NVFP4) {
        return decode_nvfp4(row, n);
    }
    std::vector<double> out(n);
    for (int64_t i = 0; i < n; ++i) {
        out[i] = e4m3(row[i]);
    }
    return out;
}

struct Weights {
    std::vector<float> source;  // the values quantized, n_matrix * N rows of K
    std::vector<uint8_t> bytes; // ggml's quantization of them
    std::vector<double> value;  // the bytes decoded here
};

Weights quantized(ggml_type type, int64_t rows, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    Weights w;
    w.source.resize(rows * K);
    for (float &v : w.source) {
        v = 0.4f * dist(rng); // UE4M3 block scales of these are normal numbers
    }
    w.bytes.resize(ggml_row_size(type, K) * rows);
    ggml_quantize_chunk(type, w.source.data(), w.bytes.data(), 0, rows, K, nullptr);
    for (int64_t r = 0; r < rows; ++r) {
        const std::vector<double> row = decode(type, w.bytes.data() + r * ggml_row_size(type, K), K);
        w.value.insert(w.value.end(), row.begin(), row.end());
    }
    return w;
}

// Activations Q8_0 holds exactly: multiples of 2^-7 of magnitude at most 127 * 2^-7, one of them the peak in
// every block of 32, so the block scale is 2^-7 and every quant the integer.
std::vector<float> activations(int64_t rows, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> q(-127, 127);
    std::vector<float> x(rows * K);
    for (int64_t i = 0; i < rows * K; ++i) {
        x[i] = std::ldexp(static_cast<float>(i % 32 == 7 ? (i % 64 < 32 ? 127 : -127) : q(rng)), -7);
    }
    return x;
}

double dot(const double *w, const float *x) {
    double sum = 0.0;
    for (int64_t k = 0; k < K; ++k) {
        sum += w[k] * static_cast<double>(x[k]);
    }
    return sum;
}

void expect_close(const std::vector<float> &actual, const std::vector<double> &expected, const std::string &what) {
    ASSERT_EQ(actual.size(), expected.size()) << what;
    double scale = 0.0;
    for (double v : expected) {
        scale = std::max(scale, std::fabs(v));
    }
    ASSERT_GT(scale, 0.0) << what;
    size_t worst = 0;
    double worst_diff = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double diff = std::isfinite(actual[i]) ? std::fabs(actual[i] - expected[i]) : INFINITY;
        if (!(diff <= worst_diff)) {
            worst_diff = diff;
            worst = i;
        }
    }
    EXPECT_LE(worst_diff, 1e-5 * scale) << what << ": element " << worst << " is " << actual[worst]
                                        << ", the reference " << expected[worst];
}

// The weight scales of every shape the matmul accepts.
enum class ScaleShape { TENSOR, CHANNEL, EXPERT, CHANNEL_AND_EXPERT };

const char *shape_name(ScaleShape shape) {
    switch (shape) {
    case ScaleShape::TENSOR:
        return "one value";
    case ScaleShape::CHANNEL:
        return "one per channel";
    case ScaleShape::EXPERT:
        return "one per expert";
    case ScaleShape::CHANNEL_AND_EXPERT:
        return "one per channel of each expert";
    }
    return "?";
}

// The scales of `shape` (indexed [channel + N * expert], or [expert], or [0]) and the value one applies to
// output channel n of expert e.
std::vector<float> scales_of(ScaleShape shape) {
    switch (shape) {
    case ScaleShape::TENSOR:
        return {0.75f};
    case ScaleShape::CHANNEL: {
        std::vector<float> s(N);
        for (int64_t n = 0; n < N; ++n) {
            s[n] = 0.25f + 0.125f * static_cast<float>(n % 13);
        }
        return s;
    }
    case ScaleShape::EXPERT:
        return {0.5f, 3.0f, 1.25f, 7.0f};
    case ScaleShape::CHANNEL_AND_EXPERT: {
        std::vector<float> s(N * N_EXPERT);
        for (int64_t i = 0; i < N * N_EXPERT; ++i) {
            s[i] = 0.25f + 0.1875f * static_cast<float>((i * 7) % 17);
        }
        return s;
    }
    }
    return {};
}

double scale_at(ScaleShape shape, const std::vector<float> &s, int64_t n, int64_t e) {
    switch (shape) {
    case ScaleShape::TENSOR:
        return s[0];
    case ScaleShape::CHANNEL:
        return s[n];
    case ScaleShape::EXPERT:
        return s[e];
    case ScaleShape::CHANNEL_AND_EXPERT:
        return s[n + N * e];
    }
    return 0.0;
}

ggml_tensor *scale_tensor(ggml_context *ctx, ScaleShape shape, const std::vector<float> &s) {
    ggml_tensor *t = shape == ScaleShape::CHANNEL_AND_EXPERT
                         ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, N_EXPERT)
                         : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, static_cast<int64_t>(s.size()));
    std::memcpy(t->data, s.data(), s.size() * sizeof(float));
    return t;
}

std::vector<float> compute(ggml_context *ctx, ggml_tensor *out, int n_threads) {
    ggml_cgraph *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    EXPECT_EQ(ggml_graph_compute_with_ctx(ctx, gf, n_threads), GGML_STATUS_SUCCESS);
    return std::vector<float>(static_cast<const float *>(out->data),
                              static_cast<const float *>(out->data) + ggml_nelements(out));
}

class ScaledWeights : public testing::TestWithParam<ggml_type> {};

TEST_P(ScaledWeights, TheBytesDecodeAsTheConverterLaysThemOutAndHoldTheValuesQuantized) {
    const ggml_type type = GetParam();
    if (type == GGML_TYPE_NVFP4) {
        ASSERT_EQ(ggml_blck_size(type), 64);
        ASSERT_EQ(ggml_type_size(type), 36u);
    } else {
        ASSERT_EQ(ggml_blck_size(type), 1);
        ASSERT_EQ(ggml_type_size(type), 1u);
    }
    const int64_t rows = N * N_EXPERT;
    const Weights w = quantized(type, rows, 11);
    std::vector<float> ggml_value(rows * K);
    ggml_get_type_traits(type)->to_float(w.bytes.data(), ggml_value.data(), rows * K);
    int differ = 0;
    for (int64_t i = 0; i < rows * K; ++i) {
        differ += static_cast<float>(w.value[i]) != ggml_value[i];
    }
    EXPECT_EQ(differ, 0) << "ggml's to_float decodes " << differ << " values otherwise than the format";

    // and the decoded values are the ones quantized, up to the format's rounding: within the widest gap of
    // E2M1 times the block scale (2 x, so 1 x either way), or within an E4M3 mantissa step
    double worst = 0.0;
    for (int64_t i = 0; i < rows * K; ++i) {
        const double x = w.source[i];
        double allowed = 0.0;
        if (type == GGML_TYPE_NVFP4) {
            const int64_t sub = i / 16;
            double peak = 0.0;
            for (int64_t j = sub * 16; j < sub * 16 + 16; ++j) {
                peak = std::max(peak, std::fabs(static_cast<double>(w.source[j])));
            }
            allowed = peak / 6.0 * 1.0625 + 1e-9; // one block scale, rounded to E4M3
        } else {
            allowed = std::max(std::fabs(x) / 16.0, std::ldexp(1.0, -10));
        }
        worst = std::max(worst, std::fabs(w.value[i] - x) / allowed);
    }
    EXPECT_LE(worst, 1.0) << "a value lies farther from its source than the format's rounding allows";
}

TEST_P(ScaledWeights, AMatmulWithAWeightScaleIsTheScaledProductOfTheDecodedWeights) {
    const ggml_type type = GetParam();
    const Weights w = quantized(type, N, 12);
    const int64_t n_tokens = 5;
    const std::vector<float> x = activations(n_tokens, 13);
    for (ScaleShape shape : {ScaleShape::TENSOR, ScaleShape::CHANNEL}) {
        const std::vector<float> s = scales_of(shape);
        std::vector<double> expected(n_tokens * N);
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t n = 0; n < N; ++n) {
                expected[t * N + n] = scale_at(shape, s, n, 0) * dot(&w.value[n * K], &x[t * K]);
            }
        }
        for (int n_threads : {1, 3}) {
            ggml_init_params ip = {8u * 1024 * 1024, nullptr, false};
            ggml_context *ctx = ggml_init(ip);
            ggml_tensor *weight = ggml_new_tensor_2d(ctx, type, K, N);
            std::memcpy(weight->data, w.bytes.data(), w.bytes.size());
            ggml_tensor *input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, n_tokens);
            std::memcpy(input->data, x.data(), x.size() * sizeof(float));
            ggml_tensor *out = ggml_mul_mat_ext(ctx, weight, input, scale_tensor(ctx, shape, s), nullptr);
            expect_close(compute(ctx, out, n_threads), expected,
                         std::string(shape_name(shape)) + ", " + std::to_string(n_threads) + " thread(s)");
            ggml_free(ctx);
        }
    }
}

TEST_P(ScaledWeights, AnExpertMatmulWithAWeightScaleIsTheScaledProductOfEachTokensExperts) {
    const ggml_type type = GetParam();
    const Weights w = quantized(type, N * N_EXPERT, 14);
    // ids[token][slot]: every expert, an expert twice in one token, a slot of -1 (its row stays zero)
    const std::vector<std::vector<int32_t>> ids = {{0, 3}, {1, 2}, {3, 3}, {2, -1}, {0, 1}, {2, 0}};
    const int64_t n_tokens = static_cast<int64_t>(ids.size());
    const int64_t n_used = 2;
    for (bool row_per_slot : {false, true}) {
        const int64_t ne11 = row_per_slot ? n_used : 1;
        const std::vector<float> x = activations(ne11 * n_tokens, 15);
        for (ScaleShape shape : {ScaleShape::TENSOR, ScaleShape::EXPERT, ScaleShape::CHANNEL_AND_EXPERT}) {
            const std::vector<float> s = scales_of(shape);
            std::vector<double> expected(n_tokens * n_used * N, 0.0);
            for (int64_t t = 0; t < n_tokens; ++t) {
                for (int64_t slot = 0; slot < n_used; ++slot) {
                    const int32_t e = ids[t][slot];
                    if (e < 0) {
                        continue;
                    }
                    const float *row = &x[(t * ne11 + (row_per_slot ? slot : 0)) * K];
                    for (int64_t n = 0; n < N; ++n) {
                        expected[(t * n_used + slot) * N + n] =
                            scale_at(shape, s, n, e) * dot(&w.value[(e * N + n) * K], row);
                    }
                }
            }
            for (int n_threads : {1, 3}) {
                ggml_init_params ip = {8u * 1024 * 1024, nullptr, false};
                ggml_context *ctx = ggml_init(ip);
                ggml_tensor *weight = ggml_new_tensor_3d(ctx, type, K, N, N_EXPERT);
                std::memcpy(weight->data, w.bytes.data(), w.bytes.size());
                ggml_tensor *input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, ne11, n_tokens);
                std::memcpy(input->data, x.data(), x.size() * sizeof(float));
                ggml_tensor *routing = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);
                for (int64_t t = 0; t < n_tokens; ++t) {
                    for (int64_t slot = 0; slot < n_used; ++slot) {
                        static_cast<int32_t *>(routing->data)[t * n_used + slot] = ids[t][slot];
                    }
                }
                ggml_tensor *out =
                    ggml_mul_mat_id_ext(ctx, weight, input, routing, scale_tensor(ctx, shape, s), nullptr);
                expect_close(compute(ctx, out, n_threads), expected,
                             std::string(shape_name(shape)) +
                                 (row_per_slot ? ", a row per slot, " : ", a row per token, ") +
                                 std::to_string(n_threads) + " thread(s)");
                ggml_free(ctx);
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(Types, ScaledWeights, testing::Values(GGML_TYPE_NVFP4, GGML_TYPE_F8_E4M3),
                         [](const testing::TestParamInfo<ggml_type> &info) {
                             return std::string(ggml_type_name(info.param));
                         });

} // namespace
