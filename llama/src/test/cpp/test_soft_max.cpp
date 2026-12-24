// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
//
// The CPU's softmax scales a row and adds the mask in one pass into its output (b13695, upstream #26468); until
// b13694 it copied, scaled and masked the row in a work buffer, in three. Held to the rule in double -- exp(a * scale +
// slope * mask), normalised over the row -- for rows of 1 to 259 values (whole SIMD blocks and a rest), without a mask,
// with an F32 and an F16 one that also masks values out with -inf, with ALiBi's slope per head (max_bias), out of place
// and in place, on 1 and 3 threads. Coverage of the new kernel; red with the rest after the last whole block left out,
// and with the mask taken without its slope.

#include "ggml-cpu.h"
#include "ggml.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <ostream>
#include <string>
#include <vector>

#include "llama_direct_support.hpp"

namespace {

using namespace jllama_test;

struct soft_max_case {
    int mask; // -1 none, else the mask's ggml_type
    float max_bias;
    bool inplace;
    int n_threads;
};

std::string label(const soft_max_case &c) {
    return std::string(c.mask < 0 ? "nomask" : ggml_type_name(static_cast<ggml_type>(c.mask))) +
           (c.max_bias > 0.0f ? "_alibi" : "") + (c.inplace ? "_inplace" : "") + "_t" + std::to_string(c.n_threads);
}

void PrintTo(const soft_max_case &c, std::ostream *os) { *os << label(c); }

class SoftMax : public ::testing::TestWithParam<soft_max_case> {};

TEST_P(SoftMax, EveryRowIsTheRule) {
    const soft_max_case c = GetParam();
    constexpr int64_t N_ROWS = 5, N_HEAD = 6;
    constexpr float SCALE = 0.75f;
    for (const int64_t n : {1, 7, 8, 16, 31, 32, 33, 64, 100, 128, 259}) {
        SCOPED_TRACE("rows of " + std::to_string(n));
        const ggml_context_ptr owner = cpu_context(16u * 1024 * 1024);
        ggml_context *ctx = owner.get();
        ASSERT_NE(ctx, nullptr);
        ggml_tensor *a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, N_ROWS, N_HEAD);
        auto *ad = static_cast<float *>(a->data);
        std::vector<double> in(static_cast<size_t>(ggml_nelements(a)));
        for (size_t i = 0; i < in.size(); ++i) {
            ad[i] = static_cast<float>((static_cast<int>(i * 37 % 101) - 50)) * 0.125f;
            in[i] = ad[i];
        }
        ggml_tensor *mask = nullptr;
        std::vector<double> bias(static_cast<size_t>(n * N_ROWS), 0.0);
        if (c.mask >= 0) {
            mask = ggml_new_tensor_2d(ctx, static_cast<ggml_type>(c.mask), n, N_ROWS);
            for (size_t i = 0; i < bias.size(); ++i) {
                // the first value of a row is never masked out, so every row has a sum
                const bool out = i % static_cast<size_t>(n) != 0 && i % 5 == 3;
                const float v = out ? -std::numeric_limits<float>::infinity() : -0.25f * static_cast<float>(i % 9);
                bias[i] = v;
                if (c.mask == GGML_TYPE_F32) {
                    static_cast<float *>(mask->data)[i] = v;
                } else {
                    static_cast<ggml_fp16_t *>(mask->data)[i] = ggml_fp32_to_fp16(v);
                }
            }
        }
        ggml_tensor *out = c.inplace ? ggml_soft_max_ext_inplace(ctx, a, mask, SCALE, c.max_bias)
                                     : ggml_soft_max_ext(ctx, a, mask, SCALE, c.max_bias);
        ASSERT_EQ(compute_on_cpu(ctx, out, c.n_threads), GGML_STATUS_SUCCESS);
        const auto *od = static_cast<const float *>(out->data);
        // ALiBi's slopes: of the largest power of two of heads, then the odd ones of twice as many
        const int n_pow = 1 << static_cast<int>(std::floor(std::log2(static_cast<double>(N_HEAD))));
        for (int64_t h = 0; h < N_HEAD; ++h) {
            const double slope = c.max_bias <= 0.0f ? 1.0
                                 : h < n_pow ? std::pow(std::pow(2.0, -c.max_bias / n_pow), static_cast<double>(h + 1))
                                             : std::pow(std::pow(2.0, -c.max_bias / 2.0 / n_pow),
                                                        static_cast<double>(2 * (h - n_pow) + 1));
            for (int64_t r = 0; r < N_ROWS; ++r) {
                std::vector<double> e(static_cast<size_t>(n));
                double max = -std::numeric_limits<double>::infinity();
                for (int64_t i = 0; i < n; ++i) {
                    const size_t at = static_cast<size_t>((h * N_ROWS + r) * n + i);
                    e[static_cast<size_t>(i)] = in[at] * SCALE + slope * bias[static_cast<size_t>(r * n + i)];
                    max = std::max(max, e[static_cast<size_t>(i)]);
                }
                double sum = 0.0;
                for (double &v : e) {
                    v = std::exp(v - max);
                    sum += v;
                }
                for (int64_t i = 0; i < n; ++i) {
                    ASSERT_NEAR(od[(h * N_ROWS + r) * n + i], e[static_cast<size_t>(i)] / sum, 2e-6)
                        << "head " << h << ", row " << r << ", value " << i;
                }
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(Rows, SoftMax,
                         ::testing::Values(soft_max_case{-1, 0.0f, false, 1}, soft_max_case{-1, 0.0f, true, 3},
                                           soft_max_case{GGML_TYPE_F32, 0.0f, false, 1},
                                           soft_max_case{GGML_TYPE_F32, 0.0f, true, 3},
                                           soft_max_case{GGML_TYPE_F32, 8.0f, false, 3},
                                           soft_max_case{GGML_TYPE_F16, 0.0f, false, 3},
                                           soft_max_case{GGML_TYPE_F16, 8.0f, true, 1}),
                         [](const ::testing::TestParamInfo<soft_max_case> &info) { return label(info.param); });

} // namespace
