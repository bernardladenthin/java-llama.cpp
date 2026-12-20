// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
//
// The CPU's flash attention accumulates V in F32 (b12309, upstream #29810). It sums the values of every key,
// weighted by exp(score - max), before it divides by the sum of the weights, and an F16 accumulator overflowed
// once that sum passed 65504: an F16 V cache of large activations gave inf. Here every key scores the same, so
// each value enters the sum with weight 1: sixteen values of 40000 sum to 640000, and the output is their mean,
// 40000 -- an F16 accumulator gives inf. One query row over 16 keys (the kernel that walks the keys one at a
// time), one row over 512 keys (from 512 keys a single row takes use_split_kv_path: the keys are split between the
// threads, one chunk on one thread, and the partial sums are combined) and 64 rows (the tiled kernel), each on 1
// and 4 threads.
// Coverage: the F16 accumulator is gone at this tag; the test is red with the accumulator rounded through F16
// after every key, and the 512-key rows with the combined partial sums rounded through F16.

#include "ggml-cpu.h"
#include "ggml.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <ostream>
#include <string>
#include <vector>

namespace {

struct fa_case {
    int64_t n_q;
    int64_t n_kv;
    int n_threads;
};

// googletest prints a parameter without a printer as its bytes, the struct's padding included
void PrintTo(const fa_case &c, std::ostream *os) { *os << "q" << c.n_q << " kv" << c.n_kv << " t" << c.n_threads; }

class FlashAttnAccumulation : public ::testing::TestWithParam<fa_case> {};

TEST_P(FlashAttnAccumulation, ASumOfValuesBeyondF16IsAveragedRight) {
    const fa_case c = GetParam();
    const int64_t D = 64;
    const int64_t n_kv = c.n_kv;
    const int64_t n_head = 2;
    const float value = 40000.0f;
    ggml_init_params ip = {32u * 1024 * 1024, nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);
    ggml_tensor *q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, c.n_q, n_head);
    ggml_tensor *k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, n_kv, n_head);
    ggml_tensor *v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, n_kv, n_head);
    auto *qd = static_cast<float *>(q->data);
    for (int64_t i = 0; i < ggml_nelements(q); ++i) {
        qd[i] = 0.0f; // every key scores 0
    }
    auto *kd = static_cast<ggml_fp16_t *>(k->data);
    auto *vd = static_cast<ggml_fp16_t *>(v->data);
    for (int64_t i = 0; i < ggml_nelements(k); ++i) {
        kd[i] = ggml_fp32_to_fp16(static_cast<float>((i % 7) - 3) * 0.25f);
        vd[i] = ggml_fp32_to_fp16(value);
    }
    ggml_tensor *out = ggml_flash_attn_ext(ctx, q, k, v, nullptr, 1.0f / std::sqrt(static_cast<float>(D)), 0.0f, 0.0f);
    ggml_cgraph *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ASSERT_EQ(ggml_graph_compute_with_ctx(ctx, gf, c.n_threads), GGML_STATUS_SUCCESS);
    ASSERT_EQ(out->type, GGML_TYPE_F32);
    const auto *od = static_cast<const float *>(out->data);
    int wrong = 0;
    for (int64_t i = 0; i < ggml_nelements(out); ++i) {
        if (!(std::fabs(od[i] - value) <= 1.0f)) {
            if (wrong++ == 0) {
                ADD_FAILURE() << "element " << i << " is " << od[i] << ", the mean of the values is " << value;
            }
        }
    }
    EXPECT_EQ(wrong, 0) << "of " << ggml_nelements(out);
    ggml_free(ctx);
}

INSTANTIATE_TEST_SUITE_P(Rows, FlashAttnAccumulation,
                         ::testing::Values(fa_case{1, 16, 1}, fa_case{1, 16, 4}, fa_case{1, 512, 1}, fa_case{1, 512, 4},
                                           fa_case{64, 16, 1}, fa_case{64, 16, 4}),
                         [](const ::testing::TestParamInfo<fa_case> &info) {
                             return "q" + std::to_string(info.param.n_q) + "_kv" + std::to_string(info.param.n_kv) +
                                    "_t" + std::to_string(info.param.n_threads);
                         });

// b13355 (upstream #33664): from 64 query rows the tiled kernel takes quantized and asymmetric K/V too, converting
// each K and V row to F32 (until b13354 they took the kernel that walks the keys one at a time and quantizes the query
// to the K type's dot-product type). Every output is held to a double-precision attention over the dequantized K and
// V, with a causal mask, over 80 keys (a full tile of 64 and a partial one), to 1e-5: the tiled kernel is 2e-7 off,
// the one-row kernel with a quantized K 7e-4 (measured at 63 query rows, which it takes) -- the K/V pairs with a
// quantized K are red on the kernel they took before.
struct fa_quant_case {
    ggml_type k_type;
    ggml_type v_type;
    int n_threads;
};

void PrintTo(const fa_quant_case &c, std::ostream *os) {
    *os << ggml_type_name(c.k_type) << "_" << ggml_type_name(c.v_type) << "_t" << c.n_threads;
}

class FlashAttnQuantizedKv : public ::testing::TestWithParam<fa_quant_case> {};

TEST_P(FlashAttnQuantizedKv, TheTiledKernelComputesTheAttentionOverTheDequantizedValues) {
    const fa_quant_case c = GetParam();
    const int64_t D = 64;
    const int64_t n_q = 64;
    const int64_t n_kv = 80;
    const int64_t n_head = 2;
    ggml_init_params ip = {64u * 1024 * 1024, nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);
    ggml_tensor *q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, n_q, n_head);
    ggml_tensor *k = ggml_new_tensor_3d(ctx, c.k_type, D, n_kv, n_head);
    ggml_tensor *v = ggml_new_tensor_3d(ctx, c.v_type, D, n_kv, n_head);
    ggml_tensor *mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, n_q);
    const auto value = [](int64_t i, int salt) { return static_cast<float>(((i * 37 + salt * 11) % 23) - 11) / 8.0f; };
    auto *qd = static_cast<float *>(q->data);
    for (int64_t i = 0; i < ggml_nelements(q); ++i) {
        qd[i] = value(i, 1) / 4.0f;
    }
    std::vector<float> kf(ggml_nelements(k)), vf(ggml_nelements(v));
    for (int64_t i = 0; i < ggml_nelements(k); ++i) {
        kf[i] = value(i, 2);
        vf[i] = value(i, 3);
    }
    const auto fill = [](ggml_tensor *t, const std::vector<float> &src) {
        if (t->type == GGML_TYPE_F16) {
            ggml_fp32_to_fp16_row(src.data(), static_cast<ggml_fp16_t *>(t->data), ggml_nelements(t));
        } else {
            ggml_quantize_chunk(t->type, src.data(), t->data, 0, ggml_nrows(t), t->ne[0], nullptr);
        }
    };
    fill(k, kf);
    fill(v, vf);
    // the reference reads what the tensors hold
    std::vector<float> kd(kf.size()), vd(vf.size());
    ggml_get_type_traits(c.k_type)->to_float(k->data, kd.data(), static_cast<int64_t>(kd.size()));
    ggml_get_type_traits(c.v_type)->to_float(v->data, vd.data(), static_cast<int64_t>(vd.size()));
    auto *md = static_cast<ggml_fp16_t *>(mask->data);
    const int64_t offset = n_kv - n_q; // query i sees the keys up to offset + i
    for (int64_t i = 0; i < n_q; ++i) {
        for (int64_t j = 0; j < n_kv; ++j) {
            md[i * n_kv + j] = ggml_fp32_to_fp16(j <= offset + i ? 0.0f : -INFINITY);
        }
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    ggml_tensor *out = ggml_flash_attn_ext(ctx, q, k, v, mask, scale, 0.0f, 0.0f);
    ggml_cgraph *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ASSERT_EQ(ggml_graph_compute_with_ctx(ctx, gf, c.n_threads), GGML_STATUS_SUCCESS);
    // the output is permuted: [D, n_head, n_q]
    const auto *od = static_cast<const float *>(out->data);
    double worst = 0.0;
    for (int64_t h = 0; h < n_head; ++h) {
        for (int64_t i = 0; i < n_q; ++i) {
            std::vector<double> w(n_kv, 0.0);
            double m = -INFINITY;
            for (int64_t j = 0; j <= offset + i; ++j) {
                double s = 0.0;
                for (int64_t d = 0; d < D; ++d) {
                    s += static_cast<double>(qd[(h * n_q + i) * D + d]) * kd[(h * n_kv + j) * D + d];
                }
                w[j] = s * scale;
                m = std::max(m, w[j]);
            }
            double sum = 0.0;
            for (int64_t j = 0; j <= offset + i; ++j) {
                w[j] = std::exp(w[j] - m);
                sum += w[j];
            }
            for (int64_t d = 0; d < D; ++d) {
                double expected = 0.0;
                for (int64_t j = 0; j <= offset + i; ++j) {
                    expected += w[j] * vd[(h * n_kv + j) * D + d];
                }
                expected /= sum;
                const double got = od[(i * n_head + h) * D + d];
                worst = std::max(worst, std::fabs(got - expected));
            }
        }
    }
    EXPECT_LT(worst, 1e-5) << "the largest difference to the double-precision attention";
    ggml_free(ctx);
}

INSTANTIATE_TEST_SUITE_P(Types, FlashAttnQuantizedKv,
                         ::testing::Values(fa_quant_case{GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 1},
                                           fa_quant_case{GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 4},
                                           fa_quant_case{GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, 1},
                                           fa_quant_case{GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, 4},
                                           fa_quant_case{GGML_TYPE_F16, GGML_TYPE_Q8_0, 1},
                                           fa_quant_case{GGML_TYPE_Q8_0, GGML_TYPE_F16, 1}),
                         [](const ::testing::TestParamInfo<fa_quant_case> &info) {
                             return std::string(ggml_type_name(info.param.k_type)) + "_" +
                                    ggml_type_name(info.param.v_type) + "_t" + std::to_string(info.param.n_threads);
                         });

} // namespace
