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

#include <cmath>
#include <cstdint>
#include <ostream>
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

} // namespace
