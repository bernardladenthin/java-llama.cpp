// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
//
// DeepSeek-V4's hyper-connection ops on the CPU, F32 and BF16 (b13144, upstream #34062).
//
//   hc_pre:       result[i, t] = sum_h x[i, h, t] * weights[h, t]
//   hc_pre_gated: result[i, t] = scale * sum_h x[i, h, t] * sigmoid(gate[i, h, t])
//   hc_post:      result[i, dst, t] = x[i, t] * post[dst, t] + sum_src residual[i, src, t] * comb[dst, src, t]
//                 (comb == NULL: + residual[i, dst, t])
//
// Until b13143 the ops took F32 only (a BF16 input was a GGML_ASSERT at graph construction). Since b13144 they take
// BF16 too, accumulate in float and store the result in the input type. The F32 result is held to the rule in
// double; the BF16 result, over the same values (all representable in BF16), must be the F32 result rounded to
// BF16 -- both instantiations convert to the same floats and run the same accumulation. ZONOS3's routed residuals
// reach the F32 hc_pre through a model (CApiZonos3); the gated hc_pre and hc_post have no caller in this project.

#include "ggml-cpu.h"
#include "ggml.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace {

enum class hc_op { pre, pre_gated, post, post_identity };

struct hc_case {
    hc_op op;
    int threads;
    std::string name;
};

constexpr int64_t N_EMBD = 17; // more than the threads, with a rest
constexpr int64_t HC = 4;
constexpr int64_t N_TOKENS = 3;
constexpr float GATE_SCALE = 0.5f;

// a value of the grid of multiples of 1/8 in [-2, 2], all representable in BF16
float grid(int64_t i, int salt) { return static_cast<float>(((i * 7 + salt * 13) % 33) - 16) / 8.0f; }

ggml_tensor *tensor(ggml_context *ctx, ggml_type type, const std::vector<int64_t> &ne, int salt) {
    ggml_tensor *t = ggml_new_tensor(ctx, type, static_cast<int>(ne.size()), ne.data());
    for (int64_t i = 0; i < ggml_nelements(t); ++i) {
        const float v = grid(i, salt);
        if (type == GGML_TYPE_F32) {
            static_cast<float *>(t->data)[i] = v;
        } else {
            static_cast<ggml_bf16_t *>(t->data)[i] = ggml_fp32_to_bf16(v);
        }
    }
    return t;
}

// the op over inputs of one type, computed on the CPU; the result as floats and its type
std::vector<float> compute(const hc_case &c, ggml_type type, ggml_type *result_type) {
    ggml_init_params ip = {16u * 1024 * 1024, nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    ggml_tensor *out = nullptr;
    switch (c.op) {
    case hc_op::pre:
        out = ggml_dsv4_hc_pre(ctx, tensor(ctx, type, {N_EMBD, HC, N_TOKENS}, 1), tensor(ctx, type, {HC, N_TOKENS}, 2));
        break;
    case hc_op::pre_gated:
        out = ggml_dsv4_hc_pre_gated(ctx, tensor(ctx, type, {N_EMBD, HC, N_TOKENS}, 1),
                                     tensor(ctx, type, {N_EMBD, HC, N_TOKENS}, 3), GATE_SCALE);
        break;
    case hc_op::post:
        out = ggml_dsv4_hc_post(ctx, tensor(ctx, type, {N_EMBD, N_TOKENS}, 4),
                                tensor(ctx, type, {N_EMBD, HC, N_TOKENS}, 5), tensor(ctx, type, {HC, N_TOKENS}, 6),
                                tensor(ctx, type, {HC, HC, N_TOKENS}, 7));
        break;
    case hc_op::post_identity:
        out = ggml_dsv4_hc_post(ctx, tensor(ctx, type, {N_EMBD, N_TOKENS}, 4),
                                tensor(ctx, type, {N_EMBD, HC, N_TOKENS}, 5), tensor(ctx, type, {HC, N_TOKENS}, 6),
                                nullptr);
        break;
    }
    ggml_cgraph *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    EXPECT_EQ(ggml_graph_compute_with_ctx(ctx, gf, c.threads), GGML_STATUS_SUCCESS);
    *result_type = out->type;
    std::vector<float> values(static_cast<size_t>(ggml_nelements(out)));
    for (int64_t i = 0; i < ggml_nelements(out); ++i) {
        values[i] = out->type == GGML_TYPE_F32 ? static_cast<const float *>(out->data)[i]
                                               : ggml_bf16_to_fp32(static_cast<const ggml_bf16_t *>(out->data)[i]);
    }
    ggml_free(ctx);
    return values;
}

// the rule of ggml.h in double, over the same grid
std::vector<double> reference(hc_op op) {
    std::vector<double> r;
    if (op == hc_op::pre || op == hc_op::pre_gated) {
        for (int64_t t = 0; t < N_TOKENS; ++t) {
            for (int64_t i = 0; i < N_EMBD; ++i) {
                double sum = 0.0;
                for (int64_t h = 0; h < HC; ++h) {
                    const double x = grid(i + N_EMBD * (h + HC * t), 1);
                    if (op == hc_op::pre) {
                        sum += x * grid(h + HC * t, 2);
                    } else {
                        sum += x / (1.0 + std::exp(-static_cast<double>(grid(i + N_EMBD * (h + HC * t), 3))));
                    }
                }
                r.push_back(op == hc_op::pre ? sum : GATE_SCALE * sum);
            }
        }
        return r;
    }
    for (int64_t t = 0; t < N_TOKENS; ++t) {
        for (int64_t dst = 0; dst < HC; ++dst) {
            for (int64_t i = 0; i < N_EMBD; ++i) {
                double v = static_cast<double>(grid(i + N_EMBD * t, 4)) * grid(dst + HC * t, 6);
                if (op == hc_op::post) {
                    for (int64_t src = 0; src < HC; ++src) {
                        v += static_cast<double>(grid(i + N_EMBD * (src + HC * t), 5)) *
                             grid(dst + HC * (src + HC * t), 7);
                    }
                } else {
                    v += grid(i + N_EMBD * (dst + HC * t), 5);
                }
                r.push_back(v);
            }
        }
    }
    return r;
}

class Dsv4Hc : public ::testing::TestWithParam<hc_case> {};

TEST_P(Dsv4Hc, TheBf16OpIsTheF32OpRoundedToBf16) {
    const hc_case c = GetParam();
    ggml_type f32_type = GGML_TYPE_COUNT;
    ggml_type bf16_type = GGML_TYPE_COUNT;
    const std::vector<float> f32 = compute(c, GGML_TYPE_F32, &f32_type);
    const std::vector<float> bf16 = compute(c, GGML_TYPE_BF16, &bf16_type);
    const std::vector<double> expected = reference(c.op);
    EXPECT_EQ(f32_type, GGML_TYPE_F32);
    EXPECT_EQ(bf16_type, GGML_TYPE_BF16) << "the result takes the input type";
    ASSERT_EQ(f32.size(), expected.size());
    ASSERT_EQ(bf16.size(), f32.size());
    for (size_t i = 0; i < f32.size(); ++i) {
        EXPECT_NEAR(f32[i], expected[i], 1e-5 * (1.0 + std::fabs(expected[i]))) << "F32 at " << i;
        EXPECT_EQ(bf16[i], ggml_bf16_to_fp32(ggml_fp32_to_bf16(f32[i]))) << "BF16 at " << i;
    }
}

INSTANTIATE_TEST_SUITE_P(Ops, Dsv4Hc,
                         ::testing::Values(hc_case{hc_op::pre, 1, "pre_1"}, hc_case{hc_op::pre, 4, "pre_4"},
                                           hc_case{hc_op::pre_gated, 1, "pre_gated_1"},
                                           hc_case{hc_op::pre_gated, 4, "pre_gated_4"},
                                           hc_case{hc_op::post, 1, "post_1"}, hc_case{hc_op::post, 4, "post_4"},
                                           hc_case{hc_op::post_identity, 1, "post_identity_1"},
                                           hc_case{hc_op::post_identity, 4, "post_identity_4"}),
                         [](const ::testing::TestParamInfo<hc_case> &info) { return info.param.name; });

} // namespace
