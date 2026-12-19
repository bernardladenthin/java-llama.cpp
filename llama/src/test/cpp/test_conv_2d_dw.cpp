// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
//
// The direct depthwise 2D convolution on the CPU over an F32, F16 and BF16 kernel (b13154, upstream #34164).
//
//   result[x, y, c, n] = sum_{kx, ky} kernel[kx, ky, 0, c] * input[x*s0 - p0 + kx*d0, y*s1 - p1 + ky*d1, c, n]
//
// (positions outside the input count as 0). Qwen4 Exp's per-layer-embedding conv takes it with a BF16 kernel, one-row
// images and a 4x1 kernel with dilation 3 since b13154; until b13153 the CPU took an F32 or F16 kernel only (the
// compute asserted on BF16, and the device did not claim the op). Every kernel value is a multiple of 1/8 in [-2, 2],
// representable in all three types, so the three convert to the same floats and run the same accumulation: their
// results must be equal, and the F32 one must be the rule in double. Both layouts the CPU has a kernel for (WHCN and
// channels innermost, CWHN) are held. No generator writes qwen4exp, so nothing else here reaches the op.

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace {

struct conv_case {
    ggml_type kernel_type;
    bool channels_innermost;
    std::string name;
};

constexpr int KW = 4;
constexpr int KH = 1;
constexpr int W = 13;
constexpr int H = 1;
constexpr int C = 5;
constexpr int N = 2;
constexpr int S0 = 1;
constexpr int S1 = 1;
constexpr int P0 = 5;
constexpr int P1 = 0;
constexpr int D0 = 3;
constexpr int D1 = 1;
constexpr int THREADS = 3;

// a value of the grid of multiples of 1/8 in [-2, 2]
float grid(int64_t i, int salt) { return static_cast<float>(((i * 7 + salt * 13) % 33) - 16) / 8.0f; }

int64_t out_size(int in, int k, int s, int p, int d) { return (in + 2 * p - d * (k - 1) - 1) / s + 1; }

float input_value(int64_t x, int64_t y, int64_t c, int64_t n) { return grid(x + W * (y + H * (c + C * n)), 1); }

float kernel_value(int64_t kx, int64_t ky, int64_t c) { return grid(kx + KW * (ky + KH * c), 2); }

struct conv_result {
    std::vector<float> values; // in the order x, y, c, n
    bool supported = false;
};

conv_result compute(const conv_case &c) {
    ggml_init_params ip = {4u * 1024 * 1024, nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    // with the channels innermost the kernel is too, as the CPU's CWHN kernel requires: stored as C, 1, KW, KH and
    // viewed as KW, KH, 1, C (upstream's test-backend-ops lays it out the same way)
    ggml_tensor *kernel = c.channels_innermost
                              ? ggml_permute(ctx, ggml_new_tensor_4d(ctx, c.kernel_type, C, 1, KW, KH), 3, 2, 0, 1)
                              : ggml_new_tensor_4d(ctx, c.kernel_type, KW, KH, 1, C);
    for (int64_t ch = 0; ch < C; ++ch) {
        for (int64_t ky = 0; ky < KH; ++ky) {
            for (int64_t kx = 0; kx < KW; ++kx) {
                ggml_set_f32_nd(kernel, static_cast<int>(kx), static_cast<int>(ky), 0, static_cast<int>(ch),
                                kernel_value(kx, ky, ch));
            }
        }
    }
    ggml_tensor *input = nullptr;
    if (c.channels_innermost) {
        // stored as C, W, H, N and viewed as W, H, C, N
        input = ggml_permute(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, C, W, H, N), 2, 0, 1, 3);
    } else {
        input = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, W, H, C, N);
    }
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t ch = 0; ch < C; ++ch) {
            for (int64_t y = 0; y < H; ++y) {
                for (int64_t x = 0; x < W; ++x) {
                    ggml_set_f32_nd(input, static_cast<int>(x), static_cast<int>(y), static_cast<int>(ch),
                                    static_cast<int>(n), input_value(x, y, ch, n));
                }
            }
        }
    }
    ggml_tensor *out = ggml_conv_2d_dw_direct(ctx, kernel, input, S0, S1, P0, P1, D0, D1);
    conv_result r;
    r.supported = ggml_backend_dev_supports_op(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), out);
    if (!r.supported) {
        ggml_free(ctx);
        return r; // the compute would assert
    }
    ggml_cgraph *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    EXPECT_EQ(ggml_graph_compute_with_ctx(ctx, gf, THREADS), GGML_STATUS_SUCCESS);
    for (int64_t n = 0; n < out->ne[3]; ++n) {
        for (int64_t ch = 0; ch < out->ne[2]; ++ch) {
            for (int64_t y = 0; y < out->ne[1]; ++y) {
                for (int64_t x = 0; x < out->ne[0]; ++x) {
                    r.values.push_back(ggml_get_f32_nd(out, static_cast<int>(x), static_cast<int>(y),
                                                       static_cast<int>(ch), static_cast<int>(n)));
                }
            }
        }
    }
    ggml_free(ctx);
    return r;
}

std::vector<double> reference() {
    std::vector<double> r;
    const int64_t ow = out_size(W, KW, S0, P0, D0);
    const int64_t oh = out_size(H, KH, S1, P1, D1);
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t ch = 0; ch < C; ++ch) {
            for (int64_t y = 0; y < oh; ++y) {
                for (int64_t x = 0; x < ow; ++x) {
                    double sum = 0.0;
                    for (int64_t ky = 0; ky < KH; ++ky) {
                        for (int64_t kx = 0; kx < KW; ++kx) {
                            const int64_t sx = x * S0 - P0 + kx * D0;
                            const int64_t sy = y * S1 - P1 + ky * D1;
                            if (sx >= 0 && sx < W && sy >= 0 && sy < H) {
                                sum += static_cast<double>(kernel_value(kx, ky, ch)) * input_value(sx, sy, ch, n);
                            }
                        }
                    }
                    r.push_back(sum);
                }
            }
        }
    }
    return r;
}

class Conv2dDw : public ::testing::TestWithParam<conv_case> {};

TEST_P(Conv2dDw, EveryKernelTypeComputesWhatTheF32KernelComputes) {
    const conv_case c = GetParam();
    const conv_result f32 = compute({GGML_TYPE_F32, c.channels_innermost, "f32"});
    const conv_result typed = compute(c);
    const std::vector<double> expected = reference();
    ASSERT_TRUE(f32.supported);
    ASSERT_TRUE(typed.supported) << "the CPU claims the op for a " << ggml_type_name(c.kernel_type) << " kernel";
    ASSERT_EQ(f32.values.size(), expected.size());
    ASSERT_EQ(typed.values.size(), f32.values.size());
    for (size_t i = 0; i < f32.values.size(); ++i) {
        EXPECT_NEAR(f32.values[i], expected[i], 1e-5 * (1.0 + std::fabs(expected[i]))) << "F32 at " << i;
        EXPECT_EQ(typed.values[i], f32.values[i]) << ggml_type_name(c.kernel_type) << " at " << i;
    }
}

INSTANTIATE_TEST_SUITE_P(Kernels, Conv2dDw,
                         ::testing::Values(conv_case{GGML_TYPE_F16, false, "f16_whcn"},
                                           conv_case{GGML_TYPE_F16, true, "f16_cwhn"},
                                           conv_case{GGML_TYPE_BF16, false, "bf16_whcn"},
                                           conv_case{GGML_TYPE_BF16, true, "bf16_cwhn"}),
                         [](const ::testing::TestParamInfo<conv_case> &info) { return info.param.name; });

} // namespace
