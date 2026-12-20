// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
//
// The exact GELU on the CPU in its negative tail (b13525, upstream #35117).
//
//   gelu_erf(x) = 0.5 * x * (1 + erf(x / sqrt(2))) = 0.5 * x * erfc(-x / sqrt(2))
//
// In float, 1 + erff(x / sqrt(2)) cancels below about x = -5.54 and the result collapsed to 0 (or to a few ulps of
// 1 - |erf|): GELU_ERF and GEGLU_ERF returned 0 where the function is a small negative number. Since b13525 the CPU
// takes erfcf(-x / sqrt(2)) below -5.5 and keeps the old expression above it. The values are held to a double-precision
// erfc to a relative 1e-3; a model whose activations reach the tail (BERT-style encoders, Gemma's GeGLU) is the user of
// it, which no generator's random model reaches.

#include "ggml-cpu.h"
#include "ggml.h"

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

namespace {

// above -5.5 the CPU keeps 1 + erff, which is a few percent off at -5 already; the fix covers its tail only
const std::vector<float> INPUTS = {-1.0f, -2.0f, -5.6f, -6.0f, -7.0f, -8.0f, -10.0f, -12.0f};

double reference(double x) { return 0.5 * x * std::erfc(-x / std::sqrt(2.0)); }

void expect_close(const ggml_tensor *out) {
    for (size_t i = 0; i < INPUTS.size(); ++i) {
        const double expected = reference(INPUTS[i]);
        const double got = ggml_get_f32_1d(out, static_cast<int>(i));
        EXPECT_NEAR(got, expected, std::fabs(expected) * 1e-3) << "x = " << INPUTS[i];
    }
}

TEST(GeluErf, TheNegativeTailIsTheFunctionAndNotZero) {
    for (const bool gated : {false, true}) {
        SCOPED_TRACE(gated ? "GEGLU_ERF" : "GELU_ERF");
        ggml_init_params ip = {1024u * 1024, nullptr, false};
        ggml_context *ctx = ggml_init(ip);
        const int64_t n = static_cast<int64_t>(INPUTS.size());
        ggml_tensor *x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        ggml_tensor *gate = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        for (int64_t i = 0; i < n; ++i) {
            ggml_set_f32_1d(x, static_cast<int>(i), INPUTS[i]);
            ggml_set_f32_1d(gate, static_cast<int>(i), 1.0f);
        }
        ggml_tensor *out = gated ? ggml_geglu_erf_split(ctx, x, gate) : ggml_gelu_erf(ctx, x);
        ggml_cgraph *gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ASSERT_EQ(ggml_graph_compute_with_ctx(ctx, gf, 1), GGML_STATUS_SUCCESS);
        expect_close(out);
        ggml_free(ctx);
    }
}

} // namespace
