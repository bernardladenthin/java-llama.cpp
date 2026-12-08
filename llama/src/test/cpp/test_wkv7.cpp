// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
//
// RWKV7's WKV operation (ggml_rwkv_wkv7) against the rule it computes, for any width of a head (TODO UP8).
//
// For every sequence, token t and head h, with the state of the head an S x S matrix (row i, column j) that the
// first token of a sequence takes from the input state and every later token from the token before:
//   sa         = sum_j a[t,h,j] * state[i][j]
//   state[i][j] = state[i][j] * w[t,h,j] + k[t,h,j] * v[t,h,i] + sa * b[t,h,j]
//   out[t,h,i] = sum_j state[i][j] * r[t,h,j]
// and the op's output holds out, then the last state of every sequence. The CPU kernel's SIMD path stepped through
// a head in blocks of GGML_F32_STEP floats without a remainder, so a head of another width read other heads' values
// and wrote past the output; every real RWKV7 has heads of 64. Here heads of 8, 24, 40 and 64 are held to the rule
// computed in double, one sequence and two, and nothing after the output is written.

#include "ggml-cpu.h"
#include "ggml.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace {

struct wkv7_case {
    int64_t S;      // the width of a head
    int64_t H;      // heads
    int64_t T;      // tokens of all sequences
    int64_t n_seqs; // sequences, T / n_seqs tokens each
};

void fill(ggml_tensor *t, std::mt19937 &rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    auto *data = static_cast<float *>(t->data);
    for (int64_t i = 0; i < ggml_nelements(t); ++i) {
        data[i] = dist(rng);
    }
}

class Wkv7 : public ::testing::TestWithParam<wkv7_case> {};

TEST_P(Wkv7, TheOpComputesTheRuleForEveryWidthOfAHead) {
    const wkv7_case c = GetParam();
    const int64_t C = c.S * c.H;
    ggml_init_params ip = {64u * 1024 * 1024, nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);
    std::mt19937 rng(static_cast<unsigned>(c.S * 131 + c.T * 7 + c.n_seqs));
    ggml_tensor *in[6];
    for (int i = 0; i < 6; ++i) {
        in[i] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.S, c.H, c.T);
    }
    ggml_tensor *&r = in[0], *&w = in[1], *&k = in[2], *&v = in[3], *&a = in[4], *&b = in[5];
    fill(r, rng, -1.0f, 1.0f);
    fill(w, rng, 0.5f, 1.0f); // a decay
    fill(k, rng, -1.0f, 1.0f);
    fill(v, rng, -1.0f, 1.0f);
    fill(a, rng, -0.5f, 0.5f);
    fill(b, rng, -0.5f, 0.5f);
    ggml_tensor *state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.S * c.S * c.H, c.n_seqs);
    fill(state, rng, -1.0f, 1.0f);

    ggml_tensor *out = ggml_rwkv_wkv7(ctx, r, w, k, v, a, b, state);
    // a tensor right after the output in the context's memory, which nothing may write
    ggml_tensor *guard = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4096);
    std::memset(guard->data, 0x5a, ggml_nbytes(guard));
    ggml_cgraph *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ASSERT_EQ(ggml_graph_compute_with_ctx(ctx, gf, 2), GGML_STATUS_SUCCESS);

    // the rule, in double
    const auto at = [&](const ggml_tensor *x, int64_t t, int64_t h, int64_t j) {
        return static_cast<double>(static_cast<const float *>(x->data)[t * C + h * c.S + j]);
    };
    const int64_t per_seq = c.T / c.n_seqs;
    std::vector<double> s(static_cast<size_t>(c.S * c.S * c.H));
    const auto *result = static_cast<const float *>(out->data);
    double worst = 0.0;
    for (int64_t seq = 0; seq < c.n_seqs; ++seq) {
        const auto *initial = static_cast<const float *>(state->data) + seq * c.S * c.S * c.H;
        for (size_t i = 0; i < s.size(); ++i) {
            s[i] = initial[i];
        }
        for (int64_t t = seq * per_seq; t < (seq + 1) * per_seq; ++t) {
            for (int64_t h = 0; h < c.H; ++h) {
                for (int64_t i = 0; i < c.S; ++i) {
                    double *row = s.data() + h * c.S * c.S + i * c.S;
                    double sa = 0.0;
                    for (int64_t j = 0; j < c.S; ++j) {
                        sa += at(a, t, h, j) * row[j];
                    }
                    double o = 0.0;
                    for (int64_t j = 0; j < c.S; ++j) {
                        row[j] = row[j] * at(w, t, h, j) + at(k, t, h, j) * at(v, t, h, i) + sa * at(b, t, h, j);
                        o += row[j] * at(r, t, h, j);
                    }
                    worst = std::max(worst, std::fabs(o - result[t * C + h * c.S + i]));
                }
            }
        }
        // the last state of the sequence after the output
        const float *last = result + C * c.T + seq * c.S * C;
        for (size_t i = 0; i < s.size(); ++i) {
            worst = std::max(worst, std::fabs(s[i] - last[i]));
        }
    }
    EXPECT_LT(worst, 1e-3) << "S " << c.S << ": the op does not compute the rule";
    const auto *g = static_cast<const unsigned char *>(guard->data);
    size_t touched = 0;
    for (size_t i = 0; i < ggml_nbytes(guard); ++i) {
        touched += g[i] != 0x5a;
    }
    EXPECT_EQ(touched, 0u) << "the op wrote past its output";
    ggml_free(ctx);
}

INSTANTIATE_TEST_SUITE_P(Widths, Wkv7,
                         ::testing::Values(wkv7_case{8, 4, 3, 1}, wkv7_case{8, 4, 4, 2}, wkv7_case{24, 2, 3, 1},
                                           wkv7_case{40, 2, 4, 2}, wkv7_case{64, 2, 3, 1}, wkv7_case{64, 2, 4, 2}),
                         [](const ::testing::TestParamInfo<wkv7_case> &info) {
                             return "S" + std::to_string(info.param.S) + "_T" + std::to_string(info.param.T) + "_seqs" +
                                    std::to_string(info.param.n_seqs);
                         });

} // namespace
