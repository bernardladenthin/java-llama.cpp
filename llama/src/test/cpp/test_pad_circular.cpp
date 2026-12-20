// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
//
// Circular padding on the CPU when a padding is wider than its dimension (b13314, upstream #33624).
//
//   result[x, y, z, w] = a[(x - lp0) mod ne0, (y - lp1) mod ne1, (z - lp2) mod ne2, (w - lp3) mod ne3]
//
// with the mathematical (non-negative) remainder: the input is a torus. ggml_wrap_around computed (coord + size) %
// size, which stays negative for a coordinate below -size, so a padding of more than the dimension read before the
// source (and wrote nothing defined). The paddings here exceed every padded dimension, upstream's own test-backend-ops
// cases of the fix; the values are small integers, so the result is exact. No generator's model pads circularly, so
// nothing else here reaches the op.

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

namespace {

constexpr int64_t NE[4] = {3, 2, 2, 1};
constexpr int LP[4] = {5, 3, 3, 0};
constexpr int RP[4] = {4, 2, 0, 0};

int64_t wrap(int64_t coord, int64_t size) { return ((coord % size) + size) % size; }

float value(int64_t x, int64_t y, int64_t z, int64_t w) {
    return static_cast<float>(x + NE[0] * (y + NE[1] * (z + NE[2] * w)) + 1);
}

TEST(PadCircular, APaddingWiderThanItsDimensionWrapsAroundTheTorus) {
    for (const int threads : {1, 3}) {
        SCOPED_TRACE(threads);
        ggml_init_params ip = {1024u * 1024, nullptr, false};
        ggml_context *ctx = ggml_init(ip);
        ggml_tensor *a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, NE[0], NE[1], NE[2], NE[3]);
        for (int64_t w = 0; w < NE[3]; ++w) {
            for (int64_t z = 0; z < NE[2]; ++z) {
                for (int64_t y = 0; y < NE[1]; ++y) {
                    for (int64_t x = 0; x < NE[0]; ++x) {
                        ggml_set_f32_nd(a, static_cast<int>(x), static_cast<int>(y), static_cast<int>(z),
                                        static_cast<int>(w), value(x, y, z, w));
                    }
                }
            }
        }
        ggml_tensor *out = ggml_pad_ext_circular(ctx, a, LP[0], RP[0], LP[1], RP[1], LP[2], RP[2], LP[3], RP[3]);
        ggml_cgraph *gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ASSERT_EQ(ggml_graph_compute_with_ctx(ctx, gf, threads), GGML_STATUS_SUCCESS);
        for (int d = 0; d < 4; ++d) {
            ASSERT_EQ(out->ne[d], NE[d] + LP[d] + RP[d]) << d;
        }
        size_t wrong = 0;
        for (int64_t w = 0; w < out->ne[3]; ++w) {
            for (int64_t z = 0; z < out->ne[2]; ++z) {
                for (int64_t y = 0; y < out->ne[1]; ++y) {
                    for (int64_t x = 0; x < out->ne[0]; ++x) {
                        const float expected = value(wrap(x - LP[0], NE[0]), wrap(y - LP[1], NE[1]),
                                                     wrap(z - LP[2], NE[2]), wrap(w - LP[3], NE[3]));
                        const float got = ggml_get_f32_nd(out, static_cast<int>(x), static_cast<int>(y),
                                                          static_cast<int>(z), static_cast<int>(w));
                        if (got != expected) {
                            ++wrong;
                            ADD_FAILURE() << "at (" << x << ", " << y << ", " << z << ", " << w << "): " << got
                                          << " instead of " << expected;
                        }
                    }
                }
            }
        }
        EXPECT_EQ(wrong, 0u);
        ggml_free(ctx);
    }
}

} // namespace
