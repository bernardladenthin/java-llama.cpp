// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
//
// The CPU's cross-entropy loss reads its rows through every stride (b13417, upstream #34591). The loss is the mean
// over the rows of -sum(labels * log softmax(logits)); until b13416 the kernel read row i at i * nb[1], which for a
// source whose third dimension is not laid out after its second -- a permuted view -- is another row, so the loss
// was computed over the wrong pairs of logits and labels. Here the logits are a permuted view of a [nc, 2, 3] tensor
// and the labels a plain [nc, 3, 2] one; every row pairs differently, so the loss of the wrong pairs differs from the
// right one. The training graphs reach the op only with contiguous sources (the trainer's logits).

#include "ggml-cpu.h"
#include "ggml.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

TEST(CrossEntropyLoss, APermutedViewOfTheLogitsIsReadRowByRow) {
    const int64_t nc = 5;
    ggml_init_params ip = {1024 * 1024, nullptr, false};
    ggml_context *ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);
    ggml_tensor *base = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, nc, 2, 3);
    ggml_tensor *labels = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, nc, 3, 2);
    auto *bd = static_cast<float *>(base->data);
    for (int64_t i = 0; i < ggml_nelements(base); ++i) {
        bd[i] = static_cast<float>((i * 7) % 11) * 0.3f - 1.5f;
    }
    // every label row a distribution of its own
    auto *ld = static_cast<float *>(labels->data);
    for (int64_t r = 0; r < 6; ++r) {
        double sum = 0.0;
        for (int64_t c = 0; c < nc; ++c) {
            ld[r * nc + c] = static_cast<float>(1 + (r * 3 + c * 5) % 7);
            sum += ld[r * nc + c];
        }
        for (int64_t c = 0; c < nc; ++c) {
            ld[r * nc + c] = static_cast<float>(ld[r * nc + c] / sum);
        }
    }
    // logits[c, i1, i2] = base[c, i2, i1]: rows of nc floats, nb[1] = 2 rows of base, nb[2] = one row
    ggml_tensor *logits = ggml_permute(ctx, base, 0, 2, 1, 3);
    ASSERT_EQ(logits->ne[1], 3);
    ASSERT_EQ(logits->ne[2], 2);
    ggml_tensor *loss = ggml_cross_entropy_loss(ctx, logits, labels);
    ggml_cgraph *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, loss);
    ASSERT_EQ(ggml_graph_compute_with_ctx(ctx, gf, 1), GGML_STATUS_SUCCESS);

    double expected = 0.0;
    for (int64_t i2 = 0; i2 < 2; ++i2) {
        for (int64_t i1 = 0; i1 < 3; ++i1) {
            const float *row = bd + (i1 * 2 + i2) * nc; // base[:, i2, i1]
            const float *lab = ld + (i2 * 3 + i1) * nc;
            double m = row[0];
            for (int64_t c = 1; c < nc; ++c) {
                m = std::max(m, static_cast<double>(row[c]));
            }
            double z = 0.0;
            for (int64_t c = 0; c < nc; ++c) {
                z += std::exp(row[c] - m);
            }
            for (int64_t c = 0; c < nc; ++c) {
                expected -= lab[c] * (row[c] - m - std::log(z));
            }
        }
    }
    expected /= 6.0;
    EXPECT_NEAR(static_cast<const float *>(loss->data)[0], expected, 1e-4);
    ggml_free(ctx);
}

} // namespace
