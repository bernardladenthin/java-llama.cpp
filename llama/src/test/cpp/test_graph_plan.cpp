// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
//
// The CPU's graph plan counts only the nodes it computes (b13410, upstream #34957). ggml_build_forward_select builds
// every branch into the graph and marks only the selected one to be computed; until b13409 ggml_graph_plan sized the
// work buffer and the thread count over every node, so an unselected branch -- a decision model's mixed-embedding
// path on every decode token -- woke the whole threadpool and grew the work buffer for nothing. Here the unselected
// branch is a Q8_0 matmul, whose quantized activations need a work buffer, and the selected one a scale, which needs
// none.

#include "ggml-cpu.h"
#include "ggml.h"

#include <gtest/gtest.h>

#include "llama_direct_support.hpp"

namespace {

TEST(GraphPlan, AnUnselectedBranchNeitherGrowsTheWorkBufferNorWakesThreads) {
    const ggml_context_ptr context = jllama_test::metadata_context(4u * 1024 * 1024);
    ggml_context *ctx = context.get();
    ASSERT_NE(ctx, nullptr);
    ggml_tensor *w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 256, 64);
    ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 8);
    ggml_tensor *matmul = ggml_mul_mat(ctx, w, x); // [64, 8]
    ggml_tensor *y = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 8);
    ggml_tensor *scaled = ggml_scale(ctx, y, 2.0f);
    ggml_tensor *branches[2] = {matmul, scaled};

    // the compute flag sits on the tensors, so each graph is planned before the next one is built
    ggml_cgraph *scale_alone = ggml_new_graph(ctx);
    ggml_build_forward_expand(scale_alone, ggml_scale(ctx, y, 2.0f));
    const ggml_cplan alone = ggml_graph_plan(scale_alone, 4, nullptr);
    ggml_cgraph *scale_selected = ggml_new_graph(ctx);
    ggml_build_forward_select(scale_selected, branches, 2, 1);
    const ggml_cplan selected = ggml_graph_plan(scale_selected, 4, nullptr);
    ggml_cgraph *matmul_selected = ggml_new_graph(ctx);
    ggml_build_forward_select(matmul_selected, branches, 2, 0);
    const ggml_cplan with_matmul = ggml_graph_plan(matmul_selected, 4, nullptr);
    EXPECT_GT(with_matmul.work_size, alone.work_size) << "the matmul needs a work buffer for its activations";
    EXPECT_EQ(selected.work_size, alone.work_size) << "the unselected matmul sized the work buffer";
    EXPECT_EQ(selected.n_threads, alone.n_threads);
}

} // namespace
