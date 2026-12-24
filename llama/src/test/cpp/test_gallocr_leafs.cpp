// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
//
// Runnable guard for patches/0020 (ggml-alloc: validate the leafs before reusing an allocation).
//
// ggml_gallocr_alloc_graph() hands every tensor the slot of the same position in the graph the
// allocator was reserved with. Before the patch, ggml_gallocr_needs_realloc() validated the nodes
// and their sources but compared only the NUMBER of leafs, so a graph with the same leaf count in
// another order reused the old leaf slots: an input leaf landed on the slot of a weight (no
// allocation, buffer_id -1) and ggml_vbuffer_tensor_alloc() indexed galloc->buffers[-1]. Since
// llama.cpp #30445 that is exactly what an --embedding context does when the server samples on it
// (t_embd + t_logits expanded at reserve, only t_logits at decode); it killed the JVM in
// ErrorHandlingTest on every platform.
//
// The two graphs below have the same two nodes in the same order -- n1 = add(x, x), then
// n2 = mul(w, n1) -- so every node and every node source matches its slot, which the old check did
// verify. Only the leafs move: the first graph expands n1 before n2 and meets the input x first, the
// second expands only n2, whose first source is the weight w. That is the shape of the llama.cpp
// case (t_embd then t_logits at reserve, only t_logits at decode, output.weight first). Reserved
// with the first, the second must still get an allocation for x inside the allocator's buffer and
// compute the right product on it. Without the patch x takes the slot of w (no allocation) and the
// allocation step reads galloc->buffers[-1]; the test dies or fails here, on every platform, without
// a model.

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "llama_direct_support.hpp"

namespace {

using jllama_test::metadata_context;

constexpr int64_t N = 16;

} // namespace

TEST(GallocrLeafOrder, AGraphWithItsLeafsInAnotherOrderIsAllocatedAgain) {
    ggml_backend_t backend = ggml_backend_cpu_init();
    ASSERT_NE(backend, nullptr);

    // the "weight": a leaf that already has data, so the reserve gives it no slot of its own
    ggml_context_ptr wctx = metadata_context(ggml_tensor_overhead());
    ggml_tensor *w = ggml_new_tensor_1d(wctx.get(), GGML_TYPE_F32, N);
    ggml_set_name(w, "w");
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx.get(), backend);
    ASSERT_NE(wbuf, nullptr);

    // the "input": a leaf without data, which the allocator has to place
    ggml_context_ptr gctx = metadata_context(8 * ggml_tensor_overhead() + 2 * ggml_graph_overhead());
    ggml_tensor *x = ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, N);
    ggml_set_name(x, "x");
    ggml_set_input(x);

    ggml_tensor *n1 = ggml_add(gctx.get(), x, x);
    ggml_tensor *out = ggml_mul(gctx.get(), w, n1);
    ggml_set_output(out);

    ggml_cgraph *reserved = ggml_new_graph(gctx.get());
    ggml_build_forward_expand(reserved, n1);  // leafs: x, w
    ggml_build_forward_expand(reserved, out); // nodes: n1, out
    ggml_cgraph *decoded = ggml_new_graph(gctx.get());
    ggml_build_forward_expand(decoded, out); // leafs: w, x -- nodes: n1, out
    ASSERT_EQ(ggml_graph_n_nodes(reserved), ggml_graph_n_nodes(decoded));

    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    ASSERT_NE(galloc, nullptr);
    ASSERT_TRUE(ggml_gallocr_reserve(galloc, reserved));
    ASSERT_TRUE(ggml_gallocr_alloc_graph(galloc, decoded));

    ASSERT_NE(x->data, nullptr) << "the input leaf got no allocation";
    ASSERT_NE(x->buffer, nullptr) << "the input leaf is not in the allocator's buffer";
    const auto *base = static_cast<const uint8_t *>(ggml_backend_buffer_get_base(x->buffer));
    const auto *data = static_cast<const uint8_t *>(x->data);
    ASSERT_GE(data, base);
    ASSERT_LE(data + ggml_nbytes(x), base + ggml_backend_buffer_get_size(x->buffer));

    std::vector<float> wv(N), xv(N), ov(N);
    for (int64_t i = 0; i < N; i++) {
        wv[i] = static_cast<float>(i);
        xv[i] = 100.0f;
    }
    ggml_backend_tensor_set(w, wv.data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
    ASSERT_EQ(ggml_backend_graph_compute(backend, decoded), GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(out, ov.data(), 0, ggml_nbytes(out));
    for (int64_t i = 0; i < N; i++) {
        EXPECT_FLOAT_EQ(ov[i], 200.0f * static_cast<float>(i)) << "at " << i;
    }

    ggml_gallocr_free(galloc);
    ggml_backend_buffer_free(wbuf);
    ggml_backend_free(backend);
}

// patches/0020 compared each leaf slot's size only: two leafs of the same size that swap their places
// between the reserved graph and the computed one passed it, and each took the other's planned slot --
// whose lifetime was the other leaf's.
TEST(GallocrLeafOrder, TwoLeafsOfTheSameSizeThatSwapPlacesAreAllocatedAgain) {
    ggml_backend_t backend = ggml_backend_cpu_init();
    ASSERT_NE(backend, nullptr);
    ggml_context_ptr gctx = metadata_context(16 * ggml_tensor_overhead() + 2 * ggml_graph_overhead());
    ggml_tensor *a = ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, N);
    ggml_set_name(a, "a");
    ggml_tensor *b = ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, N);
    ggml_set_name(b, "b");
    // a is read by n1 only, which the allocator computes in a's place; b is read after n1
    ggml_tensor *n1 = ggml_neg(gctx.get(), a);
    ggml_tensor *n2 = ggml_mul(gctx.get(), b, n1);
    ggml_tensor *n3 = ggml_add(gctx.get(), n2, n1);
    ggml_set_output(n3);

    ggml_cgraph *reserved = ggml_new_graph(gctx.get());
    ggml_build_forward_expand(reserved, n1); // leafs: a, b
    ggml_build_forward_expand(reserved, n3);
    ggml_cgraph *computed = ggml_new_graph(gctx.get());
    ggml_build_forward_expand(computed, n3); // leafs: b, a
    ASSERT_EQ(ggml_graph_n_nodes(reserved), ggml_graph_n_nodes(computed));
    for (int i = 0; i < ggml_graph_n_nodes(reserved); i++) {
        ASSERT_EQ(ggml_graph_node(reserved, i), ggml_graph_node(computed, i));
    }

    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    ASSERT_NE(galloc, nullptr);
    ASSERT_TRUE(ggml_gallocr_reserve(galloc, reserved));
    ASSERT_TRUE(ggml_gallocr_alloc_graph(galloc, computed));
    std::vector<float> av(N, 3.0f), bv(N, 7.0f), ov(N);
    ggml_backend_tensor_set(a, av.data(), 0, ggml_nbytes(a));
    ggml_backend_tensor_set(b, bv.data(), 0, ggml_nbytes(b));
    ASSERT_EQ(ggml_backend_graph_compute(backend, computed), GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(n3, ov.data(), 0, ggml_nbytes(n3));
    for (int64_t i = 0; i < N; i++) {
        EXPECT_FLOAT_EQ(ov[i], 7.0f * -3.0f - 3.0f) << "at " << i; // b * -a - a
    }
    ggml_gallocr_free(galloc);
    ggml_backend_free(backend);
}

// Since b13083 (upstream #34030) the allocator computes an op that reads a reshaped parent in the
// parent's place, as it does for the parent itself: the branch for a view parent had been dead since
// addresses are assigned lazily (the ownership check asked about the view, which is never allocated).
// The reuse is right only for a view at offset 0 that is the parent's only consumer, so the next two
// cases hold that the values stay right where it must not happen.
namespace {

struct view_graph {
    ggml_backend_t backend = nullptr;
    ggml_context_ptr ctx;
    ggml_tensor *x = nullptr;
    ggml_tensor *n1 = nullptr;
    ggml_gallocr_t galloc = nullptr;

    view_graph() {
        backend = ggml_backend_cpu_init();
        ctx = metadata_context(16, GGML_DEFAULT_GRAPH_SIZE);
        x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 6);
        ggml_set_name(x, "x");
        ggml_set_input(x);
        n1 = ggml_scale(ctx.get(), x, 2.0f);
        ggml_set_name(n1, "n1");
    }
    ~view_graph() {
        if (galloc != nullptr) {
            ggml_gallocr_free(galloc);
        }
        ggml_backend_free(backend);
    }

    // allocates and computes the graph of out with x = 0, 1, 2, ..., and returns out
    std::vector<float> compute(ggml_tensor *out) {
        ggml_set_output(out);
        ggml_cgraph *graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, out);
        galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        EXPECT_TRUE(ggml_gallocr_alloc_graph(galloc, graph));
        std::vector<float> xv(ggml_nelements(x));
        for (size_t i = 0; i < xv.size(); i++) {
            xv[i] = static_cast<float>(i);
        }
        ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
        EXPECT_EQ(ggml_backend_graph_compute(backend, graph), GGML_STATUS_SUCCESS);
        std::vector<float> ov(ggml_nelements(out));
        ggml_backend_tensor_get(out, ov.data(), 0, ggml_nbytes(out));
        return ov;
    }
};

} // namespace

TEST(GallocrViewParents, AnOpOverAReshapedParentIsComputedInTheParentsPlace) {
    view_graph g;
    ggml_tensor *v = ggml_reshape_1d(g.ctx.get(), g.n1, 24);
    ggml_tensor *n2 = ggml_scale(g.ctx.get(), v, 3.0f);
    const std::vector<float> out = g.compute(n2);
    EXPECT_EQ(n2->data, g.n1->data) << "the op over the reshaped parent got a place of its own";
    for (size_t i = 0; i < out.size(); i++) {
        EXPECT_FLOAT_EQ(out[i], 6.0f * static_cast<float>(i)) << "at " << i;
    }
}

TEST(GallocrViewParents, AViewAtAnOffsetIsNotOverwrittenByTheOpReadingIt) {
    // coverage: the offset view reads the second half of n1, which an op in n1's place would write over
    view_graph g;
    ggml_tensor *v = ggml_view_1d(g.ctx.get(), g.n1, 12, 12 * sizeof(float));
    ggml_tensor *n2 = ggml_scale(g.ctx.get(), v, 3.0f);
    const std::vector<float> out = g.compute(n2);
    EXPECT_NE(n2->data, g.n1->data);
    for (size_t i = 0; i < out.size(); i++) {
        EXPECT_FLOAT_EQ(out[i], 6.0f * static_cast<float>(12 + i)) << "at " << i;
    }
}

TEST(GallocrViewParents, AParentWithAnotherViewIsNotOverwritten) {
    // coverage: n1 is read through a second view after n2, so n2 may not take its place
    view_graph g;
    ggml_tensor *v1 = ggml_reshape_1d(g.ctx.get(), g.n1, 24);
    ggml_tensor *v2 = ggml_reshape_1d(g.ctx.get(), g.n1, 24);
    ggml_tensor *n2 = ggml_scale(g.ctx.get(), v1, 3.0f);
    ggml_tensor *n3 = ggml_add(g.ctx.get(), n2, v2);
    const std::vector<float> out = g.compute(n3);
    EXPECT_NE(n2->data, g.n1->data);
    for (size_t i = 0; i < out.size(); i++) {
        EXPECT_FLOAT_EQ(out[i], 8.0f * static_cast<float>(i)) << "at " << i; // 3 * 2x + 2x
    }
}

// Since b13668 (#34944) a gated linear unit may be computed in the place of one of its two inputs: the
// allocator lists it among the ops that can, so every gated feed-forward needs one buffer less. The value of
// an answer cannot show that the reuse happens; the place can, and what must not be overwritten is held by
// the values.
namespace {

struct glu_graph {
    static constexpr int64_t n = 37; // no multiple of a SIMD width
    ggml_backend_t backend = nullptr;
    ggml_context_ptr ctx;
    ggml_tensor *x = nullptr;
    ggml_tensor *a = nullptr;
    ggml_tensor *b = nullptr;
    ggml_gallocr_t galloc = nullptr;

    glu_graph() {
        backend = ggml_backend_cpu_init();
        ctx = metadata_context(16, GGML_DEFAULT_GRAPH_SIZE);
        x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, 3);
        ggml_set_input(x);
        a = ggml_scale(ctx.get(), x, 2.0f);
        b = ggml_scale(ctx.get(), x, -0.5f);
    }
    ~glu_graph() {
        if (galloc != nullptr) {
            ggml_gallocr_free(galloc);
        }
        ggml_backend_free(backend);
    }

    static float input(size_t i) { return -1.0f + 2.0f * static_cast<float>(i) / static_cast<float>(3 * n); }

    std::vector<float> compute(ggml_tensor *out) {
        ggml_set_output(out);
        ggml_cgraph *graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, out);
        galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        EXPECT_TRUE(ggml_gallocr_alloc_graph(galloc, graph));
        std::vector<float> values(ggml_nelements(x));
        for (size_t i = 0; i < values.size(); i++) {
            values[i] = input(i);
        }
        ggml_backend_tensor_set(x, values.data(), 0, ggml_nbytes(x));
        EXPECT_EQ(ggml_backend_graph_compute(backend, graph), GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(out, values.data(), 0, ggml_nbytes(out));
        return values;
    }
};

// the gate's activation of a value, and how far the CPU's table for GELU (F16) may be off
float glu_activation(ggml_glu_op op, float v) {
    switch (op) {
    case GGML_GLU_OP_REGLU:
        return std::max(v, 0.0f);
    case GGML_GLU_OP_SWIGLU:
        return v / (1.0f + std::exp(-v));
    default:
        return 0.5f * v * (1.0f + std::tanh(std::sqrt(2.0f / 3.14159265358979f) * v * (1.0f + 0.044715f * v * v)));
    }
}

} // namespace

TEST(GallocrGlu, ASplitGluTakesThePlaceOfAnInputNobodyReadsLater) {
    for (const ggml_glu_op op : {GGML_GLU_OP_REGLU, GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU}) {
        // read later: neither input, the gate's, both
        for (int read_later = 0; read_later < 3; read_later++) {
            SCOPED_TRACE(std::string(ggml_glu_op_name(op)) + ", inputs read later: " + std::to_string(read_later));
            glu_graph g;
            ggml_tensor *glu = ggml_glu_split(g.ctx.get(), g.a, g.b, op);
            ggml_tensor *out = glu;
            if (read_later > 0) {
                out = ggml_add(g.ctx.get(), out, g.a);
            }
            if (read_later > 1) {
                out = ggml_add(g.ctx.get(), out, g.b);
            }
            const std::vector<float> values = g.compute(out);
            if (read_later == 0) {
                EXPECT_EQ(glu->data, g.a->data) << "the unit got a place of its own";
            } else if (read_later == 1) {
                EXPECT_EQ(glu->data, g.b->data) << "the unit got a place of its own";
            } else {
                EXPECT_NE(glu->data, g.a->data);
                EXPECT_NE(glu->data, g.b->data);
            }
            for (size_t i = 0; i < values.size(); i++) {
                const float a = 2.0f * glu_graph::input(i);
                const float b = -0.5f * glu_graph::input(i);
                const float expected =
                    glu_activation(op, a) * b + (read_later > 0 ? a : 0.0f) + (read_later > 1 ? b : 0.0f);
                ASSERT_NEAR(values[i], expected, op == GGML_GLU_OP_GEGLU ? 5e-3f : 1e-5f) << "at " << i;
            }
        }
    }
}

// b13411 (#34898): a tensor of no elements takes no place, and freeing it inside a free block put an empty block there,
// which kept the block from merging with its neighbours: a tensor that fits the freed space got a place after it.
// Upstream's test_free_zero_size over the CPU's buffer type, whose alignment (32) is four times that of upstream's
// stand-in, so every size here is four times its size there.
TEST(GallocrZeroSize, FreeingATensorOfNoElementsLeavesTheFreeBlockWhole) {
    ggml_backend_t backend = ggml_backend_cpu_init();
    ASSERT_NE(backend, nullptr);
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    const size_t unit = ggml_backend_buft_get_alignment(buft) / 2; // upstream: 4 bytes of an alignment of 8
    const auto floats = static_cast<int64_t>(unit / sizeof(float));
    ggml_context_ptr gctx = metadata_context(16 * ggml_tensor_overhead() + ggml_graph_overhead());
    ggml_context *ctx = gctx.get();
    const auto input = [&](const char *name, int64_t n) {
        ggml_tensor *t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        ggml_set_name(t, name);
        ggml_set_input(t);
        return t;
    };
    ggml_tensor *x0 = input("x0", 4 * floats);                              // units [0, 4)
    ggml_tensor *x1 = input("x1", 0);                                       // no elements, at 4
    ggml_tensor *x2 = input("x2", 4 * floats);                              // [4, 8)
    ggml_tensor *x3 = ggml_pad(ctx, x0, static_cast<int>(floats), 0, 0, 0); // [8, 14), frees x0
    ggml_tensor *x4 = ggml_cont(ctx, x1);                                   // meets x1 before x2, so x1 is placed at 4
    ggml_tensor *x5 = ggml_pad(ctx, x2, static_cast<int>(floats), 0, 0, 0); // [14, 20), frees x2: [0, 8) is free
    ggml_tensor *x6 = ggml_cont(ctx, x1);                                   // frees x1 inside the free block [0, 8)
    ggml_tensor *x7 = ggml_concat(ctx, x3, x5, 0); // [20, 30), frees x3 and x5: [0, 20) is free
    ggml_tensor *x8 = ggml_mean(ctx, x7);          // [0, 2), frees x7: all after it is free
    // 32 units, which fit behind x8
    ggml_tensor *x9 = ggml_pad(ctx, x8, static_cast<int>(32 * floats - 1), 0, 0, 0);
    ggml_set_output(x9);
    ggml_cgraph *graph = ggml_new_graph(ctx);
    for (ggml_tensor *t : {x3, x4, x5, x6, x9}) {
        ggml_build_forward_expand(graph, t);
    }
    ggml_gallocr_t galloc = ggml_gallocr_new(buft);
    ASSERT_NE(galloc, nullptr);
    ASSERT_TRUE(ggml_gallocr_alloc_graph(galloc, graph));
    EXPECT_LE(ggml_gallocr_get_buffer_size(galloc, 0), 34 * unit) << "the freed space was not one block";

    const std::vector<float> ones(4 * floats, 1.0f), threes(4 * floats, 3.0f);
    ggml_backend_tensor_set(x0, ones.data(), 0, ggml_nbytes(x0));
    ggml_backend_tensor_set(x2, threes.data(), 0, ggml_nbytes(x2));
    ASSERT_EQ(ggml_backend_graph_compute(backend, graph), GGML_STATUS_SUCCESS);
    float mean = 0.0f;
    ggml_backend_tensor_get(x9, &mean, 0, sizeof(mean));
    EXPECT_FLOAT_EQ(mean, 1.6f); // (4 * 1 + 4 * 3) units of 10
    ggml_gallocr_free(galloc);
    ggml_backend_free(backend);
}
