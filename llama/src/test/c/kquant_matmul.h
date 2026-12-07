// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
//
// MUL_MAT over quantized weights through the CPU backend ggml loaded -- in a modular build the CPU
// variant module ggml_backend_load_best() chose for the running CPU -- held to a reference computed
// here from ggml-base's dequantization of the weights. The CPU's dot products work on activations
// quantized to the type's vec_dot_type (Q8_K for the K-quants and IQ4_XS, Q8_0 or Q8_1 for the 32-value
// types), which ggml-base does not export a conversion for (Q8_K; Q8_0 and Q8_1 have a from_float_ref).
// Four kinds of activations:
//
// - random (K-quants only): the activations quantized to Q8_K the way ggml's own reference quantizer
//   does (quantize_row_q8_K_ref); the result then differs from the reference only by the order of the
//   float sums. A single quant rounded otherwise moves a product by 2.5e-6 to 8e-5 of its size, far
//   beyond the tolerance, so the values are kept at least 1e-3 of a step from every rounding boundary:
//   a quantizer that contracts its multiply and add into one fused operation (GCC does so in gnu11 on
//   aarch64) or a SIMD one cannot round them otherwise.
// - grid (every type): per block a power-of-two step s, one value at +-127 s (the block's maximum) and
//   the others integer multiples of s in [-31, 31]. Every quantizer of Q8_0, Q8_1 and Q8_K reproduces
//   such a block exactly -- its scale is s, every quotient an integer, a Q8_1 block sum s times at most
//   1088, exact in its fp16 -- so the reference takes the activations as they are, and the kernel's
//   integer sums can be held to it without a rounding that is not its own.
// - offset (every type): the grid with every value but the peak moved off its integer by 1/4 or 3/8 of
//   a step either way -- still exact in float, never a tie -- and the reference the integer it rounds to.
//   This holds the rounding direction of the activation quantizer, which the grid cannot: on it a
//   quantizer that truncates gives the same integers.
// - extreme (every type): weights and activations of one magnitude with alternating, equal signs, so
//   every product of a type without a minimum (Q8_0, IQ4_NL, IQ4_XS; Q4_0 gives -8 and +7) is the
//   largest the two quantized blocks allow and of one sign: the case in which a kernel that adds two
//   products into one 16-bit lane comes closest to its limit (2 * 127 * 127 = 32258 for Q8_0 weights).
//   Types with a minimum quantize the negative weights to 0. Every column and every block is the same
//   and every Q8_1 and Q8_K block sum is 0, so this mode sees neither an indexing defect nor the
//   minimum terms; the grid does.
//
// Why here and not in jllama_test: since llama.cpp b12567 (#32600) the s390x CPU modules built with
// VXE (z15, z16) take K-quant products through llamafile's tinyBLAS_QK_VXE kernel, and since b12831
// (#32253) their dot products of Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, MXFP4, IQ4_NL and IQ4_XS add pairs of
// products in 16-bit lanes, their Q8_0 quantizer saturates and tinyBLAS_Q0_VXE sums two Q8_0 products
// in 16 bits. The only place CI runs such a module is the c_abi test of build-linux-s390x, under
// qemu-s390x (its CPU model has VXE2, so ggml loads the z15 module). The static s390x test build is
// scalar and never reaches the kernels. On the other platforms the check covers whatever path their
// CPU module takes (eight columns reach x86's tiled kernel of the K-quants and IQ4_XS). The weights
// also go through the CPU_REPACK buffer where the CPU repacks their type (on s390x Q4_0's 4x4 gemv and
// gemm; on x86 and ARM several types), and a CPU with AVX2, DOTPROD or VXE has to repack at least one.
// MUL_MAT_ID goes through the same buffer -- four experts, tokens routed to two of them, one activation row
// per token or one per slot -- on both paths of patches/0022's switch: upstream's token by token gemv and the
// batched one that gathers an expert's tokens into gemm, which no other CI job runs on a shipped CPU module
// (AVX-512, VNNI, AMX, i8mm, SVE, VXE).
// JLLAMA_C_ABI_REQUIRE_CPU_FEATURE names a feature the CPU backend ggml chose has to report
// (build-linux-s390x sets VXE: should qemu's CPU model lose VXE2, ggml would load the scalar z13
// module, and every check here would pass on scalar code).
//
// Header-only and plain C11, like test_c_abi.c; no VLAs (MSVC has none).

#ifndef JLLAMA_KQUANT_MATMUL_H
#define JLLAMA_KQUANT_MATMUL_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#define JLLAMA_KQ_BLOCK 256 /* QK_K */

enum jllama_kq_mode { JLLAMA_KQ_RANDOM, JLLAMA_KQ_GRID, JLLAMA_KQ_OFFSET, JLLAMA_KQ_EXTREME };

static const char *jllama_kq_mode_name(enum jllama_kq_mode mode) {
    return mode == JLLAMA_KQ_RANDOM   ? "random"
           : mode == JLLAMA_KQ_GRID   ? "grid"
           : mode == JLLAMA_KQ_OFFSET ? "offset"
                                      : "extreme";
}

/* A deterministic value in [-1, 1). */
static float jllama_kq_random(uint32_t *state) {
    *state = *state * 1664525u + 1013904223u;
    return (float)((*state >> 8) & 0xffffff) / 8388608.0f - 1.0f;
}

/* The block of the activations a type's dot product reads: Q8_K for the K-quants and IQ4_XS, else Q8_0
 * or Q8_1, both of 32 values. */
static int64_t jllama_kq_activation_block(enum ggml_type type) {
    switch (type) {
    case GGML_TYPE_Q2_K:
    case GGML_TYPE_Q3_K:
    case GGML_TYPE_Q4_K:
    case GGML_TYPE_Q5_K:
    case GGML_TYPE_Q6_K:
    case GGML_TYPE_IQ4_XS:
        return JLLAMA_KQ_BLOCK;
    default:
        return 32;
    }
}

/* The sign of value j in the extreme pattern, the same for weights and activations. */
static float jllama_kq_extreme_sign(int64_t j) { return (j & 1) ? 1.0f : -1.0f; }

/* Activations on the grid of the header comment (offset from it, or the extreme pattern), blocks of
 * `block` values; `ref` gets what the dot product has to see of them (the integer an offset value rounds
 * to). */
static void jllama_kq_grid_activations(float *x, float *ref, int64_t k, int64_t block, enum jllama_kq_mode mode,
                                       uint32_t *state) {
    static const float offsets[4] = {0.25f, -0.25f, 0.375f, -0.375f};
    for (int64_t b = 0; b < k / block; b++) {
        const float s = ldexpf(1.0f, -(5 + (int)(b % 3)));
        const int64_t peak = (b * 7) % block;
        for (int64_t j = 0; j < block; j++) {
            float q;
            float f = 0.0f;
            if (mode == JLLAMA_KQ_EXTREME) {
                q = 127.0f * jllama_kq_extreme_sign(b * block + j);
            } else if (j == peak) {
                q = jllama_kq_random(state) >= 0.0f ? 127.0f : -127.0f;
            } else {
                q = (float)lrintf(31.0f * jllama_kq_random(state));
                if (mode == JLLAMA_KQ_OFFSET) {
                    f = offsets[(*state >> 13) & 3];
                }
            }
            x[b * block + j] = (q + f) * s;
            ref[b * block + j] = q * s;
        }
    }
}

/* Random activations in [-1, 1) for Q8_K, each value of a block at least 1e-3 of a step away from a
 * rounding boundary of quantize_row_q8_K_ref (the block's maximum is exactly a quant). */
static void jllama_kq_random_activations(float *x, int64_t k, uint32_t *state) {
    for (int64_t b = 0; b < k / JLLAMA_KQ_BLOCK; b++) {
        float *xb = x + b * JLLAMA_KQ_BLOCK;
        int argmax = 0;
        for (int j = 0; j < JLLAMA_KQ_BLOCK; j++) {
            xb[j] = jllama_kq_random(state);
            if (fabsf(xb[j]) > fabsf(xb[argmax])) {
                argmax = j;
            }
        }
        const float amax = fabsf(xb[argmax]);
        const float iscale = 127.0f / amax;
        for (int j = 0; j < JLLAMA_KQ_BLOCK; j++) {
            while (j != argmax) {
                const float v = fabsf(iscale * xb[j]);
                if (fabsf(xb[j]) < amax && fabsf(v - floorf(v) - 0.5f) > 1e-3f) {
                    break;
                }
                xb[j] = jllama_kq_random(state);
            }
        }
    }
}

/* quantize_row_q8_K_ref followed by the dequantization d * q: what a K-quant dot product sees of an
 * activation row of k values. */
static void jllama_kq_through_q8_k(const float *x, float *out, int64_t k) {
    for (int64_t b = 0; b < k / JLLAMA_KQ_BLOCK; b++) {
        const float *xb = x + b * JLLAMA_KQ_BLOCK;
        float *ob = out + b * JLLAMA_KQ_BLOCK;
        float max = 0.0f;
        float amax = 0.0f;
        for (int j = 0; j < JLLAMA_KQ_BLOCK; j++) {
            const float ax = fabsf(xb[j]);
            if (ax > amax) {
                amax = ax;
                max = xb[j];
            }
        }
        if (amax == 0.0f) {
            memset(ob, 0, sizeof(float) * JLLAMA_KQ_BLOCK);
            continue;
        }
        const float iscale = -127.0f / max;
        const float d = 1.0f / iscale;
        for (int j = 0; j < JLLAMA_KQ_BLOCK; j++) {
            long q = lrintf(iscale * xb[j]);
            if (q > 127) {
                q = 127;
            }
            ob[j] = d * (float)q;
        }
    }
}

/* One type: an m x k weight matrix of `type` times n activation columns of k values, on `backend`; the
 * weights in a buffer of `wbuft` (NULL: the backend's own). Returns 0 when every product is within
 * tolerance of the reference, or when `wbuft` does not repack the type on this CPU (said so, and *ran
 * is left as it was; otherwise it is incremented), else 1 (after printing it). */
static int jllama_kq_check_type(ggml_backend_t backend, ggml_backend_buffer_type_t wbuft, enum ggml_type type,
                                enum jllama_kq_mode mode, int64_t m, int64_t n, int64_t k, uint32_t seed, int *ran) {
    const struct ggml_init_params ip = {ggml_tensor_overhead() * 8 + ggml_graph_overhead(), NULL, true};
    struct ggml_context *wctx = ggml_init(ip);
    struct ggml_context *ctx = ggml_init(ip);
    if (wctx == NULL || ctx == NULL) {
        fprintf(stderr, "c_abi: matmul: ggml_init failed\n");
        if (wctx != NULL) {
            ggml_free(wctx);
        }
        if (ctx != NULL) {
            ggml_free(ctx);
        }
        return 1;
    }
    struct ggml_tensor *w = ggml_new_tensor_2d(wctx, type, k, m);
    struct ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    struct ggml_tensor *y = ggml_mul_mat(ctx, w, x);
    struct ggml_cgraph *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_backend_buffer_t wbuf = wbuft != NULL ? ggml_backend_alloc_ctx_tensors_from_buft(wctx, wbuft)
                                               : ggml_backend_alloc_ctx_tensors(wctx, backend);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (wbuf == NULL || buf == NULL) {
        fprintf(stderr, "c_abi: matmul: no buffer for %s\n", ggml_type_name(type));
        if (wbuf != NULL) {
            ggml_backend_buffer_free(wbuf);
        }
        if (buf != NULL) {
            ggml_backend_buffer_free(buf);
        }
        ggml_free(ctx);
        ggml_free(wctx);
        return 1;
    }
    const char *where = wbuft != NULL ? ggml_backend_buft_name(wbuft) : "plain";
    if (wbuft != NULL && w->extra == NULL) {
        /* The buffer keeps no repacked layout for this type and shape on this CPU: nothing to check. */
        printf("c_abi: matmul: %s is not repacked on this CPU\n", ggml_type_name(type));
        ggml_backend_buffer_free(buf);
        ggml_backend_buffer_free(wbuf);
        ggml_free(ctx);
        ggml_free(wctx);
        return 0;
    }
    (*ran)++;

    uint32_t state = seed;
    float *wf = (float *)malloc(sizeof(float) * (size_t)(m * k));
    float *xf = (float *)malloc(sizeof(float) * (size_t)(n * k));
    float *xq = (float *)malloc(sizeof(float) * (size_t)(n * k));
    float *yf = (float *)malloc(sizeof(float) * (size_t)(m * n));
    const size_t wbytes = ggml_row_size(type, k) * (size_t)m;
    void *wq = malloc(wbytes);
    int failed = 0;
    if (wf == NULL || xf == NULL || xq == NULL || yf == NULL || wq == NULL) {
        fprintf(stderr, "c_abi: matmul: out of memory\n");
        failed = 1;
    } else {
        /* Every row gets its own magnitude, so the per-block scales differ between the rows. */
        for (int64_t i = 0; i < m; i++) {
            const float row_scale = 0.25f + 0.5f * (float)(i % 5);
            for (int64_t j = 0; j < k; j++) {
                wf[i * k + j] =
                    row_scale * (mode == JLLAMA_KQ_EXTREME ? jllama_kq_extreme_sign(j) : jllama_kq_random(&state));
            }
        }
        for (int64_t c = 0; c < n; c++) {
            if (mode == JLLAMA_KQ_RANDOM) {
                jllama_kq_random_activations(xf + c * k, k, &state);
            } else {
                jllama_kq_grid_activations(xf + c * k, xq + c * k, k, jllama_kq_activation_block(type), mode, &state);
            }
        }
        ggml_quantize_chunk(type, wf, wq, 0, m, k, NULL);
        ggml_backend_tensor_set(w, wq, 0, wbytes);
        ggml_backend_tensor_set(x, xf, 0, sizeof(float) * (size_t)(n * k));
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "c_abi: matmul: the graph did not compute for %s\n", ggml_type_name(type));
            failed = 1;
        } else {
            ggml_backend_tensor_get(y, yf, 0, sizeof(float) * (size_t)(m * n));
            /* The reference: the weights as ggml-base dequantizes them, the activations as the dot
             * product sees them -- through Q8_K for random ones, the integers of the grid for the others
             * (written with them). */
            ggml_get_type_traits(type)->to_float(wq, wf, m * k);
            if (mode == JLLAMA_KQ_RANDOM) {
                for (int64_t c = 0; c < n; c++) {
                    jllama_kq_through_q8_k(xf + c * k, xq + c * k, k);
                }
            }
            double worst = 0.0;
            for (int64_t c = 0; c < n && !failed; c++) {
                for (int64_t r = 0; r < m; r++) {
                    double sum = 0.0;
                    double size = 0.0;
                    for (int64_t j = 0; j < k; j++) {
                        const double t = (double)wf[r * k + j] * (double)xq[c * k + j];
                        sum += t;
                        size += fabs(t);
                    }
                    const double got = (double)yf[c * m + r];
                    const double err = fabs(got - sum) / (size > 0.0 ? size : 1.0);
                    if (err > worst) {
                        worst = err;
                    }
                    if (!(err <= 1e-6)) {
                        fprintf(stderr,
                                "c_abi: matmul: %s (%s, %s) row %lld column %lld: %.6f, the reference %.6f "
                                "(relative %.3g)\n",
                                ggml_type_name(type), where, jllama_kq_mode_name(mode), (long long)r, (long long)c, got,
                                sum, err);
                        failed = 1;
                        break;
                    }
                }
            }
            if (!failed) {
                printf("c_abi: matmul: %s (%s, %s) %lldx%lld times %lld columns within %.2g of the reference\n",
                       ggml_type_name(type), where, jllama_kq_mode_name(mode), (long long)m, (long long)k, (long long)n,
                       worst);
            }
        }
    }
    free(wq);
    free(yf);
    free(xq);
    free(xf);
    free(wf);
    ggml_backend_buffer_free(buf);
    ggml_backend_buffer_free(wbuf);
    ggml_free(ctx);
    ggml_free(wctx);
    return failed;
}

/* MUL_MAT_ID: n_expert experts of m x k weights of `type` in a buffer of `wbuft`, n tokens each routed to two
 * different experts, and `rows` activation rows per token -- 1, the row every slot reads (a mixture of experts'
 * gate and up projections), or 2, a row per slot (its down projection). The routing gives every expert a share
 * of the tokens and the token order differs per expert, so the batched path of patches/0022 gathers rows from
 * all over the batch. Returns 0 when every product is within tolerance of the reference, or when `wbuft` does
 * not repack the type on this CPU (said so, *ran left as it was; otherwise incremented), else 1. */
static int jllama_kq_check_moe(ggml_backend_t backend, ggml_backend_buffer_type_t wbuft, enum ggml_type type,
                               enum jllama_kq_mode mode, int64_t n_expert, int64_t m, int64_t n, int64_t rows,
                               int64_t k, uint32_t seed, int *ran) {
    const int64_t n_used = 2;
    const struct ggml_init_params ip = {ggml_tensor_overhead() * 8 + ggml_graph_overhead(), NULL, true};
    struct ggml_context *wctx = ggml_init(ip);
    struct ggml_context *ctx = ggml_init(ip);
    if (wctx == NULL || ctx == NULL) {
        fprintf(stderr, "c_abi: mul_mat_id: ggml_init failed\n");
        if (wctx != NULL) {
            ggml_free(wctx);
        }
        if (ctx != NULL) {
            ggml_free(ctx);
        }
        return 1;
    }
    struct ggml_tensor *w = ggml_new_tensor_3d(wctx, type, k, m, n_expert);
    struct ggml_tensor *x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, rows, n);
    struct ggml_tensor *ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n);
    struct ggml_tensor *y = ggml_mul_mat_id(ctx, w, x, ids);
    struct ggml_cgraph *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, wbuft);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (wbuf == NULL || buf == NULL) {
        fprintf(stderr, "c_abi: mul_mat_id: no buffer for %s\n", ggml_type_name(type));
        if (wbuf != NULL) {
            ggml_backend_buffer_free(wbuf);
        }
        if (buf != NULL) {
            ggml_backend_buffer_free(buf);
        }
        ggml_free(ctx);
        ggml_free(wctx);
        return 1;
    }
    if (w->extra == NULL) {
        printf("c_abi: mul_mat_id: %s is not repacked on this CPU\n", ggml_type_name(type));
        ggml_backend_buffer_free(buf);
        ggml_backend_buffer_free(wbuf);
        ggml_free(ctx);
        ggml_free(wctx);
        return 0;
    }
    (*ran)++;

    uint32_t state = seed;
    const int64_t w_values = m * n_expert * k;
    float *wf = (float *)malloc(sizeof(float) * (size_t)w_values);
    float *xf = (float *)malloc(sizeof(float) * (size_t)(n * rows * k));
    float *xq = (float *)malloc(sizeof(float) * (size_t)(n * rows * k));
    float *yf = (float *)malloc(sizeof(float) * (size_t)(m * n_used * n));
    int32_t *route = (int32_t *)malloc(sizeof(int32_t) * (size_t)(n_used * n));
    const size_t wbytes = ggml_row_size(type, k) * (size_t)(m * n_expert);
    void *wq = malloc(wbytes);
    int failed = 0;
    if (wf == NULL || xf == NULL || xq == NULL || yf == NULL || route == NULL || wq == NULL) {
        fprintf(stderr, "c_abi: mul_mat_id: out of memory\n");
        failed = 1;
    } else {
        /* every row of every expert its own magnitude */
        for (int64_t i = 0; i < m * n_expert; i++) {
            const float row_scale = 0.25f + 0.5f * (float)(i % 7);
            for (int64_t j = 0; j < k; j++) {
                wf[i * k + j] =
                    row_scale * (mode == JLLAMA_KQ_EXTREME ? jllama_kq_extreme_sign(j) : jllama_kq_random(&state));
            }
        }
        for (int64_t r = 0; r < n * rows; r++) {
            jllama_kq_grid_activations(xf + r * k, xq + r * k, k, jllama_kq_activation_block(type), mode, &state);
        }
        /* token c: expert c % n_expert and another one, 1 to n_expert - 1 further on, which changes every
         * n_expert tokens */
        for (int64_t c = 0; c < n; c++) {
            const int64_t first = c % n_expert;
            route[c * n_used] = (int32_t)first;
            route[c * n_used + 1] = (int32_t)((first + 1 + (c / n_expert) % (n_expert - 1)) % n_expert);
        }
        ggml_quantize_chunk(type, wf, wq, 0, m * n_expert, k, NULL);
        ggml_backend_tensor_set(w, wq, 0, wbytes);
        ggml_backend_tensor_set(x, xf, 0, sizeof(float) * (size_t)(n * rows * k));
        ggml_backend_tensor_set(ids, route, 0, sizeof(int32_t) * (size_t)(n_used * n));
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "c_abi: mul_mat_id: the graph did not compute for %s\n", ggml_type_name(type));
            failed = 1;
        } else {
            ggml_backend_tensor_get(y, yf, 0, sizeof(float) * (size_t)(m * n_used * n));
            ggml_get_type_traits(type)->to_float(wq, wf, w_values);
            double worst = 0.0;
            for (int64_t c = 0; c < n && !failed; c++) {
                for (int64_t sl = 0; sl < n_used && !failed; sl++) {
                    const int64_t e = route[c * n_used + sl];
                    const float *xr = xq + (c * rows + (rows == 1 ? 0 : sl)) * k;
                    for (int64_t r = 0; r < m; r++) {
                        const float *wr = wf + (e * m + r) * k;
                        double sum = 0.0;
                        double size = 0.0;
                        for (int64_t j = 0; j < k; j++) {
                            const double t = (double)wr[j] * (double)xr[j];
                            sum += t;
                            size += fabs(t);
                        }
                        const double got = (double)yf[(c * n_used + sl) * m + r];
                        const double err = fabs(got - sum) / (size > 0.0 ? size : 1.0);
                        if (err > worst) {
                            worst = err;
                        }
                        if (!(err <= 1e-6)) {
                            fprintf(stderr,
                                    "c_abi: mul_mat_id: %s (%s, %lld rows per token) token %lld slot %lld expert %lld "
                                    "row %lld: %.6f, the reference %.6f (relative %.3g)\n",
                                    ggml_type_name(type), jllama_kq_mode_name(mode), (long long)rows, (long long)c,
                                    (long long)sl, (long long)e, (long long)r, got, sum, err);
                            failed = 1;
                            break;
                        }
                    }
                }
            }
            if (!failed) {
                printf("c_abi: mul_mat_id: %s (%s) %lld experts of %lldx%lld, %lld tokens, %lld rows per token "
                       "within %.2g of the reference\n",
                       ggml_type_name(type), jllama_kq_mode_name(mode), (long long)n_expert, (long long)m, (long long)k,
                       (long long)n, (long long)rows, worst);
            }
        }
    }
    free(wq);
    free(route);
    free(yf);
    free(xq);
    free(xf);
    free(wf);
    ggml_backend_buffer_free(buf);
    ggml_backend_buffer_free(wbuf);
    ggml_free(ctx);
    ggml_free(wctx);
    return failed;
}

/* The CPU device's CPU_REPACK buffer type, or NULL when the build has none. */
static ggml_backend_buffer_type_t jllama_kq_repack_buffer_type(ggml_backend_t backend) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    void *proc = ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    ggml_backend_dev_get_extra_bufts_t get_extra = NULL;
    if (proc == NULL) {
        return NULL;
    }
    memcpy(&get_extra, &proc, sizeof(get_extra));
    for (ggml_backend_buffer_type_t *buft = get_extra(dev); buft != NULL && *buft != NULL; ++buft) {
        if (strcmp(ggml_backend_buft_name(*buft), "CPU_REPACK") == 0) {
            return *buft;
        }
    }
    return NULL;
}

/* Whether the CPU backend ggml chose reports `name` among its features (ggml_backend_get_features). */
static int jllama_kq_cpu_has_feature(ggml_backend_reg_t reg, const char *name) {
    void *proc = ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_features");
    ggml_backend_get_features_t get_features = NULL;
    if (proc == NULL) {
        return 0;
    }
    memcpy(&get_features, &proc, sizeof(get_features));
    for (struct ggml_backend_feature *f = get_features(reg); f != NULL && f->name != NULL; f++) {
        if (strcmp(f->name, name) == 0) {
            return 1;
        }
    }
    return 0;
}

/* Every quantized type through the CPU backend, on three threads: six rows -- llamafile's
 * tinyBLAS_Q0_VXE takes only even row and column counts, tinyBLAS_QK_VXE any -- times column counts
 * that take each of tinyBLAS_QK_VXE's tile widths (4, 2, 1) and the one-column path ggml keeps for
 * itself; two columns reach tinyBLAS_Q0_VXE, one and seven the type's dot product, eight x86's tiled
 * kernel of the K-quants and IQ4_XS. Then the types a CPU may repack, through the CPU_REPACK buffer, over 64
 * rows for one column (gemv), seven (gemm's tail of 4 columns) and 24 (its main loop of 16 columns and a
 * tail), on three threads and on one, where a call spans several groups of interleaved rows. Returns 0 on
 * success. */
static int jllama_check_kquant_matmul(void) {
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
    if (backend == NULL) {
        fprintf(stderr, "c_abi: matmul: no CPU backend\n");
        return 1;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    int failed = 0;
    const char *required = getenv("JLLAMA_C_ABI_REQUIRE_CPU_FEATURE");
    if (required != NULL && required[0] != '\0') {
        if (jllama_kq_cpu_has_feature(reg, required)) {
            printf("c_abi: matmul: the CPU backend reports %s\n", required);
        } else {
            fprintf(stderr,
                    "c_abi: matmul: the CPU backend does not report %s, which JLLAMA_C_ABI_REQUIRE_CPU_FEATURE "
                    "asks for: ggml loaded another CPU module than the one this run is for\n",
                    required);
            failed = 1;
        }
    }
    /* ISO C has no cast from an object pointer to a function pointer; memcpy is the conversion it allows. */
    void *proc = ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    ggml_backend_set_n_threads_t set_threads = NULL;
    if (proc != NULL) {
        memcpy(&set_threads, &proc, sizeof(set_threads));
    }
    if (set_threads != NULL) {
        set_threads(backend, 3);
    }
    const enum ggml_type k_types[] = {GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K};
    const enum ggml_type types[] = {GGML_TYPE_Q2_K, GGML_TYPE_Q3_K,  GGML_TYPE_Q4_K,   GGML_TYPE_Q5_K,  GGML_TYPE_Q6_K,
                                    GGML_TYPE_Q1_0, GGML_TYPE_Q4_0,  GGML_TYPE_Q4_1,   GGML_TYPE_Q5_0,  GGML_TYPE_Q5_1,
                                    GGML_TYPE_Q8_0, GGML_TYPE_MXFP4, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS};
    const enum ggml_type repack_types[] = {GGML_TYPE_Q4_0, GGML_TYPE_Q4_K,  GGML_TYPE_IQ4_NL,
                                           GGML_TYPE_Q8_0, GGML_TYPE_MXFP4, GGML_TYPE_Q2_K,
                                           GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,  GGML_TYPE_Q1_0};
    const enum jllama_kq_mode modes[] = {JLLAMA_KQ_GRID, JLLAMA_KQ_OFFSET, JLLAMA_KQ_EXTREME};
    const int64_t columns[] = {1, 2, 7, 8};
    /* {threads, columns}: on three threads the CPU_REPACK buffer hands each gemm and gemv call 8 rows, one group of
     * interleaved rows; on one thread a call gets all 64, so a kernel that reads the wrong group shows there */
    const int repack_runs[][2] = {{3, 1}, {3, 7}, {3, 24}, {1, 1}, {1, 24}};
    int ran = 0;
    for (size_t t = 0; t < sizeof(k_types) / sizeof(k_types[0]); t++) {
        for (size_t c = 0; c < sizeof(columns) / sizeof(columns[0]); c++) {
            failed |= jllama_kq_check_type(backend, NULL, k_types[t], JLLAMA_KQ_RANDOM, 6, columns[c],
                                           2 * JLLAMA_KQ_BLOCK, (uint32_t)(17 + 31 * t + c), &ran);
        }
    }
    for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); t++) {
        for (size_t c = 0; c < sizeof(columns) / sizeof(columns[0]); c++) {
            for (size_t md = 0; md < sizeof(modes) / sizeof(modes[0]); md++) {
                failed |= jllama_kq_check_type(backend, NULL, types[t], modes[md], 6, columns[c], 2 * JLLAMA_KQ_BLOCK,
                                               (uint32_t)(101 + 31 * t + 7 * c + 1000 * md), &ran);
            }
        }
    }
    ggml_backend_buffer_type_t repack = jllama_kq_repack_buffer_type(backend);
    if (repack == NULL) {
        printf("c_abi: matmul: this build has no CPU_REPACK buffer\n");
    } else {
        int repacked = 0;
        for (size_t r = 0; r < sizeof(repack_runs) / sizeof(repack_runs[0]); r++) {
            if (set_threads == NULL && repack_runs[r][0] != 3) {
                continue;
            }
            if (set_threads != NULL) {
                set_threads(backend, repack_runs[r][0]);
            }
            for (size_t t = 0; t < sizeof(repack_types) / sizeof(repack_types[0]); t++) {
                for (size_t md = 0; md < sizeof(modes) / sizeof(modes[0]); md++) {
                    failed |= jllama_kq_check_type(backend, repack, repack_types[t], modes[md], 64, repack_runs[r][1],
                                                   2 * JLLAMA_KQ_BLOCK, (uint32_t)(307 + 31 * t + 7 * r + 1000 * md),
                                                   &repacked);
                }
            }
        }
        printf("c_abi: matmul: %d repacked checks ran\n", repacked);
        /* MUL_MAT_ID over the repacked experts, on both paths of patches/0022's switch where the build has it
         * (upstream's token-by-token gemv, and the batched one that gathers an expert's tokens into gemm):
         * one token (gemv only), seven and 24 (an expert gets up to 12 rows), on three threads */
        void *set_proc = ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_repack_mmid_batched");
        void (*set_batched)(_Bool) = NULL;
        if (set_proc != NULL) {
            memcpy(&set_batched, &set_proc, sizeof(set_batched));
        }
        if (set_threads != NULL) {
            set_threads(backend, 3);
        }
        const int64_t moe_tokens[] = {1, 7, 24};
        int moe_ran = 0;
        for (int path = 0; path < (set_batched != NULL ? 2 : 1); path++) {
            const int before = moe_ran;
            if (set_batched != NULL) {
                set_batched(path == 0);
            }
            for (size_t t = 0; t < sizeof(repack_types) / sizeof(repack_types[0]); t++) {
                for (size_t nt = 0; nt < sizeof(moe_tokens) / sizeof(moe_tokens[0]); nt++) {
                    for (int64_t rows = 1; rows <= 2; rows++) {
                        failed |= jllama_kq_check_moe(backend, repack, repack_types[t], JLLAMA_KQ_GRID, 4, 32,
                                                      moe_tokens[nt], rows, 2 * JLLAMA_KQ_BLOCK,
                                                      (uint32_t)(709 + 31 * t + 7 * nt + 3 * rows), &moe_ran);
                    }
                }
            }
            printf("c_abi: mul_mat_id: %s path: %d checks ran\n",
                   set_batched == NULL ? "the build's" : (path == 0 ? "the batched" : "the token-by-token"),
                   moe_ran - before);
        }
        if (set_batched != NULL) {
            set_batched(1);
        }
        if (moe_ran == 0 && repacked != 0) {
            fprintf(stderr, "c_abi: mul_mat_id: types are repacked for MUL_MAT but none for MUL_MAT_ID\n");
            failed = 1;
        }
        if (repacked == 0 && (jllama_kq_cpu_has_feature(reg, "AVX2") || jllama_kq_cpu_has_feature(reg, "DOTPROD") ||
                              jllama_kq_cpu_has_feature(reg, "VXE"))) {
            fprintf(stderr, "c_abi: matmul: the CPU reports AVX2, DOTPROD or VXE and repacked none of the types\n");
            failed = 1;
        }
    }
    printf("c_abi: matmul: %d plain checks ran\n", ran);
    ggml_backend_free(backend);
    return failed;
}

#endif
