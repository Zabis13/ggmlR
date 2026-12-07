#define _CRT_SECURE_NO_DEPRECATE // Disables "unsafe" warnings on Windows
#define _USE_MATH_DEFINES // For M_PI on MSVC

#include "ggml-backend.h"
#include "ggml-impl.h"
#include "ggml-threading.h"
#include "ggml-cpu.h"
#include "ggml.h"

// FIXME: required here for quantization functions
#include "ggml-quants.h"

#ifdef GGML_USE_CPU_HBM
#include <hbwmalloc.h>
#endif

#if defined(_MSC_VER) || defined(__MINGW32__)
#include <malloc.h> // using malloc.h with MSC/MINGW
#elif !defined(__FreeBSD__) && !defined(__NetBSD__) && !defined(__OpenBSD__)
#include <alloca.h>
#endif

#include <assert.h>
#include <errno.h>
#include <time.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <float.h>
#include <limits.h>
#include <stdarg.h>
#include <signal.h>
#if defined(__gnu_linux__)
#include <syscall.h>
#endif

#if defined(__APPLE__)
#include <unistd.h>
#include <mach/mach.h>
#include <TargetConditionals.h>
#endif

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
    #define NOMINMAX
#endif
#include <windows.h>
#endif

#define UNUSED GGML_UNUSED


struct ggml_hash_set ggml_hash_set_new(size_t size) {
    size = ggml_hash_size(size);
    struct ggml_hash_set result;
    result.size = size;
    result.keys = GGML_MALLOC(sizeof(struct ggml_tensor *) * size);
    result.used = GGML_CALLOC(ggml_bitset_size(size), sizeof(ggml_bitset_t));
    return result;
}

void ggml_hash_set_reset(struct ggml_hash_set * hash_set) {
    memset(hash_set->used, 0, sizeof(ggml_bitset_t) * ggml_bitset_size(hash_set->size));
}

void ggml_hash_set_free(struct ggml_hash_set * hash_set) {
    GGML_FREE(hash_set->used);
    GGML_FREE(hash_set->keys);
}

size_t ggml_hash_size(size_t min_sz) {
    // next primes after powers of two
    static const size_t primes[] = {
        2, 3, 5, 11, 17, 37, 67, 131, 257, 521, 1031,
        2053, 4099, 8209, 16411, 32771, 65537, 131101,
        262147, 524309, 1048583, 2097169, 4194319, 8388617,
        16777259, 33554467, 67108879, 134217757, 268435459,
        536870923, 1073741827, 2147483659
    };
    static const size_t n_primes = sizeof(primes)/sizeof(primes[0]);

    // find the smallest prime that is larger or equal than min_sz
    size_t l = 0;
    size_t r = n_primes;
    while (l < r) {
        size_t m = (l + r)/2;
        if (primes[m] < min_sz) {
            l = m + 1;
        } else {
            r = m;
        }
    }
    size_t sz = l < n_primes ? primes[l] : min_sz | 1;
    return sz;
}

struct hash_map {
    struct ggml_hash_set set;
    struct ggml_tensor ** vals;
};

static struct hash_map * ggml_new_hash_map(size_t size) {
    struct hash_map * result = GGML_MALLOC(sizeof(struct hash_map));
    result->set = ggml_hash_set_new(size);
    result->vals = GGML_CALLOC(result->set.size, sizeof(struct ggml_tensor *));
    return result;
}

static void ggml_hash_map_free(struct hash_map * map) {
    ggml_hash_set_free(&map->set);
    GGML_FREE(map->vals);
    GGML_FREE(map);
}

// utility functions to change gradients
// isrc is the index of tensor in cgraph->visited_has_set.keys
// the corresponding gradient (accumulators) are also at position isrc
// if tensor has a gradient accumulator, modify that accumulator in-place
// else if there is no gradient for tensor, set the corresponding value
// else, just add/subtract/etc. the gradients

static void ggml_add_or_set(
        struct ggml_context * ctx,
        struct ggml_cgraph  * cgraph,
        size_t                isrc,
        struct ggml_tensor  * tensor) {
    struct ggml_tensor * src = cgraph->visited_hash_set.keys[isrc];
    GGML_ASSERT(src);
    if (cgraph->grads[isrc]) {
        cgraph->grads[isrc] = ggml_add_impl(ctx, cgraph->grads[isrc], tensor, /*inplace =*/ cgraph->grad_accs[isrc]);
    } else {
        cgraph->grads[isrc] = tensor;
    }
    ggml_format_name(cgraph->grads[isrc], "grad for %s", src->name);
    ggml_build_forward_expand(cgraph, cgraph->grads[isrc]);
}

static void ggml_acc_or_set(
        struct ggml_context * ctx,
        struct ggml_cgraph  * cgraph,
        size_t                isrc,
        struct ggml_tensor  * tensor,
        const  size_t         nb1,
        const  size_t         nb2,
        const  size_t         nb3,
        const  size_t         offset) {
    struct ggml_tensor * src = cgraph->visited_hash_set.keys[isrc];
    GGML_ASSERT(src);
    if (cgraph->grads[isrc]) {
        cgraph->grads[isrc] = ggml_acc_impl(ctx, cgraph->grads[isrc], tensor, nb1, nb2, nb3, offset, cgraph->grad_accs[isrc]);
    } else {
        struct ggml_tensor * a_zero = ggml_scale(ctx, src, 0.0f); // FIXME this is going to produce NaN if a contains inf/NaN
        cgraph->grads[isrc] = ggml_acc_impl(ctx, a_zero, tensor, nb1, nb2, nb3, offset, false);
    }
    ggml_format_name(cgraph->grads[isrc], "grad for %s", cgraph->visited_hash_set.keys[isrc]->name);
    ggml_build_forward_expand(cgraph, cgraph->grads[isrc]);
}

static void ggml_add1_or_set(
        struct ggml_context * ctx,
        struct ggml_cgraph  * cgraph,
        size_t                isrc,
        struct ggml_tensor  * tensor) {
    struct ggml_tensor * src = cgraph->visited_hash_set.keys[isrc];
    GGML_ASSERT(src);
    if (cgraph->grads[isrc]) {
        cgraph->grads[isrc] = ggml_add1_impl(ctx, cgraph->grads[isrc], tensor, cgraph->grad_accs[isrc]);
    } else {
        cgraph->grads[isrc] = ggml_repeat(ctx, tensor, src);
    }
    ggml_format_name(cgraph->grads[isrc], "grad for %s", src->name);
    ggml_build_forward_expand(cgraph, cgraph->grads[isrc]);
}

static void ggml_sub_or_set(
        struct ggml_context * ctx,
        struct ggml_cgraph  * cgraph,
        size_t                isrc,
        struct ggml_tensor  * tensor) {
    struct ggml_tensor * src = cgraph->visited_hash_set.keys[isrc];
    GGML_ASSERT(src);
    if (cgraph->grads[isrc]) {
        cgraph->grads[isrc] = ggml_sub_impl(ctx, cgraph->grads[isrc], tensor, cgraph->grad_accs[isrc]);
    } else {
        cgraph->grads[isrc] = ggml_neg(ctx, tensor);
    }
    ggml_format_name(cgraph->grads[isrc], "grad for %s", src->name);
    ggml_build_forward_expand(cgraph, cgraph->grads[isrc]);
}

static void ggml_compute_backward(
        struct ggml_context * ctx, struct ggml_cgraph * cgraph, int i, const bool * grads_needed) {
    struct ggml_tensor * tensor = cgraph->nodes[i];
    struct ggml_tensor * grad   = ggml_graph_get_grad(cgraph, tensor);

    if (!grad) {
        return;
    }

    struct ggml_tensor * src0 = tensor->src[0];
    struct ggml_tensor * src1 = tensor->src[1];
    struct ggml_tensor * src2 = tensor->src[2];
    struct ggml_hash_set * hash_set = &cgraph->visited_hash_set;
    const size_t isrc0 = src0 ? ggml_hash_find(hash_set, src0) : (size_t) -1;
    const size_t isrc1 = src1 ? ggml_hash_find(hash_set, src1) : (size_t) -1;
    const size_t isrc2 = src2 ? ggml_hash_find(hash_set, src2) : (size_t) -1;
    const bool src0_needs_grads = src0 && isrc0 != GGML_HASHSET_FULL && ggml_bitset_get(hash_set->used, isrc0) && grads_needed[isrc0];
    const bool src1_needs_grads = src1 && isrc1 != GGML_HASHSET_FULL && ggml_bitset_get(hash_set->used, isrc1) && grads_needed[isrc1];
    const bool src2_needs_grads = src2 && isrc2 != GGML_HASHSET_FULL && ggml_bitset_get(hash_set->used, isrc2) && grads_needed[isrc2];

    switch (tensor->op) {
        case GGML_OP_DUP: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, grad);
            }
        } break;
        case GGML_OP_ADD: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, grad);
            }
            if (src1_needs_grads) {
                struct ggml_tensor * tmp = grad;
                if (!ggml_are_same_shape(src0, src1)) {
                    tmp = ggml_repeat_back(ctx, tmp, src1);
                }
                ggml_add_or_set(ctx, cgraph, isrc1, tmp);
            }
        } break;
        case GGML_OP_ADD1: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, grad);
            }
            if (src1_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc1, ggml_mean(ctx, grad)); // TODO: should probably be sum instead of mean
            }
        } break;
        case GGML_OP_ACC: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, grad);
            }
            if (src1_needs_grads) {
                const size_t nb1    = ((int32_t *) tensor->op_params)[0];
                const size_t nb2    = ((int32_t *) tensor->op_params)[1];
                const size_t nb3    = ((int32_t *) tensor->op_params)[2];
                const size_t offset = ((int32_t *) tensor->op_params)[3];

                struct ggml_tensor * tensor_grad_view = ggml_view_4d(ctx,
                    grad, src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
                    nb1, nb2, nb3, offset);

                ggml_add_or_set(ctx, cgraph, isrc1, ggml_reshape(ctx, ggml_cont(ctx, tensor_grad_view), src1));
            }
        } break;
        case GGML_OP_SUB: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, grad);
            }
            if (src1_needs_grads) {
                ggml_sub_or_set(ctx, cgraph, isrc1, grad);
            }
        } break;
        case GGML_OP_MUL: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_mul(ctx, grad, src1));
            }
            if (src1_needs_grads) {
                struct ggml_tensor * tmp = ggml_mul(ctx, src0, grad);
                if (!ggml_are_same_shape(src0, src1)) {
                    tmp = ggml_repeat_back(ctx, tmp, src1);
                }
                ggml_add_or_set(ctx, cgraph, isrc1, tmp);
            }
        } break;
        case GGML_OP_DIV: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_div(ctx, grad, src1));
            }
            if (src1_needs_grads) {
                ggml_sub_or_set(ctx, cgraph, isrc1, ggml_mul(ctx, grad, ggml_div(ctx, tensor, src1)));
            }
        } break;
        case GGML_OP_SQR: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_scale(ctx, ggml_mul(ctx, src0, grad), 2.0f));
            }
        } break;
        case GGML_OP_SQRT: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_scale(ctx, ggml_div(ctx, grad, tensor), 0.5f));
            }
        } break;
        case GGML_OP_LOG: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_div(ctx, grad, src0));
            }
        } break;
        case GGML_OP_SIN: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_mul(ctx, grad, ggml_cos(ctx, src0)));
            }
        } break;
        case GGML_OP_COS: {
            if (src0_needs_grads) {
                ggml_sub_or_set(ctx, cgraph, isrc0, ggml_mul(ctx, grad, ggml_sin(ctx, src0)));
            }
        } break;
        case GGML_OP_SUM: {
            if (src0_needs_grads) {
                ggml_add1_or_set(ctx, cgraph, isrc0, grad);
            }
        } break;
        case GGML_OP_SUM_ROWS: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_repeat(ctx, grad, src0));
            }
        } break;
        case GGML_OP_MEAN: {
            if (src0_needs_grads) {
                // DIVERGENCE from upstream: upstream routes this through
                // ggml_add1_or_set, which asserts ggml_is_scalar() on the gradient
                // and therefore only handles ggml_mean() of a 1D tensor. But the
                // forward op reduces ne[0] alone and returns {1, ne[1], ne[2], ne[3]},
                // so for any input with ne[1] > 1 the backward pass aborts even
                // though the forward is well-defined. Broadcast the scaled gradient
                // back over ne[0] instead, exactly as GGML_OP_SUM_ROWS does above --
                // mean is sum_rows scaled by 1/ne[0], so the gradients match.
                ggml_add_or_set(ctx, cgraph, isrc0,
                    ggml_repeat(ctx, ggml_scale_impl(ctx, grad, 1.0f/src0->ne[0], 0.0, false), src0));
            }
        } break;
        case GGML_OP_REPEAT: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_repeat_back(ctx, grad, src0));
            }
        } break;
        case GGML_OP_REPEAT_BACK: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_repeat(ctx, grad, src0));
            }
        } break;
        case GGML_OP_RMS_NORM: {
            if (src0_needs_grads) {
                float eps;
                memcpy(&eps, tensor->op_params, sizeof(float));
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_rms_norm_back(ctx, grad, src0, eps));
            }
        } break;
        // DIVERGENCE from upstream: ggml has no backward for NORM, so upstream
        // leaves LayerNorm inference-only and aborts here. LayerNorm is the
        // normalization of the original transformer, so a graph using it has to
        // be trainable -- hence ggml_norm_back() and its CPU/Vulkan kernels.
        case GGML_OP_NORM: {
            if (src0_needs_grads) {
                float eps;
                memcpy(&eps, tensor->op_params, sizeof(float));
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_norm_back(ctx, grad, src0, eps));
            }
        } break;
        case GGML_OP_MUL_MAT: {
            // https://cs231n.github.io/optimization-2/#staged
            // # forward pass
            // s0 = np.random.randn(5, 10)
            // s1 = np.random.randn(10, 3)
            // t = s0.dot(s1)

            // # now suppose we had the gradient on t from above in the circuit
            // dt = np.random.randn(*t.shape) # same shape as t
            // ds0 = dt.dot(s1.T) #.T gives the transpose of the matrix
            // ds1 = t.T.dot(dt)

            // tensor.shape [m,p,qq,rr]
            // src0.shape   [n,m,q1,r1]
            // src1.shape   [n,p,qq,rr]

            if (src0_needs_grads) {
                GGML_ASSERT(grad->ne[2] == src1->ne[2]);
                GGML_ASSERT(grad->ne[3] == src1->ne[3]);
                struct ggml_tensor * tmp =
                    ggml_out_prod(ctx, // [n,m,qq,rr]
                        src1,          // [n,p,qq,rr]
                        grad);         // [m,p,qq,rr]
                if (!ggml_are_same_shape(tmp, src0)) {
                    GGML_ASSERT(tmp->ne[0] == src0->ne[0]);
                    GGML_ASSERT(tmp->ne[1] == src0->ne[1]);
                    GGML_ASSERT(tmp->ne[3] == 1);

                    const int64_t nr2 = tmp->ne[2] / src0->ne[2];
                    const size_t nb2 = tmp->nb[2] * nr2;
                    const size_t nb3 = tmp->nb[2];

                    tmp = ggml_view_4d(ctx, tmp, src0->ne[0], src0->ne[1], src0->ne[2], nr2, tmp->nb[1], nb2, nb3, 0);
                    tmp = ggml_repeat_back(ctx, tmp, src0);
                }
                ggml_add_or_set(ctx, cgraph, isrc0, tmp);
            }
            if (src1_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc1,
                        // ggml_mul_mat(ctx,                   // [n,p,qq,rr]
                        //     ggml_cont(ctx,                  // [m,n,q1,r1]
                        //         ggml_transpose(ctx, src0)), // [m,n,q1,r1]
                        //     grad),                          // [m,p,qq,rr]

                        // when src0 is bigger than tensor->grad (this is mostly the case in llama),
                        // avoid transpose of src0, rather transpose smaller tensor->grad
                        // and then use ggml_out_prod
                        ggml_out_prod(ctx,      // [n,p,qq,rr]
                            src0,               // [n,m,q1,r1]
                            ggml_transpose(ctx, // [p,m,qq,rr]
                                grad)));        // [m,p,qq,rr]
            }
        } break;
        case GGML_OP_SCALE: {
            if (src0_needs_grads) {
                float s;
                memcpy(&s, tensor->op_params, sizeof(float));
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_scale_impl(ctx, grad, s, 0.0, false));
            }
        } break;
        // DIVERGENCE from upstream (ggmlR): no backward for CLAMP upstream, so a clamp in
        // a trainable graph aborted in ggml_build_backward_expand. The gradient
        // passes through where min <= x <= max (PyTorch convention) and is zero
        // outside. The mask is built from existing ops so every backend that
        // runs STEP and SCALE (bias) can run it; +-Inf bounds work as well.
        case GGML_OP_CLAMP: {
            if (src0_needs_grads) {
                float cmin;
                float cmax;
                memcpy(&cmin, (const float *) tensor->op_params + 0, sizeof(float));
                memcpy(&cmax, (const float *) tensor->op_params + 1, sizeof(float));
                // ge_min = 1 - step(min - x),  le_max = 1 - step(x - max)
                struct ggml_tensor * ge_min = ggml_scale_bias(ctx,
                    ggml_step(ctx, ggml_scale_bias(ctx, src0, -1.0f,  cmin)), -1.0f, 1.0f);
                struct ggml_tensor * le_max = ggml_scale_bias(ctx,
                    ggml_step(ctx, ggml_scale_bias(ctx, src0,  1.0f, -cmax)), -1.0f, 1.0f);
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_mul(ctx, grad, ggml_mul(ctx, ge_min, le_max)));
            }
        } break;
        case GGML_OP_SET: {
            const size_t nb1    = ((const int32_t *) tensor->op_params)[0];
            const size_t nb2    = ((const int32_t *) tensor->op_params)[1];
            const size_t nb3    = ((const int32_t *) tensor->op_params)[2];
            const size_t offset = ((const int32_t *) tensor->op_params)[3];

            struct ggml_tensor * tensor_grad_view = NULL;

            if (src0_needs_grads || src1_needs_grads) {
                GGML_ASSERT(src0->type == tensor->type);
                GGML_ASSERT(!cgraph->grads[isrc0] ||                      cgraph->grads[isrc0]->type == grad->type);
                GGML_ASSERT(!cgraph->grads[isrc1] || !src1_needs_grads || cgraph->grads[isrc1]->type == grad->type);

                tensor_grad_view = ggml_view_4d(ctx,
                    grad, src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
                    nb1, nb2, nb3, offset);
            }

            if (src0_needs_grads) {
                struct ggml_tensor * tmp = ggml_neg(ctx, tensor_grad_view);
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_acc_impl(ctx, grad, tmp, nb1, nb2, nb3, offset, false));
            }

            if (src1_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc1, ggml_reshape(ctx, ggml_cont(ctx, tensor_grad_view), src1));
            }
        } break;
        case GGML_OP_CPY: {
            // cpy overwrites value of src1 by src0 and returns view(src1)
            // the overwriting is mathematically equivalent to:
            // tensor = src0 * 1 + src1 * 0
            if (src0_needs_grads) {
                // dsrc0 = dtensor * 1
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_reshape(ctx, grad, src0));
            }
            if (src1_needs_grads) {
                // dsrc1 = dtensor * 0 -> noop
            }
        } break;
        case GGML_OP_CONT: {
            // same as cpy
            if (src0_needs_grads) {
                // DIVERGENCE from upstream: upstream asserts the incoming grad is
                // contiguous. That makes cont(transpose(x)) untrainable, because
                // GGML_OP_TRANSPOSE's backward returns ggml_transpose(grad), which is
                // never contiguous -- so any graph that transposes to reach a
                // non-ne[0] reduction axis (e.g. batch-axis statistics in batch_norm)
                // aborts while building the backward pass. Materialize the gradient
                // instead, exactly as GGML_OP_RESHAPE does just below.
                GGML_ASSERT(!cgraph->grads[isrc0] || ggml_is_contiguous(cgraph->grads[isrc0]));
                GGML_ASSERT(ggml_nelements(tensor) == ggml_nelements(src0));
                struct ggml_tensor * grad_cont = ggml_is_contiguous(grad) ? grad : ggml_cont(ctx, grad);
                ggml_add_or_set(ctx, cgraph, isrc0,
                    ggml_are_same_shape(tensor, src0) ? grad_cont : ggml_reshape(ctx, grad_cont, src0));
            }
        } break;
        case GGML_OP_RESHAPE: {
            if (src0_needs_grads) {
                struct ggml_tensor * grad_cont = ggml_is_contiguous(grad) ? grad : ggml_cont(ctx, grad);
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_reshape(ctx, grad_cont, src0));
            }
        } break;
        case GGML_OP_VIEW: {
            if (src0_needs_grads) {
                size_t offset;

                memcpy(&offset, tensor->op_params, sizeof(offset));

                size_t nb1 = tensor->nb[1];
                size_t nb2 = tensor->nb[2];
                size_t nb3 = tensor->nb[3];

                if (cgraph->grads[isrc0] && src0->type != cgraph->grads[isrc0]->type) {
                    // gradient is typically F32, but src0 could be other type
                    size_t ng = ggml_element_size(cgraph->grads[isrc0]);
                    size_t n0 = ggml_element_size(src0);
                    GGML_ASSERT(offset % n0 == 0);
                    GGML_ASSERT(nb1 % n0 == 0);
                    GGML_ASSERT(nb2 % n0 == 0);
                    GGML_ASSERT(nb3 % n0 == 0);
                    offset = (offset / n0) * ng;
                    nb1 = (nb1 / n0) * ng;
                    nb2 = (nb2 / n0) * ng;
                    nb3 = (nb3 / n0) * ng;
                }

                ggml_acc_or_set(ctx, cgraph, isrc0, grad, nb1, nb2, nb3, offset);
            }
        } break;
        case GGML_OP_PERMUTE: {
            if (src0_needs_grads) {
                const int32_t * axes = (const int32_t *) tensor->op_params;
                // DIVERGENCE from upstream: upstream masks the stored axes with & 0x3,
                // i.e. modulo 4. ggml_permute() itself asserts only axis <
                // GGML_MAX_DIMS, which is 5, so an axis of 4 passes the forward pass and
                // is then silently read back here as axis 0 -- producing a wrong inverse
                // permutation with no diagnostic. There is no correct inverse to compute
                // in that case: axb[] holds four entries and ggml_permute() does not
                // reorder ne[4] to begin with. Assert instead of quietly
                // mis-differentiating.
                const int axis0 = axes[0];
                const int axis1 = axes[1];
                const int axis2 = axes[2];
                const int axis3 = axes[3];
                GGML_ASSERT(axis0 < 4 && axis1 < 4 && axis2 < 4 && axis3 < 4 &&
                    "backward pass for ggml_permute() does not support a 5th axis");
                int axb[4] = {0,0,0,0}; // axes backward
                axb[axis0] = 0;
                axb[axis1] = 1;
                axb[axis2] = 2;
                axb[axis3] = 3;
                // NOTE: the gradient stays a non-contiguous view here, matching upstream.
                // Wrapping it in ggml_cont() was tried and reverted: the backward passes
                // for CONT and RESHAPE already materialize a non-contiguous gradient, and
                // permute in practice appears alongside one of them, so three probe graphs
                // (single path, gradient accumulation via ggml_add_impl, and back-to-back
                // permutes with no cont between them) all train without it. Adding the
                // copy would cost one materialization per permute in every attention and
                // conv backward pass for no demonstrated benefit. If a graph ever does
                // trip GGML_ASSERT(nb00 == sizeof(src0_t)) with a permuted gradient in
                // src0 position, materialize here -- and add the graph as a test.
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_permute(ctx, grad, axb[0], axb[1], axb[2], axb[3]));
            }
        } break;
        case GGML_OP_TRANSPOSE: {
            if (src0_needs_grads) {
                // DIVERGENCE from upstream: upstream propagates ggml_transpose(grad)
                // as-is, which is a view with a permuted stride layout and is never
                // contiguous. Any binary op that later consumes this gradient as its
                // first operand then trips GGML_ASSERT(nb00 == sizeof(src0_t)) in the
                // CPU kernels (src1 tolerates non-contiguity, src0 does not), so a
                // graph that transposes to reach a non-ne[0] reduction axis -- such as
                // batch-axis statistics in batch_norm -- cannot be trained. Materialize
                // the transposed gradient so downstream ops see a dense tensor. Doing
                // it here rather than in the CPU kernels keeps every backend in sync.
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_cont(ctx, ggml_transpose(ctx, grad)));
            }
        } break;
        case GGML_OP_GET_ROWS: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_get_rows_back(ctx, grad, src1, src0));
            }
            if (src1_needs_grads) {
                // noop
            }
        } break;
        case GGML_OP_DIAG_MASK_INF: {
            if (src0_needs_grads) {
                /* ggml_diag_mask_inf_impl() shouldn't be here */
                /* ref:  https://github.com/ggml-org/llama.cpp/pull/4203#discussion_r1412377992 */
                const int n_past = ((const int32_t *) tensor->op_params)[0];
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_diag_mask_zero_impl(ctx, grad, n_past, false));
            }
        } break;
        case GGML_OP_DIAG_MASK_ZERO: {
            if (src0_needs_grads) {
                const int n_past = ((const int32_t *) tensor->op_params)[0];
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_diag_mask_zero_impl(ctx, grad, n_past, false));
            }
        } break;
        case GGML_OP_SOFT_MAX: {
            if (src0_needs_grads) {
                float scale    = 1.0f;
                float max_bias = 0.0f;

                memcpy(&scale,    (const float *) tensor->op_params + 0, sizeof(float));
                memcpy(&max_bias, (const float *) tensor->op_params + 1, sizeof(float));

                ggml_add_or_set(ctx, cgraph, isrc0, ggml_soft_max_ext_back(ctx, grad, tensor, scale, max_bias));
            }
            GGML_ASSERT((!src1 || !src1_needs_grads) && "backward pass for softmax mask not implemented");
        } break;
        case GGML_OP_ROPE: {
            if (src0_needs_grads) {
                //const int n_past = ((int32_t *) tensor->op_params)[0];
                const int n_dims     = ((const int32_t *) tensor->op_params)[1];
                const int mode       = ((const int32_t *) tensor->op_params)[2];
                //const int n_ctx      = ((int32_t *) tensor->op_params)[3];
                const int n_ctx_orig = ((const int32_t *) tensor->op_params)[4];
                float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
                int sections[4] = {0, 0, 0, 0};

                memcpy(&freq_base,   (const float *) tensor->op_params +  5, sizeof(float));
                memcpy(&freq_scale,  (const float *) tensor->op_params +  6, sizeof(float));
                memcpy(&ext_factor,  (const float *) tensor->op_params +  7, sizeof(float));
                memcpy(&attn_factor, (const float *) tensor->op_params +  8, sizeof(float));
                memcpy(&beta_fast,   (const float *) tensor->op_params +  9, sizeof(float));
                memcpy(&beta_slow,   (const float *) tensor->op_params + 10, sizeof(float));
                memcpy(&sections,                    tensor->op_params + 11, sizeof(sections));

                struct ggml_tensor * rope_back = grad->ne[2] == src1->ne[0] ?
                    ggml_rope_ext_back(ctx, grad, src1, src2, n_dims,
                        mode, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow) :
                    ggml_rope_multi_back(ctx, grad, src1, src2, n_dims, sections,
                        mode, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
                ggml_add_or_set(ctx, cgraph, isrc0, rope_back);
            }
            GGML_ASSERT((!src2 || !src2_needs_grads) && "gradients for freq factors not implemented");
        } break;
        case GGML_OP_IM2COL: {
            if (src1_needs_grads) {
                const int32_t s0    = ggml_get_op_params_i32(tensor, 0);
                const int32_t s1    = ggml_get_op_params_i32(tensor, 1);
                const int32_t p0    = ggml_get_op_params_i32(tensor, 2);
                const int32_t p1    = ggml_get_op_params_i32(tensor, 3);
                const int32_t d0    = ggml_get_op_params_i32(tensor, 4);
                const int32_t d1    = ggml_get_op_params_i32(tensor, 5);
                const bool    is_2D = ggml_get_op_params_i32(tensor, 6) == 1;

                // DIVERGENCE from upstream: fail here, with a reason, rather
                // than letting the scheduler abort later.
                //
                // The CPU backend refuses IM2COL_BACK unless BOTH its sources
                // are F32, and Vulkan has no shader for it at all. src0 here is
                // the convolution kernel, and it becomes src1 of im2col_back --
                // so an F16 kernel, the natural choice for inference weights,
                // leaves that node with no backend that can run it. Upstream's
                // only symptom is GGML_ASSERT(*cur_backend_id != -1) raised from
                // deep inside the scheduler, naming neither the op nor the cause.
                GGML_ASSERT(src0->type == GGML_TYPE_F32 &&
                    "convolution backward needs an F32 kernel: an F16 one leaves "
                    "im2col_back with no backend that can run it. Build the kernel "
                    "with GGML_TYPE_F32 to train it.");

                ggml_add_or_set(ctx, cgraph, isrc1, ggml_im2col_back(ctx, grad, src0, src1->ne, s0, s1, p0, p1, d0, d1, is_2D));
            }
        } break;
        case GGML_OP_FLASH_ATTN_EXT: {
            // DIVERGENCE from upstream: flash attention had no backward at all.
            // ggml_flash_attn_back() existed as an op with a CPU kernel, but the
            // constructor was a GGML_ABORT stub speaking the pre-_ext layout and
            // nothing ever wired it up here -- a kernel alone does not make an
            // op differentiable. Rewritten against the _ext contract and hooked
            // in, so a transformer's attention can now be trained through the
            // fused op instead of only through hand-lowered mul_mat/softmax.
            //
            // One ggml_flash_attn_back() call yields all three gradients packed
            // as [d_q | d_k | d_v]; each src takes a view of its own slice, so
            // attention is replayed once rather than once per input. src[3] is
            // the mask (constant, no gradient) and src[4] the sinks.
            struct ggml_tensor * mask = tensor->src[3];

            // The mask is a constant input; ggml never requests a gradient for it.
            GGML_ASSERT(!tensor->src[4] && "gradients with attention sinks are not supported");

            if (src0_needs_grads || src1_needs_grads || src2_needs_grads) {
                float scale         = 1.0f;
                float max_bias      = 0.0f;
                float logit_softcap = 0.0f;

                memcpy(&scale,         (const float *) tensor->op_params + 0, sizeof(float));
                memcpy(&max_bias,      (const float *) tensor->op_params + 1, sizeof(float));
                memcpy(&logit_softcap, (const float *) tensor->op_params + 2, sizeof(float));

                GGML_ASSERT(max_bias      == 0.0f && "backward for ALiBi (max_bias) is not implemented");
                GGML_ASSERT(logit_softcap == 0.0f && "backward for logit_softcap is not implemented");

                struct ggml_tensor * bk = ggml_flash_attn_back(ctx, src0, src1, src2, mask, grad, scale);

                const size_t offs_k = GGML_PAD(ggml_nelements(src0)*sizeof(float), GGML_MEM_ALIGN);
                const size_t offs_v = offs_k + GGML_PAD(ggml_nelements(src1)*sizeof(float), GGML_MEM_ALIGN);

                if (src0_needs_grads) {
                    struct ggml_tensor * d_q = ggml_view_4d(ctx, bk,
                        src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
                        src0->ne[0]*sizeof(float),
                        src0->ne[0]*src0->ne[1]*sizeof(float),
                        src0->ne[0]*src0->ne[1]*src0->ne[2]*sizeof(float),
                        0);
                    ggml_add_or_set(ctx, cgraph, isrc0, d_q);
                }
                if (src1_needs_grads) {
                    struct ggml_tensor * d_k = ggml_view_4d(ctx, bk,
                        src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
                        src1->ne[0]*sizeof(float),
                        src1->ne[0]*src1->ne[1]*sizeof(float),
                        src1->ne[0]*src1->ne[1]*src1->ne[2]*sizeof(float),
                        offs_k);
                    ggml_add_or_set(ctx, cgraph, isrc1, d_k);
                }
                if (src2_needs_grads) {
                    struct ggml_tensor * d_v = ggml_view_4d(ctx, bk,
                        src2->ne[0], src2->ne[1], src2->ne[2], src2->ne[3],
                        src2->ne[0]*sizeof(float),
                        src2->ne[0]*src2->ne[1]*sizeof(float),
                        src2->ne[0]*src2->ne[1]*src2->ne[2]*sizeof(float),
                        offs_v);
                    ggml_add_or_set(ctx, cgraph, isrc2, d_v);
                }
            }
        } break;
        case GGML_OP_SSM_CONV: {
            // DIVERGENCE from upstream: ggml has no backward for SSM_CONV at
            // all, which makes the convolution branch of a Mamba block
            // inference-only.
            //
            // One ggml_ssm_conv_back() call yields both gradients packed as
            // [d_sx | d_c]; each src then takes a view of its own half, so the
            // convolution runs once rather than once per input.
            if (src0_needs_grads || src1_needs_grads) {
                struct ggml_tensor * bk = ggml_ssm_conv_back(ctx, src0, src1, grad);

                if (src0_needs_grads) {
                    struct ggml_tensor * d_sx = ggml_view_3d(ctx, bk,
                        src0->ne[0], src0->ne[1], src0->ne[2],
                        src0->ne[0]*sizeof(float),
                        src0->ne[0]*src0->ne[1]*sizeof(float),
                        0);
                    ggml_add_or_set(ctx, cgraph, isrc0, d_sx);
                }
                if (src1_needs_grads) {
                    struct ggml_tensor * d_c = ggml_view_2d(ctx, bk,
                        src1->ne[0], src1->ne[1],
                        src1->ne[0]*sizeof(float),
                        ggml_nelements(src0)*sizeof(float));
                    ggml_add_or_set(ctx, cgraph, isrc1, d_c);
                }
            }
        } break;
        case GGML_OP_SSM_SCAN: {
            // DIVERGENCE from upstream: ggml has no backward for SSM_SCAN, so
            // the recurrent core of a Mamba block was inference-only.
            //
            // One ggml_ssm_scan_back() call produces all six gradients packed
            // as [d_s | d_x | d_dt | d_A | d_B | d_C]; each src takes a view of
            // its own slice, so the recurrence is replayed once rather than
            // once per input. src[6] is `ids`, which is integer and has no
            // gradient.
            //
            // K > 1 (ggml_ssm_scan_ext): `grad` covers every snapshot slot,
            // and ggml_ssm_scan_back reads K from its size, adding slot k's
            // gradient to the carry at token nt-1-k.
            const struct ggml_tensor * s   = tensor->src[0];
            const struct ggml_tensor * xx  = tensor->src[1];
            const struct ggml_tensor * dtt = tensor->src[2];
            const struct ggml_tensor * AA  = tensor->src[3];
            const struct ggml_tensor * BB  = tensor->src[4];
            const struct ggml_tensor * CC  = tensor->src[5];

            bool any = false;
            for (int j = 0; j < 6; ++j) {
                if (tensor->src[j] && grads_needed[ggml_hash_find(&cgraph->visited_hash_set, tensor->src[j])]) {
                    any = true;
                    break;
                }
            }

            if (any) {
                struct ggml_tensor * bk = ggml_ssm_scan_back(ctx,
                    (struct ggml_tensor *) s,   (struct ggml_tensor *) xx,
                    (struct ggml_tensor *) dtt, (struct ggml_tensor *) AA,
                    (struct ggml_tensor *) BB,  (struct ggml_tensor *) CC,
                    tensor->src[6], grad);

                const int64_t n_seqs = xx->ne[3];
                const int64_t n_s_el = s->ne[0]*s->ne[1]*s->ne[2]*n_seqs;
                size_t off = 0;

                // d_s covers only the rows `ids` selected, so it is shaped
                // [d_state, dim, n_head, n_seqs] rather than like s itself.
                if (cgraph->grads && grads_needed[ggml_hash_find(&cgraph->visited_hash_set, s)]) {
                    struct ggml_tensor * d_s = ggml_view_4d(ctx, bk,
                        s->ne[0], s->ne[1], s->ne[2], n_seqs,
                        s->ne[0]*sizeof(float),
                        s->ne[0]*s->ne[1]*sizeof(float),
                        s->ne[0]*s->ne[1]*s->ne[2]*sizeof(float), off);
                    ggml_add_or_set(ctx, cgraph, ggml_hash_find(&cgraph->visited_hash_set, s), d_s);
                }
                off += n_s_el*sizeof(float);

                if (grads_needed[ggml_hash_find(&cgraph->visited_hash_set, xx)]) {
                    struct ggml_tensor * d_x = ggml_view_4d(ctx, bk,
                        xx->ne[0], xx->ne[1], xx->ne[2], xx->ne[3],
                        xx->ne[0]*sizeof(float),
                        xx->ne[0]*xx->ne[1]*sizeof(float),
                        xx->ne[0]*xx->ne[1]*xx->ne[2]*sizeof(float), off);
                    ggml_add_or_set(ctx, cgraph, ggml_hash_find(&cgraph->visited_hash_set, xx), d_x);
                }
                off += ggml_nelements(xx)*sizeof(float);

                if (grads_needed[ggml_hash_find(&cgraph->visited_hash_set, dtt)]) {
                    struct ggml_tensor * d_dt = ggml_view_3d(ctx, bk,
                        dtt->ne[0], dtt->ne[1], dtt->ne[2],
                        dtt->ne[0]*sizeof(float),
                        dtt->ne[0]*dtt->ne[1]*sizeof(float), off);
                    ggml_add_or_set(ctx, cgraph, ggml_hash_find(&cgraph->visited_hash_set, dtt), d_dt);
                }
                off += ggml_nelements(dtt)*sizeof(float);

                if (grads_needed[ggml_hash_find(&cgraph->visited_hash_set, AA)]) {
                    struct ggml_tensor * d_A = ggml_view_2d(ctx, bk,
                        AA->ne[0], AA->ne[1], AA->ne[0]*sizeof(float), off);
                    ggml_add_or_set(ctx, cgraph, ggml_hash_find(&cgraph->visited_hash_set, AA), d_A);
                }
                off += ggml_nelements(AA)*sizeof(float);

                if (grads_needed[ggml_hash_find(&cgraph->visited_hash_set, BB)]) {
                    struct ggml_tensor * d_B = ggml_view_4d(ctx, bk,
                        BB->ne[0], BB->ne[1], BB->ne[2], BB->ne[3],
                        BB->ne[0]*sizeof(float),
                        BB->ne[0]*BB->ne[1]*sizeof(float),
                        BB->ne[0]*BB->ne[1]*BB->ne[2]*sizeof(float), off);
                    ggml_add_or_set(ctx, cgraph, ggml_hash_find(&cgraph->visited_hash_set, BB), d_B);
                }
                off += ggml_nelements(BB)*sizeof(float);

                if (grads_needed[ggml_hash_find(&cgraph->visited_hash_set, CC)]) {
                    struct ggml_tensor * d_C = ggml_view_4d(ctx, bk,
                        CC->ne[0], CC->ne[1], CC->ne[2], CC->ne[3],
                        CC->ne[0]*sizeof(float),
                        CC->ne[0]*CC->ne[1]*sizeof(float),
                        CC->ne[0]*CC->ne[1]*CC->ne[2]*sizeof(float), off);
                    ggml_add_or_set(ctx, cgraph, ggml_hash_find(&cgraph->visited_hash_set, CC), d_C);
                }
            }
        } break;
        case GGML_OP_RWKV_WKV6: {
            // DIVERGENCE from upstream: ggml has no backward for RWKV_WKV6, so
            // an RWKV-6 block was inference-only.
            //
            // One ggml_rwkv_wkv6_back() call yields every gradient packed in
            // forward source order, [d_k | d_v | d_r | d_tf | d_td | d_state];
            // each src views its own slice.
            struct ggml_tensor * kk  = tensor->src[0];
            struct ggml_tensor * vv  = tensor->src[1];
            struct ggml_tensor * rr  = tensor->src[2];
            struct ggml_tensor * tf  = tensor->src[3];
            struct ggml_tensor * tdd = tensor->src[4];
            struct ggml_tensor * st  = tensor->src[5];

            bool any = false;
            for (int j = 0; j < 6; ++j) {
                if (tensor->src[j] && grads_needed[ggml_hash_find(&cgraph->visited_hash_set, tensor->src[j])]) {
                    any = true;
                    break;
                }
            }

            if (any) {
                struct ggml_tensor * bk =
                    ggml_rwkv_wkv6_back(ctx, kk, vv, rr, tf, tdd, st, grad);

                struct ggml_tensor * srcs[6] = { kk, vv, rr, tf, tdd, st };
                size_t off = 0;
                for (int j = 0; j < 6; ++j) {
                    struct ggml_tensor * s = srcs[j];
                    if (grads_needed[ggml_hash_find(&cgraph->visited_hash_set, s)]) {
                        struct ggml_tensor * d = ggml_view_4d(ctx, bk,
                            s->ne[0], s->ne[1], s->ne[2], s->ne[3],
                            s->ne[0]*sizeof(float),
                            s->ne[0]*s->ne[1]*sizeof(float),
                            s->ne[0]*s->ne[1]*s->ne[2]*sizeof(float), off);
                        ggml_add_or_set(ctx, cgraph,
                            ggml_hash_find(&cgraph->visited_hash_set, s), d);
                    }
                    off += ggml_nelements(s)*sizeof(float);
                }
            }
        } break;
        case GGML_OP_RWKV_WKV7: {
            // DIVERGENCE from upstream: no backward for RWKV_WKV7 in ggml.
            // Packed as [d_r | d_w | d_k | d_v | d_a | d_b | d_state].
            bool any = false;
            for (int j = 0; j < 7; ++j) {
                if (tensor->src[j] && grads_needed[ggml_hash_find(&cgraph->visited_hash_set, tensor->src[j])]) {
                    any = true;
                    break;
                }
            }
            if (any) {
                struct ggml_tensor * bk = ggml_rwkv_wkv7_back(ctx,
                    tensor->src[0], tensor->src[1], tensor->src[2], tensor->src[3],
                    tensor->src[4], tensor->src[5], tensor->src[6], grad);

                size_t off = 0;
                for (int j = 0; j < 7; ++j) {
                    struct ggml_tensor * s = tensor->src[j];
                    if (grads_needed[ggml_hash_find(&cgraph->visited_hash_set, s)]) {
                        struct ggml_tensor * d = ggml_view_4d(ctx, bk,
                            s->ne[0], s->ne[1], s->ne[2], s->ne[3],
                            s->ne[0]*sizeof(float),
                            s->ne[0]*s->ne[1]*sizeof(float),
                            s->ne[0]*s->ne[1]*s->ne[2]*sizeof(float), off);
                        ggml_add_or_set(ctx, cgraph,
                            ggml_hash_find(&cgraph->visited_hash_set, s), d);
                    }
                    off += ggml_nelements(s)*sizeof(float);
                }
            }
        } break;
        case GGML_OP_GATED_LINEAR_ATTN: {
            // DIVERGENCE from upstream: no backward for GATED_LINEAR_ATTN.
            // Packed as [d_k | d_v | d_q | d_g | d_state].
            bool any = false;
            for (int j = 0; j < 5; ++j) {
                if (tensor->src[j] && grads_needed[ggml_hash_find(&cgraph->visited_hash_set, tensor->src[j])]) {
                    any = true;
                    break;
                }
            }
            if (any) {
                float scale;
                memcpy(&scale, tensor->op_params, sizeof(float));

                struct ggml_tensor * bk = ggml_gated_linear_attn_back(ctx,
                    tensor->src[0], tensor->src[1], tensor->src[2],
                    tensor->src[3], tensor->src[4], grad, scale);

                size_t off = 0;
                for (int j = 0; j < 5; ++j) {
                    struct ggml_tensor * s = tensor->src[j];
                    if (grads_needed[ggml_hash_find(&cgraph->visited_hash_set, s)]) {
                        struct ggml_tensor * d = ggml_view_4d(ctx, bk,
                            s->ne[0], s->ne[1], s->ne[2], s->ne[3],
                            s->ne[0]*sizeof(float),
                            s->ne[0]*s->ne[1]*sizeof(float),
                            s->ne[0]*s->ne[1]*s->ne[2]*sizeof(float), off);
                        ggml_add_or_set(ctx, cgraph,
                            ggml_hash_find(&cgraph->visited_hash_set, s), d);
                    }
                    off += ggml_nelements(s)*sizeof(float);
                }
            }
        } break;
        case GGML_OP_POOL_2D: {
            if (src0_needs_grads) {
                const enum ggml_op_pool op = ggml_get_op_params_i32(tensor, 0);
                const      int32_t      k0 = ggml_get_op_params_i32(tensor, 1);
                const      int32_t      k1 = ggml_get_op_params_i32(tensor, 2);
                const      int32_t      s0 = ggml_get_op_params_i32(tensor, 3);
                const      int32_t      s1 = ggml_get_op_params_i32(tensor, 4);
                const      int32_t      p0 = ggml_get_op_params_i32(tensor, 5);
                const      int32_t      p1 = ggml_get_op_params_i32(tensor, 6);

                ggml_add_or_set(ctx, cgraph, isrc0, ggml_pool_2d_back(ctx, grad, src0, op, k0, k1, s0, s1, p0, p1));
            }
        } break;
        case GGML_OP_WIN_PART:
        case GGML_OP_WIN_UNPART:
        case GGML_OP_UNARY: {
            switch (ggml_get_unary_op(tensor)) {
                case GGML_UNARY_OP_ABS: {
                    if (src0_needs_grads) {
                        ggml_add_or_set(ctx, cgraph, isrc0, ggml_mul(ctx, ggml_sgn(ctx, src0), grad));
                    }
                } break;
                case GGML_UNARY_OP_SGN: {
                    // noop
                } break;
                case GGML_UNARY_OP_NEG: {
                    if (src0_needs_grads) {
                        ggml_sub_or_set(ctx, cgraph, isrc0, grad);
                    }
                } break;
                case GGML_UNARY_OP_STEP: {
                    // noop
                } break;
                case GGML_UNARY_OP_RELU: {
                    if (src0_needs_grads) {
                        ggml_add_or_set(ctx, cgraph, isrc0, ggml_mul(ctx, ggml_step(ctx, src0), grad));
                    }
                } break;
                case GGML_UNARY_OP_SILU: {
                    if (src0_needs_grads) {
                        ggml_add_or_set(ctx, cgraph, isrc0, ggml_silu_back(ctx, grad, src0));
                    }
                } break;
                case GGML_UNARY_OP_EXP: {
                    if (src0_needs_grads) {
                        ggml_add_or_set(ctx, cgraph, isrc0, ggml_mul(ctx, tensor, grad));
                    }
                } break;
                case GGML_UNARY_OP_EXPM1: {
                    if (src0_needs_grads) {
                        ggml_add_or_set(ctx, cgraph, isrc0, ggml_mul(ctx, grad, ggml_exp(ctx, src0)));
                    }
                } break;
                case GGML_UNARY_OP_SOFTPLUS: {
                    if (src0_needs_grads) {
                        ggml_add_or_set(ctx, cgraph, isrc0, ggml_mul(ctx, grad, ggml_sigmoid(ctx, src0)));
                    }
                } break;
                case GGML_UNARY_OP_TANH: {
                    // tanh'(x) = 1 - tanh(x)^2
                    // tensor already holds tanh(src0)
                    if (src0_needs_grads) {
                        struct ggml_tensor * dtanh = ggml_scale_bias(ctx, ggml_sqr(ctx, tensor), -1.0f, 1.0f);
                        ggml_add_or_set(ctx, cgraph, isrc0, ggml_mul(ctx, grad, dtanh));
                    }
                } break;
                case GGML_UNARY_OP_SIGMOID: {
                    // sigmoid'(x) = sigmoid(x) * (1 - sigmoid(x))
                    // tensor already holds sigmoid(src0)
                    if (src0_needs_grads) {
                        struct ggml_tensor * dsigmoid = ggml_mul(ctx, tensor, ggml_scale_bias(ctx, tensor, -1.0f, 1.0f));
                        ggml_add_or_set(ctx, cgraph, isrc0, ggml_mul(ctx, grad, dsigmoid));
                    }
                } break;
                // DIVERGENCE (ggmlR): upstream has no backward for GELU, so
                // ggml_compile(activation = "gelu") built a forward graph and
                // then aborted here in ggml_fit. GELU_QUICK and GELU_ERF are
                // different functions with different derivatives and stay
                // unsupported.
                case GGML_UNARY_OP_GELU: {
                    if (src0_needs_grads) {
                        ggml_add_or_set(ctx, cgraph, isrc0, ggml_gelu_back(ctx, grad, src0));
                    }
                } break;
                // DIVERGENCE from upstream (ggmlR): no backward for HARDSIGMOID /
                // HARDSWISH. hsig(x) = clamp((x + 3) / 6, 0, 1), so
                //   hsig'(x)  = 1/6 on (-3, 3), 0 elsewhere
                //   hswish(x) = x * hsig(x)  ->  hswish'(x) = hsig(x) + x * hsig'(x)
                //             = 0 (x <= -3), (2x + 3) / 6 (-3 < x < 3), 1 (x >= 3)
                // Built from STEP / SCALE (bias) / MUL / ADD, no new kernel.
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_HARDSWISH: {
                    if (src0_needs_grads) {
                        // mask6 = step(x + 3) * step(3 - x) / 6
                        struct ggml_tensor * mask6 = ggml_scale(ctx, ggml_mul(ctx,
                            ggml_step(ctx, ggml_scale_bias(ctx, src0,  1.0f, 3.0f)),
                            ggml_step(ctx, ggml_scale_bias(ctx, src0, -1.0f, 3.0f))), 1.0f/6.0f);
                        struct ggml_tensor * dydx = mask6;
                        if (ggml_get_unary_op(tensor) == GGML_UNARY_OP_HARDSWISH) {
                            dydx = ggml_add(ctx, ggml_hardsigmoid(ctx, src0), ggml_mul(ctx, src0, mask6));
                        }
                        ggml_add_or_set(ctx, cgraph, isrc0, ggml_mul(ctx, grad, dydx));
                    }
                } break;
                default: {
                    fprintf(stderr, "%s: unsupported unary op for backward pass: %s\n",
                        __func__, ggml_unary_op_name(ggml_get_unary_op(tensor)));
                    GGML_ABORT("fatal error");
                } //break;
            }
        } break;
        case GGML_OP_CROSS_ENTROPY_LOSS: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_cross_entropy_loss_back(ctx, grad, src0, src1));
            }
            GGML_ASSERT(!src1_needs_grads && "backward pass for labels not implemented");
        } break;
        case GGML_OP_CROSS_ENTROPY_LOSS_EXT: {
            // DIVERGENCE (ggmlR-only op). eps/gamma come from the forward
            // node's op_params; memcpy, not a float* cast (strict aliasing).
            float params[2];
            memcpy(params, tensor->op_params, sizeof(params));
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0,
                    ggml_cross_entropy_loss_ext_back(ctx, src0, src1, src2, grad, params[0], params[1]));
            }
            // Neither labels (I32 or F32) nor alpha have a gradient: fail
            // loudly instead of leaving it silently at zero.
            GGML_ASSERT(!src1_needs_grads && "cross_entropy_loss_ext: no gradient for the labels");
            GGML_ASSERT(!src2_needs_grads && "cross_entropy_loss_ext: no gradient for alpha");
        } break;
        case GGML_OP_GLU: {
            switch (ggml_get_glu_op(tensor)) {
                case GGML_GLU_OP_SWIGLU: {
                    if (src0_needs_grads) {
                        GGML_ASSERT(src1 && "backward pass only implemented for split swiglu");
                        ggml_add_or_set(ctx, cgraph, isrc0, ggml_silu_back(ctx, ggml_mul(ctx, grad, src1), src0));
                    }
                    if (src1_needs_grads) {
                        ggml_add_or_set(ctx, cgraph, isrc1, ggml_mul(ctx, ggml_silu(ctx, src0), grad));
                    }
                } break;
                default: {
                    GGML_ABORT("unsupported glu op for backward pass: %s", ggml_glu_op_name(ggml_get_glu_op(tensor)));
                } //break;
            }
        } break;
        case GGML_OP_CONCAT: {
            // DIVERGENCE from upstream: upstream has no backward pass for CONCAT
            // at all (it falls through to the "not implemented" abort), which makes
            // any concatenated branch untrainable. The gradient of a concat is just
            // the matching slice of the incoming grad routed back to each source.
            const int dim = ggml_get_op_params_i32(tensor, 0);
            // grad has shape [ne0, ne1, ne2, ne3] with natural contiguous strides
            // src0 occupies [0 .. src0->ne[dim]) along dimension dim
            // src1 occupies [src0->ne[dim] .. tensor->ne[dim]) along dimension dim
            if (src0_needs_grads) {
                int64_t ne[GGML_MAX_DIMS];
                for (int d = 0; d < GGML_MAX_DIMS; ++d) {
                    ne[d] = (d == dim) ? src0->ne[d] : tensor->ne[d];
                }
                struct ggml_tensor * grad_view0 = ggml_view_4d(ctx, grad,
                    ne[0], ne[1], ne[2], ne[3],
                    grad->nb[1], grad->nb[2], grad->nb[3],
                    0);
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_reshape(ctx, ggml_cont(ctx, grad_view0), src0));
            }
            if (src1_needs_grads) {
                int64_t ne[GGML_MAX_DIMS];
                for (int d = 0; d < GGML_MAX_DIMS; ++d) {
                    ne[d] = (d == dim) ? src1->ne[d] : tensor->ne[d];
                }
                // byte offset to start of src1's slice along dim
                size_t offset = (size_t)src0->ne[dim] * grad->nb[dim];
                struct ggml_tensor * grad_view1 = ggml_view_4d(ctx, grad,
                    ne[0], ne[1], ne[2], ne[3],
                    grad->nb[1], grad->nb[2], grad->nb[3],
                    offset);
                ggml_add_or_set(ctx, cgraph, isrc1, ggml_reshape(ctx, ggml_cont(ctx, grad_view1), src1));
            }
        } break;
        case GGML_OP_MAP_CUSTOM1:
        case GGML_OP_MAP_CUSTOM2:
        case GGML_OP_MAP_CUSTOM3: {
            // custom ops are not differentiable — gradient does not flow through them
        } break;
        case GGML_OP_NONE: {
            // noop
        } break;
        case GGML_OP_COUNT:
        default: {
            GGML_ABORT("%s: unsupported ggml op for backward pass: %s\n", __func__, ggml_op_name(tensor->op));
        } //break;
    }

    GGML_ASSERT(!src0_needs_grads || ggml_are_same_shape(src0, cgraph->grads[isrc0]));
    GGML_ASSERT(!src1_needs_grads || ggml_are_same_shape(src1, cgraph->grads[isrc1]));
    GGML_ASSERT(!src2_needs_grads || ggml_are_same_shape(src2, cgraph->grads[isrc2]));
}

// ⚠️ DIVERGENCE from upstream (graph traversal, not a backward op): upstream's
// ggml_visit_parents_graph is recursive (still so in ggml 0.27.0), one C frame
// per tensor on the longest dependency chain. With an 8 MB stack a chain of
// 1e5 nodes built and 3e5 crashed the process (C stack overflow -- not an R
// error), measured with inst/scripts/probe_graph_visit_depth.R; unrolled loops
// (RNN over many steps) make such chains. ggml_visit_parents_graph below is the
// same algorithm with an explicit stack: the same nodes[]/leafs[] order,
// use_counts and flags (the scheduler, ggml-alloc and the Vulkan graph_optimize
// depend on that order). After the change 1e6 builds with the same stack.
// Do NOT take upstream's recursive version back when syncing.
//
// ggml_visit_parents_graph_rec is upstream's version, kept as the reference
// for ggmlr_graph_visit_selfcheck (tests/testthat/test-graph-visit-iterative.R,
// heavy), which builds the same roots both ways and compares the graphs. When
// upstream changes its traversal, port the change into BOTH functions.
static size_t ggml_visit_parents_graph_rec(struct ggml_cgraph * cgraph, struct ggml_tensor * node, bool compute) {
    if (node->op != GGML_OP_NONE && compute) {
        node->flags |= GGML_TENSOR_FLAG_COMPUTE;
    }

    const size_t node_hash_pos = ggml_hash_find(&cgraph->visited_hash_set, node);
    GGML_ASSERT(node_hash_pos != GGML_HASHSET_FULL);

    if (ggml_bitset_get(cgraph->visited_hash_set.used, node_hash_pos)) {
        // already visited

        if (compute) {
            // update the compute flag regardless
            for (int i = 0; i < GGML_MAX_SRC; ++i) {
                struct ggml_tensor * src = node->src[i];
                if (src && ((src->flags & GGML_TENSOR_FLAG_COMPUTE) == 0)) {
                    ggml_visit_parents_graph_rec(cgraph, src, true);
                }
            }
        }

        return node_hash_pos;
    }

    // This is the first time we see this node in the current graph.
    cgraph->visited_hash_set.keys[node_hash_pos] = node;
    ggml_bitset_set(cgraph->visited_hash_set.used, node_hash_pos);
    cgraph->use_counts[node_hash_pos] = 0;

    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        const int k =
            (cgraph->order == GGML_CGRAPH_EVAL_ORDER_LEFT_TO_RIGHT) ? i :
            (cgraph->order == GGML_CGRAPH_EVAL_ORDER_RIGHT_TO_LEFT) ? (GGML_MAX_SRC-1-i) :
            /* unknown order, just fall back to using i */ i;

        struct ggml_tensor * src = node->src[k];
        if (src) {
            const size_t src_hash_pos = ggml_visit_parents_graph_rec(cgraph, src, compute);

            // Update the use count for this operand.
            cgraph->use_counts[src_hash_pos]++;
        }
    }

    if (node->op == GGML_OP_NONE && !(node->flags & GGML_TENSOR_FLAG_PARAM)) {
        // reached a leaf node, not part of the gradient graph (e.g. a constant)
        GGML_ASSERT(cgraph->n_leafs < cgraph->size);

        if (strlen(node->name) == 0) {
            ggml_format_name(node, "leaf_%d", cgraph->n_leafs);
        }

        cgraph->leafs[cgraph->n_leafs] = node;
        cgraph->n_leafs++;
    } else {
        GGML_ASSERT(cgraph->n_nodes < cgraph->size);

        if (strlen(node->name) == 0) {
            ggml_format_name(node, "node_%d", cgraph->n_nodes);
        }

        cgraph->nodes[cgraph->n_nodes] = node;
        cgraph->n_nodes++;
    }

    return node_hash_pos;
}

// One activation of the recursive version above.
struct ggml_visit_frame {
    struct ggml_tensor * node;
    size_t               hash_pos;
    int                  i;        // next src slot to look at
    bool                 compute;
    bool                 visited;  // the "already visited" branch: only spreads the
                                   // compute flag, ignores what its children return
};

// The entry of the recursive version: flag, hash lookup, and either a frame to
// push (returns true) or an immediate return value in *pos (returns false).
static bool ggml_visit_enter(struct ggml_cgraph * cgraph, struct ggml_tensor * node, bool compute,
                             struct ggml_visit_frame * frame, size_t * pos) {
    if (node->op != GGML_OP_NONE && compute) {
        node->flags |= GGML_TENSOR_FLAG_COMPUTE;
    }

    const size_t h = ggml_hash_find(&cgraph->visited_hash_set, node);
    GGML_ASSERT(h != GGML_HASHSET_FULL);
    *pos = h;

    if (ggml_bitset_get(cgraph->visited_hash_set.used, h)) {
        if (!compute) {
            return false;
        }
        frame->node = node; frame->hash_pos = h; frame->i = 0;
        frame->compute = true; frame->visited = true;
        return true;
    }

    cgraph->visited_hash_set.keys[h] = node;
    ggml_bitset_set(cgraph->visited_hash_set.used, h);
    cgraph->use_counts[h] = 0;

    frame->node = node; frame->hash_pos = h; frame->i = 0;
    frame->compute = compute; frame->visited = false;
    return true;
}

// The exit of the recursive version for a newly seen node.
static void ggml_visit_append(struct ggml_cgraph * cgraph, struct ggml_tensor * node) {
    if (node->op == GGML_OP_NONE && !(node->flags & GGML_TENSOR_FLAG_PARAM)) {
        // reached a leaf node, not part of the gradient graph (e.g. a constant)
        GGML_ASSERT(cgraph->n_leafs < cgraph->size);

        if (strlen(node->name) == 0) {
            ggml_format_name(node, "leaf_%d", cgraph->n_leafs);
        }

        cgraph->leafs[cgraph->n_leafs] = node;
        cgraph->n_leafs++;
    } else {
        GGML_ASSERT(cgraph->n_nodes < cgraph->size);

        if (strlen(node->name) == 0) {
            ggml_format_name(node, "node_%d", cgraph->n_nodes);
        }

        cgraph->nodes[cgraph->n_nodes] = node;
        cgraph->n_nodes++;
    }
}

#define GGML_VISIT_LOCAL_FRAMES 256

static size_t ggml_visit_parents_graph(struct ggml_cgraph * cgraph, struct ggml_tensor * node, bool compute) {
    struct ggml_visit_frame   local[GGML_VISIT_LOCAL_FRAMES];
    struct ggml_visit_frame * st  = local;
    size_t                    cap = GGML_VISIT_LOCAL_FRAMES;
    size_t                    n   = 0;

    struct ggml_visit_frame f;
    size_t pos;
    if (!ggml_visit_enter(cgraph, node, compute, &f, &pos)) {
        return pos;
    }
    const size_t root_pos = f.hash_pos;
    st[n++] = f;

    while (n > 0) {
        struct ggml_visit_frame * top = &st[n - 1];

        if (top->i < GGML_MAX_SRC) {
            const int i = top->i++;
            struct ggml_tensor * src;
            bool child_compute;
            if (top->visited) {
                src = top->node->src[i];
                if (src == NULL || (src->flags & GGML_TENSOR_FLAG_COMPUTE) != 0) {
                    continue;
                }
                child_compute = true;
            } else {
                const int k =
                    (cgraph->order == GGML_CGRAPH_EVAL_ORDER_LEFT_TO_RIGHT) ? i :
                    (cgraph->order == GGML_CGRAPH_EVAL_ORDER_RIGHT_TO_LEFT) ? (GGML_MAX_SRC-1-i) :
                    /* unknown order, just fall back to using i */ i;
                src = top->node->src[k];
                if (src == NULL) {
                    continue;
                }
                child_compute = top->compute;
            }

            const bool parent_counts = !top->visited;
            if (ggml_visit_enter(cgraph, src, child_compute, &f, &pos)) {
                if (n == cap) {
                    struct ggml_visit_frame * ns;
                    if (st == local) {
                        ns = (struct ggml_visit_frame *) malloc(2 * cap * sizeof(*ns));
                        GGML_ASSERT(ns != NULL && "ggml_visit_parents_graph: out of memory");
                        memcpy(ns, local, n * sizeof(*ns));
                    } else {
                        ns = (struct ggml_visit_frame *) realloc(st, 2 * cap * sizeof(*ns));
                        GGML_ASSERT(ns != NULL && "ggml_visit_parents_graph: out of memory");
                    }
                    st  = ns;
                    cap = 2 * cap;
                }
                st[n++] = f;
            } else if (parent_counts) {
                // Update the use count for this operand.
                cgraph->use_counts[pos]++;
            }
            continue;
        }

        // every source done: the return of the recursive call
        const struct ggml_visit_frame done = *top;
        n--;
        if (!done.visited) {
            ggml_visit_append(cgraph, done.node);
        }
        if (n > 0 && !st[n - 1].visited) {
            // Update the use count for this operand.
            cgraph->use_counts[done.hash_pos]++;
        }
    }

    if (st != local) {
        free(st);
    }
    return root_pos;
}

// ggmlR: build the same roots with the recursive (upstream reference) and the
// iterative traversal into two graphs of `size` (allocated in ctx) and compare nodes[],
// leafs[], use_counts and the tensor flags. compute[i] is the compute argument
// for roots[i] (false = ggml_build_forward_order). The COMPUTE flag lives on the
// tensors, so it is cleared on every reachable tensor before each build.
// Returns 0 when identical; otherwise writes the first difference into msg.
int ggmlr_graph_visit_selfcheck(struct ggml_context * ctx, struct ggml_tensor ** roots,
                                const int * compute, int n_roots, int order, size_t size,
                                char * msg, size_t msg_len, int * n_nodes, int * n_leafs) {
    struct ggml_cgraph * gs = ggml_new_graph_custom(ctx, size, false);
    struct ggml_cgraph * ga = ggml_new_graph_custom(ctx, size, false);
    struct ggml_cgraph * gb = ggml_new_graph_custom(ctx, size, false);
    *n_nodes = 0;
    *n_leafs = 0;
    if (gs == NULL || ga == NULL || gb == NULL) {
        snprintf(msg, msg_len, "context too small for three graphs of %zu", size);
        return -1;
    }
    gs->order = ga->order = gb->order = (enum ggml_cgraph_eval_order) order;

    // the reachable set (any traversal finds the same set)
    for (int r = 0; r < n_roots; r++) ggml_visit_parents_graph_rec(gs, roots[r], true);
    const int n_all = gs->n_nodes + gs->n_leafs;
    struct ggml_tensor ** all = (struct ggml_tensor **) malloc((size_t) (n_all > 0 ? n_all : 1) * sizeof(*all));
    int32_t * fa = (int32_t *) malloc((size_t) (n_all > 0 ? n_all : 1) * sizeof(*fa));
    GGML_ASSERT(all != NULL && fa != NULL);
    for (int j = 0; j < gs->n_nodes; j++) all[j] = gs->nodes[j];
    for (int j = 0; j < gs->n_leafs; j++) all[gs->n_nodes + j] = gs->leafs[j];

    int rc = 0;
    msg[0] = '\0';

    for (int j = 0; j < n_all; j++) all[j]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
    for (int r = 0; r < n_roots; r++) ggml_visit_parents_graph_rec(ga, roots[r], compute[r] != 0);
    for (int j = 0; j < n_all; j++) fa[j] = all[j]->flags;

    for (int j = 0; j < n_all; j++) all[j]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
    for (int r = 0; r < n_roots; r++) ggml_visit_parents_graph(gb, roots[r], compute[r] != 0);

    *n_nodes = ga->n_nodes;
    *n_leafs = ga->n_leafs;
    if (ga->n_nodes != gb->n_nodes || ga->n_leafs != gb->n_leafs) {
        snprintf(msg, msg_len, "counts differ: nodes %d vs %d, leafs %d vs %d",
                 ga->n_nodes, gb->n_nodes, ga->n_leafs, gb->n_leafs);
        rc = 1;
    }
    for (int j = 0; rc == 0 && j < ga->n_nodes; j++) {
        if (ga->nodes[j] != gb->nodes[j]) {
            snprintf(msg, msg_len, "nodes[%d] differs", j);
            rc = 1;
        }
    }
    for (int j = 0; rc == 0 && j < ga->n_leafs; j++) {
        if (ga->leafs[j] != gb->leafs[j]) {
            snprintf(msg, msg_len, "leafs[%d] differs", j);
            rc = 1;
        }
    }
    for (int j = 0; rc == 0 && j < n_all; j++) {
        const size_t ha = ggml_hash_find(&ga->visited_hash_set, all[j]);
        const size_t hb = ggml_hash_find(&gb->visited_hash_set, all[j]);
        if (ha == GGML_HASHSET_FULL || hb == GGML_HASHSET_FULL ||
            !ggml_bitset_get(ga->visited_hash_set.used, ha) ||
            !ggml_bitset_get(gb->visited_hash_set.used, hb)) {
            snprintf(msg, msg_len, "tensor %d missing from a visited set", j);
            rc = 1;
        } else if (ga->use_counts[ha] != gb->use_counts[hb]) {
            snprintf(msg, msg_len, "use_counts differ for tensor %d: %d vs %d",
                     j, ga->use_counts[ha], gb->use_counts[hb]);
            rc = 1;
        } else if (fa[j] != all[j]->flags) {
            snprintf(msg, msg_len, "flags differ for tensor %d: %d vs %d",
                     j, (int) fa[j], (int) all[j]->flags);
            rc = 1;
        }
    }

    free(all);
    free(fa);
    return rc;
}


static void ggml_build_forward_impl(struct ggml_cgraph * cgraph, struct ggml_tensor * tensor, bool expand, bool compute) {
    if (!expand) {
        // TODO: this branch isn't accessible anymore, maybe move this to ggml_build_forward_expand
        ggml_graph_clear(cgraph);
    }

    const int n_old = cgraph->n_nodes;

    ggml_visit_parents_graph(cgraph, tensor, compute);

    const int n_new = cgraph->n_nodes - n_old;
    GGML_PRINT_DEBUG("%s: visited %d new nodes\n", __func__, n_new);

    if (n_new > 0) {
        // the last added node should always be starting point
        GGML_ASSERT(cgraph->nodes[cgraph->n_nodes - 1] == tensor);
    }
}

struct ggml_tensor * ggml_build_forward_select(
        struct ggml_cgraph  * cgraph,
        struct ggml_tensor ** tensors,
        int                   n_tensors,
        int                   idx) {
    GGML_ASSERT(idx >= 0 && idx < n_tensors);

    for (int i = 0; i < n_tensors; i++) {
        ggml_build_forward_impl(cgraph, tensors[i], true, i == idx ? true : false);
    }

    return tensors[idx];
}

void ggml_build_forward_expand(struct ggml_cgraph * cgraph, struct ggml_tensor * tensor) {
    ggml_build_forward_impl(cgraph, tensor, true, true);
}

// ggml 0.27: add the tensor and its parents without marking them for compute;
// the flag is set later, when a computing node reaches them.
void ggml_build_forward_order(struct ggml_cgraph * cgraph, struct ggml_tensor * tensor) {
    ggml_build_forward_impl(cgraph, tensor, true, false);
}

void ggml_build_backward_expand(
        struct ggml_context *  ctx,
        struct ggml_cgraph  *  cgraph,
        struct ggml_tensor  ** grad_accs) {
    GGML_ASSERT(cgraph->n_nodes > 0);
    GGML_ASSERT(cgraph->grads);
    GGML_ASSERT(cgraph->grad_accs);

    const int n_nodes_f = cgraph->n_nodes;

    memset(cgraph->grads,     0, cgraph->visited_hash_set.size*sizeof(struct ggml_tensor *));
    memset(cgraph->grad_accs, 0, cgraph->visited_hash_set.size*sizeof(struct ggml_tensor *));
    bool * grads_needed = calloc(cgraph->visited_hash_set.size, sizeof(bool));

    {
        bool any_params = false;
        bool any_loss   = false;
        for (int i = 0; i < n_nodes_f; ++i) {
            struct ggml_tensor * node = cgraph->nodes[i];
            any_params = any_params || (node->flags & GGML_TENSOR_FLAG_PARAM);
            any_loss   = any_loss   || (node->flags & GGML_TENSOR_FLAG_LOSS);
        }
        GGML_ASSERT(any_params && "no trainable parameters found, did you forget to call ggml_set_param?");
        GGML_ASSERT(any_loss && "no training loss found, did you forget to call ggml_set_loss?");
    }

    for (int i = 0; i < n_nodes_f; ++i) {
        struct ggml_tensor * node = cgraph->nodes[i];

        if (node->type == GGML_TYPE_I32) {
            continue;
        }

        bool node_needs_grad = (node->flags & GGML_TENSOR_FLAG_PARAM) || (node->flags & GGML_TENSOR_FLAG_LOSS);
        bool ignore_src[GGML_MAX_SRC] = {false};
        switch (node->op) {
            // gradients in node->src[0] for one reason or another have no effect on output gradients
            case GGML_OP_IM2COL:      // only used for its shape
            case GGML_OP_IM2COL_BACK: // same as IM2COL
                ignore_src[0] = true;
                break;
            case GGML_OP_UNARY: {
                const enum ggml_unary_op uop = ggml_get_unary_op(node);
                // SGN and STEP unary ops are piecewise constant
                if (uop == GGML_UNARY_OP_SGN || uop == GGML_UNARY_OP_STEP) {
                    ignore_src[0] = true;
                }
            } break;

            // gradients in node->src[1] for one reason or another have no effect on output gradients
            case GGML_OP_CPY:           // gradients in CPY target are irrelevant
            case GGML_OP_GET_ROWS:      // row indices not differentiable
            case GGML_OP_GET_ROWS_BACK: // same as for GET_ROWS
            case GGML_OP_ROPE:          // positions not differentiable
                ignore_src[1] = true;
                break;

            case GGML_OP_MAP_CUSTOM1:
            case GGML_OP_MAP_CUSTOM2:
            case GGML_OP_MAP_CUSTOM3:
                // custom ops are not differentiable — stop gradient propagation
                ignore_src[0] = true;
                ignore_src[1] = true;
                ignore_src[2] = true;
                break;

            default:
                break;
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (!node->src[j] || ignore_src[j] || !grads_needed[ggml_hash_find(&cgraph->visited_hash_set, node->src[j])]) {
                continue;
            }
            GGML_ASSERT(node->src[j]->type == GGML_TYPE_F32 || node->src[j]->type == GGML_TYPE_F16);
            node_needs_grad = true;
            break;
        }
        if (!node_needs_grad) {
            continue;
        }

        // inplace operations are currently not supported
        GGML_ASSERT(!node->view_src || node->op == GGML_OP_CPY || node->op == GGML_OP_SET_ROWS || node->op == GGML_OP_VIEW ||
            node->op == GGML_OP_RESHAPE || node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE);

        const size_t ihash = ggml_hash_find(&cgraph->visited_hash_set, node);
        GGML_ASSERT(ihash != GGML_HASHSET_FULL);
        GGML_ASSERT(ggml_bitset_get(cgraph->visited_hash_set.used, ihash));
        if (grad_accs && grad_accs[i]) {
            cgraph->grad_accs[ihash] = grad_accs[i];
            cgraph->grads[ihash]     = cgraph->grad_accs[ihash];
        } else if (node->flags & GGML_TENSOR_FLAG_LOSS) {
            // loss tensors always need a gradient accumulator
            cgraph->grad_accs[ihash] = ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, node->ne);
            cgraph->grads[ihash]     = cgraph->grad_accs[ihash];
        }
        grads_needed[ihash] = true;
    }

    for (int i = n_nodes_f - 1; i >= 0; --i) {
        // inplace operations to add gradients are not created by ggml_compute_backward except for gradient accumulation
        // use allocator to automatically make inplace operations
        ggml_compute_backward(ctx, cgraph, i, grads_needed);
    }

    free(grads_needed);
}

static void * incr_ptr_aligned(void ** p, size_t size, size_t align) {
    void * ptr = *p;
    ptr = (void *) GGML_PAD((uintptr_t) ptr, align);
    *p = (void *) ((char *) ptr + size);
    return ptr;
}

// [ggmlR patch] UBSAN-safe version of incr_ptr_aligned for size calculation.
// Upstream ggml uses NULL pointer arithmetic in ggml_graph_nbytes() to compute
// layout sizes without allocating memory. This is functionally harmless but
// triggers "applying non-zero offset to null pointer" under UBSan (CRAN m1-san).
// This version uses uintptr_t arithmetic instead.
// TODO: remove if fixed upstream (https://github.com/ggml-org/ggml)
static uintptr_t incr_uintptr_aligned(uintptr_t * p, size_t size, size_t align) {
    uintptr_t ptr = GGML_PAD(*p, align);
    *p = ptr + size;
    return ptr;
}

static size_t ggml_graph_nbytes(size_t size, bool grads) {
    size_t hash_size = ggml_hash_size(size * 2);
    uintptr_t p = 0;
    incr_uintptr_aligned(&p, sizeof(struct ggml_cgraph), 1);
    incr_uintptr_aligned(&p, size * sizeof(struct ggml_tensor *), sizeof(struct ggml_tensor *)); // nodes
    incr_uintptr_aligned(&p, size * sizeof(struct ggml_tensor *), sizeof(struct ggml_tensor *)); // leafs
    incr_uintptr_aligned(&p, hash_size * sizeof(int32_t), sizeof(int32_t)); // use_counts
    incr_uintptr_aligned(&p, hash_size * sizeof(struct ggml_tensor *), sizeof(struct ggml_tensor *)); // hash keys
    if (grads) {
        incr_uintptr_aligned(&p, hash_size * sizeof(struct ggml_tensor *), sizeof(struct ggml_tensor *)); // grads
        incr_uintptr_aligned(&p, hash_size * sizeof(struct ggml_tensor *), sizeof(struct ggml_tensor *)); // grad_accs
    }
    incr_uintptr_aligned(&p, ggml_bitset_size(hash_size) * sizeof(ggml_bitset_t), sizeof(ggml_bitset_t));

    return (size_t) p;
}

size_t ggml_graph_overhead_custom(size_t size, bool grads) {
    return GGML_OBJECT_SIZE + GGML_PAD(ggml_graph_nbytes(size, grads), GGML_MEM_ALIGN);
}

size_t ggml_graph_overhead(void) {
    return ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, false);
}

struct ggml_cgraph * ggml_new_graph_custom(struct ggml_context * ctx, size_t size, bool grads) {
    const size_t obj_size = ggml_graph_nbytes(size, grads);
    struct ggml_object * obj = ggml_new_object(ctx, GGML_OBJECT_TYPE_GRAPH, obj_size);
    // ggml_new_object returns NULL when the context's memory pool is too small.
    // Without this guard the next line dereferences NULL (obj->offs) and then
    // writes the cgraph struct to a bogus address -> heap corruption -> silent
    // abort on Windows/MinGW (glibc tends to tolerate the stray write).
    if (obj == NULL) {
        return NULL;
    }
    struct ggml_cgraph * cgraph = (struct ggml_cgraph *) ((char *) ctx->mem_buffer + obj->offs);

    // the size of the hash table is doubled since it needs to hold both nodes and leafs
    size_t hash_size = ggml_hash_size(size * 2);

    void * p = cgraph + 1;

    struct ggml_tensor ** nodes_ptr      =         incr_ptr_aligned(&p, size      * sizeof(struct ggml_tensor *), sizeof(struct ggml_tensor *));
    struct ggml_tensor ** leafs_ptr      =         incr_ptr_aligned(&p, size      * sizeof(struct ggml_tensor *), sizeof(struct ggml_tensor *));
    int32_t             * use_counts_ptr =         incr_ptr_aligned(&p, hash_size * sizeof(int32_t), sizeof(int32_t));
    struct ggml_tensor ** hash_keys_ptr  =         incr_ptr_aligned(&p, hash_size * sizeof(struct ggml_tensor *), sizeof(struct ggml_tensor *));
    struct ggml_tensor ** grads_ptr      = grads ? incr_ptr_aligned(&p, hash_size * sizeof(struct ggml_tensor *), sizeof(struct ggml_tensor *)) : NULL;
    struct ggml_tensor ** grad_accs_ptr  = grads ? incr_ptr_aligned(&p, hash_size * sizeof(struct ggml_tensor *), sizeof(struct ggml_tensor *)) : NULL;

    ggml_bitset_t * hash_used = incr_ptr_aligned(&p, ggml_bitset_size(hash_size) * sizeof(ggml_bitset_t), sizeof(ggml_bitset_t));

    // check that we allocated the correct amount of memory
    assert(obj_size == (size_t)((char *)p - (char *)cgraph));

    *cgraph = (struct ggml_cgraph) {
        /*.size         =*/ size,
        /*.n_nodes      =*/ 0,
        /*.n_leafs      =*/ 0,
        /*.nodes        =*/ nodes_ptr,
        /*.grads        =*/ grads_ptr,
        /*.grad_accs    =*/ grad_accs_ptr,
        /*.leafs        =*/ leafs_ptr,
        /*.use_counts   =*/ use_counts_ptr,
        /*.hash_table   =*/ { hash_size, hash_used, hash_keys_ptr },
        /*.order        =*/ GGML_CGRAPH_EVAL_ORDER_LEFT_TO_RIGHT,
        /*.uid          =*/ 0,
    };

    ggml_hash_set_reset(&cgraph->visited_hash_set);
    if (grads) {
        memset(cgraph->grads,     0, hash_size*sizeof(struct ggml_tensor *));
        memset(cgraph->grad_accs, 0, hash_size*sizeof(struct ggml_tensor *));
    }

    return cgraph;
}

struct ggml_cgraph * ggml_new_graph(struct ggml_context * ctx) {
    return ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE, false);
}

struct ggml_cgraph ggml_graph_view(struct ggml_cgraph * cgraph0, int i0, int i1) {
    struct ggml_cgraph cgraph = {
        /*.size             =*/ 0,
        /*.n_nodes          =*/ i1 - i0,
        /*.n_leafs          =*/ 0,
        /*.nodes            =*/ cgraph0->nodes + i0,
        /*.grads            =*/ NULL, // gradients would need visited_hash_set
        /*.grad_accs        =*/ NULL,
        /*.leafs            =*/ NULL,
        /*.use_counts       =*/ cgraph0->use_counts,
        /*.visited_hash_set =*/ cgraph0->visited_hash_set,
        /*.order            =*/ cgraph0->order,
        /*.uid              =*/ 0
    };

    return cgraph;
}

void ggml_graph_cpy(struct ggml_cgraph * src, struct ggml_cgraph * dst) {
    GGML_ASSERT(dst->size >= src->n_leafs);
    GGML_ASSERT(dst->size >= src->n_nodes);
    GGML_ASSERT(dst->visited_hash_set.size >= src->visited_hash_set.size);

    dst->n_leafs = src->n_leafs;
    dst->n_nodes = src->n_nodes;
    dst->order   = src->order;

    for (int i = 0; i < src->n_leafs; ++i) {
        dst->leafs[i] = src->leafs[i];
    }

    for (int i = 0; i < src->n_nodes; ++i) {
        dst->nodes[i] = src->nodes[i];
    }

    for (size_t i = 0; i < src->visited_hash_set.size; ++i) {
        // copy all hashset keys (tensors) that are in use
        if (ggml_bitset_get(src->visited_hash_set.used, i)) {
            size_t new_hash_pos = ggml_hash_insert(&dst->visited_hash_set, src->visited_hash_set.keys[i]);
            dst->use_counts[new_hash_pos] = src->use_counts[i];
        }
    }

    if (dst->grads) {
        memset(dst->grads,     0, dst->visited_hash_set.size*sizeof(struct ggml_tensor *));
        memset(dst->grad_accs, 0, dst->visited_hash_set.size*sizeof(struct ggml_tensor *));
    }
    if (src->grads) {
        GGML_ASSERT(dst->grads     != NULL);
        GGML_ASSERT(dst->grad_accs != NULL);
        for (int i = 0; i < src->n_nodes; ++i) {
            const size_t igrad_src = ggml_hash_find(&src->visited_hash_set, src->nodes[i]);
            const size_t igrad_dst = ggml_hash_find(&dst->visited_hash_set, dst->nodes[i]);

            GGML_ASSERT(igrad_src != GGML_HASHSET_FULL);
            GGML_ASSERT(ggml_bitset_get(src->visited_hash_set.used, igrad_src));
            GGML_ASSERT(igrad_dst != GGML_HASHSET_FULL);
            GGML_ASSERT(ggml_bitset_get(dst->visited_hash_set.used, igrad_dst));

            dst->grads[igrad_dst]     = src->grads[igrad_src];
            dst->grad_accs[igrad_dst] = src->grad_accs[igrad_src];
        }
    }
}

struct ggml_cgraph * ggml_graph_dup(struct ggml_context * ctx, struct ggml_cgraph * cgraph, bool force_grads) {
    struct ggml_cgraph * result = ggml_new_graph_custom(ctx, cgraph->size, cgraph->grads || force_grads);
    // ggml_new_graph_custom returns NULL when the context's memory pool is too
    // small; ggml_graph_cpy would then dereference NULL.
    if (result == NULL) {
        return NULL;
    }
    ggml_graph_cpy(cgraph, result);
    return result;
}

struct ggml_tensor * ggml_set_zero(struct ggml_tensor * tensor) {
    if (ggml_is_empty(tensor)) {
        return tensor;
    }
    if (tensor->buffer) {
        ggml_backend_tensor_memset(tensor, 0, 0, ggml_nbytes(tensor));
    } else {
        GGML_ASSERT(tensor->data);
        memset(tensor->data, 0, ggml_nbytes(tensor));
    }
    return tensor;
}

void ggml_graph_reset(struct ggml_cgraph * cgraph) {
    if (!cgraph) {
        return;
    }
    GGML_ASSERT(cgraph->grads != NULL);

    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * node     = cgraph->nodes[i];
        struct ggml_tensor * grad_acc = ggml_graph_get_grad_acc(cgraph, node);

        if (node->op == GGML_OP_OPT_STEP_ADAMW) {
            // clear momenta
            ggml_set_zero(node->src[2]);
            ggml_set_zero(node->src[3]);
        }

        // initial gradients of loss should be 1, 0 otherwise
        if (grad_acc) {
            if (node->flags & GGML_TENSOR_FLAG_LOSS) {
                GGML_ASSERT(grad_acc->type == GGML_TYPE_F32);
                GGML_ASSERT(ggml_is_scalar(grad_acc));

                const float onef = 1.0f;
                if (grad_acc->buffer) {
                    ggml_backend_tensor_set(grad_acc, &onef, 0, sizeof(float));
                } else {
                    GGML_ASSERT(grad_acc->data);
                    *((float *) grad_acc->data) = onef;
                }
            } else {
                ggml_set_zero(grad_acc);
            }
        }
    }
}

void ggml_graph_clear(struct ggml_cgraph * cgraph) {
    cgraph->n_leafs = 0;
    cgraph->n_nodes = 0;
    ggml_hash_set_reset(&cgraph->visited_hash_set);
}

int ggml_graph_size(struct ggml_cgraph * cgraph) {
    return cgraph->size;
}

struct ggml_tensor * ggml_graph_node(struct ggml_cgraph * cgraph, int i) {
    if (i < 0) {
        GGML_ASSERT(cgraph->n_nodes + i >= 0);
        return cgraph->nodes[cgraph->n_nodes + i];
    }

    GGML_ASSERT(i < cgraph->n_nodes);
    return cgraph->nodes[i];
}

struct ggml_tensor ** ggml_graph_nodes(struct ggml_cgraph * cgraph) {
    return cgraph->nodes;
}

int ggml_graph_n_nodes(struct ggml_cgraph * cgraph) {
    return cgraph->n_nodes;
}

void ggml_graph_add_node(struct ggml_cgraph * cgraph, struct ggml_tensor * tensor) {
    GGML_ASSERT(cgraph->size > cgraph->n_nodes);
    cgraph->nodes[cgraph->n_nodes] = tensor;
    cgraph->n_nodes++;
}

struct ggml_tensor * ggml_graph_get_tensor(const struct ggml_cgraph * cgraph, const char * name) {
    for (int i = 0; i < cgraph->n_leafs; i++) {
        struct ggml_tensor * leaf = cgraph->leafs[i];

        if (strcmp(leaf->name, name) == 0) {
            return leaf;
        }
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * node = cgraph->nodes[i];

        if (strcmp(node->name, name) == 0) {
            return node;
        }
    }

    return NULL;
}

struct ggml_tensor * ggml_graph_get_grad(const struct ggml_cgraph * cgraph, const struct ggml_tensor * node) {
    const size_t igrad = ggml_hash_find(&cgraph->visited_hash_set, node);
    return igrad != GGML_HASHSET_FULL && ggml_bitset_get(cgraph->visited_hash_set.used, igrad) && cgraph->grads ? cgraph->grads[igrad] : NULL;
}

struct ggml_tensor * ggml_graph_get_grad_acc(const struct ggml_cgraph * cgraph, const struct ggml_tensor * node) {
    const size_t igrad = ggml_hash_find(&cgraph->visited_hash_set, node);
    return igrad != GGML_HASHSET_FULL && ggml_bitset_get(cgraph->visited_hash_set.used, igrad) && cgraph->grad_accs ? cgraph->grad_accs[igrad] : NULL;
}

void ggml_graph_print(const struct ggml_cgraph * cgraph) {
    GGML_LOG_INFO("=== GRAPH ===\n");

    GGML_LOG_INFO("n_nodes = %d\n", cgraph->n_nodes);
    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * node = cgraph->nodes[i];

        GGML_LOG_INFO(" - %3d: [ %5" PRId64 ", %5" PRId64 ", %5" PRId64 "] %16s %s\n",
                i,
                node->ne[0], node->ne[1], node->ne[2],
                ggml_op_name(node->op), (node->flags & GGML_TENSOR_FLAG_PARAM) ? "x" :
                      ggml_graph_get_grad(cgraph, node) ? "g" : " ");
    }

    GGML_LOG_INFO("n_leafs = %d\n", cgraph->n_leafs);
    for (int i = 0; i < cgraph->n_leafs; i++) {
        struct ggml_tensor * node = cgraph->leafs[i];

        GGML_LOG_INFO(" - %3d: [ %5" PRId64 ", %5" PRId64 "] %8s %16s\n",
                i,
                node->ne[0], node->ne[1],
                ggml_op_name(node->op),
                ggml_get_name(node));
    }

    GGML_LOG_INFO("========================================\n");
}

static int ggml_node_list_find_tensor(const struct ggml_cgraph * cgraph,
                                      const int *                idxs,
                                      int                        count,
                                      const struct ggml_tensor * tensor) {
    GGML_ASSERT(cgraph && idxs);
    for (int i = 0; i < count; ++i) {
        const int node_idx = idxs[i];

        if (node_idx >= cgraph->n_nodes) {
            return -1;
        }
        if (cgraph->nodes[node_idx] == tensor) {
            return i;
        }
    }
    return -1;
}

static bool ggml_is_constant(const struct ggml_tensor * tensor) {
    return tensor->buffer != NULL && ggml_backend_buffer_get_usage(tensor->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS && (tensor->flags & GGML_TENSOR_FLAG_PARAM) == 0;
}

bool ggml_can_fuse_subgraph_ext(const struct ggml_cgraph * cgraph,
                                const int *                node_idxs,
                                int                        count,
                                const enum ggml_op *       ops,
                                const int *                outputs,
                                int                        num_outputs) {
    GGML_ASSERT(outputs && num_outputs > 0);

    for (int i = 0; i < count; ++i) {
        if (node_idxs[i] >= cgraph->n_nodes) {
            return false;
        }

        const struct ggml_tensor * node = cgraph->nodes[node_idxs[i]];

        if (node->op != ops[i]) {
            return false;
        }

        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }

        if (ggml_node_list_find_tensor(cgraph, outputs, num_outputs, node) != -1) {
            continue;
        }

        if (node->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return false;
        }

        int subgraph_uses = 0;
        for (int j = i + 1; j < count; ++j) {
            const struct ggml_tensor * other_node = cgraph->nodes[node_idxs[j]];
            for (int src_idx = 0; src_idx < GGML_MAX_SRC; src_idx++) {
                if (other_node->src[src_idx] == node) {
                    subgraph_uses++;
                }
            }
        }

        if (subgraph_uses != ggml_node_get_use_count(cgraph, node_idxs[i])) {
            return false;
        }

        // if node is a view, check if the view_src and all its parent view_srcs are within the subgraph.
        // external view sources are allowed only for weight tensors, which are constant for this graph execution.
        struct ggml_tensor * view_src = node->view_src;
        while (view_src) {
            if (ggml_node_list_find_tensor(cgraph, node_idxs, count, view_src) == -1 && !ggml_is_constant(view_src)) {
                return false;
            }
            view_src = view_src->view_src;
        }
    }

    return true;
}

// check if node is part of the graph
static bool ggml_graph_find(const struct ggml_cgraph * cgraph, const struct ggml_tensor * node) {
    if (cgraph == NULL) {
        return true;
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        if (cgraph->nodes[i] == node) {
            return true;
        }
    }

    return false;
}

static struct ggml_tensor * ggml_graph_get_parent(const struct ggml_cgraph * cgraph, const struct ggml_tensor * node) {
    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * parent = cgraph->nodes[i];
        struct ggml_tensor * grad = ggml_graph_get_grad(cgraph, parent);

        if (grad == node) {
            return parent;
        }
    }

    return NULL;
}

static void ggml_graph_dump_dot_node_edge(FILE * fp, const struct ggml_cgraph * gb, struct ggml_tensor * node, struct ggml_tensor * parent, const char * label)  {
    struct ggml_tensor * gparent = ggml_graph_get_parent(gb, node);
    struct ggml_tensor * gparent0 = ggml_graph_get_parent(gb, parent);
    fprintf(fp, "  \"%p\" -> \"%p\" [ arrowhead = %s; style = %s; label = \"%s\"; ]\n",
            gparent0 ? (void *) gparent0 : (void *) parent,
            gparent ? (void *) gparent : (void *) node,
            gparent ? "empty" : "vee",
            gparent ? "dashed" : "solid",
            label);
}

static void ggml_graph_dump_dot_leaf_edge(FILE * fp, struct ggml_tensor * node, struct ggml_tensor * parent, const char * label)  {
    fprintf(fp, "  \"%p\" -> \"%p\" [ label = \"%s\"; ]\n",
            (void *) parent,
            (void *) node,
            label);
}

void ggml_graph_dump_dot(const struct ggml_cgraph * gb, const struct ggml_cgraph * cgraph, const char * filename) {
    char color[16];

    FILE * fp = ggml_fopen(filename, "w");
    GGML_ASSERT(fp);

    fprintf(fp, "digraph G {\n");
    fprintf(fp, "  newrank = true;\n");
    fprintf(fp, "  rankdir = TB;\n");

    for (int i = 0; i < gb->n_nodes; i++) {
        struct ggml_tensor * node = gb->nodes[i];
        struct ggml_tensor * grad = ggml_graph_get_grad(gb, node);

        if (ggml_graph_get_parent(gb, node) != NULL) {
            continue;
        }

        if (node->flags & GGML_TENSOR_FLAG_PARAM) {
            snprintf(color, sizeof(color), "yellow");
        } else if (grad) {
            if (ggml_graph_find(cgraph, node)) {
                snprintf(color, sizeof(color), "green");
            } else {
                snprintf(color, sizeof(color), "lightblue");
            }
        } else {
            snprintf(color, sizeof(color), "white");
        }

        fprintf(fp, "  \"%p\" [ "
                    "style = filled; fillcolor = %s; shape = record; "
                    "label=\"",
                (void *) node, color);

        if (strlen(node->name) > 0) {
            fprintf(fp, "%s (%s)|", node->name, ggml_type_name(node->type));
        } else {
            fprintf(fp, "(%s)|", ggml_type_name(node->type));
        }

        if (ggml_is_matrix(node)) {
            fprintf(fp, "%d [%" PRId64 ", %" PRId64 "] | <x>%s", i, node->ne[0], node->ne[1], ggml_op_symbol(node->op));
        } else {
            fprintf(fp, "%d [%" PRId64 ", %" PRId64 ", %" PRId64 "] | <x>%s", i, node->ne[0], node->ne[1], node->ne[2], ggml_op_symbol(node->op));
        }

        if (grad) {
            fprintf(fp, " | <g>%s\"; ]\n", ggml_op_symbol(grad->op));
        } else {
            fprintf(fp, "\"; ]\n");
        }
    }

    for (int i = 0; i < gb->n_leafs; i++) {
        struct ggml_tensor * node = gb->leafs[i];

        snprintf(color, sizeof(color), "pink");

        fprintf(fp, "  \"%p\" [ "
                    "style = filled; fillcolor = %s; shape = record; "
                    "label=\"<x>",
                (void *) node, color);

        if (strlen(node->name) > 0) {
            fprintf(fp, "%s (%s)|", node->name, ggml_type_name(node->type));
        } else {
            fprintf(fp, "(%s)|", ggml_type_name(node->type));
        }

        fprintf(fp, "CONST %d [%" PRId64 ", %" PRId64 "]", i, node->ne[0], node->ne[1]);
        if (ggml_nelements(node) < 5 && node->data != NULL) {
            fprintf(fp, " | (");
            for (int j = 0; j < ggml_nelements(node); j++) {
                // FIXME: use ggml-backend to obtain the tensor data
                //if (node->type == GGML_TYPE_I8 || node->type == GGML_TYPE_I16 || node->type == GGML_TYPE_I32) {
                //    fprintf(fp, "%d", ggml_get_i32_1d(node, j));
                //}
                //else if (node->type == GGML_TYPE_F32 ||
                //         node->type == GGML_TYPE_F16 ||
                //         node->type == GGML_TYPE_BF16) {
                //    fprintf(fp, "%.1e", (double)ggml_get_f32_1d(node, j));
                //}
                //else
                {
                    fprintf(fp, "#");
                }
                if (j < ggml_nelements(node) - 1) {
                    fprintf(fp, ", ");
                }
            }
            fprintf(fp, ")");
        }
        fprintf(fp, "\"; ]\n");
    }

    for (int i = 0; i < gb->n_nodes; i++) {
        struct ggml_tensor * node = gb->nodes[i];

        for (int j = 0; j < GGML_MAX_SRC; j++) {
            if (node->src[j]) {
                char label[16];
                snprintf(label, sizeof(label), "src %d", j);
                ggml_graph_dump_dot_node_edge(fp, gb, node, node->src[j], label);
            }
        }
    }

    for (int i = 0; i < gb->n_leafs; i++) {
        struct ggml_tensor * node = gb->leafs[i];

        for (int j = 0; j < GGML_MAX_SRC; j++) {
            if (node->src[j]) {
                char label[16];
                snprintf(label, sizeof(label), "src %d", j);
                ggml_graph_dump_dot_leaf_edge(fp, node, node->src[j], label);
            }
        }
    }

    fprintf(fp, "}\n");

    fclose(fp);

    GGML_LOG_INFO("%s: dot -Tpng %s -o %s.png && open %s.png\n", __func__, filename, filename, filename);
}

