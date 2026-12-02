#include "strsm_batched_abi.h"

#include <stdint.h>

extern "C" __global__ void
nvk_cublas_strsm_batched(nvk_cublas_strsm_batched_params params)
{
    const uint32_t order = params.side == 0 ? params.m : params.n;
    const uint32_t rhs_count = params.side == 0 ? params.n : params.m;
    const uint64_t vector_count = (uint64_t)params.batch_count * rhs_count;
    const uint64_t vector = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (vector >= vector_count || order == 0)
        return;

    const uint32_t batch = (uint32_t)(vector / rhs_count);
    const uint32_t rhs = (uint32_t)(vector - (uint64_t)batch * rhs_count);
    const uint64_t *a_addresses = (const uint64_t *)(uintptr_t)params.a_array;
    const uint64_t *b_addresses = (const uint64_t *)(uintptr_t)params.b_array;
    const uint64_t a = a_addresses[batch];
    const uint64_t b = b_addresses[batch];

    /* X * op(A) = alpha*B is solved as op(A)^T * X^T = alpha*B^T. */
    const bool transpose_a = (params.trans != 0) ^ (params.side == 1);
    const bool effective_upper = (params.uplo == 1) ^ transpose_a;
    const bool unit_diagonal = params.diag == 1;

    if (params.alpha == 0.0f) {
        for (uint32_t i = 0; i < order; ++i) {
            const uint64_t b_index = params.side == 0
                ? (uint64_t)i + (uint64_t)rhs * params.ldb
                : (uint64_t)rhs + (uint64_t)i * params.ldb;
            ((float *)(uintptr_t)b)[b_index] = 0.0f;
        }
        return;
    }

    for (uint32_t step = 0; step < order; ++step) {
        const uint32_t i = effective_upper ? order - 1u - step : step;
        const uint64_t b_i = params.side == 0
            ? (uint64_t)i + (uint64_t)rhs * params.ldb
            : (uint64_t)rhs + (uint64_t)i * params.ldb;
        float value = params.alpha * ((float *)(uintptr_t)b)[b_i];

        if (effective_upper) {
            for (uint32_t j = i + 1u; j < order; ++j) {
                const uint64_t a_index = transpose_a
                    ? (uint64_t)j + (uint64_t)i * params.lda
                    : (uint64_t)i + (uint64_t)j * params.lda;
                const uint64_t b_j = params.side == 0
                    ? (uint64_t)j + (uint64_t)rhs * params.ldb
                    : (uint64_t)rhs + (uint64_t)j * params.ldb;
                value -= ((const float *)(uintptr_t)a)[a_index] *
                         ((float *)(uintptr_t)b)[b_j];
            }
        } else {
            for (uint32_t j = 0; j < i; ++j) {
                const uint64_t a_index = transpose_a
                    ? (uint64_t)j + (uint64_t)i * params.lda
                    : (uint64_t)i + (uint64_t)j * params.lda;
                const uint64_t b_j = params.side == 0
                    ? (uint64_t)j + (uint64_t)rhs * params.ldb
                    : (uint64_t)rhs + (uint64_t)j * params.ldb;
                value -= ((const float *)(uintptr_t)a)[a_index] *
                         ((float *)(uintptr_t)b)[b_j];
            }
        }

        if (!unit_diagonal) {
            const uint64_t diagonal_index = (uint64_t)i + (uint64_t)i * params.lda;
            value /= ((const float *)(uintptr_t)a)[diagonal_index];
        }
        ((float *)(uintptr_t)b)[b_i] = value;
    }
}
