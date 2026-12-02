#include "gemm_batched_ptrarray_abi.h"
#include "gemm_device_helpers.h"

#include <stdint.h>

extern "C" __global__ void
nvk_cublas_gemm_batched_ptrarray(
    nvk_cublas_gemm_batched_ptrarray_params params)
{
    const uint64_t matrix_size = (uint64_t)params.m * params.n;
    const uint64_t output_count = matrix_size * params.batch_count;
    const uint64_t flat = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (flat >= output_count || matrix_size == 0)
        return;

    const uint64_t batch = flat / matrix_size;
    const uint64_t matrix_index = flat - batch * matrix_size;
    const uint64_t row = matrix_index % params.m;
    const uint64_t col = matrix_index / params.m;
    const uint64_t *a_addresses = (const uint64_t *)(uintptr_t)params.a_array;
    const uint64_t *b_addresses = (const uint64_t *)(uintptr_t)params.b_array;
    const uint64_t *c_addresses = (const uint64_t *)(uintptr_t)params.c_array;

    float sum = 0.0f;
    if (params.alpha != 0.0f && params.k != 0) {
        const uint64_t a = a_addresses[batch];
        const uint64_t b = b_addresses[batch];
        for (uint64_t inner = 0; inner < params.k; ++inner) {
            const uint64_t a_index = params.op_a == 0
                ? row + inner * params.lda
                : inner + row * params.lda;
            const uint64_t b_index = params.op_b == 0
                ? inner + col * params.ldb
                : col + inner * params.ldb;
            const float av = nvk_gemm_load(a, a_index, params.input_type);
            const float bv = nvk_gemm_load(b, b_index, params.input_type);
            sum = nvk_gemm_fma(av, bv, sum);
        }
    }

    const uint64_t c = c_addresses[batch];
    const uint64_t c_index = row + col * params.ldc;
    float result = params.alpha * sum;
    if (params.beta != 0.0f) {
        const float old_c = nvk_gemm_load(c, c_index, params.output_type);
        result = nvk_gemm_fma(params.beta, old_c, result);
    }
    nvk_gemm_store(c, c_index, params.output_type, result);
}
