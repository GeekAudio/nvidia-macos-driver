#include "gemm_double_abi.h"

#include <stdint.h>

#define NVK_CUBLAS_POINTER_MODE_DEVICE 1u

static __device__ __forceinline__ double
nvk_cublas_fma_f64(double a, double b, double accumulator)
{
    double result;
    asm volatile("fma.rn.f64 %0, %1, %2, %3;"
                 : "=d"(result) : "d"(a), "d"(b), "d"(accumulator));
    return result;
}

static __device__ __forceinline__ uint64_t
nvk_cublas_f64_batch_address(uint64_t base, int64_t stride, uint64_t batch)
{
    const uint64_t magnitude = stride < 0
        ? (uint64_t)(-(stride + 1)) + 1u
        : (uint64_t)stride;
    const uint64_t byte_offset = batch * magnitude * sizeof(double);
    return stride < 0 ? base - byte_offset : base + byte_offset;
}

extern "C" __global__ void
nvk_cublas_gemm_f64(nvk_cublas_gemm_f64_params params)
{
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t column = params.column_base +
                            (uint64_t)blockIdx.y * blockDim.y + threadIdx.y;
    const uint64_t batch = params.batch_base + blockIdx.z;
    if (row >= params.m || column >= params.n || batch >= params.batch_count)
        return;
    const uint64_t a = nvk_cublas_f64_batch_address(params.a, params.stride_a, batch);
    const uint64_t b = nvk_cublas_f64_batch_address(params.b, params.stride_b, batch);
    const uint64_t c = nvk_cublas_f64_batch_address(params.c, params.stride_c, batch);

    double sum = 0.0;
    double alpha = params.alpha_value;
    if (params.pointer_mode == NVK_CUBLAS_POINTER_MODE_DEVICE) {
        alpha = *(const double *)(uintptr_t)params.alpha_pointer;
        if (params.read_inputs && alpha != 0.0 && params.k != 0) {
            const double *matrix_a = (const double *)(uintptr_t)a;
            const double *matrix_b = (const double *)(uintptr_t)b;
            for (uint32_t inner = 0; inner < params.k; ++inner) {
                const uint64_t a_index = params.op_a == 0
                    ? (uint64_t)row + (uint64_t)inner * params.lda
                    : (uint64_t)inner + (uint64_t)row * params.lda;
                const uint64_t b_index = params.op_b == 0
                    ? (uint64_t)inner + (uint64_t)column * params.ldb
                    : (uint64_t)column + (uint64_t)inner * params.ldb;
                sum = nvk_cublas_fma_f64(matrix_a[a_index], matrix_b[b_index], sum);
            }
        }
    } else if (params.read_inputs && params.k != 0) {
        const double *matrix_a = (const double *)(uintptr_t)a;
        const double *matrix_b = (const double *)(uintptr_t)b;
        for (uint32_t inner = 0; inner < params.k; ++inner) {
            const uint64_t a_index = params.op_a == 0
                ? (uint64_t)row + (uint64_t)inner * params.lda
                : (uint64_t)inner + (uint64_t)row * params.lda;
            const uint64_t b_index = params.op_b == 0
                ? (uint64_t)inner + (uint64_t)column * params.ldb
                : (uint64_t)column + (uint64_t)inner * params.ldb;
            sum = nvk_cublas_fma_f64(matrix_a[a_index], matrix_b[b_index], sum);
        }
    }

    double result = alpha * sum;
    const double beta = params.pointer_mode == NVK_CUBLAS_POINTER_MODE_DEVICE
        ? *(const double *)(uintptr_t)params.beta_pointer
        : params.beta_value;
    double *matrix_c = (double *)(uintptr_t)c;
    const uint64_t c_index = (uint64_t)row + column * params.ldc;
    if (beta != 0.0)
        result = nvk_cublas_fma_f64(beta, matrix_c[c_index], result);
    matrix_c[c_index] = result;
}
