#include "reductions_complex_abi.h"

#include <stdint.h>

enum { NVK_CUBLAS_COMPLEX_REDUCE_BLOCK_SIZE = 128 };

static __device__ __forceinline__ float
nvk_cublas_complex_fma_f32(float a, float b, float accumulator)
{
    float result;
    asm volatile("fma.rn.f32 %0, %1, %2, %3;"
                 : "=f"(result) : "f"(a), "f"(b), "f"(accumulator));
    return result;
}

static __device__ __forceinline__ double
nvk_cublas_complex_fma_f64(double a, double b, double accumulator)
{
    double result;
    asm volatile("fma.rn.f64 %0, %1, %2, %3;"
                 : "=d"(result) : "d"(a), "d"(b), "d"(accumulator));
    return result;
}

extern "C" __global__ void
nvk_cublas_reduce_c32_partial(nvk_cublas_reduce_complex_partial_params params)
{
    __shared__ float real_sums[NVK_CUBLAS_COMPLEX_REDUCE_BLOCK_SIZE];
    __shared__ float imag_sums[NVK_CUBLAS_COMPLEX_REDUCE_BLOCK_SIZE];
    const uint32_t lane = threadIdx.x;
    const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + lane;
    const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    const int64_t x_start = params.incx < 0
        ? (int64_t)(params.n - 1u) * -(int64_t)params.incx
        : 0;
    const int64_t y_start = params.incy < 0
        ? (int64_t)(params.n - 1u) * -(int64_t)params.incy
        : 0;
    const float *x = (const float *)(uintptr_t)params.x;
    const float *y = (const float *)(uintptr_t)params.y;
    float sum_real = 0.0f;
    float sum_imag = 0.0f;

    for (uint64_t index = first; index < params.n; index += stride) {
        const uint64_t x_index = (uint64_t)(x_start + (int64_t)index * params.incx);
        const uint64_t y_index = (uint64_t)(y_start + (int64_t)index * params.incy);
        const float xr = x[2u * x_index];
        float xi = x[2u * x_index + 1u];
        const float yr = y[2u * y_index];
        const float yi = y[2u * y_index + 1u];
        if (params.conjugate_x)
            xi = -xi;
        sum_real = nvk_cublas_complex_fma_f32(xr, yr, sum_real);
        sum_real = nvk_cublas_complex_fma_f32(-xi, yi, sum_real);
        sum_imag = nvk_cublas_complex_fma_f32(xr, yi, sum_imag);
        sum_imag = nvk_cublas_complex_fma_f32(xi, yr, sum_imag);
    }

    real_sums[lane] = sum_real;
    imag_sums[lane] = sum_imag;
    __syncthreads();
    for (uint32_t offset = NVK_CUBLAS_COMPLEX_REDUCE_BLOCK_SIZE / 2;
         offset != 0; offset >>= 1) {
        if (lane < offset) {
            real_sums[lane] += real_sums[lane + offset];
            imag_sums[lane] += imag_sums[lane + offset];
        }
        __syncthreads();
    }
    if (lane == 0) {
        ((float *)(uintptr_t)params.partial_real)[blockIdx.x] = real_sums[0];
        ((float *)(uintptr_t)params.partial_imag)[blockIdx.x] = imag_sums[0];
    }
}

extern "C" __global__ void
nvk_cublas_reduce_c32_final(nvk_cublas_reduce_complex_final_params params)
{
    __shared__ float real_sums[NVK_CUBLAS_COMPLEX_REDUCE_BLOCK_SIZE];
    __shared__ float imag_sums[NVK_CUBLAS_COMPLEX_REDUCE_BLOCK_SIZE];
    const uint32_t lane = threadIdx.x;
    const float *partial_real = (const float *)(uintptr_t)params.partial_real;
    const float *partial_imag = (const float *)(uintptr_t)params.partial_imag;
    float sum_real = 0.0f;
    float sum_imag = 0.0f;

    for (uint32_t index = lane; index < params.partial_count; index += blockDim.x) {
        sum_real += partial_real[index];
        sum_imag += partial_imag[index];
    }
    real_sums[lane] = sum_real;
    imag_sums[lane] = sum_imag;
    __syncthreads();
    for (uint32_t offset = NVK_CUBLAS_COMPLEX_REDUCE_BLOCK_SIZE / 2;
         offset != 0; offset >>= 1) {
        if (lane < offset) {
            real_sums[lane] += real_sums[lane + offset];
            imag_sums[lane] += imag_sums[lane + offset];
        }
        __syncthreads();
    }
    if (lane == 0) {
        float *result = (float *)(uintptr_t)params.result;
        result[0] = real_sums[0];
        result[1] = imag_sums[0];
    }
}

extern "C" __global__ void
nvk_cublas_reduce_c64_partial(nvk_cublas_reduce_complex_partial_params params)
{
    __shared__ double real_sums[NVK_CUBLAS_COMPLEX_REDUCE_BLOCK_SIZE];
    __shared__ double imag_sums[NVK_CUBLAS_COMPLEX_REDUCE_BLOCK_SIZE];
    const uint32_t lane = threadIdx.x;
    const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + lane;
    const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    const int64_t x_start = params.incx < 0
        ? (int64_t)(params.n - 1u) * -(int64_t)params.incx
        : 0;
    const int64_t y_start = params.incy < 0
        ? (int64_t)(params.n - 1u) * -(int64_t)params.incy
        : 0;
    const double *x = (const double *)(uintptr_t)params.x;
    const double *y = (const double *)(uintptr_t)params.y;
    double sum_real = 0.0;
    double sum_imag = 0.0;

    for (uint64_t index = first; index < params.n; index += stride) {
        const uint64_t x_index = (uint64_t)(x_start + (int64_t)index * params.incx);
        const uint64_t y_index = (uint64_t)(y_start + (int64_t)index * params.incy);
        const double xr = x[2u * x_index];
        double xi = x[2u * x_index + 1u];
        const double yr = y[2u * y_index];
        const double yi = y[2u * y_index + 1u];
        if (params.conjugate_x)
            xi = -xi;
        sum_real = nvk_cublas_complex_fma_f64(xr, yr, sum_real);
        sum_real = nvk_cublas_complex_fma_f64(-xi, yi, sum_real);
        sum_imag = nvk_cublas_complex_fma_f64(xr, yi, sum_imag);
        sum_imag = nvk_cublas_complex_fma_f64(xi, yr, sum_imag);
    }

    real_sums[lane] = sum_real;
    imag_sums[lane] = sum_imag;
    __syncthreads();
    for (uint32_t offset = NVK_CUBLAS_COMPLEX_REDUCE_BLOCK_SIZE / 2;
         offset != 0; offset >>= 1) {
        if (lane < offset) {
            real_sums[lane] += real_sums[lane + offset];
            imag_sums[lane] += imag_sums[lane + offset];
        }
        __syncthreads();
    }
    if (lane == 0) {
        ((double *)(uintptr_t)params.partial_real)[blockIdx.x] = real_sums[0];
        ((double *)(uintptr_t)params.partial_imag)[blockIdx.x] = imag_sums[0];
    }
}

extern "C" __global__ void
nvk_cublas_reduce_c64_final(nvk_cublas_reduce_complex_final_params params)
{
    __shared__ double real_sums[NVK_CUBLAS_COMPLEX_REDUCE_BLOCK_SIZE];
    __shared__ double imag_sums[NVK_CUBLAS_COMPLEX_REDUCE_BLOCK_SIZE];
    const uint32_t lane = threadIdx.x;
    const double *partial_real = (const double *)(uintptr_t)params.partial_real;
    const double *partial_imag = (const double *)(uintptr_t)params.partial_imag;
    double sum_real = 0.0;
    double sum_imag = 0.0;

    for (uint32_t index = lane; index < params.partial_count; index += blockDim.x) {
        sum_real += partial_real[index];
        sum_imag += partial_imag[index];
    }
    real_sums[lane] = sum_real;
    imag_sums[lane] = sum_imag;
    __syncthreads();
    for (uint32_t offset = NVK_CUBLAS_COMPLEX_REDUCE_BLOCK_SIZE / 2;
         offset != 0; offset >>= 1) {
        if (lane < offset) {
            real_sums[lane] += real_sums[lane + offset];
            imag_sums[lane] += imag_sums[lane + offset];
        }
        __syncthreads();
    }
    if (lane == 0) {
        double *result = (double *)(uintptr_t)params.result;
        result[0] = real_sums[0];
        result[1] = imag_sums[0];
    }
}
