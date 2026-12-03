#include "reductions_double_abi.h"

#include <stdint.h>

static __device__ __forceinline__ void
combine_scaled_squares(double left_scale,
                       double left_ssq,
                       double right_scale,
                       double right_ssq,
                       double *scale_out,
                       double *ssq_out)
{
    if (left_scale == right_scale) {
        *scale_out = left_scale;
        *ssq_out = left_ssq + right_ssq;
    } else if (left_scale == 0.0) {
        *scale_out = right_scale;
        *ssq_out = right_ssq;
    } else if (right_scale == 0.0) {
        *scale_out = left_scale;
        *ssq_out = left_ssq;
    } else if (left_scale < right_scale) {
        const double ratio = left_scale / right_scale;
        *scale_out = right_scale;
        *ssq_out = right_ssq + left_ssq * ratio * ratio;
    } else {
        const double ratio = right_scale / left_scale;
        *scale_out = left_scale;
        *ssq_out = left_ssq + right_ssq * ratio * ratio;
    }
}

extern "C" __global__ void
nvk_cublas_reduce_f64_partial(nvk_cublas_reduce_f64_partial_params params)
{
    __shared__ double sums[NVK_CUBLAS_REDUCE_BLOCK_SIZE];
    __shared__ double scales[NVK_CUBLAS_REDUCE_BLOCK_SIZE];
    __shared__ double ssqs[NVK_CUBLAS_REDUCE_BLOCK_SIZE];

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
    double sum = 0.0;
    double scale = 0.0;
    double ssq = 1.0;

    for (uint64_t index = first; index < params.n; index += stride) {
        const double x_value = x[x_start + (int64_t)index * params.incx];
        if (params.mode == NVK_CUBLAS_REDUCE_NRM2) {
            const double magnitude = __builtin_fabs(x_value);
            if (magnitude != 0.0) {
                if (magnitude > scale) {
                    const double ratio = scale / magnitude;
                    ssq = 1.0 + ssq * ratio * ratio;
                    scale = magnitude;
                } else if (magnitude == scale) {
                    ssq += 1.0;
                } else {
                    const double ratio = magnitude / scale;
                    ssq += ratio * ratio;
                }
            }
        } else if (params.mode == NVK_CUBLAS_REDUCE_DOT) {
            const double y_value = y[y_start + (int64_t)index * params.incy];
            sum += x_value * y_value;
        } else {
            sum += __builtin_fabs(x_value);
        }
    }

    sums[lane] = sum;
    scales[lane] = scale;
    ssqs[lane] = ssq;
    __syncthreads();

    for (uint32_t offset = NVK_CUBLAS_REDUCE_BLOCK_SIZE / 2;
         offset != 0; offset >>= 1) {
        if (lane < offset) {
            sums[lane] += sums[lane + offset];
            double combined_scale;
            double combined_ssq;
            combine_scaled_squares(scales[lane], ssqs[lane],
                                   scales[lane + offset], ssqs[lane + offset],
                                   &combined_scale, &combined_ssq);
            scales[lane] = combined_scale;
            ssqs[lane] = combined_ssq;
        }
        __syncthreads();
    }

    const uint64_t partial_index = blockIdx.x;
    ((double *)(uintptr_t)params.partial_sums)[partial_index] = sums[0];
    ((double *)(uintptr_t)params.partial_scales)[partial_index] = scales[0];
    ((double *)(uintptr_t)params.partial_ssqs)[partial_index] = ssqs[0];
}

extern "C" __global__ void
nvk_cublas_reduce_f64_final(nvk_cublas_reduce_f64_final_params params)
{
    __shared__ double sums[NVK_CUBLAS_REDUCE_BLOCK_SIZE];
    __shared__ double scales[NVK_CUBLAS_REDUCE_BLOCK_SIZE];
    __shared__ double ssqs[NVK_CUBLAS_REDUCE_BLOCK_SIZE];

    const uint32_t lane = threadIdx.x;
    const double *partial_sums = (const double *)(uintptr_t)params.partial_sums;
    const double *partial_scales = (const double *)(uintptr_t)params.partial_scales;
    const double *partial_ssqs = (const double *)(uintptr_t)params.partial_ssqs;
    double sum = 0.0;
    double scale = 0.0;
    double ssq = 1.0;

    for (uint32_t index = lane; index < params.partial_count;
         index += blockDim.x) {
        if (params.mode == NVK_CUBLAS_REDUCE_NRM2) {
            double combined_scale;
            double combined_ssq;
            combine_scaled_squares(scale, ssq, partial_scales[index],
                                   partial_ssqs[index], &combined_scale,
                                   &combined_ssq);
            scale = combined_scale;
            ssq = combined_ssq;
        } else {
            sum += partial_sums[index];
        }
    }

    sums[lane] = sum;
    scales[lane] = scale;
    ssqs[lane] = ssq;
    __syncthreads();

    for (uint32_t offset = NVK_CUBLAS_REDUCE_BLOCK_SIZE / 2;
         offset != 0; offset >>= 1) {
        if (lane < offset) {
            sums[lane] += sums[lane + offset];
            double combined_scale;
            double combined_ssq;
            combine_scaled_squares(scales[lane], ssqs[lane],
                                   scales[lane + offset], ssqs[lane + offset],
                                   &combined_scale, &combined_ssq);
            scales[lane] = combined_scale;
            ssqs[lane] = combined_ssq;
        }
        __syncthreads();
    }

    if (lane == 0) {
        double result = sums[0];
        if (params.mode == NVK_CUBLAS_REDUCE_NRM2)
            result = scales[0] * __builtin_sqrt(ssqs[0]);
        *(double *)(uintptr_t)params.result = result;
    }
}
