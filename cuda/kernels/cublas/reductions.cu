#include "reductions_abi.h"

#include <stdint.h>

static __device__ __forceinline__ void
combine_scaled_squares(float left_scale,
                       float left_ssq,
                       float right_scale,
                       float right_ssq,
                       float *scale_out,
                       float *ssq_out)
{
    if (left_scale == right_scale) {
        *scale_out = left_scale;
        *ssq_out = left_ssq + right_ssq;
    } else if (left_scale == 0.0f) {
        *scale_out = right_scale;
        *ssq_out = right_ssq;
    } else if (right_scale == 0.0f) {
        *scale_out = left_scale;
        *ssq_out = left_ssq;
    } else if (left_scale < right_scale) {
        const float ratio = left_scale / right_scale;
        *scale_out = right_scale;
        *ssq_out = right_ssq + left_ssq * ratio * ratio;
    } else {
        const float ratio = right_scale / left_scale;
        *scale_out = left_scale;
        *ssq_out = left_ssq + right_ssq * ratio * ratio;
    }
}

extern "C" __global__ void
nvk_cublas_reduce_f32_partial(nvk_cublas_reduce_f32_partial_params params)
{
    __shared__ float sums[NVK_CUBLAS_REDUCE_BLOCK_SIZE];
    __shared__ float scales[NVK_CUBLAS_REDUCE_BLOCK_SIZE];
    __shared__ float ssqs[NVK_CUBLAS_REDUCE_BLOCK_SIZE];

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
    float sum = 0.0f;
    float scale = 0.0f;
    float ssq = 1.0f;

    for (uint64_t index = first; index < params.n; index += stride) {
        const float x_value = x[x_start + (int64_t)index * params.incx];
        if (params.mode == NVK_CUBLAS_REDUCE_NRM2) {
            const float magnitude = __builtin_fabsf(x_value);
            if (magnitude != 0.0f) {
                if (magnitude > scale) {
                    const float ratio = scale / magnitude;
                    ssq = 1.0f + ssq * ratio * ratio;
                    scale = magnitude;
                } else if (magnitude == scale) {
                    ssq += 1.0f;
                } else {
                    const float ratio = magnitude / scale;
                    ssq += ratio * ratio;
                }
            }
        } else if (params.mode == NVK_CUBLAS_REDUCE_DOT) {
            const float y_value = y[y_start + (int64_t)index * params.incy];
            sum += x_value * y_value;
        } else {
            sum += __builtin_fabsf(x_value);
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
            float combined_scale;
            float combined_ssq;
            combine_scaled_squares(scales[lane], ssqs[lane],
                                   scales[lane + offset], ssqs[lane + offset],
                                   &combined_scale, &combined_ssq);
            scales[lane] = combined_scale;
            ssqs[lane] = combined_ssq;
        }
        __syncthreads();
    }

    const uint64_t partial_index = blockIdx.x;
    ((float *)(uintptr_t)params.partial_sums)[partial_index] = sums[0];
    ((float *)(uintptr_t)params.partial_scales)[partial_index] = scales[0];
    ((float *)(uintptr_t)params.partial_ssqs)[partial_index] = ssqs[0];
}

extern "C" __global__ void
nvk_cublas_reduce_f32_final(nvk_cublas_reduce_f32_final_params params)
{
    __shared__ float sums[NVK_CUBLAS_REDUCE_BLOCK_SIZE];
    __shared__ float scales[NVK_CUBLAS_REDUCE_BLOCK_SIZE];
    __shared__ float ssqs[NVK_CUBLAS_REDUCE_BLOCK_SIZE];

    const uint32_t lane = threadIdx.x;
    const float *partial_sums = (const float *)(uintptr_t)params.partial_sums;
    const float *partial_scales = (const float *)(uintptr_t)params.partial_scales;
    const float *partial_ssqs = (const float *)(uintptr_t)params.partial_ssqs;
    float sum = 0.0f;
    float scale = 0.0f;
    float ssq = 1.0f;

    for (uint32_t index = lane; index < params.partial_count;
         index += blockDim.x) {
        if (params.mode == NVK_CUBLAS_REDUCE_NRM2) {
            float combined_scale;
            float combined_ssq;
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
            float combined_scale;
            float combined_ssq;
            combine_scaled_squares(scales[lane], ssqs[lane],
                                   scales[lane + offset], ssqs[lane + offset],
                                   &combined_scale, &combined_ssq);
            scales[lane] = combined_scale;
            ssqs[lane] = combined_ssq;
        }
        __syncthreads();
    }

    if (lane == 0) {
        float result = sums[0];
        if (params.mode == NVK_CUBLAS_REDUCE_NRM2)
            result = scales[0] * __builtin_sqrtf(ssqs[0]);
        *(float *)(uintptr_t)params.result = result;
    }
}
