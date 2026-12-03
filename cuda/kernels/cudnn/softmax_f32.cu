#include "softmax_f32_abi.h"
#include "../cublaslt/gemm_device_helpers.h"

#include <stdint.h>

NVK_DEVICE_INLINE uint64_t
nvk_cudnn_softmax_offset(uint32_t n, uint32_t c, uint32_t d,
                         uint32_t h, uint32_t w,
                         uint32_t stride_n, uint32_t stride_c,
                         uint32_t stride_d, uint32_t stride_h,
                         uint32_t stride_w)
{
    return (uint64_t)n * stride_n + (uint64_t)c * stride_c +
           (uint64_t)d * stride_d + (uint64_t)h * stride_h +
           (uint64_t)w * stride_w;
}

NVK_DEVICE_INLINE float
nvk_cudnn_softmax_max(float a, float b)
{
    if (a != a)
        return a;
    if (b != b)
        return b;
    return a > b ? a : b;
}

NVK_DEVICE_INLINE float
nvk_cudnn_softmax_exp(float value)
{
    float result;
    const float exponent = value * 1.4426950408889634074f;
    asm volatile("ex2.approx.f32 %0, %1;"
                 : "=f"(result) : "f"(exponent));
    return result;
}

NVK_DEVICE_INLINE float
nvk_cudnn_softmax_log(float value)
{
    float result;
    asm volatile("lg2.approx.f32 %0, %1;"
                 : "=f"(result) : "f"(value));
    return result * 0.69314718055994530942f;
}

NVK_DEVICE_INLINE void
nvk_cudnn_softmax_barrier(void)
{
    asm volatile("bar.sync 0;" ::: "memory");
}

NVK_DEVICE_INLINE void
nvk_cudnn_softmax_row_coords(const nvk_cudnn_softmax_params *params,
                             uint32_t row, uint32_t *n, uint32_t *d,
                             uint32_t *h, uint32_t *w)
{
    uint32_t remaining = row;
    *w = remaining % params->w;
    remaining /= params->w;
    *h = remaining % params->h;
    remaining /= params->h;
    *d = remaining % params->d;
    remaining /= params->d;
    *n = remaining;
}

NVK_DEVICE_INLINE void
nvk_cudnn_softmax_reduce_coords(const nvk_cudnn_softmax_params *params,
                                uint32_t flat, uint32_t *c, uint32_t *d,
                                uint32_t *h, uint32_t *w)
{
    if (params->mode == NVK_CUDNN_SOFTMAX_MODE_CHANNEL) {
        *c = flat;
        *d = 0;
        *h = 0;
        *w = 0;
        return;
    }

    uint32_t remaining = flat;
    *w = remaining % params->w;
    remaining /= params->w;
    *h = remaining % params->h;
    remaining /= params->h;
    *d = remaining % params->d;
    remaining /= params->d;
    *c = remaining;
}

NVK_DEVICE_INLINE void nvk_cudnn_softmax_execute(
    const nvk_cudnn_softmax_params *params)
{
    const uint32_t tid = (uint32_t)threadIdx.x;
    const uint32_t row = (uint32_t)blockIdx.x;
    const uint32_t spatial_count = params->d * params->h * params->w;
    const uint32_t row_count = params->mode == NVK_CUDNN_SOFTMAX_MODE_INSTANCE
                                   ? params->n
                                   : params->n * spatial_count;
    if (row >= row_count)
        return;

    const uint32_t reduce_count = params->mode == NVK_CUDNN_SOFTMAX_MODE_INSTANCE
                                      ? params->c * spatial_count
                                      : params->c;
    const bool forward = params->direction == NVK_CUDNN_SOFTMAX_FORWARD;
    const uint32_t instance = params->mode == NVK_CUDNN_SOFTMAX_MODE_INSTANCE
                                  ? row
                                  : 0;
    uint32_t row_n = instance;
    uint32_t row_d = 0;
    uint32_t row_h = 0;
    uint32_t row_w = 0;
    if (params->mode == NVK_CUDNN_SOFTMAX_MODE_CHANNEL)
        nvk_cudnn_softmax_row_coords(params, row, &row_n, &row_d,
                                     &row_h, &row_w);

    __shared__ float reduction[NVK_CUDNN_SOFTMAX_BLOCK_SIZE];

    float row_max = -__builtin_inff();
    if (forward) {
        float local_max = -__builtin_inff();
        for (uint64_t flat_index = tid; flat_index < reduce_count;
             flat_index += NVK_CUDNN_SOFTMAX_BLOCK_SIZE) {
            const uint32_t flat = (uint32_t)flat_index;
            uint32_t channel;
            uint32_t depth;
            uint32_t height;
            uint32_t width;
            nvk_cudnn_softmax_reduce_coords(params, flat, &channel,
                                            &depth, &height, &width);
            const uint64_t offset = nvk_cudnn_softmax_offset(
                row_n, channel, row_d + depth, row_h + height, row_w + width,
                params->x_stride_n, params->x_stride_c,
                params->x_stride_d, params->x_stride_h,
                params->x_stride_w);
            local_max = nvk_cudnn_softmax_max(
                local_max,
                nvk_gemm_load(params->x, offset, params->storage_type));
        }
        reduction[tid] = local_max;
        nvk_cudnn_softmax_barrier();
        for (uint32_t width = NVK_CUDNN_SOFTMAX_BLOCK_SIZE / 2;
             width != 0; width >>= 1) {
            if (tid < width)
                reduction[tid] = nvk_cudnn_softmax_max(
                    reduction[tid], reduction[tid + width]);
            nvk_cudnn_softmax_barrier();
        }
        row_max = reduction[0];
        /* All lanes must copy the max before scratch[0] is reused for the sum. */
        nvk_cudnn_softmax_barrier();
    }

    float local_sum = 0.0f;
    float correction = 0.0f;
    for (uint64_t flat_index = tid; flat_index < reduce_count;
         flat_index += NVK_CUDNN_SOFTMAX_BLOCK_SIZE) {
        const uint32_t flat = (uint32_t)flat_index;
        uint32_t channel;
        uint32_t depth;
        uint32_t height;
        uint32_t width;
        nvk_cudnn_softmax_reduce_coords(params, flat, &channel,
                                        &depth, &height, &width);
        float term;
        if (forward) {
            const uint64_t x_offset = nvk_cudnn_softmax_offset(
                row_n, channel, row_d + depth, row_h + height,
                row_w + width, params->x_stride_n,
                params->x_stride_c, params->x_stride_d,
                params->x_stride_h, params->x_stride_w);
            const float input =
                nvk_gemm_load(params->x, x_offset, params->storage_type);
            term = nvk_cudnn_softmax_exp(input - row_max);
        } else {
            const uint64_t y_offset = nvk_cudnn_softmax_offset(
                row_n, channel, row_d + depth, row_h + height,
                row_w + width, params->y_stride_n,
                params->y_stride_c, params->y_stride_d,
                params->y_stride_h, params->y_stride_w);
            const uint64_t dy_offset = nvk_cudnn_softmax_offset(
                row_n, channel, row_d + depth, row_h + height,
                row_w + width, params->dy_stride_n,
                params->dy_stride_c, params->dy_stride_d,
                params->dy_stride_h, params->dy_stride_w);
            const float y_value =
                nvk_gemm_load(params->y, y_offset, params->storage_type);
            const float dy_value =
                nvk_gemm_load(params->dy, dy_offset, params->storage_type);
            term = params->algorithm == NVK_CUDNN_SOFTMAX_LOG
                       ? dy_value
                       : y_value * dy_value;
        }

        const float adjusted = term - correction;
        const float next = local_sum + adjusted;
        correction = (next - local_sum) - adjusted;
        local_sum = next;
    }
    reduction[tid] = local_sum;
    nvk_cudnn_softmax_barrier();
    for (uint32_t width = NVK_CUDNN_SOFTMAX_BLOCK_SIZE / 2;
         width != 0; width >>= 1) {
        if (tid < width)
            reduction[tid] += reduction[tid + width];
        nvk_cudnn_softmax_barrier();
    }
    const float row_sum = reduction[0];
    const float log_row_sum = params->algorithm == NVK_CUDNN_SOFTMAX_LOG
                                  ? nvk_cudnn_softmax_log(row_sum)
                                  : 0.0f;

    for (uint64_t flat_index = tid; flat_index < reduce_count;
         flat_index += NVK_CUDNN_SOFTMAX_BLOCK_SIZE) {
        const uint32_t flat = (uint32_t)flat_index;
        uint32_t channel;
        uint32_t depth;
        uint32_t height;
        uint32_t width;
        nvk_cudnn_softmax_reduce_coords(params, flat, &channel,
                                        &depth, &height, &width);
        if (forward) {
            const uint64_t x_offset = nvk_cudnn_softmax_offset(
                row_n, channel, row_d + depth, row_h + height,
                row_w + width, params->x_stride_n,
                params->x_stride_c, params->x_stride_d,
                params->x_stride_h, params->x_stride_w);
            const uint64_t y_offset = nvk_cudnn_softmax_offset(
                row_n, channel, row_d + depth, row_h + height,
                row_w + width, params->y_stride_n,
                params->y_stride_c, params->y_stride_d,
                params->y_stride_h, params->y_stride_w);
            const float x_value =
                nvk_gemm_load(params->x, x_offset, params->storage_type);
            float result;
            if (params->algorithm == NVK_CUDNN_SOFTMAX_LOG) {
                result = (x_value - row_max) - log_row_sum;
            } else {
                result = nvk_cudnn_softmax_exp(x_value - row_max) / row_sum;
            }
            float value = params->alpha * result;
            if (params->beta != 0.0f)
                value = __builtin_fmaf(
                    params->beta,
                    nvk_gemm_load(params->y, y_offset, params->storage_type),
                    value);
            nvk_gemm_store(params->y, y_offset, params->storage_type, value);
        } else {
            const uint64_t y_offset = nvk_cudnn_softmax_offset(
                row_n, channel, row_d + depth, row_h + height,
                row_w + width, params->y_stride_n,
                params->y_stride_c, params->y_stride_d,
                params->y_stride_h, params->y_stride_w);
            const uint64_t dy_offset = nvk_cudnn_softmax_offset(
                row_n, channel, row_d + depth, row_h + height,
                row_w + width, params->dy_stride_n,
                params->dy_stride_c, params->dy_stride_d,
                params->dy_stride_h, params->dy_stride_w);
            const uint64_t dx_offset = nvk_cudnn_softmax_offset(
                row_n, channel, row_d + depth, row_h + height,
                row_w + width, params->dx_stride_n,
                params->dx_stride_c, params->dx_stride_d,
                params->dx_stride_h, params->dx_stride_w);
            const float y_value =
                nvk_gemm_load(params->y, y_offset, params->storage_type);
            const float dy_value =
                nvk_gemm_load(params->dy, dy_offset, params->storage_type);
            float result;
            if (params->algorithm == NVK_CUDNN_SOFTMAX_LOG) {
                result = dy_value - nvk_cudnn_softmax_exp(y_value) * row_sum;
            } else {
                result = y_value * (dy_value - row_sum);
            }
            float value = params->alpha * result;
            if (params->beta != 0.0f)
                value = __builtin_fmaf(
                    params->beta,
                    nvk_gemm_load(params->dx, dx_offset, params->storage_type),
                    value);
            nvk_gemm_store(params->dx, dx_offset, params->storage_type, value);
        }
    }
}

extern "C" __global__ void nvk_cudnn_softmax_v2(
    nvk_cudnn_softmax_params args)
{
    nvk_cudnn_softmax_execute(&args);
}
