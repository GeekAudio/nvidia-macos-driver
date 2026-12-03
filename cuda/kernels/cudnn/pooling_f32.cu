#include "pooling_f32_abi.h"

#include "../cublaslt/gemm_device_helpers.h"

NVK_DEVICE_INLINE uint64_t
pooling_offset(uint32_t n, uint32_t c, uint32_t h, uint32_t w,
               const uint32_t strides[4])
{
    return (uint64_t)n * strides[0] + (uint64_t)c * strides[1] +
           (uint64_t)h * strides[2] + (uint64_t)w * strides[3];
}

NVK_DEVICE_INLINE int64_t
pooling_floor_div(int64_t numerator, int64_t denominator)
{
    int64_t quotient = numerator / denominator;
    const int64_t remainder = numerator % denominator;
    if (remainder < 0)
        --quotient;
    return quotient;
}

NVK_DEVICE_INLINE float
pooling_max_window(const nvk_cudnn_pooling_params *params,
                   uint32_t storage_type,
                   uint32_t n, uint32_t c, uint32_t oh, uint32_t ow,
                   int32_t *winner_h, int32_t *winner_w)
{
    const int64_t start_h = (int64_t)oh * params->stride_h - params->pad_h;
    const int64_t start_w = (int64_t)ow * params->stride_w - params->pad_w;
    float maximum = -__builtin_inff();
    int found_value = 0;
    int found_nan = 0;
    *winner_h = -1;
    *winner_w = -1;

    for (int32_t kh = 0; kh < params->window_h; ++kh) {
        const int64_t ih = start_h + kh;
        if (ih < 0 || ih >= params->x_h)
            continue;
        for (int32_t kw = 0; kw < params->window_w; ++kw) {
            const int64_t iw = start_w + kw;
            if (iw < 0 || iw >= params->x_w)
                continue;

            const uint64_t x_offset = pooling_offset(
                n, c, (uint32_t)ih, (uint32_t)iw, params->x_strides);
            const float value = nvk_gemm_load(params->x, x_offset, storage_type);
            if (value != value) {
                if (params->nan_propagation && !found_nan) {
                    maximum = value;
                    *winner_h = (int32_t)ih;
                    *winner_w = (int32_t)iw;
                    found_nan = 1;
                }
                continue;
            }

            if (found_nan)
                continue;
            if (!found_value || value > maximum) {
                maximum = value;
                *winner_h = (int32_t)ih;
                *winner_w = (int32_t)iw;
                found_value = 1;
            }
        }
    }

    return maximum;
}

NVK_DEVICE_INLINE uint64_t
pooling_valid_count(const nvk_cudnn_pooling_params *params,
                    uint32_t oh, uint32_t ow)
{
    const int64_t start_h = (int64_t)oh * params->stride_h - params->pad_h;
    const int64_t start_w = (int64_t)ow * params->stride_w - params->pad_w;
    int64_t valid_h0 = start_h < 0 ? 0 : start_h;
    int64_t valid_w0 = start_w < 0 ? 0 : start_w;
    int64_t valid_h1 = start_h + params->window_h;
    int64_t valid_w1 = start_w + params->window_w;
    if (valid_h1 > params->x_h)
        valid_h1 = params->x_h;
    if (valid_w1 > params->x_w)
        valid_w1 = params->x_w;
    if (valid_h1 <= valid_h0 || valid_w1 <= valid_w0)
        return 0;
    return (uint64_t)(valid_h1 - valid_h0) *
           (uint64_t)(valid_w1 - valid_w0);
}

NVK_DEVICE_INLINE void
pooling_execute(const nvk_cudnn_pooling_params *params,
                uint64_t indices, const uint32_t index_strides[4],
                uint32_t index_width, uint32_t storage_type)
{
    const uint64_t linear_index = (uint64_t)blockIdx.x * blockDim.x +
                                  threadIdx.x;
    const int is_forward = params->direction == NVK_CUDNN_POOLING_FORWARD;
    const uint32_t spatial_h = is_forward ? params->y_h : params->x_h;
    const uint32_t spatial_w = is_forward ? params->y_w : params->x_w;
    const uint64_t plane = (uint64_t)spatial_h * spatial_w;
    const uint64_t count = (uint64_t)params->n * params->c * plane;
    if (linear_index >= count || plane == 0 || spatial_w == 0)
        return;

    const uint32_t w = (uint32_t)(linear_index % spatial_w);
    const uint64_t channel_index = linear_index / plane;
    const uint32_t c = (uint32_t)(channel_index % params->c);
    const uint32_t n = (uint32_t)(channel_index / params->c);

    if (is_forward) {
        const uint32_t h = (uint32_t)((linear_index / spatial_w) % spatial_h);
        const uint64_t y_offset = pooling_offset(
            n, c, h, w, params->y_strides);
        float pooled;

        if (params->mode == NVK_CUDNN_POOLING_MAX ||
            params->mode == NVK_CUDNN_POOLING_MAX_DETERMINISTIC) {
            int32_t winner_h;
            int32_t winner_w;
            pooled = pooling_max_window(params, storage_type, n, c, h, w,
                                        &winner_h, &winner_w);
            if (index_width) {
                const int64_t kh = winner_h - ((int64_t)h * params->stride_h - params->pad_h);
                const int64_t kw = winner_w - ((int64_t)w * params->stride_w - params->pad_w);
                const int64_t winner = winner_h < 0 ? -1 : kh * params->window_w + kw;
                const uint64_t offset = pooling_offset(n, c, h, w, index_strides);
                if (index_width == 1)
                    ((int8_t *)(uintptr_t)indices)[offset] = (int8_t)winner;
                else if (index_width == 4)
                    ((int32_t *)(uintptr_t)indices)[offset] = (int32_t)winner;
                else
                    ((int64_t *)(uintptr_t)indices)[offset] = winner;
            }
        } else {
            const int64_t start_h = (int64_t)h * params->stride_h -
                                    params->pad_h;
            const int64_t start_w = (int64_t)w * params->stride_w -
                                    params->pad_w;
            float sum = 0.0f;
            for (int32_t kh = 0; kh < params->window_h; ++kh) {
                const int64_t ih = start_h + kh;
                if (ih < 0 || ih >= params->x_h)
                    continue;
                for (int32_t kw = 0; kw < params->window_w; ++kw) {
                    const int64_t iw = start_w + kw;
                    if (iw < 0 || iw >= params->x_w)
                        continue;
                    const uint64_t x_offset = pooling_offset(
                        n, c, (uint32_t)ih, (uint32_t)iw,
                        params->x_strides);
                    sum += nvk_gemm_load(params->x, x_offset, storage_type);
                }
            }

            const uint64_t divisor =
                params->mode == NVK_CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING
                    ? (uint64_t)(uint32_t)params->window_h *
                          (uint32_t)params->window_w
                    : pooling_valid_count(params, h, w);
            pooled = sum / (float)divisor;
        }

        const float old_y = params->beta == 0.0f ? 0.0f
            : params->beta * nvk_gemm_load(params->y, y_offset, storage_type);
        nvk_gemm_store(params->y, y_offset, storage_type, params->alpha * pooled + old_y);
        return;
    }

    const uint32_t h = (uint32_t)((linear_index / spatial_w) % spatial_h);
    const uint64_t dx_offset = pooling_offset(
        n, c, h, w, params->dx_strides);
    float gradient = 0.0f;

    const int64_t first_h = pooling_floor_div(
        (int64_t)h + params->pad_h - params->window_h,
        params->stride_h) + 1;
    const int64_t last_h = pooling_floor_div(
        (int64_t)h + params->pad_h, params->stride_h);
    const int64_t first_w = pooling_floor_div(
        (int64_t)w + params->pad_w - params->window_w,
        params->stride_w) + 1;
    const int64_t last_w = pooling_floor_div(
        (int64_t)w + params->pad_w, params->stride_w);
    const int64_t oh_begin = first_h < 0 ? 0 : first_h;
    const int64_t ow_begin = first_w < 0 ? 0 : first_w;
    const int64_t oh_end = last_h >= params->y_h
                               ? (int64_t)params->y_h - 1 : last_h;
    const int64_t ow_end = last_w >= params->y_w
                               ? (int64_t)params->y_w - 1 : last_w;

    if (oh_begin <= oh_end && ow_begin <= ow_end) {
        if (params->mode == NVK_CUDNN_POOLING_MAX ||
            params->mode == NVK_CUDNN_POOLING_MAX_DETERMINISTIC) {
            for (int64_t oh = oh_begin; oh <= oh_end; ++oh) {
                for (int64_t ow = ow_begin; ow <= ow_end; ++ow) {
                    bool selected;
                    if (index_width) {
                        const uint64_t index_offset = pooling_offset(
                            n, c, (uint32_t)oh, (uint32_t)ow, index_strides);
                        int64_t winner;
                        if (index_width == 1)
                            winner = ((const int8_t *)(uintptr_t)indices)[index_offset];
                        else if (index_width == 4)
                            winner = ((const int32_t *)(uintptr_t)indices)[index_offset];
                        else
                            winner = ((const int64_t *)(uintptr_t)indices)[index_offset];
                        const int64_t kh = (int64_t)h + params->pad_h - oh * params->stride_h;
                        const int64_t kw = (int64_t)w + params->pad_w - ow * params->stride_w;
                        selected = winner == kh * params->window_w + kw;
                    } else {
                        int32_t winner_h;
                        int32_t winner_w;
                        (void)pooling_max_window(params, storage_type, n, c,
                                                 (uint32_t)oh, (uint32_t)ow,
                                                 &winner_h, &winner_w);
                        selected = winner_h == (int32_t)h && winner_w == (int32_t)w;
                    }
                    if (selected) {
                        const uint64_t dy_offset = pooling_offset(
                            n, c, (uint32_t)oh, (uint32_t)ow,
                            params->dy_strides);
                        gradient += nvk_gemm_load(params->dy, dy_offset, storage_type);
                    }
                }
            }
        } else {
            for (int64_t oh = oh_begin; oh <= oh_end; ++oh) {
                for (int64_t ow = ow_begin; ow <= ow_end; ++ow) {
                    uint64_t divisor = pooling_valid_count(
                        params, (uint32_t)oh, (uint32_t)ow);
                    if (params->mode ==
                        NVK_CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING) {
                        divisor = (uint64_t)(uint32_t)params->window_h *
                                  (uint32_t)params->window_w;
                    }
                    const uint64_t dy_offset = pooling_offset(
                        n, c, (uint32_t)oh, (uint32_t)ow,
                        params->dy_strides);
                    gradient += nvk_gemm_load(params->dy, dy_offset, storage_type) / (float)divisor;
                }
            }
        }
    }

    const float old_dx = params->beta == 0.0f ? 0.0f
        : params->beta * nvk_gemm_load(params->dx, dx_offset, storage_type);
    nvk_gemm_store(params->dx, dx_offset, storage_type, params->alpha * gradient + old_dx);
}


#if defined(NVK_CUDNN_RESAMPLE)
extern "C" __global__ void
nvk_cudnn_resample_f32(nvk_cudnn_resample_params args)
{
    pooling_execute(&args.pooling, args.indices, args.index_strides,
                    args.index_width, NVK_GEMM_TYPE_F32);
}

extern "C" __global__ void
nvk_cudnn_resample_f16(nvk_cudnn_resample_params args)
{
    pooling_execute(&args.pooling, args.indices, args.index_strides,
                    args.index_width, NVK_GEMM_TYPE_F16);
}

extern "C" __global__ void
nvk_cudnn_resample_bf16(nvk_cudnn_resample_params args)
{
    pooling_execute(&args.pooling, args.indices, args.index_strides,
                    args.index_width, NVK_GEMM_TYPE_BF16);
}
#else
extern "C" __global__ void
nvk_cudnn_pooling_f32(nvk_cudnn_pooling_params args)
{
    pooling_execute(&args, 0, nullptr, 0, NVK_GEMM_TYPE_F32);
}
#endif
