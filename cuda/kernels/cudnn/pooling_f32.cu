#include "pooling_f32_abi.h"
#include "../cublaslt/gemm_device_helpers.h"

struct SpatialPoint {
    int64_t d, h, w;
};

struct SpatialRange {
    int64_t first, last;
};

NVK_DEVICE_INLINE uint64_t
pooling_offset(uint32_t n, uint32_t c, SpatialPoint point,
               const uint32_t strides[4], uint32_t depth_stride)
{
    return (uint64_t)n * strides[0] + (uint64_t)c * strides[1] +
           (uint64_t)point.h * strides[2] + (uint64_t)point.w * strides[3] +
           (uint64_t)point.d * depth_stride;
}

NVK_DEVICE_INLINE int64_t pooling_floor_div(int64_t numerator, int64_t denominator)
{
    int64_t quotient = numerator / denominator;
    if (numerator % denominator < 0)
        --quotient;
    return quotient;
}

NVK_DEVICE_INLINE SpatialRange intersect_window(int64_t start, int32_t window,
                                                uint32_t extent)
{
    int64_t end = start + window;
    return {start < 0 ? 0 : start, end < extent ? end : (int64_t)extent};
}

NVK_DEVICE_INLINE SpatialRange enclosing_windows(int64_t input, int32_t window,
                                                 int32_t padding, int32_t stride,
                                                 uint32_t output_extent)
{
    const int64_t first = pooling_floor_div(input + padding - window, stride) + 1;
    const int64_t last = pooling_floor_div(input + padding, stride) + 1;
    return {first < 0 ? 0 : first, last < output_extent ? last : (int64_t)output_extent};
}

NVK_DEVICE_INLINE SpatialPoint window_origin(const nvk_cudnn_pooling_params *params,
                                             const nvk_cudnn_pooling_depth *depth,
                                             SpatialPoint output)
{
    return {output.d * depth->stride - depth->pad,
            output.h * params->stride_h - params->pad_h,
            output.w * params->stride_w - params->pad_w};
}

NVK_DEVICE_INLINE int64_t window_index(const nvk_cudnn_pooling_params *params,
                                       SpatialPoint origin, SpatialPoint input)
{
    return ((input.d - origin.d) * params->window_h + input.h - origin.h) *
               params->window_w + input.w - origin.w;
}

NVK_DEVICE_INLINE float pooling_max_window(const nvk_cudnn_pooling_params *params,
                                            const nvk_cudnn_pooling_depth *depth,
                                            uint32_t storage_type, uint32_t n, uint32_t c,
                                            SpatialPoint origin, int64_t *winner)
{
    const SpatialRange zs = intersect_window(origin.d, depth->window, depth->input);
    const SpatialRange ys = intersect_window(origin.h, params->window_h, params->x_h);
    const SpatialRange xs = intersect_window(origin.w, params->window_w, params->x_w);
    float maximum = -__builtin_inff();
    *winner = -1;

    for (int64_t d = zs.first; d < zs.last; ++d)
        for (int64_t h = ys.first; h < ys.last; ++h)
            for (int64_t w = xs.first; w < xs.last; ++w) {
                const SpatialPoint point{d, h, w};
                const uint64_t offset = pooling_offset(n, c, point, params->x_strides, depth->x_stride);
                const float value = nvk_gemm_load(params->x, offset, storage_type);
                if (value != value) {
                    if (params->nan_propagation) {
                        *winner = window_index(params, origin, point);
                        return value;
                    }
                    continue;
                }
                if (*winner < 0 || value > maximum) {
                    maximum = value;
                    *winner = window_index(params, origin, point);
                }
            }
    return maximum;
}

NVK_DEVICE_INLINE uint64_t pooling_valid_count(const nvk_cudnn_pooling_params *params,
                                                const nvk_cudnn_pooling_depth *depth,
                                                SpatialPoint origin)
{
    const SpatialRange zs = intersect_window(origin.d, depth->window, depth->input);
    const SpatialRange ys = intersect_window(origin.h, params->window_h, params->x_h);
    const SpatialRange xs = intersect_window(origin.w, params->window_w, params->x_w);
    if (zs.last <= zs.first || ys.last <= ys.first || xs.last <= xs.first)
        return 0;
    return (uint64_t)(zs.last - zs.first) * (uint64_t)(ys.last - ys.first) *
           (uint64_t)(xs.last - xs.first);
}

NVK_DEVICE_INLINE float pooling_sum_window(const nvk_cudnn_pooling_params *params,
                                            const nvk_cudnn_pooling_depth *depth,
                                            uint32_t storage_type, uint32_t n, uint32_t c,
                                            SpatialPoint origin)
{
    const SpatialRange zs = intersect_window(origin.d, depth->window, depth->input);
    const SpatialRange ys = intersect_window(origin.h, params->window_h, params->x_h);
    const SpatialRange xs = intersect_window(origin.w, params->window_w, params->x_w);
    float sum = 0.0f;
    for (int64_t d = zs.first; d < zs.last; ++d)
        for (int64_t h = ys.first; h < ys.last; ++h)
            for (int64_t w = xs.first; w < xs.last; ++w) {
                const uint64_t offset = pooling_offset(
                    n, c, {d, h, w}, params->x_strides, depth->x_stride);
                sum += nvk_gemm_load(params->x, offset, storage_type);
            }
    return sum;
}

NVK_DEVICE_INLINE void
pooling_execute(const nvk_cudnn_pooling_params *params,
                uint64_t indices, const uint32_t index_strides[4],
                uint32_t index_width, uint32_t storage_type,
                const nvk_cudnn_pooling_depth *depth)
{
    const uint64_t linear_index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const bool forward = params->direction == NVK_CUDNN_POOLING_FORWARD;
    const uint32_t spatial_d = forward ? depth->output : depth->input;
    const uint32_t spatial_h = forward ? params->y_h : params->x_h;
    const uint32_t spatial_w = forward ? params->y_w : params->x_w;
    const uint64_t plane = (uint64_t)spatial_h * spatial_w;
    const uint64_t volume = spatial_d * plane;
    const uint64_t count = (uint64_t)params->n * params->c * volume;
    if (linear_index >= count)
        return;

    const uint64_t channel_index = linear_index / volume;
    const uint32_t c = (uint32_t)(channel_index % params->c);
    const uint32_t n = (uint32_t)(channel_index / params->c);
    const SpatialPoint point{(int64_t)((linear_index / plane) % spatial_d),
                             (int64_t)((linear_index / spatial_w) % spatial_h),
                             (int64_t)(linear_index % spatial_w)};
    const bool max_mode = params->mode == NVK_CUDNN_POOLING_MAX ||
                          params->mode == NVK_CUDNN_POOLING_MAX_DETERMINISTIC;
    const bool include_padding = params->mode == NVK_CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING;
    const uint64_t window_count = (uint64_t)depth->window * (uint32_t)params->window_h *
                                  (uint32_t)params->window_w;
    if (forward) {
        const SpatialPoint origin = window_origin(params, depth, point);
        const uint64_t offset = pooling_offset(n, c, point, params->y_strides, depth->y_stride);
        float pooled;
        if (max_mode) {
            int64_t winner;
            pooled = pooling_max_window(params, depth, storage_type, n, c, origin, &winner);
            if (index_width) {
                const uint64_t index_offset = pooling_offset(n, c, point, index_strides, depth->index_stride);
                if (index_width == 1)
                    ((int8_t *)(uintptr_t)indices)[index_offset] = (int8_t)winner;
                else if (index_width == 4)
                    ((int32_t *)(uintptr_t)indices)[index_offset] = (int32_t)winner;
                else
                    ((int64_t *)(uintptr_t)indices)[index_offset] = winner;
            }
        } else {
            const uint64_t divisor = include_padding ? window_count : pooling_valid_count(params, depth, origin);
            pooled = pooling_sum_window(params, depth, storage_type, n, c, origin) / (float)divisor;
        }
        const float old_value = params->beta == 0.0f ? 0.0f
            : params->beta * nvk_gemm_load(params->y, offset, storage_type);
        nvk_gemm_store(params->y, offset, storage_type, params->alpha * pooled + old_value);
        return;
    }

    const SpatialRange zs = enclosing_windows(point.d, depth->window, depth->pad, depth->stride, depth->output);
    const SpatialRange ys = enclosing_windows(point.h, params->window_h, params->pad_h, params->stride_h, params->y_h);
    const SpatialRange xs = enclosing_windows(point.w, params->window_w, params->pad_w, params->stride_w, params->y_w);
    float gradient = 0.0f;
    for (int64_t d = zs.first; d < zs.last; ++d)
        for (int64_t h = ys.first; h < ys.last; ++h)
            for (int64_t w = xs.first; w < xs.last; ++w) {
                const SpatialPoint output{d, h, w};
                const SpatialPoint origin = window_origin(params, depth, output);
                const uint64_t dy_offset = pooling_offset(n, c, output, params->dy_strides, depth->dy_stride);
                if (max_mode) {
                    int64_t winner;
                    if (index_width) {
                        const uint64_t index_offset = pooling_offset(
                            n, c, output, index_strides, depth->index_stride);
                        if (index_width == 1)
                            winner = ((const int8_t *)(uintptr_t)indices)[index_offset];
                        else if (index_width == 4)
                            winner = ((const int32_t *)(uintptr_t)indices)[index_offset];
                        else
                            winner = ((const int64_t *)(uintptr_t)indices)[index_offset];
                    } else {
                        (void)pooling_max_window(params, depth, storage_type, n, c, origin, &winner);
                    }
                    if (winner == window_index(params, origin, point))
                        gradient += nvk_gemm_load(params->dy, dy_offset, storage_type);
                } else {
                    const uint64_t count = include_padding ? window_count : pooling_valid_count(params, depth, origin);
                    gradient += nvk_gemm_load(params->dy, dy_offset, storage_type) / (float)count;
                }
            }
    const uint64_t offset = pooling_offset(n, c, point, params->dx_strides, depth->dx_stride);
    const float old_value = params->beta == 0.0f ? 0.0f
        : params->beta * nvk_gemm_load(params->dx, offset, storage_type);
    nvk_gemm_store(params->dx, offset, storage_type, params->alpha * gradient + old_value);
}

#if defined(NVK_CUDNN_RESAMPLE_3D)
#define NVK_RESAMPLE_ENTRY(name, type) \
    extern "C" __global__ void name(nvk_cudnn_resample3d_params args) { \
        pooling_execute(&args.resample.pooling, args.resample.indices, \
                        args.resample.index_strides, args.resample.index_width, type, &args.depth); \
    }
NVK_RESAMPLE_ENTRY(nvk_cudnn_resample3d_f32, NVK_GEMM_TYPE_F32)
NVK_RESAMPLE_ENTRY(nvk_cudnn_resample3d_f16, NVK_GEMM_TYPE_F16)
NVK_RESAMPLE_ENTRY(nvk_cudnn_resample3d_bf16, NVK_GEMM_TYPE_BF16)
#elif defined(NVK_CUDNN_RESAMPLE)
#define NVK_RESAMPLE_ENTRY(name, type) \
    extern "C" __global__ void name(nvk_cudnn_resample_params args) { \
        const nvk_cudnn_pooling_depth depth{1, 1, 0, 0, 0, 0, 0, 1, 0, 1}; \
        pooling_execute(&args.pooling, args.indices, args.index_strides, args.index_width, type, &depth); \
    }
NVK_RESAMPLE_ENTRY(nvk_cudnn_resample_f32, NVK_GEMM_TYPE_F32)
NVK_RESAMPLE_ENTRY(nvk_cudnn_resample_f16, NVK_GEMM_TYPE_F16)
NVK_RESAMPLE_ENTRY(nvk_cudnn_resample_bf16, NVK_GEMM_TYPE_BF16)
#else
extern "C" __global__ void
nvk_cudnn_pooling_f32(nvk_cudnn_pooling_params args)
{
    const nvk_cudnn_pooling_depth depth{1, 1, 0, 0, 0, 0, 0, 1, 0, 1};
    pooling_execute(&args, 0, nullptr, 0, NVK_GEMM_TYPE_F32, &depth);
}
#endif
