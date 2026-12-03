#ifndef NVK_CUDNN_POOLING_F32_ABI_H
#define NVK_CUDNN_POOLING_F32_ABI_H

#include <stddef.h>
#include <stdint.h>

#define NVK_CUDNN_POOLING_BLOCK_SIZE 256u

enum nvk_cudnn_pooling_mode {
    NVK_CUDNN_POOLING_MAX = 0,
    NVK_CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING = 1,
    NVK_CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING = 2,
    NVK_CUDNN_POOLING_MAX_DETERMINISTIC = 3
};

enum nvk_cudnn_pooling_direction {
    NVK_CUDNN_POOLING_FORWARD = 0,
    NVK_CUDNN_POOLING_BACKWARD = 1
};

/* Private by-value ABI for rank-4 FP32 pooling. Strides are measured in
 * elements. Padding remains signed to support the documented negative-pad
 * descriptor form. */
typedef struct nvk_cudnn_pooling_params {
    uint64_t x;
    uint64_t y;
    uint64_t dy;
    uint64_t dx;

    uint32_t n;
    uint32_t c;
    uint32_t x_h;
    uint32_t x_w;
    uint32_t y_h;
    uint32_t y_w;

    uint32_t x_strides[4];
    uint32_t y_strides[4];
    uint32_t dy_strides[4];
    uint32_t dx_strides[4];

    int32_t window_h;
    int32_t window_w;
    int32_t pad_h;
    int32_t pad_w;
    int32_t stride_h;
    int32_t stride_w;

    uint32_t mode;
    uint32_t direction;
    uint32_t nan_propagation;
    uint32_t reserved;

    float alpha;
    float beta;
} nvk_cudnn_pooling_params;

#if defined(__cplusplus)
#define NVK_CUDNN_POOLING_STATIC_ASSERT(condition, message) \
    static_assert((condition), message)
static_assert(sizeof(nvk_cudnn_pooling_params) == 168,
              "cuDNN pooling parameter ABI size");
static_assert(alignof(nvk_cudnn_pooling_params) == 8,
              "cuDNN pooling parameter ABI alignment");
#else
#define NVK_CUDNN_POOLING_STATIC_ASSERT(condition, message) \
    _Static_assert((condition), message)
_Static_assert(sizeof(nvk_cudnn_pooling_params) == 168,
               "cuDNN pooling parameter ABI size");
_Static_assert(_Alignof(nvk_cudnn_pooling_params) == 8,
               "cuDNN pooling parameter ABI alignment");
#endif

NVK_CUDNN_POOLING_STATIC_ASSERT(offsetof(nvk_cudnn_pooling_params, n) == 32,
                                "cuDNN pooling parameter ABI offsets");
NVK_CUDNN_POOLING_STATIC_ASSERT(offsetof(nvk_cudnn_pooling_params, x_strides) == 56,
                                "cuDNN pooling parameter ABI offsets");
NVK_CUDNN_POOLING_STATIC_ASSERT(offsetof(nvk_cudnn_pooling_params, y_strides) == 72,
                                "cuDNN pooling parameter ABI offsets");
NVK_CUDNN_POOLING_STATIC_ASSERT(offsetof(nvk_cudnn_pooling_params, dy_strides) == 88,
                                "cuDNN pooling parameter ABI offsets");
NVK_CUDNN_POOLING_STATIC_ASSERT(offsetof(nvk_cudnn_pooling_params, dx_strides) == 104,
                                "cuDNN pooling parameter ABI offsets");
NVK_CUDNN_POOLING_STATIC_ASSERT(offsetof(nvk_cudnn_pooling_params, window_h) == 120,
                                "cuDNN pooling parameter ABI offsets");
NVK_CUDNN_POOLING_STATIC_ASSERT(offsetof(nvk_cudnn_pooling_params, mode) == 144,
                                "cuDNN pooling parameter ABI offsets");
NVK_CUDNN_POOLING_STATIC_ASSERT(offsetof(nvk_cudnn_pooling_params, alpha) == 160,
                                "cuDNN pooling parameter ABI offsets");

/* Backend resampling uses the same geometry with an optional index tensor
 * containing window-relative positions. Width is zero when indices are absent. */
typedef struct nvk_cudnn_resample_params {
    nvk_cudnn_pooling_params pooling;
    uint64_t indices;
    uint32_t index_strides[4];
    uint32_t index_width;
    uint32_t reserved;
} nvk_cudnn_resample_params;

NVK_CUDNN_POOLING_STATIC_ASSERT(sizeof(nvk_cudnn_resample_params) == 200,
                                "cuDNN resample parameter ABI size");
NVK_CUDNN_POOLING_STATIC_ASSERT(offsetof(nvk_cudnn_resample_params, indices) == 168,
                                "cuDNN resample index pointer offset");

typedef struct nvk_cudnn_pooling_depth {
    uint32_t input;
    uint32_t output;
    uint32_t x_stride;
    uint32_t y_stride;
    uint32_t dy_stride;
    uint32_t dx_stride;
    uint32_t index_stride;
    int32_t window;
    int32_t pad;
    int32_t stride;
} nvk_cudnn_pooling_depth;

typedef struct nvk_cudnn_resample3d_params {
    nvk_cudnn_resample_params resample;
    nvk_cudnn_pooling_depth depth;
} nvk_cudnn_resample3d_params;

NVK_CUDNN_POOLING_STATIC_ASSERT(sizeof(nvk_cudnn_resample3d_params) == 240,
                                "cuDNN volumetric resample parameter ABI size");
NVK_CUDNN_POOLING_STATIC_ASSERT(offsetof(nvk_cudnn_resample3d_params, depth) == 200,
                                "cuDNN volumetric resample depth parameter offset");

#undef NVK_CUDNN_POOLING_STATIC_ASSERT

#endif
