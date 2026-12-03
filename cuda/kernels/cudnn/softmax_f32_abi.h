#ifndef NVK_CUDNN_SOFTMAX_F32_ABI_H
#define NVK_CUDNN_SOFTMAX_F32_ABI_H

#include <stddef.h>
#include <stdint.h>

#define NVK_CUDNN_SOFTMAX_BLOCK_SIZE 256u

enum nvk_cudnn_softmax_mode {
    NVK_CUDNN_SOFTMAX_MODE_INSTANCE = 0,
    NVK_CUDNN_SOFTMAX_MODE_CHANNEL = 1
};

enum nvk_cudnn_softmax_algorithm {
    NVK_CUDNN_SOFTMAX_FAST = 0,
    NVK_CUDNN_SOFTMAX_ACCURATE = 1,
    NVK_CUDNN_SOFTMAX_LOG = 2
};

enum nvk_cudnn_softmax_direction {
    NVK_CUDNN_SOFTMAX_FORWARD = 0,
    NVK_CUDNN_SOFTMAX_BACKWARD = 1
};

/*
 * Device ABI for one-stream softmax. Strides are measured in elements.
 * Rank 4 uses d=1; rank 5 carries N,C,D,H,W. Host validation checks shapes,
 * stride spans, aliases, and that every launched row fits the device grid.
 */
typedef struct nvk_cudnn_softmax_params {
    uint64_t x;
    uint64_t y;
    uint64_t dy;
    uint64_t dx;

    uint32_t n;
    uint32_t c;
    uint32_t d;
    uint32_t h;
    uint32_t w;

    uint32_t rank;
    uint32_t mode;
    uint32_t algorithm;
    uint32_t direction;
    uint32_t storage_type;

    uint32_t x_stride_n;
    uint32_t x_stride_c;
    uint32_t x_stride_d;
    uint32_t x_stride_h;
    uint32_t x_stride_w;

    uint32_t y_stride_n;
    uint32_t y_stride_c;
    uint32_t y_stride_d;
    uint32_t y_stride_h;
    uint32_t y_stride_w;

    uint32_t dy_stride_n;
    uint32_t dy_stride_c;
    uint32_t dy_stride_d;
    uint32_t dy_stride_h;
    uint32_t dy_stride_w;

    uint32_t dx_stride_n;
    uint32_t dx_stride_c;
    uint32_t dx_stride_d;
    uint32_t dx_stride_h;
    uint32_t dx_stride_w;

    float alpha;
    float beta;
} nvk_cudnn_softmax_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cudnn_softmax_params) == 160,
              "cuDNN softmax parameter ABI size");
static_assert(offsetof(nvk_cudnn_softmax_params, n) == 32,
              "cuDNN softmax parameter ABI offsets");
static_assert(offsetof(nvk_cudnn_softmax_params, mode) == 56,
              "cuDNN softmax parameter ABI offsets");
static_assert(offsetof(nvk_cudnn_softmax_params, storage_type) == 68,
              "cuDNN softmax parameter ABI offsets");
static_assert(offsetof(nvk_cudnn_softmax_params, x_stride_n) == 72,
              "cuDNN softmax parameter ABI offsets");
static_assert(offsetof(nvk_cudnn_softmax_params, y_stride_n) == 92,
              "cuDNN softmax parameter ABI offsets");
static_assert(offsetof(nvk_cudnn_softmax_params, dy_stride_n) == 112,
              "cuDNN softmax parameter ABI offsets");
static_assert(offsetof(nvk_cudnn_softmax_params, dx_stride_n) == 132,
              "cuDNN softmax parameter ABI offsets");
static_assert(offsetof(nvk_cudnn_softmax_params, alpha) == 152,
              "cuDNN softmax parameter ABI offsets");
#else
_Static_assert(sizeof(nvk_cudnn_softmax_params) == 160,
               "cuDNN softmax parameter ABI size");
_Static_assert(offsetof(nvk_cudnn_softmax_params, n) == 32,
               "cuDNN softmax parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_softmax_params, mode) == 56,
               "cuDNN softmax parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_softmax_params, storage_type) == 68,
               "cuDNN softmax parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_softmax_params, x_stride_n) == 72,
               "cuDNN softmax parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_softmax_params, y_stride_n) == 92,
               "cuDNN softmax parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_softmax_params, dy_stride_n) == 112,
               "cuDNN softmax parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_softmax_params, dx_stride_n) == 132,
               "cuDNN softmax parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_softmax_params, alpha) == 152,
               "cuDNN softmax parameter ABI offsets");
#endif

#endif
