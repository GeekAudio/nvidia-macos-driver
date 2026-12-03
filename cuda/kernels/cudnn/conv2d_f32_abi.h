#ifndef NVK_CUDNN_CONV2D_F32_ABI_H
#define NVK_CUDNN_CONV2D_F32_ABI_H

#include <stddef.h>
#include <stdint.h>

typedef struct nvk_cudnn_conv2d_params {
    uint64_t x;
    uint64_t w;
    uint64_t y;
    int32_t n;
    int32_t c;
    int32_t h;
    int32_t width;
    int32_t k;
    int32_t r;
    int32_t s;
    int32_t out_h;
    int32_t out_w;
    int32_t stride_h;
    int32_t stride_w;
    int32_t pad_h;
    int32_t pad_w;
    int32_t dilation_h;
    int32_t dilation_w;
    int32_t groups;
    int32_t mode;
    float alpha;
    float beta;
} nvk_cudnn_conv2d_params;

typedef struct nvk_cudnn_conv2d_strided_params {
    nvk_cudnn_conv2d_params base;
    uint32_t x_strides[4];
    uint32_t w_strides[4];
    uint32_t y_strides[4];
} nvk_cudnn_conv2d_strided_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cudnn_conv2d_params) == 104, "cuDNN conv parameter ABI size");
static_assert(sizeof(nvk_cudnn_conv2d_strided_params) == 152, "cuDNN strided conv parameter ABI size");
static_assert(offsetof(nvk_cudnn_conv2d_strided_params, x_strides) == 104, "cuDNN strided conv parameter ABI offsets");
static_assert(offsetof(nvk_cudnn_conv2d_params, n) == 24, "cuDNN conv parameter ABI offsets");
static_assert(offsetof(nvk_cudnn_conv2d_params, mode) == 88, "cuDNN conv parameter ABI offsets");
static_assert(offsetof(nvk_cudnn_conv2d_params, alpha) == 92, "cuDNN conv parameter ABI offsets");
static_assert(offsetof(nvk_cudnn_conv2d_params, beta) == 96, "cuDNN conv parameter ABI offsets");
#else
_Static_assert(sizeof(nvk_cudnn_conv2d_params) == 104, "cuDNN conv parameter ABI size");
_Static_assert(sizeof(nvk_cudnn_conv2d_strided_params) == 152, "cuDNN strided conv parameter ABI size");
_Static_assert(offsetof(nvk_cudnn_conv2d_strided_params, x_strides) == 104, "cuDNN strided conv parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_conv2d_params, n) == 24, "cuDNN conv parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_conv2d_params, mode) == 88, "cuDNN conv parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_conv2d_params, alpha) == 92, "cuDNN conv parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_conv2d_params, beta) == 96, "cuDNN conv parameter ABI offsets");
#endif

#endif
