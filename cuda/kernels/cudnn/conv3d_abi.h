#ifndef NVK_CUDNN_CONV3D_ABI_H
#define NVK_CUDNN_CONV3D_ABI_H

#include <stddef.h>
#include <stdint.h>

typedef struct nvk_cudnn_conv3d_tensor {
    uint64_t address;
    uint32_t dimensions[5];
    uint32_t strides[5];
} nvk_cudnn_conv3d_tensor;

typedef enum nvk_cudnn_convolution_direction {
    NVK_CUDNN_CONV_FORWARD,
    NVK_CUDNN_CONV_INPUT_GRADIENT,
    NVK_CUDNN_CONV_FILTER_GRADIENT
} nvk_cudnn_convolution_direction;

typedef struct nvk_cudnn_conv3d_params {
    nvk_cudnn_conv3d_tensor x, w, y;
    int32_t padding[3], stride[3], dilation[3];
    uint32_t groups, flip;
    float alpha, beta;
} nvk_cudnn_conv3d_params;

#ifdef __cplusplus
static_assert(sizeof(nvk_cudnn_conv3d_params) == 200, "cuDNN 3D convolution ABI size");
static_assert(offsetof(nvk_cudnn_conv3d_params, padding) == 144, "cuDNN 3D convolution ABI layout");
#else
_Static_assert(sizeof(nvk_cudnn_conv3d_params) == 200, "cuDNN 3D convolution ABI size");
_Static_assert(offsetof(nvk_cudnn_conv3d_params, padding) == 144, "cuDNN 3D convolution ABI layout");
#endif

#endif
