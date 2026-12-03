#ifndef NVK_CUDNN_CONV_BIAS_ABI_H
#define NVK_CUDNN_CONV_BIAS_ABI_H

#include <stddef.h>
#include <stdint.h>

#define NVK_CUDNN_CONV_BIAS_BLOCK_SIZE 128u

typedef struct nvk_cudnn_conv_bias_params {
    uint64_t dy, db;
    uint32_t dy_strides[5], db_channel_stride;
    uint32_t positions, depth, height, width;
    uint32_t storage_type;
    float alpha, beta;
} nvk_cudnn_conv_bias_params;

#ifdef __cplusplus
static_assert(sizeof(nvk_cudnn_conv_bias_params) == 72, "cuDNN bias gradient ABI size");
static_assert(offsetof(nvk_cudnn_conv_bias_params, positions) == 40, "cuDNN bias gradient ABI layout");
#else
_Static_assert(sizeof(nvk_cudnn_conv_bias_params) == 72, "cuDNN bias gradient ABI size");
_Static_assert(offsetof(nvk_cudnn_conv_bias_params, positions) == 40, "cuDNN bias gradient ABI layout");
#endif

#endif
