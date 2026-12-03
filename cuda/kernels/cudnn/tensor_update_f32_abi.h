#ifndef NVK_CUDNN_TENSOR_UPDATE_F32_ABI_H
#define NVK_CUDNN_TENSOR_UPDATE_F32_ABI_H

#include <stddef.h>
#include <stdint.h>

enum {
    NVK_CUDNN_TENSOR_UPDATE_ADD = 0,
    NVK_CUDNN_TENSOR_UPDATE_SCALE = 1,
};

typedef struct nvk_cudnn_tensor_update_f32_params {
    uint64_t x;
    uint64_t y;
    uint32_t dimensions[5];
    uint32_t x_strides[5];
    uint32_t y_strides[5];
    uint32_t count;
    uint32_t rank;
    uint32_t operation;
    float alpha;
    float beta;
} nvk_cudnn_tensor_update_f32_params;

#ifdef __cplusplus
static_assert(sizeof(nvk_cudnn_tensor_update_f32_params) == 96,
              "cuDNN tensor-update ABI size");
static_assert(alignof(nvk_cudnn_tensor_update_f32_params) == 8,
              "cuDNN tensor-update ABI alignment");
static_assert(offsetof(nvk_cudnn_tensor_update_f32_params, count) == 76,
              "cuDNN tensor-update ABI offset");
static_assert(offsetof(nvk_cudnn_tensor_update_f32_params, alpha) == 88,
              "cuDNN tensor-update ABI offset");
#else
_Static_assert(sizeof(nvk_cudnn_tensor_update_f32_params) == 96,
               "cuDNN tensor-update ABI size");
_Static_assert(_Alignof(nvk_cudnn_tensor_update_f32_params) == 8,
               "cuDNN tensor-update ABI alignment");
_Static_assert(offsetof(nvk_cudnn_tensor_update_f32_params, count) == 76,
               "cuDNN tensor-update ABI offset");
_Static_assert(offsetof(nvk_cudnn_tensor_update_f32_params, alpha) == 88,
               "cuDNN tensor-update ABI offset");
#endif

#endif
