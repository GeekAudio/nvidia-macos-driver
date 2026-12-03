#ifndef NVK_CUDNN_OP_TENSOR_F32_ABI_H
#define NVK_CUDNN_OP_TENSOR_F32_ABI_H

#include <stddef.h>
#include <stdint.h>

typedef struct nvk_cudnn_op_tensor_f32_params {
    uint64_t a, b, c;
    uint32_t dimensions[5];
    uint32_t a_strides[5];
    uint32_t b_strides[5];
    uint32_t c_strides[5];
    uint32_t count;
    uint32_t rank;
    uint32_t op;
    uint32_t propagate_nan;
    float alpha1;
    float alpha2;
    float beta;
} nvk_cudnn_op_tensor_f32_params;

#ifdef __cplusplus
static_assert(sizeof(nvk_cudnn_op_tensor_f32_params) == 136,
              "cuDNN op-tensor ABI size");
static_assert(offsetof(nvk_cudnn_op_tensor_f32_params, count) == 104,
              "cuDNN op-tensor ABI layout");
static_assert(offsetof(nvk_cudnn_op_tensor_f32_params, alpha1) == 120,
              "cuDNN op-tensor ABI layout");
#else
_Static_assert(sizeof(nvk_cudnn_op_tensor_f32_params) == 136,
               "cuDNN op-tensor ABI size");
_Static_assert(offsetof(nvk_cudnn_op_tensor_f32_params, count) == 104,
               "cuDNN op-tensor ABI layout");
_Static_assert(offsetof(nvk_cudnn_op_tensor_f32_params, alpha1) == 120,
               "cuDNN op-tensor ABI layout");
#endif

#endif
