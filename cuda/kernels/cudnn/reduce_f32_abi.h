#ifndef NVK_CUDNN_REDUCE_F32_ABI_H
#define NVK_CUDNN_REDUCE_F32_ABI_H

#include <stddef.h>
#include <stdint.h>

#define NVK_CUDNN_REDUCE_THREADS 128u
#define NVK_CUDNN_REDUCE_RANK 5u

enum nvk_cudnn_reduce_operation {
  NVK_CUDNN_REDUCE_ADD = 0,
  NVK_CUDNN_REDUCE_MUL = 1,
  NVK_CUDNN_REDUCE_MIN = 2,
  NVK_CUDNN_REDUCE_MAX = 3,
  NVK_CUDNN_REDUCE_AMAX = 4,
  NVK_CUDNN_REDUCE_AVG = 5,
  NVK_CUDNN_REDUCE_NORM1 = 6,
  NVK_CUDNN_REDUCE_NORM2 = 7
};

enum nvk_cudnn_reduce_storage_type {
  NVK_CUDNN_REDUCE_TYPE_F32 = 0,
  NVK_CUDNN_REDUCE_TYPE_F16 = 1,
  NVK_CUDNN_REDUCE_TYPE_BF16 = 2,
  NVK_CUDNN_REDUCE_TYPE_SHIFT = 2,
  NVK_CUDNN_REDUCE_TYPE_MASK = 3
};

typedef struct nvk_cudnn_reduce_f32_params {
  uint64_t x;
  uint64_t y;
  uint64_t indices;
  uint32_t x_dimensions[NVK_CUDNN_REDUCE_RANK];
  uint32_t y_dimensions[NVK_CUDNN_REDUCE_RANK];
  uint32_t x_strides[NVK_CUDNN_REDUCE_RANK];
  uint32_t y_strides[NVK_CUDNN_REDUCE_RANK];
  uint32_t operation;
  uint32_t nan_propagation;
  uint32_t reduce_dimensions[NVK_CUDNN_REDUCE_RANK];
  /* Occupies the existing four-byte ABI padding at offset 132. */
  uint32_t storage_types;
  uint64_t output_elements;
  uint64_t reduce_elements;
  float alpha;
  float beta;
} nvk_cudnn_reduce_f32_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cudnn_reduce_f32_params) == 160,
              "cuDNN reduce parameter ABI size");
static_assert(offsetof(nvk_cudnn_reduce_f32_params, indices) == 16,
              "cuDNN reduce parameter ABI offsets");
static_assert(offsetof(nvk_cudnn_reduce_f32_params, x_dimensions) == 24,
              "cuDNN reduce parameter ABI offsets");
static_assert(offsetof(nvk_cudnn_reduce_f32_params, y_dimensions) == 44,
              "cuDNN reduce parameter ABI offsets");
static_assert(offsetof(nvk_cudnn_reduce_f32_params, x_strides) == 64,
              "cuDNN reduce parameter ABI offsets");
static_assert(offsetof(nvk_cudnn_reduce_f32_params, y_strides) == 84,
              "cuDNN reduce parameter ABI offsets");
static_assert(offsetof(nvk_cudnn_reduce_f32_params, operation) == 104,
              "cuDNN reduce parameter ABI offsets");
static_assert(offsetof(nvk_cudnn_reduce_f32_params, reduce_dimensions) == 112,
              "cuDNN reduce parameter ABI offsets");
static_assert(offsetof(nvk_cudnn_reduce_f32_params, output_elements) == 136,
              "cuDNN reduce parameter ABI offsets");
static_assert(offsetof(nvk_cudnn_reduce_f32_params, reduce_elements) == 144,
              "cuDNN reduce parameter ABI offsets");
static_assert(offsetof(nvk_cudnn_reduce_f32_params, storage_types) == 132,
              "cuDNN reduce parameter ABI offsets");
static_assert(offsetof(nvk_cudnn_reduce_f32_params, alpha) == 152,
              "cuDNN reduce parameter ABI offsets");
static_assert(offsetof(nvk_cudnn_reduce_f32_params, beta) == 156,
              "cuDNN reduce parameter ABI offsets");
#else
_Static_assert(sizeof(nvk_cudnn_reduce_f32_params) == 160,
               "cuDNN reduce parameter ABI size");
_Static_assert(offsetof(nvk_cudnn_reduce_f32_params, indices) == 16,
               "cuDNN reduce parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_reduce_f32_params, output_elements) == 136,
               "cuDNN reduce parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_reduce_f32_params, storage_types) == 132,
               "cuDNN reduce parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_reduce_f32_params, beta) == 156,
               "cuDNN reduce parameter ABI offsets");
#endif

#endif
