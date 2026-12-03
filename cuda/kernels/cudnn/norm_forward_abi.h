#ifndef NVK_CUDNN_NORM_FORWARD_ABI_H
#define NVK_CUDNN_NORM_FORWARD_ABI_H

#include <stddef.h>
#include <stdint.h>

#define NVK_CUDNN_NORM_FORWARD_THREADS 128u

enum nvk_cudnn_norm_forward_role {
  NVK_CUDNN_NORM_X = 0,
  NVK_CUDNN_NORM_Y = 1,
  NVK_CUDNN_NORM_SCALE = 2,
  NVK_CUDNN_NORM_BIAS = 3,
  NVK_CUDNN_NORM_MEAN = 4,
  NVK_CUDNN_NORM_INV_STDDEV = 5,
  NVK_CUDNN_NORM_ROLE_COUNT = 6
};

enum nvk_cudnn_norm_data_type {
  NVK_CUDNN_NORM_FLOAT = 0,
  NVK_CUDNN_NORM_HALF = 2,
  NVK_CUDNN_NORM_BFLOAT16 = 9
};

typedef struct nvk_cudnn_norm_forward_params {
  /* Device addresses in role order; null SCALE, BIAS, MEAN, and INV are skipped. */
  uint64_t addresses[NVK_CUDNN_NORM_ROLE_COUNT];
  /* Positive element strides by role and logical tensor dimension. Zero broadcasts. */
  uint64_t strides[NVK_CUDNN_NORM_ROLE_COUNT][5];
  /* Logical X/Y shape, rank in [2, 5], axes bitmask, and flattened row/element counts. */
  uint32_t dims[5];
  uint32_t rank;
  uint32_t axes;
  uint32_t rows;
  uint32_t elements;
  uint32_t is_rms;
  /* cuDNN data types for X, Y, SCALE, and BIAS; FP32 stats are implicit. */
  uint32_t types[4];
  float epsilon;
  uint32_t reserved;
} nvk_cudnn_norm_forward_params;

#if defined(__cplusplus)
#define NVK_CUDNN_NORM_STATIC_ASSERT(condition, message) static_assert(condition, message)
#define NVK_CUDNN_NORM_ALIGNOF(type) alignof(type)
#else
#define NVK_CUDNN_NORM_STATIC_ASSERT(condition, message) _Static_assert(condition, message)
#define NVK_CUDNN_NORM_ALIGNOF(type) _Alignof(type)
#endif

NVK_CUDNN_NORM_STATIC_ASSERT(sizeof(nvk_cudnn_norm_forward_params) == 352,
                             "normalization forward launch ABI size");
NVK_CUDNN_NORM_STATIC_ASSERT(NVK_CUDNN_NORM_ALIGNOF(nvk_cudnn_norm_forward_params) == 8,
                             "normalization forward launch ABI alignment");
NVK_CUDNN_NORM_STATIC_ASSERT(offsetof(nvk_cudnn_norm_forward_params, addresses) == 0,
                             "normalization addresses offset");
NVK_CUDNN_NORM_STATIC_ASSERT(offsetof(nvk_cudnn_norm_forward_params, strides) == 48,
                             "normalization strides offset");
NVK_CUDNN_NORM_STATIC_ASSERT(offsetof(nvk_cudnn_norm_forward_params, dims) == 288,
                             "normalization dimensions offset");
NVK_CUDNN_NORM_STATIC_ASSERT(offsetof(nvk_cudnn_norm_forward_params, rank) == 308,
                             "normalization rank offset");
NVK_CUDNN_NORM_STATIC_ASSERT(offsetof(nvk_cudnn_norm_forward_params, axes) == 312,
                             "normalization axes offset");
NVK_CUDNN_NORM_STATIC_ASSERT(offsetof(nvk_cudnn_norm_forward_params, rows) == 316,
                             "normalization rows offset");
NVK_CUDNN_NORM_STATIC_ASSERT(offsetof(nvk_cudnn_norm_forward_params, elements) == 320,
                             "normalization elements offset");
NVK_CUDNN_NORM_STATIC_ASSERT(offsetof(nvk_cudnn_norm_forward_params, is_rms) == 324,
                             "normalization kind offset");
NVK_CUDNN_NORM_STATIC_ASSERT(offsetof(nvk_cudnn_norm_forward_params, types) == 328,
                             "normalization types offset");
NVK_CUDNN_NORM_STATIC_ASSERT(offsetof(nvk_cudnn_norm_forward_params, epsilon) == 344,
                             "normalization epsilon offset");
NVK_CUDNN_NORM_STATIC_ASSERT(offsetof(nvk_cudnn_norm_forward_params, reserved) == 348,
                             "normalization reserved offset");

#undef NVK_CUDNN_NORM_STATIC_ASSERT
#undef NVK_CUDNN_NORM_ALIGNOF

#endif
