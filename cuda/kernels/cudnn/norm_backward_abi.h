#ifndef NVK_CUDNN_NORM_BACKWARD_ABI_H
#define NVK_CUDNN_NORM_BACKWARD_ABI_H

#include <stddef.h>
#include <stdint.h>

#define NVK_CUDNN_NORM_BACKWARD_THREADS 128u

enum nvk_cudnn_norm_backward_role {
  NVK_CUDNN_NORM_BACKWARD_X = 0,
  NVK_CUDNN_NORM_BACKWARD_DY = 1,
  NVK_CUDNN_NORM_BACKWARD_SCALE = 2,
  NVK_CUDNN_NORM_BACKWARD_MEAN = 3,
  NVK_CUDNN_NORM_BACKWARD_INV_STDDEV = 4,
  NVK_CUDNN_NORM_BACKWARD_DX = 5,
  NVK_CUDNN_NORM_BACKWARD_DSCALE = 6,
  NVK_CUDNN_NORM_BACKWARD_DBIAS = 7,
  NVK_CUDNN_NORM_BACKWARD_ROLE_COUNT = 8
};

enum nvk_cudnn_norm_backward_data_type {
  NVK_CUDNN_NORM_BACKWARD_FLOAT = 0,
  NVK_CUDNN_NORM_BACKWARD_HALF = 2,
  NVK_CUDNN_NORM_BACKWARD_BFLOAT16 = 9
};

typedef struct nvk_cudnn_norm_backward_params {
  /* Device addresses in X, DY, SCALE, MEAN, INV_STDDEV, DX, DSCALE, DBIAS order. */
  uint64_t addresses[NVK_CUDNN_NORM_BACKWARD_ROLE_COUNT];
  /* Positive element strides by role and logical X axis; zero broadcasts.
   * DSCALE and DBIAS must broadcast every non-normalized axis. */
  uint64_t strides[NVK_CUDNN_NORM_BACKWARD_ROLE_COUNT][5];
  /* Logical X shape, rank in [2, 5], axes bitmask, and flattened row/element counts. */
  uint32_t dims[5];
  uint32_t rank;
  uint32_t axes;
  uint32_t rows;
  uint32_t elements;
  uint32_t is_rms;
  /* cuDNN storage types in role order; MEAN and INV_STDDEV are always FP32. */
  uint32_t types[NVK_CUDNN_NORM_BACKWARD_ROLE_COUNT];
} nvk_cudnn_norm_backward_params;

#if defined(__cplusplus)
#define NVK_CUDNN_NORM_BACKWARD_STATIC_ASSERT(condition, message) static_assert(condition, message)
#define NVK_CUDNN_NORM_BACKWARD_ALIGNOF(type) alignof(type)
#else
#define NVK_CUDNN_NORM_BACKWARD_STATIC_ASSERT(condition, message) _Static_assert(condition, message)
#define NVK_CUDNN_NORM_BACKWARD_ALIGNOF(type) _Alignof(type)
#endif

NVK_CUDNN_NORM_BACKWARD_STATIC_ASSERT(sizeof(nvk_cudnn_norm_backward_params) == 456,
                                      "normalization backward launch ABI size");
NVK_CUDNN_NORM_BACKWARD_STATIC_ASSERT(NVK_CUDNN_NORM_BACKWARD_ALIGNOF(nvk_cudnn_norm_backward_params) == 8,
                                      "normalization backward launch ABI alignment");
NVK_CUDNN_NORM_BACKWARD_STATIC_ASSERT(offsetof(nvk_cudnn_norm_backward_params, addresses) == 0,
                                      "normalization backward addresses offset");
NVK_CUDNN_NORM_BACKWARD_STATIC_ASSERT(offsetof(nvk_cudnn_norm_backward_params, strides) == 64,
                                      "normalization backward strides offset");
NVK_CUDNN_NORM_BACKWARD_STATIC_ASSERT(offsetof(nvk_cudnn_norm_backward_params, dims) == 384,
                                      "normalization backward dimensions offset");
NVK_CUDNN_NORM_BACKWARD_STATIC_ASSERT(offsetof(nvk_cudnn_norm_backward_params, rank) == 404,
                                      "normalization backward rank offset");
NVK_CUDNN_NORM_BACKWARD_STATIC_ASSERT(offsetof(nvk_cudnn_norm_backward_params, axes) == 408,
                                      "normalization backward axes offset");
NVK_CUDNN_NORM_BACKWARD_STATIC_ASSERT(offsetof(nvk_cudnn_norm_backward_params, rows) == 412,
                                      "normalization backward rows offset");
NVK_CUDNN_NORM_BACKWARD_STATIC_ASSERT(offsetof(nvk_cudnn_norm_backward_params, elements) == 416,
                                      "normalization backward elements offset");
NVK_CUDNN_NORM_BACKWARD_STATIC_ASSERT(offsetof(nvk_cudnn_norm_backward_params, is_rms) == 420,
                                      "normalization backward kind offset");
NVK_CUDNN_NORM_BACKWARD_STATIC_ASSERT(offsetof(nvk_cudnn_norm_backward_params, types) == 424,
                                      "normalization backward types offset");

#undef NVK_CUDNN_NORM_BACKWARD_STATIC_ASSERT
#undef NVK_CUDNN_NORM_BACKWARD_ALIGNOF

#endif
