#ifndef NVK_CUDNN_IM2COL_F32_ABI_H
#define NVK_CUDNN_IM2COL_F32_ABI_H

#include <stddef.h>
#include <stdint.h>

#define NVK_CUDNN_IM2COL_BLOCK_SIZE 128u

typedef struct nvk_cudnn_im2col_f32_params {
  uint64_t x;
  uint64_t col;
  uint32_t x_strides[4];
  uint32_t n, c, h, w;
  uint32_t filter_h, filter_w;
  uint32_t out_h, out_w;
  uint32_t stride_h, stride_w;
  uint32_t dilation_h, dilation_w;
  int32_t pad_h, pad_w;
  uint32_t mode;
  uint32_t output_elements;
} nvk_cudnn_im2col_f32_params;

enum nvk_cudnn_im2col_storage_type {
  NVK_CUDNN_IM2COL_STORAGE_F32 = 0,
  NVK_CUDNN_IM2COL_STORAGE_F16 = 1,
  NVK_CUDNN_IM2COL_STORAGE_BF16 = 2
};

/* Keep the original FP32 ABI intact. Typed entries append one storage code. */
typedef struct nvk_cudnn_im2col_storage_params {
  uint64_t x;
  uint64_t col;
  uint32_t x_strides[4];
  uint32_t n, c, h, w;
  uint32_t filter_h, filter_w;
  uint32_t out_h, out_w;
  uint32_t stride_h, stride_w;
  uint32_t dilation_h, dilation_w;
  int32_t pad_h, pad_w;
  uint32_t mode;
  uint32_t output_elements;
  uint32_t storage_type;
} nvk_cudnn_im2col_storage_params;

#ifdef __cplusplus
static_assert(sizeof(nvk_cudnn_im2col_f32_params) == 96,
              "cuDNN im2col parameter ABI size");
static_assert(offsetof(nvk_cudnn_im2col_f32_params, mode) == 88,
              "cuDNN im2col mode ABI offset");
static_assert(offsetof(nvk_cudnn_im2col_f32_params, output_elements) == 92,
              "cuDNN im2col count ABI offset");
#else
_Static_assert(sizeof(nvk_cudnn_im2col_f32_params) == 96,
               "cuDNN im2col parameter ABI size");
_Static_assert(offsetof(nvk_cudnn_im2col_f32_params, mode) == 88,
               "cuDNN im2col mode ABI offset");
_Static_assert(offsetof(nvk_cudnn_im2col_f32_params, output_elements) == 92,
               "cuDNN im2col count ABI offset");
#endif

#ifdef __cplusplus
static_assert(sizeof(nvk_cudnn_im2col_storage_params) == 104,
              "cuDNN typed im2col parameter ABI size");
static_assert(offsetof(nvk_cudnn_im2col_storage_params, storage_type) == 96,
              "cuDNN typed im2col storage type offset");
#else
_Static_assert(sizeof(nvk_cudnn_im2col_storage_params) == 104,
               "cuDNN typed im2col parameter ABI size");
_Static_assert(offsetof(nvk_cudnn_im2col_storage_params, storage_type) == 96,
               "cuDNN typed im2col storage type offset");
#endif

#endif
