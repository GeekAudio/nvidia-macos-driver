#ifndef NVK_CUDNN_SPATIAL_TRANSFORMER_F32_ABI_H
#define NVK_CUDNN_SPATIAL_TRANSFORMER_F32_ABI_H

#include <stddef.h>
#include <stdint.h>

#define NVK_CUDNN_SPATIAL_TRANSFORMER_BLOCK_SIZE 128u

typedef struct nvk_cudnn_st_grid_params {
  uint64_t theta;
  uint64_t grid;
  uint32_t n;
  uint32_t h;
  uint32_t w;
  uint32_t reserved;
} nvk_cudnn_st_grid_params;

typedef struct nvk_cudnn_st_sampler_forward_params {
  uint64_t x;
  uint64_t grid;
  uint64_t y;
  uint32_t n;
  uint32_t c;
  uint32_t h;
  uint32_t w;
  uint32_t x_strides[4];
  uint32_t y_strides[4];
  float alpha;
  float beta;
} nvk_cudnn_st_sampler_forward_params;

typedef struct nvk_cudnn_st_sampler_backward_params {
  uint64_t x;
  uint64_t dx;
  uint64_t dy;
  uint64_t grid;
  uint64_t dgrid;
  uint32_t n;
  uint32_t c;
  uint32_t h;
  uint32_t w;
  uint32_t x_strides[4];
  uint32_t dx_strides[4];
  uint32_t dy_strides[4];
  float alpha_dx;
  float beta_dx;
  float alpha_dgrid;
  float beta_dgrid;
} nvk_cudnn_st_sampler_backward_params;

#if defined(__cplusplus)
#define NVK_CUDNN_ST_ASSERT(condition, message) static_assert(condition, message)
#define NVK_CUDNN_ST_ALIGNOF(type) alignof(type)
#else
#define NVK_CUDNN_ST_ASSERT(condition, message) _Static_assert(condition, message)
#define NVK_CUDNN_ST_ALIGNOF(type) _Alignof(type)
#endif

NVK_CUDNN_ST_ASSERT(sizeof(nvk_cudnn_st_grid_params) == 32,
                    "spatial grid ABI size");
NVK_CUDNN_ST_ASSERT(NVK_CUDNN_ST_ALIGNOF(nvk_cudnn_st_grid_params) == 8,
                    "spatial grid ABI alignment");
NVK_CUDNN_ST_ASSERT(sizeof(nvk_cudnn_st_sampler_forward_params) == 80,
                    "spatial sampler forward ABI size");
NVK_CUDNN_ST_ASSERT(NVK_CUDNN_ST_ALIGNOF(nvk_cudnn_st_sampler_forward_params) == 8,
                    "spatial sampler forward ABI alignment");
NVK_CUDNN_ST_ASSERT(sizeof(nvk_cudnn_st_sampler_backward_params) == 120,
                    "spatial sampler backward ABI size");
NVK_CUDNN_ST_ASSERT(NVK_CUDNN_ST_ALIGNOF(nvk_cudnn_st_sampler_backward_params) == 8,
                    "spatial sampler backward ABI alignment");
NVK_CUDNN_ST_ASSERT(offsetof(nvk_cudnn_st_sampler_forward_params, alpha) == 72,
                    "spatial sampler forward ABI offsets");
NVK_CUDNN_ST_ASSERT(offsetof(nvk_cudnn_st_sampler_backward_params, alpha_dx) == 104,
                    "spatial sampler backward ABI offsets");

#undef NVK_CUDNN_ST_ASSERT
#undef NVK_CUDNN_ST_ALIGNOF

#endif
