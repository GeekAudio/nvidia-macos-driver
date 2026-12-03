#ifndef NVK_CUDNN_DROPOUT_F32_ABI_H
#define NVK_CUDNN_DROPOUT_F32_ABI_H

#include <stddef.h>
#include <stdint.h>

#define NVK_CUDNN_DROPOUT_STATE_BYTES 32u
#define NVK_CUDNN_DROPOUT_RESERVE_HEADER_BYTES 16u
#define NVK_CUDNN_DROPOUT_STATE_MAGIC UINT64_C(0x4e564b44524f5031)
#define NVK_CUDNN_DROPOUT_RESERVE_MAGIC UINT32_C(0x4e564b44)
#define NVK_CUDNN_DROPOUT_STATE_VERSION UINT64_C(1)

typedef struct nvk_cudnn_dropout_state {
  uint64_t magic;
  uint64_t seed;
  uint64_t counter;
  uint64_t version;
} nvk_cudnn_dropout_state;

typedef struct nvk_cudnn_dropout_reserve_header {
  uint32_t magic;
  uint32_t count;
  float scale;
  uint32_t version;
} nvk_cudnn_dropout_reserve_header;

typedef struct nvk_cudnn_dropout_params {
  uint64_t x;
  uint64_t y;
  uint64_t states;
  uint64_t reserve_space;
  uint64_t seed;
  uint64_t counter;
  uint32_t dimensions[5];
  uint32_t x_strides[5];
  uint32_t y_strides[5];
  uint32_t count;
  uint32_t rank;
  uint32_t mode;
  uint32_t reserved;
  float dropout;
  float scale;
} nvk_cudnn_dropout_params;

#ifdef __cplusplus
static_assert(sizeof(nvk_cudnn_dropout_state) == NVK_CUDNN_DROPOUT_STATE_BYTES,
              "cuDNN dropout state ABI size");
static_assert(sizeof(nvk_cudnn_dropout_reserve_header) ==
                  NVK_CUDNN_DROPOUT_RESERVE_HEADER_BYTES,
              "cuDNN dropout reserve ABI size");
static_assert(sizeof(nvk_cudnn_dropout_params) == 136,
              "cuDNN dropout kernel ABI size");
static_assert(offsetof(nvk_cudnn_dropout_params, dimensions) == 48,
              "cuDNN dropout ABI offset");
static_assert(offsetof(nvk_cudnn_dropout_params, count) == 108,
              "cuDNN dropout ABI offset");
static_assert(offsetof(nvk_cudnn_dropout_params, dropout) == 124,
              "cuDNN dropout ABI offset");
#else
_Static_assert(sizeof(nvk_cudnn_dropout_state) == NVK_CUDNN_DROPOUT_STATE_BYTES,
               "cuDNN dropout state ABI size");
_Static_assert(sizeof(nvk_cudnn_dropout_reserve_header) ==
                   NVK_CUDNN_DROPOUT_RESERVE_HEADER_BYTES,
               "cuDNN dropout reserve ABI size");
_Static_assert(sizeof(nvk_cudnn_dropout_params) == 136,
               "cuDNN dropout kernel ABI size");
_Static_assert(offsetof(nvk_cudnn_dropout_params, dimensions) == 48,
               "cuDNN dropout ABI offset");
_Static_assert(offsetof(nvk_cudnn_dropout_params, count) == 108,
               "cuDNN dropout ABI offset");
_Static_assert(offsetof(nvk_cudnn_dropout_params, dropout) == 124,
               "cuDNN dropout ABI offset");
#endif

#endif
