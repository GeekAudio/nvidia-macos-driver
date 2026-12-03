#ifndef NVK_CUDNN_SDPA_FORWARD_ABI_H
#define NVK_CUDNN_SDPA_FORWARD_ABI_H

#include <stddef.h>
#include <stdint.h>

#define NVK_CUDNN_SDPA_THREADS 128u

enum nvk_cudnn_sdpa_tensor {
  NVK_SDPA_Q, NVK_SDPA_K, NVK_SDPA_V, NVK_SDPA_O,
  NVK_SDPA_STATS, NVK_SDPA_MAX, NVK_SDPA_SUM_EXP, NVK_SDPA_TENSOR_COUNT
};

enum nvk_cudnn_sdpa_band_side {
  NVK_SDPA_BAND_LEFT, NVK_SDPA_BAND_RIGHT, NVK_SDPA_BAND_SIDES
};

typedef struct nvk_cudnn_sdpa_length {
  uint64_t address, batch_stride;
  uint32_t type, host_length;
} nvk_cudnn_sdpa_length;

typedef struct nvk_cudnn_sdpa_band {
  nvk_cudnn_sdpa_length lengths[2];
  int64_t bound;
  uint32_t present, shifted;
} nvk_cudnn_sdpa_band;

typedef struct nvk_cudnn_sdpa_dropout {
  uint64_t seed_address, offset_address, dump_address;
  uint64_t dump_strides[4];
  uint32_t threshold;
  float inverse_keep;
} nvk_cudnn_sdpa_dropout;

typedef struct nvk_cudnn_sdpa_forward_params {
  uint64_t addresses[NVK_SDPA_TENSOR_COUNT];
  uint64_t strides[NVK_SDPA_TENSOR_COUNT][4];
  uint64_t device_scale;
  uint64_t length_addresses[2];
  uint64_t length_batch_strides[2];
  uint32_t length_types[2];
  uint32_t query_heads, key_heads, value_heads;
  uint32_t query_length, kv_length;
  uint32_t qk_depth, value_depth;
  uint32_t types[4];
  uint32_t stats_log2;
  float host_scale;
  uint32_t reserved;
  nvk_cudnn_sdpa_band bands[NVK_SDPA_BAND_SIDES];
  nvk_cudnn_sdpa_dropout dropout;
} nvk_cudnn_sdpa_forward_params;

#ifdef __cplusplus
static_assert(sizeof(nvk_cudnn_sdpa_forward_params) == 576, "SDPA launch ABI");
static_assert(offsetof(nvk_cudnn_sdpa_forward_params, bands) == 384, "SDPA band offsets");
#else
_Static_assert(sizeof(nvk_cudnn_sdpa_forward_params) == 576, "SDPA launch ABI");
_Static_assert(offsetof(nvk_cudnn_sdpa_forward_params, bands) == 384, "SDPA band offsets");
#endif

#endif
