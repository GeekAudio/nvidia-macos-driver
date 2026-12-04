#ifndef NVK_CUDNN_SDPA_BACKWARD_ABI_H
#define NVK_CUDNN_SDPA_BACKWARD_ABI_H

#include "sdpa_forward_abi.h"

enum nvk_cudnn_sdpa_gradient {
  NVK_SDPA_DQ, NVK_SDPA_DK, NVK_SDPA_DV, NVK_SDPA_DO, NVK_SDPA_GRADIENT_COUNT
};

enum nvk_cudnn_sdpa_saved_intermediate {
  NVK_SDPA_DELTA, NVK_SDPA_DQ_ACCUM, NVK_SDPA_SAVED_INTERMEDIATE_COUNT
};

typedef struct nvk_cudnn_sdpa_backward_params {
  nvk_cudnn_sdpa_forward_params attention;
  uint64_t addresses[NVK_SDPA_GRADIENT_COUNT];
  uint64_t strides[NVK_SDPA_GRADIENT_COUNT][4];
  uint32_t types[NVK_SDPA_GRADIENT_COUNT];
  uint64_t saved_addresses[NVK_SDPA_SAVED_INTERMEDIATE_COUNT];
  uint64_t saved_strides[NVK_SDPA_SAVED_INTERMEDIATE_COUNT][4];
} nvk_cudnn_sdpa_backward_params;

typedef struct nvk_cudnn_sdpa_bias_tensor {
  uint64_t address;
  uint64_t strides[4];
  uint32_t type;
  uint32_t reserved;
} nvk_cudnn_sdpa_bias_tensor;

typedef struct nvk_cudnn_sdpa_backward_bias_params {
  nvk_cudnn_sdpa_backward_params base;
  nvk_cudnn_sdpa_bias_tensor bias, dbias;
  uint32_t batches, dbias_dimensions[4], reserved;
} nvk_cudnn_sdpa_backward_bias_params;

#ifdef __cplusplus
static_assert(sizeof(nvk_cudnn_sdpa_backward_params) == 832, "SDPA backward launch ABI");
static_assert(offsetof(nvk_cudnn_sdpa_backward_params, addresses) == 576, "SDPA gradient addresses");
static_assert(sizeof(nvk_cudnn_sdpa_bias_tensor) == 48, "SDPA bias tensor ABI");
static_assert(sizeof(nvk_cudnn_sdpa_backward_bias_params) == 952, "SDPA backward bias launch ABI");
static_assert(offsetof(nvk_cudnn_sdpa_backward_bias_params, bias) == 832, "SDPA bias tensor offset");
static_assert(offsetof(nvk_cudnn_sdpa_backward_bias_params, batches) == 928, "SDPA bias batch offset");
#else
_Static_assert(sizeof(nvk_cudnn_sdpa_backward_params) == 832, "SDPA backward launch ABI");
_Static_assert(offsetof(nvk_cudnn_sdpa_backward_params, addresses) == 576, "SDPA gradient addresses");
_Static_assert(sizeof(nvk_cudnn_sdpa_bias_tensor) == 48, "SDPA bias tensor ABI");
_Static_assert(sizeof(nvk_cudnn_sdpa_backward_bias_params) == 952, "SDPA backward bias launch ABI");
_Static_assert(offsetof(nvk_cudnn_sdpa_backward_bias_params, bias) == 832, "SDPA bias tensor offset");
_Static_assert(offsetof(nvk_cudnn_sdpa_backward_bias_params, batches) == 928, "SDPA bias batch offset");
#endif

#endif
