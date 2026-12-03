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

#ifdef __cplusplus
static_assert(sizeof(nvk_cudnn_sdpa_backward_params) == 832, "SDPA backward launch ABI");
static_assert(offsetof(nvk_cudnn_sdpa_backward_params, addresses) == 576, "SDPA gradient addresses");
#else
_Static_assert(sizeof(nvk_cudnn_sdpa_backward_params) == 832, "SDPA backward launch ABI");
_Static_assert(offsetof(nvk_cudnn_sdpa_backward_params, addresses) == 576, "SDPA gradient addresses");
#endif

#endif
