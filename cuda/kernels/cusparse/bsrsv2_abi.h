#ifndef NVK_CUSPARSE_BSRSV2_ABI_H
#define NVK_CUSPARSE_BSRSV2_ABI_H

#include <stddef.h>
#include <stdint.h>

enum {
  NVK_CUSPARSE_BSRSV2_BUFFER_ALIGNMENT = 128u,
  NVK_CUSPARSE_BSRSV2_STATE_BYTES = 128u
};

typedef struct nvk_cusparse_bsrsv2_state {
  int32_t structural_pivot;
  int32_t numerical_pivot;
  int32_t error;
  int32_t reserved;
  uint8_t padding[112];
} nvk_cusparse_bsrsv2_state;

typedef struct nvk_cusparse_bsrsv2_params {
  uint64_t block_values;
  uint64_t row_offsets;
  uint64_t column_indices;
  uint64_t rhs;
  uint64_t solution;
  uint64_t alpha_device;
  uint64_t buffer;
  uint32_t mb;
  uint32_t nnzb;
  uint32_t block_dim;
  uint32_t index_base;
  uint32_t direction;
  uint32_t operation;
  uint32_t fill_mode;
  uint32_t diag_type;
  uint32_t alpha_is_device;
  uint32_t diag_index_offset;
  uint32_t workspace_offset;
  uint32_t scalar_width;
  double alpha_host;
} nvk_cusparse_bsrsv2_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cusparse_bsrsv2_state) ==
                  NVK_CUSPARSE_BSRSV2_STATE_BYTES,
              "BSRsv2 device state ABI");
static_assert(sizeof(nvk_cusparse_bsrsv2_params) == 112,
              "BSRsv2 kernel parameter ABI");
static_assert(offsetof(nvk_cusparse_bsrsv2_params, alpha_host) == 104,
              "BSRsv2 host alpha parameter offset");
#else
_Static_assert(sizeof(nvk_cusparse_bsrsv2_state) ==
                   NVK_CUSPARSE_BSRSV2_STATE_BYTES,
               "BSRsv2 device state ABI");
_Static_assert(sizeof(nvk_cusparse_bsrsv2_params) == 112,
               "BSRsv2 kernel parameter ABI");
_Static_assert(offsetof(nvk_cusparse_bsrsv2_params, alpha_host) == 104,
               "BSRsv2 host alpha parameter offset");
#endif

#endif
