#ifndef NVK_CUSPARSE_BSRSV2_COMPLEX_ABI_H
#define NVK_CUSPARSE_BSRSV2_COMPLEX_ABI_H

#include "bsrsv2_abi.h"

typedef struct nvk_cusparse_bsrsv2_c32 {
  float real;
  float imag;
} nvk_cusparse_bsrsv2_c32;

typedef struct nvk_cusparse_bsrsv2_c64 {
  double real;
  double imag;
} nvk_cusparse_bsrsv2_c64;

typedef struct nvk_cusparse_bsrsv2_complex_params {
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
  double alpha_real;
  double alpha_imag;
} nvk_cusparse_bsrsv2_complex_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cusparse_bsrsv2_c32) == 8,
              "cuComplex scalar layout");
static_assert(sizeof(nvk_cusparse_bsrsv2_c64) == 16,
              "cuDoubleComplex scalar layout");
static_assert(sizeof(nvk_cusparse_bsrsv2_complex_params) == 120,
              "BSRsv2 complex kernel parameter ABI");
static_assert(offsetof(nvk_cusparse_bsrsv2_complex_params, alpha_real) == 104,
              "BSRsv2 complex real alpha parameter offset");
static_assert(offsetof(nvk_cusparse_bsrsv2_complex_params, alpha_imag) == 112,
              "BSRsv2 complex imaginary alpha parameter offset");
#else
_Static_assert(sizeof(nvk_cusparse_bsrsv2_c32) == 8,
               "cuComplex scalar layout");
_Static_assert(sizeof(nvk_cusparse_bsrsv2_c64) == 16,
               "cuDoubleComplex scalar layout");
_Static_assert(sizeof(nvk_cusparse_bsrsv2_complex_params) == 120,
               "BSRsv2 complex kernel parameter ABI");
_Static_assert(offsetof(nvk_cusparse_bsrsv2_complex_params, alpha_real) == 104,
               "BSRsv2 complex real alpha parameter offset");
_Static_assert(offsetof(nvk_cusparse_bsrsv2_complex_params, alpha_imag) == 112,
               "BSRsv2 complex imaginary alpha parameter offset");
#endif

#endif
