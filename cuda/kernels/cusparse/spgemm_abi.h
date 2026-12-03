#ifndef NVK_CUSPARSE_SPGEMM_ABI_H
#define NVK_CUSPARSE_SPGEMM_ABI_H

#include <stddef.h>
#include <stdint.h>

enum {
    NVK_SPGEMM_COUNT = 0,
    NVK_SPGEMM_EMIT = 1
};

typedef struct nvk_cusparse_spgemm_state {
    int32_t status;
    int32_t reserved;
    int64_t products;
} nvk_cusparse_spgemm_state;

typedef struct nvk_cusparse_spgemm_params {
    uint64_t a_offsets, a_indices, a_values;
    uint64_t b_offsets, b_indices, b_values;
    uint64_t c_offsets, c_indices, c_values;
    uint64_t row_counts, output_offsets, output_indices, output_values;
    uint64_t marker, state;
    uint64_t rows, columns, shared, a_nnz, b_nnz, c_nnz;
    double alpha, beta;
    uint64_t alpha_device, beta_device;
    uint32_t phase;
    uint32_t a_offset_64, a_index_64, b_offset_64, b_index_64;
    uint32_t c_offset_64, c_index_64;
    uint32_t a_base, b_base, c_base;
    uint32_t device_scalars, use_fp64;
} nvk_cusparse_spgemm_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cusparse_spgemm_state) == 16,
              "cuSPARSE SpGEMM state ABI");
static_assert(sizeof(nvk_cusparse_spgemm_params) == 248,
              "cuSPARSE SpGEMM parameter ABI");
#else
_Static_assert(sizeof(nvk_cusparse_spgemm_state) == 16,
               "cuSPARSE SpGEMM state ABI");
_Static_assert(sizeof(nvk_cusparse_spgemm_params) == 248,
               "cuSPARSE SpGEMM parameter ABI");
#endif

#endif
