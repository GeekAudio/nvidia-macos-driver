#ifndef NVK_CUSPARSE_SDDMM_ABI_H
#define NVK_CUSPARSE_SDDMM_ABI_H

#include <stdint.h>

typedef struct nvk_cusparse_sddmm_params {
    uint64_t a, b;
    uint64_t c_offsets, c_rows, c_columns, c_values;
    uint64_t rows, columns, shared, nonzeros;
    uint64_t a_row_stride, a_column_stride, b_row_stride, b_column_stride;
    uint64_t alpha_device, beta_device;
    double alpha, beta;
    uint32_t c_is_coo, a_transpose, b_transpose, offsets_64;
    uint32_t indices_64, index_base, device_scalars, use_fp64;
} nvk_cusparse_sddmm_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cusparse_sddmm_params) == 176,
              "cuSPARSE SDDMM parameter ABI");
#else
_Static_assert(sizeof(nvk_cusparse_sddmm_params) == 176,
               "cuSPARSE SDDMM parameter ABI");
#endif

#endif
