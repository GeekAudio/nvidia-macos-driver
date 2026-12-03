#ifndef NVK_CUSPARSE_SPMM_ABI_H
#define NVK_CUSPARSE_SPMM_ABI_H

#include <stdint.h>

typedef struct {
    uint64_t offsets, indices, values, b, c;
    uint64_t device_alpha, device_beta;
    uint64_t rows, columns, nonzeros, dense_columns, task_count;
    uint64_t b_row_stride, b_column_stride, c_row_stride, c_column_stride;
    uint64_t offset_batch_stride, sparse_batch_stride, b_batch_stride, c_batch_stride;
    double alpha, beta;
    uint32_t offsets_64, indices_64, index_base, operation, use_fp64, c_row_major;
} nvk_cusparse_spmm_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cusparse_spmm_params) == 200, "cuSPARSE SpMM parameter ABI");
#else
_Static_assert(sizeof(nvk_cusparse_spmm_params) == 200, "cuSPARSE SpMM parameter ABI");
#endif
#endif
