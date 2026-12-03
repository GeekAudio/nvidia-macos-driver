#ifndef NVK_CUSPARSE_COO_ABI_H
#define NVK_CUSPARSE_COO_ABI_H

#include "spmm_abi.h"
#include "spmv_abi.h"

// COO uses an output scale pass followed by unordered atomic contributions.
// Separate operation values keep the existing CSR/CSC argument layouts intact.
enum {
    NVK_COO_SPMV_SCALE_OUTPUT = 3,
    NVK_COO_SPMV_SCATTER = 4,
    NVK_COO_SPMV_SCATTER_TRANSPOSE = 5,
    NVK_COO_SPMV_SCALE_OUTPUT_TRANSPOSE = 6,
    NVK_COO_SPMM_SCALE_OUTPUT = 3,
    NVK_COO_SPMM_SCATTER = 4,
    NVK_COO_SPMM_SCATTER_TRANSPOSE = 5,
    NVK_COO_SPMM_SCALE_OUTPUT_TRANSPOSE = 6
};

#endif
