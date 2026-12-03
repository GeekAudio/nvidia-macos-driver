#ifndef NVK_CUSPARSE_SPMV_ABI_H
#define NVK_CUSPARSE_SPMV_ABI_H

#include <stdint.h>

#define NVK_SPMV_THREADS 128u

enum {
    NVK_SPMV_DOT = 0,
    NVK_SPMV_SCALE_OUTPUT,
    NVK_SPMV_SCATTER
};

typedef struct {
    uint64_t offsets, indices, values, x, y;
    uint64_t device_alpha, device_beta;
    uint64_t rows, columns, nonzeros;
    double alpha, beta;
    uint32_t offsets_64, indices_64, index_base, operation, use_fp64;
} nvk_cusparse_spmv_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cusparse_spmv_params) == 120, "cuSPARSE SpMV parameter ABI");
#else
_Static_assert(sizeof(nvk_cusparse_spmv_params) == 120, "cuSPARSE SpMV parameter ABI");
#endif

#endif
