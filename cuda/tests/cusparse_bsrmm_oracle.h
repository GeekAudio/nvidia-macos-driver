#ifndef NVK_CUSPARSE_BSRMM_ORACLE_H
#define NVK_CUSPARSE_BSRMM_ORACLE_H

#include <stdint.h>

typedef enum {
    NVK_BSRMM_ROW_BLOCKS = 0,
    NVK_BSRMM_COLUMN_BLOCKS = 1
} nvk_bsrmm_direction;

typedef struct {
    int64_t block_rows, block_columns, block_dim, block_nnz, index_base;
    int n, direction, transpose_a, transpose_b;
    const int *row_offsets, *column_indices;
    const double *block_values;
    const double *matrix_b;
    int leading_dimension_b;
    double alpha, beta;
    double *matrix_c;
    int leading_dimension_c;
} nvk_bsrmm_cpu_problem;

/* Independent CPU reference for a real general BSR matrix-matrix product. */
int nvk_cusparse_bsrmm_cpu_oracle(const nvk_bsrmm_cpu_problem *problem);

#endif
