#ifndef NVK_CUSPARSE_SPSM_ORACLE_H
#define NVK_CUSPARSE_SPSM_ORACLE_H

#include <stddef.h>
#include <stdint.h>

typedef enum {
    NVK_SPSM_ROW_MAJOR = 0,
    NVK_SPSM_COLUMN_MAJOR = 1
} nvk_spsm_order;

typedef struct {
    int64_t rows, rhs_count, nnz;
    int64_t index_base;
    int lower, unit_diagonal, transpose_a, transpose_b;
    const int64_t *offsets, *indices;
    const double *a_values;
    const double *b_values;
    int64_t b_rows, b_columns, b_ld;
    nvk_spsm_order b_order;
    double alpha;
    double *solution;
    int64_t solution_ld;
} nvk_spsm_cpu_problem;

/* Independent host reference for real CSR triangular solve with many RHS. */
int nvk_cusparse_spsm_cpu_oracle(const nvk_spsm_cpu_problem *problem);

#endif
