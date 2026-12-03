#ifndef NVK_CUSPARSE_SDDMM_ORACLE_H
#define NVK_CUSPARSE_SDDMM_ORACLE_H

#include <stddef.h>
#include <stdint.h>

typedef enum {
    NVK_SDDMM_ROW_MAJOR = 0,
    NVK_SDDMM_COLUMN_MAJOR = 1
} nvk_sddmm_order;

typedef struct {
    int64_t rows, columns, shared, nonzeros;
    int64_t a_rows, a_columns, a_ld;
    int64_t b_rows, b_columns, b_ld;
    nvk_sddmm_order a_order, b_order;
    int a_transpose, b_transpose;
    const double *a, *b;
    const int64_t *sparse_rows, *sparse_columns;
    const double *initial_values;
    double alpha, beta;
    double *expected_values;
} nvk_sddmm_cpu_problem;

/* Independent host reference. The coordinate arrays contain zero-based
 * logical C coordinates, independent of the GPU CSR/COO storage encoding. */
int nvk_cusparse_sddmm_cpu_oracle(const nvk_sddmm_cpu_problem *problem);

#endif
