#ifndef NVK_CUSPARSE_CSRGEAM2_ORACLE_H
#define NVK_CUSPARSE_CSRGEAM2_ORACLE_H

typedef struct {
    double real;
    double imag;
} nvk_cusparse_oracle_complex;

int nvk_cusparse_csrgeam2_oracle(
    int rows, int base_a, const int *row_a, const int *col_a,
    const nvk_cusparse_oracle_complex *values_a,
    int base_b, const int *row_b, const int *col_b,
    const nvk_cusparse_oracle_complex *values_b,
    int base_c, const nvk_cusparse_oracle_complex *alpha,
    const nvk_cusparse_oracle_complex *beta,
    int *row_c, int *col_c, nvk_cusparse_oracle_complex *values_c,
    int output_capacity);

#endif
