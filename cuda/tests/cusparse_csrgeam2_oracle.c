#include "cusparse_csrgeam2_oracle.h"

#include <limits.h>
#include <stddef.h>

static nvk_cusparse_oracle_complex multiply(
    nvk_cusparse_oracle_complex left,
    nvk_cusparse_oracle_complex right)
{
    return (nvk_cusparse_oracle_complex){
        left.real * right.real - left.imag * right.imag,
        left.real * right.imag + left.imag * right.real
    };
}

static nvk_cusparse_oracle_complex add(
    nvk_cusparse_oracle_complex left,
    nvk_cusparse_oracle_complex right)
{
    return (nvk_cusparse_oracle_complex){
        left.real + right.real, left.imag + right.imag
    };
}

int nvk_cusparse_csrgeam2_oracle(
    int rows, int base_a, const int *row_a, const int *col_a,
    const nvk_cusparse_oracle_complex *values_a,
    int base_b, const int *row_b, const int *col_b,
    const nvk_cusparse_oracle_complex *values_b,
    int base_c, const nvk_cusparse_oracle_complex *alpha,
    const nvk_cusparse_oracle_complex *beta,
    int *row_c, int *col_c, nvk_cusparse_oracle_complex *values_c,
    int output_capacity)
{
    if (rows < 0 || (base_a != 0 && base_a != 1) ||
        (base_b != 0 && base_b != 1) || (base_c != 0 && base_c != 1) ||
        !row_a || !row_b || !row_c || !alpha || !beta || output_capacity < 0)
        return -1;
    const int nnz_a = row_a[rows] - base_a;
    const int nnz_b = row_b[rows] - base_b;
    if (nnz_a < 0 || nnz_b < 0 || (nnz_a && (!col_a || !values_a)) ||
        (nnz_b && (!col_b || !values_b)))
        return -1;

    row_c[0] = base_c;
    int output = 0;
    for (int row = 0; row < rows; ++row) {
        int a = row_a[row] - base_a;
        const int a_end = row_a[row + 1] - base_a;
        int b = row_b[row] - base_b;
        const int b_end = row_b[row + 1] - base_b;
        if (a < 0 || a_end < a || a_end > nnz_a ||
            b < 0 || b_end < b || b_end > nnz_b)
            return -1;
        while (a < a_end && b < b_end) {
            const int column_a = col_a[a] - base_a;
            const int column_b = col_b[b] - base_b;
            if (output >= output_capacity)
                return -1;
            if (column_a == column_b) {
                col_c[output] = column_a + base_c;
                values_c[output] = add(multiply(*alpha, values_a[a]),
                                       multiply(*beta, values_b[b]));
                ++a;
                ++b;
            } else if (column_a < column_b) {
                col_c[output] = column_a + base_c;
                values_c[output] = multiply(*alpha, values_a[a]);
                ++a;
            } else {
                col_c[output] = column_b + base_c;
                values_c[output] = multiply(*beta, values_b[b]);
                ++b;
            }
            ++output;
        }
        while (a < a_end) {
            if (output >= output_capacity)
                return -1;
            col_c[output] = col_a[a] - base_a + base_c;
            values_c[output] = multiply(*alpha, values_a[a]);
            ++a;
            ++output;
        }
        while (b < b_end) {
            if (output >= output_capacity)
                return -1;
            col_c[output] = col_b[b] - base_b + base_c;
            values_c[output] = multiply(*beta, values_b[b]);
            ++b;
            ++output;
        }
        if (output > INT_MAX - base_c)
            return -1;
        row_c[row + 1] = output + base_c;
    }
    return output;
}
