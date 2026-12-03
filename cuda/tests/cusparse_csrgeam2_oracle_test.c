#include "cusparse_csrgeam2_oracle.h"

#include <math.h>
#include <stdio.h>

static int close_value(nvk_cusparse_oracle_complex actual,
                       nvk_cusparse_oracle_complex expected)
{
    return fabs(actual.real - expected.real) < 1e-12 &&
           fabs(actual.imag - expected.imag) < 1e-12;
}

static int same_ints(const int *actual, const int *expected, int count,
                     const char *label)
{
    for (int i = 0; i < count; ++i) {
        if (actual[i] != expected[i]) {
            fprintf(stderr, "%s[%d]: expected %d, got %d\n", label, i,
                    expected[i], actual[i]);
            return 0;
        }
    }
    return 1;
}

static int test_mixed_bases_and_complex_values(void)
{
    enum { ROWS = 3, NNZ_A = 4, NNZ_B = 4, CAPACITY = 8 };
    const int row_a[ROWS + 1] = {0, 2, 2, 4};
    const int col_a[NNZ_A] = {0, 3, 1, 3};
    const int row_b[ROWS + 1] = {1, 2, 4, 5};
    const int col_b[NNZ_B] = {2, 1, 5, 4};
    const nvk_cusparse_oracle_complex values_a[NNZ_A] = {
        {1, 0}, {2, 0}, {3, 0}, {4, 0}
    };
    const nvk_cusparse_oracle_complex values_b[NNZ_B] = {
        {5, 0}, {6, 0}, {7, 0}, {8, 0}
    };
    const nvk_cusparse_oracle_complex alpha = {2, -1};
    const nvk_cusparse_oracle_complex beta = {0.5, 0.25};
    const int expected_row[ROWS + 1] = {1, 4, 6, 8};
    const int expected_col[7] = {1, 2, 4, 1, 5, 2, 4};
    const nvk_cusparse_oracle_complex expected_values[7] = {
        {2, -1}, {2.5, 1.25}, {4, -2},
        {3, 1.5}, {3.5, 1.75}, {6, -3}, {12, -2}
    };
    int row_c[ROWS + 1], col_c[CAPACITY];
    nvk_cusparse_oracle_complex values_c[CAPACITY];
    int count = nvk_cusparse_csrgeam2_oracle(ROWS, 0, row_a, col_a, values_a,
        1, row_b, col_b, values_b, 1, &alpha, &beta,
        row_c, col_c, values_c, CAPACITY);
    if (count != 7 || !same_ints(row_c, expected_row, ROWS + 1, "mixed row") ||
        !same_ints(col_c, expected_col, count, "mixed column"))
        return 0;
    for (int i = 0; i < count; ++i) {
        if (!close_value(values_c[i], expected_values[i])) {
            fprintf(stderr, "mixed value[%d] mismatch\n", i);
            return 0;
        }
    }

    const nvk_cusparse_oracle_complex zero = {0, 0};
    const nvk_cusparse_oracle_complex one = {1, 0};
    count = nvk_cusparse_csrgeam2_oracle(ROWS, 0, row_a, col_a, values_a,
        1, row_b, col_b, values_b, 1, &zero, &one,
        row_c, col_c, values_c, CAPACITY);
    if (count != 7 || !same_ints(row_c, expected_row, ROWS + 1, "zero-alpha row") ||
        !same_ints(col_c, expected_col, count, "zero-alpha pattern"))
        return 0;
    return 1;
}

static int test_sorted_duplicate_multiplicity(void)
{
    const int row_a[2] = {0, 3};
    const int col_a[3] = {1, 1, 3};
    const int row_b[2] = {0, 4};
    const int col_b[4] = {1, 1, 1, 2};
    const nvk_cusparse_oracle_complex values_a[3] = {
        {1, 0}, {2, 0}, {4, 0}
    };
    const nvk_cusparse_oracle_complex values_b[4] = {
        {10, 0}, {20, 0}, {30, 0}, {40, 0}
    };
    const nvk_cusparse_oracle_complex one = {1, 0};
    const int expected_row[2] = {0, 5};
    const int expected_col[5] = {1, 1, 1, 2, 3};
    const double expected_value[5] = {11, 22, 30, 40, 4};
    int row_c[2], col_c[5];
    nvk_cusparse_oracle_complex values_c[5];
    const int count = nvk_cusparse_csrgeam2_oracle(1,
        0, row_a, col_a, values_a, 0, row_b, col_b, values_b,
        0, &one, &one, row_c, col_c, values_c, 5);
    if (count != 5 || !same_ints(row_c, expected_row, 2, "duplicate row") ||
        !same_ints(col_c, expected_col, 5, "duplicate columns"))
        return 0;
    for (int i = 0; i < count; ++i) {
        const nvk_cusparse_oracle_complex expected = {expected_value[i], 0};
        if (!close_value(values_c[i], expected)) {
            fprintf(stderr, "duplicate value[%d] mismatch\n", i);
            return 0;
        }
    }
    return 1;
}

static int test_empty_matrix(void)
{
    const int row_a[1] = {0};
    const int row_b[1] = {1};
    const nvk_cusparse_oracle_complex one = {1, 0};
    int row_c[1] = {-1};
    const int count = nvk_cusparse_csrgeam2_oracle(0,
        0, row_a, NULL, NULL, 1, row_b, NULL, NULL,
        1, &one, &one, row_c, NULL, NULL, 0);
    return count == 0 && row_c[0] == 1;
}

int main(void)
{
    if (!test_mixed_bases_and_complex_values() ||
        !test_sorted_duplicate_multiplicity() || !test_empty_matrix())
        return 1;
    puts("CSRGEAM2 CPU oracle passed mixed bases, sorted duplicates, complex values, zero scalars, and empty shapes");
    return 0;
}
