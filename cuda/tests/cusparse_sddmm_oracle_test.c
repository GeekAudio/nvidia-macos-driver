#include "cusparse_sddmm_oracle.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(c) do { if (!(c)) { \
    fprintf(stderr, "line %d: %s\n", __LINE__, #c); exit(EXIT_FAILURE); \
} } while (0)

int main(void)
{
    const double a[] = {1, 2, 3, 4, 5, 6}; /* row-major physical 3x2, A^T is 2x3 */
    const double b[] = {2, -1, 3, 4, 5, 2, -3, 1, 6, 0, 2, -2}; /* col-major 3x4 */
    const int64_t rows[] = {0, 1, 1};
    const int64_t columns[] = {1, 0, 3};
    const double initial[] = {0.5, -2.0, 1.25};
    double expected[3] = {0};
    nvk_sddmm_cpu_problem problem = {
        .rows = 2, .columns = 4, .shared = 3, .nonzeros = 3,
        .a_rows = 3, .a_columns = 2, .a_ld = 2,
        .b_rows = 3, .b_columns = 4, .b_ld = 3,
        .a_order = NVK_SDDMM_ROW_MAJOR, .b_order = NVK_SDDMM_COLUMN_MAJOR,
        .a_transpose = 1, .b_transpose = 0, .a = a, .b = b,
        .sparse_rows = rows, .sparse_columns = columns,
        .initial_values = initial, .alpha = 1.25, .beta = -0.5,
        .expected_values = expected
    };
    CHECK(nvk_cusparse_sddmm_cpu_oracle(&problem));
    CHECK(fabs(expected[0] - (1.25 * (1 * 4 + 3 * 5 + 5 * 2) - 0.25)) < 1e-12);
    CHECK(fabs(expected[1] - (1.25 * (2 * 2 + 4 * -1 + 6 * 3) + 1.0)) < 1e-12);
    CHECK(fabs(expected[2] - (1.25 * (2 * 0 + 4 * 2 + 6 * -2) - 0.625)) < 1e-12);
    problem.sparse_columns = (const int64_t[]){1, 0, 4};
    CHECK(!nvk_cusparse_sddmm_cpu_oracle(&problem));
    puts("cuSPARSE SDDMM independent CPU oracle: PASS");
    return 0;
}
