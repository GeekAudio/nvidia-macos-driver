#include "cusparse_spsm_oracle.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(c) do { if (!(c)) { \
    fprintf(stderr, "line %d: %s\n", __LINE__, #c); exit(EXIT_FAILURE); \
} } while (0)

int main(void)
{
    const int64_t offsets[] = {0, 1, 3, 6};
    const int64_t indices[] = {0, 0, 1, 0, 1, 2};
    const double values[] = {2, 1, 3, -1, 2, 4};
    const double b[] = {2, 4, 6, 1, -2, 3}; /* column-major 3x2 */
    double solution[6] = {0};
    nvk_spsm_cpu_problem p = {
        .rows = 3, .rhs_count = 2, .nnz = 6, .index_base = 0,
        .lower = 1, .unit_diagonal = 0,
        .offsets = offsets, .indices = indices, .a_values = values,
        .b_values = b, .b_rows = 3, .b_columns = 2, .b_ld = 3,
        .b_order = NVK_SPSM_COLUMN_MAJOR, .alpha = 0.75,
        .solution = solution, .solution_ld = 3
    };
    CHECK(nvk_cusparse_spsm_cpu_oracle(&p));
    CHECK(fabs(solution[0] - 0.75) < 1e-12);
    CHECK(fabs(solution[1] - 0.75) < 1e-12);
    CHECK(fabs(solution[2] - 0.9375) < 1e-12);
    CHECK(fabs(solution[3] - 0.375) < 1e-12);
    CHECK(fabs(solution[4] - (-0.625)) < 1e-12);
    CHECK(fabs(solution[5] - 0.96875) < 1e-12);

    p.transpose_a = 1;
    p.transpose_b = 1;
    p.b_rows = 2;
    p.b_columns = 3;
    p.b_ld = 5;
    p.b_order = NVK_SPSM_ROW_MAJOR;
    const double b_transposed[] = {2, 4, 6, 99, 99, 1, -2, 3, 99, 99};
    p.b_values = b_transposed;
    for (size_t i = 0; i < 6; ++i)
        solution[i] = 0.0;
    CHECK(nvk_cusparse_spsm_cpu_oracle(&p));
    CHECK(fabs(solution[0] - 1.1875) < 1e-12);
    CHECK(fabs(solution[1] - 0.25) < 1e-12);
    CHECK(fabs(solution[2] - 1.125) < 1e-12);
    CHECK(fabs(solution[3] - 1.09375) < 1e-12);
    CHECK(fabs(solution[4] - (-0.875)) < 1e-12);
    CHECK(fabs(solution[5] - 0.5625) < 1e-12);
    p.b_rows = 3;
    CHECK(!nvk_cusparse_spsm_cpu_oracle(&p));
    puts("cuSPARSE SpSM independent CPU oracle: PASS");
    return 0;
}
