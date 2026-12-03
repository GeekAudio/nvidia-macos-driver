#include "cusparse_bsrmm_oracle.h"

#include <math.h>
#include <stdio.h>

int main(void)
{
    /* A = [[1,2,3,4],[5,6,7,8]], with column-major 2x2 BSR blocks. */
    const int row_offsets[] = {1, 3};
    const int column_indices[] = {1, 2};
    const double block_values[] = {
        1, 5, 2, 6,
        3, 7, 4, 8
    };
    const double matrix_b[] = {
        1, 0, -1, 2, 91,
        3, 1, 4, -2, 92
    };
    double matrix_c[] = {2, 4, -771, 6, 8, -772};
    const double expected[] = {13, 30, -771, 21, 70, -772};
    nvk_bsrmm_cpu_problem problem = {
        .block_rows = 1, .block_columns = 2, .block_dim = 2,
        .block_nnz = 2, .index_base = 1, .n = 2,
        .direction = NVK_BSRMM_COLUMN_BLOCKS,
        .transpose_a = 0, .transpose_b = 0,
        .row_offsets = row_offsets, .column_indices = column_indices,
        .block_values = block_values, .matrix_b = matrix_b,
        .leading_dimension_b = 5, .alpha = 2.0, .beta = 0.5,
        .matrix_c = matrix_c, .leading_dimension_c = 3
    };

    if (!nvk_cusparse_bsrmm_cpu_oracle(&problem)) {
        fputs("BSRMM CPU oracle rejected valid fixture\n", stderr);
        return 1;
    }
    for (unsigned i = 0; i < sizeof(expected) / sizeof(expected[0]); ++i) {
        if (fabs(matrix_c[i] - expected[i]) > 1e-12) {
            fprintf(stderr, "BSRMM oracle[%u]=%.17g expected %.17g\n",
                    i, matrix_c[i], expected[i]);
            return 1;
        }
    }

    problem.leading_dimension_c = 1;
    if (nvk_cusparse_bsrmm_cpu_oracle(&problem)) {
        fputs("BSRMM CPU oracle accepted an undersized output stride\n", stderr);
        return 1;
    }
    puts("cuSPARSE BSRMM CPU oracle: PASS");
    return 0;
}
