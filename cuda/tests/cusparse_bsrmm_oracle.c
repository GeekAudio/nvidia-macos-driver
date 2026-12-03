#include "cusparse_bsrmm_oracle.h"

static double bsr_value(const nvk_bsrmm_cpu_problem *p,
                        int64_t row, int64_t column)
{
    const int64_t block_row = row / p->block_dim;
    const int64_t block_column = column / p->block_dim;
    const int64_t local_row = row % p->block_dim;
    const int64_t local_column = column % p->block_dim;
    double sum = 0.0;
    for (int64_t position = p->row_offsets[block_row] - p->index_base;
         position < p->row_offsets[block_row + 1] - p->index_base; ++position) {
        if (p->column_indices[position] - p->index_base != block_column)
            continue;
        const int64_t local = p->direction == NVK_BSRMM_ROW_BLOCKS
            ? local_row * p->block_dim + local_column
            : local_column * p->block_dim + local_row;
        sum += p->block_values[position * p->block_dim * p->block_dim + local];
    }
    return sum;
}

static double b_value(const nvk_bsrmm_cpu_problem *p,
                      int64_t inner, int column)
{
    return p->transpose_b
        ? p->matrix_b[inner * p->leading_dimension_b + column]
        : p->matrix_b[(int64_t)column * p->leading_dimension_b + inner];
}

int nvk_cusparse_bsrmm_cpu_oracle(const nvk_bsrmm_cpu_problem *p)
{
    if (!p || p->block_rows < 0 || p->block_columns < 0 ||
        p->block_dim <= 1 || p->block_nnz < 0 || p->n < 0 ||
        (p->index_base != 0 && p->index_base != 1) ||
        (p->direction != NVK_BSRMM_ROW_BLOCKS &&
         p->direction != NVK_BSRMM_COLUMN_BLOCKS) ||
        (p->transpose_a != 0 && p->transpose_a != 1) ||
        (p->transpose_b != 0 && p->transpose_b != 1) ||
        !p->row_offsets || (p->block_nnz &&
         (!p->column_indices || !p->block_values)))
        return 0;

    const int64_t m = p->block_rows * p->block_dim;
    const int64_t k = p->block_columns * p->block_dim;
    const int64_t output_rows = p->transpose_a ? k : m;
    const int64_t inner = p->transpose_a ? m : k;
    const int64_t b_rows = p->transpose_b ? p->n : inner;
    if (p->leading_dimension_b < (p->transpose_b ? p->n : inner) ||
        p->leading_dimension_c < output_rows ||
        (p->n && inner && !p->matrix_b) ||
        (p->n && output_rows && !p->matrix_c))
        return 0;

    if (p->row_offsets[0] != p->index_base ||
        p->row_offsets[p->block_rows] != p->block_nnz + p->index_base)
        return 0;
    for (int64_t row = 0; row < p->block_rows; ++row) {
        if (p->row_offsets[row] < p->index_base ||
            p->row_offsets[row + 1] < p->row_offsets[row] ||
            p->row_offsets[row + 1] > p->block_nnz + p->index_base)
            return 0;
    }
    for (int64_t position = 0; position < p->block_nnz; ++position) {
        const int64_t column = p->column_indices[position] - p->index_base;
        if (column < 0 || column >= p->block_columns)
            return 0;
    }

    for (int64_t row = 0; row < output_rows; ++row) {
        for (int column = 0; column < p->n; ++column) {
            double sum = 0.0;
            for (int64_t q = 0; q < inner; ++q) {
                const int64_t source_row = p->transpose_a ? q : row;
                const int64_t source_column = p->transpose_a ? row : q;
                sum += bsr_value(p, source_row, source_column) * b_value(p, q, column);
            }
            const int64_t output = (int64_t)column * p->leading_dimension_c + row;
            p->matrix_c[output] = p->alpha * sum + p->beta * p->matrix_c[output];
        }
    }
    (void)b_rows;
    return 1;
}
