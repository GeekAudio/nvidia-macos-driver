#include "cusparse_sddmm_oracle.h"

#include <math.h>

static int valid_dense(int64_t rows, int64_t columns, int64_t ld,
                       nvk_sddmm_order order, const double *values)
{
    if (rows < 0 || columns < 0 || ld < 0 ||
        (order != NVK_SDDMM_ROW_MAJOR && order != NVK_SDDMM_COLUMN_MAJOR))
        return 0;
    if (ld < (order == NVK_SDDMM_ROW_MAJOR ? columns : rows))
        return 0;
    const uint64_t major = (uint64_t)(order == NVK_SDDMM_ROW_MAJOR ? rows : columns);
    if (major && (uint64_t)ld > SIZE_MAX / major)
        return 0;
    if (rows && columns && !values)
        return 0;
    return 1;
}

static double dense_at(const double *values, int64_t ld,
                       nvk_sddmm_order order, int64_t row, int64_t column)
{
    const size_t index = order == NVK_SDDMM_ROW_MAJOR
        ? (size_t)row * (size_t)ld + (size_t)column
        : (size_t)column * (size_t)ld + (size_t)row;
    return values[index];
}

int nvk_cusparse_sddmm_cpu_oracle(const nvk_sddmm_cpu_problem *p)
{
    if (!p || p->rows < 0 || p->columns < 0 || p->shared < 0 ||
        p->nonzeros < 0 || (p->nonzeros &&
            (!p->sparse_rows || !p->sparse_columns ||
             !p->initial_values || !p->expected_values)))
        return 0;
    if (!valid_dense(p->a_rows, p->a_columns, p->a_ld, p->a_order, p->a) ||
        !valid_dense(p->b_rows, p->b_columns, p->b_ld, p->b_order, p->b))
        return 0;
    const int64_t m = p->a_transpose ? p->a_columns : p->a_rows;
    const int64_t ka = p->a_transpose ? p->a_rows : p->a_columns;
    const int64_t kb = p->b_transpose ? p->b_columns : p->b_rows;
    const int64_t n = p->b_transpose ? p->b_rows : p->b_columns;
    if (m != p->rows || n != p->columns || ka != kb || ka != p->shared)
        return 0;

    for (int64_t position = 0; position < p->nonzeros; ++position) {
        const int64_t row = p->sparse_rows[position];
        const int64_t column = p->sparse_columns[position];
        if (row < 0 || row >= p->rows || column < 0 || column >= p->columns)
            return 0;
        double sum = 0.0, compensation = 0.0;
        if (p->alpha != 0.0) {
            for (int64_t inner = 0; inner < p->shared; ++inner) {
                const int64_t ar = p->a_transpose ? inner : row;
                const int64_t ac = p->a_transpose ? row : inner;
                const int64_t br = p->b_transpose ? column : inner;
                const int64_t bc = p->b_transpose ? inner : column;
                const double product = dense_at(p->a, p->a_ld, p->a_order, ar, ac) *
                                       dense_at(p->b, p->b_ld, p->b_order, br, bc);
                const double term = product - compensation;
                const double total = sum + term;
                compensation = isfinite(total) ? (total - sum) - term : 0.0;
                sum = total;
            }
        }
        const double prior = p->beta == 0.0 ? 0.0 : p->beta * p->initial_values[position];
        p->expected_values[position] = p->alpha * sum + prior;
    }
    return 1;
}
