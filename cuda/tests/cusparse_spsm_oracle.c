#include "cusparse_spsm_oracle.h"

#include <math.h>

static double dense_at(const double *values, int64_t ld,
                       nvk_spsm_order order, int64_t row, int64_t column)
{
    const size_t index = order == NVK_SPSM_ROW_MAJOR
        ? (size_t)row * (size_t)ld + (size_t)column
        : (size_t)column * (size_t)ld + (size_t)row;
    return values[index];
}

static int64_t rhs_row(const nvk_spsm_cpu_problem *p, int64_t rhs,
                       int64_t row)
{
    return p->transpose_b ? rhs : row;
}

static int64_t rhs_column(const nvk_spsm_cpu_problem *p, int64_t rhs,
                          int64_t row)
{
    return p->transpose_b ? row : rhs;
}

int nvk_cusparse_spsm_cpu_oracle(const nvk_spsm_cpu_problem *p)
{
    if (!p || p->rows < 0 || p->rhs_count < 0 || p->nnz < 0 ||
        (p->index_base != 0 && p->index_base != 1) ||
        (p->nnz && (!p->offsets || !p->indices || !p->a_values)) ||
        (p->rows && !p->offsets) ||
        (p->rows && p->rhs_count && (!p->b_values || !p->solution)) ||
        p->b_rows < 0 || p->b_columns < 0 || p->b_ld < 0 ||
        p->solution_ld < p->rows ||
        (p->b_order != NVK_SPSM_ROW_MAJOR &&
         p->b_order != NVK_SPSM_COLUMN_MAJOR))
        return 0;
    if ((!p->transpose_b &&
         (p->b_rows != p->rows || p->b_columns != p->rhs_count)) ||
        (p->transpose_b &&
         (p->b_rows != p->rhs_count || p->b_columns != p->rows)))
        return 0;
    if (p->b_ld < (p->b_order == NVK_SPSM_ROW_MAJOR
                   ? p->b_columns : p->b_rows))
        return 0;
    if (p->rows && (p->offsets[0] != p->index_base ||
        p->offsets[p->rows] != p->nnz + p->index_base))
        return 0;
    for (int64_t row = 0; row < p->rows; ++row) {
        if (p->offsets[row] < p->index_base ||
            p->offsets[row + 1] < p->offsets[row] ||
            p->offsets[row + 1] > p->nnz + p->index_base)
            return 0;
        for (int64_t i = p->offsets[row] - p->index_base;
             i < p->offsets[row + 1] - p->index_base; ++i) {
            const int64_t column = p->indices[i] - p->index_base;
            if (column < 0 || column >= p->rows)
                return 0;
        }
    }

    const int lower = (p->lower != 0) != (p->transpose_a != 0);
    for (int64_t rhs = 0; rhs < p->rhs_count; ++rhs) {
        for (int64_t step = 0; step < p->rows; ++step) {
            const int64_t row = lower ? step : p->rows - 1 - step;
            double sum = p->alpha * dense_at(p->b_values, p->b_ld,
                p->b_order, rhs_row(p, rhs, row), rhs_column(p, rhs, row));
            double diagonal = 0.0;
            if (!p->transpose_a) {
                for (int64_t i = p->offsets[row] - p->index_base;
                     i < p->offsets[row + 1] - p->index_base; ++i) {
                    const int64_t column = p->indices[i] - p->index_base;
                    if (column == row)
                        diagonal += p->a_values[i];
                    else if ((lower && column < row) ||
                             (!lower && column > row))
                        sum -= p->a_values[i] *
                               p->solution[rhs * p->solution_ld + column];
                }
            } else {
                for (int64_t source = 0; source < p->rows; ++source) {
                    for (int64_t i = p->offsets[source] - p->index_base;
                         i < p->offsets[source + 1] - p->index_base; ++i) {
                        const int64_t column = p->indices[i] - p->index_base;
                        if (column != row)
                            continue;
                        if (source == row)
                            diagonal += p->a_values[i];
                        else if ((lower && source < row) ||
                                 (!lower && source > row))
                            sum -= p->a_values[i] *
                                   p->solution[rhs * p->solution_ld + source];
                    }
                }
            }
            if (!p->unit_diagonal) {
                if (diagonal == 0.0 || !isfinite(diagonal))
                    return 0;
                sum /= diagonal;
            }
            p->solution[rhs * p->solution_ld + row] = sum;
        }
    }
    return 1;
}
