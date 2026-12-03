#include "cusparse_bsrsv2_oracle.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

static int bsrsv2_value_index(const nvk_bsrsv2_cpu_problem *p, int64_t block,
                              int row, int column, size_t *index)
{
  const int transpose = p->operation != 0;
  const int stored_row = transpose ? column : row;
  const int stored_column = transpose ? row : column;
  const size_t within = p->direction == 0
      ? (size_t)stored_row * (size_t)p->block_dim + (size_t)stored_column
      : (size_t)stored_column * (size_t)p->block_dim + (size_t)stored_row;
  const size_t area = (size_t)p->block_dim * (size_t)p->block_dim;
  if ((uint64_t)block > (SIZE_MAX - within) / area)
    return 0;
  *index = (size_t)block * area + within;
  return 1;
}

static int bsrsv2_validate(const nvk_bsrsv2_cpu_problem *p)
{
  if (!p || p->mb <= 0 || p->nnzb < 0 || p->block_dim <= 0 ||
      (p->index_base != 0 && p->index_base != 1) ||
      p->direction < 0 || p->direction > 1 ||
      p->operation < 0 || p->operation > 2 ||
      p->fill_mode < 0 || p->fill_mode > 1 ||
      p->diag_type < 0 || p->diag_type > 1 || !p->row_offsets ||
      !p->rhs || !p->solution || (p->nnzb &&
          (!p->column_indices || !p->block_values)) ||
      (int64_t)p->mb * p->block_dim > INT_MAX ||
      p->row_offsets[0] != p->index_base ||
      (int64_t)p->row_offsets[p->mb] !=
          (int64_t)p->index_base + p->nnzb)
    return 0;

  for (int row = 0; row < p->mb; ++row) {
    const int64_t first = (int64_t)p->row_offsets[row] - p->index_base;
    const int64_t last = (int64_t)p->row_offsets[row + 1] - p->index_base;
    if (first < 0 || last < first || last > p->nnzb)
      return 0;
    for (int64_t block = first; block < last; ++block) {
      const int64_t column =
          (int64_t)p->column_indices[block] - p->index_base;
      if (column < 0 || column >= p->mb)
        return 0;
    }
  }
  return 1;
}

int nvk_cusparse_bsrsv2_cpu_oracle(nvk_bsrsv2_cpu_problem *p)
{
  if (!bsrsv2_validate(p))
    return 0;

  const int n = p->block_dim;
  const int transpose = p->operation != 0;
  const int lower = (p->fill_mode == 0) != transpose;
  const size_t area = (size_t)n * (size_t)n;
  double *diagonal = calloc(area, sizeof(*diagonal));
  double *block_rhs = calloc((size_t)n, sizeof(*block_rhs));
  if (!diagonal || !block_rhs) {
    free(diagonal);
    free(block_rhs);
    return 0;
  }

  p->structural_pivot = -1;
  p->numerical_pivot = -1;
  const int base = p->index_base;
  for (int step = 0; step < p->mb; ++step) {
    const int block_row = lower ? step : p->mb - 1 - step;
    for (int row = 0; row < n; ++row)
      block_rhs[row] = p->alpha * p->rhs[(size_t)block_row * n + row];

    for (int stored_row = 0; stored_row < p->mb; ++stored_row) {
      const int64_t first = (int64_t)p->row_offsets[stored_row] - base;
      const int64_t last = (int64_t)p->row_offsets[stored_row + 1] - base;
      for (int64_t block = first; block < last; ++block) {
        const int stored_column = p->column_indices[block] - base;
        const int effective_row = transpose ? stored_column : stored_row;
        const int effective_column = transpose ? stored_row : stored_column;
        if (effective_row != block_row || effective_column == block_row ||
            (lower ? effective_column > block_row
                   : effective_column < block_row))
          continue;
        for (int row = 0; row < n; ++row) {
          for (int column = 0; column < n; ++column) {
            size_t value_index = 0;
            if (!bsrsv2_value_index(p, block, row, column, &value_index)) {
              free(diagonal);
              free(block_rhs);
              return 0;
            }
            block_rhs[row] -= p->block_values[value_index] *
                p->solution[(size_t)effective_column * n + column];
          }
        }
      }
    }

    for (size_t i = 0; i < area; ++i)
      diagonal[i] = 0.0;
    int has_diagonal_block = 0;
    const int64_t first = (int64_t)p->row_offsets[block_row] - base;
    const int64_t last = (int64_t)p->row_offsets[block_row + 1] - base;
    for (int64_t block = first; block < last; ++block) {
      if (p->column_indices[block] - base != block_row)
        continue;
      has_diagonal_block = 1;
      for (int row = 0; row < n; ++row) {
        for (int column = 0; column < n; ++column) {
          size_t value_index = 0;
          if (!bsrsv2_value_index(p, block, row, column, &value_index)) {
            free(diagonal);
            free(block_rhs);
            return 0;
          }
          diagonal[(size_t)row * n + column] +=
              p->block_values[value_index];
        }
      }
    }

    if (!has_diagonal_block && p->diag_type == 0) {
      const int pivot = base + block_row * n;
      if (p->structural_pivot < 0 || pivot < p->structural_pivot)
        p->structural_pivot = pivot;
      for (int row = 0; row < n; ++row)
        p->solution[(size_t)block_row * n + row] = 0.0;
      continue;
    }
    if (p->diag_type == 1) {
      for (int row = 0; row < n; ++row)
        diagonal[(size_t)row * n + row] = 1.0;
    }

    int singular = 0;
    for (int pivot_column = 0; pivot_column < n; ++pivot_column) {
      int pivot_row = pivot_column;
      double pivot_magnitude = fabs(
          diagonal[(size_t)pivot_row * n + pivot_column]);
      for (int row = pivot_column + 1; row < n; ++row) {
        const double magnitude =
            fabs(diagonal[(size_t)row * n + pivot_column]);
        if (magnitude > pivot_magnitude) {
          pivot_magnitude = magnitude;
          pivot_row = row;
        }
      }
      if (pivot_magnitude == 0.0) {
        const int pivot = base + block_row * n + pivot_column;
        if (p->numerical_pivot < 0 || pivot < p->numerical_pivot)
          p->numerical_pivot = pivot;
        singular = 1;
        break;
      }
      if (pivot_row != pivot_column) {
        for (int column = 0; column < n; ++column) {
          const size_t a = (size_t)pivot_column * n + column;
          const size_t b = (size_t)pivot_row * n + column;
          const double temporary = diagonal[a];
          diagonal[a] = diagonal[b];
          diagonal[b] = temporary;
        }
        const double temporary = block_rhs[pivot_column];
        block_rhs[pivot_column] = block_rhs[pivot_row];
        block_rhs[pivot_row] = temporary;
      }
      const double pivot = diagonal[(size_t)pivot_column * n + pivot_column];
      for (int row = pivot_column + 1; row < n; ++row) {
        const size_t row_base = (size_t)row * n;
        const double factor = diagonal[row_base + pivot_column] / pivot;
        diagonal[row_base + pivot_column] = 0.0;
        for (int column = pivot_column + 1; column < n; ++column)
          diagonal[row_base + column] -= factor *
              diagonal[(size_t)pivot_column * n + column];
        block_rhs[row] -= factor * block_rhs[pivot_column];
      }
    }

    if (singular) {
      for (int row = 0; row < n; ++row)
        p->solution[(size_t)block_row * n + row] = 0.0;
      continue;
    }
    for (int reverse = 0; reverse < n; ++reverse) {
      const int row = n - 1 - reverse;
      double value = block_rhs[row];
      for (int column = row + 1; column < n; ++column)
        value -= diagonal[(size_t)row * n + column] *
            p->solution[(size_t)block_row * n + column];
      p->solution[(size_t)block_row * n + row] =
          value / diagonal[(size_t)row * n + row];
    }
  }

  free(diagonal);
  free(block_rhs);
  return 1;
}
