#include "bsrsv2_abi.h"

using u32 = unsigned int;
using u64 = unsigned long long;

extern "C" __global__ void nvk_cusparse_bsrsv2_analysis(
    const nvk_cusparse_bsrsv2_params params) {
  if (blockIdx.x != 0 || threadIdx.x != 0)
    return;
  nvk_cusparse_bsrsv2_state *state =
      (nvk_cusparse_bsrsv2_state *)(uintptr_t)params.buffer;
  int32_t *diagonal_blocks = (int32_t *)(uintptr_t)(
      params.buffer + params.diag_index_offset);
  const int *row_offsets = (const int *)(uintptr_t)params.row_offsets;
  const int *column_indices = (const int *)(uintptr_t)params.column_indices;
  state->structural_pivot = -1;
  state->numerical_pivot = -1;
  state->error = 0;
  state->reserved = 0;

  const long long base = (long long)params.index_base;
  const long long end = base + (long long)params.nnzb;
  if ((long long)row_offsets[0] != base ||
      (long long)row_offsets[params.mb] != end) {
    state->error = 1;
    return;
  }
  for (u32 row = 0; row < params.mb; ++row) {
    const long long first = (long long)row_offsets[row] - base;
    const long long last = (long long)row_offsets[row + 1] - base;
    if (first < 0 || last < first || last > (long long)params.nnzb) {
      state->error = 1;
      return;
    }
    diagonal_blocks[row] = -1;
    for (long long p = first; p < last; ++p) {
      const long long column = (long long)column_indices[p] - base;
      if (column < 0 || column >= (long long)params.mb) {
        state->error = 1;
        return;
      }
      if (column == (long long)row && diagonal_blocks[row] < 0)
        diagonal_blocks[row] = (int32_t)p;
    }
    if (params.diag_type == 0 && diagonal_blocks[row] < 0 &&
        state->structural_pivot < 0)
      state->structural_pivot =
          (int32_t)(params.index_base + row * params.block_dim);
  }
}

template <typename T>
static __attribute__((device)) T nvk_bsrsv2_block_value(
    const nvk_cusparse_bsrsv2_params params, u64 block, u32 row, u32 column) {
  const T *values = (const T *)(uintptr_t)params.block_values;
  const u64 block_area = (u64)params.block_dim * params.block_dim;
  const u32 stored_row = params.operation ? column : row;
  const u32 stored_column = params.operation ? row : column;
  const u64 within = params.direction == 0
      ? (u64)stored_row * params.block_dim + stored_column
      : (u64)stored_column * params.block_dim + stored_row;
  return values[block * block_area + within];
}

template <typename T>
static __attribute__((device)) void nvk_bsrsv2_solve_typed(
    const nvk_cusparse_bsrsv2_params params) {
  if (blockIdx.x != 0 || threadIdx.x != 0)
    return;
  nvk_cusparse_bsrsv2_state *state =
      (nvk_cusparse_bsrsv2_state *)(uintptr_t)params.buffer;
  if (state->error)
    return;
  const int32_t *diagonal_blocks = (const int32_t *)(uintptr_t)(
      params.buffer + params.diag_index_offset);
  const int *row_offsets = (const int *)(uintptr_t)params.row_offsets;
  const int *column_indices = (const int *)(uintptr_t)params.column_indices;
  const T *rhs = (const T *)(uintptr_t)params.rhs;
  T *solution = (T *)(uintptr_t)params.solution;
  T alpha = (T)params.alpha_host;
  if (params.alpha_is_device)
    alpha = *(const T *)(uintptr_t)params.alpha_device;
  T *work = (T *)(uintptr_t)(params.buffer + params.workspace_offset);
  T *diagonal = work;
  T *block_rhs = work + (u64)params.block_dim * params.block_dim;
  const u32 n = params.block_dim;
  const bool transpose = params.operation != 0;
  const bool effective_lower =
      (params.fill_mode == 0u) != transpose;
  const long long base = (long long)params.index_base;

  for (u32 step = 0; step < params.mb; ++step) {
    const u32 block_row = effective_lower ? step : params.mb - 1u - step;
    for (u32 local_row = 0; local_row < n; ++local_row)
      block_rhs[local_row] =
          alpha * rhs[(u64)block_row * n + local_row];

    /* BSR triangularity applies to block coordinates. Every value in each
       selected off-diagonal block contributes, including its upper/lower
       entries within the block. */
    for (u32 stored_row = 0; stored_row < params.mb; ++stored_row) {
      const long long first =
          (long long)row_offsets[stored_row] - base;
      const long long last =
          (long long)row_offsets[stored_row + 1u] - base;
      for (long long p = first; p < last; ++p) {
        const u32 stored_column =
            (u32)((long long)column_indices[p] - base);
        const u32 effective_row = transpose ? stored_column : stored_row;
        const u32 effective_column = transpose ? stored_row : stored_column;
        if (effective_row != block_row || effective_column == block_row ||
            (effective_lower ? effective_column > block_row
                             : effective_column < block_row))
          continue;
        for (u32 row = 0; row < n; ++row)
          for (u32 column = 0; column < n; ++column)
            block_rhs[row] -=
                nvk_bsrsv2_block_value<T>(params, (u64)p, row, column) *
                solution[(u64)effective_column * n + column];
      }
    }

    for (u32 row = 0; row < n; ++row)
      for (u32 column = 0; column < n; ++column) {
        T value = (T)0;
        const long long first =
            (long long)row_offsets[block_row] - base;
        const long long last =
            (long long)row_offsets[block_row + 1u] - base;
        for (long long p = first; p < last; ++p) {
          const u32 block_column =
              (u32)((long long)column_indices[p] - base);
          if (block_column == block_row)
            value += nvk_bsrsv2_block_value<T>(
                params, (u64)p, row, column);
        }
        if (params.diag_type == 1u && row == column)
          value = (T)1;
        diagonal[(u64)row * n + column] = value;
      }

    if (diagonal_blocks[block_row] < 0 && params.diag_type == 0u) {
      const int32_t pivot = (int32_t)(params.index_base + block_row * n);
      if (state->numerical_pivot < 0 || pivot < state->numerical_pivot)
        state->numerical_pivot = pivot;
      for (u32 row = 0; row < n; ++row)
        solution[(u64)block_row * n + row] = (T)0;
      continue;
    }

    bool singular = false;
    for (u32 pivot_column = 0; pivot_column < n; ++pivot_column) {
      u32 pivot_row = pivot_column;
      T pivot_magnitude = diagonal[(u64)pivot_row * n + pivot_column];
      pivot_magnitude = pivot_magnitude < (T)0 ? -pivot_magnitude
                                                : pivot_magnitude;
      for (u32 row = pivot_column + 1u; row < n; ++row) {
        T magnitude = diagonal[(u64)row * n + pivot_column];
        magnitude = magnitude < (T)0 ? -magnitude : magnitude;
        if (magnitude > pivot_magnitude) {
          pivot_magnitude = magnitude;
          pivot_row = row;
        }
      }
      if (pivot_magnitude == (T)0) {
        const int32_t pivot = (int32_t)(params.index_base +
                                        block_row * n + pivot_column);
        if (state->numerical_pivot < 0 || pivot < state->numerical_pivot)
          state->numerical_pivot = pivot;
        singular = true;
        break;
      }
      if (pivot_row != pivot_column) {
        for (u32 column = 0; column < n; ++column) {
          const u64 a = (u64)pivot_column * n + column;
          const u64 b = (u64)pivot_row * n + column;
          const T temporary = diagonal[a];
          diagonal[a] = diagonal[b];
          diagonal[b] = temporary;
        }
        const T temporary = block_rhs[pivot_column];
        block_rhs[pivot_column] = block_rhs[pivot_row];
        block_rhs[pivot_row] = temporary;
      }
      const T pivot = diagonal[(u64)pivot_column * n + pivot_column];
      for (u32 row = pivot_column + 1u; row < n; ++row) {
        const u64 row_base = (u64)row * n;
        const T factor = diagonal[row_base + pivot_column] / pivot;
        diagonal[row_base + pivot_column] = (T)0;
        for (u32 column = pivot_column + 1u; column < n; ++column)
          diagonal[row_base + column] -=
              factor * diagonal[(u64)pivot_column * n + column];
        block_rhs[row] -= factor * block_rhs[pivot_column];
      }
    }

    if (singular) {
      for (u32 row = 0; row < n; ++row)
        solution[(u64)block_row * n + row] = (T)0;
      continue;
    }
    for (u32 reverse = 0; reverse < n; ++reverse) {
      const u32 row = n - 1u - reverse;
      T value = block_rhs[row];
      for (u32 column = row + 1u; column < n; ++column)
        value -= diagonal[(u64)row * n + column] *
                 solution[(u64)block_row * n + column];
      solution[(u64)block_row * n + row] =
          value / diagonal[(u64)row * n + row];
    }
  }
}

extern "C" __global__ void nvk_cusparse_bsrsv2_solve_f32(
    const nvk_cusparse_bsrsv2_params params) {
  nvk_bsrsv2_solve_typed<float>(params);
}

extern "C" __global__ void nvk_cusparse_bsrsv2_solve_f64(
    const nvk_cusparse_bsrsv2_params params) {
  nvk_bsrsv2_solve_typed<double>(params);
}
