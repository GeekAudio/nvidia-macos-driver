#include "bsrsv2_complex_abi.h"

using u32 = unsigned int;
using u64 = unsigned long long;

template <typename R>
struct nvk_bsrsv2_complex {
  R real;
  R imag;
};

template <typename R>
static __attribute__((device)) nvk_bsrsv2_complex<R> nvk_bsrsv2_add(
    nvk_bsrsv2_complex<R> a, nvk_bsrsv2_complex<R> b) {
  return {a.real + b.real, a.imag + b.imag};
}

template <typename R>
static __attribute__((device)) nvk_bsrsv2_complex<R> nvk_bsrsv2_sub(
    nvk_bsrsv2_complex<R> a, nvk_bsrsv2_complex<R> b) {
  return {a.real - b.real, a.imag - b.imag};
}

template <typename R>
static __attribute__((device)) nvk_bsrsv2_complex<R> nvk_bsrsv2_mul(
    nvk_bsrsv2_complex<R> a, nvk_bsrsv2_complex<R> b) {
  return {a.real * b.real - a.imag * b.imag,
          a.real * b.imag + a.imag * b.real};
}

template <typename R>
static __attribute__((device)) nvk_bsrsv2_complex<R> nvk_bsrsv2_div(
    nvk_bsrsv2_complex<R> a, nvk_bsrsv2_complex<R> b) {
  const R abs_real = b.real < (R)0 ? -b.real : b.real;
  const R abs_imag = b.imag < (R)0 ? -b.imag : b.imag;
  if (abs_real >= abs_imag) {
    const R ratio = b.imag / b.real;
    const R denominator = b.real + b.imag * ratio;
    return {(a.real + a.imag * ratio) / denominator,
            (a.imag - a.real * ratio) / denominator};
  }
  const R ratio = b.real / b.imag;
  const R denominator = b.imag + b.real * ratio;
  return {(a.real * ratio + a.imag) / denominator,
          (a.imag * ratio - a.real) / denominator};
}

template <typename R>
static __attribute__((device)) R nvk_bsrsv2_abs_component(R value) {
  return value < (R)0 ? -value : value;
}

template <typename R>
static __attribute__((device)) bool nvk_bsrsv2_magnitude_greater(
    nvk_bsrsv2_complex<R> a, nvk_bsrsv2_complex<R> b) {
  R scale = nvk_bsrsv2_abs_component(a.real);
  const R a_imag = nvk_bsrsv2_abs_component(a.imag);
  const R b_real = nvk_bsrsv2_abs_component(b.real);
  const R b_imag = nvk_bsrsv2_abs_component(b.imag);
  if (a_imag > scale)
    scale = a_imag;
  if (b_real > scale)
    scale = b_real;
  if (b_imag > scale)
    scale = b_imag;
  if (scale == (R)0)
    return false;
  const R ar = a.real / scale;
  const R ai = a.imag / scale;
  const R br = b.real / scale;
  const R bi = b.imag / scale;
  return ar * ar + ai * ai > br * br + bi * bi;
}

template <typename R>
static __attribute__((device)) bool nvk_bsrsv2_is_zero(
    nvk_bsrsv2_complex<R> value) {
  return value.real == (R)0 && value.imag == (R)0;
}

template <typename R>
static __attribute__((device)) nvk_bsrsv2_complex<R> nvk_bsrsv2_block_value(
    const nvk_cusparse_bsrsv2_complex_params params, u64 block, u32 row,
    u32 column) {
  const nvk_bsrsv2_complex<R> *values =
      (const nvk_bsrsv2_complex<R> *)(uintptr_t)params.block_values;
  const u32 stored_row = params.operation ? column : row;
  const u32 stored_column = params.operation ? row : column;
  const u64 block_area = (u64)params.block_dim * params.block_dim;
  const u64 within = params.direction == 0
      ? (u64)stored_row * params.block_dim + stored_column
      : (u64)stored_column * params.block_dim + stored_row;
  nvk_bsrsv2_complex<R> value = values[block * block_area + within];
  if (params.operation == 2u)
    value.imag = -value.imag;
  return value;
}

template <typename R>
static __attribute__((device)) void nvk_bsrsv2_complex_solve(
    const nvk_cusparse_bsrsv2_complex_params params) {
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
  const nvk_bsrsv2_complex<R> *rhs =
      (const nvk_bsrsv2_complex<R> *)(uintptr_t)params.rhs;
  nvk_bsrsv2_complex<R> *solution =
      (nvk_bsrsv2_complex<R> *)(uintptr_t)params.solution;
  nvk_bsrsv2_complex<R> alpha = {
      (R)params.alpha_real, (R)params.alpha_imag};
  if (params.alpha_is_device)
    alpha = *(const nvk_bsrsv2_complex<R> *)(uintptr_t)params.alpha_device;
  nvk_bsrsv2_complex<R> *work = (nvk_bsrsv2_complex<R> *)(uintptr_t)(
      params.buffer + params.workspace_offset);
  nvk_bsrsv2_complex<R> *diagonal = work;
  nvk_bsrsv2_complex<R> *block_rhs = work +
      (u64)params.block_dim * params.block_dim;
  const u32 n = params.block_dim;
  const bool transpose = params.operation != 0u;
  const bool effective_lower = (params.fill_mode == 0u) != transpose;
  const long long base = (long long)params.index_base;

  for (u32 step = 0; step < params.mb; ++step) {
    const u32 block_row = effective_lower ? step : params.mb - 1u - step;
    for (u32 row = 0; row < n; ++row)
      block_rhs[row] = nvk_bsrsv2_mul(alpha,
          rhs[(u64)block_row * n + row]);

    for (u32 stored_row = 0; stored_row < params.mb; ++stored_row) {
      const long long first = (long long)row_offsets[stored_row] - base;
      const long long last = (long long)row_offsets[stored_row + 1u] - base;
      for (long long p = first; p < last; ++p) {
        const u32 stored_column = (u32)(
            (long long)column_indices[p] - base);
        const u32 effective_row = transpose ? stored_column : stored_row;
        const u32 effective_column = transpose ? stored_row : stored_column;
        if (effective_row != block_row || effective_column == block_row ||
            (effective_lower ? effective_column > block_row
                             : effective_column < block_row))
          continue;
        for (u32 row = 0; row < n; ++row)
          for (u32 column = 0; column < n; ++column) {
            const nvk_bsrsv2_complex<R> product = nvk_bsrsv2_mul(
                nvk_bsrsv2_block_value<R>(params, (u64)p, row, column),
                solution[(u64)effective_column * n + column]);
            block_rhs[row] = nvk_bsrsv2_sub(block_rhs[row], product);
          }
      }
    }

    for (u32 row = 0; row < n; ++row)
      for (u32 column = 0; column < n; ++column) {
        nvk_bsrsv2_complex<R> value = {(R)0, (R)0};
        const long long first = (long long)row_offsets[block_row] - base;
        const long long last = (long long)row_offsets[block_row + 1u] - base;
        for (long long p = first; p < last; ++p) {
          if ((long long)column_indices[p] - base == block_row)
            value = nvk_bsrsv2_add(value,
                nvk_bsrsv2_block_value<R>(params, (u64)p, row, column));
        }
        if (params.diag_type == 1u && row == column)
          value = {(R)1, (R)0};
        diagonal[(u64)row * n + column] = value;
      }

    if (diagonal_blocks[block_row] < 0 && params.diag_type == 0u) {
      const int32_t pivot = (int32_t)(params.index_base + block_row * n);
      if (state->numerical_pivot < 0 || pivot < state->numerical_pivot)
        state->numerical_pivot = pivot;
      for (u32 row = 0; row < n; ++row)
        solution[(u64)block_row * n + row] = {(R)0, (R)0};
      continue;
    }

    bool singular = false;
    for (u32 pivot_column = 0; pivot_column < n; ++pivot_column) {
      u32 pivot_row = pivot_column;
      nvk_bsrsv2_complex<R> pivot_value =
          diagonal[(u64)pivot_row * n + pivot_column];
      for (u32 row = pivot_column + 1u; row < n; ++row) {
        const nvk_bsrsv2_complex<R> candidate =
            diagonal[(u64)row * n + pivot_column];
        if (nvk_bsrsv2_magnitude_greater(candidate, pivot_value)) {
          pivot_value = candidate;
          pivot_row = row;
        }
      }
      if (nvk_bsrsv2_is_zero(pivot_value)) {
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
          const R temporary_real = diagonal[a].real;
          const R temporary_imag = diagonal[a].imag;
          diagonal[a].real = diagonal[b].real;
          diagonal[a].imag = diagonal[b].imag;
          diagonal[b].real = temporary_real;
          diagonal[b].imag = temporary_imag;
        }
        const R temporary_real = block_rhs[pivot_column].real;
        const R temporary_imag = block_rhs[pivot_column].imag;
        block_rhs[pivot_column].real = block_rhs[pivot_row].real;
        block_rhs[pivot_column].imag = block_rhs[pivot_row].imag;
        block_rhs[pivot_row].real = temporary_real;
        block_rhs[pivot_row].imag = temporary_imag;
      }
      const nvk_bsrsv2_complex<R> pivot =
          diagonal[(u64)pivot_column * n + pivot_column];
      for (u32 row = pivot_column + 1u; row < n; ++row) {
        const u64 row_base = (u64)row * n;
        const nvk_bsrsv2_complex<R> factor =
            nvk_bsrsv2_div(diagonal[row_base + pivot_column], pivot);
        diagonal[row_base + pivot_column] = {(R)0, (R)0};
        for (u32 column = pivot_column + 1u; column < n; ++column) {
          const nvk_bsrsv2_complex<R> product = nvk_bsrsv2_mul(factor,
              diagonal[(u64)pivot_column * n + column]);
          diagonal[row_base + column] = nvk_bsrsv2_sub(
              diagonal[row_base + column], product);
        }
        block_rhs[row] = nvk_bsrsv2_sub(block_rhs[row],
            nvk_bsrsv2_mul(factor, block_rhs[pivot_column]));
      }
    }

    if (singular) {
      for (u32 row = 0; row < n; ++row)
        solution[(u64)block_row * n + row] = {(R)0, (R)0};
      continue;
    }
    for (u32 reverse = 0; reverse < n; ++reverse) {
      const u32 row = n - 1u - reverse;
      nvk_bsrsv2_complex<R> value = block_rhs[row];
      for (u32 column = row + 1u; column < n; ++column)
        value = nvk_bsrsv2_sub(value, nvk_bsrsv2_mul(
            diagonal[(u64)row * n + column],
            solution[(u64)block_row * n + column]));
      solution[(u64)block_row * n + row] = nvk_bsrsv2_div(
          value, diagonal[(u64)row * n + row]);
    }
  }
}

extern "C" __global__ void nvk_cusparse_bsrsv2_solve_c32(
    const nvk_cusparse_bsrsv2_complex_params params) {
  nvk_bsrsv2_complex_solve<float>(params);
}

extern "C" __global__ void nvk_cusparse_bsrsv2_solve_c64(
    const nvk_cusparse_bsrsv2_complex_params params) {
  nvk_bsrsv2_complex_solve<double>(params);
}
