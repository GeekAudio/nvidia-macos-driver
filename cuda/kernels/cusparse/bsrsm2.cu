#include "bsrsm2_abi.h"

using u32 = unsigned int;
using u64 = unsigned long long;

struct nvk_bsrsm2_c32 {
  float x;
  float y;
};

struct nvk_bsrsm2_c64 {
  double x;
  double y;
};

static __device__ nvk_bsrsm2_c32 operator+(nvk_bsrsm2_c32 a,
                                           nvk_bsrsm2_c32 b) {
  return {a.x + b.x, a.y + b.y};
}

static __device__ nvk_bsrsm2_c32 operator-(nvk_bsrsm2_c32 a,
                                           nvk_bsrsm2_c32 b) {
  return {a.x - b.x, a.y - b.y};
}

static __device__ nvk_bsrsm2_c32 operator*(nvk_bsrsm2_c32 a,
                                           nvk_bsrsm2_c32 b) {
  return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}

static __device__ nvk_bsrsm2_c32 operator/(nvk_bsrsm2_c32 a,
                                           nvk_bsrsm2_c32 b) {
  const float abs_x = b.x < 0.0f ? -b.x : b.x;
  const float abs_y = b.y < 0.0f ? -b.y : b.y;
  if (abs_x >= abs_y) {
    const float ratio = b.y / b.x;
    const float denominator = b.x + b.y * ratio;
    return {(a.x + a.y * ratio) / denominator,
            (a.y - a.x * ratio) / denominator};
  }
  const float ratio = b.x / b.y;
  const float denominator = b.y + b.x * ratio;
  return {(a.x * ratio + a.y) / denominator,
          (a.y * ratio - a.x) / denominator};
}

static __device__ nvk_bsrsm2_c64 operator+(nvk_bsrsm2_c64 a,
                                           nvk_bsrsm2_c64 b) {
  return {a.x + b.x, a.y + b.y};
}

static __device__ nvk_bsrsm2_c64 operator-(nvk_bsrsm2_c64 a,
                                           nvk_bsrsm2_c64 b) {
  return {a.x - b.x, a.y - b.y};
}

static __device__ nvk_bsrsm2_c64 operator*(nvk_bsrsm2_c64 a,
                                           nvk_bsrsm2_c64 b) {
  return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}

static __device__ nvk_bsrsm2_c64 operator/(nvk_bsrsm2_c64 a,
                                           nvk_bsrsm2_c64 b) {
  const double abs_x = b.x < 0.0 ? -b.x : b.x;
  const double abs_y = b.y < 0.0 ? -b.y : b.y;
  if (abs_x >= abs_y) {
    const double ratio = b.y / b.x;
    const double denominator = b.x + b.y * ratio;
    return {(a.x + a.y * ratio) / denominator,
            (a.y - a.x * ratio) / denominator};
  }
  const double ratio = b.x / b.y;
  const double denominator = b.y + b.x * ratio;
  return {(a.x * ratio + a.y) / denominator,
          (a.y * ratio - a.x) / denominator};
}

template <typename T>
static __device__ double nvk_bsrsm2_magnitude(T value) {
  const double magnitude = (double)value;
  return magnitude < 0.0 ? -magnitude : magnitude;
}

static __device__ double nvk_bsrsm2_magnitude(nvk_bsrsm2_c32 value) {
  const double signed_x = (double)value.x;
  const double signed_y = (double)value.y;
  const double x = signed_x < 0.0 ? -signed_x : signed_x;
  const double y = signed_y < 0.0 ? -signed_y : signed_y;
  const double high = x > y ? x : y;
  const double low = x > y ? y : x;
  return high == 0.0 ? 0.0 : high *
      __builtin_sqrt(1.0 + (low / high) * (low / high));
}

static __device__ double nvk_bsrsm2_magnitude(nvk_bsrsm2_c64 value) {
  const double x = value.x < 0.0 ? -value.x : value.x;
  const double y = value.y < 0.0 ? -value.y : value.y;
  const double high = x > y ? x : y;
  const double low = x > y ? y : x;
  return high == 0.0 ? 0.0 : high *
      __builtin_sqrt(1.0 + (low / high) * (low / high));
}

template <typename T>
__device__ T nvk_bsrsm2_zero() {
  return (T)0;
}

template <>
__device__ nvk_bsrsm2_c32 nvk_bsrsm2_zero<nvk_bsrsm2_c32>() {
  return {0.0f, 0.0f};
}

template <>
__device__ nvk_bsrsm2_c64 nvk_bsrsm2_zero<nvk_bsrsm2_c64>() {
  return {0.0, 0.0};
}

template <typename T>
__device__ T nvk_bsrsm2_one() {
  return (T)1;
}

template <>
__device__ nvk_bsrsm2_c32 nvk_bsrsm2_one<nvk_bsrsm2_c32>() {
  return {1.0f, 0.0f};
}

template <>
__device__ nvk_bsrsm2_c64 nvk_bsrsm2_one<nvk_bsrsm2_c64>() {
  return {1.0, 0.0};
}

static __device__ nvk_bsrsm2_c32 nvk_bsrsm2_conjugate(
    nvk_bsrsm2_c32 value) {
  return {value.x, -value.y};
}

static __device__ nvk_bsrsm2_c64 nvk_bsrsm2_conjugate(
    nvk_bsrsm2_c64 value) {
  return {value.x, -value.y};
}

template <typename T>
static __device__ T nvk_bsrsm2_conjugate(T value) {
  return value;
}

template <typename T>
static __device__ T nvk_bsrsm2_block_value(
    const nvk_cusparse_bsrsm2_params &params, u64 block, u32 row,
    u32 column) {
  const T *values = (const T *)(uintptr_t)params.block_values;
  const u64 block_area = (u64)params.block_dim * params.block_dim;
  const u64 within = params.direction == 0
      ? (u64)row * params.block_dim + column
      : (u64)column * params.block_dim + row;
  return values[block * block_area + within];
}

template <typename T>
static __device__ T nvk_bsrsm2_load_rhs(
    const nvk_cusparse_bsrsm2_params &params, u64 row, u64 column) {
  const T *rhs = (const T *)(uintptr_t)params.rhs;
  const u64 offset = params.trans_x == 0
      ? column * params.ldb + row
      : row * params.ldb + column;
  const T value = rhs[offset];
  return params.trans_x == 2 ? nvk_bsrsm2_conjugate(value) : value;
}

template <typename T>
static __device__ void nvk_bsrsm2_store_solution(
    const nvk_cusparse_bsrsm2_params &params, u64 row, u64 column,
    T value) {
  T *solution = (T *)(uintptr_t)params.solution;
  const u64 offset = params.trans_x == 0
      ? column * params.ldx + row
      : row * params.ldx + column;
  solution[offset] = params.trans_x == 2
      ? nvk_bsrsm2_conjugate(value)
      : value;
}

template <typename T>
static __device__ void nvk_bsrsm2_swap(T *values, u64 a, u64 b) {
  const T temporary = values[a];
  values[a] = values[b];
  values[b] = temporary;
}

static __device__ void nvk_bsrsm2_swap(nvk_bsrsm2_c32 *values, u64 a, u64 b) {
  const float real = values[a].x;
  const float imag = values[a].y;
  values[a].x = values[b].x;
  values[a].y = values[b].y;
  values[b].x = real;
  values[b].y = imag;
}

static __device__ void nvk_bsrsm2_swap(nvk_bsrsm2_c64 *values, u64 a, u64 b) {
  const double real = values[a].x;
  const double imag = values[a].y;
  values[a].x = values[b].x;
  values[a].y = values[b].y;
  values[b].x = real;
  values[b].y = imag;
}

static __device__ void nvk_bsrsm2_record_numerical_pivot(
    nvk_cusparse_bsrsm2_state *state, int32_t pivot) {
  if (state->numerical_pivot < 0 || pivot < state->numerical_pivot)
    state->numerical_pivot = pivot;
}

template <typename T>
static __attribute__((always_inline)) __device__ T nvk_bsrsm2_alpha(
    const nvk_cusparse_bsrsm2_params &params) {
  if (params.alpha_is_device)
    return *(const T *)(uintptr_t)params.alpha_device;
  const volatile double *host_alpha = &params.alpha_host_real;
  return (T)*host_alpha;
}

template <>
__device__ nvk_bsrsm2_c32 nvk_bsrsm2_alpha<nvk_bsrsm2_c32>(
    const nvk_cusparse_bsrsm2_params &params) {
  if (params.alpha_is_device)
    return *(const nvk_bsrsm2_c32 *)(uintptr_t)params.alpha_device;
  const volatile double *host_real = &params.alpha_host_real;
  const volatile double *host_imag = &params.alpha_host_imag;
  return {(float)*host_real, (float)*host_imag};
}

template <>
__device__ nvk_bsrsm2_c64 nvk_bsrsm2_alpha<nvk_bsrsm2_c64>(
    const nvk_cusparse_bsrsm2_params &params) {
  if (params.alpha_is_device)
    return *(const nvk_bsrsm2_c64 *)(uintptr_t)params.alpha_device;
  const volatile double *host_real = &params.alpha_host_real;
  const volatile double *host_imag = &params.alpha_host_imag;
  return {*host_real, *host_imag};
}

extern "C" __global__ void nvk_cusparse_bsrsm2_analysis(
    const nvk_cusparse_bsrsm2_params params) {
  if (blockIdx.x != 0 || threadIdx.x != 0)
    return;
  nvk_cusparse_bsrsm2_state *state =
      (nvk_cusparse_bsrsm2_state *)(uintptr_t)params.buffer;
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
    const long long last = (long long)row_offsets[row + 1u] - base;
    if (first < 0 || last < first || last > (long long)params.nnzb) {
      state->error = 1;
      return;
    }
    diagonal_blocks[row] = -1;
    bool diagonal_found = false;
    for (long long p = first; p < last; ++p) {
      const long long column = (long long)column_indices[p] - base;
      if (column < 0 || column >= (long long)params.mb) {
        state->error = 1;
        return;
      }
      if (column == (long long)row) {
        diagonal_found = true;
        if (diagonal_blocks[row] < 0)
          diagonal_blocks[row] = (int32_t)p;
      }
    }
    if (params.diag_type == 0 && !diagonal_found &&
        state->structural_pivot < 0)
      state->structural_pivot =
          (int32_t)(params.index_base + row * params.block_dim);
  }
}

template <typename T>
static __attribute__((device)) void nvk_cusparse_bsrsm2_solve_typed(
    const nvk_cusparse_bsrsm2_params &params) {
  if (blockIdx.x != 0 || threadIdx.x != 0)
    return;
  nvk_cusparse_bsrsm2_state *state =
      (nvk_cusparse_bsrsm2_state *)(uintptr_t)params.buffer;
  if (state->error)
    return;

  const int *row_offsets = (const int *)(uintptr_t)params.row_offsets;
  const int *column_indices = (const int *)(uintptr_t)params.column_indices;
  const int32_t *diagonal_blocks = (const int32_t *)(uintptr_t)(
      params.buffer + params.diag_index_offset);
  T *workspace = (T *)(uintptr_t)(params.buffer + params.workspace_offset);
  T *diagonal = workspace;
  T *block_rhs = workspace + (u64)params.block_dim * params.block_dim;
  const T alpha = nvk_bsrsm2_alpha<T>(params);
  const long long base = (long long)params.index_base;
  const bool lower = params.fill_mode == 0;

  for (u32 step = 0; step < params.mb; ++step) {
    const u32 block_row = lower ? step : params.mb - 1u - step;
    const long long first = (long long)row_offsets[block_row] - base;
    const long long last = (long long)row_offsets[block_row + 1u] - base;
    const bool diagonal_found = diagonal_blocks[block_row] >= 0;

    for (u32 rhs_column = 0; rhs_column < params.n; ++rhs_column) {
      for (u32 row = 0; row < params.block_dim; ++row) {
        const u64 global_row = (u64)block_row * params.block_dim + row;
        block_rhs[row] = alpha * nvk_bsrsm2_load_rhs<T>(
            params, global_row, rhs_column);
      }

      for (long long p = first; p < last; ++p) {
        const long long signed_column =
            (long long)column_indices[p] - base;
        if (signed_column == (long long)block_row ||
            (lower ? signed_column > (long long)block_row
                   : signed_column < (long long)block_row))
          continue;
        const u32 block_column = (u32)signed_column;
        for (u32 row = 0; row < params.block_dim; ++row) {
          T contribution = nvk_bsrsm2_zero<T>();
          for (u32 column = 0; column < params.block_dim; ++column) {
            const T solved = params.trans_x == 0
                ? ((const T *)(uintptr_t)params.solution)[
                      (u64)rhs_column * params.ldx +
                      (u64)block_column * params.block_dim + column]
                : ((const T *)(uintptr_t)params.solution)[
                      (u64)((u64)block_column * params.block_dim + column) *
                          params.ldx + rhs_column];
            contribution = contribution + nvk_bsrsm2_block_value<T>(
                params, (u64)p, row, column) * solved;
          }
          block_rhs[row] = block_rhs[row] - contribution;
        }
      }

      for (u32 row = 0; row < params.block_dim; ++row) {
        for (u32 column = 0; column < params.block_dim; ++column) {
          T value = nvk_bsrsm2_zero<T>();
          if (params.diag_type == 1u) {
            if (row == column)
              value = nvk_bsrsm2_one<T>();
          } else if (diagonal_found) {
            for (long long p = first; p < last; ++p) {
              if ((long long)column_indices[p] - base ==
                  (long long)block_row)
                value = value + nvk_bsrsm2_block_value<T>(
                    params, (u64)p, row, column);
            }
          }
          diagonal[(u64)row * params.block_dim + column] = value;
        }
      }

      bool singular = !diagonal_found && params.diag_type == 0u;
      u32 singular_column = 0;
      for (u32 pivot_column = 0;
           pivot_column < params.block_dim && !singular; ++pivot_column) {
        u32 pivot_row = pivot_column;
        double pivot_magnitude = nvk_bsrsm2_magnitude(
            diagonal[(u64)pivot_row * params.block_dim + pivot_column]);
        for (u32 row = pivot_column + 1u; row < params.block_dim; ++row) {
          const double magnitude = nvk_bsrsm2_magnitude(
              diagonal[(u64)row * params.block_dim + pivot_column]);
          if (magnitude > pivot_magnitude) {
            pivot_magnitude = magnitude;
            pivot_row = row;
          }
        }
        if (pivot_magnitude == 0.0) {
          singular = true;
          singular_column = pivot_column;
          break;
        }
        if (pivot_row != pivot_column) {
          for (u32 column = 0; column < params.block_dim; ++column) {
            const u64 a = (u64)pivot_column * params.block_dim + column;
            const u64 b = (u64)pivot_row * params.block_dim + column;
            nvk_bsrsm2_swap(diagonal, a, b);
          }
          nvk_bsrsm2_swap(block_rhs, pivot_column, pivot_row);
        }
        const T pivot = diagonal[(u64)pivot_column * params.block_dim +
                                 pivot_column];
        for (u32 row = pivot_column + 1u; row < params.block_dim; ++row) {
          const u64 row_base = (u64)row * params.block_dim;
          const u64 pivot_base = (u64)pivot_column * params.block_dim;
          const T factor = diagonal[row_base + pivot_column] / pivot;
          diagonal[row_base + pivot_column] = nvk_bsrsm2_zero<T>();
          for (u32 column = pivot_column + 1u;
               column < params.block_dim; ++column)
            diagonal[row_base + column] = diagonal[row_base + column] -
                factor * diagonal[pivot_base + column];
          block_rhs[row] = block_rhs[row] - factor * block_rhs[pivot_column];
        }
      }

      if (singular) {
        const int32_t pivot = (int32_t)(params.index_base +
            block_row * params.block_dim + singular_column);
        nvk_bsrsm2_record_numerical_pivot(state, pivot);
        for (u32 row = 0; row < params.block_dim; ++row)
          nvk_bsrsm2_store_solution<T>(
              params, (u64)block_row * params.block_dim + row, rhs_column,
              nvk_bsrsm2_zero<T>());
        continue;
      }

      for (u32 reverse = 0; reverse < params.block_dim; ++reverse) {
        const u32 row = params.block_dim - 1u - reverse;
        T value = block_rhs[row];
        for (u32 column = row + 1u; column < params.block_dim; ++column)
          value = value - diagonal[(u64)row * params.block_dim + column] *
                              block_rhs[column];
        block_rhs[row] = value /
            diagonal[(u64)row * params.block_dim + row];
      }
      for (u32 row = 0; row < params.block_dim; ++row)
        nvk_bsrsm2_store_solution<T>(
            params, (u64)block_row * params.block_dim + row, rhs_column,
            block_rhs[row]);
    }
  }
}

extern "C" __global__ void nvk_cusparse_bsrsm2_solve_f32(
    const nvk_cusparse_bsrsm2_params params) {
  nvk_cusparse_bsrsm2_solve_typed<float>(params);
}

extern "C" __global__ void nvk_cusparse_bsrsm2_solve_f64(
    const nvk_cusparse_bsrsm2_params params) {
  nvk_cusparse_bsrsm2_solve_typed<double>(params);
}

extern "C" __global__ void nvk_cusparse_bsrsm2_solve_c32(
    const nvk_cusparse_bsrsm2_params params) {
  nvk_cusparse_bsrsm2_solve_typed<nvk_bsrsm2_c32>(params);
}

extern "C" __global__ void nvk_cusparse_bsrsm2_solve_c64(
    const nvk_cusparse_bsrsm2_params params) {
  nvk_cusparse_bsrsm2_solve_typed<nvk_bsrsm2_c64>(params);
}
