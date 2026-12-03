#include "spsv_abi.h"

#include <stdint.h>

static __device__ __forceinline__ int64_t read_index(uint64_t address,
                                                       uint64_t position,
                                                       uint32_t wide)
{
    if (wide)
        return ((const int64_t *)(uintptr_t)address)[position];
    return ((const int32_t *)(uintptr_t)address)[position];
}

template <typename T, typename Params>
static __device__ __attribute__((always_inline)) inline void solve(const Params &params,
                                                                   T alpha)
{
    const bool lower = (params.fill_mode == 0u) != (params.transpose != 0u);
    const T *values = (const T *)(uintptr_t)params.values;
    const T *x = (const T *)(uintptr_t)params.x;
    T *y = (T *)(uintptr_t)params.y;

    for (uint64_t step = 0; step < params.rows; ++step) {
        const uint64_t row = lower ? step : params.rows - 1u - step;
        const int64_t first_signed = read_index(params.row_offsets, row,
                                                params.offsets_64);
        const int64_t last_signed = read_index(params.row_offsets, row + 1u,
                                               params.offsets_64);
        if (first_signed < (int64_t)params.index_base ||
            last_signed < first_signed ||
            (uint64_t)(last_signed - (int64_t)params.index_base) > params.nonzeros) {
            y[row] = T(0) / T(0);
            continue;
        }

        const uint64_t first = (uint64_t)(first_signed - (int64_t)params.index_base);
        const uint64_t last = (uint64_t)(last_signed - (int64_t)params.index_base);
        T sum = alpha * x[row];
        T diagonal = T(0);

        if (!params.transpose) {
            for (uint64_t position = first; position < last; ++position) {
                const int64_t column_signed = read_index(params.column_indices,
                                                          position,
                                                          params.indices_64);
                if (column_signed < (int64_t)params.index_base)
                    continue;
                const uint64_t column = (uint64_t)(column_signed -
                                                   (int64_t)params.index_base);
                if (column >= params.rows)
                    continue;
                if (column == row) {
                    diagonal += values[position];
                } else if ((lower && column < row) || (!lower && column > row)) {
                    sum -= values[position] * y[column];
                }
            }
        } else {
            // The transposed matrix is column access over CSR storage. This
            // deliberately small SpSV path scans rows serially so every
            // dependent value has been produced before it is consumed.
            for (uint64_t source_row = 0; source_row < params.rows; ++source_row) {
                const int64_t source_first_signed = read_index(params.row_offsets,
                                                               source_row,
                                                               params.offsets_64);
                const int64_t source_last_signed = read_index(params.row_offsets,
                                                              source_row + 1u,
                                                              params.offsets_64);
                if (source_first_signed < (int64_t)params.index_base ||
                    source_last_signed < source_first_signed ||
                    (uint64_t)(source_last_signed - (int64_t)params.index_base) >
                        params.nonzeros)
                    continue;
                const uint64_t source_first = (uint64_t)(source_first_signed -
                                                         (int64_t)params.index_base);
                const uint64_t source_last = (uint64_t)(source_last_signed -
                                                        (int64_t)params.index_base);
                for (uint64_t position = source_first; position < source_last; ++position) {
                    const int64_t column_signed = read_index(params.column_indices,
                                                              position,
                                                              params.indices_64);
                    if (column_signed != (int64_t)row + (int64_t)params.index_base)
                        continue;
                    if (source_row == row) {
                        diagonal += values[position];
                    } else if ((lower && source_row < row) ||
                               (!lower && source_row > row)) {
                        sum -= values[position] * y[source_row];
                    }
                }
            }
        }

        if (params.diagonal_type == 0u)
            sum /= diagonal;
        y[row] = sum;
    }
}

extern "C" __global__ void
nvk_cusparse_spsv_host(nvk_cusparse_spsv_host_params params)
{
    if (blockIdx.x || threadIdx.x || blockIdx.y || blockIdx.z)
        return;
    if (params.use_fp64)
        solve<double>(params, params.alpha);
    else
        solve<float>(params, (float)params.alpha);
}

extern "C" __global__ void
nvk_cusparse_spsv_device(nvk_cusparse_spsv_device_params params)
{
    if (blockIdx.x || threadIdx.x || blockIdx.y || blockIdx.z)
        return;
    if (params.use_fp64) {
        const double alpha = *(const double *)(uintptr_t)params.alpha;
        solve<double>(params, alpha);
    } else {
        const float alpha = *(const float *)(uintptr_t)params.alpha;
        solve<float>(params, alpha);
    }
}
