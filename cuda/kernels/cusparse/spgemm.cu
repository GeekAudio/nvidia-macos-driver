#include "spgemm_abi.h"

#include <stdint.h>

enum { NVK_SPGEMM_MAX_PRODUCTS = 16777216 };

static __device__ __attribute__((always_inline)) inline int64_t read_index(
    uint64_t address, uint64_t position, uint32_t wide)
{
    if (wide)
        return ((const int64_t *)(uintptr_t)address)[position];
    return ((const int32_t *)(uintptr_t)address)[position];
}

static __device__ __attribute__((always_inline)) inline void write_index(
    uint64_t address, uint64_t position, uint32_t wide, int64_t value)
{
    if (wide)
        ((int64_t *)(uintptr_t)address)[position] = value;
    else
        ((int32_t *)(uintptr_t)address)[position] = (int32_t)value;
}

static __device__ __attribute__((always_inline)) inline float spgemm_scalar(
    uint64_t address, float value)
{
    if (address)
        asm volatile("ld.global.f32 %0, [%1];" : "=f"(value) : "l"(address) : "memory");
    return value;
}

static __device__ __attribute__((always_inline)) inline double spgemm_scalar(
    uint64_t address, double value)
{
    if (address)
        asm volatile("ld.global.f64 %0, [%1];" : "=d"(value) : "l"(address) : "memory");
    return value;
}

static __device__ __attribute__((always_inline)) inline bool valid_csr(
    uint64_t offsets, uint64_t indices, uint64_t rows, uint64_t columns,
    uint64_t nonzeros, uint32_t offsets_64, uint32_t indices_64,
    uint32_t base)
{
    if (!offsets || (nonzeros && !indices))
        return false;
    int64_t previous = read_index(offsets, 0, offsets_64);
    if (previous != (int64_t)base)
        return false;
    for (uint64_t row = 0; row < rows; ++row) {
        const int64_t end = read_index(offsets, row + 1u, offsets_64);
        if (end < previous || end < (int64_t)base ||
            (uint64_t)(end - (int64_t)base) > nonzeros)
            return false;
        const uint64_t first_position = (uint64_t)(previous - (int64_t)base);
        const uint64_t end_position = (uint64_t)(end - (int64_t)base);
        for (uint64_t position = first_position; position < end_position; ++position) {
            const int64_t column = read_index(indices, position, indices_64);
            if (column < (int64_t)base ||
                (uint64_t)(column - (int64_t)base) >= columns)
                return false;
        }
        previous = end;
    }
    return previous == (int64_t)(nonzeros + base);
}

template <typename T>
static __device__ __attribute__((always_inline)) inline void spgemm(
    const nvk_cusparse_spgemm_params &p)
{
    if (blockIdx.x || threadIdx.x || blockIdx.y || blockIdx.z)
        return;

    nvk_cusparse_spgemm_state *state =
        (nvk_cusparse_spgemm_state *)(uintptr_t)p.state;
    uint64_t *row_counts = (uint64_t *)(uintptr_t)p.row_counts;
    if (p.phase == NVK_SPGEMM_COUNT) {
        state->status = 0;
        state->products = 0;
    }

    if (!valid_csr(p.a_offsets, p.a_indices, p.rows, p.shared, p.a_nnz,
                   p.a_offset_64, p.a_index_64, p.a_base)) {
        state->status = 1;
        return;
    }
    if (!valid_csr(p.b_offsets, p.b_indices, p.shared, p.columns, p.b_nnz,
                   p.b_offset_64, p.b_index_64, p.b_base)) {
        state->status = 2;
        return;
    }

    const T alpha = spgemm_scalar(p.alpha_device, (T)p.alpha);
    const T beta = spgemm_scalar(p.beta_device, (T)p.beta);
    if (beta != T(0) &&
        ((p.c_nnz && !p.c_offsets) ||
         (p.c_offsets && !valid_csr(p.c_offsets, p.c_indices, p.rows, p.columns,
                                    p.c_nnz, p.c_offset_64, p.c_index_64, p.c_base)))) {
        state->status = 3;
        return;
    }
    if (p.phase == NVK_SPGEMM_EMIT &&
        (!p.output_offsets || (row_counts[p.rows] &&
         (!p.output_indices || !p.output_values)))) {
        state->status = 4;
        return;
    }

    uint64_t product_count = 0;
    if (alpha != T(0)) {
        for (uint64_t row = 0; row < p.rows; ++row) {
            const uint64_t first = (uint64_t)(read_index(p.a_offsets, row,
                p.a_offset_64) - (int64_t)p.a_base);
            const uint64_t last = (uint64_t)(read_index(p.a_offsets, row + 1u,
                p.a_offset_64) - (int64_t)p.a_base);
            for (uint64_t position = first; position < last; ++position) {
                const uint64_t inner = (uint64_t)(read_index(p.a_indices, position,
                    p.a_index_64) - (int64_t)p.a_base);
                const uint64_t b_first = (uint64_t)(read_index(p.b_offsets, inner,
                    p.b_offset_64) - (int64_t)p.b_base);
                const uint64_t b_last = (uint64_t)(read_index(p.b_offsets, inner + 1u,
                    p.b_offset_64) - (int64_t)p.b_base);
                if (UINT64_MAX - product_count < b_last - b_first ||
                    product_count + (b_last - b_first) > NVK_SPGEMM_MAX_PRODUCTS) {
                    state->status = 5;
                    return;
                }
                product_count += b_last - b_first;
            }
        }
    }

    if (p.phase == NVK_SPGEMM_COUNT) {
        uint64_t output_count = 0;
        row_counts[0] = 0;
        for (uint64_t row = 0; row < p.rows; ++row) {
            for (uint64_t column = 0; column < p.columns; ++column)
                ((uint32_t *)(uintptr_t)p.marker)[column] = 0;

            if (alpha != T(0)) {
                const uint64_t first = (uint64_t)(read_index(p.a_offsets, row,
                    p.a_offset_64) - (int64_t)p.a_base);
                const uint64_t last = (uint64_t)(read_index(p.a_offsets, row + 1u,
                    p.a_offset_64) - (int64_t)p.a_base);
                for (uint64_t position = first; position < last; ++position) {
                    const uint64_t inner = (uint64_t)(read_index(p.a_indices, position,
                        p.a_index_64) - (int64_t)p.a_base);
                    const uint64_t b_first = (uint64_t)(read_index(p.b_offsets, inner,
                        p.b_offset_64) - (int64_t)p.b_base);
                    const uint64_t b_last = (uint64_t)(read_index(p.b_offsets, inner + 1u,
                        p.b_offset_64) - (int64_t)p.b_base);
                    for (uint64_t b_position = b_first; b_position < b_last; ++b_position) {
                        const uint64_t column = (uint64_t)(read_index(p.b_indices,
                            b_position, p.b_index_64) - (int64_t)p.b_base);
                        ((uint32_t *)(uintptr_t)p.marker)[column] = 1;
                    }
                }
            }
            if (beta != T(0) && p.c_offsets) {
                const uint64_t first = (uint64_t)(read_index(p.c_offsets, row,
                    p.c_offset_64) - (int64_t)p.c_base);
                const uint64_t last = (uint64_t)(read_index(p.c_offsets, row + 1u,
                    p.c_offset_64) - (int64_t)p.c_base);
                for (uint64_t position = first; position < last; ++position) {
                    const uint64_t column = (uint64_t)(read_index(p.c_indices,
                        position, p.c_index_64) - (int64_t)p.c_base);
                    ((uint32_t *)(uintptr_t)p.marker)[column] = 1;
                }
            }

            uint64_t row_count = 0;
            for (uint64_t column = 0; column < p.columns; ++column)
                row_count += ((uint32_t *)(uintptr_t)p.marker)[column] != 0;
            if (UINT64_MAX - output_count < row_count) {
                state->status = 5;
                return;
            }
            output_count += row_count;
            row_counts[row + 1u] = output_count;
        }
        state->products = (int64_t)product_count;
        return;
    }

    for (uint64_t row = 0; row < p.rows; ++row) {
        for (uint64_t column = 0; column < p.columns; ++column)
            ((uint32_t *)(uintptr_t)p.marker)[column] = 0;

        if (alpha != T(0)) {
            const uint64_t first = (uint64_t)(read_index(p.a_offsets, row,
                p.a_offset_64) - (int64_t)p.a_base);
            const uint64_t last = (uint64_t)(read_index(p.a_offsets, row + 1u,
                p.a_offset_64) - (int64_t)p.a_base);
            for (uint64_t position = first; position < last; ++position) {
                const uint64_t inner = (uint64_t)(read_index(p.a_indices, position,
                    p.a_index_64) - (int64_t)p.a_base);
                const uint64_t b_first = (uint64_t)(read_index(p.b_offsets, inner,
                    p.b_offset_64) - (int64_t)p.b_base);
                const uint64_t b_last = (uint64_t)(read_index(p.b_offsets, inner + 1u,
                    p.b_offset_64) - (int64_t)p.b_base);
                for (uint64_t b_position = b_first; b_position < b_last; ++b_position) {
                    const uint64_t column = (uint64_t)(read_index(p.b_indices,
                        b_position, p.b_index_64) - (int64_t)p.b_base);
                    ((uint32_t *)(uintptr_t)p.marker)[column] = 1;
                }
            }
        }
        if (beta != T(0) && p.c_offsets) {
            const uint64_t first = (uint64_t)(read_index(p.c_offsets, row,
                p.c_offset_64) - (int64_t)p.c_base);
            const uint64_t last = (uint64_t)(read_index(p.c_offsets, row + 1u,
                p.c_offset_64) - (int64_t)p.c_base);
            for (uint64_t position = first; position < last; ++position) {
                const uint64_t column = (uint64_t)(read_index(p.c_indices,
                    position, p.c_index_64) - (int64_t)p.c_base);
                ((uint32_t *)(uintptr_t)p.marker)[column] = 1;
            }
        }

        const uint64_t row_start = row_counts[row];
        const uint64_t row_end = row_counts[row + 1u];
        write_index(p.output_offsets, row, p.c_offset_64,
                    (int64_t)(row_start + p.c_base));
        uint64_t output_position = row_start;
        for (uint64_t column = 0; column < p.columns; ++column) {
            if (!((uint32_t *)(uintptr_t)p.marker)[column])
                continue;
            T sum = T(0), compensation = T(0);
            if (alpha != T(0)) {
                const uint64_t first = (uint64_t)(read_index(p.a_offsets, row,
                    p.a_offset_64) - (int64_t)p.a_base);
                const uint64_t last = (uint64_t)(read_index(p.a_offsets, row + 1u,
                    p.a_offset_64) - (int64_t)p.a_base);
                for (uint64_t position = first; position < last; ++position) {
                    const uint64_t inner = (uint64_t)(read_index(p.a_indices, position,
                        p.a_index_64) - (int64_t)p.a_base);
                    const uint64_t b_first = (uint64_t)(read_index(p.b_offsets, inner,
                        p.b_offset_64) - (int64_t)p.b_base);
                    const uint64_t b_last = (uint64_t)(read_index(p.b_offsets, inner + 1u,
                        p.b_offset_64) - (int64_t)p.b_base);
                    const T a_value = ((const T *)(uintptr_t)p.a_values)[position];
                    for (uint64_t b_position = b_first; b_position < b_last; ++b_position) {
                        const uint64_t other_column = (uint64_t)(read_index(p.b_indices,
                            b_position, p.b_index_64) - (int64_t)p.b_base);
                        if (other_column != column)
                            continue;
                        const T term = a_value * ((const T *)(uintptr_t)p.b_values)[b_position];
                        const T adjusted = term - compensation;
                        const T total = sum + adjusted;
                        compensation = __builtin_isfinite(total) ? (total - sum) - adjusted : T(0);
                        sum = total;
                    }
                }
            }
            T prior = T(0);
            if (beta != T(0) && p.c_offsets) {
                const uint64_t first = (uint64_t)(read_index(p.c_offsets, row,
                    p.c_offset_64) - (int64_t)p.c_base);
                const uint64_t last = (uint64_t)(read_index(p.c_offsets, row + 1u,
                    p.c_offset_64) - (int64_t)p.c_base);
                for (uint64_t position = first; position < last; ++position) {
                    const uint64_t other_column = (uint64_t)(read_index(p.c_indices,
                        position, p.c_index_64) - (int64_t)p.c_base);
                    if (other_column == column)
                        prior += ((const T *)(uintptr_t)p.c_values)[position];
                }
            }
            write_index(p.output_indices, output_position, p.c_index_64,
                        (int64_t)(column + p.c_base));
            ((T *)(uintptr_t)p.output_values)[output_position] = alpha * sum + beta * prior;
            ++output_position;
        }
        if (output_position != row_end) {
            state->status = 6;
            return;
        }
    }
    write_index(p.output_offsets, p.rows, p.c_offset_64,
                (int64_t)(row_counts[p.rows] + p.c_base));
    state->status = 0;
}

extern "C" __global__ void nvk_cusparse_spgemm(nvk_cusparse_spgemm_params params)
{
    if (params.use_fp64)
        spgemm<double>(params);
    else
        spgemm<float>(params);
}
