#include "sddmm_abi.h"
#include "sparse_device.cuh"

template <typename T>
DEVICE bool sparse_coordinate(const nvk_cusparse_sddmm_params &p,
                              uint64_t position, uint64_t *row,
                              uint64_t *column) {
    if (p.c_is_coo) {
        const int64_t raw_row = read_index(p.c_rows, position, p.indices_64);
        const int64_t raw_column = read_index(p.c_columns, position, p.indices_64);
        if (raw_row < p.index_base || raw_column < p.index_base)
            return false;
        *row = (uint64_t)(raw_row - p.index_base);
        *column = (uint64_t)(raw_column - p.index_base);
        return *row < p.rows && *column < p.columns;
    }

    const uint64_t target = position + p.index_base;
    uint64_t low = 0, high = p.rows + 1;
    while (low < high) {
        const uint64_t middle = low + (high - low) / 2;
        const int64_t offset = read_index(p.c_offsets, middle, p.offsets_64);
        if (offset < p.index_base)
            return false;
        if ((uint64_t)offset <= target)
            low = middle + 1;
        else
            high = middle;
    }
    if (low == 0 || low > p.rows)
        return false;
    const uint64_t candidate = low - 1;
    const int64_t first = read_index(p.c_offsets, candidate, p.offsets_64);
    const int64_t last = read_index(p.c_offsets, candidate + 1, p.offsets_64);
    if (first < p.index_base || last < first || (uint64_t)first > target ||
        (uint64_t)last <= target || (uint64_t)last > p.nonzeros + p.index_base)
        return false;
    const int64_t raw_column = read_index(p.c_columns, position, p.indices_64);
    if (raw_column < p.index_base)
        return false;
    *row = candidate;
    *column = (uint64_t)(raw_column - p.index_base);
    return *column < p.columns;
}

template <typename T>
DEVICE T dense_value(const T *values, uint64_t row, uint64_t column,
                     uint64_t row_stride, uint64_t column_stride) {
    return values[row * row_stride + column * column_stride];
}

template <typename T>
DEVICE void sddmm(const nvk_cusparse_sddmm_params &p) {
    const uint64_t start = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
    const T alpha = p.device_scalars
        ? scalar(p.alpha_device, (T)p.alpha) : (T)p.alpha;
    const T beta = p.device_scalars
        ? scalar(p.beta_device, (T)p.beta) : (T)p.beta;
    const T *a = (const T *)p.a;
    const T *b = (const T *)p.b;
    T *values = (T *)p.c_values;

    for (uint64_t position = start; position < p.nonzeros; position += step) {
        uint64_t row = 0, column = 0;
        if (!sparse_coordinate<T>(p, position, &row, &column))
            continue;
        T sum = 0, compensation = 0;
        if (alpha != T(0)) {
            for (uint64_t inner = 0; inner < p.shared; ++inner) {
                const uint64_t a_row = p.a_transpose ? inner : row;
                const uint64_t a_column = p.a_transpose ? row : inner;
                const uint64_t b_row = p.b_transpose ? column : inner;
                const uint64_t b_column = p.b_transpose ? inner : column;
                const T product = dense_value(a, a_row, a_column,
                    p.a_row_stride, p.a_column_stride) *
                    dense_value(b, b_row, b_column,
                    p.b_row_stride, p.b_column_stride);
                add_term(product, sum, compensation);
            }
        }
        const T old_value = beta == T(0) ? T(0) : beta * values[position];
        values[position] = alpha * sum + old_value;
    }
}

extern "C" __global__ void nvk_cusparse_sddmm(
    nvk_cusparse_sddmm_params params) {
    if (params.use_fp64)
        sddmm<double>(params);
    else
        sddmm<float>(params);
}
