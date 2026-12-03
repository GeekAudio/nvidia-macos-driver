#include "coo_abi.h"
#include "sparse_device.cuh"

template <typename T>
DEVICE void spmm_coo(const nvk_cusparse_spmm_params &p) {
    const uint64_t start = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
    const bool scale = p.operation == NVK_COO_SPMM_SCALE_OUTPUT ||
                       p.operation == NVK_COO_SPMM_SCALE_OUTPUT_TRANSPOSE;
    const bool transpose = p.operation == NVK_COO_SPMM_SCATTER_TRANSPOSE ||
                           p.operation == NVK_COO_SPMM_SCALE_OUTPUT_TRANSPOSE;
    const T alpha = scale ? T(0) : scalar(p.device_alpha, (T)p.alpha);
    const T beta = scale ? scalar(p.device_beta, (T)p.beta) : T(0);
    const uint64_t output_rows = transpose ? p.columns : p.rows;
    T *c = (T *)p.c;

    if (scale) {
        const uint64_t tasks_per_batch = output_rows * p.dense_columns;
        for (uint64_t task = start; task < p.task_count; task += step) {
            const uint64_t batch = task / tasks_per_batch;
            const uint64_t position = task % tasks_per_batch;
            const uint64_t row = p.c_row_major ? position / p.dense_columns
                                                : position % output_rows;
            const uint64_t column = p.c_row_major ? position % p.dense_columns
                                                   : position / output_rows;
            T *output = c + batch * p.c_batch_stride +
                        row * p.c_row_stride + column * p.c_column_stride;
            *output = beta == T(0) ? T(0) : beta * *output;
        }
        return;
    }
    if (alpha == T(0))
        return;

    const uint64_t tasks_per_batch = p.nonzeros * p.dense_columns;
    const T *values = (const T *)p.values;
    const T *b = (const T *)p.b;
    for (uint64_t task = start; task < p.task_count; task += step) {
        const uint64_t batch = task / tasks_per_batch;
        const uint64_t within_batch = task % tasks_per_batch;
        const uint64_t position = within_batch / p.dense_columns;
        const uint64_t column = within_batch % p.dense_columns;
        const int64_t row_value = read_index(p.offsets, position, p.offsets_64);
        const int64_t column_value = read_index(p.indices, position, p.indices_64);
        if (row_value < (int64_t)p.index_base || column_value < (int64_t)p.index_base)
            continue;
        const uint64_t row = (uint64_t)(row_value - p.index_base);
        const uint64_t inner = (uint64_t)(column_value - p.index_base);
        if (row >= p.rows || inner >= p.columns)
            continue;
        const uint64_t output_row = transpose ? inner : row;
        const uint64_t input_row = transpose ? row : inner;
        const T dense = b[batch * p.b_batch_stride +
                          input_row * p.b_row_stride + column * p.b_column_stride];
        T *output = c + batch * p.c_batch_stride + output_row * p.c_row_stride +
                    column * p.c_column_stride;
        accumulate(output, alpha * values[position] * dense);
    }
}

extern "C" __global__ void nvk_cusparse_spmm_coo(nvk_cusparse_spmm_params params) {
    if (params.use_fp64)
        spmm_coo<double>(params);
    else
        spmm_coo<float>(params);
}
