#include "spmm_abi.h"
#include "spmv_abi.h"
#include "sparse_device.cuh"

template <typename T>
DEVICE void spmm(const nvk_cusparse_spmm_params &p) {
    const uint64_t start = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
    const bool scale_output = p.operation == NVK_SPMV_SCALE_OUTPUT;
    const bool scatter = p.operation == NVK_SPMV_SCATTER;
    const uint64_t rows = scale_output ? p.columns : p.rows;
    const uint64_t batch_tasks = rows * p.dense_columns;
    const T beta = scatter ? T(0) : scalar(p.device_beta, (T)p.beta);
    const T alpha = scale_output ? T(0) : scalar(p.device_alpha, (T)p.alpha);
    for (uint64_t task = start; task < p.task_count; task += step) {
        const uint64_t batch = task / batch_tasks;
        const uint64_t position = task % batch_tasks;
        const uint64_t row = p.c_row_major ? position / p.dense_columns : position % rows;
        const uint64_t col = p.c_row_major ? position % p.dense_columns : position / rows;
        T *c = (T *)p.c + batch * p.c_batch_stride + col * p.c_column_stride;
        if (scale_output) {
            T *out = c + row * p.c_row_stride;
            *out = beta == T(0) ? T(0) : beta * *out;
            continue;
        }

        T sum = 0, compensation = 0;
        if (alpha != T(0) && p.nonzeros) {
            const uint64_t line = batch * p.offset_batch_stride + row;
            const int64_t first = read_index(p.offsets, line, p.offsets_64);
            const int64_t last = read_index(p.offsets, line + 1, p.offsets_64);
            if (first >= p.index_base && last >= first &&
                (uint64_t)(last - p.index_base) <= p.nonzeros) {
                const uint64_t origin = batch * p.sparse_batch_stride;
                const uint64_t begin = origin + (uint64_t)(first - p.index_base);
                const uint64_t end = origin + (uint64_t)(last - p.index_base);
                const T *b = (const T *)p.b + batch * p.b_batch_stride + col * p.b_column_stride;
                const T *values = (const T *)p.values;
                const T coefficient = scatter ? alpha * b[row * p.b_row_stride] : T(0);
                for (uint64_t i = begin; i < end; ++i) {
                    const int64_t index = read_index(p.indices, i, p.indices_64);
                    if (index < p.index_base)
                        continue;
                    const uint64_t other = (uint64_t)(index - p.index_base);
                    if (other >= p.columns)
                        continue;
                    if (scatter)
                        accumulate(c + other * p.c_row_stride, coefficient * values[i]);
                    else
                        add_term(values[i] * b[other * p.b_row_stride], sum, compensation);
                }
            }
        }
        if (!scatter) {
            T *out = c + row * p.c_row_stride;
            const T prior = beta == T(0) ? T(0) : beta * *out;
            *out = alpha * sum + prior;
        }
    }
}

extern "C" __global__ void nvk_cusparse_spmm(nvk_cusparse_spmm_params params) {
    if (params.use_fp64)
        spmm<double>(params);
    else
        spmm<float>(params);
}
