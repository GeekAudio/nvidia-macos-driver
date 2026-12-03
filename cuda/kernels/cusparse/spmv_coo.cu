#include "coo_abi.h"
#include "sparse_device.cuh"

template <typename T>
DEVICE void spmv_coo(const nvk_cusparse_spmv_params &p) {
    const uint64_t start = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
    T *y = (T *)p.y;
    if (p.operation == NVK_COO_SPMV_SCALE_OUTPUT ||
        p.operation == NVK_COO_SPMV_SCALE_OUTPUT_TRANSPOSE) {
        const T beta = scalar(p.device_beta, (T)p.beta);
        const uint64_t outputs = p.operation == NVK_COO_SPMV_SCALE_OUTPUT_TRANSPOSE
            ? p.columns : p.rows;
        for (uint64_t i = start; i < outputs; i += step)
            y[i] = beta == T(0) ? T(0) : beta * y[i];
        return;
    }

    const bool transpose = p.operation == NVK_COO_SPMV_SCATTER_TRANSPOSE;
    const T alpha = scalar(p.device_alpha, (T)p.alpha);
    if (alpha == T(0))
        return;
    const T *values = (const T *)p.values;
    const T *x = (const T *)p.x;
    for (uint64_t position = start; position < p.nonzeros; position += step) {
        const int64_t row_value = read_index(p.offsets, position, p.offsets_64);
        const int64_t column_value = read_index(p.indices, position, p.indices_64);
        if (row_value < (int64_t)p.index_base || column_value < (int64_t)p.index_base)
            continue;
        const uint64_t row = (uint64_t)(row_value - p.index_base);
        const uint64_t column = (uint64_t)(column_value - p.index_base);
        if (row >= p.rows || column >= p.columns)
            continue;
        const uint64_t output = transpose ? column : row;
        const uint64_t input = transpose ? row : column;
        accumulate(y + output, alpha * values[position] * x[input]);
    }
}

extern "C" __global__ void nvk_cusparse_spmv_coo(nvk_cusparse_spmv_params params) {
    if (params.use_fp64)
        spmv_coo<double>(params);
    else
        spmv_coo<float>(params);
}
