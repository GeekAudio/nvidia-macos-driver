#include "spmv_abi.h"

#define DEVICE static __attribute__((device, always_inline)) inline

DEVICE int64_t read_index(uint64_t address, uint64_t position, bool wide) {
    if (wide)
        return ((const int64_t *)address)[position];
    return ((const int32_t *)address)[position];
}

DEVICE void accumulate(float *address, float value) {
    asm volatile("red.global.add.f32 [%0], %1;" :: "l"(address), "f"(value) : "memory");
}

DEVICE void accumulate(double *address, double value) {
    asm volatile("red.global.add.f64 [%0], %1;" :: "l"(address), "d"(value) : "memory");
}

DEVICE float scalar(uint64_t address, float value) {
    if (address)
        asm volatile("ld.global.f32 %0, [%1];" : "=f"(value) : "l"(address) : "memory");
    return value;
}

DEVICE double scalar(uint64_t address, double value) {
    if (address)
        asm volatile("ld.global.f64 %0, [%1];" : "=d"(value) : "l"(address) : "memory");
    return value;
}

template <typename T>
DEVICE void spmv(const nvk_cusparse_spmv_params &p) {
    const uint64_t start = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
    T *y = (T *)p.y;
    if (p.operation == NVK_SPMV_SCALE_OUTPUT) {
        const T beta = scalar(p.device_beta, (T)p.beta);
        for (uint64_t col = start; col < p.columns; col += step)
            y[col] = beta == T(0) ? T(0) : beta * y[col];
        return;
    }

    const bool scatter = p.operation == NVK_SPMV_SCATTER;
    const T alpha = scalar(p.device_alpha, (T)p.alpha);
    const T beta = scatter ? T(0) :
        (scalar(p.device_beta, (T)p.beta));
    const T *x = (const T *)p.x;
    const T *values = (const T *)p.values;
    for (uint64_t row = start; row < p.rows; row += step) {
        T sum = 0, compensation = 0;
        if (alpha != T(0) && p.nonzeros) {
            const int64_t first = read_index(p.offsets, row, p.offsets_64);
            const int64_t last = read_index(p.offsets, row + 1, p.offsets_64);
            // Malformed device indices must never make the kernel access
            // addresses beyond the declared buffers.
            if (first >= p.index_base && last >= first &&
                (uint64_t)(last - p.index_base) <= p.nonzeros) {
                const uint64_t begin = (uint64_t)(first - p.index_base);
                const uint64_t end = (uint64_t)(last - p.index_base);
                const T coefficient = scatter ? alpha * x[row] : T(0);
                for (uint64_t position = begin; position < end; ++position) {
                    const int64_t index = read_index(p.indices, position, p.indices_64);
                    if (index < p.index_base)
                        continue;
                    const uint64_t col = (uint64_t)(index - p.index_base);
                    if (col >= p.columns)
                        continue;
                    if (scatter)
                        accumulate(y + col, coefficient * values[position]);
                    else {
                        const T term = values[position] * x[col] - compensation;
                        const T total = sum + term;
                        compensation = __builtin_isfinite(total)
                            ? (total - sum) - term : T(0);
                        sum = total;
                    }
                }
            }
        }
        if (!scatter) {
            const T prior = beta == T(0) ? T(0) : beta * y[row];
            y[row] = alpha * sum + prior;
        }
    }
}

extern "C" __global__ void nvk_cusparse_spmv(nvk_cusparse_spmv_params params) {
    if (params.use_fp64)
        spmv<double>(params);
    else
        spmv<float>(params);
}
