#include "bsr_product_abi.h"

using u32 = unsigned int;
using u64 = unsigned long long;

extern "C" __global__ void nvk_cusparse_bsrmm_validate_row_offsets(
    const int *bsr_row_offsets,
    unsigned int *invalid,
    u32 block_rows,
    u32 base,
    u32 block_nnz)
{
    const u64 limit = (u64)base + block_nnz;
    const u64 stride = (u64)blockDim.x * gridDim.x;
    for (u64 boundary = (u64)blockIdx.x * blockDim.x + threadIdx.x;
         boundary <= block_rows; boundary += stride) {
        const long long current = (long long)bsr_row_offsets[boundary];
        bool bad = current < (long long)base || (u64)current > limit;
        if (boundary == 0 && current != (long long)base)
            bad = true;
        if (boundary == block_rows && current != (long long)limit)
            bad = true;
        if (boundary && current < (long long)bsr_row_offsets[boundary - 1])
            bad = true;
        if (bad) {
            unsigned int previous;
            asm volatile("atom.or.b32 %0, [%1], 1;"
                         : "=r"(previous) : "l"(invalid) : "memory");
        }
    }
}

extern "C" __global__ void nvk_cusparse_bsrmm_expand_row_offsets(
    const int *bsr_row_offsets,
    u64 *csr_row_offsets,
    const unsigned int *invalid,
    u32 block_rows,
    u32 block_size,
    u32 base,
    u32 block_nnz)
{
    const u64 row = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const u64 scalar_rows = (u64)block_rows * block_size;
    if (row > scalar_rows)
        return;
    if (*invalid) {
        /* Keep the declared nnz count while making malformed input a zero CSR. */
        csr_row_offsets[row] = row == scalar_rows
            ? (u64)base + block_nnz * block_size * block_size
            : (u64)base;
        return;
    }
    if (row == scalar_rows) {
        csr_row_offsets[row] = (u64)base + block_nnz * block_size * block_size;
        return;
    }

    const u32 block_row = (u32)(row / block_size);
    const u32 local_row = (u32)(row % block_size);
    const u64 first = (u64)((long long)bsr_row_offsets[block_row] - (long long)base);
    const u64 last = (u64)((long long)bsr_row_offsets[block_row + 1] - (long long)base);
    const u64 blocks_in_row = last - first;
    const u64 block_area = (u64)block_size * block_size;
    csr_row_offsets[row] = (u64)base + first * block_area +
                           (u64)local_row * blocks_in_row * block_size;
}

template <typename T>
__device__ void expand_block_row(
    const int *bsr_row_offsets,
    const int *bsr_column_indices,
    const T *bsr_values,
    const u64 *csr_row_offsets,
    const unsigned int *invalid,
    long long *csr_column_indices,
    T *csr_values,
    u32 block_rows,
    u32 block_columns,
    u32 block_size,
    u32 block_nnz,
    u32 base,
    u32 direction)
{
    const u64 scalar_nnz = (u64)block_nnz * block_size * block_size;
    if (*invalid) {
        for (u64 position = (u64)blockIdx.x * blockDim.x + threadIdx.x;
             position < scalar_nnz;
             position += (u64)blockDim.x * gridDim.x) {
            csr_column_indices[position] = (long long)base;
            csr_values[position] = (T)0;
        }
        return;
    }
    const u32 block_row = blockIdx.x;
    if (block_row >= block_rows)
        return;
    const u32 first = (u32)((long long)bsr_row_offsets[block_row] - (long long)base);
    const u32 last = (u32)((long long)bsr_row_offsets[block_row + 1] - (long long)base);
    const u64 blocks_in_row = (u64)last - first;
    const u64 entries_in_row = blocks_in_row * block_size * block_size;
    const u64 block_area = (u64)block_size * block_size;

    for (u64 entry = threadIdx.x; entry < entries_in_row; entry += blockDim.x) {
        const u64 block_in_row = entry / block_area;
        const u64 local_entry = entry % block_area;
        const u32 local_row = (u32)(local_entry / block_size);
        const u32 local_column = (u32)(local_entry % block_size);
        const u32 block_position = first + (u32)block_in_row;
        const u64 scalar_row = (u64)block_row * block_size + local_row;
        const u64 row_start = csr_row_offsets[scalar_row] - base;
        const u64 output_position = row_start + block_in_row * block_size + local_column;
        const long long block_column = (long long)bsr_column_indices[block_position] - (long long)base;
        if (block_column < 0 || (u64)block_column >= block_columns) {
            /* Do not leave a CSR slot uninitialized when rejecting a column. */
            csr_column_indices[output_position] = (long long)base;
            csr_values[output_position] = (T)0;
            continue;
        }
        const u64 source_local = direction == 0
            ? (u64)local_row * block_size + local_column
            : (u64)local_column * block_size + local_row;
        const u64 source_position = (u64)block_position * block_area + source_local;
        csr_column_indices[output_position] =
            (long long)((u64)(u32)block_column * block_size + local_column + base);
        csr_values[output_position] = bsr_values[source_position];
    }
}

extern "C" __global__ void nvk_cusparse_bsrmm_expand_values_f32(
    const int *bsr_row_offsets,
    const int *bsr_column_indices,
    const float *bsr_values,
    const u64 *csr_row_offsets,
    const unsigned int *invalid,
    long long *csr_column_indices,
    float *csr_values,
    u32 block_rows,
    u32 block_columns,
    u32 block_size,
    u32 block_nnz,
    u32 base,
    u32 direction)
{
    expand_block_row(bsr_row_offsets, bsr_column_indices, bsr_values,
                     csr_row_offsets, invalid, csr_column_indices, csr_values,
                     block_rows, block_columns, block_size, block_nnz, base, direction);
}

extern "C" __global__ void nvk_cusparse_bsrmm_expand_values_f64(
    const int *bsr_row_offsets,
    const int *bsr_column_indices,
    const double *bsr_values,
    const u64 *csr_row_offsets,
    const unsigned int *invalid,
    long long *csr_column_indices,
    double *csr_values,
    u32 block_rows,
    u32 block_columns,
    u32 block_size,
    u32 block_nnz,
    u32 base,
    u32 direction)
{
    expand_block_row(bsr_row_offsets, bsr_column_indices, bsr_values,
                     csr_row_offsets, invalid, csr_column_indices, csr_values,
                     block_rows, block_columns, block_size, block_nnz, base, direction);
}

template <typename Real>
struct BsrComplex {
    Real real, imag;

    __device__ BsrComplex operator+(BsrComplex other) const {
        return {real + other.real, imag + other.imag};
    }

    __device__ BsrComplex operator*(BsrComplex other) const {
        return {real * other.real - imag * other.imag,
                real * other.imag + imag * other.real};
    }
};

static __device__ float host_scalar(NvkBsrScalar scalar, float) {
    return __builtin_bit_cast(float, (u32)scalar.low);
}

static __device__ double host_scalar(NvkBsrScalar scalar, double) {
    return __builtin_bit_cast(double, scalar.low);
}

static __device__ BsrComplex<float> host_scalar(
    NvkBsrScalar scalar, BsrComplex<float>) {
    return {__builtin_bit_cast(float, (u32)scalar.low),
            __builtin_bit_cast(float, (u32)(scalar.low >> 32))};
}

static __device__ BsrComplex<double> host_scalar(
    NvkBsrScalar scalar, BsrComplex<double>) {
    return {__builtin_bit_cast(double, scalar.low),
            __builtin_bit_cast(double, scalar.high)};
}

template <typename T>
static __device__ T read_scalar(u64 device, NvkBsrScalar scalar) {
    if (device) {
        /* Keep loads in their own address spaces when compiling the kernel. */
        if (sizeof(T) == sizeof(u32))
            scalar.low = *reinterpret_cast<const volatile u32 *>(device);
        else
            scalar.low = *reinterpret_cast<const volatile u64 *>(device);
        if (sizeof(T) == sizeof(NvkBsrScalar))
            scalar.high = *reinterpret_cast<const volatile u64 *>(device + sizeof(u64));
    }
    return host_scalar(scalar, T{});
}

template <typename T>
static __device__ bool is_zero(T value) {
    return value == T{};
}

template <typename T>
static __device__ bool is_zero(BsrComplex<T> value) {
    return value.real == T{} && value.imag == T{};
}

template <typename T>
static __device__ void bsr_product(const NvkBsrProduct &p) {
    const T *blocks = reinterpret_cast<const T *>(p.blocks);
    const T *input = reinterpret_cast<const T *>(p.input);
    T *output = reinterpret_cast<T *>(p.output);
    const int *offsets = reinterpret_cast<const int *>(p.row_offsets);
    const int *indices = reinterpret_cast<const int *>(p.column_indices);
    const T alpha = read_scalar<T>(p.alpha_device, p.alpha);
    const T beta = read_scalar<T>(p.beta_device, p.beta);
    const bool has_input = !is_zero(alpha);
    const bool blend = !is_zero(beta);
    const bool column_blocks = p.flags & NVK_BSR_COLUMN_BLOCKS;
    const bool transpose_dense = p.flags & NVK_BSR_TRANSPOSE_DENSE;
    const u32 rows = p.block_rows * p.block_size;
    const u64 total = (u64)rows * p.output_columns;
    const u64 block_area = (u64)p.block_size * p.block_size;
    const u64 stride = (u64)blockDim.x * gridDim.x;
    for (u64 task = (u64)blockIdx.x * blockDim.x + threadIdx.x;
         task < total; task += stride) {
        const u32 row = (u32)(task % rows);
        const u32 column = (u32)(task / rows);
        const u32 block_row = row / p.block_size;
        const u32 in_row = row % p.block_size;
        const u64 output_index = row + (u64)column * p.ld_output;
        T result{};
        if (has_input) {
            const int first = offsets[block_row];
            const int last = offsets[block_row + 1];
            const u32 limit = p.index_base + p.block_nnz;
            if (first < (int)p.index_base || last < first || (u32)last > limit)
                continue;
            T sum{};
            for (u32 entry = (u32)first - p.index_base;
                 entry < (u32)last - p.index_base; ++entry) {
                const int block_column = indices[entry];
                if (block_column < (int)p.index_base ||
                    (u32)block_column - p.index_base >= p.block_columns)
                    continue;
                const u64 input_row = ((u64)block_column - p.index_base) * p.block_size;
                const u64 block_start = (u64)entry * block_area;
                for (u32 j = 0; j < p.block_size; ++j) {
                    const u64 index_in_block = column_blocks
                        ? (u64)j * p.block_size + in_row
                        : (u64)in_row * p.block_size + j;
                    const u64 input_index = transpose_dense
                        ? column + (input_row + j) * p.ld_input
                        : input_row + j + (u64)column * p.ld_input;
                    sum = sum + blocks[block_start + index_in_block] * input[input_index];
                }
            }
            result = alpha * sum;
        }
        if (blend)
            result = result + beta * output[output_index];
        output[output_index] = result;
    }
}

extern "C" __global__ void nvk_cusparse_bsr_product_f32(NvkBsrProduct p) {
    bsr_product<float>(p);
}

extern "C" __global__ void nvk_cusparse_bsr_product_f64(NvkBsrProduct p) {
    bsr_product<double>(p);
}

extern "C" __global__ void nvk_cusparse_bsr_product_c32(NvkBsrProduct p) {
    bsr_product<BsrComplex<float>>(p);
}

extern "C" __global__ void nvk_cusparse_bsr_product_c64(NvkBsrProduct p) {
    bsr_product<BsrComplex<double>>(p);
}
