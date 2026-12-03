#include "legacy_abi.h"

extern "C" __global__ void nvk_cusparse_identity_permutation(
    nvk_cusparse_identity_params params)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (unsigned int)params.length)
        params.permutation[i] = (int)i;
}

extern "C" __global__ void nvk_cusparse_xcoo2csr(
    nvk_cusparse_xcoo2csr_params params)
{
    unsigned int boundary = blockIdx.x * blockDim.x + threadIdx.x;
    if (boundary > (unsigned int)params.rows)
        return;

    // CUDA's COO representation is row-sorted. A lower-bound search writes
    // each CSR boundary independently, handles repeated rows and empty rows,
    // and needs no temporary storage.
    long long target = (long long)boundary + params.index_base;
    int low = 0;
    int high = params.nnz;
    while (low < high) {
        int middle = low + (high - low) / 2;
        if ((long long)params.coo_row_indices[middle] < target)
            low = middle + 1;
        else
            high = middle;
    }
    params.csr_row_offsets[boundary] = low + params.index_base;
}

static __device__ __attribute__((always_inline)) inline bool geam2_row_range(
    const int *offsets, unsigned int row, int base, int nnz, int &begin, int &end)
{
    const long long first = (long long)offsets[row] - base;
    const long long last = (long long)offsets[row + 1] - base;
    if (first < 0 || last < first || last > nnz)
        return false;
    begin = (int)first;
    end = (int)last;
    return true;
}

extern "C" __global__ void nvk_cusparse_csrgeam2_count(
    nvk_cusparse_geam2_count_params params)
{
    const unsigned int stride = gridDim.x * blockDim.x;
    for (unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;
         row < (unsigned int)params.rows; row += stride) {
        int a, a_end, b, b_end;
        if (!geam2_row_range(params.row_a, row, params.base_a, params.nnz_a, a, a_end) ||
            !geam2_row_range(params.row_b, row, params.base_b, params.nnz_b, b, b_end)) {
            params.row_counts[row] = 0;
            continue;
        }
        int count = 0;
        while (a < a_end && b < b_end) {
            const long long column_a = (long long)params.col_a[a] - params.base_a;
            const long long column_b = (long long)params.col_b[b] - params.base_b;
            if (column_a == column_b) {
                ++a;
                ++b;
            } else if (column_a < column_b) {
                ++a;
            } else {
                ++b;
            }
            ++count;
        }
        count += a_end - a;
        count += b_end - b;
        params.row_counts[row] = count;
    }
}

extern "C" __global__ void nvk_cusparse_csrgeam2_scan(
    nvk_cusparse_geam2_scan_params params)
{
    if (blockIdx.x != 0 || threadIdx.x != 0)
        return;
    int total = params.base_c;
    params.row_c[0] = total;
    for (int row = 0; row < params.rows; ++row) {
        const int count = params.row_counts[row];
        if (count >= 0 && count <= 2147483647 - total)
            total += count;
        params.row_c[row + 1] = total;
    }
    if (params.nnz_device)
        *params.nnz_device = total - params.base_c;
}

struct NvkComplex32 {
    float x;
    float y;
};

struct NvkComplex64 {
    double x;
    double y;
};

template <typename T>
__device__ inline T nvk_geam2_device_scalar(const void *address)
{
    return *(const volatile T *)address;
}

template <>
__device__ inline NvkComplex32 nvk_geam2_device_scalar<NvkComplex32>(const void *address)
{
    const volatile NvkComplex32 *value = (const volatile NvkComplex32 *)address;
    return {value->x, value->y};
}

template <>
__device__ inline NvkComplex64 nvk_geam2_device_scalar<NvkComplex64>(const void *address)
{
    const volatile NvkComplex64 *value = (const volatile NvkComplex64 *)address;
    return {value->x, value->y};
}

template <typename T>
__device__ inline T nvk_geam2_host_scalar(double real, double imag);

template <>
__device__ inline float nvk_geam2_host_scalar<float>(double real, double)
{
    return (float)real;
}

template <>
__device__ inline double nvk_geam2_host_scalar<double>(double real, double)
{
    return real;
}

template <>
__device__ inline NvkComplex32 nvk_geam2_host_scalar<NvkComplex32>(
    double real, double imag)
{
    return {(float)real, (float)imag};
}

template <>
__device__ inline NvkComplex64 nvk_geam2_host_scalar<NvkComplex64>(
    double real, double imag)
{
    return {real, imag};
}

template <typename T>
__device__ inline T nvk_geam2_add(T left, T right)
{
    return left + right;
}

template <>
__device__ inline NvkComplex32 nvk_geam2_add(NvkComplex32 left,
                                               NvkComplex32 right)
{
    return {left.x + right.x, left.y + right.y};
}

template <>
__device__ inline NvkComplex64 nvk_geam2_add(NvkComplex64 left,
                                               NvkComplex64 right)
{
    return {left.x + right.x, left.y + right.y};
}

template <typename T>
__device__ inline T nvk_geam2_multiply(T left, T right)
{
    return left * right;
}

template <>
__device__ inline NvkComplex32 nvk_geam2_multiply(NvkComplex32 left,
                                                    NvkComplex32 right)
{
    return {left.x * right.x - left.y * right.y,
            left.x * right.y + left.y * right.x};
}

template <>
__device__ inline NvkComplex64 nvk_geam2_multiply(NvkComplex64 left,
                                                    NvkComplex64 right)
{
    return {left.x * right.x - left.y * right.y,
            left.x * right.y + left.y * right.x};
}

template <typename T>
__device__ __attribute__((always_inline)) inline void nvk_geam2_merge_row(
    unsigned int row, const nvk_cusparse_geam2_numeric_params &p, T alpha, T beta)
{
    int a, a_end, b, b_end, output, output_end;
    if (!geam2_row_range(p.row_a, row, p.base_a, p.nnz_a, a, a_end) ||
        !geam2_row_range(p.row_b, row, p.base_b, p.nnz_b, b, b_end) ||
        !geam2_row_range(p.row_c, row, p.base_c, p.output_capacity, output, output_end))
        return;
    const T *values_a = (const T *)p.values_a;
    const T *values_b = (const T *)p.values_b;
    T *values_c = (T *)p.values_c;
    while (output < output_end && (a < a_end || b < b_end)) {
        /* Exhausted inputs sort after every representable int column index. */
        const long long column_a = a < a_end ? (long long)p.col_a[a] - p.base_a
                                             : 2147483648LL;
        const long long column_b = b < b_end ? (long long)p.col_b[b] - p.base_b
                                             : 2147483648LL;
        const long long column = column_a < column_b ? column_a : column_b;
        T value;
        if (column_a == column_b) {
            value = nvk_geam2_add(nvk_geam2_multiply(alpha, values_a[a++]),
                                  nvk_geam2_multiply(beta, values_b[b++]));
        } else if (column_a < column_b) {
            value = nvk_geam2_multiply(alpha, values_a[a++]);
        } else {
            value = nvk_geam2_multiply(beta, values_b[b++]);
        }
        p.col_c[output] = (int)(column + p.base_c);
        values_c[output++] = value;
    }
}

#define NVK_CSRGEAM2_NUMERIC_ENTRY(NAME, TYPE) \
extern "C" __global__ void NAME(nvk_cusparse_geam2_numeric_params params) \
{ \
    const TYPE alpha = params.scalars_on_device \
        ? nvk_geam2_device_scalar<TYPE>(params.alpha_device) \
        : nvk_geam2_host_scalar<TYPE>(params.alpha_real, params.alpha_imag); \
    const TYPE beta = params.scalars_on_device \
        ? nvk_geam2_device_scalar<TYPE>(params.beta_device) \
        : nvk_geam2_host_scalar<TYPE>(params.beta_real, params.beta_imag); \
    const unsigned int stride = gridDim.x * blockDim.x; \
    for (unsigned int row = blockIdx.x * blockDim.x + threadIdx.x; \
         row < (unsigned int)params.rows; row += stride) \
        nvk_geam2_merge_row<TYPE>(row, params, alpha, beta); \
}

NVK_CSRGEAM2_NUMERIC_ENTRY(nvk_cusparse_scsrgeam2, float)
NVK_CSRGEAM2_NUMERIC_ENTRY(nvk_cusparse_dcsrgeam2, double)
NVK_CSRGEAM2_NUMERIC_ENTRY(nvk_cusparse_ccsrgeam2, NvkComplex32)
NVK_CSRGEAM2_NUMERIC_ENTRY(nvk_cusparse_zcsrgeam2, NvkComplex64)
