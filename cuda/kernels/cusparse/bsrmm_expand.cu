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
