#include "legacy_sort_abi.h"

static __device__ bool less_key(const int *rows, const int *cols, int left,
                                int right, int by_column)
{
    int left_major = by_column ? cols[left] : rows[left];
    int right_major = by_column ? cols[right] : rows[right];
    if (left_major != right_major)
        return left_major < right_major;
    int left_minor = by_column ? rows[left] : cols[left];
    int right_minor = by_column ? rows[right] : cols[right];
    return left_minor < right_minor;
}

extern "C" __global__ void nvk_cusparse_coosort_merge_pass(
    nvk_cusparse_coosort_pass_params params)
{
    unsigned int source_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (source_index >= (unsigned int)params.nnz)
        return;

    if (params.run_width == 0) {
        params.output_rows[source_index] = params.input_rows[source_index];
        params.output_cols[source_index] = params.input_cols[source_index];
        if (params.has_permutation)
            params.output_permutation[source_index] =
                params.input_permutation[source_index];
        return;
    }

    unsigned int width = (unsigned int)params.run_width;
    unsigned int pair_width = width * 2u;
    unsigned long long pair_start = source_index & ~(pair_width - 1u);
    int left_begin = (int)pair_start;
    int left_end = (int)(pair_start + (unsigned long long)width <
                                 (unsigned int)params.nnz
                             ? pair_start + (unsigned long long)width
                             : (unsigned int)params.nnz);
    int right_begin = left_end;
    int right_end = (int)(pair_start + (unsigned long long)pair_width <
                                  (unsigned int)params.nnz
                              ? pair_start + (unsigned long long)pair_width
                              : (unsigned int)params.nnz);
    int destination_index;

    if ((int)source_index < right_begin || right_begin == right_end) {
        int low = right_begin;
        int high = right_end;
        while (low < high) {
            int middle = low + (high - low) / 2;
            if (less_key(params.input_rows, params.input_cols, middle,
                         (int)source_index, params.by_column))
                low = middle + 1;
            else
                high = middle;
        }
        destination_index = left_begin + ((int)source_index - left_begin) +
                            (low - right_begin);
    } else {
        int low = left_begin;
        int high = left_end;
        while (low < high) {
            int middle = low + (high - low) / 2;
            // Upper bound puts equal keys from the left run before this item,
            // making the complete merge stable across equal coordinate pairs.
            if (!less_key(params.input_rows, params.input_cols,
                          (int)source_index, middle, params.by_column))
                low = middle + 1;
            else
                high = middle;
        }
        destination_index = left_begin + ((int)source_index - right_begin) +
                            (low - left_begin);
    }

    params.output_rows[destination_index] = params.input_rows[source_index];
    params.output_cols[destination_index] = params.input_cols[source_index];
    if (params.has_permutation)
        params.output_permutation[destination_index] =
            params.input_permutation[source_index];
}


static __device__ bool column_before(const int *columns, int left, int right)
{
    return columns[left] < columns[right];
}

extern "C" __global__ void nvk_cusparse_csrsort_merge_pass(
    nvk_cusparse_csrsort_pass_params params)
{
    unsigned int source_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (source_index >= (unsigned int)params.nnz)
        return;

    if (params.run_width == 0) {
        params.output_columns[source_index] = params.input_columns[source_index];
        if (params.has_permutation)
            params.output_permutation[source_index] =
                params.input_permutation[source_index];
        return;
    }

    long long target = (long long)source_index + params.index_base;
    unsigned int low_row = 0;
    unsigned int high_row = (unsigned int)params.rows + 1u;
    // upper_bound(row_offsets, target)-1 assigns entries following repeated
    // pointers to the last row that owns their interval, skipping empty rows.
    while (low_row < high_row) {
        unsigned int middle = low_row + (high_row - low_row) / 2u;
        if ((long long)params.row_offsets[middle] <= target)
            low_row = middle + 1u;
        else
            high_row = middle;
    }
    int row = (int)(low_row - 1u);
    int row_begin = params.row_offsets[row] - params.index_base;
    int row_end = params.row_offsets[row + 1] - params.index_base;
    unsigned int local = source_index - (unsigned int)row_begin;
    unsigned int width = (unsigned int)params.run_width;
    unsigned int pair_width = width * 2u;
    unsigned int local_pair_begin = local & ~(pair_width - 1u);
    int left_begin = row_begin + (int)local_pair_begin;
    long long left_candidate = (long long)left_begin + width;
    int left_end = left_candidate < row_end ? (int)left_candidate : row_end;
    int right_begin = left_end;
    long long right_candidate = (long long)left_begin + pair_width;
    int right_end = right_candidate < row_end ? (int)right_candidate : row_end;
    int destination_index;

    if ((int)source_index < right_begin || right_begin == right_end) {
        int low = right_begin;
        int high = right_end;
        while (low < high) {
            int middle = low + (high - low) / 2;
            if (column_before(params.input_columns, middle, (int)source_index))
                low = middle + 1;
            else
                high = middle;
        }
        destination_index = left_begin + ((int)source_index - left_begin) +
                            (low - right_begin);
    } else {
        int low = left_begin;
        int high = left_end;
        while (low < high) {
            int middle = low + (high - low) / 2;
            // Equal column entries from the left run precede right-run entries.
            if (!column_before(params.input_columns, (int)source_index, middle))
                low = middle + 1;
            else
                high = middle;
        }
        destination_index = left_begin + ((int)source_index - right_begin) +
                            (low - left_begin);
    }

    params.output_columns[destination_index] = params.input_columns[source_index];
    if (params.has_permutation)
        params.output_permutation[destination_index] =
            params.input_permutation[source_index];
}
