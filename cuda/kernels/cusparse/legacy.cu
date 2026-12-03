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
