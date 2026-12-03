#include <cusparse.h>
#include <cuda_runtime_api.h>

#include <stdint.h>
#include <stdio.h>

#define CUDA(call) do { \
    cudaError_t error_ = (call); \
    if (error_ != cudaSuccess) { \
        fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(error_)); \
        return 1; \
    } \
} while (0)

#define SPARSE(call) do { \
    cusparseStatus_t status_ = (call); \
    if (status_ != CUSPARSE_STATUS_SUCCESS) { \
        fprintf(stderr, "%s:%d: cuSPARSE status %d\n", __FILE__, __LINE__, (int)status_); \
        return 1; \
    } \
} while (0)

static int check(const int *actual, const int *expected, size_t count, const char *name)
{
    for (size_t i = 0; i < count; ++i) {
        if (actual[i] != expected[i]) {
            fprintf(stderr, "%s[%zu]: expected %d, got %d\n", name, i,
                    expected[i], actual[i]);
            return 0;
        }
    }
    return 1;
}

int main(void)
{
    enum { ROWS = 5, NNZ = 9 };
    const int row_offsets_zero[ROWS + 1] = {0, 3, 3, 6, 7, 9};
    const int columns_zero[NNZ] = {2, 1, 1, 5, 0, 2, 4, 3, 3};
    const int expected_columns_zero[NNZ] = {1, 1, 2, 0, 2, 5, 4, 3, 3};
    const int expected_p[NNZ] = {1, 2, 0, 4, 5, 3, 6, 7, 8};
    int row_offsets[ROWS + 1], columns[NNZ], permutation[NNZ];
    int *device_row_offsets = NULL, *device_columns = NULL, *device_p = NULL;
    int host_columns[NNZ], host_p[NNZ];
    void *workspace = NULL;
    cusparseHandle_t handle = NULL;
    cusparseMatDescr_t descriptor = NULL;

    SPARSE(cusparseCreate(&handle));
    SPARSE(cusparseCreateMatDescr(&descriptor));
    CUDA(cudaMalloc((void **)&device_row_offsets, sizeof(row_offsets)));
    CUDA(cudaMalloc((void **)&device_columns, sizeof(columns)));
    CUDA(cudaMalloc((void **)&device_p, sizeof(permutation)));

    size_t workspace_bytes = 0;
    for (int base = 0; base <= 1; ++base) {
        for (int i = 0; i <= ROWS; ++i)
            row_offsets[i] = row_offsets_zero[i] + base;
        for (int i = 0; i < NNZ; ++i) {
            columns[i] = columns_zero[i] + base;
            permutation[i] = i;
        }
        SPARSE(cusparseSetMatIndexBase(descriptor,
            base ? CUSPARSE_INDEX_BASE_ONE : CUSPARSE_INDEX_BASE_ZERO));
        CUDA(cudaMemcpy(device_row_offsets, row_offsets, sizeof(row_offsets),
                        cudaMemcpyHostToDevice));
        CUDA(cudaMemcpy(device_columns, columns, sizeof(columns), cudaMemcpyHostToDevice));
        CUDA(cudaMemcpy(device_p, permutation, sizeof(permutation), cudaMemcpyHostToDevice));
        SPARSE(cusparseXcsrsort_bufferSizeExt(handle, ROWS, 5, NNZ,
            device_row_offsets, device_columns, &workspace_bytes));
        if (workspace_bytes < (size_t)NNZ * 20 || (workspace_bytes & 127u) != 0) {
            fprintf(stderr, "CSR sort workspace size/alignment is invalid: %zu\n",
                    workspace_bytes);
            return 1;
        }
        if (!workspace)
            CUDA(cudaMalloc(&workspace, workspace_bytes));
        if (((uintptr_t)workspace & 127u) != 0) {
            fprintf(stderr, "cudaMalloc returned a misaligned CSR sort workspace\n");
            return 1;
        }
        if (cusparseXcsrsort(handle, ROWS, 5, NNZ, descriptor,
                             device_row_offsets, device_columns, device_p,
                             (void *)((uintptr_t)workspace + 1)) !=
            CUSPARSE_STATUS_INVALID_VALUE) {
            fprintf(stderr, "misaligned CSR workspace was not rejected\n");
            return 1;
        }
        SPARSE(cusparseXcsrsort(handle, ROWS, 5, NNZ, descriptor,
                                device_row_offsets, device_columns, device_p, workspace));
        CUDA(cudaMemcpy(host_columns, device_columns, sizeof(host_columns),
                        cudaMemcpyDeviceToHost));
        CUDA(cudaMemcpy(host_p, device_p, sizeof(host_p), cudaMemcpyDeviceToHost));
        int expected[NNZ];
        for (int i = 0; i < NNZ; ++i)
            expected[i] = expected_columns_zero[i] + base;
        if (!check(host_columns, expected, NNZ,
                   base ? "one-based columns" : "zero-based columns") ||
            !check(host_p, expected_p, NNZ, "CSR permutation"))
            return 1;

        CUDA(cudaMemcpy(device_columns, columns, sizeof(columns), cudaMemcpyHostToDevice));
        SPARSE(cusparseXcsrsort(handle, ROWS, 5, NNZ, descriptor,
                                device_row_offsets, device_columns, NULL, workspace));
        CUDA(cudaMemcpy(host_columns, device_columns, sizeof(host_columns),
                        cudaMemcpyDeviceToHost));
        if (!check(host_columns, expected, NNZ,
                   base ? "one-based columns without P" : "zero-based columns without P"))
            return 1;
    }

    CUDA(cudaFree(workspace));
    CUDA(cudaFree(device_p));
    CUDA(cudaFree(device_columns));
    CUDA(cudaFree(device_row_offsets));
    SPARSE(cusparseDestroyMatDescr(descriptor));
    SPARSE(cusparseDestroy(handle));
    puts("PASS cuSPARSE stable CSR sort, index bases, permutation and guards");
    return 0;
}
