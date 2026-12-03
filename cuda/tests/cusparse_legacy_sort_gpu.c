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

static int check_array(const int *actual, const int *expected, size_t count,
                       const char *name)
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
    enum { NNZ = 6 };
    const int rows_in[NNZ] = {2, -1, 2, 0, -1, 2};
    const int cols_in[NNZ] = {1, 7, -3, -2, 3, 1};
    const int permutation_in[NNZ] = {40, 41, 42, 43, 44, 45};
    const int expected_rows[NNZ] = {-1, -1, 0, 2, 2, 2};
    const int expected_cols[NNZ] = {3, 7, -2, -3, 1, 1};
    const int expected_p[NNZ] = {44, 41, 43, 42, 40, 45};
    const int expected_column_rows[NNZ] = {2, 0, 2, 2, -1, -1};
    const int expected_column_cols[NNZ] = {-3, -2, 1, 1, 3, 7};
    const int expected_column_p[NNZ] = {42, 43, 40, 45, 44, 41};
    int *device_rows = NULL, *device_cols = NULL, *device_p = NULL;
    void *workspace = NULL;
    int host_rows[NNZ], host_cols[NNZ], host_p[NNZ];
    cusparseHandle_t handle = NULL;

    SPARSE(cusparseCreate(&handle));
    CUDA(cudaMalloc((void **)&device_rows, sizeof(rows_in)));
    CUDA(cudaMalloc((void **)&device_cols, sizeof(cols_in)));
    CUDA(cudaMalloc((void **)&device_p, sizeof(permutation_in)));
    CUDA(cudaMemcpy(device_rows, rows_in, sizeof(rows_in), cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(device_cols, cols_in, sizeof(cols_in), cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(device_p, permutation_in, sizeof(permutation_in), cudaMemcpyHostToDevice));

    size_t buffer_bytes = 0;
    SPARSE(cusparseXcoosort_bufferSizeExt(handle, 0, 0, NNZ, device_rows,
                                          device_cols, &buffer_bytes));
    if (buffer_bytes < (size_t)NNZ * 16 || (buffer_bytes & 127u) != 0) {
        fprintf(stderr, "COO sort workspace size/alignment is invalid: %zu\n", buffer_bytes);
        return 1;
    }
    CUDA(cudaMalloc(&workspace, buffer_bytes));
    void *short_workspace = NULL;
    CUDA(cudaMalloc(&short_workspace, sizeof(int)));
    if (((uintptr_t)workspace & 127u) != 0) {
        fprintf(stderr, "cudaMalloc returned a misaligned COO sort workspace\n");
        return 1;
    }
    if (cusparseXcoosortByRow(handle, 0, 0, NNZ, device_rows, device_cols,
                             device_p, (void *)((uintptr_t)workspace + 1)) !=
        CUSPARSE_STATUS_INVALID_VALUE) {
        fprintf(stderr, "misaligned COO workspace was not rejected\n");
        return 1;
    }
    if (cusparseXcoosortByRow(handle, 0, 0, NNZ, device_rows, device_cols,
                             device_p, short_workspace) !=
            CUSPARSE_STATUS_INVALID_VALUE ||
        cusparseXcoosortByRow(handle, 0, 0, NNZ, device_rows, device_cols + 1,
                             device_p, workspace) != CUSPARSE_STATUS_INVALID_VALUE) {
        fprintf(stderr, "short COO sort workspace or data buffer was not rejected\n");
        return 1;
    }
    CUDA(cudaFree(short_workspace));
    SPARSE(cusparseXcoosortByRow(handle, 0, 0, NNZ, device_rows,
                                 device_cols, device_p, workspace));
    CUDA(cudaMemcpy(host_rows, device_rows, sizeof(host_rows), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(host_cols, device_cols, sizeof(host_cols), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(host_p, device_p, sizeof(host_p), cudaMemcpyDeviceToHost));
    if (!check_array(host_rows, expected_rows, NNZ, "row-sort rows") ||
        !check_array(host_cols, expected_cols, NNZ, "row-sort cols") ||
        !check_array(host_p, expected_p, NNZ, "row-sort permutation"))
        return 1;

    CUDA(cudaMemcpy(device_rows, rows_in, sizeof(rows_in), cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(device_cols, cols_in, sizeof(cols_in), cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(device_p, permutation_in, sizeof(permutation_in), cudaMemcpyHostToDevice));
    SPARSE(cusparseXcoosortByColumn(handle, 0, 0, NNZ, device_rows,
                                    device_cols, device_p, workspace));
    CUDA(cudaMemcpy(host_rows, device_rows, sizeof(host_rows), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(host_cols, device_cols, sizeof(host_cols), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(host_p, device_p, sizeof(host_p), cudaMemcpyDeviceToHost));
    if (!check_array(host_rows, expected_column_rows, NNZ, "column-sort rows") ||
        !check_array(host_cols, expected_column_cols, NNZ, "column-sort cols") ||
        !check_array(host_p, expected_column_p, NNZ, "column-sort permutation"))
        return 1;

    CUDA(cudaFree(workspace));
    CUDA(cudaFree(device_p));
    CUDA(cudaFree(device_cols));
    CUDA(cudaFree(device_rows));
    SPARSE(cusparseDestroy(handle));
    puts("PASS cuSPARSE stable row/column COO sort, permutations and buffer validation");
    return 0;
}
