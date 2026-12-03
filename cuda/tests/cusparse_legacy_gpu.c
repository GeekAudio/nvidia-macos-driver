#include <cusparse.h>
#include <cuda_runtime_api.h>

#include <stdio.h>
#include <stdlib.h>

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

static int check_equal(const int *actual, const int *expected, size_t count,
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
    cusparseMatDescr_t descr = NULL;
    SPARSE(cusparseCreateMatDescr(&descr));
    if (cusparseGetMatType(descr) != CUSPARSE_MATRIX_TYPE_GENERAL ||
        cusparseGetMatFillMode(descr) != CUSPARSE_FILL_MODE_LOWER ||
        cusparseGetMatDiagType(descr) != CUSPARSE_DIAG_TYPE_NON_UNIT ||
        cusparseGetMatIndexBase(descr) != CUSPARSE_INDEX_BASE_ZERO) {
        fprintf(stderr, "legacy descriptor defaults differ from CUDA 12.9\n");
        return 1;
    }
    SPARSE(cusparseSetMatType(descr, CUSPARSE_MATRIX_TYPE_TRIANGULAR));
    SPARSE(cusparseSetMatFillMode(descr, CUSPARSE_FILL_MODE_UPPER));
    SPARSE(cusparseSetMatDiagType(descr, CUSPARSE_DIAG_TYPE_UNIT));
    SPARSE(cusparseSetMatIndexBase(descr, CUSPARSE_INDEX_BASE_ONE));
    if (cusparseGetMatType(descr) != CUSPARSE_MATRIX_TYPE_TRIANGULAR ||
        cusparseGetMatFillMode(descr) != CUSPARSE_FILL_MODE_UPPER ||
        cusparseGetMatDiagType(descr) != CUSPARSE_DIAG_TYPE_UNIT ||
        cusparseGetMatIndexBase(descr) != CUSPARSE_INDEX_BASE_ONE ||
        cusparseSetMatType(descr, (cusparseMatrixType_t)99) != CUSPARSE_STATUS_INVALID_VALUE) {
        fprintf(stderr, "legacy descriptor setters/getters failed\n");
        return 1;
    }

    cusparseHandle_t handle = NULL;
    cudaStream_t stream = NULL;
    SPARSE(cusparseCreate(&handle));
    CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    SPARSE(cusparseSetStream(handle, stream));
    const int rows_zero[] = {0, 0, 2, 4, 4};
    const int expected_zero[] = {0, 2, 2, 3, 3, 5};
    const int rows_one[] = {1, 1, 3, 5, 5};
    const int expected_one[] = {1, 3, 3, 4, 4, 6};
    int *device_rows = NULL, *device_offsets = NULL, *device_permutation = NULL;
    int host_offsets[6], host_permutation[7];
    CUDA(cudaMalloc((void **)&device_rows, sizeof(rows_zero)));
    CUDA(cudaMalloc((void **)&device_offsets, sizeof(host_offsets)));
    CUDA(cudaMalloc((void **)&device_permutation, sizeof(host_permutation)));
    SPARSE(cusparseXcoo2csr(handle, NULL, 0, 5, device_offsets,
                            CUSPARSE_INDEX_BASE_ZERO));
    CUDA(cudaMemcpyAsync(host_offsets, device_offsets, sizeof(host_offsets),
                         cudaMemcpyDeviceToHost, stream));
    CUDA(cudaStreamSynchronize(stream));
    const int expected_empty[] = {0, 0, 0, 0, 0, 0};
    if (!check_equal(host_offsets, expected_empty, 6, "empty CSR offsets"))
        return 1;
    CUDA(cudaMemcpyAsync(device_rows, rows_zero, sizeof(rows_zero),
                         cudaMemcpyHostToDevice, stream));
    SPARSE(cusparseXcoo2csr(handle, device_rows, 5, 5, device_offsets,
                            CUSPARSE_INDEX_BASE_ZERO));
    CUDA(cudaMemcpyAsync(host_offsets, device_offsets, sizeof(host_offsets),
                         cudaMemcpyDeviceToHost, stream));
    CUDA(cudaStreamSynchronize(stream));
    if (!check_equal(host_offsets, expected_zero, 6, "zero-based CSR offsets"))
        return 1;
    CUDA(cudaMemcpyAsync(device_rows, rows_one, sizeof(rows_one),
                         cudaMemcpyHostToDevice, stream));
    SPARSE(cusparseXcoo2csr(handle, device_rows, 5, 5, device_offsets,
                            CUSPARSE_INDEX_BASE_ONE));
    CUDA(cudaMemcpyAsync(host_offsets, device_offsets, sizeof(host_offsets),
                         cudaMemcpyDeviceToHost, stream));
    CUDA(cudaStreamSynchronize(stream));
    if (!check_equal(host_offsets, expected_one, 6, "one-based CSR offsets"))
        return 1;
    if (cusparseXcoo2csr(handle, device_rows, 5, 5, device_offsets + 1,
                        CUSPARSE_INDEX_BASE_ONE) != CUSPARSE_STATUS_INVALID_VALUE ||
        cusparseXcoo2csr(handle, device_permutation + 1, 5, 5, device_permutation,
                        CUSPARSE_INDEX_BASE_ONE) != CUSPARSE_STATUS_INVALID_VALUE) {
        fprintf(stderr, "COO conversion accepted short or overlapping buffers\n");
        return 1;
    }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    cusparseStatus_t short_identity =
        cusparseCreateIdentityPermutation(handle, 7, device_permutation + 1);
    cusparseStatus_t identity_status =
        cusparseCreateIdentityPermutation(handle, 7, device_permutation);
#pragma clang diagnostic pop
    if (short_identity != CUSPARSE_STATUS_INVALID_VALUE) {
        fprintf(stderr, "identity permutation accepted a short buffer\n");
        return 1;
    }
    SPARSE(identity_status);
    CUDA(cudaMemcpyAsync(host_permutation, device_permutation,
                         sizeof(host_permutation), cudaMemcpyDeviceToHost, stream));
    CUDA(cudaStreamSynchronize(stream));
    const int expected_permutation[] = {0, 1, 2, 3, 4, 5, 6};
    if (!check_equal(host_permutation, expected_permutation, 7, "identity permutation"))
        return 1;

    CUDA(cudaFree(device_permutation));
    CUDA(cudaFree(device_offsets));
    CUDA(cudaFree(device_rows));
    SPARSE(cusparseDestroy(handle));
    CUDA(cudaStreamDestroy(stream));
    SPARSE(cusparseDestroyMatDescr(descr));
    puts("PASS cuSPARSE legacy descriptors, COO-to-CSR offsets, identity permutation and buffer validation");
    return 0;
}
