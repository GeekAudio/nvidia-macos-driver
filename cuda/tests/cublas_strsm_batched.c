#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { kBatch = 3, kM = 3, kN = 2, kLda = 5, kLdb = 5, kGap = 3 };
static const float kGuard = -431.75f;
static const float kTolerance = 8.0e-5f;

static int
check_cuda(cudaError_t status, const char *operation)
{
    if (status == cudaSuccess)
        return 1;
    fprintf(stderr, "%s failed: %s (%s)\n", operation,
            cudaGetErrorName(status), cudaGetErrorString(status));
    return 0;
}

static int
check_blas(cublasStatus_t status, const char *operation)
{
    if (status == CUBLAS_STATUS_SUCCESS)
        return 1;
    fprintf(stderr, "%s failed: %s (%s)\n", operation,
            cublasGetStatusName(status), cublasGetStatusString(status));
    return 0;
}

#define CUDA_TRY(expression) do { \
    if (!check_cuda((expression), #expression)) \
        goto cleanup; \
} while (0)

static float
triangular_value(int batch, cublasFillMode_t uplo, cublasDiagType_t diag,
                 int row, int column)
{
    if (row == column)
        return diag == CUBLAS_DIAG_UNIT ? 1.0f : 1.75f + 0.25f * (float)row;
    if ((uplo == CUBLAS_FILL_MODE_UPPER && row > column) ||
        (uplo == CUBLAS_FILL_MODE_LOWER && row < column))
        return 0.0f;
    return 0.08f * (float)(1 + batch + 2 * row - column);
}

static float
op_value(int batch, cublasFillMode_t uplo, cublasDiagType_t diag,
         cublasOperation_t trans, int row, int column)
{
    if (trans == CUBLAS_OP_N)
        return triangular_value(batch, uplo, diag, row, column);
    return triangular_value(batch, uplo, diag, column, row);
}

static float
solution_value(int batch, int row, int column)
{
    return 0.375f * (float)(1 + batch * 2 + row * 3 - column * 2);
}

static int
run_case(cublasHandle_t handle, cudaStream_t stream,
         cublasSideMode_t side, cublasFillMode_t uplo,
         cublasOperation_t trans, cublasDiagType_t diag)
{
    const int order = side == CUBLAS_SIDE_LEFT ? kM : kN;
    const size_t a_stride = (size_t)kLda * (size_t)order + kGap;
    const size_t b_stride = (size_t)kLdb * (size_t)kN + kGap;
    const size_t a_elements = kBatch * a_stride;
    const size_t b_elements = kBatch * b_stride;
    const float alpha = 0.625f;
    float *host_a = NULL;
    float *host_b = NULL;
    float *actual_b = NULL;
    float *device_a = NULL;
    float *device_b = NULL;
    const float *host_a_array[kBatch];
    float *host_b_array[kBatch];
    const float **device_a_array = NULL;
    float **device_b_array = NULL;
    int passed = 0;

    host_a = malloc(a_elements * sizeof(*host_a));
    host_b = malloc(b_elements * sizeof(*host_b));
    actual_b = malloc(b_elements * sizeof(*actual_b));
    if (!host_a || !host_b || !actual_b) {
        fprintf(stderr, "host allocation failed\n");
        goto cleanup;
    }

    for (size_t index = 0; index < a_elements; ++index)
        host_a[index] = kGuard;
    for (size_t index = 0; index < b_elements; ++index)
        host_b[index] = kGuard;

    for (int batch = 0; batch < kBatch; ++batch) {
        float *a = host_a + (size_t)batch * a_stride;
        float *b = host_b + (size_t)batch * b_stride;
        for (int column = 0; column < order; ++column) {
            for (int row = 0; row < order; ++row) {
                if ((uplo == CUBLAS_FILL_MODE_UPPER && row <= column) ||
                    (uplo == CUBLAS_FILL_MODE_LOWER && row >= column)) {
                    a[row + (size_t)column * kLda] =
                        row == column && diag == CUBLAS_DIAG_UNIT
                            ? NAN
                            : triangular_value(batch, uplo, diag, row, column);
                } else {
                    a[row + (size_t)column * kLda] = NAN;
                }
            }
        }

        if (side == CUBLAS_SIDE_LEFT) {
            for (int column = 0; column < kN; ++column) {
                for (int row = 0; row < kM; ++row) {
                    float value = 0.0f;
                    for (int inner = 0; inner < kM; ++inner)
                        value += op_value(batch, uplo, diag, trans, row, inner) *
                                 solution_value(batch, inner, column);
                    b[row + (size_t)column * kLdb] = value / alpha;
                }
            }
        } else {
            for (int column = 0; column < kN; ++column) {
                for (int row = 0; row < kM; ++row) {
                    float value = 0.0f;
                    for (int inner = 0; inner < kN; ++inner)
                        value += solution_value(batch, row, inner) *
                                 op_value(batch, uplo, diag, trans, inner, column);
                    b[row + (size_t)column * kLdb] = value / alpha;
                }
            }
        }

        host_a_array[batch] = NULL;
        host_b_array[batch] = NULL;
    }

    CUDA_TRY(cudaMalloc((void **)&device_a, a_elements * sizeof(*device_a)));
    CUDA_TRY(cudaMalloc((void **)&device_b, b_elements * sizeof(*device_b)));
    CUDA_TRY(cudaMalloc((void **)&device_a_array, kBatch * sizeof(*device_a_array)));
    CUDA_TRY(cudaMalloc((void **)&device_b_array, kBatch * sizeof(*device_b_array)));

    for (int batch = 0; batch < kBatch; ++batch) {
        host_a_array[batch] = device_a + (size_t)batch * a_stride;
        host_b_array[batch] = device_b + (size_t)batch * b_stride;
    }
    CUDA_TRY(cudaMemcpy(device_a, host_a, a_elements * sizeof(*host_a), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_b, host_b, b_elements * sizeof(*host_b), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_a_array, host_a_array,
                        kBatch * sizeof(*device_a_array), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_b_array, host_b_array,
                        kBatch * sizeof(*device_b_array), cudaMemcpyHostToDevice));

    if (!check_blas(cublasStrsmBatched(handle, side, uplo, trans, diag,
                                       kM, kN, &alpha,
                                       device_a_array, kLda,
                                       device_b_array, kLdb, kBatch),
                    "cublasStrsmBatched"))
        goto cleanup;
    CUDA_TRY(cudaStreamSynchronize(stream));
    CUDA_TRY(cudaMemcpy(actual_b, device_b, b_elements * sizeof(*actual_b),
                        cudaMemcpyDeviceToHost));

    for (int batch = 0; batch < kBatch; ++batch) {
        const float *b = actual_b + (size_t)batch * b_stride;
        for (int column = 0; column < kN; ++column) {
            for (int row = 0; row < kM; ++row) {
                const float expected = solution_value(batch, row, column);
                const float actual = b[row + (size_t)column * kLdb];
                if (!isfinite(actual) || fabsf(actual - expected) > kTolerance) {
                    fprintf(stderr,
                            "STRSM mismatch side=%d uplo=%d trans=%d diag=%d batch=%d row=%d col=%d expected=%.8g actual=%.8g\n",
                            side, uplo, trans, diag, batch, row, column,
                            expected, actual);
                    goto cleanup;
                }
            }
        }
        for (int column = 0; column < kN; ++column)
            for (int row = kM; row < kLdb; ++row)
                if (b[row + (size_t)column * kLdb] != kGuard) {
                    fprintf(stderr, "STRSM overwrote B leading-dimension padding\n");
                    goto cleanup;
                }
        for (size_t index = (size_t)kLdb * kN; index < b_stride; ++index)
            if (b[index] != kGuard) {
                fprintf(stderr, "STRSM overwrote B batch gap\n");
                goto cleanup;
            }
    }

    passed = 1;
cleanup:
    if (device_b_array)
        (void)cudaFree(device_b_array);
    if (device_a_array)
        (void)cudaFree(device_a_array);
    if (device_b)
        (void)cudaFree(device_b);
    if (device_a)
        (void)cudaFree(device_a);
    free(actual_b);
    free(host_b);
    free(host_a);
    return passed;
}

static int
check_invalid_arguments(cublasHandle_t handle)
{
    const float alpha = 1.0f;
    const float **null_a = NULL;
    float **null_b = NULL;
#define EXPECT_INVALID(expression) do { \
    cublasStatus_t status = (expression); \
    if (status != CUBLAS_STATUS_INVALID_VALUE) { \
        fprintf(stderr, "%s returned %s, expected INVALID_VALUE\n", #expression, \
                cublasGetStatusName(status)); \
        return 0; \
    } \
} while (0)

    if (cublasStrsmBatched(NULL, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER,
                           CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, 1, 1,
                           &alpha, null_a, 1, null_b, 1, 1) !=
        CUBLAS_STATUS_NOT_INITIALIZED) {
        fprintf(stderr, "null cuBLAS handle should be NOT_INITIALIZED\n");
        return 0;
    }
    EXPECT_INVALID(cublasStrsmBatched(handle, (cublasSideMode_t)99,
                                      CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                                      CUBLAS_DIAG_NON_UNIT, 1, 1, &alpha,
                                      null_a, 1, null_b, 1, 1));
    EXPECT_INVALID(cublasStrsmBatched(handle, CUBLAS_SIDE_LEFT,
                                      CUBLAS_FILL_MODE_FULL, CUBLAS_OP_N,
                                      CUBLAS_DIAG_NON_UNIT, 1, 1, &alpha,
                                      null_a, 1, null_b, 1, 1));
    EXPECT_INVALID(cublasStrsmBatched(handle, CUBLAS_SIDE_LEFT,
                                      CUBLAS_FILL_MODE_UPPER, (cublasOperation_t)99,
                                      CUBLAS_DIAG_NON_UNIT, 1, 1, &alpha,
                                      null_a, 1, null_b, 1, 1));
    EXPECT_INVALID(cublasStrsmBatched(handle, CUBLAS_SIDE_LEFT,
                                      CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                                      (cublasDiagType_t)99, 1, 1, &alpha,
                                      null_a, 1, null_b, 1, 1));
    EXPECT_INVALID(cublasStrsmBatched(handle, CUBLAS_SIDE_LEFT,
                                      CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                                      CUBLAS_DIAG_NON_UNIT, -1, 1, &alpha,
                                      null_a, 1, null_b, 1, 1));
    EXPECT_INVALID(cublasStrsmBatched(handle, CUBLAS_SIDE_LEFT,
                                      CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                                      CUBLAS_DIAG_NON_UNIT, 2, 1, &alpha,
                                      null_a, 1, null_b, 2, 1));
    EXPECT_INVALID(cublasStrsmBatched(handle, CUBLAS_SIDE_LEFT,
                                      CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                                      CUBLAS_DIAG_NON_UNIT, 2, 1, &alpha,
                                      null_a, 2, null_b, 1, 1));
    EXPECT_INVALID(cublasStrsmBatched(handle, CUBLAS_SIDE_LEFT,
                                      CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                                      CUBLAS_DIAG_NON_UNIT, 1, 1, NULL,
                                      null_a, 1, null_b, 1, 1));
    EXPECT_INVALID(cublasStrsmBatched(handle, CUBLAS_SIDE_LEFT,
                                      CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                                      CUBLAS_DIAG_NON_UNIT, 1, 1, &alpha,
                                      null_a, 1, null_b, 1, -1));
    EXPECT_INVALID(cublasStrsmBatched(handle, CUBLAS_SIDE_LEFT,
                                      CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                                      CUBLAS_DIAG_NON_UNIT, 1, -1, &alpha,
                                      null_a, 1, null_b, 1, 1));

    if (cublasStrsmBatched(handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER,
                           CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, 1, 1,
                           &alpha, null_a, 1, null_b, 1, 0) != CUBLAS_STATUS_SUCCESS ||
        cublasStrsmBatched(handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER,
                           CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, 0, 1,
                           &alpha, null_a, 1, null_b, 1, 1) != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "STRSM zero batch/zero size should be a no-op\n");
        return 0;
    }
#undef EXPECT_INVALID
    return 1;
}

int
main(void)
{
    cublasHandle_t handle = NULL;
    cudaStream_t stream = NULL;
    int passed = 0;

    if (!check_cuda(cudaStreamCreate(&stream), "cudaStreamCreate") ||
        !check_blas(cublasCreate_v2(&handle), "cublasCreate_v2") ||
        !check_blas(cublasSetStream_v2(handle, stream), "cublasSetStream_v2"))
        goto cleanup;
    if (!check_invalid_arguments(handle))
        goto cleanup;

    for (int side = CUBLAS_SIDE_LEFT; side <= CUBLAS_SIDE_RIGHT; ++side) {
        for (int uplo = CUBLAS_FILL_MODE_LOWER; uplo <= CUBLAS_FILL_MODE_UPPER; ++uplo) {
            for (int trans = CUBLAS_OP_N; trans <= CUBLAS_OP_C; ++trans) {
                for (int diag = CUBLAS_DIAG_NON_UNIT; diag <= CUBLAS_DIAG_UNIT; ++diag) {
                    if (!run_case(handle, stream, (cublasSideMode_t)side,
                                  (cublasFillMode_t)uplo,
                                  (cublasOperation_t)trans,
                                  (cublasDiagType_t)diag))
                        goto cleanup;
                }
            }
        }
    }
    passed = 1;
cleanup:
    if (handle) {
        cublasStatus_t status = cublasDestroy_v2(handle);
        if (status != CUBLAS_STATUS_SUCCESS) {
            fprintf(stderr, "cublasDestroy_v2 failed: %s\n", cublasGetStatusName(status));
            passed = 0;
        }
    }
    if (stream) {
        cudaError_t status = cudaStreamDestroy(stream);
        if (status != cudaSuccess) {
            fprintf(stderr, "cudaStreamDestroy failed: %s\n", cudaGetErrorName(status));
            passed = 0;
        }
    }
    if (!passed)
        return 1;
    puts("PASS: cublasStrsmBatched left/right, upper/lower, N/T/C, unit/non-unit, batching and guards");
    return 0;
}
