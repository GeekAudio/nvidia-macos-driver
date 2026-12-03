#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { kBatchCount = 3, kM = 5, kN = 4, kK = 7, kGuard = 19 };
static const double kSentinel = -9137.125;

static double
matrix_value(int batch, int row, int column, int salt)
{
    const int value = (batch * 13 + row * 7 + column * 5 + salt * 3) % 29 - 14;
    return (double)value / 16.0;
}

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

static int
run_case(cublasHandle_t handle,
         cudaStream_t stream,
         cublasOperation_t transa,
         cublasOperation_t transb,
         int strided,
         int device_scalars,
         int negative_strides,
         double alpha,
         double beta)
{
    const int batch_count = strided ? kBatchCount : 1;
    const int a_rows = transa == CUBLAS_OP_N ? kM : kK;
    const int a_columns = transa == CUBLAS_OP_N ? kK : kM;
    const int b_rows = transb == CUBLAS_OP_N ? kK : kN;
    const int b_columns = transb == CUBLAS_OP_N ? kN : kK;
    const int lda = a_rows + 2;
    const int ldb = b_rows + 1;
    const int ldc = kM + 3;
    const long long stride_a = (long long)lda * a_columns + 7;
    const long long stride_b = (long long)ldb * b_columns + 5;
    const long long stride_c = (long long)ldc * kN + 11;
    const long long api_stride_a = negative_strides ? -stride_a : stride_a;
    const long long api_stride_b = negative_strides ? -stride_b : stride_b;
    const long long api_stride_c = negative_strides ? -stride_c : stride_c;
    const size_t a_span = (size_t)(a_columns - 1) * lda + a_rows;
    const size_t b_span = (size_t)(b_columns - 1) * ldb + b_rows;
    const size_t c_span = (size_t)(kN - 1) * ldc + kM;
    const size_t a_count = (size_t)(batch_count - 1) * (size_t)stride_a + a_span + kGuard;
    const size_t b_count = (size_t)(batch_count - 1) * (size_t)stride_b + b_span + kGuard;
    const size_t c_count = (size_t)(batch_count - 1) * (size_t)stride_c + c_span + kGuard;
    const size_t a_bytes = a_count * sizeof(double);
    const size_t b_bytes = b_count * sizeof(double);
    const size_t c_bytes = c_count * sizeof(double);
    double *host_a = NULL, *host_b = NULL, *host_c = NULL, *expected = NULL;
    double *device_a = NULL, *device_b = NULL, *device_c = NULL;
    double *device_alpha = NULL, *device_beta = NULL;
    const double tolerance = 2.0e-13;
    int passed = 0;

    host_a = malloc(a_bytes);
    host_b = malloc(b_bytes);
    host_c = malloc(c_bytes);
    expected = malloc(c_bytes);
    if (!host_a || !host_b || !host_c || !expected) {
        fprintf(stderr, "host allocation failed\n");
        goto cleanup;
    }
    for (size_t i = 0; i < a_count; ++i)
        host_a[i] = kSentinel;
    for (size_t i = 0; i < b_count; ++i)
        host_b[i] = kSentinel;
    for (size_t i = 0; i < c_count; ++i)
        host_c[i] = kSentinel;

    for (int batch = 0; batch < batch_count; ++batch) {
        const int physical_batch = negative_strides ? batch_count - batch - 1 : batch;
        const size_t a_base = (size_t)physical_batch * (strided ? (size_t)stride_a : 0u);
        const size_t b_base = (size_t)physical_batch * (strided ? (size_t)stride_b : 0u);
        const size_t c_base = (size_t)physical_batch * (strided ? (size_t)stride_c : 0u);
        for (int column = 0; column < a_columns; ++column) {
            for (int row = 0; row < a_rows; ++row) {
                const size_t index = a_base + (size_t)row + (size_t)column * lda;
                host_a[index] = alpha == 0.0 ? NAN : matrix_value(batch, row, column, 1);
            }
        }
        for (int column = 0; column < b_columns; ++column) {
            for (int row = 0; row < b_rows; ++row) {
                const size_t index = b_base + (size_t)row + (size_t)column * ldb;
                host_b[index] = alpha == 0.0 ? NAN : matrix_value(batch, row, column, 2);
            }
        }
        for (int column = 0; column < kN; ++column) {
            for (int row = 0; row < kM; ++row) {
                const size_t c_index = c_base + (size_t)row + (size_t)column * ldc;
                host_c[c_index] = beta == 0.0 ? NAN : matrix_value(batch, row, column, 3);
            }
        }
    }
    memcpy(expected, host_c, c_bytes);

    if (!check_cuda(cudaMalloc((void **)&device_a, a_bytes), "cudaMalloc A") ||
        !check_cuda(cudaMalloc((void **)&device_b, b_bytes), "cudaMalloc B") ||
        !check_cuda(cudaMalloc((void **)&device_c, c_bytes), "cudaMalloc C") ||
        !check_cuda(cudaMemcpy(device_a, host_a, a_bytes, cudaMemcpyHostToDevice), "upload A") ||
        !check_cuda(cudaMemcpy(device_b, host_b, b_bytes, cudaMemcpyHostToDevice), "upload B") ||
        !check_cuda(cudaMemcpy(device_c, host_c, c_bytes, cudaMemcpyHostToDevice), "upload C"))
        goto cleanup;

    if (device_scalars &&
        (!check_cuda(cudaMalloc((void **)&device_alpha, sizeof(double)), "cudaMalloc alpha") ||
         !check_cuda(cudaMalloc((void **)&device_beta, sizeof(double)), "cudaMalloc beta") ||
         !check_cuda(cudaMemcpy(device_alpha, &alpha, sizeof(alpha), cudaMemcpyHostToDevice),
                     "upload alpha") ||
         !check_cuda(cudaMemcpy(device_beta, &beta, sizeof(beta), cudaMemcpyHostToDevice),
                     "upload beta")))
        goto cleanup;

    const double *alpha_pointer = device_scalars ? device_alpha : &alpha;
    const double *beta_pointer = device_scalars ? device_beta : &beta;
    double *api_a = device_a;
    double *api_b = device_b;
    double *api_c = device_c;
    if (negative_strides) {
        api_a += (size_t)(batch_count - 1) * (size_t)stride_a;
        api_b += (size_t)(batch_count - 1) * (size_t)stride_b;
        api_c += (size_t)(batch_count - 1) * (size_t)stride_c;
    }
    if (!check_blas(cublasSetPointerMode_v2(
                        handle, device_scalars ? CUBLAS_POINTER_MODE_DEVICE
                                               : CUBLAS_POINTER_MODE_HOST),
                    "cublasSetPointerMode") ||
        !check_blas(cublasSetStream_v2(handle, stream), "cublasSetStream"))
        goto cleanup;

    cublasStatus_t status;
    if (strided) {
        status = cublasDgemmStridedBatched(handle, transa, transb,
                                            kM, kN, kK, alpha_pointer,
                                            api_a, lda, api_stride_a,
                                            api_b, ldb, api_stride_b,
                                            beta_pointer, api_c, ldc,
                                            api_stride_c, batch_count);
    } else {
        status = cublasDgemm_v2(handle, transa, transb,
                                kM, kN, kK, alpha_pointer,
                                device_a, lda, device_b, ldb,
                                beta_pointer, device_c, ldc);
    }
    if (!check_blas(status, strided ? "cublasDgemmStridedBatched" : "cublasDgemm_v2") ||
        !check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize") ||
        !check_cuda(cudaMemcpy(host_c, device_c, c_bytes, cudaMemcpyDeviceToHost),
                    "download C"))
        goto cleanup;

    for (int batch = 0; batch < batch_count; ++batch) {
        const int physical_batch = negative_strides ? batch_count - batch - 1 : batch;
        const size_t a_base = (size_t)physical_batch * (strided ? (size_t)stride_a : 0u);
        const size_t b_base = (size_t)physical_batch * (strided ? (size_t)stride_b : 0u);
        const size_t c_base = (size_t)physical_batch * (strided ? (size_t)stride_c : 0u);
        for (int column = 0; column < kN; ++column) {
            for (int row = 0; row < kM; ++row) {
                double sum = 0.0;
                if (alpha != 0.0) {
                    for (int inner = 0; inner < kK; ++inner) {
                        const size_t a_index = transa == CUBLAS_OP_N
                            ? a_base + (size_t)row + (size_t)inner * lda
                            : a_base + (size_t)inner + (size_t)row * lda;
                        const size_t b_index = transb == CUBLAS_OP_N
                            ? b_base + (size_t)inner + (size_t)column * ldb
                            : b_base + (size_t)column + (size_t)inner * ldb;
                        sum = fma(host_a[a_index], host_b[b_index], sum);
                    }
                }
                const size_t c_index = c_base + (size_t)row + (size_t)column * ldc;
                const double old_c = beta == 0.0 ? 0.0 : expected[c_index];
                expected[c_index] = fma(beta, old_c, alpha * sum);
            }
        }
    }

    for (size_t i = 0; i < c_count; ++i) {
        const double error = fabs(host_c[i] - expected[i]);
        if (!(error <= tolerance * (1.0 + fabs(expected[i]))) &&
            !(isnan(host_c[i]) && isnan(expected[i]))) {
            fprintf(stderr, "C[%zu] mismatch: got %.17g expected %.17g\n",
                    i, host_c[i], expected[i]);
            goto cleanup;
        }
    }
    passed = 1;

cleanup:
    if (device_alpha)
        cudaFree(device_alpha);
    if (device_beta)
        cudaFree(device_beta);
    if (device_a)
        cudaFree(device_a);
    if (device_b)
        cudaFree(device_b);
    if (device_c)
        cudaFree(device_c);
    free(host_a);
    free(host_b);
    free(host_c);
    free(expected);
    return passed;
}

static int
check_invalid_batches(cublasHandle_t handle, cudaStream_t stream)
{
    const double alpha = 1.0, beta = 0.0;
    const int lda = kM, ldb = kK, ldc = kM;
    const long long span_a = (long long)lda * kK;
    const long long span_b = (long long)ldb * kN;
    const long long span_c = (long long)ldc * kN;
    double *a = NULL, *b = NULL, *c = NULL;
    double untouched[2 * kM * kN];
    int passed = 0;

    if (!check_cuda(cudaMalloc((void **)&a, (size_t)2 * span_a * sizeof(double)), "invalid A alloc") ||
        !check_cuda(cudaMalloc((void **)&b, (size_t)2 * span_b * sizeof(double)), "invalid B alloc") ||
        !check_cuda(cudaMalloc((void **)&c, sizeof(untouched)), "invalid C alloc") ||
        !check_cuda(cudaMemset(c, 0x5a, sizeof(untouched)), "initialize invalid C") ||
        !check_blas(cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_HOST), "set host scalar") ||
        !check_blas(cublasSetStream_v2(handle, stream), "set test stream"))
        goto cleanup;

    cublasStatus_t status = cublasDgemmStridedBatched(
        handle, CUBLAS_OP_N, CUBLAS_OP_N, kM, kN, kK,
        &alpha, a, lda, span_a, b, ldb, span_b, &beta,
        c, ldc, span_c - 1, 2);
    if (status != CUBLAS_STATUS_INVALID_VALUE) {
        fprintf(stderr, "overlapping output batches returned %s\n",
                cublasGetStatusName(status));
        goto cleanup;
    }
    status = cublasDgemmStridedBatched(
        handle, CUBLAS_OP_N, CUBLAS_OP_N, kM, kN, kK,
        &alpha, a, lda, 0, b, ldb, span_b, &beta,
        c, ldc, span_c, 2);
    if (status != CUBLAS_STATUS_INVALID_VALUE) {
        fprintf(stderr, "zero input stride returned %s\n",
                cublasGetStatusName(status));
        goto cleanup;
    }
    status = cublasDgemmStridedBatched(
        handle, CUBLAS_OP_N, CUBLAS_OP_N, kM, kN, kK,
        &alpha, a, lda, LLONG_MAX, b, ldb, span_b, &beta,
        c, ldc, span_c, 2);
    if (status != CUBLAS_STATUS_INVALID_VALUE) {
        fprintf(stderr, "overflowing input stride returned %s\n",
                cublasGetStatusName(status));
        goto cleanup;
    }
    if (!check_cuda(cudaMemcpy(untouched, c, sizeof(untouched), cudaMemcpyDeviceToHost),
                    "verify invalid calls did not write C"))
        goto cleanup;
    for (size_t i = 0; i < sizeof(untouched); ++i) {
        if (((const unsigned char *)untouched)[i] != 0x5a) {
            fprintf(stderr, "invalid call changed C byte %zu\n", i);
            goto cleanup;
        }
    }
    passed = 1;

cleanup:
    if (a)
        cudaFree(a);
    if (b)
        cudaFree(b);
    if (c)
        cudaFree(c);
    return passed;
}

int
main(void)
{
    static const cublasOperation_t operations[] = {
        CUBLAS_OP_N, CUBLAS_OP_T, CUBLAS_OP_C
    };
    cublasHandle_t handle = NULL;
    cudaStream_t stream = NULL;
    int passed = 0;

    if (!check_cuda(cudaStreamCreate(&stream), "cudaStreamCreate") ||
        !check_blas(cublasCreate_v2(&handle), "cublasCreate"))
        goto cleanup;

    for (size_t a = 0; a < sizeof(operations) / sizeof(operations[0]); ++a) {
        for (size_t b = 0; b < sizeof(operations) / sizeof(operations[0]); ++b) {
            const double beta = (a == 0 && b == 0) ? 0.0 : -0.375;
            if (!run_case(handle, stream, operations[a], operations[b],
                          1, 0, 0, 0.6875, beta))
                goto cleanup;
        }
    }
    if (!run_case(handle, stream, CUBLAS_OP_C, CUBLAS_OP_N,
                  0, 1, 0, 0.8125, -0.25) ||
        !run_case(handle, stream, CUBLAS_OP_T, CUBLAS_OP_C,
                  1, 1, 0, 0.5, 0.0) ||
        !run_case(handle, stream, CUBLAS_OP_N, CUBLAS_OP_T,
                  0, 0, 0, 0.0, 0.5) ||
        !run_case(handle, stream, CUBLAS_OP_T, CUBLAS_OP_N,
                  1, 1, 0, 0.0, 0.5) ||
        !run_case(handle, stream, CUBLAS_OP_N, CUBLAS_OP_C,
                  1, 0, 1, -0.375, 0.625) ||
        !check_invalid_batches(handle, stream))
        goto cleanup;

    passed = 1;
    puts("PASS cuBLAS FP64 GEMM CPU oracle, transpose, batches, scalars and guards");

cleanup:
    if (handle)
        cublasDestroy_v2(handle);
    if (stream)
        cudaStreamDestroy(stream);
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
