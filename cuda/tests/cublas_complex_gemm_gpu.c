#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { kBatchCount = 3, kM = 5, kN = 4, kK = 7, kGuard = 13 };
static const double kSentinel = -1237.25;

struct host_complex {
    double real;
    double imag;
};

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

static double
matrix_value(int batch, int row, int column, int salt)
{
    const int value = (batch * 17 + row * 11 + column * 7 + salt * 5) % 37 - 18;
    return (double)value / 16.0;
}

static void
store_complex(void *buffer, size_t index, int is_double, double real, double imag)
{
    if (is_double) {
        double *values = (double *)buffer;
        values[2u * index] = real;
        values[2u * index + 1u] = imag;
    } else {
        float *values = (float *)buffer;
        values[2u * index] = (float)real;
        values[2u * index + 1u] = (float)imag;
    }
}

static struct host_complex
load_complex(const void *buffer, size_t index, int is_double)
{
    struct host_complex value;
    if (is_double) {
        const double *values = (const double *)buffer;
        value.real = values[2u * index];
        value.imag = values[2u * index + 1u];
    } else {
        const float *values = (const float *)buffer;
        value.real = values[2u * index];
        value.imag = values[2u * index + 1u];
    }
    return value;
}

static struct host_complex
complex_multiply(struct host_complex a, struct host_complex b)
{
    struct host_complex result = {
        a.real * b.real - a.imag * b.imag,
        a.real * b.imag + a.imag * b.real
    };
    return result;
}

static size_t
matrix_span(int rows, int columns, int ld)
{
    return (size_t)(columns - 1) * (size_t)ld + (size_t)rows;
}

static int
run_case(cublasHandle_t handle,
         cudaStream_t stream,
         int is_double,
         cublasOperation_t transa,
         cublasOperation_t transb,
         int strided,
         int device_scalars,
         int negative_strides,
         double alpha_real,
         double alpha_imag,
         double beta_real,
         double beta_imag)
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
    const size_t a_span = matrix_span(a_rows, a_columns, lda);
    const size_t b_span = matrix_span(b_rows, b_columns, ldb);
    const size_t c_span = matrix_span(kM, kN, ldc);
    const size_t a_count = (size_t)(batch_count - 1) * (size_t)stride_a + a_span + kGuard;
    const size_t b_count = (size_t)(batch_count - 1) * (size_t)stride_b + b_span + kGuard;
    const size_t c_count = (size_t)(batch_count - 1) * (size_t)stride_c + c_span + kGuard;
    const size_t element_bytes = is_double ? sizeof(cuDoubleComplex) : sizeof(cuComplex);
    const size_t a_bytes = a_count * element_bytes;
    const size_t b_bytes = b_count * element_bytes;
    const size_t c_bytes = c_count * element_bytes;
    const double tolerance = is_double ? 3.0e-12 : 4.0e-5;
    void *host_a = NULL, *host_b = NULL, *host_c = NULL, *expected = NULL;
    void *device_a = NULL, *device_b = NULL, *device_c = NULL;
    void *device_alpha = NULL, *device_beta = NULL;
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
        store_complex(host_a, i, is_double, kSentinel, -kSentinel);
    for (size_t i = 0; i < b_count; ++i)
        store_complex(host_b, i, is_double, kSentinel, -kSentinel);
    for (size_t i = 0; i < c_count; ++i)
        store_complex(host_c, i, is_double, kSentinel, -kSentinel);

    for (int batch = 0; batch < batch_count; ++batch) {
        const int physical_batch = negative_strides ? batch_count - batch - 1 : batch;
        const size_t a_base = (size_t)physical_batch * (strided ? (size_t)stride_a : 0u);
        const size_t b_base = (size_t)physical_batch * (strided ? (size_t)stride_b : 0u);
        const size_t c_base = (size_t)physical_batch * (strided ? (size_t)stride_c : 0u);
        for (int column = 0; column < a_columns; ++column) {
            for (int row = 0; row < a_rows; ++row) {
                const size_t index = a_base + (size_t)row + (size_t)column * lda;
                const double real = alpha_real == 0.0 && alpha_imag == 0.0
                    ? NAN : matrix_value(batch, row, column, 1);
                const double imag = alpha_real == 0.0 && alpha_imag == 0.0
                    ? NAN : matrix_value(batch, row, column, 2);
                store_complex(host_a, index, is_double, real, imag);
            }
        }
        for (int column = 0; column < b_columns; ++column) {
            for (int row = 0; row < b_rows; ++row) {
                const size_t index = b_base + (size_t)row + (size_t)column * ldb;
                const double real = alpha_real == 0.0 && alpha_imag == 0.0
                    ? NAN : matrix_value(batch, row, column, 3);
                const double imag = alpha_real == 0.0 && alpha_imag == 0.0
                    ? NAN : matrix_value(batch, row, column, 4);
                store_complex(host_b, index, is_double, real, imag);
            }
        }
        for (int column = 0; column < kN; ++column) {
            for (int row = 0; row < kM; ++row) {
                const size_t index = c_base + (size_t)row + (size_t)column * ldc;
                const int beta_zero = beta_real == 0.0 && beta_imag == 0.0;
                store_complex(host_c, index, is_double,
                              beta_zero ? NAN : matrix_value(batch, row, column, 5),
                              beta_zero ? NAN : matrix_value(batch, row, column, 6));
            }
        }
    }
    memcpy(expected, host_c, c_bytes);

    if (!check_cuda(cudaMalloc(&device_a, a_bytes), "cudaMalloc A") ||
        !check_cuda(cudaMalloc(&device_b, b_bytes), "cudaMalloc B") ||
        !check_cuda(cudaMalloc(&device_c, c_bytes), "cudaMalloc C") ||
        !check_cuda(cudaMemcpy(device_a, host_a, a_bytes, cudaMemcpyHostToDevice), "upload A") ||
        !check_cuda(cudaMemcpy(device_b, host_b, b_bytes, cudaMemcpyHostToDevice), "upload B") ||
        !check_cuda(cudaMemcpy(device_c, host_c, c_bytes, cudaMemcpyHostToDevice), "upload C"))
        goto cleanup;

    if (is_double) {
        const cuDoubleComplex alpha = { alpha_real, alpha_imag };
        const cuDoubleComplex beta = { beta_real, beta_imag };
        if (device_scalars &&
            (!check_cuda(cudaMalloc(&device_alpha, sizeof(alpha)), "cudaMalloc alpha") ||
             !check_cuda(cudaMemcpy(device_alpha, &alpha, sizeof(alpha), cudaMemcpyHostToDevice),
                         "upload alpha")))
            goto cleanup;
        if (device_scalars &&
            (!check_cuda(cudaMalloc(&device_beta, sizeof(beta)), "cudaMalloc beta") ||
             !check_cuda(cudaMemcpy(device_beta, &beta, sizeof(beta), cudaMemcpyHostToDevice),
                         "upload beta")))
            goto cleanup;
    } else {
        const cuComplex alpha = { (float)alpha_real, (float)alpha_imag };
        const cuComplex beta = { (float)beta_real, (float)beta_imag };
        if (device_scalars &&
            (!check_cuda(cudaMalloc(&device_alpha, sizeof(alpha)), "cudaMalloc alpha") ||
             !check_cuda(cudaMemcpy(device_alpha, &alpha, sizeof(alpha), cudaMemcpyHostToDevice),
                         "upload alpha")))
            goto cleanup;
        if (device_scalars &&
            (!check_cuda(cudaMalloc(&device_beta, sizeof(beta)), "cudaMalloc beta") ||
             !check_cuda(cudaMemcpy(device_beta, &beta, sizeof(beta), cudaMemcpyHostToDevice),
                         "upload beta")))
            goto cleanup;
    }

    /* Keep host scalar objects live while the synchronous API reads them. */
    cuComplex alpha_c = { (float)alpha_real, (float)alpha_imag };
    cuComplex beta_c = { (float)beta_real, (float)beta_imag };
    cuDoubleComplex alpha_z = { alpha_real, alpha_imag };
    cuDoubleComplex beta_z = { beta_real, beta_imag };
    const void *alpha_pointer = device_scalars ? device_alpha
        : (is_double ? (const void *)&alpha_z : (const void *)&alpha_c);
    const void *beta_pointer = device_scalars ? device_beta
        : (is_double ? (const void *)&beta_z : (const void *)&beta_c);
    void *api_a = (unsigned char *)device_a +
        (negative_strides ? (size_t)(batch_count - 1) * (size_t)stride_a * element_bytes : 0u);
    void *api_b = (unsigned char *)device_b +
        (negative_strides ? (size_t)(batch_count - 1) * (size_t)stride_b * element_bytes : 0u);
    void *api_c = (unsigned char *)device_c +
        (negative_strides ? (size_t)(batch_count - 1) * (size_t)stride_c * element_bytes : 0u);
    if (!check_blas(cublasSetPointerMode_v2(
                        handle, device_scalars ? CUBLAS_POINTER_MODE_DEVICE
                                               : CUBLAS_POINTER_MODE_HOST),
                    "cublasSetPointerMode") ||
        !check_blas(cublasSetStream_v2(handle, stream), "cublasSetStream"))
        goto cleanup;

    cublasStatus_t status;
    if (is_double) {
        if (strided) {
            status = cublasZgemmStridedBatched(
                handle, transa, transb, kM, kN, kK,
                (const cuDoubleComplex *)alpha_pointer,
                (const cuDoubleComplex *)api_a, lda, api_stride_a,
                (const cuDoubleComplex *)api_b, ldb, api_stride_b,
                (const cuDoubleComplex *)beta_pointer,
                (cuDoubleComplex *)api_c, ldc, api_stride_c, batch_count);
        } else {
            status = cublasZgemm_v2(
                handle, transa, transb, kM, kN, kK,
                (const cuDoubleComplex *)alpha_pointer,
                (const cuDoubleComplex *)device_a, lda,
                (const cuDoubleComplex *)device_b, ldb,
                (const cuDoubleComplex *)beta_pointer,
                (cuDoubleComplex *)device_c, ldc);
        }
    } else {
        if (strided) {
            status = cublasCgemmStridedBatched(
                handle, transa, transb, kM, kN, kK,
                (const cuComplex *)alpha_pointer,
                (const cuComplex *)api_a, lda, api_stride_a,
                (const cuComplex *)api_b, ldb, api_stride_b,
                (const cuComplex *)beta_pointer,
                (cuComplex *)api_c, ldc, api_stride_c, batch_count);
        } else {
            status = cublasCgemm_v2(
                handle, transa, transb, kM, kN, kK,
                (const cuComplex *)alpha_pointer,
                (const cuComplex *)device_a, lda,
                (const cuComplex *)device_b, ldb,
                (const cuComplex *)beta_pointer,
                (cuComplex *)device_c, ldc);
        }
    }
    if (!check_blas(status, is_double ? "complex FP64 GEMM" : "complex FP32 GEMM") ||
        !check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize") ||
        !check_cuda(cudaMemcpy(host_c, device_c, c_bytes, cudaMemcpyDeviceToHost), "download C"))
        goto cleanup;

    for (int batch = 0; batch < batch_count; ++batch) {
        const int physical_batch = negative_strides ? batch_count - batch - 1 : batch;
        const size_t a_base = (size_t)physical_batch * (strided ? (size_t)stride_a : 0u);
        const size_t b_base = (size_t)physical_batch * (strided ? (size_t)stride_b : 0u);
        const size_t c_base = (size_t)physical_batch * (strided ? (size_t)stride_c : 0u);
        for (int column = 0; column < kN; ++column) {
            for (int row = 0; row < kM; ++row) {
                struct host_complex sum = { 0.0, 0.0 };
                if (alpha_real != 0.0 || alpha_imag != 0.0) {
                    for (int inner = 0; inner < kK; ++inner) {
                        const size_t a_index = transa == CUBLAS_OP_N
                            ? a_base + (size_t)row + (size_t)inner * lda
                            : a_base + (size_t)inner + (size_t)row * lda;
                        const size_t b_index = transb == CUBLAS_OP_N
                            ? b_base + (size_t)inner + (size_t)column * ldb
                            : b_base + (size_t)column + (size_t)inner * ldb;
                        struct host_complex av = load_complex(host_a, a_index, is_double);
                        struct host_complex bv = load_complex(host_b, b_index, is_double);
                        if (transa == CUBLAS_OP_C)
                            av.imag = -av.imag;
                        if (transb == CUBLAS_OP_C)
                            bv.imag = -bv.imag;
                        const struct host_complex product = complex_multiply(av, bv);
                        sum.real += product.real;
                        sum.imag += product.imag;
                    }
                }
                const struct host_complex alpha = { alpha_real, alpha_imag };
                struct host_complex value = complex_multiply(alpha, sum);
                const size_t c_index = c_base + (size_t)row + (size_t)column * ldc;
                if (beta_real != 0.0 || beta_imag != 0.0) {
                    const struct host_complex beta = { beta_real, beta_imag };
                    const struct host_complex old_c = load_complex(expected, c_index, is_double);
                    const struct host_complex scaled_c = complex_multiply(beta, old_c);
                    value.real += scaled_c.real;
                    value.imag += scaled_c.imag;
                }
                store_complex(expected, c_index, is_double, value.real, value.imag);
            }
        }
    }

    for (size_t i = 0; i < c_count; ++i) {
        const struct host_complex got = load_complex(host_c, i, is_double);
        const struct host_complex want = load_complex(expected, i, is_double);
        const double real_error = fabs(got.real - want.real);
        const double imag_error = fabs(got.imag - want.imag);
        if (!(real_error <= tolerance * (1.0 + fabs(want.real)) ||
              (isnan(got.real) && isnan(want.real))) ||
            !(imag_error <= tolerance * (1.0 + fabs(want.imag)) ||
              (isnan(got.imag) && isnan(want.imag)))) {
            fprintf(stderr,
                    "complex C[%zu] mismatch: got (%.9g, %.9g), expected (%.9g, %.9g)\n",
                    i, got.real, got.imag, want.real, want.imag);
            goto cleanup;
        }
    }
    passed = 1;

cleanup:
    if (device_scalars) {
        if (device_alpha)
            cudaFree(device_alpha);
        if (device_beta)
            cudaFree(device_beta);
    }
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
    const cuDoubleComplex alpha = { 1.0, -0.25 }, beta = { 0.0, 0.0 };
    const int lda = kM, ldb = kK, ldc = kM;
    const long long span_a = (long long)lda * kK;
    const long long span_b = (long long)ldb * kN;
    const long long span_c = (long long)ldc * kN;
    cuDoubleComplex *a = NULL, *b = NULL, *c = NULL;
    unsigned char untouched[2 * kM * kN * sizeof(cuDoubleComplex)];
    int passed = 0;

    if (!check_cuda(cudaMalloc((void **)&a, (size_t)2 * span_a * sizeof(*a)), "invalid A alloc") ||
        !check_cuda(cudaMalloc((void **)&b, (size_t)2 * span_b * sizeof(*b)), "invalid B alloc") ||
        !check_cuda(cudaMalloc((void **)&c, sizeof(untouched)), "invalid C alloc") ||
        !check_cuda(cudaMemset(c, 0x5a, sizeof(untouched)), "initialize invalid C") ||
        !check_blas(cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_HOST), "set host scalar") ||
        !check_blas(cublasSetStream_v2(handle, stream), "set test stream"))
        goto cleanup;

    cublasStatus_t status = cublasZgemmStridedBatched(
        handle, CUBLAS_OP_N, CUBLAS_OP_N, kM, kN, kK,
        &alpha, a, lda, span_a, b, ldb, span_b, &beta, c, ldc, span_c - 1, 2);
    if (status != CUBLAS_STATUS_INVALID_VALUE) {
        fprintf(stderr, "overlapping complex output batches returned %s\n",
                cublasGetStatusName(status));
        goto cleanup;
    }
    status = cublasZgemmStridedBatched(
        handle, CUBLAS_OP_N, CUBLAS_OP_N, kM, kN, kK,
        &alpha, a, lda, LLONG_MAX, b, ldb, span_b, &beta, c, ldc, span_c, 2);
    if (status != CUBLAS_STATUS_INVALID_VALUE) {
        fprintf(stderr, "overflowing complex input stride returned %s\n",
                cublasGetStatusName(status));
        goto cleanup;
    }
    if (!check_cuda(cudaMemcpy(untouched, c, sizeof(untouched), cudaMemcpyDeviceToHost),
                    "verify invalid calls did not write C"))
        goto cleanup;
    for (size_t i = 0; i < sizeof(untouched); ++i) {
        if (untouched[i] != 0x5a) {
            fprintf(stderr, "invalid complex call changed C byte %zu\n", i);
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
    int device_count = 0;
    int passed = 0;

    const cudaError_t device_status = cudaGetDeviceCount(&device_count);
    if (device_status != cudaSuccess || device_count == 0) {
        fprintf(stderr, "SKIP complex GEMM GPU regression: %s\n",
                device_status == cudaSuccess ? "no CUDA device" : cudaGetErrorString(device_status));
        return 77;
    }
    if (!check_cuda(cudaStreamCreate(&stream), "cudaStreamCreate") ||
        !check_blas(cublasCreate_v2(&handle), "cublasCreate"))
        goto cleanup;

    for (int is_double = 0; is_double <= 1; ++is_double) {
        for (size_t a = 0; a < sizeof(operations) / sizeof(operations[0]); ++a) {
            for (size_t b = 0; b < sizeof(operations) / sizeof(operations[0]); ++b) {
                const double beta_real = a == 0 && b == 0 ? 0.0 : -0.3125;
                const double beta_imag = a == 0 && b == 0 ? 0.0 : 0.1875;
                const int negative_strides = is_double && a == 2 && b == 1;
                if (!run_case(handle, stream, is_double, operations[a], operations[b],
                              1, 0, negative_strides,
                              0.6875, -0.375, beta_real, beta_imag))
                    goto cleanup;
            }
        }
    }
    if (!run_case(handle, stream, 0, CUBLAS_OP_C, CUBLAS_OP_N,
                  0, 1, 0, 0.8125, -0.25, -0.1875, 0.3125) ||
        !run_case(handle, stream, 1, CUBLAS_OP_T, CUBLAS_OP_C,
                  0, 1, 0, 0.5, 0.125, 0.0, 0.0) ||
        !run_case(handle, stream, 0, CUBLAS_OP_N, CUBLAS_OP_T,
                  1, 0, 0, 0.0, 0.0, 0.5, -0.25) ||
        !run_case(handle, stream, 1, CUBLAS_OP_N, CUBLAS_OP_C,
                  1, 0, 0, 0.0, 0.0, 0.5, -0.25) ||
        !check_invalid_batches(handle, stream))
        goto cleanup;

    passed = 1;
    puts("PASS cuBLAS complex GEMM CPU oracle, N/T/C, batches, scalars and guards");

cleanup:
    if (handle)
        cublasDestroy_v2(handle);
    if (stream)
        cudaStreamDestroy(stream);
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
