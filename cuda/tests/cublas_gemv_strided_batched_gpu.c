#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { kBatchCount = 3, kM = 3, kN = 4, kGuard = 5 };
enum gemv_type { GEMV_F32, GEMV_F64, GEMV_C32, GEMV_C64 };
struct number { double real, imag; };

static const double kSentinel = -8193.5;

static const char *
type_name(enum gemv_type type)
{
    switch (type) {
    case GEMV_F32: return "S";
    case GEMV_F64: return "D";
    case GEMV_C32: return "C";
    case GEMV_C64: return "Z";
    }
    return "?";
}

static size_t
element_size(enum gemv_type type)
{
    switch (type) {
    case GEMV_F32: return sizeof(float);
    case GEMV_F64: return sizeof(double);
    case GEMV_C32: return sizeof(cuComplex);
    case GEMV_C64: return sizeof(cuDoubleComplex);
    }
    return 0;
}

static void
store_value(void *buffer, size_t index, enum gemv_type type,
            double real, double imag)
{
    switch (type) {
    case GEMV_F32:
        ((float *)buffer)[index] = (float)real;
        break;
    case GEMV_F64:
        ((double *)buffer)[index] = real;
        break;
    case GEMV_C32:
        ((cuComplex *)buffer)[index].x = (float)real;
        ((cuComplex *)buffer)[index].y = (float)imag;
        break;
    case GEMV_C64:
        ((cuDoubleComplex *)buffer)[index].x = real;
        ((cuDoubleComplex *)buffer)[index].y = imag;
        break;
    }
}

static struct number
load_value(const void *buffer, size_t index, enum gemv_type type)
{
    struct number value = {0.0, 0.0};
    switch (type) {
    case GEMV_F32:
        value.real = ((const float *)buffer)[index];
        break;
    case GEMV_F64:
        value.real = ((const double *)buffer)[index];
        break;
    case GEMV_C32:
        value.real = ((const cuComplex *)buffer)[index].x;
        value.imag = ((const cuComplex *)buffer)[index].y;
        break;
    case GEMV_C64:
        value.real = ((const cuDoubleComplex *)buffer)[index].x;
        value.imag = ((const cuDoubleComplex *)buffer)[index].y;
        break;
    }
    return value;
}

static struct number
input_value(int batch, int index, int salt)
{
    const int real = (batch * 13 + index * 7 + salt * 3) % 29 - 14;
    const int imag = (batch * 5 + index * 11 + salt * 2) % 23 - 11;
    struct number value = { (double)real / 16.0, (double)imag / 32.0 };
    return value;
}

static size_t
vector_span(int count, int increment)
{
    const size_t magnitude = (size_t)(increment < 0 ? -increment : increment);
    return (size_t)(count - 1) * magnitude + 1u;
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

static cublasStatus_t
call_strided_gemv(cublasHandle_t handle, enum gemv_type type,
                  cublasOperation_t trans, int m, int n,
                  const void *alpha, const void *a, int lda,
                  long long int stride_a, const void *x, int incx,
                  long long int stride_x, const void *beta, void *y,
                  int incy, long long int stride_y, int batch_count)
{
    switch (type) {
    case GEMV_F32:
        return cublasSgemvStridedBatched(
            handle, trans, m, n, alpha, a, lda, stride_a, x, incx, stride_x,
            beta, y, incy, stride_y, batch_count);
    case GEMV_F64:
        return cublasDgemvStridedBatched(
            handle, trans, m, n, alpha, a, lda, stride_a, x, incx, stride_x,
            beta, y, incy, stride_y, batch_count);
    case GEMV_C32:
        return cublasCgemvStridedBatched(
            handle, trans, m, n, alpha, a, lda, stride_a, x, incx, stride_x,
            beta, y, incy, stride_y, batch_count);
    case GEMV_C64:
        return cublasZgemvStridedBatched(
            handle, trans, m, n, alpha, a, lda, stride_a, x, incx, stride_x,
            beta, y, incy, stride_y, batch_count);
    }
    return CUBLAS_STATUS_INVALID_VALUE;
}

static int
close_value(struct number got, struct number expected, enum gemv_type type)
{
    const double tolerance = type == GEMV_F32 || type == GEMV_C32
        ? 4.0e-4 : 3.0e-11;
    return fabs(got.real - expected.real) <=
               tolerance * (1.0 + fabs(expected.real)) &&
           fabs(got.imag - expected.imag) <=
               tolerance * (1.0 + fabs(expected.imag));
}

static int
run_case(cublasHandle_t handle, cudaStream_t stream,
         enum gemv_type type, cublasOperation_t trans,
         cublasPointerMode_t pointer_mode, int incx, int incy,
         int negative_batch_strides)
{
    const int output_count = trans == CUBLAS_OP_N ? kM : kN;
    const int inner_count = trans == CUBLAS_OP_N ? kN : kM;
    const int lda = kM + 2;
    const size_t bytes_per_element = element_size(type);
    const size_t matrix_span = (size_t)(kN - 1) * (size_t)lda + kM;
    const long long int stride_a = (long long int)lda * kN + 7;
    const size_t x_span = vector_span(inner_count, incx);
    const long long int stride_x = (long long int)x_span + 5;
    const size_t y_span = vector_span(output_count, incy);
    const long long int stride_y = (long long int)y_span + 5;
    const long long int api_stride_a = negative_batch_strides ? -stride_a : stride_a;
    const long long int api_stride_x = negative_batch_strides ? -stride_x : stride_x;
    const long long int api_stride_y = negative_batch_strides ? -stride_y : stride_y;
    const size_t a_count = (size_t)(kBatchCount - 1) * (size_t)stride_a +
                           matrix_span + kGuard;
    const size_t x_count = (size_t)(kBatchCount - 1) * (size_t)stride_x +
                           x_span + kGuard;
    const size_t y_count = (size_t)(kBatchCount - 1) * (size_t)stride_y +
                           y_span + kGuard;
    const size_t a_bytes = a_count * bytes_per_element;
    const size_t x_bytes = x_count * bytes_per_element;
    const size_t y_bytes = y_count * bytes_per_element;
    const size_t x_start = incx < 0
        ? (size_t)(inner_count - 1) * (size_t)(-incx) : 0u;
    const size_t y_start = incy < 0
        ? (size_t)(output_count - 1) * (size_t)(-incy) : 0u;
    const double alpha_real = 0.75;
    const double alpha_imag = type == GEMV_C32 || type == GEMV_C64 ? -0.25 : 0.0;
    const double beta_real = -0.5;
    const double beta_imag = type == GEMV_C32 || type == GEMV_C64 ? 0.125 : 0.0;
    void *host_a = malloc(a_bytes);
    void *host_x = malloc(x_bytes);
    void *host_y = malloc(y_bytes);
    void *expected_y = malloc(y_bytes);
    unsigned char *written = calloc(y_count, 1);
    void *device_a = NULL, *device_x = NULL, *device_y = NULL;
    void *device_alpha = NULL, *device_beta = NULL;
    void *host_alpha = malloc(bytes_per_element);
    void *host_beta = malloc(bytes_per_element);
    int passed = 0;

    if (!host_a || !host_x || !host_y || !expected_y || !written ||
        !host_alpha || !host_beta) {
        fprintf(stderr, "host allocation failed for %s GEMV\n", type_name(type));
        goto cleanup;
    }
    for (size_t i = 0; i < a_count; ++i)
        store_value(host_a, i, type, kSentinel, -kSentinel);
    for (size_t i = 0; i < x_count; ++i)
        store_value(host_x, i, type, kSentinel, -kSentinel);
    for (size_t i = 0; i < y_count; ++i)
        store_value(host_y, i, type, kSentinel, -kSentinel);
    store_value(host_alpha, 0, type, alpha_real, alpha_imag);
    store_value(host_beta, 0, type, beta_real, beta_imag);

    for (int physical_batch = 0; physical_batch < kBatchCount; ++physical_batch) {
        const size_t a_base = (size_t)physical_batch * (size_t)stride_a;
        const size_t x_base = (size_t)physical_batch * (size_t)stride_x;
        const size_t y_base = (size_t)physical_batch * (size_t)stride_y;
        for (int column = 0; column < kN; ++column) {
            for (int row = 0; row < kM; ++row) {
                const size_t index = a_base + (size_t)row + (size_t)column * lda;
                const struct number value = input_value(physical_batch, index, 1);
                store_value(host_a, index, type, value.real, value.imag);
            }
        }
        for (int inner = 0; inner < inner_count; ++inner) {
            const size_t index = x_base + x_start + (int64_t)inner * incx;
            const struct number value = input_value(physical_batch, inner, 2);
            store_value(host_x, index, type, value.real, value.imag);
        }
        for (int output = 0; output < output_count; ++output) {
            const size_t index = y_base + y_start + (int64_t)output * incy;
            const struct number value = input_value(physical_batch, output, 3);
            store_value(host_y, index, type, value.real, value.imag);
        }
    }
    memcpy(expected_y, host_y, y_bytes);

    /* cuBLAS uses column-major matrices: op(A) is N, T, or conjugate-T. */
    for (int batch = 0; batch < kBatchCount; ++batch) {
        const int physical_batch = negative_batch_strides
            ? kBatchCount - batch - 1 : batch;
        const size_t a_base = (size_t)physical_batch * (size_t)stride_a;
        const size_t x_base = (size_t)physical_batch * (size_t)stride_x;
        const size_t y_base = (size_t)physical_batch * (size_t)stride_y;
        for (int output = 0; output < output_count; ++output) {
            struct number sum = {0.0, 0.0};
            const size_t y_index = y_base + y_start + (int64_t)output * incy;
            for (int inner = 0; inner < inner_count; ++inner) {
                const int row = trans == CUBLAS_OP_N ? output : inner;
                const int column = trans == CUBLAS_OP_N ? inner : output;
                const size_t a_index = a_base + (size_t)row + (size_t)column * lda;
                const size_t x_index = x_base + x_start + (int64_t)inner * incx;
                struct number av = load_value(host_a, a_index, type);
                const struct number xv = load_value(host_x, x_index, type);
                if (trans == CUBLAS_OP_C &&
                    (type == GEMV_C32 || type == GEMV_C64))
                    av.imag = -av.imag;
                sum.real += av.real * xv.real - av.imag * xv.imag;
                sum.imag += av.real * xv.imag + av.imag * xv.real;
            }
            struct number result = {
                alpha_real * sum.real - alpha_imag * sum.imag,
                alpha_real * sum.imag + alpha_imag * sum.real
            };
            const struct number old_y = load_value(host_y, y_index, type);
            result.real += beta_real * old_y.real - beta_imag * old_y.imag;
            result.imag += beta_real * old_y.imag + beta_imag * old_y.real;
            store_value(expected_y, y_index, type, result.real, result.imag);
            written[y_index] = 1;
        }
    }

    if (!check_cuda(cudaMalloc(&device_a, a_bytes), "cudaMalloc A") ||
        !check_cuda(cudaMalloc(&device_x, x_bytes), "cudaMalloc x") ||
        !check_cuda(cudaMalloc(&device_y, y_bytes), "cudaMalloc y"))
        goto cleanup;
    if (pointer_mode == CUBLAS_POINTER_MODE_DEVICE &&
        (!check_cuda(cudaMalloc(&device_alpha, bytes_per_element), "cudaMalloc alpha") ||
         !check_cuda(cudaMalloc(&device_beta, bytes_per_element), "cudaMalloc beta")))
        goto cleanup;

    if (!check_blas(cublasSetStream_v2(handle, stream), "cublasSetStream") ||
        !check_blas(cublasSetPointerMode_v2(handle, pointer_mode),
                    "cublasSetPointerMode") ||
        !check_cuda(cudaMemcpyAsync(device_a, host_a, a_bytes,
                                    cudaMemcpyHostToDevice, stream), "upload A") ||
        !check_cuda(cudaMemcpyAsync(device_x, host_x, x_bytes,
                                    cudaMemcpyHostToDevice, stream), "upload x") ||
        !check_cuda(cudaMemcpyAsync(device_y, host_y, y_bytes,
                                    cudaMemcpyHostToDevice, stream), "upload y"))
        goto cleanup;
    if (pointer_mode == CUBLAS_POINTER_MODE_DEVICE &&
        (!check_cuda(cudaMemcpyAsync(device_alpha, host_alpha, bytes_per_element,
                                     cudaMemcpyHostToDevice, stream), "upload alpha") ||
         !check_cuda(cudaMemcpyAsync(device_beta, host_beta, bytes_per_element,
                                     cudaMemcpyHostToDevice, stream), "upload beta")))
        goto cleanup;

    void *api_a = device_a;
    void *api_x = device_x;
    void *api_y = device_y;
    if (negative_batch_strides) {
        api_a = (char *)device_a + (size_t)(kBatchCount - 1) *
                                      (size_t)stride_a * bytes_per_element;
        api_x = (char *)device_x + (size_t)(kBatchCount - 1) *
                                      (size_t)stride_x * bytes_per_element;
        api_y = (char *)device_y + (size_t)(kBatchCount - 1) *
                                      (size_t)stride_y * bytes_per_element;
    }
    const void *api_alpha = pointer_mode == CUBLAS_POINTER_MODE_DEVICE
        ? device_alpha : host_alpha;
    const void *api_beta = pointer_mode == CUBLAS_POINTER_MODE_DEVICE
        ? device_beta : host_beta;
    if (!check_blas(call_strided_gemv(handle, type, trans, kM, kN,
                                      api_alpha, api_a, lda, api_stride_a,
                                      api_x, incx, api_stride_x,
                                      api_beta, api_y, incy, api_stride_y,
                                      kBatchCount),
                    "cublas<T>gemvStridedBatched") ||
        !check_cuda(cudaMemcpyAsync(host_y, device_y, y_bytes,
                                    cudaMemcpyDeviceToHost, stream),
                    "download y") ||
        !check_cuda(cudaStreamSynchronize(stream), "nonblocking stream sync"))
        goto cleanup;

    for (size_t i = 0; i < y_count; ++i) {
        const struct number got = load_value(host_y, i, type);
        const struct number expected = load_value(expected_y, i, type);
        if (written[i]) {
            if (!close_value(got, expected, type)) {
                fprintf(stderr, "%s GEMV mismatch op=%d mode=%d batchSign=%d index=%zu\n",
                        type_name(type), (int)trans, (int)pointer_mode,
                        negative_batch_strides ? -1 : 1, i);
                goto cleanup;
            }
        } else if (memcmp((const char *)host_y + i * bytes_per_element,
                          (const char *)expected_y + i * bytes_per_element,
                          bytes_per_element) != 0) {
            fprintf(stderr, "%s GEMV changed y padding/guard at index %zu\n",
                    type_name(type), i);
            goto cleanup;
        }
    }
    passed = 1;

cleanup:
    (void)cudaStreamSynchronize(stream);
    if (device_beta) (void)cudaFree(device_beta);
    if (device_alpha) (void)cudaFree(device_alpha);
    if (device_y) (void)cudaFree(device_y);
    if (device_x) (void)cudaFree(device_x);
    if (device_a) (void)cudaFree(device_a);
    free(host_beta);
    free(host_alpha);
    free(written);
    free(expected_y);
    free(host_y);
    free(host_x);
    free(host_a);
    return passed;
}

int
main(void)
{
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        puts("SKIP: no CUDA device available");
        return 77;
    }

    cublasHandle_t handle = NULL;
    cudaStream_t stream = NULL;
    if (!check_blas(cublasCreate_v2(&handle), "cublasCreate") ||
        !check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                    "create nonblocking stream"))
        return 1;

    int passed = 1;
    const cublasOperation_t operations[] = {
        CUBLAS_OP_N, CUBLAS_OP_T, CUBLAS_OP_C
    };
    for (int type = GEMV_F32; type <= GEMV_C64; ++type) {
        for (size_t op = 0; op < sizeof(operations) / sizeof(operations[0]); ++op) {
            if (!run_case(handle, stream, (enum gemv_type)type, operations[op],
                          CUBLAS_POINTER_MODE_HOST, 2, -1, 0) ||
                !run_case(handle, stream, (enum gemv_type)type, operations[op],
                          CUBLAS_POINTER_MODE_DEVICE, -2, 2, 1))
                passed = 0;
        }
    }

    if (!check_cuda(cudaStreamSynchronize(stream), "final stream sync"))
        passed = 0;
    if (!check_blas(cublasDestroy_v2(handle), "cublasDestroy"))
        passed = 0;
    if (!check_cuda(cudaStreamDestroy(stream), "cudaStreamDestroy"))
        passed = 0;
    if (passed)
        puts("PASS: S/D/C/Z strided GEMV, column-major N/T/C, signed strides, host/device scalars, nonblocking stream");
    return passed ? 0 : 1;
}
