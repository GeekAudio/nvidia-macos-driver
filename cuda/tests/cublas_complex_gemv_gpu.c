#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { kM = 3, kN = 4, kLda = 5, kGuard = 3 };
static const double kSentinel = -8193.5;

struct complex_value {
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
input_value(int index, int salt)
{
    return (double)((index * (salt * 2 + 3) + salt * 7) % 53 - 26) / 32.0;
}

static void
store_complex(void *buffer, size_t index, int is_double, double real, double imag)
{
    if (is_double) {
        cuDoubleComplex *values = (cuDoubleComplex *)buffer;
        values[index].x = real;
        values[index].y = imag;
    } else {
        cuComplex *values = (cuComplex *)buffer;
        values[index].x = (float)real;
        values[index].y = (float)imag;
    }
}

static struct complex_value
load_complex(const void *buffer, size_t index, int is_double)
{
    struct complex_value value;
    if (is_double) {
        const cuDoubleComplex *values = (const cuDoubleComplex *)buffer;
        value.real = values[index].x;
        value.imag = values[index].y;
    } else {
        const cuComplex *values = (const cuComplex *)buffer;
        value.real = values[index].x;
        value.imag = values[index].y;
    }
    return value;
}

static size_t
vector_span(int count, int increment)
{
    return (size_t)(count - 1) * (size_t)(increment < 0 ? -increment : increment) + 1u;
}

static int
complex_close(struct complex_value got,
              struct complex_value expected,
              int is_double)
{
    const double tolerance = is_double ? 2.0e-11 : 2.5e-4;
    return fabs(got.real - expected.real) <= tolerance * (1.0 + fabs(expected.real)) &&
           fabs(got.imag - expected.imag) <= tolerance * (1.0 + fabs(expected.imag));
}

/* edge=0 exercises mixed alpha/beta, edge=1 checks beta=0 skips NaN y,
 * edge=2 checks alpha=0 skips NaN matrix/vector inputs. */
static int
run_case(cublasHandle_t handle,
         cudaStream_t stream,
         int is_double,
         cublasOperation_t trans,
         cublasPointerMode_t pointer_mode,
         int incx,
         int incy,
         int edge)
{
    const int output_count = trans == CUBLAS_OP_N ? kM : kN;
    const int inner_count = trans == CUBLAS_OP_N ? kN : kM;
    const size_t element_bytes = is_double ? sizeof(cuDoubleComplex) : sizeof(cuComplex);
    const size_t a_count = (size_t)kLda * kN;
    const size_t x_count = vector_span(inner_count, incx) + kGuard;
    const size_t y_count = vector_span(output_count, incy) + kGuard;
    const size_t x_start = incx < 0
        ? (size_t)(inner_count - 1) * (size_t)(-incx) : 0u;
    const size_t y_start = incy < 0
        ? (size_t)(output_count - 1) * (size_t)(-incy) : 0u;
    void *host_a = malloc(a_count * element_bytes);
    void *host_x = malloc(x_count * element_bytes);
    void *host_y = malloc(y_count * element_bytes);
    void *expected_y = malloc(y_count * element_bytes);
    void *device_a = NULL, *device_x = NULL, *device_y = NULL;
    void *device_alpha = NULL, *device_beta = NULL;
    double alpha_real = edge == 2 ? 0.0 : 0.75;
    double alpha_imag = edge == 2 ? 0.0 : -0.25;
    double beta_real = edge == 1 ? 0.0 : -0.5;
    double beta_imag = edge == 1 ? 0.0 : 0.125;
    int passed = 0;

    if (!host_a || !host_x || !host_y || !expected_y) {
        fprintf(stderr, "host allocation failed\n");
        goto cleanup;
    }
    for (size_t i = 0; i < a_count; ++i) {
        if (edge == 2)
            store_complex(host_a, i, is_double, NAN, NAN);
        else
            store_complex(host_a, i, is_double,
                          input_value((int)i, 1), input_value((int)i, 2));
    }
    for (size_t i = 0; i < x_count; ++i) {
        if (edge == 2)
            store_complex(host_x, i, is_double, NAN, NAN);
        else
            store_complex(host_x, i, is_double,
                          input_value((int)i, 3), input_value((int)i, 4));
    }
    for (size_t i = 0; i < y_count; ++i)
        store_complex(host_y, i, is_double, kSentinel, -kSentinel);
    for (int i = 0; i < output_count; ++i) {
        const size_t y_index = y_start + (int64_t)i * incy;
        store_complex(host_y, y_index, is_double,
                      edge == 1 ? NAN : input_value(i, 5),
                      edge == 1 ? NAN : input_value(i, 6));
    }
    memcpy(expected_y, host_y, y_count * element_bytes);

    for (int output = 0; output < output_count; ++output) {
        struct complex_value sum = { 0.0, 0.0 };
        const size_t y_index = y_start + (int64_t)output * incy;
        if (alpha_real != 0.0 || alpha_imag != 0.0) {
            for (int inner = 0; inner < inner_count; ++inner) {
                const int row = trans == CUBLAS_OP_N ? output : inner;
                const int column = trans == CUBLAS_OP_N ? inner : output;
                const size_t a_index = (size_t)row + (size_t)column * kLda;
                const size_t x_index = x_start + (int64_t)inner * incx;
                struct complex_value av = load_complex(host_a, a_index, is_double);
                const struct complex_value xv = load_complex(host_x, x_index, is_double);
                if (trans == CUBLAS_OP_C)
                    av.imag = -av.imag;
                sum.real += av.real * xv.real - av.imag * xv.imag;
                sum.imag += av.real * xv.imag + av.imag * xv.real;
            }
        }
        struct complex_value output_value = {
            alpha_real * sum.real - alpha_imag * sum.imag,
            alpha_real * sum.imag + alpha_imag * sum.real
        };
        if (beta_real != 0.0 || beta_imag != 0.0) {
            const struct complex_value old_y = load_complex(host_y, y_index, is_double);
            output_value.real += beta_real * old_y.real - beta_imag * old_y.imag;
            output_value.imag += beta_real * old_y.imag + beta_imag * old_y.real;
        }
        store_complex(expected_y, y_index, is_double,
                      output_value.real, output_value.imag);
    }

    if (!check_cuda(cudaMalloc(&device_a, a_count * element_bytes), "cudaMalloc A") ||
        !check_cuda(cudaMalloc(&device_x, x_count * element_bytes), "cudaMalloc x") ||
        !check_cuda(cudaMalloc(&device_y, y_count * element_bytes), "cudaMalloc y") ||
        !check_cuda(cudaMemcpy(device_a, host_a, a_count * element_bytes,
                               cudaMemcpyHostToDevice), "upload A") ||
        !check_cuda(cudaMemcpy(device_x, host_x, x_count * element_bytes,
                               cudaMemcpyHostToDevice), "upload x") ||
        !check_cuda(cudaMemcpy(device_y, host_y, y_count * element_bytes,
                               cudaMemcpyHostToDevice), "upload y"))
        goto cleanup;

    if (pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
        if (!check_cuda(cudaMalloc(&device_alpha, element_bytes), "cudaMalloc alpha") ||
            !check_cuda(cudaMalloc(&device_beta, element_bytes), "cudaMalloc beta"))
            goto cleanup;
        if (is_double) {
            const cuDoubleComplex alpha_value = { alpha_real, alpha_imag };
            const cuDoubleComplex beta_value = { beta_real, beta_imag };
            if (!check_cuda(cudaMemcpy(device_alpha, &alpha_value, element_bytes,
                                       cudaMemcpyHostToDevice), "upload alpha") ||
                !check_cuda(cudaMemcpy(device_beta, &beta_value, element_bytes,
                                       cudaMemcpyHostToDevice), "upload beta"))
                goto cleanup;
        } else {
            const cuComplex alpha_value = { (float)alpha_real, (float)alpha_imag };
            const cuComplex beta_value = { (float)beta_real, (float)beta_imag };
            if (!check_cuda(cudaMemcpy(device_alpha, &alpha_value, element_bytes,
                                       cudaMemcpyHostToDevice), "upload alpha") ||
                !check_cuda(cudaMemcpy(device_beta, &beta_value, element_bytes,
                                       cudaMemcpyHostToDevice), "upload beta"))
                goto cleanup;
        }
    }

    if (!check_blas(cublasSetStream_v2(handle, stream), "cublasSetStream") ||
        !check_blas(cublasSetPointerMode_v2(handle, pointer_mode),
                    "cublasSetPointerMode"))
        goto cleanup;

    cublasStatus_t status;
    if (is_double) {
        const cuDoubleComplex alpha_value = { alpha_real, alpha_imag };
        const cuDoubleComplex beta_value = { beta_real, beta_imag };
        status = cublasZgemv_v2(handle, trans, kM, kN,
                                pointer_mode == CUBLAS_POINTER_MODE_DEVICE
                                    ? (const cuDoubleComplex *)device_alpha : &alpha_value,
                                (const cuDoubleComplex *)device_a, kLda,
                                (const cuDoubleComplex *)device_x, incx,
                                pointer_mode == CUBLAS_POINTER_MODE_DEVICE
                                    ? (const cuDoubleComplex *)device_beta : &beta_value,
                                (cuDoubleComplex *)device_y, incy);
    } else {
        const cuComplex alpha_value = { (float)alpha_real, (float)alpha_imag };
        const cuComplex beta_value = { (float)beta_real, (float)beta_imag };
        status = cublasCgemv_v2(handle, trans, kM, kN,
                                pointer_mode == CUBLAS_POINTER_MODE_DEVICE
                                    ? (const cuComplex *)device_alpha : &alpha_value,
                                (const cuComplex *)device_a, kLda,
                                (const cuComplex *)device_x, incx,
                                pointer_mode == CUBLAS_POINTER_MODE_DEVICE
                                    ? (const cuComplex *)device_beta : &beta_value,
                                (cuComplex *)device_y, incy);
    }
    if (!check_blas(status, is_double ? "cublasZgemv" : "cublasCgemv") ||
        !check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize"))
        goto cleanup;

    void *actual_y = malloc(y_count * element_bytes);
    if (!actual_y) {
        fprintf(stderr, "result allocation failed\n");
        goto cleanup;
    }
    if (!check_cuda(cudaMemcpy(actual_y, device_y, y_count * element_bytes,
                               cudaMemcpyDeviceToHost), "download y")) {
        free(actual_y);
        goto cleanup;
    }
    for (size_t i = 0; i < y_count; ++i) {
        const struct complex_value expected = load_complex(expected_y, i, is_double);
        const struct complex_value got = load_complex(actual_y, i, is_double);
        const int64_t logical_delta = (int64_t)i - (int64_t)y_start;
        const int logical_output = logical_delta % incy == 0 &&
            logical_delta / incy >= 0 &&
            logical_delta / incy < output_count;
        if (logical_output) {
            if (!complex_close(got, expected, is_double)) {
                fprintf(stderr, "%s GEMV mismatch op=%d pointer_mode=%d edge=%d index=%zu\n",
                        is_double ? "Z" : "C", (int)trans, (int)pointer_mode,
                        edge, i);
                free(actual_y);
                goto cleanup;
            }
        } else if (memcmp((const char *)actual_y + i * element_bytes,
                          (const char *)expected_y + i * element_bytes,
                          element_bytes) != 0) {
            fprintf(stderr, "%s GEMV changed a vector guard/padding element at %zu\n",
                    is_double ? "Z" : "C", i);
            free(actual_y);
            goto cleanup;
        }
    }
    free(actual_y);
    passed = 1;

cleanup:
    if (device_beta)
        cudaFree(device_beta);
    if (device_alpha)
        cudaFree(device_alpha);
    if (device_y)
        cudaFree(device_y);
    if (device_x)
        cudaFree(device_x);
    if (device_a)
        cudaFree(device_a);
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
        !check_cuda(cudaStreamCreate(&stream), "cudaStreamCreate"))
        return 1;

    int passed = 1;
    const cublasOperation_t operations[] = { CUBLAS_OP_N, CUBLAS_OP_T, CUBLAS_OP_C };
    for (int is_double = 0; is_double <= 1; ++is_double) {
        for (size_t op = 0; op < sizeof(operations) / sizeof(operations[0]); ++op) {
            for (int pointer_mode = CUBLAS_POINTER_MODE_HOST;
                 pointer_mode <= CUBLAS_POINTER_MODE_DEVICE; ++pointer_mode) {
                const int sign = (op + (size_t)pointer_mode) & 1u ? -1 : 1;
                if (!run_case(handle, stream, is_double, operations[op],
                              (cublasPointerMode_t)pointer_mode,
                              2 * sign, -2 * sign, 0) ||
                    !run_case(handle, stream, is_double, operations[op],
                              (cublasPointerMode_t)pointer_mode,
                              -1 * sign, 1 * sign, 1) ||
                    !run_case(handle, stream, is_double, operations[op],
                              (cublasPointerMode_t)pointer_mode,
                              1 * sign, -1 * sign, 2))
                    passed = 0;
            }
        }
    }

    if (!check_cuda(cudaStreamSynchronize(stream), "final stream sync"))
        passed = 0;
    if (!check_blas(cublasDestroy_v2(handle), "cublasDestroy"))
        passed = 0;
    if (!check_cuda(cudaStreamDestroy(stream), "cudaStreamDestroy"))
        passed = 0;
    if (passed)
        puts("PASS: complex C/Z GEMV N/T/C host/device scalar CPU-oracle cases");
    return passed ? 0 : 1;
}
