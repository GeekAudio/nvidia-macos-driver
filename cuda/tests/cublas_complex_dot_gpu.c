#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { kN = 257, kGuard = 11 };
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
vector_value(int index, int salt)
{
    return (double)((index * (salt * 2 + 3) + salt * 5) % 61 - 30) / 32.0;
}

static void
store_value(void *buffer, size_t index, int is_double, double real, double imag)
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

static struct complex_value
load_value(const void *buffer, size_t index, int is_double)
{
    struct complex_value value;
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

static int
run_case(cublasHandle_t handle,
         cudaStream_t stream,
         int is_double,
         int conjugate_x,
         int device_result_mode,
         int incx,
         int incy)
{
    const size_t x_count = (size_t)(kN - 1) * (size_t)(incx < 0 ? -incx : incx) + 1u + kGuard;
    const size_t y_count = (size_t)(kN - 1) * (size_t)(incy < 0 ? -incy : incy) + 1u + kGuard;
    const size_t element_bytes = is_double ? sizeof(cuDoubleComplex) : sizeof(cuComplex);
    const size_t x_bytes = x_count * element_bytes;
    const size_t y_bytes = y_count * element_bytes;
    const double tolerance = is_double ? 3.0e-12 : 3.0e-5;
    const size_t x_start = incx < 0 ? (size_t)(kN - 1) * (size_t)(-incx) : 0u;
    const size_t y_start = incy < 0 ? (size_t)(kN - 1) * (size_t)(-incy) : 0u;
    void *host_x = malloc(x_bytes), *host_y = malloc(y_bytes);
    void *device_x = NULL, *device_y = NULL, *device_result = NULL;
    unsigned char result_guard[3 * sizeof(cuDoubleComplex)];
    struct complex_value expected = { 0.0, 0.0 };
    struct complex_value got;
    int passed = 0;

    if (!host_x || !host_y) {
        fprintf(stderr, "host vector allocation failed\n");
        goto cleanup;
    }
    for (size_t i = 0; i < x_count; ++i)
        store_value(host_x, i, is_double, kSentinel, -kSentinel);
    for (size_t i = 0; i < y_count; ++i)
        store_value(host_y, i, is_double, kSentinel, -kSentinel);
    for (int i = 0; i < kN; ++i) {
        store_value(host_x, x_start + (int64_t)i * incx, is_double,
                    vector_value(i, 1), vector_value(i, 2));
        store_value(host_y, y_start + (int64_t)i * incy, is_double,
                    vector_value(i, 3), vector_value(i, 4));
        struct complex_value x_value = load_value(host_x, x_start + (int64_t)i * incx,
                                                  is_double);
        const struct complex_value y_value = load_value(host_y, y_start + (int64_t)i * incy,
                                                        is_double);
        if (conjugate_x)
            x_value.imag = -x_value.imag;
        expected.real += x_value.real * y_value.real - x_value.imag * y_value.imag;
        expected.imag += x_value.real * y_value.imag + x_value.imag * y_value.real;
    }

    if (!check_cuda(cudaMalloc(&device_x, x_bytes), "cudaMalloc x") ||
        !check_cuda(cudaMalloc(&device_y, y_bytes), "cudaMalloc y") ||
        !check_cuda(cudaMemcpy(device_x, host_x, x_bytes, cudaMemcpyHostToDevice), "upload x") ||
        !check_cuda(cudaMemcpy(device_y, host_y, y_bytes, cudaMemcpyHostToDevice), "upload y"))
        goto cleanup;

    cuComplex result_c = { (float)kSentinel, (float)-kSentinel };
    cuDoubleComplex result_z = { kSentinel, -kSentinel };
    unsigned char *api_result = NULL;
    if (device_result_mode) {
        memset(result_guard, 0x5a, sizeof(result_guard));
        if (!check_cuda(cudaMalloc(&device_result, sizeof(result_guard)), "cudaMalloc result") ||
            !check_cuda(cudaMemcpy(device_result, result_guard, sizeof(result_guard),
                                   cudaMemcpyHostToDevice), "initialize result guard"))
            goto cleanup;
        api_result = (unsigned char *)device_result + element_bytes;
    } else {
        api_result = is_double ? (unsigned char *)&result_z : (unsigned char *)&result_c;
    }
    if (!check_blas(cublasSetStream_v2(handle, stream), "cublasSetStream") ||
        !check_blas(cublasSetPointerMode_v2(
                        handle, device_result_mode ? CUBLAS_POINTER_MODE_DEVICE
                                                   : CUBLAS_POINTER_MODE_HOST),
                    "cublasSetPointerMode"))
        goto cleanup;

    cublasStatus_t status;
    if (is_double) {
        status = conjugate_x
            ? cublasZdotc_v2(handle, kN, (const cuDoubleComplex *)device_x, incx,
                             (const cuDoubleComplex *)device_y, incy,
                             (cuDoubleComplex *)api_result)
            : cublasZdotu_v2(handle, kN, (const cuDoubleComplex *)device_x, incx,
                             (const cuDoubleComplex *)device_y, incy,
                             (cuDoubleComplex *)api_result);
    } else {
        status = conjugate_x
            ? cublasCdotc_v2(handle, kN, (const cuComplex *)device_x, incx,
                             (const cuComplex *)device_y, incy,
                             (cuComplex *)api_result)
            : cublasCdotu_v2(handle, kN, (const cuComplex *)device_x, incx,
                             (const cuComplex *)device_y, incy,
                             (cuComplex *)api_result);
    }
    if (!check_blas(status, conjugate_x ? "complex dotc" : "complex dotu"))
        goto cleanup;
    if (device_result_mode &&
        !check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize"))
        goto cleanup;

    if (device_result_mode) {
        unsigned char output[3 * sizeof(cuDoubleComplex)];
        if (!check_cuda(cudaMemcpy(output, device_result, sizeof(output), cudaMemcpyDeviceToHost),
                        "download result"))
            goto cleanup;
        for (size_t i = 0; i < element_bytes; ++i) {
            if (output[i] != 0x5a || output[element_bytes + element_bytes + i] != 0x5a) {
                fprintf(stderr, "complex dot changed result guard bytes\n");
                goto cleanup;
            }
        }
        got = load_value(output, 1, is_double);
    } else {
        got = is_double
            ? (struct complex_value){ result_z.x, result_z.y }
            : (struct complex_value){ result_c.x, result_c.y };
    }

    if (!(fabs(got.real - expected.real) <= tolerance * (1.0 + fabs(expected.real))) ||
        !(fabs(got.imag - expected.imag) <= tolerance * (1.0 + fabs(expected.imag)))) {
        fprintf(stderr, "complex dot mismatch: got (%.12g, %.12g), expected (%.12g, %.12g)\n",
                got.real, got.imag, expected.real, expected.imag);
        goto cleanup;
    }

    {
        void *download_x = malloc(x_bytes), *download_y = malloc(y_bytes);
        if (!download_x || !download_y) {
            free(download_x);
            free(download_y);
            fprintf(stderr, "host verification allocation failed\n");
            goto cleanup;
        }
        if (!check_cuda(cudaMemcpy(download_x, device_x, x_bytes, cudaMemcpyDeviceToHost),
                        "download x") ||
            !check_cuda(cudaMemcpy(download_y, device_y, y_bytes, cudaMemcpyDeviceToHost),
                        "download y")) {
            free(download_x);
            free(download_y);
            goto cleanup;
        }
        if (memcmp(download_x, host_x, x_bytes) != 0 ||
            memcmp(download_y, host_y, y_bytes) != 0) {
            fprintf(stderr, "complex dot modified an input vector\n");
            free(download_x);
            free(download_y);
            goto cleanup;
        }
        free(download_x);
        free(download_y);
    }
    passed = 1;

cleanup:
    if (device_result)
        cudaFree(device_result);
    if (device_x)
        cudaFree(device_x);
    if (device_y)
        cudaFree(device_y);
    free(host_x);
    free(host_y);
    return passed;
}

static int
check_empty_and_invalid(cublasHandle_t handle, cudaStream_t stream)
{
    cuComplex result_c = { 12.0f, -4.0f };
    cuDoubleComplex result_z = { 12.0, -4.0 };
    cuComplex *device_c = NULL;
    cuDoubleComplex *device_z = NULL;
    const cuComplex *null_c = NULL;
    const cuDoubleComplex *null_z = NULL;
    int passed = 0;

    if (!check_blas(cublasSetStream_v2(handle, stream), "set empty-test stream") ||
        !check_blas(cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_HOST),
                    "set host result mode"))
        goto cleanup;
    if (!check_blas(cublasCdotu_v2(handle, 0, null_c, 1, null_c, 1, &result_c),
                    "empty Cdotu") ||
        !check_blas(cublasZdotc_v2(handle, 0, null_z, 1, null_z, 1, &result_z),
                    "empty Zdotc"))
        goto cleanup;
    if (result_c.x != 0.0f || result_c.y != 0.0f ||
        result_z.x != 0.0 || result_z.y != 0.0) {
        fprintf(stderr, "empty complex dot did not return zero\n");
        goto cleanup;
    }

    if (cublasCdotu_v2(handle, 1, null_c, 1, null_c, 1, &result_c) !=
            CUBLAS_STATUS_INVALID_VALUE ||
        cublasZdotu_v2(handle, -1, null_z, 1, null_z, 1, &result_z) !=
            CUBLAS_STATUS_INVALID_VALUE ||
        cublasZdotc_v2(handle, 1, null_z, 0, null_z, 1, &result_z) !=
            CUBLAS_STATUS_INVALID_VALUE) {
        fprintf(stderr, "invalid complex dot arguments were accepted\n");
        goto cleanup;
    }

    if (!check_cuda(cudaMalloc((void **)&device_c, 1 * sizeof(*device_c)), "empty C device result") ||
        !check_cuda(cudaMalloc((void **)&device_z, 1 * sizeof(*device_z)), "empty Z device result") ||
        !check_blas(cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_DEVICE),
                    "set device result mode") ||
        !check_blas(cublasCdotu_v2(handle, 0, null_c, 1, null_c, 1, device_c),
                    "empty device Cdotu") ||
        !check_blas(cublasZdotc_v2(handle, 0, null_z, 1, null_z, 1, device_z),
                    "empty device Zdotc") ||
        !check_cuda(cudaStreamSynchronize(stream), "sync empty device results") ||
        !check_cuda(cudaMemcpy(&result_c, device_c, sizeof(result_c), cudaMemcpyDeviceToHost),
                    "download empty C result") ||
        !check_cuda(cudaMemcpy(&result_z, device_z, sizeof(result_z), cudaMemcpyDeviceToHost),
                    "download empty Z result"))
        goto cleanup;
    if (result_c.x != 0.0f || result_c.y != 0.0f ||
        result_z.x != 0.0 || result_z.y != 0.0) {
        fprintf(stderr, "empty device complex dot did not return zero\n");
        goto cleanup;
    }
    passed = 1;

cleanup:
    if (device_c)
        cudaFree(device_c);
    if (device_z)
        cudaFree(device_z);
    return passed;
}

int
main(void)
{
    cublasHandle_t handle = NULL;
    cudaStream_t stream = NULL;
    int device_count = 0;
    int passed = 0;

    const cudaError_t device_status = cudaGetDeviceCount(&device_count);
    if (device_status != cudaSuccess || device_count == 0) {
        fprintf(stderr, "SKIP complex dot GPU regression: %s\n",
                device_status == cudaSuccess ? "no CUDA device" : cudaGetErrorString(device_status));
        return 77;
    }
    if (!check_cuda(cudaStreamCreate(&stream), "cudaStreamCreate") ||
        !check_blas(cublasCreate_v2(&handle), "cublasCreate"))
        goto cleanup;

    if (!run_case(handle, stream, 0, 0, 0, 1, 1) ||
        !run_case(handle, stream, 0, 1, 0, -2, 3) ||
        !run_case(handle, stream, 0, 0, 1, -1, -2) ||
        !run_case(handle, stream, 0, 1, 1, 2, -3) ||
        !run_case(handle, stream, 1, 0, 0, 1, 1) ||
        !run_case(handle, stream, 1, 1, 0, -2, 3) ||
        !run_case(handle, stream, 1, 0, 1, -1, -2) ||
        !run_case(handle, stream, 1, 1, 1, 2, -3) ||
        !check_empty_and_invalid(handle, stream))
        goto cleanup;

    passed = 1;
    puts("PASS complex C/Z dotu/dotc CPU oracle, increments, pointer modes and guards");

cleanup:
    if (handle)
        cublasDestroy_v2(handle);
    if (stream)
        cudaStreamDestroy(stream);
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
