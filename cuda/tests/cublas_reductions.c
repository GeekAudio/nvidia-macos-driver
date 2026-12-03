#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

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
check_close(const char *name, float actual, float expected, float tolerance)
{
    const float allowed = fabsf(expected) * tolerance + 1.0e-37f;
    if (isfinite(actual) && fabsf(actual - expected) <= allowed)
        return 1;
    fprintf(stderr, "%s = %.9g, expected %.9g (allowed %.3g)\n",
            name, actual, expected, allowed);
    return 0;
}

int
main(void)
{
    enum { LARGE_COUNT = 513, DEVICE_RESULT_COUNT = 7 };
    const float guard = -91.0f;
    const float initial_x[] = {1.0f, guard, 2.0f, guard,
                               3.0f, guard, 4.0f, guard};
    const float initial_y[] = {10.0f, 11.0f, 20.0f, 21.0f,
                               30.0f, 31.0f, 40.0f, 41.0f};
    const float large_values[] = {3.0e20f, 4.0e20f};
    const float small_values[] = {3.0e-30f, 4.0e-30f};
    const float device_guarded_results[DEVICE_RESULT_COUNT] = {
        guard, -1.0f, guard, -1.0f, guard, -1.0f, guard
    };
    cublasHandle_t handle = NULL;
    cudaStream_t stream = NULL;
    float *device_x = NULL;
    float *device_y = NULL;
    float *device_large = NULL;
    float *device_results = NULL;
    float *host_large_x = NULL;
    float *host_large_y = NULL;
    float actual_results[DEVICE_RESULT_COUNT];
    float result;
    int passed = 0;

#define CUDA_TRY(expression) do { \
    if (!check_cuda((expression), #expression)) \
        goto cleanup; \
} while (0)
#define BLAS_TRY(expression) do { \
    if (!check_blas((expression), #expression)) \
        goto cleanup; \
} while (0)

    CUDA_TRY(cudaFree(NULL));
    BLAS_TRY(cublasCreate_v2(&handle));
    CUDA_TRY(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    BLAS_TRY(cublasSetStream_v2(handle, stream));
    CUDA_TRY(cudaMalloc((void **)&device_x, sizeof(initial_x)));
    CUDA_TRY(cudaMalloc((void **)&device_y, sizeof(initial_y)));
    CUDA_TRY(cudaMalloc((void **)&device_large, LARGE_COUNT * sizeof(float)));
    CUDA_TRY(cudaMalloc((void **)&device_results,
                        DEVICE_RESULT_COUNT * sizeof(float)));
    host_large_x = malloc(LARGE_COUNT * sizeof(float));
    host_large_y = malloc(LARGE_COUNT * sizeof(float));
    if (!host_large_x || !host_large_y) {
        fprintf(stderr, "failed to allocate host reduction vectors\n");
        goto cleanup;
    }

    CUDA_TRY(cudaMemcpy(device_x, initial_x, sizeof(initial_x),
                        cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_y, initial_y, sizeof(initial_y),
                        cudaMemcpyHostToDevice));
    result = -1.0f;
    BLAS_TRY(cublasSdot(handle, 4, device_x, -2, device_y, 2, &result));
    if (!check_close("host-pointer Sdot with negative stride", result,
                     200.0f, 1.0e-6f))
        goto cleanup;
    result = -1.0f;
    BLAS_TRY(cublasDotEx(handle, 4, device_x, CUDA_R_32F, -2,
                         device_y, CUDA_R_32F, 2, &result, CUDA_R_32F, CUDA_R_32F));
    if (!check_close("host-pointer FP32 DotEx", result, 200.0f, 1.0e-6f))
        goto cleanup;
    if (cublasDotEx(handle, 4, device_x, CUDA_R_32F, -2, device_y, CUDA_R_32F, 2,
                    &result, CUDA_R_32F, CUDA_R_64F) != CUBLAS_STATUS_NOT_SUPPORTED ||
        result != 200.0f) {
        fprintf(stderr, "unsupported DotEx compute type changed output\n");
        goto cleanup;
    }
    puts("PASS cuBLAS FP32 DotEx host result and unsupported compute type");
    result = -1.0f;
    BLAS_TRY(cublasSnrm2(handle, 4, device_x, -2, &result));
    if (!check_close("host-pointer Snrm2 with negative stride", result,
                     sqrtf(30.0f), 1.0e-6f))
        goto cleanup;
    result = -1.0f;
    BLAS_TRY(cublasSasum(handle, 4, device_x, -2, &result));
    if (!check_close("host-pointer Sasum with negative stride", result,
                     10.0f, 1.0e-6f))
        goto cleanup;

    result = 123.0f;
    BLAS_TRY(cublasSdot(handle, 0, NULL, 1, NULL, 1, &result));
    if (result != 0.0f) {
        fprintf(stderr, "zero-count Sdot did not store zero\n");
        goto cleanup;
    }
    result = 123.0f;
    BLAS_TRY(cublasSnrm2(handle, 0, NULL, 1, &result));
    if (result != 0.0f) {
        fprintf(stderr, "zero-count Snrm2 did not store zero\n");
        goto cleanup;
    }
    result = 123.0f;
    BLAS_TRY(cublasSasum(handle, 0, NULL, 1, &result));
    if (result != 0.0f) {
        fprintf(stderr, "zero-count Sasum did not store zero\n");
        goto cleanup;
    }
    result = 77.0f;
    if (cublasSdot(handle, 1, device_x, 0, device_y, 1, &result) !=
            CUBLAS_STATUS_INVALID_VALUE || result != 77.0f ||
        cublasSnrm2(handle, -1, device_x, 1, &result) !=
            CUBLAS_STATUS_INVALID_VALUE || result != 77.0f ||
        cublasSasum(handle, 1, device_x, 1, NULL) !=
            CUBLAS_STATUS_INVALID_VALUE) {
        fprintf(stderr, "invalid reduction arguments were not rejected\n");
        goto cleanup;
    }

    CUDA_TRY(cudaMemcpy(device_large, large_values, sizeof(large_values),
                        cudaMemcpyHostToDevice));
    result = -1.0f;
    BLAS_TRY(cublasSnrm2(handle, 2, device_large, 1, &result));
    if (!check_close("large-magnitude Snrm2", result, 5.0e20f, 2.0e-6f))
        goto cleanup;
    CUDA_TRY(cudaMemcpy(device_large, small_values, sizeof(small_values),
                        cudaMemcpyHostToDevice));
    result = -1.0f;
    BLAS_TRY(cublasSnrm2(handle, 2, device_large, 1, &result));
    if (!check_close("small-magnitude Snrm2", result, 5.0e-30f, 2.0e-6f))
        goto cleanup;

    for (int index = 0; index < LARGE_COUNT; ++index) {
        host_large_x[index] = 1.25f;
        host_large_y[index] = -2.0f;
    }
    CUDA_TRY(cudaMemcpy(device_large, host_large_x,
                        LARGE_COUNT * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaFree(device_y));
    device_y = NULL;
    CUDA_TRY(cudaMalloc((void **)&device_y, 2 * LARGE_COUNT * sizeof(float)));
    CUDA_TRY(cudaMemcpy(device_y, host_large_y,
                        LARGE_COUNT * sizeof(float), cudaMemcpyHostToDevice));
    result = -1.0f;
    BLAS_TRY(cublasSdot(handle, LARGE_COUNT, device_large, 1,
                        device_y, 1, &result));
    if (!check_close("multi-block Sdot", result, -1282.5f, 2.0e-6f))
        goto cleanup;
    result = -1.0f;
    BLAS_TRY(cublasSnrm2(handle, LARGE_COUNT, device_large, 1, &result));
    if (!check_close("multi-block Snrm2", result,
                     sqrtf(LARGE_COUNT * 1.5625f), 2.0e-6f))
        goto cleanup;
    result = -1.0f;
    BLAS_TRY(cublasSasum(handle, LARGE_COUNT, device_large, 1, &result));
    if (!check_close("multi-block Sasum", result, 641.25f, 2.0e-6f))
        goto cleanup;

    CUDA_TRY(cudaMemcpy(device_x, initial_x, sizeof(initial_x),
                        cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_y, initial_y, sizeof(initial_y),
                        cudaMemcpyHostToDevice));
    BLAS_TRY(cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_DEVICE));
    CUDA_TRY(cudaMemcpyAsync(device_results, device_guarded_results,
                             sizeof(device_guarded_results),
                             cudaMemcpyHostToDevice, stream));
    BLAS_TRY(cublasSdot(handle, 4, device_x, -2, device_y, 2,
                        device_results + 1));
    BLAS_TRY(cublasSnrm2(handle, 4, device_x, -2, device_results + 3));
    BLAS_TRY(cublasSasum(handle, 4, device_x, -2, device_results + 5));
    CUDA_TRY(cudaStreamSynchronize(stream));
    CUDA_TRY(cudaMemcpy(actual_results, device_results,
                        sizeof(actual_results), cudaMemcpyDeviceToHost));
    if (actual_results[0] != guard || actual_results[2] != guard ||
        actual_results[4] != guard || actual_results[6] != guard ||
        !check_close("device-pointer Sdot", actual_results[1],
                     200.0f, 1.0e-6f) ||
        !check_close("device-pointer Snrm2", actual_results[3],
                     sqrtf(30.0f), 1.0e-6f) ||
        !check_close("device-pointer Sasum", actual_results[5],
                     10.0f, 1.0e-6f)) {
        fprintf(stderr, "device-pointer reduction result or guard failed\n");
        goto cleanup;
    }
    BLAS_TRY(cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_HOST));
    BLAS_TRY(cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_DEVICE));
    if (cublasSdot(handle, 4, device_x, -2, device_y, 2, &result) !=
        CUBLAS_STATUS_INVALID_VALUE) {
        fprintf(stderr, "device pointer mode accepted a host result pointer\n");
        goto cleanup;
    }

    passed = 1;
cleanup:
    if (handle)
        (void)cublasDestroy_v2(handle);
    if (stream)
        (void)cudaStreamDestroy(stream);
    if (device_results)
        (void)cudaFree(device_results);
    if (device_y)
        (void)cudaFree(device_y);
    if (device_large)
        (void)cudaFree(device_large);
    if (device_x)
        (void)cudaFree(device_x);
    free(host_large_y);
    free(host_large_x);
    if (!passed)
        return EXIT_FAILURE;
    puts("cuBLAS Sdot, Snrm2, and Sasum checks passed");
    return EXIT_SUCCESS;
}
