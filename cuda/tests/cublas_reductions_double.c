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
check_close(const char *name, double actual, double expected,
            double tolerance)
{
    const double allowed = fabs(expected) * tolerance + 1.0e-300;
    if (isfinite(actual) && fabs(actual - expected) <= allowed)
        return 1;
    fprintf(stderr, "%s = %.17g, expected %.17g (allowed %.3g)\n",
            name, actual, expected, allowed);
    return 0;
}

int
main(void)
{
    enum { LARGE_COUNT = 513, DEVICE_RESULT_COUNT = 8 };
    const double guard = -91.0;
    const double initial_x[] = {1.0, guard, 2.0, guard,
                                3.0, guard, 4.0, guard};
    const double initial_y[] = {10.0, 11.0, 20.0, 21.0,
                                30.0, 31.0, 40.0, 41.0};
    const double large_values[] = {3.0e200, 4.0e200};
    const double small_values[] = {3.0e-200, 4.0e-200};
    const double device_guarded_results[DEVICE_RESULT_COUNT] = {
        guard, -1.0, guard, -1.0, guard, -1.0, guard, -1.0
    };
    cublasHandle_t handle = NULL;
    cudaStream_t stream = NULL;
    double *device_x = NULL;
    double *device_y = NULL;
    double *device_large = NULL;
    double *device_large_y = NULL;
    double *device_results = NULL;
    double *host_large_x = NULL;
    double *host_large_y = NULL;
    double actual_results[DEVICE_RESULT_COUNT];
    double result;
    cublasPointerMode_t pointer_mode = (cublasPointerMode_t)-1;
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
    CUDA_TRY(cudaMalloc((void **)&device_large,
                        LARGE_COUNT * sizeof(double)));
    CUDA_TRY(cudaMalloc((void **)&device_large_y,
                        LARGE_COUNT * sizeof(double)));
    CUDA_TRY(cudaMalloc((void **)&device_results,
                        DEVICE_RESULT_COUNT * sizeof(double)));
    host_large_x = malloc(LARGE_COUNT * sizeof(double));
    host_large_y = malloc(LARGE_COUNT * sizeof(double));
    if (!host_large_x || !host_large_y) {
        fprintf(stderr, "failed to allocate host FP64 reduction vectors\n");
        goto cleanup;
    }

    BLAS_TRY(cublasGetPointerMode_v2(handle, &pointer_mode));
    if (pointer_mode != CUBLAS_POINTER_MODE_HOST) {
        fprintf(stderr, "new handle did not default to host pointer mode\n");
        goto cleanup;
    }
    CUDA_TRY(cudaMemcpy(device_x, initial_x, sizeof(initial_x),
                        cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_y, initial_y, sizeof(initial_y),
                        cudaMemcpyHostToDevice));
    result = -1.0;
    BLAS_TRY(cublasDdot(handle, 4, device_x, -2,
                        device_y, 2, &result));
    if (!check_close("host-pointer Ddot with negative/strided increments",
                     result, 200.0, 1.0e-14))
        goto cleanup;
    result = -1.0;
    BLAS_TRY(cublasDnrm2(handle, 4, device_x, -2, &result));
    if (!check_close("host-pointer Dnrm2 with negative increment",
                     result, sqrt(30.0), 1.0e-14))
        goto cleanup;
    result = -1.0;
    BLAS_TRY(cublasDasum(handle, 4, device_x, -2, &result));
    if (!check_close("host-pointer Dasum with negative increment",
                     result, 10.0, 1.0e-14))
        goto cleanup;

    result = 123.0;
    BLAS_TRY(cublasDdot(handle, 0, NULL, 1, NULL, 1, &result));
    if (result != 0.0) {
        fprintf(stderr, "zero-count Ddot did not store zero\n");
        goto cleanup;
    }
    result = 123.0;
    BLAS_TRY(cublasDnrm2(handle, 0, NULL, 1, &result));
    if (result != 0.0) {
        fprintf(stderr, "zero-count Dnrm2 did not store zero\n");
        goto cleanup;
    }
    result = 123.0;
    BLAS_TRY(cublasDasum(handle, 0, NULL, 1, &result));
    if (result != 0.0) {
        fprintf(stderr, "zero-count Dasum did not store zero\n");
        goto cleanup;
    }
    result = 77.0;
    if (cublasDdot(handle, 1, device_x, 0, device_y, 1, &result) !=
            CUBLAS_STATUS_INVALID_VALUE || result != 77.0 ||
        cublasDnrm2(handle, -1, device_x, 1, &result) !=
            CUBLAS_STATUS_INVALID_VALUE || result != 77.0 ||
        cublasDasum(handle, 1, device_x, 1, NULL) !=
            CUBLAS_STATUS_INVALID_VALUE) {
        fprintf(stderr, "invalid FP64 reduction arguments were not rejected\n");
        goto cleanup;
    }

    CUDA_TRY(cudaMemcpy(device_large, large_values, sizeof(large_values),
                        cudaMemcpyHostToDevice));
    result = -1.0;
    BLAS_TRY(cublasDnrm2(handle, 2, device_large, 1, &result));
    if (!check_close("large-magnitude Dnrm2", result, 5.0e200, 2.0e-14))
        goto cleanup;
    CUDA_TRY(cudaMemcpy(device_large, small_values, sizeof(small_values),
                        cudaMemcpyHostToDevice));
    result = -1.0;
    BLAS_TRY(cublasDnrm2(handle, 2, device_large, 1, &result));
    if (!check_close("small-magnitude Dnrm2", result, 5.0e-200, 2.0e-14))
        goto cleanup;

    for (int index = 0; index < LARGE_COUNT; ++index) {
        host_large_x[index] = 1.25;
        host_large_y[index] = -2.0;
    }
    CUDA_TRY(cudaMemcpy(device_large, host_large_x,
                        LARGE_COUNT * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_large_y, host_large_y,
                        LARGE_COUNT * sizeof(double), cudaMemcpyHostToDevice));
    result = -1.0;
    BLAS_TRY(cublasDdot(handle, LARGE_COUNT, device_large, 1,
                        device_large_y, 1, &result));
    if (!check_close("multi-block Ddot", result, -1282.5, 2.0e-14))
        goto cleanup;
    result = -1.0;
    BLAS_TRY(cublasDnrm2(handle, LARGE_COUNT, device_large, 1, &result));
    if (!check_close("multi-block Dnrm2",
                     result, sqrt(LARGE_COUNT * 1.5625), 2.0e-14))
        goto cleanup;
    result = -1.0;
    BLAS_TRY(cublasDasum(handle, LARGE_COUNT, device_large, 1, &result));
    if (!check_close("multi-block Dasum", result, 641.25, 2.0e-14))
        goto cleanup;

    CUDA_TRY(cudaMemcpy(device_x, initial_x, sizeof(initial_x),
                        cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_y, initial_y, sizeof(initial_y),
                        cudaMemcpyHostToDevice));
    BLAS_TRY(cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_DEVICE));
    CUDA_TRY(cudaMemcpyAsync(device_results, device_guarded_results,
                             sizeof(device_guarded_results),
                             cudaMemcpyHostToDevice, stream));
    BLAS_TRY(cublasDotEx(handle, 4, device_x, CUDA_R_64F, -2,
                         device_y, CUDA_R_64F, 2, device_results + 1,
                         CUDA_R_64F, CUDA_R_64F));
    BLAS_TRY(cublasDnrm2(handle, 4, device_x, -2, device_results + 3));
    BLAS_TRY(cublasDasum(handle, 4, device_x, -2, device_results + 5));
    BLAS_TRY(cublasDdot(handle, 0, NULL, 1, NULL, 1, device_results + 7));
    CUDA_TRY(cudaStreamSynchronize(stream));
    CUDA_TRY(cudaMemcpy(actual_results, device_results,
                        sizeof(actual_results), cudaMemcpyDeviceToHost));
    if (actual_results[0] != guard || actual_results[2] != guard ||
        actual_results[4] != guard || actual_results[6] != guard ||
        !check_close("device-pointer FP64 DotEx", actual_results[1],
                     200.0, 1.0e-14) ||
        !check_close("device-pointer Dnrm2", actual_results[3],
                     sqrt(30.0), 1.0e-14) ||
        !check_close("device-pointer Dasum", actual_results[5],
                     10.0, 1.0e-14) || actual_results[7] != 0.0) {
        fprintf(stderr, "device-pointer FP64 reduction result or guard failed\n");
        goto cleanup;
    }
    puts("PASS cuBLAS FP64 DotEx device result and guards");
    BLAS_TRY(cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_HOST));
    BLAS_TRY(cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_DEVICE));
    if (cublasDdot(handle, 4, device_x, -2, device_y, 2, &result) !=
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
    if (device_large_y)
        (void)cudaFree(device_large_y);
    if (device_large)
        (void)cudaFree(device_large);
    if (device_y)
        (void)cudaFree(device_y);
    if (device_x)
        (void)cudaFree(device_x);
    free(host_large_y);
    free(host_large_x);
    if (!passed)
        return EXIT_FAILURE;
    puts("cuBLAS Ddot, Dnrm2, and Dasum checks passed");
    return EXIT_SUCCESS;
}
