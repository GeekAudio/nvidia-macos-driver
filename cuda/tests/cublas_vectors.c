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
check_values(const char *name, const float *actual, const float *expected,
             size_t count, float tolerance)
{
    for (size_t index = 0; index < count; ++index) {
        if (!isfinite(actual[index]) || fabsf(actual[index] - expected[index]) > tolerance) {
            fprintf(stderr, "%s[%zu] = %.8g, expected %.8g\n", name,
                    index, actual[index], expected[index]);
            return 0;
        }
    }
    return 1;
}

int
main(void)
{
    const float guard = -91.0f;
    const float initial_x[] = {1.0f, guard, 2.0f, guard,
                               3.0f, guard, 4.0f, guard};
    const float initial_y[] = {10.0f, 11.0f, 20.0f, 21.0f,
                               30.0f, 31.0f, 40.0f, 41.0f};
    const float after_axpy[] = {18.0f, 11.0f, 26.0f, 21.0f,
                                34.0f, 31.0f, 42.0f, 41.0f};
    const float after_scal[] = {0.5f, guard, 1.0f, guard,
                                1.5f, guard, 2.0f, guard};
    const float after_device_axpy[] = {24.0f, 11.0f, 30.5f, 21.0f,
                                       37.0f, 31.0f, 43.5f, 41.0f};
    const float after_device_scal[] = {1.5f, guard, 3.0f, guard,
                                       4.5f, guard, 6.0f, guard};
    const float host_a[] = {1.0f, 4.0f, 7.0f, -81.0f, -82.0f,
                            2.0f, 5.0f, 8.0f, -83.0f, -84.0f};
    const float vector_n[] = {2.0f, 3.0f};
    const float initial_y_n[] = {10.0f, guard, 20.0f, guard, 30.0f};
    const float expected_y_n[] = {12.0f, guard, 32.0f, guard, 52.0f};
    const float vector_t[] = {1.0f, 2.0f, 3.0f};
    const float expected_y_t[] = {18.0f, 24.0f};
    const float vector_device[] = {1.0f, 2.0f};
    const float initial_y_device[] = {1.0f, 2.0f, 3.0f};
    const float expected_y_device[] = {10.5f, 29.0f, 47.5f};
    const float alpha_axpy = 2.0f;
    const float alpha_scal = 0.5f;
    const float alpha_device = 3.0f;
    const float alpha_gemv = 1.0f;
    const float beta_gemv = 0.5f;
    const float alpha_gemv_device = 2.0f;
    const float beta_gemv_device = 0.5f;
    cublasHandle_t handle = NULL;
    cudaStream_t stream = NULL;
    float *device_x = NULL;
    float *device_y = NULL;
    float *device_a = NULL;
    float *device_alpha = NULL;
    float *device_beta = NULL;
    float actual[10];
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
#define STREAM_SYNC(stage) do { \
    if (!check_cuda(cudaStreamSynchronize(stream), stage)) \
        goto cleanup; \
} while (0)

    CUDA_TRY(cudaFree(NULL));
    BLAS_TRY(cublasCreate_v2(&handle));
    CUDA_TRY(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    BLAS_TRY(cublasSetStream_v2(handle, stream));
    CUDA_TRY(cudaMalloc((void **)&device_x, sizeof(initial_x)));
    CUDA_TRY(cudaMalloc((void **)&device_y, sizeof(initial_y)));
    CUDA_TRY(cudaMalloc((void **)&device_a, sizeof(host_a)));
    CUDA_TRY(cudaMalloc((void **)&device_alpha, sizeof(float)));
    CUDA_TRY(cudaMalloc((void **)&device_beta, sizeof(float)));

    BLAS_TRY(cublasGetPointerMode_v2(handle, &pointer_mode));
    if (pointer_mode != CUBLAS_POINTER_MODE_HOST) {
        fprintf(stderr, "new handle did not default to host pointer mode\n");
        goto cleanup;
    }
    if (cublasSetPointerMode_v2(handle, (cublasPointerMode_t)7) !=
        CUBLAS_STATUS_NOT_SUPPORTED) {
        fprintf(stderr, "unknown pointer mode was not rejected\n");
        goto cleanup;
    }
    if (cublasSaxpy_v2(handle, 0, &alpha_axpy, NULL, 1, NULL, 1) !=
        CUBLAS_STATUS_SUCCESS ||
        cublasSaxpy_v2(handle, 1, &alpha_axpy, device_x, 0, device_y, 1) !=
        CUBLAS_STATUS_INVALID_VALUE) {
        fprintf(stderr, "SAXPY zero-count or increment validation failed\n");
        goto cleanup;
    }

    CUDA_TRY(cudaMemcpy(device_x, initial_x, sizeof(initial_x), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_y, initial_y, sizeof(initial_y), cudaMemcpyHostToDevice));
    BLAS_TRY(cublasSaxpy_v2(handle, 4, &alpha_axpy,
                            device_x, -2, device_y, 2));
    STREAM_SYNC("stream sync after host SAXPY");
    CUDA_TRY(cudaMemcpy(actual, device_y, sizeof(initial_y), cudaMemcpyDeviceToHost));
    if (!check_values("SAXPY", actual, after_axpy, 8, 1.0e-6f))
        goto cleanup;

    BLAS_TRY(cublasSscal_v2(handle, 4, &alpha_scal, device_x, -2));
    STREAM_SYNC("stream sync after host SSCAL");
    CUDA_TRY(cudaMemcpy(actual, device_x, sizeof(initial_x), cudaMemcpyDeviceToHost));
    if (!check_values("SSCAL", actual, after_scal, 8, 1.0e-6f))
        goto cleanup;

    BLAS_TRY(cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_DEVICE));
    BLAS_TRY(cublasGetPointerMode_v2(handle, &pointer_mode));
    if (pointer_mode != CUBLAS_POINTER_MODE_DEVICE) {
        fprintf(stderr, "device pointer mode did not round-trip\n");
        goto cleanup;
    }
    CUDA_TRY(cudaMemcpy(device_alpha, &alpha_device, sizeof(float),
                        cudaMemcpyHostToDevice));
    BLAS_TRY(cublasSaxpy_v2(handle, 4, device_alpha,
                            device_x, -2, device_y, 2));
    STREAM_SYNC("stream sync after device-scalar SAXPY");
    CUDA_TRY(cudaMemcpy(actual, device_y, sizeof(initial_y), cudaMemcpyDeviceToHost));
    if (!check_values("device-scalar SAXPY", actual, after_device_axpy,
                      8, 1.0e-6f))
        goto cleanup;
    BLAS_TRY(cublasSscal_v2(handle, 4, device_alpha, device_x, 2));
    STREAM_SYNC("stream sync after device-scalar SSCAL");
    CUDA_TRY(cudaMemcpy(actual, device_x, sizeof(initial_x), cudaMemcpyDeviceToHost));
    if (!check_values("device-scalar SSCAL", actual, after_device_scal,
                      8, 1.0e-6f))
        goto cleanup;

    BLAS_TRY(cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_HOST));
    CUDA_TRY(cudaMemcpy(device_a, host_a, sizeof(host_a), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_x, vector_n, sizeof(vector_n), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_y, initial_y_n, sizeof(initial_y_n), cudaMemcpyHostToDevice));
    BLAS_TRY(cublasSgemv_v2(handle, CUBLAS_OP_N, 3, 2,
                            &alpha_gemv, device_a, 5, device_x, -1,
                            &beta_gemv, device_y, 2));
    STREAM_SYNC("stream sync after SGEMV N");
    CUDA_TRY(cudaMemcpy(actual, device_y, sizeof(initial_y_n), cudaMemcpyDeviceToHost));
    if (!check_values("SGEMV N", actual, expected_y_n, 5, 1.0e-6f))
        goto cleanup;

    CUDA_TRY(cudaMemcpy(device_x, vector_t, sizeof(vector_t), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemset(device_y, 0, 2 * sizeof(float)));
    {
        const float beta_zero = 0.0f;
        BLAS_TRY(cublasSgemv_v2(handle, CUBLAS_OP_T, 3, 2,
                                &alpha_gemv, device_a, 5, device_x, -1,
                                &beta_zero, device_y, 1));
    }
    STREAM_SYNC("stream sync after SGEMV T");
    CUDA_TRY(cudaMemcpy(actual, device_y, 2 * sizeof(float), cudaMemcpyDeviceToHost));
    if (!check_values("SGEMV T", actual, expected_y_t, 2, 1.0e-6f))
        goto cleanup;

    BLAS_TRY(cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_DEVICE));
    CUDA_TRY(cudaMemcpy(device_x, vector_device, sizeof(vector_device), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_y, initial_y_device, sizeof(initial_y_device),
                        cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_alpha, &alpha_gemv_device, sizeof(float),
                        cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_beta, &beta_gemv_device, sizeof(float),
                        cudaMemcpyHostToDevice));
    BLAS_TRY(cublasSgemv_v2(handle, CUBLAS_OP_N, 3, 2,
                            device_alpha, device_a, 5, device_x, 1,
                            device_beta, device_y, 1));
    STREAM_SYNC("stream sync after device-scalar SGEMV");
    CUDA_TRY(cudaMemcpy(actual, device_y, 3 * sizeof(float), cudaMemcpyDeviceToHost));
    if (!check_values("device-scalar SGEMV", actual, expected_y_device,
                      3, 1.0e-6f))
        goto cleanup;

    if (cublasSgemm_v2(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                       0, 0, 0, &alpha_gemv, NULL, 1, NULL, 1,
                       &beta_gemv, NULL, 1) != CUBLAS_STATUS_NOT_SUPPORTED) {
        fprintf(stderr, "legacy GEMM accepted device pointer mode unexpectedly\n");
        goto cleanup;
    }
    if (cublasStrsmBatched(handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER,
                           CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, 1, 1,
                           &alpha_gemv, NULL, 1, NULL, 1, 1) !=
        CUBLAS_STATUS_NOT_SUPPORTED) {
        fprintf(stderr, "legacy STRSM accepted device pointer mode unexpectedly\n");
        goto cleanup;
    }

    passed = 1;
cleanup:
    if (handle)
        (void)cublasDestroy_v2(handle);
    if (stream)
        (void)cudaStreamDestroy(stream);
    if (device_beta)
        (void)cudaFree(device_beta);
    if (device_alpha)
        (void)cudaFree(device_alpha);
    if (device_a)
        (void)cudaFree(device_a);
    if (device_y)
        (void)cudaFree(device_y);
    if (device_x)
        (void)cudaFree(device_x);
    if (!passed)
        return EXIT_FAILURE;
    puts("cuBLAS SAXPY, SSCAL, and SGEMV checks passed");
    return EXIT_SUCCESS;
}
