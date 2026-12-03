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
check_values(const char *name, const double *actual, const double *expected,
             size_t count, double tolerance)
{
    for (size_t index = 0; index < count; ++index) {
        if (!isfinite(actual[index]) || fabs(actual[index] - expected[index]) > tolerance) {
            fprintf(stderr, "%s[%zu] = %.17g, expected %.17g\n", name,
                    index, actual[index], expected[index]);
            return 0;
        }
    }
    return 1;
}

int
main(void)
{
    const double guard = -91.0;
    const double initial_x[] = {1.0, guard, 2.0, guard,
                                3.0, guard, 4.0, guard};
    const double initial_y[] = {10.0, 11.0, 20.0, 21.0,
                                30.0, 31.0, 40.0, 41.0};
    const double after_axpy[] = {18.0, 11.0, 26.0, 21.0,
                                 34.0, 31.0, 42.0, 41.0};
    const double after_scal[] = {0.5, guard, 1.0, guard,
                                 1.5, guard, 2.0, guard};
    const double after_device_axpy[] = {24.0, 11.0, 30.5, 21.0,
                                        37.0, 31.0, 43.5, 41.0};
    const double after_device_scal[] = {1.5, guard, 3.0, guard,
                                        4.5, guard, 6.0, guard};
    const double host_a[] = {1.0, 4.0, 7.0, -81.0, -82.0,
                             2.0, 5.0, 8.0, -83.0, -84.0};
    const double vector_n[] = {2.0, 3.0};
    const double initial_y_n[] = {10.0, guard, 20.0, guard, 30.0};
    const double expected_y_n[] = {12.0, guard, 32.0, guard, 52.0};
    const double vector_t[] = {1.0, 2.0, 3.0};
    const double expected_y_t[] = {18.0, 24.0};
    const double vector_device[] = {1.0, 90.0, 2.0, 91.0, 92.0};
    const double initial_y_device[] = {1.0, guard, 2.0, guard, 3.0};
    const double expected_y_device[] = {10.5, guard, 29.0, guard, 47.5};
    const double alpha_axpy = 2.0;
    const double alpha_scal = 0.5;
    const double alpha_device = 3.0;
    const double alpha_gemv = 1.0;
    const double beta_gemv = 0.5;
    const double alpha_gemv_device = 2.0;
    const double beta_gemv_device = 0.5;
    const double alpha_zero = 0.0;
    const double beta_zero = 0.0;
    cublasHandle_t handle = NULL;
    cudaStream_t stream = NULL;
    double *device_x = NULL;
    double *device_y = NULL;
    double *device_a = NULL;
    double *device_alpha = NULL;
    double *device_beta = NULL;
    double actual[10];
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
    CUDA_TRY(cudaMalloc((void **)&device_alpha, sizeof(double)));
    CUDA_TRY(cudaMalloc((void **)&device_beta, sizeof(double)));

    BLAS_TRY(cublasGetPointerMode_v2(handle, &pointer_mode));
    if (pointer_mode != CUBLAS_POINTER_MODE_HOST) {
        fprintf(stderr, "new handle did not default to host pointer mode\n");
        goto cleanup;
    }
    if (cublasDaxpy_v2(handle, 0, &alpha_axpy, NULL, 1, NULL, 1) !=
        CUBLAS_STATUS_SUCCESS ||
        cublasDaxpy_v2(handle, 1, &alpha_axpy, device_x, 0, device_y, 1) !=
        CUBLAS_STATUS_INVALID_VALUE) {
        fprintf(stderr, "DAXPY zero-count or increment validation failed\n");
        goto cleanup;
    }

    CUDA_TRY(cudaMemcpy(device_x, initial_x, sizeof(initial_x), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_y, initial_y, sizeof(initial_y), cudaMemcpyHostToDevice));
    BLAS_TRY(cublasDaxpy_v2(handle, 4, &alpha_axpy,
                            device_x, -2, device_y, 2));
    STREAM_SYNC("stream sync after host DAXPY");
    CUDA_TRY(cudaMemcpy(actual, device_y, sizeof(initial_y), cudaMemcpyDeviceToHost));
    if (!check_values("DAXPY", actual, after_axpy, 8, 1.0e-12))
        goto cleanup;

    BLAS_TRY(cublasDscal_v2(handle, 4, &alpha_scal, device_x, -2));
    STREAM_SYNC("stream sync after host DSCAL");
    CUDA_TRY(cudaMemcpy(actual, device_x, sizeof(initial_x), cudaMemcpyDeviceToHost));
    if (!check_values("DSCAL", actual, after_scal, 8, 1.0e-12))
        goto cleanup;

    BLAS_TRY(cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_DEVICE));
    BLAS_TRY(cublasGetPointerMode_v2(handle, &pointer_mode));
    if (pointer_mode != CUBLAS_POINTER_MODE_DEVICE) {
        fprintf(stderr, "device pointer mode did not round-trip\n");
        goto cleanup;
    }
    CUDA_TRY(cudaMemcpy(device_alpha, &alpha_device, sizeof(double),
                        cudaMemcpyHostToDevice));
    BLAS_TRY(cublasDaxpy_v2(handle, 4, device_alpha,
                            device_x, 2, device_y, -2));
    STREAM_SYNC("stream sync after device-scalar DAXPY");
    CUDA_TRY(cudaMemcpy(actual, device_y, sizeof(initial_y), cudaMemcpyDeviceToHost));
    if (!check_values("device-scalar DAXPY", actual, after_device_axpy,
                      8, 1.0e-12))
        goto cleanup;
    BLAS_TRY(cublasDscal_v2(handle, 4, device_alpha, device_x, 2));
    STREAM_SYNC("stream sync after device-scalar DSCAL");
    CUDA_TRY(cudaMemcpy(actual, device_x, sizeof(initial_x), cudaMemcpyDeviceToHost));
    if (!check_values("device-scalar DSCAL", actual, after_device_scal,
                      8, 1.0e-12))
        goto cleanup;

    BLAS_TRY(cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_HOST));
    CUDA_TRY(cudaMemcpy(device_a, host_a, sizeof(host_a), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_x, vector_n, sizeof(vector_n), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_y, initial_y_n, sizeof(initial_y_n), cudaMemcpyHostToDevice));
    BLAS_TRY(cublasDgemv_v2(handle, CUBLAS_OP_N, 3, 2,
                            &alpha_gemv, device_a, 5, device_x, -1,
                            &beta_gemv, device_y, 2));
    STREAM_SYNC("stream sync after host DGEMV N");
    CUDA_TRY(cudaMemcpy(actual, device_y, sizeof(initial_y_n), cudaMemcpyDeviceToHost));
    if (!check_values("DGEMV N", actual, expected_y_n, 5, 1.0e-12))
        goto cleanup;

    CUDA_TRY(cudaMemcpy(device_x, vector_t, sizeof(vector_t), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemset(device_y, 0, 2 * sizeof(double)));
    BLAS_TRY(cublasDgemv_v2(handle, CUBLAS_OP_C, 3, 2,
                            &alpha_gemv, device_a, 5, device_x, -1,
                            &beta_zero, device_y, 1));
    STREAM_SYNC("stream sync after host DGEMV C");
    CUDA_TRY(cudaMemcpy(actual, device_y, 2 * sizeof(double), cudaMemcpyDeviceToHost));
    if (!check_values("DGEMV C", actual, expected_y_t, 2, 1.0e-12))
        goto cleanup;

    BLAS_TRY(cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_DEVICE));
    CUDA_TRY(cudaMemcpy(device_x, vector_device, sizeof(vector_device), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_y, initial_y_device, sizeof(initial_y_device),
                        cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_alpha, &alpha_gemv_device, sizeof(double),
                        cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_beta, &beta_gemv_device, sizeof(double),
                        cudaMemcpyHostToDevice));
    BLAS_TRY(cublasDgemv_v2(handle, CUBLAS_OP_N, 3, 2,
                            device_alpha, device_a, 5, device_x, 2,
                            device_beta, device_y, 2));
    STREAM_SYNC("stream sync after device-scalar DGEMV");
    CUDA_TRY(cudaMemcpy(actual, device_y, sizeof(initial_y_device), cudaMemcpyDeviceToHost));
    if (!check_values("device-scalar DGEMV", actual, expected_y_device,
                      5, 1.0e-12))
        goto cleanup;

    CUDA_TRY(cudaMemset(device_y, 0xff, 3 * sizeof(double)));
    BLAS_TRY(cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_HOST));
    BLAS_TRY(cublasDgemv_v2(handle, CUBLAS_OP_N, 3, 2,
                            &alpha_zero, NULL, 3, NULL, 1,
                            &beta_zero, device_y, 1));
    STREAM_SYNC("stream sync after zero-alpha DGEMV");
    CUDA_TRY(cudaMemcpy(actual, device_y, 3 * sizeof(double), cudaMemcpyDeviceToHost));
    {
        const double zeroes[] = {0.0, 0.0, 0.0};
        if (!check_values("zero-alpha DGEMV", actual, zeroes, 3, 0.0))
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
    puts("cuBLAS DAXPY, DSCAL, and DGEMV checks passed");
    return EXIT_SUCCESS;
}
