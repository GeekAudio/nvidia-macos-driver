#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define M 2
#define N 2
#define K 3
#define LDC 4
#define WORKSPACE_BYTES (16u * 1024u)

static const float host_a[M * K] = {1.0f, 3.0f, 2.0f, 4.0f, -1.0f, 2.0f};
static const float host_b[K * N] = {2.0f, 1.0f, 0.0f, -1.0f, 3.0f, 2.0f};
static const float initial_c[LDC * N] = {
    2.0f, -2.0f, 901.0f, 902.0f,
    4.0f, 1.0f, 903.0f, 904.0f
};
static const float guard_values[] = {901.0f, 902.0f, 903.0f, 904.0f};

static int
run_and_check(cublasHandle_t handle,
              cudaStream_t stream,
              float *device_a,
              float *device_b,
              float *device_c)
{
    const float alpha = 1.25f;
    const float beta = 0.5f;
    float actual[LDC * N];
    float expected[LDC * N];

    if (cudaMemcpy(device_a, host_a, sizeof(host_a), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(device_b, host_b, sizeof(host_b), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(device_c, initial_c, sizeof(initial_c), cudaMemcpyHostToDevice) != cudaSuccess) {
        fprintf(stderr, "input upload failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 0;
    }

    if (cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K,
                    &alpha, device_a, M, device_b, K, &beta, device_c, LDC) !=
        CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cublasSgemm failed\n");
        return 0;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess ||
        cudaMemcpy(actual, device_c, sizeof(actual), cudaMemcpyDeviceToHost) != cudaSuccess) {
        fprintf(stderr, "GEMM result download failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 0;
    }

    for (int column = 0; column < N; column++) {
        for (int row = 0; row < M; row++) {
            float sum = 0.0f;
            for (int inner = 0; inner < K; inner++)
                sum += host_a[row + inner * M] * host_b[inner + column * K];
            expected[row + column * LDC] = alpha * sum + beta * initial_c[row + column * LDC];
        }
    }
    for (int column = 0; column < N; column++) {
        expected[2 + column * LDC] = guard_values[column * 2];
        expected[3 + column * LDC] = guard_values[column * 2 + 1];
    }

    for (int index = 0; index < LDC * N; index++) {
        if (fabsf(actual[index] - expected[index]) > 1.0e-5f) {
            fprintf(stderr, "C[%d] = %.8g, expected %.8g\n",
                    index, actual[index], expected[index]);
            return 0;
        }
    }
    return 1;
}

int
main(void)
{
    cublasHandle_t handle = NULL;
    cublasMath_t mode = (cublasMath_t)-1;
    cudaStream_t stream = NULL;
    float *device_a = NULL, *device_b = NULL, *device_c = NULL;
    void *device_workspace = NULL;
    _Alignas(256) unsigned char host_workspace[WORKSPACE_BYTES];
    int result = 1;

    if (cudaFree(NULL) != cudaSuccess) {
        fprintf(stderr, "CUDA initialization failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        goto cleanup;
    }
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cublasCreate failed\n");
        goto cleanup;
    }
    if (cublasGetMathMode(NULL, &mode) != CUBLAS_STATUS_NOT_INITIALIZED ||
        cublasSetWorkspace(NULL, NULL, 0) != CUBLAS_STATUS_NOT_INITIALIZED) {
        fprintf(stderr, "invalid handle status mismatch\n");
        goto cleanup;
    }
    if (cublasGetMathMode(handle, &mode) != CUBLAS_STATUS_SUCCESS ||
        mode != CUBLAS_DEFAULT_MATH) {
        fprintf(stderr, "new handle did not start in CUBLAS_DEFAULT_MATH\n");
        goto cleanup;
    }
    if (cublasGetMathMode(handle, NULL) != CUBLAS_STATUS_INVALID_VALUE) {
        fprintf(stderr, "GetMathMode(NULL) did not return INVALID_VALUE\n");
        goto cleanup;
    }
    if (cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH) != CUBLAS_STATUS_SUCCESS ||
        cublasGetMathMode(handle, &mode) != CUBLAS_STATUS_SUCCESS ||
        mode != CUBLAS_TF32_TENSOR_OP_MATH) {
        fprintf(stderr, "TF32 math mode set/get failed\n");
        goto cleanup;
    }
    if (cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH) != CUBLAS_STATUS_NOT_SUPPORTED ||
        cublasSetMathMode(handle, CUBLAS_TENSOR_OP_MATH) != CUBLAS_STATUS_NOT_SUPPORTED ||
        cublasSetMathMode(handle, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION) !=
            CUBLAS_STATUS_NOT_SUPPORTED ||
        cublasSetMathMode(handle, CUBLAS_FP32_EMULATED_BF16X9_MATH) !=
            CUBLAS_STATUS_NOT_SUPPORTED ||
        cublasSetMathMode(handle, (cublasMath_t)8) != CUBLAS_STATUS_INVALID_VALUE) {
        fprintf(stderr, "unsupported/invalid math mode status mismatch\n");
        goto cleanup;
    }
    if (cublasGetMathMode(handle, &mode) != CUBLAS_STATUS_SUCCESS ||
        mode != CUBLAS_TF32_TENSOR_OP_MATH) {
        fprintf(stderr, "rejected math mode changed the active mode\n");
        goto cleanup;
    }

    if (cudaMalloc((void **)&device_a, sizeof(host_a)) != cudaSuccess ||
        cudaMalloc((void **)&device_b, sizeof(host_b)) != cudaSuccess ||
        cudaMalloc((void **)&device_c, sizeof(initial_c)) != cudaSuccess ||
        cudaMalloc(&device_workspace, WORKSPACE_BYTES) != cudaSuccess) {
        fprintf(stderr, "device allocation failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        goto cleanup;
    }
    if (((uintptr_t)device_workspace & 255u) != 0) {
        fprintf(stderr, "cudaMalloc workspace is unexpectedly not 256-byte aligned\n");
        goto cleanup;
    }
    if (cublasSetWorkspace(handle, device_workspace, WORKSPACE_BYTES) != CUBLAS_STATUS_SUCCESS ||
        cublasSetWorkspace(handle, (unsigned char *)device_workspace + 4,
                           WORKSPACE_BYTES - 4) != CUBLAS_STATUS_INVALID_VALUE ||
        cublasSetWorkspace(handle, device_workspace, WORKSPACE_BYTES + 1) !=
            CUBLAS_STATUS_INVALID_VALUE ||
        cublasSetWorkspace(handle, host_workspace, sizeof(host_workspace)) !=
            CUBLAS_STATUS_INVALID_VALUE) {
        fprintf(stderr, "SetWorkspace validation status mismatch\n");
        goto cleanup;
    }

    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
        cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "explicit stream setup failed\n");
        goto cleanup;
    }
    {
        cudaStream_t actual_stream = NULL;
        if (cublasGetStream(handle, &actual_stream) != CUBLAS_STATUS_SUCCESS ||
            actual_stream != stream) {
            fprintf(stderr, "GetStream did not return the selected stream\n");
            goto cleanup;
        }
    }

    /* TF32 mode allows acceleration; this backend deliberately keeps its
     * full-FP32 kernel, so the mode does not reduce this result's precision. */
    /* A zero-sized user workspace disables the default workspace pool. This
     * GEMM kernel does not require scratch storage. */
    if (cublasSetWorkspace(handle, device_workspace, 0) != CUBLAS_STATUS_SUCCESS ||
        !run_and_check(handle, stream, device_a, device_b, device_c))
        goto cleanup;

    if (cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH) != CUBLAS_STATUS_SUCCESS ||
        cublasSetWorkspace(handle, device_workspace, WORKSPACE_BYTES) != CUBLAS_STATUS_SUCCESS ||
        !run_and_check(handle, stream, device_a, device_b, device_c))
        goto cleanup;

    result = 0;
    puts("PASS: cuBLAS handle math mode, workspace, stream, and FP32 GEMM reference");

cleanup:
    if (handle && cublasDestroy(handle) != CUBLAS_STATUS_SUCCESS)
        result = 1;
    if (stream && cudaStreamDestroy(stream) != cudaSuccess)
        result = 1;
    if (device_workspace && cudaFree(device_workspace) != cudaSuccess)
        result = 1;
    if (device_c && cudaFree(device_c) != cudaSuccess)
        result = 1;
    if (device_b && cudaFree(device_b) != cudaSuccess)
        result = 1;
    if (device_a && cudaFree(device_a) != cudaSuccess)
        result = 1;
    return result;
}
