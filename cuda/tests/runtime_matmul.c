#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK_CUDA(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(err)); \
        goto done; \
    } \
} while (0)
#define CHECK_BLAS(call) do { \
    cublasStatus_t err = (call); \
    if (err != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "%s: cuBLAS status %d\n", #call, (int)err); \
        goto done; \
    } \
} while (0)

int main(void)
{
    enum { m = 5, n = 7, k = 3, ld = 9, extent = ld * n + 2 };
    const cublasOperation_t operations[] = { CUBLAS_OP_N, CUBLAS_OP_T, CUBLAS_OP_C };
    float a[extent], b[extent], initial[extent], actual[extent];
    float *device_a = NULL, *device_b = NULL, *device_c = NULL;
    cublasHandle_t handle = NULL;
    int status = EXIT_FAILURE;
    int devices = 0;

    /* Start through cuBLAS before any runtime allocations. The test never
     * creates a driver context, opens a cubin or looks up a kernel. */
    CHECK_BLAS(cublasCreate(&handle));
    CHECK_CUDA(cudaGetDeviceCount(&devices));
    if (devices < 1)
        goto done;
    CHECK_CUDA(cudaMalloc((void **)&device_a, sizeof(a)));
    CHECK_CUDA(cudaMalloc((void **)&device_b, sizeof(b)));
    CHECK_CUDA(cudaMalloc((void **)&device_c, sizeof(initial)));

    for (int i = 0; i < extent; ++i) {
        a[i] = (float)(i % 17 - 8) * 0.25f;
        b[i] = (float)(i % 7 - 3) * 0.125f;
        initial[i] = (float)(i % 13 + 1);
    }
    CHECK_CUDA(cudaMemcpy(device_a, a, sizeof(a), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(device_c, b, sizeof(b), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(device_b, device_c, sizeof(b), cudaMemcpyDeviceToDevice));

    for (size_t op_a = 0; op_a < 3; ++op_a) {
        for (size_t op_b = 0; op_b < 3; ++op_b) {
            const float alpha = 1.25f, beta = -0.5f;
            float expected[extent];
            memcpy(expected, initial, sizeof(expected));
            CHECK_CUDA(cudaMemcpy(device_c, initial, sizeof(initial), cudaMemcpyHostToDevice));
            CHECK_BLAS(cublasSgemm(handle, operations[op_a], operations[op_b], m, n, k,
                                   &alpha, device_a + 1, ld, device_b + 1, ld,
                                   &beta, device_c + 1, ld));
            CHECK_CUDA(cudaMemcpy(actual, device_c, sizeof(actual), cudaMemcpyDeviceToHost));
            for (int col = 0; col < n; ++col) {
                for (int row = 0; row < m; ++row) {
                    float sum = 0;
                    for (int inner = 0; inner < k; ++inner) {
                        sum += a[1 + (op_a ? inner + row * ld : row + inner * ld)]
                             * b[1 + (op_b ? col + inner * ld : inner + col * ld)];
                    }
                    int index = 1 + row + col * ld;
                    expected[index] = alpha * sum + beta * initial[index];
                }
            }
            if (memcmp(expected, actual, sizeof(actual)) != 0) {
                fprintf(stderr, "wrong product or overwritten padding for operations %zu/%zu\n", op_a, op_b);
                goto done;
            }
        }
    }
    /* BLAS must not read A or B for k=0, or read C for beta=0. An
     * uninitialized destination is valid in the latter case. */
    const float zero = 0.0f, two = 2.0f;
    CHECK_CUDA(cudaMemset(device_c, 0xff, sizeof(initial)));
    CHECK_BLAS(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, 0,
                           &two, NULL, ld, NULL, ld, &zero, device_c + 1, ld));
    CHECK_CUDA(cudaMemcpy(actual, device_c, sizeof(actual), cudaMemcpyDeviceToHost));
    for (int i = 0; i < extent; ++i) {
        int j = i - 1;
        int active = j >= 0 && j < ld * n && j % ld < m;
        if (active ? actual[i] != 0.0f : !isnan(actual[i]))
            goto done;
    }
    if (cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &two, device_a, ld,
                    device_b, ld, &zero, device_c + extent - 1, ld) == CUBLAS_STATUS_SUCCESS)
        goto done;
    if (cudaMemset(device_a + extent - 1, 0, 2 * sizeof(float)) == cudaSuccess ||
        cudaPeekAtLastError() == cudaSuccess || cudaGetLastError() == cudaSuccess ||
        cudaGetLastError() != cudaSuccess)
        goto done;
    CHECK_CUDA(cudaDeviceSynchronize());
    puts("PASS CUDA Runtime + cuBLAS SGEMM: nine N/T/C pairs, offset pointers, padding, "
         "zero-K / zero-beta, bounds and last-error checks");
    status = EXIT_SUCCESS;
done:
    if (device_c && cudaFree(device_c) != cudaSuccess) status = EXIT_FAILURE;
    if (device_b && cudaFree(device_b) != cudaSuccess) status = EXIT_FAILURE;
    if (device_a && cudaFree(device_a) != cudaSuccess) status = EXIT_FAILURE;
    if (handle && cublasDestroy(handle) != CUBLAS_STATUS_SUCCESS) status = EXIT_FAILURE;
    return status;
}
