#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include <cuComplex.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define M 3
#define N 2
#define NRHS 1
#define LDA 4
#define LDC 4
#define BATCH 2

#define CUDA_TRY(expression) do { \
    cudaError_t _status = (expression); \
    if (_status != cudaSuccess) { \
        fprintf(stderr, "%s: CUDA %d (%s)\n", #expression, \
                (int)_status, cudaGetErrorString(_status)); \
        goto cleanup; \
    } \
} while (0)

static size_t element_size(int type)
{
    return (type == 1 || type == 3 ? sizeof(double) : sizeof(float)) *
           (type >= 2 ? 2u : 1u);
}

static void store_element(void *base, size_t index, int type,
                          double real, double imag)
{
    switch (type) {
    case 0:
        ((float *)base)[index] = (float)real;
        break;
    case 1:
        ((double *)base)[index] = real;
        break;
    case 2:
        ((cuComplex *)base)[index] = (cuComplex){(float)real, (float)imag};
        break;
    default:
        ((cuDoubleComplex *)base)[index] = (cuDoubleComplex){real, imag};
        break;
    }
}

static void load_element(const void *base, size_t index, int type,
                         double *real, double *imag)
{
    switch (type) {
    case 0:
        *real = ((const float *)base)[index];
        *imag = 0.0;
        break;
    case 1:
        *real = ((const double *)base)[index];
        *imag = 0.0;
        break;
    case 2: {
        const cuComplex value = ((const cuComplex *)base)[index];
        *real = value.x;
        *imag = value.y;
        break;
    }
    default: {
        const cuDoubleComplex value = ((const cuDoubleComplex *)base)[index];
        *real = value.x;
        *imag = value.y;
        break;
    }
    }
}

static cublasStatus_t call_gels(cublasHandle_t handle, int type,
                                cublasOperation_t trans, int m, int n,
                                int nrhs, void *const a_array[], int lda,
                                void *const c_array[], int ldc, int *info,
                                int *dev_info, int batch_size)
{
    switch (type) {
    case 0:
        return cublasSgelsBatched(handle, trans, m, n, nrhs,
            (float *const *)a_array, lda, (float *const *)c_array,
            ldc, info, dev_info, batch_size);
    case 1:
        return cublasDgelsBatched(handle, trans, m, n, nrhs,
            (double *const *)a_array, lda, (double *const *)c_array,
            ldc, info, dev_info, batch_size);
    case 2:
        return cublasCgelsBatched(handle, trans, m, n, nrhs,
            (cuComplex *const *)a_array, lda,
            (cuComplex *const *)c_array, ldc, info, dev_info, batch_size);
    default:
        return cublasZgelsBatched(handle, trans, m, n, nrhs,
            (cuDoubleComplex *const *)a_array, lda,
            (cuDoubleComplex *const *)c_array, ldc, info, dev_info,
            batch_size);
    }
}

static int close_to(double actual, double expected, double tolerance)
{
    return isfinite(actual) && fabs(actual - expected) <= tolerance;
}

static int run_precision(cublasHandle_t handle, int type)
{
    const char *const precision[] = {"S", "D", "C", "Z"};
    const size_t width = element_size(type);
    const size_t matrix_elements = (size_t)LDA * N;
    const size_t c_elements = (size_t)LDC * NRHS;
    const size_t all_a_bytes = (size_t)BATCH * matrix_elements * width;
    const size_t all_c_bytes = (size_t)BATCH * c_elements * width;
    const double tolerance = (type == 0 || type == 2) ? 5e-4 : 1e-10;
    unsigned char *host_a = calloc(all_a_bytes, 1);
    unsigned char *host_c = calloc(all_c_bytes, 1);
    unsigned char *input_a = malloc(all_a_bytes);
    unsigned char *input_c = malloc(all_c_bytes);
    void *host_a_array[BATCH] = {NULL, NULL};
    void *host_c_array[BATCH] = {NULL, NULL};
    void *device_a = NULL;
    void *device_c = NULL;
    void **device_a_array = NULL;
    void **device_c_array = NULL;
    int *device_info = NULL;
    int host_info_array[BATCH] = {-91, -92};
    int info = -1;
    int passed = 0;

    if (!host_a || !host_c || !input_a || !input_c) {
        fprintf(stderr, "%s gelsBatched host allocation failed\n",
                precision[type]);
        goto cleanup;
    }

    /* A0 has orthogonal columns; B0 = A0 * (2,-1) + 4*e3. */
    const int complex_values = type >= 2;
    store_element(host_a, 0, type, 1.0, 0.0);
    store_element(host_a, 1, type, complex_values ? 0.0 : 1.0,
                  complex_values ? 1.0 : 0.0);
    store_element(host_a, 2, type, 0.0, 0.0);
    store_element(host_a, 3, type, 71.0, 0.0);
    store_element(host_a, 4, type, 1.0, 0.0);
    store_element(host_a, 5, type, complex_values ? 0.0 : -1.0,
                  complex_values ? -1.0 : 0.0);
    store_element(host_a, 6, type, 0.0, 0.0);
    store_element(host_a, 7, type, 72.0, 0.0);
    store_element(host_a, matrix_elements + 0, type, 1.0, 0.0);
    store_element(host_a, matrix_elements + 1, type, 0.0, 0.0);
    store_element(host_a, matrix_elements + 2, type, 0.0, 0.0);
    store_element(host_a, matrix_elements + 3, type, 73.0, 0.0);
    store_element(host_a, matrix_elements + 4, type, 0.0, 0.0);
    store_element(host_a, matrix_elements + 5, type, 0.0, 0.0);
    store_element(host_a, matrix_elements + 6, type, 0.0, 0.0);
    store_element(host_a, matrix_elements + 7, type, 74.0, 0.0);

    store_element(host_c, 0, type, 1.0, 0.0);
    store_element(host_c, 1, type, complex_values ? 0.0 : 3.0,
                  complex_values ? 3.0 : 0.0);
    store_element(host_c, 2, type, 4.0, 0.0);
    store_element(host_c, 3, type, 84.0, 0.0);
    store_element(host_c, c_elements + 0, type, 2.0, 0.0);
    store_element(host_c, c_elements + 1, type, 3.0, 0.0);
    store_element(host_c, c_elements + 2, type, 4.0, 0.0);
    store_element(host_c, c_elements + 3, type, 85.0, 0.0);
    memcpy(input_a, host_a, all_a_bytes);
    memcpy(input_c, host_c, all_c_bytes);

    CUDA_TRY(cudaMalloc(&device_a, all_a_bytes));
    CUDA_TRY(cudaMalloc(&device_c, all_c_bytes));
    CUDA_TRY(cudaMalloc((void **)&device_a_array, sizeof(host_a_array)));
    CUDA_TRY(cudaMalloc((void **)&device_c_array, sizeof(host_c_array)));
    CUDA_TRY(cudaMalloc((void **)&device_info, sizeof(host_info_array)));
    host_a_array[0] = device_a;
    host_a_array[1] = (unsigned char *)device_a + matrix_elements * width;
    host_c_array[0] = device_c;
    host_c_array[1] = (unsigned char *)device_c + c_elements * width;
    CUDA_TRY(cudaMemcpy(device_a, host_a, all_a_bytes, cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_c, host_c, all_c_bytes, cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_a_array, host_a_array, sizeof(host_a_array),
                        cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_c_array, host_c_array, sizeof(host_c_array),
                        cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_info, host_info_array, sizeof(host_info_array),
                        cudaMemcpyHostToDevice));

    cublasStatus_t status = call_gels(handle, type, CUBLAS_OP_N, M, N, NRHS,
        device_a_array, LDA, device_c_array, LDC, &info, device_info, BATCH);
    if (status != CUBLAS_STATUS_SUCCESS || info != 0) {
        fprintf(stderr, "%s gelsBatched result=%d host info=%d\n",
                precision[type], (int)status, info);
        goto cleanup;
    }
    CUDA_TRY(cudaDeviceSynchronize());
    CUDA_TRY(cudaMemcpy(host_a, device_a, all_a_bytes, cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(host_c, device_c, all_c_bytes, cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(host_info_array, device_info, sizeof(host_info_array),
                        cudaMemcpyDeviceToHost));
    if (host_info_array[0] != 0 || host_info_array[1] != 2) {
        fprintf(stderr, "%s devInfoArray=(%d,%d), expected (0,2)\n",
                precision[type], host_info_array[0], host_info_array[1]);
        goto cleanup;
    }
    for (size_t index = c_elements; index < c_elements + (size_t)M; ++index) {
        double real, imag;
        load_element(host_c, index, type, &real, &imag);
        if (!isfinite(real) || !isfinite(imag)) {
            fprintf(stderr, "%s rank-deficient output is not finite\n",
                    precision[type]);
            goto cleanup;
        }
    }
    {
        double x0r, x0i, x1r, x1i, residualr, residuali, pad, pad_imag;
        load_element(host_c, 0, type, &x0r, &x0i);
        load_element(host_c, 1, type, &x1r, &x1i);
        load_element(host_c, 2, type, &residualr, &residuali);
        load_element(host_c, 3, type, &pad, &pad_imag);
        if (!close_to(x0r, 2.0, tolerance) ||
            !close_to(x0i, 0.0, tolerance) ||
            !close_to(x1r, -1.0, tolerance) ||
            !close_to(x1i, 0.0, tolerance) ||
            !close_to(hypot(residualr, residuali), 4.0, tolerance) ||
            !close_to(pad, 84.0, tolerance) ||
            !close_to(pad_imag, 0.0, tolerance)) {
            fprintf(stderr, "%s least-squares solution/residual/padding mismatch\n",
                    precision[type]);
            goto cleanup;
        }
    }
    {
        const double expected_pad[] = {71.0, 72.0, 73.0, 74.0};
        const size_t pad_indices[] = {3, 7, matrix_elements + 3,
                                     matrix_elements + 7};
        for (size_t item = 0; item < 4; ++item) {
            double real, imag;
            load_element(host_a, pad_indices[item], type, &real, &imag);
            if (!close_to(real, expected_pad[item], tolerance) ||
                !close_to(imag, 0.0, tolerance)) {
                fprintf(stderr, "%s A padding changed\n", precision[type]);
                goto cleanup;
            }
        }
    }

    status = call_gels(handle, type, CUBLAS_OP_N, M, N, NRHS,
        NULL, LDA, NULL, LDC, &info, NULL, 0);
    if (status != CUBLAS_STATUS_SUCCESS || info != 0) {
        fprintf(stderr, "%s zero-batch status=%d info=%d\n",
                precision[type], (int)status, info);
        goto cleanup;
    }
    CUDA_TRY(cudaMemcpy(device_a, input_a, all_a_bytes, cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_c, input_c, all_c_bytes, cudaMemcpyHostToDevice));
    status = call_gels(handle, type, CUBLAS_OP_N, M, N, NRHS,
        device_a_array, LDA, device_c_array, LDC, &info, NULL, BATCH);
    if (status != CUBLAS_STATUS_SUCCESS || info != 0) {
        fprintf(stderr, "%s null devInfoArray status=%d info=%d\n",
                precision[type], (int)status, info);
        goto cleanup;
    }
    CUDA_TRY(cudaDeviceSynchronize());
    status = call_gels(handle, type, CUBLAS_OP_N, M, N, NRHS,
        device_a_array, M - 1, device_c_array, LDC, &info, device_info, BATCH);
    if (status != CUBLAS_STATUS_INVALID_VALUE || info != -7) {
        fprintf(stderr, "%s lda info position mismatch: status=%d info=%d\n",
                precision[type], (int)status, info);
        goto cleanup;
    }
    status = call_gels(handle, type, CUBLAS_OP_T, M, N, NRHS,
        device_a_array, LDA, device_c_array, LDC, &info, device_info, BATCH);
    if (status != CUBLAS_STATUS_NOT_SUPPORTED) {
        fprintf(stderr, "%s transpose should be unsupported: status=%d\n",
                precision[type], (int)status);
        goto cleanup;
    }
    passed = 1;
cleanup:
    if (device_info) (void)cudaFree(device_info);
    if (device_c_array) (void)cudaFree(device_c_array);
    if (device_a_array) (void)cudaFree(device_a_array);
    if (device_c) (void)cudaFree(device_c);
    if (device_a) (void)cudaFree(device_a);
    free(host_c);
    free(host_a);
    free(input_c);
    free(input_a);
    return passed;
}

int main(void)
{
    cublasHandle_t handle = NULL;
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS)
        return 1;
    for (int type = 0; type < 4; ++type) {
        if (!run_precision(handle, type)) {
            (void)cublasDestroy(handle);
            return 1;
        }
    }
    if (cublasDestroy(handle) != CUBLAS_STATUS_SUCCESS)
        return 1;
    puts("S/D/C/Z batched GELS numerical and ABI checks passed");
    return 0;
}
