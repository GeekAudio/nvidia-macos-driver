#include "../include/cublas_v2.h"
#include "../include/cuda_runtime_api.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { MATRIX_M = 7, MATRIX_N = 5, MATRIX_K = 9, EXTRA_ROWS = 2, GUARD_ELEMENTS = 16 };

static uint16_t float_to_half(float value)
{
    union { float f; uint32_t u; } bits = { value };
    uint32_t sign = (bits.u >> 16) & 0x8000u;
    uint32_t exponent = (bits.u >> 23) & 0xffu;
    uint32_t mantissa = bits.u & 0x7fffffu;
    int half_exponent = (int)exponent - 127 + 15;

    if (exponent == 0xffu)
        return (uint16_t)(sign | 0x7c00u | (mantissa ? 0x0200u : 0u));
    if (half_exponent >= 31)
        return (uint16_t)(sign | 0x7c00u);
    if (half_exponent <= 0) {
        uint32_t shifted, remainder, halfway;
        if (half_exponent < -10)
            return (uint16_t)sign;
        mantissa |= 0x800000u;
        shifted = mantissa >> (14 - half_exponent);
        remainder = mantissa & ((1u << (14 - half_exponent)) - 1u);
        halfway = 1u << (13 - half_exponent);
        if (remainder > halfway || (remainder == halfway && (shifted & 1u)))
            shifted++;
        return (uint16_t)(sign | shifted);
    }

    uint32_t half_mantissa = mantissa >> 13;
    uint32_t remainder = mantissa & 0x1fffu;
    if (remainder > 0x1000u || (remainder == 0x1000u && (half_mantissa & 1u))) {
        half_mantissa++;
        if (half_mantissa == 0x400u) {
            half_mantissa = 0;
            half_exponent++;
            if (half_exponent >= 31)
                return (uint16_t)(sign | 0x7c00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)half_exponent << 10) | half_mantissa);
}

static float half_to_float(uint16_t value)
{
    uint32_t sign = (uint32_t)(value & 0x8000u) << 16;
    uint32_t exponent = (value >> 10) & 0x1fu;
    uint32_t mantissa = value & 0x03ffu;
    uint32_t bits;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            int unbiased = -14;
            while ((mantissa & 0x0400u) == 0) {
                mantissa <<= 1;
                unbiased--;
            }
            mantissa &= 0x03ffu;
            bits = sign | ((uint32_t)(unbiased + 127) << 23) | (mantissa << 13);
        }
    } else if (exponent == 31) {
        bits = sign | 0x7f800000u | (mantissa << 13);
    } else {
        bits = sign | ((exponent + 112u) << 23) | (mantissa << 13);
    }
    union { uint32_t u; float f; } result = { bits };
    return result.f;
}

static uint16_t float_to_bfloat16(float value)
{
    union { float f; uint32_t u; } bits = { value };
    uint32_t rounding = 0x7fffu + ((bits.u >> 16) & 1u);
    return (uint16_t)((bits.u + rounding) >> 16);
}

static float bfloat16_to_float(uint16_t value)
{
    union { uint32_t u; float f; } result = { (uint32_t)value << 16 };
    return result.f;
}

static size_t element_size(cudaDataType type)
{
    return type == CUDA_R_32F ? sizeof(float) : sizeof(uint16_t);
}

static void store_element(void *array, cudaDataType type, size_t index, float value)
{
    if (type == CUDA_R_32F) {
        ((float *)array)[index] = value;
    } else if (type == CUDA_R_16F) {
        ((uint16_t *)array)[index] = float_to_half(value);
    } else {
        ((uint16_t *)array)[index] = float_to_bfloat16(value);
    }
}

static float load_element(const void *array, cudaDataType type, size_t index)
{
    if (type == CUDA_R_32F)
        return ((const float *)array)[index];
    if (type == CUDA_R_16F)
        return half_to_float(((const uint16_t *)array)[index]);
    return bfloat16_to_float(((const uint16_t *)array)[index]);
}

static uint16_t load_short(const void *array, size_t index)
{
    return ((const uint16_t *)array)[index];
}

static float input_a(int row, int column)
{
    return (float)(((row * 3 + column * 5) % 17) - 8) / 8.0f;
}

static float input_b(int row, int column)
{
    return (float)(((row * 2 + column * 7) % 19) - 9) / 8.0f;
}

static int check_cuda(cudaError_t status, const char *operation)
{
    if (status == cudaSuccess)
        return 1;
    fprintf(stderr, "%s failed: %s (%s)\n", operation,
            cudaGetErrorName(status), cudaGetErrorString(status));
    return 0;
}

static int run_case(cublasHandle_t handle,
                    cudaDataType input_type,
                    cudaDataType output_type,
                    cublasOperation_t transa,
                    cublasOperation_t transb)
{
    const float alpha = 0.73f;
    const float beta = -0.31f;
    int a_rows = transa == CUBLAS_OP_N ? MATRIX_M : MATRIX_K;
    int a_columns = transa == CUBLAS_OP_N ? MATRIX_K : MATRIX_M;
    int b_rows = transb == CUBLAS_OP_N ? MATRIX_K : MATRIX_N;
    int b_columns = transb == CUBLAS_OP_N ? MATRIX_N : MATRIX_K;
    int lda = a_rows + EXTRA_ROWS;
    int ldb = b_rows + EXTRA_ROWS;
    int ldc = MATRIX_M + EXTRA_ROWS;
    size_t a_count = (size_t)lda * (size_t)a_columns + GUARD_ELEMENTS;
    size_t b_count = (size_t)ldb * (size_t)b_columns + GUARD_ELEMENTS;
    size_t c_count = (size_t)ldc * MATRIX_N + GUARD_ELEMENTS;
    size_t a_bytes = a_count * element_size(input_type);
    size_t b_bytes = b_count * element_size(input_type);
    size_t c_bytes = c_count * element_size(output_type);
    void *host_a = malloc(a_bytes);
    void *host_b = malloc(b_bytes);
    void *host_c = malloc(c_bytes);
    void *device_a = NULL;
    void *device_b = NULL;
    void *device_c = NULL;
    int passed = 0;
    const float sentinel = 16.0f;

    if (!host_a || !host_b || !host_c) {
        fprintf(stderr, "host allocation failed\n");
        goto cleanup;
    }
    for (size_t i = 0; i < a_count; i++)
        store_element(host_a, input_type, i, sentinel);
    for (size_t i = 0; i < b_count; i++)
        store_element(host_b, input_type, i, sentinel);
    for (size_t i = 0; i < c_count; i++)
        store_element(host_c, output_type, i, sentinel);

    for (int e = 0; e < MATRIX_K; e++) {
        for (int i = 0; i < MATRIX_M; i++) {
            size_t index = transa == CUBLAS_OP_N
                ? (size_t)e * lda + i : (size_t)i * lda + e;
            store_element(host_a, input_type, index, input_a(i, e));
        }
    }
    for (int j = 0; j < MATRIX_N; j++) {
        for (int e = 0; e < MATRIX_K; e++) {
            size_t index = transb == CUBLAS_OP_N
                ? (size_t)j * ldb + e : (size_t)e * ldb + j;
            store_element(host_b, input_type, index, input_b(e, j));
        }
    }
    for (int j = 0; j < MATRIX_N; j++) {
        for (int i = 0; i < MATRIX_M; i++) {
            float initial = (float)(((i * 5 + j * 3) % 13) - 6) / 16.0f;
            store_element(host_c, output_type, (size_t)j * ldc + i, initial);
        }
    }

    if (!check_cuda(cudaMalloc(&device_a, a_bytes), "cudaMalloc A") ||
        !check_cuda(cudaMalloc(&device_b, b_bytes), "cudaMalloc B") ||
        !check_cuda(cudaMalloc(&device_c, c_bytes), "cudaMalloc C") ||
        !check_cuda(cudaMemcpy(device_a, host_a, a_bytes, cudaMemcpyHostToDevice), "upload A") ||
        !check_cuda(cudaMemcpy(device_b, host_b, b_bytes, cudaMemcpyHostToDevice), "upload B") ||
        !check_cuda(cudaMemcpy(device_c, host_c, c_bytes, cudaMemcpyHostToDevice), "upload C"))
        goto cleanup;

    cublasStatus_t gemm_status = cublasGemmEx(handle, transa, transb,
                                               MATRIX_M, MATRIX_N, MATRIX_K,
                                               &alpha, device_a, input_type, lda,
                                               device_b, input_type, ldb,
                                               &beta, device_c, output_type, ldc,
                                               CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (gemm_status != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cublasGemmEx failed: %s (%s)\n",
                cublasGetStatusName(gemm_status), cublasGetStatusString(gemm_status));
        goto cleanup;
    }
    if (!check_cuda(cudaMemcpy(host_c, device_c, c_bytes, cudaMemcpyDeviceToHost), "download C"))
        goto cleanup;

    for (int j = 0; j < MATRIX_N; j++) {
        for (int i = 0; i < MATRIX_M; i++) {
            float accumulator = 0.0f;
            for (int e = 0; e < MATRIX_K; e++)
                accumulator += input_a(i, e) * input_b(e, j);
            float initial = (float)(((i * 5 + j * 3) % 13) - 6) / 16.0f;
            float expected = alpha * accumulator + beta * initial;
            size_t c_index = (size_t)j * ldc + i;
            float actual = load_element(host_c, output_type, c_index);
            if (output_type == CUDA_R_32F) {
                if (fabsf(actual - expected) > 2.0e-5f) {
                    fprintf(stderr, "result mismatch at (%d,%d): expected %.9g, got %.9g\n",
                            i, j, expected, actual);
                    goto cleanup;
                }
            } else {
                uint16_t expected_bits = output_type == CUDA_R_16F
                    ? float_to_half(expected) : float_to_bfloat16(expected);
                if (load_short(host_c, c_index) != expected_bits) {
                    fprintf(stderr, "16-bit result rounding mismatch at (%d,%d): expected 0x%04x, got 0x%04x\n",
                            i, j, expected_bits, load_short(host_c, c_index));
                    goto cleanup;
                }
            }
        }
    }

    for (size_t index = 0; index < c_count; index++) {
        int is_matrix_element = 0;
        for (int column = 0; column < MATRIX_N; column++) {
            size_t start = (size_t)column * ldc;
            if (index >= start && index < start + MATRIX_M) {
                is_matrix_element = 1;
                break;
            }
        }
        if (!is_matrix_element && load_element(host_c, output_type, index) != sentinel) {
            fprintf(stderr, "C guard changed at element %zu\n", index);
            goto cleanup;
        }
    }

    printf("PASS GemmEx type=%d output=%d trans=%d/%d shape=%dx%dx%d, rounded output and guards\n",
           (int)input_type, (int)output_type, (int)transa, (int)transb,
           MATRIX_M, MATRIX_N, MATRIX_K);
    passed = 1;

cleanup:
    if (device_c && !check_cuda(cudaFree(device_c), "cudaFree C")) passed = 0;
    if (device_b && !check_cuda(cudaFree(device_b), "cudaFree B")) passed = 0;
    if (device_a && !check_cuda(cudaFree(device_a), "cudaFree A")) passed = 0;
    free(host_c);
    free(host_b);
    free(host_a);
    return passed;
}

static int expect_config_status(cublasHandle_t handle,
                                cudaDataType a_type,
                                cudaDataType b_type,
                                cudaDataType c_type,
                                cublasComputeType_t compute_type,
                                cublasGemmAlgo_t algorithm,
                                cublasStatus_t expected)
{
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasStatus_t actual = cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                         1, 1, 1, &alpha,
                                         NULL, a_type, 1, NULL, b_type, 1,
                                         &beta, NULL, c_type, 1,
                                         compute_type, algorithm);
    if (actual == expected)
        return 1;
    fprintf(stderr, "unsupported-config status mismatch: expected %s, got %s\n",
            cublasGetStatusName(expected), cublasGetStatusName(actual));
    return 0;
}

int main(void)
{
    cublasHandle_t handle = NULL;
    const cudaDataType input_types[] = { CUDA_R_32F, CUDA_R_16F, CUDA_R_16BF };
    int device_count = 0;
    int status = EXIT_FAILURE;

    if (!check_cuda(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount"))
        return EXIT_FAILURE;
    if (device_count < 1) {
        fprintf(stderr, "CUDA-compatible device not found\n");
        return EXIT_FAILURE;
    }
    cublasStatus_t create_status = cublasCreate(&handle);
    if (create_status != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cublasCreate failed: %s\n", cublasGetStatusString(create_status));
        return EXIT_FAILURE;
    }

    status = EXIT_SUCCESS;
    if (!expect_config_status(handle, CUDA_R_16F, CUDA_R_16BF, CUDA_R_32F,
                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT,
                              CUBLAS_STATUS_NOT_SUPPORTED) ||
        !expect_config_status(handle, CUDA_R_64F, CUDA_R_64F, CUDA_R_64F,
                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT,
                              CUBLAS_STATUS_NOT_SUPPORTED) ||
        !expect_config_status(handle, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F,
                              CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT,
                              CUBLAS_STATUS_NOT_SUPPORTED) ||
        !expect_config_status(handle, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F,
                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_ALGO0,
                              CUBLAS_STATUS_NOT_SUPPORTED) ||
        !expect_config_status(handle, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F,
                              (cublasComputeType_t)999, CUBLAS_GEMM_DEFAULT,
                              CUBLAS_STATUS_INVALID_VALUE) ||
        !expect_config_status(handle, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F,
                              CUBLAS_COMPUTE_32F, (cublasGemmAlgo_t)42,
                              CUBLAS_STATUS_INVALID_VALUE) ||
        !expect_config_status(handle, (cudaDataType)999, CUDA_R_32F, CUDA_R_32F,
                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT,
                              CUBLAS_STATUS_INVALID_VALUE))
        status = EXIT_FAILURE;

    for (size_t type_index = 0;
         type_index < sizeof(input_types) / sizeof(input_types[0]);
         type_index++) {
        cudaDataType input_type = input_types[type_index];
        cudaDataType outputs[] = {
            CUDA_R_32F,
            input_type
        };
        size_t output_count = input_type == CUDA_R_32F ? 1 : 2;
        for (size_t output_index = 0; output_index < output_count; output_index++) {
            for (int transpose_a = 0; transpose_a <= 1; transpose_a++) {
                for (int transpose_b = 0; transpose_b <= 1; transpose_b++) {
                    cublasOperation_t transa = transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N;
                    cublasOperation_t transb = transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N;
                    if (!run_case(handle, input_type, outputs[output_index], transa, transb))
                        status = EXIT_FAILURE;
                }
            }
        }
    }

    cublasStatus_t destroy_status = cublasDestroy(handle);
    if (destroy_status != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cublasDestroy failed: %s\n", cublasGetStatusString(destroy_status));
        status = EXIT_FAILURE;
    }
    return status;
}
