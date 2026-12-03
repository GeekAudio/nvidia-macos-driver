#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <math.h>
#include <stdbool.h>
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
                    cublasOperation_t transb,
                    bool legacy_sgemm)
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

    const char *routine = legacy_sgemm ? "SgemmEx" : "GemmEx";
    cublasStatus_t gemm_status = legacy_sgemm
        ? cublasSgemmEx(handle, transa, transb, MATRIX_M, MATRIX_N, MATRIX_K,
                        &alpha, device_a, input_type, lda, device_b, input_type, ldb,
                        &beta, device_c, output_type, ldc)
        : cublasGemmEx(handle, transa, transb, MATRIX_M, MATRIX_N, MATRIX_K,
                       &alpha, device_a, input_type, lda, device_b, input_type, ldb,
                       &beta, device_c, output_type, ldc,
                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (gemm_status != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cublas%s failed: %s (%s)\n", routine,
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

    printf("PASS %s type=%d output=%d trans=%d/%d shape=%dx%dx%d, rounded output and guards\n",
           routine, (int)input_type, (int)output_type, (int)transa, (int)transb,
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

enum {
    BATCH_M = 4,
    BATCH_N = 3,
    BATCH_K = 5,
    BATCH_COUNT = 3,
    BATCH_LDA = BATCH_M + 2,
    BATCH_LDB = BATCH_K + 2,
    BATCH_LDC = BATCH_M + 2,
    BATCH_A_GAP = 3,
    BATCH_B_GAP = 4,
    BATCH_C_GAP = 5
};

static size_t batch_matrix_span(int rows, int columns, int leading_dimension)
{
    return (size_t)(columns - 1) * (size_t)leading_dimension + (size_t)rows;
}

static size_t batch_allocation_count(int batches, long long stride, size_t span)
{
    return (size_t)GUARD_ELEMENTS +
           (size_t)(batches - 1) * (size_t)stride + span +
           (size_t)GUARD_ELEMENTS;
}

static cublasStatus_t call_strided_batched(cublasHandle_t handle,
                                           cudaDataType input_type,
                                           const void *device_a,
                                           long long stride_a,
                                           const void *device_b,
                                           long long stride_b,
                                           void *device_c,
                                           long long stride_c,
                                           int batch_count)
{
    const float alpha = 0.83f;
    const float beta = -0.27f;

    if (input_type == CUDA_R_32F) {
        return cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                         BATCH_M, BATCH_N, BATCH_K,
                                         &alpha, (const float *)device_a, BATCH_LDA, stride_a,
                                         (const float *)device_b, BATCH_LDB, stride_b,
                                         &beta, (float *)device_c, BATCH_LDC, stride_c,
                                         batch_count);
    }

    return cublasGemmStridedBatchedEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                      BATCH_M, BATCH_N, BATCH_K,
                                      &alpha, device_a, input_type, BATCH_LDA, stride_a,
                                      device_b, input_type, BATCH_LDB, stride_b,
                                      &beta, device_c, CUDA_R_32F, BATCH_LDC, stride_c,
                                      batch_count, CUBLAS_COMPUTE_32F,
                                      CUBLAS_GEMM_DEFAULT);
}

static void fill_batch_inputs(void *host_a,
                              cudaDataType input_type,
                              size_t a_count,
                              long long stride_a,
                              void *host_b,
                              size_t b_count,
                              long long stride_b,
                              float sentinel)
{
    for (size_t i = 0; i < a_count; i++)
        store_element(host_a, input_type, i, sentinel);
    for (size_t i = 0; i < b_count; i++)
        store_element(host_b, input_type, i, sentinel);

    for (int batch = 0; batch < BATCH_COUNT; batch++) {
        size_t a_base = (size_t)GUARD_ELEMENTS + (size_t)batch * (size_t)stride_a;
        size_t b_base = (size_t)GUARD_ELEMENTS + (size_t)batch * (size_t)stride_b;
        for (int e = 0; e < BATCH_K; e++) {
            for (int i = 0; i < BATCH_M; i++) {
                size_t index = a_base + (size_t)e * BATCH_LDA + (size_t)i;
                if (index < a_count)
                    store_element(host_a, input_type, index,
                                  input_a(i, e) + (float)batch * 0.125f);
            }
        }
        for (int j = 0; j < BATCH_N; j++) {
            for (int e = 0; e < BATCH_K; e++) {
                size_t index = b_base + (size_t)j * BATCH_LDB + (size_t)e;
                if (index < b_count)
                    store_element(host_b, input_type, index,
                                  input_b(e, j) - (float)batch * 0.09375f);
            }
        }
    }
}

static void fill_batch_output(float *host_c,
                              size_t c_count,
                              long long stride_c,
                              float sentinel)
{
    for (size_t i = 0; i < c_count; i++)
        host_c[i] = sentinel;
    for (int batch = 0; batch < BATCH_COUNT; batch++) {
        size_t c_base = (size_t)GUARD_ELEMENTS + (size_t)batch * (size_t)stride_c;
        for (int j = 0; j < BATCH_N; j++) {
            for (int i = 0; i < BATCH_M; i++) {
                size_t index = c_base + (size_t)j * BATCH_LDC + (size_t)i;
                if (index < c_count)
                    host_c[index] = (float)(((i * 5 + j * 3 + batch * 7) % 17) - 8) / 16.0f;
            }
        }
    }
}

static int is_batch_c_matrix_element(size_t index, long long stride_c)
{
    for (int batch = 0; batch < BATCH_COUNT; batch++) {
        size_t base = (size_t)GUARD_ELEMENTS + (size_t)batch * (size_t)stride_c;
        for (int column = 0; column < BATCH_N; column++) {
            size_t start = base + (size_t)column * BATCH_LDC;
            if (index >= start && index < start + BATCH_M)
                return 1;
        }
    }
    return 0;
}

static int run_strided_batch_case(cublasHandle_t handle, cudaDataType input_type)
{
    const float alpha = 0.83f;
    const float beta = -0.27f;
    const float sentinel = 16.0f;
    const size_t a_span = batch_matrix_span(BATCH_M, BATCH_K, BATCH_LDA);
    const size_t b_span = batch_matrix_span(BATCH_K, BATCH_N, BATCH_LDB);
    const size_t c_span = batch_matrix_span(BATCH_M, BATCH_N, BATCH_LDC);
    const long long stride_a = (long long)(a_span + BATCH_A_GAP);
    const long long stride_b = (long long)(b_span + BATCH_B_GAP);
    const long long stride_c = (long long)(c_span + BATCH_C_GAP);
    const size_t a_count = batch_allocation_count(BATCH_COUNT, stride_a, a_span);
    const size_t b_count = batch_allocation_count(BATCH_COUNT, stride_b, b_span);
    const size_t c_count = batch_allocation_count(BATCH_COUNT, stride_c, c_span);
    const size_t a_bytes = a_count * element_size(input_type);
    const size_t b_bytes = b_count * element_size(input_type);
    const size_t c_bytes = c_count * sizeof(float);
    void *host_a = malloc(a_bytes);
    void *host_b = malloc(b_bytes);
    void *before_a = malloc(a_bytes);
    void *before_b = malloc(b_bytes);
    float *host_c = malloc(c_bytes);
    float *before_c = malloc(c_bytes);
    void *device_a = NULL;
    void *device_b = NULL;
    void *device_c = NULL;
    int passed = 0;

    if (!host_a || !host_b || !before_a || !before_b || !host_c || !before_c) {
        fprintf(stderr, "strided-batched host allocation failed\n");
        goto cleanup;
    }
    fill_batch_inputs(host_a, input_type, a_count, stride_a,
                      host_b, b_count, stride_b, sentinel);
    fill_batch_output(host_c, c_count, stride_c, sentinel);
    memcpy(before_a, host_a, a_bytes);
    memcpy(before_b, host_b, b_bytes);
    memcpy(before_c, host_c, c_bytes);

    if (!check_cuda(cudaMalloc(&device_a, a_bytes), "cudaMalloc batched A") ||
        !check_cuda(cudaMalloc(&device_b, b_bytes), "cudaMalloc batched B") ||
        !check_cuda(cudaMalloc(&device_c, c_bytes), "cudaMalloc batched C") ||
        !check_cuda(cudaMemcpy(device_a, host_a, a_bytes, cudaMemcpyHostToDevice), "upload batched A") ||
        !check_cuda(cudaMemcpy(device_b, host_b, b_bytes, cudaMemcpyHostToDevice), "upload batched B") ||
        !check_cuda(cudaMemcpy(device_c, host_c, c_bytes, cudaMemcpyHostToDevice), "upload batched C"))
        goto cleanup;

    void *batched_a = (uint8_t *)device_a + (size_t)GUARD_ELEMENTS * element_size(input_type);
    void *batched_b = (uint8_t *)device_b + (size_t)GUARD_ELEMENTS * element_size(input_type);
    void *batched_c = (uint8_t *)device_c + (size_t)GUARD_ELEMENTS * sizeof(float);
    cublasStatus_t gemm_status = call_strided_batched(handle, input_type,
                                                       batched_a, stride_a,
                                                       batched_b, stride_b,
                                                       batched_c, stride_c,
                                                       BATCH_COUNT);
    if (gemm_status != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "strided-batched GEMM type=%d failed: %s (%s)\n",
                (int)input_type, cublasGetStatusName(gemm_status),
                cublasGetStatusString(gemm_status));
        goto cleanup;
    }
    if (!check_cuda(cudaMemcpy(host_a, device_a, a_bytes, cudaMemcpyDeviceToHost), "download batched A") ||
        !check_cuda(cudaMemcpy(host_b, device_b, b_bytes, cudaMemcpyDeviceToHost), "download batched B") ||
        !check_cuda(cudaMemcpy(host_c, device_c, c_bytes, cudaMemcpyDeviceToHost), "download batched C"))
        goto cleanup;
    if (memcmp(host_a, before_a, a_bytes) != 0 || memcmp(host_b, before_b, b_bytes) != 0) {
        fprintf(stderr, "strided-batched GEMM modified an input matrix or its gaps\n");
        goto cleanup;
    }

    for (int batch = 0; batch < BATCH_COUNT; batch++) {
        size_t a_base = (size_t)GUARD_ELEMENTS + (size_t)batch * (size_t)stride_a;
        size_t b_base = (size_t)GUARD_ELEMENTS + (size_t)batch * (size_t)stride_b;
        size_t c_base = (size_t)GUARD_ELEMENTS + (size_t)batch * (size_t)stride_c;
        for (int j = 0; j < BATCH_N; j++) {
            for (int i = 0; i < BATCH_M; i++) {
                float accumulator = 0.0f;
                for (int e = 0; e < BATCH_K; e++) {
                    float a_value = load_element(host_a, input_type,
                                                 a_base + (size_t)e * BATCH_LDA + (size_t)i);
                    float b_value = load_element(host_b, input_type,
                                                 b_base + (size_t)j * BATCH_LDB + (size_t)e);
                    accumulator += a_value * b_value;
                }
                size_t c_index = c_base + (size_t)j * BATCH_LDC + (size_t)i;
                float expected = alpha * accumulator + beta * before_c[c_index];
                if (fabsf(host_c[c_index] - expected) > 5.0e-5f) {
                    fprintf(stderr,
                            "strided-batched result mismatch type=%d batch=%d (%d,%d): expected %.9g, got %.9g\n",
                            (int)input_type, batch, i, j, expected, host_c[c_index]);
                    goto cleanup;
                }
            }
        }
    }
    for (size_t index = 0; index < c_count; index++) {
        if (!is_batch_c_matrix_element(index, stride_c) && host_c[index] != sentinel) {
            fprintf(stderr, "strided-batched C gap/guard changed at element %zu\n", index);
            goto cleanup;
        }
    }

    printf("PASS strided-batched %s type=%d shape=%dx%dx%d batches=%d with gaps/guards\n",
           input_type == CUDA_R_32F ? "Sgemm" : "GemmEx",
           (int)input_type, BATCH_M, BATCH_N, BATCH_K, BATCH_COUNT);
    passed = 1;

cleanup:
    if (device_c && !check_cuda(cudaFree(device_c), "cudaFree batched C")) passed = 0;
    if (device_b && !check_cuda(cudaFree(device_b), "cudaFree batched B")) passed = 0;
    if (device_a && !check_cuda(cudaFree(device_a), "cudaFree batched A")) passed = 0;
    free(before_c);
    free(host_c);
    free(before_b);
    free(before_a);
    free(host_b);
    free(host_a);
    return passed;
}

static int run_last_batch_span_error(cublasHandle_t handle,
                                     cudaDataType input_type,
                                     int truncated_array)
{
    const float sentinel = 16.0f;
    const size_t a_span = batch_matrix_span(BATCH_M, BATCH_K, BATCH_LDA);
    const size_t b_span = batch_matrix_span(BATCH_K, BATCH_N, BATCH_LDB);
    const size_t c_span = batch_matrix_span(BATCH_M, BATCH_N, BATCH_LDC);
    const long long stride_a = (long long)(a_span + BATCH_A_GAP);
    const long long stride_b = (long long)(b_span + BATCH_B_GAP);
    const long long stride_c = (long long)(c_span + BATCH_C_GAP);
    size_t counts[3] = {
        batch_allocation_count(BATCH_COUNT, stride_a, a_span),
        batch_allocation_count(BATCH_COUNT, stride_b, b_span),
        batch_allocation_count(BATCH_COUNT, stride_c, c_span)
    };
    size_t element_sizes[3] = {
        element_size(input_type), element_size(input_type), sizeof(float)
    };
    long long strides[3] = { stride_a, stride_b, stride_c };
    void *host[3] = { NULL, NULL, NULL };
    void *before_c = NULL;
    void *device[3] = { NULL, NULL, NULL };
    int passed = 0;

    if (truncated_array < 0 || truncated_array > 2)
        return 0;
    /* Drop the trailing guard and one element from the required final span. */
    counts[truncated_array] -= (size_t)GUARD_ELEMENTS + 1;
    for (int i = 0; i < 3; i++) {
        host[i] = malloc(counts[i] * element_sizes[i]);
        if (!host[i]) {
            fprintf(stderr, "last-batch span host allocation failed\n");
            goto cleanup;
        }
    }
    fill_batch_inputs(host[0], input_type, counts[0], stride_a,
                      host[1], counts[1], stride_b, sentinel);
    fill_batch_output(host[2], counts[2], stride_c, sentinel);
    before_c = malloc(counts[2] * element_sizes[2]);
    if (!before_c) {
        fprintf(stderr, "last-batch C snapshot allocation failed\n");
        goto cleanup;
    }
    memcpy(before_c, host[2], counts[2] * element_sizes[2]);

    for (int i = 0; i < 3; i++) {
        size_t bytes = counts[i] * element_sizes[i];
        if (!check_cuda(cudaMalloc(&device[i], bytes), "cudaMalloc last-batch boundary") ||
            !check_cuda(cudaMemcpy(device[i], host[i], bytes, cudaMemcpyHostToDevice),
                        "upload last-batch boundary"))
            goto cleanup;
    }

    void *batched_a = (uint8_t *)device[0] + (size_t)GUARD_ELEMENTS * element_sizes[0];
    void *batched_b = (uint8_t *)device[1] + (size_t)GUARD_ELEMENTS * element_sizes[1];
    void *batched_c = (uint8_t *)device[2] + (size_t)GUARD_ELEMENTS * element_sizes[2];
    cublasStatus_t actual = call_strided_batched(handle, input_type,
                                                  batched_a, strides[0],
                                                  batched_b, strides[1],
                                                  batched_c, strides[2],
                                                  BATCH_COUNT);
    if (actual != CUBLAS_STATUS_INVALID_VALUE) {
        fprintf(stderr, "last-batch %c span status mismatch: expected INVALID_VALUE, got %s\n",
                "ABC"[truncated_array], cublasGetStatusName(actual));
    }
    if (!check_cuda(cudaMemcpy(host[2], device[2], counts[2] * element_sizes[2],
                               cudaMemcpyDeviceToHost), "download last-batch C"))
        goto cleanup;
    if (memcmp(host[2], before_c, counts[2] * element_sizes[2]) != 0) {
        fprintf(stderr, "last-batch %c span error partially modified C\n", "ABC"[truncated_array]);
        goto cleanup;
    }
    if (actual != CUBLAS_STATUS_INVALID_VALUE)
        goto cleanup;
    printf("PASS strided-batched last-batch %c span rejected without C writes (type=%d)\n",
           "ABC"[truncated_array], (int)input_type);
    passed = 1;

cleanup:
    for (int i = 0; i < 3; i++) {
        if (device[i] && !check_cuda(cudaFree(device[i]), "cudaFree last-batch boundary"))
            passed = 0;
        free(host[i]);
    }
    free(before_c);
    return passed;
}

static int run_batched_status_no_write(cublasHandle_t handle,
                                       const char *name,
                                       cudaDataType input_type,
                                       long long stride_a,
                                       long long stride_b,
                                       long long stride_c,
                                       int batch_count,
                                       cublasStatus_t expected_status)
{
    const float sentinel = 16.0f;
    const size_t a_span = batch_matrix_span(BATCH_M, BATCH_K, BATCH_LDA);
    const size_t b_span = batch_matrix_span(BATCH_K, BATCH_N, BATCH_LDB);
    const size_t c_span = batch_matrix_span(BATCH_M, BATCH_N, BATCH_LDC);
    const long long allocation_stride_a = (long long)(a_span + BATCH_A_GAP);
    const long long allocation_stride_b = (long long)(b_span + BATCH_B_GAP);
    const long long allocation_stride_c = (long long)(c_span + BATCH_C_GAP);
    const size_t a_count = batch_allocation_count(BATCH_COUNT, allocation_stride_a, a_span);
    const size_t b_count = batch_allocation_count(BATCH_COUNT, allocation_stride_b, b_span);
    const size_t c_count = batch_allocation_count(BATCH_COUNT, allocation_stride_c, c_span);
    const size_t a_bytes = a_count * element_size(input_type);
    const size_t b_bytes = b_count * element_size(input_type);
    const size_t c_bytes = c_count * sizeof(float);
    void *host_a = malloc(a_bytes);
    void *host_b = malloc(b_bytes);
    float *host_c = malloc(c_bytes);
    float *before_c = malloc(c_bytes);
    void *device_a = NULL;
    void *device_b = NULL;
    void *device_c = NULL;
    int passed = 0;

    if (!host_a || !host_b || !host_c || !before_c) {
        fprintf(stderr, "%s host allocation failed\n", name);
        goto cleanup;
    }
    fill_batch_inputs(host_a, input_type, a_count, allocation_stride_a,
                      host_b, b_count, allocation_stride_b, sentinel);
    fill_batch_output(host_c, c_count, allocation_stride_c, sentinel);
    memcpy(before_c, host_c, c_bytes);
    if (!check_cuda(cudaMalloc(&device_a, a_bytes), "cudaMalloc batched edge A") ||
        !check_cuda(cudaMalloc(&device_b, b_bytes), "cudaMalloc batched edge B") ||
        !check_cuda(cudaMalloc(&device_c, c_bytes), "cudaMalloc batched edge C") ||
        !check_cuda(cudaMemcpy(device_a, host_a, a_bytes, cudaMemcpyHostToDevice), "upload batched edge A") ||
        !check_cuda(cudaMemcpy(device_b, host_b, b_bytes, cudaMemcpyHostToDevice), "upload batched edge B") ||
        !check_cuda(cudaMemcpy(device_c, host_c, c_bytes, cudaMemcpyHostToDevice), "upload batched edge C"))
        goto cleanup;

    void *batched_a = (uint8_t *)device_a + (size_t)GUARD_ELEMENTS * element_size(input_type);
    void *batched_b = (uint8_t *)device_b + (size_t)GUARD_ELEMENTS * element_size(input_type);
    void *batched_c = (uint8_t *)device_c + (size_t)GUARD_ELEMENTS * sizeof(float);
    cublasStatus_t actual = call_strided_batched(handle, input_type,
                                                  batched_a, stride_a,
                                                  batched_b, stride_b,
                                                  batched_c, stride_c,
                                                  batch_count);
    if (actual != expected_status) {
        fprintf(stderr, "%s status mismatch: expected %s, got %s\n",
                name, cublasGetStatusName(expected_status), cublasGetStatusName(actual));
        goto cleanup;
    }
    if (!check_cuda(cudaMemcpy(host_c, device_c, c_bytes, cudaMemcpyDeviceToHost),
                    "download batched edge C"))
        goto cleanup;
    if (memcmp(host_c, before_c, c_bytes) != 0) {
        fprintf(stderr, "%s changed C unexpectedly\n", name);
        goto cleanup;
    }
    printf("PASS strided-batched %s returns %s with C unchanged\n",
           name, cublasGetStatusName(actual));
    passed = 1;

cleanup:
    if (device_c && !check_cuda(cudaFree(device_c), "cudaFree batched edge C")) passed = 0;
    if (device_b && !check_cuda(cudaFree(device_b), "cudaFree batched edge B")) passed = 0;
    if (device_a && !check_cuda(cudaFree(device_a), "cudaFree batched edge A")) passed = 0;
    free(before_c);
    free(host_c);
    free(host_b);
    free(host_a);
    return passed;
}

static int run_interleaved_output_batches(cublasHandle_t handle,
                                          int batch_count,
                                          cublasStatus_t expected_status)
{
    enum { m = 4, n = 2, k = 1, lda = 4, ldb = 1, ldc = 9 };
    const long long stride_a = 4;
    const long long stride_b = 2;
    const long long stride_c = 4;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const float sentinel = -1234.0f;
    const size_t a_span = (size_t)m;
    const size_t b_span = (size_t)n;
    const size_t c_span = (size_t)(n - 1) * ldc + m;
    const size_t guard = 8;
    const size_t a_count = (size_t)(batch_count - 1) * (size_t)stride_a + a_span + guard * 2;
    const size_t b_count = (size_t)(batch_count - 1) * (size_t)stride_b + b_span + guard * 2;
    const size_t c_count = (size_t)(batch_count - 1) * (size_t)stride_c + c_span + guard * 2;
    float *host_a = malloc(a_count * sizeof(float));
    float *host_b = malloc(b_count * sizeof(float));
    float *host_c = malloc(c_count * sizeof(float));
    float *before_c = malloc(c_count * sizeof(float));
    void *device_a = NULL;
    void *device_b = NULL;
    void *device_c = NULL;
    int passed = 0;

    if (!host_a || !host_b || !host_c || !before_c) {
        fprintf(stderr, "interleaved-output host allocation failed\n");
        goto cleanup;
    }
    for (size_t index = 0; index < a_count; index++)
        host_a[index] = sentinel;
    for (size_t index = 0; index < b_count; index++)
        host_b[index] = sentinel;
    for (size_t index = 0; index < c_count; index++)
        host_c[index] = sentinel;

    for (int batch = 0; batch < batch_count; batch++) {
        size_t a_base = guard + (size_t)batch * (size_t)stride_a;
        size_t b_base = guard + (size_t)batch * (size_t)stride_b;
        for (int row = 0; row < m; row++)
            host_a[a_base + (size_t)row] = (float)(row + batch + 1);
        host_b[b_base] = (float)(batch + 1);
        host_b[b_base + 1] = 2.0f;
    }
    memcpy(before_c, host_c, c_count * sizeof(float));

    if (!check_cuda(cudaMalloc(&device_a, a_count * sizeof(float)), "cudaMalloc interleaved A") ||
        !check_cuda(cudaMalloc(&device_b, b_count * sizeof(float)), "cudaMalloc interleaved B") ||
        !check_cuda(cudaMalloc(&device_c, c_count * sizeof(float)), "cudaMalloc interleaved C") ||
        !check_cuda(cudaMemcpy(device_a, host_a, a_count * sizeof(float), cudaMemcpyHostToDevice),
                    "upload interleaved A") ||
        !check_cuda(cudaMemcpy(device_b, host_b, b_count * sizeof(float), cudaMemcpyHostToDevice),
                    "upload interleaved B") ||
        !check_cuda(cudaMemcpy(device_c, host_c, c_count * sizeof(float), cudaMemcpyHostToDevice),
                    "upload interleaved C"))
        goto cleanup;

    void *batched_a = (float *)device_a + guard;
    void *batched_b = (float *)device_b + guard;
    void *batched_c = (float *)device_c + guard;
    cublasStatus_t actual = cublasSgemmStridedBatched(
        handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k,
        &alpha, batched_a, lda, stride_a,
        batched_b, ldb, stride_b,
        &beta, batched_c, ldc, stride_c, batch_count);
    if (actual != expected_status) {
        fprintf(stderr, "interleaved C batchCount=%d expected %s, got %s\n",
                batch_count, cublasGetStatusName(expected_status),
                cublasGetStatusName(actual));
        goto cleanup;
    }
    if (!check_cuda(cudaMemcpy(host_c, device_c, c_count * sizeof(float), cudaMemcpyDeviceToHost),
                    "download interleaved C"))
        goto cleanup;

    if (expected_status == CUBLAS_STATUS_SUCCESS) {
        for (int batch = 0; batch < batch_count; batch++) {
            size_t a_base = guard + (size_t)batch * (size_t)stride_a;
            size_t b_base = guard + (size_t)batch * (size_t)stride_b;
            size_t c_base = guard + (size_t)batch * (size_t)stride_c;
            for (int column = 0; column < n; column++) {
                for (int row = 0; row < m; row++) {
                    size_t output = c_base + (size_t)column * ldc + (size_t)row;
                    float expected = host_a[a_base + (size_t)row] *
                                     host_b[b_base + (size_t)column];
                    if (host_c[output] != expected) {
                        fprintf(stderr, "interleaved C mismatch batch=%d (%d,%d): expected %.9g, got %.9g\n",
                                batch, row, column, expected, host_c[output]);
                        goto cleanup;
                    }
                }
            }
        }
        for (size_t index = 0; index < c_count; index++) {
            int is_output = 0;
            for (int batch = 0; batch < batch_count; batch++) {
                size_t base = guard + (size_t)batch * (size_t)stride_c;
                for (int column = 0; column < n; column++) {
                    size_t start = base + (size_t)column * ldc;
                    if (index >= start && index < start + (size_t)m) {
                        is_output = 1;
                        break;
                    }
                }
                if (is_output)
                    break;
            }
            if (!is_output && host_c[index] != sentinel) {
                fprintf(stderr, "interleaved C gap/guard changed at element %zu\n", index);
                goto cleanup;
            }
        }
        printf("PASS interleaved C stride=%lld, batchCount=%d has disjoint outputs\n",
               stride_c, batch_count);
    } else {
        if (memcmp(host_c, before_c, c_count * sizeof(float)) != 0) {
            fprintf(stderr, "non-neighbor C collision wrote output before rejection\n");
            goto cleanup;
        }
        printf("PASS interleaved C non-neighbor collision rejected before writes (batchCount=%d)\n",
               batch_count);
    }
    passed = 1;

cleanup:
    if (device_c && !check_cuda(cudaFree(device_c), "cudaFree interleaved C")) passed = 0;
    if (device_b && !check_cuda(cudaFree(device_b), "cudaFree interleaved B")) passed = 0;
    if (device_a && !check_cuda(cudaFree(device_a), "cudaFree interleaved A")) passed = 0;
    free(before_c);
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
                    if (!run_case(handle, input_type, outputs[output_index], transa, transb, false) ||
                        !run_case(handle, input_type, outputs[output_index], transa, transb, true))
                        status = EXIT_FAILURE;
                }
            }
        }
    }

    const size_t batched_a_span = batch_matrix_span(BATCH_M, BATCH_K, BATCH_LDA);
    const size_t batched_b_span = batch_matrix_span(BATCH_K, BATCH_N, BATCH_LDB);
    const size_t batched_c_span = batch_matrix_span(BATCH_M, BATCH_N, BATCH_LDC);
    const long long batched_stride_a = (long long)(batched_a_span + BATCH_A_GAP);
    const long long batched_stride_b = (long long)(batched_b_span + BATCH_B_GAP);
    const long long batched_stride_c = (long long)(batched_c_span + BATCH_C_GAP);

    for (size_t type_index = 0;
         type_index < sizeof(input_types) / sizeof(input_types[0]);
         type_index++) {
        cudaDataType input_type = input_types[type_index];
        if (!run_strided_batch_case(handle, input_type))
            status = EXIT_FAILURE;
        for (int truncated_array = 0; truncated_array < 3; truncated_array++) {
            if (!run_last_batch_span_error(handle, input_type, truncated_array))
                status = EXIT_FAILURE;
        }
        if (!run_batched_status_no_write(handle, "zero batch no-op", input_type,
                                         batched_stride_a, batched_stride_b,
                                         batched_stride_c, 0, CUBLAS_STATUS_SUCCESS))
            status = EXIT_FAILURE;
    }

    /* CUDA 12.9 documents nonzero batch offsets. Zero stride, including an
     * attempted A/B broadcast, must be rejected before any output is written. */
    if (!run_batched_status_no_write(handle, "zero A stride", CUDA_R_32F,
                                     0, batched_stride_b, batched_stride_c,
                                     BATCH_COUNT, CUBLAS_STATUS_INVALID_VALUE))
        status = EXIT_FAILURE;
    if (!run_batched_status_no_write(handle, "zero B stride", CUDA_R_32F,
                                     batched_stride_a, 0, batched_stride_c,
                                     BATCH_COUNT, CUBLAS_STATUS_INVALID_VALUE))
        status = EXIT_FAILURE;
    if (!run_batched_status_no_write(handle, "zero C stride", CUDA_R_32F,
                                     batched_stride_a, batched_stride_b, 0,
                                     BATCH_COUNT, CUBLAS_STATUS_INVALID_VALUE))
        status = EXIT_FAILURE;
    if (!run_batched_status_no_write(handle, "overlapping C batches", CUDA_R_32F,
                                     batched_stride_a, batched_stride_b,
                                     (long long)batched_c_span - 1,
                                     BATCH_COUNT, CUBLAS_STATUS_INVALID_VALUE))
        status = EXIT_FAILURE;
    if (!run_batched_status_no_write(handle, "negative batch count", CUDA_R_32F,
                                     batched_stride_a, batched_stride_b, batched_stride_c,
                                     -1, CUBLAS_STATUS_INVALID_VALUE))
        status = EXIT_FAILURE;
    if (!run_interleaved_output_batches(handle, 2, CUBLAS_STATUS_SUCCESS))
        status = EXIT_FAILURE;
    if (!run_interleaved_output_batches(handle, 3, CUBLAS_STATUS_INVALID_VALUE))
        status = EXIT_FAILURE;

    cublasStatus_t destroy_status = cublasDestroy(handle);
    if (destroy_status != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cublasDestroy failed: %s\n", cublasGetStatusString(destroy_status));
        status = EXIT_FAILURE;
    }
    return status;
}
