#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { kBatchCount = 3, kM = 3, kN = 2, kK = 4, kCld = 5 };
static const float kGuard = -97.25f;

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
        if (half_exponent < -10)
            return (uint16_t)sign;
        mantissa |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - half_exponent);
        uint32_t rounded = mantissa >> shift;
        uint32_t remainder = mantissa & ((1u << shift) - 1u);
        uint32_t halfway = 1u << (shift - 1u);
        if (remainder > halfway || (remainder == halfway && (rounded & 1u)))
            rounded++;
        return (uint16_t)(sign | rounded);
    }

    uint32_t half_mantissa = mantissa >> 13;
    uint32_t remainder = mantissa & 0x1fffu;
    if (remainder > 0x1000u ||
        (remainder == 0x1000u && (half_mantissa & 1u))) {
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
            bits = sign | ((uint32_t)(unbiased + 127) << 23) |
                   (mantissa << 13);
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

static void store_input(void *buffer, cudaDataType type, size_t index, float value)
{
    if (type == CUDA_R_32F)
        ((float *)buffer)[index] = value;
    else if (type == CUDA_R_16F)
        ((uint16_t *)buffer)[index] = float_to_half(value);
    else
        ((uint16_t *)buffer)[index] = float_to_bfloat16(value);
}

static float load_input(const void *buffer, cudaDataType type, size_t index)
{
    if (type == CUDA_R_32F)
        return ((const float *)buffer)[index];
    if (type == CUDA_R_16F)
        return half_to_float(((const uint16_t *)buffer)[index]);
    return bfloat16_to_float(((const uint16_t *)buffer)[index]);
}

static int check_cuda(cudaError_t status, const char *operation)
{
    if (status == cudaSuccess)
        return 1;
    fprintf(stderr, "%s failed: %s (%s)\n", operation,
            cudaGetErrorName(status), cudaGetErrorString(status));
    return 0;
}

static int check_blas(cublasStatus_t status, const char *operation)
{
    if (status == CUBLAS_STATUS_SUCCESS)
        return 1;
    fprintf(stderr, "%s failed: %s (%s)\n", operation,
            cublasGetStatusName(status), cublasGetStatusString(status));
    return 0;
}

#define CUDA_TRY(expression) do { \
    if (!check_cuda((expression), #expression)) \
        goto cleanup; \
} while (0)
#define BLAS_TRY(expression) do { \
    if (!check_blas((expression), #expression)) \
        goto cleanup; \
} while (0)

static float matrix_value(int batch, int row, int column, int salt)
{
    int value = (batch * 13 + row * 7 + column * 5 + salt * 3) % 19 - 9;
    return (float)value * 0.09375f;
}

static size_t aligned_stride_elements(size_t matrix_elements, size_t bytes_per_element)
{
    size_t bytes = matrix_elements * bytes_per_element;
    size_t aligned_bytes = (bytes + 15u) & ~(size_t)15u;
    return aligned_bytes / bytes_per_element;
}

static int run_case(cublasHandle_t handle,
                    cudaStream_t producer,
                    cudaStream_t compute,
                    cudaDataType input_type,
                    cublasOperation_t transa,
                    cublasOperation_t transb,
                    int typed_api)
{
    const int a_rows = transa == CUBLAS_OP_N ? kM : kK;
    const int a_columns = transa == CUBLAS_OP_N ? kK : kM;
    const int b_rows = transb == CUBLAS_OP_N ? kK : kN;
    const int b_columns = transb == CUBLAS_OP_N ? kN : kK;
    const int lda = a_rows + 2;
    const int ldb = b_rows + 2;
    const size_t input_bytes = element_size(input_type);
    const size_t a_stride = aligned_stride_elements((size_t)lda * a_columns,
                                                    input_bytes);
    const size_t b_stride = aligned_stride_elements((size_t)ldb * b_columns,
                                                    input_bytes);
    const size_t c_stride = aligned_stride_elements((size_t)kCld * kN,
                                                    sizeof(float));
    const size_t a_total_bytes = kBatchCount * a_stride * input_bytes;
    const size_t b_total_bytes = kBatchCount * b_stride * input_bytes;
    const size_t c_total_bytes = kBatchCount * c_stride * sizeof(float);
    const size_t array_bytes = kBatchCount * sizeof(CUdeviceptr);
    const int a_order[kBatchCount] = { 2, 0, 1 };
    const int b_order[kBatchCount] = { 1, 2, 0 };
    const int c_order[kBatchCount] = { 0, 1, 2 };
    const float alpha = 0.75f;
    const float beta = -0.25f;
    const float tolerance = input_type == CUDA_R_16BF ? 3.0e-3f
                          : input_type == CUDA_R_16F ? 3.0e-4f
                          : 2.0e-5f;
    void *host_a = NULL, *host_b = NULL;
    float *host_c = NULL, *host_result = NULL;
    const void **host_a_array = NULL, **host_b_array = NULL;
    void **host_c_array = NULL;
    void *device_a = NULL, *device_b = NULL, *device_c = NULL;
    const void **device_a_array = NULL, **device_b_array = NULL;
    void **device_c_array = NULL;
    cudaEvent_t arrays_ready = NULL, done = NULL;
    float expected[kBatchCount * 12];
    int passed = 0;

    memset(expected, 0, sizeof(expected));
    if (!check_cuda(cudaMallocHost(&host_a, a_total_bytes), "pin A host data") ||
        !check_cuda(cudaMallocHost(&host_b, b_total_bytes), "pin B host data") ||
        !check_cuda(cudaMallocHost((void **)&host_c_array, array_bytes),
                    "pin C pointer array") ||
        !check_cuda(cudaMallocHost((void **)&host_a_array, array_bytes),
                    "pin A pointer array") ||
        !check_cuda(cudaMallocHost((void **)&host_b_array, array_bytes),
                    "pin B pointer array") ||
        !check_cuda(cudaMallocHost((void **)&host_c, c_total_bytes), "pin C host data") ||
        !check_cuda(cudaMallocHost((void **)&host_result, c_total_bytes),
                    "pin result host data"))
        goto cleanup;

    for (int batch = 0; batch < kBatchCount; ++batch) {
        for (size_t index = 0; index < a_stride; ++index)
            store_input(host_a, input_type, (size_t)batch * a_stride + index,
                        matrix_value(batch, (int)index, 0, 1));
        for (size_t index = 0; index < b_stride; ++index)
            store_input(host_b, input_type, (size_t)batch * b_stride + index,
                        matrix_value(batch, (int)index, 1, 2));
        for (int column = 0; column < a_columns; ++column)
            for (int row = 0; row < a_rows; ++row)
                store_input(host_a, input_type,
                            (size_t)batch * a_stride + row + (size_t)column * lda,
                            matrix_value(batch, row, column, 1));
        for (int column = 0; column < b_columns; ++column)
            for (int row = 0; row < b_rows; ++row)
                store_input(host_b, input_type,
                            (size_t)batch * b_stride + row + (size_t)column * ldb,
                            matrix_value(batch, row, column, 2));
        for (size_t index = 0; index < c_stride; ++index)
            host_c[(size_t)batch * c_stride + index] = kGuard;
        for (int column = 0; column < kN; ++column)
            for (int row = 0; row < kM; ++row)
                host_c[(size_t)batch * c_stride + row + (size_t)column * kCld] =
                    matrix_value(batch, row, column, 3);
    }

    if (!check_cuda(cudaMalloc(&device_a, a_total_bytes), "allocate A") ||
        !check_cuda(cudaMalloc(&device_b, b_total_bytes), "allocate B") ||
        !check_cuda(cudaMalloc(&device_c, c_total_bytes), "allocate C") ||
        !check_cuda(cudaMalloc((void **)&device_a_array, array_bytes),
                    "allocate A pointer array") ||
        !check_cuda(cudaMalloc((void **)&device_b_array, array_bytes),
                    "allocate B pointer array") ||
        !check_cuda(cudaMalloc((void **)&device_c_array, array_bytes),
                    "allocate C pointer array"))
        goto cleanup;

    for (int batch = 0; batch < kBatchCount; ++batch) {
        host_a_array[batch] = (const char *)device_a +
                              (size_t)a_order[batch] * a_stride * input_bytes;
        host_b_array[batch] = (const char *)device_b +
                              (size_t)b_order[batch] * b_stride * input_bytes;
        host_c_array[batch] = (char *)device_c +
                              (size_t)c_order[batch] * c_stride * sizeof(float);
    }

    for (int batch = 0; batch < kBatchCount; ++batch) {
        const size_t a_offset = (size_t)a_order[batch] * a_stride;
        const size_t b_offset = (size_t)b_order[batch] * b_stride;
        const size_t c_offset = (size_t)c_order[batch] * c_stride;
        for (int column = 0; column < kN; ++column) {
            for (int row = 0; row < kM; ++row) {
                float sum = 0.0f;
                for (int inner = 0; inner < kK; ++inner) {
                    const size_t a_index = transa == CUBLAS_OP_N
                        ? (size_t)row + (size_t)inner * lda
                        : (size_t)inner + (size_t)row * lda;
                    const size_t b_index = transb == CUBLAS_OP_N
                        ? (size_t)inner + (size_t)column * ldb
                        : (size_t)column + (size_t)inner * ldb;
                    sum = fmaf(load_input(host_a, input_type, a_offset + a_index),
                               load_input(host_b, input_type, b_offset + b_index),
                               sum);
                }
                const size_t c_index = c_offset + (size_t)row +
                                       (size_t)column * kCld;
                expected[c_index] = fmaf(beta, host_c[c_index], alpha * sum);
            }
        }
    }

    CUDA_TRY(cudaEventCreateWithFlags(&arrays_ready, cudaEventDisableTiming));
    CUDA_TRY(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    CUDA_TRY(cudaMemcpyAsync(device_a, host_a, a_total_bytes,
                             cudaMemcpyHostToDevice, producer));
    CUDA_TRY(cudaMemcpyAsync(device_b, host_b, b_total_bytes,
                             cudaMemcpyHostToDevice, producer));
    CUDA_TRY(cudaMemcpyAsync(device_c, host_c, c_total_bytes,
                             cudaMemcpyHostToDevice, producer));
    CUDA_TRY(cudaMemcpyAsync(device_a_array, host_a_array, array_bytes,
                             cudaMemcpyHostToDevice, producer));
    CUDA_TRY(cudaMemcpyAsync(device_b_array, host_b_array, array_bytes,
                             cudaMemcpyHostToDevice, producer));
    CUDA_TRY(cudaMemcpyAsync(device_c_array, host_c_array, array_bytes,
                             cudaMemcpyHostToDevice, producer));
    CUDA_TRY(cudaEventRecord(arrays_ready, producer));
    CUDA_TRY(cudaStreamWaitEvent(compute, arrays_ready, 0));

    if (typed_api) {
        BLAS_TRY(cublasSgemmBatched(
            handle, transa, transb, kM, kN, kK, &alpha,
            (const float *const *)device_a_array, lda,
            (const float *const *)device_b_array, ldb,
            &beta, (float *const *)device_c_array, kCld, kBatchCount));
    } else {
        BLAS_TRY(cublasGemmBatchedEx(handle, transa, transb, kM, kN, kK,
                                      &alpha, device_a_array, input_type, lda,
                                      device_b_array, input_type, ldb,
                                      &beta, device_c_array, CUDA_R_32F, kCld,
                                      kBatchCount, CUBLAS_COMPUTE_32F,
                                      CUBLAS_GEMM_DEFAULT));
    }
    CUDA_TRY(cudaMemcpyAsync(host_result, device_c, c_total_bytes,
                             cudaMemcpyDeviceToHost, compute));
    CUDA_TRY(cudaEventRecord(done, compute));
    CUDA_TRY(cudaEventSynchronize(done));

    for (int batch = 0; batch < kBatchCount; ++batch) {
        const size_t c_offset = (size_t)c_order[batch] * c_stride;
        for (size_t index = 0; index < c_stride; ++index) {
            const bool logical = index < (size_t)kCld * kN &&
                                 index % kCld < kM;
            const float actual = host_result[c_offset + index];
            if (logical) {
                const float error = fabsf(actual - expected[c_offset + index]);
                if (!(error <= tolerance)) {
                    fprintf(stderr,
                            "type=%d trans=%d/%d batch=%d index=%zu: "
                            "actual %.9g expected %.9g error %.3g tolerance %.3g\n",
                            (int)input_type, (int)transa, (int)transb,
                            batch, index, actual, expected[c_offset + index],
                            error, tolerance);
                    goto cleanup;
                }
            } else if (actual != kGuard) {
                fprintf(stderr,
                        "type=%d modified C padding batch=%d index=%zu: %.9g\n",
                        (int)input_type, batch, index, actual);
                goto cleanup;
            }
        }
    }

    printf("PASS %s device pointer arrays type=%d trans=%d/%d "
           "batches=%d cross-stream event\n",
           typed_api ? "cublasSgemmBatched" : "cublasGemmBatchedEx",
           (int)input_type, (int)transa, (int)transb, kBatchCount);
    passed = 1;

cleanup:
    if (done)
        (void)cudaEventDestroy(done);
    if (arrays_ready)
        (void)cudaEventDestroy(arrays_ready);
    if (device_c_array)
        (void)cudaFree(device_c_array);
    if (device_b_array)
        (void)cudaFree(device_b_array);
    if (device_a_array)
        (void)cudaFree(device_a_array);
    if (device_c)
        (void)cudaFree(device_c);
    if (device_b)
        (void)cudaFree(device_b);
    if (device_a)
        (void)cudaFree(device_a);
    if (host_result)
        (void)cudaFreeHost(host_result);
    if (host_c)
        (void)cudaFreeHost(host_c);
    if (host_c_array)
        (void)cudaFreeHost(host_c_array);
    if (host_b_array)
        (void)cudaFreeHost((void *)host_b_array);
    if (host_a_array)
        (void)cudaFreeHost((void *)host_a_array);
    if (host_b)
        (void)cudaFreeHost(host_b);
    if (host_a)
        (void)cudaFreeHost(host_a);
    return passed;
}

int main(void)
{
    cudaStream_t producer = NULL, compute = NULL;
    cublasHandle_t handle = NULL;
    int passed = 0;

    if (!check_cuda(cudaSetDevice(0), "select CUDA device") ||
        !check_cuda(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking),
                    "create producer stream") ||
        !check_cuda(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking),
                    "create compute stream") ||
        !check_blas(cublasCreate(&handle), "create cuBLAS handle") ||
        !check_blas(cublasSetStream(handle, compute), "set compute stream"))
        goto cleanup;

    if (!run_case(handle, producer, compute, CUDA_R_32F,
                  CUBLAS_OP_T, CUBLAS_OP_N, 0) ||
        !run_case(handle, producer, compute, CUDA_R_32F,
                  CUBLAS_OP_N, CUBLAS_OP_T, 1) ||
        !run_case(handle, producer, compute, CUDA_R_16F,
                  CUBLAS_OP_N, CUBLAS_OP_T, 0) ||
        !run_case(handle, producer, compute, CUDA_R_16BF,
                  CUBLAS_OP_T, CUBLAS_OP_T, 0))
        goto cleanup;

    passed = 1;
cleanup:
    if (handle)
        (void)cublasDestroy(handle);
    if (compute)
        (void)cudaStreamDestroy(compute);
    if (producer)
        (void)cudaStreamDestroy(producer);
    if (passed)
        puts("PASS cuBLAS GEMM batched pointer-array regression");
    return passed ? 0 : 1;
}
