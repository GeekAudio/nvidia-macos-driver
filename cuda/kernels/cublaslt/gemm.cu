#include "gemm_abi.h"
#include "gemm_device_helpers.h"

#include <stdint.h>

extern "C" __global__ void
nvk_cublaslt_gemm(nvk_cublaslt_gemm_params params)
{
    if (params.m == 0 || params.n == 0 || params.batch_count == 0)
        return;

    const uint64_t flat = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t matrix_size = (uint64_t)params.m * params.n;
    const uint64_t output_count = matrix_size * params.batch_count;
    if (flat >= output_count)
        return;

    const uint64_t batch = flat / matrix_size;
    const uint64_t matrix_index = flat - batch * matrix_size;
    const uint64_t row = matrix_index / params.n;
    const uint64_t col = matrix_index - row * params.n;

    float sum = 0.0f;
    if (params.alpha != 0.0f && params.k != 0) {
        const uint64_t a_base = batch * params.a_batch_stride +
                                row * params.a_row_stride;
        const uint64_t b_base = batch * params.b_batch_stride +
                                col * params.b_col_stride;
        for (uint64_t k = 0; k < params.k; ++k) {
            const float a = nvk_gemm_load(
                params.a, a_base + k * params.a_col_stride, params.a_type);
            const float b = nvk_gemm_load(
                params.b, b_base + k * params.b_row_stride, params.b_type);
            sum = nvk_gemm_fma(a, b, sum);
        }
    }

    float result = params.alpha * sum;
    const uint64_t c_index = batch * params.c_batch_stride +
                             row * params.c_row_stride +
                             col * params.c_col_stride;
    if (params.beta != 0.0f) {
        const float c = nvk_gemm_load(params.c, c_index, params.c_type);
        result = nvk_gemm_fma(params.beta, c, result);
    }

    if (params.epilogue == NVK_CUBLASLT_EPILOGUE_BIAS ||
        params.epilogue == NVK_CUBLASLT_EPILOGUE_RELU_BIAS ||
        params.epilogue == NVK_CUBLASLT_EPILOGUE_GELU_BIAS) {
        const float bias = nvk_gemm_load(
            params.bias, batch * params.bias_batch_stride + row,
            params.bias_type);
        result += bias;
    }
    if (params.epilogue == NVK_CUBLASLT_EPILOGUE_RELU ||
        params.epilogue == NVK_CUBLASLT_EPILOGUE_RELU_BIAS) {
        if (result < 0.0f)
            result = 0.0f;
    } else if (params.epilogue == NVK_CUBLASLT_EPILOGUE_GELU ||
               params.epilogue == NVK_CUBLASLT_EPILOGUE_GELU_BIAS) {
        result = nvk_gemm_gelu(result);
    }

    const uint64_t d_index = batch * params.d_batch_stride +
                             row * params.d_row_stride +
                             col * params.d_col_stride;
    nvk_gemm_store(params.d, d_index, params.d_type, result);
}
