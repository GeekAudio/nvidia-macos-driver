#include "conv_bias_abi.h"
#include "../cublaslt/gemm_device_helpers.h"

NVK_DEVICE_INLINE void bias_barrier()
{
    asm volatile("bar.sync 0;" ::: "memory");
}

extern "C" __global__ void nvk_cudnn_conv_bias_backward(const nvk_cudnn_conv_bias_params p)
{
    __attribute__((shared)) float partial[NVK_CUDNN_CONV_BIAS_BLOCK_SIZE];
    const uint32_t lane = (uint32_t)threadIdx.x;
    const uint32_t channel = (uint32_t)blockIdx.x;
    const uint64_t channel_offset = (uint64_t)channel * p.dy_strides[1];
    float sum = 0.0f;
    for (uint32_t index = lane; index < p.positions; index += NVK_CUDNN_CONV_BIAS_BLOCK_SIZE) {
        const uint32_t x = index % p.width;
        const uint32_t row = index / p.width;
        const uint32_t y = row % p.height;
        const uint32_t plane = row / p.height;
        const uint32_t z = plane % p.depth;
        const uint32_t n = plane / p.depth;
        const uint64_t offset = channel_offset + (uint64_t)n * p.dy_strides[0] +
                                (uint64_t)z * p.dy_strides[2] +
                                (uint64_t)y * p.dy_strides[3] +
                                (uint64_t)x * p.dy_strides[4];
        sum += nvk_gemm_load(p.dy, offset, p.storage_type);
    }

    partial[lane] = sum;
    bias_barrier();
    for (uint32_t step = NVK_CUDNN_CONV_BIAS_BLOCK_SIZE / 2; step; step /= 2) {
        if (lane < step)
            partial[lane] += partial[lane + step];
        bias_barrier();
    }

    if (lane == 0) {
        const uint64_t offset = (uint64_t)channel * p.db_channel_stride;
        float value = p.alpha * partial[0];
        if (p.beta != 0.0f)
            value = nvk_gemm_fma(p.beta, nvk_gemm_load(p.db, offset, p.storage_type), value);
        nvk_gemm_store(p.db, offset, p.storage_type, value);
    }
}
