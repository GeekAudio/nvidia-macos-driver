#include "dropout_f32_abi.h"

#include <stdint.h>

static __device__ __forceinline__ uint64_t nvk_cudnn_dropout_mix64(uint64_t x)
{
    x += UINT64_C(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

static __device__ __forceinline__ uint64_t nvk_cudnn_dropout_offset(
    uint32_t linear, uint32_t rank, const uint32_t dimensions[5],
    const uint32_t strides[5])
{
    uint32_t remaining = linear;
    uint64_t offset = 0;
    for (int axis = (int)rank - 1; axis >= 0; --axis) {
        const uint32_t coordinate = remaining % dimensions[axis];
        remaining /= dimensions[axis];
        offset += (uint64_t)coordinate * strides[axis];
    }
    return offset;
}

extern "C" __global__ void nvk_cudnn_dropout_forward_f32_v1(
    const nvk_cudnn_dropout_params p)
{
    const uint32_t linear = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                            (uint32_t)threadIdx.x;
    if (linear >= p.count)
        return;

    nvk_cudnn_dropout_state *state =
        (nvk_cudnn_dropout_state *)(uintptr_t)p.states;
    auto *header = (nvk_cudnn_dropout_reserve_header *)(uintptr_t)p.reserve_space;
    auto *mask = (uint8_t *)((uintptr_t)p.reserve_space +
                             NVK_CUDNN_DROPOUT_RESERVE_HEADER_BYTES);
    const uint64_t x_offset =
        nvk_cudnn_dropout_offset(linear, p.rank, p.dimensions, p.x_strides);
    const uint64_t y_offset =
        nvk_cudnn_dropout_offset(linear, p.rank, p.dimensions, p.y_strides);

    bool keep = true;
    if (p.dropout > 0.0f) {
        const uint64_t random_bits = nvk_cudnn_dropout_mix64(
            p.seed ^ (p.counter + (uint64_t)linear));
        const uint32_t random24 = (uint32_t)(random_bits >> 40);
        const float uniform = (float)random24 * (1.0f / 16777216.0f);
        keep = uniform >= p.dropout;
    }

    mask[linear] = keep ? 1u : 0u;
    const float source = ((const float *)(uintptr_t)p.x)[x_offset];
    ((float *)(uintptr_t)p.y)[y_offset] = keep ? source * p.scale : 0.0f;

    if (linear == 0) {
        header->magic = NVK_CUDNN_DROPOUT_RESERVE_MAGIC;
        header->count = p.count;
        header->scale = p.scale;
        header->version = 1u;
        state->magic = NVK_CUDNN_DROPOUT_STATE_MAGIC;
        state->seed = p.seed;
        state->counter = p.counter + p.count;
        state->version = NVK_CUDNN_DROPOUT_STATE_VERSION;
    }
}

extern "C" __global__ void nvk_cudnn_dropout_backward_f32_v1(
    const nvk_cudnn_dropout_params p)
{
    const uint32_t linear = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                            (uint32_t)threadIdx.x;
    if (linear >= p.count)
        return;

    const auto *header =
        (const nvk_cudnn_dropout_reserve_header *)(uintptr_t)p.reserve_space;
    const auto *mask = (const uint8_t *)((uintptr_t)p.reserve_space +
                                         NVK_CUDNN_DROPOUT_RESERVE_HEADER_BYTES);
    const uint64_t dy_offset =
        nvk_cudnn_dropout_offset(linear, p.rank, p.dimensions, p.x_strides);
    const uint64_t dx_offset =
        nvk_cudnn_dropout_offset(linear, p.rank, p.dimensions, p.y_strides);
    const float gradient = ((const float *)(uintptr_t)p.x)[dy_offset];
    const float scale = header->scale;
    ((float *)(uintptr_t)p.y)[dx_offset] = mask[linear] ? gradient * scale : 0.0f;
}
