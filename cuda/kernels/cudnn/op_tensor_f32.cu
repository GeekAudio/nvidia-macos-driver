#include "op_tensor_f32_abi.h"
#include "tensor_fill_f32_abi.h"
#include "tensor_update_f32_abi.h"

extern "C" __global__ void nvk_cudnn_op_tensor_f32(
    const nvk_cudnn_op_tensor_f32_params p)
{
    const uint32_t linear = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                            (uint32_t)threadIdx.x;
    if (linear >= p.count)
        return;

    uint32_t remaining = linear;
    uint64_t a_offset = 0;
    uint64_t b_offset = 0;
    uint64_t c_offset = 0;
    for (int axis = (int)p.rank - 1; axis >= 0; --axis) {
        const uint32_t coordinate = remaining % p.dimensions[axis];
        remaining /= p.dimensions[axis];
        a_offset += (uint64_t)coordinate * p.a_strides[axis];
        b_offset += (uint64_t)coordinate * p.b_strides[axis];
        c_offset += (uint64_t)coordinate * p.c_strides[axis];
    }

    const float a = p.alpha1 * ((const float *)(uintptr_t)p.a)[a_offset];
    float value;
    if (a != a && p.propagate_nan) {
        value = a;
    } else if (p.op == 4u) {
        value = __builtin_sqrtf(a);
    } else if (p.op == 5u) {
        value = a == 0.0f ? 1.0f : 0.0f;
    } else {
        const float b = p.alpha2 * ((const float *)(uintptr_t)p.b)[b_offset];
        const bool a_nan = a != a;
        const bool b_nan = b != b;
        if (p.op == 2u || p.op == 3u) {
            if (p.propagate_nan && (a_nan || b_nan))
                value = a_nan ? a : b;
            else if (p.op == 2u)
                value = __builtin_fminf(a, b);
            else
                value = __builtin_fmaxf(a, b);
        } else {
            switch (p.op) {
            case 0u:
                value = a + b;
                break;
            default:
                value = a * b;
                break;
            }
        }
    }

    float *c = (float *)(uintptr_t)p.c;
    if (p.beta != 0.0f)
        value += p.beta * c[c_offset];
    c[c_offset] = value;
}

extern "C" __global__ void nvk_cudnn_tensor_fill_f32(
    const nvk_cudnn_tensor_fill_f32_params p)
{
    const uint32_t linear = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                            (uint32_t)threadIdx.x;
    if (linear >= p.count)
        return;

    uint32_t remaining = linear;
    uint64_t offset = 0;
    for (int axis = (int)p.rank - 1; axis >= 0; --axis) {
        const uint32_t coordinate = remaining % p.dimensions[axis];
        remaining /= p.dimensions[axis];
        offset += (uint64_t)coordinate * p.strides[axis];
    }
    ((float *)(uintptr_t)p.y)[offset] = p.value;
}

extern "C" __global__ void nvk_cudnn_tensor_update_f32(
    const nvk_cudnn_tensor_update_f32_params p)
{
    const uint32_t linear = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                            (uint32_t)threadIdx.x;
    if (linear >= p.count)
        return;

    uint32_t remaining = linear;
    uint64_t x_offset = 0;
    uint64_t y_offset = 0;
    for (int axis = (int)p.rank - 1; axis >= 0; --axis) {
        const uint32_t coordinate = remaining % p.dimensions[axis];
        remaining /= p.dimensions[axis];
        x_offset += (uint64_t)coordinate * p.x_strides[axis];
        y_offset += (uint64_t)coordinate * p.y_strides[axis];
    }

    float *y = (float *)(uintptr_t)p.y;
    if (p.operation == NVK_CUDNN_TENSOR_UPDATE_SCALE) {
        y[y_offset] = p.alpha * y[y_offset];
        return;
    }

    const float x = p.alpha * ((const float *)(uintptr_t)p.x)[x_offset];
    float value = x;
    if (p.beta != 0.0f)
        value += p.beta * y[y_offset];
    y[y_offset] = value;
}
