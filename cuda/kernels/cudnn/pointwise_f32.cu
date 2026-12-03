#include "pointwise_abi.h"
#include "../cublaslt/gemm_device_helpers.h"

NVK_DEVICE_INLINE float pointwise_relu(float x, float lower, float upper,
                                      float slope, uint32_t propagate_nan)
{
    if (x != x)
        return propagate_nan ? x : lower;
    if (x < lower)
        return slope == 0.0f ? lower : nvk_gemm_fma(slope, x - lower, lower);
    return x > upper ? upper : x;
}

extern "C" __global__ void nvk_cudnn_pointwise_f32(
    const float *x,
    const float *b,
    float *z,
    uint32_t element_count,
    uint32_t dim_n,
    uint32_t dim_c,
    uint32_t dim_h,
    uint32_t dim_w,
    uint32_t x_stride_n,
    uint32_t x_stride_c,
    uint32_t x_stride_h,
    uint32_t x_stride_w,
    uint32_t b_stride_n,
    uint32_t b_stride_c,
    uint32_t b_stride_h,
    uint32_t b_stride_w,
    uint32_t mode,
    float alpha1,
    float alpha2,
    float relu_lower_clip,
    float relu_upper_clip,
    float relu_lower_slope,
    uint32_t propagate_nan)
{
    const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                           (uint32_t)threadIdx.x;
    if (index >= element_count)
        return;

    uint32_t coordinate_w = index % dim_w;
    uint32_t remaining = index / dim_w;
    uint32_t coordinate_h = remaining % dim_h;
    remaining /= dim_h;
    uint32_t coordinate_c = remaining % dim_c;
    uint32_t coordinate_n = remaining / dim_c;

    const uint32_t x_index = coordinate_n * x_stride_n +
                             coordinate_c * x_stride_c +
                             coordinate_h * x_stride_h +
                             coordinate_w * x_stride_w;
    float x_value = alpha1 * x[x_index];

    if (mode == NVK_CUDNN_POINTWISE_ADD) {
        const uint32_t b_index = coordinate_n * b_stride_n +
                                 coordinate_c * b_stride_c +
                                 coordinate_h * b_stride_h +
                                 coordinate_w * b_stride_w;
        z[index] = nvk_gemm_fma(alpha2, b[b_index], x_value);
        return;
    }

    if (mode == NVK_CUDNN_POINTWISE_MUL) {
        const uint32_t b_index = coordinate_n * b_stride_n +
                                 coordinate_c * b_stride_c +
                                 coordinate_h * b_stride_h +
                                 coordinate_w * b_stride_w;
        z[index] = x_value * (alpha2 * b[b_index]);
        return;
    }

    z[index] = pointwise_relu(x_value, relu_lower_clip, relu_upper_clip,
                             relu_lower_slope, propagate_nan);
}

extern "C" __global__ void nvk_cudnn_pointwise_strided_v2(
    const nvk_cudnn_pointwise_params p)
{
    uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                     (uint32_t)threadIdx.x;
    if (index >= p.count)
        return;

    uint64_t x_offset = 0, b_offset = 0, z_offset = 0;
    #pragma unroll
    for (int axis = 4; axis >= 0; --axis) {
        const uint32_t coordinate = index % p.dimensions[axis];
        index /= p.dimensions[axis];
        x_offset += (uint64_t)coordinate * p.x_strides[axis];
        b_offset += (uint64_t)coordinate * p.b_strides[axis];
        z_offset += (uint64_t)coordinate * p.z_strides[axis];
    }
    const float x = p.alpha1 * nvk_gemm_load(p.x, x_offset, p.x_type);
    float value;
    if (p.kind == NVK_CUDNN_POINTWISE_RELU_FWD) {
        value = pointwise_relu(x, p.relu_lower, p.relu_upper,
                               p.relu_slope, p.propagate_nan);
    } else {
        const float b = nvk_gemm_load(p.b, b_offset, p.b_type);
        value = p.kind == NVK_CUDNN_POINTWISE_ADD
            ? nvk_gemm_fma(p.alpha2, b, x) : x * (p.alpha2 * b);
    }
    nvk_gemm_store(p.z, z_offset, p.z_type, value);
}
