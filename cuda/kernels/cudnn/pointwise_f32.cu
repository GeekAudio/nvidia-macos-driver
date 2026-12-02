#include <stdint.h>

enum nvk_pointwise_kernel_mode {
    NVK_POINTWISE_KERNEL_ADD = 0,
    NVK_POINTWISE_KERNEL_MUL = 1,
    NVK_POINTWISE_KERNEL_RELU_FWD = 2
};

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

    if (mode == NVK_POINTWISE_KERNEL_ADD) {
        const uint32_t b_index = coordinate_n * b_stride_n +
                                 coordinate_c * b_stride_c +
                                 coordinate_h * b_stride_h +
                                 coordinate_w * b_stride_w;
        z[index] = x_value + alpha2 * b[b_index];
        return;
    }

    if (mode == NVK_POINTWISE_KERNEL_MUL) {
        const uint32_t b_index = coordinate_n * b_stride_n +
                                 coordinate_c * b_stride_c +
                                 coordinate_h * b_stride_h +
                                 coordinate_w * b_stride_w;
        z[index] = x_value * (alpha2 * b[b_index]);
        return;
    }

    if (x_value != x_value) {
        z[index] = propagate_nan ? x_value : relu_lower_clip;
    } else if (x_value < relu_lower_clip) {
        z[index] = relu_lower_slope == 0.0f
                       ? relu_lower_clip
                       : relu_lower_clip +
                             relu_lower_slope *
                                 (x_value - relu_lower_clip);
    } else if (x_value > relu_upper_clip) {
        z[index] = relu_upper_clip;
    } else {
        z[index] = x_value;
    }
}
