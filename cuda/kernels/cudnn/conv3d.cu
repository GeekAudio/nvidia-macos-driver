#include "conv3d_abi.h"
#include "../cublaslt/gemm_device_helpers.h"

NVK_DEVICE_INLINE uint64_t tensor_offset(const nvk_cudnn_conv3d_tensor &tensor,
                                        const uint32_t coordinates[5])
{
    uint64_t offset = 0;
    #pragma unroll
    for (int axis = 0; axis < 5; ++axis)
        offset += (uint64_t)coordinates[axis] * tensor.strides[axis];
    return offset;
}

NVK_DEVICE_INLINE bool input_coordinates(const nvk_cudnn_conv3d_params &p,
                                         const uint32_t output[5],
                                         const uint32_t tap[3], uint32_t input[5])
{
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int coordinate = (int)output[i + 2] * p.stride[i] +
                               (int)tap[i] * p.dilation[i] - p.padding[i];
        if (coordinate < 0 || (uint32_t)coordinate >= p.x.dimensions[i + 2])
            return false;
        input[i + 2] = (uint32_t)coordinate;
    }
    return true;
}

NVK_DEVICE_INLINE bool output_coordinates(const nvk_cudnn_conv3d_params &p,
                                          const uint32_t input[5],
                                          const uint32_t tap[3], uint32_t output[5])
{
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const uint32_t start = input[i + 2] + (uint32_t)p.padding[i];
        const uint32_t displacement = tap[i] * (uint32_t)p.dilation[i];
        if (start < displacement)
            return false;
        const uint32_t distance = start - displacement;
        const uint32_t step = (uint32_t)p.stride[i];
        const uint32_t coordinate = distance / step;
        if (distance % step || coordinate >= p.y.dimensions[i + 2])
            return false;
        output[i + 2] = coordinate;
    }
    return true;
}

NVK_DEVICE_INLINE void filter_coordinates(const nvk_cudnn_conv3d_params &p,
                                         const uint32_t input[3], uint32_t output[3])
{
    #pragma unroll
    for (int i = 0; i < 3; ++i)
        output[i] = p.flip ? p.w.dimensions[i + 2] - 1u - input[i] : input[i];
}

template <uint32_t Type>
NVK_DEVICE_INLINE float load_value(const nvk_cudnn_conv3d_tensor &tensor,
                                  const uint32_t coordinates[5])
{
    return nvk_gemm_load(tensor.address, tensor_offset(tensor, coordinates), Type);
}

template <uint32_t Type>
NVK_DEVICE_INLINE float forward(const nvk_cudnn_conv3d_params &p, const uint32_t y[5])
{
    const uint32_t channels = p.w.dimensions[1];
    const uint32_t group = y[1] / (p.w.dimensions[0] / p.groups);
    uint32_t x[5] = {y[0], 0, 0, 0, 0}, w[5] = {y[1], 0, 0, 0, 0}, tap[3];
    float sum = 0.0f;
    for (w[1] = 0; w[1] < channels; ++w[1]) {
        x[1] = group * channels + w[1];
        for (tap[0] = 0; tap[0] < p.w.dimensions[2]; ++tap[0])
            for (tap[1] = 0; tap[1] < p.w.dimensions[3]; ++tap[1])
                for (tap[2] = 0; tap[2] < p.w.dimensions[4]; ++tap[2]) {
                    if (!input_coordinates(p, y, tap, x))
                        continue;
                    filter_coordinates(p, tap, w + 2);
                    sum = nvk_gemm_fma(load_value<Type>(p.x, x),
                                       load_value<Type>(p.w, w), sum);
                }
    }
    return sum;
}

template <uint32_t Type>
NVK_DEVICE_INLINE float input_gradient(const nvk_cudnn_conv3d_params &p, const uint32_t x[5])
{
    const uint32_t channels = p.w.dimensions[1], outputs = p.w.dimensions[0] / p.groups;
    const uint32_t first = x[1] / channels * outputs;
    uint32_t y[5] = {x[0], 0, 0, 0, 0}, w[5] = {0, x[1] % channels, 0, 0, 0}, tap[3];
    float sum = 0.0f;
    for (y[1] = first; y[1] < first + outputs; ++y[1]) {
        w[0] = y[1];
        for (tap[0] = 0; tap[0] < p.w.dimensions[2]; ++tap[0])
            for (tap[1] = 0; tap[1] < p.w.dimensions[3]; ++tap[1])
                for (tap[2] = 0; tap[2] < p.w.dimensions[4]; ++tap[2]) {
                    if (!output_coordinates(p, x, tap, y))
                        continue;
                    filter_coordinates(p, tap, w + 2);
                    sum = nvk_gemm_fma(load_value<Type>(p.y, y),
                                       load_value<Type>(p.w, w), sum);
                }
    }
    return sum;
}

template <uint32_t Type>
NVK_DEVICE_INLINE float filter_gradient(const nvk_cudnn_conv3d_params &p, const uint32_t w[5])
{
    const uint32_t group = w[0] / (p.w.dimensions[0] / p.groups);
    uint32_t x[5] = {0, group * p.w.dimensions[1] + w[1], 0, 0, 0};
    uint32_t y[5] = {0, w[0], 0, 0, 0}, tap[3];
    filter_coordinates(p, w + 2, tap);
    float sum = 0.0f;
    for (y[0] = 0; y[0] < p.y.dimensions[0]; ++y[0]) {
        x[0] = y[0];
        for (y[2] = 0; y[2] < p.y.dimensions[2]; ++y[2])
            for (y[3] = 0; y[3] < p.y.dimensions[3]; ++y[3])
                for (y[4] = 0; y[4] < p.y.dimensions[4]; ++y[4]) {
                    if (!input_coordinates(p, y, tap, x))
                        continue;
                    sum = nvk_gemm_fma(load_value<Type>(p.x, x),
                                       load_value<Type>(p.y, y), sum);
                }
    }
    return sum;
}

template <uint32_t Type, nvk_cudnn_convolution_direction Direction, uint32_t Destination>
NVK_DEVICE_INLINE void convolution(const nvk_cudnn_conv3d_params &p)
{
    const nvk_cudnn_conv3d_tensor &target = Direction == NVK_CUDNN_CONV_FORWARD
        ? p.y : Direction == NVK_CUDNN_CONV_INPUT_GRADIENT ? p.x : p.w;
    uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x + (uint32_t)threadIdx.x;
    uint32_t coordinates[5];
    #pragma unroll
    for (int axis = 4; axis >= 1; --axis) {
        coordinates[axis] = index % target.dimensions[axis];
        index /= target.dimensions[axis];
    }
    if (index >= target.dimensions[0])
        return;
    coordinates[0] = index;

    float sum;
    if (Direction == NVK_CUDNN_CONV_FORWARD)
        sum = forward<Type>(p, coordinates);
    else if (Direction == NVK_CUDNN_CONV_INPUT_GRADIENT)
        sum = input_gradient<Type>(p, coordinates);
    else
        sum = filter_gradient<Type>(p, coordinates);
    const uint64_t offset = tensor_offset(target, coordinates);
    float value = p.alpha * sum;
    if (p.beta != 0.0f)
        value = nvk_gemm_fma(p.beta, nvk_gemm_load(target.address, offset, Destination), value);
    nvk_gemm_store(target.address, offset, Destination, value);
}

// Static destinations keep the parameter fields in registers during index decoding.
#define CONVOLUTION_ENTRY(Name, Type, Direction, Destination)                 \
    extern "C" __global__ void nvk_cudnn_conv3d_##Name(                        \
        const nvk_cudnn_conv3d_params p)                                      \
    {                                                                        \
        convolution<Type, Direction, Destination>(p);                        \
    }

#define CONVOLUTION_STORAGE(Name, Type, Destination)                         \
    CONVOLUTION_ENTRY(fwd_##Name, Type, NVK_CUDNN_CONV_FORWARD, Destination)  \
    CONVOLUTION_ENTRY(dx_##Name, Type, NVK_CUDNN_CONV_INPUT_GRADIENT, Destination) \
    CONVOLUTION_ENTRY(dw_##Name, Type, NVK_CUDNN_CONV_FILTER_GRADIENT, Destination)

CONVOLUTION_STORAGE(f32, NVK_GEMM_TYPE_F32, NVK_GEMM_TYPE_F32)
CONVOLUTION_STORAGE(f16, NVK_GEMM_TYPE_F16, NVK_GEMM_TYPE_F16)
CONVOLUTION_STORAGE(bf16, NVK_GEMM_TYPE_BF16, NVK_GEMM_TYPE_BF16)
CONVOLUTION_STORAGE(f16_f32, NVK_GEMM_TYPE_F16, NVK_GEMM_TYPE_F32)
CONVOLUTION_STORAGE(bf16_f32, NVK_GEMM_TYPE_BF16, NVK_GEMM_TYPE_F32)
