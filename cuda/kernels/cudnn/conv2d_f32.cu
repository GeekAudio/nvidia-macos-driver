#include "conv2d_device.h"

template <uint32_t Type, bool Strided, uint32_t Destination = Type>
NVK_DEVICE_INLINE void conv_forward(const nvk_cudnn_conv2d_params &params,
                                   const uint32_t xs[4], const uint32_t ws[4],
                                   const uint32_t ys[4])
{
    // Host validation caps every tensor and the output at UINT32_MAX elements.
    // Keep flat-index division in 32 bits to avoid an LLVM __cuda_sm20_div_u64
    // helper (and its text relocations), while retaining 64-bit address math.
    const uint32_t output_index =
        (uint32_t)blockIdx.x * (uint32_t)blockDim.x + (uint32_t)threadIdx.x;
    const uint32_t output_count =
        (uint32_t)params.n * (uint32_t)params.k *
        (uint32_t)params.out_h * (uint32_t)params.out_w;
    if (output_index >= output_count)
        return;

    const uint32_t out_w = (uint32_t)params.out_w;
    const uint32_t out_h = (uint32_t)params.out_h;
    const uint32_t out_k = (uint32_t)params.k;
    const int32_t output_x = (int32_t)(output_index % out_w);
    uint32_t remaining = output_index / out_w;
    const int32_t output_y = (int32_t)(remaining % out_h);
    remaining /= out_h;
    const int32_t output_channel = (int32_t)(remaining % out_k);
    const int32_t batch = (int32_t)(remaining / out_k);

    const int32_t output_channels_per_group = params.k / params.groups;
    const int32_t input_channels_per_group = params.c / params.groups;
    const int32_t group = output_channel / output_channels_per_group;

    float sum = 0.0f;

    for (int32_t channel_in_group = 0;
         channel_in_group < input_channels_per_group;
         ++channel_in_group) {
        const int32_t input_channel = group * input_channels_per_group + channel_in_group;
        for (int32_t filter_y = 0; filter_y < params.r; ++filter_y) {
            const int32_t input_y =
                output_y * params.stride_h - params.pad_h +
                filter_y * params.dilation_h;
            if (input_y < 0 || input_y >= params.h)
                continue;

            const int32_t weight_y =
                params.mode == 0 ? filter_y : params.r - 1 - filter_y;
            for (int32_t filter_x = 0; filter_x < params.s; ++filter_x) {
                const int32_t input_x =
                    output_x * params.stride_w - params.pad_w +
                    filter_x * params.dilation_w;
                if (input_x < 0 || input_x >= params.width)
                    continue;

                const int32_t weight_x =
                    params.mode == 0 ? filter_x : params.s - 1 - filter_x;
                const uint64_t input_offset = conv_offset<Strided>(
                    xs, batch, input_channel, input_y, input_x, params.c,
                    params.h, params.width);
                const uint64_t filter_offset = conv_offset<Strided>(
                    ws, output_channel, channel_in_group, weight_y, weight_x,
                    input_channels_per_group, params.r, params.s);
                sum = nvk_gemm_fma(nvk_gemm_load(params.x, input_offset, Type),
                                   nvk_gemm_load(params.w, filter_offset, Type), sum);
            }
        }
    }

    const uint64_t output_offset = Strided ? conv_offset<true>(
        ys, batch, output_channel, output_y, output_x, out_k, out_h, out_w) : output_index;
    conv_store<Destination>(params.y, output_offset, sum, params.alpha, params.beta);
}

extern "C" __global__ void nvk_cudnn_conv2d_f32_v2(const nvk_cudnn_conv2d_params params)
{
    conv_forward<NVK_GEMM_TYPE_F32, false>(params, nullptr, nullptr, nullptr);
}

extern "C" __global__ void nvk_cudnn_conv2d_f32_v3(
    const nvk_cudnn_conv2d_strided_params params)
{
    conv_forward<NVK_GEMM_TYPE_F32, true>(
        params.base, params.x_strides, params.w_strides, params.y_strides);
}

extern "C" __global__ void nvk_cudnn_conv2d_f16_v3(
    const nvk_cudnn_conv2d_strided_params params)
{
    conv_forward<NVK_GEMM_TYPE_F16, true>(
        params.base, params.x_strides, params.w_strides, params.y_strides);
}

extern "C" __global__ void nvk_cudnn_conv2d_bf16_v3(
    const nvk_cudnn_conv2d_strided_params params)
{
    conv_forward<NVK_GEMM_TYPE_BF16, true>(
        params.base, params.x_strides, params.w_strides, params.y_strides);
}

extern "C" __global__ void nvk_cudnn_conv2d_f16_f32_v3(
    const nvk_cudnn_conv2d_strided_params params)
{
    conv_forward<NVK_GEMM_TYPE_F16, true, NVK_GEMM_TYPE_F32>(
        params.base, params.x_strides, params.w_strides, params.y_strides);
}

extern "C" __global__ void nvk_cudnn_conv2d_bf16_f32_v3(
    const nvk_cudnn_conv2d_strided_params params)
{
    conv_forward<NVK_GEMM_TYPE_BF16, true, NVK_GEMM_TYPE_F32>(
        params.base, params.x_strides, params.w_strides, params.y_strides);
}
