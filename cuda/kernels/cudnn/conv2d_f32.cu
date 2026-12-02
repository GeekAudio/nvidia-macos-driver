#include "conv2d_f32_abi.h"

#include <stdint.h>

extern "C" __global__ void nvk_cudnn_conv2d_f32(const nvk_cudnn_conv2d_params *params)
{
    // Host validation caps every tensor and the output at UINT32_MAX elements.
    // Keep flat-index division in 32 bits to avoid an LLVM __cuda_sm20_div_u64
    // helper (and its text relocations), while retaining 64-bit address math.
    const uint32_t output_index =
        (uint32_t)blockIdx.x * (uint32_t)blockDim.x + (uint32_t)threadIdx.x;
    const uint32_t output_count =
        (uint32_t)params->n * (uint32_t)params->k *
        (uint32_t)params->out_h * (uint32_t)params->out_w;
    if (output_index >= output_count)
        return;

    const uint32_t out_w = (uint32_t)params->out_w;
    const uint32_t out_h = (uint32_t)params->out_h;
    const uint32_t out_k = (uint32_t)params->k;
    const int32_t output_x = (int32_t)(output_index % out_w);
    uint32_t remaining = output_index / out_w;
    const int32_t output_y = (int32_t)(remaining % out_h);
    remaining /= out_h;
    const int32_t output_channel = (int32_t)(remaining % out_k);
    const int32_t batch = (int32_t)(remaining / out_k);

    const int32_t output_channels_per_group = params->k / params->groups;
    const int32_t input_channels_per_group = params->c / params->groups;
    const int32_t group = output_channel / output_channels_per_group;

    const float *input = (const float *)(uintptr_t)params->x;
    const float *filter = (const float *)(uintptr_t)params->w;
    float *output = (float *)(uintptr_t)params->y;
    float sum = 0.0f;

    for (int32_t channel_in_group = 0;
         channel_in_group < input_channels_per_group;
         ++channel_in_group) {
        const int32_t input_channel = group * input_channels_per_group + channel_in_group;
        for (int32_t filter_y = 0; filter_y < params->r; ++filter_y) {
            const int32_t input_y =
                output_y * params->stride_h - params->pad_h +
                filter_y * params->dilation_h;
            if (input_y < 0 || input_y >= params->h)
                continue;

            const int32_t weight_y =
                params->mode == 0 ? filter_y : params->r - 1 - filter_y;
            for (int32_t filter_x = 0; filter_x < params->s; ++filter_x) {
                const int32_t input_x =
                    output_x * params->stride_w - params->pad_w +
                    filter_x * params->dilation_w;
                if (input_x < 0 || input_x >= params->width)
                    continue;

                const int32_t weight_x =
                    params->mode == 0 ? filter_x : params->s - 1 - filter_x;
                const uint64_t input_offset =
                    (((uint64_t)batch * (uint64_t)params->c + (uint64_t)input_channel) *
                         (uint64_t)params->h +
                     (uint64_t)input_y) *
                        (uint64_t)params->width +
                    (uint64_t)input_x;
                const uint64_t filter_offset =
                    (((uint64_t)output_channel * (uint64_t)input_channels_per_group +
                      (uint64_t)channel_in_group) *
                         (uint64_t)params->r +
                     (uint64_t)weight_y) *
                        (uint64_t)params->s +
                    (uint64_t)weight_x;
                sum = __fmaf_rn(input[input_offset], filter[filter_offset], sum);
            }
        }
    }

    float value = params->alpha * sum;
    if (params->beta != 0.0f)
        value = __fmaf_rn(params->beta, output[output_index], value);
    output[output_index] = value;
}
