#include "conv2d_f32_abi.h"

#include <stdint.h>

extern "C" __global__ void nvk_cudnn_conv2d_backward_f32(
    const nvk_cudnn_conv2d_params *params)
{
    // The host bounds every target tensor to fewer than 2^32 elements. Keep
    // all flat-index decoding in 32 bits; use 64 bits only for byte offsets.
    const uint32_t index =
        (uint32_t)blockIdx.x * (uint32_t)blockDim.x + (uint32_t)threadIdx.x;
    const uint32_t mode_bits = (uint32_t)params->mode;
    const uint32_t convolution_mode = mode_bits & 1u;
    const uint32_t filter_gradient = (mode_bits >> 1) & 1u;

    const uint32_t n = (uint32_t)params->n;
    const uint32_t c = (uint32_t)params->c;
    const uint32_t h = (uint32_t)params->h;
    const uint32_t width = (uint32_t)params->width;
    const uint32_t k = (uint32_t)params->k;
    const uint32_t r = (uint32_t)params->r;
    const uint32_t s = (uint32_t)params->s;
    const uint32_t out_h = (uint32_t)params->out_h;
    const uint32_t out_w = (uint32_t)params->out_w;
    const uint32_t groups = (uint32_t)params->groups;
    const uint32_t input_channels_per_group = c / groups;
    const uint32_t output_channels_per_group = k / groups;

    const uint64_t target_count_limit = UINT64_C(0x100000000);
    uint64_t target_count;
    if (filter_gradient) {
        target_count = (uint64_t)k * (uint64_t)input_channels_per_group;
        if (target_count >= target_count_limit)
            return;
        target_count *= (uint64_t)r;
        if (target_count >= target_count_limit)
            return;
        target_count *= (uint64_t)s;
    } else {
        target_count = (uint64_t)n * (uint64_t)c;
        if (target_count >= target_count_limit)
            return;
        target_count *= (uint64_t)h;
        if (target_count >= target_count_limit)
            return;
        target_count *= (uint64_t)width;
    }
    if (target_count >= target_count_limit || (uint64_t)index >= target_count)
        return;

    const float *input_or_dx = (const float *)(uintptr_t)params->x;
    const float *weights_or_dw = (const float *)(uintptr_t)params->w;
    const float *dy = (const float *)(uintptr_t)params->y;
    float sum = 0.0f;

    if (!filter_gradient) {
        // Gather dX[n,c,y,x]. For each filter tap, invert the forward
        // coordinate equation and accept only exact stride-aligned points.
        const uint32_t dx_x = index % width;
        uint32_t remaining = index / width;
        const uint32_t dx_y = remaining % h;
        remaining /= h;
        const uint32_t input_channel = remaining % c;
        const uint32_t batch = remaining / c;
        const uint32_t group = input_channel / input_channels_per_group;
        const uint32_t channel_in_group =
            input_channel % input_channels_per_group;
        const uint32_t input_y_plus_pad =
            dx_y + (uint32_t)params->pad_h;
        const uint32_t input_x_plus_pad =
            dx_x + (uint32_t)params->pad_w;

        for (uint32_t output_channel_in_group = 0;
             output_channel_in_group < output_channels_per_group;
             ++output_channel_in_group) {
            const uint32_t output_channel =
                group * output_channels_per_group + output_channel_in_group;
            for (uint32_t filter_y = 0; filter_y < r; ++filter_y) {
                const uint32_t filter_y_offset =
                    filter_y * (uint32_t)params->dilation_h;
                if (input_y_plus_pad < filter_y_offset)
                    continue;
                const uint32_t output_y_numerator =
                    input_y_plus_pad - filter_y_offset;
                if (output_y_numerator % (uint32_t)params->stride_h != 0)
                    continue;
                const uint32_t output_y =
                    output_y_numerator / (uint32_t)params->stride_h;
                if (output_y >= out_h)
                    continue;

                const uint32_t weight_y =
                    convolution_mode ? r - 1u - filter_y : filter_y;
                for (uint32_t filter_x = 0; filter_x < s; ++filter_x) {
                    const uint32_t filter_x_offset =
                        filter_x * (uint32_t)params->dilation_w;
                    if (input_x_plus_pad < filter_x_offset)
                        continue;
                    const uint32_t output_x_numerator =
                        input_x_plus_pad - filter_x_offset;
                    if (output_x_numerator % (uint32_t)params->stride_w != 0)
                        continue;
                    const uint32_t output_x =
                        output_x_numerator / (uint32_t)params->stride_w;
                    if (output_x >= out_w)
                        continue;

                    const uint32_t weight_x =
                        convolution_mode ? s - 1u - filter_x : filter_x;
                    const uint64_t weight_offset =
                        (((uint64_t)output_channel *
                              (uint64_t)input_channels_per_group +
                          (uint64_t)channel_in_group) *
                             (uint64_t)r +
                         (uint64_t)weight_y) *
                            (uint64_t)s +
                        (uint64_t)weight_x;
                    const uint64_t dy_offset =
                        (((uint64_t)batch * (uint64_t)k +
                          (uint64_t)output_channel) *
                             (uint64_t)out_h +
                         (uint64_t)output_y) *
                            (uint64_t)out_w +
                        (uint64_t)output_x;
                    sum = __fmaf_rn(dy[dy_offset], weights_or_dw[weight_offset],
                                    sum);
                }
            }
        }

        float value = params->alpha * sum;
        if (params->beta != 0.0f)
            value = __fmaf_rn(params->beta, input_or_dx[index], value);
        ((float *)(uintptr_t)params->x)[index] = value;
        return;
    }

    // Gather dW[k,c_per_group,filter_y,filter_x]. In convolution mode the
    // forward tap is reversed, while the gradient remains stored in OIHW.
    const uint32_t filter_x = index % s;
    uint32_t remaining = index / s;
    const uint32_t filter_y = remaining % r;
    remaining /= r;
    const uint32_t channel_in_group = remaining % input_channels_per_group;
    const uint32_t output_channel = remaining / input_channels_per_group;
    const uint32_t group = output_channel / output_channels_per_group;
    const uint32_t forward_filter_y =
        convolution_mode ? r - 1u - filter_y : filter_y;
    const uint32_t forward_filter_x =
        convolution_mode ? s - 1u - filter_x : filter_x;
    const int32_t input_channel =
        (int32_t)(group * input_channels_per_group + channel_in_group);

    for (int32_t batch = 0; batch < params->n; ++batch) {
        for (int32_t output_y = 0; output_y < params->out_h; ++output_y) {
            const int32_t input_y =
                output_y * params->stride_h - params->pad_h +
                (int32_t)forward_filter_y * params->dilation_h;
            if (input_y < 0 || input_y >= params->h)
                continue;
            for (int32_t output_x = 0; output_x < params->out_w; ++output_x) {
                const int32_t input_x =
                    output_x * params->stride_w - params->pad_w +
                    (int32_t)forward_filter_x * params->dilation_w;
                if (input_x < 0 || input_x >= params->width)
                    continue;

                const uint64_t input_offset =
                    (((uint64_t)batch * (uint64_t)c +
                      (uint64_t)input_channel) *
                         (uint64_t)h +
                     (uint64_t)input_y) *
                        (uint64_t)width +
                    (uint64_t)input_x;
                const uint64_t dy_offset =
                    (((uint64_t)batch * (uint64_t)k +
                      (uint64_t)output_channel) *
                         (uint64_t)out_h +
                     (uint64_t)output_y) *
                        (uint64_t)out_w +
                    (uint64_t)output_x;
                sum = __fmaf_rn(dy[dy_offset], input_or_dx[input_offset], sum);
            }
        }
    }

    float value = params->alpha * sum;
    if (params->beta != 0.0f)
        value = __fmaf_rn(params->beta, weights_or_dw[index], value);
    ((float *)(uintptr_t)params->w)[index] = value;
}
