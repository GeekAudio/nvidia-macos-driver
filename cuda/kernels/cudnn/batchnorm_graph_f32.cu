#include "batchnorm_graph_f32_abi.h"

extern "C" __global__ void
nvk_cudnn_batchnorm_graph_f32(nvk_cudnn_bn_graph_params p) {
  const uint32_t start = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t step = gridDim.x * blockDim.x;
  for (uint32_t element = start; element < p.element_count; element += step) {
    uint32_t remaining = element, channel = 0;
    uint64_t x_offset = 0, y_offset = 0;
    for (int axis = 4; axis >= 0; --axis) {
      const uint32_t index = remaining % p.dimensions[axis];
      remaining /= p.dimensions[axis];
      x_offset += (uint64_t)index * p.x_stride[axis];
      y_offset += (uint64_t)index * p.y_stride[axis];
      if (axis == 1)
        channel = index;
    }
    const float x = ((const float *)p.x)[x_offset];
    const float scale = ((const float *)p.scale)[(uint64_t)channel * p.scale_stride];
    const float bias = ((const float *)p.bias)[(uint64_t)channel * p.bias_stride];
    const float mean = ((const float *)p.mean)[(uint64_t)channel * p.mean_stride];
    const float inverse_stddev =
        ((const float *)p.inverse_stddev)[(uint64_t)channel * p.inverse_stride];
    ((float *)p.y)[y_offset] = scale * ((x - mean) * inverse_stddev) + bias;
  }
}
