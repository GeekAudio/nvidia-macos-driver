#include "norm_forward_abi.h"

#define DEVICE static __attribute__((device, always_inline)) inline

DEVICE uint64_t tensor_offset(const nvk_cudnn_norm_forward_params &p,
                              unsigned role, uint64_t row,
                              uint64_t element) {
  uint64_t row_index = row;
  uint64_t element_index = element;
  uint64_t offset = 0;
  for (int axis = (int)p.rank - 1; axis >= 0; --axis) {
    const uint64_t dim = p.dims[axis];
    uint64_t coordinate;
    if (p.axes & (1u << axis)) {
      coordinate = element_index % dim;
      element_index /= dim;
    } else {
      coordinate = row_index % dim;
      row_index /= dim;
    }
    offset += coordinate * p.strides[role][axis];
  }
  return offset;
}

DEVICE uint64_t statistic_offset(const nvk_cudnn_norm_forward_params &p,
                                 unsigned role, uint64_t row) {
  uint64_t row_index = row;
  uint64_t offset = 0;
  for (int axis = (int)p.rank - 1; axis >= 0; --axis) {
    if (p.axes & (1u << axis))
      continue;
    const uint64_t dim = p.dims[axis];
    const uint64_t coordinate = row_index % dim;
    row_index /= dim;
    offset += coordinate * p.strides[role][axis];
  }
  return offset;
}

DEVICE float load_value(uint64_t address, uint64_t offset, uint32_t type) {
  if (type == NVK_CUDNN_NORM_FLOAT)
    return ((const float *)address)[offset];
  const uint16_t bits = ((const uint16_t *)address)[offset];
  float value;
  if (type == NVK_CUDNN_NORM_HALF)
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
  else
    asm("cvt.f32.bf16 %0, %1;" : "=f"(value) : "h"(bits));
  return value;
}

DEVICE void store_value(uint64_t address, uint64_t offset, uint32_t type,
                        float value) {
  if (type == NVK_CUDNN_NORM_FLOAT) {
    ((float *)address)[offset] = value;
    return;
  }
  uint16_t bits;
  if (type == NVK_CUDNN_NORM_HALF)
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value));
  else
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(value));
  ((uint16_t *)address)[offset] = bits;
}

DEVICE float reduce_sum(float value, float *scratch) {
  const unsigned lane = threadIdx.x;
  scratch[lane] = value;
  __syncthreads();
  for (unsigned step = NVK_CUDNN_NORM_FORWARD_THREADS / 2; step; step >>= 1) {
    if (lane < step)
      scratch[lane] += scratch[lane + step];
    __syncthreads();
  }
  const float sum = scratch[0];
  __syncthreads();
  return sum;
}

DEVICE float reciprocal_sqrt(float value) {
  float root, inverse;
  asm("sqrt.rn.f32 %0, %1;" : "=f"(root) : "f"(value));
  asm("div.rn.f32 %0, 1.0, %1;" : "=f"(inverse) : "f"(root));
  return inverse;
}

extern "C" __global__ void
nvk_cudnn_norm_forward(nvk_cudnn_norm_forward_params p) {
  __attribute__((shared)) float scratch[NVK_CUDNN_NORM_FORWARD_THREADS];
  const uint64_t row = blockIdx.x;
  const unsigned valid_axes = p.rank <= 5 ? ((1u << p.rank) - 1u) : 0u;
  if (blockDim.x != NVK_CUDNN_NORM_FORWARD_THREADS || p.rank < 2 ||
      p.rank > 5 || !p.axes || (p.axes & ~valid_axes) || !p.rows ||
      !p.elements || row >= p.rows || !p.addresses[NVK_CUDNN_NORM_X] ||
      !p.addresses[NVK_CUDNN_NORM_Y] || p.is_rms > 1 ||
      (p.types[0] != NVK_CUDNN_NORM_FLOAT &&
       p.types[0] != NVK_CUDNN_NORM_HALF &&
       p.types[0] != NVK_CUDNN_NORM_BFLOAT16) ||
      (p.types[1] != NVK_CUDNN_NORM_FLOAT &&
       p.types[1] != NVK_CUDNN_NORM_HALF &&
       p.types[1] != NVK_CUDNN_NORM_BFLOAT16) ||
      (p.addresses[NVK_CUDNN_NORM_SCALE] &&
       p.types[2] != NVK_CUDNN_NORM_FLOAT &&
       p.types[2] != NVK_CUDNN_NORM_HALF &&
       p.types[2] != NVK_CUDNN_NORM_BFLOAT16) ||
      (p.addresses[NVK_CUDNN_NORM_BIAS] &&
       p.types[3] != NVK_CUDNN_NORM_FLOAT &&
       p.types[3] != NVK_CUDNN_NORM_HALF &&
       p.types[3] != NVK_CUDNN_NORM_BFLOAT16))
    return;
  for (unsigned axis = 0; axis < p.rank; ++axis)
    if (!p.dims[axis])
      return;

  float local_sum = 0.0f;
  for (uint64_t element = threadIdx.x; element < p.elements;
       element += blockDim.x) {
    const uint64_t offset = tensor_offset(p, NVK_CUDNN_NORM_X, row, element);
    const float x = load_value(p.addresses[NVK_CUDNN_NORM_X], offset, p.types[0]);
    local_sum += p.is_rms ? x * x : x;
  }
  const float sum = reduce_sum(local_sum, scratch);
  const float mean = p.is_rms ? 0.0f : sum / (float)p.elements;

  float variance_sum;
  if (!p.is_rms) {
    float local_variance = 0.0f;
    for (uint64_t element = threadIdx.x; element < p.elements;
         element += blockDim.x) {
      const uint64_t offset = tensor_offset(p, NVK_CUDNN_NORM_X, row, element);
      const float delta = load_value(p.addresses[NVK_CUDNN_NORM_X], offset,
                                     p.types[0]) - mean;
      local_variance += delta * delta;
    }
    variance_sum = reduce_sum(local_variance, scratch);
  } else {
    variance_sum = sum;
  }
  const float inverse_stddev = reciprocal_sqrt(
      variance_sum / (float)p.elements + p.epsilon);

  if (threadIdx.x == 0) {
    const uint64_t mean_offset = statistic_offset(
        p, NVK_CUDNN_NORM_MEAN, row);
    const uint64_t inverse_offset = statistic_offset(
        p, NVK_CUDNN_NORM_INV_STDDEV, row);
    if (p.addresses[NVK_CUDNN_NORM_MEAN])
      ((float *)p.addresses[NVK_CUDNN_NORM_MEAN])[mean_offset] = mean;
    if (p.addresses[NVK_CUDNN_NORM_INV_STDDEV])
      ((float *)p.addresses[NVK_CUDNN_NORM_INV_STDDEV])[inverse_offset] =
          inverse_stddev;
  }

  for (uint64_t element = threadIdx.x; element < p.elements;
       element += blockDim.x) {
    const uint64_t x_offset = tensor_offset(p, NVK_CUDNN_NORM_X, row, element);
    const uint64_t y_offset = tensor_offset(p, NVK_CUDNN_NORM_Y, row, element);
    const float x = load_value(p.addresses[NVK_CUDNN_NORM_X], x_offset, p.types[0]);
    float value = (x - mean) * inverse_stddev;
    if (p.addresses[NVK_CUDNN_NORM_SCALE]) {
      const uint64_t scale_offset = tensor_offset(
          p, NVK_CUDNN_NORM_SCALE, row, element);
      value *= load_value(p.addresses[NVK_CUDNN_NORM_SCALE], scale_offset,
                          p.types[2]);
    }
    if (p.addresses[NVK_CUDNN_NORM_BIAS]) {
      const uint64_t bias_offset = tensor_offset(
          p, NVK_CUDNN_NORM_BIAS, row, element);
      value += load_value(p.addresses[NVK_CUDNN_NORM_BIAS], bias_offset,
                          p.types[3]);
    }
    store_value(p.addresses[NVK_CUDNN_NORM_Y], y_offset, p.types[1], value);
  }
}
