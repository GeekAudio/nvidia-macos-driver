#include "norm_backward_abi.h"

#define DEVICE static __attribute__((device, always_inline)) inline

DEVICE uint64_t tensor_offset(const nvk_cudnn_norm_backward_params &p,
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

DEVICE uint64_t statistic_offset(const nvk_cudnn_norm_backward_params &p,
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

DEVICE bool supported_storage_type(uint32_t type) {
  return type == NVK_CUDNN_NORM_BACKWARD_FLOAT ||
         type == NVK_CUDNN_NORM_BACKWARD_HALF ||
         type == NVK_CUDNN_NORM_BACKWARD_BFLOAT16;
}

DEVICE float load_value(uint64_t address, uint64_t offset, uint32_t type) {
  if (type == NVK_CUDNN_NORM_BACKWARD_FLOAT)
    return ((const float *)address)[offset];
  const uint16_t bits = ((const uint16_t *)address)[offset];
  float value;
  if (type == NVK_CUDNN_NORM_BACKWARD_HALF)
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
  else
    asm("cvt.f32.bf16 %0, %1;" : "=f"(value) : "h"(bits));
  return value;
}

DEVICE void store_value(uint64_t address, uint64_t offset, uint32_t type,
                        float value) {
  if (type == NVK_CUDNN_NORM_BACKWARD_FLOAT) {
    ((float *)address)[offset] = value;
    return;
  }
  uint16_t bits;
  if (type == NVK_CUDNN_NORM_BACKWARD_HALF)
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value));
  else
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(value));
  ((uint16_t *)address)[offset] = bits;
}

DEVICE float reduce_sum(float value, float *scratch) {
  const unsigned lane = threadIdx.x;
  scratch[lane] = value;
  __syncthreads();
  for (unsigned step = NVK_CUDNN_NORM_BACKWARD_THREADS / 2; step;
       step >>= 1) {
    if (lane < step)
      scratch[lane] += scratch[lane + step];
    __syncthreads();
  }
  const float sum = scratch[0];
  __syncthreads();
  return sum;
}

DEVICE bool valid_parameters(const nvk_cudnn_norm_backward_params &p) {
  const unsigned valid_axes = p.rank <= 5 ? ((1u << p.rank) - 1u) : 0u;
  if (p.rank < 2 || p.rank > 5 || !p.axes || (p.axes & ~valid_axes) ||
      !p.rows || !p.elements || p.is_rms > 1 ||
      !p.addresses[NVK_CUDNN_NORM_BACKWARD_X] ||
      !p.addresses[NVK_CUDNN_NORM_BACKWARD_DY] ||
      !p.addresses[NVK_CUDNN_NORM_BACKWARD_INV_STDDEV] ||
      p.types[NVK_CUDNN_NORM_BACKWARD_MEAN] !=
          NVK_CUDNN_NORM_BACKWARD_FLOAT ||
      p.types[NVK_CUDNN_NORM_BACKWARD_INV_STDDEV] !=
          NVK_CUDNN_NORM_BACKWARD_FLOAT)
    return false;
  if (!p.is_rms && !p.addresses[NVK_CUDNN_NORM_BACKWARD_MEAN])
    return false;
  for (unsigned axis = 0; axis < p.rank; ++axis)
    if (!p.dims[axis])
      return false;
  if (!supported_storage_type(p.types[NVK_CUDNN_NORM_BACKWARD_X]) ||
      !supported_storage_type(p.types[NVK_CUDNN_NORM_BACKWARD_DY]))
    return false;
  if (p.addresses[NVK_CUDNN_NORM_BACKWARD_SCALE] &&
      !supported_storage_type(p.types[NVK_CUDNN_NORM_BACKWARD_SCALE]))
    return false;
  if (p.addresses[NVK_CUDNN_NORM_BACKWARD_DX] &&
      !supported_storage_type(p.types[NVK_CUDNN_NORM_BACKWARD_DX]))
    return false;
  if (p.addresses[NVK_CUDNN_NORM_BACKWARD_DSCALE] &&
      !supported_storage_type(p.types[NVK_CUDNN_NORM_BACKWARD_DSCALE]))
    return false;
  if (p.addresses[NVK_CUDNN_NORM_BACKWARD_DBIAS] &&
      !supported_storage_type(p.types[NVK_CUDNN_NORM_BACKWARD_DBIAS]))
    return false;
  return true;
}

DEVICE float load_inverse_stddev(const nvk_cudnn_norm_backward_params &p,
                                 uint64_t row) {
  const uint64_t offset = statistic_offset(
      p, NVK_CUDNN_NORM_BACKWARD_INV_STDDEV, row);
  return ((const float *)p.addresses[NVK_CUDNN_NORM_BACKWARD_INV_STDDEV])[
      offset];
}

DEVICE float load_mean(const nvk_cudnn_norm_backward_params &p,
                       uint64_t row) {
  if (p.is_rms)
    return 0.0f;
  const uint64_t offset = statistic_offset(
      p, NVK_CUDNN_NORM_BACKWARD_MEAN, row);
  return ((const float *)p.addresses[NVK_CUDNN_NORM_BACKWARD_MEAN])[offset];
}

DEVICE float normalized_value(const nvk_cudnn_norm_backward_params &p,
                              uint64_t row, uint64_t element,
                              float mean, float inverse_stddev) {
  const uint64_t offset = tensor_offset(
      p, NVK_CUDNN_NORM_BACKWARD_X, row, element);
  const float x = load_value(p.addresses[NVK_CUDNN_NORM_BACKWARD_X], offset,
                             p.types[NVK_CUDNN_NORM_BACKWARD_X]);
  return (p.is_rms ? x : x - mean) * inverse_stddev;
}

DEVICE float scaled_gradient(const nvk_cudnn_norm_backward_params &p,
                             uint64_t row, uint64_t element) {
  const uint64_t dy_offset = tensor_offset(
      p, NVK_CUDNN_NORM_BACKWARD_DY, row, element);
  float gradient = load_value(p.addresses[NVK_CUDNN_NORM_BACKWARD_DY],
                              dy_offset,
                              p.types[NVK_CUDNN_NORM_BACKWARD_DY]);
  if (p.addresses[NVK_CUDNN_NORM_BACKWARD_SCALE]) {
    const uint64_t scale_offset = tensor_offset(
        p, NVK_CUDNN_NORM_BACKWARD_SCALE, row, element);
    gradient *= load_value(p.addresses[NVK_CUDNN_NORM_BACKWARD_SCALE],
                           scale_offset,
                           p.types[NVK_CUDNN_NORM_BACKWARD_SCALE]);
  }
  return gradient;
}

DEVICE uint64_t affine_feature_count(
    const nvk_cudnn_norm_backward_params &p, unsigned role) {
  uint64_t count = 1;
  for (unsigned axis = 0; axis < p.rank; ++axis)
    if ((p.axes & (1u << axis)) && p.strides[role][axis] != 0)
      count *= p.dims[axis];
  return count;
}

DEVICE uint64_t affine_folded_count(
    const nvk_cudnn_norm_backward_params &p, unsigned role) {
  uint64_t count = 1;
  for (unsigned axis = 0; axis < p.rank; ++axis)
    if ((p.axes & (1u << axis)) && p.strides[role][axis] == 0)
      count *= p.dims[axis];
  return count;
}

DEVICE bool affine_broadcasts_rows(
    const nvk_cudnn_norm_backward_params &p, unsigned role) {
  for (unsigned axis = 0; axis < p.rank; ++axis)
    if (!(p.axes & (1u << axis)) && p.dims[axis] > 1 &&
        p.strides[role][axis] != 0)
      return false;
  return true;
}

DEVICE uint64_t affine_element(const nvk_cudnn_norm_backward_params &p,
                               unsigned role, uint64_t feature,
                               uint64_t folded_feature) {
  uint64_t element = 0;
  for (unsigned axis = 0; axis < p.rank; ++axis) {
    if (!(p.axes & (1u << axis)))
      continue;
    uint64_t *index = p.strides[role][axis] == 0 ? &folded_feature : &feature;
    const uint64_t coordinate = *index % p.dims[axis];
    *index /= p.dims[axis];
    element = element * p.dims[axis] + coordinate;
  }
  return element;
}

DEVICE float affine_reduce(const nvk_cudnn_norm_backward_params &p,
                           unsigned role, uint64_t feature,
                           float *scratch) {
  const uint64_t folded_features = affine_folded_count(p, role);
  const uint64_t total = (uint64_t)p.rows * folded_features;
  float local_sum = 0.0f;
  for (uint64_t item = threadIdx.x; item < total;
       item += blockDim.x) {
    const uint64_t row = item / folded_features;
    const uint64_t folded_feature = item % folded_features;
    const uint64_t element = affine_element(
        p, role, feature, folded_feature);
    const float mean = load_mean(p, row);
    const float inverse_stddev = load_inverse_stddev(p, row);
    const float dy = load_value(
        p.addresses[NVK_CUDNN_NORM_BACKWARD_DY],
        tensor_offset(p, NVK_CUDNN_NORM_BACKWARD_DY, row, element),
        p.types[NVK_CUDNN_NORM_BACKWARD_DY]);
    if (role == NVK_CUDNN_NORM_BACKWARD_DSCALE) {
      const float xhat = normalized_value(p, row, element, mean,
                                          inverse_stddev);
      local_sum += dy * xhat;
    } else {
      local_sum += dy;
    }
  }
  return reduce_sum(local_sum, scratch);
}

DEVICE void store_affine_result(const nvk_cudnn_norm_backward_params &p,
                                unsigned role, uint64_t feature,
                                float value) {
  const uint64_t element = affine_element(p, role, feature, 0);
  const uint64_t offset = tensor_offset(p, role, 0, element);
  store_value(p.addresses[role], offset, p.types[role], value);
}

extern "C" __global__ void
nvk_cudnn_norm_backward_data(nvk_cudnn_norm_backward_params p) {
  __attribute__((shared)) float scratch[NVK_CUDNN_NORM_BACKWARD_THREADS];
  const uint64_t row = blockIdx.x;
  if (blockDim.x != NVK_CUDNN_NORM_BACKWARD_THREADS ||
      !p.addresses[NVK_CUDNN_NORM_BACKWARD_DX] || !valid_parameters(p) ||
      row >= p.rows)
    return;

  float local_gradient_sum = 0.0f;
  float local_gradient_xhat_sum = 0.0f;
  const float mean = load_mean(p, row);
  const float inverse_stddev = load_inverse_stddev(p, row);
  for (uint64_t element = threadIdx.x; element < p.elements;
       element += blockDim.x) {
    const float gradient = scaled_gradient(p, row, element);
    const float xhat = normalized_value(p, row, element, mean,
                                        inverse_stddev);
    local_gradient_sum += gradient;
    local_gradient_xhat_sum += gradient * xhat;
  }
  const float gradient_sum = reduce_sum(local_gradient_sum, scratch);
  const float gradient_xhat_sum = reduce_sum(local_gradient_xhat_sum, scratch);
  const float mean_gradient = gradient_sum / (float)p.elements;
  const float mean_gradient_xhat = gradient_xhat_sum / (float)p.elements;

  for (uint64_t element = threadIdx.x; element < p.elements;
       element += blockDim.x) {
    const float gradient = scaled_gradient(p, row, element);
    const float xhat = normalized_value(p, row, element, mean,
                                        inverse_stddev);
    float derivative = gradient - xhat * mean_gradient_xhat;
    if (!p.is_rms)
      derivative -= mean_gradient;
    derivative *= inverse_stddev;
    const uint64_t dx_offset = tensor_offset(
        p, NVK_CUDNN_NORM_BACKWARD_DX, row, element);
    store_value(p.addresses[NVK_CUDNN_NORM_BACKWARD_DX], dx_offset,
                p.types[NVK_CUDNN_NORM_BACKWARD_DX], derivative);
  }
}

extern "C" __global__ void
nvk_cudnn_norm_backward_affine(nvk_cudnn_norm_backward_params p) {
  __attribute__((shared)) float scratch[NVK_CUDNN_NORM_BACKWARD_THREADS];
  const uint64_t feature = blockIdx.x;
  if (blockDim.x != NVK_CUDNN_NORM_BACKWARD_THREADS ||
      (!p.addresses[NVK_CUDNN_NORM_BACKWARD_DSCALE] &&
       !p.addresses[NVK_CUDNN_NORM_BACKWARD_DBIAS]) ||
      !valid_parameters(p) || feature >= p.elements)
    return;

  const unsigned scale_role = NVK_CUDNN_NORM_BACKWARD_DSCALE;
  if (p.addresses[scale_role] &&
      affine_broadcasts_rows(p, scale_role) &&
      feature < affine_feature_count(p, scale_role)) {
    const float dscale = affine_reduce(p, scale_role, feature, scratch);
    if (threadIdx.x == 0)
      store_affine_result(p, scale_role, feature, dscale);
  }

  const unsigned bias_role = NVK_CUDNN_NORM_BACKWARD_DBIAS;
  if (p.addresses[bias_role] && affine_broadcasts_rows(p, bias_role) &&
      feature < affine_feature_count(p, bias_role)) {
    const float dbias = affine_reduce(p, bias_role, feature, scratch);
    if (threadIdx.x == 0)
      store_affine_result(p, bias_role, feature, dbias);
  }
}
