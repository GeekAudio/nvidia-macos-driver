#include "reduce_f32_abi.h"
#include "../cublaslt/gemm_device_helpers.h"

NVK_DEVICE_INLINE uint64_t nvk_cudnn_reduce_f32_offset(
    const uint32_t coordinates[NVK_CUDNN_REDUCE_RANK],
    const uint32_t strides[NVK_CUDNN_REDUCE_RANK]) {
  uint64_t offset = 0;
  for (uint32_t axis = 0; axis < NVK_CUDNN_REDUCE_RANK; ++axis)
    offset += (uint64_t)coordinates[axis] * strides[axis];
  return offset;
}

NVK_DEVICE_INLINE float nvk_cudnn_reduce_f32_abs(float value) {
  float result;
  asm volatile("abs.f32 %0, %1;" : "=f"(result) : "f"(value));
  return result;
}

NVK_DEVICE_INLINE float nvk_cudnn_reduce_f32_sqrt(float value) {
  float result;
  asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(result) : "f"(value));
  return result;
}

extern "C" __global__ void nvk_cudnn_reduce_f32_v3(
    const nvk_cudnn_reduce_f32_params params) {
  const nvk_cudnn_reduce_f32_params *p = &params;
  const uint64_t output_index =
      (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (output_index >= p->output_elements)
    return;

  uint32_t output_coordinates[NVK_CUDNN_REDUCE_RANK];
  uint64_t remaining_output = output_index;
  for (int axis = (int)NVK_CUDNN_REDUCE_RANK - 1; axis >= 0; --axis) {
    const uint32_t extent = p->y_dimensions[axis];
    output_coordinates[axis] = (uint32_t)(remaining_output % extent);
    remaining_output /= extent;
  }
  const uint64_t output_offset =
      nvk_cudnn_reduce_f32_offset(output_coordinates, p->y_strides);

  float accumulator = 0.0f;
  switch (p->operation) {
  case NVK_CUDNN_REDUCE_MUL:
    accumulator = 1.0f;
    break;
  case NVK_CUDNN_REDUCE_MIN:
    accumulator = __builtin_inff();
    break;
  case NVK_CUDNN_REDUCE_MAX:
    accumulator = -__builtin_inff();
    break;
  default:
    break;
  }

  uint64_t valid_count = 0;
  bool has_nan = false;
  bool has_candidate = false;
  /* Deterministic local policy: ties and propagated NaNs choose first flat. */
  uint32_t winner = UINT32_MAX;
  for (uint64_t reduction_index = 0;
       reduction_index < p->reduce_elements; ++reduction_index) {
    uint64_t remaining_reduction = reduction_index;
    uint32_t input_coordinates[NVK_CUDNN_REDUCE_RANK];
    for (int axis = (int)NVK_CUDNN_REDUCE_RANK - 1; axis >= 0; --axis) {
      const uint32_t reduced_extent = p->reduce_dimensions[axis];
      if (reduced_extent > 1) {
        input_coordinates[axis] =
            (uint32_t)(remaining_reduction % reduced_extent);
        remaining_reduction /= reduced_extent;
      } else {
        input_coordinates[axis] = output_coordinates[axis];
      }
    }
    const uint64_t input_offset =
        nvk_cudnn_reduce_f32_offset(input_coordinates, p->x_strides);
    const uint32_t input_type = p->storage_types & NVK_CUDNN_REDUCE_TYPE_MASK;
    const float source = nvk_gemm_load(p->x, input_offset, input_type);
    const float value = source;
    const bool is_minmax = p->operation == NVK_CUDNN_REDUCE_MIN ||
                           p->operation == NVK_CUDNN_REDUCE_MAX;
    if (value != value && is_minmax) {
      if (p->nan_propagation) {
        has_nan = true;
        winner = (uint32_t)reduction_index;
        break;
      }
      continue;
    }
    if (value != value && p->operation == NVK_CUDNN_REDUCE_AMAX) {
      has_nan = true;
      break;
    }

    if (p->operation == NVK_CUDNN_REDUCE_MIN ||
        p->operation == NVK_CUDNN_REDUCE_MAX) {
      ++valid_count;
      if (!has_candidate ||
          (p->operation == NVK_CUDNN_REDUCE_MIN && value < accumulator) ||
          (p->operation == NVK_CUDNN_REDUCE_MAX && value > accumulator)) {
        accumulator = value;
        winner = (uint32_t)reduction_index;
        has_candidate = true;
      }
      continue;
    }

    ++valid_count;
    switch (p->operation) {
    case NVK_CUDNN_REDUCE_ADD:
    case NVK_CUDNN_REDUCE_AVG:
      accumulator += value;
      break;
    case NVK_CUDNN_REDUCE_MUL:
      accumulator *= value;
      break;
    case NVK_CUDNN_REDUCE_MIN:
    case NVK_CUDNN_REDUCE_MAX:
      break;
    case NVK_CUDNN_REDUCE_AMAX: {
      const float magnitude = nvk_cudnn_reduce_f32_abs(value);
      if (magnitude > accumulator)
        accumulator = magnitude;
      break;
    }
    case NVK_CUDNN_REDUCE_NORM1:
      accumulator += nvk_cudnn_reduce_f32_abs(value);
      break;
    case NVK_CUDNN_REDUCE_NORM2:
      accumulator += value * value;
      break;
    default:
      break;
    }
  }

  if (has_nan) {
    accumulator = __builtin_nanf("");
  } else if (p->operation == NVK_CUDNN_REDUCE_AVG && valid_count != 0) {
    accumulator /= (float)valid_count;
  } else if (p->operation == NVK_CUDNN_REDUCE_NORM2) {
    accumulator = nvk_cudnn_reduce_f32_sqrt(accumulator);
  }

  const uint32_t output_type =
      (p->storage_types >> NVK_CUDNN_REDUCE_TYPE_SHIFT) &
      NVK_CUDNN_REDUCE_TYPE_MASK;
  /* cudnnReduceTensor defines C = alpha * reduce_op(A) + beta * C. */
  float output = p->alpha * accumulator;
  if (p->beta != 0.0f)
    output += p->beta * nvk_gemm_load(p->y, output_offset, output_type);
  nvk_gemm_store(p->y, output_offset, output_type, output);
  if (p->indices)
    ((uint32_t *)(uintptr_t)p->indices)[output_index] = winner;
}
