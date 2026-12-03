#include "fft_causal_conv1d_f32_abi.h"

#include <stdint.h>

static __attribute__((device, always_inline)) inline uint64_t
nvk_fft_causal_grid_stride(void) {
  return (uint64_t)gridDim.x * blockDim.x;
}

static __attribute__((device, always_inline)) inline float
nvk_fft_causal_half_to_float(uint16_t half) {
  const uint32_t sign = (uint32_t)(half & 0x8000u) << 16;
  uint32_t exponent = (half >> 10) & 0x1fu;
  uint32_t fraction = half & 0x03ffu;
  uint32_t bits;
  if (exponent == 0) {
    if (fraction == 0) {
      bits = sign;
    } else {
      int shift = 0;
      while ((fraction & 0x0400u) == 0) {
        fraction <<= 1;
        ++shift;
      }
      fraction &= 0x03ffu;
      bits = sign | ((uint32_t)(127 - 14 - shift) << 23) |
             (fraction << 13);
    }
  } else if (exponent == 0x1fu) {
    bits = sign | 0x7f800000u | (fraction << 13);
  } else {
    bits = sign | ((exponent + 112u) << 23) | (fraction << 13);
  }
  union { uint32_t bits; float value; } converted = {bits};
  return converted.value;
}

static __attribute__((device, always_inline)) inline uint16_t
nvk_fft_causal_float_to_half(float value) {
  union { uint32_t bits; float value; } source = {0};
  source.value = value;
  const uint32_t sign = (source.bits >> 16) & 0x8000u;
  const uint32_t exponent = (source.bits >> 23) & 0xffu;
  uint32_t fraction = source.bits & 0x007fffffu;
  if (exponent == 0xffu) {
    if (fraction == 0)
      return (uint16_t)(sign | 0x7c00u);
    uint32_t payload = fraction >> 13;
    if (payload == 0)
      payload = 1;
    return (uint16_t)(sign | 0x7c00u | payload);
  }

  int half_exponent = (int)exponent - 127 + 15;
  if (half_exponent >= 31)
    return (uint16_t)(sign | 0x7c00u);
  if (half_exponent <= 0) {
    if (half_exponent < -10)
      return (uint16_t)sign;
    fraction |= 0x00800000u;
    const int shift = 14 - half_exponent;
    const uint32_t rounded = fraction >> shift;
    const uint32_t remainder = fraction & ((1u << shift) - 1u);
    const uint32_t halfway = 1u << (shift - 1);
    uint32_t result = rounded;
    if (remainder > halfway ||
        (remainder == halfway && (rounded & 1u) != 0))
      ++result;
    return (uint16_t)(sign | result);
  }

  uint32_t half_fraction = fraction >> 13;
  const uint32_t remainder = fraction & 0x1fffu;
  if (remainder > 0x1000u ||
      (remainder == 0x1000u && (half_fraction & 1u) != 0)) {
    ++half_fraction;
    if (half_fraction == 0x0400u) {
      half_fraction = 0;
      ++half_exponent;
      if (half_exponent >= 31)
        return (uint16_t)(sign | 0x7c00u);
    }
  }
  return (uint16_t)(sign | ((uint32_t)half_exponent << 10) | half_fraction);
}

static __attribute__((device, always_inline)) inline float
nvk_fft_causal_bfloat16_to_float(uint16_t bfloat16) {
  union { uint32_t bits; float value; } converted = {
      (uint32_t)bfloat16 << 16};
  return converted.value;
}

static __attribute__((device, always_inline)) inline uint16_t
nvk_fft_causal_float_to_bfloat16(float value) {
  union { uint32_t bits; float value; } source = {0};
  source.value = value;
  const uint32_t exponent = source.bits & 0x7f800000u;
  const uint32_t fraction = source.bits & 0x007fffffu;
  if (exponent == 0x7f800000u && fraction != 0) {
    uint16_t result = (uint16_t)(source.bits >> 16);
    if ((result & 0x007fu) == 0)
      result |= 1u;
    return result;
  }
  source.bits += 0x7fffu + ((source.bits >> 16) & 1u);
  return (uint16_t)(source.bits >> 16);
}

static __attribute__((device, always_inline)) inline float
nvk_fft_causal_load_f32_storage(uint64_t address, uint64_t index,
                                uint32_t data_type) {
  if (data_type == NVK_FFT_CUDNN_DATA_HALF)
    return nvk_fft_causal_half_to_float(
        ((const uint16_t *)(uintptr_t)address)[index]);
  if (data_type == NVK_FFT_CUDNN_DATA_BFLOAT16)
    return nvk_fft_causal_bfloat16_to_float(
        ((const uint16_t *)(uintptr_t)address)[index]);
  return ((const float *)(uintptr_t)address)[index];
}

static __attribute__((device, always_inline)) inline void
nvk_fft_causal_store_f32_storage(uint64_t address, uint64_t index,
                                 uint32_t data_type, float value) {
  if (data_type == NVK_FFT_CUDNN_DATA_HALF) {
    ((uint16_t *)(uintptr_t)address)[index] =
        nvk_fft_causal_float_to_half(value);
  } else if (data_type == NVK_FFT_CUDNN_DATA_BFLOAT16) {
    ((uint16_t *)(uintptr_t)address)[index] =
        nvk_fft_causal_float_to_bfloat16(value);
  } else {
    ((float *)(uintptr_t)address)[index] = value;
  }
}

extern "C" __global__ void
nvk_cudnn_fft_causal_conv1d_prepare_filter_f32_v1(
    const nvk_cudnn_fft_causal_conv1d_params params) {
  const uint64_t count = params.fft_len;
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = nvk_fft_causal_grid_stride();
  float *padded = (float *)(uintptr_t)params.filter_padded;
  for (uint64_t index = first; index < count; index += step) {
    padded[index] = index < params.kernel_size
                        ? nvk_fft_causal_load_f32_storage(
                              params.weight,
                              (uint64_t)params.channel * params.kernel_size +
                                  index,
                              params.data_type)
                        : 0.0f;
  }
}

extern "C" __global__ void
nvk_cudnn_fft_causal_conv1d_prepare_tiles_f32_v1(
    const nvk_cudnn_fft_causal_conv1d_params params) {
  const uint64_t count = (uint64_t)params.batch * params.tile_count *
                         params.fft_len;
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = nvk_fft_causal_grid_stride();
  float *tiles = (float *)(uintptr_t)params.input_tiles;
  for (uint64_t index = first; index < count; index += step) {
    const uint32_t offset = (uint32_t)(index % params.fft_len);
    const uint64_t tile = index / params.fft_len;
    const uint32_t time_tile = (uint32_t)(tile % params.tile_count);
    const uint32_t n = (uint32_t)(tile / params.tile_count);
    if (offset < params.kernel_size) {
      const uint64_t input_index =
          ((uint64_t)n * params.dim + params.channel) * params.seq_len +
          (uint64_t)time_tile * params.kernel_size + offset;
      tiles[index] = nvk_fft_causal_load_f32_storage(
          params.x, input_index, params.data_type);
    } else {
      tiles[index] = 0.0f;
    }
  }
}

extern "C" __global__ void nvk_cudnn_fft_causal_conv1d_multiply_f32_v1(
    const nvk_cudnn_fft_causal_conv1d_params params) {
  const uint64_t half_len = (uint64_t)params.kernel_size + 1u;
  const uint64_t count =
      (uint64_t)params.batch * params.tile_count * half_len;
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = nvk_fft_causal_grid_stride();
  nvk_cudnn_fft_causal_complex_f32 *spectrum =
      (nvk_cudnn_fft_causal_complex_f32 *)(uintptr_t)params.input_spectrum;
  const nvk_cudnn_fft_causal_complex_f32 *filter =
      (const nvk_cudnn_fft_causal_complex_f32 *)(uintptr_t)
          params.filter_spectrum;
  for (uint64_t index = first; index < count; index += step) {
    const nvk_cudnn_fft_causal_complex_f32 a = spectrum[index];
    const nvk_cudnn_fft_causal_complex_f32 b = filter[index % half_len];
    spectrum[index].x = a.x * b.x - a.y * b.y;
    spectrum[index].y = a.x * b.y + a.y * b.x;
  }
}

extern "C" __global__ void nvk_cudnn_fft_causal_conv1d_combine_f32_v1(
    const nvk_cudnn_fft_causal_conv1d_params params) {
  const uint64_t count = (uint64_t)params.batch * params.seq_len;
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = nvk_fft_causal_grid_stride();
  const float *tiles = (const float *)(uintptr_t)params.convolution_tiles;
  const float scale = 1.0f / (float)params.fft_len;
  for (uint64_t index = first; index < count; index += step) {
    const uint32_t t = (uint32_t)(index % params.seq_len);
    const uint32_t n = (uint32_t)(index / params.seq_len);
    const uint32_t tile = t / params.kernel_size;
    const uint32_t offset = t % params.kernel_size;
    const uint64_t tile_base =
        ((uint64_t)n * params.tile_count + tile) * params.fft_len;
    float value = tiles[tile_base + offset];
    if (tile > 0)
      value += tiles[tile_base - params.fft_len + offset + params.kernel_size];
    const uint64_t output_index =
        ((uint64_t)n * params.dim + params.channel) * params.seq_len + t;
    nvk_fft_causal_store_f32_storage(
        params.y, output_index, params.data_type, value * scale);
  }
}

typedef struct nvk_cudnn_fft_causal_complex_f64 {
  double x;
  double y;
} nvk_cudnn_fft_causal_complex_f64;

extern "C" __global__ void
nvk_cudnn_fft_causal_conv1d_prepare_filter_f64_v1(
    const nvk_cudnn_fft_causal_conv1d_params params) {
  const uint64_t count = params.fft_len;
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = nvk_fft_causal_grid_stride();
  const double *weight = (const double *)(uintptr_t)params.weight;
  double *padded = (double *)(uintptr_t)params.filter_padded;
  for (uint64_t index = first; index < count; index += step) {
    padded[index] = index < params.kernel_size
                        ? weight[(uint64_t)params.channel * params.kernel_size +
                                 index]
                        : 0.0;
  }
}

extern "C" __global__ void
nvk_cudnn_fft_causal_conv1d_prepare_tiles_f64_v1(
    const nvk_cudnn_fft_causal_conv1d_params params) {
  const uint64_t count = (uint64_t)params.batch * params.tile_count *
                         params.fft_len;
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = nvk_fft_causal_grid_stride();
  const double *x = (const double *)(uintptr_t)params.x;
  double *tiles = (double *)(uintptr_t)params.input_tiles;
  for (uint64_t index = first; index < count; index += step) {
    const uint32_t offset = (uint32_t)(index % params.fft_len);
    const uint64_t tile = index / params.fft_len;
    const uint32_t time_tile = (uint32_t)(tile % params.tile_count);
    const uint32_t n = (uint32_t)(tile / params.tile_count);
    if (offset < params.kernel_size) {
      const uint64_t input_index =
          ((uint64_t)n * params.dim + params.channel) * params.seq_len +
          (uint64_t)time_tile * params.kernel_size + offset;
      tiles[index] = x[input_index];
    } else {
      tiles[index] = 0.0;
    }
  }
}

extern "C" __global__ void
nvk_cudnn_fft_causal_conv1d_multiply_f64_v1(
    const nvk_cudnn_fft_causal_conv1d_params params) {
  const uint64_t half_len = (uint64_t)params.kernel_size + 1u;
  const uint64_t count =
      (uint64_t)params.batch * params.tile_count * half_len;
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = nvk_fft_causal_grid_stride();
  nvk_cudnn_fft_causal_complex_f64 *spectrum =
      (nvk_cudnn_fft_causal_complex_f64 *)(uintptr_t)params.input_spectrum;
  const nvk_cudnn_fft_causal_complex_f64 *filter =
      (const nvk_cudnn_fft_causal_complex_f64 *)(uintptr_t)
          params.filter_spectrum;
  for (uint64_t index = first; index < count; index += step) {
    const nvk_cudnn_fft_causal_complex_f64 a = spectrum[index];
    const nvk_cudnn_fft_causal_complex_f64 b = filter[index % half_len];
    spectrum[index].x = a.x * b.x - a.y * b.y;
    spectrum[index].y = a.x * b.y + a.y * b.x;
  }
}

extern "C" __global__ void
nvk_cudnn_fft_causal_conv1d_combine_f64_v1(
    const nvk_cudnn_fft_causal_conv1d_params params) {
  const uint64_t count = (uint64_t)params.batch * params.seq_len;
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = nvk_fft_causal_grid_stride();
  const double *tiles = (const double *)(uintptr_t)params.convolution_tiles;
  const double scale = 1.0 / (double)params.fft_len;
  double *y = (double *)(uintptr_t)params.y;
  for (uint64_t index = first; index < count; index += step) {
    const uint32_t t = (uint32_t)(index % params.seq_len);
    const uint32_t n = (uint32_t)(index / params.seq_len);
    const uint32_t tile = t / params.kernel_size;
    const uint32_t offset = t % params.kernel_size;
    const uint64_t tile_base =
        ((uint64_t)n * params.tile_count + tile) * params.fft_len;
    double value = tiles[tile_base + offset];
    if (tile > 0)
      value += tiles[tile_base - params.fft_len + offset + params.kernel_size];
    const uint64_t output_index =
        ((uint64_t)n * params.dim + params.channel) * params.seq_len + t;
    y[output_index] = value * scale;
  }
}
