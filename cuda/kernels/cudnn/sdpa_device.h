#ifndef NVK_CUDNN_SDPA_DEVICE_H
#define NVK_CUDNN_SDPA_DEVICE_H

#include "sdpa_forward_abi.h"

#define DEVICE static __attribute__((device, always_inline)) inline

DEVICE uint64_t row_offset(const nvk_cudnn_sdpa_forward_params &p,
                           unsigned tensor, uint64_t batch, unsigned head,
                           unsigned token) {
  return batch * p.strides[tensor][0] + head * p.strides[tensor][1] +
      token * p.strides[tensor][2];
}

DEVICE float load_value(uint64_t address, uint64_t offset, uint32_t type) {
  if (type == 0) // CUDNN_DATA_FLOAT
    return ((const float *)address)[offset];
  const uint16_t bits = ((const uint16_t *)address)[offset];
  float value;
  if (type == 2) // CUDNN_DATA_HALF
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
  else
    asm("cvt.f32.bf16 %0, %1;" : "=f"(value) : "h"(bits));
  return value;
}

DEVICE void store_value(uint64_t address, uint64_t offset, uint32_t type,
                        float value) {
  if (type == 0) {
    ((float *)address)[offset] = value;
    return;
  }
  uint16_t bits;
  if (type == 2)
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value));
  else
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(value));
  ((uint16_t *)address)[offset] = bits;
}

DEVICE unsigned sequence_length(uint64_t address, uint64_t stride, uint32_t type,
                                uint64_t batch, unsigned capacity, unsigned host_length) {
  if (!address)
    return host_length < capacity ? host_length : capacity;
  const uint64_t offset = batch * stride;
  const int64_t length = type == 4 // CUDNN_DATA_INT32
      ? ((const int32_t *)address)[offset] : ((const int64_t *)address)[offset];
  return length <= 0 ? 0u : length < capacity ? (unsigned)length : capacity;
}

DEVICE unsigned padding_length(const nvk_cudnn_sdpa_forward_params &p,
                               unsigned index, uint64_t batch, unsigned capacity) {
  return sequence_length(p.length_addresses[index], p.length_batch_strides[index],
                         p.length_types[index], batch, capacity, capacity);
}

DEVICE int64_t band_shift(const nvk_cudnn_sdpa_forward_params &p,
                          const nvk_cudnn_sdpa_band &band, uint64_t batch) {
  if (!band.shifted)
    return 0;
  const auto &q = band.lengths[0];
  const auto &kv = band.lengths[1];
  const int64_t q_length = sequence_length(q.address, q.batch_stride, q.type,
                                           batch, p.query_length, q.host_length);
  const int64_t kv_length = sequence_length(kv.address, kv.batch_stride, kv.type,
                                            batch, p.kv_length, kv.host_length);
  return kv_length - q_length;
}

DEVICE float exp_value(float value) {
  float result;
  asm("ex2.approx.f32 %0, %1;" : "=f"(result) : "f"(value * 1.4426950408889634f));
  return result;
}

struct KeyRange {
  uint64_t first, last;
};

DEVICE KeyRange key_range(const nvk_cudnn_sdpa_forward_params &p,
                          uint64_t batch, unsigned query) {
  const int64_t keys = query < padding_length(p, 0, batch, p.query_length)
      ? padding_length(p, 1, batch, p.kv_length) : 0u;
  const auto &left = p.bands[NVK_SDPA_BAND_LEFT];
  const auto &right = p.bands[NVK_SDPA_BAND_RIGHT];
  // The left comparison is strict. The right comparison includes the diagonal.
  const int64_t lower = left.present ? query + band_shift(p, left, batch) - left.bound + 1 : 0;
  const int64_t upper = right.present ? query + band_shift(p, right, batch) + right.bound + 1 : keys;
  const uint64_t first = lower > 0 ? (uint64_t)lower : 0;
  const int64_t end = upper < keys ? upper : keys;
  const uint64_t last = end > 0 ? (uint64_t)end : 0;
  return {first, last};
}

DEVICE float attention_scale(const nvk_cudnn_sdpa_forward_params &p) {
  float scale = p.host_scale;
  if (p.device_scale)
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(scale) : "l"(p.device_scale));
  return scale;
}

#endif
