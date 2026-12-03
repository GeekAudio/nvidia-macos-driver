#include "b2b_causal_conv1d_f32_abi.h"

#define DEVICE static __attribute__((device, always_inline)) inline

DEVICE float unpack(uint16_t bits, uint32_t type) {
  float value;
  if (type == NVK_B2B_HALF)
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
  else
    asm("cvt.f32.bf16 %0, %1;" : "=f"(value) : "h"(bits));
  return value;
}

template <typename T>
DEVICE T load(uint64_t address, uint64_t index, uint32_t type) {
  if (sizeof(T) == sizeof(double) || type == NVK_B2B_FLOAT)
    return ((const T *)(uintptr_t)address)[index];
  return unpack(((const uint16_t *)(uintptr_t)address)[index], type);
}

template <typename T>
DEVICE void store(uint64_t address, uint64_t index, uint32_t type, T value) {
  if (sizeof(T) == sizeof(double) || type == NVK_B2B_FLOAT) {
    ((T *)(uintptr_t)address)[index] = value;
    return;
  }
  uint16_t bits;
  if (type == NVK_B2B_HALF)
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"((float)value));
  else
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"((float)value));
  ((uint16_t *)(uintptr_t)address)[index] = bits;
}

DEVICE uint64_t first_thread() {
  return (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
}

DEVICE uint64_t thread_stride() {
  return (uint64_t)gridDim.x * blockDim.x;
}

DEVICE uint64_t samples(const nvk_cudnn_b2b_causal_conv1d_params &p) {
  return (uint64_t)p.batch * p.dim * p.seq_len;
}

template <typename T>
DEVICE T projection(const nvk_cudnn_b2b_causal_conv1d_params &p,
                    uint64_t batch_channel, uint32_t branch, uint32_t time) {
  const uint64_t input = (batch_channel * 3 + branch) * p.seq_len;
  const uint64_t filter = (batch_channel % p.dim * 3 + branch) * p.kernel_size_proj;
  T result = 0;
  for (uint32_t lag = 0; lag < p.kernel_size_proj && lag <= time; ++lag) {
    const uint32_t tap = p.kernel_size_proj - 1 - lag;
    result += load<T>(p.x, input + time - lag, p.type) *
              load<T>(p.weights_proj, filter + tap, p.type);
  }
  return result;
}

template <typename T>
DEVICE T gate(const nvk_cudnn_b2b_causal_conv1d_params &p,
              uint64_t batch_channel, uint32_t time) {
  return projection<T>(p, batch_channel, 1, time) *
         projection<T>(p, batch_channel, 2, time);
}

template <typename T>
DEVICE void forward(const nvk_cudnn_b2b_causal_conv1d_params &p) {
  const uint64_t count = samples(p);
  for (uint64_t index = first_thread(); index < count; index += thread_stride()) {
    const uint64_t batch_channel = index / p.seq_len;
    const uint32_t channel = batch_channel % p.dim;
    const uint32_t time = index % p.seq_len;
    T mixed = 0;
    for (uint32_t lag = 0; lag < p.kernel_size_mixer && lag <= time; ++lag) {
      const uint32_t tap = p.kernel_size_mixer - 1 - lag;
      mixed += gate<T>(p, batch_channel, time - lag) *
          load<T>(p.weights_mixer, (uint64_t)channel * p.kernel_size_mixer + tap,
                  p.type);
    }
    const T intermediate = mixed +
        load<T>(p.skip_bias, channel, p.type) * gate<T>(p, batch_channel, time);
    store<T>(p.y, index, p.type, intermediate);
    store<T>(p.y_gated, index, p.type,
             intermediate * projection<T>(p, batch_channel, 0, time));
  }
}

template <typename T>
DEVICE void prepare_gradients(const nvk_cudnn_b2b_causal_backward_params &p) {
  const auto &f = p.forward;
  const uint64_t count = samples(f);
  T *scratch = (T *)(uintptr_t)p.scratch;
  for (uint64_t index = first_thread(); index < count; index += thread_stride()) {
    const uint64_t batch_channel = index / f.seq_len;
    const uint32_t time = index % f.seq_len;
    scratch[index] = projection<T>(f, batch_channel, 1, time);
    scratch[count + index] = projection<T>(f, batch_channel, 2, time);
    scratch[2 * count + index] =
        load<T>(p.dy, index, f.type) * projection<T>(f, batch_channel, 0, time);
  }
}

template <typename T>
DEVICE void propagate_mixer(const nvk_cudnn_b2b_causal_backward_params &p) {
  const auto &f = p.forward;
  const uint64_t count = samples(f);
  T *scratch = (T *)(uintptr_t)p.scratch;
  const T *dmixed = scratch + 2 * count;
  for (uint64_t index = first_thread(); index < count; index += thread_stride()) {
    const uint32_t channel = index / f.seq_len % f.dim;
    const uint32_t remaining = f.seq_len - index % f.seq_len;
    T dgate = load<T>(f.skip_bias, channel, f.type) * dmixed[index];
    for (uint32_t lag = 0; lag < f.kernel_size_mixer && lag < remaining; ++lag) {
      const uint32_t tap = f.kernel_size_mixer - 1 - lag;
      dgate += dmixed[index + lag] *
          load<T>(f.weights_mixer, (uint64_t)channel * f.kernel_size_mixer + tap,
                  f.type);
    }
    scratch[3 * count + index] = dgate * scratch[count + index];
    scratch[4 * count + index] = dgate * scratch[index];
  }
}

template <typename T>
DEVICE T projection_gradient(const nvk_cudnn_b2b_causal_backward_params &p,
                             const T *scratch, uint64_t count, uint64_t index,
                             uint32_t branch) {
  if (branch == 0)
    return load<T>(p.dy, index, p.forward.type) *
           load<T>(p.forward.y, index, p.forward.type);
  return scratch[(2 + branch) * count + index];
}

template <typename T>
DEVICE void input_gradient(const nvk_cudnn_b2b_causal_backward_params &p) {
  const auto &f = p.forward;
  const uint64_t count = samples(f);
  const T *scratch = (const T *)(uintptr_t)p.scratch;
  for (uint64_t index = first_thread(); index < 3 * count; index += thread_stride()) {
    const uint64_t row = index / f.seq_len;
    const uint32_t branch = row % 3;
    const uint32_t time = index % f.seq_len;
    const uint64_t output_index = row / 3 * f.seq_len + time;
    const uint64_t filter = (row % (3 * (uint64_t)f.dim)) * f.kernel_size_proj;
    T grad = 0;
    for (uint32_t lag = 0; lag < f.kernel_size_proj && lag < f.seq_len - time; ++lag) {
      const uint32_t tap = f.kernel_size_proj - 1 - lag;
      grad += projection_gradient(p, scratch, count, output_index + lag, branch) *
              load<T>(f.weights_proj, filter + tap, f.type);
    }
    store<T>(p.dx, index, f.type, grad);
  }
}

template <typename T>
DEVICE void parameter_gradients(const nvk_cudnn_b2b_causal_backward_params &p) {
  const auto &f = p.forward;
  const uint64_t count = samples(f);
  const T *scratch = (const T *)(uintptr_t)p.scratch;
  const uint32_t projection_taps = 3 * f.kernel_size_proj;
  const uint32_t parameters = projection_taps + f.kernel_size_mixer + 1;
  for (uint64_t index = first_thread(); index < (uint64_t)f.dim * parameters;
       index += thread_stride()) {
    const uint32_t channel = index / parameters;
    const uint32_t coefficient = index % parameters;
    T grad = 0;
    if (coefficient < projection_taps) {
      const uint32_t branch = coefficient / f.kernel_size_proj;
      const uint32_t lag = f.kernel_size_proj - 1 - coefficient % f.kernel_size_proj;
      for (uint32_t batch = 0; batch < f.batch; ++batch) {
        const uint64_t row = (uint64_t)batch * f.dim + channel;
        const uint64_t output = row * f.seq_len;
        const uint64_t input = (row * 3 + branch) * f.seq_len;
        for (uint32_t t = lag; t < f.seq_len; ++t) {
          grad += projection_gradient(p, scratch, count, output + t, branch) *
                  load<T>(f.x, input + t - lag, f.type);
        }
      }
      ((T *)(uintptr_t)p.dweights_proj)[(uint64_t)channel * projection_taps + coefficient] += grad;
    } else {
      const uint32_t tap = coefficient - projection_taps;
      const bool bias = tap == f.kernel_size_mixer;
      const uint32_t lag = bias ? 0 : f.kernel_size_mixer - 1 - tap;
      for (uint32_t batch = 0; batch < f.batch; ++batch) {
        const uint64_t row = ((uint64_t)batch * f.dim + channel) * f.seq_len;
        for (uint32_t t = lag; t < f.seq_len; ++t) {
          const uint64_t gate_index = row + t - lag;
          const T gate_value = scratch[gate_index] * scratch[count + gate_index];
          grad += scratch[2 * count + row + t] * gate_value;
        }
      }
      if (bias)
        ((T *)(uintptr_t)p.dskip_bias)[channel] += grad;
      else
        ((T *)(uintptr_t)p.dweights_mixer)[(uint64_t)channel * f.kernel_size_mixer + tap] += grad;
    }
  }
}

#define DEFINE_KERNELS(suffix, scalar) \
extern "C" __global__ void nvk_cudnn_b2b_causal_conv1d_forward_##suffix##_v1( \
    const nvk_cudnn_b2b_causal_conv1d_params p) { forward<scalar>(p); } \
extern "C" __global__ void nvk_cudnn_b2b_prepare_gradients_##suffix( \
    const nvk_cudnn_b2b_causal_backward_params p) { prepare_gradients<scalar>(p); } \
extern "C" __global__ void nvk_cudnn_b2b_propagate_mixer_##suffix( \
    const nvk_cudnn_b2b_causal_backward_params p) { propagate_mixer<scalar>(p); } \
extern "C" __global__ void nvk_cudnn_b2b_input_gradient_##suffix( \
    const nvk_cudnn_b2b_causal_backward_params p) { input_gradient<scalar>(p); } \
extern "C" __global__ void nvk_cudnn_b2b_parameter_gradients_##suffix( \
    const nvk_cudnn_b2b_causal_backward_params p) { parameter_gradients<scalar>(p); }

DEFINE_KERNELS(f32, float)
DEFINE_KERNELS(f64, double)

extern "C" __global__ void nvk_cudnn_b2b_causal_conv1d_forward_16bit_v1(
    const nvk_cudnn_b2b_causal_conv1d_params p) {
  forward<float>(p);
}
