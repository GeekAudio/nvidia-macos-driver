#include "batchnorm_training_f32_abi.h"

#define DEVICE static __attribute__((device, always_inline)) inline

struct Coordinates {
  uint64_t n, c, d, h, w;
};

struct Bfloat16 {
  uint16_t bits;
};

DEVICE uint64_t offset(const uint32_t stride[5], Coordinates p) {
  return p.n * stride[0] + p.c * stride[1] + p.d * stride[2] +
         p.h * stride[3] + p.w * stride[4];
}

DEVICE Coordinates position(Coordinates parameter, uint64_t sample,
                            const nvk_cudnn_bn_training_params &p) {
  if (!p.spatial) {
    parameter.n = sample;
    return parameter;
  }
  parameter.w = sample % p.dimensions[4];
  sample /= p.dimensions[4];
  parameter.h = sample % p.dimensions[3];
  sample /= p.dimensions[3];
  parameter.d = sample % p.dimensions[2];
  parameter.n = sample / p.dimensions[2];
  return parameter;
}

DEVICE double block_sum(double value, double *scratch) {
  const unsigned lane = threadIdx.x;
  scratch[lane] = value;
  __syncthreads();
  for (unsigned step = NVK_CUDNN_BATCHNORM_BLOCK_SIZE / 2; step; step /= 2) {
    if (lane < step)
      scratch[lane] += scratch[lane + step];
    __syncthreads();
  }
  const double sum = scratch[0];
  __syncthreads();
  return sum;
}

DEVICE void blend(float *dst, float value, float alpha, float beta) {
  const float prior = beta == 0.0f ? 0.0f : beta * *dst;
  *dst = alpha * value + prior;
}

DEVICE float load_data(float value) {
  return value;
}

DEVICE float load_data(uint16_t bits) {
  float value;
  asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
  return value;
}

DEVICE float load_data(Bfloat16 storage) {
  float value;
  asm("cvt.f32.bf16 %0, %1;" : "=f"(value) : "h"(storage.bits));
  return value;
}

DEVICE void blend(uint16_t *dst, float value, float alpha, float beta) {
  const float prior = beta == 0.0f ? 0.0f : beta * load_data(*dst);
  uint16_t bits;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(alpha * value + prior));
  *dst = bits;
}

DEVICE void blend(Bfloat16 *dst, float value, float alpha, float beta) {
  const float prior = beta == 0.0f ? 0.0f : beta * load_data(*dst);
  uint16_t bits;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(alpha * value + prior));
  dst->bits = bits;
}

DEVICE bool is_infinite(float value) {
  return __builtin_isinf(value);
}

DEVICE void report_overflow(const nvk_cudnn_bn_training_params &p) {
  if (p.runtime_error_state) {
    unsigned int previous;
    asm volatile("atom.global.exch.b32 %0, [%1], %2;"
                 : "=r"(previous)
                 : "l"(p.runtime_error_state), "r"(1007u)
                 : "memory");
  }
}

DEVICE void update_average(float *dst, const float *prior, double statistic, double factor) {
  if (factor == 1.0)
    *dst = (float)statistic;
  else if (factor == 0.0)
    *dst = *prior;
  else
    *dst = (float)((1.0 - factor) * *prior + factor * statistic);
}

template <typename Storage>
DEVICE void train(const nvk_cudnn_bn_training_params &p, double *scratch) {
  const uint64_t spatial_size = (uint64_t)p.dimensions[2] * p.dimensions[3] * p.dimensions[4];
  const uint64_t group_count = p.dimensions[1] * (p.spatial ? 1 : spatial_size);
  const uint64_t sample_count = p.dimensions[0] * (p.spatial ? spatial_size : 1);
  const Storage *x = (const Storage *)p.x;
  const Storage *dy = (const Storage *)p.dy;
  Storage *out = (Storage *)p.output;
  const float *scale = (const float *)p.scale;
  float *parameter_result = (float *)p.bias_or_dscale;
  float *saved_mean = (float *)p.saved_mean;
  float *saved_inverse = (float *)p.saved_inverse;

  for (uint64_t group = blockIdx.x; group < group_count; group += gridDim.x) {
    Coordinates parameter = {0, group, 0, 0, 0};
    if (!p.spatial) {
      parameter.c = group / spatial_size;
      uint64_t spatial_index = group % spatial_size;
      parameter.w = spatial_index % p.dimensions[4];
      spatial_index /= p.dimensions[4];
      parameter.h = spatial_index % p.dimensions[3];
      parameter.d = spatial_index / p.dimensions[3];
    }
    // Legacy callers use one parameter layout. Graph parameters each
    // broadcast a separately strided channel vector.
    const uint64_t k = offset(p.parameter_stride, parameter);
    const uint64_t scale_index = k + parameter.c * p.channel_stride[BN_SCALE_STRIDE];
    const uint64_t bias_index = k + parameter.c * p.channel_stride[BN_BIAS_STRIDE];
    const uint64_t mean_index = k + parameter.c * p.channel_stride[BN_SAVED_MEAN_STRIDE];
    const uint64_t inverse_index = k + parameter.c * p.channel_stride[BN_SAVED_INVERSE_STRIDE];

    float inverse;
    double precise_mean = 0.0, squared_error = 0.0;
    if (p.backward && saved_mean) {
      precise_mean = saved_mean[mean_index];
      inverse = saved_inverse[inverse_index];
    } else {
      double local_sum = 0.0;
      for (uint64_t i = threadIdx.x; i < sample_count; i += blockDim.x)
        local_sum += load_data(x[offset(p.x_stride, position(parameter, i, p))]);
      precise_mean = block_sum(local_sum, scratch) / (double)sample_count;

      double local_squared_error = 0.0;
      for (uint64_t i = threadIdx.x; i < sample_count; i += blockDim.x) {
        const double delta = load_data(x[offset(p.x_stride, position(parameter, i, p))]) - precise_mean;
        local_squared_error += delta * delta;
      }
      squared_error = block_sum(local_squared_error, scratch);
      const double variance = squared_error / (double)sample_count + p.epsilon;
      double deviation;
      asm("sqrt.rn.f64 %0, %1;" : "=d"(deviation) : "d"(variance));
      inverse = (float)(1.0 / deviation);
      if (is_infinite(inverse))
        report_overflow(p);
    }

    if (!p.backward) {
      if (threadIdx.x == 0) {
        if (saved_mean)
          saved_mean[mean_index] = (float)precise_mean;
        if (saved_inverse)
          saved_inverse[inverse_index] = inverse;
        if (is_infinite(inverse))
          report_overflow(p);
        if (p.running_mean) {
          const double sample_variance = sample_count > 1
              ? squared_error / (double)(sample_count - 1) : 0.0;
          float *running_mean = (float *)p.running_mean + k +
                                parameter.c * p.channel_stride[BN_RUNNING_MEAN_STRIDE];
          float *running_var = (float *)p.running_variance + k +
                               parameter.c * p.channel_stride[BN_RUNNING_VARIANCE_STRIDE];
          const float *previous_mean = p.previous_mean
              ? (const float *)p.previous_mean + k + parameter.c * p.channel_stride[BN_PREVIOUS_MEAN_STRIDE]
              : running_mean;
          const float *previous_var = p.previous_variance
              ? (const float *)p.previous_variance + k + parameter.c * p.channel_stride[BN_PREVIOUS_VARIANCE_STRIDE]
              : running_var;
          update_average(running_mean, previous_mean, precise_mean, p.average_factor);
          update_average(running_var, previous_var, sample_variance, p.average_factor);
          if (is_infinite(*running_mean) || is_infinite(*running_var))
            report_overflow(p);
        }
      }
      const float bias = parameter_result[bias_index];
      for (uint64_t i = threadIdx.x; i < sample_count; i += blockDim.x) {
        const Coordinates at = position(parameter, i, p);
        const double centered = (double)load_data(x[offset(p.x_stride, at)]) - precise_mean;
        const float normalized = (float)(centered * inverse);
        const float value = scale[scale_index] * normalized + bias;
        Storage *destination = out + offset(p.output_stride, at);
        blend(destination, value, p.alpha_data, p.beta_data);
        if (is_infinite(normalized) || is_infinite(value) ||
            is_infinite(load_data(*destination)))
          report_overflow(p);
      }
    } else {
      double scale_sum = 0.0, bias_sum = 0.0;
      for (uint64_t i = threadIdx.x; i < sample_count; i += blockDim.x) {
        const Coordinates at = position(parameter, i, p);
        const float upstream = load_data(dy[offset(p.dy_stride, at)]);
        const double centered = (double)load_data(x[offset(p.x_stride, at)]) - precise_mean;
        const float normalized = (float)(centered * inverse);
        scale_sum += (double)upstream * normalized;
        bias_sum += upstream;
      }
      const double dscale = block_sum(scale_sum, scratch);
      const double dbias = block_sum(bias_sum, scratch);
      if (threadIdx.x == 0) {
        const uint64_t dscale_index = k + parameter.c * p.channel_stride[BN_DSCALE_STRIDE];
        const uint64_t dbias_index = k + parameter.c * p.channel_stride[BN_DBIAS_STRIDE];
        float *dscale_destination = parameter_result + dscale_index;
        float *dbias_destination = (float *)p.dbias + dbias_index;
        blend(dscale_destination, (float)dscale, p.alpha_parameter, p.beta_parameter);
        blend(dbias_destination, (float)dbias, p.alpha_parameter, p.beta_parameter);
        if (is_infinite((float)dscale) || is_infinite((float)dbias) ||
            is_infinite(*dscale_destination) || is_infinite(*dbias_destination))
          report_overflow(p);
      }
      const double avg_scale = dscale / (double)sample_count;
      const double avg_bias = dbias / (double)sample_count;
      for (uint64_t i = threadIdx.x; i < sample_count; i += blockDim.x) {
        const Coordinates at = position(parameter, i, p);
        const double centered = (double)load_data(x[offset(p.x_stride, at)]) - precise_mean;
        const float normalized = (float)(centered * inverse);
        const double projected = load_data(dy[offset(p.dy_stride, at)]) - avg_bias - normalized * avg_scale;
        const float dx = (float)((double)scale[scale_index] * inverse * projected);
        Storage *destination = out + offset(p.output_stride, at);
        blend(destination, dx, p.alpha_data, p.beta_data);
        if (is_infinite(normalized) || is_infinite(dx) ||
            is_infinite(load_data(*destination)))
          report_overflow(p);
      }
    }
  }
}

extern "C" __global__ void
nvk_cudnn_batchnorm_training_f32_v4(nvk_cudnn_bn_training_params p) {
  __attribute__((shared)) double scratch[NVK_CUDNN_BATCHNORM_BLOCK_SIZE];
  train<float>(p, scratch);
}

extern "C" __global__ void
nvk_cudnn_batchnorm_training_f16_v1(nvk_cudnn_bn_training_params p) {
  __attribute__((shared)) double scratch[NVK_CUDNN_BATCHNORM_BLOCK_SIZE];
  train<uint16_t>(p, scratch);
}

extern "C" __global__ void
nvk_cudnn_batchnorm_training_bf16_v1(nvk_cudnn_bn_training_params p) {
  __attribute__((shared)) double scratch[NVK_CUDNN_BATCHNORM_BLOCK_SIZE];
  train<Bfloat16>(p, scratch);
}
