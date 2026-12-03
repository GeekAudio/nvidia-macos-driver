#include "cudnn_mha_training_f32_oracle.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int mul_size(size_t a, size_t b, size_t *out) {
  if (!out || (b && a > SIZE_MAX / b))
    return 0;
  *out = a * b;
  return 1;
}

static int valid_case(const struct nvk_mha_training_f32_case *p) {
  return p && p->batch > 0 && p->query_time > 0 && p->key_time > 0 &&
         p->heads > 0 && p->query_size > 0 && p->key_size > 0 &&
         p->query_size == p->key_size && p->value_size > 0 &&
         p->output_size > 0 && isfinite(p->scale) && p->scale >= 0.0f &&
         p->query_lengths && p->key_lengths && p->window_lo && p->window_hi &&
         p->queries && p->keys && p->values && p->weights &&
         (p->use_output_bias == 0 || p->use_output_bias == 1);
}

size_t nvk_mha_training_f32_tape_bytes(const struct nvk_mha_training_f32_case *p) {
  size_t rows, probabilities, contexts, total;
  if (!valid_case(p) ||
      !mul_size((size_t)p->batch, (size_t)p->query_time, &rows) ||
      !mul_size(rows, (size_t)p->heads, &rows) ||
      !mul_size(rows, (size_t)p->key_time, &probabilities) ||
      !mul_size(rows, (size_t)p->value_size, &contexts) ||
      probabilities > SIZE_MAX / sizeof(float) ||
      contexts > SIZE_MAX / sizeof(float) ||
      probabilities > SIZE_MAX / sizeof(float) - contexts)
    return 0;
  total = (probabilities + contexts) * sizeof(float);
  return total;
}

static size_t row_index(const struct nvk_mha_training_f32_case *p, int b,
                        int q, int h) {
  return (((size_t)b * (size_t)p->query_time + (size_t)q) *
          (size_t)p->heads + (size_t)h);
}

static float score(const struct nvk_mha_training_f32_case *p, int b, int q,
                   int h, int k) {
  const float *query = p->queries + ((size_t)b * p->query_time + q) * p->query_size;
  const float *key = p->keys + ((size_t)b * p->key_time + k) * p->key_size;
  double dot = 0.0;
  (void)h;
  for (int d = 0; d < p->query_size; ++d)
    dot += (double)query[d] * (double)key[d];
  return (float)(dot * p->scale);
}

int nvk_mha_training_f32_forward(const struct nvk_mha_training_f32_case *p,
                                 struct nvk_mha_training_f32_tape *tape,
                                 const float *residual, float *out) {
  if (!valid_case(p) || !tape || !tape->probabilities || !tape->contexts || !out ||
      (residual && p->query_size != p->output_size))
    return 0;
  const size_t p_count = (size_t)p->batch * p->query_time * p->heads * p->key_time;
  const size_t c_count = (size_t)p->batch * p->query_time * p->heads * p->value_size;
  memset(tape->probabilities, 0, p_count * sizeof(float));
  memset(tape->contexts, 0, c_count * sizeof(float));
  memset(out, 0, (size_t)p->batch * p->query_time * p->output_size * sizeof(float));

  for (int b = 0; b < p->batch; ++b) {
    const int qlen = p->query_lengths[b] < 0 ? 0 :
                     p->query_lengths[b] > p->query_time ? p->query_time : p->query_lengths[b];
    const int klen = p->key_lengths[b] < 0 ? 0 :
                     p->key_lengths[b] > p->key_time ? p->key_time : p->key_lengths[b];
    for (int q = 0; q < qlen; ++q) {
      int lo = p->window_lo[q] < 0 ? 0 : p->window_lo[q];
      int hi = p->window_hi[q] < 0 ? 0 : p->window_hi[q];
      if (lo > klen) lo = klen;
      if (hi > klen) hi = klen;
      if (hi < lo) hi = lo;
      for (int h = 0; h < p->heads; ++h) {
        const size_t row = row_index(p, b, q, h);
        float maximum = -INFINITY;
        for (int k = lo; k < hi; ++k) {
          const float s = score(p, b, q, h, k);
          if (s > maximum) maximum = s;
        }
        double denominator = 0.0;
        if (hi > lo) {
          for (int k = lo; k < hi; ++k) {
            const float e = expf(score(p, b, q, h, k) - maximum);
            tape->probabilities[row * p->key_time + k] = e;
            denominator += e;
          }
        }
        if (denominator > 0.0) {
          for (int k = lo; k < hi; ++k)
            tape->probabilities[row * p->key_time + k] =
                (float)(tape->probabilities[row * p->key_time + k] / denominator);
          for (int v = 0; v < p->value_size; ++v) {
            double sum = 0.0;
            for (int k = lo; k < hi; ++k)
              sum += (double)tape->probabilities[row * p->key_time + k] *
                     p->values[((size_t)b * p->key_time + k) * p->value_size + v];
            tape->contexts[row * p->value_size + v] = (float)sum;
          }
        }
      }
      for (int o = 0; o < p->output_size; ++o) {
        double sum = 0.0;
        for (int h = 0; h < p->heads; ++h) {
          const size_t row = row_index(p, b, q, h);
          const size_t matrix = ((size_t)h * p->output_size + o) * p->value_size;
          for (int v = 0; v < p->value_size; ++v)
            sum += (double)p->weights[matrix + v] * tape->contexts[row * p->value_size + v];
          if (p->use_output_bias)
            sum += p->weights[(size_t)p->heads * p->output_size * p->value_size +
                              (size_t)h * p->output_size + o];
        }
        const size_t out_index = ((size_t)b * p->query_time + q) * p->output_size + o;
        out[out_index] = (float)sum + (residual ? residual[out_index] : 0.0f);
      }
    }
  }
  return 1;
}

int nvk_mha_training_f32_backward_data(
    const struct nvk_mha_training_f32_case *p,
    const struct nvk_mha_training_f32_tape *tape, const float *dout,
    float *dqueries, float *dkeys, float *dvalues) {
  if (!valid_case(p) || !tape || !tape->probabilities || !tape->contexts ||
      !dout || !dqueries || !dkeys || !dvalues)
    return 0;
  memset(dqueries, 0, (size_t)p->batch * p->query_time * p->query_size * sizeof(float));
  memset(dkeys, 0, (size_t)p->batch * p->key_time * p->key_size * sizeof(float));
  memset(dvalues, 0, (size_t)p->batch * p->key_time * p->value_size * sizeof(float));
  for (int b = 0; b < p->batch; ++b) {
    const int qlen = p->query_lengths[b] < 0 ? 0 :
                     p->query_lengths[b] > p->query_time ? p->query_time : p->query_lengths[b];
    const int klen = p->key_lengths[b] < 0 ? 0 :
                     p->key_lengths[b] > p->key_time ? p->key_time : p->key_lengths[b];
    for (int q = 0; q < qlen; ++q) {
      for (int h = 0; h < p->heads; ++h) {
        const size_t row = row_index(p, b, q, h);
        const float *dy = dout + ((size_t)b * p->query_time + q) * p->output_size;
        double dctx[128];
        if (p->value_size > (int)(sizeof(dctx) / sizeof(dctx[0]))) return 0;
        for (int v = 0; v < p->value_size; ++v) {
          double sum = 0.0;
          for (int o = 0; o < p->output_size; ++o)
            sum += (double)p->weights[((size_t)h * p->output_size + o) * p->value_size + v] * dy[o];
          dctx[v] = sum;
        }
        double mean = 0.0;
        for (int k = 0; k < klen; ++k) {
          const double probability = tape->probabilities[row * p->key_time + k];
          double dv = 0.0;
          for (int v = 0; v < p->value_size; ++v)
            dv += dctx[v] * p->values[((size_t)b * p->key_time + k) * p->value_size + v];
          mean += probability * dv;
          for (int v = 0; v < p->value_size; ++v)
            dvalues[((size_t)b * p->key_time + k) * p->value_size + v] +=
                (float)(probability * dctx[v]);
        }
        for (int k = 0; k < klen; ++k) {
          const double probability = tape->probabilities[row * p->key_time + k];
          double dv = 0.0;
          for (int v = 0; v < p->value_size; ++v)
            dv += dctx[v] * p->values[((size_t)b * p->key_time + k) * p->value_size + v];
          const double ds = probability * (dv - mean);
          for (int d = 0; d < p->query_size; ++d) {
            dqueries[((size_t)b * p->query_time + q) * p->query_size + d] +=
                (float)(p->scale * ds * p->keys[((size_t)b * p->key_time + k) * p->key_size + d]);
            dkeys[((size_t)b * p->key_time + k) * p->key_size + d] +=
                (float)(p->scale * ds * p->queries[((size_t)b * p->query_time + q) * p->query_size + d]);
          }
        }
      }
    }
  }
  return 1;
}

int nvk_mha_training_f32_backward_weights(
    const struct nvk_mha_training_f32_case *p,
    const struct nvk_mha_training_f32_tape *tape, const float *dout,
    float *dweights) {
  if (!valid_case(p) || !tape || !tape->contexts || !dout || !dweights)
    return 0;
  const size_t matrix_count = (size_t)p->heads * p->output_size * p->value_size;
  const size_t bias_count = p->use_output_bias ? (size_t)p->heads * p->output_size : 0;
  memset(dweights, 0, (matrix_count + bias_count) * sizeof(float));
  for (int h = 0; h < p->heads; ++h) {
    for (int o = 0; o < p->output_size; ++o) {
      double db = 0.0;
      for (int v = 0; v < p->value_size; ++v) {
        double dw = 0.0;
        for (int b = 0; b < p->batch; ++b) {
          const int qlen = p->query_lengths[b] < 0 ? 0 :
                           p->query_lengths[b] > p->query_time ? p->query_time : p->query_lengths[b];
          for (int q = 0; q < qlen; ++q) {
            const size_t row = row_index(p, b, q, h);
            const size_t out_index = ((size_t)b * p->query_time + q) * p->output_size + o;
            dw += (double)dout[out_index] * tape->contexts[row * p->value_size + v];
          }
        }
        dweights[((size_t)h * p->output_size + o) * p->value_size + v] = (float)dw;
      }
      if (p->use_output_bias) {
        for (int b = 0; b < p->batch; ++b) {
          const int qlen = p->query_lengths[b] < 0 ? 0 :
                           p->query_lengths[b] > p->query_time ? p->query_time : p->query_lengths[b];
          for (int q = 0; q < qlen; ++q)
            db += dout[((size_t)b * p->query_time + q) * p->output_size + o];
        }
        dweights[matrix_count + (size_t)h * p->output_size + o] = (float)db;
      }
    }
  }
  return 1;
}
