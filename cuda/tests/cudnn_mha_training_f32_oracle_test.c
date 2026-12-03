#include "cudnn_mha_training_f32_oracle.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition)                                                       \
  do {                                                                         \
    if (!(condition)) {                                                        \
      fprintf(stderr, "check failed at %s:%d: %s\n", __FILE__, __LINE__,    \
              #condition);                                                     \
      return 1;                                                                \
    }                                                                          \
  } while (0)

static float value_at(size_t i, float scale) {
  return scale * (float)((int)((i * 17u + 11u) % 29u) - 14) / 19.0f;
}

static double objective(const struct nvk_mha_training_f32_case *p,
                        struct nvk_mha_training_f32_tape *tape,
                        const float *dout) {
  const size_t output_count = (size_t)p->batch * p->query_time * p->output_size;
  float *output = calloc(output_count, sizeof(float));
  if (!output || !nvk_mha_training_f32_forward(p, tape, NULL, output)) {
    free(output);
    return NAN;
  }
  double result = 0.0;
  for (size_t i = 0; i < output_count; ++i)
    result += (double)output[i] * dout[i];
  free(output);
  return result;
}

static int close_gradient(float analytic, double numeric) {
  const double absolute = fabs((double)analytic - numeric);
  const double tolerance = 1.2e-3 + 1.8e-2 * fmax(fabs((double)analytic), fabs(numeric));
  return absolute <= tolerance;
}

static int check_grad_at(const char *name, size_t index, float analytic,
                         double numeric) {
  if (close_gradient(analytic, numeric)) return 1;
  fprintf(stderr, "%s[%zu]: analytic %.9g numeric %.9g diff %.9g\n",
          name, index, analytic, numeric, analytic - numeric);
  return 0;
}

static int finite_difference_case(int batch, int query_time, int key_time,
                                  int heads, int query_size, int value_size,
                                  int output_size, int use_bias,
                                  const int *query_lengths,
                                  const int *key_lengths, const int *window_lo,
                                  const int *window_hi) {
  struct nvk_mha_training_f32_case p = {
      .batch = batch,
      .query_time = query_time,
      .key_time = key_time,
      .heads = heads,
      .query_size = query_size,
      .key_size = query_size,
      .value_size = value_size,
      .output_size = output_size,
      .scale = 0.37f,
      .query_lengths = query_lengths,
      .key_lengths = key_lengths,
      .window_lo = window_lo,
      .window_hi = window_hi,
      .use_output_bias = use_bias,
  };
  const size_t nq = (size_t)batch * query_time * query_size;
  const size_t nk = (size_t)batch * key_time * query_size;
  const size_t nv = (size_t)batch * key_time * value_size;
  const size_t no = (size_t)batch * query_time * output_size;
  const size_t nw = (size_t)heads * output_size * value_size +
                    (use_bias ? (size_t)heads * output_size : 0);
  float *q = malloc(nq * sizeof(float));
  float *k = malloc(nk * sizeof(float));
  float *v = malloc(nv * sizeof(float));
  float *w = malloc(nw * sizeof(float));
  float *dy = malloc(no * sizeof(float));
  float *y = calloc(no, sizeof(float));
  float *dq = calloc(nq, sizeof(float));
  float *dk = calloc(nk, sizeof(float));
  float *dv = calloc(nv, sizeof(float));
  float *dw = calloc(nw, sizeof(float));
  p.queries = q; p.keys = k; p.values = v; p.weights = w;
  const size_t tape_bytes = nvk_mha_training_f32_tape_bytes(&p);
  float *tape_memory = malloc(tape_bytes);
  if (!q || !k || !v || !w || !dy || !y || !dq || !dk || !dv || !dw || !tape_memory)
    return 0;
  for (size_t i = 0; i < nq; ++i) q[i] = value_at(i, 0.31f);
  for (size_t i = 0; i < nk; ++i) k[i] = value_at(i + 5, 0.27f);
  for (size_t i = 0; i < nv; ++i) v[i] = value_at(i + 9, 0.43f);
  for (size_t i = 0; i < nw; ++i) w[i] = value_at(i + 13, 0.21f);
  for (size_t i = 0; i < no; ++i) dy[i] = value_at(i + 19, 0.57f);
  struct nvk_mha_training_f32_tape tape = {
      .probabilities = tape_memory,
      .contexts = tape_memory + (size_t)batch * query_time * heads * key_time,
  };
  CHECK(nvk_mha_training_f32_forward(&p, &tape, NULL, y));
  CHECK(nvk_mha_training_f32_backward_data(&p, &tape, dy, dq, dk, dv));
  CHECK(nvk_mha_training_f32_backward_weights(&p, &tape, dy, dw));

  const float epsilon = 8.0e-4f;
  for (size_t i = 0; i < nq; ++i) {
    const float original = q[i];
    q[i] = original + epsilon;
    const double plus = objective(&p, &tape, dy);
    q[i] = original - epsilon;
    const double minus = objective(&p, &tape, dy);
    q[i] = original;
    CHECK(check_grad_at("dq", i, dq[i], (plus - minus) / (2.0 * epsilon)));
  }
  for (size_t i = 0; i < nk; ++i) {
    const float original = k[i];
    k[i] = original + epsilon;
    const double plus = objective(&p, &tape, dy);
    k[i] = original - epsilon;
    const double minus = objective(&p, &tape, dy);
    k[i] = original;
    CHECK(check_grad_at("dk", i, dk[i], (plus - minus) / (2.0 * epsilon)));
  }
  for (size_t i = 0; i < nv; ++i) {
    const float original = v[i];
    v[i] = original + epsilon;
    const double plus = objective(&p, &tape, dy);
    v[i] = original - epsilon;
    const double minus = objective(&p, &tape, dy);
    v[i] = original;
    CHECK(check_grad_at("dv", i, dv[i], (plus - minus) / (2.0 * epsilon)));
  }
  for (size_t i = 0; i < nw; ++i) {
    const float original = w[i];
    w[i] = original + epsilon;
    const double plus = objective(&p, &tape, dy);
    w[i] = original - epsilon;
    const double minus = objective(&p, &tape, dy);
    w[i] = original;
    CHECK(check_grad_at("dw", i, dw[i], (plus - minus) / (2.0 * epsilon)));
  }
  free(q); free(k); free(v); free(w); free(dy); free(y); free(dq); free(dk);
  free(dv); free(dw); free(tape_memory);
  return 1;
}

int main(void) {
  const int qlen_a[] = {3, 2};
  const int klen_a[] = {4, 3};
  const int lo_a[] = {0, 1, 0};
  const int hi_a[] = {4, 9, 3};
  CHECK(finite_difference_case(2, 3, 4, 2, 3, 2, 2, 1,
                               qlen_a, klen_a, lo_a, hi_a));

  const int qlen_b[] = {1};
  const int klen_b[] = {2};
  const int lo_b[] = {1, 0};
  const int hi_b[] = {9, 3};
  CHECK(finite_difference_case(1, 2, 3, 1, 2, 3, 4, 0,
                               qlen_b, klen_b, lo_b, hi_b));
  puts("PASS MHA FP32 forward/backward finite differences on two shapes");
  return 0;
}
