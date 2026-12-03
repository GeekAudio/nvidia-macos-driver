#include "cudnn_mha_training_f32_oracle.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(condition)                                                       \
  do {                                                                         \
    if (!(condition)) {                                                        \
      fprintf(stderr, "check failed at %s:%d: %s\n", __FILE__, __LINE__,     \
              #condition);                                                     \
      return 1;                                                                \
    }                                                                          \
  } while (0)

struct test_shape {
  int batch;
  int query_time;
  int key_time;
  int heads;
  int query_size;
  int key_size;
  int value_size;
  int query_projection_size;
  int key_projection_size;
  int value_projection_size;
  int output_size;
  int use_biases;
  const int *query_lengths;
  const int *key_lengths;
  const int *window_lo;
  const int *window_hi;
};

static float value_at(size_t i, float scale) {
  return scale * (float)((int)((i * 17u + 11u) % 29u) - 14) / 19.0f;
}

static int close_gradient(float analytic, double numeric) {
  const double absolute = fabs((double)analytic - numeric);
  const double tolerance =
      1.2e-3 + 1.8e-2 * fmax(fabs((double)analytic), fabs(numeric));
  return absolute <= tolerance;
}

static int check_grad_at(const char *name, size_t index, float analytic,
                         double numeric) {
  if (close_gradient(analytic, numeric)) return 1;
  fprintf(stderr, "%s[%zu]: analytic %.9g numeric %.9g diff %.9g\n", name,
          index, analytic, numeric, analytic - numeric);
  return 0;
}

static double objective(const struct nvk_mha_training_f32_case *p,
                        struct nvk_mha_training_f32_tape *tape,
                        const float *dout, float *output) {
  const size_t count = (size_t)p->batch * p->query_time * p->output_size;
  if (!nvk_mha_training_f32_forward(p, tape, NULL, output)) return NAN;
  double sum = 0.0;
  for (size_t i = 0; i < count; ++i)
    sum += (double)output[i] * dout[i];
  return sum;
}

static int finite_difference_case(const char *name,
                                  const struct test_shape *shape) {
  struct nvk_mha_training_f32_case p = {
      .batch = shape->batch,
      .query_time = shape->query_time,
      .key_time = shape->key_time,
      .heads = shape->heads,
      .query_size = shape->query_size,
      .key_size = shape->key_size,
      .value_size = shape->value_size,
      .query_projection_size = shape->query_projection_size,
      .key_projection_size = shape->key_projection_size,
      .value_projection_size = shape->value_projection_size,
      .output_size = shape->output_size,
      .scale = 0.37f,
      .query_lengths = shape->query_lengths,
      .key_lengths = shape->key_lengths,
      .window_lo = shape->window_lo,
      .window_hi = shape->window_hi,
      .use_biases = shape->use_biases,
  };
  const size_t nq = (size_t)p.batch * p.query_time * p.query_size;
  const size_t nk = (size_t)p.batch * p.key_time * p.key_size;
  const size_t nv = (size_t)p.batch * p.key_time * p.value_size;
  const size_t no = (size_t)p.batch * p.query_time * p.output_size;
  struct nvk_mha_training_f32_weight_layout wl;
  CHECK(nvk_mha_training_f32_weight_layout_for(&p, &wl));
  float *q = malloc(nq * sizeof(float));
  float *k = malloc(nk * sizeof(float));
  float *v = malloc(nv * sizeof(float));
  float *w = malloc(wl.total * sizeof(float));
  float *dy = malloc(no * sizeof(float));
  float *output = calloc(no, sizeof(float));
  float *dq = calloc(nq, sizeof(float));
  float *dk = calloc(nk, sizeof(float));
  float *dv = calloc(nv, sizeof(float));
  float *dw = calloc(wl.total, sizeof(float));
  p.queries = q;
  p.keys = k;
  p.values = v;
  p.weights = w;
  const size_t tape_bytes = nvk_mha_training_f32_tape_bytes(&p);
  void *tape_memory = malloc(tape_bytes);
  struct nvk_mha_training_f32_tape tape;
  if (!q || !k || !v || !w || !dy || !output || !dq || !dk || !dv || !dw ||
      !tape_memory || !nvk_mha_training_f32_tape_bind(
                          &p, tape_memory, tape_bytes, &tape)) {
    fprintf(stderr, "%s: allocations/layout failed tape=%zu ptr=%p align=%lu "
                    "weight-count=%zu\n",
            name, tape_bytes, tape_memory,
            (unsigned long)((uintptr_t)tape_memory & 15u), wl.total);
    return 0;
  }
  for (size_t i = 0; i < nq; ++i) q[i] = value_at(i, 0.31f);
  for (size_t i = 0; i < nk; ++i) k[i] = value_at(i + 5, 0.27f);
  for (size_t i = 0; i < nv; ++i) v[i] = value_at(i + 9, 0.43f);
  for (size_t i = 0; i < wl.total; ++i) w[i] = value_at(i + 13, 0.21f);
  for (size_t i = 0; i < no; ++i) dy[i] = value_at(i + 19, 0.57f);
  if (!nvk_mha_training_f32_forward(&p, &tape, NULL, output) ||
      !nvk_mha_training_f32_backward_data(&p, &tape, dy, dq, dk, dv) ||
      !nvk_mha_training_f32_backward_weights(&p, &tape, dy, dw)) {
    fprintf(stderr, "%s: oracle forward/backward rejected case\n", name);
    return 0;
  }

  const float epsilon = 6.0e-4f;
  for (size_t i = 0; i < nq; ++i) {
    const float original = q[i];
    q[i] = original + epsilon;
    const double plus = objective(&p, &tape, dy, output);
    q[i] = original - epsilon;
    const double minus = objective(&p, &tape, dy, output);
    q[i] = original;
    if (!check_grad_at("dqueries", i, dq[i],
                       (plus - minus) / (2.0 * epsilon))) {
      fprintf(stderr, "%s\n", name);
      return 0;
    }
  }
  for (size_t i = 0; i < nk; ++i) {
    const float original = k[i];
    k[i] = original + epsilon;
    const double plus = objective(&p, &tape, dy, output);
    k[i] = original - epsilon;
    const double minus = objective(&p, &tape, dy, output);
    k[i] = original;
    if (!check_grad_at("dkeys", i, dk[i],
                       (plus - minus) / (2.0 * epsilon))) {
      fprintf(stderr, "%s\n", name);
      return 0;
    }
  }
  for (size_t i = 0; i < nv; ++i) {
    const float original = v[i];
    v[i] = original + epsilon;
    const double plus = objective(&p, &tape, dy, output);
    v[i] = original - epsilon;
    const double minus = objective(&p, &tape, dy, output);
    v[i] = original;
    if (!check_grad_at("dvalues", i, dv[i],
                       (plus - minus) / (2.0 * epsilon))) {
      fprintf(stderr, "%s\n", name);
      return 0;
    }
  }
  for (size_t i = 0; i < wl.total; ++i) {
    const float original = w[i];
    w[i] = original + epsilon;
    const double plus = objective(&p, &tape, dy, output);
    w[i] = original - epsilon;
    const double minus = objective(&p, &tape, dy, output);
    w[i] = original;
    if (!check_grad_at("dweights", i, dw[i],
                       (plus - minus) / (2.0 * epsilon))) {
      fprintf(stderr, "%s\n", name);
      return 0;
    }
  }
  printf("PASS MHA FP32 projected forward/backward finite differences: %s "
         "(weights=%zu, reserve=%zu bytes)\n",
         name, wl.total, tape_bytes);
  free(q);
  free(k);
  free(v);
  free(w);
  free(dy);
  free(output);
  free(dq);
  free(dk);
  free(dv);
  free(dw);
  free(tape_memory);
  return 1;
}

int main(void) {
  const int qlen_a[] = {3, 2};
  const int klen_a[] = {4, 3};
  const int lo_a[] = {0, 1, 0};
  const int hi_a[] = {4, 9, 3};
  const struct test_shape identity_bias = {
      .batch = 2,
      .query_time = 3,
      .key_time = 4,
      .heads = 2,
      .query_size = 3,
      .key_size = 3,
      .value_size = 2,
      .output_size = 2,
      .use_biases = 1,
      .query_lengths = qlen_a,
      .key_lengths = klen_a,
      .window_lo = lo_a,
      .window_hi = hi_a,
  };
  const struct test_shape projected_bias = {
      .batch = 2,
      .query_time = 3,
      .key_time = 4,
      .heads = 2,
      .query_size = 3,
      .key_size = 2,
      .value_size = 2,
      .query_projection_size = 4,
      .key_projection_size = 4,
      .value_projection_size = 3,
      .output_size = 3,
      .use_biases = 1,
      .query_lengths = qlen_a,
      .key_lengths = klen_a,
      .window_lo = lo_a,
      .window_hi = hi_a,
  };
  const int qlen_c[] = {1};
  const int klen_c[] = {2};
  const int lo_c[] = {1, 0};
  const int hi_c[] = {3, 2};
  const struct test_shape projected_no_bias = {
      .batch = 1,
      .query_time = 2,
      .key_time = 3,
      .heads = 1,
      .query_size = 2,
      .key_size = 3,
      .value_size = 2,
      .query_projection_size = 3,
      .key_projection_size = 3,
      .value_projection_size = 2,
      .output_size = 2,
      .use_biases = 0,
      .query_lengths = qlen_c,
      .key_lengths = klen_c,
      .window_lo = lo_c,
      .window_hi = hi_c,
  };
  const struct test_shape identity_no_bias = {
      .batch = 1,
      .query_time = 2,
      .key_time = 3,
      .heads = 1,
      .query_size = 2,
      .key_size = 2,
      .value_size = 3,
      .output_size = 4,
      .use_biases = 0,
      .query_lengths = qlen_c,
      .key_lengths = klen_c,
      .window_lo = lo_c,
      .window_hi = hi_c,
  };
  CHECK(finite_difference_case("identity Q/K/V with O+bias", &identity_bias));
  CHECK(finite_difference_case("Q/K/V projection with biases", &projected_bias));
  CHECK(finite_difference_case("Q/K/V projection without biases",
                               &projected_no_bias));
  CHECK(finite_difference_case("identity Q/K/V without biases",
                               &identity_no_bias));
  puts("PASS MHA FP32 CPU oracle finite differences for identity and projected layouts");
  return 0;
}
