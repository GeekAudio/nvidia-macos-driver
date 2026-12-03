#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum { MAX_ELEMENTS = 128, MAX_RANK = 5 };

struct divnorm_case {
  uint32_t rank;
  uint32_t dims[MAX_RANK]; /* N,C,D,H,W; D=1 for rank 4 */
  uint32_t window;
  float lrn_alpha;
  float lrn_beta;
  float lrn_k;
  float output_alpha;
  float output_beta;
};

static uint64_t element_count(const struct divnorm_case *test) {
  uint64_t count = 1;
  for (unsigned axis = 0; axis < MAX_RANK; ++axis)
    count *= test->dims[axis];
  return count;
}

static void coordinates(const struct divnorm_case *test, uint64_t index,
                       uint32_t coord[MAX_RANK]) {
  for (int axis = MAX_RANK - 1; axis >= 0; --axis) {
    coord[axis] = (uint32_t)(index % test->dims[axis]);
    index /= test->dims[axis];
  }
}

static uint64_t linear_index(const struct divnorm_case *test,
                             const uint32_t coord[MAX_RANK]) {
  uint64_t index = 0;
  for (unsigned axis = 0; axis < MAX_RANK; ++axis)
    index = index * test->dims[axis] + coord[axis];
  return index;
}

static float q_at(const struct divnorm_case *test, const float x[MAX_ELEMENTS],
                  const float *means, const uint32_t center[MAX_RANK]) {
  const uint32_t spatial_rank = test->rank == 5 ? 3u : 2u;
  const uint32_t left = (test->window - 1u) / 2u;
  const uint32_t right = test->window - left - 1u;
  uint32_t first[MAX_RANK], last[MAX_RANK];
  for (unsigned axis = 0; axis < MAX_RANK; ++axis)
    first[axis] = last[axis] = center[axis];
  const unsigned first_spatial_axis = test->rank == 5 ? 2u : 3u;
  for (unsigned axis = first_spatial_axis; axis < MAX_RANK; ++axis) {
    first[axis] = center[axis] > left ? center[axis] - left : 0u;
    const uint64_t upper = (uint64_t)center[axis] + right;
    last[axis] = upper < test->dims[axis] ? (uint32_t)upper
                                          : test->dims[axis] - 1u;
  }

  float sum = 0.0f;
  for (uint32_t d = first[2]; d <= last[2]; ++d)
    for (uint32_t h = first[3]; h <= last[3]; ++h)
      for (uint32_t w = first[4]; w <= last[4]; ++w) {
        uint32_t neighbor[MAX_RANK] = {center[0], center[1], d, h, w};
        const uint64_t neighbor_index = linear_index(test, neighbor);
        const float center_mean = means
                                      ? means[linear_index(test, center)]
                                      : 0.0f;
        const float value = x[neighbor_index] - center_mean;
        sum += value * value;
      }
  float window_volume = 1.0f;
  for (uint32_t axis = 0; axis < spatial_rank; ++axis)
    window_volume *= (float)test->window;
  return test->lrn_k + test->lrn_alpha * sum / window_volume;
}

static void forward_reference(const struct divnorm_case *test,
                              const float *x, const float *means, float *y,
                              const float *prior_y) {
  const uint64_t count = element_count(test);
  for (uint64_t index = 0; index < count; ++index) {
    uint32_t coord[MAX_RANK];
    coordinates(test, index, coord);
    const float prior = test->output_beta == 0.0f ? 0.0f
                                                  : test->output_beta * prior_y[index];
    y[index] = test->output_alpha * x[index] *
                   powf(q_at(test, x, means, coord), -test->lrn_beta) +
               prior;
  }
}

static float objective(const struct divnorm_case *test, const float *x,
                       const float *means, const float *dy) {
  const uint64_t count = element_count(test);
  float loss = 0.0f;
  for (uint64_t index = 0; index < count; ++index) {
    uint32_t coord[MAX_RANK];
    coordinates(test, index, coord);
    loss += dy[index] * x[index] *
            powf(q_at(test, x, means, coord), -test->lrn_beta);
  }
  return test->output_alpha * loss;
}

static void backward_reference(const struct divnorm_case *test,
                               const float *x, const float *means,
                               const float *dy,
                               const float *prior_dx,
                               const float *prior_dmeans, float *dx,
                               float *dmeans) {
  const uint64_t count = element_count(test);
  const uint32_t spatial_rank = test->rank == 5 ? 3u : 2u;
  const uint32_t left = (test->window - 1u) / 2u;
  const uint32_t right = test->window - left - 1u;
  const unsigned first_spatial_axis = test->rank == 5 ? 2u : 3u;
  for (uint64_t index = 0; index < count; ++index) {
    uint32_t target[MAX_RANK];
    coordinates(test, index, target);
    uint32_t first[MAX_RANK], last[MAX_RANK];
    for (unsigned axis = 0; axis < MAX_RANK; ++axis)
      first[axis] = last[axis] = target[axis];
    for (unsigned axis = first_spatial_axis; axis < MAX_RANK; ++axis) {
      first[axis] = target[axis] > right ? target[axis] - right : 0u;
      const uint64_t upper = (uint64_t)target[axis] + left;
      last[axis] = upper < test->dims[axis] ? (uint32_t)upper
                                            : test->dims[axis] - 1u;
    }
    const float window_volume =
        powf((float)test->window, (float)spatial_rank);
    const float gamma = test->lrn_alpha / window_volume;
    const float center_mean = means ? means[index] : 0.0f;
    float gradient = dy[index] * powf(
        q_at(test, x, means, target), -test->lrn_beta);
    for (uint32_t d = first[2]; d <= last[2]; ++d)
      for (uint32_t h = first[3]; h <= last[3]; ++h)
        for (uint32_t w = first[4]; w <= last[4]; ++w) {
          uint32_t out[MAX_RANK] = {target[0], target[1], d, h, w};
          const uint64_t out_index = linear_index(test, out);
          const float out_mean = means ? means[out_index] : 0.0f;
          const float out_q = q_at(test, x, means, out);
          const float q_derivative =
              2.0f * gamma * test->lrn_beta * (x[index] - out_mean) *
              powf(out_q, -test->lrn_beta - 1.0f);
          gradient -= dy[out_index] * x[out_index] * q_derivative;
        }
    const float old_dx = test->output_beta == 0.0f
                             ? 0.0f
                             : test->output_beta * prior_dx[index];
    dx[index] = test->output_alpha * gradient + old_dx;
    if (dmeans) {
      float mean_gradient = 0.0f;
      if (means) {
        uint32_t first_mean[MAX_RANK], last_mean[MAX_RANK];
        for (unsigned axis = 0; axis < MAX_RANK; ++axis)
          first_mean[axis] = last_mean[axis] = target[axis];
        for (unsigned axis = first_spatial_axis; axis < MAX_RANK; ++axis) {
          first_mean[axis] = target[axis] > left
                                 ? target[axis] - left : 0u;
          const uint64_t upper = (uint64_t)target[axis] + right;
          last_mean[axis] = upper < test->dims[axis]
                                ? (uint32_t)upper : test->dims[axis] - 1u;
        }
        float centered_sum = 0.0f;
        for (uint32_t d = first_mean[2]; d <= last_mean[2]; ++d)
          for (uint32_t h = first_mean[3]; h <= last_mean[3]; ++h)
            for (uint32_t w = first_mean[4]; w <= last_mean[4]; ++w) {
              uint32_t neighbor[MAX_RANK] = {target[0], target[1], d, h, w};
              centered_sum += x[linear_index(test, neighbor)] - center_mean;
            }
        const float q = q_at(test, x, means, target);
        mean_gradient = 2.0f * gamma * test->lrn_beta * dy[index] *
                       x[index] * centered_sum *
                       powf(q, -test->lrn_beta - 1.0f);
      }
      const float old_dmeans = test->output_beta == 0.0f
                                   ? 0.0f
                                   : test->output_beta * prior_dmeans[index];
      dmeans[index] = test->output_alpha * mean_gradient + old_dmeans;
    }
  }
}

static bool run_case(const struct divnorm_case *test, bool null_means) {
  const uint64_t count = element_count(test);
  if (count > MAX_ELEMENTS)
    return false;
  float x[MAX_ELEMENTS], means[MAX_ELEMENTS], dy[MAX_ELEMENTS];
  float y[MAX_ELEMENTS], prior_y[MAX_ELEMENTS];
  float dx[MAX_ELEMENTS], dmeans[MAX_ELEMENTS];
  float prior_dx[MAX_ELEMENTS], prior_dmeans[MAX_ELEMENTS];
  for (uint64_t index = 0; index < count; ++index) {
    x[index] = 0.15f + (float)(index % 11u) * 0.27f;
    means[index] = -0.2f + (float)(index % 7u) * 0.06f;
    dy[index] = -0.4f + (float)(index % 9u) * 0.13f;
    prior_y[index] = 0.3f - (float)(index % 5u) * 0.04f;
    prior_dx[index] = -0.1f + (float)(index % 4u) * 0.03f;
    prior_dmeans[index] = 0.2f - (float)(index % 6u) * 0.02f;
  }
  forward_reference(test, x, null_means ? NULL : means, y, prior_y);
  /* Model the three stream-ordered stages with X/Y aliasing: the raw-X
     snapshot and old Y are retained before any output element is replaced. */
  float in_place[MAX_ELEMENTS], old_in_place_y[MAX_ELEMENTS];
  float alias_reference[MAX_ELEMENTS];
  for (uint64_t index = 0; index < count; ++index) {
    in_place[index] = x[index];
    old_in_place_y[index] = x[index];
  }
  forward_reference(test, x, null_means ? NULL : means, alias_reference, x);
  forward_reference(test, in_place, null_means ? NULL : means,
                    old_in_place_y, old_in_place_y);
  for (uint64_t index = 0; index < count; ++index)
    if (fabsf(old_in_place_y[index] - alias_reference[index]) > 1.0e-6f)
      return false;

  backward_reference(test, x, null_means ? NULL : means, dy, prior_dx,
                     prior_dmeans, dx, dmeans);

  const float step = 1.0e-3f;
  bool observed_independent_mean_gradient = false;
  for (uint64_t index = 0; index < count; ++index) {
    const float original_x = x[index];
    x[index] = original_x + step;
    const float plus_x = objective(test, x, null_means ? NULL : means, dy);
    x[index] = original_x - step;
    const float minus_x = objective(test, x, null_means ? NULL : means, dy);
    x[index] = original_x;
    const float numeric_x = (plus_x - minus_x) / (2.0f * step);
    const float expected_x = test->output_alpha == 0.0f
                                 ? test->output_beta * prior_dx[index]
                                 : dx[index];
    if (fabsf(numeric_x - (expected_x - test->output_beta * prior_dx[index])) >
        2.0e-3f) {
      fprintf(stderr, "x gradient mismatch at %llu: numeric=%g analytic=%g\n",
              (unsigned long long)index, numeric_x,
              expected_x - test->output_beta * prior_dx[index]);
      return false;
    }
    if (!null_means) {
      const float original_mean = means[index];
      means[index] = original_mean + step;
      const float plus_mean = objective(test, x, means, dy);
      means[index] = original_mean - step;
      const float minus_mean = objective(test, x, means, dy);
      means[index] = original_mean;
      const float numeric_mean = (plus_mean - minus_mean) / (2.0f * step);
      if (fabsf(numeric_mean -
                (dmeans[index] - test->output_beta * prior_dmeans[index])) >
          2.0e-3f) {
        fprintf(stderr,
                "means gradient mismatch at %llu: numeric=%g analytic=%g\n",
                (unsigned long long)index, numeric_mean,
                dmeans[index] - test->output_beta * prior_dmeans[index]);
        return false;
      }
      if (fabsf((dx[index] - test->output_beta * prior_dx[index]) +
                (dmeans[index] -
                 test->output_beta * prior_dmeans[index])) > 1.0e-4f)
        observed_independent_mean_gradient = true;
    }
    if (!isfinite(y[index]))
      return false;
  }
  if (!null_means && !observed_independent_mean_gradient) {
    fprintf(stderr, "dMeans incorrectly collapsed to -dx\n");
    return false;
  }
  return true;
}

static bool report_formula_probe(const char *label,
                                 const struct divnorm_case *test,
                                 unsigned pattern,
                                 const float *expected_scalar) {
  const uint64_t count = element_count(test);
  if (count > MAX_ELEMENTS)
    return false;
  float x[MAX_ELEMENTS], means[MAX_ELEMENTS], prior_y[MAX_ELEMENTS];
  float y[MAX_ELEMENTS];
  for (uint64_t index = 0; index < count; ++index) {
    if (pattern == 0)
      x[index] = 1.0f;
    else if (pattern == 1)
      x[index] = (float)(1u << (index % 5u));
    else if (pattern == 2)
      x[index] = 3.0f;
    else
      x[index] = 0.25f;
    means[index] = 0.0f;
    prior_y[index] = 1.0f;
  }
  forward_reference(test, x, means, y, prior_y);
  if (expected_scalar && fabsf(y[0] - *expected_scalar) > 2.0e-6f) {
    fprintf(stderr, "%s candidate fingerprint mismatch: got %.9g expected %.9g\n",
            label, y[0], *expected_scalar);
    return false;
  }
  printf("DIVNORM_CPU_REFERENCE case=%s y=", label);
  for (uint64_t index = 0; index < count; ++index)
    printf("%s%.9g", index ? "," : "", y[index]);
  putchar('\n');
  return true;
}

int main(void) {
  const struct divnorm_case cases[] = {
      {.rank = 4,
       .dims = {1, 2, 1, 3, 4},
       .window = 3,
       .lrn_alpha = 0.8f,
       .lrn_beta = 0.5f,
       .lrn_k = 0.35f,
       .output_alpha = 0.7f,
       .output_beta = 0.25f},
      {.rank = 5,
       .dims = {1, 1, 2, 3, 4},
       .window = 2,
       .lrn_alpha = 1.1f,
       .lrn_beta = 0.7f,
       .lrn_k = 0.16f,
       .output_alpha = 1.0f,
       .output_beta = 0.0f},
      {.rank = 4,
       .dims = {1, 1, 1, 2, 3},
       .window = 3,
       .lrn_alpha = 0.3f,
       .lrn_beta = 0.75f,
       .lrn_k = 2.0f,
       .output_alpha = 0.5f,
       .output_beta = 0.4f}};
  for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]); ++index) {
    if (!run_case(&cases[index], false) ||
        (index == 1 && !run_case(&cases[index], true)))
      return 1;
  }
  const struct divnorm_case probe_cases[] = {
      {.rank = 4, .dims = {1, 1, 1, 1, 5}, .window = 2,
       .lrn_alpha = 1.0f, .lrn_beta = 0.5f, .lrn_k = 0.01f,
       .output_alpha = 1.0f, .output_beta = 0.0f},
      {.rank = 4, .dims = {1, 1, 1, 3, 3}, .window = 3,
       .lrn_alpha = 1.0f, .lrn_beta = 0.5f, .lrn_k = 0.01f,
       .output_alpha = 1.0f, .output_beta = 0.0f},
      {.rank = 5, .dims = {1, 1, 2, 3, 3}, .window = 3,
       .lrn_alpha = 1.0f, .lrn_beta = 0.5f, .lrn_k = 0.01f,
       .output_alpha = 1.0f, .output_beta = 0.0f},
      {.rank = 4, .dims = {1, 1, 1, 1, 1}, .window = 1,
       .lrn_alpha = 0.25f, .lrn_beta = 0.5f, .lrn_k = 0.1f,
       .output_alpha = 1.0f, .output_beta = 0.0f},
      {.rank = 4, .dims = {1, 1, 1, 1, 1}, .window = 1,
       .lrn_alpha = 1.0f, .lrn_beta = 0.5f, .lrn_k = 0.1f,
       .output_alpha = 1.0f, .output_beta = 0.0f},
      {.rank = 4, .dims = {1, 1, 1, 1, 1}, .window = 1,
       .lrn_alpha = 0.25f, .lrn_beta = 1.0f, .lrn_k = 0.1f,
       .output_alpha = 1.0f, .output_beta = 0.0f},
      {.rank = 4, .dims = {1, 1, 1, 1, 1}, .window = 1,
       .lrn_alpha = 1.0f, .lrn_beta = 0.5f, .lrn_k = 4.0f,
       .output_alpha = 1.0f, .output_beta = 0.0f},
      {.rank = 4, .dims = {1, 1, 1, 1, 1}, .window = 1,
       .lrn_alpha = 0.25f, .lrn_beta = 0.5f, .lrn_k = 0.1f,
       .output_alpha = 0.75f, .output_beta = 0.25f}};
  const float alpha_fingerprint = 1.95698428f;
  const float alpha_unity_fingerprint = 0.994490325f;
  const float beta_fingerprint = 1.27659583f;
  const float k_fingerprint = 0.124034733f;
  const float blend_fingerprint = 1.71773815f;
  if (!report_formula_probe("even_window_right_edge", &probe_cases[0], 1,
                            NULL) ||
      !report_formula_probe("rank4_clipped_odd_window", &probe_cases[1], 0,
                            NULL) ||
      !report_formula_probe("rank5_clipped_odd_window", &probe_cases[2], 0,
                            NULL) ||
      !report_formula_probe("lrn_alpha", &probe_cases[3], 2,
                            &alpha_fingerprint) ||
      !report_formula_probe("lrn_alpha_unity", &probe_cases[4], 2,
                            &alpha_unity_fingerprint) ||
      !report_formula_probe("lrn_beta", &probe_cases[5], 2,
                            &beta_fingerprint) ||
      !report_formula_probe("lrn_k_floor", &probe_cases[6], 3,
                            &k_fingerprint) ||
      !report_formula_probe("host_alpha_beta", &probe_cases[7], 2,
                            &blend_fingerprint))
    return 1;
  puts("cuDNN DivisiveNormalization FP32 CPU oracle passed (rank 4/5, "
       "clipped windows, optional means, in-place forward, fused alpha/beta, "
       "independent x/dMeans finite differences)");
  return 0;
}
