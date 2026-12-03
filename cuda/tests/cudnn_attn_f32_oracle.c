#include "cudnn_attn_f32_oracle.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int checked_count(size_t a, size_t b, size_t *out) {
  if (!out || (b && a > SIZE_MAX / b))
    return 0;
  *out = a * b;
  return 1;
}

static int linear_projection(const float *input, const float *matrix,
                             const float *bias, int input_size,
                             int output_size, float *output) {
  if (!input || !output || input_size <= 0 || output_size <= 0)
    return 0;
  if (!matrix) {
    if (input_size != output_size)
      return 0;
    memcpy(output, input, (size_t)input_size * sizeof(float));
    return 1;
  }
  for (int row = 0; row < output_size; ++row) {
    double sum = bias ? bias[row] : 0.0;
    const float *weights = matrix + (size_t)row * input_size;
    for (int column = 0; column < input_size; ++column)
      sum += (double)weights[column] * input[column];
    output[row] = (float)sum;
  }
  return 1;
}

int nvk_attn_f32_oracle_forward(
    const struct nvk_attn_f32_oracle_params *p,
    const struct nvk_attn_f32_oracle_weights *w, const float *query,
    const float *keys, const float *values, int key_count, int lo, int hi,
    const float *residual, float *output, int output_capacity) {
  if (!p || !w || !query || !output || p->n_heads <= 0 || p->q_size <= 0 ||
      p->k_size <= 0 || p->v_size <= 0 || p->q_proj_size < 0 ||
      p->k_proj_size < 0 || p->v_proj_size < 0 || p->o_proj_size < 0 ||
      p->q_proj_size != p->k_proj_size || !isfinite(p->sm_scaler) ||
      p->sm_scaler < 0.0f || key_count < 0 || lo < 0 || hi < lo ||
      hi > key_count || (hi > lo && (!keys || !values)))
    return 0;
  if (p->q_proj_size == 0 && p->q_size != p->k_size)
    return 0;
  if (p->use_biases != 0 && p->use_biases != 1)
    return 0;

  const int q_width = p->q_proj_size ? p->q_proj_size : p->q_size;
  const int k_width = p->k_proj_size ? p->k_proj_size : p->k_size;
  const int v_width = p->v_proj_size ? p->v_proj_size : p->v_size;
  size_t concatenated_output_width = 0;
  if (!checked_count((size_t)p->n_heads, (size_t)v_width,
                     &concatenated_output_width) ||
      concatenated_output_width > INT32_MAX)
    return 0;
  const int output_width = p->o_proj_size
                               ? p->o_proj_size
                               : (int)concatenated_output_width;
  size_t output_elements = 0;
  size_t score_count = (size_t)(hi - lo);
  size_t checked_span = 0;
  if (!checked_count((size_t)p->n_heads, (size_t)v_width, &output_elements) ||
      (p->q_proj_size &&
       (!checked_count((size_t)p->n_heads, (size_t)q_width, &checked_span) ||
        !checked_count(checked_span, (size_t)p->q_size, &checked_span))) ||
      (p->k_proj_size &&
       (!checked_count((size_t)p->n_heads, (size_t)k_width, &checked_span) ||
        !checked_count(checked_span, (size_t)p->k_size, &checked_span))) ||
      (p->v_proj_size &&
       (!checked_count((size_t)p->n_heads, (size_t)v_width, &checked_span) ||
        !checked_count(checked_span, (size_t)p->v_size, &checked_span))) ||
      (p->o_proj_size &&
       (!checked_count((size_t)p->n_heads, (size_t)p->o_proj_size,
                       &checked_span) ||
        !checked_count(checked_span, (size_t)v_width, &checked_span))) ||
      !checked_count((size_t)key_count, (size_t)p->k_size, &checked_span) ||
      !checked_count((size_t)key_count, (size_t)p->v_size, &checked_span) ||
      output_width <= 0 || output_capacity < output_width ||
      (p->q_proj_size && !w->q) || (p->k_proj_size && !w->k) ||
      (p->v_proj_size && !w->v) || (p->o_proj_size && !w->o) ||
      (p->use_biases &&
       ((p->q_proj_size && !w->q_bias) || (p->k_proj_size && !w->k_bias) ||
        (p->v_proj_size && !w->v_bias) || (p->o_proj_size && !w->o_bias))))
    return 0;
  if (residual && output_width != p->q_size)
    return 0;

  float *query_projection = calloc((size_t)q_width, sizeof(float));
  float *key_projection = calloc((size_t)k_width, sizeof(float));
  float *value_projection = calloc((size_t)v_width, sizeof(float));
  float *head_output = calloc(output_elements, sizeof(float));
  float *scores = score_count ? calloc(score_count, sizeof(float)) : NULL;
  if (!query_projection || !key_projection || !value_projection ||
      !head_output || (score_count && !scores)) {
    free(query_projection);
    free(key_projection);
    free(value_projection);
    free(head_output);
    free(scores);
    return 0;
  }

  memset(output, 0, (size_t)output_width * sizeof(float));
  for (int head = 0; head < p->n_heads; ++head) {
    const float *q_matrix = p->q_proj_size
                                ? w->q + (size_t)head * q_width * p->q_size
                                : NULL;
    const float *k_matrix = p->k_proj_size
                                ? w->k + (size_t)head * k_width * p->k_size
                                : NULL;
    const float *v_matrix = p->v_proj_size
                                ? w->v + (size_t)head * v_width * p->v_size
                                : NULL;
    const float *q_bias = p->use_biases && p->q_proj_size
                              ? w->q_bias + (size_t)head * q_width
                              : NULL;
    const float *k_bias = p->use_biases && p->k_proj_size
                              ? w->k_bias + (size_t)head * k_width
                              : NULL;
    const float *v_bias = p->use_biases && p->v_proj_size
                              ? w->v_bias + (size_t)head * v_width
                              : NULL;
    if (!linear_projection(query, q_matrix, q_bias, p->q_size, q_width,
                           query_projection))
      goto failure;

    float max_score = -INFINITY;
    for (int key_index = lo; key_index < hi; ++key_index) {
      const float *key = keys + (size_t)key_index * p->k_size;
      if (!linear_projection(key, k_matrix, k_bias, p->k_size, k_width,
                             key_projection))
        goto failure;
      double dot = 0.0;
      for (int column = 0; column < q_width; ++column)
        dot += (double)query_projection[column] * key_projection[column];
      const float score = (float)(dot * p->sm_scaler);
      scores[key_index - lo] = score;
      if (score > max_score)
        max_score = score;
    }

    double denominator = 0.0;
    if (hi > lo) {
      for (size_t index = 0; index < score_count; ++index) {
        scores[index] = expf(scores[index] - max_score);
        denominator += scores[index];
      }
    }
    if (denominator > 0.0) {
      for (size_t index = 0; index < score_count; ++index) {
        const int key_index = lo + (int)index;
        const float *value = values + (size_t)key_index * p->v_size;
        if (!linear_projection(value, v_matrix, v_bias, p->v_size, v_width,
                               value_projection))
          goto failure;
        const double probability = scores[index] / denominator;
        for (int column = 0; column < v_width; ++column)
          head_output[(size_t)head * v_width + column] +=
              (float)(probability * value_projection[column]);
      }
    }

    if (p->o_proj_size) {
      const float *o_matrix =
          w->o + (size_t)head * p->o_proj_size * v_width;
      const float *o_bias = p->use_biases
                                ? w->o_bias + (size_t)head * p->o_proj_size
                                : NULL;
      float *projected_output = calloc((size_t)p->o_proj_size, sizeof(float));
      if (!projected_output ||
          !linear_projection(head_output + (size_t)head * v_width, o_matrix,
                             o_bias, v_width, p->o_proj_size,
                             projected_output)) {
        free(projected_output);
        goto failure;
      }
      for (int column = 0; column < p->o_proj_size; ++column)
        output[column] += projected_output[column];
      free(projected_output);
    } else {
      for (int column = 0; column < v_width; ++column)
        output[(size_t)head * v_width + column] =
            head_output[(size_t)head * v_width + column];
    }
  }

  if (residual) {
    for (int index = 0; index < output_width; ++index)
      output[index] += residual[index];
  }
  free(query_projection);
  free(key_projection);
  free(value_projection);
  free(head_output);
  free(scores);
  return output_width;

failure:
  free(query_projection);
  free(key_projection);
  free(value_projection);
  free(head_output);
  free(scores);
  return 0;
}
