#include "cudnn_mha_training_f32_oracle.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct tape_byte_layout {
  size_t queries_projected;
  size_t keys_projected;
  size_t values_projected;
  size_t probabilities;
  size_t contexts;
  size_t total;
};

struct projection_gradients {
  float *dcontexts;
  float *dscores;
  float *dqueries_projected;
  float *dkeys_projected;
  float *dvalues_projected;
};

static int mul_size(size_t a, size_t b, size_t *out) {
  if (!out || (b && a > SIZE_MAX / b)) return 0;
  *out = a * b;
  return 1;
}

static int add_size(size_t a, size_t b, size_t *out) {
  if (!out || a > SIZE_MAX - b) return 0;
  *out = a + b;
  return 1;
}

static int align16(size_t value, size_t *out) {
  size_t added = 0;
  if (!add_size(value, 15u, &added)) return 0;
  *out = added & ~(size_t)15u;
  return 1;
}

static int append_tape_segment(size_t count, size_t *cursor, size_t *offset) {
  size_t bytes = 0;
  if (!cursor || !offset || !align16(*cursor, cursor) ||
      !mul_size(count, sizeof(float), &bytes))
    return 0;
  *offset = *cursor;
  return add_size(*cursor, bytes, cursor);
}

static int valid_shape(const struct nvk_mha_training_f32_case *p) {
  if (!p || p->batch <= 0 || p->query_time <= 0 || p->key_time <= 0 ||
      p->heads <= 0 || p->query_size <= 0 || p->key_size <= 0 ||
      p->value_size <= 0 || p->query_projection_size < 0 ||
      p->key_projection_size < 0 || p->value_projection_size < 0 ||
      p->output_size <= 0 || !isfinite(p->scale) || p->scale < 0.0f ||
      !p->query_lengths || !p->key_lengths || !p->window_lo ||
      !p->window_hi || (p->use_biases != 0 && p->use_biases != 1))
    return 0;
  if (p->query_projection_size != p->key_projection_size) return 0;
  if (p->query_projection_size == 0 && p->query_size != p->key_size)
    return 0;
  for (int b = 0; b < p->batch; ++b) {
    if (p->query_lengths[b] < 0 || p->query_lengths[b] > p->query_time ||
        p->key_lengths[b] < 0 || p->key_lengths[b] > p->key_time)
      return 0;
  }
  for (int q = 0; q < p->query_time; ++q) {
    if (p->window_lo[q] < 0 || p->window_hi[q] < p->window_lo[q])
      return 0;
  }
  return 1;
}

static int add_matrix_size(size_t *cursor, int heads, int rows, int columns,
                           size_t *offset) {
  size_t elements = 0;
  if (heads < 0 || rows < 0 || columns < 0 || !cursor || !offset ||
      !mul_size((size_t)heads, (size_t)rows, &elements) ||
      !mul_size(elements, (size_t)columns, &elements))
    return 0;
  *offset = *cursor;
  return add_size(*cursor, elements, cursor);
}

static int add_bias_size(size_t *cursor, int heads, int rows, int enabled,
                         size_t *offset) {
  size_t elements = 0;
  if (!cursor || !offset || heads < 0 || rows < 0) return 0;
  *offset = *cursor;
  if (!enabled) return 1;
  return mul_size((size_t)heads, (size_t)rows, &elements) &&
         add_size(*cursor, elements, cursor);
}

int nvk_mha_training_f32_weight_layout_for(
    const struct nvk_mha_training_f32_case *p,
    struct nvk_mha_training_f32_weight_layout *layout) {
  if (!valid_shape(p) || !layout) return 0;
  size_t cursor = 0;
  const int v_width = p->value_projection_size
                          ? p->value_projection_size
                          : p->value_size;
  if (!add_matrix_size(&cursor, p->heads, p->query_projection_size,
                       p->query_size, &layout->q) ||
      !add_matrix_size(&cursor, p->heads, p->key_projection_size,
                       p->key_size, &layout->k) ||
      !add_matrix_size(&cursor, p->heads, p->value_projection_size,
                       p->value_size, &layout->v) ||
      !add_matrix_size(&cursor, p->heads, p->output_size, v_width,
                       &layout->o) ||
      !add_bias_size(&cursor, p->heads, p->query_projection_size,
                     p->use_biases, &layout->q_bias) ||
      !add_bias_size(&cursor, p->heads, p->key_projection_size,
                     p->use_biases, &layout->k_bias) ||
      !add_bias_size(&cursor, p->heads, p->value_projection_size,
                     p->use_biases, &layout->v_bias) ||
      !add_bias_size(&cursor, p->heads, p->output_size, p->use_biases,
                     &layout->o_bias))
    return 0;
  layout->total = cursor;
  return cursor > 0;
}

static int get_tape_byte_layout(
    const struct nvk_mha_training_f32_case *p,
    struct tape_byte_layout *layout) {
  if (!valid_shape(p) || !layout) return 0;
  const size_t batch = (size_t)p->batch;
  const size_t qt = (size_t)p->query_time;
  const size_t kt = (size_t)p->key_time;
  const size_t heads = (size_t)p->heads;
  const size_t qw = (size_t)(p->query_projection_size
                                 ? p->query_projection_size
                                 : p->query_size);
  const size_t kw = (size_t)(p->key_projection_size
                                 ? p->key_projection_size
                                 : p->key_size);
  const size_t vw = (size_t)(p->value_projection_size
                                 ? p->value_projection_size
                                 : p->value_size);
  size_t query_count = 0, key_count = 0, value_count = 0;
  size_t probability_count = 0, context_count = 0, rows = 0;
  size_t cursor = 0;
  if (!mul_size(batch, qt, &rows) || !mul_size(rows, heads, &rows) ||
      !mul_size(rows, qw, &query_count) ||
      !mul_size(batch, kt, &rows) || !mul_size(rows, heads, &rows) ||
      !mul_size(rows, kw, &key_count) ||
      !mul_size(batch, kt, &rows) || !mul_size(rows, heads, &rows) ||
      !mul_size(rows, vw, &value_count) ||
      !mul_size(batch, qt, &rows) || !mul_size(rows, heads, &rows) ||
      !mul_size(rows, kt, &probability_count) ||
      !mul_size(batch, qt, &rows) || !mul_size(rows, heads, &rows) ||
      !mul_size(rows, vw, &context_count) ||
      !append_tape_segment(query_count, &cursor,
                           &layout->queries_projected) ||
      !append_tape_segment(key_count, &cursor, &layout->keys_projected) ||
      !append_tape_segment(value_count, &cursor,
                           &layout->values_projected) ||
      !append_tape_segment(probability_count, &cursor,
                           &layout->probabilities) ||
      !append_tape_segment(context_count, &cursor, &layout->contexts) ||
      !align16(cursor, &layout->total))
    return 0;
  return layout->total > 0;
}

static int valid_case(const struct nvk_mha_training_f32_case *p) {
  struct nvk_mha_training_f32_weight_layout weights;
  return valid_shape(p) && p->queries && p->keys && p->values && p->weights &&
         nvk_mha_training_f32_weight_layout_for(p, &weights);
}

size_t nvk_mha_training_f32_tape_bytes(
    const struct nvk_mha_training_f32_case *p) {
  struct tape_byte_layout layout;
  if (!valid_case(p) || !get_tape_byte_layout(p, &layout)) return 0;
  return layout.total;
}

int nvk_mha_training_f32_tape_bind(
    const struct nvk_mha_training_f32_case *p, void *memory, size_t bytes,
    struct nvk_mha_training_f32_tape *tape) {
  struct tape_byte_layout layout;
  if (!valid_case(p) || !memory || !tape ||
      !get_tape_byte_layout(p, &layout) || bytes < layout.total ||
      ((uintptr_t)memory & 15u) != 0)
    return 0;
  uint8_t *base = memory;
  tape->queries_projected = (float *)(base + layout.queries_projected);
  tape->keys_projected = (float *)(base + layout.keys_projected);
  tape->values_projected = (float *)(base + layout.values_projected);
  tape->probabilities = (float *)(base + layout.probabilities);
  tape->contexts = (float *)(base + layout.contexts);
  return 1;
}

static int effective_query_width(const struct nvk_mha_training_f32_case *p) {
  return p->query_projection_size ? p->query_projection_size : p->query_size;
}

static int effective_key_width(const struct nvk_mha_training_f32_case *p) {
  return p->key_projection_size ? p->key_projection_size : p->key_size;
}

static int effective_value_width(const struct nvk_mha_training_f32_case *p) {
  return p->value_projection_size ? p->value_projection_size : p->value_size;
}

static int clamped_length(int length, int maximum) {
  if (length <= 0) return 0;
  return length > maximum ? maximum : length;
}

static size_t query_row(const struct nvk_mha_training_f32_case *p, int b,
                        int q, int h) {
  return (((size_t)b * (size_t)p->query_time + (size_t)q) *
          (size_t)p->heads + (size_t)h);
}

static size_t key_row(const struct nvk_mha_training_f32_case *p, int b,
                      int k, int h) {
  return (((size_t)b * (size_t)p->key_time + (size_t)k) *
          (size_t)p->heads + (size_t)h);
}

static void project_vector(const float *input, int input_size,
                           const float *matrix, const float *bias,
                           int output_size, float *output) {
  if (!matrix) {
    memcpy(output, input, (size_t)input_size * sizeof(float));
    return;
  }
  for (int o = 0; o < output_size; ++o) {
    double sum = bias ? (double)bias[o] : 0.0;
    const float *row = matrix + (size_t)o * (size_t)input_size;
    for (int i = 0; i < input_size; ++i)
      sum += (double)row[i] * input[i];
    output[o] = (float)sum;
  }
}

static float attention_score(const float *query, const float *key, int width,
                             float scale) {
  double dot = 0.0;
  for (int i = 0; i < width; ++i)
    dot += (double)query[i] * (double)key[i];
  return (float)(dot * (double)scale);
}

int nvk_mha_training_f32_forward(const struct nvk_mha_training_f32_case *p,
                                 struct nvk_mha_training_f32_tape *tape,
                                 const float *residual, float *out) {
  if (!valid_case(p) || !tape || !tape->queries_projected ||
      !tape->keys_projected || !tape->values_projected ||
      !tape->probabilities || !tape->contexts || !out ||
      (residual && p->query_size != p->output_size))
    return 0;
  struct nvk_mha_training_f32_weight_layout layout;
  if (!nvk_mha_training_f32_weight_layout_for(p, &layout)) return 0;
  const int q_width = effective_query_width(p);
  const int k_width = effective_key_width(p);
  const int v_width = effective_value_width(p);
  const size_t q_count = (size_t)p->batch * p->query_time * p->heads * q_width;
  const size_t k_count = (size_t)p->batch * p->key_time * p->heads * k_width;
  const size_t v_count = (size_t)p->batch * p->key_time * p->heads * v_width;
  const size_t p_count = (size_t)p->batch * p->query_time * p->heads * p->key_time;
  const size_t c_count = (size_t)p->batch * p->query_time * p->heads * v_width;
  const size_t out_count = (size_t)p->batch * p->query_time * p->output_size;
  memset(tape->queries_projected, 0, q_count * sizeof(float));
  memset(tape->keys_projected, 0, k_count * sizeof(float));
  memset(tape->values_projected, 0, v_count * sizeof(float));
  memset(tape->probabilities, 0, p_count * sizeof(float));
  memset(tape->contexts, 0, c_count * sizeof(float));
  memset(out, 0, out_count * sizeof(float));

  for (int b = 0; b < p->batch; ++b) {
    const int qlen = clamped_length(p->query_lengths[b], p->query_time);
    const int klen = clamped_length(p->key_lengths[b], p->key_time);
    for (int q = 0; q < qlen; ++q) {
      const float *input = p->queries +
                           ((size_t)b * p->query_time + q) * p->query_size;
      for (int h = 0; h < p->heads; ++h) {
        const float *matrix = p->query_projection_size
                                  ? p->weights + layout.q +
                                        (size_t)h * q_width * p->query_size
                                  : NULL;
        const float *bias = p->use_biases && p->query_projection_size
                                ? p->weights + layout.q_bias +
                                      (size_t)h * q_width
                                : NULL;
        project_vector(input, p->query_size, matrix, bias, q_width,
                       tape->queries_projected +
                           query_row(p, b, q, h) * (size_t)q_width);
      }
    }
    for (int k = 0; k < klen; ++k) {
      const float *key_input = p->keys +
                               ((size_t)b * p->key_time + k) * p->key_size;
      const float *value_input = p->values +
                                 ((size_t)b * p->key_time + k) * p->value_size;
      for (int h = 0; h < p->heads; ++h) {
        const float *key_matrix = p->key_projection_size
                                      ? p->weights + layout.k +
                                            (size_t)h * k_width * p->key_size
                                      : NULL;
        const float *key_bias = p->use_biases && p->key_projection_size
                                    ? p->weights + layout.k_bias +
                                          (size_t)h * k_width
                                    : NULL;
        const float *value_matrix = p->value_projection_size
                                        ? p->weights + layout.v +
                                              (size_t)h * v_width * p->value_size
                                        : NULL;
        const float *value_bias = p->use_biases && p->value_projection_size
                                      ? p->weights + layout.v_bias +
                                            (size_t)h * v_width
                                      : NULL;
        project_vector(key_input, p->key_size, key_matrix, key_bias, k_width,
                       tape->keys_projected +
                           key_row(p, b, k, h) * (size_t)k_width);
        project_vector(value_input, p->value_size, value_matrix, value_bias,
                       v_width, tape->values_projected +
                                    key_row(p, b, k, h) * (size_t)v_width);
      }
    }
  }

  for (int b = 0; b < p->batch; ++b) {
    const int qlen = clamped_length(p->query_lengths[b], p->query_time);
    const int klen = clamped_length(p->key_lengths[b], p->key_time);
    for (int q = 0; q < qlen; ++q) {
      int lo = p->window_lo[q] < klen ? p->window_lo[q] : klen;
      int hi = p->window_hi[q] < klen ? p->window_hi[q] : klen;
      if (hi < lo) hi = lo;
      for (int h = 0; h < p->heads; ++h) {
        const size_t row = query_row(p, b, q, h);
        const float *query = tape->queries_projected + row * (size_t)q_width;
        float *probability = tape->probabilities + row * (size_t)p->key_time;
        float *context = tape->contexts + row * (size_t)v_width;
        float maximum = -INFINITY;
        for (int k = lo; k < hi; ++k) {
          const float *key = tape->keys_projected +
                             key_row(p, b, k, h) * (size_t)k_width;
          const float score = attention_score(query, key, q_width, p->scale);
          if (score > maximum) maximum = score;
        }
        double denominator = 0.0;
        for (int k = lo; k < hi; ++k) {
          const float *key = tape->keys_projected +
                             key_row(p, b, k, h) * (size_t)k_width;
          const float weight = expf(attention_score(query, key, q_width,
                                                    p->scale) - maximum);
          probability[k] = weight;
          denominator += weight;
        }
        if (denominator == 0.0) continue;
        for (int k = lo; k < hi; ++k) {
          probability[k] = (float)((double)probability[k] / denominator);
          const float *value = tape->values_projected +
                               key_row(p, b, k, h) * (size_t)v_width;
          for (int d = 0; d < v_width; ++d)
            context[d] += probability[k] * value[d];
        }
      }
      for (int o = 0; o < p->output_size; ++o) {
        double sum = 0.0;
        for (int h = 0; h < p->heads; ++h) {
          const size_t row = query_row(p, b, q, h);
          const float *context = tape->contexts + row * (size_t)v_width;
          const size_t matrix = layout.o +
                                ((size_t)h * p->output_size + o) * v_width;
          for (int d = 0; d < v_width; ++d)
            sum += (double)p->weights[matrix + (size_t)d] * context[d];
          if (p->use_biases)
            sum += p->weights[layout.o_bias +
                              (size_t)h * p->output_size + o];
        }
        const size_t out_index =
            ((size_t)b * p->query_time + q) * p->output_size + o;
        out[out_index] = (float)sum + (residual ? residual[out_index] : 0.0f);
      }
    }
  }
  return 1;
}

static void free_projection_gradients(struct projection_gradients *g) {
  if (!g) return;
  free(g->dcontexts);
  free(g->dscores);
  free(g->dqueries_projected);
  free(g->dkeys_projected);
  free(g->dvalues_projected);
  memset(g, 0, sizeof(*g));
}

static int allocate_projection_gradients(
    const struct nvk_mha_training_f32_case *p,
    struct projection_gradients *g) {
  const size_t q_width = (size_t)effective_query_width(p);
  const size_t k_width = (size_t)effective_key_width(p);
  const size_t v_width = (size_t)effective_value_width(p);
  size_t q_rows = 0, k_rows = 0;
  size_t q_count = 0, k_count = 0, v_count = 0, p_count = 0, c_count = 0;
  if (!mul_size((size_t)p->batch, (size_t)p->query_time, &q_rows) ||
      !mul_size(q_rows, (size_t)p->heads, &q_rows) ||
      !mul_size(q_rows, q_width, &q_count) ||
      !mul_size((size_t)p->batch, (size_t)p->key_time, &k_rows) ||
      !mul_size(k_rows, (size_t)p->heads, &k_rows) ||
      !mul_size(k_rows, k_width, &k_count) ||
      !mul_size(k_rows, v_width, &v_count) ||
      !mul_size(q_rows, (size_t)p->key_time, &p_count) ||
      !mul_size(q_rows, v_width, &c_count))
    return 0;
  g->dcontexts = calloc(c_count, sizeof(float));
  g->dscores = calloc(p_count, sizeof(float));
  g->dqueries_projected = calloc(q_count, sizeof(float));
  g->dkeys_projected = calloc(k_count, sizeof(float));
  g->dvalues_projected = calloc(v_count, sizeof(float));
  if (!g->dcontexts || !g->dscores || !g->dqueries_projected ||
      !g->dkeys_projected || !g->dvalues_projected) {
    free_projection_gradients(g);
    return 0;
  }
  return 1;
}

static int compute_projection_gradients(
    const struct nvk_mha_training_f32_case *p,
    const struct nvk_mha_training_f32_tape *tape, const float *dout,
    struct projection_gradients *g) {
  if (!valid_case(p) || !tape || !tape->queries_projected ||
      !tape->keys_projected || !tape->values_projected ||
      !tape->probabilities || !tape->contexts || !dout || !g ||
      !allocate_projection_gradients(p, g))
    return 0;
  struct nvk_mha_training_f32_weight_layout layout;
  if (!nvk_mha_training_f32_weight_layout_for(p, &layout)) {
    free_projection_gradients(g);
    return 0;
  }
  const int q_width = effective_query_width(p);
  const int k_width = effective_key_width(p);
  const int v_width = effective_value_width(p);
  for (int b = 0; b < p->batch; ++b) {
    const int qlen = clamped_length(p->query_lengths[b], p->query_time);
    const int klen = clamped_length(p->key_lengths[b], p->key_time);
    for (int q = 0; q < qlen; ++q) {
      const size_t dy_row =
          ((size_t)b * p->query_time + q) * p->output_size;
      for (int h = 0; h < p->heads; ++h) {
        const size_t row = query_row(p, b, q, h);
        const float *probability =
            tape->probabilities + row * (size_t)p->key_time;
        float *dcontext = g->dcontexts + row * (size_t)v_width;
        double mean = 0.0;
        for (int v = 0; v < v_width; ++v) {
          double sum = 0.0;
          const size_t matrix =
              layout.o + ((size_t)h * p->output_size) * v_width + (size_t)v;
          for (int o = 0; o < p->output_size; ++o)
            sum += (double)p->weights[matrix + (size_t)o * v_width] *
                   dout[dy_row + (size_t)o];
          dcontext[v] = (float)sum;
        }
        for (int k = 0; k < klen; ++k) {
          const float *value = tape->values_projected +
                               key_row(p, b, k, h) * (size_t)v_width;
          double value_dot = 0.0;
          for (int v = 0; v < v_width; ++v)
            value_dot += (double)dcontext[v] * value[v];
          mean += (double)probability[k] * value_dot;
          for (int v = 0; v < v_width; ++v)
            g->dvalues_projected[key_row(p, b, k, h) * (size_t)v_width +
                                 (size_t)v] += probability[k] * dcontext[v];
        }
        for (int k = 0; k < klen; ++k) {
          const float *value = tape->values_projected +
                               key_row(p, b, k, h) * (size_t)v_width;
          double value_dot = 0.0;
          for (int v = 0; v < v_width; ++v)
            value_dot += (double)dcontext[v] * value[v];
          const float dscore = (float)((double)probability[k] *
                                       (value_dot - mean));
          g->dscores[row * (size_t)p->key_time + (size_t)k] = dscore;
          const float *key = tape->keys_projected +
                             key_row(p, b, k, h) * (size_t)k_width;
          const float *query = tape->queries_projected +
                               row * (size_t)q_width;
          for (int d = 0; d < q_width; ++d)
            g->dqueries_projected[row * (size_t)q_width + (size_t)d] +=
                p->scale * dscore * key[d];
          for (int d = 0; d < k_width; ++d)
            g->dkeys_projected[key_row(p, b, k, h) * (size_t)k_width +
                               (size_t)d] += p->scale * dscore * query[d];
        }
      }
    }
  }
  return 1;
}

int nvk_mha_training_f32_backward_data(
    const struct nvk_mha_training_f32_case *p,
    const struct nvk_mha_training_f32_tape *tape, const float *dout,
    float *dqueries, float *dkeys, float *dvalues) {
  if (!valid_case(p) || !dqueries || !dkeys || !dvalues) return 0;
  struct projection_gradients g = {0};
  if (!compute_projection_gradients(p, tape, dout, &g)) return 0;
  struct nvk_mha_training_f32_weight_layout layout;
  if (!nvk_mha_training_f32_weight_layout_for(p, &layout)) {
    free_projection_gradients(&g);
    return 0;
  }
  const int q_width = effective_query_width(p);
  const int k_width = effective_key_width(p);
  const int v_width = effective_value_width(p);
  memset(dqueries, 0, (size_t)p->batch * p->query_time * p->query_size *
                           sizeof(float));
  memset(dkeys, 0, (size_t)p->batch * p->key_time * p->key_size *
                        sizeof(float));
  memset(dvalues, 0, (size_t)p->batch * p->key_time * p->value_size *
                          sizeof(float));
  for (int b = 0; b < p->batch; ++b) {
    const int qlen = clamped_length(p->query_lengths[b], p->query_time);
    const int klen = clamped_length(p->key_lengths[b], p->key_time);
    for (int q = 0; q < qlen; ++q) {
      for (int h = 0; h < p->heads; ++h) {
        const size_t row = query_row(p, b, q, h);
        const float *dq = g.dqueries_projected + row * (size_t)q_width;
        const float *matrix = p->query_projection_size
                                  ? p->weights + layout.q +
                                        (size_t)h * q_width * p->query_size
                                  : NULL;
        for (int i = 0; i < p->query_size; ++i) {
          double sum = 0.0;
          if (matrix) {
            for (int d = 0; d < q_width; ++d)
              sum += (double)matrix[(size_t)d * p->query_size + i] * dq[d];
          } else {
            sum = dq[i];
          }
          dqueries[((size_t)b * p->query_time + q) * p->query_size + i] +=
              (float)sum;
        }
      }
    }
    for (int k = 0; k < klen; ++k) {
      for (int h = 0; h < p->heads; ++h) {
        const float *dk = g.dkeys_projected +
                          key_row(p, b, k, h) * (size_t)k_width;
        const float *dv = g.dvalues_projected +
                          key_row(p, b, k, h) * (size_t)v_width;
        const float *key_matrix = p->key_projection_size
                                      ? p->weights + layout.k +
                                            (size_t)h * k_width * p->key_size
                                      : NULL;
        const float *value_matrix = p->value_projection_size
                                        ? p->weights + layout.v +
                                              (size_t)h * v_width * p->value_size
                                        : NULL;
        for (int i = 0; i < p->key_size; ++i) {
          double sum = 0.0;
          if (key_matrix) {
            for (int d = 0; d < k_width; ++d)
              sum += (double)key_matrix[(size_t)d * p->key_size + i] * dk[d];
          } else {
            sum = dk[i];
          }
          dkeys[((size_t)b * p->key_time + k) * p->key_size + i] +=
              (float)sum;
        }
        for (int i = 0; i < p->value_size; ++i) {
          double sum = 0.0;
          if (value_matrix) {
            for (int d = 0; d < v_width; ++d)
              sum += (double)value_matrix[(size_t)d * p->value_size + i] * dv[d];
          } else {
            sum = dv[i];
          }
          dvalues[((size_t)b * p->key_time + k) * p->value_size + i] +=
              (float)sum;
        }
      }
    }
  }
  free_projection_gradients(&g);
  return 1;
}

int nvk_mha_training_f32_backward_weights(
    const struct nvk_mha_training_f32_case *p,
    const struct nvk_mha_training_f32_tape *tape, const float *dout,
    float *dweights) {
  if (!valid_case(p) || !dweights) return 0;
  struct projection_gradients g = {0};
  if (!compute_projection_gradients(p, tape, dout, &g)) return 0;
  struct nvk_mha_training_f32_weight_layout layout;
  if (!nvk_mha_training_f32_weight_layout_for(p, &layout)) {
    free_projection_gradients(&g);
    return 0;
  }
  const int q_width = effective_query_width(p);
  const int k_width = effective_key_width(p);
  const int v_width = effective_value_width(p);
  memset(dweights, 0, layout.total * sizeof(float));
  for (int h = 0; h < p->heads; ++h) {
    if (p->query_projection_size) {
      for (int d = 0; d < q_width; ++d) {
        double db = 0.0;
        for (int b = 0; b < p->batch; ++b) {
          const int qlen = clamped_length(p->query_lengths[b], p->query_time);
          for (int q = 0; q < qlen; ++q) {
            const float gradient = g.dqueries_projected[
                query_row(p, b, q, h) * (size_t)q_width + (size_t)d];
            if (p->use_biases) db += gradient;
            for (int i = 0; i < p->query_size; ++i) {
              const size_t wi = layout.q +
                                ((size_t)h * q_width + (size_t)d) *
                                    p->query_size + (size_t)i;
              const size_t xi =
                  ((size_t)b * p->query_time + q) * p->query_size + i;
              dweights[wi] += gradient * p->queries[xi];
            }
          }
        }
        if (p->use_biases)
          dweights[layout.q_bias + (size_t)h * q_width + (size_t)d] =
              (float)db;
      }
      /* Matrix additions above accumulate in float; they were zero-initialized. */
    }
    if (p->key_projection_size) {
      for (int d = 0; d < k_width; ++d) {
        double db = 0.0;
        for (int b = 0; b < p->batch; ++b) {
          const int klen = clamped_length(p->key_lengths[b], p->key_time);
          for (int k = 0; k < klen; ++k) {
            const float gradient = g.dkeys_projected[
                key_row(p, b, k, h) * (size_t)k_width + (size_t)d];
            if (p->use_biases) db += gradient;
            for (int i = 0; i < p->key_size; ++i) {
              const size_t wi = layout.k +
                                ((size_t)h * k_width + (size_t)d) *
                                    p->key_size + (size_t)i;
              const size_t xi =
                  ((size_t)b * p->key_time + k) * p->key_size + i;
              dweights[wi] += gradient * p->keys[xi];
            }
          }
        }
        if (p->use_biases)
          dweights[layout.k_bias + (size_t)h * k_width + (size_t)d] =
              (float)db;
      }
    }
    if (p->value_projection_size) {
      for (int d = 0; d < v_width; ++d) {
        double db = 0.0;
        for (int b = 0; b < p->batch; ++b) {
          const int klen = clamped_length(p->key_lengths[b], p->key_time);
          for (int k = 0; k < klen; ++k) {
            const float gradient = g.dvalues_projected[
                key_row(p, b, k, h) * (size_t)v_width + (size_t)d];
            if (p->use_biases) db += gradient;
            for (int i = 0; i < p->value_size; ++i) {
              const size_t wi = layout.v +
                                ((size_t)h * v_width + (size_t)d) *
                                    p->value_size + (size_t)i;
              const size_t xi =
                  ((size_t)b * p->key_time + k) * p->value_size + i;
              dweights[wi] += gradient * p->values[xi];
            }
          }
        }
        if (p->use_biases)
          dweights[layout.v_bias + (size_t)h * v_width + (size_t)d] =
              (float)db;
      }
    }
    for (int o = 0; o < p->output_size; ++o) {
      double db = 0.0;
      for (int d = 0; d < v_width; ++d) {
        double sum = 0.0;
        for (int b = 0; b < p->batch; ++b) {
          const int qlen = clamped_length(p->query_lengths[b], p->query_time);
          for (int q = 0; q < qlen; ++q) {
            const size_t dy_index =
                ((size_t)b * p->query_time + q) * p->output_size + o;
            const size_t context_index =
                query_row(p, b, q, h) * (size_t)v_width + (size_t)d;
            sum += (double)dout[dy_index] * tape->contexts[context_index];
          }
        }
        dweights[layout.o +
                 ((size_t)h * p->output_size + (size_t)o) * v_width +
                 (size_t)d] = (float)sum;
      }
      if (p->use_biases) {
        for (int b = 0; b < p->batch; ++b) {
          const int qlen = clamped_length(p->query_lengths[b], p->query_time);
          for (int q = 0; q < qlen; ++q)
            db += dout[((size_t)b * p->query_time + q) * p->output_size + o];
        }
        dweights[layout.o_bias + (size_t)h * p->output_size + o] = (float)db;
      }
    }
  }
  free_projection_gradients(&g);
  return 1;
}
