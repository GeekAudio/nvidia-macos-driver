#ifndef NVK_CUDNN_MHA_TRAINING_F32_ORACLE_H
#define NVK_CUDNN_MHA_TRAINING_F32_ORACLE_H

#include <stddef.h>

struct nvk_mha_training_f32_case {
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
  int output_size; /* O projection width per head. */
  float scale;
  const int *query_lengths;
  const int *key_lengths;
  const int *window_lo;
  const int *window_hi;
  const float *queries; /* [batch, query_time, query_size] */
  const float *keys;    /* [batch, key_time, key_size] */
  const float *values;  /* [batch, key_time, value_size] */
  const float *weights; /* cuDNN Q,K,V,O matrices then Q,K,V,O biases. */
  int use_biases;
};

/* Offsets are float elements in the official packed MHA weight buffer. */
struct nvk_mha_training_f32_weight_layout {
  size_t q;
  size_t k;
  size_t v;
  size_t o;
  size_t q_bias;
  size_t k_bias;
  size_t v_bias;
  size_t o_bias;
  size_t total;
};

struct nvk_mha_training_f32_tape {
  float *queries_projected; /* [batch, query_time, head, q_projection_size] */
  float *keys_projected;    /* [batch, key_time, head, k_projection_size] */
  float *values_projected;  /* [batch, key_time, head, v_projection_size] */
  float *probabilities;     /* [batch, query_time, head, key_time] */
  float *contexts;          /* [batch, query_time, head, v_projection_size] */
};

int nvk_mha_training_f32_weight_layout_for(
    const struct nvk_mha_training_f32_case *p,
    struct nvk_mha_training_f32_weight_layout *layout);
int nvk_mha_training_f32_tape_bind(
    const struct nvk_mha_training_f32_case *p, void *memory, size_t bytes,
    struct nvk_mha_training_f32_tape *tape);
int nvk_mha_training_f32_forward(const struct nvk_mha_training_f32_case *p,
                                 struct nvk_mha_training_f32_tape *tape,
                                 const float *residual, float *out);
int nvk_mha_training_f32_backward_data(
    const struct nvk_mha_training_f32_case *p,
    const struct nvk_mha_training_f32_tape *tape, const float *dout,
    float *dqueries, float *dkeys, float *dvalues);
int nvk_mha_training_f32_backward_weights(
    const struct nvk_mha_training_f32_case *p,
    const struct nvk_mha_training_f32_tape *tape, const float *dout,
    float *dweights);

size_t nvk_mha_training_f32_tape_bytes(
    const struct nvk_mha_training_f32_case *p);

#endif
