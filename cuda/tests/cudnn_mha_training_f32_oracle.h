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
  int output_size;
  float scale;
  const int *query_lengths;
  const int *key_lengths;
  const int *window_lo;
  const int *window_hi;
  const float *queries; /* [batch, query_time, query_size] */
  const float *keys;    /* [batch, key_time, key_size] */
  const float *values;  /* [batch, key_time, value_size] */
  const float *weights; /* [head, output_size, value_size], then bias */
  int use_output_bias;
};

struct nvk_mha_training_f32_tape {
  float *probabilities; /* [batch, query_time, head, key_time] */
  float *contexts;      /* [batch, query_time, head, value_size] */
};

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

size_t nvk_mha_training_f32_tape_bytes(const struct nvk_mha_training_f32_case *p);

#endif
