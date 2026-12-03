#ifndef NVK_CUDNN_ATTN_F32_ORACLE_H
#define NVK_CUDNN_ATTN_F32_ORACLE_H

struct nvk_attn_f32_oracle_params {
  int n_heads;
  int q_size;
  int k_size;
  int v_size;
  int q_proj_size;
  int k_proj_size;
  int v_proj_size;
  int o_proj_size;
  float sm_scaler;
  int use_biases;
};

struct nvk_attn_f32_oracle_weights {
  const float *q;
  const float *k;
  const float *v;
  const float *o;
  const float *q_bias;
  const float *k_bias;
  const float *v_bias;
  const float *o_bias;
};

/* Host reference for one query vector and a half-open key window [lo, hi).
 * Matrix blocks use [head, projected, original] row-major order. */
int nvk_attn_f32_oracle_forward(
    const struct nvk_attn_f32_oracle_params *params,
    const struct nvk_attn_f32_oracle_weights *weights, const float *query,
    const float *keys, const float *values, int key_count, int lo, int hi,
    const float *residual, float *output, int output_capacity);

#endif
