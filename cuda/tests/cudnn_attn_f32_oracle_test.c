#include "cudnn_attn_f32_oracle.h"

#include <math.h>
#include <stdio.h>

#define CHECK(condition)                                                       \
  do {                                                                          \
    if (!(condition)) {                                                         \
      fprintf(stderr, "check failed at %s:%d: %s\n", __FILE__, __LINE__,     \
              #condition);                                                      \
      return 1;                                                                 \
    }                                                                           \
  } while (0)

static int near(float actual, float expected) {
  return fabsf(actual - expected) <= 2.0e-5f;
}

int main(void) {
  const struct nvk_attn_f32_oracle_params params = {
      .n_heads = 1,
      .q_size = 2,
      .k_size = 2,
      .v_size = 2,
      .q_proj_size = 2,
      .k_proj_size = 2,
      .v_proj_size = 2,
      .o_proj_size = 2,
      .sm_scaler = 0.5f,
      .use_biases = 0,
  };
  const float identity[] = {1, 0, 0, 1};
  const struct nvk_attn_f32_oracle_weights weights = {
      .q = identity,
      .k = identity,
      .v = identity,
      .o = identity,
  };
  const float query[] = {1, 0};
  const float keys[] = {1, 0, 0, 1};
  const float values[] = {10, 0, 0, 20};
  const float residual[] = {2, -1};
  float output[2] = {0, 0};

  CHECK(nvk_attn_f32_oracle_forward(&params, &weights, query, keys, values, 2,
                                   0, 2, residual, output, 2) == 2);
  CHECK(near(output[0], 8.224593f));
  CHECK(near(output[1], 6.55082f));

  CHECK(nvk_attn_f32_oracle_forward(&params, &weights, query, keys, values, 2,
                                   1, 2, residual, output, 2) == 2);
  CHECK(near(output[0], 2.0f) && near(output[1], 19.0f));

  CHECK(nvk_attn_f32_oracle_forward(&params, &weights, query, keys, values, 2,
                                   2, 2, residual, output, 2) == 2);
  CHECK(near(output[0], 2.0f) && near(output[1], -1.0f));

  CHECK(nvk_attn_f32_oracle_forward(&params, &weights, query, keys, values, 2,
                                   0, 3, residual, output, 2) == 0);
  return 0;
}
