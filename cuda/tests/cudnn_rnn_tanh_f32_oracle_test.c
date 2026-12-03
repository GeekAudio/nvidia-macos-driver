#include "cudnn_rnn_tanh_f32_oracle.h"
#include "cudnn_rnn_tanh_f32_test_data.h"
#include "../kernels/cudnn/rnn_tanh_training_f32_abi.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static float training_loss(const float *x, const float *weights,
                           const float *hx) {
  float y[NVK_RNN_TANH_FIXTURE_TIME * NVK_RNN_TANH_FIXTURE_BATCH *
          NVK_RNN_TANH_FIXTURE_HIDDEN];
  float hy[NVK_RNN_TANH_FIXTURE_BATCH * NVK_RNN_TANH_FIXTURE_HIDDEN];
  if (nvk_cudnn_rnn_tanh_f32_cpu_oracle(
          x, weights, nvk_rnn_tanh_fixture_lengths, hx,
          NVK_RNN_TANH_FIXTURE_TIME, NVK_RNN_TANH_FIXTURE_BATCH,
          NVK_RNN_TANH_FIXTURE_INPUT, NVK_RNN_TANH_FIXTURE_HIDDEN, 0, -7.5f,
          y, hy) != 0)
    return NAN;
  float loss = 0.0f;
  for (size_t index = 0; index < sizeof(y) / sizeof(y[0]); ++index)
    loss += y[index] * nvk_rnn_tanh_fixture_dy[index];
  for (size_t index = 0; index < sizeof(hy) / sizeof(hy[0]); ++index)
    loss += hy[index] * nvk_rnn_tanh_fixture_dhy[index];
  return loss;
}

static int check_finite_difference(const char *name, float analytic,
                                   float numeric) {
  const float tolerance = 4.0e-4f * (1.0f + fabsf(numeric));
  if (!isfinite(analytic) || !isfinite(numeric) ||
      fabsf(analytic - numeric) > tolerance) {
    fprintf(stderr, "%s analytic %.8g, finite difference %.8g\n", name,
            analytic, numeric);
    return 0;
  }
  return 1;
}

static int check_array(const char *name, const float *actual,
                       const float *expected, size_t count) {
  const float tolerance = 2.0e-6f;
  for (size_t index = 0; index < count; ++index) {
    const float difference = fabsf(actual[index] - expected[index]);
    if (difference > tolerance * (1.0f + fabsf(expected[index]))) {
      fprintf(stderr, "%s[%zu] = %.9g, expected %.9g\n", name, index,
              actual[index], expected[index]);
      return 0;
    }
  }
  return 1;
}

int main(void) {
  nvk_cudnn_rnn_tanh_training_reserve_v1 reserve_layout;
  if (nvk_cudnn_rnn_tanh_training_reserve_layout(
          NVK_RNN_TANH_FIXTURE_TIME, NVK_RNN_TANH_FIXTURE_BATCH,
          NVK_RNN_TANH_FIXTURE_INPUT, NVK_RNN_TANH_FIXTURE_HIDDEN,
          &reserve_layout) != 0 ||
      reserve_layout.magic != NVK_CUDNN_RNN_TANH_TRAINING_RESERVE_MAGIC ||
      reserve_layout.sequence_lengths_offset != 64 ||
      reserve_layout.hidden_values_offset != 72 ||
      reserve_layout.hidden_deltas_offset != 120 ||
      reserve_layout.total_bytes != 168) {
    fputs("TANH training reserve lengths/regions are not laid out correctly\n",
          stderr);
    return 1;
  }
  float y[sizeof(nvk_rnn_tanh_fixture_expected_y) /
          sizeof(nvk_rnn_tanh_fixture_expected_y[0])];
  float hy[sizeof(nvk_rnn_tanh_fixture_expected_hy) /
           sizeof(nvk_rnn_tanh_fixture_expected_hy[0])];
  if (nvk_cudnn_rnn_tanh_f32_cpu_oracle(
          nvk_rnn_tanh_fixture_x, nvk_rnn_tanh_fixture_weights,
          nvk_rnn_tanh_fixture_lengths, nvk_rnn_tanh_fixture_hx,
          NVK_RNN_TANH_FIXTURE_TIME, NVK_RNN_TANH_FIXTURE_BATCH,
          NVK_RNN_TANH_FIXTURE_INPUT, NVK_RNN_TANH_FIXTURE_HIDDEN, 0, -7.5f,
          y, hy) != 0 ||
      !check_array("y", y, nvk_rnn_tanh_fixture_expected_y,
                   sizeof(y) / sizeof(y[0])) ||
      !check_array("hy", hy, nvk_rnn_tanh_fixture_expected_hy,
                   sizeof(hy) / sizeof(hy[0])))
    return 1;

  int32_t invalid_lengths[NVK_RNN_TANH_FIXTURE_BATCH] = {3, 4};
  if (nvk_cudnn_rnn_tanh_f32_cpu_oracle(
          nvk_rnn_tanh_fixture_x, nvk_rnn_tanh_fixture_weights,
          invalid_lengths, nvk_rnn_tanh_fixture_hx,
          NVK_RNN_TANH_FIXTURE_TIME, NVK_RNN_TANH_FIXTURE_BATCH,
          NVK_RNN_TANH_FIXTURE_INPUT, NVK_RNN_TANH_FIXTURE_HIDDEN, 0, -7.5f,
          y, hy) != -2) {
    fputs("oracle accepted a sequence length greater than max sequence length\n",
          stderr);
    return 1;
  }
  int32_t zero_lengths[NVK_RNN_TANH_FIXTURE_BATCH] = {0, 0};
  if (nvk_cudnn_rnn_tanh_f32_cpu_oracle(
          nvk_rnn_tanh_fixture_x, nvk_rnn_tanh_fixture_weights,
          zero_lengths, nvk_rnn_tanh_fixture_hx,
          NVK_RNN_TANH_FIXTURE_TIME, NVK_RNN_TANH_FIXTURE_BATCH,
          NVK_RNN_TANH_FIXTURE_INPUT, NVK_RNN_TANH_FIXTURE_HIDDEN, 0, -7.5f,
          y, hy) != 0) {
    fputs("oracle rejected valid zero-length sequences\n", stderr);
    return 1;
  }
  for (size_t index = 0; index < sizeof(y) / sizeof(y[0]); ++index) {
    if (y[index] != -7.5f) {
      fputs("zero-length sequence output was not padding fill\n", stderr);
      return 1;
    }
  }
  if (!check_array("zero-length hy", hy, nvk_rnn_tanh_fixture_hx,
                   sizeof(hy) / sizeof(hy[0])))
    return 1;
  if (nvk_cudnn_rnn_tanh_f32_cpu_oracle(
          nvk_rnn_tanh_fixture_x, nvk_rnn_tanh_fixture_weights,
          nvk_rnn_tanh_fixture_lengths, nvk_rnn_tanh_fixture_hx,
          NVK_RNN_TANH_FIXTURE_TIME, NVK_RNN_TANH_FIXTURE_BATCH,
          NVK_RNN_TANH_FIXTURE_INPUT, NVK_RNN_TANH_FIXTURE_HIDDEN, 1, -7.5f,
          y, hy) != -1) {
    fputs("oracle accepted unsupported non-sequence-major layout\n", stderr);
    return 1;
  }

  float dx[NVK_RNN_TANH_FIXTURE_TIME * NVK_RNN_TANH_FIXTURE_BATCH *
           NVK_RNN_TANH_FIXTURE_INPUT];
  float dhx[NVK_RNN_TANH_FIXTURE_BATCH * NVK_RNN_TANH_FIXTURE_HIDDEN];
  float dweights[NVK_RNN_TANH_FIXTURE_WEIGHT_ELEMENTS];
  if (nvk_cudnn_rnn_tanh_f32_training_cpu_oracle(
          nvk_rnn_tanh_fixture_x, nvk_rnn_tanh_fixture_weights,
          nvk_rnn_tanh_fixture_lengths, nvk_rnn_tanh_fixture_hx,
          nvk_rnn_tanh_fixture_dy, nvk_rnn_tanh_fixture_dhy,
          NVK_RNN_TANH_FIXTURE_TIME, NVK_RNN_TANH_FIXTURE_BATCH,
          NVK_RNN_TANH_FIXTURE_INPUT, NVK_RNN_TANH_FIXTURE_HIDDEN, 0, -7.5f,
          dx, dhx, dweights) != 0)
    return 1;

  float x_copy[sizeof(nvk_rnn_tanh_fixture_x) / sizeof(float)];
  float weight_copy[sizeof(nvk_rnn_tanh_fixture_weights) / sizeof(float)];
  float hx_copy[sizeof(nvk_rnn_tanh_fixture_hx) / sizeof(float)];
  memcpy(x_copy, nvk_rnn_tanh_fixture_x, sizeof(x_copy));
  memcpy(weight_copy, nvk_rnn_tanh_fixture_weights, sizeof(weight_copy));
  memcpy(hx_copy, nvk_rnn_tanh_fixture_hx, sizeof(hx_copy));
  const float epsilon = 1.0e-3f;
  x_copy[3] += epsilon;
  const float x_positive = training_loss(x_copy, weight_copy, hx_copy);
  x_copy[3] -= 2.0f * epsilon;
  const float x_negative = training_loss(x_copy, weight_copy, hx_copy);
  x_copy[3] += epsilon;
  if (!check_finite_difference("dX[3]", dx[3],
                               (x_positive - x_negative) /
                                   (2.0f * epsilon)))
    return 1;

  weight_copy[1] += epsilon;
  const float w_positive = training_loss(x_copy, weight_copy, hx_copy);
  weight_copy[1] -= 2.0f * epsilon;
  const float w_negative = training_loss(x_copy, weight_copy, hx_copy);
  weight_copy[1] += epsilon;
  if (!check_finite_difference("dWeight[1]", dweights[1],
                               (w_positive - w_negative) /
                                   (2.0f * epsilon)))
    return 1;

  hx_copy[2] += epsilon;
  const float hx_positive = training_loss(x_copy, weight_copy, hx_copy);
  hx_copy[2] -= 2.0f * epsilon;
  const float hx_negative = training_loss(x_copy, weight_copy, hx_copy);
  hx_copy[2] += epsilon;
  if (!check_finite_difference("dhx[2]", dhx[2],
                               (hx_positive - hx_negative) /
                                   (2.0f * epsilon)))
    return 1;

  const int32_t zero_length_sequences[NVK_RNN_TANH_FIXTURE_BATCH] = {3, 0};
  if (nvk_cudnn_rnn_tanh_f32_training_cpu_oracle(
          nvk_rnn_tanh_fixture_x, nvk_rnn_tanh_fixture_weights,
          zero_length_sequences, nvk_rnn_tanh_fixture_hx,
          nvk_rnn_tanh_fixture_dy, nvk_rnn_tanh_fixture_dhy,
          NVK_RNN_TANH_FIXTURE_TIME, NVK_RNN_TANH_FIXTURE_BATCH,
          NVK_RNN_TANH_FIXTURE_INPUT, NVK_RNN_TANH_FIXTURE_HIDDEN, 0, -7.5f,
          dx, dhx, dweights) != 0 ||
      !check_array("zero-length dhx", dhx + NVK_RNN_TANH_FIXTURE_HIDDEN,
                   nvk_rnn_tanh_fixture_dhy + NVK_RNN_TANH_FIXTURE_HIDDEN,
                   NVK_RNN_TANH_FIXTURE_HIDDEN))
    return 1;

  puts("RNN vanilla TANH FP32 CPU oracle passed");
  return 0;
}
