#include "cudnn_rnn_tanh_f32_oracle.h"
#include "cudnn_rnn_tanh_f32_test_data.h"

#include <math.h>
#include <stdio.h>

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
  puts("RNN vanilla TANH FP32 CPU oracle passed");
  return 0;
}
