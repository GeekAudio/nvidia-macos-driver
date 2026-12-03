#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

static void bn_finalize_reference(const float *scale, const float *bias,
                                  const float *running_mean,
                                  const float *running_variance,
                                  size_t channels, size_t parameter_stride,
                                  float *equivalent_scale,
                                  float *equivalent_bias,
                                  size_t equivalent_stride, double epsilon) {
  const float epsilon_f32 = (float)epsilon;
  for (size_t channel = 0; channel < channels; ++channel) {
    const size_t parameter_index = channel * parameter_stride;
    const size_t equivalent_index = channel * equivalent_stride;
    const float gamma = scale[parameter_index];
    const float beta = bias[parameter_index];
    const float mean = running_mean[parameter_index];
    const float variance = running_variance[parameter_index];
    const float standard_deviation =
        sqrtf(variance + epsilon_f32);
    const float eq_scale = gamma / standard_deviation;
    if (equivalent_scale)
      equivalent_scale[equivalent_index] = eq_scale;
    if (equivalent_bias)
      equivalent_bias[equivalent_index] = beta - mean * eq_scale;
  }
}

static int nearly_equal(float actual, float expected, float tolerance) {
  return isfinite(actual) && fabsf(actual - expected) <= tolerance;
}

static int check_float(const char *label, float actual, float expected) {
  if (!nearly_equal(actual, expected, 2.0e-6f)) {
    fprintf(stderr, "%s mismatch: got %.9g expected %.9g\n", label,
            (double)actual, (double)expected);
    return 0;
  }
  return 1;
}

int main(void) {
  const float pad = -99.0f;
  const float scale[] = {-2.0f, pad, 0.5f, pad, 3.0f};
  const float bias[] = {1.0f, pad, -1.0f, pad, 5.0f};
  const float running_mean[] = {2.0f, pad, -4.0f, pad, 0.25f};
  const float running_variance[] = {3.0f, pad, 8.0f, pad, 15.0f};
  float equivalent_scale[7] = {pad, pad, pad, pad, pad, pad, pad};
  float equivalent_bias[7] = {pad, pad, pad, pad, pad, pad, pad};
  bn_finalize_reference(scale, bias, running_mean, running_variance, 3, 2,
                        equivalent_scale, equivalent_bias, 3, 1.0);

  if (!check_float("eqscale[0]", equivalent_scale[0], -2.0f / sqrtf(4.0f)) ||
      !check_float("eqscale[3]", equivalent_scale[3], 0.5f / sqrtf(9.0f)) ||
      !check_float("eqscale[6]", equivalent_scale[6], 3.0f / sqrtf(16.0f)) ||
      !check_float("eqbias[0]", equivalent_bias[0], 1.0f - 2.0f * -1.0f) ||
      !check_float("eqbias[3]", equivalent_bias[3], -1.0f - -4.0f / 6.0f) ||
      !check_float("eqbias[6]", equivalent_bias[6], 5.0f - 0.25f * 0.75f))
    return EXIT_FAILURE;

  if (equivalent_scale[1] != pad || equivalent_scale[2] != pad ||
      equivalent_scale[4] != pad || equivalent_scale[5] != pad ||
      equivalent_bias[1] != pad || equivalent_bias[2] != pad ||
      equivalent_bias[4] != pad || equivalent_bias[5] != pad) {
    fputs("padded output elements were unexpectedly modified\n", stderr);
    return EXIT_FAILURE;
  }

  float bias_only[7] = {pad, pad, pad, pad, pad, pad, pad};
  bn_finalize_reference(scale, bias, running_mean, running_variance, 3, 2,
                        NULL, bias_only, 3, 1.0);
  if (!check_float("bias-only[0]", bias_only[0], 3.0f) ||
      !check_float("bias-only[3]", bias_only[3], -1.0f + 2.0f / 3.0f) ||
      !check_float("bias-only[6]", bias_only[6], 4.8125f))
    return EXIT_FAILURE;

  float scale_only[7] = {pad, pad, pad, pad, pad, pad, pad};
  bn_finalize_reference(scale, bias, running_mean, running_variance, 3, 2,
                        scale_only, NULL, 3, 1.0);
  if (!check_float("scale-only[0]", scale_only[0], -1.0f) ||
      !check_float("scale-only[3]", scale_only[3], 1.0f / 6.0f) ||
      !check_float("scale-only[6]", scale_only[6], 0.75f))
    return EXIT_FAILURE;
  if (scale_only[1] != pad || scale_only[2] != pad || scale_only[4] != pad ||
      scale_only[5] != pad) {
    fputs("scale-only padded output elements were unexpectedly modified\n",
          stderr);
    return EXIT_FAILURE;
  }

  puts("cuDNN BN finalize F32 CPU oracle passed (padded strides, both outputs, scale-only, bias-only)");
  return EXIT_SUCCESS;
}
