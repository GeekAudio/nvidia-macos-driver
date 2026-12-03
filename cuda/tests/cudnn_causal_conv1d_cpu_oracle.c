/* CPU finite-difference oracle for the documented depthwise causal operation. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { BATCH = 2, DIM = 3, SEQ_LEN = 5, KERNEL_SIZE = 4 };
enum { ELEMENTS = BATCH * DIM * SEQ_LEN, WEIGHTS = DIM * KERNEL_SIZE };
enum { ACTIVATION_IDENTITY = 0, ACTIVATION_SILU = 1 };

static size_t x_index(int n, int c, int t) {
  return ((size_t)n * DIM + (size_t)c) * SEQ_LEN + (size_t)t;
}

static float activate(float value, int activation) {
  if (activation == ACTIVATION_IDENTITY)
    return value;
  const float sigmoid = 1.0f / (1.0f + expf(-value));
  return value * sigmoid;
}

static float activation_gradient(float value, int activation) {
  if (activation == ACTIVATION_IDENTITY)
    return 1.0f;
  const float sigmoid = 1.0f / (1.0f + expf(-value));
  return sigmoid * (1.0f + value * (1.0f - sigmoid));
}

static float pre_activation(const float *x, const float *weight,
                            const float *bias, int n, int c, int t) {
  float value = bias[c];
  for (int tap = 0; tap < KERNEL_SIZE; ++tap) {
    const int lag = KERNEL_SIZE - 1 - tap;
    if (t >= lag)
      value += x[x_index(n, c, t - lag)] * weight[c * KERNEL_SIZE + tap];
  }
  return value;
}

static void forward(const float *x, const float *weight, const float *bias,
                    int activation, float *y) {
  for (int n = 0; n < BATCH; ++n)
    for (int c = 0; c < DIM; ++c)
      for (int t = 0; t < SEQ_LEN; ++t)
        y[x_index(n, c, t)] =
            activate(pre_activation(x, weight, bias, n, c, t), activation);
}

static void backward(const float *x, const float *weight, const float *bias,
                     const float *dy, int activation, float *dx, float *dweight,
                     float *dbias) {
  for (int n = 0; n < BATCH; ++n) {
    for (int c = 0; c < DIM; ++c) {
      for (int t = 0; t < SEQ_LEN; ++t) {
        float sum = 0.0f;
        const int last_output =
            t + KERNEL_SIZE - 1 < SEQ_LEN ? t + KERNEL_SIZE - 1 : SEQ_LEN - 1;
        for (int output_t = t; output_t <= last_output; ++output_t) {
          const int lag = output_t - t;
          const float pre =
              pre_activation(x, weight, bias, n, c, output_t);
          sum += dy[x_index(n, c, output_t)] *
                 activation_gradient(pre, activation) *
                 weight[c * KERNEL_SIZE + KERNEL_SIZE - 1 - lag];
        }
        dx[x_index(n, c, t)] = sum;
      }
    }
  }

  for (int c = 0; c < DIM; ++c) {
    for (int tap = 0; tap < KERNEL_SIZE; ++tap) {
      const int lag = KERNEL_SIZE - 1 - tap;
      float sum = 0.0f;
      for (int n = 0; n < BATCH; ++n)
        for (int t = lag; t < SEQ_LEN; ++t) {
          const float pre = pre_activation(x, weight, bias, n, c, t);
          sum += dy[x_index(n, c, t)] * activation_gradient(pre, activation) *
                 x[x_index(n, c, t - lag)];
        }
      dweight[c * KERNEL_SIZE + tap] += sum;
    }

    float sum = 0.0f;
    for (int n = 0; n < BATCH; ++n)
      for (int t = 0; t < SEQ_LEN; ++t) {
        const float pre = pre_activation(x, weight, bias, n, c, t);
        sum += dy[x_index(n, c, t)] * activation_gradient(pre, activation);
      }
    dbias[c] += sum;
  }
}

static float objective(const float *x, const float *weight, const float *bias,
                       const float *dy, int activation) {
  float y[ELEMENTS];
  forward(x, weight, bias, activation, y);
  double result = 0.0;
  for (int i = 0; i < ELEMENTS; ++i)
    result += (double)y[i] * dy[i];
  return (float)result;
}

static void check_close(const char *name, int index, float actual,
                        float expected) {
  const float tolerance = 2.5e-3f * (1.0f + fabsf(expected));
  if (!isfinite(actual) || fabsf(actual - expected) > tolerance) {
    fprintf(stderr, "%s[%d]: got %.9g, expected %.9g (tol %.3g)\n", name,
            index, actual, expected, tolerance);
    exit(1);
  }
}

static void run_case(int activation) {
  float x[ELEMENTS], weight[WEIGHTS], bias[DIM], dy[ELEMENTS];
  float dx[ELEMENTS], dweight[WEIGHTS], dbias[DIM];
  for (int i = 0; i < ELEMENTS; ++i) {
    x[i] = ((i * 7) % 19 - 9) * 0.071f;
    dy[i] = ((i * 11) % 17 - 8) * 0.083f;
  }
  for (int i = 0; i < WEIGHTS; ++i)
    weight[i] = ((i * 5) % 13 - 6) * 0.097f;
  for (int i = 0; i < DIM; ++i)
    bias[i] = (i - 1) * 0.13f;
  for (int i = 0; i < ELEMENTS; ++i)
    dx[i] = NAN;
  for (int i = 0; i < WEIGHTS; ++i)
    dweight[i] = 0.17f + i * 0.003f;
  for (int i = 0; i < DIM; ++i)
    dbias[i] = -0.21f + i * 0.04f;

  const float initial_dweight[WEIGHTS] = {
      0.17f, 0.173f, 0.176f, 0.179f, 0.182f, 0.185f,
      0.188f, 0.191f, 0.194f, 0.197f, 0.2f,   0.203f};
  const float initial_dbias[DIM] = {-0.21f, -0.17f, -0.13f};
  backward(x, weight, bias, dy, activation, dx, dweight, dbias);

  float perturbed_x[ELEMENTS], perturbed_weight[WEIGHTS], perturbed_bias[DIM];
  const float epsilon = 1.0e-3f;
  for (int i = 0; i < ELEMENTS; ++i) {
    memcpy(perturbed_x, x, sizeof(x));
    perturbed_x[i] += epsilon;
    const float plus = objective(perturbed_x, weight, bias, dy, activation);
    perturbed_x[i] -= 2.0f * epsilon;
    const float minus = objective(perturbed_x, weight, bias, dy, activation);
    check_close("dx", i, dx[i], (plus - minus) / (2.0f * epsilon));
  }
  for (int i = 0; i < WEIGHTS; ++i) {
    memcpy(perturbed_weight, weight, sizeof(weight));
    perturbed_weight[i] += epsilon;
    const float plus = objective(x, perturbed_weight, bias, dy, activation);
    perturbed_weight[i] -= 2.0f * epsilon;
    const float minus = objective(x, perturbed_weight, bias, dy, activation);
    check_close("dweight", i, dweight[i] - initial_dweight[i],
                (plus - minus) / (2.0f * epsilon));
  }
  for (int i = 0; i < DIM; ++i) {
    memcpy(perturbed_bias, bias, sizeof(bias));
    perturbed_bias[i] += epsilon;
    const float plus = objective(x, weight, perturbed_bias, dy, activation);
    perturbed_bias[i] -= 2.0f * epsilon;
    const float minus = objective(x, weight, perturbed_bias, dy, activation);
    check_close("dbias", i, dbias[i] - initial_dbias[i],
                (plus - minus) / (2.0f * epsilon));
  }
}

#ifndef NVK_CUDNN_CAUSAL_ORACLE_NO_MAIN
int main(void) {
  run_case(ACTIVATION_IDENTITY);
  run_case(ACTIVATION_SILU);
  puts("causal convolution CPU oracle passed (identity, SiLU, finite differences)");
  return 0;
}
#endif
