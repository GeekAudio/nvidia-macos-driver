/* CPU reference for the official contiguous NWH causal-convolution layout. */
#define NVK_CUDNN_CAUSAL_ORACLE_NO_MAIN
#include "cudnn_causal_conv1d_cpu_oracle.c"

static size_t causal_nwh_index(int n, int t, int c) {
  return ((size_t)n * SEQ_LEN + (size_t)t) * DIM + (size_t)c;
}

static void causal_nwh_fail(const char *message) {
  fprintf(stderr, "%s\n", message);
  exit(EXIT_FAILURE);
}

static void causal_nwh_check_close(const char *name, int index, float actual,
                                   float expected) {
  const float tolerance = 2.0e-6f * (1.0f + fabsf(expected));
  if (!isfinite(actual) || fabsf(actual - expected) > tolerance) {
    fprintf(stderr, "%s[%d]: got %.9g, expected %.9g\n", name, index,
            actual, expected);
    exit(EXIT_FAILURE);
  }
}

static float causal_nwh_pre(const float *x, const float *weight,
                            const float *bias, int n, int t, int c) {
  float value = bias[c];
  for (int tap = 0; tap < KERNEL_SIZE; ++tap) {
    const int lag = KERNEL_SIZE - 1 - tap;
    if (t >= lag)
      value += x[causal_nwh_index(n, t - lag, c)] *
               weight[(size_t)tap * DIM + c];
  }
  return value;
}

static void causal_nwh_forward(const float *x, const float *weight,
                               const float *bias, int activation, float *y) {
  for (int n = 0; n < BATCH; ++n)
    for (int t = 0; t < SEQ_LEN; ++t)
      for (int c = 0; c < DIM; ++c)
        y[causal_nwh_index(n, t, c)] =
            activate(causal_nwh_pre(x, weight, bias, n, t, c), activation);
}

static void causal_nwh_backward(const float *x, const float *weight,
                               const float *bias, const float *dy,
                               int activation, float *dx, float *dweight,
                               float *dbias) {
  for (int n = 0; n < BATCH; ++n)
    for (int t = 0; t < SEQ_LEN; ++t)
      for (int c = 0; c < DIM; ++c) {
        float sum = 0.0f;
        const int last_output =
            t + KERNEL_SIZE - 1 < SEQ_LEN ? t + KERNEL_SIZE - 1 : SEQ_LEN - 1;
        for (int output_t = t; output_t <= last_output; ++output_t) {
          const int lag = output_t - t;
          const float pre = causal_nwh_pre(x, weight, bias, n, output_t, c);
          sum += dy[causal_nwh_index(n, output_t, c)] *
                 activation_gradient(pre, activation) *
                 weight[(size_t)(KERNEL_SIZE - 1 - lag) * DIM + c];
        }
        dx[causal_nwh_index(n, t, c)] = sum;
      }

  for (int tap = 0; tap < KERNEL_SIZE; ++tap) {
    const int lag = KERNEL_SIZE - 1 - tap;
    for (int c = 0; c < DIM; ++c) {
      float sum = 0.0f;
      for (int n = 0; n < BATCH; ++n)
        for (int t = lag; t < SEQ_LEN; ++t) {
          const float pre = causal_nwh_pre(x, weight, bias, n, t, c);
          sum += dy[causal_nwh_index(n, t, c)] *
                 activation_gradient(pre, activation) *
                 x[causal_nwh_index(n, t - lag, c)];
        }
      dweight[(size_t)tap * DIM + c] += sum;
    }
  }

  for (int c = 0; c < DIM; ++c) {
    float sum = 0.0f;
    for (int n = 0; n < BATCH; ++n)
      for (int t = 0; t < SEQ_LEN; ++t) {
        const float pre = causal_nwh_pre(x, weight, bias, n, t, c);
        sum += dy[causal_nwh_index(n, t, c)] *
               activation_gradient(pre, activation);
      }
    dbias[c] += sum;
  }
}

static void causal_nwh_fill_inputs(float *x, float *weight, float *bias,
                                   float *dy) {
  for (int n = 0; n < BATCH; ++n)
    for (int t = 0; t < SEQ_LEN; ++t)
      for (int c = 0; c < DIM; ++c) {
        const size_t nhw = x_index(n, c, t);
        const size_t nwh = causal_nwh_index(n, t, c);
        x[nwh] = ((int)((nhw * 7u) % 19u) - 9) * 0.071f;
        dy[nwh] = ((int)((nhw * 11u) % 17u) - 8) * 0.083f;
      }
  for (int tap = 0; tap < KERNEL_SIZE; ++tap)
    for (int c = 0; c < DIM; ++c) {
      const size_t nhw_weight = (size_t)c * KERNEL_SIZE + tap;
      weight[(size_t)tap * DIM + c] =
          ((int)((nhw_weight * 5u) % 13u) - 6) * 0.097f;
    }
  for (int c = 0; c < DIM; ++c)
    bias[c] = (c - 1) * 0.13f;
}

static void causal_nwh_verify_cpu_oracle(void) {
  run_case(ACTIVATION_IDENTITY);
  run_case(ACTIVATION_SILU);
  float nhw_x[ELEMENTS], nhw_weight[WEIGHTS], bias[DIM], nhw_dy[ELEMENTS];
  float nwh_x[ELEMENTS], nwh_weight[WEIGHTS], nwh_dy[ELEMENTS];
  float nhw_y[ELEMENTS], nwh_y[ELEMENTS], nwh_expected_y[ELEMENTS];
  float nhw_dx[ELEMENTS], nwh_dx[ELEMENTS], nwh_expected_dx[ELEMENTS];
  float nhw_dw[WEIGHTS], nwh_dw[WEIGHTS], nwh_expected_dw[WEIGHTS];
  float nhw_db[DIM], nwh_db[DIM];

  for (int i = 0; i < ELEMENTS; ++i) {
    nhw_x[i] = ((i * 7) % 19 - 9) * 0.071f;
    nhw_dy[i] = ((i * 11) % 17 - 8) * 0.083f;
  }
  for (int i = 0; i < WEIGHTS; ++i)
    nhw_weight[i] = ((i * 5) % 13 - 6) * 0.097f;
  for (int c = 0; c < DIM; ++c)
    bias[c] = (c - 1) * 0.13f;
  causal_nwh_fill_inputs(nwh_x, nwh_weight, bias, nwh_dy);

  for (int n = 0; n < BATCH; ++n)
    for (int t = 0; t < SEQ_LEN; ++t)
      for (int c = 0; c < DIM; ++c) {
        const size_t nhw = x_index(n, c, t);
        const size_t nwh = causal_nwh_index(n, t, c);
        if (nhw_x[nhw] != nwh_x[nwh] || nhw_dy[nhw] != nwh_dy[nwh])
          causal_nwh_fail("NWH CPU oracle input transpose mismatch");
      }
  for (int tap = 0; tap < KERNEL_SIZE; ++tap)
    for (int c = 0; c < DIM; ++c)
      if (nhw_weight[c * KERNEL_SIZE + tap] !=
          nwh_weight[(size_t)tap * DIM + c])
        causal_nwh_fail("NWH CPU oracle filter transpose mismatch");

  for (int activation = ACTIVATION_IDENTITY; activation <= ACTIVATION_SILU;
       ++activation) {
    forward(nhw_x, nhw_weight, bias, activation, nhw_y);
    causal_nwh_forward(nwh_x, nwh_weight, bias, activation, nwh_y);
    for (int n = 0; n < BATCH; ++n)
      for (int t = 0; t < SEQ_LEN; ++t)
        for (int c = 0; c < DIM; ++c) {
          const size_t nhw = x_index(n, c, t);
          const size_t nwh = causal_nwh_index(n, t, c);
          nwh_expected_y[nwh] = nhw_y[nhw];
        }
    for (int i = 0; i < ELEMENTS; ++i)
      causal_nwh_check_close("NWH forward", i, nwh_y[i], nwh_expected_y[i]);

    for (int tap = 0; tap < KERNEL_SIZE; ++tap)
      for (int c = 0; c < DIM; ++c) {
        const size_t nwh = (size_t)tap * DIM + c;
        const size_t nhw = (size_t)c * KERNEL_SIZE + tap;
        nhw_dw[nhw] = 0.07f + nwh * 0.002f;
        nwh_dw[nwh] = nhw_dw[nhw];
      }
    for (int c = 0; c < DIM; ++c)
      nhw_db[c] = nwh_db[c] = -0.14f + c * 0.03f;
    backward(nhw_x, nhw_weight, bias, nhw_dy, activation, nhw_dx, nhw_dw,
             nhw_db);
    causal_nwh_backward(nwh_x, nwh_weight, bias, nwh_dy, activation, nwh_dx,
                        nwh_dw, nwh_db);
    for (int n = 0; n < BATCH; ++n)
      for (int t = 0; t < SEQ_LEN; ++t)
        for (int c = 0; c < DIM; ++c) {
          const size_t nhw = x_index(n, c, t);
          const size_t nwh = causal_nwh_index(n, t, c);
          nwh_expected_dx[nwh] = nhw_dx[nhw];
        }
    for (int tap = 0; tap < KERNEL_SIZE; ++tap)
      for (int c = 0; c < DIM; ++c)
        nwh_expected_dw[(size_t)tap * DIM + c] =
            nhw_dw[(size_t)c * KERNEL_SIZE + tap];
    for (int i = 0; i < ELEMENTS; ++i)
      causal_nwh_check_close("NWH dx", i, nwh_dx[i], nwh_expected_dx[i]);
    for (int i = 0; i < WEIGHTS; ++i)
      causal_nwh_check_close("NWH accumulated dweight", i, nwh_dw[i],
                             nwh_expected_dw[i]);
    for (int c = 0; c < DIM; ++c)
      causal_nwh_check_close("NWH accumulated dbias", c, nwh_db[c],
                             nhw_db[c]);
  }
}

#ifndef NVK_CUDNN_CAUSAL_NWH_ORACLE_NO_MAIN
int main(void) {
  run_case(ACTIVATION_IDENTITY);
  run_case(ACTIVATION_SILU);
  causal_nwh_verify_cpu_oracle();
  puts("causal convolution NWH CPU oracle passed (layout and accumulated gradients)");
  return 0;
}
#endif
