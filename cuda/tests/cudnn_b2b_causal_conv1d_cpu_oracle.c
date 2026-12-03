/*
 * CPU math oracle for NVIDIA's decomposed B2B causal-conv equations. The
 * backward routine checks gradient values only; it deliberately makes no
 * claim about the low-level C ABI's output-buffer accumulation contract.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { BATCH = 2, DIM = 2, SEQ_LEN = 4, KERNEL_PROJ = 3, KERNEL_MIXER = 2 };
enum { PROJECTIONS = 3 };
enum {
  X_COUNT = BATCH * DIM * PROJECTIONS * SEQ_LEN,
  PROJ_WEIGHT_COUNT = DIM * PROJECTIONS * KERNEL_PROJ,
  MIXER_WEIGHT_COUNT = DIM * KERNEL_MIXER,
  OUTPUT_COUNT = BATCH * DIM * SEQ_LEN
};

static size_t x_index(int n, int d, int r, int t) {
  return ((((size_t)n * DIM + (size_t)d) * PROJECTIONS + (size_t)r) *
          SEQ_LEN) +
         (size_t)t;
}

static size_t proj_weight_index(int d, int r, int tap) {
  return (((size_t)d * PROJECTIONS + (size_t)r) * KERNEL_PROJ) +
         (size_t)tap;
}

static size_t output_index(int n, int d, int t) {
  return ((size_t)n * DIM + (size_t)d) * SEQ_LEN + (size_t)t;
}

static float projection(const float *x, const float *weights, int n, int d,
                        int r, int t) {
  float sum = 0.0f;
  for (int tap = 0; tap < KERNEL_PROJ; ++tap) {
    const int lag = KERNEL_PROJ - 1 - tap;
    if (t >= lag)
      sum += x[x_index(n, d, r, t - lag)] *
             weights[proj_weight_index(d, r, tap)];
  }
  return sum;
}

static void forward(const float *x, const float *weights_proj,
                    const float *weights_mixer, const float *skip_bias,
                    float *y, float *y_gated) {
  float gate[OUTPUT_COUNT];
  float proj0[OUTPUT_COUNT];
  for (int n = 0; n < BATCH; ++n)
    for (int d = 0; d < DIM; ++d)
      for (int t = 0; t < SEQ_LEN; ++t) {
        const size_t oi = output_index(n, d, t);
        const float p0 = projection(x, weights_proj, n, d, 0, t);
        const float p1 = projection(x, weights_proj, n, d, 1, t);
        const float p2 = projection(x, weights_proj, n, d, 2, t);
        proj0[oi] = p0;
        gate[oi] = p1 * p2;
      }

  for (int n = 0; n < BATCH; ++n)
    for (int d = 0; d < DIM; ++d)
      for (int t = 0; t < SEQ_LEN; ++t) {
        float mixer = 0.0f;
        for (int tap = 0; tap < KERNEL_MIXER; ++tap) {
          const int lag = KERNEL_MIXER - 1 - tap;
          if (t >= lag)
            mixer += gate[output_index(n, d, t - lag)] *
                     weights_mixer[(size_t)d * KERNEL_MIXER + tap];
        }
        const size_t oi = output_index(n, d, t);
        y[oi] = mixer + skip_bias[d] * gate[oi];
        y_gated[oi] = y[oi] * proj0[oi];
      }
}

static void backward_math(const float *x, const float *weights_proj,
                          const float *weights_mixer, const float *skip_bias,
                          const float *y, const float *dy, float *dx,
                          float *dweights_proj, float *dweights_mixer,
                          float *dskip_bias) {
  float proj[ BATCH * DIM * PROJECTIONS * SEQ_LEN ];
  float gate[OUTPUT_COUNT];
  float grad_y[OUTPUT_COUNT];
  float grad_gate[OUTPUT_COUNT];
  float grad_proj[BATCH * DIM * PROJECTIONS * SEQ_LEN];
  memset(dx, 0, X_COUNT * sizeof(float));
  memset(dweights_proj, 0, PROJ_WEIGHT_COUNT * sizeof(float));
  memset(dweights_mixer, 0, MIXER_WEIGHT_COUNT * sizeof(float));
  memset(dskip_bias, 0, DIM * sizeof(float));

  for (int n = 0; n < BATCH; ++n)
    for (int d = 0; d < DIM; ++d)
      for (int r = 0; r < PROJECTIONS; ++r)
        for (int t = 0; t < SEQ_LEN; ++t)
          proj[x_index(n, d, r, t)] =
              projection(x, weights_proj, n, d, r, t);

  for (int n = 0; n < BATCH; ++n)
    for (int d = 0; d < DIM; ++d)
      for (int t = 0; t < SEQ_LEN; ++t) {
        const size_t oi = output_index(n, d, t);
        const float p0 = proj[x_index(n, d, 0, t)];
        const float p1 = proj[x_index(n, d, 1, t)];
        const float p2 = proj[x_index(n, d, 2, t)];
        gate[oi] = p1 * p2;
        grad_y[oi] = dy[oi] * p0;
        grad_proj[x_index(n, d, 0, t)] = dy[oi] * y[oi];
        grad_gate[oi] = grad_y[oi] * skip_bias[d];
      }

  for (int n = 0; n < BATCH; ++n)
    for (int d = 0; d < DIM; ++d)
      for (int t = 0; t < SEQ_LEN; ++t) {
        float sum = 0.0f;
        const int last_output =
            t + KERNEL_MIXER - 1 < SEQ_LEN ? t + KERNEL_MIXER - 1
                                            : SEQ_LEN - 1;
        for (int output_t = t; output_t <= last_output; ++output_t) {
          const int lag = output_t - t;
          const float weight =
              weights_mixer[(size_t)d * KERNEL_MIXER +
                            (KERNEL_MIXER - 1 - lag)];
          sum += grad_y[output_index(n, d, output_t)] * weight;
        }
        grad_gate[output_index(n, d, t)] += sum;
      }

  for (int d = 0; d < DIM; ++d) {
    for (int tap = 0; tap < KERNEL_MIXER; ++tap) {
      const int lag = KERNEL_MIXER - 1 - tap;
      float sum = 0.0f;
      for (int n = 0; n < BATCH; ++n)
        for (int t = lag; t < SEQ_LEN; ++t)
          sum += grad_y[output_index(n, d, t)] *
                 gate[output_index(n, d, t - lag)];
      dweights_mixer[(size_t)d * KERNEL_MIXER + tap] = sum;
    }
    for (int n = 0; n < BATCH; ++n)
      for (int t = 0; t < SEQ_LEN; ++t) {
        const size_t oi = output_index(n, d, t);
        dskip_bias[d] += grad_y[oi] * gate[oi];
        grad_proj[x_index(n, d, 1, t)] =
            grad_gate[oi] * proj[x_index(n, d, 2, t)];
        grad_proj[x_index(n, d, 2, t)] =
            grad_gate[oi] * proj[x_index(n, d, 1, t)];
      }
  }

  for (int n = 0; n < BATCH; ++n)
    for (int d = 0; d < DIM; ++d)
      for (int r = 0; r < PROJECTIONS; ++r)
        for (int t = 0; t < SEQ_LEN; ++t) {
          float sum = 0.0f;
          const int last_output =
              t + KERNEL_PROJ - 1 < SEQ_LEN ? t + KERNEL_PROJ - 1
                                             : SEQ_LEN - 1;
          for (int output_t = t; output_t <= last_output; ++output_t) {
            const int lag = output_t - t;
            sum += grad_proj[x_index(n, d, r, output_t)] *
                   weights_proj[proj_weight_index(
                       d, r, KERNEL_PROJ - 1 - lag)];
          }
          dx[x_index(n, d, r, t)] = sum;
        }

  for (int d = 0; d < DIM; ++d)
    for (int r = 0; r < PROJECTIONS; ++r)
      for (int tap = 0; tap < KERNEL_PROJ; ++tap) {
        const int lag = KERNEL_PROJ - 1 - tap;
        float sum = 0.0f;
        for (int n = 0; n < BATCH; ++n)
          for (int t = lag; t < SEQ_LEN; ++t)
            sum += grad_proj[x_index(n, d, r, t)] *
                   x[x_index(n, d, r, t - lag)];
        dweights_proj[proj_weight_index(d, r, tap)] = sum;
      }
}

static float objective(const float *x, const float *weights_proj,
                       const float *weights_mixer, const float *skip_bias,
                       const float *dy) {
  float y[OUTPUT_COUNT], y_gated[OUTPUT_COUNT];
  forward(x, weights_proj, weights_mixer, skip_bias, y, y_gated);
  double loss = 0.0;
  for (int i = 0; i < OUTPUT_COUNT; ++i)
    loss += (double)y_gated[i] * dy[i];
  return (float)loss;
}

static void check_close(const char *name, int index, float actual,
                        float expected) {
  const float tolerance = 3.0e-3f * (1.0f + fabsf(expected));
  if (!isfinite(actual) || fabsf(actual - expected) > tolerance) {
    fprintf(stderr, "%s[%d]: got %.9g, expected %.9g, tol %.3g\n", name,
            index, actual, expected, tolerance);
    exit(EXIT_FAILURE);
  }
}

static void verify_gradients(void) {
  float x[X_COUNT], wp[PROJ_WEIGHT_COUNT], wm[MIXER_WEIGHT_COUNT];
  float skip[DIM], dy[OUTPUT_COUNT], y[OUTPUT_COUNT], y_gated[OUTPUT_COUNT];
  float dx[X_COUNT], dwp[PROJ_WEIGHT_COUNT], dwm[MIXER_WEIGHT_COUNT];
  float dskip[DIM], px[X_COUNT], pwp[PROJ_WEIGHT_COUNT];
  float pwm[MIXER_WEIGHT_COUNT], pskip[DIM];
  for (int i = 0; i < X_COUNT; ++i)
    x[i] = ((i * 7) % 17 - 8) * 0.063f;
  for (int i = 0; i < PROJ_WEIGHT_COUNT; ++i)
    wp[i] = ((i * 5) % 11 - 5) * 0.081f;
  for (int i = 0; i < MIXER_WEIGHT_COUNT; ++i)
    wm[i] = ((i * 3) % 9 - 4) * 0.073f;
  for (int i = 0; i < DIM; ++i)
    skip[i] = (i - 1) * 0.17f;
  for (int i = 0; i < OUTPUT_COUNT; ++i)
    dy[i] = ((i * 11) % 13 - 6) * 0.059f;

  forward(x, wp, wm, skip, y, y_gated);
  backward_math(x, wp, wm, skip, y, dy, dx, dwp, dwm, dskip);
  const float epsilon = 1.0e-3f;
  for (int i = 0; i < X_COUNT; ++i) {
    memcpy(px, x, sizeof(x));
    px[i] += epsilon;
    const float plus = objective(px, wp, wm, skip, dy);
    px[i] -= 2.0f * epsilon;
    const float minus = objective(px, wp, wm, skip, dy);
    check_close("dx", i, dx[i], (plus - minus) / (2.0f * epsilon));
  }
  for (int i = 0; i < PROJ_WEIGHT_COUNT; ++i) {
    memcpy(pwp, wp, sizeof(wp));
    pwp[i] += epsilon;
    const float plus = objective(x, pwp, wm, skip, dy);
    pwp[i] -= 2.0f * epsilon;
    const float minus = objective(x, pwp, wm, skip, dy);
    check_close("dweights_proj", i, dwp[i],
                (plus - minus) / (2.0f * epsilon));
  }
  for (int i = 0; i < MIXER_WEIGHT_COUNT; ++i) {
    memcpy(pwm, wm, sizeof(wm));
    pwm[i] += epsilon;
    const float plus = objective(x, wp, pwm, skip, dy);
    pwm[i] -= 2.0f * epsilon;
    const float minus = objective(x, wp, pwm, skip, dy);
    check_close("dweights_mixer", i, dwm[i],
                (plus - minus) / (2.0f * epsilon));
  }
  for (int i = 0; i < DIM; ++i) {
    memcpy(pskip, skip, sizeof(skip));
    pskip[i] += epsilon;
    const float plus = objective(x, wp, wm, pskip, dy);
    pskip[i] -= 2.0f * epsilon;
    const float minus = objective(x, wp, wm, pskip, dy);
    check_close("dskip_bias", i, dskip[i],
                (plus - minus) / (2.0f * epsilon));
  }
}

#ifndef NVK_CUDNN_B2B_CAUSAL_ORACLE_NO_MAIN
int main(void) {
  verify_gradients();
  puts("B2B causal convolution CPU oracle passed (forward decomposition and backward finite differences)");
  return EXIT_SUCCESS;
}
#endif
