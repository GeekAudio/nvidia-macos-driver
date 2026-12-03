/*
 * CPU-only oracle for the implemented FP32 2D spatial-transformer formulas.
 * NVIDIA's cuDNN 9.28.1 docs confirm 2D bilinear sampling, theta/grid shapes,
 * and x-then-y coordinate order, but do not specify coordinate normalization
 * or the out-of-bounds derivative rule. These tests validate internal formula
 * consistency with an align-corners [-1,1], zero-padded bilinear convention;
 * they are not vendor-parity evidence.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct tensor_layout {
  uint32_t n, c, h, w;
  uint32_t stride_n, stride_c, stride_h, stride_w;
} tensor_layout;

typedef struct sample_value {
  float value, dx, dy;
} sample_value;

static size_t tensor_offset(const tensor_layout *layout, uint32_t n,
                            uint32_t c, uint32_t h, uint32_t w) {
  return (size_t)n * layout->stride_n + (size_t)c * layout->stride_c +
         (size_t)h * layout->stride_h + (size_t)w * layout->stride_w;
}

static float load_zero_padded(const float *x, const tensor_layout *layout,
                              uint32_t n, uint32_t c, int64_t h, int64_t w) {
  if (h < 0 || h >= layout->h || w < 0 || w >= layout->w)
    return 0.0f;
  return x[tensor_offset(layout, n, c, (uint32_t)h, (uint32_t)w)];
}

static sample_value sample_bilinear(const float *x, const tensor_layout *layout,
                                    uint32_t n, uint32_t c, float gx,
                                    float gy) {
  const float sx = (gx + 1.0f) * (float)(layout->w - 1u) * 0.5f;
  const float sy = (gy + 1.0f) * (float)(layout->h - 1u) * 0.5f;
  if (!(sx >= -1.0f && sx < (float)layout->w && sy >= -1.0f &&
        sy < (float)layout->h))
    return (sample_value){0.0f, 0.0f, 0.0f};
  const int64_t x0 = (int64_t)floorf(sx), y0 = (int64_t)floorf(sy);
  const int64_t x1 = x0 + 1, y1 = y0 + 1;
  const float fx = sx - (float)x0, fy = sy - (float)y0;
  const float v00 = load_zero_padded(x, layout, n, c, y0, x0);
  const float v01 = load_zero_padded(x, layout, n, c, y0, x1);
  const float v10 = load_zero_padded(x, layout, n, c, y1, x0);
  const float v11 = load_zero_padded(x, layout, n, c, y1, x1);
  const float top = v00 + fx * (v01 - v00);
  const float bottom = v10 + fx * (v11 - v10);
  return (sample_value){
      top + fy * (bottom - top),
      (1.0f - fy) * (v01 - v00) + fy * (v11 - v10),
      (1.0f - fx) * (v10 - v00) + fx * (v11 - v01)};
}

static void grid_forward(uint32_t n_count, uint32_t h_count, uint32_t w_count,
                         const float *theta, float *grid) {
  for (uint32_t n = 0; n < n_count; ++n)
    for (uint32_t h = 0; h < h_count; ++h)
      for (uint32_t w = 0; w < w_count; ++w) {
        const float bx = w_count > 1u
                             ? 2.0f * (float)w / (float)(w_count - 1u) - 1.0f
                             : 0.0f;
        const float by = h_count > 1u
                             ? 2.0f * (float)h / (float)(h_count - 1u) - 1.0f
                             : 0.0f;
        const float *t = theta + (size_t)n * 6u;
        const size_t p = ((size_t)n * h_count + h) * w_count + w;
        grid[2u * p] = t[0] * bx + t[1] * by + t[2];
        grid[2u * p + 1u] = t[3] * bx + t[4] * by + t[5];
      }
}

static void grid_backward(uint32_t n_count, uint32_t h_count, uint32_t w_count,
                          const float *dgrid, float *dtheta) {
  for (uint32_t n = 0; n < n_count; ++n)
    for (uint32_t row = 0; row < 2; ++row)
      for (uint32_t col = 0; col < 3; ++col) {
        float sum = 0.0f;
        for (uint32_t h = 0; h < h_count; ++h)
          for (uint32_t w = 0; w < w_count; ++w) {
            const float bx = w_count > 1u
                                 ? 2.0f * (float)w / (float)(w_count - 1u) - 1.0f
                                 : 0.0f;
            const float by = h_count > 1u
                                 ? 2.0f * (float)h / (float)(h_count - 1u) - 1.0f
                                 : 0.0f;
            const size_t p = ((size_t)n * h_count + h) * w_count + w;
            const float basis = col == 0 ? bx : col == 1 ? by : 1.0f;
            sum += dgrid[2u * p + row] * basis;
          }
        dtheta[(size_t)n * 6u + row * 3u + col] = sum;
      }
}

static void sampler_forward(const tensor_layout *x_layout, const float *x,
                            const float *grid, const tensor_layout *y_layout,
                            const float *y_prior, float alpha, float beta,
                            float *y) {
  for (uint32_t n = 0; n < x_layout->n; ++n)
    for (uint32_t c = 0; c < x_layout->c; ++c)
      for (uint32_t h = 0; h < x_layout->h; ++h)
        for (uint32_t w = 0; w < x_layout->w; ++w) {
          const size_t p = ((size_t)n * x_layout->h + h) * x_layout->w + w;
          const sample_value sample = sample_bilinear(
              x, x_layout, n, c, grid[2u * p], grid[2u * p + 1u]);
          const size_t out = tensor_offset(y_layout, n, c, h, w);
          const float prior = beta == 0.0f ? 0.0f : beta * y_prior[out];
          y[out] = alpha * sample.value + prior;
        }
}

static void sampler_backward(const tensor_layout *x_layout, const float *x,
                             const float *grid, const tensor_layout *dy_layout,
                             const float *dy, const tensor_layout *dx_layout,
                             float *dx, float alpha_dx, float beta_dx,
                             float *dgrid, float alpha_dgrid,
                             float beta_dgrid, const float *dgrid_prior) {
  const size_t dx_storage =
      (size_t)x_layout->n * dx_layout->stride_n;
  for (size_t i = 0; i < dx_storage; ++i)
    dx[i] = beta_dx == 0.0f ? 0.0f : beta_dx * dx[i];
  for (uint32_t n = 0; n < x_layout->n; ++n)
    for (uint32_t h = 0; h < x_layout->h; ++h)
      for (uint32_t w = 0; w < x_layout->w; ++w) {
        const size_t p = ((size_t)n * x_layout->h + h) * x_layout->w + w;
        const float gx = grid[2u * p], gy = grid[2u * p + 1u];
        const float sx = (gx + 1.0f) * (float)(x_layout->w - 1u) * 0.5f;
        const float sy = (gy + 1.0f) * (float)(x_layout->h - 1u) * 0.5f;
        float grad_gx = 0.0f, grad_gy = 0.0f;
        if (sx >= -1.0f && sx < (float)x_layout->w && sy >= -1.0f &&
            sy < (float)x_layout->h) {
          const int64_t x0 = (int64_t)floorf(sx), y0 = (int64_t)floorf(sy);
          const int64_t x1 = x0 + 1, y1 = y0 + 1;
          const float fx = sx - (float)x0, fy = sy - (float)y0;
          const float w00 = (1.0f - fx) * (1.0f - fy);
          const float w01 = fx * (1.0f - fy);
          const float w10 = (1.0f - fx) * fy;
          const float w11 = fx * fy;
          for (uint32_t c = 0; c < x_layout->c; ++c) {
            const size_t dy_offset = tensor_offset(dy_layout, n, c, h, w);
            const float upstream = dy[dy_offset];
            const float scaled = alpha_dx * upstream;
            if (y0 >= 0 && y0 < x_layout->h && x0 >= 0 && x0 < x_layout->w)
              dx[tensor_offset(dx_layout, n, c, (uint32_t)y0, (uint32_t)x0)] +=
                  scaled * w00;
            if (y0 >= 0 && y0 < x_layout->h && x1 >= 0 && x1 < x_layout->w)
              dx[tensor_offset(dx_layout, n, c, (uint32_t)y0, (uint32_t)x1)] +=
                  scaled * w01;
            if (y1 >= 0 && y1 < x_layout->h && x0 >= 0 && x0 < x_layout->w)
              dx[tensor_offset(dx_layout, n, c, (uint32_t)y1, (uint32_t)x0)] +=
                  scaled * w10;
            if (y1 >= 0 && y1 < x_layout->h && x1 >= 0 && x1 < x_layout->w)
              dx[tensor_offset(dx_layout, n, c, (uint32_t)y1, (uint32_t)x1)] +=
                  scaled * w11;
            const float v00 = load_zero_padded(x, x_layout, n, c, y0, x0);
            const float v01 = load_zero_padded(x, x_layout, n, c, y0, x1);
            const float v10 = load_zero_padded(x, x_layout, n, c, y1, x0);
            const float v11 = load_zero_padded(x, x_layout, n, c, y1, x1);
            const float sample_dx = (1.0f - fy) * (v01 - v00) +
                                    fy * (v11 - v10);
            const float sample_dy = (1.0f - fx) * (v10 - v00) +
                                    fx * (v11 - v01);
            grad_gx += upstream * sample_dx * (float)(x_layout->w - 1u) * 0.5f;
            grad_gy += upstream * sample_dy * (float)(x_layout->h - 1u) * 0.5f;
          }
        }
        const float old_x = beta_dgrid == 0.0f ? 0.0f : beta_dgrid * dgrid_prior[2u * p];
        const float old_y = beta_dgrid == 0.0f ? 0.0f : beta_dgrid * dgrid_prior[2u * p + 1u];
        dgrid[2u * p] = alpha_dgrid * grad_gx + old_x;
        dgrid[2u * p + 1u] = alpha_dgrid * grad_gy + old_y;
      }
}

static int close_enough(float actual, float expected, float tolerance) {
  return fabsf(actual - expected) <= tolerance * (1.0f + fabsf(expected));
}

static void require_close(const char *label, float actual, float expected,
                          float tolerance) {
  if (!close_enough(actual, expected, tolerance)) {
    fprintf(stderr, "%s: got %.9g, expected %.9g\n", label, actual,
            expected);
    exit(1);
  }
}

static float grid_objective(uint32_t n, uint32_t h, uint32_t w,
                            const float *theta, const float *dgrid) {
  size_t count = (size_t)n * h * w * 2u;
  float *grid = calloc(count, sizeof(float));
  if (!grid)
    exit(2);
  grid_forward(n, h, w, theta, grid);
  float objective = 0.0f;
  for (size_t i = 0; i < count; ++i)
    objective += grid[i] * dgrid[i];
  free(grid);
  return objective;
}

static float sampler_objective(const tensor_layout *layout, const float *x,
                               const float *grid, const float *dy,
                               const tensor_layout *dy_layout, float alpha) {
  const size_t storage = (size_t)layout->n * layout->c * layout->h * layout->w;
  const size_t dy_storage = (size_t)dy_layout->n * dy_layout->stride_n;
  float *prior = calloc(storage, sizeof(float));
  float *output = calloc(dy_storage, sizeof(float));
  if (!prior || !output)
    exit(2);
  sampler_forward(layout, x, grid, dy_layout, prior, alpha, 0.0f, output);
  float objective = 0.0f;
  for (uint32_t n = 0; n < layout->n; ++n)
    for (uint32_t c = 0; c < layout->c; ++c)
      for (uint32_t h = 0; h < layout->h; ++h)
        for (uint32_t w = 0; w < layout->w; ++w) {
          size_t index = tensor_offset(dy_layout, n, c, h, w);
          objective += output[index] * dy[index];
        }
  free(prior);
  free(output);
  return objective;
}

static void test_grid_generator(void) {
  const uint32_t n = 1, h = 3, w = 4;
  const float theta[6] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
  float grid[24] = {0};
  grid_forward(n, h, w, theta, grid);
  const float xs[4] = {-1.0f, -1.0f / 3.0f, 1.0f / 3.0f, 1.0f};
  const float ys[3] = {-1.0f, 0.0f, 1.0f};
  for (uint32_t y = 0; y < h; ++y)
    for (uint32_t x = 0; x < w; ++x) {
      const size_t p = ((size_t)y * w + x) * 2u;
      require_close("identity x", grid[p], xs[x], 1e-6f);
      require_close("identity y", grid[p + 1u], ys[y], 1e-6f);
    }

  float dgrid[24], dtheta[6];
  for (size_t i = 0; i < 24; ++i)
    dgrid[i] = (float)((int)(i % 7u) - 3) * 0.17f;
  grid_backward(n, h, w, dgrid, dtheta);
  const float step = 1e-3f;
  for (size_t i = 0; i < 6; ++i) {
    float plus[6], minus[6];
    memcpy(plus, theta, sizeof(theta));
    memcpy(minus, theta, sizeof(theta));
    plus[i] += step;
    minus[i] -= step;
    const float numeric =
        (grid_objective(n, h, w, plus, dgrid) -
         grid_objective(n, h, w, minus, dgrid)) /
        (2.0f * step);
    require_close("grid dtheta finite difference", dtheta[i], numeric, 2e-4f);
  }
}

static void test_sampler_gradients_and_layouts(void) {
  const tensor_layout x_layout = {1, 2, 2, 3, 12, 1, 6, 2}; /* NHWC */
  const tensor_layout y_layout = {1, 2, 2, 3, 12, 6, 3, 1}; /* NCHW */
  const tensor_layout dx_layout = {1, 2, 2, 3, 12, 6, 3, 1};
  const tensor_layout dy_layout = {1, 2, 2, 3, 12, 1, 6, 2};
  float x[12], y_prior[12], y[12], dy[12], dx[12], dgrid_prior[12];
  float grid[12] = {-0.35f, -0.20f, 0.12f, 0.33f, 0.45f, -0.12f,
                    -0.15f, 0.40f, 0.20f, -0.30f, 0.65f, 0.15f};
  for (uint32_t c = 0; c < 2; ++c)
    for (uint32_t h = 0; h < 2; ++h)
      for (uint32_t w = 0; w < 3; ++w) {
        const size_t input = tensor_offset(&x_layout, 0, c, h, w);
        x[input] = (float)(1u + c * 7u + h * 3u + w) * 0.4f;
        const size_t out = tensor_offset(&y_layout, 0, c, h, w);
        y_prior[out] = 0.25f + (float)out * 0.03f;
        y[out] = 0.0f;
        dx[out] = 0.15f;
        dy[tensor_offset(&dy_layout, 0, c, h, w)] =
            0.2f + (float)(c * 6u + h * 3u + w) * 0.07f;
      }
  for (size_t i = 0; i < 12; ++i)
    dgrid_prior[i] = -0.1f + (float)i * 0.02f;

  const float alpha = 0.7f, beta = 0.3f;
  sampler_forward(&x_layout, x, grid, &y_layout, y_prior, alpha, beta, y);
  const float alpha_dx = 0.7f, beta_dx = 0.4f;
  const float alpha_dgrid = 0.7f, beta_dgrid = -0.2f;
  float dgrid[12] = {0};
  sampler_backward(&x_layout, x, grid, &dy_layout, dy, &dx_layout, dx,
                   alpha_dx, beta_dx, dgrid, alpha_dgrid, beta_dgrid,
                   dgrid_prior);

  const float finite_step = 1e-3f;
  const size_t input_index = tensor_offset(&x_layout, 0, 1, 0, 1);
  float x_plus[12], x_minus[12];
  memcpy(x_plus, x, sizeof(x));
  memcpy(x_minus, x, sizeof(x));
  x_plus[input_index] += finite_step;
  x_minus[input_index] -= finite_step;
  const float numeric_dx =
      (sampler_objective(&x_layout, x_plus, grid, dy, &dy_layout, alpha) -
       sampler_objective(&x_layout, x_minus, grid, dy, &dy_layout, alpha)) /
      (2.0f * finite_step);
  const size_t dx_index = tensor_offset(&dx_layout, 0, 1, 0, 1);
  const float expected_dx =
      alpha_dx == 0.0f ? 0.0f
                       : dx[dx_index] - beta_dx * 0.15f;
  require_close("sampler dx finite difference", expected_dx, numeric_dx,
                3e-4f);

  const size_t grid_index = 2u * 2u + 1u;
  float grid_plus[12], grid_minus[12];
  memcpy(grid_plus, grid, sizeof(grid));
  memcpy(grid_minus, grid, sizeof(grid));
  grid_plus[grid_index] += finite_step;
  grid_minus[grid_index] -= finite_step;
  const float numeric_dgrid =
      (sampler_objective(&x_layout, x, grid_plus, dy, &dy_layout, alpha) -
       sampler_objective(&x_layout, x, grid_minus, dy, &dy_layout, alpha)) /
      (2.0f * finite_step);
  const float expected_dgrid =
      dgrid[grid_index] - beta_dgrid * dgrid_prior[grid_index];
  require_close("sampler dgrid finite difference", expected_dgrid,
                numeric_dgrid, 4e-4f);

  /* A far out-of-range coordinate contributes zero under this oracle. */
  float out_grid[12];
  memcpy(out_grid, grid, sizeof(grid));
  out_grid[0] = 3.0f;
  float output[12] = {0};
  sampler_forward(&x_layout, x, out_grid, &y_layout, y_prior, 1.0f, 0.0f,
                  output);
  require_close("far OOB zero sample",
                output[tensor_offset(&y_layout, 0, 0, 0, 0)], 0.0f, 1e-7f);
}

int main(void) {
  test_grid_generator();
  test_sampler_gradients_and_layouts();
  puts("cudnn spatial-transformer CPU oracle: PASS");
  return 0;
}
