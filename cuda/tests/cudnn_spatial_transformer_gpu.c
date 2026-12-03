/*
 * Linked GPU acceptance fixture for the local FP32 2D Spatial Transformer.
 *
 * The expected values below exercise the implementation's align-corners
 * [-1,1], zero-padded bilinear convention. cuDNN 9.28.1 documentation
 * confirms 2D bilinear sampling and x/y grid ordering, but does not specify
 * coordinate normalization or out-of-range derivative rules. Passing this
 * fixture is not evidence of NVIDIA binary parity, especially at boundaries.
 * This fixture was added for later device execution; compile/link validation
 * does not execute a kernel or claim GPU runtime validation.
 */
#include <cuda_runtime_api.h>
#include <cudnn.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
  kN = 1,
  kC = 2,
  kH = 3,
  kW = 4,
  kPixels = kN * kH * kW,
  kElements = kN * kC * kH * kW,
  kGridElements = kPixels * 2
};

static const int kDimensions[4] = {kN, kC, kH, kW};
static const int kNchwStrides[4] = {kC * kH * kW, kH * kW, kW, 1};
static const int kNhwcStrides[4] = {kH * kW * kC, 1, kW * kC, kC};
static const float kSentinel = -913.75f;

#define REQUIRE(condition)                                                    \
  do {                                                                        \
    if (!(condition)) {                                                       \
      fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #condition);           \
      exit(1);                                                                \
    }                                                                         \
  } while (0)

#define CUDA(call)                                                            \
  do {                                                                        \
    cudaError_t result_ = (call);                                             \
    if (result_ != cudaSuccess) {                                             \
      fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(result_));       \
      exit(1);                                                                \
    }                                                                         \
  } while (0)

#define DNN(call)                                                             \
  do {                                                                        \
    cudnnStatus_t result_ = (call);                                           \
    if (result_ != CUDNN_STATUS_SUCCESS) {                                    \
      fprintf(stderr, "%s: %d (%s)\n", #call, (int)result_,                 \
              cudnnGetErrorString(result_));                                  \
      exit(1);                                                                \
    }                                                                         \
  } while (0)

typedef struct Sample {
  float value;
  float dx;
  float dy;
} Sample;

static size_t offset4(const int strides[4], int n, int c, int h, int w) {
  return (size_t)n * (size_t)strides[0] + (size_t)c * (size_t)strides[1] +
         (size_t)h * (size_t)strides[2] + (size_t)w * (size_t)strides[3];
}

static float load_zero_padded(const float *x, int n, int c, int h, int w) {
  if (h < 0 || h >= kH || w < 0 || w >= kW)
    return 0.0f;
  return x[offset4(kNchwStrides, n, c, h, w)];
}

static Sample reference_sample(const float *x, float gx, float gy, int n,
                               int c) {
  const float sx = (gx + 1.0f) * (float)(kW - 1) * 0.5f;
  const float sy = (gy + 1.0f) * (float)(kH - 1) * 0.5f;
  if (!(sx >= -1.0f && sx < (float)kW && sy >= -1.0f && sy < (float)kH))
    return (Sample){0.0f, 0.0f, 0.0f};
  const int x0 = (int)floorf(sx), y0 = (int)floorf(sy);
  const int x1 = x0 + 1, y1 = y0 + 1;
  const float fx = sx - (float)x0, fy = sy - (float)y0;
  const float v00 = load_zero_padded(x, n, c, y0, x0);
  const float v01 = load_zero_padded(x, n, c, y0, x1);
  const float v10 = load_zero_padded(x, n, c, y1, x0);
  const float v11 = load_zero_padded(x, n, c, y1, x1);
  const float top = v00 + fx * (v01 - v00);
  const float bottom = v10 + fx * (v11 - v10);
  return (Sample){top + fy * (bottom - top),
                  (1.0f - fy) * (v01 - v00) + fy * (v11 - v10),
                  (1.0f - fx) * (v10 - v00) + fx * (v11 - v01)};
}

static int close_enough(float actual, float expected) {
  return fabsf(actual - expected) <= 3e-5f * (1.0f + fabsf(expected));
}

static void require_close(const char *label, size_t index, float actual,
                          float expected) {
  if (!close_enough(actual, expected)) {
    fprintf(stderr, "%s[%zu]: got %.9g, expected %.9g\n", label, index,
            actual, expected);
    exit(1);
  }
}

static void copy_to_device(float *device, const float *host, size_t count,
                           const char *label) {
  CUDA(cudaMemcpy(device, host, count * sizeof(float), cudaMemcpyHostToDevice));
  (void)label;
}

static void copy_from_device(float *host, const float *device, size_t count,
                             const char *label) {
  CUDA(cudaMemcpy(host, device, count * sizeof(float), cudaMemcpyDeviceToHost));
  (void)label;
}

static void verify_grid_forward(const float *theta, float *expected) {
  for (int h = 0; h < kH; ++h)
    for (int w = 0; w < kW; ++w) {
      const float x = 2.0f * (float)w / (float)(kW - 1) - 1.0f;
      const float y = 2.0f * (float)h / (float)(kH - 1) - 1.0f;
      const size_t p = (size_t)h * kW + w;
      expected[2u * p] = theta[0] * x + theta[1] * y + theta[2];
      expected[2u * p + 1u] = theta[3] * x + theta[4] * y + theta[5];
    }
}

static void verify_grid_backward(const float *dgrid, float *expected) {
  for (int row = 0; row < 2; ++row)
    for (int col = 0; col < 3; ++col) {
      float sum = 0.0f;
      for (int h = 0; h < kH; ++h)
        for (int w = 0; w < kW; ++w) {
          const float x = 2.0f * (float)w / (float)(kW - 1) - 1.0f;
          const float y = 2.0f * (float)h / (float)(kH - 1) - 1.0f;
          const float basis = col == 0 ? x : col == 1 ? y : 1.0f;
          sum += dgrid[2u * ((size_t)h * kW + w) + (size_t)row] * basis;
        }
      expected[row * 3 + col] = sum;
    }
}

static void verify_sampler_forward(const float *x, const float *grid,
                                   const float *y_prior, float alpha,
                                   float beta, float *expected) {
  memcpy(expected, y_prior, (size_t)kElements * sizeof(float));
  for (int c = 0; c < kC; ++c)
    for (int h = 0; h < kH; ++h)
      for (int w = 0; w < kW; ++w) {
        const size_t p = (size_t)h * kW + w;
        const size_t output = offset4(kNhwcStrides, 0, c, h, w);
        const Sample sample = reference_sample(x, grid[2u * p],
                                               grid[2u * p + 1u], 0, c);
        expected[output] = alpha * sample.value +
                           (beta == 0.0f ? 0.0f : beta * y_prior[output]);
      }
}

static void verify_sampler_backward(const float *x, const float *grid,
                                    const float *dy, const float *dx_prior,
                                    const float *dgrid_prior, float alpha_dx,
                                    float beta_dx, float alpha_dgrid,
                                    float beta_dgrid, float *dx_expected,
                                    float *dgrid_expected) {
  for (size_t i = 0; i < (size_t)kElements; ++i)
    dx_expected[i] = beta_dx == 0.0f ? 0.0f : beta_dx * dx_prior[i];
  for (size_t i = 0; i < (size_t)kGridElements; ++i)
    dgrid_expected[i] = beta_dgrid == 0.0f ? 0.0f : beta_dgrid * dgrid_prior[i];

  for (int h = 0; h < kH; ++h)
    for (int w = 0; w < kW; ++w) {
      const size_t p = (size_t)h * kW + w;
      const float gx = grid[2u * p], gy = grid[2u * p + 1u];
      const float sx = (gx + 1.0f) * (float)(kW - 1) * 0.5f;
      const float sy = (gy + 1.0f) * (float)(kH - 1) * 0.5f;
      if (!(sx >= -1.0f && sx < (float)kW && sy >= -1.0f &&
            sy < (float)kH))
        continue;
      const int x0 = (int)floorf(sx), y0 = (int)floorf(sy);
      const int x1 = x0 + 1, y1 = y0 + 1;
      const float fx = sx - (float)x0, fy = sy - (float)y0;
      const float weights[4] = {(1.0f - fx) * (1.0f - fy),
                                fx * (1.0f - fy),
                                (1.0f - fx) * fy, fx * fy};
      const int sample_x[4] = {x0, x1, x0, x1};
      const int sample_y[4] = {y0, y0, y1, y1};
      float grad_gx = 0.0f, grad_gy = 0.0f;
      for (int c = 0; c < kC; ++c) {
        const float upstream = dy[offset4(kNchwStrides, 0, c, h, w)];
        for (int corner = 0; corner < 4; ++corner)
          if (sample_x[corner] >= 0 && sample_x[corner] < kW &&
              sample_y[corner] >= 0 && sample_y[corner] < kH)
            dx_expected[offset4(kNhwcStrides, 0, c, sample_y[corner],
                                sample_x[corner])] +=
                alpha_dx * upstream * weights[corner];
        const Sample sample = reference_sample(x, gx, gy, 0, c);
        grad_gx += upstream * sample.dx * (float)(kW - 1) * 0.5f;
        grad_gy += upstream * sample.dy * (float)(kH - 1) * 0.5f;
      }
      dgrid_expected[2u * p] += alpha_dgrid * grad_gx;
      dgrid_expected[2u * p + 1u] += alpha_dgrid * grad_gy;
    }
}

int main(void) {
  const float theta[6] = {0.90f, 0.10f, 0.20f, -0.10f, 1.10f, -0.15f};
  float grid[kGridElements], grid_expected[kGridElements];
  float sampler_grid[kGridElements];
  float dgrid[kGridElements], dgrid_expected[kGridElements];
  float theta_gradient[6], theta_gradient_expected[6];
  float x[kElements], y_prior[kElements], y[kElements], y_got[kElements];
  float dy[kElements], dx_prior[kElements], dx[kElements], dx_got[kElements];
  float dgrid_prior[kGridElements], dgrid_got[kGridElements];

  for (int c = 0; c < kC; ++c)
    for (int h = 0; h < kH; ++h)
      for (int w = 0; w < kW; ++w) {
        x[offset4(kNchwStrides, 0, c, h, w)] =
            0.25f + (float)(c * 13 + h * 4 + w) * 0.375f;
        y_prior[offset4(kNhwcStrides, 0, c, h, w)] =
            0.5f + (float)(c * 12 + h * kW + w) * 0.03125f;
        dy[offset4(kNchwStrides, 0, c, h, w)] =
            0.125f + (float)(c * 12 + h * kW + w) * 0.0625f;
        dx_prior[offset4(kNhwcStrides, 0, c, h, w)] =
            -0.25f + (float)(c * 12 + h * kW + w) * 0.015625f;
      }
  verify_grid_forward(theta, grid_expected);
  /* Exercise exact corners, partial zero padding, and a far OOB coordinate. */
  grid_expected[0] = -1.0f;
  grid_expected[1] = -1.0f;
  grid_expected[2] = 1.0f;
  grid_expected[3] = 1.0f;
  grid_expected[4] = 1.20f;
  grid_expected[5] = -1.25f;
  grid_expected[6] = 3.0f;
  grid_expected[7] = -3.0f;
  memcpy(sampler_grid, grid_expected, sizeof(sampler_grid));
  memcpy(grid, grid_expected, sizeof(grid));
  for (size_t i = 0; i < (size_t)kGridElements; ++i) {
    dgrid[i] = 0.125f + (float)i * 0.03125f;
    dgrid_prior[i] = -0.5f + (float)i * 0.015625f;
  }
  for (size_t i = 0; i < 6; ++i)
    theta_gradient[i] = kSentinel;

  cudnnHandle_t handle = NULL;
  cudaStream_t stream = NULL, bound_stream = NULL;
  cudnnSpatialTransformerDescriptor_t st_desc = NULL;
  cudnnTensorDescriptor_t x_desc = NULL, y_desc = NULL, dx_desc = NULL;
  cudnnTensorDescriptor_t dy_desc = NULL, invalid_y_desc = NULL;
  float *d_theta = NULL, *d_grid = NULL, *d_dgrid = NULL, *d_dtheta = NULL;
  float *d_x = NULL, *d_y = NULL, *d_dy = NULL, *d_dx = NULL;
  float *d_invalid_y = NULL;

  CUDA(cudaStreamCreate(&stream));
  DNN(cudnnCreate(&handle));
  DNN(cudnnSetStream(handle, stream));
  DNN(cudnnGetStream(handle, &bound_stream));
  REQUIRE(bound_stream == stream);

  DNN(cudnnCreateSpatialTransformerDescriptor(&st_desc));
  DNN(cudnnSetSpatialTransformerNdDescriptor(
      st_desc, CUDNN_SAMPLER_BILINEAR, CUDNN_DATA_FLOAT, 4, kDimensions));
  DNN(cudnnCreateTensorDescriptor(&x_desc));
  DNN(cudnnCreateTensorDescriptor(&y_desc));
  DNN(cudnnCreateTensorDescriptor(&dx_desc));
  DNN(cudnnCreateTensorDescriptor(&dy_desc));
  DNN(cudnnCreateTensorDescriptor(&invalid_y_desc));
  DNN(cudnnSetTensorNdDescriptor(x_desc, CUDNN_DATA_FLOAT, 4, kDimensions,
                                 kNchwStrides));
  DNN(cudnnSetTensorNdDescriptor(y_desc, CUDNN_DATA_FLOAT, 4, kDimensions,
                                 kNhwcStrides));
  DNN(cudnnSetTensorNdDescriptor(dx_desc, CUDNN_DATA_FLOAT, 4, kDimensions,
                                 kNhwcStrides));
  DNN(cudnnSetTensorNdDescriptor(dy_desc, CUDNN_DATA_FLOAT, 4, kDimensions,
                                 kNchwStrides));
  const int invalid_dimensions[4] = {kN, 1, kH, kW};
  DNN(cudnnSetTensorNdDescriptor(invalid_y_desc, CUDNN_DATA_FLOAT, 4,
                                 invalid_dimensions, kNchwStrides));

  CUDA(cudaMalloc((void **)&d_theta, sizeof(theta)));
  CUDA(cudaMalloc((void **)&d_grid, sizeof(grid)));
  CUDA(cudaMalloc((void **)&d_dgrid, sizeof(dgrid)));
  CUDA(cudaMalloc((void **)&d_dtheta, sizeof(theta_gradient)));
  CUDA(cudaMalloc((void **)&d_x, sizeof(x)));
  CUDA(cudaMalloc((void **)&d_y, sizeof(y)));
  CUDA(cudaMalloc((void **)&d_dy, sizeof(dy)));
  CUDA(cudaMalloc((void **)&d_dx, sizeof(dx)));
  CUDA(cudaMalloc((void **)&d_invalid_y, sizeof(y_got)));
  copy_to_device(d_theta, theta, 6, "theta");
  copy_to_device(d_grid, grid, kGridElements, "grid");
  copy_to_device(d_dgrid, dgrid, kGridElements, "dgrid");
  copy_to_device(d_dtheta, theta_gradient, 6, "dtheta");
  copy_to_device(d_x, x, kElements, "x");
  copy_to_device(d_y, y_prior, kElements, "y prior");
  copy_to_device(d_dy, dy, kElements, "dy");
  copy_to_device(d_dx, dx_prior, kElements, "dx prior");

  DNN(cudnnSpatialTfGridGeneratorForward(handle, st_desc, d_theta, d_grid));
  CUDA(cudaStreamSynchronize(stream));
  copy_from_device(grid, d_grid, kGridElements, "grid");
  verify_grid_forward(theta, grid_expected);
  /* The explicit boundary samples are supplied to sampler calls below. */
  for (size_t i = 0; i < (size_t)kGridElements; ++i)
    require_close("grid forward", i, grid[i], grid_expected[i]);

  /* Use explicit edge samples for sampler forward/backward coverage. */
  memcpy(grid, sampler_grid, sizeof(grid));
  copy_to_device(d_grid, grid, kGridElements, "sampler grid");

  DNN(cudnnSpatialTfGridGeneratorBackward(handle, st_desc, d_dgrid,
                                           d_dtheta));
  CUDA(cudaStreamSynchronize(stream));
  copy_from_device(theta_gradient, d_dtheta, 6, "dtheta");
  verify_grid_backward(dgrid, theta_gradient_expected);
  for (size_t i = 0; i < 6; ++i)
    require_close("grid backward", i, theta_gradient[i],
                  theta_gradient_expected[i]);

  /* Invalid shape must return before any write to the destination. */
  for (size_t i = 0; i < (size_t)kElements; ++i)
    y_got[i] = kSentinel;
  copy_to_device(d_invalid_y, y_got, kElements, "invalid y");
  const float alpha = 0.75f, beta = 0.25f;
  REQUIRE(cudnnSpatialTfSamplerForward(handle, st_desc, &alpha, x_desc, d_x,
                                       d_grid, &beta, invalid_y_desc,
                                       d_invalid_y) ==
          CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH);
  CUDA(cudaStreamSynchronize(stream));
  copy_from_device(y_got, d_invalid_y, kElements, "invalid y");
  for (size_t i = 0; i < (size_t)kElements; ++i)
    REQUIRE(y_got[i] == kSentinel);

  /* Sampler output is NHWC while input is NCHW; beta=0 must overwrite NaNs. */
  for (size_t i = 0; i < (size_t)kElements; ++i)
    y_prior[i] = NAN;
  copy_to_device(d_y, y_prior, kElements, "NaN y prior");
  const float zero = 0.0f;
  DNN(cudnnSpatialTfSamplerForward(handle, st_desc, &alpha, x_desc, d_x,
                                   d_grid, &zero, y_desc, d_y));
  CUDA(cudaStreamSynchronize(stream));
  copy_from_device(y, d_y, kElements, "sampler y");
  verify_sampler_forward(x, grid, y_prior, alpha, zero, y_got);
  for (size_t i = 0; i < (size_t)kElements; ++i) {
    REQUIRE(isfinite(y[i]));
    require_close("sampler forward beta=0", i, y[i], y_got[i]);
  }

  /* Re-run with beta != 0 to validate alpha/beta and non-default strides. */
  for (size_t i = 0; i < (size_t)kElements; ++i)
    y_prior[i] = 0.5f + (float)i * 0.03125f;
  copy_to_device(d_y, y_prior, kElements, "y prior");
  DNN(cudnnSpatialTfSamplerForward(handle, st_desc, &alpha, x_desc, d_x,
                                   d_grid, &beta, y_desc, d_y));
  CUDA(cudaStreamSynchronize(stream));
  copy_from_device(y, d_y, kElements, "sampler y beta");
  verify_sampler_forward(x, grid, y_prior, alpha, beta, y_got);
  for (size_t i = 0; i < (size_t)kElements; ++i)
    require_close("sampler forward beta", i, y[i], y_got[i]);

  const float alpha_dx = 0.625f, beta_dx = 0.25f;
  const float alpha_dgrid = -0.75f, beta_dgrid = 0.125f;
  copy_to_device(d_dgrid, dgrid_prior, kGridElements, "dgrid prior");
  DNN(cudnnSpatialTfSamplerBackward(
      handle, st_desc, &alpha_dx, x_desc, d_x, &beta_dx, dx_desc, d_dx,
      &alpha_dgrid, dy_desc, d_dy, d_grid, &beta_dgrid, d_dgrid));
  CUDA(cudaStreamSynchronize(stream));
  copy_from_device(dx, d_dx, kElements, "sampler dx");
  copy_from_device(dgrid_got, d_dgrid, kGridElements, "sampler dgrid");
  verify_sampler_backward(x, grid, dy, dx_prior, dgrid_prior, alpha_dx,
                          beta_dx, alpha_dgrid, beta_dgrid, dx_got,
                          dgrid_expected);
  for (size_t i = 0; i < (size_t)kElements; ++i)
    require_close("sampler backward dx", i, dx[i], dx_got[i]);
  for (size_t i = 0; i < (size_t)kGridElements; ++i)
    require_close("sampler backward dgrid", i, dgrid_got[i],
                  dgrid_expected[i]);

  DNN(cudnnDestroyTensorDescriptor(invalid_y_desc));
  DNN(cudnnDestroyTensorDescriptor(dy_desc));
  DNN(cudnnDestroyTensorDescriptor(dx_desc));
  DNN(cudnnDestroyTensorDescriptor(y_desc));
  DNN(cudnnDestroyTensorDescriptor(x_desc));
  DNN(cudnnDestroySpatialTransformerDescriptor(st_desc));
  DNN(cudnnDestroy(handle));
  CUDA(cudaStreamDestroy(stream));
  CUDA(cudaFree(d_invalid_y));
  CUDA(cudaFree(d_dx));
  CUDA(cudaFree(d_dy));
  CUDA(cudaFree(d_y));
  CUDA(cudaFree(d_x));
  CUDA(cudaFree(d_dtheta));
  CUDA(cudaFree(d_dgrid));
  CUDA(cudaFree(d_grid));
  CUDA(cudaFree(d_theta));
  puts("Spatial Transformer GPU fixture: PASS (NVIDIA boundary parity unverified)");
  return 0;
}
