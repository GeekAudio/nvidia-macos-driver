#include <cuda_runtime_api.h>
#include <cudnn.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CUDA(call) do { cudaError_t s = (call); if (s != cudaSuccess) { \
  fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(s)); exit(1); } } while (0)
#define DNN(call) do { cudnnStatus_t s = (call); if (s != CUDNN_STATUS_SUCCESS) { \
  fprintf(stderr, "%s: %s\n", #call, cudnnGetErrorString(s)); exit(1); } } while (0)
#define REQUIRE(test) do { if (!(test)) { \
  fprintf(stderr, "failed at line %d: %s\n", __LINE__, #test); exit(1); } } while (0)

enum { N = 2, C = 3, H = 5, W = 7, LEN = 320 };
enum { INPUT, OUTPUT, SCALE, BIAS, MEAN, VARIANCE, BUFFERS };
static const float sentinel = -9374.75f;
static const int padded_nchw[4] = {139, 45, 9, 1};
static const int padded_nhwc[4] = {151, 1, 29, 4};

static int offset(const int s[4], int n, int c, int h, int w) {
  return 1 + n*s[0] + c*s[1] + h*s[2] + w*s[3];
}

static void run_case(cudnnHandle_t handle, cudaStream_t stream, cudnnBatchNormMode_t mode,
                     int in_place, int custom_parameters, float beta, double epsilon) {
  const int spatial = mode != CUDNN_BATCHNORM_PER_ACTIVATION;
  const int *xs = in_place ? padded_nhwc : padded_nchw;
  const int *ys = padded_nhwc;
  const float alpha = -0.875f;
  float host[BUFFERS][LEN], got[LEN], expected[LEN];
  float *dev[BUFFERS];
  int occupied[LEN] = {0};
  int dims[4], ps[4];
  cudnnDataType_t type;
  cudnnTensorDescriptor_t xd, yd, pd;
  DNN(cudnnCreateTensorDescriptor(&xd));
  DNN(cudnnCreateTensorDescriptor(&yd));
  DNN(cudnnCreateTensorDescriptor(&pd));
  DNN(cudnnSetTensor4dDescriptorEx(xd, CUDNN_DATA_FLOAT, N,C,H,W, xs[0],xs[1],xs[2],xs[3]));
  DNN(cudnnSetTensor4dDescriptorEx(yd, CUDNN_DATA_FLOAT, N,C,H,W, ys[0],ys[1],ys[2],ys[3]));
  DNN(cudnnDeriveBNTensorDescriptor(pd, xd, mode));
  DNN(cudnnGetTensor4dDescriptor(pd, &type, dims,dims+1,dims+2,dims+3, ps,ps+1,ps+2,ps+3));
  REQUIRE(type == CUDNN_DATA_FLOAT && dims[0] == 1 && dims[1] == C);
  REQUIRE(dims[2] == (spatial ? 1 : H) && dims[3] == (spatial ? 1 : W));
  for (int i = 0; i < 4; ++i) REQUIRE(ps[i] > 0);
  if (custom_parameters) {
    memcpy(ps, padded_nhwc, sizeof(ps));
    DNN(cudnnSetTensor4dDescriptorEx(pd, type, 1,C,dims[2],dims[3], ps[0],ps[1],ps[2],ps[3]));
  }
  REQUIRE(cudnnDeriveBNTensorDescriptor(pd, xd, (cudnnBatchNormMode_t)123)
          == CUDNN_STATUS_BAD_PARAM);
  int post_dims[4], post_strides[4];
  DNN(cudnnGetTensor4dDescriptor(pd, &type, post_dims,post_dims+1,post_dims+2,post_dims+3,
                                 post_strides,post_strides+1,post_strides+2,post_strides+3));
  REQUIRE(!memcmp(dims, post_dims, sizeof(dims)) && !memcmp(ps, post_strides, sizeof(ps)));
  for (int b = 0; b < BUFFERS; ++b)
    for (int i = 0; i < LEN; ++i) host[b][i] = sentinel;
  for (int c = 0; c < C; ++c)
    for (int h = 0; h < dims[2]; ++h)
      for (int w = 0; w < dims[3]; ++w) {
        int i = offset(ps,0,c,h,w);
        host[SCALE][i] = (2*c-h+w-3)*0.1875f;
        host[BIAS][i] = (3*c+h-2*w+1)*0.125f;
        host[MEAN][i] = (c-h+w-1)*0.25f;
        host[VARIANCE][i] = (c+h+w)*0.1875f + (epsilon == 0 ? 0.125f : 0.0f);
      }
  for (int n = 0; n < N; ++n)
    for (int c = 0; c < C; ++c)
      for (int h = 0; h < H; ++h)
        for (int w = 0; w < W; ++w) {
          host[INPUT][offset(xs,n,c,h,w)] = (9*n-3*c+2*h-w)*0.15625f;
          host[OUTPUT][offset(ys,n,c,h,w)] = beta == 0 ? NAN : (n+c-h+w)*0.25f;
        }
  int dest = in_place ? INPUT : OUTPUT;
  memcpy(expected, host[dest], sizeof(expected));
  for (int n = 0; n < N; ++n)
    for (int c = 0; c < C; ++c)
      for (int h = 0; h < H; ++h)
        for (int w = 0; w < W; ++w) {
          int i = offset(ys,n,c,h,w);
          int k = offset(ps,0,c,spatial ? 0 : h,spatial ? 0 : w);
          double delta = (double)host[INPUT][offset(xs,n,c,h,w)] - host[MEAN][k];
          double z = host[SCALE][k]*delta/sqrt((double)host[VARIANCE][k]+epsilon) + host[BIAS][k];
          expected[i] = (float)(alpha*z + (beta == 0 ? 0.0 : beta*expected[i]));
          occupied[i] = 1;
        }
  for (int b = 0; b < BUFFERS; ++b) {
    CUDA(cudaMalloc((void **)&dev[b], sizeof(got)));
    CUDA(cudaMemcpy(dev[b], host[b], sizeof(got), cudaMemcpyHostToDevice));
  }
#define INFER(outptr, vardata, eps) cudnnBatchNormalizationForwardInference( \
      handle, mode, &alpha, &beta, xd, dev[INPUT]+1, yd, (outptr), pd, \
      dev[SCALE]+1, dev[BIAS]+1, dev[MEAN]+1, (vardata), (eps))
  REQUIRE(cudnnBatchNormalizationForwardInference(handle, mode, &alpha, &beta,
      xd, dev[INPUT]+1, yd, dev[dest]+1, xd, dev[SCALE]+1, dev[BIAS]+1, dev[MEAN]+1,
      dev[VARIANCE]+1, epsilon) == CUDNN_STATUS_BAD_PARAM);
  REQUIRE(INFER(dev[dest]+1, dev[VARIANCE]+1, -0.25) == CUDNN_STATUS_BAD_PARAM);
  REQUIRE(INFER(dev[dest]+1, NULL, epsilon) == CUDNN_STATUS_BAD_PARAM);
  REQUIRE(INFER(dev[dest]+1, dev[VARIANCE]+LEN-1, epsilon) != CUDNN_STATUS_SUCCESS);
  REQUIRE(INFER(dev[INPUT]+2, dev[VARIANCE]+1, epsilon) != CUDNN_STATUS_SUCCESS);
  REQUIRE(INFER(dev[SCALE]+1, dev[VARIANCE]+1, epsilon) != CUDNN_STATUS_SUCCESS);
  CUDA(cudaStreamSynchronize(stream));
  for (int b = 0; b < BUFFERS; ++b) {
    CUDA(cudaMemcpy(got, dev[b], sizeof(got), cudaMemcpyDeviceToHost));
    REQUIRE(memcmp(host[b], got, sizeof(got)) == 0);
  }
  DNN(INFER(dev[dest]+1, dev[VARIANCE]+1, epsilon));
#undef INFER
  cudaEvent_t event;
  CUDA(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
  CUDA(cudaEventRecord(event, stream));
  CUDA(cudaEventSynchronize(event));
  CUDA(cudaEventDestroy(event));
  double max_error = 0;
  for (int b = 0; b < BUFFERS; ++b) {
    CUDA(cudaMemcpy(got, dev[b], sizeof(got), cudaMemcpyDeviceToHost));
    if (b == dest) {
      for (int i = 0; i < LEN; ++i) {
        if (!occupied[i]) { REQUIRE(got[i] == sentinel); continue; }
        double error = fabs((double)got[i] - expected[i]);
        if (!(error <= 4e-6 * fmax(1.0, fabs(expected[i])))) {
          fprintf(stderr, "mode %d, element %d: got %.9g expected %.9g\n", mode, i, got[i], expected[i]);
          exit(1);
        }
        max_error = fmax(max_error, error);
      }
    } else REQUIRE(memcmp(host[b], got, sizeof(got)) == 0);
    CUDA(cudaFree(dev[b]));
  }
  DNN(cudnnDestroyTensorDescriptor(pd));
  DNN(cudnnDestroyTensorDescriptor(yd));
  DNN(cudnnDestroyTensorDescriptor(xd));
  printf("PASS batchnorm mode=%d in_place=%d padded_parameters=%d beta=%g epsilon=%g "
         "values=%d max_abs_error=%.9g\n", mode, in_place, custom_parameters, beta,
         epsilon, N*C*H*W, max_error);
}

enum { TN = 3, TC = 3, TH = 5, TW = 17, TLEN = 1300 };
enum {
  TX, TY, TDY, TDX, TGAMMA, TBIAS, TRMEAN, TRVAR, TSMEAN, TSINV,
  TDGAMMA, TDBIAS, TBUFFERS
};

static const int train_nchw[] = {291, 95, 19, 1};
static const int train_nhwc[] = {356, 1, 71, 4};
static const int train_parameters[] = {356, 1, 71, 4};
static const double train_epsilon = 0.015625;
static const float train_alpha = -0.75f, train_beta = 0.25f;
static const float grad_alpha = 0.625f, grad_beta = -0.25f;
static const float param_alpha = -0.5f, param_beta = 0.125f;

static int group_offset(const int strides[4], int spatial, int c, int h, int w,
                        int sample) {
  if (spatial)
    return offset(strides, sample / (TH * TW), c, sample / TW % TH, sample % TW);
  return offset(strides, sample, c, h, w);
}

// Double-precision evaluation of the scalar objective for a single group.
// Finite differences of this forward-only function serve as the gradient oracle.
static double training_loss(const double *x, const double *dy, int count,
                            double gamma, double bias, double *out,
                            double *mean_out, double *variance_out) {
  double mean = 0, variance = 0;
  for (int i = 0; i < count; ++i)
    mean += x[i] / count;
  for (int i = 0; i < count; ++i) {
    const double delta = x[i] - mean;
    variance += delta * delta / count;
  }
  *mean_out = mean;
  *variance_out = variance;
  double loss = 0;
  for (int i = 0; i < count; ++i) {
    const double value = gamma * (x[i] - mean) / sqrt(variance + train_epsilon) + bias;
    loss += dy[i] * value;
    if (out)
      out[i] = value;
  }
  return loss;
}

static void training_reference(const float host[TBUFFERS][TLEN],
                               float expected[TBUFFERS][TLEN], int spatial,
                               int alias_gradient, int save_stats, int running,
                               double factor, int in_place_y) {
  memcpy(expected, host, sizeof(float) * TBUFFERS * TLEN);
  const int count = TN * (spatial ? TH * TW : 1);
  const double step = 1e-5;
  for (int c = 0; c < TC; ++c)
    for (int h = 0; h < (spatial ? 1 : TH); ++h)
      for (int w = 0; w < (spatial ? 1 : TW); ++w) {
        const int k = offset(train_parameters, 0, c, h, w);
        const double gamma = host[TGAMMA][k], bias = host[TBIAS][k];
        double x[TN * TH * TW], dy[TN * TH * TW], y[TN * TH * TW];
        double mean, variance, unused_mean, unused_variance;
        for (int i = 0; i < count; ++i) {
          x[i] = host[TX][group_offset(train_nchw, spatial, c, h, w, i)];
          dy[i] = host[TDY][group_offset(train_nhwc, spatial, c, h, w, i)];
        }
        training_loss(x, dy, count, gamma, bias, y, &mean, &variance);
        if (save_stats) {
          expected[TSMEAN][k] = (float)mean;
          expected[TSINV][k] = (float)(1 / sqrt(variance + train_epsilon));
        }
        if (running && factor != 0) {
          expected[TRMEAN][k] = (float)(factor * mean +
              (factor == 1 ? 0.0 : (1 - factor) * host[TRMEAN][k]));
          expected[TRVAR][k] = (float)(factor * variance * count / (count - 1) +
              (factor == 1 ? 0.0 : (1 - factor) * host[TRVAR][k]));
        }
        const double dgamma =
            (training_loss(x, dy, count, gamma + step, bias, NULL, &unused_mean, &unused_variance) -
             training_loss(x, dy, count, gamma - step, bias, NULL, &unused_mean, &unused_variance)) /
            (2 * step);
        const double dbias =
            (training_loss(x, dy, count, gamma, bias + step, NULL, &unused_mean, &unused_variance) -
             training_loss(x, dy, count, gamma, bias - step, NULL, &unused_mean, &unused_variance)) /
            (2 * step);
        expected[TDGAMMA][k] = (float)(param_alpha * dgamma + param_beta * host[TDGAMMA][k]);
        expected[TDBIAS][k] = (float)(param_alpha * dbias + param_beta * host[TDBIAS][k]);
        for (int i = 0; i < count; ++i) {
          const int y_buffer = in_place_y ? TX : TY;
          const int yi = group_offset(in_place_y ? train_nchw : train_nhwc, spatial, c, h, w, i);
          expected[y_buffer][yi] = (float)(train_alpha * y[i] + train_beta * host[y_buffer][yi]);
          const int gx = alias_gradient ? TDY : TDX;
          const int gi = group_offset(alias_gradient ? train_nhwc : train_nchw, spatial, c, h, w, i);
          const double original = x[i];
          x[i] = original + step;
          const double plus = training_loss(x, dy, count, gamma, bias, NULL, &unused_mean, &unused_variance);
          x[i] = original - step;
          const double minus = training_loss(x, dy, count, gamma, bias, NULL, &unused_mean, &unused_variance);
          x[i] = original;
          expected[gx][gi] = (float)(grad_alpha * (plus - minus) / (2 * step) +
                                    grad_beta * host[gx][gi]);
        }
      }
}

static void run_training(cudnnHandle_t handle, cudaStream_t forward, cudaStream_t backward,
                         cudnnBatchNormMode_t mode, int alias_gradient, int save_stats,
                         int running, double factor, int in_place_y) {
  const int spatial = mode != CUDNN_BATCHNORM_PER_ACTIVATION;
  cudnnTensorDescriptor_t nchw, nhwc, parameter;
  DNN(cudnnCreateTensorDescriptor(&nchw));
  DNN(cudnnCreateTensorDescriptor(&nhwc));
  DNN(cudnnCreateTensorDescriptor(&parameter));
  DNN(cudnnSetTensor4dDescriptorEx(nchw, CUDNN_DATA_FLOAT, TN, TC, TH, TW,
      train_nchw[0], train_nchw[1], train_nchw[2], train_nchw[3]));
  DNN(cudnnSetTensor4dDescriptorEx(nhwc, CUDNN_DATA_FLOAT, TN, TC, TH, TW,
      train_nhwc[0], train_nhwc[1], train_nhwc[2], train_nhwc[3]));
  DNN(cudnnSetTensor4dDescriptorEx(parameter, CUDNN_DATA_FLOAT, 1, TC,
      spatial ? 1 : TH, spatial ? 1 : TW, train_parameters[0],
      train_parameters[1], train_parameters[2], train_parameters[3]));

  float host[TBUFFERS][TLEN], expected[TBUFFERS][TLEN], actual[TLEN];
  float *device[TBUFFERS];
  for (int b = 0; b < TBUFFERS; ++b)
    for (int i = 0; i < TLEN; ++i)
      host[b][i] = sentinel;
  for (int n = 0; n < TN; ++n)
    for (int c = 0; c < TC; ++c)
      for (int h = 0; h < TH; ++h)
        for (int w = 0; w < TW; ++w) {
          const int x = offset(train_nchw, n, c, h, w);
          const int y = offset(train_nhwc, n, c, h, w);
          const int value = n * 17 - c * 11 + h * 5 - w * 3;
          host[TX][x] = mode == CUDNN_BATCHNORM_SPATIAL_PERSISTENT
                            ? (float)(16777216 + 2 * value) : value * 0.0625f;
          host[TDY][y] = (((n+1)*17 + c*11 + h*5 + w*3) % 37 - 18) * 0.03125f;
          host[TDX][x] = (h-c) * 0.0625f;
          host[TY][y] = (w-c-n) * 0.03125f;
        }
  for (int c = 0; c < TC; ++c)
    for (int h = 0; h < (spatial ? 1 : TH); ++h)
      for (int w = 0; w < (spatial ? 1 : TW); ++w) {
        const int k = offset(train_parameters, 0, c, h, w);
        host[TGAMMA][k] = (c + h - w + 1) * 0.125f;
        host[TBIAS][k] = (c - h + w) * 0.0625f;
        host[TRMEAN][k] = factor == 1 ? NAN : 0.25f + h;
        host[TRVAR][k] = factor == 1 ? NAN : 1.25f + w;
        host[TDGAMMA][k] = (h - c) * 0.25f;
        host[TDBIAS][k] = (w - h) * 0.125f;
      }
  training_reference(host, expected, spatial, alias_gradient, save_stats, running, factor, in_place_y);
  for (int b = 0; b < TBUFFERS; ++b) {
    CUDA(cudaMalloc((void **)&device[b], sizeof(actual)));
    CUDA(cudaMemcpy(device[b], host[b], sizeof(actual), cudaMemcpyHostToDevice));
  }
  DNN(cudnnSetStream(handle, forward));
  REQUIRE(cudnnBatchNormalizationForwardTraining(handle, mode, &train_alpha, &train_beta,
      nchw, device[TX]+1, nhwc, device[TY]+1, parameter, device[TGAMMA]+1,
      device[TBIAS]+1, factor, device[TRMEAN]+1, NULL, train_epsilon, NULL, NULL)
      == CUDNN_STATUS_BAD_PARAM);
  REQUIRE(cudnnBatchNormalizationBackward(handle, mode, &grad_alpha, &grad_beta,
      &param_alpha, &param_beta, nchw, device[TX]+1, nhwc, device[TDY]+1, nchw,
      device[TDX]+1, parameter, device[TGAMMA]+1, device[TDGAMMA]+1,
      device[TDGAMMA]+1, train_epsilon, NULL, NULL) == CUDNN_STATUS_BAD_PARAM);
  CUDA(cudaStreamSynchronize(forward));
  for (int b = 0; b < TBUFFERS; ++b) {
    CUDA(cudaMemcpy(actual, device[b], sizeof(actual), cudaMemcpyDeviceToHost));
    REQUIRE(memcmp(host[b], actual, sizeof(actual)) == 0);
  }

  // For the in-place y case, backward must consume the original x first.
  // All other cases exercise training -> event -> backward on separate streams.
  cudaEvent_t stats_ready;
  CUDA(cudaEventCreateWithFlags(&stats_ready, cudaEventDisableTiming));
  if (!in_place_y) {
    DNN(cudnnBatchNormalizationForwardTraining(handle, mode, &train_alpha, &train_beta,
        nchw, device[TX]+1, nhwc, device[TY]+1, parameter, device[TGAMMA]+1,
        device[TBIAS]+1, factor, running ? device[TRMEAN]+1 : NULL,
        running ? device[TRVAR]+1 : NULL, train_epsilon,
        save_stats ? device[TSMEAN]+1 : NULL, save_stats ? device[TSINV]+1 : NULL));
    CUDA(cudaEventRecord(stats_ready, forward));
    CUDA(cudaStreamWaitEvent(backward, stats_ready, 0));
  }
  DNN(cudnnSetStream(handle, backward));
  DNN(cudnnBatchNormalizationBackward(handle, mode, &grad_alpha, &grad_beta,
      &param_alpha, &param_beta, nchw, device[TX]+1, nhwc, device[TDY]+1,
      alias_gradient ? nhwc : nchw, device[alias_gradient ? TDY : TDX]+1,
      parameter, device[TGAMMA]+1, device[TDGAMMA]+1, device[TDBIAS]+1,
      train_epsilon, save_stats ? device[TSMEAN]+1 : NULL,
      save_stats ? device[TSINV]+1 : NULL));
  if (in_place_y)
    DNN(cudnnBatchNormalizationForwardTraining(handle, mode, &train_alpha, &train_beta,
        nchw, device[TX]+1, nchw, device[TX]+1, parameter, device[TGAMMA]+1,
        device[TBIAS]+1, factor, NULL, NULL, train_epsilon, NULL, NULL));
  CUDA(cudaStreamSynchronize(backward));
  CUDA(cudaEventDestroy(stats_ready));
  double largest = 0;
  for (int b = 0; b < TBUFFERS; ++b) {
    CUDA(cudaMemcpy(actual, device[b], sizeof(actual), cudaMemcpyDeviceToHost));
    for (int i = 0; i < TLEN; ++i) {
      if (memcmp(&actual[i], &expected[b][i], sizeof(float)) == 0)
        continue;
      const double error = fabs((double)actual[i] - expected[b][i]);
      if (expected[b][i] == sentinel || !(error < 1e-5 * fmax(1.0, fabs(expected[b][i])))) {
        fprintf(stderr, "training mode %d, buffer %d element %d got %g expected %g\n",
                mode, b, i, actual[i], expected[b][i]);
        exit(1);
      }
      largest = fmax(largest, error);
    }
    CUDA(cudaFree(device[b]));
  }
  DNN(cudnnDestroyTensorDescriptor(parameter));
  DNN(cudnnDestroyTensorDescriptor(nhwc));
  DNN(cudnnDestroyTensorDescriptor(nchw));
  DNN(cudnnSetStream(handle, forward));
  printf("PASS batchnorm training mode=%d cached=%d in_place_dx=%d in_place_y=%d "
         "running=%d factor=%g output_values=%d gradient_values=%d max_abs_error=%.9g\n",
         mode, save_stats, alias_gradient, in_place_y, running, factor, TN*TC*TH*TW,
         TN*TC*TH*TW + 2*TC*(spatial ? 1 : TH*TW), largest);
}

int main(void) {
  cudnnHandle_t handle;
  cudaStream_t stream;
  DNN(cudnnCreate(&handle));
  CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  DNN(cudnnSetStream(handle, stream));
  run_case(handle, stream, CUDNN_BATCHNORM_SPATIAL, 0, 0, 0, 0.0625);
  run_case(handle, stream, CUDNN_BATCHNORM_SPATIAL, 1, 1, -0.25f, 0);
  run_case(handle, stream, CUDNN_BATCHNORM_PER_ACTIVATION, 0, 0, 0.375f, 0.0625);
  run_case(handle, stream, CUDNN_BATCHNORM_PER_ACTIVATION, 0, 1, 0, 0);
  run_case(handle, stream, CUDNN_BATCHNORM_PER_ACTIVATION, 1, 0, -0.5f, 0.01);
  run_case(handle, stream, CUDNN_BATCHNORM_SPATIAL_PERSISTENT, 0, 1, 0, 0.0625);
  cudaStream_t gradient;
  CUDA(cudaStreamCreateWithFlags(&gradient, cudaStreamNonBlocking));
  run_training(handle, stream, gradient, CUDNN_BATCHNORM_SPATIAL, 0, 1, 1, 1, 0);
  run_training(handle, stream, gradient, CUDNN_BATCHNORM_PER_ACTIVATION, 1, 1, 1, 0.25, 0);
  run_training(handle, stream, gradient, CUDNN_BATCHNORM_SPATIAL_PERSISTENT, 0, 0, 1, 0, 0);
  run_training(handle, stream, gradient, CUDNN_BATCHNORM_SPATIAL, 1, 0, 0, 0, 1);
  CUDA(cudaStreamDestroy(gradient));
  DNN(cudnnDestroy(handle));
  CUDA(cudaStreamDestroy(stream));
  return 0;
}
