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
  DNN(cudnnDestroy(handle));
  CUDA(cudaStreamDestroy(stream));
  return 0;
}
