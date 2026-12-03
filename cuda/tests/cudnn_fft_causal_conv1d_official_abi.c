#include <cudnn.h>
#include <cudnn_subquadratic_ops.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

typedef cudnnStatus_t(CUDNNWINAPI *fft_causal_forward_signature)(
    cudaStream_t, const void *, const void *, void *, int, int, int, int,
    cudnnDataType_t);

#ifdef CUDNN_VERSION
_Static_assert(CUDNN_VERSION == 92801,
               "official cuDNN header version is 9.28.1");
#endif

_Static_assert(_Generic(&cudnnFFTCausalConv1dForward,
                        fft_causal_forward_signature: 1, default: 0),
               "official FFT causal-convolution forward signature");

_Static_assert(CUDNN_DATA_FLOAT == 0 && CUDNN_DATA_DOUBLE == 1 &&
                   CUDNN_DATA_HALF == 2 && CUDNN_DATA_BFLOAT16 == 9,
               "official cuDNN storage type values");
_Static_assert(sizeof(float) == 4 && sizeof(double) == 8,
               "official float storage widths");
_Static_assert(sizeof(__half_raw) == 2 && sizeof(__nv_bfloat16_raw) == 2,
               "official CUDA FP16/BF16 raw storage widths");

int main(void) { return 0; }
