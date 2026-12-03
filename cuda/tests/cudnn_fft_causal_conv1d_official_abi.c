#include <cudnn.h>
#include <cudnn_subquadratic_ops.h>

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

int main(void) { return 0; }
