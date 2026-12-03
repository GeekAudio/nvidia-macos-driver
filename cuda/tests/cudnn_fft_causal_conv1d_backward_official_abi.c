#include <cudnn.h>
#include <cudnn_subquadratic_ops.h>

typedef cudnnStatus_t(CUDNNWINAPI *fft_causal_backward_signature)(
    cudaStream_t, const void *, const void *, const void *, void *, void *,
    int, int, int, int, cudnnDataType_t);

#ifdef CUDNN_VERSION
_Static_assert(CUDNN_VERSION == 92801,
               "official cuDNN header version is 9.28.1");
#endif

_Static_assert(_Generic(&cudnnFFTCausalConv1dBackward,
                        fft_causal_backward_signature: 1, default: 0),
               "official FFT causal-convolution backward signature");

int main(void) { return 0; }
