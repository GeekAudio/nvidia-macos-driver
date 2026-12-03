#include <cudnn.h>
#include <cudnn_subquadratic_ops.h>

#include <stddef.h>

typedef cudnnStatus_t(CUDNNWINAPI *longfft_get_buffer_sizes_signature)(
    int, int, int, int, cudnnDataType_t, size_t *, size_t *);
typedef cudnnStatus_t(CUDNNWINAPI *longfft_forward_signature)(
    cudaStream_t, const void *, const void *, void *, int, int, int, int,
    cudnnDataType_t, void *, size_t, void *, size_t);
typedef cudnnStatus_t(CUDNNWINAPI *longfft_backward_signature)(
    cudaStream_t, const void *, void *, void *, int, int, int, int,
    cudnnDataType_t, void *, size_t, void *, size_t);

#ifdef CUDNN_VERSION
_Static_assert(CUDNN_VERSION == 92801,
               "official cuDNN header version is 9.28.1");
#endif

_Static_assert(_Generic(&cudnnLongFFTCausalConv1dGetBufferSizes,
                        longfft_get_buffer_sizes_signature: 1, default: 0),
               "official LongFFT buffer-size signature");
_Static_assert(_Generic(&cudnnLongFFTCausalConv1dForward,
                        longfft_forward_signature: 1, default: 0),
               "official LongFFT forward signature");
_Static_assert(_Generic(&cudnnLongFFTCausalConv1dBackward,
                        longfft_backward_signature: 1, default: 0),
               "official LongFFT backward signature");

int main(void) { return 0; }
