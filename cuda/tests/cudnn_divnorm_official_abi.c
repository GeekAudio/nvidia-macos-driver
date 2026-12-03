#include <cudnn.h>

#include <stddef.h>

typedef cudnnStatus_t(CUDNNWINAPI *divnorm_forward_fn)(
    cudnnHandle_t, cudnnLRNDescriptor_t, cudnnDivNormMode_t, const void *,
    const cudnnTensorDescriptor_t, const void *, const void *, void *, void *,
    const void *, const cudnnTensorDescriptor_t, void *);
typedef cudnnStatus_t(CUDNNWINAPI *divnorm_backward_fn)(
    cudnnHandle_t, cudnnLRNDescriptor_t, cudnnDivNormMode_t, const void *,
    const cudnnTensorDescriptor_t, const void *, const void *, const void *,
    void *, void *, const void *, const cudnnTensorDescriptor_t, void *, void *);

_Static_assert(CUDNN_DIVNORM_PRECOMPUTED_MEANS == 0,
               "cuDNN DivNorm ABI enum value");
_Static_assert(sizeof(cudnnDivNormMode_t) == sizeof(int),
               "cuDNN DivNorm ABI enum size");

static divnorm_forward_fn const forward_symbol =
    &cudnnDivisiveNormalizationForward;
static divnorm_backward_fn const backward_symbol =
    &cudnnDivisiveNormalizationBackward;

int main(void) {
  return forward_symbol == NULL || backward_symbol == NULL;
}
