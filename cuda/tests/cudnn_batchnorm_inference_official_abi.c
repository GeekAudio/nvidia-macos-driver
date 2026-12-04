#include <cudnn.h>

#if defined(__has_include)
#if __has_include(<cudnn_ops.h>)
#include <cudnn_ops.h>
#endif
#endif

#ifdef NVK_BN_ABI_REQUIRE_OFFICIAL_VERSION
_Static_assert(CUDNN_VERSION == 92801,
               "cuDNN BatchNorm inference ABI requires 9.28.1 headers");
#endif

typedef cudnnStatus_t(CUDNNWINAPI *batchnorm_forward_inference_fn)(
    cudnnHandle_t, cudnnBatchNormMode_t, const void *, const void *,
    const cudnnTensorDescriptor_t, const void *,
    const cudnnTensorDescriptor_t, void *, const cudnnTensorDescriptor_t,
    const void *, const void *, const void *, const void *, double);

_Static_assert(CUDNN_DATA_HALF == 2 && CUDNN_DATA_BFLOAT16 == 9,
               "cuDNN low-precision data type ABI");
_Static_assert(_Generic(&cudnnBatchNormalizationForwardInference,
                        batchnorm_forward_inference_fn: 1, default: 0),
               "cuDNN BatchNorm inference public function ABI");

static batchnorm_forward_inference_fn const batchnorm_forward_inference =
    cudnnBatchNormalizationForwardInference;

void cudnn_batchnorm_inference_official_abi_fixture(void) {
  (void)batchnorm_forward_inference;
}
