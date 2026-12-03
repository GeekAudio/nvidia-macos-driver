/*
 * CTC public ABI fixture. Build this file once against NVIDIA's cuDNN 9.28.1
 * headers and once against this fork's public headers.
 */
#include <cudnn.h>

typedef cudnnStatus_t(CUDNNWINAPI *ctc_create_signature)(
    cudnnCTCLossDescriptor_t *);
typedef cudnnStatus_t(CUDNNWINAPI *ctc_destroy_signature)(
    cudnnCTCLossDescriptor_t);
typedef cudnnStatus_t(CUDNNWINAPI *ctc_set_signature)(
    cudnnCTCLossDescriptor_t, cudnnDataType_t);
typedef cudnnStatus_t(CUDNNWINAPI *ctc_set_ex_signature)(
    cudnnCTCLossDescriptor_t, cudnnDataType_t,
    cudnnLossNormalizationMode_t, cudnnNanPropagation_t);
typedef cudnnStatus_t(CUDNNWINAPI *ctc_set_v8_signature)(
    cudnnCTCLossDescriptor_t, cudnnDataType_t,
    cudnnLossNormalizationMode_t, cudnnNanPropagation_t, int);
typedef cudnnStatus_t(CUDNNWINAPI *ctc_set_v9_signature)(
    cudnnCTCLossDescriptor_t, cudnnDataType_t,
    cudnnLossNormalizationMode_t, cudnnCTCGradMode_t, int);
typedef cudnnStatus_t(CUDNNWINAPI *ctc_get_signature)(
    cudnnCTCLossDescriptor_t, cudnnDataType_t *);
typedef cudnnStatus_t(CUDNNWINAPI *ctc_get_ex_signature)(
    cudnnCTCLossDescriptor_t, cudnnDataType_t *,
    cudnnLossNormalizationMode_t *, cudnnNanPropagation_t *);
typedef cudnnStatus_t(CUDNNWINAPI *ctc_get_v8_signature)(
    cudnnCTCLossDescriptor_t, cudnnDataType_t *,
    cudnnLossNormalizationMode_t *, cudnnNanPropagation_t *, int *);
typedef cudnnStatus_t(CUDNNWINAPI *ctc_get_v9_signature)(
    cudnnCTCLossDescriptor_t, cudnnDataType_t *,
    cudnnLossNormalizationMode_t *, cudnnCTCGradMode_t *, int *);
typedef cudnnStatus_t(CUDNNWINAPI *ctc_workspace_legacy_signature)(
    cudnnHandle_t, const cudnnTensorDescriptor_t,
    const cudnnTensorDescriptor_t, const int *, const int *, const int *,
    cudnnCTCLossAlgo_t, cudnnCTCLossDescriptor_t, size_t *);
typedef cudnnStatus_t(CUDNNWINAPI *ctc_workspace_v8_signature)(
    cudnnHandle_t, cudnnCTCLossAlgo_t, cudnnCTCLossDescriptor_t,
    const cudnnTensorDescriptor_t, const cudnnTensorDescriptor_t, size_t *);
typedef cudnnStatus_t(CUDNNWINAPI *ctc_loss_legacy_signature)(
    cudnnHandle_t, const cudnnTensorDescriptor_t, const void *, const int *,
    const int *, const int *, void *, const cudnnTensorDescriptor_t, void *,
    cudnnCTCLossAlgo_t, cudnnCTCLossDescriptor_t, void *, size_t);
typedef cudnnStatus_t(CUDNNWINAPI *ctc_loss_v8_signature)(
    cudnnHandle_t, cudnnCTCLossAlgo_t, cudnnCTCLossDescriptor_t,
    const cudnnTensorDescriptor_t, const void *, const int *, const int *,
    const int *, void *, const cudnnTensorDescriptor_t, void *, size_t, void *);

#ifdef NVK_CTC_ABI_REQUIRE_OFFICIAL_VERSION
_Static_assert(CUDNN_VERSION == 92801, "cuDNN 9.28.1 headers expected");
#endif
_Static_assert(CUDNN_LOSS_NORMALIZATION_NONE == 0 &&
                   CUDNN_LOSS_NORMALIZATION_SOFTMAX == 1,
               "CTC normalization enum ABI");
_Static_assert(CUDNN_CTC_ZERO_OOB_GRADIENTS == 0 &&
                   CUDNN_CTC_SKIP_OOB_GRADIENTS == 1,
               "CTC gradient enum ABI");
_Static_assert(CUDNN_CTC_LOSS_ALGO_DETERMINISTIC == 0 &&
                   CUDNN_CTC_LOSS_ALGO_NON_DETERMINISTIC == 1,
               "CTC algorithm enum ABI");
_Static_assert(_Generic(&cudnnCreateCTCLossDescriptor,
                        ctc_create_signature: 1, default: 0),
               "CTC create signature");
_Static_assert(_Generic(&cudnnDestroyCTCLossDescriptor,
                        ctc_destroy_signature: 1, default: 0),
               "CTC destroy signature");
_Static_assert(_Generic(&cudnnSetCTCLossDescriptor,
                        ctc_set_signature: 1, default: 0),
               "CTC legacy set signature");
_Static_assert(_Generic(&cudnnSetCTCLossDescriptorEx,
                        ctc_set_ex_signature: 1, default: 0),
               "CTC extended set signature");
_Static_assert(_Generic(&cudnnSetCTCLossDescriptor_v8,
                        ctc_set_v8_signature: 1, default: 0),
               "CTC v8 set signature");
_Static_assert(_Generic(&cudnnSetCTCLossDescriptor_v9,
                        ctc_set_v9_signature: 1, default: 0),
               "CTC v9 set signature");
_Static_assert(_Generic(&cudnnGetCTCLossDescriptor,
                        ctc_get_signature: 1, default: 0),
               "CTC legacy get signature");
_Static_assert(_Generic(&cudnnGetCTCLossDescriptorEx,
                        ctc_get_ex_signature: 1, default: 0),
               "CTC extended get signature");
_Static_assert(_Generic(&cudnnGetCTCLossDescriptor_v8,
                        ctc_get_v8_signature: 1, default: 0),
               "CTC v8 get signature");
_Static_assert(_Generic(&cudnnGetCTCLossDescriptor_v9,
                        ctc_get_v9_signature: 1, default: 0),
               "CTC v9 get signature");
_Static_assert(_Generic(&cudnnGetCTCLossWorkspaceSize,
                        ctc_workspace_legacy_signature: 1, default: 0),
               "CTC legacy workspace signature");
_Static_assert(_Generic(&cudnnGetCTCLossWorkspaceSize_v8,
                        ctc_workspace_v8_signature: 1, default: 0),
               "CTC v8 workspace signature");
_Static_assert(_Generic(&cudnnCTCLoss,
                        ctc_loss_legacy_signature: 1, default: 0),
               "CTC legacy loss signature");
_Static_assert(_Generic(&cudnnCTCLoss_v8,
                        ctc_loss_v8_signature: 1, default: 0),
               "CTC v8 loss signature");
