#ifndef NVK_CUDNN_SUBQUADRATIC_OPS_H
#define NVK_CUDNN_SUBQUADRATIC_OPS_H

#include <cuda_runtime_api.h>
#include <cudnn.h>
#include "cudnn_fft_causal_conv1d.h"
#include "cudnn_fft_causal_conv1d_backward.h"
#include "cudnn_longfft_causal_conv1d.h"

#if defined(__cplusplus)
extern "C" {
#endif

typedef enum {
  CUDNN_CAUSAL_CONV1D_ACTIVATION_IDENTITY = 0,
  CUDNN_CAUSAL_CONV1D_ACTIVATION_SILU = 1
} cudnnCausalConv1dActivation_t;

/* This entry point requires the matching cuDNN 9.28.1 subquadratic ABI. */
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSubquadraticOpsVersionCheck(void);

/*
 * Contiguous NHW depthwise causal convolution; bias is required. This local
 * implementation accepts FP32 and kernel sizes 2-8, 16, 32, 64, 128, 256.
 */
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnCausalConv1dForward(
    cudaStream_t stream, const void *x, const void *weight, const void *bias,
    void *y, int batch, int dim, int seqLen, int kernelSize,
    cudnnDataType_t dataType, cudnnCausalConv1dActivation_t activation);

/*
 * FP32 backward. dweight and dbias are accumulated into caller-provided device
 * buffers, matching the documented subquadratic API semantics.
 */
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnCausalConv1dBackward(
    cudaStream_t stream, const void *x, const void *weight, const void *bias,
    const void *dy, void *dx, void *dweight, void *dbias, int batch, int dim,
    int seqLen, int kernelSize, cudnnDataType_t dataType,
    cudnnDataType_t dwDataType, cudnnCausalConv1dActivation_t activation);

/*
 * NWH is contiguous (batch, seqLen, dim); weights use (kernelSize, dim).
 * This local implementation requires bias, FP32, and the same kernel widths
 * listed for the NHW entry point.
 */
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnCausalConv1dNwhForward(
    cudaStream_t stream, const void *x, const void *weight, const void *bias,
    void *y, int batch, int dim, int seqLen, int kernelSize,
    cudnnDataType_t dataType, cudnnCausalConv1dActivation_t activation);

/* dweight and dbias are accumulated, as in cudnnCausalConv1dBackward. */
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnCausalConv1dNwhBackward(
    cudaStream_t stream, const void *x, const void *weight, const void *bias,
    const void *dy, void *dx, void *dweight, void *dbias, int batch, int dim,
    int seqLen, int kernelSize, cudnnDataType_t dataType,
    cudnnDataType_t dwDataType, cudnnCausalConv1dActivation_t activation);

/* Fused projection, gating, and causal mixing. */
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnB2BCausalConv1dForward(
    cudaStream_t stream, const void *x, const void *weightsProj,
    const void *weightsMixer, const void *skipBias, void *y, void *yGated,
    int batch, int dim, int seqLen, int kernelSizeProj, int kernelSizeMixer,
    cudnnDataType_t dataType);

/* Gradients for the fused operation. Accumulates the three parameter gradients. */
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnB2BCausalConv1dBackward(
    cudaStream_t stream, const void *x, const void *weightsProj,
    const void *weightsMixer, const void *skipBias, const void *y,
    const void *dy, void *dx, void *dweightsProj, void *dweightsMixer,
    void *dskipBias, int batch, int dim, int seqLen, int kernelSizeProj,
    int kernelSizeMixer, cudnnDataType_t dataType, cudnnDataType_t dwDataType);

#if defined(__cplusplus)
}
#endif

#endif
