#ifndef NVK_GEMM_TYPE_CODES_H
#define NVK_GEMM_TYPE_CODES_H

#define NVK_GEMM_TYPE_F32 0u
#define NVK_GEMM_TYPE_F16 1u
#define NVK_GEMM_TYPE_BF16 2u

/* Keep the original Lt ABI names as aliases for existing call sites. */
#define NVK_CUBLASLT_TYPE_F32 NVK_GEMM_TYPE_F32
#define NVK_CUBLASLT_TYPE_F16 NVK_GEMM_TYPE_F16
#define NVK_CUBLASLT_TYPE_BF16 NVK_GEMM_TYPE_BF16

#endif
