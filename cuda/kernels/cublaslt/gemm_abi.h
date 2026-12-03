#ifndef NVK_CUBLASLT_GEMM_ABI_H
#define NVK_CUBLASLT_GEMM_ABI_H

#include <stddef.h>
#include <stdint.h>
#include "gemm_type_codes.h"

#define NVK_CUBLASLT_EPILOGUE_DEFAULT 1u
#define NVK_CUBLASLT_EPILOGUE_RELU 2u
#define NVK_CUBLASLT_EPILOGUE_BIAS 4u
#define NVK_CUBLASLT_EPILOGUE_RELU_BIAS 6u
#define NVK_CUBLASLT_EPILOGUE_GELU 32u
#define NVK_CUBLASLT_EPILOGUE_GELU_BIAS 36u

/*
 * One by-value launch argument for nvk_cublaslt_gemm.
 *
 * Matrix strides are in elements and describe logical A[M,K], B[K,N],
 * C[M,N], and D[M,N]. The host resolves transpose and row/column order into
 * these strides. Any input stride may be zero for broadcast; C row/column
 * stride zero broadcasts that axis. Output aliases/overlap are host-validated.
 * The optional bias vector has D.rows elements and broadcasts across columns;
 * its batch stride is in elements. Bias is added before ReLU or GELU.
 */
typedef struct nvk_cublaslt_gemm_params {
    uint64_t a;
    uint64_t b;
    uint64_t c;
    uint64_t d;

    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t batch_count;

    uint32_t a_type;
    uint32_t b_type;
    uint32_t c_type;
    uint32_t d_type;

    uint64_t a_row_stride;
    uint64_t a_col_stride;
    uint64_t a_batch_stride;
    uint64_t b_row_stride;
    uint64_t b_col_stride;
    uint64_t b_batch_stride;
    uint64_t c_row_stride;
    uint64_t c_col_stride;
    uint64_t c_batch_stride;
    uint64_t d_row_stride;
    uint64_t d_col_stride;
    uint64_t d_batch_stride;

    float alpha;
    float beta;
    uint64_t bias;
    uint64_t bias_batch_stride;
    uint32_t bias_type;
    uint32_t epilogue;
} nvk_cublaslt_gemm_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cublaslt_gemm_params) == 192,
              "cuBLASLt GEMM ABI size");
static_assert(alignof(nvk_cublaslt_gemm_params) == 8,
              "cuBLASLt GEMM ABI alignment");
#define NVK_CUBLASLT_ASSERT_OFFSET(field, value) \
    static_assert(offsetof(nvk_cublaslt_gemm_params, field) == value, \
                  "cuBLASLt GEMM ABI offset: " #field)
#else
_Static_assert(sizeof(nvk_cublaslt_gemm_params) == 192,
               "cuBLASLt GEMM ABI size");
_Static_assert(_Alignof(nvk_cublaslt_gemm_params) == 8,
               "cuBLASLt GEMM ABI alignment");
#define NVK_CUBLASLT_ASSERT_OFFSET(field, value) \
    _Static_assert(offsetof(nvk_cublaslt_gemm_params, field) == value, \
                   "cuBLASLt GEMM ABI offset: " #field)
#endif

NVK_CUBLASLT_ASSERT_OFFSET(a, 0);
NVK_CUBLASLT_ASSERT_OFFSET(b, 8);
NVK_CUBLASLT_ASSERT_OFFSET(c, 16);
NVK_CUBLASLT_ASSERT_OFFSET(d, 24);
NVK_CUBLASLT_ASSERT_OFFSET(m, 32);
NVK_CUBLASLT_ASSERT_OFFSET(n, 36);
NVK_CUBLASLT_ASSERT_OFFSET(k, 40);
NVK_CUBLASLT_ASSERT_OFFSET(batch_count, 44);
NVK_CUBLASLT_ASSERT_OFFSET(a_type, 48);
NVK_CUBLASLT_ASSERT_OFFSET(b_type, 52);
NVK_CUBLASLT_ASSERT_OFFSET(c_type, 56);
NVK_CUBLASLT_ASSERT_OFFSET(d_type, 60);
NVK_CUBLASLT_ASSERT_OFFSET(a_row_stride, 64);
NVK_CUBLASLT_ASSERT_OFFSET(a_col_stride, 72);
NVK_CUBLASLT_ASSERT_OFFSET(a_batch_stride, 80);
NVK_CUBLASLT_ASSERT_OFFSET(b_row_stride, 88);
NVK_CUBLASLT_ASSERT_OFFSET(b_col_stride, 96);
NVK_CUBLASLT_ASSERT_OFFSET(b_batch_stride, 104);
NVK_CUBLASLT_ASSERT_OFFSET(c_row_stride, 112);
NVK_CUBLASLT_ASSERT_OFFSET(c_col_stride, 120);
NVK_CUBLASLT_ASSERT_OFFSET(c_batch_stride, 128);
NVK_CUBLASLT_ASSERT_OFFSET(d_row_stride, 136);
NVK_CUBLASLT_ASSERT_OFFSET(d_col_stride, 144);
NVK_CUBLASLT_ASSERT_OFFSET(d_batch_stride, 152);
NVK_CUBLASLT_ASSERT_OFFSET(alpha, 160);
NVK_CUBLASLT_ASSERT_OFFSET(beta, 164);
NVK_CUBLASLT_ASSERT_OFFSET(bias, 168);
NVK_CUBLASLT_ASSERT_OFFSET(bias_batch_stride, 176);
NVK_CUBLASLT_ASSERT_OFFSET(bias_type, 184);
NVK_CUBLASLT_ASSERT_OFFSET(epilogue, 188);

#undef NVK_CUBLASLT_ASSERT_OFFSET

#endif
