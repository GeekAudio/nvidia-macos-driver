#ifndef NVK_CUDNN_POINTWISE_ABI_H
#define NVK_CUDNN_POINTWISE_ABI_H

#include <stddef.h>
#include <stdint.h>

typedef enum nvk_cudnn_pointwise_kind {
    NVK_CUDNN_POINTWISE_ADD,
    NVK_CUDNN_POINTWISE_MUL,
    NVK_CUDNN_POINTWISE_RELU_FWD,
    NVK_CUDNN_POINTWISE_SUB,
    NVK_CUDNN_POINTWISE_DIV,
    NVK_CUDNN_POINTWISE_EXP,
    NVK_CUDNN_POINTWISE_LOG,
    NVK_CUDNN_POINTWISE_ABS,
    NVK_CUDNN_POINTWISE_NEG,
    NVK_CUDNN_POINTWISE_IDENTITY,
    NVK_CUDNN_POINTWISE_SQRT,
    NVK_CUDNN_POINTWISE_RSQRT,
    NVK_CUDNN_POINTWISE_RECIPROCAL,
    NVK_CUDNN_POINTWISE_MIN,
    NVK_CUDNN_POINTWISE_MAX,
    NVK_CUDNN_POINTWISE_TANH_FWD,
    NVK_CUDNN_POINTWISE_SIGMOID_FWD,
    NVK_CUDNN_POINTWISE_ELU_FWD,
    NVK_CUDNN_POINTWISE_SWISH_FWD,
    NVK_CUDNN_POINTWISE_GEN_INDEX,
    NVK_CUDNN_POINTWISE_CMP_EQ,
    NVK_CUDNN_POINTWISE_CMP_NEQ,
    NVK_CUDNN_POINTWISE_CMP_GT,
    NVK_CUDNN_POINTWISE_CMP_GE,
    NVK_CUDNN_POINTWISE_CMP_LT,
    NVK_CUDNN_POINTWISE_CMP_LE,
    NVK_CUDNN_POINTWISE_BINARY_SELECT,
    NVK_CUDNN_POINTWISE_SOFTMAX_SUB,
    NVK_CUDNN_POINTWISE_SOFTMAX_DIV
} nvk_cudnn_pointwise_kind;

/* Reserved storage code used only by the versioned host-value kernel entry.
 * The current tensor storage codes are F32=0, F16=1 and BF16=2. When this
 * code is present, the matching x/b address field carries the raw low 32
 * scalar bits instead of a device address. */
#define NVK_CUDNN_POINTWISE_HOST_VALUE_F32 UINT32_MAX

typedef struct nvk_cudnn_pointwise_params {
    uint64_t x, b, z;
    uint32_t dimensions[5], x_strides[5], b_strides[5], z_strides[5];
    uint32_t count, kind, x_type, b_type, z_type, propagate_nan;
    float alpha1, alpha2, relu_lower, relu_upper, relu_slope;
    float elu_alpha, swish_beta;
} nvk_cudnn_pointwise_params;

/* Versioned softmax pointwise entry: identical 160-byte strided layout, with
 * X and B required to be device tensors (the host-value sentinel is rejected). */
typedef nvk_cudnn_pointwise_params nvk_cudnn_pointwise_softmax_params;

/* Versioned ABI for predicates and selection. BOOL tensors use cuDNN's packed
 * representation, with eight logical values per byte in least-significant-bit
 * first order. Strides for packed BOOL inputs are measured in logical bits. */
typedef struct nvk_cudnn_pointwise_predicate_params {
    uint64_t x, b, t, z;
    uint32_t dimensions[5], x_strides[5], b_strides[5], t_strides[5], z_strides[5];
    uint32_t count, kind, axis, x_type, b_type, z_type;
} nvk_cudnn_pointwise_predicate_params;

enum {
    NVK_CUDNN_RNG_SEED_INT32 = 1u,
    NVK_CUDNN_RNG_OFFSET_INT32 = 2u,
    NVK_CUDNN_RNG_SEED_IMMEDIATE = 4u,
    NVK_CUDNN_RNG_ALWAYS_ZERO = 8u
};

/* Versioned ABI for a Bernoulli RNG graph node. Tensor dimensions are
 * right-aligned to five axes and output strides are in elements. Device
 * seed/offset values are one-element INT32 or INT64 tensors. */
typedef struct nvk_cudnn_rng_bernoulli_params {
    uint64_t seed, offset, y;
    uint32_t dimensions[5], strides[5];
    uint32_t count, y_type, threshold, flags;
} nvk_cudnn_rng_bernoulli_params;

#ifdef __cplusplus
static_assert(sizeof(nvk_cudnn_pointwise_params) == 160, "cuDNN pointwise ABI size");
static_assert(offsetof(nvk_cudnn_pointwise_params, count) == 104, "cuDNN pointwise ABI layout");
static_assert(offsetof(nvk_cudnn_pointwise_params, alpha1) == 128, "cuDNN pointwise alpha layout");
static_assert(offsetof(nvk_cudnn_pointwise_params, elu_alpha) == 148, "cuDNN pointwise ELU layout");
static_assert(offsetof(nvk_cudnn_pointwise_params, swish_beta) == 152, "cuDNN pointwise Swish layout");
static_assert(sizeof(nvk_cudnn_pointwise_softmax_params) == 160, "cuDNN softmax pointwise ABI size");
static_assert(offsetof(nvk_cudnn_pointwise_softmax_params, count) == 104, "cuDNN softmax pointwise ABI layout");
static_assert(sizeof(nvk_cudnn_pointwise_predicate_params) == 160, "cuDNN pointwise predicate ABI size");
static_assert(offsetof(nvk_cudnn_pointwise_predicate_params, dimensions) == 32, "cuDNN pointwise predicate dimensions layout");
static_assert(offsetof(nvk_cudnn_pointwise_predicate_params, count) == 132, "cuDNN pointwise predicate count layout");
static_assert(offsetof(nvk_cudnn_pointwise_predicate_params, z_type) == 152, "cuDNN pointwise predicate type layout");
static_assert(sizeof(nvk_cudnn_rng_bernoulli_params) == 80, "cuDNN RNG ABI size");
static_assert(offsetof(nvk_cudnn_rng_bernoulli_params, dimensions) == 24, "cuDNN RNG dimensions layout");
static_assert(offsetof(nvk_cudnn_rng_bernoulli_params, count) == 64, "cuDNN RNG count layout");
static_assert(offsetof(nvk_cudnn_rng_bernoulli_params, flags) == 76, "cuDNN RNG flags layout");
#else
_Static_assert(sizeof(nvk_cudnn_pointwise_params) == 160, "cuDNN pointwise ABI size");
_Static_assert(offsetof(nvk_cudnn_pointwise_params, count) == 104, "cuDNN pointwise ABI layout");
_Static_assert(offsetof(nvk_cudnn_pointwise_params, alpha1) == 128, "cuDNN pointwise alpha layout");
_Static_assert(offsetof(nvk_cudnn_pointwise_params, elu_alpha) == 148, "cuDNN pointwise ELU layout");
_Static_assert(offsetof(nvk_cudnn_pointwise_params, swish_beta) == 152, "cuDNN pointwise Swish layout");
_Static_assert(sizeof(nvk_cudnn_pointwise_softmax_params) == 160, "cuDNN softmax pointwise ABI size");
_Static_assert(offsetof(nvk_cudnn_pointwise_softmax_params, count) == 104, "cuDNN softmax pointwise ABI layout");
_Static_assert(sizeof(nvk_cudnn_pointwise_predicate_params) == 160, "cuDNN pointwise predicate ABI size");
_Static_assert(offsetof(nvk_cudnn_pointwise_predicate_params, dimensions) == 32, "cuDNN pointwise predicate dimensions layout");
_Static_assert(offsetof(nvk_cudnn_pointwise_predicate_params, count) == 132, "cuDNN pointwise predicate count layout");
_Static_assert(offsetof(nvk_cudnn_pointwise_predicate_params, z_type) == 152, "cuDNN pointwise predicate type layout");
_Static_assert(sizeof(nvk_cudnn_rng_bernoulli_params) == 80, "cuDNN RNG ABI size");
_Static_assert(offsetof(nvk_cudnn_rng_bernoulli_params, dimensions) == 24, "cuDNN RNG dimensions layout");
_Static_assert(offsetof(nvk_cudnn_rng_bernoulli_params, count) == 64, "cuDNN RNG count layout");
_Static_assert(offsetof(nvk_cudnn_rng_bernoulli_params, flags) == 76, "cuDNN RNG flags layout");
#endif

#endif
