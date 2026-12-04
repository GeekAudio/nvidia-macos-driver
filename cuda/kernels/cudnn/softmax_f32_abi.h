#ifndef NVK_CUDNN_SOFTMAX_F32_ABI_H
#define NVK_CUDNN_SOFTMAX_F32_ABI_H

#include <stddef.h>
#include <stdint.h>

#define NVK_CUDNN_SOFTMAX_BLOCK_SIZE 256u

enum nvk_cudnn_softmax_mode {
    NVK_CUDNN_SOFTMAX_MODE_INSTANCE = 0,
    NVK_CUDNN_SOFTMAX_MODE_CHANNEL = 1
};

enum nvk_cudnn_softmax_algorithm {
    NVK_CUDNN_SOFTMAX_FAST = 0,
    NVK_CUDNN_SOFTMAX_ACCURATE = 1,
    NVK_CUDNN_SOFTMAX_LOG = 2
};

enum nvk_cudnn_softmax_direction {
    NVK_CUDNN_SOFTMAX_FORWARD = 0,
    NVK_CUDNN_SOFTMAX_BACKWARD = 1
};

/*
 * Device ABI for one-stream softmax. Strides are measured in elements.
 * Rank 4 uses d=1; rank 5 carries N,C,D,H,W. Host validation checks shapes,
 * stride spans, aliases, and that every launched row fits the device grid.
 */
typedef struct nvk_cudnn_softmax_params {
    uint64_t x;
    uint64_t y;
    uint64_t dy;
    uint64_t dx;

    uint32_t n;
    uint32_t c;
    uint32_t d;
    uint32_t h;
    uint32_t w;

    uint32_t rank;
    uint32_t mode;
    uint32_t algorithm;
    uint32_t direction;
    uint32_t storage_type;

    uint32_t x_stride_n;
    uint32_t x_stride_c;
    uint32_t x_stride_d;
    uint32_t x_stride_h;
    uint32_t x_stride_w;

    uint32_t y_stride_n;
    uint32_t y_stride_c;
    uint32_t y_stride_d;
    uint32_t y_stride_h;
    uint32_t y_stride_w;

    uint32_t dy_stride_n;
    uint32_t dy_stride_c;
    uint32_t dy_stride_d;
    uint32_t dy_stride_h;
    uint32_t dy_stride_w;

    uint32_t dx_stride_n;
    uint32_t dx_stride_c;
    uint32_t dx_stride_d;
    uint32_t dx_stride_h;
    uint32_t dx_stride_w;

    float alpha;
    float beta;
} nvk_cudnn_softmax_params;

enum nvk_cudnn_graph_softmax_address {
    NVK_CUDNN_GRAPH_SOFTMAX_X = 0,
    NVK_CUDNN_GRAPH_SOFTMAX_Y = 1,
    NVK_CUDNN_GRAPH_SOFTMAX_STATS = 2,
    NVK_CUDNN_GRAPH_SOFTMAX_MAX = 3,
    NVK_CUDNN_GRAPH_SOFTMAX_SUM_EXP = 4
};

/*
 * Row-wise CUDA Graph softmax ABI. Dimensions and strides are ordered
 * [B,H,Sq,Skv]; strides are measured in elements. X and Y use independent
 * NVK_GEMM_TYPE_* storage codes. The optional STATS, MAX and SUM_EXP
 * addresses are FP32 and may be zero when their output is not requested.
 */
typedef struct nvk_cudnn_graph_softmax_params {
    uint64_t addresses[5];
    uint64_t strides[5][4];
    uint32_t dimensions[4];
    uint32_t x_type;
    uint32_t y_type;
    uint32_t stats_log2;
    uint32_t reserved;
} nvk_cudnn_graph_softmax_params;

/*
 * Per-head attention sink variant. The sink is a one-dimensional FP32 array;
 * sink_head_stride is measured in elements. Each query row for a head uses
 * the same sink logit, which contributes to the row maximum and denominator
 * without producing an element in Y. A negative-infinity sink disables the
 * extra logit for that head.
 */
typedef struct nvk_cudnn_graph_softmax_sink_params {
    nvk_cudnn_graph_softmax_params base;
    uint64_t sink_address;
    uint64_t sink_head_stride;
} nvk_cudnn_graph_softmax_sink_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cudnn_softmax_params) == 160,
              "cuDNN softmax parameter ABI size");
static_assert(offsetof(nvk_cudnn_softmax_params, n) == 32,
              "cuDNN softmax parameter ABI offsets");
static_assert(offsetof(nvk_cudnn_softmax_params, mode) == 56,
              "cuDNN softmax parameter ABI offsets");
static_assert(offsetof(nvk_cudnn_softmax_params, storage_type) == 68,
              "cuDNN softmax parameter ABI offsets");
static_assert(offsetof(nvk_cudnn_softmax_params, x_stride_n) == 72,
              "cuDNN softmax parameter ABI offsets");
static_assert(offsetof(nvk_cudnn_softmax_params, y_stride_n) == 92,
              "cuDNN softmax parameter ABI offsets");
static_assert(offsetof(nvk_cudnn_softmax_params, dy_stride_n) == 112,
              "cuDNN softmax parameter ABI offsets");
static_assert(offsetof(nvk_cudnn_softmax_params, dx_stride_n) == 132,
              "cuDNN softmax parameter ABI offsets");
static_assert(offsetof(nvk_cudnn_softmax_params, alpha) == 152,
              "cuDNN softmax parameter ABI offsets");
static_assert(sizeof(nvk_cudnn_graph_softmax_params) == 232,
              "cuDNN graph softmax parameter ABI size");
static_assert(offsetof(nvk_cudnn_graph_softmax_params, strides) == 40,
              "cuDNN graph softmax parameter ABI offsets");
static_assert(offsetof(nvk_cudnn_graph_softmax_params, dimensions) == 200,
              "cuDNN graph softmax parameter ABI offsets");
static_assert(offsetof(nvk_cudnn_graph_softmax_params, x_type) == 216,
              "cuDNN graph softmax parameter ABI offsets");
static_assert(offsetof(nvk_cudnn_graph_softmax_params, reserved) == 228,
              "cuDNN graph softmax parameter ABI offsets");
static_assert(sizeof(nvk_cudnn_graph_softmax_sink_params) == 248,
              "cuDNN graph softmax sink parameter ABI size");
static_assert(offsetof(nvk_cudnn_graph_softmax_sink_params, sink_address) == 232,
              "cuDNN graph softmax sink parameter ABI offsets");
static_assert(offsetof(nvk_cudnn_graph_softmax_sink_params, sink_head_stride) == 240,
              "cuDNN graph softmax sink parameter ABI offsets");
#else
_Static_assert(sizeof(nvk_cudnn_softmax_params) == 160,
               "cuDNN softmax parameter ABI size");
_Static_assert(offsetof(nvk_cudnn_softmax_params, n) == 32,
               "cuDNN softmax parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_softmax_params, mode) == 56,
               "cuDNN softmax parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_softmax_params, storage_type) == 68,
               "cuDNN softmax parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_softmax_params, x_stride_n) == 72,
               "cuDNN softmax parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_softmax_params, y_stride_n) == 92,
               "cuDNN softmax parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_softmax_params, dy_stride_n) == 112,
               "cuDNN softmax parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_softmax_params, dx_stride_n) == 132,
               "cuDNN softmax parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_softmax_params, alpha) == 152,
               "cuDNN softmax parameter ABI offsets");
_Static_assert(sizeof(nvk_cudnn_graph_softmax_params) == 232,
               "cuDNN graph softmax parameter ABI size");
_Static_assert(offsetof(nvk_cudnn_graph_softmax_params, strides) == 40,
               "cuDNN graph softmax parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_graph_softmax_params, dimensions) == 200,
               "cuDNN graph softmax parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_graph_softmax_params, x_type) == 216,
               "cuDNN graph softmax parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_graph_softmax_params, reserved) == 228,
               "cuDNN graph softmax parameter ABI offsets");
_Static_assert(sizeof(nvk_cudnn_graph_softmax_sink_params) == 248,
               "cuDNN graph softmax sink parameter ABI size");
_Static_assert(offsetof(nvk_cudnn_graph_softmax_sink_params, sink_address) == 232,
               "cuDNN graph softmax sink parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_graph_softmax_sink_params, sink_head_stride) == 240,
               "cuDNN graph softmax sink parameter ABI offsets");
#endif

#endif
