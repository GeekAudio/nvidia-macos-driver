#ifndef NVK_CUDNN_GRAPH_PLAN_H
#define NVK_CUDNN_GRAPH_PLAN_H

#include "kernels/cudnn/conv3d_abi.h"
#include "include/cudnn_backend.h"
#include "cuda_subset.h"
#include "cudnn_pointwise_internal.h"
#include "kernels/cudnn/batchnorm_graph_f32_abi.h"
#include "kernels/cudnn/batchnorm_training_f32_abi.h"
#include "kernels/cudnn/pooling_f32_abi.h"
#include "kernels/cudnn/sdpa_forward_abi.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef enum nvk_cudnn_graph_op_kind {
    NVK_CUDNN_GRAPH_CONVOLUTION_FORWARD = 1,
    NVK_CUDNN_GRAPH_CONVOLUTION_BACKWARD_DATA = 2,
    NVK_CUDNN_GRAPH_CONVOLUTION_BACKWARD_FILTER = 3,
    NVK_CUDNN_GRAPH_POINTWISE = 4,
    NVK_CUDNN_GRAPH_MATMUL = 5,
    NVK_CUDNN_GRAPH_BATCHNORM_INFERENCE = 6,
    NVK_CUDNN_GRAPH_BATCHNORM_TRAINING = 7,
    NVK_CUDNN_GRAPH_BATCHNORM_BACKWARD = 8,
    NVK_CUDNN_GRAPH_RESAMPLE_FORWARD = 9,
    NVK_CUDNN_GRAPH_RESAMPLE_BACKWARD = 10,
    NVK_CUDNN_GRAPH_FEATURE_NORM_FORWARD = 11,
    NVK_CUDNN_GRAPH_FEATURE_NORM_BACKWARD = 12,
    NVK_CUDNN_GRAPH_SDPA_FORWARD = 13,
    NVK_CUDNN_GRAPH_SDPA_BACKWARD = 14,
    NVK_CUDNN_GRAPH_REDUCTION = 15,
    NVK_CUDNN_GRAPH_RNG = 16,
    NVK_CUDNN_GRAPH_SOFTMAX_FORWARD = 17
} nvk_cudnn_graph_op_kind;

typedef struct nvk_cudnn_tensor_view {
    int64_t uid;
    int rank;
    int64_t dimensions[8];
    int64_t strides[8];
    cudnnDataType_t data_type;
    size_t byte_alignment;
    bool is_virtual;
    bool is_by_value;
    bool present;
    size_t workspace_offset;
    size_t storage_bytes;
} nvk_cudnn_tensor_view;

typedef struct nvk_cudnn_convolution_view {
    int spatial_dimensions;
    int group_count;
    int64_t pre_padding[6];
    int64_t post_padding[6];
    int64_t stride[6];
    int64_t dilation[6];
    cudnnConvolutionMode_t mode;
    cudnnDataType_t compute_type;
} nvk_cudnn_convolution_view;

typedef struct nvk_cudnn_matmul_view {
    cudnnDataType_t compute_type;
    int64_t m;
    int64_t n;
    int64_t k;
    int batch_rank;
    int64_t batch_count;
    int64_t batch_dimensions[2];
} nvk_cudnn_matmul_view;

typedef struct nvk_cudnn_resample_view {
    cudnnPoolingMode_t mode;
    int spatial_rank;
    int32_t window[3];
    int32_t stride[3];
    int32_t pre_padding[3];
    int32_t post_padding[3];
} nvk_cudnn_resample_view;

typedef struct nvk_cudnn_feature_norm_view {
    uint32_t axes;
    uint32_t rows;
    uint32_t elements;
    bool is_rms;
} nvk_cudnn_feature_norm_view;

static inline size_t nvk_cudnn_index_width(cudnnDataType_t type)
{
    switch (type) {
    case CUDNN_DATA_INT8: return sizeof(int8_t);
    case CUDNN_DATA_INT32: return sizeof(int32_t);
    case CUDNN_DATA_INT64: return sizeof(int64_t);
    default: return 0;
    }
}

typedef struct nvk_cudnn_sdpa_band_view {
    nvk_cudnn_tensor_view fill, bound, seq_q, seq_kv;
} nvk_cudnn_sdpa_band_view;

typedef struct nvk_cudnn_graph_node_view {
    nvk_cudnn_graph_op_kind op_kind;

    /* Forward uses x, w -> y. Backward-data uses b, w -> dx. Backward-filter
     * uses x, b -> dw. Pointwise uses x, optional b and predicate t -> y. Batchnorm uses
     * x, scale (b), bias (w), mean (dx), inverse stddev (dw) -> y.
     * Feature normalization uses x, optional scale (b), optional bias (w),
     * and epsilon -> y, with optional training statistics in dx and dw.
     * Batchnorm backward uses y for dx and the normalization_* views for
     * dy, dscale, and dbias. Feature normalization backward uses x, optional
     * scale (b), saved mean (dx) and inverse standard deviation (dw), plus
     * DY in normalization_dy; y is DX and the remaining normalization_* views
     * are optional affine gradients. Resample uses x -> y and optional indices.
     * Resample backward uses b for dy, dx for the input gradient and may
     * consume indices or the original x and y. */
    nvk_cudnn_tensor_view x;
    nvk_cudnn_tensor_view b;
    nvk_cudnn_tensor_view w;
    nvk_cudnn_tensor_view y;
    nvk_cudnn_tensor_view dx;
    nvk_cudnn_tensor_view dw;
    nvk_cudnn_tensor_view epsilon;
    nvk_cudnn_tensor_view momentum;
    nvk_cudnn_tensor_view previous_mean;
    nvk_cudnn_tensor_view previous_variance;
    nvk_cudnn_tensor_view running_mean;
    nvk_cudnn_tensor_view running_variance;
    nvk_cudnn_tensor_view normalization_dy;
    nvk_cudnn_tensor_view normalization_dscale;
    nvk_cudnn_tensor_view normalization_dbias;
    nvk_cudnn_tensor_view resample_index;
    nvk_cudnn_tensor_view pointwise_t;

    /* SDPA uses x, b, w for Q, K, V and y for O. */
    nvk_cudnn_tensor_view sdpa_bias;
    nvk_cudnn_tensor_view sdpa_stats;
    nvk_cudnn_tensor_view sdpa_max;
    nvk_cudnn_tensor_view sdpa_sum_exp;
    nvk_cudnn_tensor_view sdpa_scale;
    nvk_cudnn_tensor_view sdpa_seq_q;
    nvk_cudnn_tensor_view sdpa_seq_kv;
    nvk_cudnn_sdpa_band_view sdpa_bands[NVK_SDPA_BAND_SIDES];
    bool sdpa_stats_log2;
    nvk_cudnn_tensor_view sdpa_dq, sdpa_dk, sdpa_dv, sdpa_dout, sdpa_dbias;
    nvk_cudnn_tensor_view sdpa_sink, sdpa_dsink;
    nvk_cudnn_tensor_view sdpa_composite_delta, sdpa_composite_dq_accum, sdpa_composite_one;
    nvk_cudnn_tensor_view sdpa_composite_padding_fill;
    nvk_cudnn_tensor_view sdpa_dropout_seed, sdpa_dropout_offset, sdpa_dropout_dump;
    nvk_cudnn_tensor_view sdpa_composite_dropout_scale;
    float sdpa_dropout_probability;
    double rng_keep_probability;
    uint64_t rng_seed;
    bool rng_seed_immediate;

    nvk_cudnn_convolution_view convolution;
    nvk_cudnn_matmul_view matmul;
    cudnnReduceTensorOp_t reduction_operation;
    nvk_cudnn_resample_view resample;
    nvk_cudnn_feature_norm_view normalization;
    float alpha;
    float beta;

    int32_t pointwise_mode;
    int32_t pointwise_axis;
    int32_t nan_propagation;
    /* Set only for SUB and DIV nodes proven to be part of an attention
     * softmax composite. Execution may apply the all-negative-infinity
     * softmax edge-case behavior to those pointwise operations. */
    bool pointwise_safe_softmax;
    float alpha1;
    float alpha2;
    float relu_lower;
    float relu_upper;
    float relu_lower_slope;
    float elu_alpha;
    float swish_beta;
    size_t workspace_size;
} nvk_cudnn_graph_node_view;

enum {
    NVK_CUDNN_GRAPH_X = 0,
    NVK_CUDNN_GRAPH_B = 1,
    NVK_CUDNN_GRAPH_Y = 3
};

enum {
    NVK_CUDNN_GRAPH_NORM_DY = 12,
    NVK_CUDNN_GRAPH_NORM_DSCALE,
    NVK_CUDNN_GRAPH_NORM_DBIAS,
    NVK_CUDNN_GRAPH_RESAMPLE_INDEX,
    NVK_CUDNN_GRAPH_SDPA_STATS,
    NVK_CUDNN_GRAPH_SDPA_MAX,
    NVK_CUDNN_GRAPH_SDPA_SUM_EXP,
    NVK_CUDNN_GRAPH_SDPA_SCALE,
    NVK_CUDNN_GRAPH_SDPA_SEQ_Q,
    NVK_CUDNN_GRAPH_SDPA_SEQ_KV,
    NVK_CUDNN_GRAPH_SDPA_LEFT_FILL,
    NVK_CUDNN_GRAPH_SDPA_LEFT_BOUND,
    NVK_CUDNN_GRAPH_SDPA_LEFT_SEQ_Q,
    NVK_CUDNN_GRAPH_SDPA_LEFT_SEQ_KV,
    NVK_CUDNN_GRAPH_SDPA_RIGHT_FILL,
    NVK_CUDNN_GRAPH_SDPA_RIGHT_BOUND,
    NVK_CUDNN_GRAPH_SDPA_RIGHT_SEQ_Q,
    NVK_CUDNN_GRAPH_SDPA_RIGHT_SEQ_KV,
    NVK_CUDNN_GRAPH_SDPA_DQ,
    NVK_CUDNN_GRAPH_SDPA_DK,
    NVK_CUDNN_GRAPH_SDPA_DV,
    NVK_CUDNN_GRAPH_SDPA_DOUT,
    NVK_CUDNN_GRAPH_SDPA_COMPOSITE_DELTA,
    NVK_CUDNN_GRAPH_SDPA_COMPOSITE_DQ_ACCUM,
    NVK_CUDNN_GRAPH_SDPA_COMPOSITE_ONE,
    NVK_CUDNN_GRAPH_SDPA_COMPOSITE_PADDING_FILL,
    NVK_CUDNN_GRAPH_SDPA_DROPOUT_SEED,
    NVK_CUDNN_GRAPH_SDPA_DROPOUT_OFFSET,
    NVK_CUDNN_GRAPH_SDPA_DROPOUT_DUMP,
    NVK_CUDNN_GRAPH_SDPA_COMPOSITE_DROPOUT_SCALE,
    NVK_CUDNN_GRAPH_POINTWISE_T,
    NVK_CUDNN_GRAPH_SDPA_BIAS,
    NVK_CUDNN_GRAPH_SDPA_DBIAS,
    NVK_CUDNN_GRAPH_SDPA_SINK,
    NVK_CUDNN_GRAPH_SDPA_DSINK,
    NVK_CUDNN_GRAPH_TENSOR_ROLES
};

static inline nvk_cudnn_tensor_view *nvk_cudnn_graph_tensor_at(
    nvk_cudnn_graph_node_view *node, size_t role)
{
    nvk_cudnn_tensor_view *roles[NVK_CUDNN_GRAPH_TENSOR_ROLES] = {
        &node->x, &node->b, &node->w, &node->y, &node->dx, &node->dw,
        &node->epsilon, &node->momentum, &node->previous_mean, &node->previous_variance,
        &node->running_mean, &node->running_variance,
        &node->normalization_dy, &node->normalization_dscale, &node->normalization_dbias,
        &node->resample_index, &node->sdpa_stats, &node->sdpa_max, &node->sdpa_sum_exp,
        &node->sdpa_scale, &node->sdpa_seq_q, &node->sdpa_seq_kv,
        &node->sdpa_bands[NVK_SDPA_BAND_LEFT].fill, &node->sdpa_bands[NVK_SDPA_BAND_LEFT].bound,
        &node->sdpa_bands[NVK_SDPA_BAND_LEFT].seq_q, &node->sdpa_bands[NVK_SDPA_BAND_LEFT].seq_kv,
        &node->sdpa_bands[NVK_SDPA_BAND_RIGHT].fill, &node->sdpa_bands[NVK_SDPA_BAND_RIGHT].bound,
        &node->sdpa_bands[NVK_SDPA_BAND_RIGHT].seq_q, &node->sdpa_bands[NVK_SDPA_BAND_RIGHT].seq_kv,
        &node->sdpa_dq, &node->sdpa_dk, &node->sdpa_dv, &node->sdpa_dout,
        &node->sdpa_composite_delta, &node->sdpa_composite_dq_accum, &node->sdpa_composite_one,
        &node->sdpa_composite_padding_fill, &node->sdpa_dropout_seed,
        &node->sdpa_dropout_offset, &node->sdpa_dropout_dump,
        &node->sdpa_composite_dropout_scale, &node->pointwise_t,
        &node->sdpa_bias, &node->sdpa_dbias, &node->sdpa_sink, &node->sdpa_dsink};
    return roles[role];
}

struct nvk_compiled_graph;
struct nvk_cudnn_shape_overrides;

typedef struct nvk_cudnn_graph_plan_view {
    CUcontext context;
    size_t node_count;
    size_t workspace_size;
    const nvk_cudnn_graph_node_view *nodes;
    const nvk_cudnn_pointwise_kernel *cached_kernels;
    struct nvk_compiled_graph *specialization;
} nvk_cudnn_graph_plan_view;

cudnnStatus_t nvk_cudnn_graph_kernel_mask(
    const nvk_cudnn_graph_node_view *nodes, size_t count, unsigned *mask,
    bool *fully_cacheable);

cudnnStatus_t nvk_cudnn_plan_get_view(
    cudnnBackendDescriptor_t plan, const struct nvk_cudnn_shape_overrides *overrides,
    nvk_cudnn_graph_plan_view *view);
void nvk_cudnn_plan_release_view(nvk_cudnn_graph_plan_view *view);
cudnnStatus_t nvk_cudnn_plan_validate_handle(cudnnBackendDescriptor_t plan,
                                             cudnnHandle_t handle);

bool nvk_cudnn_convolution_filter_format(const nvk_cudnn_tensor_view *tensor,
                                        cudnnTensorFormat_t *format);
cudnnStatus_t nvk_cudnn_convolution_output_axis(
    int64_t input, int64_t filter, int64_t pre, int64_t post,
    int64_t stride, int64_t dilation, int *output);
cudnnStatus_t nvk_cudnn_set_convolution_geometry(
    cudnnConvolutionDescriptor_t descriptor, int rank, const int pre[],
    const int post[], const int stride[], const int dilation[],
    cudnnConvolutionMode_t mode, cudnnDataType_t compute_type);
bool nvk_cudnn_convolution_supports_storage(
    cudnnDataType_t x, cudnnDataType_t w, cudnnDataType_t y,
    nvk_cudnn_convolution_direction direction, bool mixed);
cudnnStatus_t nvk_cudnn_prepare_convolution(cudnnHandle_t handle,
    cudnnTensorDescriptor_t x, cudnnFilterDescriptor_t w,
    cudnnTensorDescriptor_t y, cudnnConvolutionDescriptor_t convolution,
    nvk_cudnn_convolution_direction direction);
cudnnStatus_t nvk_cudnn_execute_convolution(cudnnHandle_t handle,
    cudnnTensorDescriptor_t xd, cudnnFilterDescriptor_t wd,
    cudnnTensorDescriptor_t yd, cudnnConvolutionDescriptor_t convolution,
    const void *x, const void *w, const void *y, float alpha, float beta,
    nvk_cudnn_convolution_direction direction);

cudnnStatus_t nvk_cudnn_graph_resample_prepare(cudnnHandle_t candidate,
                                               cudnnDataType_t storage_type,
                                               bool volumetric);
cudnnStatus_t nvk_cudnn_graph_resample_launch(
    cudnnHandle_t handle, const nvk_cudnn_resample_params *params,
    cudnnDataType_t storage_type, uint64_t work_items, const nvk_cudnn_pooling_depth *depth);

cudnnStatus_t nvk_cudnn_graph_batchnorm_prepare(cudnnHandle_t candidate);
cudnnStatus_t nvk_cudnn_graph_batchnorm_launch(
    cudnnHandle_t handle, const nvk_cudnn_bn_graph_params *params);

cudnnStatus_t nvk_cudnn_batchnorm_training_prepare(cudnnHandle_t candidate);
cudnnStatus_t nvk_cudnn_batchnorm_training_launch(
    cudnnHandle_t handle, const nvk_cudnn_bn_training_params *params);

#endif
