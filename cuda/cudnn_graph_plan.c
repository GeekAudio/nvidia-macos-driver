#include "cudnn_backend_internal.h"
#include "cudnn_graph_plan.h"
#include "cudnn_pooling_internal.h"
#include "cudnn_reduce_internal.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define NVK_GRAPH_MAX_OPS 256u
#define NVK_GRAPH_MAX_TENSORS (NVK_GRAPH_MAX_OPS * NVK_CUDNN_GRAPH_TENSOR_ROLES)
#define NVK_GRAPH_WORKSPACE_ALIGNMENT 256u

typedef struct nvk_graph_tensor {
    nvk_cudnn_tensor_view view;
    int producer;
} nvk_graph_tensor;

typedef struct nvk_graph_node {
    nvk_cudnn_graph_node_view view;
    int tensor_indices[NVK_CUDNN_GRAPH_TENSOR_ROLES];
} nvk_graph_node;

typedef struct nvk_compiled_graph {
    cudnnBackendDescriptor_t descriptor;
    cudnnHandle_t handle;
    CUcontext context;
    bool dynamic_shape_enabled;
    bool override_shape_enabled;
    size_t node_count;
    nvk_cudnn_graph_node_view *nodes;
    size_t workspace_size;
    size_t virtual_count;
    int64_t *virtual_uids;
} nvk_compiled_graph;

typedef struct nvk_compiled_kernel_cache nvk_compiled_kernel_cache;

typedef struct nvk_compiled_plan {
    nvk_compiled_graph *graph;
    cudnnHandle_t handle;
    CUcontext context;
    cudnnBackendDescriptor_t kernel_cache_descriptor;
    nvk_compiled_kernel_cache *kernel_cache;
    size_t workspace_size;
    size_t computed_count;
    int64_t *computed_uids;
    size_t run_only_count;
    int64_t *run_only_uids;
} nvk_compiled_plan;

struct nvk_compiled_kernel_cache {
    cudnnBackendDescriptor_t graph_descriptor;
    nvk_compiled_graph *graph;
    CUcontext context;
    unsigned long long context_id;
    bool dynamic;
    bool pending_restore;
    unsigned kernel_mask;
    int64_t revision;
    int64_t entry_count;
    unsigned char image_digest[NVK_CUDA_MODULE_SHA256_SIZE];
    nvk_cudnn_pointwise_kernel kernels[NVK_CUDNN_POINTWISE_KERNEL_COUNT];
};

typedef struct nvk_heuristics_state {
    cudnnBackendDescriptor_t graph_descriptor;
    cudnnBackendHeurMode_t mode;
    CUcontext context;
} nvk_heuristics_state;

typedef struct nvk_execution_candidate {
    nvk_graph_node *nodes;
    size_t node_count;
    nvk_graph_tensor *tensors;
    size_t tensor_count;
    cudnnHandle_t handle;
    CUcontext context;
} nvk_execution_candidate;

typedef struct nvk_graph_shape_binding {
    const nvk_cudnn_shape_overrides *overrides;
    bool *used;
    size_t remaining;
} nvk_graph_shape_binding;

/* Tensor readers are shared with nested SDPA graphs and composite matching.
 * Scope substitutions to one synchronous lowering without changing any
 * finalized tensor descriptor. */
static _Thread_local nvk_graph_shape_binding *graph_shape_binding;

static cudnnStatus_t apply_shape_override(nvk_cudnn_tensor_view *tensor)
{
    nvk_graph_shape_binding *binding = graph_shape_binding;
    if (!binding)
        return CUDNN_STATUS_SUCCESS;
    const nvk_cudnn_shape_overrides *overrides = binding->overrides;
    for (size_t i = 0; i < overrides->count; ++i) {
        if (overrides->uids[i] != tensor->uid)
            continue;
        const nvk_cudnn_shape_row *shape = &overrides->shapes[i];
        const nvk_cudnn_shape_row *stride = &overrides->strides[i];
        if (shape->rank != tensor->rank || stride->rank != tensor->rank)
            return CUDNN_STATUS_NOT_SUPPORTED_INVALID_DYNAMIC_SHAPE;
        size_t bytes = (size_t)tensor->rank * sizeof(int64_t);
        memcpy(tensor->dimensions, shape->values, bytes);
        memcpy(tensor->strides, stride->values, bytes);
        if (!binding->used[i]) {
            binding->used[i] = true;
            --binding->remaining;
        }
        break;
    }
    return CUDNN_STATUS_SUCCESS;
}

static void free_compiled_graph(nvk_compiled_graph *graph)
{
    if (graph) {
        free(graph->nodes);
        free(graph->virtual_uids);
        free(graph);
    }
}

static cudnnStatus_t set_read_only(cudnnBackendDescriptor_t descriptor,
                                   cudnnBackendAttributeName_t name,
                                   cudnnBackendAttributeType_t type,
                                   int64_t count,
                                   const void *value)
{
    return nvk_cudnn_backend_set_internal(descriptor, name, type, count,
                                          value);
}

static cudnnStatus_t get_required_attribute(
    cudnnBackendDescriptor_t descriptor,
    cudnnBackendAttributeName_t name,
    cudnnBackendAttributeType_t type,
    const void **values,
    int64_t *count)
{
    cudnnStatus_t status = nvk_cudnn_backend_get_attribute_data(
        descriptor, name, type, values, count);
    if (status != CUDNN_STATUS_SUCCESS) {
        if (status == CUDNN_STATUS_BAD_PARAM ||
            status == CUDNN_STATUS_NOT_SUPPORTED)
            return CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED;
        return status;
    }
    if (!*values || *count <= 0)
        return CUDNN_STATUS_BAD_PARAM;
    return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t get_one_descriptor(
    cudnnBackendDescriptor_t owner,
    cudnnBackendAttributeName_t name,
    cudnnBackendDescriptor_t *descriptor_out)
{
    const void *values = NULL;
    int64_t count = 0;
    cudnnStatus_t status = get_required_attribute(
        owner, name, CUDNN_TYPE_BACKEND_DESCRIPTOR, &values, &count);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    if (count != 1)
        return CUDNN_STATUS_BAD_PARAM;
    *descriptor_out = *(cudnnBackendDescriptor_t const *)values;
    return *descriptor_out ? CUDNN_STATUS_SUCCESS : CUDNN_STATUS_BAD_PARAM;
}

static cudnnStatus_t get_scalar_float(cudnnBackendDescriptor_t owner,
                                      cudnnBackendAttributeName_t name,
                                      float *value_out)
{
    const void *values = NULL;
    int64_t count = 0;
    cudnnStatus_t status = nvk_cudnn_backend_get_attribute_data(
        owner, name, CUDNN_TYPE_FLOAT, &values, &count);
    if (status == CUDNN_STATUS_SUCCESS) {
        if (!values || count != 1)
            return CUDNN_STATUS_BAD_PARAM;
        *value_out = *(const float *)values;
        return isfinite(*value_out) ? CUDNN_STATUS_SUCCESS
                                    : CUDNN_STATUS_BAD_PARAM;
    }
    status = nvk_cudnn_backend_get_attribute_data(
        owner, name, CUDNN_TYPE_DOUBLE, &values, &count);
    if (status != CUDNN_STATUS_SUCCESS) {
        if (status == CUDNN_STATUS_BAD_PARAM ||
            status == CUDNN_STATUS_NOT_SUPPORTED)
            return CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED;
        return status;
    }
    if (!values || count != 1)
        return CUDNN_STATUS_BAD_PARAM;
    double value = *(const double *)values;
    if (!isfinite(value) || value < -FLT_MAX || value > FLT_MAX)
        return CUDNN_STATUS_NOT_SUPPORTED;
    *value_out = (float)value;
    return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t get_optional_float(cudnnBackendDescriptor_t owner,
                                        cudnnBackendAttributeName_t name,
                                        float default_value,
                                        float *value_out)
{
    cudnnStatus_t status = get_scalar_float(owner, name, value_out);
    if (status == CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED) {
        *value_out = default_value;
        return CUDNN_STATUS_SUCCESS;
    }
    return status;
}

static cudnnStatus_t get_scalar_clip(cudnnBackendDescriptor_t owner,
                                     cudnnBackendAttributeName_t name,
                                     float *value_out)
{
    const void *values = NULL;
    int64_t count = 0;
    cudnnStatus_t status = nvk_cudnn_backend_get_attribute_data(
        owner, name, CUDNN_TYPE_FLOAT, &values, &count);
    if (status == CUDNN_STATUS_SUCCESS) {
        if (!values || count != 1)
            return CUDNN_STATUS_BAD_PARAM;
        float value = *(const float *)values;
        if (isnan(value))
            return CUDNN_STATUS_BAD_PARAM;
        *value_out = value;
        return CUDNN_STATUS_SUCCESS;
    }

    status = nvk_cudnn_backend_get_attribute_data(
        owner, name, CUDNN_TYPE_DOUBLE, &values, &count);
    if (status != CUDNN_STATUS_SUCCESS) {
        if (status == CUDNN_STATUS_BAD_PARAM ||
            status == CUDNN_STATUS_NOT_SUPPORTED)
            return CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED;
        return status;
    }
    if (!values || count != 1)
        return CUDNN_STATUS_BAD_PARAM;
    double value = *(const double *)values;
    if (isnan(value))
        return CUDNN_STATUS_BAD_PARAM;
    if (isfinite(value) && value > FLT_MAX)
        value = FLT_MAX;
    else if (isfinite(value) && value < -FLT_MAX)
        value = -FLT_MAX;
    *value_out = (float)value;
    return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t get_optional_clip(cudnnBackendDescriptor_t owner,
                                       cudnnBackendAttributeName_t name,
                                       float default_value,
                                       float *value_out)
{
    cudnnStatus_t status = get_scalar_clip(owner, name, value_out);
    if (status == CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED) {
        *value_out = default_value;
        return CUDNN_STATUS_SUCCESS;
    }
    return status;
}

static cudnnStatus_t get_scalar_int64(cudnnBackendDescriptor_t descriptor,
                                      cudnnBackendAttributeName_t name,
                                      int64_t *value_out)
{
    const void *values = NULL;
    int64_t count = 0;
    cudnnStatus_t status = get_required_attribute(
        descriptor, name, CUDNN_TYPE_INT64, &values, &count);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    if (count != 1)
        return CUDNN_STATUS_BAD_PARAM;
    *value_out = *(const int64_t *)values;
    return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t get_optional_int64(cudnnBackendDescriptor_t owner,
                                        cudnnBackendAttributeName_t name,
                                        int64_t default_value,
                                        int64_t *value_out)
{
    const void *values = NULL;
    int64_t count = 0;
    cudnnStatus_t status = nvk_cudnn_backend_get_attribute_data(
        owner, name, CUDNN_TYPE_INT64, &values, &count);
    if (status == CUDNN_STATUS_BAD_PARAM ||
        status == CUDNN_STATUS_NOT_SUPPORTED) {
        *value_out = default_value;
        return CUDNN_STATUS_SUCCESS;
    }
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    if (!values || count != 1)
        return CUDNN_STATUS_BAD_PARAM;
    *value_out = *(const int64_t *)values;
    return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t get_optional_boolean(cudnnBackendDescriptor_t owner,
                                          cudnnBackendAttributeName_t name,
                                          bool default_value,
                                          bool *value_out)
{
    const void *values = NULL;
    int64_t count = 0;
    cudnnStatus_t status = nvk_cudnn_backend_get_attribute_data(
        owner, name, CUDNN_TYPE_BOOLEAN, &values, &count);
    if (status == CUDNN_STATUS_BAD_PARAM ||
        status == CUDNN_STATUS_NOT_SUPPORTED) {
        *value_out = default_value;
        return CUDNN_STATUS_SUCCESS;
    }
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    if (!values || count != 1)
        return CUDNN_STATUS_BAD_PARAM;
    *value_out = *(const bool *)values;
    return CUDNN_STATUS_SUCCESS;
}

static bool checked_tensor_bytes(nvk_cudnn_tensor_view *tensor, size_t width)
{
    uint64_t last_element = 0;
    if (!tensor || tensor->rank <= 0 || tensor->rank > 8)
        return false;
    for (int axis = 0; axis < tensor->rank; ++axis) {
        if (tensor->dimensions[axis] <= 0 || tensor->strides[axis] < 0)
            return false;
        uint64_t extent = (uint64_t)(tensor->dimensions[axis] - 1);
        uint64_t stride = (uint64_t)tensor->strides[axis];
        if (extent && stride > (UINT64_MAX - last_element) / extent)
            return false;
        last_element += extent * stride;
    }
    if (tensor->data_type == CUDNN_DATA_BOOLEAN) {
        if (last_element == UINT64_MAX)
            return false;
        const uint64_t bits = last_element + 1u;
        const uint64_t bytes = bits / 8u + (bits % 8u != 0);
        if (bytes > SIZE_MAX)
            return false;
        tensor->storage_bytes = (size_t)bytes;
    } else {
        if (last_element == UINT64_MAX ||
            last_element + 1u > SIZE_MAX / width)
            return false;
        tensor->storage_bytes = (size_t)(last_element + 1u) * width;
    }
    return true;
}

static bool tensor_has_nonoverlapping_positive_strides(
    const nvk_cudnn_tensor_view *tensor)
{
    if (!tensor || tensor->rank <= 0 || tensor->rank > 8)
        return false;

    int axes[8];
    int axis_count = 0;
    for (int axis = 0; axis < tensor->rank; ++axis) {
        if (tensor->dimensions[axis] <= 0 || tensor->strides[axis] < 0)
            return false;
        if (tensor->dimensions[axis] == 1)
            continue;
        if (tensor->strides[axis] <= 0)
            return false;
        int insert_at = axis_count;
        while (insert_at > 0 &&
               tensor->strides[axes[insert_at - 1]] >
                   tensor->strides[axis]) {
            axes[insert_at] = axes[insert_at - 1];
            --insert_at;
        }
        axes[insert_at] = axis;
        ++axis_count;
    }

    uint64_t span = 1;
    for (int index = 0; index < axis_count; ++index) {
        int axis = axes[index];
        uint64_t stride = (uint64_t)tensor->strides[axis];
        uint64_t extent = (uint64_t)(tensor->dimensions[axis] - 1);
        if (stride < span ||
            (extent && stride > (UINT64_MAX - span) / extent))
            return false;
        span += extent * stride;
    }
    return true;
}

static cudnnStatus_t read_tensor_internal(cudnnBackendDescriptor_t descriptor,
                                          bool index_tensor,
                                          bool allow_smaller_float,
                                          bool allow_packed_boolean,
                                          bool allow_rank_one,
                                          nvk_cudnn_tensor_view *tensor)
{
    struct cudnnBackendDescriptorStruct *entry = NULL;
    cudnnStatus_t status = nvk_cudnn_backend_lookup(
        descriptor, CUDNN_BACKEND_TENSOR_DESCRIPTOR, true, &entry);
    if (status != CUDNN_STATUS_SUCCESS)
        return CUDNN_STATUS_BAD_PARAM;

    const void *values = NULL;
    int64_t count = 0;
    status = get_required_attribute(descriptor, CUDNN_ATTR_TENSOR_UNIQUE_ID,
                                    CUDNN_TYPE_INT64, &values, &count);
    if (status != CUDNN_STATUS_SUCCESS || count != 1)
        return CUDNN_STATUS_BAD_PARAM;
    tensor->uid = *(const int64_t *)values;

    status = get_required_attribute(descriptor, CUDNN_ATTR_TENSOR_DATA_TYPE,
                                    CUDNN_TYPE_DATA_TYPE, &values, &count);
    if (status != CUDNN_STATUS_SUCCESS || count != 1)
        return CUDNN_STATUS_BAD_PARAM;
    tensor->data_type = *(const cudnnDataType_t *)values;
    size_t width = nvk_cudnn_float_storage_bytes(tensor->data_type);
    if (index_tensor)
        width = nvk_cudnn_index_width(tensor->data_type);
    else if (tensor->data_type == CUDNN_DATA_BOOLEAN) {
        if (!allow_packed_boolean)
            return CUDNN_STATUS_NOT_SUPPORTED;
        width = 1;
    }
    else if (!allow_smaller_float && tensor->data_type != CUDNN_DATA_FLOAT)
        return CUDNN_STATUS_NOT_SUPPORTED;
    if (!width)
        return CUDNN_STATUS_NOT_SUPPORTED;

    status = get_optional_boolean(descriptor, CUDNN_ATTR_TENSOR_IS_BY_VALUE,
                                  false, &tensor->is_by_value);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    status = get_required_attribute(descriptor, CUDNN_ATTR_TENSOR_DIMENSIONS,
                                    CUDNN_TYPE_INT64, &values, &count);
    if (status != CUDNN_STATUS_SUCCESS ||
        count < (tensor->is_by_value || allow_rank_one ? 1 : 2) || count > 5)
        return CUDNN_STATUS_NOT_SUPPORTED;
    tensor->rank = (int)count;
    memcpy(tensor->dimensions, values, (size_t)count * sizeof(int64_t));

    status = get_required_attribute(descriptor, CUDNN_ATTR_TENSOR_STRIDES,
                                    CUDNN_TYPE_INT64, &values, &count);
    if (status != CUDNN_STATUS_SUCCESS || count != tensor->rank)
        return CUDNN_STATUS_BAD_PARAM;
    memcpy(tensor->strides, values, (size_t)count * sizeof(int64_t));
    status = apply_shape_override(tensor);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;

    int64_t byte_alignment = 1;
    status = get_optional_int64(descriptor, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT,
                                1, &byte_alignment);
    if (status != CUDNN_STATUS_SUCCESS || byte_alignment <= 0 ||
        (uint64_t)byte_alignment > SIZE_MAX ||
        ((uint64_t)byte_alignment & ((uint64_t)byte_alignment - 1u)) != 0)
        return CUDNN_STATUS_BAD_PARAM;
    tensor->byte_alignment = (size_t)byte_alignment < width ? width : (size_t)byte_alignment;

    int64_t vector_count = 1;
    status = get_optional_int64(descriptor, CUDNN_ATTR_TENSOR_VECTOR_COUNT,
                                1, &vector_count);
    if (status != CUDNN_STATUS_SUCCESS || vector_count != 1)
        return CUDNN_STATUS_NOT_SUPPORTED;

    status = get_optional_boolean(descriptor, CUDNN_ATTR_TENSOR_IS_VIRTUAL,
                                  false, &tensor->is_virtual);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    if (tensor->is_by_value) {
        if (tensor->is_virtual)
            return CUDNN_STATUS_BAD_PARAM;
        for (int i = 0; i < tensor->rank; ++i)
            if (tensor->dimensions[i] != 1)
                return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    }
    tensor->present = true;
    return checked_tensor_bytes(tensor, width) ? CUDNN_STATUS_SUCCESS
                                        : CUDNN_STATUS_BAD_PARAM;
}

static cudnnStatus_t read_tensor(cudnnBackendDescriptor_t descriptor,
                                 bool index_tensor, bool allow_smaller_float,
                                 nvk_cudnn_tensor_view *tensor)
{
    return read_tensor_internal(descriptor, index_tensor, allow_smaller_float,
                                false, false, tensor);
}

static bool tensor_metadata_equal(const nvk_cudnn_tensor_view *left,
                                  const nvk_cudnn_tensor_view *right)
{
    return left->uid == right->uid && left->rank == right->rank &&
           left->data_type == right->data_type &&
           left->byte_alignment == right->byte_alignment &&
           left->is_virtual == right->is_virtual &&
           left->is_by_value == right->is_by_value &&
           memcmp(left->dimensions, right->dimensions,
                  (size_t)left->rank * sizeof(int64_t)) == 0 &&
           memcmp(left->strides, right->strides,
                  (size_t)left->rank * sizeof(int64_t)) == 0;
}

static cudnnStatus_t intern_tensor(nvk_graph_tensor *tensors,
                                   size_t *tensor_count,
                                   const nvk_cudnn_tensor_view *candidate,
                                   int *index_out)
{
    for (size_t index = 0; index < *tensor_count; ++index) {
        if (tensors[index].view.uid != candidate->uid)
            continue;
        if (!tensor_metadata_equal(&tensors[index].view, candidate))
            return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
        *index_out = (int)index;
        return CUDNN_STATUS_SUCCESS;
    }
    if (*tensor_count >= NVK_GRAPH_MAX_TENSORS)
        return CUDNN_STATUS_NOT_SUPPORTED;
    size_t index = (*tensor_count)++;
    tensors[index].view = *candidate;
    tensors[index].producer = -1;
    *index_out = (int)index;
    return CUDNN_STATUS_SUCCESS;
}

bool nvk_cudnn_convolution_filter_format(const nvk_cudnn_tensor_view *tensor,
                                        cudnnTensorFormat_t *format)
{
    if (!tensor || (tensor->rank != 4 && tensor->rank != 5))
        return false;
    const cudnnTensorFormat_t formats[] = {CUDNN_TENSOR_NCHW, CUDNN_TENSOR_NHWC};
    for (size_t layout = 0; layout < sizeof(formats) / sizeof(formats[0]); ++layout) {
        const bool channels_last = formats[layout] == CUDNN_TENSOR_NHWC;
        int64_t expected = 1;
        int index = 0;
        for (; index < tensor->rank; ++index) {
            int axis = tensor->rank - 1 - index;
            if (channels_last)
                axis = index == 0 ? 1 : index == tensor->rank - 1 ? 0 : axis + 1;
            const int64_t dimension = tensor->dimensions[axis];
            if (dimension <= 0 || dimension > INT64_MAX / expected ||
                (dimension > 1 && tensor->strides[axis] != expected))
                break;
            expected *= dimension;
        }
        if (index == tensor->rank) {
            if (format)
                *format = formats[layout];
            return true;
        }
    }
    return false;
}

static cudnnStatus_t read_convolution(cudnnBackendDescriptor_t descriptor,
                                      nvk_cudnn_convolution_view *convolution)
{
    struct cudnnBackendDescriptorStruct *entry = NULL;
    cudnnStatus_t status = nvk_cudnn_backend_lookup(
        descriptor, CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR, true, &entry);
    if (status != CUDNN_STATUS_SUCCESS)
        return CUDNN_STATUS_BAD_PARAM;

    const void *values = NULL;
    int64_t count = 0;
    status = get_required_attribute(
        descriptor, CUDNN_ATTR_CONVOLUTION_COMP_TYPE,
        CUDNN_TYPE_DATA_TYPE, &values, &count);
    if (status != CUDNN_STATUS_SUCCESS || count != 1)
        return CUDNN_STATUS_BAD_PARAM;
    convolution->compute_type = *(const cudnnDataType_t *)values;
    if (convolution->compute_type != CUDNN_DATA_FLOAT)
        return CUDNN_STATUS_NOT_SUPPORTED;

    status = get_required_attribute(
        descriptor, CUDNN_ATTR_CONVOLUTION_CONV_MODE,
        CUDNN_TYPE_CONVOLUTION_MODE, &values, &count);
    if (status != CUDNN_STATUS_SUCCESS || count != 1)
        return CUDNN_STATUS_BAD_PARAM;
    convolution->mode = *(const cudnnConvolutionMode_t *)values;
    if (convolution->mode != CUDNN_CONVOLUTION &&
        convolution->mode != CUDNN_CROSS_CORRELATION)
        return CUDNN_STATUS_NOT_SUPPORTED;

    status = get_required_attribute(
        descriptor, CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS,
        CUDNN_TYPE_INT64, &values, &count);
    if (status != CUDNN_STATUS_SUCCESS || count != 1)
        return CUDNN_STATUS_BAD_PARAM;
    const int64_t spatial_rank = *(const int64_t *)values;
    if (spatial_rank != 2 && spatial_rank != 3)
        return CUDNN_STATUS_NOT_SUPPORTED;
    convolution->spatial_dimensions = (int)spatial_rank;
    convolution->group_count = 1;

    const cudnnBackendAttributeName_t array_names[] = {
        CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS,
        CUDNN_ATTR_CONVOLUTION_POST_PADDINGS,
        CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES,
        CUDNN_ATTR_CONVOLUTION_DILATIONS,
    };
    int64_t *array_destinations[] = {
        convolution->pre_padding,
        convolution->post_padding,
        convolution->stride,
        convolution->dilation,
    };
    for (size_t index = 0; index < 4; ++index) {
        status = get_required_attribute(descriptor, array_names[index],
                                        CUDNN_TYPE_INT64, &values, &count);
        if (status != CUDNN_STATUS_SUCCESS || count != spatial_rank)
            return CUDNN_STATUS_BAD_PARAM;
        memcpy(array_destinations[index], values, (size_t)spatial_rank * sizeof(int64_t));
    }
    for (int axis = 0; axis < spatial_rank; ++axis) {
        if (convolution->pre_padding[axis] < 0 ||
            convolution->post_padding[axis] < 0 ||
            convolution->stride[axis] <= 0 ||
            convolution->dilation[axis] <= 0)
            return CUDNN_STATUS_BAD_PARAM;
    }
    (void)entry;
    return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t read_matmul(cudnnBackendDescriptor_t descriptor,
                                 nvk_cudnn_matmul_view *matmul)
{
    struct cudnnBackendDescriptorStruct *entry = NULL;
    cudnnStatus_t status = nvk_cudnn_backend_lookup(
        descriptor, CUDNN_BACKEND_MATMUL_DESCRIPTOR, true, &entry);
    if (status != CUDNN_STATUS_SUCCESS)
        return CUDNN_STATUS_BAD_PARAM;

    const void *values = NULL;
    int64_t count = 0;
    status = get_required_attribute(descriptor, CUDNN_ATTR_MATMUL_COMP_TYPE,
                                    CUDNN_TYPE_DATA_TYPE, &values, &count);
    if (status != CUDNN_STATUS_SUCCESS || count != 1)
        return CUDNN_STATUS_BAD_PARAM;
    matmul->compute_type = *(const cudnnDataType_t *)values;
    if (matmul->compute_type != CUDNN_DATA_FLOAT)
        return CUDNN_STATUS_NOT_SUPPORTED;

    status = nvk_cudnn_backend_get_attribute_data(
        descriptor, CUDNN_ATTR_MATMUL_PADDING_VALUE, CUDNN_TYPE_DOUBLE,
        &values, &count);
    if (status == CUDNN_STATUS_BAD_PARAM ||
        status == CUDNN_STATUS_NOT_SUPPORTED)
        return CUDNN_STATUS_SUCCESS;
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    if (!values || count != 1)
        return CUDNN_STATUS_BAD_PARAM;
    double padding_value = *(const double *)values;
    if (!isfinite(padding_value))
        return CUDNN_STATUS_BAD_PARAM;
    if (padding_value != 0.0)
        return CUDNN_STATUS_NOT_SUPPORTED;

    (void)entry;
    return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t read_operation_alpha_beta(
    cudnnBackendDescriptor_t descriptor,
    cudnnBackendAttributeName_t alpha_name,
    cudnnBackendAttributeName_t beta_name,
    nvk_cudnn_graph_node_view *node)
{
    cudnnStatus_t status = get_scalar_float(descriptor, alpha_name,
                                            &node->alpha);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    return get_scalar_float(descriptor, beta_name, &node->beta);
}

static cudnnStatus_t read_resample_axis_values(cudnnBackendDescriptor_t descriptor,
                                               cudnnBackendAttributeName_t attr,
                                               int rank, int32_t *output)
{
    const void *values = NULL;
    int64_t count = 0;
    cudnnStatus_t status = get_required_attribute(
        descriptor, attr, CUDNN_TYPE_FRACTION, &values, &count);
    bool fractional = status == CUDNN_STATUS_SUCCESS;
    if (!fractional)
        status = get_required_attribute(descriptor, attr, CUDNN_TYPE_INT64, &values, &count);
    if (status != CUDNN_STATUS_SUCCESS || count != rank)
        return CUDNN_STATUS_BAD_PARAM;
    for (int i = 0; i < rank; ++i) {
        int64_t value;
        if (fractional) {
            const cudnnFraction_t *fractions = values;
            int64_t numerator = fractions[i].numerator;
            int64_t denominator = fractions[i].denominator;
            if (denominator <= 0 || numerator % denominator != 0)
                return CUDNN_STATUS_NOT_SUPPORTED;
            value = numerator / denominator;
        } else {
            value = ((const int64_t *)values)[i];
        }
        if (value < INT32_MIN || value > INT32_MAX)
            return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
        output[i] = (int32_t)value;
    }
    return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t read_resample_option(cudnnBackendDescriptor_t descriptor,
                                          cudnnBackendAttributeName_t attr,
                                          cudnnBackendAttributeType_t type,
                                          void *out, size_t bytes)
{
    const void *values = NULL;
    int64_t count = 0;
    cudnnStatus_t status = get_required_attribute(descriptor, attr, type, &values, &count);
    if (status == CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED)
        return CUDNN_STATUS_SUCCESS;
    if (status != CUDNN_STATUS_SUCCESS || count != 1)
        return CUDNN_STATUS_BAD_PARAM;
    memcpy(out, values, bytes);
    return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t read_resample(cudnnBackendDescriptor_t descriptor,
                                   nvk_cudnn_graph_node_view *node,
                                   CUcontext context)
{
    struct cudnnBackendDescriptorStruct *entry = NULL;
    cudnnStatus_t status = nvk_cudnn_backend_lookup(
        descriptor, CUDNN_BACKEND_RESAMPLE_DESCRIPTOR, true, &entry);
    if (status != CUDNN_STATUS_SUCCESS || entry->context != context)
        return CUDNN_STATUS_BAD_PARAM;
    int64_t spatial_rank = 0;
    status = get_optional_int64(descriptor, CUDNN_ATTR_RESAMPLE_SPATIAL_DIMS, 0, &spatial_rank);
    if (status != CUDNN_STATUS_SUCCESS || (spatial_rank != 2 && spatial_rank != 3))
        return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    node->resample.spatial_rank = (int)spatial_rank;
    node->resample.window[0] = 1;
    node->resample.stride[0] = 1;
    cudnnResampleMode_t mode = CUDNN_RESAMPLE_NEAREST;
    cudnnPaddingMode_t padding = CUDNN_ZERO_PAD;
    cudnnDataType_t compute = CUDNN_DATA_FLOAT;
    cudnnNanPropagation_t nan = CUDNN_NOT_PROPAGATE_NAN;
    if ((status = read_resample_option(descriptor, CUDNN_ATTR_RESAMPLE_MODE,
                                      CUDNN_TYPE_RESAMPLE_MODE, &mode, sizeof(mode))) != CUDNN_STATUS_SUCCESS ||
        (status = read_resample_option(descriptor, CUDNN_ATTR_RESAMPLE_PADDING_MODE,
                                      CUDNN_TYPE_PADDING_MODE, &padding, sizeof(padding))) != CUDNN_STATUS_SUCCESS ||
        (status = read_resample_option(descriptor, CUDNN_ATTR_RESAMPLE_COMP_TYPE,
                                      CUDNN_TYPE_DATA_TYPE, &compute, sizeof(compute))) != CUDNN_STATUS_SUCCESS ||
        (status = read_resample_option(descriptor, CUDNN_ATTR_RESAMPLE_NAN_PROPAGATION,
                                      CUDNN_TYPE_NAN_PROPOGATION, &nan, sizeof(nan))) != CUDNN_STATUS_SUCCESS)
        return status;
    if (compute != CUDNN_DATA_FLOAT ||
        (nan != CUDNN_PROPAGATE_NAN && nan != CUDNN_NOT_PROPAGATE_NAN))
        return CUDNN_STATUS_NOT_SUPPORTED;
    switch (mode) {
    case CUDNN_RESAMPLE_MAXPOOL:
        node->resample.mode = CUDNN_POOLING_MAX_DETERMINISTIC;
        break;
    case CUDNN_RESAMPLE_AVGPOOL_INCLUDE_PADDING:
        node->resample.mode = CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING;
        break;
    case CUDNN_RESAMPLE_AVGPOOL_EXCLUDE_PADDING:
        node->resample.mode = CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING;
        break;
    default:
        return CUDNN_STATUS_NOT_SUPPORTED;
    }
    if (padding != (mode == CUDNN_RESAMPLE_MAXPOOL ? CUDNN_NEG_INF_PAD : CUDNN_ZERO_PAD))
        return CUDNN_STATUS_NOT_SUPPORTED;
    node->nan_propagation = nan;

    const struct {
        cudnnBackendAttributeName_t attr;
        int32_t *values;
    } axes[] = {
        {CUDNN_ATTR_RESAMPLE_WINDOW_DIMS, node->resample.window},
        {CUDNN_ATTR_RESAMPLE_STRIDES, node->resample.stride},
        {CUDNN_ATTR_RESAMPLE_PRE_PADDINGS, node->resample.pre_padding},
        {CUDNN_ATTR_RESAMPLE_POST_PADDINGS, node->resample.post_padding}};
    for (size_t i = 0; i < sizeof(axes) / sizeof(axes[0]); ++i) {
        status = read_resample_axis_values(descriptor, axes[i].attr, (int)spatial_rank,
                                           axes[i].values + 3 - spatial_rank);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
    }
    uint64_t window_count = 1;
    for (size_t i = 0; i < 3; ++i) {
        if (node->resample.window[i] <= 0 || node->resample.stride[i] <= 0)
            return CUDNN_STATUS_BAD_PARAM;
        if (window_count > (uint64_t)INT64_MAX / (uint32_t)node->resample.window[i])
            return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
        window_count *= (uint32_t)node->resample.window[i];
    }
    return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t read_resample_operation(cudnnBackendDescriptor_t descriptor, bool backward,
                                              nvk_cudnn_graph_node_view *node,
                                              cudnnBackendDescriptor_t *tensors,
                                              CUcontext context)
{
    cudnnBackendDescriptor_t resample = NULL;
    cudnnStatus_t status = get_one_descriptor(descriptor, backward
        ? CUDNN_ATTR_OPERATION_RESAMPLE_BWD_DESC : CUDNN_ATTR_OPERATION_RESAMPLE_FWD_DESC, &resample);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    status = read_resample(resample, node, context);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    node->op_kind = backward ? NVK_CUDNN_GRAPH_RESAMPLE_BACKWARD : NVK_CUDNN_GRAPH_RESAMPLE_FORWARD;
    status = get_optional_float(descriptor, backward ? CUDNN_ATTR_OPERATION_RESAMPLE_BWD_ALPHA
                                                     : CUDNN_ATTR_OPERATION_RESAMPLE_FWD_ALPHA,
                                1.0f, &node->alpha);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    status = get_optional_float(descriptor, backward ? CUDNN_ATTR_OPERATION_RESAMPLE_BWD_BETA
                                                     : CUDNN_ATTR_OPERATION_RESAMPLE_FWD_BETA,
                                0.0f, &node->beta);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    const struct {
        cudnnBackendAttributeName_t attr;
        size_t role;
        bool optional;
    } attributes[] = {
        {backward ? CUDNN_ATTR_OPERATION_RESAMPLE_BWD_IDXDESC : CUDNN_ATTR_OPERATION_RESAMPLE_FWD_IDXDESC,
         NVK_CUDNN_GRAPH_RESAMPLE_INDEX, true},
        {backward ? CUDNN_ATTR_OPERATION_RESAMPLE_BWD_XDESC : CUDNN_ATTR_OPERATION_RESAMPLE_FWD_XDESC,
         0, backward},
        {backward ? CUDNN_ATTR_OPERATION_RESAMPLE_BWD_YDESC : CUDNN_ATTR_OPERATION_RESAMPLE_FWD_YDESC,
         3, backward},
        {CUDNN_ATTR_OPERATION_RESAMPLE_BWD_DYDESC, 1, false},
        {CUDNN_ATTR_OPERATION_RESAMPLE_BWD_DXDESC, 4, false}};
    const size_t count = backward ? sizeof(attributes) / sizeof(attributes[0]) : 3;
    for (size_t i = 0; i < count; ++i) {
        status = get_one_descriptor(descriptor, attributes[i].attr, &tensors[attributes[i].role]);
        if (status == CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED && attributes[i].optional)
            continue;
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
    }
    return CUDNN_STATUS_SUCCESS;
}

static bool valid_resample_tensor(const nvk_cudnn_tensor_view *view, int rank)
{
    if (view->rank != rank || !tensor_has_nonoverlapping_positive_strides(view))
        return false;
    const uint64_t maximum = UINT64_C(0x80000000);
    uint64_t count = 1;
    for (int axis = 0; axis < rank; ++axis) {
        if (view->dimensions[axis] > INT32_MAX || view->strides[axis] > UINT32_MAX ||
            count > maximum / (uint64_t)view->dimensions[axis])
            return false;
        count *= (uint64_t)view->dimensions[axis];
    }
    return true;
}

static cudnnStatus_t validate_resample_node(const nvk_cudnn_graph_node_view *node)
{
    const bool backward = node->op_kind == NVK_CUDNN_GRAPH_RESAMPLE_BACKWARD;
    const nvk_cudnn_tensor_view *input = backward ? &node->dx : &node->x;
    const nvk_cudnn_tensor_view *output = backward ? &node->b : &node->y;
    const nvk_cudnn_tensor_view *destination = backward ? input : output;
    const int spatial_rank = node->resample.spatial_rank;
    const int rank = spatial_rank + 2;
    const size_t shape_bytes = (size_t)rank * sizeof(int64_t);
    if (!valid_resample_tensor(input, rank) || !valid_resample_tensor(output, rank))
        return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    if (input->data_type != output->data_type)
        return CUDNN_STATUS_BAD_PARAM;
    if (input->dimensions[0] != output->dimensions[0] || input->dimensions[1] != output->dimensions[1])
        return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    if (destination->is_virtual && node->beta != 0.0f)
        return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
    for (int i = 0; i < spatial_rank; ++i) {
        const int axis = i + 3 - spatial_rank;
        const int64_t in = input->dimensions[i + 2];
        const int64_t out = output->dimensions[i + 2];
        const int64_t window = node->resample.window[axis];
        const int64_t stride = node->resample.stride[axis];
        const int64_t pre = node->resample.pre_padding[axis];
        const int64_t post = node->resample.post_padding[axis];
        const int64_t numerator = in + pre + post - window;
        if (numerator < 0 || numerator / stride + 1 != out)
            return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
        if (node->resample.mode == CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING &&
            (window <= pre || (out - 1) * stride - pre >= in))
            return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    }

    const bool max = node->resample.mode == CUDNN_POOLING_MAX_DETERMINISTIC;
    const nvk_cudnn_tensor_view *indices = &node->resample_index;
    if (indices->present) {
        const uint64_t window_size =
            (uint64_t)node->resample.window[0] * (uint64_t)node->resample.window[1] *
            (uint64_t)node->resample.window[2];
        if (!max)
            return CUDNN_STATUS_NOT_SUPPORTED;
        if (!valid_resample_tensor(indices, rank) ||
            memcmp(indices->dimensions, output->dimensions, shape_bytes) != 0)
            return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
        const size_t width = nvk_cudnn_index_width(indices->data_type);
        if ((width == 1 && window_size > (uint64_t)INT8_MAX + 1) ||
            (width == 4 && window_size > (uint64_t)INT32_MAX + 1))
            return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    }
    if (backward) {
        if (max && !indices->present && (!node->x.present || !node->y.present))
            return CUDNN_STATUS_BAD_PARAM;
        const nvk_cudnn_tensor_view *provided[] = {&node->x, &node->y};
        const nvk_cudnn_tensor_view *expected[] = {input, output};
        for (size_t i = 0; i < 2; ++i) {
            if (!provided[i]->present)
                continue;
            if (provided[i]->data_type != expected[i]->data_type)
                return CUDNN_STATUS_BAD_PARAM;
            if (!valid_resample_tensor(provided[i], rank) ||
                memcmp(provided[i]->dimensions, expected[i]->dimensions, shape_bytes) != 0)
                return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
        }
    }
    return CUDNN_STATUS_SUCCESS;
}

static bool sdpa_shape(const nvk_cudnn_tensor_view *tensor,
                       int64_t batch, int64_t heads, int64_t tokens, int64_t depth)
{
    return tensor->rank == 4 && tensor->dimensions[0] == batch &&
        tensor->dimensions[1] == heads && tensor->dimensions[2] == tokens &&
        tensor->dimensions[3] == depth;
}

static bool sdpa_broadcast_tensor_layout(const nvk_cudnn_tensor_view *tensor)
{
    if (!tensor || tensor->rank != 4)
        return false;
    nvk_cudnn_tensor_view effective = *tensor;
    for (int d = 0; d < 4; ++d) {
        if (effective.strides[d] < 0)
            return false;
        if (effective.strides[d] == 0)
            effective.dimensions[d] = 1;
    }
    return tensor_has_nonoverlapping_positive_strides(&effective);
}

static bool sdpa_packed_row_major(const nvk_cudnn_tensor_view *tensor)
{
    if (!tensor || tensor->rank != 4)
        return false;
    uint64_t stride = 1;
    for (int axis = 3; axis >= 0; --axis) {
        if (tensor->dimensions[axis] <= 0 || tensor->strides[axis] < 0 ||
            (uint64_t)tensor->strides[axis] != stride ||
            stride > (uint64_t)INT64_MAX / (uint64_t)tensor->dimensions[axis])
            return false;
        stride *= (uint64_t)tensor->dimensions[axis];
    }
    return true;
}

enum { NVK_SDPA_SCORE_MAX_OPS = NVK_SDPA_BAND_SIDES + 1 };

static cudnnStatus_t get_sdpa_score_operations(
    cudnnBackendDescriptor_t graph, CUcontext context,
    const cudnnBackendDescriptor_t **operations, bool *is_add, int64_t *count)
{
    bool dynamic = false;
    cudnnStatus_t status = get_optional_boolean(
        graph, CUDNN_ATTR_OPERATIONGRAPH_IS_DYNAMIC_SHAPE_ENABLED, false, &dynamic);
    if (status != CUDNN_STATUS_SUCCESS || dynamic)
        return CUDNN_STATUS_NOT_SUPPORTED;
    const void *values = NULL;
    status = get_required_attribute(graph, CUDNN_ATTR_OPERATIONGRAPH_OPS,
                                    CUDNN_TYPE_BACKEND_DESCRIPTOR, &values, count);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    if (*count <= 0 || *count > NVK_SDPA_SCORE_MAX_OPS)
        return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
    *operations = values;
    bool has_add = false;
    size_t band_count = 0;
    for (int64_t i = 0; i < *count; ++i) {
        struct cudnnBackendDescriptorStruct *entry = NULL;
        status = nvk_cudnn_backend_lookup((*operations)[i],
            (cudnnBackendDescriptorType_t)-1, true, &entry);
        if (status != CUDNN_STATUS_SUCCESS || entry->context != context)
            return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
        if (entry->type == CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR) {
            if (has_add)
                return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
            cudnnBackendDescriptor_t pointwise = NULL;
            struct cudnnBackendDescriptorStruct *parameters = NULL;
            status = get_one_descriptor((*operations)[i],
                CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR, &pointwise);
            if (status != CUDNN_STATUS_SUCCESS ||
                nvk_cudnn_backend_lookup(pointwise, CUDNN_BACKEND_POINTWISE_DESCRIPTOR,
                                         true, &parameters) != CUDNN_STATUS_SUCCESS ||
                parameters->context != context)
                return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
            const void *mode = NULL;
            int64_t mode_count = 0;
            status = get_required_attribute(pointwise, CUDNN_ATTR_POINTWISE_MODE,
                CUDNN_TYPE_POINTWISE_MODE, &mode, &mode_count);
            if (status != CUDNN_STATUS_SUCCESS || mode_count != 1 || !mode ||
                *(const cudnnPointwiseMode_t *)mode != CUDNN_POINTWISE_ADD)
                return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
            has_add = true;
            is_add[i] = true;
        } else if (entry->type == CUDNN_BACKEND_OPERATION_DIAGONAL_BAND_MASK_DESCRIPTOR) {
            if (++band_count > NVK_SDPA_BAND_SIDES)
                return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
            is_add[i] = false;
        } else {
            return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
        }
    }
    return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t read_sdpa_score_add(
    cudnnBackendDescriptor_t op, CUcontext context,
    cudnnBackendDescriptor_t *tensors, const nvk_cudnn_tensor_view *q,
    const nvk_cudnn_tensor_view *k, nvk_cudnn_tensor_view endpoints[2])
{
    struct cudnnBackendDescriptorStruct *entry = NULL, *parameters = NULL;
    cudnnStatus_t status = nvk_cudnn_backend_lookup(
        op, CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR, true, &entry);
    if (status != CUDNN_STATUS_SUCCESS || entry->context != context)
        return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;

    const cudnnBackendAttributeName_t allowed[] = {
        CUDNN_ATTR_OPERATION_POINTWISE_XDESC,
        CUDNN_ATTR_OPERATION_POINTWISE_BDESC,
        CUDNN_ATTR_OPERATION_POINTWISE_YDESC,
        CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR,
        CUDNN_ATTR_OPERATION_POINTWISE_ALPHA1,
        CUDNN_ATTR_OPERATION_POINTWISE_ALPHA2};
    for (size_t i = 0; i < entry->attribute_count; ++i) {
        bool recognized = false;
        for (size_t j = 0; j < sizeof(allowed) / sizeof(allowed[0]); ++j)
            recognized |= entry->attributes[i].name == allowed[j];
        if (!recognized)
            return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
    }

    cudnnBackendDescriptor_t pointwise = NULL;
    status = get_one_descriptor(op, CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR,
                                &pointwise);
    if (status != CUDNN_STATUS_SUCCESS ||
        nvk_cudnn_backend_lookup(pointwise, CUDNN_BACKEND_POINTWISE_DESCRIPTOR,
                                 true, &parameters) != CUDNN_STATUS_SUCCESS ||
        parameters->context != context)
        return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;

    const void *value = NULL;
    int64_t count = 0;
    status = get_required_attribute(pointwise, CUDNN_ATTR_POINTWISE_MODE,
                                    CUDNN_TYPE_POINTWISE_MODE, &value, &count);
    if (status != CUDNN_STATUS_SUCCESS || count != 1 || !value ||
        *(const cudnnPointwiseMode_t *)value != CUDNN_POINTWISE_ADD)
        return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
    status = get_required_attribute(pointwise, CUDNN_ATTR_POINTWISE_MATH_PREC,
                                    CUDNN_TYPE_DATA_TYPE, &value, &count);
    if (status != CUDNN_STATUS_SUCCESS || count != 1 || !value ||
        *(const cudnnDataType_t *)value != CUDNN_DATA_FLOAT)
        return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
    for (size_t i = 0; i < parameters->attribute_count; ++i) {
        const cudnnBackendAttributeName_t name = parameters->attributes[i].name;
        if (name != CUDNN_ATTR_POINTWISE_MODE && name != CUDNN_ATTR_POINTWISE_MATH_PREC &&
            name != CUDNN_ATTR_POINTWISE_NAN_PROPAGATION)
            return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
        if (name == CUDNN_ATTR_POINTWISE_NAN_PROPAGATION) {
            status = get_required_attribute(pointwise, name, CUDNN_TYPE_NAN_PROPOGATION,
                                            &value, &count);
            if (status != CUDNN_STATUS_SUCCESS || count != 1 || !value ||
                (*(const cudnnNanPropagation_t *)value != CUDNN_PROPAGATE_NAN &&
                 *(const cudnnNanPropagation_t *)value != CUDNN_NOT_PROPAGATE_NAN))
                return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
        }
    }

    float alpha = 0.0f;
    if (get_optional_float(op, CUDNN_ATTR_OPERATION_POINTWISE_ALPHA1, 1.0f, &alpha) !=
            CUDNN_STATUS_SUCCESS || alpha != 1.0f ||
        get_optional_float(op, CUDNN_ATTR_OPERATION_POINTWISE_ALPHA2, 1.0f, &alpha) !=
            CUDNN_STATUS_SUCCESS || alpha != 1.0f)
        return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
    if (tensors[NVK_CUDNN_GRAPH_SDPA_BIAS])
        return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;

    cudnnBackendDescriptor_t operand_descriptors[2] = {0};
    const cudnnBackendAttributeName_t operands[] = {
        CUDNN_ATTR_OPERATION_POINTWISE_XDESC, CUDNN_ATTR_OPERATION_POINTWISE_BDESC};
    nvk_cudnn_tensor_view operand_views[2] = {0};
    for (size_t i = 0; i < 2; ++i) {
        status = get_one_descriptor(op, operands[i], &operand_descriptors[i]);
        if (status != CUDNN_STATUS_SUCCESS ||
            read_tensor(operand_descriptors[i], false, true, &operand_views[i]) != CUDNN_STATUS_SUCCESS)
            return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
    }
    const bool x_is_score = operand_views[0].is_virtual &&
        operand_views[0].data_type == CUDNN_DATA_FLOAT;
    const bool b_is_score = operand_views[1].is_virtual &&
        operand_views[1].data_type == CUDNN_DATA_FLOAT;
    if (x_is_score == b_is_score)
        return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
    const size_t score_operand = x_is_score ? 0 : 1;
    const size_t bias_operand = 1 - score_operand;

    cudnnBackendDescriptor_t output_descriptor = NULL;
    status = get_one_descriptor(op, CUDNN_ATTR_OPERATION_POINTWISE_YDESC, &output_descriptor);
    if (status != CUDNN_STATUS_SUCCESS ||
        read_tensor(output_descriptor, false, false, &endpoints[1]) != CUDNN_STATUS_SUCCESS)
        return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
    endpoints[0] = operand_views[score_operand];
    const int64_t dimensions[] = {q->dimensions[0], q->dimensions[1], q->dimensions[2],
                                  k->dimensions[2]};
    if (!endpoints[0].is_virtual || endpoints[0].data_type != CUDNN_DATA_FLOAT ||
        !endpoints[1].is_virtual || endpoints[1].data_type != CUDNN_DATA_FLOAT ||
        !sdpa_shape(&endpoints[0], dimensions[0], dimensions[1], dimensions[2], dimensions[3]) ||
        !sdpa_shape(&endpoints[1], dimensions[0], dimensions[1], dimensions[2], dimensions[3]) ||
        endpoints[0].uid == endpoints[1].uid)
        return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
    const nvk_cudnn_tensor_view *bias = &operand_views[bias_operand];
    if (bias->is_virtual || bias->is_by_value || bias->rank != 4 ||
        bias->uid == endpoints[0].uid || bias->uid == endpoints[1].uid)
        return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
    tensors[NVK_CUDNN_GRAPH_SDPA_BIAS] = operand_descriptors[bias_operand];
    return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t read_sdpa_band_inputs(cudnnBackendDescriptor_t op, bool left,
                                           cudnnBackendDescriptor_t *tensors)
{
    const cudnnBackendAttributeName_t inputs[] = {
        CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_BDESC,
        left ? CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_LEFT_BOUND_DESC
             : CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_SHIFT_RIGHT_BOUND_DESC,
        CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_SEQ_LEN_QDESC,
        CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_SEQ_LEN_KVDESC};
    for (size_t role = 0; role < sizeof(inputs) / sizeof(inputs[0]); ++role) {
        cudnnStatus_t status = get_one_descriptor(op, inputs[role], &tensors[role]);
        if (status == CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED && role != 0)
            continue;
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
    }
    return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t read_sdpa_score_subgraph(cudnnBackendDescriptor_t sdpa,
                                             cudnnBackendDescriptor_t graph,
                                             CUcontext context, cudnnBackendDescriptor_t *tensors,
                                             bool backward)
{
    struct cudnnBackendDescriptorStruct *entry = NULL;
    cudnnStatus_t status = nvk_cudnn_backend_lookup(
        graph, CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR, true, &entry);
    if (status != CUDNN_STATUS_SUCCESS || entry->context != context)
        return CUDNN_STATUS_BAD_PARAM;
    if (entry->implementation_data)
        return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;

    const cudnnBackendDescriptor_t *ops = NULL;
    bool is_add[NVK_SDPA_SCORE_MAX_OPS] = {0};
    int64_t count = 0;
    status = get_sdpa_score_operations(graph, context, &ops, is_add, &count);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;

    int64_t input_uid = 0, output_uid = 0;
    status = get_scalar_int64(sdpa, backward ? CUDNN_ATTR_OPERATION_SDPA_BWD_SUBGRAPH_INPUT_UID
                                              : CUDNN_ATTR_OPERATION_SDPA_FWD_SUBGRAPH_INPUT_UID,
                              &input_uid);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    status = get_scalar_int64(sdpa, backward ? CUDNN_ATTR_OPERATION_SDPA_BWD_SUBGRAPH_OUTPUT_UID
                                              : CUDNN_ATTR_OPERATION_SDPA_FWD_SUBGRAPH_OUTPUT_UID,
                              &output_uid);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    if (input_uid == output_uid)
        return CUDNN_STATUS_BAD_PARAM;

    nvk_cudnn_tensor_view q = {0}, k = {0};
    status = read_tensor(tensors[0], false, true, &q);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    status = read_tensor(tensors[1], false, true, &k);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;

    nvk_cudnn_tensor_view band_endpoints[NVK_SDPA_SCORE_MAX_OPS][2] = {0};
    nvk_cudnn_tensor_view add_endpoints[2] = {0};
    bool band_used[NVK_SDPA_SCORE_MAX_OPS] = {0};
    bool has_add = false;
    for (int64_t i = 0; i < count; ++i) {
        if (is_add[i]) {
            if (has_add)
                return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
            status = read_sdpa_score_add(ops[i], context, tensors, &q, &k, add_endpoints);
            if (status != CUDNN_STATUS_SUCCESS)
                return status;
            has_add = true;
            continue;
        }
        int64_t comparison_count = 0;
        const void *values = NULL;
        status = get_required_attribute(ops[i], CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_COMPARISON_MODE,
                                        CUDNN_TYPE_POINTWISE_MODE, &values, &comparison_count);
        if (status != CUDNN_STATUS_SUCCESS || comparison_count != 1 || !values)
            return status == CUDNN_STATUS_SUCCESS ? CUDNN_STATUS_BAD_PARAM : status;
        const cudnnPointwiseMode_t mode = *(const cudnnPointwiseMode_t *)values;
        if (mode != CUDNN_POINTWISE_CMP_GT && mode != CUDNN_POINTWISE_CMP_GE)
            return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
        const bool left = mode == CUDNN_POINTWISE_CMP_GT;
        const size_t first = left ? NVK_CUDNN_GRAPH_SDPA_LEFT_FILL : NVK_CUDNN_GRAPH_SDPA_RIGHT_FILL;
        if (tensors[first])
            return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
        status = read_sdpa_band_inputs(ops[i], left, &tensors[first]);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;

        const cudnnBackendAttributeName_t edges[] = {
            CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_XDESC, CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_YDESC};
        for (size_t j = 0; j < sizeof(edges) / sizeof(edges[0]); ++j) {
            cudnnBackendDescriptor_t tensor = NULL;
            status = get_one_descriptor(ops[i], edges[j], &tensor);
            if (status != CUDNN_STATUS_SUCCESS)
                return status;
            nvk_cudnn_tensor_view *view = &band_endpoints[i][j];
            status = read_tensor(tensor, false, false, view);
            if (status != CUDNN_STATUS_SUCCESS)
                return status;
            if (!view->is_virtual || view->data_type != CUDNN_DATA_FLOAT ||
                !sdpa_shape(view, q.dimensions[0], q.dimensions[1], q.dimensions[2], k.dimensions[2]))
                return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
        }
        if (band_endpoints[i][0].uid == band_endpoints[i][1].uid)
            return CUDNN_STATUS_BAD_PARAM;
    }

    if (has_add && add_endpoints[0].uid != input_uid)
        return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;

    /* ADD is the score bias stage. Walk UID edges from it into the optional
       band-mask chain; operation descriptor arrays may be in any order. */
    int64_t next_uid = has_add ? add_endpoints[1].uid : input_uid;
    const nvk_cudnn_tensor_view *previous = has_add ? &add_endpoints[1] : NULL;
    for (size_t step = 0; step < NVK_SDPA_BAND_SIDES; ++step) {
        size_t match = NVK_SDPA_SCORE_MAX_OPS;
        for (int64_t i = 0; i < count; ++i) {
            if (is_add[i] || band_used[i] || band_endpoints[i][0].uid != next_uid)
                continue;
            if (match != NVK_SDPA_SCORE_MAX_OPS)
                return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
            match = (size_t)i;
        }
        if (match == NVK_SDPA_SCORE_MAX_OPS)
            break;
        if (previous && !tensor_metadata_equal(previous, &band_endpoints[match][0]))
            return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
        band_used[match] = true;
        next_uid = band_endpoints[match][1].uid;
        if (next_uid == input_uid || (has_add && next_uid == add_endpoints[1].uid))
            return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
        previous = &band_endpoints[match][1];
    }
    for (int64_t i = 0; i < count; ++i)
        if (!is_add[i] && !band_used[i])
            return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
    if (next_uid != output_uid)
        return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
    if (has_add) {
        nvk_cudnn_tensor_view bias = {0};
        status = read_tensor(tensors[NVK_CUDNN_GRAPH_SDPA_BIAS], false, true, &bias);
        if (status != CUDNN_STATUS_SUCCESS || bias.uid == input_uid || bias.uid == output_uid)
            return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
        for (int64_t i = 0; i < count; ++i) {
            if (is_add[i])
                continue;
            if (bias.uid == band_endpoints[i][0].uid || bias.uid == band_endpoints[i][1].uid)
                return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
        }
    }
    return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t read_sdpa_softmax(
    cudnnBackendDescriptor_t softmax, CUcontext context,
    cudnnBackendDescriptor_t *tensors, bool *stats_log2)
{
    struct cudnnBackendDescriptorStruct *entry = NULL;
    cudnnStatus_t status = nvk_cudnn_backend_lookup(
        softmax, CUDNN_BACKEND_OPERATION_SOFTMAX_DESCRIPTOR, true, &entry);
    if (status != CUDNN_STATUS_SUCCESS || entry->context != context)
        return CUDNN_STATUS_BAD_PARAM;

    nvk_cudnn_tensor_view query = {0}, key = {0};
    status = read_tensor(tensors[0], false, true, &query);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    status = read_tensor(tensors[1], false, true, &key);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;

    /* X and Y of the embedded softmax denote the private score and
     * probability tensors, while its statistics belong to the outer graph. */
    const cudnnBackendAttributeName_t internal[] = {
        CUDNN_ATTR_OPERATION_SOFTMAX_XDESC, CUDNN_ATTR_OPERATION_SOFTMAX_YDESC};
    for (size_t i = 0; i < sizeof(internal) / sizeof(internal[0]); ++i) {
        cudnnBackendDescriptor_t descriptor = NULL;
        status = get_one_descriptor(softmax, internal[i], &descriptor);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        nvk_cudnn_tensor_view view = {0};
        status = read_tensor(descriptor, false, true, &view);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        if (!view.is_virtual ||
            !sdpa_shape(&view, query.dimensions[0], query.dimensions[1],
                        query.dimensions[2], key.dimensions[2]))
            return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    }
    const cudnnBackendAttributeName_t outputs[] = {
        CUDNN_ATTR_OPERATION_SOFTMAX_STATS_DESC, CUDNN_ATTR_OPERATION_SOFTMAX_MAX_DESC,
        CUDNN_ATTR_OPERATION_SOFTMAX_SUM_EXP_DESC};
    for (size_t i = 0; i < sizeof(outputs) / sizeof(outputs[0]); ++i) {
        status = get_one_descriptor(softmax, outputs[i], &tensors[NVK_CUDNN_GRAPH_SDPA_STATS + i]);
        if (status != CUDNN_STATUS_SUCCESS && status != CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED)
            return status;
    }
    status = get_one_descriptor(softmax, CUDNN_ATTR_OPERATION_SOFTMAX_SINK_DESC,
                                &tensors[NVK_CUDNN_GRAPH_SDPA_SINK]);
    if (status != CUDNN_STATUS_SUCCESS && status != CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED)
        return status;
    return get_optional_boolean(softmax, CUDNN_ATTR_OPERATION_SOFTMAX_STATS_LOG2,
                                false, stats_log2);
}

static bool pointwise_mode_is_comparison(cudnnPointwiseMode_t mode)
{
    return mode == CUDNN_POINTWISE_CMP_EQ || mode == CUDNN_POINTWISE_CMP_NEQ ||
           mode == CUDNN_POINTWISE_CMP_GT || mode == CUDNN_POINTWISE_CMP_GE ||
           mode == CUDNN_POINTWISE_CMP_LT || mode == CUDNN_POINTWISE_CMP_LE;
}

static bool pointwise_mode_is_float_binary(cudnnPointwiseMode_t mode)
{
    return mode == CUDNN_POINTWISE_ADD || mode == CUDNN_POINTWISE_MUL ||
           mode == CUDNN_POINTWISE_SUB || mode == CUDNN_POINTWISE_DIV ||
           mode == CUDNN_POINTWISE_MIN || mode == CUDNN_POINTWISE_MAX ||
           mode == CUDNN_POINTWISE_BINARY_SELECT;
}

static cudnnStatus_t read_operation(cudnnBackendDescriptor_t descriptor,
                                    cudnnBackendDescriptorType_t type,
                                    nvk_graph_node *node,
                                    nvk_graph_tensor *tensors,
                                    size_t *tensor_count,
                                    CUcontext graph_context)
{
    struct cudnnBackendDescriptorStruct *entry = NULL;
    cudnnStatus_t status = nvk_cudnn_backend_lookup(descriptor, type, true,
                                                     &entry);
    if (status != CUDNN_STATUS_SUCCESS || entry->context != graph_context)
        return CUDNN_STATUS_BAD_PARAM;

    cudnnBackendDescriptor_t tensor_descriptors[NVK_CUDNN_GRAPH_TENSOR_ROLES] = {0};
    cudnnBackendDescriptor_t convolution_descriptor = NULL;
    cudnnBackendDescriptor_t matmul_descriptor = NULL;
    cudnnBackendDescriptor_t pointwise_descriptor = NULL;
    cudnnBackendAttributeName_t alpha_name = CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA;
    cudnnBackendAttributeName_t beta_name = CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA;

    switch (type) {
    case CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR:
        node->view.op_kind = NVK_CUDNN_GRAPH_CONVOLUTION_FORWARD;
        status = read_operation_alpha_beta(
            descriptor, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA,
            CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA, &node->view);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        if ((status = get_one_descriptor(
                 descriptor, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC,
                 &convolution_descriptor)) != CUDNN_STATUS_SUCCESS ||
            (status = get_one_descriptor(
                 descriptor, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X,
                 &tensor_descriptors[0])) != CUDNN_STATUS_SUCCESS ||
            (status = get_one_descriptor(
                 descriptor, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W,
                 &tensor_descriptors[2])) != CUDNN_STATUS_SUCCESS ||
            (status = get_one_descriptor(
                 descriptor, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y,
                 &tensor_descriptors[3])) != CUDNN_STATUS_SUCCESS)
            return status;
        break;
    case CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR:
        node->view.op_kind = NVK_CUDNN_GRAPH_CONVOLUTION_BACKWARD_DATA;
        alpha_name = CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_ALPHA;
        beta_name = CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_BETA;
        status = read_operation_alpha_beta(descriptor, alpha_name, beta_name,
                                           &node->view);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        if ((status = get_one_descriptor(
                 descriptor, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_CONV_DESC,
                 &convolution_descriptor)) != CUDNN_STATUS_SUCCESS ||
            (status = get_one_descriptor(
                 descriptor, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_W,
                 &tensor_descriptors[2])) != CUDNN_STATUS_SUCCESS ||
            (status = get_one_descriptor(
                 descriptor, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DX,
                 &tensor_descriptors[4])) != CUDNN_STATUS_SUCCESS ||
            (status = get_one_descriptor(
                 descriptor, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DY,
                 &tensor_descriptors[1])) != CUDNN_STATUS_SUCCESS)
            return status;
        break;
    case CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR:
        node->view.op_kind = NVK_CUDNN_GRAPH_CONVOLUTION_BACKWARD_FILTER;
        alpha_name = CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_ALPHA;
        beta_name = CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_BETA;
        status = read_operation_alpha_beta(descriptor, alpha_name, beta_name,
                                           &node->view);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        if ((status = get_one_descriptor(
                 descriptor, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_CONV_DESC,
                 &convolution_descriptor)) != CUDNN_STATUS_SUCCESS ||
            (status = get_one_descriptor(
                 descriptor, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_X,
                 &tensor_descriptors[0])) != CUDNN_STATUS_SUCCESS ||
            (status = get_one_descriptor(
                 descriptor, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DY,
                 &tensor_descriptors[1])) != CUDNN_STATUS_SUCCESS ||
            (status = get_one_descriptor(
                 descriptor, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DW,
                 &tensor_descriptors[5])) != CUDNN_STATUS_SUCCESS)
            return status;
        break;
    case CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR:
        node->view.op_kind = NVK_CUDNN_GRAPH_POINTWISE;
        if ((status = get_one_descriptor(
                 descriptor, CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR,
                 &pointwise_descriptor)) != CUDNN_STATUS_SUCCESS ||
            (status = get_one_descriptor(
                 descriptor, CUDNN_ATTR_OPERATION_POINTWISE_XDESC,
                 &tensor_descriptors[0])) != CUDNN_STATUS_SUCCESS ||
            (status = get_one_descriptor(
                 descriptor, CUDNN_ATTR_OPERATION_POINTWISE_YDESC,
                 &tensor_descriptors[3])) != CUDNN_STATUS_SUCCESS)
            return status;
        {
            const void *values = NULL;
            int64_t count = 0;
            status = nvk_cudnn_backend_get_attribute_data(
                pointwise_descriptor, CUDNN_ATTR_POINTWISE_MODE,
                CUDNN_TYPE_POINTWISE_MODE, &values, &count);
            if (status != CUDNN_STATUS_SUCCESS || !values || count != 1)
                return CUDNN_STATUS_BAD_PARAM;
            node->view.pointwise_mode = *(const cudnnPointwiseMode_t *)values;
            if (node->view.pointwise_mode != CUDNN_POINTWISE_ADD &&
                node->view.pointwise_mode != CUDNN_POINTWISE_MUL &&
                node->view.pointwise_mode != CUDNN_POINTWISE_RELU_FWD &&
                node->view.pointwise_mode != CUDNN_POINTWISE_SUB &&
                node->view.pointwise_mode != CUDNN_POINTWISE_DIV &&
                node->view.pointwise_mode != CUDNN_POINTWISE_EXP &&
                node->view.pointwise_mode != CUDNN_POINTWISE_LOG &&
                node->view.pointwise_mode != CUDNN_POINTWISE_ABS &&
                node->view.pointwise_mode != CUDNN_POINTWISE_NEG &&
                node->view.pointwise_mode != CUDNN_POINTWISE_IDENTITY &&
                node->view.pointwise_mode != CUDNN_POINTWISE_SQRT &&
                node->view.pointwise_mode != CUDNN_POINTWISE_RSQRT &&
                node->view.pointwise_mode != CUDNN_POINTWISE_RECIPROCAL &&
                node->view.pointwise_mode != CUDNN_POINTWISE_MIN &&
                node->view.pointwise_mode != CUDNN_POINTWISE_MAX &&
                node->view.pointwise_mode != CUDNN_POINTWISE_TANH_FWD &&
                node->view.pointwise_mode != CUDNN_POINTWISE_SIGMOID_FWD &&
                node->view.pointwise_mode != CUDNN_POINTWISE_ELU_FWD &&
                node->view.pointwise_mode != CUDNN_POINTWISE_SWISH_FWD &&
                !pointwise_mode_is_comparison(node->view.pointwise_mode) &&
                node->view.pointwise_mode != CUDNN_POINTWISE_GEN_INDEX &&
                node->view.pointwise_mode != CUDNN_POINTWISE_BINARY_SELECT)
                return CUDNN_STATUS_NOT_SUPPORTED;
            status = nvk_cudnn_backend_get_attribute_data(
                pointwise_descriptor, CUDNN_ATTR_POINTWISE_MATH_PREC,
                CUDNN_TYPE_DATA_TYPE, &values, &count);
            if (status != CUDNN_STATUS_SUCCESS || !values || count != 1)
                return CUDNN_STATUS_NOT_SUPPORTED;
            const cudnnDataType_t pointwise_compute_type =
                *(const cudnnDataType_t *)values;
            if (node->view.pointwise_mode == CUDNN_POINTWISE_GEN_INDEX) {
                if (pointwise_compute_type != CUDNN_DATA_FLOAT &&
                    pointwise_compute_type != CUDNN_DATA_INT32)
                    return CUDNN_STATUS_NOT_SUPPORTED;
                int64_t axis = 0;
                status = get_scalar_int64(pointwise_descriptor,
                                          CUDNN_ATTR_POINTWISE_AXIS, &axis);
                if (status != CUDNN_STATUS_SUCCESS || axis < INT32_MIN ||
                    axis > INT32_MAX)
                    return CUDNN_STATUS_BAD_PARAM;
                node->view.pointwise_axis = (int32_t)axis;
            } else if (pointwise_mode_is_comparison(node->view.pointwise_mode)) {
                if (pointwise_compute_type != CUDNN_DATA_BOOLEAN &&
                    pointwise_compute_type != CUDNN_DATA_INT32)
                    return CUDNN_STATUS_NOT_SUPPORTED;
            } else if (pointwise_compute_type != CUDNN_DATA_FLOAT) {
                return CUDNN_STATUS_NOT_SUPPORTED;
            }
            status = nvk_cudnn_backend_get_attribute_data(
                pointwise_descriptor, CUDNN_ATTR_POINTWISE_NAN_PROPAGATION,
                CUDNN_TYPE_NAN_PROPOGATION, &values, &count);
            if (status == CUDNN_STATUS_BAD_PARAM ||
                status == CUDNN_STATUS_NOT_SUPPORTED) {
                node->view.nan_propagation = CUDNN_NOT_PROPAGATE_NAN;
            } else if (status != CUDNN_STATUS_SUCCESS || !values || count != 1) {
                return status == CUDNN_STATUS_SUCCESS
                           ? CUDNN_STATUS_BAD_PARAM
                           : status;
            } else {
                node->view.nan_propagation =
                    *(const cudnnNanPropagation_t *)values;
            }
            status = get_optional_clip(pointwise_descriptor,
                                       CUDNN_ATTR_POINTWISE_RELU_LOWER_CLIP,
                                       0.0f, &node->view.relu_lower);
            if (status != CUDNN_STATUS_SUCCESS)
                return status;
            status = get_optional_clip(pointwise_descriptor,
                                       CUDNN_ATTR_POINTWISE_RELU_UPPER_CLIP,
                                       FLT_MAX, &node->view.relu_upper);
            if (status != CUDNN_STATUS_SUCCESS)
                return status;
            status = get_optional_float(
                pointwise_descriptor,
                CUDNN_ATTR_POINTWISE_RELU_LOWER_CLIP_SLOPE, 0.0f,
                &node->view.relu_lower_slope);
            if (status != CUDNN_STATUS_SUCCESS)
                return status;
            status = get_optional_float(pointwise_descriptor,
                                        CUDNN_ATTR_POINTWISE_ELU_ALPHA,
                                        1.0f, &node->view.elu_alpha);
            if (status != CUDNN_STATUS_SUCCESS)
                return status;
            status = get_optional_float(pointwise_descriptor,
                                        CUDNN_ATTR_POINTWISE_SWISH_BETA,
                                        1.0f, &node->view.swish_beta);
            if (status != CUDNN_STATUS_SUCCESS)
                return status;
            status = get_optional_float(descriptor,
                                        CUDNN_ATTR_OPERATION_POINTWISE_ALPHA1,
                                        1.0f, &node->view.alpha1);
            if (status != CUDNN_STATUS_SUCCESS)
                return status;
            status = get_optional_float(descriptor,
                                        CUDNN_ATTR_OPERATION_POINTWISE_ALPHA2,
                                        1.0f, &node->view.alpha2);
            if (status != CUDNN_STATUS_SUCCESS)
                return status;
            const bool binary = pointwise_mode_is_float_binary(
                                    node->view.pointwise_mode) ||
                                pointwise_mode_is_comparison(
                                    node->view.pointwise_mode);
            const bool has_predicate =
                node->view.pointwise_mode == CUDNN_POINTWISE_BINARY_SELECT;
            if (has_predicate &&
                get_one_descriptor(descriptor,
                                   CUDNN_ATTR_OPERATION_POINTWISE_TDESC,
                                   &tensor_descriptors[NVK_CUDNN_GRAPH_POINTWISE_T]) !=
                    CUDNN_STATUS_SUCCESS)
                return CUDNN_STATUS_BAD_PARAM;
            if (binary &&
                get_one_descriptor(descriptor,
                                   CUDNN_ATTR_OPERATION_POINTWISE_BDESC,
                                   &tensor_descriptors[1]) !=
                    CUDNN_STATUS_SUCCESS)
                return CUDNN_STATUS_BAD_PARAM;
            if (!binary) {
                status = nvk_cudnn_backend_get_attribute_data(
                    descriptor, CUDNN_ATTR_OPERATION_POINTWISE_BDESC,
                    CUDNN_TYPE_BACKEND_DESCRIPTOR, &values, &count);
                if (status == CUDNN_STATUS_SUCCESS)
                    return CUDNN_STATUS_BAD_PARAM;
                if (status != CUDNN_STATUS_BAD_PARAM &&
                    status != CUDNN_STATUS_NOT_SUPPORTED)
                    return status;
            }
            if (!has_predicate) {
                status = nvk_cudnn_backend_get_attribute_data(
                    descriptor, CUDNN_ATTR_OPERATION_POINTWISE_TDESC,
                    CUDNN_TYPE_BACKEND_DESCRIPTOR, &values, &count);
                if (status == CUDNN_STATUS_SUCCESS)
                    return CUDNN_STATUS_BAD_PARAM;
                if (status != CUDNN_STATUS_BAD_PARAM &&
                    status != CUDNN_STATUS_NOT_SUPPORTED)
                    return status;
            }
            if (node->view.relu_upper < node->view.relu_lower ||
                node->view.relu_lower_slope < 0.0f)
                return CUDNN_STATUS_BAD_PARAM;
        }
        break;
    case CUDNN_BACKEND_OPERATION_SDPA_FWD_DESCRIPTOR:
    case CUDNN_BACKEND_OPERATION_SDPA_BWD_DESCRIPTOR: {
        const bool backward = type == CUDNN_BACKEND_OPERATION_SDPA_BWD_DESCRIPTOR;
        node->view.op_kind = backward ? NVK_CUDNN_GRAPH_SDPA_BACKWARD : NVK_CUDNN_GRAPH_SDPA_FORWARD;
        const struct {
            cudnnBackendAttributeName_t forward, backward;
            size_t role;
        } attributes[] = {
            {CUDNN_ATTR_OPERATION_SDPA_FWD_QDESC, CUDNN_ATTR_OPERATION_SDPA_BWD_QDESC, 0},
            {CUDNN_ATTR_OPERATION_SDPA_FWD_KDESC, CUDNN_ATTR_OPERATION_SDPA_BWD_KDESC, 1},
            {CUDNN_ATTR_OPERATION_SDPA_FWD_VDESC, CUDNN_ATTR_OPERATION_SDPA_BWD_VDESC, 2},
            {CUDNN_ATTR_OPERATION_SDPA_FWD_ODESC, CUDNN_ATTR_OPERATION_SDPA_BWD_ODESC, 3},
            {CUDNN_ATTR_OPERATION_SDPA_FWD_STATSDESC, CUDNN_ATTR_OPERATION_SDPA_BWD_STATSDESC, NVK_CUDNN_GRAPH_SDPA_STATS},
            {CUDNN_ATTR_OPERATION_SDPA_FWD_SCALEDESC, CUDNN_ATTR_OPERATION_SDPA_BWD_SCALEDESC, NVK_CUDNN_GRAPH_SDPA_SCALE},
            {CUDNN_ATTR_OPERATION_SDPA_FWD_SEQ_LEN_QDESC, CUDNN_ATTR_OPERATION_SDPA_BWD_SEQ_LEN_QDESC, NVK_CUDNN_GRAPH_SDPA_SEQ_Q},
            {CUDNN_ATTR_OPERATION_SDPA_FWD_SEQ_LEN_KVDESC, CUDNN_ATTR_OPERATION_SDPA_BWD_SEQ_LEN_KVDESC, NVK_CUDNN_GRAPH_SDPA_SEQ_KV},
            {CUDNN_ATTR_OPERATION_SDPA_FWD_DROPOUT_SEED_DESC, CUDNN_ATTR_OPERATION_SDPA_BWD_DROPOUT_SEED_DESC, NVK_CUDNN_GRAPH_SDPA_DROPOUT_SEED},
            {CUDNN_ATTR_OPERATION_SDPA_FWD_DROPOUT_OFFSET_DESC, CUDNN_ATTR_OPERATION_SDPA_BWD_DROPOUT_OFFSET_DESC, NVK_CUDNN_GRAPH_SDPA_DROPOUT_OFFSET}};
        for (size_t i = 0; i < sizeof(attributes) / sizeof(attributes[0]); ++i) {
            const size_t role = attributes[i].role;
            const cudnnBackendAttributeName_t name = backward ? attributes[i].backward : attributes[i].forward;
            status = get_one_descriptor(descriptor, name, &tensor_descriptors[role]);
            if (status == CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED &&
                role >= NVK_CUDNN_GRAPH_SDPA_STATS)
                continue;
            if (status != CUDNN_STATUS_SUCCESS)
                return status;
        }
        status = get_optional_float(descriptor, backward ? CUDNN_ATTR_OPERATION_SDPA_BWD_DROPOUT_PROBABILITY
                                                       : CUDNN_ATTR_OPERATION_SDPA_FWD_DROPOUT_PROBABILITY,
                                    0.0f, &node->view.sdpa_dropout_probability);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        if (backward) {
            const cudnnBackendAttributeName_t gradients[] = {
                CUDNN_ATTR_OPERATION_SDPA_BWD_DQDESC, CUDNN_ATTR_OPERATION_SDPA_BWD_DKDESC,
                CUDNN_ATTR_OPERATION_SDPA_BWD_DVDESC, CUDNN_ATTR_OPERATION_SDPA_BWD_DODDESC};
            for (size_t i = 0; i < sizeof(gradients) / sizeof(gradients[0]); ++i) {
                status = get_one_descriptor(descriptor, gradients[i],
                                            &tensor_descriptors[NVK_CUDNN_GRAPH_SDPA_DQ + i]);
                if (status != CUDNN_STATUS_SUCCESS)
                    return status;
            }
            status = get_one_descriptor(descriptor, CUDNN_ATTR_OPERATION_SDPA_BWD_DBIAS_DESC,
                                        &tensor_descriptors[NVK_CUDNN_GRAPH_SDPA_DBIAS]);
            if (status != CUDNN_STATUS_SUCCESS && status != CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED)
                return status;
            status = get_one_descriptor(descriptor, CUDNN_ATTR_OPERATION_SDPA_BWD_SINK_DESC,
                                        &tensor_descriptors[NVK_CUDNN_GRAPH_SDPA_SINK]);
            if (status != CUDNN_STATUS_SUCCESS && status != CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED)
                return status;
            status = get_one_descriptor(descriptor, CUDNN_ATTR_OPERATION_SDPA_BWD_DSINK_DESC,
                                        &tensor_descriptors[NVK_CUDNN_GRAPH_SDPA_DSINK]);
            if (status != CUDNN_STATUS_SUCCESS && status != CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED)
                return status;
        } else {
            status = get_one_descriptor(descriptor, CUDNN_ATTR_OPERATION_SDPA_FWD_DROPOUT_RNG_DUMP_DESC,
                                        &tensor_descriptors[NVK_CUDNN_GRAPH_SDPA_DROPOUT_DUMP]);
            if (status != CUDNN_STATUS_SUCCESS && status != CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED)
                return status;
            cudnnBackendDescriptor_t softmax = NULL;
            status = get_one_descriptor(descriptor, CUDNN_ATTR_OPERATION_SDPA_FWD_SOFTMAX_DESC, &softmax);
            if (status == CUDNN_STATUS_SUCCESS)
                status = read_sdpa_softmax(softmax, graph_context, tensor_descriptors,
                                           &node->view.sdpa_stats_log2);
            else if (status == CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED)
                status = CUDNN_STATUS_SUCCESS;
            if (status != CUDNN_STATUS_SUCCESS)
                return status;
        }
        cudnnBackendDescriptor_t mask = NULL;
        status = get_one_descriptor(descriptor, backward ? CUDNN_ATTR_OPERATION_SDPA_BWD_SUBGRAPH
                                                         : CUDNN_ATTR_OPERATION_SDPA_FWD_SUBGRAPH, &mask);
        if (status == CUDNN_STATUS_SUCCESS)
            status = read_sdpa_score_subgraph(descriptor, mask, graph_context,
                                               tensor_descriptors, backward);
        else if (status == CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED)
            status = CUDNN_STATUS_SUCCESS;
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        break;
    }
    case CUDNN_BACKEND_OPERATION_NORM_FORWARD_DESCRIPTOR: {
        const void *mode_value = NULL;
        int64_t mode_count = 0;
        status = get_required_attribute(descriptor,
            CUDNN_ATTR_OPERATION_NORM_FWD_MODE, CUDNN_TYPE_NORM_MODE,
            &mode_value, &mode_count);
        if (status != CUDNN_STATUS_SUCCESS || mode_count != 1)
            return CUDNN_STATUS_BAD_PARAM;
        const cudnnBackendNormMode_t mode =
            *(const cudnnBackendNormMode_t *)mode_value;
        const void *phase_value = NULL;
        int64_t phase_count = 0;
        status = get_required_attribute(descriptor, CUDNN_ATTR_OPERATION_NORM_FWD_PHASE,
            CUDNN_TYPE_NORM_FWD_PHASE, &phase_value, &phase_count);
        if (status != CUDNN_STATUS_SUCCESS || phase_count != 1)
            return CUDNN_STATUS_BAD_PARAM;
        const cudnnBackendNormFwdPhase_t phase =
            *(const cudnnBackendNormFwdPhase_t *)phase_value;
        const bool training = phase == CUDNN_NORM_FWD_TRAINING;
        const cudnnBackendAttributeName_t attributes[] = {
            CUDNN_ATTR_OPERATION_NORM_FWD_XDESC,
            CUDNN_ATTR_OPERATION_NORM_FWD_SCALE_DESC,
            CUDNN_ATTR_OPERATION_NORM_FWD_BIAS_DESC,
            CUDNN_ATTR_OPERATION_NORM_FWD_YDESC,
            CUDNN_ATTR_OPERATION_NORM_FWD_MEAN_DESC,
            CUDNN_ATTR_OPERATION_NORM_FWD_INV_VARIANCE_DESC,
            CUDNN_ATTR_OPERATION_NORM_FWD_EPSILON_DESC,
            CUDNN_ATTR_OPERATION_NORM_FWD_EXP_AVG_FACTOR_DESC,
            CUDNN_ATTR_OPERATION_NORM_FWD_INPUT_RUNNING_MEAN_DESC,
            CUDNN_ATTR_OPERATION_NORM_FWD_INPUT_RUNNING_VAR_DESC,
            CUDNN_ATTR_OPERATION_NORM_FWD_OUTPUT_RUNNING_MEAN_DESC,
            CUDNN_ATTR_OPERATION_NORM_FWD_OUTPUT_RUNNING_VAR_DESC};
        if (mode == CUDNN_BATCH_NORM) {
            node->view.op_kind = training ? NVK_CUDNN_GRAPH_BATCHNORM_TRAINING
                                          : NVK_CUDNN_GRAPH_BATCHNORM_INFERENCE;
            size_t role_count = training
                                    ? sizeof(attributes) / sizeof(attributes[0])
                                    : 6;
            for (size_t i = 0; i < role_count; ++i) {
                status = get_one_descriptor(descriptor, attributes[i],
                                            &tensor_descriptors[i]);
                const bool optional = training && (i == 4 || i == 5 || i >= 7);
                if (status == CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED && optional)
                    continue;
                if (status != CUDNN_STATUS_SUCCESS)
                    return status;
            }
        } else if (mode == CUDNN_LAYER_NORM || mode == CUDNN_RMS_NORM) {
            if (phase != CUDNN_NORM_FWD_INFERENCE &&
                phase != CUDNN_NORM_FWD_TRAINING)
                return CUDNN_STATUS_NOT_SUPPORTED;
            node->view.op_kind = NVK_CUDNN_GRAPH_FEATURE_NORM_FORWARD;
            node->view.normalization.is_rms = mode == CUDNN_RMS_NORM;
            for (size_t role = 0; role < 12; ++role) {
                status = get_one_descriptor(descriptor, attributes[role],
                                            &tensor_descriptors[role]);
                const bool required = role == 0 || role == 3 || role == 6;
                const bool optional = !required &&
                    ((role == 1 || role == 2) ||
                     role == 4 || role == 5 || role >= 7);
                if (status == CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED && optional)
                    continue;
                if (status != CUDNN_STATUS_SUCCESS)
                    return status;
            }
            if (!training && (tensor_descriptors[4] || tensor_descriptors[5]))
                return CUDNN_STATUS_BAD_PARAM;
            if (mode == CUDNN_RMS_NORM && tensor_descriptors[4])
                return CUDNN_STATUS_BAD_PARAM;
            for (size_t role = 7; role < 12; ++role)
                if (tensor_descriptors[role])
                    return CUDNN_STATUS_BAD_PARAM;
            if (mode == CUDNN_LAYER_NORM && !tensor_descriptors[1] &&
                tensor_descriptors[2])
                return CUDNN_STATUS_BAD_PARAM;
        } else {
            return CUDNN_STATUS_NOT_SUPPORTED;
        }
        break;
    }
    case CUDNN_BACKEND_OPERATION_NORM_BACKWARD_DESCRIPTOR: {
        const void *mode_value = NULL;
        int64_t mode_count = 0;
        status = get_required_attribute(descriptor,
            CUDNN_ATTR_OPERATION_NORM_BWD_MODE, CUDNN_TYPE_NORM_MODE,
            &mode_value, &mode_count);
        if (status != CUDNN_STATUS_SUCCESS || mode_count != 1)
            return CUDNN_STATUS_BAD_PARAM;
        const cudnnBackendNormMode_t mode =
            *(const cudnnBackendNormMode_t *)mode_value;
        const bool feature_norm = mode == CUDNN_LAYER_NORM ||
                                  mode == CUDNN_RMS_NORM;
        if (mode == CUDNN_BATCH_NORM) {
            node->view.op_kind = NVK_CUDNN_GRAPH_BATCHNORM_BACKWARD;
        } else if (feature_norm) {
            node->view.op_kind = NVK_CUDNN_GRAPH_FEATURE_NORM_BACKWARD;
            node->view.normalization.is_rms = mode == CUDNN_RMS_NORM;
        } else {
            return CUDNN_STATUS_NOT_SUPPORTED;
        }
        const struct {
            cudnnBackendAttributeName_t name;
            size_t role;
        } attributes[] = {
            {CUDNN_ATTR_OPERATION_NORM_BWD_XDESC, 0},
            {CUDNN_ATTR_OPERATION_NORM_BWD_SCALE_DESC, 1},
            {CUDNN_ATTR_OPERATION_NORM_BWD_DXDESC, 3},
            {CUDNN_ATTR_OPERATION_NORM_BWD_MEAN_DESC, 4},
            {CUDNN_ATTR_OPERATION_NORM_BWD_INV_VARIANCE_DESC, 5},
            {CUDNN_ATTR_OPERATION_NORM_BWD_EPSILON_DESC, 6},
            {CUDNN_ATTR_OPERATION_NORM_BWD_DYDESC, NVK_CUDNN_GRAPH_NORM_DY},
            {CUDNN_ATTR_OPERATION_NORM_BWD_DSCALE_DESC, NVK_CUDNN_GRAPH_NORM_DSCALE},
            {CUDNN_ATTR_OPERATION_NORM_BWD_DBIAS_DESC, NVK_CUDNN_GRAPH_NORM_DBIAS}};
        for (size_t i = 0; i < sizeof(attributes) / sizeof(attributes[0]); ++i) {
            const size_t role = attributes[i].role;
            bool optional = false;
            if (feature_norm) {
                optional = role == 1 || role == 6 ||
                    role == NVK_CUDNN_GRAPH_NORM_DSCALE ||
                    role == NVK_CUDNN_GRAPH_NORM_DBIAS ||
                    (node->view.normalization.is_rms && role == 4);
            } else {
                optional = role == 4 || role == 5 || role == 6;
            }
            status = get_one_descriptor(descriptor, attributes[i].name,
                                        &tensor_descriptors[role]);
            if (status == CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED && optional)
                continue;
            if (status != CUDNN_STATUS_SUCCESS)
                return status;
        }
        if (feature_norm && tensor_descriptors[6])
            return CUDNN_STATUS_NOT_SUPPORTED;
        if (feature_norm && node->view.normalization.is_rms &&
            tensor_descriptors[4])
            return CUDNN_STATUS_BAD_PARAM;
        break;
    }
    case CUDNN_BACKEND_OPERATION_RESAMPLE_FWD_DESCRIPTOR:
    case CUDNN_BACKEND_OPERATION_RESAMPLE_BWD_DESCRIPTOR:
        status = read_resample_operation(descriptor, type == CUDNN_BACKEND_OPERATION_RESAMPLE_BWD_DESCRIPTOR,
                                         &node->view, tensor_descriptors, graph_context);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        break;
    case CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR:
        for (size_t i = 0; i < entry->attribute_count; ++i)
            if (entry->attributes[i].name >= CUDNN_ATTR_OPERATION_MATMUL_GEMM_M_OVERRIDE_DESC &&
                entry->attributes[i].name <= CUDNN_ATTR_OPERATION_MATMUL_GEMM_K_OVERRIDE_DESC)
                return CUDNN_STATUS_NOT_SUPPORTED;
        node->view.op_kind = NVK_CUDNN_GRAPH_MATMUL;
        node->view.alpha = 1.0f;
        node->view.beta = 0.0f;
        if ((status = get_one_descriptor(
                 descriptor, CUDNN_ATTR_OPERATION_MATMUL_ADESC,
                 &tensor_descriptors[0])) != CUDNN_STATUS_SUCCESS ||
            (status = get_one_descriptor(
                 descriptor, CUDNN_ATTR_OPERATION_MATMUL_BDESC,
                 &tensor_descriptors[2])) != CUDNN_STATUS_SUCCESS ||
            (status = get_one_descriptor(
                 descriptor, CUDNN_ATTR_OPERATION_MATMUL_CDESC,
                 &tensor_descriptors[3])) != CUDNN_STATUS_SUCCESS ||
            (status = get_one_descriptor(
                 descriptor, CUDNN_ATTR_OPERATION_MATMUL_DESC,
                 &matmul_descriptor)) != CUDNN_STATUS_SUCCESS)
            return status;
        break;
    case CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR: {
        cudnnBackendDescriptor_t reduction_descriptor = NULL;
        struct cudnnBackendDescriptorStruct *reduction_entry = NULL;
        const void *value = NULL;
        int64_t count = 0;
        if ((status = get_one_descriptor(
                 descriptor, CUDNN_ATTR_OPERATION_REDUCTION_DESC,
                 &reduction_descriptor)) != CUDNN_STATUS_SUCCESS ||
            (status = nvk_cudnn_backend_lookup(
                 reduction_descriptor, CUDNN_BACKEND_REDUCTION_DESCRIPTOR,
                 true, &reduction_entry)) != CUDNN_STATUS_SUCCESS ||
            reduction_entry->context != graph_context)
            return status == CUDNN_STATUS_SUCCESS ? CUDNN_STATUS_BAD_PARAM
                                                  : status;
        status = get_required_attribute(
            reduction_descriptor, CUDNN_ATTR_REDUCTION_OPERATOR,
            CUDNN_TYPE_REDUCTION_OPERATOR_TYPE, &value, &count);
        if (status != CUDNN_STATUS_SUCCESS || count != 1)
            return status == CUDNN_STATUS_SUCCESS ? CUDNN_STATUS_BAD_PARAM
                                                  : status;
        node->view.reduction_operation =
            *(const cudnnReduceTensorOp_t *)value;
        if (!nvk_cudnn_reduce_graph_operation_supported(
                node->view.reduction_operation))
            return CUDNN_STATUS_NOT_SUPPORTED;
        status = get_required_attribute(
            reduction_descriptor, CUDNN_ATTR_REDUCTION_COMP_TYPE,
            CUDNN_TYPE_DATA_TYPE, &value, &count);
        if (status != CUDNN_STATUS_SUCCESS || count != 1)
            return status == CUDNN_STATUS_SUCCESS ? CUDNN_STATUS_BAD_PARAM
                                                  : status;
        if (*(const cudnnDataType_t *)value != CUDNN_DATA_FLOAT)
            return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
        node->view.op_kind = NVK_CUDNN_GRAPH_REDUCTION;
        node->view.alpha = 1.0f;
        node->view.beta = 0.0f;
        if ((status = get_one_descriptor(
                 descriptor, CUDNN_ATTR_OPERATION_REDUCTION_XDESC,
                 &tensor_descriptors[0])) != CUDNN_STATUS_SUCCESS ||
            (status = get_one_descriptor(
                 descriptor, CUDNN_ATTR_OPERATION_REDUCTION_YDESC,
                 &tensor_descriptors[3])) != CUDNN_STATUS_SUCCESS)
            return status;
        break;
    }
    case CUDNN_BACKEND_OPERATION_RNG_DESCRIPTOR: {
        cudnnBackendDescriptor_t rng_descriptor = NULL;
        struct cudnnBackendDescriptorStruct *rng_entry = NULL;
        const void *value = NULL;
        int64_t count = 0;
        node->view.op_kind = NVK_CUDNN_GRAPH_RNG;
        status = get_one_descriptor(descriptor, CUDNN_ATTR_OPERATION_RNG_DESC,
                                    &rng_descriptor);
        if (status != CUDNN_STATUS_SUCCESS ||
            nvk_cudnn_backend_lookup(rng_descriptor, CUDNN_BACKEND_RNG_DESCRIPTOR,
                                     true, &rng_entry) != CUDNN_STATUS_SUCCESS ||
            rng_entry->context != graph_context)
            return CUDNN_STATUS_BAD_PARAM;
        cudnnRngDistribution_t distribution = CUDNN_RNG_DISTRIBUTION_BERNOULLI;
        status = nvk_cudnn_backend_get_attribute_data(
            rng_descriptor, CUDNN_ATTR_RNG_DISTRIBUTION,
            CUDNN_TYPE_RNG_DISTRIBUTION, &value, &count);
        if (status == CUDNN_STATUS_SUCCESS) {
            if (!value || count != 1)
                return CUDNN_STATUS_BAD_PARAM;
            distribution = *(const cudnnRngDistribution_t *)value;
        } else if (status != CUDNN_STATUS_NOT_SUPPORTED) {
            return status;
        }
        if (distribution != CUDNN_RNG_DISTRIBUTION_BERNOULLI)
            return CUDNN_STATUS_NOT_SUPPORTED;
        status = get_required_attribute(
            rng_descriptor, CUDNN_ATTR_RNG_BERNOULLI_DIST_PROBABILITY,
            CUDNN_TYPE_DOUBLE, &value, &count);
        if (status != CUDNN_STATUS_SUCCESS || count != 1)
            return CUDNN_STATUS_BAD_PARAM;
        node->view.rng_keep_probability = *(const double *)value;
        if (!isfinite(node->view.rng_keep_probability) ||
            node->view.rng_keep_probability < 0.0 ||
            node->view.rng_keep_probability > 1.0)
            return CUDNN_STATUS_BAD_PARAM;

        /* Seed is either an immediate INT64 or a one element device tensor. */
        status = nvk_cudnn_backend_get_attribute_data(
            descriptor, CUDNN_ATTR_OPERATION_RNG_SEED, CUDNN_TYPE_INT64,
            &value, &count);
        if (status == CUDNN_STATUS_NOT_SUPPORTED) {
            node->view.rng_seed_immediate = true;
            node->view.rng_seed = 0;
        } else if (status == CUDNN_STATUS_SUCCESS) {
            if (!value || count != 1)
                return CUDNN_STATUS_BAD_PARAM;
            node->view.rng_seed_immediate = true;
            node->view.rng_seed = (uint64_t)*(const int64_t *)value;
        } else {
            if (status != CUDNN_STATUS_BAD_PARAM_ATTRIBUTE_TYPE)
                return status;
            status = get_one_descriptor(
                descriptor, CUDNN_ATTR_OPERATION_RNG_SEED,
                &tensor_descriptors[NVK_CUDNN_GRAPH_SDPA_DROPOUT_SEED]);
            if (status != CUDNN_STATUS_SUCCESS)
                return status;
        }
        if ((status = get_one_descriptor(
                 descriptor, CUDNN_ATTR_OPERATION_RNG_OFFSET_DESC,
                 &tensor_descriptors[NVK_CUDNN_GRAPH_SDPA_DROPOUT_OFFSET])) !=
                CUDNN_STATUS_SUCCESS ||
            (status = get_one_descriptor(
                 descriptor, CUDNN_ATTR_OPERATION_RNG_YDESC,
                 &tensor_descriptors[3])) != CUDNN_STATUS_SUCCESS)
            return status;
        break;
    }
    case CUDNN_BACKEND_OPERATION_SOFTMAX_DESCRIPTOR: {
        const cudnnBackendAttributeName_t optional_outputs[] = {
            CUDNN_ATTR_OPERATION_SOFTMAX_STATS_DESC,
            CUDNN_ATTR_OPERATION_SOFTMAX_MAX_DESC,
            CUDNN_ATTR_OPERATION_SOFTMAX_SUM_EXP_DESC};
        node->view.op_kind = NVK_CUDNN_GRAPH_SOFTMAX_FORWARD;
        if ((status = get_one_descriptor(
                 descriptor, CUDNN_ATTR_OPERATION_SOFTMAX_XDESC,
                 &tensor_descriptors[NVK_CUDNN_GRAPH_X])) != CUDNN_STATUS_SUCCESS ||
            (status = get_one_descriptor(
                 descriptor, CUDNN_ATTR_OPERATION_SOFTMAX_YDESC,
                 &tensor_descriptors[NVK_CUDNN_GRAPH_Y])) != CUDNN_STATUS_SUCCESS)
            return status;
        for (size_t i = 0; i < sizeof(optional_outputs) / sizeof(optional_outputs[0]); ++i) {
            status = get_one_descriptor(
                descriptor, optional_outputs[i],
                &tensor_descriptors[NVK_CUDNN_GRAPH_SDPA_STATS + i]);
            if (status == CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED)
                continue;
            if (status != CUDNN_STATUS_SUCCESS)
                return status;
        }
        status = get_one_descriptor(
            descriptor, CUDNN_ATTR_OPERATION_SOFTMAX_SINK_DESC,
            &tensor_descriptors[NVK_CUDNN_GRAPH_SDPA_SINK]);
        if (status != CUDNN_STATUS_SUCCESS && status != CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED)
            return status;
        status = get_optional_boolean(
            descriptor, CUDNN_ATTR_OPERATION_SOFTMAX_STATS_LOG2, false,
            &node->view.sdpa_stats_log2);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        break;
    }
    default:
        return CUDNN_STATUS_NOT_SUPPORTED;
    }

    if (convolution_descriptor) {
        status = read_convolution(convolution_descriptor,
                                  &node->view.convolution);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
    }
    if (matmul_descriptor) {
        struct cudnnBackendDescriptorStruct *matmul_entry = NULL;
        status = nvk_cudnn_backend_lookup(
            matmul_descriptor, CUDNN_BACKEND_MATMUL_DESCRIPTOR, true,
            &matmul_entry);
        if (status != CUDNN_STATUS_SUCCESS ||
            matmul_entry->context != graph_context)
            return CUDNN_STATUS_BAD_PARAM;
        status = read_matmul(matmul_descriptor, &node->view.matmul);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
    }

    const bool resample = node->view.op_kind == NVK_CUDNN_GRAPH_RESAMPLE_FORWARD ||
                          node->view.op_kind == NVK_CUDNN_GRAPH_RESAMPLE_BACKWARD;
    for (size_t role = 0; role < NVK_CUDNN_GRAPH_TENSOR_ROLES; ++role)
        node->tensor_indices[role] = -1;
    for (size_t role = 0; role < NVK_CUDNN_GRAPH_TENSOR_ROLES; ++role) {
        if (!tensor_descriptors[role])
            continue;
        nvk_cudnn_tensor_view tensor = {0};
        const bool feature_norm =
            node->view.op_kind == NVK_CUDNN_GRAPH_FEATURE_NORM_FORWARD ||
            node->view.op_kind == NVK_CUDNN_GRAPH_FEATURE_NORM_BACKWARD;
        const bool sdpa = node->view.op_kind == NVK_CUDNN_GRAPH_SDPA_FORWARD ||
                          node->view.op_kind == NVK_CUDNN_GRAPH_SDPA_BACKWARD;
        const bool softmax =
            node->view.op_kind == NVK_CUDNN_GRAPH_SOFTMAX_FORWARD;
        const bool reduction =
            node->view.op_kind == NVK_CUDNN_GRAPH_REDUCTION;
        const bool sdpa_band = role >= NVK_CUDNN_GRAPH_SDPA_LEFT_FILL &&
                               role <= NVK_CUDNN_GRAPH_SDPA_RIGHT_SEQ_KV;
        bool integer_tensor = role == NVK_CUDNN_GRAPH_RESAMPLE_INDEX ||
            role == NVK_CUDNN_GRAPH_SDPA_DROPOUT_SEED ||
            role == NVK_CUDNN_GRAPH_SDPA_DROPOUT_OFFSET ||
            role == NVK_CUDNN_GRAPH_SDPA_SEQ_Q || role == NVK_CUDNN_GRAPH_SDPA_SEQ_KV ||
            role == NVK_CUDNN_GRAPH_SDPA_RIGHT_BOUND ||
            role == NVK_CUDNN_GRAPH_SDPA_LEFT_SEQ_Q || role == NVK_CUDNN_GRAPH_SDPA_LEFT_SEQ_KV ||
            role == NVK_CUDNN_GRAPH_SDPA_RIGHT_SEQ_Q || role == NVK_CUDNN_GRAPH_SDPA_RIGHT_SEQ_KV;
        if (node->view.op_kind == NVK_CUDNN_GRAPH_POINTWISE) {
            const cudnnPointwiseMode_t mode = node->view.pointwise_mode;
            integer_tensor |=
                (mode == CUDNN_POINTWISE_GEN_INDEX &&
                 role == NVK_CUDNN_GRAPH_Y) ||
                (pointwise_mode_is_comparison(mode) &&
                 (role == NVK_CUDNN_GRAPH_X || role == NVK_CUDNN_GRAPH_B));
        }
        if (role == NVK_CUDNN_GRAPH_SDPA_LEFT_BOUND) {
            const void *data_type = NULL;
            int64_t count = 0;
            status = get_required_attribute(tensor_descriptors[role], CUDNN_ATTR_TENSOR_DATA_TYPE,
                                            CUDNN_TYPE_DATA_TYPE, &data_type, &count);
            if (status != CUDNN_STATUS_SUCCESS)
                return status;
            integer_tensor = *(const cudnnDataType_t *)data_type == CUDNN_DATA_INT32;
        }
        const bool pointwise_predicate_tensor =
            node->view.op_kind == NVK_CUDNN_GRAPH_POINTWISE &&
            ((pointwise_mode_is_comparison(node->view.pointwise_mode) &&
              role == NVK_CUDNN_GRAPH_Y) ||
             (node->view.pointwise_mode == CUDNN_POINTWISE_BINARY_SELECT &&
              role == NVK_CUDNN_GRAPH_POINTWISE_T));
        status = read_tensor_internal(
            tensor_descriptors[role], integer_tensor,
            resample || convolution_descriptor != NULL ||
                node->view.op_kind == NVK_CUDNN_GRAPH_MATMUL ||
                node->view.op_kind == NVK_CUDNN_GRAPH_POINTWISE ||
                feature_norm || sdpa || softmax || reduction,
            pointwise_predicate_tensor, node->view.op_kind == NVK_CUDNN_GRAPH_RNG,
            &tensor);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        const bool pointwise_binary =
            node->view.op_kind == NVK_CUDNN_GRAPH_POINTWISE &&
            pointwise_mode_is_float_binary(node->view.pointwise_mode);
        const bool pointwise_host_value = pointwise_binary && role < 2;
        const bool host_scalar =
            (node->view.op_kind == NVK_CUDNN_GRAPH_BATCHNORM_TRAINING && (role == 6 || role == 7)) ||
            (node->view.op_kind == NVK_CUDNN_GRAPH_BATCHNORM_BACKWARD && role == 6) ||
            (feature_norm && role == 6);
        if (!pointwise_host_value &&
            !(sdpa && (role == NVK_CUDNN_GRAPH_SDPA_SCALE || sdpa_band)) &&
            tensor.is_by_value != host_scalar)
            return CUDNN_STATUS_NOT_SUPPORTED;
        if (pointwise_host_value && tensor.is_by_value &&
            tensor.data_type != CUDNN_DATA_FLOAT)
            return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
        struct cudnnBackendDescriptorStruct *tensor_entry = NULL;
        status = nvk_cudnn_backend_lookup(
            tensor_descriptors[role], CUDNN_BACKEND_TENSOR_DESCRIPTOR, true,
            &tensor_entry);
        if (status != CUDNN_STATUS_SUCCESS ||
            tensor_entry->context != graph_context)
            return CUDNN_STATUS_BAD_PARAM;
        int tensor_index = -1;
        status = intern_tensor(tensors, tensor_count, &tensor, &tensor_index);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        node->tensor_indices[role] = tensor_index;
    }

    return CUDNN_STATUS_SUCCESS;
}

static void materialize_node_tensors(nvk_graph_node *node,
                                     nvk_graph_tensor *tensors)
{
    for (size_t role = 0; role < NVK_CUDNN_GRAPH_TENSOR_ROLES; ++role) {
        int tensor_index = node->tensor_indices[role];
        if (tensor_index >= 0)
            *nvk_cudnn_graph_tensor_at(&node->view, role) = tensors[tensor_index].view;
    }
}

static cudnnStatus_t validate_convolution_node(
    nvk_cudnn_graph_node_view *node)
{
    const bool backward_data = node->op_kind == NVK_CUDNN_GRAPH_CONVOLUTION_BACKWARD_DATA;
    const bool backward_filter = node->op_kind == NVK_CUDNN_GRAPH_CONVOLUTION_BACKWARD_FILTER;
    const nvk_cudnn_tensor_view *x = backward_data ? &node->dx : &node->x;
    const nvk_cudnn_tensor_view *w = backward_filter ? &node->dw : &node->w;
    const nvk_cudnn_tensor_view *y = backward_data || backward_filter ? &node->b : &node->y;
    const int rank = node->convolution.spatial_dimensions + 2;
    const nvk_cudnn_convolution_direction direction = backward_data ? NVK_CUDNN_CONV_INPUT_GRADIENT :
        backward_filter ? NVK_CUDNN_CONV_FILTER_GRADIENT : NVK_CUDNN_CONV_FORWARD;
    if (!x->present || !w->present || !y->present ||
        x->rank != rank || w->rank != rank || y->rank != rank ||
        !nvk_cudnn_convolution_supports_storage(x->data_type, w->data_type, y->data_type,
                                               direction, true) ||
        !nvk_cudnn_convolution_filter_format(w, NULL) ||
        !tensor_has_nonoverlapping_positive_strides(x) ||
        !tensor_has_nonoverlapping_positive_strides(y))
        return CUDNN_STATUS_NOT_SUPPORTED;
    for (int axis = 0; axis < rank; ++axis) {
        if (x->strides[axis] <= 0 || x->strides[axis] > INT_MAX ||
            y->strides[axis] <= 0 || y->strides[axis] > INT_MAX ||
            x->dimensions[axis] > INT_MAX || y->dimensions[axis] > INT_MAX ||
            w->dimensions[axis] > INT_MAX)
            return CUDNN_STATUS_NOT_SUPPORTED;
    }
    if (x->dimensions[0] != y->dimensions[0] ||
        x->dimensions[1] % w->dimensions[1] != 0 ||
        x->dimensions[1] / w->dimensions[1] > INT_MAX ||
        w->dimensions[0] % (x->dimensions[1] / w->dimensions[1]) != 0 ||
        w->dimensions[0] != y->dimensions[1])
        return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    node->convolution.group_count =
        (int)(x->dimensions[1] / w->dimensions[1]);

    for (int spatial = 0; spatial < rank - 2; ++spatial) {
        const int axis = spatial + 2;
        int expected;
        cudnnStatus_t status = nvk_cudnn_convolution_output_axis(
            x->dimensions[axis], w->dimensions[axis],
            node->convolution.pre_padding[spatial], node->convolution.post_padding[spatial],
            node->convolution.stride[spatial], node->convolution.dilation[spatial], &expected);
        if (status != CUDNN_STATUS_SUCCESS)
            return status == CUDNN_STATUS_BAD_PARAM
                       ? CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH : status;
        if (expected != y->dimensions[axis])
            return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    }
    return CUDNN_STATUS_SUCCESS;
}

static bool pointwise_input_broadcasts(const nvk_cudnn_tensor_view *input,
                                       const nvk_cudnn_tensor_view *output)
{
    if (!input->present)
        return false;
    if (input->is_by_value) {
        if (input->is_virtual || input->data_type != CUDNN_DATA_FLOAT)
            return false;
        for (int axis = 0; axis < input->rank; ++axis)
            if (input->dimensions[axis] != 1)
                return false;
        return true;
    }
    if (input->rank != output->rank)
        return false;
    for (int axis = 0; axis < output->rank; ++axis)
        if (input->dimensions[axis] != output->dimensions[axis] &&
            input->dimensions[axis] != 1)
            return false;
    return true;
}

static bool pointwise_float_input_matches_output(
    const nvk_cudnn_tensor_view *input, const nvk_cudnn_tensor_view *output)
{
    if (!nvk_cudnn_float_storage_bytes(output->data_type))
        return false;
    if (input->is_by_value)
        return !input->is_virtual && input->data_type == CUDNN_DATA_FLOAT;
    return input->data_type == output->data_type;
}

static bool pointwise_dense_row_major(const nvk_cudnn_tensor_view *tensor)
{
    uint64_t expected_stride = 1;
    for (int axis = tensor->rank - 1; axis >= 0; --axis) {
        if (tensor->dimensions[axis] > 1 &&
            (uint64_t)tensor->strides[axis] != expected_stride)
            return false;
        const uint64_t dimension = (uint64_t)tensor->dimensions[axis];
        if (dimension && expected_stride > UINT64_MAX / dimension)
            return false;
        expected_stride *= dimension;
    }
    return true;
}

static cudnnStatus_t validate_pointwise_node(const nvk_cudnn_graph_node_view *node)
{
    const cudnnPointwiseMode_t mode = node->pointwise_mode;
    const int rank = node->y.rank;
    const bool generate_index = mode == CUDNN_POINTWISE_GEN_INDEX;
    const bool comparison = pointwise_mode_is_comparison(mode);
    const bool select = mode == CUDNN_POINTWISE_BINARY_SELECT;
    const bool binary = node->pointwise_mode == CUDNN_POINTWISE_ADD ||
                        node->pointwise_mode == CUDNN_POINTWISE_MUL ||
                        node->pointwise_mode == CUDNN_POINTWISE_SUB ||
                        node->pointwise_mode == CUDNN_POINTWISE_DIV ||
                        node->pointwise_mode == CUDNN_POINTWISE_MIN ||
                        node->pointwise_mode == CUDNN_POINTWISE_MAX;
    const bool any_binary = binary || comparison || select;
    const bool rank_supported = rank >= 2 && rank <= 5;
    if (!node->x.present || !node->y.present || !rank_supported ||
        !tensor_has_nonoverlapping_positive_strides(&node->y))
        return CUDNN_STATUS_NOT_SUPPORTED;

    if (!generate_index && !comparison && !select && rank < 3)
        return CUDNN_STATUS_NOT_SUPPORTED;

    if (generate_index) {
        if (node->b.present || node->pointwise_t.present || node->x.is_by_value ||
            node->y.is_by_value ||
            node->x.rank != rank ||
            !nvk_cudnn_float_storage_bytes(node->x.data_type) ||
            node->y.data_type != CUDNN_DATA_INT32 || node->pointwise_axis < 0 ||
            node->pointwise_axis >= rank || node->alpha1 != 1.0f ||
            node->alpha2 != 1.0f)
            return CUDNN_STATUS_NOT_SUPPORTED;
        for (int axis = 0; axis < rank; ++axis)
            if (node->x.dimensions[axis] != node->y.dimensions[axis])
                return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
        if (node->x.dimensions[node->pointwise_axis] >
            (int64_t)INT32_MAX + 1)
            return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
        return CUDNN_STATUS_SUCCESS;
    }

    if (any_binary != node->b.present)
        return CUDNN_STATUS_BAD_PARAM;
    if (select != node->pointwise_t.present)
        return CUDNN_STATUS_BAD_PARAM;

    if (comparison) {
        if (node->x.is_by_value || node->b.is_by_value ||
            node->y.is_by_value ||
            node->x.rank != rank || node->b.rank != rank ||
            node->x.data_type != CUDNN_DATA_INT32 ||
            node->b.data_type != CUDNN_DATA_INT32 ||
            node->y.data_type != CUDNN_DATA_BOOLEAN ||
            !pointwise_dense_row_major(&node->y) ||
            node->alpha1 != 1.0f || node->alpha2 != 1.0f)
            return CUDNN_STATUS_NOT_SUPPORTED;
    } else if (select) {
        if (node->pointwise_t.data_type != CUDNN_DATA_BOOLEAN ||
            node->pointwise_t.is_by_value || node->pointwise_t.rank != rank ||
            !pointwise_float_input_matches_output(&node->x, &node->y) ||
            !pointwise_float_input_matches_output(&node->b, &node->y) ||
            node->alpha1 != 1.0f || node->alpha2 != 1.0f)
            return CUDNN_STATUS_NOT_SUPPORTED;
    } else {
        if (node->x.rank != rank || (binary && node->b.rank != rank) ||
            !nvk_cudnn_float_storage_bytes(node->x.data_type) ||
            !nvk_cudnn_float_storage_bytes(node->y.data_type) ||
            (binary && !nvk_cudnn_float_storage_bytes(node->b.data_type)))
            return CUDNN_STATUS_NOT_SUPPORTED;
    }

    if (binary || comparison || select) {
        if (!pointwise_input_broadcasts(&node->x, &node->y) ||
            !pointwise_input_broadcasts(&node->b, &node->y))
            return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
        if (select && !pointwise_input_broadcasts(&node->pointwise_t, &node->y))
            return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    } else if (!pointwise_input_broadcasts(&node->x, &node->y)) {
        return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    }

    if (node->nan_propagation != 0 && node->nan_propagation != 1)
        return CUDNN_STATUS_NOT_SUPPORTED;
    return CUDNN_STATUS_SUCCESS;
}

static bool rng_scalar_tensor(const nvk_cudnn_tensor_view *tensor)
{
    if (!tensor || !tensor->present || tensor->is_by_value || tensor->is_virtual ||
        (tensor->data_type != CUDNN_DATA_INT32 &&
         tensor->data_type != CUDNN_DATA_INT64) ||
        tensor->rank < 1 || tensor->rank > 5)
        return false;
    for (int axis = 0; axis < tensor->rank; ++axis)
        if (tensor->dimensions[axis] != 1)
            return false;
    return true;
}

static cudnnStatus_t validate_rng_node(const nvk_cudnn_graph_node_view *node)
{
    const nvk_cudnn_tensor_view *seed = &node->sdpa_dropout_seed;
    const nvk_cudnn_tensor_view *offset = &node->sdpa_dropout_offset;
    const nvk_cudnn_tensor_view *output = &node->y;
    if (!output->present || output->rank < 1 || output->rank > 5 ||
        output->data_type != CUDNN_DATA_FLOAT || output->is_by_value ||
        !tensor_has_nonoverlapping_positive_strides(output) ||
        !rng_scalar_tensor(offset) ||
        (!node->rng_seed_immediate && !rng_scalar_tensor(seed)) ||
        (node->rng_seed_immediate && seed->present) ||
        !isfinite(node->rng_keep_probability) ||
        node->rng_keep_probability < 0.0 || node->rng_keep_probability > 1.0)
        return CUDNN_STATUS_NOT_SUPPORTED;
    return CUDNN_STATUS_SUCCESS;
}

static bool softmax_storage_supported(const nvk_cudnn_tensor_view *tensor)
{
    return tensor && tensor->present &&
        (tensor->data_type == CUDNN_DATA_FLOAT ||
         tensor->data_type == CUDNN_DATA_HALF ||
         tensor->data_type == CUDNN_DATA_BFLOAT16);
}

static cudnnStatus_t validate_softmax_forward_node(
    const nvk_cudnn_graph_node_view *node)
{
    const nvk_cudnn_tensor_view *x = &node->x;
    const nvk_cudnn_tensor_view *y = &node->y;
    if (!softmax_storage_supported(x) || !softmax_storage_supported(y) ||
        x->is_by_value || y->is_by_value || x->rank != 4 || y->rank != 4)
        return CUDNN_STATUS_NOT_SUPPORTED;

    for (int axis = 0; axis < 4; ++axis) {
        if (x->dimensions[axis] <= 0 ||
            (uint64_t)x->dimensions[axis] > UINT32_MAX ||
            x->strides[axis] < 0 ||
            y->dimensions[axis] != x->dimensions[axis])
            return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    }
    if (!tensor_has_nonoverlapping_positive_strides(y))
        return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;

    const uint64_t batch = (uint64_t)x->dimensions[0];
    const uint64_t heads = (uint64_t)x->dimensions[1];
    const uint64_t queries = (uint64_t)x->dimensions[2];
    if (batch > (uint64_t)INT32_MAX / heads ||
        batch * heads > (uint64_t)INT32_MAX / queries)
        return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;

    const nvk_cudnn_tensor_view *statistics[] = {
        &node->sdpa_stats, &node->sdpa_max, &node->sdpa_sum_exp};
    for (size_t i = 0; i < sizeof(statistics) / sizeof(statistics[0]); ++i) {
        const nvk_cudnn_tensor_view *tensor = statistics[i];
        if (!tensor->present)
            continue;
        if (tensor->data_type != CUDNN_DATA_FLOAT || tensor->is_by_value ||
            !sdpa_shape(tensor, x->dimensions[0], x->dimensions[1],
                        x->dimensions[2], 1) ||
            !tensor_has_nonoverlapping_positive_strides(tensor))
            return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    }
    const nvk_cudnn_tensor_view *sink = &node->sdpa_sink;
    if (sink->present &&
        (sink->data_type != CUDNN_DATA_FLOAT || sink->is_by_value || sink->rank != 4 ||
         sink->dimensions[0] != 1 || sink->dimensions[1] != x->dimensions[1] ||
         sink->dimensions[2] != 1 || sink->dimensions[3] != 1 ||
         !tensor_has_nonoverlapping_positive_strides(sink)))
        return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    if (node->sdpa_stats_log2 && !node->sdpa_stats.present)
        return CUDNN_STATUS_BAD_PARAM;
    return CUDNN_STATUS_SUCCESS;
}

static bool feature_norm_broadcast_dimension(
    const nvk_cudnn_tensor_view *tensor, int reference_rank, int axis,
    int64_t *dimension_out)
{
    if (!tensor || !tensor->present || tensor->rank > reference_rank ||
        axis < 0 || axis >= reference_rank || !dimension_out)
        return false;
    int leading_ones = reference_rank - tensor->rank;
    *dimension_out = axis < leading_ones
                         ? 1
                         : tensor->dimensions[axis - leading_ones];
    return true;
}

static bool feature_norm_statistics_match(
    const nvk_cudnn_tensor_view *statistics,
    const nvk_cudnn_tensor_view *x, uint32_t axes)
{
    if (!statistics->present)
        return true;
    if (statistics->data_type != CUDNN_DATA_FLOAT ||
        statistics->rank > x->rank ||
        !tensor_has_nonoverlapping_positive_strides(statistics))
        return false;
    if (statistics->rank == x->rank) {
        for (int axis = 0; axis < x->rank; ++axis) {
            int64_t expected = (axes & (UINT32_C(1) << axis))
                                   ? 1
                                   : x->dimensions[axis];
            if (statistics->dimensions[axis] != expected)
                return false;
        }
        return true;
    }

    size_t stat_axis = 0;
    for (int axis = 0; axis < x->rank; ++axis) {
        if (axes & (UINT32_C(1) << axis))
            continue;
        if (stat_axis >= (size_t)statistics->rank ||
            statistics->dimensions[stat_axis] != x->dimensions[axis])
            return false;
        ++stat_axis;
    }
    return stat_axis == (size_t)statistics->rank;
}

static bool feature_norm_parameter_matches(
    const nvk_cudnn_tensor_view *parameter,
    const nvk_cudnn_tensor_view *x, uint32_t axes, bool bias)
{
    if (!parameter->present)
        return true;
    if (parameter->rank > x->rank)
        return false;
    nvk_cudnn_tensor_view non_broadcast = *parameter;
    for (int axis = 0; axis < non_broadcast.rank; ++axis)
        if (non_broadcast.dimensions[axis] > 1 &&
            non_broadcast.strides[axis] == 0)
            non_broadcast.dimensions[axis] = 1;
    if (!tensor_has_nonoverlapping_positive_strides(&non_broadcast))
        return false;
    for (int axis = 0; axis < x->rank; ++axis) {
        int64_t dimension = 0;
        if (!feature_norm_broadcast_dimension(parameter, x->rank, axis,
                                              &dimension) ||
            (dimension != 1 && dimension != x->dimensions[axis]))
            return false;
        if (bias && dimension != 1 &&
            !(axes & (UINT32_C(1) << axis)))
            return false;
    }
    return true;
}

static bool feature_norm_infer_axes_from_statistics(
    const nvk_cudnn_tensor_view *statistics,
    const nvk_cudnn_tensor_view *x, uint32_t *axes_out)
{
    if (!statistics->present || statistics->rank > x->rank || !axes_out ||
        statistics->data_type != CUDNN_DATA_FLOAT)
        return false;
    if (statistics->rank == x->rank) {
        uint32_t axes = 0;
        for (int axis = 0; axis < x->rank; ++axis) {
            int64_t dimension = statistics->dimensions[axis];
            if (dimension == 1 && x->dimensions[axis] > 1)
                axes |= UINT32_C(1) << axis;
            else if (dimension != x->dimensions[axis])
                return false;
        }
        if (!axes && x->rank >= 2) {
            bool singleton_features = true;
            for (int axis = 1; axis < x->rank; ++axis)
                singleton_features &= x->dimensions[axis] == 1;
            if (singleton_features)
                axes = UINT32_C(1) << (x->rank - 1);
        }
        if (!axes)
            return false;
        *axes_out = axes;
        return true;
    }

    const uint32_t axis_limit = UINT32_C(1) << x->rank;
    uint32_t selected_axes = 0;
    bool found = false;
    bool ambiguous = false;
    for (uint32_t candidate = 1; candidate < axis_limit; ++candidate) {
        int non_normalized = 0;
        for (int axis = 0; axis < x->rank; ++axis)
            non_normalized += (candidate & (UINT32_C(1) << axis)) == 0;
        if (non_normalized != statistics->rank)
            continue;
        size_t stat_axis = 0;
        bool matches = true;
        for (int axis = 0; axis < x->rank; ++axis) {
            if (candidate & (UINT32_C(1) << axis))
                continue;
            if (statistics->dimensions[stat_axis++] != x->dimensions[axis]) {
                matches = false;
                break;
            }
        }
        if (!matches)
            continue;
        if (found) {
            ambiguous = true;
            break;
        }
        found = true;
        selected_axes = candidate;
    }
    if (!found || ambiguous) {
        if (x->rank >= 2 && statistics->rank == x->rank - 1) {
            bool singleton_features = true;
            bool final_axis_removed = true;
            for (int axis = 1; axis < x->rank; ++axis)
                singleton_features &= x->dimensions[axis] == 1;
            for (int axis = 0; axis < statistics->rank; ++axis)
                final_axis_removed &= statistics->dimensions[axis] ==
                                      x->dimensions[axis];
            if (singleton_features && final_axis_removed) {
                *axes_out = UINT32_C(1) << (x->rank - 1);
                return true;
            }
        }
        return false;
    }
    *axes_out = selected_axes;
    return true;
}

static bool feature_norm_infer_axes_from_parameter(
    const nvk_cudnn_tensor_view *parameter,
    const nvk_cudnn_tensor_view *x, uint32_t *axes_out)
{
    if (!parameter->present || parameter->rank > x->rank || !axes_out)
        return false;
    uint32_t axes = 0;
    for (int axis = 0; axis < x->rank; ++axis) {
        int64_t dimension = 0;
        if (!feature_norm_broadcast_dimension(parameter, x->rank, axis,
                                              &dimension) ||
            (dimension != 1 && dimension != x->dimensions[axis]))
            return false;
        if (dimension > 1)
            axes |= UINT32_C(1) << axis;
    }
    if (!axes && x->rank >= 2) {
        bool singleton_features = true;
        for (int axis = 1; axis < x->rank; ++axis)
            singleton_features &= x->dimensions[axis] == 1;
        if (singleton_features)
            axes = UINT32_C(1) << (x->rank - 1);
    }
    if (!axes)
        return false;
    *axes_out = axes;
    return true;
}

static bool feature_norm_storage_supported(
    const nvk_cudnn_tensor_view *tensor)
{
    return tensor && tensor->present &&
        (tensor->data_type == CUDNN_DATA_FLOAT ||
         tensor->data_type == CUDNN_DATA_HALF ||
         tensor->data_type == CUDNN_DATA_BFLOAT16);
}

static cudnnStatus_t validate_sdpa_band(const nvk_cudnn_sdpa_band_view *band,
                                         int64_t batch, bool left)
{
    if (!band->fill.present)
        return CUDNN_STATUS_SUCCESS;
    if (!band->fill.is_by_value || band->fill.data_type != CUDNN_DATA_FLOAT ||
        (band->bound.present &&
         (!band->bound.is_by_value ||
          (band->bound.data_type != CUDNN_DATA_INT32 &&
           !(left && band->bound.data_type == CUDNN_DATA_FLOAT)))))
        return CUDNN_STATUS_NOT_SUPPORTED;
    const nvk_cudnn_tensor_view *lengths[] = {&band->seq_q, &band->seq_kv};
    for (size_t i = 0; i < 2; ++i) {
        const nvk_cudnn_tensor_view *length = lengths[i];
        if (!length->present)
            continue;
        if (length->is_by_value) {
            if (length->data_type != CUDNN_DATA_INT32)
                return CUDNN_STATUS_NOT_SUPPORTED;
        } else if ((length->data_type != CUDNN_DATA_INT32 && length->data_type != CUDNN_DATA_INT64) ||
                   !sdpa_shape(length, batch, 1, 1, 1) ||
                   !tensor_has_nonoverlapping_positive_strides(length)) {
            return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
        }
    }
    return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t validate_sdpa_node(nvk_cudnn_graph_node_view *node)
{
    const nvk_cudnn_tensor_view *q = &node->x, *k = &node->b;
    const nvk_cudnn_tensor_view *v = &node->w, *o = &node->y;
    const nvk_cudnn_tensor_view *data[] = {q, k, v, o};
    for (size_t i = 0; i < sizeof(data) / sizeof(data[0]); ++i) {
        if (data[i]->rank != 4 || !tensor_has_nonoverlapping_positive_strides(data[i]))
            return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
        for (int d = 0; d < 4; ++d)
            if (data[i]->dimensions[d] > UINT32_MAX)
                return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    }
    const int64_t batch = q->dimensions[0], heads = q->dimensions[1];
    const int64_t queries = q->dimensions[2], keys = k->dimensions[2];
    if (!sdpa_shape(k, batch, k->dimensions[1], keys, q->dimensions[3]) ||
        !sdpa_shape(v, batch, v->dimensions[1], keys, v->dimensions[3]) ||
        !sdpa_shape(o, batch, heads, queries, v->dimensions[3]) ||
        heads % k->dimensions[1] || heads % v->dimensions[1])
        return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    if (batch > INT_MAX / heads || batch * heads > INT_MAX / queries ||
        1 + (v->dimensions[3] - 1) / NVK_CUDNN_SDPA_THREADS > UINT16_MAX)
        return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;

    const nvk_cudnn_tensor_view *sink = &node->sdpa_sink;
    if (sink->present &&
        (sink->data_type != CUDNN_DATA_FLOAT || sink->is_by_value || sink->rank != 4 ||
         sink->dimensions[0] != 1 || sink->dimensions[1] != heads ||
         sink->dimensions[2] != 1 || sink->dimensions[3] != 1 ||
         !tensor_has_nonoverlapping_positive_strides(sink)))
        return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;

    const nvk_cudnn_tensor_view *bias = &node->sdpa_bias;
    if (bias->present) {
        const int64_t full[] = {batch, heads, queries, keys};
        const bool supported_storage = q->data_type == CUDNN_DATA_FLOAT ||
            q->data_type == CUDNN_DATA_HALF || q->data_type == CUDNN_DATA_BFLOAT16;
        if (bias->rank != 4 || bias->is_by_value || !supported_storage ||
            (bias->data_type != CUDNN_DATA_FLOAT && bias->data_type != q->data_type) ||
            !sdpa_broadcast_tensor_layout(bias))
            return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
        for (int d = 0; d < 4; ++d)
            if (bias->dimensions[d] != 1 && bias->dimensions[d] != full[d])
                return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    }

    if (node->op_kind == NVK_CUDNN_GRAPH_SDPA_BACKWARD) {
        const nvk_cudnn_tensor_view *gradients[] = {
            &node->sdpa_dq, &node->sdpa_dk, &node->sdpa_dv, &node->sdpa_dout};
        for (size_t i = 0; i < sizeof(gradients) / sizeof(gradients[0]); ++i) {
            if (!gradients[i]->present ||
                !sdpa_shape(gradients[i], data[i]->dimensions[0], data[i]->dimensions[1],
                            data[i]->dimensions[2], data[i]->dimensions[3]) ||
                !tensor_has_nonoverlapping_positive_strides(gradients[i]))
                return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
        }
        const nvk_cudnn_tensor_view *dbias = &node->sdpa_dbias;
        if (dbias->present) {
            const bool supported_type = dbias->data_type == CUDNN_DATA_FLOAT ||
                dbias->data_type == CUDNN_DATA_HALF || dbias->data_type == CUDNN_DATA_BFLOAT16;
            if (!bias->present || dbias->rank != 4 || !supported_type || dbias->is_by_value ||
                !tensor_has_nonoverlapping_positive_strides(dbias))
                return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
            if (!node->sdpa_composite_one.present) {
                if (dbias->data_type != node->sdpa_dq.data_type ||
                    (dbias->dimensions[0] != 1 && dbias->dimensions[0] != batch) ||
                    (dbias->dimensions[1] != 1 && dbias->dimensions[1] != heads) ||
                    dbias->dimensions[2] != queries || dbias->dimensions[3] != keys ||
                    !sdpa_packed_row_major(dbias))
                    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
            }
            for (int d = 0; d < 4; ++d) {
                const bool composite = node->sdpa_composite_one.present;
                const int64_t bias_dimension = bias->strides[d] == 0 && !composite
                    ? 1 : bias->dimensions[d];
                const bool composite_reduction = composite && bias->strides[d] == 0 &&
                    dbias->dimensions[d] == 1;
                if (dbias->dimensions[d] != bias_dimension && !composite_reduction)
                    return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
            }
        }
        const nvk_cudnn_tensor_view *dsink = &node->sdpa_dsink;
        if (dsink->present &&
            (!sink->present || dsink->data_type != CUDNN_DATA_FLOAT || dsink->is_by_value ||
             dsink->rank != 4 || dsink->dimensions[0] != 1 ||
             dsink->dimensions[1] != heads || dsink->dimensions[2] != 1 ||
             dsink->dimensions[3] != 1 ||
             !tensor_has_nonoverlapping_positive_strides(dsink)))
            return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
        const nvk_cudnn_tensor_view *one = &node->sdpa_composite_one;
        if (one->present) {
            const nvk_cudnn_tensor_view *delta = &node->sdpa_composite_delta;
            const nvk_cudnn_tensor_view *accum = &node->sdpa_composite_dq_accum;
            const nvk_cudnn_tensor_view *fill = &node->sdpa_composite_padding_fill;
            const nvk_cudnn_tensor_view *dropout_scale = &node->sdpa_composite_dropout_scale;
            if ((dropout_scale->present && (!dropout_scale->is_by_value ||
                 dropout_scale->data_type != CUDNN_DATA_FLOAT)) || !one->is_by_value || one->data_type != CUDNN_DATA_FLOAT ||
                (fill->present && (!fill->is_by_value || fill->data_type != CUDNN_DATA_FLOAT)) ||
                !delta->present || delta->is_by_value || delta->data_type != CUDNN_DATA_FLOAT ||
                !sdpa_shape(delta, batch, heads, queries, 1) ||
                !tensor_has_nonoverlapping_positive_strides(delta) ||
                (accum->present && (accum->is_by_value || accum->data_type != CUDNN_DATA_FLOAT ||
                 !sdpa_shape(accum, batch, heads, queries, q->dimensions[3]) ||
                 !tensor_has_nonoverlapping_positive_strides(accum))))
                return CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
        }
        const int64_t kv_heads = k->dimensions[1] > v->dimensions[1] ? k->dimensions[1] : v->dimensions[1];
        if (!node->sdpa_stats.present || batch * kv_heads > INT_MAX / keys ||
            1 + (q->dimensions[3] - 1) / NVK_CUDNN_SDPA_THREADS > UINT16_MAX)
            return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    }
    for (size_t role = NVK_CUDNN_GRAPH_SDPA_STATS; role <= NVK_CUDNN_GRAPH_SDPA_SUM_EXP; ++role) {
        const nvk_cudnn_tensor_view *tensor = nvk_cudnn_graph_tensor_at(node, role);
        if (tensor->present &&
            (tensor->data_type != CUDNN_DATA_FLOAT || !sdpa_shape(tensor, batch, heads, queries, 1) ||
             !tensor_has_nonoverlapping_positive_strides(tensor)))
            return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    }
    const nvk_cudnn_tensor_view *scale = &node->sdpa_scale;
    if (scale->present && (scale->data_type != CUDNN_DATA_FLOAT ||
        !(scale->is_by_value || sdpa_shape(scale, 1, 1, 1, 1))))
        return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    const nvk_cudnn_tensor_view *dropout_state[] = {&node->sdpa_dropout_seed, &node->sdpa_dropout_offset};
    for (size_t i = 0; i < sizeof(dropout_state) / sizeof(dropout_state[0]); ++i) {
        const nvk_cudnn_tensor_view *tensor = dropout_state[i];
        if (tensor->present && (tensor->data_type != CUDNN_DATA_INT64 || tensor->is_by_value ||
            !sdpa_shape(tensor, 1, 1, 1, 1)))
            return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    }
    const nvk_cudnn_tensor_view *dump = &node->sdpa_dropout_dump;
    if (dump->present && (dump->data_type != CUDNN_DATA_FLOAT ||
        !sdpa_shape(dump, batch, heads, queries, keys) ||
        !tensor_has_nonoverlapping_positive_strides(dump)))
        return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    if (node->sdpa_seq_q.present != node->sdpa_seq_kv.present)
        return CUDNN_STATUS_BAD_PARAM;
    for (size_t role = NVK_CUDNN_GRAPH_SDPA_SEQ_Q; role <= NVK_CUDNN_GRAPH_SDPA_SEQ_KV; ++role) {
        const nvk_cudnn_tensor_view *tensor = nvk_cudnn_graph_tensor_at(node, role);
        if (tensor->present &&
            ((tensor->data_type != CUDNN_DATA_INT32 && tensor->data_type != CUDNN_DATA_INT64) ||
             !sdpa_shape(tensor, batch, 1, 1, 1) ||
             !tensor_has_nonoverlapping_positive_strides(tensor)))
            return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    }
    for (size_t side = 0; side < NVK_SDPA_BAND_SIDES; ++side) {
        cudnnStatus_t status = validate_sdpa_band(&node->sdpa_bands[side], batch, side == NVK_SDPA_BAND_LEFT);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
    }
    return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t validate_feature_norm_node(
    nvk_cudnn_graph_node_view *node)
{
    const nvk_cudnn_tensor_view *x = &node->x;
    const nvk_cudnn_tensor_view *y = &node->y;
    if (!x->present || !y->present || x->rank < 2 || x->rank > 5 ||
        y->rank != x->rank || !nvk_cudnn_float_storage_bytes(x->data_type) ||
        !nvk_cudnn_float_storage_bytes(y->data_type) ||
        !tensor_has_nonoverlapping_positive_strides(x) ||
        !tensor_has_nonoverlapping_positive_strides(y))
        return CUDNN_STATUS_NOT_SUPPORTED;
    for (int axis = 0; axis < x->rank; ++axis) {
        if (x->dimensions[axis] > UINT32_MAX ||
            y->dimensions[axis] > UINT32_MAX)
            return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
        if (x->dimensions[axis] != y->dimensions[axis])
            return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    }
    if (!node->epsilon.present || !node->epsilon.is_by_value ||
        node->epsilon.data_type != CUDNN_DATA_FLOAT)
        return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;

    if (node->op_kind != NVK_CUDNN_GRAPH_FEATURE_NORM_FORWARD)
        return CUDNN_STATUS_BAD_PARAM;
    if (!node->normalization.is_rms && node->w.present && !node->b.present) {
        return CUDNN_STATUS_BAD_PARAM;
    }

    uint32_t axes = 0;
    if (node->b.present) {
        if (node->b.rank > x->rank)
            return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
        for (int axis = 0; axis < x->rank; ++axis) {
            int64_t dimension = 0;
            if (!feature_norm_broadcast_dimension(&node->b, x->rank, axis,
                                                  &dimension) ||
                (dimension != 1 && dimension != x->dimensions[axis]))
                return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
            if (dimension > 1)
                axes |= UINT32_C(1) << axis;
        }
        if (!axes)
            return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    } else if (node->dx.present || node->dw.present) {
        uint32_t mean_axes = 0;
        uint32_t inverse_axes = 0;
        if (node->dx.present &&
            !feature_norm_infer_axes_from_statistics(&node->dx, x, &mean_axes))
            return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
        if (node->dw.present &&
            !feature_norm_infer_axes_from_statistics(&node->dw, x,
                                                     &inverse_axes))
            return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
        axes = mean_axes ? mean_axes : inverse_axes;
        if (mean_axes && inverse_axes && mean_axes != inverse_axes)
            return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    } else {
        int nonunit_axes = 0;
        for (int axis = 1; axis < x->rank; ++axis) {
            if (x->dimensions[axis] > 1) {
                axes |= UINT32_C(1) << axis;
                nonunit_axes++;
            }
        }
        if (nonunit_axes == 0) {
            axes = UINT32_C(1) << (x->rank - 1);
        } else if (nonunit_axes != 1) {
            return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
        }
    }

    if (!axes)
        return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    if (!feature_norm_parameter_matches(&node->b, x, axes, false) ||
        !feature_norm_parameter_matches(&node->w, x, axes, true))
        return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    if (!feature_norm_statistics_match(&node->dx, x, axes) ||
        !feature_norm_statistics_match(&node->dw, x, axes))
        return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    uint64_t rows = 1;
    uint64_t elements = 1;
    for (int axis = 0; axis < x->rank; ++axis) {
        uint64_t *product = (axes & (UINT32_C(1) << axis))
                                ? &elements
                                : &rows;
        uint64_t dimension = (uint64_t)x->dimensions[axis];
        if (*product > UINT32_MAX / dimension)
            return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
        *product *= dimension;
    }
    if (rows == 0 || elements == 0)
        return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    node->normalization.axes = axes;
    node->normalization.rows = (uint32_t)rows;
    node->normalization.elements = (uint32_t)elements;
    return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t validate_feature_norm_backward_node(
    nvk_cudnn_graph_node_view *node)
{
    const nvk_cudnn_tensor_view *x = &node->x;
    const nvk_cudnn_tensor_view *dy = &node->normalization_dy;
    const nvk_cudnn_tensor_view *dx = &node->y;
    if (node->op_kind != NVK_CUDNN_GRAPH_FEATURE_NORM_BACKWARD ||
        !x->present || !dy->present || !dx->present ||
        x->rank < 2 || x->rank > 5 || dy->rank != x->rank ||
        dx->rank != x->rank || !feature_norm_storage_supported(x) ||
        !feature_norm_storage_supported(dy) ||
        !feature_norm_storage_supported(dx) ||
        !tensor_has_nonoverlapping_positive_strides(x) ||
        !tensor_has_nonoverlapping_positive_strides(dy) ||
        !tensor_has_nonoverlapping_positive_strides(dx))
        return CUDNN_STATUS_NOT_SUPPORTED;

    for (int axis = 0; axis < x->rank; ++axis) {
        if (x->dimensions[axis] > UINT32_MAX ||
            dy->dimensions[axis] > UINT32_MAX ||
            dx->dimensions[axis] > UINT32_MAX)
            return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
        if (dy->dimensions[axis] != x->dimensions[axis] ||
            dx->dimensions[axis] != x->dimensions[axis])
            return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    }

    if (node->epsilon.present)
        return CUDNN_STATUS_NOT_SUPPORTED;
    if (node->normalization.is_rms) {
        if (node->dx.present || !node->dw.present)
            return CUDNN_STATUS_BAD_PARAM;
    } else if (!node->dx.present || !node->dw.present) {
        return CUDNN_STATUS_BAD_PARAM;
    }
    if ((node->normalization_dscale.present ||
         node->normalization_dbias.present) && !node->b.present)
        return CUDNN_STATUS_BAD_PARAM;

    uint32_t axes = 0;
    if (node->b.present) {
        if (!feature_norm_infer_axes_from_parameter(&node->b, x, &axes))
            return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    } else {
        const nvk_cudnn_tensor_view *axis_statistics =
            node->normalization.is_rms ? &node->dw : &node->dx;
        if (!feature_norm_infer_axes_from_statistics(axis_statistics, x,
                                                     &axes))
            return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    }

    if (!feature_norm_parameter_matches(&node->b, x, axes, false) ||
        !feature_norm_statistics_match(&node->dx, x, axes) ||
        !feature_norm_statistics_match(&node->dw, x, axes))
        return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    if (node->dx.present && node->dw.present &&
        (node->dx.rank != node->dw.rank ||
         memcmp(node->dx.dimensions, node->dw.dimensions,
                (size_t)node->dx.rank * sizeof(node->dx.dimensions[0])) != 0))
        return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    if (node->b.present) {
        const nvk_cudnn_tensor_view *gradients[] = {
            &node->normalization_dscale, &node->normalization_dbias};
        for (size_t i = 0; i < sizeof(gradients) / sizeof(gradients[0]); ++i) {
            const nvk_cudnn_tensor_view *gradient = gradients[i];
            if (!gradient->present)
                continue;
            if (!feature_norm_storage_supported(gradient))
                return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
            if (gradient->rank != node->b.rank ||
                memcmp(gradient->dimensions, node->b.dimensions,
                       (size_t)node->b.rank * sizeof(node->b.dimensions[0])) != 0)
                return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
            if (!tensor_has_nonoverlapping_positive_strides(gradient))
                return CUDNN_STATUS_NOT_SUPPORTED_LAYOUT;
        }
    }
    if (node->b.present && !feature_norm_storage_supported(&node->b))
        return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;

    uint64_t rows = 1;
    uint64_t elements = 1;
    for (int axis = 0; axis < x->rank; ++axis) {
        uint64_t *product = (axes & (UINT32_C(1) << axis))
                                ? &elements
                                : &rows;
        uint64_t dimension = (uint64_t)x->dimensions[axis];
        if (*product > UINT32_MAX / dimension)
            return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
        *product *= dimension;
    }
    if (rows == 0 || elements == 0)
        return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    node->normalization.axes = axes;
    node->normalization.rows = (uint32_t)rows;
    node->normalization.elements = (uint32_t)elements;
    return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t validate_batchnorm_node(
    const nvk_cudnn_graph_node_view *node)
{
    const bool backward = node->op_kind == NVK_CUDNN_GRAPH_BATCHNORM_BACKWARD;
    const struct {
        const nvk_cudnn_tensor_view *view;
        bool data_shape;
        bool required;
    } tensors[] = {
        {&node->x, true, true}, {&node->y, true, true},
        {&node->normalization_dy, true, backward}, {&node->b, false, true},
        {&node->w, false, !backward}, {&node->dx, false, false}, {&node->dw, false, false},
        {&node->previous_mean, false, false}, {&node->previous_variance, false, false},
        {&node->running_mean, false, false}, {&node->running_variance, false, false},
        {&node->normalization_dscale, false, backward}, {&node->normalization_dbias, false, backward}};
    const int rank = node->x.rank;
    if (rank != 4 && rank != 5)
        return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    for (size_t i = 0; i < sizeof(tensors) / sizeof(tensors[0]); ++i) {
        const nvk_cudnn_tensor_view *tensor = tensors[i].view;
        if (!tensor->present && !tensors[i].required)
            continue;
        if (!tensor->present || tensor->rank != rank)
            return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
        if (tensor->data_type != CUDNN_DATA_FLOAT)
            return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
        if (!tensor_has_nonoverlapping_positive_strides(tensor))
            return CUDNN_STATUS_NOT_SUPPORTED_LAYOUT;
        for (int axis = 0; axis < rank; ++axis) {
            const int64_t expected =
                tensors[i].data_shape || axis == 1 ? node->x.dimensions[axis] : 1;
            if (tensor->dimensions[axis] != expected)
                return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
            if (tensor->strides[axis] > UINT32_MAX)
                return CUDNN_STATUS_NOT_SUPPORTED_LAYOUT;
        }
    }
    uint64_t elements = 1;
    for (int axis = 0; axis < rank; ++axis) {
        const uint64_t dim = (uint64_t)node->x.dimensions[axis];
        if (elements > UINT64_C(0x80000000) / dim)
            return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
        elements *= dim;
    }
    return CUDNN_STATUS_SUCCESS;
}

static bool matrix_tensor_layout_supported(
    const nvk_cudnn_tensor_view *tensor, int64_t rows, int64_t columns)
{
    if (!tensor || !tensor->present || tensor->rank < 2 ||
        tensor->rank > 4 || !nvk_cudnn_float_storage_bytes(tensor->data_type) ||
        rows <= 0 || columns <= 0 ||
        !tensor_has_nonoverlapping_positive_strides(tensor))
        return false;

    int row_axis = tensor->rank - 2;
    int column_axis = tensor->rank - 1;
    int64_t row_stride = tensor->strides[row_axis];
    int64_t column_stride = tensor->strides[column_axis];
    if (row_stride <= 0 || column_stride <= 0 ||
        row_stride > INT_MAX || column_stride > INT_MAX)
        return false;

    /* cuBLAS represents row-major or column-major matrices by one packed
     * inner axis and a leading dimension on the outer axis. The outer stride
     * may include padding, and the unit-stride axis may be either matrix axis
     * to represent a transposed view. */
    bool column_major = row_stride == 1 && column_stride >= rows;
    bool row_major = column_stride == 1 && row_stride >= columns;
    return column_major || row_major;
}

static cudnnStatus_t validate_matmul_node(nvk_cudnn_graph_node_view *node)
{
    if (!node || !node->x.present || !node->w.present || !node->y.present ||
        node->matmul.compute_type != CUDNN_DATA_FLOAT ||
        node->x.rank < 2 || node->x.rank > 4 ||
        node->w.rank != node->x.rank || node->y.rank != node->x.rank)
        return CUDNN_STATUS_NOT_SUPPORTED;

    if (!nvk_cudnn_float_storage_bytes(node->x.data_type) ||
        !nvk_cudnn_float_storage_bytes(node->w.data_type) ||
        !nvk_cudnn_float_storage_bytes(node->y.data_type) ||
        node->x.data_type != node->w.data_type ||
        (node->y.data_type != node->x.data_type &&
         node->y.data_type != CUDNN_DATA_FLOAT))
        return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;

    int rank = node->x.rank;
    int matrix_axis = rank - 2;
    int64_t m = node->x.dimensions[matrix_axis];
    int64_t k = node->x.dimensions[matrix_axis + 1];
    int64_t k_b = node->w.dimensions[matrix_axis];
    int64_t n = node->w.dimensions[matrix_axis + 1];
    if (m <= 0 || n <= 0 || k <= 0 || k_b != k ||
        node->y.dimensions[matrix_axis] != m ||
        node->y.dimensions[matrix_axis + 1] != n)
        return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    if (m > INT_MAX || n > INT_MAX || k > INT_MAX)
        return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;

    int batch_rank = rank - 2;
    int64_t batch_count = 1;
    for (int axis = 0; axis < batch_rank; ++axis) {
        int64_t a_batch = node->x.dimensions[axis];
        int64_t b_batch = node->w.dimensions[axis];
        int64_t c_batch = node->y.dimensions[axis];
        if (a_batch <= 0 || b_batch <= 0 || c_batch <= 0)
            return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
        int64_t expected = a_batch > b_batch ? a_batch : b_batch;
        if (c_batch != expected ||
            (a_batch != c_batch && a_batch != 1) ||
            (b_batch != c_batch && b_batch != 1))
            return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
        if (c_batch > INT64_MAX / batch_count)
            return CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND;
        batch_count *= c_batch;
        node->matmul.batch_dimensions[axis] = c_batch;
    }

    if (!matrix_tensor_layout_supported(&node->x, m, k) ||
        !matrix_tensor_layout_supported(&node->w, k, n) ||
        !matrix_tensor_layout_supported(&node->y, m, n))
        return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;

    node->matmul.m = m;
    node->matmul.n = n;
    node->matmul.k = k;
    node->matmul.batch_rank = batch_rank;
    node->matmul.batch_count = batch_count;
    node->alpha = 1.0f;
    node->beta = 0.0f;
    return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t validate_reduction_node(
    const nvk_cudnn_graph_node_view *node)
{
    const uint64_t max_elements = UINT64_C(0x80000000);
    if (!node || !node->x.present || !node->y.present ||
        node->x.rank < 2 || node->x.rank > 5 ||
        node->y.rank != node->x.rank ||
        !nvk_cudnn_reduce_graph_operation_supported(
            node->reduction_operation))
        return CUDNN_STATUS_NOT_SUPPORTED;
    if (!nvk_cudnn_float_storage_bytes(node->x.data_type) ||
        node->y.data_type != CUDNN_DATA_FLOAT)
        return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    if (!tensor_has_nonoverlapping_positive_strides(&node->x) ||
        !tensor_has_nonoverlapping_positive_strides(&node->y))
        return CUDNN_STATUS_NOT_SUPPORTED_LAYOUT;

    uint64_t output_elements = 1;
    uint64_t reduction_elements = 1;
    bool has_reduced_axis = false;
    for (int axis = 0; axis < node->x.rank; ++axis) {
        const int64_t input_extent = node->x.dimensions[axis];
        const int64_t output_extent = node->y.dimensions[axis];
        if (input_extent <= 0 || output_extent <= 0 ||
            input_extent > UINT32_MAX || output_extent > UINT32_MAX ||
            node->x.strides[axis] < 0 || node->y.strides[axis] < 0 ||
            node->x.strides[axis] > UINT32_MAX ||
            node->y.strides[axis] > UINT32_MAX)
            return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
        if (output_extent != input_extent && output_extent != 1)
            return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
        if (output_elements > max_elements / (uint64_t)output_extent)
            return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
        output_elements *= (uint64_t)output_extent;
        if (output_extent == 1 && input_extent > 1) {
            has_reduced_axis = true;
            if (reduction_elements > max_elements / (uint64_t)input_extent)
                return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
            reduction_elements *= (uint64_t)input_extent;
        }
    }
    if (!has_reduced_axis)
        return CUDNN_STATUS_BAD_PARAM;
    return CUDNN_STATUS_SUCCESS;
}

typedef struct nvk_sdpa_composite_op {
    cudnnBackendDescriptorType_t type;
    cudnnPointwiseMode_t mode;
    cudnnDataType_t compute_type;
    cudnnBackendDescriptor_t descriptor, x, b, t, y;
    cudnnBackendDescriptor_t m_length, n_length, k_length;
    int64_t axis;
    double rng_keep_probability;
    bool used;
} nvk_sdpa_composite_op;

#define NVK_SDPA_COMPOSITE_MAX_OPS 40

typedef struct nvk_sdpa_composite {
    nvk_sdpa_composite_op ops[NVK_SDPA_COMPOSITE_MAX_OPS];
    size_t count;
} nvk_sdpa_composite;

static bool composite_attr_is(cudnnBackendDescriptor_t descriptor,
                              cudnnBackendAttributeName_t name,
                              cudnnBackendAttributeType_t type, int expected)
{
    const void *value = NULL;
    int64_t count = 0;
    int mode = 0;
    if (get_required_attribute(descriptor, name, type, &value, &count) !=
        CUDNN_STATUS_SUCCESS || count != 1)
        return false;
    memcpy(&mode, value, sizeof(mode));
    return mode == expected;
}

static bool read_sdpa_composite_op(cudnnBackendDescriptor_t descriptor,
                                   CUcontext context, nvk_sdpa_composite_op *op)
{
    struct cudnnBackendDescriptorStruct *entry = NULL, *parameter_entry = NULL;
    if (nvk_cudnn_backend_lookup(descriptor, (cudnnBackendDescriptorType_t)-1,
                                 true, &entry) != CUDNN_STATUS_SUCCESS ||
        entry->context != context)
        return false;
    op->descriptor = descriptor;
    op->type = entry->type;
    cudnnBackendAttributeName_t x, y, b = 0, t = 0;
    cudnnBackendDescriptor_t parameters = NULL;
    switch (op->type) {
    case CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR: {
        if (get_one_descriptor(descriptor, CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR,
                               &parameters) != CUDNN_STATUS_SUCCESS ||
            nvk_cudnn_backend_lookup(parameters, CUDNN_BACKEND_POINTWISE_DESCRIPTOR,
                                     true, &parameter_entry) != CUDNN_STATUS_SUCCESS)
            return false;
        const void *mode = NULL;
        int64_t count = 0;
        if (get_required_attribute(parameters, CUDNN_ATTR_POINTWISE_MODE,
                CUDNN_TYPE_POINTWISE_MODE, &mode, &count) != CUDNN_STATUS_SUCCESS || count != 1)
            return false;
        op->mode = *(const cudnnPointwiseMode_t *)mode;
        cudnnDataType_t compute = CUDNN_DATA_FLOAT;
        switch (op->mode) {
        case CUDNN_POINTWISE_GEN_INDEX:
            if (get_scalar_int64(parameters, CUDNN_ATTR_POINTWISE_AXIS, &op->axis) != CUDNN_STATUS_SUCCESS)
                return false;
            break;
        case CUDNN_POINTWISE_CMP_LT:
        case CUDNN_POINTWISE_CMP_GE:
        case CUDNN_POINTWISE_LOGICAL_AND:
            compute = CUDNN_DATA_BOOLEAN;
            b = CUDNN_ATTR_OPERATION_POINTWISE_BDESC;
            break;
        case CUDNN_POINTWISE_BINARY_SELECT:
            t = CUDNN_ATTR_OPERATION_POINTWISE_TDESC;
            /* fall through */
        case CUDNN_POINTWISE_MUL:
        case CUDNN_POINTWISE_SUB:
        case CUDNN_POINTWISE_ADD:
            b = CUDNN_ATTR_OPERATION_POINTWISE_BDESC;
            break;
        case CUDNN_POINTWISE_EXP:
        case CUDNN_POINTWISE_IDENTITY:
            break;
        default:
            return false;
        }
        if (op->mode == CUDNN_POINTWISE_GEN_INDEX) {
            if (composite_attr_is(parameters, CUDNN_ATTR_POINTWISE_MATH_PREC,
                                  CUDNN_TYPE_DATA_TYPE, CUDNN_DATA_INT32))
                op->compute_type = CUDNN_DATA_INT32;
            else if (composite_attr_is(parameters, CUDNN_ATTR_POINTWISE_MATH_PREC,
                                       CUDNN_TYPE_DATA_TYPE, CUDNN_DATA_FLOAT))
                op->compute_type = CUDNN_DATA_FLOAT;
            else
                return false;
        } else {
            if (!composite_attr_is(parameters, CUDNN_ATTR_POINTWISE_MATH_PREC,
                                   CUDNN_TYPE_DATA_TYPE, compute))
                return false;
            op->compute_type = compute;
        }
        float alpha = 0.0f;
        if (get_optional_float(descriptor, CUDNN_ATTR_OPERATION_POINTWISE_ALPHA1,
                               1.0f, &alpha) != CUDNN_STATUS_SUCCESS || alpha != 1.0f ||
            get_optional_float(descriptor, CUDNN_ATTR_OPERATION_POINTWISE_ALPHA2,
                               1.0f, &alpha) != CUDNN_STATUS_SUCCESS || alpha != 1.0f)
            return false;
        x = CUDNN_ATTR_OPERATION_POINTWISE_XDESC;
        y = CUDNN_ATTR_OPERATION_POINTWISE_YDESC;
        for (size_t i = 0; i < entry->attribute_count; ++i) {
            const cudnnBackendAttributeName_t name = entry->attributes[i].name;
            if (name != x && name != b && name != t && name != y &&
                name != CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR &&
                name != CUDNN_ATTR_OPERATION_POINTWISE_ALPHA1 &&
                name != CUDNN_ATTR_OPERATION_POINTWISE_ALPHA2)
                return false;
        }
        break;
    }
    case CUDNN_BACKEND_OPERATION_RNG_DESCRIPTOR: {
        if (get_one_descriptor(descriptor, CUDNN_ATTR_OPERATION_RNG_DESC,
                               &parameters) != CUDNN_STATUS_SUCCESS ||
            nvk_cudnn_backend_lookup(parameters, CUDNN_BACKEND_RNG_DESCRIPTOR,
                                     true, &parameter_entry) != CUDNN_STATUS_SUCCESS ||
            !composite_attr_is(parameters, CUDNN_ATTR_RNG_DISTRIBUTION,
                               CUDNN_TYPE_RNG_DISTRIBUTION, CUDNN_RNG_DISTRIBUTION_BERNOULLI))
            return false;
        const void *probability = NULL;
        int64_t count = 0;
        if (get_required_attribute(parameters, CUDNN_ATTR_RNG_BERNOULLI_DIST_PROBABILITY,
                CUDNN_TYPE_DOUBLE, &probability, &count) != CUDNN_STATUS_SUCCESS || count != 1)
            return false;
        const double keep = *(const double *)probability;
        op->rng_keep_probability = keep;
        const float float_keep = (float)keep;
        if (!(keep > 0.0 && keep <= 1.0) || !isfinite(float_keep) ||
            float_keep <= 0.0f || 1.0f - float_keep == 1.0f)
            return false;
        x = CUDNN_ATTR_OPERATION_RNG_SEED;
        b = CUDNN_ATTR_OPERATION_RNG_OFFSET_DESC;
        y = CUDNN_ATTR_OPERATION_RNG_YDESC;
        break;
    }
    case CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR:
        if (get_one_descriptor(descriptor, CUDNN_ATTR_OPERATION_REDUCTION_DESC,
                               &parameters) != CUDNN_STATUS_SUCCESS ||
            nvk_cudnn_backend_lookup(parameters, CUDNN_BACKEND_REDUCTION_DESCRIPTOR,
                                     true, &parameter_entry) != CUDNN_STATUS_SUCCESS ||
            !composite_attr_is(parameters, CUDNN_ATTR_REDUCTION_OPERATOR,
                               CUDNN_TYPE_REDUCTION_OPERATOR_TYPE, CUDNN_REDUCE_TENSOR_ADD) ||
            !composite_attr_is(parameters, CUDNN_ATTR_REDUCTION_COMP_TYPE,
                               CUDNN_TYPE_DATA_TYPE, CUDNN_DATA_FLOAT))
            return false;
        x = CUDNN_ATTR_OPERATION_REDUCTION_XDESC;
        y = CUDNN_ATTR_OPERATION_REDUCTION_YDESC;
        break;
    case CUDNN_BACKEND_OPERATION_DIAGONAL_BAND_MASK_DESCRIPTOR: {
        const void *mode = NULL;
        int64_t count = 0;
        if (get_required_attribute(descriptor, CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_COMPARISON_MODE,
                CUDNN_TYPE_POINTWISE_MODE, &mode, &count) != CUDNN_STATUS_SUCCESS || count != 1)
            return false;
        op->mode = *(const cudnnPointwiseMode_t *)mode;
        x = CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_XDESC;
        b = CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_BDESC;
        y = CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_YDESC;
        break;
    }
    case CUDNN_BACKEND_OPERATION_RESHAPE_DESCRIPTOR: {
        const void *mode = NULL;
        int64_t count = 0;
        const cudnnStatus_t status = nvk_cudnn_backend_get_attribute_data(
            descriptor, CUDNN_ATTR_OPERATION_RESHAPE_MODE, CUDNN_TYPE_RESHAPE_MODE,
            &mode, &count);
        if (status != CUDNN_STATUS_NOT_SUPPORTED &&
            (status != CUDNN_STATUS_SUCCESS || !mode || count != 1 ||
             *(const cudnnBackendReshapeMode_t *)mode != CUDNN_RESHAPE_VIEW_ONLY))
            return false;
        x = CUDNN_ATTR_OPERATION_RESHAPE_XDESC;
        y = CUDNN_ATTR_OPERATION_RESHAPE_YDESC;
        break;
    }
    case CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR: {
        nvk_cudnn_matmul_view matmul = {0};
        if (get_one_descriptor(descriptor, CUDNN_ATTR_OPERATION_MATMUL_DESC,
                               &parameters) != CUDNN_STATUS_SUCCESS ||
            read_matmul(parameters, &matmul) != CUDNN_STATUS_SUCCESS ||
            matmul.compute_type != CUDNN_DATA_FLOAT)
            return false;
        cudnnBackendDescriptor_t *lengths[] = {&op->m_length, &op->n_length, &op->k_length};
        for (size_t i = 0; i < sizeof(lengths) / sizeof(lengths[0]); ++i) {
            const cudnnStatus_t status = get_one_descriptor(
                descriptor, (cudnnBackendAttributeName_t)(CUDNN_ATTR_OPERATION_MATMUL_GEMM_M_OVERRIDE_DESC + i),
                lengths[i]);
            if (status != CUDNN_STATUS_SUCCESS && status != CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED)
                return false;
        }
        x = CUDNN_ATTR_OPERATION_MATMUL_ADESC;
        b = CUDNN_ATTR_OPERATION_MATMUL_BDESC;
        y = CUDNN_ATTR_OPERATION_MATMUL_CDESC;
        break;
    }
    default:
        return false;
    }
    return get_one_descriptor(descriptor, x, &op->x) == CUDNN_STATUS_SUCCESS &&
           get_one_descriptor(descriptor, y, &op->y) == CUDNN_STATUS_SUCCESS &&
           (!b || get_one_descriptor(descriptor, b, &op->b) == CUDNN_STATUS_SUCCESS) &&
           (!t || get_one_descriptor(descriptor, t, &op->t) == CUDNN_STATUS_SUCCESS);
}

static nvk_sdpa_composite_op *take_sdpa_composite(
    nvk_sdpa_composite *graph, cudnnBackendDescriptorType_t type, cudnnPointwiseMode_t mode,
    cudnnBackendDescriptor_t x, cudnnBackendDescriptor_t b, cudnnBackendDescriptor_t y)
{
    nvk_sdpa_composite_op *match = NULL;
    for (size_t i = 0; i < graph->count; ++i) {
        nvk_sdpa_composite_op *op = &graph->ops[i];
        if (!op->used && op->type == type &&
            (type != CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR || mode == op->mode) &&
            (!x || x == op->x) && (!b || b == op->b) && (!y || y == op->y)) {
            if (match)
                return NULL;
            match = op;
        }
    }
    if (match)
        match->used = true;
    return match;
}

static nvk_sdpa_composite_op *take_sdpa_composite_softmax_exp(
    nvk_sdpa_composite *graph, cudnnBackendDescriptorType_t type)
{
    nvk_sdpa_composite_op *match = NULL;
    for (size_t i = 0; i < graph->count; ++i) {
        nvk_sdpa_composite_op *exp = &graph->ops[i];
        if (exp->used || exp->type != type || exp->mode != CUDNN_POINTWISE_EXP)
            continue;
        bool has_probability_consumer = false;
        for (size_t j = 0; j < graph->count; ++j) {
            const nvk_sdpa_composite_op *consumer = &graph->ops[j];
            if (!consumer->used && consumer->type == CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR &&
                consumer->mode == CUDNN_POINTWISE_MUL && consumer->b == exp->y) {
                has_probability_consumer = true;
                break;
            }
        }
        if (!has_probability_consumer)
            continue;
        if (match)
            return NULL;
        match = exp;
    }
    if (match)
        match->used = true;
    return match;
}

static const nvk_sdpa_composite_op *find_sdpa_composite_producer(
    const nvk_sdpa_composite *graph, cudnnBackendDescriptor_t output)
{
    const nvk_sdpa_composite_op *match = NULL;
    for (size_t i = 0; i < graph->count; ++i) {
        const nvk_sdpa_composite_op *op = &graph->ops[i];
        if (op->used || !output || op->y != output)
            continue;
        if (match)
            return NULL;
        match = op;
    }
    return match;
}

static bool sdpa_virtual_tensor(cudnnBackendDescriptor_t tensor, cudnnDataType_t type,
                               const int64_t dimensions[4])
{
    if (type == CUDNN_DATA_BOOLEAN) {
        bool is_virtual = false;
        const void *values = NULL;
        int64_t count = 0;
        return get_optional_boolean(tensor, CUDNN_ATTR_TENSOR_IS_VIRTUAL, false, &is_virtual) ==
                   CUDNN_STATUS_SUCCESS && is_virtual &&
               composite_attr_is(tensor, CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, type) &&
               get_required_attribute(tensor, CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64,
                                      &values, &count) == CUDNN_STATUS_SUCCESS && count == 4 &&
               memcmp(values, dimensions, 4 * sizeof(*dimensions)) == 0;
    }
    nvk_cudnn_tensor_view view = {0};
    return read_tensor(tensor, type == CUDNN_DATA_INT32, true, &view) == CUDNN_STATUS_SUCCESS &&
           view.is_virtual && view.data_type == type &&
           sdpa_shape(&view, dimensions[0], dimensions[1], dimensions[2], dimensions[3]);
}

static bool sdpa_composite_transpose(const nvk_sdpa_composite_op *op, cudnnDataType_t type,
                                     bool allow_padded_source)
{
    nvk_cudnn_tensor_view x = {0}, y = {0};
    if (read_tensor(op->x, false, true, &x) != CUDNN_STATUS_SUCCESS ||
        read_tensor(op->y, false, true, &y) != CUDNN_STATUS_SUCCESS ||
        x.rank != 4 || !y.is_virtual || y.data_type != type ||
        !sdpa_shape(&y, x.dimensions[0], x.dimensions[1], x.dimensions[3], x.dimensions[2]))
        return false;
    if (y.strides[0] == x.strides[0] && y.strides[1] == x.strides[1] &&
        y.strides[2] == x.strides[3] && y.strides[3] == x.strides[2])
        return true;

    // Frontend compacts the padded virtual dropout probabilities when transposing them for dV.
    return allow_padded_source && x.strides[3] == 1 && x.strides[2] >= x.dimensions[3] &&
           y.strides[2] == 1 && y.strides[3] == y.dimensions[2] &&
           y.strides[1] / y.strides[3] == y.dimensions[3] && y.strides[1] % y.strides[3] == 0 &&
           y.strides[0] / y.strides[1] == y.dimensions[1] && y.strides[0] % y.strides[1] == 0;
}

static bool sdpa_composite_unique_uids(const nvk_sdpa_composite *graph)
{
    struct tensor_uid {
        cudnnBackendDescriptor_t descriptor;
        int64_t uid;
    } seen[NVK_SDPA_COMPOSITE_MAX_OPS * 4];
    size_t size = 0;
    for (size_t i = 0; i < graph->count; ++i) {
        const nvk_sdpa_composite_op *op = &graph->ops[i];
        const cudnnBackendDescriptor_t endpoints[] = {op->x, op->b, op->y, op->t};
        for (size_t j = 0; j < sizeof(endpoints) / sizeof(endpoints[0]); ++j) {
            if (!endpoints[j])
                continue;
            int64_t uid = 0;
            if (get_scalar_int64(endpoints[j], CUDNN_ATTR_TENSOR_UNIQUE_ID, &uid) != CUDNN_STATUS_SUCCESS)
                return false;
            for (size_t k = 0; k < size; ++k)
                if (seen[k].uid == uid && seen[k].descriptor != endpoints[j])
                    return false;
            if (j == 2)
                for (size_t k = 0; k < i; ++k)
                    if (graph->ops[k].y == endpoints[j])
                        return false;
            seen[size++] = (struct tensor_uid){endpoints[j], uid};
        }
    }
    return true;
}

static bool read_sdpa_composite_band(const nvk_sdpa_composite_op *op,
                                     nvk_cudnn_sdpa_band_view *view, bool left)
{
    cudnnBackendDescriptor_t descriptors[4] = {0};
    if (read_sdpa_band_inputs(op->descriptor, left, descriptors) != CUDNN_STATUS_SUCCESS)
        return false;
    nvk_cudnn_tensor_view *tensors[] = {&view->fill, &view->bound, &view->seq_q, &view->seq_kv};
    for (size_t i = 0; i < sizeof(tensors) / sizeof(tensors[0]); ++i) {
        if (!descriptors[i])
            continue;
        const bool integer = i >= 2 || (i == 1 &&
            composite_attr_is(descriptors[i], CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, CUDNN_DATA_INT32));
        if (read_tensor(descriptors[i], integer, false, tensors[i]) != CUDNN_STATUS_SUCCESS ||
            tensors[i]->is_virtual)
            return false;
    }
    return true;
}

typedef struct nvk_sdpa_padding_match {
    const nvk_sdpa_composite_op *select, *mask;
    const nvk_sdpa_composite_op *limits[2], *indices[2];
} nvk_sdpa_padding_match;

static bool read_sdpa_composite_padding(nvk_sdpa_composite *graph, nvk_sdpa_padding_match *padding)
{
    const cudnnBackendDescriptorType_t pw = CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR;
    padding->mask = take_sdpa_composite(graph, pw, CUDNN_POINTWISE_LOGICAL_AND,
                                       NULL, NULL, padding->select->t);
    if (!padding->mask)
        return false;
    const cudnnBackendDescriptor_t limits[] = {padding->mask->x, padding->mask->b};
    for (size_t i = 0; i < sizeof(limits) / sizeof(limits[0]); ++i) {
        padding->limits[i] = take_sdpa_composite(graph, pw, CUDNN_POINTWISE_CMP_LT,
                                                 NULL, NULL, limits[i]);
        if (!padding->limits[i])
            return false;
        padding->indices[i] = take_sdpa_composite(graph, pw, CUDNN_POINTWISE_GEN_INDEX,
                                                 padding->select->x, NULL, padding->limits[i]->x);
        if (!padding->indices[i] || padding->indices[i]->axis != (int64_t)i + 2 ||
            padding->indices[i]->compute_type != CUDNN_DATA_INT32)
            return false;
    }
    return true;
}

static bool read_sdpa_composite_causal(nvk_sdpa_composite *graph,
                                       const nvk_sdpa_composite_op *select,
                                       nvk_cudnn_graph_node_view *node)
{
    const cudnnBackendDescriptorType_t pw = CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR;
    if (!select || select->type != pw || select->mode != CUDNN_POINTWISE_BINARY_SELECT ||
        !select->x || !select->b || !select->t || !select->y)
        return false;

    const nvk_sdpa_composite_op *compare = take_sdpa_composite(
        graph, pw, CUDNN_POINTWISE_CMP_GE, NULL, NULL, select->t);
    if (!compare)
        return false;
    const nvk_sdpa_composite_op *row = take_sdpa_composite(
        graph, pw, CUDNN_POINTWISE_GEN_INDEX, select->x, NULL, compare->x);
    const nvk_sdpa_composite_op *column = take_sdpa_composite(
        graph, pw, CUDNN_POINTWISE_GEN_INDEX, select->x, NULL, compare->b);
    if (!row || !column || row == column || row->axis != 2 || column->axis != 3 ||
        row->compute_type != CUDNN_DATA_FLOAT || column->compute_type != CUDNN_DATA_FLOAT)
        return false;

    nvk_cudnn_tensor_view score = {0}, fill = {0};
    if (read_tensor(select->x, false, false, &score) != CUDNN_STATUS_SUCCESS ||
        score.rank != 4 || score.data_type != CUDNN_DATA_FLOAT || !score.is_virtual ||
        read_tensor(select->b, false, false, &fill) != CUDNN_STATUS_SUCCESS ||
        !fill.is_by_value || fill.is_virtual || fill.data_type != CUDNN_DATA_FLOAT)
        return false;
    const int64_t *dims = score.dimensions;
    if (!sdpa_virtual_tensor(select->y, CUDNN_DATA_FLOAT, dims) ||
        !sdpa_virtual_tensor(row->y, CUDNN_DATA_INT32, dims) ||
        !sdpa_virtual_tensor(column->y, CUDNN_DATA_INT32, dims) ||
        !sdpa_virtual_tensor(compare->y, CUDNN_DATA_BOOLEAN, dims))
        return false;

    /* Frontend 1.12 encodes the top-left causal band as row >= column, then
       selects score or -Inf. Normalize that exact predicate to right bound 0. */
    node->sdpa_bands[NVK_SDPA_BAND_RIGHT].fill = fill;
    return true;
}

static bool sdpa_composite_matmul_limits(const nvk_sdpa_composite_op *op,
                                        cudnnBackendDescriptor_t m, cudnnBackendDescriptor_t n,
                                        cudnnBackendDescriptor_t k)
{
    return op->m_length == m && op->n_length == n && op->k_length == k;
}

static bool match_sdpa_composite(nvk_sdpa_composite *graph, nvk_cudnn_graph_node_view *node)
{
    const cudnnBackendDescriptorType_t pw = CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR;
    const cudnnBackendDescriptorType_t mm = CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR;
    const cudnnBackendDescriptorType_t reduce = CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR;
    const cudnnBackendDescriptorType_t reshape = CUDNN_BACKEND_OPERATION_RESHAPE_DESCRIPTOR;
    const nvk_sdpa_composite_op *exp = take_sdpa_composite_softmax_exp(graph, pw);
    if (!exp)
        return false;
    const nvk_sdpa_composite_op *bands[NVK_SDPA_BAND_SIDES] = {0};
    cudnnBackendDescriptor_t shifted_score = exp->x;
    for (size_t i = 0; i < NVK_SDPA_BAND_SIDES; ++i) {
        const nvk_sdpa_composite_op *band = take_sdpa_composite(
            graph, CUDNN_BACKEND_OPERATION_DIAGONAL_BAND_MASK_DESCRIPTOR, 0, NULL, NULL, shifted_score);
        if (!band)
            break;
        const size_t side = band->mode == CUDNN_POINTWISE_CMP_GT ? NVK_SDPA_BAND_LEFT : NVK_SDPA_BAND_RIGHT;
        if (bands[side])
            return false;
        bands[side] = band;
        shifted_score = band->x;
    }
    nvk_sdpa_padding_match padding = {0};
    const nvk_sdpa_composite_op *mask_select = take_sdpa_composite(
        graph, pw, CUDNN_POINTWISE_BINARY_SELECT, NULL, NULL, shifted_score);
    cudnnBackendDescriptor_t seq_q = NULL, seq_kv = NULL;
    if (mask_select) {
        const nvk_sdpa_composite_op *predicate =
            find_sdpa_composite_producer(graph, mask_select->t);
        if (predicate && predicate->type == pw && predicate->mode == CUDNN_POINTWISE_CMP_GE) {
            if (bands[NVK_SDPA_BAND_RIGHT] ||
                !read_sdpa_composite_causal(graph, mask_select, node))
                return false;
            shifted_score = mask_select->x;
        } else {
            padding.select = mask_select;
            if (!read_sdpa_composite_padding(graph, &padding))
                return false;
            shifted_score = padding.select->x;
            seq_q = padding.limits[0]->b;
            seq_kv = padding.limits[1]->b;
        }
    }
    const nvk_sdpa_composite_op *sub_stats = take_sdpa_composite(
        graph, pw, CUDNN_POINTWISE_SUB, NULL, NULL, shifted_score);
    const nvk_sdpa_composite_op *score_add = sub_stats ? take_sdpa_composite(
        graph, pw, CUDNN_POINTWISE_ADD, NULL, NULL, sub_stats->x) : NULL;
    const cudnnBackendDescriptor_t qk_score = score_add ? score_add->x :
        (sub_stats ? sub_stats->x : NULL);
    const nvk_sdpa_composite_op *rng = take_sdpa_composite(
        graph, CUDNN_BACKEND_OPERATION_RNG_DESCRIPTOR, 0, NULL, NULL, NULL);
    const nvk_sdpa_composite_op *masked_probability = rng ? take_sdpa_composite(
        graph, pw, CUDNN_POINTWISE_MUL, exp->y, rng->y, NULL) : NULL;
    const nvk_sdpa_composite_op *dropout_probability = masked_probability ? take_sdpa_composite(
        graph, pw, CUDNN_POINTWISE_MUL, masked_probability->y, NULL, NULL) : NULL;
    if (rng && !dropout_probability)
        return false;
    const nvk_sdpa_composite_op *weighted_dp = take_sdpa_composite(
        graph, pw, CUDNN_POINTWISE_MUL, NULL, exp->y, NULL);
    if (!sub_stats || !weighted_dp)
        return false;
    const nvk_sdpa_composite_op *score_scale = take_sdpa_composite(
        graph, pw, CUDNN_POINTWISE_MUL, NULL, NULL, qk_score);
    const nvk_sdpa_composite_op *qk = take_sdpa_composite(
        graph, mm, 0, NULL, NULL, score_scale ? score_scale->x : qk_score);
    const nvk_sdpa_composite_op *sub_delta = take_sdpa_composite(
        graph, pw, CUDNN_POINTWISE_SUB, NULL, NULL, weighted_dp->x);
    if (!qk || !sub_delta)
        return false;
    const nvk_sdpa_composite_op *masked_dp = rng ? take_sdpa_composite(
        graph, pw, CUDNN_POINTWISE_MUL, NULL, rng->y, sub_delta->x) : NULL;
    if (rng && !masked_dp)
        return false;
    const nvk_sdpa_composite_op *dov = take_sdpa_composite(
        graph, mm, 0, NULL, NULL, masked_dp ? masked_dp->x : sub_delta->x);
    const nvk_sdpa_composite_op *delta_scale = take_sdpa_composite(
        graph, pw, CUDNN_POINTWISE_MUL, NULL, NULL, sub_delta->b);
    if (!dov || !delta_scale)
        return false;
    const nvk_sdpa_composite_op *delta_sum = take_sdpa_composite(
        graph, reduce, 0, NULL, NULL, delta_scale->x);
    const nvk_sdpa_composite_op *delta_product = delta_sum ? take_sdpa_composite(
        graph, pw, CUDNN_POINTWISE_MUL, dov->x, NULL, delta_sum->x) : NULL;
    const nvk_sdpa_composite_op *dropout_ds = rng ? take_sdpa_composite(
        graph, pw, CUDNN_POINTWISE_MUL, weighted_dp->y, dropout_probability->b, NULL) : weighted_dp;
    if (!dropout_ds)
        return false;
    const nvk_sdpa_composite_op *ds = score_scale ? take_sdpa_composite(
        graph, pw, CUDNN_POINTWISE_MUL, dropout_ds->y, score_scale->b, NULL) : dropout_ds;
    if (!delta_product || !ds)
        return false;

    const nvk_sdpa_composite_op *pt = take_sdpa_composite(
        graph, reshape, 0, dropout_probability ? dropout_probability->y : exp->y, NULL, NULL);
    const nvk_sdpa_composite_op *dst = take_sdpa_composite(graph, reshape, 0, ds->y, NULL, NULL);
    const nvk_sdpa_composite_op *kt = take_sdpa_composite(graph, reshape, 0, qk->b, NULL, NULL);
    if (!pt || !dst || !kt)
        return false;

    const nvk_sdpa_composite_op *dq = take_sdpa_composite(graph, mm, 0, ds->y, kt->y, NULL);
    const nvk_sdpa_composite_op *dk = take_sdpa_composite(graph, mm, 0, dst->y, qk->x, NULL);
    const nvk_sdpa_composite_op *dv = take_sdpa_composite(graph, mm, 0, pt->y, dov->x, NULL);
    if (!dq || !dk || !dv ||
        !sdpa_composite_matmul_limits(qk, seq_q, seq_kv, NULL) ||
        !sdpa_composite_matmul_limits(dov, seq_q, seq_kv, NULL) ||
        !sdpa_composite_matmul_limits(dq, seq_q, NULL, seq_kv) ||
        !sdpa_composite_matmul_limits(dk, seq_kv, NULL, seq_q) ||
        !sdpa_composite_matmul_limits(dv, seq_kv, NULL, seq_q))
        return false;

    const nvk_sdpa_composite_op *write_dq = take_sdpa_composite(
        graph, pw, CUDNN_POINTWISE_IDENTITY, dq->y, NULL, NULL);
    const nvk_sdpa_composite_op *reduce_k = take_sdpa_composite(graph, reduce, 0, dk->y, NULL, NULL);
    const nvk_sdpa_composite_op *reduce_v = take_sdpa_composite(graph, reduce, 0, dv->y, NULL, NULL);
    const nvk_sdpa_composite_op *reduce_bias = score_add ? take_sdpa_composite(
        graph, reduce, 0, dropout_ds->y, NULL, NULL) : NULL;
    const nvk_sdpa_composite_op *sink_sub = take_sdpa_composite(
        graph, pw, CUDNN_POINTWISE_SUB, NULL, sub_stats->b, NULL);
    const nvk_sdpa_composite_op *sink_exp = sink_sub ? take_sdpa_composite(
        graph, pw, CUDNN_POINTWISE_EXP, sink_sub->y, NULL, NULL) : NULL;
    const nvk_sdpa_composite_op *sink_product = sink_exp ? take_sdpa_composite(
        graph, pw, CUDNN_POINTWISE_MUL, sink_exp->y, delta_sum->y, NULL) : NULL;
    const nvk_sdpa_composite_op *sink_reduction = sink_product ? take_sdpa_composite(
        graph, reduce, 0, sink_product->y, NULL, NULL) : NULL;
    if (sink_sub && !sink_reduction)
        return false;
    for (size_t i = 0; i < graph->count; ++i)
        if (!graph->ops[i].used)
            return false;

    const struct {
        cudnnBackendDescriptor_t desc;
        nvk_cudnn_tensor_view *tensor;
    } bindings[] = {
        {qk->x, &node->x}, {qk->b, &node->b}, {dov->b, &node->w},
        {delta_product->b, &node->y}, {dov->x, &node->sdpa_dout},
        {sub_stats->b, &node->sdpa_stats}, {score_scale ? score_scale->b : NULL, &node->sdpa_scale},
        {score_add ? score_add->b : NULL, &node->sdpa_bias},
        {write_dq ? write_dq->y : dq->y, &node->sdpa_dq},
        {reduce_k ? reduce_k->y : dk->y, &node->sdpa_dk},
        {reduce_v ? reduce_v->y : dv->y, &node->sdpa_dv},
        {reduce_bias ? reduce_bias->y : NULL, &node->sdpa_dbias},
        {delta_scale->b, &node->sdpa_composite_one},
        {delta_scale->y, &node->sdpa_composite_delta},
        {write_dq ? dq->y : NULL, &node->sdpa_composite_dq_accum},
        {padding.select ? padding.select->b : NULL, &node->sdpa_composite_padding_fill},
        {seq_q, &node->sdpa_seq_q}, {seq_kv, &node->sdpa_seq_kv},
        {rng ? rng->x : NULL, &node->sdpa_dropout_seed},
        {rng ? rng->b : NULL, &node->sdpa_dropout_offset},
        {dropout_probability ? dropout_probability->b : NULL, &node->sdpa_composite_dropout_scale},
        {sink_sub ? sink_sub->x : NULL, &node->sdpa_sink},
        {sink_reduction ? sink_reduction->y : NULL, &node->sdpa_dsink}};
    for (size_t i = 0; i < sizeof(bindings) / sizeof(bindings[0]); ++i) {
        if (!bindings[i].desc)
            continue;
        nvk_cudnn_tensor_view *tensor = bindings[i].tensor;
        const bool integer_tensor = tensor == &node->sdpa_seq_q || tensor == &node->sdpa_seq_kv ||
            tensor == &node->sdpa_dropout_seed || tensor == &node->sdpa_dropout_offset;
        if (read_tensor(bindings[i].desc, integer_tensor, true, tensor) != CUDNN_STATUS_SUCCESS ||
            tensor->is_virtual ||
            (tensor->is_by_value && tensor != &node->sdpa_scale && tensor != &node->sdpa_composite_one &&
             tensor != &node->sdpa_composite_padding_fill &&
             tensor != &node->sdpa_composite_dropout_scale))
            return false;
        const void *ragged = NULL;
        int64_t count = 0;
        if (nvk_cudnn_backend_get_attribute_data(bindings[i].desc, CUDNN_ATTR_TENSOR_RAGGED_OFFSET_DESC,
                CUDNN_TYPE_BACKEND_DESCRIPTOR, &ragged, &count) != CUDNN_STATUS_NOT_SUPPORTED)
            return false;
    }
    const nvk_cudnn_tensor_view *data[] = {
        &node->x, &node->b, &node->w, &node->y, &node->sdpa_dout};
    const cudnnDataType_t storage = node->x.data_type;
    for (size_t i = 0; i < sizeof(data) / sizeof(data[0]); ++i)
        if (data[i]->rank != 4 || data[i]->data_type != storage)
            return false;

    const int64_t batch = node->x.dimensions[0], heads = node->x.dimensions[1];
    const int64_t sq = node->x.dimensions[2], skv = node->b.dimensions[3];
    const int64_t dqk = node->x.dimensions[3], width = node->w.dimensions[2];
    const int64_t score_dims[] = {batch, heads, sq, skv};
    const int64_t q_stats_dims[] = {batch, heads, sq, 1};
    const int64_t output_dims[] = {batch, heads, sq, width};
    const int64_t partial_dk[] = {batch, heads, skv, dqk};
    const int64_t partial_dv[] = {batch, heads, skv, width};
    if (sink_sub) {
        const cudnnBackendDescriptor_t sink_row_values[] = {
            sink_sub->y, sink_exp->y, sink_product->y};
        for (size_t i = 0; i < sizeof(sink_row_values) / sizeof(sink_row_values[0]); ++i)
            if (!sdpa_virtual_tensor(sink_row_values[i], CUDNN_DATA_FLOAT, q_stats_dims))
                return false;
    }
    const cudnnBackendDescriptor_t scores[] = {
        qk->y, sub_stats->y, exp->y, dov->y, sub_delta->y, weighted_dp->y,
        score_scale ? score_scale->y : NULL, score_add ? score_add->y : NULL, ds->y,
        masked_probability ? masked_probability->y : NULL,
        dropout_probability ? dropout_probability->y : NULL,
        masked_dp ? masked_dp->y : NULL, dropout_ds->y};
    for (size_t i = 0; i < sizeof(scores) / sizeof(scores[0]); ++i)
        if (scores[i] && !sdpa_virtual_tensor(scores[i], CUDNN_DATA_FLOAT, score_dims))
            return false;
    if (rng) {
        nvk_cudnn_tensor_view dump = {0};
        if (read_tensor(rng->y, false, false, &dump) != CUDNN_STATUS_SUCCESS ||
            !sdpa_shape(&dump, batch, heads, sq, skv) || dump.is_by_value)
            return false;
        if (!dump.is_virtual)
            node->sdpa_dropout_dump = dump;
        node->rng_keep_probability = rng->rng_keep_probability;
        node->sdpa_dropout_probability = 1.0f - (float)rng->rng_keep_probability;
    }
    for (size_t i = 0; i < NVK_SDPA_BAND_SIDES; ++i) {
        if (bands[i] &&
            (!sdpa_virtual_tensor(bands[i]->y, CUDNN_DATA_FLOAT, score_dims) ||
             !read_sdpa_composite_band(bands[i], &node->sdpa_bands[i], i == NVK_SDPA_BAND_LEFT)))
            return false;
    }
    if (padding.select) {
        if (!sdpa_virtual_tensor(padding.select->y, CUDNN_DATA_FLOAT, score_dims) ||
            !sdpa_virtual_tensor(padding.mask->y, CUDNN_DATA_BOOLEAN, score_dims))
            return false;
        for (size_t i = 0; i < 2; ++i) {
            if (!sdpa_virtual_tensor(padding.indices[i]->y, CUDNN_DATA_INT32, score_dims) ||
                !sdpa_virtual_tensor(padding.limits[i]->y, CUDNN_DATA_BOOLEAN, score_dims))
                return false;
        }
    }
    if (!sdpa_virtual_tensor(delta_product->y, CUDNN_DATA_FLOAT, output_dims) ||
        !sdpa_virtual_tensor(delta_sum->y, CUDNN_DATA_FLOAT, q_stats_dims) ||
        !sdpa_composite_transpose(pt, storage, rng != NULL) ||
        !sdpa_composite_transpose(dst, storage, false) ||
        !sdpa_composite_transpose(kt, CUDNN_DATA_FLOAT, false) ||
        (reduce_k != NULL) != (node->b.dimensions[1] != heads) ||
        (reduce_v != NULL) != (node->w.dimensions[1] != heads) ||
        (reduce_k && !sdpa_virtual_tensor(dk->y, storage, partial_dk)) ||
        (reduce_v && !sdpa_virtual_tensor(dv->y, storage, partial_dv)))
        return false;

    for (size_t i = 0; i < 2; ++i) {
        nvk_cudnn_tensor_view *tensor = i == 0 ? &node->b : &node->w;
        const int64_t dim = tensor->dimensions[2], stride = tensor->strides[2];
        tensor->dimensions[2] = tensor->dimensions[3];
        tensor->strides[2] = tensor->strides[3];
        tensor->dimensions[3] = dim;
        tensor->strides[3] = stride;
    }
    node->op_kind = NVK_CUDNN_GRAPH_SDPA_BACKWARD;
    return sdpa_composite_unique_uids(graph);
}

static bool read_sdpa_composite_graph(const cudnnBackendDescriptor_t *operations,
                                      size_t count, CUcontext context,
                                      nvk_cudnn_graph_node_view *node)
{
    /* Match every input, output and operation before substituting the fused
       kernel. Graphs outside this pattern use normal compilation. */
    if (count < 15 || count > NVK_SDPA_COMPOSITE_MAX_OPS)
        return false;
    nvk_sdpa_composite graph = {.count = count};
    for (size_t i = 0; i < count; ++i)
        if (!read_sdpa_composite_op(operations[i], context, &graph.ops[i]))
            return false;
    return match_sdpa_composite(&graph, node);
}

static cudnnStatus_t get_graph_for_descriptor(
    cudnnBackendDescriptor_t descriptor,
    cudnnBackendAttributeName_t graph_attribute,
    nvk_compiled_graph **graph_out,
    cudnnBackendDescriptor_t *graph_descriptor_out)
{
    cudnnBackendDescriptor_t graph_descriptor = NULL;
    cudnnStatus_t status = get_one_descriptor(descriptor, graph_attribute,
                                              &graph_descriptor);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    struct cudnnBackendDescriptorStruct *graph_entry = NULL;
    status = nvk_cudnn_backend_lookup(graph_descriptor,
                                      CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR,
                                      true, &graph_entry);
    if (status != CUDNN_STATUS_SUCCESS || !graph_entry->implementation_data)
        return CUDNN_STATUS_BAD_PARAM;
    *graph_out = (nvk_compiled_graph *)graph_entry->implementation_data;
    if (graph_descriptor_out)
        *graph_descriptor_out = graph_descriptor;
    return CUDNN_STATUS_SUCCESS;
}

static bool candidate_tensor_shape_equal(const nvk_graph_tensor *a,
                                         const nvk_graph_tensor *b)
{
    if (!a || !b || a->view.rank != b->view.rank ||
        a->view.data_type != b->view.data_type)
        return false;
    for (int axis = 0; axis < a->view.rank; ++axis)
        if (a->view.dimensions[axis] != b->view.dimensions[axis])
            return false;
    return true;
}

static bool candidate_tensor_dimensions_equal(const nvk_graph_tensor *a,
                                               const nvk_graph_tensor *b)
{
    if (!a || !b || a->view.rank != b->view.rank)
        return false;
    for (int axis = 0; axis < a->view.rank; ++axis)
        if (a->view.dimensions[axis] != b->view.dimensions[axis])
            return false;
    return true;
}

static bool candidate_is_last_axis_row_reduction(
    const nvk_execution_candidate *candidate, const nvk_graph_node *node,
    cudnnReduceTensorOp_t operation)
{
    if (!candidate || !node ||
        node->view.op_kind != NVK_CUDNN_GRAPH_REDUCTION ||
        node->view.reduction_operation != operation)
        return false;
    const int x_index = node->tensor_indices[NVK_CUDNN_GRAPH_X];
    const int y_index = node->tensor_indices[NVK_CUDNN_GRAPH_Y];
    if (x_index < 0 || y_index < 0 ||
        (size_t)x_index >= candidate->tensor_count ||
        (size_t)y_index >= candidate->tensor_count)
        return false;
    const nvk_graph_tensor *x = &candidate->tensors[x_index];
    const nvk_graph_tensor *y = &candidate->tensors[y_index];
    if (x->view.rank < 3 || x->view.rank > 4 ||
        y->view.rank != x->view.rank ||
        x->view.data_type != CUDNN_DATA_FLOAT ||
        y->view.data_type != CUDNN_DATA_FLOAT ||
        x->view.dimensions[x->view.rank - 1] <= 1 ||
        y->view.dimensions[y->view.rank - 1] != 1)
        return false;
    for (int axis = 0; axis < x->view.rank - 1; ++axis)
        if (x->view.dimensions[axis] != y->view.dimensions[axis])
            return false;
    return true;
}

static bool candidate_score_path_reaches_matmul(
    const nvk_execution_candidate *candidate, int tensor_index,
    const nvk_graph_tensor *score, unsigned int depth, int *matmul_index)
{
    if (!candidate || !score || !matmul_index || tensor_index < 0 ||
        (size_t)tensor_index >= candidate->tensor_count || depth > 8)
        return false;
    const int producer = candidate->tensors[tensor_index].producer;
    if (producer < 0 || (size_t)producer >= candidate->node_count)
        return false;
    const nvk_graph_node *node = &candidate->nodes[producer];
    if (node->view.op_kind == NVK_CUDNN_GRAPH_MATMUL) {
        const nvk_graph_tensor *matmul_output =
            &candidate->tensors[tensor_index];
        if (node->tensor_indices[NVK_CUDNN_GRAPH_Y] != tensor_index ||
            matmul_output->view.rank != score->view.rank)
            return false;
        for (int axis = 0; axis < score->view.rank; ++axis) {
            const int64_t source = matmul_output->view.dimensions[axis];
            const int64_t target = score->view.dimensions[axis];
            if (source != target && source != 1)
                return false;
        }
        *matmul_index = producer;
        return true;
    }
    if (node->view.op_kind != NVK_CUDNN_GRAPH_POINTWISE)
        return false;
    const cudnnPointwiseMode_t mode =
        (cudnnPointwiseMode_t)node->view.pointwise_mode;
    const int x_index = node->tensor_indices[NVK_CUDNN_GRAPH_X];
    const int b_index = node->tensor_indices[NVK_CUDNN_GRAPH_B];
    int x_matmul = -1, b_matmul = -1;
    if (mode == CUDNN_POINTWISE_MUL || mode == CUDNN_POINTWISE_ADD) {
        const bool x_path = candidate_score_path_reaches_matmul(
            candidate, x_index, score, depth + 1, &x_matmul);
        const bool b_path = candidate_score_path_reaches_matmul(
            candidate, b_index, score, depth + 1, &b_matmul);
        if (x_path == b_path)
            return false;
        *matmul_index = x_path ? x_matmul : b_matmul;
        return true;
    }
    if (mode == CUDNN_POINTWISE_BINARY_SELECT) {
        const bool x_path = candidate_score_path_reaches_matmul(
            candidate, x_index, score, depth + 1, &x_matmul);
        const bool b_path = candidate_score_path_reaches_matmul(
            candidate, b_index, score, depth + 1, &b_matmul);
        if (x_path == b_path ||
            node->tensor_indices[NVK_CUDNN_GRAPH_POINTWISE_T] < 0)
            return false;
        *matmul_index = x_path ? x_matmul : b_matmul;
        return true;
    }
    return false;
}

static bool candidate_probability_path_reaches_matmul(
    const nvk_execution_candidate *candidate, int tensor_index,
    int score_matmul_index, unsigned int dropout_mul_count)
{
    if (!candidate || tensor_index < 0 ||
        (size_t)tensor_index >= candidate->tensor_count ||
        dropout_mul_count > 2)
        return false;
    for (size_t node_index = 0; node_index < candidate->node_count;
         ++node_index) {
        const nvk_graph_node *node = &candidate->nodes[node_index];
        if (node->view.op_kind == NVK_CUDNN_GRAPH_MATMUL &&
            (int)node_index != score_matmul_index &&
            node->tensor_indices[NVK_CUDNN_GRAPH_X] == tensor_index)
            return true;
        if (node->view.op_kind != NVK_CUDNN_GRAPH_POINTWISE ||
            node->view.pointwise_mode != CUDNN_POINTWISE_MUL ||
            dropout_mul_count == 2)
            continue;
        const int x_index = node->tensor_indices[NVK_CUDNN_GRAPH_X];
        const int b_index = node->tensor_indices[NVK_CUDNN_GRAPH_B];
        if ((x_index == tensor_index) == (b_index == tensor_index))
            continue;
        const int y_index = node->tensor_indices[NVK_CUDNN_GRAPH_Y];
        if (y_index < 0 || (size_t)y_index >= candidate->tensor_count ||
            !candidate->tensors[y_index].view.is_virtual)
            continue;
        if (candidate_probability_path_reaches_matmul(
                candidate, y_index, score_matmul_index,
                dropout_mul_count + 1))
            return true;
    }
    return false;
}

static void mark_attention_softmax_pointwise(
    nvk_execution_candidate *candidate, const unsigned char *edges)
{
    if (!candidate || !edges)
        return;
    for (size_t max_index = 0; max_index < candidate->node_count;
         ++max_index) {
        nvk_graph_node *max_node = &candidate->nodes[max_index];
        if (!candidate_is_last_axis_row_reduction(
                candidate, max_node, CUDNN_REDUCE_TENSOR_MAX))
            continue;
        const int score_index = max_node->tensor_indices[NVK_CUDNN_GRAPH_X];
        const int max_output_index = max_node->tensor_indices[NVK_CUDNN_GRAPH_Y];
        if (score_index < 0 || max_output_index < 0)
            continue;
        const nvk_graph_tensor *score = &candidate->tensors[score_index];
        for (size_t sub_index = 0; sub_index < candidate->node_count;
             ++sub_index) {
            nvk_graph_node *sub = &candidate->nodes[sub_index];
            if (sub->view.op_kind != NVK_CUDNN_GRAPH_POINTWISE ||
                sub->view.pointwise_mode != CUDNN_POINTWISE_SUB ||
                sub->tensor_indices[NVK_CUDNN_GRAPH_X] != score_index ||
                sub->tensor_indices[NVK_CUDNN_GRAPH_B] != max_output_index ||
                sub->view.alpha1 != 1.0f || sub->view.alpha2 != 1.0f)
                continue;
            const int sub_output_index = sub->tensor_indices[NVK_CUDNN_GRAPH_Y];
            if (sub_output_index < 0 ||
                !candidate->tensors[sub_output_index].view.is_virtual ||
                !candidate_tensor_shape_equal(score,
                    &candidate->tensors[sub_output_index]))
                continue;

            size_t sub_consumers = 0;
            int exp_index = -1;
            for (size_t node_index = 0; node_index < candidate->node_count;
                 ++node_index) {
                if (!edges[sub_index * candidate->node_count + node_index])
                    continue;
                sub_consumers++;
                if (candidate->nodes[node_index].view.op_kind ==
                        NVK_CUDNN_GRAPH_POINTWISE &&
                    candidate->nodes[node_index].view.pointwise_mode ==
                        CUDNN_POINTWISE_EXP &&
                    candidate->nodes[node_index].tensor_indices[
                        NVK_CUDNN_GRAPH_X] == sub_output_index)
                    exp_index = (int)node_index;
            }
            if (sub_consumers != 1 || exp_index < 0)
                continue;
            nvk_graph_node *exp = &candidate->nodes[exp_index];
            const int exp_output_index = exp->tensor_indices[NVK_CUDNN_GRAPH_Y];
            if (exp_output_index < 0 || exp->view.alpha1 != 1.0f ||
                exp->view.alpha2 != 1.0f ||
                !candidate->tensors[exp_output_index].view.is_virtual ||
                !candidate_tensor_shape_equal(score,
                    &candidate->tensors[exp_output_index]))
                continue;

            int sum_index = -1, div_index = -1;
            size_t sum_count = 0, div_count = 0;
            for (size_t node_index = 0; node_index < candidate->node_count;
                 ++node_index) {
                const nvk_graph_node *node = &candidate->nodes[node_index];
                if (candidate_is_last_axis_row_reduction(
                        candidate, node, CUDNN_REDUCE_TENSOR_ADD) &&
                    node->tensor_indices[NVK_CUDNN_GRAPH_X] == exp_output_index) {
                    sum_index = (int)node_index;
                    sum_count++;
                }
                if (node->view.op_kind == NVK_CUDNN_GRAPH_POINTWISE &&
                    node->view.pointwise_mode == CUDNN_POINTWISE_DIV &&
                    node->tensor_indices[NVK_CUDNN_GRAPH_X] == exp_output_index) {
                    div_index = (int)node_index;
                    div_count++;
                }
            }
            if (sum_count != 1 || div_count != 1 || sum_index < 0 ||
                div_index < 0)
                continue;
            nvk_graph_node *sum = &candidate->nodes[sum_index];
            nvk_graph_node *div = &candidate->nodes[div_index];
            const int sum_output_index = sum->tensor_indices[NVK_CUDNN_GRAPH_Y];
            const int div_output_index = div->tensor_indices[NVK_CUDNN_GRAPH_Y];
            if (sum_output_index < 0 || div_output_index < 0 ||
                div->tensor_indices[NVK_CUDNN_GRAPH_B] != sum_output_index ||
                div->view.alpha1 != 1.0f || div->view.alpha2 != 1.0f ||
                !candidate->tensors[div_output_index].view.is_virtual ||
                !candidate_tensor_dimensions_equal(score,
                    &candidate->tensors[div_output_index]))
                continue;
            const nvk_graph_tensor *max_output =
                &candidate->tensors[max_output_index];
            if (!candidate_tensor_shape_equal(max_output,
                    &candidate->tensors[sum_output_index]))
                continue;

            int score_matmul_index = -1;
            if (!candidate_score_path_reaches_matmul(
                    candidate, score_index, score, 0, &score_matmul_index) ||
                !candidate_probability_path_reaches_matmul(
                    candidate, div_output_index, score_matmul_index, 0))
                continue;
            sub->view.pointwise_safe_softmax = true;
            div->view.pointwise_safe_softmax = true;
        }
    }
}

static cudnnStatus_t build_graph(cudnnBackendDescriptor_t descriptor,
                                struct cudnnBackendDescriptorStruct *entry,
                                nvk_compiled_graph **compiled_out)
{
    const void *values = NULL;
    int64_t count = 0;
    cudnnStatus_t status = get_required_attribute(
        descriptor, CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE,
        &values, &count);
    if (status != CUDNN_STATUS_SUCCESS || count != 1)
        return CUDNN_STATUS_BAD_PARAM;
    cudnnHandle_t handle = *(cudnnHandle_t const *)values;
    cudaStream_t ignored_stream = NULL;
    status = cudnnGetStream(handle, &ignored_stream);
    if (status != CUDNN_STATUS_SUCCESS)
        return CUDNN_STATUS_BAD_PARAM;
    CUcontext context = NULL;
    if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || !context ||
        context != entry->context)
        return CUDNN_STATUS_NOT_INITIALIZED;

    bool dynamic_shape = false;
    status = get_optional_boolean(
        descriptor, CUDNN_ATTR_OPERATIONGRAPH_IS_DYNAMIC_SHAPE_ENABLED,
        false, &dynamic_shape);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    bool override_shape_enabled = false;
    status = get_optional_boolean(
        descriptor, CUDNN_ATTR_OPERATIONGRAPH_IS_OVERRIDE_SHAPE_ENABLED,
        false, &override_shape_enabled);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;

    status = get_required_attribute(descriptor, CUDNN_ATTR_OPERATIONGRAPH_OPS,
                                    CUDNN_TYPE_BACKEND_DESCRIPTOR,
                                    &values, &count);
    if (status != CUDNN_STATUS_SUCCESS || count <= 0 ||
        count > NVK_GRAPH_MAX_OPS)
        return CUDNN_STATUS_NOT_SUPPORTED;

    nvk_execution_candidate candidate = {0};
    candidate.node_count = (size_t)count;
    candidate.nodes = calloc(candidate.node_count, sizeof(*candidate.nodes));
    candidate.tensors = calloc(candidate.node_count * NVK_CUDNN_GRAPH_TENSOR_ROLES,
                               sizeof(*candidate.tensors));
    if (!candidate.nodes || !candidate.tensors) {
        free(candidate.nodes);
        free(candidate.tensors);
        return CUDNN_STATUS_ALLOC_FAILED;
    }
    candidate.handle = handle;
    candidate.context = context;
    size_t tensor_count = 0;
    cudnnBackendDescriptor_t const *operations = values;
    nvk_cudnn_graph_node_view fused = {0};
    const bool composite = read_sdpa_composite_graph(operations, candidate.node_count, context, &fused);
    if (composite) {
        candidate.node_count = 1;
        nvk_graph_node *node = &candidate.nodes[0];
        node->view = fused;
        for (size_t role = 0; role < NVK_CUDNN_GRAPH_TENSOR_ROLES; ++role) {
            nvk_cudnn_tensor_view *tensor = nvk_cudnn_graph_tensor_at(&node->view, role);
            node->tensor_indices[role] = -1;
            if (tensor->present) {
                status = intern_tensor(candidate.tensors, &tensor_count, tensor, &node->tensor_indices[role]);
                if (status != CUDNN_STATUS_SUCCESS)
                    goto cleanup_candidate;
            }
        }
    }
    for (size_t index = 0; !composite && index < candidate.node_count; ++index) {
        struct cudnnBackendDescriptorStruct *operation_entry = NULL;
        status = nvk_cudnn_backend_lookup(operations[index],
                                          (cudnnBackendDescriptorType_t)-1,
                                          true, &operation_entry);
        if (status != CUDNN_STATUS_SUCCESS ||
            operation_entry->context != context) {
            status = CUDNN_STATUS_BAD_PARAM;
            goto cleanup_candidate;
        }
        status = read_operation(operations[index], operation_entry->type,
                                &candidate.nodes[index],
                                candidate.tensors, &tensor_count, context);
        if (status != CUDNN_STATUS_SUCCESS)
            goto cleanup_candidate;
    }
    candidate.tensor_count = tensor_count;

    /* Operation arrays are sets. Use tensor UIDs to build dependencies and
     * recover a topological order independently of caller array order. */
    size_t edge_count = candidate.node_count * candidate.node_count;
    unsigned char *edges = calloc(edge_count, sizeof(*edges));
    unsigned int *indegree = calloc(candidate.node_count, sizeof(*indegree));
    unsigned char *visited = calloc(candidate.node_count, sizeof(*visited));
    size_t *order = calloc(candidate.node_count, sizeof(*order));
    if (!edges || !indegree || !visited || !order) {
        free(edges);
        free(indegree);
        free(visited);
        free(order);
        status = CUDNN_STATUS_ALLOC_FAILED;
        goto cleanup_candidate;
    }

    for (size_t node_index = 0; node_index < candidate.node_count;
         ++node_index) {
        nvk_graph_node *node = &candidate.nodes[node_index];
        size_t output_roles[NVK_CUDNN_GRAPH_TENSOR_ROLES];
        size_t output_count = 0;
        if (node->view.op_kind == NVK_CUDNN_GRAPH_BATCHNORM_BACKWARD) {
            output_roles[output_count++] = 3;
            output_roles[output_count++] = NVK_CUDNN_GRAPH_NORM_DSCALE;
            output_roles[output_count++] = NVK_CUDNN_GRAPH_NORM_DBIAS;
        } else if (node->view.op_kind == NVK_CUDNN_GRAPH_FEATURE_NORM_BACKWARD) {
            output_roles[output_count++] = 3;
            if (node->tensor_indices[NVK_CUDNN_GRAPH_NORM_DSCALE] >= 0)
                output_roles[output_count++] = NVK_CUDNN_GRAPH_NORM_DSCALE;
            if (node->tensor_indices[NVK_CUDNN_GRAPH_NORM_DBIAS] >= 0)
                output_roles[output_count++] = NVK_CUDNN_GRAPH_NORM_DBIAS;
        } else if (node->view.op_kind == NVK_CUDNN_GRAPH_BATCHNORM_TRAINING) {
            output_roles[output_count++] = 3;
            const size_t optional_roles[] = {4, 5, 10, 11};
            for (size_t i = 0; i < sizeof(optional_roles) / sizeof(optional_roles[0]); ++i)
                if (node->tensor_indices[optional_roles[i]] >= 0)
                    output_roles[output_count++] = optional_roles[i];
        } else if (node->view.op_kind == NVK_CUDNN_GRAPH_FEATURE_NORM_FORWARD) {
            output_roles[output_count++] = 3;
            if (node->tensor_indices[4] >= 0)
                output_roles[output_count++] = 4;
            if (node->tensor_indices[5] >= 0)
                output_roles[output_count++] = 5;
        } else if (node->view.op_kind == NVK_CUDNN_GRAPH_SDPA_BACKWARD) {
            output_roles[output_count++] = NVK_CUDNN_GRAPH_SDPA_DQ;
            output_roles[output_count++] = NVK_CUDNN_GRAPH_SDPA_DK;
            output_roles[output_count++] = NVK_CUDNN_GRAPH_SDPA_DV;
            if (node->tensor_indices[NVK_CUDNN_GRAPH_SDPA_DBIAS] >= 0)
                output_roles[output_count++] = NVK_CUDNN_GRAPH_SDPA_DBIAS;
            if (node->tensor_indices[NVK_CUDNN_GRAPH_SDPA_DSINK] >= 0)
                output_roles[output_count++] = NVK_CUDNN_GRAPH_SDPA_DSINK;
            if (node->tensor_indices[NVK_CUDNN_GRAPH_SDPA_COMPOSITE_DELTA] >= 0)
                output_roles[output_count++] = NVK_CUDNN_GRAPH_SDPA_COMPOSITE_DELTA;
            if (node->tensor_indices[NVK_CUDNN_GRAPH_SDPA_COMPOSITE_DQ_ACCUM] >= 0)
                output_roles[output_count++] = NVK_CUDNN_GRAPH_SDPA_COMPOSITE_DQ_ACCUM;
            if (node->tensor_indices[NVK_CUDNN_GRAPH_SDPA_DROPOUT_DUMP] >= 0)
                output_roles[output_count++] = NVK_CUDNN_GRAPH_SDPA_DROPOUT_DUMP;
        } else if (node->view.op_kind == NVK_CUDNN_GRAPH_SDPA_FORWARD) {
            output_roles[output_count++] = 3;
            for (size_t role = NVK_CUDNN_GRAPH_SDPA_STATS; role <= NVK_CUDNN_GRAPH_SDPA_SUM_EXP; ++role)
                if (node->tensor_indices[role] >= 0)
                    output_roles[output_count++] = role;
            if (node->tensor_indices[NVK_CUDNN_GRAPH_SDPA_DROPOUT_DUMP] >= 0)
                output_roles[output_count++] = NVK_CUDNN_GRAPH_SDPA_DROPOUT_DUMP;
        } else if (node->view.op_kind == NVK_CUDNN_GRAPH_RESAMPLE_FORWARD) {
            output_roles[output_count++] = 3;
            if (node->tensor_indices[NVK_CUDNN_GRAPH_RESAMPLE_INDEX] >= 0)
                output_roles[output_count++] = NVK_CUDNN_GRAPH_RESAMPLE_INDEX;
        } else if (node->view.op_kind == NVK_CUDNN_GRAPH_SOFTMAX_FORWARD) {
            output_roles[output_count++] = NVK_CUDNN_GRAPH_Y;
            for (size_t role = NVK_CUDNN_GRAPH_SDPA_STATS;
                 role <= NVK_CUDNN_GRAPH_SDPA_SUM_EXP; ++role)
                if (node->tensor_indices[role] >= 0)
                    output_roles[output_count++] = role;
        } else if (node->view.op_kind == NVK_CUDNN_GRAPH_CONVOLUTION_FORWARD ||
            node->view.op_kind == NVK_CUDNN_GRAPH_POINTWISE ||
            node->view.op_kind == NVK_CUDNN_GRAPH_RNG ||
            node->view.op_kind == NVK_CUDNN_GRAPH_MATMUL ||
            node->view.op_kind == NVK_CUDNN_GRAPH_REDUCTION ||
            node->view.op_kind == NVK_CUDNN_GRAPH_BATCHNORM_INFERENCE)
            output_roles[output_count++] = 3;
        else if (node->view.op_kind == NVK_CUDNN_GRAPH_CONVOLUTION_BACKWARD_DATA ||
                 node->view.op_kind == NVK_CUDNN_GRAPH_RESAMPLE_BACKWARD)
            output_roles[output_count++] = 4;
        else
            output_roles[output_count++] = 5;
        for (size_t output_index = 0; output_index < output_count;
             ++output_index) {
            int tensor_index = node->tensor_indices[output_roles[output_index]];
            if (tensor_index < 0 ||
                candidate.tensors[tensor_index].producer >= 0) {
                status = CUDNN_STATUS_BAD_PARAM_DUPLICATED_ENTRIES;
                goto cleanup_graph;
            }
            candidate.tensors[tensor_index].producer = (int)node_index;
        }
    }

    for (size_t node_index = 0; node_index < candidate.node_count;
         ++node_index) {
        nvk_graph_node *node = &candidate.nodes[node_index];
        size_t input_roles[NVK_CUDNN_GRAPH_TENSOR_ROLES];
        size_t input_count = 0;
        switch (node->view.op_kind) {
        case NVK_CUDNN_GRAPH_CONVOLUTION_FORWARD:
            input_roles[input_count++] = 0;
            input_roles[input_count++] = 2;
            break;
        case NVK_CUDNN_GRAPH_CONVOLUTION_BACKWARD_DATA:
            input_roles[input_count++] = 1;
            input_roles[input_count++] = 2;
            break;
        case NVK_CUDNN_GRAPH_CONVOLUTION_BACKWARD_FILTER:
            input_roles[input_count++] = 0;
            input_roles[input_count++] = 1;
            break;
        case NVK_CUDNN_GRAPH_MATMUL:
            input_roles[input_count++] = 0;
            input_roles[input_count++] = 2;
            break;
        case NVK_CUDNN_GRAPH_REDUCTION:
            input_roles[input_count++] = 0;
            break;
        case NVK_CUDNN_GRAPH_SOFTMAX_FORWARD:
            input_roles[input_count++] = NVK_CUDNN_GRAPH_X;
            if (node->tensor_indices[NVK_CUDNN_GRAPH_SDPA_SINK] >= 0)
                input_roles[input_count++] = NVK_CUDNN_GRAPH_SDPA_SINK;
            break;
        case NVK_CUDNN_GRAPH_BATCHNORM_BACKWARD:
            input_roles[input_count++] = 0;
            input_roles[input_count++] = 1;
            input_roles[input_count++] = NVK_CUDNN_GRAPH_NORM_DY;
            for (size_t role = 4; role <= 6; ++role)
                if (node->tensor_indices[role] >= 0)
                    input_roles[input_count++] = role;
            break;
        case NVK_CUDNN_GRAPH_FEATURE_NORM_BACKWARD:
            input_roles[input_count++] = 0;
            if (node->tensor_indices[1] >= 0)
                input_roles[input_count++] = 1;
            input_roles[input_count++] = NVK_CUDNN_GRAPH_NORM_DY;
            for (size_t role = 4; role <= 5; ++role)
                if (node->tensor_indices[role] >= 0)
                    input_roles[input_count++] = role;
            break;
        case NVK_CUDNN_GRAPH_BATCHNORM_TRAINING:
            input_roles[input_count++] = 0;
            input_roles[input_count++] = 1;
            input_roles[input_count++] = 2;
            input_roles[input_count++] = 6;
            for (size_t role = 7; role <= 9; ++role)
                if (node->tensor_indices[role] >= 0)
                    input_roles[input_count++] = role;
            break;
        case NVK_CUDNN_GRAPH_BATCHNORM_INFERENCE:
            input_roles[input_count++] = 0;
            input_roles[input_count++] = 1;
            input_roles[input_count++] = 2;
            input_roles[input_count++] = 4;
            input_roles[input_count++] = 5;
            break;
        case NVK_CUDNN_GRAPH_FEATURE_NORM_FORWARD:
            input_roles[input_count++] = 0;
            if (node->tensor_indices[1] >= 0)
                input_roles[input_count++] = 1;
            if (node->tensor_indices[2] >= 0)
                input_roles[input_count++] = 2;
            input_roles[input_count++] = 6;
            break;
        case NVK_CUDNN_GRAPH_SDPA_BACKWARD:
            input_roles[input_count++] = 3;
            input_roles[input_count++] = NVK_CUDNN_GRAPH_SDPA_STATS;
            input_roles[input_count++] = NVK_CUDNN_GRAPH_SDPA_DOUT;
            if (node->tensor_indices[NVK_CUDNN_GRAPH_SDPA_COMPOSITE_ONE] >= 0)
                input_roles[input_count++] = NVK_CUDNN_GRAPH_SDPA_COMPOSITE_ONE;
            if (node->tensor_indices[NVK_CUDNN_GRAPH_SDPA_COMPOSITE_PADDING_FILL] >= 0)
                input_roles[input_count++] = NVK_CUDNN_GRAPH_SDPA_COMPOSITE_PADDING_FILL;
            if (node->tensor_indices[NVK_CUDNN_GRAPH_SDPA_COMPOSITE_DROPOUT_SCALE] >= 0)
                input_roles[input_count++] = NVK_CUDNN_GRAPH_SDPA_COMPOSITE_DROPOUT_SCALE;
            /* fall through */
        case NVK_CUDNN_GRAPH_SDPA_FORWARD:
            if (node->tensor_indices[NVK_CUDNN_GRAPH_SDPA_SINK] >= 0)
                input_roles[input_count++] = NVK_CUDNN_GRAPH_SDPA_SINK;
            if (node->tensor_indices[NVK_CUDNN_GRAPH_SDPA_BIAS] >= 0)
                input_roles[input_count++] = NVK_CUDNN_GRAPH_SDPA_BIAS;
            if (node->tensor_indices[NVK_CUDNN_GRAPH_SDPA_DROPOUT_SEED] >= 0) {
                input_roles[input_count++] = NVK_CUDNN_GRAPH_SDPA_DROPOUT_SEED;
                input_roles[input_count++] = NVK_CUDNN_GRAPH_SDPA_DROPOUT_OFFSET;
            }
            input_roles[input_count++] = 0;
            input_roles[input_count++] = 1;
            input_roles[input_count++] = 2;
            for (size_t role = NVK_CUDNN_GRAPH_SDPA_SCALE; role <= NVK_CUDNN_GRAPH_SDPA_RIGHT_SEQ_KV; ++role)
                if (node->tensor_indices[role] >= 0)
                    input_roles[input_count++] = role;
            break;
        case NVK_CUDNN_GRAPH_RESAMPLE_FORWARD:
            input_roles[input_count++] = 0;
            break;
        case NVK_CUDNN_GRAPH_RESAMPLE_BACKWARD:
            input_roles[input_count++] = 1;
            if (node->tensor_indices[NVK_CUDNN_GRAPH_RESAMPLE_INDEX] >= 0)
                input_roles[input_count++] = NVK_CUDNN_GRAPH_RESAMPLE_INDEX;
            if (node->tensor_indices[0] >= 0)
                input_roles[input_count++] = 0;
            if (node->tensor_indices[3] >= 0)
                input_roles[input_count++] = 3;
            break;
        case NVK_CUDNN_GRAPH_POINTWISE:
            input_roles[input_count++] = 0;
            if (node->tensor_indices[1] >= 0)
                input_roles[input_count++] = 1;
            if (node->tensor_indices[NVK_CUDNN_GRAPH_POINTWISE_T] >= 0)
                input_roles[input_count++] = NVK_CUDNN_GRAPH_POINTWISE_T;
            break;
        case NVK_CUDNN_GRAPH_RNG:
            if (node->tensor_indices[NVK_CUDNN_GRAPH_SDPA_DROPOUT_SEED] >= 0)
                input_roles[input_count++] = NVK_CUDNN_GRAPH_SDPA_DROPOUT_SEED;
            input_roles[input_count++] = NVK_CUDNN_GRAPH_SDPA_DROPOUT_OFFSET;
            break;
        default:
            status = CUDNN_STATUS_NOT_SUPPORTED;
            goto cleanup_graph;
        }
        for (size_t input_index = 0; input_index < input_count; ++input_index) {
            int tensor_index = node->tensor_indices[input_roles[input_index]];
            if (tensor_index < 0) {
                status = CUDNN_STATUS_BAD_PARAM;
                goto cleanup_graph;
            }
            nvk_graph_tensor *tensor = &candidate.tensors[tensor_index];
            /* A virtual output may be discarded by the graph. A virtual
             * input must still come from another operation. */
            if (tensor->view.is_virtual && tensor->producer < 0) {
                status = CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
                goto cleanup_graph;
            }
            if (tensor->producer < 0)
                continue;
            if ((size_t)tensor->producer == node_index) {
                status = CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
                goto cleanup_graph;
            }
            if (node->view.op_kind == NVK_CUDNN_GRAPH_SDPA_BACKWARD &&
                input_roles[input_index] == NVK_CUDNN_GRAPH_SDPA_STATS &&
                candidate.nodes[tensor->producer].view.op_kind == NVK_CUDNN_GRAPH_SDPA_FORWARD &&
                candidate.nodes[tensor->producer].tensor_indices[NVK_CUDNN_GRAPH_SDPA_STATS] == tensor_index &&
                candidate.nodes[tensor->producer].view.sdpa_stats_log2) {
                status = CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
                goto cleanup_graph;
            }
            size_t edge_offset = (size_t)tensor->producer *
                                 candidate.node_count + node_index;
            if (!edges[edge_offset]) {
                edges[edge_offset] = 1;
                indegree[node_index]++;
            }
        }
    }

    /* The producer/consumer matrix identifies the exact SUB output users. */
    mark_attention_softmax_pointwise(&candidate, edges);

    for (size_t output_index = 0; output_index < candidate.node_count;
         ++output_index) {
        size_t selected = candidate.node_count;
        for (size_t node_index = 0; node_index < candidate.node_count;
             ++node_index) {
            if (!visited[node_index] && indegree[node_index] == 0) {
                selected = node_index;
                break;
            }
        }
        if (selected == candidate.node_count) {
            status = CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN;
            goto cleanup_graph;
        }
        visited[selected] = 1;
        order[output_index] = selected;
        for (size_t successor = 0; successor < candidate.node_count;
             ++successor) {
            if (edges[selected * candidate.node_count + successor])
                indegree[successor]--;
        }
    }

    nvk_graph_node *ordered_nodes = calloc(candidate.node_count,
                                           sizeof(*ordered_nodes));
    if (!ordered_nodes) {
        status = CUDNN_STATUS_ALLOC_FAILED;
        goto cleanup_graph;
    }
    for (size_t index = 0; index < candidate.node_count; ++index)
        ordered_nodes[index] =
            candidate.nodes[order[index]];
    free(candidate.nodes);
    candidate.nodes = ordered_nodes;

    size_t workspace_cursor = 0;
    size_t virtual_count = 0;
    for (size_t tensor_index = 0; tensor_index < tensor_count; ++tensor_index) {
        nvk_graph_tensor *tensor = &candidate.tensors[tensor_index];
        if (!tensor->view.is_virtual)
            continue;
        size_t alignment = tensor->view.byte_alignment;
        if (alignment > NVK_GRAPH_WORKSPACE_ALIGNMENT) {
            status = CUDNN_STATUS_NOT_SUPPORTED;
            goto cleanup_graph;
        }
        if (alignment < NVK_GRAPH_WORKSPACE_ALIGNMENT)
            alignment = NVK_GRAPH_WORKSPACE_ALIGNMENT;
        size_t alignment_mask = alignment - 1u;
        if (workspace_cursor > SIZE_MAX - alignment_mask) {
            status = CUDNN_STATUS_NOT_SUPPORTED;
            goto cleanup_graph;
        }
        workspace_cursor = (workspace_cursor + alignment_mask) &
                           ~alignment_mask;
        tensor->view.workspace_offset = workspace_cursor;
        if (tensor->view.storage_bytes > SIZE_MAX - workspace_cursor) {
            status = CUDNN_STATUS_NOT_SUPPORTED;
            goto cleanup_graph;
        }
        workspace_cursor += tensor->view.storage_bytes;
        virtual_count++;
    }
    if (workspace_cursor > 0) {
        if (workspace_cursor > SIZE_MAX - (NVK_GRAPH_WORKSPACE_ALIGNMENT - 1u)) {
            status = CUDNN_STATUS_NOT_SUPPORTED;
            goto cleanup_graph;
        }
        workspace_cursor = (workspace_cursor +
                            (NVK_GRAPH_WORKSPACE_ALIGNMENT - 1u)) &
                           ~(size_t)(NVK_GRAPH_WORKSPACE_ALIGNMENT - 1u);
    }

    for (size_t node_index = 0; node_index < candidate.node_count;
         ++node_index) {
        nvk_graph_node *node = &candidate.nodes[node_index];
        materialize_node_tensors(node, candidate.tensors);
        if (node->view.op_kind == NVK_CUDNN_GRAPH_POINTWISE)
            status = validate_pointwise_node(&node->view);
        else if (node->view.op_kind == NVK_CUDNN_GRAPH_RNG)
            status = validate_rng_node(&node->view);
        else if (node->view.op_kind == NVK_CUDNN_GRAPH_SOFTMAX_FORWARD)
            status = validate_softmax_forward_node(&node->view);
        else if (node->view.op_kind == NVK_CUDNN_GRAPH_MATMUL)
            status = validate_matmul_node(&node->view);
        else if (node->view.op_kind == NVK_CUDNN_GRAPH_REDUCTION)
            status = validate_reduction_node(&node->view);
        else if (node->view.op_kind == NVK_CUDNN_GRAPH_BATCHNORM_INFERENCE ||
                 node->view.op_kind == NVK_CUDNN_GRAPH_BATCHNORM_TRAINING ||
                 node->view.op_kind == NVK_CUDNN_GRAPH_BATCHNORM_BACKWARD)
            status = validate_batchnorm_node(&node->view);
        else if (node->view.op_kind == NVK_CUDNN_GRAPH_SDPA_FORWARD ||
                 node->view.op_kind == NVK_CUDNN_GRAPH_SDPA_BACKWARD)
            status = validate_sdpa_node(&node->view);
        else if (node->view.op_kind == NVK_CUDNN_GRAPH_FEATURE_NORM_FORWARD)
            status = validate_feature_norm_node(&node->view);
        else if (node->view.op_kind == NVK_CUDNN_GRAPH_FEATURE_NORM_BACKWARD)
            status = validate_feature_norm_backward_node(&node->view);
        else if (node->view.op_kind == NVK_CUDNN_GRAPH_RESAMPLE_FORWARD ||
                 node->view.op_kind == NVK_CUDNN_GRAPH_RESAMPLE_BACKWARD)
            status = validate_resample_node(&node->view);
        else
            status = validate_convolution_node(&node->view);
        if (status != CUDNN_STATUS_SUCCESS)
            goto cleanup_graph;
    }

    nvk_compiled_graph *compiled = calloc(1, sizeof(*compiled));
    if (!compiled) {
        status = CUDNN_STATUS_ALLOC_FAILED;
        goto cleanup_graph;
    }
    compiled->descriptor = descriptor;
    compiled->handle = candidate.handle;
    compiled->context = candidate.context;
    compiled->dynamic_shape_enabled = dynamic_shape;
    compiled->override_shape_enabled = override_shape_enabled;
    compiled->node_count = candidate.node_count;
    compiled->nodes = calloc(candidate.node_count, sizeof(*compiled->nodes));
    compiled->workspace_size = workspace_cursor;
    compiled->virtual_count = virtual_count;
    compiled->virtual_uids = calloc(virtual_count ? virtual_count : 1u,
                                    sizeof(*compiled->virtual_uids));
    if (!compiled->nodes || !compiled->virtual_uids) {
        free_compiled_graph(compiled);
        status = CUDNN_STATUS_ALLOC_FAILED;
        goto cleanup_graph;
    }
    for (size_t index = 0; index < candidate.node_count; ++index) {
        nvk_graph_node *node = &candidate.nodes[index];
        materialize_node_tensors(node, candidate.tensors);
        compiled->nodes[index] = node->view;
    }
    size_t virtual_index = 0;
    for (size_t index = 0; index < tensor_count; ++index) {
        if (candidate.tensors[index].view.is_virtual)
            compiled->virtual_uids[virtual_index++] =
                candidate.tensors[index].view.uid;
    }

    *compiled_out = compiled;
    status = CUDNN_STATUS_SUCCESS;

cleanup_graph:
    free(edges);
    free(indegree);
    free(visited);
    free(order);
cleanup_candidate:
    free(candidate.nodes);
    free(candidate.tensors);
    return status;
}

static cudnnStatus_t get_handle_context(cudnnHandle_t handle,
                                       CUcontext *context_out)
{
    cudaStream_t stream = NULL;
    cudnnStatus_t status = cudnnGetStream(handle, &stream);
    if (status != CUDNN_STATUS_SUCCESS)
        return CUDNN_STATUS_BAD_PARAM;
    CUcontext context = NULL;
    if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || !context)
        return CUDNN_STATUS_NOT_INITIALIZED;
    *context_out = context;
    return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t get_engine_graph(cudnnBackendDescriptor_t engine,
                                      cudnnBackendDescriptor_t *graph_desc_out,
                                      nvk_compiled_graph **graph_out)
{
    struct cudnnBackendDescriptorStruct *engine_entry = NULL;
    cudnnStatus_t status = nvk_cudnn_backend_lookup(
        engine, CUDNN_BACKEND_ENGINE_DESCRIPTOR, true, &engine_entry);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    cudnnBackendDescriptor_t graph_descriptor = NULL;
    status = get_one_descriptor(engine, CUDNN_ATTR_ENGINE_OPERATION_GRAPH,
                                &graph_descriptor);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    struct cudnnBackendDescriptorStruct *graph_entry = NULL;
    status = nvk_cudnn_backend_lookup(
        graph_descriptor, CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR, true,
        &graph_entry);
    if (status != CUDNN_STATUS_SUCCESS || !graph_entry->implementation_data)
        return CUDNN_STATUS_BAD_PARAM;
    if (engine_entry->context != graph_entry->context)
        return CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH;
    if (graph_desc_out)
        *graph_desc_out = graph_descriptor;
    if (graph_out)
        *graph_out = (nvk_compiled_graph *)graph_entry->implementation_data;
    return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t finalize_engine(cudnnBackendDescriptor_t descriptor,
                                    struct cudnnBackendDescriptorStruct *entry)
{
    cudnnBackendDescriptor_t graph_descriptor = NULL;
    nvk_compiled_graph *graph = NULL;
    cudnnStatus_t status = get_graph_for_descriptor(
        descriptor, CUDNN_ATTR_ENGINE_OPERATION_GRAPH, &graph,
        &graph_descriptor);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    struct cudnnBackendDescriptorStruct *graph_entry = NULL;
    status = nvk_cudnn_backend_lookup(
        graph_descriptor, CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR, true,
        &graph_entry);
    if (status != CUDNN_STATUS_SUCCESS || graph_entry->context != entry->context)
        return CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH;
    int64_t global_index = -1;
    status = get_scalar_int64(descriptor, CUDNN_ATTR_ENGINE_GLOBAL_INDEX,
                              &global_index);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    if (global_index != 0)
        return CUDNN_STATUS_NOT_SUPPORTED;
    if (graph->node_count == 0)
        return CUDNN_STATUS_BAD_PARAM;
    return nvk_cudnn_backend_mark_finalized(descriptor);
}

static cudnnStatus_t finalize_engine_config(
    cudnnBackendDescriptor_t descriptor,
    struct cudnnBackendDescriptorStruct *entry)
{
    cudnnBackendDescriptor_t engine = NULL;
    cudnnStatus_t status = get_one_descriptor(
        descriptor, CUDNN_ATTR_ENGINECFG_ENGINE, &engine);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    nvk_compiled_graph *graph = NULL;
    status = get_engine_graph(engine, NULL, &graph);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    struct cudnnBackendDescriptorStruct *engine_entry = NULL;
    status = nvk_cudnn_backend_lookup(engine, CUDNN_BACKEND_ENGINE_DESCRIPTOR,
                                     true, &engine_entry);
    if (status != CUDNN_STATUS_SUCCESS || engine_entry->context != entry->context)
        return CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH;
    if (graph->workspace_size > (size_t)INT64_MAX)
        return CUDNN_STATUS_NOT_SUPPORTED;
    int64_t workspace_size = (int64_t)graph->workspace_size;
    status = set_read_only(descriptor, CUDNN_ATTR_ENGINECFG_WORKSPACE_SIZE,
                           CUDNN_TYPE_INT64, 1, &workspace_size);
    int32_t shared_memory_size = 0;
    if (status == CUDNN_STATUS_SUCCESS)
        status = set_read_only(
            descriptor, CUDNN_ATTR_ENGINECFG_SHARED_MEMORY_USED,
            CUDNN_TYPE_INT32, 1, &shared_memory_size);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    return nvk_cudnn_backend_mark_finalized(descriptor);
}

static cudnnStatus_t finalize_engine_heuristics(
    cudnnBackendDescriptor_t descriptor,
    struct cudnnBackendDescriptorStruct *entry)
{
    cudnnBackendDescriptor_t graph_descriptor = NULL;
    nvk_compiled_graph *graph = NULL;
    cudnnStatus_t status = get_graph_for_descriptor(
        descriptor, CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH, &graph,
        &graph_descriptor);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    (void)graph_descriptor;
    if (!graph->node_count)
        return CUDNN_STATUS_BAD_PARAM;

    const void *values = NULL;
    int64_t count = 0;
    status = get_required_attribute(descriptor, CUDNN_ATTR_ENGINEHEUR_MODE,
                                    CUDNN_TYPE_HEUR_MODE, &values, &count);
    if (status != CUDNN_STATUS_SUCCESS || count != 1)
        return CUDNN_STATUS_BAD_PARAM;
    cudnnBackendHeurMode_t mode = *(const cudnnBackendHeurMode_t *)values;
    if (mode != CUDNN_HEUR_MODE_A && mode != CUDNN_HEUR_MODE_INSTANT)
        return CUDNN_STATUS_NOT_SUPPORTED;

    struct cudnnBackendDescriptorStruct *graph_entry = NULL;
    status = nvk_cudnn_backend_lookup(
        graph_descriptor, CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR, true,
        &graph_entry);
    if (status != CUDNN_STATUS_SUCCESS || graph_entry->context != entry->context)
        return CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH;

    nvk_heuristics_state *state = calloc(1, sizeof(*state));
    if (!state)
        return CUDNN_STATUS_ALLOC_FAILED;
    state->graph_descriptor = graph_descriptor;
    state->mode = mode;
    state->context = entry->context;
    status = nvk_cudnn_backend_mark_finalized(descriptor);
    if (status != CUDNN_STATUS_SUCCESS) {
        free(state);
        return status;
    }
    entry->implementation_data = state;
    return CUDNN_STATUS_SUCCESS;
}

/* The value encodes a one-byte kernel ABI mask followed by the image SHA-256.
   Keep the bit assignments stable within this cache format version. */
static const char cache_json_key[] = "\"nvk-cudnn-kernel-cache-v1\"";
static const char cache_hex[] = "0123456789abcdef";

static bool cache_json_consume(const char **position, const char *end,
                               const char *token)
{
    while (*position != end && **position && strchr(" \t\n\r", **position))
        ++*position;
    size_t length = strlen(token);
    if ((size_t)(end - *position) < length || memcmp(*position, token, length))
        return false;
    *position += length;
    return true;
}

static cudnnStatus_t parse_kernel_cache_json(
    nvk_compiled_kernel_cache *cache, const char *json, size_t length)
{
    _Static_assert(NVK_CUDNN_POINTWISE_KERNEL_COUNT <= CHAR_BIT,
                   "cache format stores one byte of kernel kinds");
    if (!json || !length)
        return CUDNN_STATUS_INVALID_VALUE;
    const char *end = json + length;
    if (end[-1] == '\0')
        --end;
    if (!cache_json_consume(&json, end, "{"))
        return CUDNN_STATUS_INVALID_VALUE;
    if (!cache_json_consume(&json, end, cache_json_key))
        return CUDNN_STATUS_SERIALIZATION_VERSION_MISMATCH;
    if (!cache_json_consume(&json, end, ":") ||
        !cache_json_consume(&json, end, "\""))
        return CUDNN_STATUS_INVALID_VALUE;

    unsigned char record[1 + NVK_CUDA_MODULE_SHA256_SIZE];
    if ((size_t)(end - json) < 2 * sizeof(record))
        return CUDNN_STATUS_INVALID_VALUE;
    for (size_t i = 0; i < sizeof(record); ++i) {
        const char *high = memchr(cache_hex, *json++, 16);
        const char *low = memchr(cache_hex, *json++, 16);
        if (!high || !low)
            return CUDNN_STATUS_INVALID_VALUE;
        record[i] = (unsigned char)(((high - cache_hex) << 4) | (low - cache_hex));
    }
    if (json == end || *json++ != '"' || !cache_json_consume(&json, end, "}") ||
        !cache_json_consume(&json, end, "") || json != end)
        return CUDNN_STATUS_INVALID_VALUE;
    const unsigned mask = record[0];
    if (mask >= (1u << NVK_CUDNN_POINTWISE_KERNEL_COUNT))
        return CUDNN_STATUS_SERIALIZATION_VERSION_MISMATCH;
    if (!mask) {
        for (size_t i = 1; i < sizeof(record); ++i)
            if (record[i] != 0)
                return CUDNN_STATUS_INVALID_VALUE;
    }

    cache->kernel_mask = mask;
    cache->entry_count = __builtin_popcount(mask);
    cache->pending_restore = mask != 0;
    memcpy(cache->image_digest, record + 1, sizeof(cache->image_digest));
    return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t get_kernel_cache_json(
    const nvk_compiled_kernel_cache *cache, int64_t *element_count, void *output)
{
    const int64_t capacity = *element_count;
    char json[sizeof(cache_json_key) + 5 + 2 * (1 + NVK_CUDA_MODULE_SHA256_SIZE)];
    char *cursor = json;
    *cursor++ = '{';
    memcpy(cursor, cache_json_key, sizeof(cache_json_key) - 1);
    cursor += sizeof(cache_json_key) - 1;
    *cursor++ = ':';
    *cursor++ = '"';
    *cursor++ = cache_hex[cache->kernel_mask >> 4];
    *cursor++ = cache_hex[cache->kernel_mask & 15];
    for (size_t i = 0; i < sizeof(cache->image_digest); ++i) {
        unsigned char byte = cache->image_digest[i];
        *cursor++ = cache_hex[byte >> 4];
        *cursor++ = cache_hex[byte & 15];
    }
    *cursor++ = '"';
    *cursor++ = '}';
    *element_count = cursor - json;
    if (!capacity)
        return CUDNN_STATUS_SUCCESS;
    if (!output)
        return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    if (capacity < *element_count)
        return CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT;
    memcpy(output, json, (size_t)*element_count);
    return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t resolve_kernel_cache_mask(
    unsigned mask, nvk_cudnn_pointwise_kernel kernels[])
{
    for (unsigned kind = 0; kind < NVK_CUDNN_POINTWISE_KERNEL_COUNT; ++kind) {
        if (!(mask & (1u << kind)))
            continue;
        cudnnStatus_t status = nvk_cudnn_resolve_pointwise_kernel(
            (nvk_cudnn_pointwise_kernel_kind)kind, &kernels[kind]);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
    }
    return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t bind_dynamic_kernel_cache(
    nvk_compiled_kernel_cache *cache, CUcontext context)
{
    unsigned long long context_id = 0;
    if (cuCtxGetId(context, &context_id) != CUDA_SUCCESS)
        return CUDNN_STATUS_NOT_INITIALIZED;
    if ((cache->context && cache->context != context) ||
        (cache->context_id && cache->context_id != context_id))
        return CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH;
    if (cache->pending_restore) {
        unsigned char digest[NVK_CUDA_MODULE_SHA256_SIZE];
        cudnnStatus_t status = nvk_cudnn_pointwise_image_digest(digest);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        if (memcmp(digest, cache->image_digest, sizeof(digest)))
            return CUDNN_STATUS_SERIALIZATION_VERSION_MISMATCH;
        nvk_cudnn_pointwise_kernel kernels[NVK_CUDNN_POINTWISE_KERNEL_COUNT] = {0};
        status = resolve_kernel_cache_mask(cache->kernel_mask, kernels);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        memcpy(cache->kernels, kernels, sizeof(kernels));
        cache->pending_restore = false;
    }
    cache->context = context;
    cache->context_id = context_id;
    return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t finalize_kernel_cache(
    cudnnBackendDescriptor_t descriptor,
    struct cudnnBackendDescriptorStruct *entry)
{
    const void *json_values = NULL;
    int64_t json_count = 0;
    cudnnStatus_t status = nvk_cudnn_backend_get_attribute_data(
        descriptor, CUDNN_ATTR_KERNEL_CACHE_JSON_REPRESENTATION,
        CUDNN_TYPE_CHAR, &json_values, &json_count);
    const bool restore = status == CUDNN_STATUS_SUCCESS;
    if (!restore && status != CUDNN_STATUS_NOT_SUPPORTED)
        return status;

    cudnnBackendDescriptor_t graph_descriptor = NULL;
    nvk_compiled_graph *graph = NULL;
    status = get_one_descriptor(descriptor,
                                CUDNN_ATTR_KERNEL_CACHE_OPERATION_GRAPH,
                                &graph_descriptor);
    if (status == CUDNN_STATUS_SUCCESS) {
        struct cudnnBackendDescriptorStruct *graph_entry = NULL;
        status = nvk_cudnn_backend_lookup(
            graph_descriptor, CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR, true,
            &graph_entry);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        if (entry->context != graph_entry->context)
            return CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH;
        graph = graph_entry->implementation_data;
        if (restore && (!graph || !graph->dynamic_shape_enabled))
            return CUDNN_STATUS_BAD_PARAM;
    } else if (!restore || status != CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED) {
        return status;
    }

    nvk_compiled_kernel_cache *cache = calloc(1, sizeof(*cache));
    if (!cache)
        return CUDNN_STATUS_ALLOC_FAILED;
    cache->graph_descriptor = graph_descriptor;
    cache->graph = graph;
    cache->context = entry->context;
    cache->dynamic = restore || (graph && graph->dynamic_shape_enabled);
    status = restore ? parse_kernel_cache_json(cache, json_values, (size_t)json_count)
                     : CUDNN_STATUS_SUCCESS;
    if (status == CUDNN_STATUS_SUCCESS && cache->dynamic && cache->context)
        status = bind_dynamic_kernel_cache(cache, cache->context);
    if (status == CUDNN_STATUS_SUCCESS)
        status = nvk_cudnn_backend_mark_finalized(descriptor);
    if (status != CUDNN_STATUS_SUCCESS) {
        free(cache);
        return status;
    }
    entry->implementation_data = cache;
    return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t kernel_cache_check_graph(
    nvk_compiled_kernel_cache *cache,
    cudnnBackendDescriptor_t graph_descriptor, const nvk_compiled_graph *graph)
{
    if (cache->context && graph->context != cache->context)
        return CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH;
    if (!cache->dynamic || !graph->dynamic_shape_enabled) {
        return cache->graph_descriptor == graph_descriptor && cache->graph == graph
            ? CUDNN_STATUS_SUCCESS : CUDNN_STATUS_BAD_PARAM;
    }
    return bind_dynamic_kernel_cache(cache, graph->context);
}

static cudnnStatus_t prepare_kernel_cache_insertions(
    const nvk_compiled_kernel_cache *cache, const nvk_compiled_graph *graph,
    nvk_cudnn_pointwise_kernel kernels[], unsigned *insertions)
{
    unsigned mask;
    bool fully_cacheable;
    cudnnStatus_t status = nvk_cudnn_graph_kernel_mask(
        graph->nodes, graph->node_count, &mask, &fully_cacheable);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    *insertions = mask & ~cache->kernel_mask;
    return resolve_kernel_cache_mask(*insertions, kernels);
}

static cudnnStatus_t finalize_execution_plan(
    cudnnBackendDescriptor_t descriptor,
    struct cudnnBackendDescriptorStruct *entry)
{
    const void *handle_values = NULL;
    int64_t handle_count = 0;
    cudnnStatus_t status = nvk_cudnn_backend_get_attribute_data(
        descriptor, CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE,
        &handle_values, &handle_count);
    bool has_explicit_handle = status == CUDNN_STATUS_SUCCESS;
    cudnnHandle_t handle = NULL;
    CUcontext context = NULL;
    if (has_explicit_handle) {
        if (!handle_values || handle_count != 1)
            return CUDNN_STATUS_BAD_PARAM;
        handle = *(cudnnHandle_t const *)handle_values;
        status = get_handle_context(handle, &context);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        if (context != entry->context)
            return CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH;
    } else if (status != CUDNN_STATUS_BAD_PARAM &&
               status != CUDNN_STATUS_NOT_SUPPORTED) {
        return status;
    }

    cudnnBackendDescriptor_t engine_config = NULL;
    status = get_one_descriptor(descriptor,
                                CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,
                                &engine_config);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    struct cudnnBackendDescriptorStruct *config_entry = NULL;
    status = nvk_cudnn_backend_lookup(
        engine_config, CUDNN_BACKEND_ENGINECFG_DESCRIPTOR, true,
        &config_entry);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;

    cudnnBackendDescriptor_t engine = NULL;
    status = get_one_descriptor(engine_config, CUDNN_ATTR_ENGINECFG_ENGINE,
                                &engine);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    cudnnBackendDescriptor_t graph_descriptor = NULL;
    nvk_compiled_graph *graph = NULL;
    status = get_engine_graph(engine, &graph_descriptor, &graph);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    if (!has_explicit_handle) {
        handle = graph->handle;
        status = get_handle_context(handle, &context);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
    }
    if (!handle || !context || entry->context != context ||
        config_entry->context != context || graph->handle != handle ||
        graph->context != context)
        return CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH;

    cudnnBackendDescriptor_t kernel_cache_descriptor = NULL;
    nvk_compiled_kernel_cache *cache = NULL;
    const void *kernel_cache_values = NULL;
    int64_t kernel_cache_count = 0;
    status = nvk_cudnn_backend_get_attribute_data(
        descriptor, CUDNN_ATTR_EXECUTION_PLAN_KERNEL_CACHE,
        CUDNN_TYPE_BACKEND_DESCRIPTOR, &kernel_cache_values,
        &kernel_cache_count);
    if (status == CUDNN_STATUS_SUCCESS) {
        if (!kernel_cache_values || kernel_cache_count != 1)
            return CUDNN_STATUS_BAD_PARAM;
        kernel_cache_descriptor =
            *(cudnnBackendDescriptor_t const *)kernel_cache_values;
        struct cudnnBackendDescriptorStruct *cache_entry = NULL;
        status = nvk_cudnn_backend_lookup(
            kernel_cache_descriptor, CUDNN_BACKEND_KERNEL_CACHE_DESCRIPTOR,
            true, &cache_entry);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        if (cache_entry->context != context)
            return CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH;
        cache = cache_entry->implementation_data;
        if (!cache)
            return CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED;
        status = kernel_cache_check_graph(cache, graph_descriptor, graph);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
    } else if (status != CUDNN_STATUS_NOT_SUPPORTED &&
               status != CUDNN_STATUS_BAD_PARAM) {
        return status;
    }

    const void *run_only_values = NULL;
    int64_t run_only_count = 0;
    status = nvk_cudnn_backend_get_attribute_data(
        descriptor, CUDNN_ATTR_EXECUTION_PLAN_RUN_ONLY_INTERMEDIATE_UIDS,
        CUDNN_TYPE_INT64, &run_only_values, &run_only_count);
    if (status == CUDNN_STATUS_SUCCESS && run_only_count != 0)
        return CUDNN_STATUS_NOT_SUPPORTED;
    if (status != CUDNN_STATUS_SUCCESS && status != CUDNN_STATUS_BAD_PARAM &&
        status != CUDNN_STATUS_NOT_SUPPORTED)
        return status;
    const void *requested_computed = NULL;
    int64_t requested_computed_count = 0;
    status = nvk_cudnn_backend_get_attribute_data(
        descriptor, CUDNN_ATTR_EXECUTION_PLAN_COMPUTED_INTERMEDIATE_UIDS,
        CUDNN_TYPE_INT64, &requested_computed, &requested_computed_count);
    if (status == CUDNN_STATUS_SUCCESS && requested_computed_count != 0)
        return CUDNN_STATUS_NOT_SUPPORTED;
    if (status != CUDNN_STATUS_SUCCESS && status != CUDNN_STATUS_BAD_PARAM &&
        status != CUDNN_STATUS_NOT_SUPPORTED)
        return status;

    if (graph->workspace_size > (size_t)INT64_MAX)
        return CUDNN_STATUS_NOT_SUPPORTED;
    nvk_compiled_plan *plan = calloc(1, sizeof(*plan));
    if (!plan)
        return CUDNN_STATUS_ALLOC_FAILED;
    plan->graph = graph;
    plan->handle = handle;
    plan->context = context;
    plan->kernel_cache_descriptor = kernel_cache_descriptor;
    plan->kernel_cache = cache && cache->dynamic ? cache : NULL;
    plan->workspace_size = graph->workspace_size;
    plan->computed_count = graph->virtual_count;
    if (plan->computed_count) {
        plan->computed_uids = malloc(plan->computed_count *
                                     sizeof(*plan->computed_uids));
        if (!plan->computed_uids) {
            free(plan);
            return CUDNN_STATUS_ALLOC_FAILED;
        }
        memcpy(plan->computed_uids, graph->virtual_uids,
               plan->computed_count * sizeof(*plan->computed_uids));
    }

    int64_t workspace_size = (int64_t)plan->workspace_size;
    status = set_read_only(descriptor,
                           CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,
                           CUDNN_TYPE_INT64, 1, &workspace_size);
    if (status == CUDNN_STATUS_SUCCESS && plan->computed_count)
        status = set_read_only(
            descriptor, CUDNN_ATTR_EXECUTION_PLAN_COMPUTED_INTERMEDIATE_UIDS,
            CUDNN_TYPE_INT64, (int64_t)plan->computed_count,
            plan->computed_uids);
    if (status != CUDNN_STATUS_SUCCESS) {
        free(plan->computed_uids);
        free(plan);
        return status;
    }

    cudnnCudaGraphRetention_t retention = CUDNN_CUDA_GRAPH_RETENTION_PER_GRAPH;
    const void *retention_values = NULL;
    int64_t retention_count = 0;
    status = nvk_cudnn_backend_get_attribute_data(
        descriptor, CUDNN_ATTR_EXECUTION_PLAN_CUDA_GRAPH_RETENTION,
        CUDNN_TYPE_CUDA_GRAPH_RETENTION, &retention_values,
        &retention_count);
    if (status == CUDNN_STATUS_SUCCESS) {
        if (!retention_values || retention_count != 1) {
            free(plan->computed_uids);
            free(plan);
            return CUDNN_STATUS_BAD_PARAM;
        }
        retention = *(const cudnnCudaGraphRetention_t *)retention_values;
    } else if (status == CUDNN_STATUS_NOT_SUPPORTED) {
        const char *environment = getenv("CUDNN_CUDA_GRAPH_RETENTION");
        if (environment && strcmp(environment, "none") == 0)
            retention = CUDNN_CUDA_GRAPH_RETENTION_NONE;
        else if (environment && strcmp(environment, "per_graph") != 0) {
            free(plan->computed_uids);
            free(plan);
            return CUDNN_STATUS_BAD_PARAM;
        }
    } else {
        free(plan->computed_uids);
        free(plan);
        return status;
    }
    if (retention != CUDNN_CUDA_GRAPH_RETENTION_PER_GRAPH &&
        retention != CUDNN_CUDA_GRAPH_RETENTION_NONE) {
        free(plan->computed_uids);
        free(plan);
        return CUDNN_STATUS_BAD_PARAM;
    }
    status = set_read_only(
        descriptor, CUDNN_ATTR_EXECUTION_PLAN_CUDA_GRAPH_RETENTION,
        CUDNN_TYPE_CUDA_GRAPH_RETENTION, 1, &retention);
    if (status != CUDNN_STATUS_SUCCESS) {
        free(plan->computed_uids);
        free(plan);
        return status;
    }

    nvk_cudnn_pointwise_kernel kernels[NVK_CUDNN_POINTWISE_KERNEL_COUNT];
    unsigned insertions = 0;
    /* Resolve resources before finalization. Publish the new entries only
       after all of them resolve and the plan has finalized successfully. */
    if (plan->kernel_cache)
        status = prepare_kernel_cache_insertions(
            plan->kernel_cache, graph, kernels, &insertions);
    unsigned char image_digest[NVK_CUDA_MODULE_SHA256_SIZE];
    if (status == CUDNN_STATUS_SUCCESS && insertions && !cache->kernel_mask)
        status = nvk_cudnn_pointwise_image_digest(image_digest);
    if (status == CUDNN_STATUS_SUCCESS)
        status = nvk_cudnn_backend_mark_finalized(descriptor);
    if (status != CUDNN_STATUS_SUCCESS) {
        free(plan->computed_uids);
        free(plan);
        return status;
    }
    for (unsigned kind = 0; kind < NVK_CUDNN_POINTWISE_KERNEL_COUNT; ++kind) {
        if (!(insertions & (1u << kind)))
            continue;
        cache->kernels[kind] = kernels[kind];
        ++cache->entry_count;
        ++cache->revision;
    }
    if (insertions && !cache->kernel_mask)
        memcpy(cache->image_digest, image_digest, sizeof(image_digest));
    if (plan->kernel_cache)
        cache->kernel_mask |= insertions;
    entry->implementation_data = plan;
    return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t nvk_cudnn_graph_finalize_descriptor(
    cudnnBackendDescriptor_t descriptor)
{
    struct cudnnBackendDescriptorStruct *entry = NULL;
    cudnnStatus_t status = nvk_cudnn_backend_lookup(
        descriptor, (cudnnBackendDescriptorType_t)-1, false, &entry);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    if (entry->finalized)
        return CUDNN_STATUS_BAD_PARAM;

    switch (entry->type) {
    case CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR: {
        const void *handle = NULL;
        int64_t handle_count = 0;
        status = get_required_attribute(descriptor, CUDNN_ATTR_OPERATIONGRAPH_HANDLE,
                                        CUDNN_TYPE_HANDLE, &handle, &handle_count);
        if (status == CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED) {
            /* Frontend lowers an embedded score modifier without a handle. It
               becomes executable only as part of a validated outer SDPA graph. */
            const cudnnBackendDescriptor_t *operations = NULL;
            int64_t count = 0, engine_count = 0;
            bool is_add[NVK_SDPA_SCORE_MAX_OPS] = {0};
            status = get_sdpa_score_operations(descriptor, entry->context,
                                               &operations, is_add, &count);
            if (status == CUDNN_STATUS_SUCCESS)
                status = set_read_only(descriptor, CUDNN_ATTR_OPERATIONGRAPH_ENGINE_GLOBAL_COUNT,
                                       CUDNN_TYPE_INT64, 1, &engine_count);
            return status == CUDNN_STATUS_SUCCESS ? nvk_cudnn_backend_mark_finalized(descriptor) : status;
        }
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        nvk_compiled_graph *graph = NULL;
        status = build_graph(descriptor, entry, &graph);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        int64_t engine_count = 1;
        status = set_read_only(
            descriptor, CUDNN_ATTR_OPERATIONGRAPH_ENGINE_GLOBAL_COUNT,
            CUDNN_TYPE_INT64, 1, &engine_count);
        if (status == CUDNN_STATUS_SUCCESS)
            status = nvk_cudnn_backend_mark_finalized(descriptor);
        if (status != CUDNN_STATUS_SUCCESS) {
            free_compiled_graph(graph);
            return status;
        }
        entry->implementation_data = graph;
        return CUDNN_STATUS_SUCCESS;
    }
    case CUDNN_BACKEND_ENGINE_DESCRIPTOR:
        return finalize_engine(descriptor, entry);
    case CUDNN_BACKEND_ENGINECFG_DESCRIPTOR:
        return finalize_engine_config(descriptor, entry);
    case CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR:
        return finalize_engine_heuristics(descriptor, entry);
    case CUDNN_BACKEND_KERNEL_CACHE_DESCRIPTOR:
        return finalize_kernel_cache(descriptor, entry);
    case CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR:
        return finalize_execution_plan(descriptor, entry);
    default:
        return CUDNN_STATUS_NOT_SUPPORTED;
    }
}

static cudnnStatus_t populate_engine_config(
    cudnnBackendDescriptor_t config,
    cudnnBackendDescriptor_t graph)
{
    cudnnBackendDescriptor_t engine = NULL;
    int64_t global_index = 0;
    struct cudnnBackendDescriptorStruct *config_entry = NULL;
    cudnnStatus_t status = nvk_cudnn_backend_lookup(
        config, CUDNN_BACKEND_ENGINECFG_DESCRIPTOR, false, &config_entry);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    if (config_entry->finalized)
        return CUDNN_STATUS_BAD_PARAM;
    struct cudnnBackendDescriptorStruct *graph_entry = NULL;
    status = nvk_cudnn_backend_lookup(
        graph, CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR, true, &graph_entry);
    if (status != CUDNN_STATUS_SUCCESS ||
        graph_entry->context != config_entry->context)
        return CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH;

    status = nvk_cudnn_backend_create_owned_internal(
        CUDNN_BACKEND_ENGINE_DESCRIPTOR, &engine);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    status = nvk_cudnn_backend_set_internal(
        engine, CUDNN_ATTR_ENGINE_OPERATION_GRAPH,
        CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &graph);
    if (status == CUDNN_STATUS_SUCCESS)
        status = nvk_cudnn_backend_set_internal(
            engine, CUDNN_ATTR_ENGINE_GLOBAL_INDEX, CUDNN_TYPE_INT64, 1,
            &global_index);
    if (status == CUDNN_STATUS_SUCCESS)
        status = nvk_cudnn_graph_finalize_descriptor(engine);
    if (status != CUDNN_STATUS_SUCCESS)
        goto cleanup;

    status = nvk_cudnn_backend_set_internal(
        config, CUDNN_ATTR_ENGINECFG_ENGINE,
        CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &engine);
    if (status == CUDNN_STATUS_SUCCESS)
        status = finalize_engine_config(config, config_entry);
    if (status != CUDNN_STATUS_SUCCESS)
        goto cleanup;

    return CUDNN_STATUS_SUCCESS;

cleanup:
    if (engine)
        (void)cudnnBackendDestroyDescriptor(engine);
    return status;
}

static cudnnStatus_t get_destination_descriptor(
    void *array_of_elements, int64_t requested_count,
    cudnnBackendDescriptorType_t expected_type,
    cudnnBackendDescriptor_t *destination_out)
{
    if (!array_of_elements || !destination_out || requested_count <= 0)
        return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    cudnnBackendDescriptor_t destination =
        (cudnnBackendDescriptor_t)array_of_elements;
    struct cudnnBackendDescriptorStruct *entry = NULL;
    cudnnStatus_t status = nvk_cudnn_backend_lookup(
        destination, (cudnnBackendDescriptorType_t)-1, false, &entry);
    if (status == CUDNN_STATUS_SUCCESS) {
        if (entry->type != expected_type)
            return CUDNN_STATUS_BAD_PARAM_DESCRIPTOR_TYPE;
        *destination_out = destination;
        return CUDNN_STATUS_SUCCESS;
    }

    destination = ((cudnnBackendDescriptor_t *)array_of_elements)[0];
    status = nvk_cudnn_backend_lookup(destination, expected_type, false,
                                      &entry);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    *destination_out = destination;
    return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t populate_engine_descriptor(
    cudnnBackendDescriptor_t destination,
    cudnnBackendDescriptor_t source)
{
    struct cudnnBackendDescriptorStruct *destination_entry = NULL;
    cudnnStatus_t status = nvk_cudnn_backend_lookup(
        destination, CUDNN_BACKEND_ENGINE_DESCRIPTOR, false,
        &destination_entry);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    if (destination_entry->finalized)
        return CUDNN_STATUS_BAD_PARAM;
    struct cudnnBackendDescriptorStruct *source_entry = NULL;
    status = nvk_cudnn_backend_lookup(
        source, CUDNN_BACKEND_ENGINE_DESCRIPTOR, true, &source_entry);
    if (status != CUDNN_STATUS_SUCCESS ||
        source_entry->context != destination_entry->context)
        return CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH;
    cudnnBackendDescriptor_t graph = NULL;
    status = get_one_descriptor(source, CUDNN_ATTR_ENGINE_OPERATION_GRAPH,
                                &graph);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    int64_t global_index = -1;
    status = get_scalar_int64(source, CUDNN_ATTR_ENGINE_GLOBAL_INDEX,
                              &global_index);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    status = nvk_cudnn_backend_set_internal(
        destination, CUDNN_ATTR_ENGINE_OPERATION_GRAPH,
        CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &graph);
    if (status == CUDNN_STATUS_SUCCESS)
        status = nvk_cudnn_backend_set_internal(
            destination, CUDNN_ATTR_ENGINE_GLOBAL_INDEX, CUDNN_TYPE_INT64,
            1, &global_index);
    if (status == CUDNN_STATUS_SUCCESS)
        status = nvk_cudnn_graph_finalize_descriptor(destination);
    return status;
}

cudnnStatus_t nvk_cudnn_graph_get_attribute(
    cudnnBackendDescriptor_t descriptor,
    cudnnBackendAttributeName_t attribute_name,
    cudnnBackendAttributeType_t attribute_type, int64_t *element_count,
    void *array_of_elements)
{
    if (!element_count)
        return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    int64_t requested_count = *element_count;
    if (requested_count < 0)
        return CUDNN_STATUS_BAD_PARAM;

    if (attribute_name == CUDNN_ATTR_KERNEL_CACHE_REVISION ||
        attribute_name == CUDNN_ATTR_KERNEL_CACHE_ENTRY_COUNT ||
        attribute_name == CUDNN_ATTR_KERNEL_CACHE_JSON_REPRESENTATION) {
        const bool json = attribute_name == CUDNN_ATTR_KERNEL_CACHE_JSON_REPRESENTATION;
        if (attribute_type != (json ? CUDNN_TYPE_CHAR : CUDNN_TYPE_INT64))
            return CUDNN_STATUS_BAD_PARAM_ATTRIBUTE_TYPE;
        struct cudnnBackendDescriptorStruct *entry = NULL;
        cudnnStatus_t status = nvk_cudnn_backend_lookup(
            descriptor, CUDNN_BACKEND_KERNEL_CACHE_DESCRIPTOR, true, &entry);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        const nvk_compiled_kernel_cache *cache = entry->implementation_data;
        if (!cache)
            return CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED;
        if (json)
            return get_kernel_cache_json(cache, element_count, array_of_elements);
        if (requested_count) {
            if (!array_of_elements)
                return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
            *(int64_t *)array_of_elements =
                attribute_name == CUDNN_ATTR_KERNEL_CACHE_REVISION
                    ? cache->revision : cache->entry_count;
        }
        *element_count = 1;
        return CUDNN_STATUS_SUCCESS;
    }

    if (attribute_name == CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE) {
        if (attribute_type != CUDNN_TYPE_INT64)
            return CUDNN_STATUS_BAD_PARAM_ATTRIBUTE_TYPE;
        struct cudnnBackendDescriptorStruct *plan_entry = NULL;
        cudnnStatus_t status = nvk_cudnn_backend_lookup(
            descriptor, CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR, true,
            &plan_entry);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        nvk_compiled_plan *plan = plan_entry->implementation_data;
        if (!plan)
            return CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED;
        if (plan->workspace_size > (size_t)INT64_MAX)
            return CUDNN_STATUS_NOT_SUPPORTED;
        *element_count = 1;
        if (!requested_count)
            return CUDNN_STATUS_SUCCESS;
        if (!array_of_elements)
            return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
        *(int64_t *)array_of_elements = (int64_t)plan->workspace_size;
        return CUDNN_STATUS_SUCCESS;
    }

    if (attribute_name == CUDNN_ATTR_ENGINECFG_WORKSPACE_SIZE ||
        attribute_name == CUDNN_ATTR_ENGINECFG_SHARED_MEMORY_USED) {
        bool is_workspace_size =
            attribute_name == CUDNN_ATTR_ENGINECFG_WORKSPACE_SIZE;
        cudnnBackendAttributeType_t expected_type =
            is_workspace_size ? CUDNN_TYPE_INT64 : CUDNN_TYPE_INT32;
        if (attribute_type != expected_type)
            return CUDNN_STATUS_BAD_PARAM_ATTRIBUTE_TYPE;
        struct cudnnBackendDescriptorStruct *config_entry = NULL;
        cudnnStatus_t status = nvk_cudnn_backend_lookup(
            descriptor, CUDNN_BACKEND_ENGINECFG_DESCRIPTOR, true,
            &config_entry);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        (void)config_entry;
        cudnnBackendDescriptor_t engine = NULL;
        status = get_one_descriptor(descriptor, CUDNN_ATTR_ENGINECFG_ENGINE,
                                    &engine);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        nvk_compiled_graph *graph = NULL;
        status = get_engine_graph(engine, NULL, &graph);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        if (config_entry->context != graph->context)
            return CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH;
        if (is_workspace_size && graph->workspace_size > (size_t)INT64_MAX)
            return CUDNN_STATUS_NOT_SUPPORTED;
        *element_count = 1;
        if (!requested_count)
            return CUDNN_STATUS_SUCCESS;
        if (!array_of_elements)
            return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
        if (is_workspace_size)
            *(int64_t *)array_of_elements = (int64_t)graph->workspace_size;
        else
            *(int32_t *)array_of_elements = 0;
        return CUDNN_STATUS_SUCCESS;
    }

    /* Pointwise engines use only kernel nodes and support native recording. */
    if (attribute_name == CUDNN_ATTR_ENGINE_NUMERICAL_NOTE ||
        attribute_name == CUDNN_ATTR_ENGINE_BEHAVIOR_NOTE) {
        cudnnBackendAttributeType_t expected_type =
            attribute_name == CUDNN_ATTR_ENGINE_NUMERICAL_NOTE
                ? CUDNN_TYPE_NUMERICAL_NOTE
                : CUDNN_TYPE_BEHAVIOR_NOTE;
        if (attribute_type != expected_type)
            return CUDNN_STATUS_BAD_PARAM_ATTRIBUTE_TYPE;
        nvk_compiled_graph *graph = NULL;
        cudnnStatus_t status = get_engine_graph(descriptor, NULL, &graph);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        *element_count = 0;
        if (attribute_name == CUDNN_ATTR_ENGINE_NUMERICAL_NOTE || !graph->node_count)
            return CUDNN_STATUS_SUCCESS;
        for (size_t index = 0; index < graph->node_count; ++index)
            if (graph->nodes[index].op_kind != NVK_CUDNN_GRAPH_POINTWISE)
                return CUDNN_STATUS_SUCCESS;
        if (requested_count) {
            if (!array_of_elements)
                return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
            *(cudnnBackendBehaviorNote_t *)array_of_elements =
                CUDNN_BEHAVIOR_NOTE_SUPPORTS_CUDA_GRAPH_NATIVE_API;
        }
        *element_count = 1;
        return CUDNN_STATUS_SUCCESS;
    }

    if (attribute_name == CUDNN_ATTR_ENGINECFG_KNOB_CHOICES) {
        if (attribute_type != CUDNN_TYPE_BACKEND_DESCRIPTOR)
            return CUDNN_STATUS_BAD_PARAM_ATTRIBUTE_TYPE;
        struct cudnnBackendDescriptorStruct *config_entry = NULL;
        cudnnStatus_t status = nvk_cudnn_backend_lookup(
            descriptor, CUDNN_BACKEND_ENGINECFG_DESCRIPTOR, true,
            &config_entry);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        (void)config_entry;
        *element_count = 0;
        return CUDNN_STATUS_SUCCESS;
    }

    if (attribute_name ==
        CUDNN_ATTR_KERNEL_CACHE_IS_ENGINECFG_KERNEL_CACHED) {
        if (attribute_type != CUDNN_TYPE_BACKEND_DESCRIPTOR)
            return CUDNN_STATUS_BAD_PARAM_ATTRIBUTE_TYPE;
        if (!array_of_elements)
            return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
        if (requested_count > 1)
            return CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND;

        struct cudnnBackendDescriptorStruct *cache_entry = NULL;
        cudnnStatus_t status = nvk_cudnn_backend_lookup(
            descriptor, CUDNN_BACKEND_KERNEL_CACHE_DESCRIPTOR, true,
            &cache_entry);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        nvk_compiled_kernel_cache *cache = cache_entry->implementation_data;
        if (!cache)
            return CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED;

        /* This query takes the ENGINECFG directly as the array argument. */
        cudnnBackendDescriptor_t config =
            (cudnnBackendDescriptor_t)array_of_elements;
        struct cudnnBackendDescriptorStruct *config_entry = NULL;
        status = nvk_cudnn_backend_lookup(
            config, CUDNN_BACKEND_ENGINECFG_DESCRIPTOR, true,
            &config_entry);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        if (cache->context && config_entry->context != cache->context)
            return CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH;

        cudnnBackendDescriptor_t engine = NULL;
        status = get_one_descriptor(config, CUDNN_ATTR_ENGINECFG_ENGINE,
                                    &engine);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        cudnnBackendDescriptor_t graph_descriptor = NULL;
        nvk_compiled_graph *graph = NULL;
        status = get_engine_graph(engine, &graph_descriptor, &graph);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        *element_count = 0;
        status = kernel_cache_check_graph(cache, graph_descriptor, graph);
        if (status != CUDNN_STATUS_SUCCESS || !cache->dynamic)
            return status;
        unsigned mask;
        bool fully_cacheable;
        status = nvk_cudnn_graph_kernel_mask(
            graph->nodes, graph->node_count, &mask, &fully_cacheable);
        if (status == CUDNN_STATUS_SUCCESS && fully_cacheable && mask &&
            (mask & ~cache->kernel_mask) == 0)
            *element_count = 1;
        return status;
    }

    if (attribute_type != CUDNN_TYPE_BACKEND_DESCRIPTOR)
        return CUDNN_STATUS_NOT_SUPPORTED;
    struct cudnnBackendDescriptorStruct *entry = NULL;
    if (attribute_name == CUDNN_ATTR_ENGINEHEUR_RESULTS) {
        cudnnStatus_t status = nvk_cudnn_backend_lookup(
            descriptor, CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR, true, &entry);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        nvk_heuristics_state *state = entry->implementation_data;
        if (!state)
            return CUDNN_STATUS_INTERNAL_ERROR;
        *element_count = 1;
        if (requested_count == 0)
            return CUDNN_STATUS_SUCCESS;
        cudnnBackendDescriptor_t config = NULL;
        status = get_destination_descriptor(
            array_of_elements, requested_count,
            CUDNN_BACKEND_ENGINECFG_DESCRIPTOR, &config);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        return populate_engine_config(config, state->graph_descriptor);
    }
    if (attribute_name == CUDNN_ATTR_ENGINECFG_ENGINE) {
        cudnnStatus_t status = nvk_cudnn_backend_lookup(
            descriptor, CUDNN_BACKEND_ENGINECFG_DESCRIPTOR, true, &entry);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        cudnnBackendDescriptor_t source = NULL;
        status = get_one_descriptor(descriptor, CUDNN_ATTR_ENGINECFG_ENGINE,
                                    &source);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        *element_count = 1;
        if (requested_count == 0)
            return CUDNN_STATUS_SUCCESS;
        cudnnBackendDescriptor_t target = NULL;
        status = get_destination_descriptor(
            array_of_elements, requested_count, CUDNN_BACKEND_ENGINE_DESCRIPTOR,
            &target);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        return populate_engine_descriptor(target, source);
    }
    return CUDNN_STATUS_NOT_SUPPORTED;
}

cudnnStatus_t nvk_cudnn_graph_destroy_descriptor(
    cudnnBackendDescriptor_t descriptor)
{
    struct cudnnBackendDescriptorStruct *entry = NULL;
    cudnnStatus_t status = nvk_cudnn_backend_lookup_for_release(
        descriptor, &entry);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    if (!entry->implementation_data)
        return CUDNN_STATUS_SUCCESS;
    switch (entry->type) {
    case CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR:
        free_compiled_graph(entry->implementation_data);
        break;
    case CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR: {
        nvk_compiled_plan *plan = entry->implementation_data;
        free(plan->computed_uids);
        free(plan->run_only_uids);
        free(plan);
        break;
    }
    case CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR:
        free(entry->implementation_data);
        break;
    case CUDNN_BACKEND_KERNEL_CACHE_DESCRIPTOR:
        free(entry->implementation_data);
        break;
    default:
        return CUDNN_STATUS_NOT_SUPPORTED;
    }
    entry->implementation_data = NULL;
    return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t specialize_graph(
    const nvk_compiled_graph *base, const nvk_cudnn_shape_overrides *overrides,
    nvk_compiled_graph **specialization)
{
    if (!base->override_shape_enabled || overrides->count > NVK_GRAPH_MAX_TENSORS)
        return CUDNN_STATUS_NOT_SUPPORTED_INVALID_DYNAMIC_SHAPE;

    struct cudnnBackendDescriptorStruct *entry = NULL;
    cudnnStatus_t status = nvk_cudnn_backend_lookup(
        base->descriptor, CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR, true, &entry);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;

    bool *used = calloc(overrides->count, sizeof(*used));
    if (!used)
        return CUDNN_STATUS_ALLOC_FAILED;
    nvk_graph_shape_binding binding = {overrides, used, overrides->count};
    nvk_graph_shape_binding *previous = graph_shape_binding;
    graph_shape_binding = &binding;
    nvk_compiled_graph *graph = NULL;
    status = build_graph(base->descriptor, entry, &graph);
    graph_shape_binding = previous;
    free(used);
    if (status == CUDNN_STATUS_SUCCESS &&
        (binding.remaining || graph->workspace_size > (size_t)INT64_MAX))
        status = CUDNN_STATUS_NOT_SUPPORTED_INVALID_DYNAMIC_SHAPE;
    if (status != CUDNN_STATUS_SUCCESS) {
        free_compiled_graph(graph);
        return status;
    }
    *specialization = graph;
    return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t nvk_cudnn_plan_get_view(
    cudnnBackendDescriptor_t descriptor, const nvk_cudnn_shape_overrides *overrides,
    nvk_cudnn_graph_plan_view *view)
{
    if (!view)
        return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    struct cudnnBackendDescriptorStruct *entry = NULL;
    cudnnStatus_t status = nvk_cudnn_backend_lookup(
        descriptor, CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR, true, &entry);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    nvk_compiled_plan *plan = entry->implementation_data;
    if (!plan)
        return CUDNN_STATUS_BAD_PARAM;
    view->specialization = NULL;
    const nvk_compiled_graph *graph = plan->graph;
    if (plan->kernel_cache) {
        status = kernel_cache_check_graph(plan->kernel_cache, graph->descriptor, graph);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
    }
    if (overrides && overrides->count) {
        status = specialize_graph(graph, overrides, &view->specialization);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        graph = view->specialization;
    }
    view->context = plan->context;
    view->node_count = graph->node_count;
    view->workspace_size = graph->workspace_size;
    view->nodes = graph->nodes;
    view->cached_kernels = plan->kernel_cache ? plan->kernel_cache->kernels : NULL;
    return CUDNN_STATUS_SUCCESS;
}

void nvk_cudnn_plan_release_view(nvk_cudnn_graph_plan_view *view)
{
    free_compiled_graph(view->specialization);
}

cudnnStatus_t nvk_cudnn_plan_validate_handle(
    cudnnBackendDescriptor_t descriptor, cudnnHandle_t handle)
{
    struct cudnnBackendDescriptorStruct *entry = NULL;
    cudnnStatus_t status = nvk_cudnn_backend_lookup(
        descriptor, CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR, true, &entry);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    nvk_compiled_plan *plan = entry->implementation_data;
    if (!plan || plan->handle != handle)
        return CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH;
    CUcontext context = NULL;
    status = get_handle_context(handle, &context);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    return context == plan->context ? CUDNN_STATUS_SUCCESS
                                    : CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH;
}
