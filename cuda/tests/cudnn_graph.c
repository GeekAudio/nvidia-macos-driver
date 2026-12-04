#include <cudnn.h>
#include <cudnn_backend.h>
#include <cuda_runtime_api.h>
#include "cudnn_test_float16.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(cudnnConvolutionFwdAlgoPerf_t) == 48, "forward algorithm record ABI");
_Static_assert(sizeof(cudnnConvolutionBwdDataAlgoPerf_t) == 48, "data algorithm record ABI");
_Static_assert(sizeof(cudnnConvolutionBwdFilterAlgoPerf_t) == 48, "filter algorithm record ABI");
_Static_assert(offsetof(cudnnConvolutionFwdAlgoPerf_t, memory) == 16, "algorithm workspace ABI");
_Static_assert(offsetof(cudnnConvolutionBwdDataAlgoPerf_t, mathType) == 28, "algorithm math ABI");
_Static_assert(offsetof(cudnnConvolutionBwdFilterAlgoPerf_t, reserved) == 32, "algorithm reserved ABI");

enum {
    kBatch = 1,
    kInputChannels = 2,
    kOutputChannels = 3,
    kInputHeight = 5,
    kInputWidth = 6,
    kKernelHeight = 3,
    kKernelWidth = 3,
    kOutputHeight = 5,
    kOutputWidth = 6,
    kGuardElements = 4,
    kDescriptorCapacity = 32
};

enum {
    kUidInput = 101,
    kUidFilter = 103,
    kUidConv = 107,
    kUidBias = 109,
    kUidAdded = 113,
    kUidOutput = 127
};

#define CHECK_CUDNN(call)                                                     \
    do {                                                                      \
        cudnnStatus_t status_ = (call);                                        \
        if (status_ != CUDNN_STATUS_SUCCESS) {                                \
            fprintf(stderr, "%s returned cuDNN status %d at line %d\n",    \
                    #call, (int)status_, __LINE__);                           \
            goto cleanup;                                                     \
        }                                                                     \
    } while (0)

#define CHECK_CUDA(call)                                                      \
    do {                                                                      \
        cudaError_t status_ = (call);                                          \
        if (status_ != cudaSuccess) {                                         \
            fprintf(stderr, "%s returned CUDA status %d (%s) at line %d\n",\
                    #call, (int)status_, cudaGetErrorString(status_),          \
                    __LINE__);                                                \
            goto cleanup;                                                     \
        }                                                                     \
    } while (0)

#define SET_ATTRIBUTE(descriptor, attribute, type, count, values)             \
    do {                                                                      \
        CHECK_CUDNN(cudnnBackendSetAttribute((descriptor), (attribute),        \
                     (type), (count), (void *)(values)));                      \
    } while (0)

#define FINALIZE(descriptor)                                                   \
    do {                                                                      \
        CHECK_CUDNN(cudnnBackendFinalize((descriptor)));                       \
    } while (0)

typedef struct GraphResources {
    cudnnBackendDescriptor_t descriptors[kDescriptorCapacity];
    size_t descriptor_count;
} GraphResources;

typedef struct MatmulCase {
    const char *name;
    int64_t rank;
    int64_t a_dimensions[4];
    int64_t a_strides[4];
    int64_t b_dimensions[4];
    int64_t b_strides[4];
    int64_t c_dimensions[4];
    int64_t c_strides[4];
    bool fuse_bias_relu;
    float bias[4];
} MatmulCase;

typedef struct MatmulUids {
    int64_t a;
    int64_t b;
    int64_t c;
    int64_t bias;
    int64_t added;
    int64_t output;
} MatmulUids;

typedef struct MatmulBuildState {
    bool padding_attribute_set;
    bool descriptor_finalized;
} MatmulBuildState;

static cudnnStatus_t create_descriptor(GraphResources *resources,
                                       cudnnBackendDescriptorType_t type,
                                       cudnnBackendDescriptor_t *descriptor)
{
    if (resources->descriptor_count >= kDescriptorCapacity)
        return CUDNN_STATUS_INTERNAL_ERROR;
    cudnnStatus_t status = cudnnBackendCreateDescriptor(type, descriptor);
    if (status == CUDNN_STATUS_SUCCESS)
        resources->descriptors[resources->descriptor_count++] = *descriptor;
    return status;
}

static void destroy_descriptors(GraphResources *resources)
{
    while (resources->descriptor_count > 0) {
        cudnnBackendDescriptor_t descriptor =
            resources->descriptors[--resources->descriptor_count];
        if (descriptor)
            (void)cudnnBackendDestroyDescriptor(descriptor);
    }
}

static cudnnBackendDescriptor_t make_tensor_typed(
    GraphResources *resources, int64_t uid, const int64_t *dimensions,
    const int64_t *strides, int64_t rank, bool is_virtual, cudnnDataType_t data_type,
    int64_t alignment)
{
    cudnnBackendDescriptor_t tensor = NULL;
    bool virtual_flag = is_virtual;
    if (rank < 1 || rank > 8)
        return NULL;
    if (create_descriptor(resources, CUDNN_BACKEND_TENSOR_DESCRIPTOR,
                          &tensor) != CUDNN_STATUS_SUCCESS)
        return NULL;
    if (cudnnBackendSetAttribute(tensor, CUDNN_ATTR_TENSOR_DATA_TYPE,
                                 CUDNN_TYPE_DATA_TYPE, 1, &data_type) !=
            CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(tensor, CUDNN_ATTR_TENSOR_DIMENSIONS,
                                 CUDNN_TYPE_INT64, rank,
                                 (void *)dimensions) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(tensor, CUDNN_ATTR_TENSOR_STRIDES,
                                 CUDNN_TYPE_INT64, rank,
                                 (void *)strides) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(tensor, CUDNN_ATTR_TENSOR_UNIQUE_ID,
                                 CUDNN_TYPE_INT64, 1, &uid) !=
            CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(tensor, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT,
                                 CUDNN_TYPE_INT64, 1, &alignment) !=
            CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(tensor, CUDNN_ATTR_TENSOR_IS_VIRTUAL,
                                 CUDNN_TYPE_BOOLEAN, 1, &virtual_flag) !=
            CUDNN_STATUS_SUCCESS ||
        cudnnBackendFinalize(tensor) != CUDNN_STATUS_SUCCESS)
        return NULL;
    return tensor;
}

static cudnnBackendDescriptor_t make_tensor_ranked(
    GraphResources *resources, int64_t uid, const int64_t *dimensions,
    const int64_t *strides, int64_t rank, bool is_virtual)
{
    return make_tensor_typed(resources, uid, dimensions, strides, rank, is_virtual, CUDNN_DATA_FLOAT, 4);
}

static cudnnBackendDescriptor_t make_tensor(
    GraphResources *resources, int64_t uid, const int64_t *dimensions,
    const int64_t *strides, bool is_virtual)
{
    return make_tensor_ranked(resources, uid, dimensions, strides, 4,
                              is_virtual);
}

static cudnnBackendDescriptor_t make_convolution_ex(
    GraphResources *resources, int64_t spatial_dimensions, const int64_t pre[],
    const int64_t post[], const int64_t stride[], const int64_t dilation[],
    cudnnConvolutionMode_t mode)
{
    cudnnBackendDescriptor_t convolution = NULL;
    cudnnDataType_t compute_type = CUDNN_DATA_FLOAT;
    if (create_descriptor(resources, CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR,
                          &convolution) != CUDNN_STATUS_SUCCESS)
        return NULL;
    if (cudnnBackendSetAttribute(convolution, CUDNN_ATTR_CONVOLUTION_COMP_TYPE,
                                 CUDNN_TYPE_DATA_TYPE, 1,
                                 &compute_type) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(convolution,
                                 CUDNN_ATTR_CONVOLUTION_CONV_MODE,
                                 CUDNN_TYPE_CONVOLUTION_MODE, 1,
                                 &mode) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(convolution,
                                 CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS,
                                 CUDNN_TYPE_INT64, 1,
                                 &spatial_dimensions) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(convolution,
                                 CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES,
                                 CUDNN_TYPE_INT64, spatial_dimensions,
                                 (void *)stride) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(convolution,
                                 CUDNN_ATTR_CONVOLUTION_DILATIONS,
                                 CUDNN_TYPE_INT64, spatial_dimensions,
                                 (void *)dilation) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(convolution,
                                 CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS,
                                 CUDNN_TYPE_INT64, spatial_dimensions,
                                 (void *)pre) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(convolution,
                                 CUDNN_ATTR_CONVOLUTION_POST_PADDINGS,
                                 CUDNN_TYPE_INT64, spatial_dimensions,
                                 (void *)post) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendFinalize(convolution) != CUDNN_STATUS_SUCCESS)
        return NULL;
    return convolution;
}

static cudnnBackendDescriptor_t make_convolution(
    GraphResources *resources, int64_t pad_height, int64_t pad_width)
{
    int64_t padding[2] = {pad_height, pad_width};
    int64_t unit[2] = {1, 1};
    return make_convolution_ex(resources, 2, padding, padding, unit, unit, CUDNN_CROSS_CORRELATION);
}

static cudnnBackendDescriptor_t make_pointwise(
    GraphResources *resources, cudnnPointwiseMode_t mode)
{
    cudnnBackendDescriptor_t pointwise = NULL;
    cudnnDataType_t compute_type = CUDNN_DATA_FLOAT;
    if (create_descriptor(resources, CUDNN_BACKEND_POINTWISE_DESCRIPTOR,
                          &pointwise) != CUDNN_STATUS_SUCCESS)
        return NULL;
    if (cudnnBackendSetAttribute(pointwise, CUDNN_ATTR_POINTWISE_MODE,
                                 CUDNN_TYPE_POINTWISE_MODE, 1,
                                 &mode) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(pointwise, CUDNN_ATTR_POINTWISE_MATH_PREC,
                                 CUDNN_TYPE_DATA_TYPE, 1,
                                 &compute_type) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendFinalize(pointwise) != CUDNN_STATUS_SUCCESS)
        return NULL;
    return pointwise;
}

static cudnnBackendDescriptor_t make_pointwise_compute(
    GraphResources *resources, cudnnPointwiseMode_t mode,
    cudnnDataType_t compute_type)
{
    cudnnBackendDescriptor_t pointwise = NULL;
    if (create_descriptor(resources, CUDNN_BACKEND_POINTWISE_DESCRIPTOR,
                          &pointwise) != CUDNN_STATUS_SUCCESS)
        return NULL;
    if (cudnnBackendSetAttribute(pointwise, CUDNN_ATTR_POINTWISE_MODE,
                                 CUDNN_TYPE_POINTWISE_MODE, 1,
                                 &mode) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(pointwise, CUDNN_ATTR_POINTWISE_MATH_PREC,
                                 CUDNN_TYPE_DATA_TYPE, 1,
                                 &compute_type) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendFinalize(pointwise) != CUDNN_STATUS_SUCCESS)
        return NULL;
    return pointwise;
}

static cudnnBackendDescriptor_t make_pointwise_axis(
    GraphResources *resources, cudnnPointwiseMode_t mode,
    cudnnDataType_t compute_type, int64_t axis)
{
    cudnnBackendDescriptor_t pointwise = NULL;
    if (create_descriptor(resources, CUDNN_BACKEND_POINTWISE_DESCRIPTOR,
                          &pointwise) != CUDNN_STATUS_SUCCESS)
        return NULL;
    if (cudnnBackendSetAttribute(pointwise, CUDNN_ATTR_POINTWISE_MODE,
                                 CUDNN_TYPE_POINTWISE_MODE, 1,
                                 &mode) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(pointwise, CUDNN_ATTR_POINTWISE_MATH_PREC,
                                 CUDNN_TYPE_DATA_TYPE, 1,
                                 &compute_type) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(pointwise, CUDNN_ATTR_POINTWISE_AXIS,
                                 CUDNN_TYPE_INT64, 1,
                                 &axis) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendFinalize(pointwise) != CUDNN_STATUS_SUCCESS)
        return NULL;
    return pointwise;
}

static cudnnBackendDescriptor_t make_pointwise_operation(
    GraphResources *resources, cudnnBackendDescriptor_t pointwise,
    cudnnBackendDescriptor_t x, cudnnBackendDescriptor_t b,
    cudnnBackendDescriptor_t y)
{
    cudnnBackendDescriptor_t operation = NULL;
    float alpha1 = 1.0f;
    float alpha2 = 1.0f;
    if (create_descriptor(resources,
                          CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR,
                          &operation) != CUDNN_STATUS_SUCCESS)
        return NULL;
    if (cudnnBackendSetAttribute(
            operation, CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR,
            CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &pointwise) !=
            CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(operation,
                                 CUDNN_ATTR_OPERATION_POINTWISE_XDESC,
                                 CUDNN_TYPE_BACKEND_DESCRIPTOR, 1,
                                 &x) != CUDNN_STATUS_SUCCESS ||
        (b && cudnnBackendSetAttribute(
                  operation, CUDNN_ATTR_OPERATION_POINTWISE_BDESC,
                  CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &b) !=
                  CUDNN_STATUS_SUCCESS) ||
        cudnnBackendSetAttribute(operation,
                                 CUDNN_ATTR_OPERATION_POINTWISE_YDESC,
                                 CUDNN_TYPE_BACKEND_DESCRIPTOR, 1,
                                 &y) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(operation,
                                 CUDNN_ATTR_OPERATION_POINTWISE_ALPHA1,
                                 CUDNN_TYPE_FLOAT, 1,
                                 &alpha1) != CUDNN_STATUS_SUCCESS ||
        (b && cudnnBackendSetAttribute(
                  operation, CUDNN_ATTR_OPERATION_POINTWISE_ALPHA2,
                  CUDNN_TYPE_FLOAT, 1, &alpha2) != CUDNN_STATUS_SUCCESS) ||
        cudnnBackendFinalize(operation) != CUDNN_STATUS_SUCCESS)
        return NULL;
    return operation;
}

static cudnnBackendDescriptor_t make_pointwise_select_operation(
    GraphResources *resources, cudnnBackendDescriptor_t pointwise,
    cudnnBackendDescriptor_t x, cudnnBackendDescriptor_t b,
    cudnnBackendDescriptor_t t, cudnnBackendDescriptor_t y)
{
    cudnnBackendDescriptor_t operation = NULL;
    float alpha1 = 1.0f;
    float alpha2 = 1.0f;
    if (create_descriptor(resources,
                          CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR,
                          &operation) != CUDNN_STATUS_SUCCESS)
        return NULL;
    if (cudnnBackendSetAttribute(
            operation, CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR,
            CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &pointwise) !=
            CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(operation,
                                 CUDNN_ATTR_OPERATION_POINTWISE_XDESC,
                                 CUDNN_TYPE_BACKEND_DESCRIPTOR, 1,
                                 &x) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(operation,
                                 CUDNN_ATTR_OPERATION_POINTWISE_BDESC,
                                 CUDNN_TYPE_BACKEND_DESCRIPTOR, 1,
                                 &b) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(operation,
                                 CUDNN_ATTR_OPERATION_POINTWISE_TDESC,
                                 CUDNN_TYPE_BACKEND_DESCRIPTOR, 1,
                                 &t) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(operation,
                                 CUDNN_ATTR_OPERATION_POINTWISE_YDESC,
                                 CUDNN_TYPE_BACKEND_DESCRIPTOR, 1,
                                 &y) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(operation,
                                 CUDNN_ATTR_OPERATION_POINTWISE_ALPHA1,
                                 CUDNN_TYPE_FLOAT, 1,
                                 &alpha1) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(operation,
                                 CUDNN_ATTR_OPERATION_POINTWISE_ALPHA2,
                                 CUDNN_TYPE_FLOAT, 1,
                                 &alpha2) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendFinalize(operation) != CUDNN_STATUS_SUCCESS)
        return NULL;
    return operation;
}

static cudnnBackendDescriptor_t make_by_value_float_scalar(
    GraphResources *resources, int64_t uid)
{
    cudnnBackendDescriptor_t tensor = NULL;
    const int64_t dimension = 1;
    const int64_t stride = 1;
    const int64_t alignment = sizeof(float);
    const cudnnDataType_t type = CUDNN_DATA_FLOAT;
    const bool by_value = true;
    if (create_descriptor(resources, CUDNN_BACKEND_TENSOR_DESCRIPTOR,
                          &tensor) != CUDNN_STATUS_SUCCESS)
        return NULL;
    if (cudnnBackendSetAttribute(tensor, CUDNN_ATTR_TENSOR_DATA_TYPE,
                                 CUDNN_TYPE_DATA_TYPE, 1,
                                 (void *)&type) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(tensor, CUDNN_ATTR_TENSOR_DIMENSIONS,
                                 CUDNN_TYPE_INT64, 1,
                                 (void *)&dimension) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(tensor, CUDNN_ATTR_TENSOR_STRIDES,
                                 CUDNN_TYPE_INT64, 1,
                                 (void *)&stride) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(tensor, CUDNN_ATTR_TENSOR_UNIQUE_ID,
                                 CUDNN_TYPE_INT64, 1,
                                 &uid) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(tensor, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT,
                                 CUDNN_TYPE_INT64, 1,
                                 (void *)&alignment) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(tensor, CUDNN_ATTR_TENSOR_IS_BY_VALUE,
                                 CUDNN_TYPE_BOOLEAN, 1,
                                 (void *)&by_value) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendFinalize(tensor) != CUDNN_STATUS_SUCCESS)
        return NULL;
    return tensor;
}

static int initialize_data(float *input, float *filter, float *bias)
{
    for (size_t index = 0; index < kInputChannels * kInputHeight * kInputWidth;
         ++index) {
        input[index] = (float)((int)(index * 7u % 19u) - 9) * 0.125f;
    }
    for (size_t index = 0;
         index < kOutputChannels * kInputChannels * kKernelHeight * kKernelWidth;
         ++index) {
        filter[index] = (float)((int)(index * 5u % 17u) - 8) * 0.0625f;
    }
    bias[0] = -0.375f;
    bias[1] = 0.125f;
    bias[2] = 0.5f;
    return 1;
}

static void reference_conv_bias_relu(const float *input, const float *filter,
                                    const float *bias, float *output)
{
    for (int output_channel = 0; output_channel < kOutputChannels;
         ++output_channel) {
        for (int y = 0; y < kOutputHeight; ++y) {
            for (int x = 0; x < kOutputWidth; ++x) {
                float sum = bias[output_channel];
                for (int input_channel = 0; input_channel < kInputChannels;
                     ++input_channel) {
                    for (int kernel_y = 0; kernel_y < kKernelHeight;
                         ++kernel_y) {
                        int input_y = y + kernel_y - 1;
                        if (input_y < 0 || input_y >= kInputHeight)
                            continue;
                        for (int kernel_x = 0; kernel_x < kKernelWidth;
                             ++kernel_x) {
                            int input_x = x + kernel_x - 1;
                            if (input_x < 0 || input_x >= kInputWidth)
                                continue;
                            size_t input_offset =
                                ((size_t)input_channel * kInputHeight +
                                 (size_t)input_y) * kInputWidth +
                                (size_t)input_x;
                            size_t filter_offset =
                                (((size_t)output_channel * kInputChannels +
                                  (size_t)input_channel) *
                                     kKernelHeight +
                                 (size_t)kernel_y) *
                                    kKernelWidth +
                                (size_t)kernel_x;
                            sum += input[input_offset] * filter[filter_offset];
                        }
                    }
                }
                size_t output_offset =
                    ((size_t)output_channel * kOutputHeight + (size_t)y) *
                        kOutputWidth +
                    (size_t)x;
                output[output_offset] = sum > 0.0f ? sum : 0.0f;
            }
        }
    }
}

static int compare_output(const float *actual, const float *expected,
                          size_t count, const char *path_name,
                          bool require_relu_mixture)
{
    size_t relu_zero_count = 0;
    for (size_t index = 0; index < count; ++index) {
        float tolerance = 2.0e-4f + 2.0e-4f * fabsf(expected[index]);
        if (!isfinite(actual[index]) ||
            fabsf(actual[index] - expected[index]) > tolerance) {
            fprintf(stderr,
                    "%s mismatch at %zu: expected %.9g, got %.9g\n",
                    path_name, index, expected[index], actual[index]);
            return 0;
        }
        if (expected[index] == 0.0f)
            ++relu_zero_count;
    }
    if (require_relu_mixture &&
        (relu_zero_count == 0 || relu_zero_count == count)) {
        fprintf(stderr, "%s did not exercise both ReLU branches\n", path_name);
        return 0;
    }
    if (require_relu_mixture) {
        printf("PASS cuDNN Backend conv+bias+ReLU %s, %zu values, "
               "%zu ReLU zeros\n", path_name, count, relu_zero_count);
    } else {
        printf("PASS cuDNN Backend %s CPU reference, %zu values\n",
               path_name, count);
    }
    return 1;
}

static int run_kernel_cache_binding_tests(
    GraphResources *resources, cudnnHandle_t handle,
    cudnnBackendDescriptor_t graph_a,
    const cudnnBackendDescriptor_t *operations, int64_t operation_count)
{
    cudnnBackendDescriptor_t cache = NULL;
    cudnnBackendDescriptor_t engine_a = NULL, config_a = NULL, plan_a = NULL;
    cudnnBackendDescriptor_t graph_b = NULL;
    cudnnBackendDescriptor_t engine_b = NULL, config_b = NULL, plan_b = NULL;
    cudnnStatus_t status = CUDNN_STATUS_SUCCESS;

#define CACHE_CHECK(call, label)                                              \
    do {                                                                      \
        status = (call);                                                      \
        if (status != CUDNN_STATUS_SUCCESS) {                                 \
            fprintf(stderr, "%s returned cuDNN status %d at line %d\n",     \
                    (label), (int)status, __LINE__);                          \
            return 0;                                                         \
        }                                                                     \
    } while (0)

    CACHE_CHECK(create_descriptor(resources,
                                  CUDNN_BACKEND_KERNEL_CACHE_DESCRIPTOR,
                                  &cache),
                "create kernel cache");
    CACHE_CHECK(cudnnBackendSetAttribute(
                    cache, CUDNN_ATTR_KERNEL_CACHE_OPERATION_GRAPH,
                    CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &graph_a),
                "set kernel cache operation graph");
    CACHE_CHECK(cudnnBackendFinalize(cache), "finalize kernel cache");

    CACHE_CHECK(create_descriptor(resources, CUDNN_BACKEND_ENGINE_DESCRIPTOR,
                                  &engine_a),
                "create graph A engine");
    int64_t global_index = 0;
    CACHE_CHECK(cudnnBackendSetAttribute(
                    engine_a, CUDNN_ATTR_ENGINE_OPERATION_GRAPH,
                    CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &graph_a),
                "bind graph A engine");
    CACHE_CHECK(cudnnBackendSetAttribute(
                    engine_a, CUDNN_ATTR_ENGINE_GLOBAL_INDEX,
                    CUDNN_TYPE_INT64, 1, &global_index),
                "set graph A engine index");
    CACHE_CHECK(cudnnBackendFinalize(engine_a), "finalize graph A engine");

    CACHE_CHECK(create_descriptor(resources, CUDNN_BACKEND_ENGINECFG_DESCRIPTOR,
                                  &config_a),
                "create graph A engine config");
    CACHE_CHECK(cudnnBackendSetAttribute(
                    config_a, CUDNN_ATTR_ENGINECFG_ENGINE,
                    CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &engine_a),
                "set graph A engine config");
    CACHE_CHECK(cudnnBackendFinalize(config_a),
                "finalize graph A engine config");

    int64_t cached_count = -1;
    CACHE_CHECK(cudnnBackendGetAttribute(
                    cache, CUDNN_ATTR_KERNEL_CACHE_IS_ENGINECFG_KERNEL_CACHED,
                    CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &cached_count, config_a),
                "query graph A engine config in kernel cache");
    if (cached_count != 0) {
        fprintf(stderr, "empty graph A kernel cache reported %lld entries\n",
                (long long)cached_count);
        return 0;
    }
    printf("PASS cuDNN Backend KernelCache attr 2401 reports no cached entry\n");

    CACHE_CHECK(create_descriptor(resources,
                                  CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR,
                                  &plan_a),
                "create graph A plan");
    CACHE_CHECK(cudnnBackendSetAttribute(
                    plan_a, CUDNN_ATTR_EXECUTION_PLAN_HANDLE,
                    CUDNN_TYPE_HANDLE, 1, &handle),
                "set graph A plan handle");
    CACHE_CHECK(cudnnBackendSetAttribute(
                    plan_a, CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,
                    CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &config_a),
                "set graph A plan config");
    CACHE_CHECK(cudnnBackendSetAttribute(
                    plan_a, CUDNN_ATTR_EXECUTION_PLAN_KERNEL_CACHE,
                    CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &cache),
                "set graph A plan kernel cache");
    CACHE_CHECK(cudnnBackendFinalize(plan_a),
                "finalize graph A plan with its kernel cache");

    cudnnBackendDescriptor_t returned_cache = NULL;
    int64_t returned_cache_count = 1;
    CACHE_CHECK(cudnnBackendGetAttribute(
                    plan_a, CUDNN_ATTR_EXECUTION_PLAN_KERNEL_CACHE,
                    CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &returned_cache_count,
                    &returned_cache),
                "get graph A plan kernel cache");
    if (returned_cache_count != 1 || returned_cache != cache) {
        fprintf(stderr, "graph A plan did not retain its kernel cache\n");
        return 0;
    }
    printf("PASS cuDNN Backend KernelCache attrs 2400/406 on matching graph\n");

    CACHE_CHECK(create_descriptor(resources,
                                  CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR,
                                  &graph_b),
                "create graph B");
    CACHE_CHECK(cudnnBackendSetAttribute(
                    graph_b, CUDNN_ATTR_OPERATIONGRAPH_OPS,
                    CUDNN_TYPE_BACKEND_DESCRIPTOR, operation_count,
                    (void *)operations),
                "set graph B operations");
    CACHE_CHECK(cudnnBackendSetAttribute(
                    graph_b, CUDNN_ATTR_OPERATIONGRAPH_HANDLE,
                    CUDNN_TYPE_HANDLE, 1, &handle),
                "set graph B handle");
    CACHE_CHECK(cudnnBackendFinalize(graph_b), "finalize graph B");

    CACHE_CHECK(create_descriptor(resources, CUDNN_BACKEND_ENGINE_DESCRIPTOR,
                                  &engine_b),
                "create graph B engine");
    CACHE_CHECK(cudnnBackendSetAttribute(
                    engine_b, CUDNN_ATTR_ENGINE_OPERATION_GRAPH,
                    CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &graph_b),
                "bind graph B engine");
    CACHE_CHECK(cudnnBackendSetAttribute(
                    engine_b, CUDNN_ATTR_ENGINE_GLOBAL_INDEX,
                    CUDNN_TYPE_INT64, 1, &global_index),
                "set graph B engine index");
    CACHE_CHECK(cudnnBackendFinalize(engine_b), "finalize graph B engine");

    CACHE_CHECK(create_descriptor(resources, CUDNN_BACKEND_ENGINECFG_DESCRIPTOR,
                                  &config_b),
                "create graph B engine config");
    CACHE_CHECK(cudnnBackendSetAttribute(
                    config_b, CUDNN_ATTR_ENGINECFG_ENGINE,
                    CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &engine_b),
                "set graph B engine config");
    CACHE_CHECK(cudnnBackendFinalize(config_b),
                "finalize graph B engine config");

    CACHE_CHECK(create_descriptor(resources,
                                  CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR,
                                  &plan_b),
                "create graph B plan");
    CACHE_CHECK(cudnnBackendSetAttribute(
                    plan_b, CUDNN_ATTR_EXECUTION_PLAN_HANDLE,
                    CUDNN_TYPE_HANDLE, 1, &handle),
                "set graph B plan handle");
    CACHE_CHECK(cudnnBackendSetAttribute(
                    plan_b, CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,
                    CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &config_b),
                "set graph B plan config");
    CACHE_CHECK(cudnnBackendSetAttribute(
                    plan_b, CUDNN_ATTR_EXECUTION_PLAN_KERNEL_CACHE,
                    CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &cache),
                "set graph A cache on graph B plan");
    status = cudnnBackendFinalize(plan_b);
    if (status != CUDNN_STATUS_BAD_PARAM) {
        fprintf(stderr,
                "graph B accepted graph A kernel cache; expected BAD_PARAM, got %d\n",
                (int)status);
        return 0;
    }
    printf("PASS cuDNN Backend KernelCache rejects cache from another graph\n");

#undef CACHE_CHECK
    return 1;
}

static int run_plan(cudnnHandle_t handle,
                    cudnnBackendDescriptor_t graph,
                    bool use_heuristics,
                    const int64_t *variant_uids,
                    void *const *variant_pointers,
                    int64_t variant_count,
                    size_t output_bytes,
                    float *device_output,
                    float sentinel,
                    const float *expected,
                    const char *path_name,
                    bool require_relu_mixture)
{
    cudnnBackendDescriptor_t engine = NULL;
    cudnnBackendDescriptor_t engine_config = NULL;
    cudnnBackendDescriptor_t heuristic_engine = NULL;
    cudnnBackendDescriptor_t heuristics = NULL;
    cudnnBackendDescriptor_t plan = NULL;
    cudnnBackendDescriptor_t variant_pack = NULL;
    cudnnBackendDescriptor_t *config_results = NULL;
    cudnnBackendDescriptor_t *created_config_results = NULL;
    int64_t result_count = 0;
    cudaStream_t execution_stream = NULL;
    cudaGraph_t capture = NULL;
    cudaGraphExec_t executable = NULL;
    bool capture_active = false;
    void *workspace = NULL;
    float *sentinel_values = NULL;
    float *actual = NULL;
    int passed = 0;

    if (use_heuristics) {
        if (cudnnBackendCreateDescriptor(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR,
                                         &heuristics) != CUDNN_STATUS_SUCCESS) {
            fprintf(stderr, "could not create cuDNN heuristics descriptor\n");
            goto cleanup;
        }
        cudnnBackendHeurMode_t mode = CUDNN_HEUR_MODE_A;
        if (cudnnBackendSetAttribute(
                heuristics, CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH,
                CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &graph) !=
                CUDNN_STATUS_SUCCESS ||
            cudnnBackendSetAttribute(
                heuristics, CUDNN_ATTR_ENGINEHEUR_MODE,
                CUDNN_TYPE_HEUR_MODE, 1, &mode) != CUDNN_STATUS_SUCCESS ||
            cudnnBackendFinalize(heuristics) != CUDNN_STATUS_SUCCESS) {
            fprintf(stderr, "could not finalize cuDNN heuristics descriptor\n");
            goto cleanup;
        }

        if (cudnnBackendGetAttribute(
                heuristics, CUDNN_ATTR_ENGINEHEUR_RESULTS,
                CUDNN_TYPE_BACKEND_DESCRIPTOR, 0, &result_count, NULL) !=
                CUDNN_STATUS_SUCCESS || result_count < 1 || result_count > 16) {
            fprintf(stderr, "cuDNN heuristics returned no engine configs\n");
            goto cleanup;
        }
        config_results = calloc((size_t)result_count,
                                sizeof(*config_results));
        created_config_results = calloc((size_t)result_count,
                                        sizeof(*created_config_results));
        if (!config_results || !created_config_results) {
            fprintf(stderr, "could not allocate heuristics result descriptors\n");
            goto cleanup;
        }
        for (int64_t index = 0; index < result_count; ++index) {
            config_results[index] = NULL;
            if (cudnnBackendCreateDescriptor(
                    CUDNN_BACKEND_ENGINECFG_DESCRIPTOR,
                    &created_config_results[index]) != CUDNN_STATUS_SUCCESS) {
                fprintf(stderr, "could not create engine config descriptor\n");
                goto cleanup;
            }
            config_results[index] = created_config_results[index];
        }
        int64_t returned_count = result_count;
        if (cudnnBackendGetAttribute(
                heuristics, CUDNN_ATTR_ENGINEHEUR_RESULTS,
                CUDNN_TYPE_BACKEND_DESCRIPTOR, result_count, &returned_count,
                config_results) != CUDNN_STATUS_SUCCESS ||
            returned_count < 1 || returned_count > result_count) {
            fprintf(stderr, "could not read heuristic engine configs\n");
            goto cleanup;
        }
        for (int64_t index = 0; index < returned_count; ++index) {
            if (config_results[index] != created_config_results[index]) {
                fprintf(stderr,
                        "heuristics replaced caller-created engine config %lld\n",
                        (long long)index);
                goto cleanup;
            }
        }
        engine_config = created_config_results[0];

        if (cudnnBackendCreateDescriptor(CUDNN_BACKEND_ENGINE_DESCRIPTOR,
                                         &heuristic_engine) !=
            CUDNN_STATUS_SUCCESS) {
            fprintf(stderr, "could not create engine destination descriptor\n");
            goto cleanup;
        }
        int64_t engine_count = 1;
        if (cudnnBackendGetAttribute(
                engine_config, CUDNN_ATTR_ENGINECFG_ENGINE,
                CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &engine_count,
                heuristic_engine) != CUDNN_STATUS_SUCCESS ||
            engine_count != 1) {
            fprintf(stderr, "could not populate caller-created engine descriptor\n");
            goto cleanup;
        }
        int64_t global_index = -1;
        int64_t global_index_count = 1;
        if (cudnnBackendGetAttribute(
                heuristic_engine, CUDNN_ATTR_ENGINE_GLOBAL_INDEX,
                CUDNN_TYPE_INT64, 1, &global_index_count,
                &global_index) != CUDNN_STATUS_SUCCESS ||
            global_index_count != 1 || global_index != 0) {
            fprintf(stderr, "caller-created engine descriptor was not usable\n");
            goto cleanup;
        }
    } else {
        if (cudnnBackendCreateDescriptor(CUDNN_BACKEND_ENGINE_DESCRIPTOR,
                                         &engine) != CUDNN_STATUS_SUCCESS) {
            fprintf(stderr, "could not create explicit engine descriptor\n");
            goto cleanup;
        }
        int64_t global_index = 0;
        if (cudnnBackendSetAttribute(
                engine, CUDNN_ATTR_ENGINE_OPERATION_GRAPH,
                CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &graph) !=
                CUDNN_STATUS_SUCCESS ||
            cudnnBackendSetAttribute(
                engine, CUDNN_ATTR_ENGINE_GLOBAL_INDEX,
                CUDNN_TYPE_INT64, 1, &global_index) !=
                CUDNN_STATUS_SUCCESS ||
            cudnnBackendFinalize(engine) != CUDNN_STATUS_SUCCESS) {
            fprintf(stderr, "could not finalize explicit engine index 0\n");
            goto cleanup;
        }
        if (cudnnBackendCreateDescriptor(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR,
                                         &engine_config) !=
            CUDNN_STATUS_SUCCESS) {
            fprintf(stderr, "could not create engine config descriptor\n");
            goto cleanup;
        }
        if (cudnnBackendSetAttribute(
                engine_config, CUDNN_ATTR_ENGINECFG_ENGINE,
                CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &engine) !=
                CUDNN_STATUS_SUCCESS ||
            cudnnBackendFinalize(engine_config) != CUDNN_STATUS_SUCCESS) {
            fprintf(stderr, "could not finalize explicit engine config\n");
            goto cleanup;
        }
    }

    if (cudnnBackendCreateDescriptor(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR,
                                     &plan) != CUDNN_STATUS_SUCCESS) {
        fprintf(stderr, "could not create execution plan descriptor\n");
        goto cleanup;
    }
    if (cudnnBackendSetAttribute(
            plan, CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE,
            1, &handle) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(
            plan, CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,
            CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &engine_config) !=
            CUDNN_STATUS_SUCCESS ||
        cudnnBackendFinalize(plan) != CUDNN_STATUS_SUCCESS) {
        fprintf(stderr, "could not finalize execution plan\n");
        goto cleanup;
    }

    int64_t workspace_size = 0;
    int64_t returned_elements = 1;
    if (cudnnBackendGetAttribute(
            plan, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE, CUDNN_TYPE_INT64,
            1, &returned_elements, &workspace_size) != CUDNN_STATUS_SUCCESS ||
        workspace_size < 0) {
        fprintf(stderr, "could not query execution plan workspace size\n");
        goto cleanup;
    }
    if (workspace_size > 0 &&
        cudaMalloc(&workspace, (size_t)workspace_size) != cudaSuccess) {
        fprintf(stderr, "could not allocate %lld workspace bytes\n",
                (long long)workspace_size);
        goto cleanup;
    }

    sentinel_values = malloc(output_bytes);
    if (!sentinel_values) {
        fprintf(stderr, "could not allocate output sentinel\n");
        goto cleanup;
    }
    for (size_t index = 0; index < output_bytes / sizeof(float); ++index)
        sentinel_values[index] = sentinel;
    if (cudaMemcpy(device_output, sentinel_values, output_bytes,
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        fprintf(stderr, "could not initialize output sentinel\n");
        goto cleanup;
    }
    int64_t invalid_uids[8];
    void *invalid_pointers[8];
    if (variant_count > 8) {
        fprintf(stderr, "variant test buffer is too small\n");
        goto cleanup;
    }
    memcpy(invalid_uids, variant_uids,
           (size_t)variant_count * sizeof(*variant_uids));
    memcpy(invalid_pointers, variant_pointers,
           (size_t)variant_count * sizeof(*variant_pointers));
    invalid_uids[1] = INT64_C(999999);

    if (cudnnBackendCreateDescriptor(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR,
                                     &variant_pack) != CUDNN_STATUS_SUCCESS) {
        fprintf(stderr, "could not create invalid variant pack\n");
        goto cleanup;
    }
    if (cudnnBackendSetAttribute(
            variant_pack, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64,
            variant_count, invalid_uids) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(
            variant_pack, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS,
            CUDNN_TYPE_VOID_PTR, variant_count, invalid_pointers) !=
            CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(
            variant_pack, CUDNN_ATTR_VARIANT_PACK_WORKSPACE,
            CUDNN_TYPE_VOID_PTR, 1, &workspace) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendFinalize(variant_pack) != CUDNN_STATUS_SUCCESS) {
        fprintf(stderr, "could not finalize invalid variant pack\n");
        goto cleanup;
    }
    cudnnStatus_t invalid_status =
        cudnnBackendExecute(handle, plan, variant_pack);
    if (invalid_status == CUDNN_STATUS_SUCCESS) {
        fprintf(stderr, "execution accepted an unknown tensor UID\n");
        goto cleanup;
    }
    CHECK_CUDNN(cudnnGetStream(handle, &execution_stream));
    CHECK_CUDA(cudaStreamSynchronize(execution_stream));
    float *sentinel_check = malloc(output_bytes);
    if (!sentinel_check) {
        fprintf(stderr, "could not allocate output sentinel check\n");
        goto cleanup;
    }
    cudaError_t copy_status = cudaMemcpy(sentinel_check, device_output,
                                         output_bytes,
                                         cudaMemcpyDeviceToHost);
    if (copy_status != cudaSuccess) {
        free(sentinel_check);
        fprintf(stderr, "could not verify invalid-pack output\n");
        goto cleanup;
    }
    int untouched = 1;
    size_t output_count = output_bytes / sizeof(float);
    for (size_t index = 0; index < output_count; ++index) {
        if (sentinel_check[index] != sentinel) {
            untouched = 0;
            break;
        }
    }
    free(sentinel_check);
    if (!untouched) {
        fprintf(stderr, "invalid variant pack partially modified output\n");
        goto cleanup;
    }
    (void)cudnnBackendDestroyDescriptor(variant_pack);
    variant_pack = NULL;

    /* Workspace size is often zero for this NVK implementation. Where the
     * selected engine needs storage, ensure a short buffer is rejected before
     * any output is written. */
    if (workspace_size > 0) {
        size_t short_size = (size_t)workspace_size - 1u;
        void *short_workspace = NULL;
        if (short_size > 0 &&
            cudaMalloc(&short_workspace, short_size) != cudaSuccess) {
            fprintf(stderr, "could not allocate short workspace\n");
            goto cleanup;
        }
        void *good_workspace = workspace;
        workspace = short_workspace;
        cudnnStatus_t short_status = CUDNN_STATUS_SUCCESS;
        if (cudnnBackendCreateDescriptor(
                CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR,
                &variant_pack) != CUDNN_STATUS_SUCCESS) {
            workspace = good_workspace;
            if (short_workspace) (void)cudaFree(short_workspace);
            fprintf(stderr, "could not create short-workspace pack\n");
            goto cleanup;
        }
        if (cudnnBackendSetAttribute(
                variant_pack, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS,
                CUDNN_TYPE_INT64, variant_count,
                (void *)variant_uids) != CUDNN_STATUS_SUCCESS ||
            cudnnBackendSetAttribute(
                variant_pack, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS,
                CUDNN_TYPE_VOID_PTR, variant_count,
                (void *)variant_pointers) != CUDNN_STATUS_SUCCESS ||
            cudnnBackendSetAttribute(
                variant_pack, CUDNN_ATTR_VARIANT_PACK_WORKSPACE,
                CUDNN_TYPE_VOID_PTR, 1, &workspace) != CUDNN_STATUS_SUCCESS ||
            cudnnBackendFinalize(variant_pack) != CUDNN_STATUS_SUCCESS) {
            workspace = good_workspace;
            if (short_workspace) (void)cudaFree(short_workspace);
            fprintf(stderr, "could not finalize short-workspace pack\n");
            goto cleanup;
        }
        short_status = cudnnBackendExecute(handle, plan, variant_pack);
        workspace = good_workspace;
        if (short_status == CUDNN_STATUS_SUCCESS) {
            if (short_workspace) (void)cudaFree(short_workspace);
            fprintf(stderr, "execution accepted undersized workspace\n");
            goto cleanup;
        }
        if (cudaStreamSynchronize(execution_stream) != cudaSuccess) {
            if (short_workspace) (void)cudaFree(short_workspace);
            fprintf(stderr, "could not verify undersized-workspace output\n");
            goto cleanup;
        }
        float *short_check = malloc(output_bytes);
        if (!short_check) {
            if (short_workspace) (void)cudaFree(short_workspace);
            fprintf(stderr, "could not allocate short-workspace check\n");
            goto cleanup;
        }
        cudaError_t short_copy = cudaMemcpy(short_check, device_output,
                                             output_bytes,
                                             cudaMemcpyDeviceToHost);
        int short_untouched = short_copy == cudaSuccess;
        for (size_t index = 0; short_untouched &&
                               index < output_count; ++index) {
            if (short_check[index] != sentinel)
                short_untouched = 0;
        }
        free(short_check);
        (void)cudnnBackendDestroyDescriptor(variant_pack);
        variant_pack = NULL;
        if (!short_untouched) {
            if (short_workspace) (void)cudaFree(short_workspace);
            fprintf(stderr, "undersized-workspace execution changed output\n");
            goto cleanup;
        }
        if (short_workspace) (void)cudaFree(short_workspace);
    }

    if (cudnnBackendCreateDescriptor(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR,
                                     &variant_pack) != CUDNN_STATUS_SUCCESS) {
        fprintf(stderr, "could not create valid variant pack\n");
        goto cleanup;
    }
    if (cudnnBackendSetAttribute(
            variant_pack, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64,
            variant_count, (void *)variant_uids) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(
            variant_pack, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS,
            CUDNN_TYPE_VOID_PTR, variant_count,
            (void *)variant_pointers) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(
            variant_pack, CUDNN_ATTR_VARIANT_PACK_WORKSPACE,
            CUDNN_TYPE_VOID_PTR, 1, &workspace) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendFinalize(variant_pack) != CUDNN_STATUS_SUCCESS) {
        fprintf(stderr, "could not finalize valid variant pack\n");
        goto cleanup;
    }

    CHECK_CUDNN(cudnnBackendExecute(handle, plan, variant_pack));
    CHECK_CUDNN(cudnnGetStream(handle, &execution_stream));
    CHECK_CUDA(cudaStreamSynchronize(execution_stream));
    actual = malloc(output_bytes);
    if (!actual) {
        fprintf(stderr, "could not allocate output result\n");
        goto cleanup;
    }
    copy_status = cudaMemcpy(actual, device_output, output_bytes,
                             cudaMemcpyDeviceToHost);
    if (copy_status != cudaSuccess) {
        fprintf(stderr, "could not read graph output\n");
        goto cleanup;
    }
    if (!compare_output(actual, expected, output_count, path_name,
                        require_relu_mixture))
        goto cleanup;

    CHECK_CUDA(cudaMemcpy(device_output, sentinel_values, output_bytes,
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaStreamBeginCapture(execution_stream, cudaStreamCaptureModeGlobal));
    capture_active = true;
    CHECK_CUDNN(cudnnBackendExecute(handle, plan, variant_pack));
    cudaError_t ended = cudaStreamEndCapture(execution_stream, &capture);
    capture_active = false;
    CHECK_CUDA(ended);
    size_t node_count = 0;
    CHECK_CUDA(cudaGraphGetNodes(capture, NULL, &node_count));
    cudaGraphNode_t nodes[3];
    if (node_count != (require_relu_mixture ? 3u : 1u)) {
        fprintf(stderr, "%s captured an unexpected number of nodes: %zu\n",
                path_name, node_count);
        goto cleanup;
    }
    CHECK_CUDA(cudaGraphGetNodes(capture, nodes, &node_count));
    for (size_t i = 0; i < node_count; ++i) {
        enum cudaGraphNodeType type;
        CHECK_CUDA(cudaGraphNodeGetType(nodes[i], &type));
        if (type != cudaGraphNodeTypeKernel) {
            fprintf(stderr, "%s captured a non-kernel node\n", path_name);
            goto cleanup;
        }
    }
    CHECK_CUDA(cudaMemcpy(actual, device_output, output_bytes, cudaMemcpyDeviceToHost));
    if (memcmp(actual, sentinel_values, output_bytes) != 0) {
        fprintf(stderr, "%s changed output during capture\n", path_name);
        goto cleanup;
    }
    CHECK_CUDA(cudaGraphInstantiateWithFlags(&executable, capture, 0));
    CHECK_CUDA(cudaGraphDestroy(capture));
    capture = NULL;
    CHECK_CUDA(cudaGraphLaunch(executable, execution_stream));
    CHECK_CUDA(cudaStreamSynchronize(execution_stream));
    CHECK_CUDA(cudaMemcpy(actual, device_output, output_bytes, cudaMemcpyDeviceToHost));
    char replay_name[128];
    snprintf(replay_name, sizeof(replay_name), "CUDA Graph replay: %s", path_name);
    passed = compare_output(actual, expected, output_count, replay_name,
                            require_relu_mixture);

cleanup:
    if (capture_active)
        (void)cudaStreamEndCapture(execution_stream, &capture);
    if (executable)
        (void)cudaGraphExecDestroy(executable);
    if (capture)
        (void)cudaGraphDestroy(capture);
    free(actual);
    free(sentinel_values);
    if (variant_pack)
        (void)cudnnBackendDestroyDescriptor(variant_pack);
    if (plan)
        (void)cudnnBackendDestroyDescriptor(plan);
    if (heuristic_engine)
        (void)cudnnBackendDestroyDescriptor(heuristic_engine);
    if (heuristics)
        (void)cudnnBackendDestroyDescriptor(heuristics);
    if (created_config_results) {
        for (int64_t index = 0; index < result_count; ++index) {
            if (config_results && config_results[index] &&
                config_results[index] != created_config_results[index])
                (void)cudnnBackendDestroyDescriptor(config_results[index]);
            if (created_config_results[index])
                (void)cudnnBackendDestroyDescriptor(
                    created_config_results[index]);
        }
        free(created_config_results);
    } else if (engine_config) {
        (void)cudnnBackendDestroyDescriptor(engine_config);
    }
    free(config_results);
    if (engine)
        (void)cudnnBackendDestroyDescriptor(engine);
    if (workspace) (void)cudaFree(workspace);
    return passed;
}

static int run_fused_conv_bias_relu(void)
{
    GraphResources resources = {0};
    cudnnHandle_t handle = NULL;
    cudaStream_t stream = NULL;
    cudnnBackendDescriptor_t input_descriptor = NULL;
    cudnnBackendDescriptor_t filter_descriptor = NULL;
    cudnnBackendDescriptor_t convolution_output_descriptor = NULL;
    cudnnBackendDescriptor_t bias_descriptor = NULL;
    cudnnBackendDescriptor_t added_descriptor = NULL;
    cudnnBackendDescriptor_t output_descriptor = NULL;
    cudnnBackendDescriptor_t convolution = NULL;
    cudnnBackendDescriptor_t forward_operation = NULL;
    cudnnBackendDescriptor_t add_pointwise = NULL;
    cudnnBackendDescriptor_t add_operation = NULL;
    cudnnBackendDescriptor_t relu_pointwise = NULL;
    cudnnBackendDescriptor_t relu_operation = NULL;
    cudnnBackendDescriptor_t graph = NULL;
    const size_t input_count =
        kBatch * kInputChannels * kInputHeight * kInputWidth;
    const size_t filter_count = kOutputChannels * kInputChannels *
                                kKernelHeight * kKernelWidth;
    const size_t bias_count = kOutputChannels;
    const size_t output_count =
        kBatch * kOutputChannels * kOutputHeight * kOutputWidth;
    const size_t input_storage_count = input_count + 2u * kGuardElements;
    const size_t filter_storage_count = filter_count + 2u * kGuardElements;
    const size_t bias_storage_count = bias_count + 2u * kGuardElements;
    const size_t output_storage_count = output_count + 2u * kGuardElements;
    float *host_input = NULL, *host_filter = NULL, *host_bias = NULL;
    float *host_expected = NULL;
    float *input_storage = NULL, *filter_storage = NULL, *bias_storage = NULL;
    float *output_storage = NULL;
    float *device_output = NULL;
    void *device_input_storage = NULL, *device_filter_storage = NULL;
    void *device_bias_storage = NULL, *device_output_storage = NULL;
    int passed = 0;
    const float guard = 1234.5f;
    const float sentinel = -777.0f;
    const int64_t input_dims[4] = {
        kBatch, kInputChannels, kInputHeight, kInputWidth
    };
    const int64_t input_strides[4] = {
        kInputChannels * kInputHeight * kInputWidth,
        kInputHeight * kInputWidth, kInputWidth, 1
    };
    const int64_t filter_dims[4] = {
        kOutputChannels, kInputChannels, kKernelHeight, kKernelWidth
    };
    const int64_t filter_strides[4] = {
        kInputChannels * kKernelHeight * kKernelWidth,
        kKernelHeight * kKernelWidth, kKernelWidth, 1
    };
    const int64_t output_dims[4] = {
        kBatch, kOutputChannels, kOutputHeight, kOutputWidth
    };
    const int64_t output_strides[4] = {
        kOutputChannels * kOutputHeight * kOutputWidth,
        kOutputHeight * kOutputWidth, kOutputWidth, 1
    };
    const int64_t bias_dims[4] = {1, kOutputChannels, 1, 1};
    const int64_t bias_strides[4] = {kOutputChannels, 1, 1, 1};
    float alpha = 1.0f, beta = 0.0f;

    host_input = malloc(input_count * sizeof(*host_input));
    host_filter = malloc(filter_count * sizeof(*host_filter));
    host_bias = malloc(bias_count * sizeof(*host_bias));
    host_expected = malloc(output_count * sizeof(*host_expected));
    input_storage = malloc(input_storage_count * sizeof(*input_storage));
    filter_storage = malloc(filter_storage_count * sizeof(*filter_storage));
    bias_storage = malloc(bias_storage_count * sizeof(*bias_storage));
    output_storage = malloc(output_storage_count * sizeof(*output_storage));
    if (!host_input || !host_filter || !host_bias || !host_expected ||
        !input_storage || !filter_storage || !bias_storage || !output_storage) {
        fprintf(stderr, "host allocation failed in convolution graph test\n");
        goto cleanup;
    }
    initialize_data(host_input, host_filter, host_bias);
    reference_conv_bias_relu(host_input, host_filter, host_bias, host_expected);
    for (size_t index = 0; index < input_storage_count; ++index)
        input_storage[index] = guard;
    for (size_t index = 0; index < filter_storage_count; ++index)
        filter_storage[index] = guard;
    for (size_t index = 0; index < bias_storage_count; ++index)
        bias_storage[index] = guard;
    for (size_t index = 0; index < output_storage_count; ++index)
        output_storage[index] = guard;
    for (size_t index = 0; index < output_count; ++index)
        output_storage[kGuardElements + index] = sentinel;
    memcpy(input_storage + kGuardElements, host_input,
           input_count * sizeof(*host_input));
    memcpy(filter_storage + kGuardElements, host_filter,
           filter_count * sizeof(*host_filter));
    memcpy(bias_storage + kGuardElements, host_bias,
           bias_count * sizeof(*host_bias));

    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK_CUDNN(cudnnCreate(&handle));
    CHECK_CUDNN(cudnnSetStream(handle, stream));
    CHECK_CUDA(cudaMalloc(&device_input_storage,
                          input_storage_count * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&device_filter_storage,
                          filter_storage_count * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&device_bias_storage,
                          bias_storage_count * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&device_output_storage,
                          output_storage_count * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(device_input_storage, input_storage,
                          input_storage_count * sizeof(float),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(device_filter_storage, filter_storage,
                          filter_storage_count * sizeof(float),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(device_bias_storage, bias_storage,
                          bias_storage_count * sizeof(float),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(device_output_storage, output_storage,
                          output_storage_count * sizeof(float),
                          cudaMemcpyHostToDevice));

    input_descriptor = make_tensor(&resources, kUidInput, input_dims,
                                   input_strides, false);
    filter_descriptor = make_tensor(&resources, kUidFilter, filter_dims,
                                    filter_strides, false);
    convolution_output_descriptor = make_tensor(
        &resources, kUidConv, output_dims, output_strides, true);
    bias_descriptor = make_tensor(&resources, kUidBias, bias_dims,
                                  bias_strides, false);
    added_descriptor = make_tensor(&resources, kUidAdded, output_dims,
                                   output_strides, true);
    output_descriptor = make_tensor(&resources, kUidOutput, output_dims,
                                    output_strides, false);
    if (!input_descriptor || !filter_descriptor ||
        !convolution_output_descriptor || !bias_descriptor ||
        !added_descriptor || !output_descriptor) {
        fprintf(stderr, "could not create/finalize tensor descriptors\n");
        goto cleanup;
    }
    convolution = make_convolution(&resources, 1, 1);
    if (!convolution) {
        fprintf(stderr, "could not create/finalize convolution descriptor\n");
        goto cleanup;
    }

    if (create_descriptor(&resources,
            CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR,
            &forward_operation) != CUDNN_STATUS_SUCCESS) {
        fprintf(stderr, "could not create convolution forward operation\n");
        goto cleanup;
    }
    SET_ATTRIBUTE(forward_operation, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X,
                  CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &input_descriptor);
    SET_ATTRIBUTE(forward_operation, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W,
                  CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &filter_descriptor);
    SET_ATTRIBUTE(forward_operation, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y,
                  CUDNN_TYPE_BACKEND_DESCRIPTOR, 1,
                  &convolution_output_descriptor);
    SET_ATTRIBUTE(forward_operation,
                  CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC,
                  CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &convolution);
    SET_ATTRIBUTE(forward_operation,
                  CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA,
                  CUDNN_TYPE_FLOAT, 1, &alpha);
    SET_ATTRIBUTE(forward_operation,
                  CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA,
                  CUDNN_TYPE_FLOAT, 1, &beta);
    FINALIZE(forward_operation);

    add_pointwise = make_pointwise(&resources, CUDNN_POINTWISE_ADD);
    relu_pointwise = make_pointwise(&resources, CUDNN_POINTWISE_RELU_FWD);
    if (!add_pointwise || !relu_pointwise) {
        fprintf(stderr, "could not create/finalize pointwise descriptors\n");
        goto cleanup;
    }
    add_operation = make_pointwise_operation(
        &resources, add_pointwise, convolution_output_descriptor,
        bias_descriptor, added_descriptor);
    relu_operation = make_pointwise_operation(
        &resources, relu_pointwise, added_descriptor, NULL, output_descriptor);
    if (!add_operation || !relu_operation) {
        fprintf(stderr, "could not create/finalize pointwise operations\n");
        goto cleanup;
    }

    if (create_descriptor(&resources,
                          CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR,
                          &graph) != CUDNN_STATUS_SUCCESS) {
        fprintf(stderr, "could not create operation graph\n");
        goto cleanup;
    }
    /* Deliberately provide operations out of dependency order. Graph
     * construction has to establish the conv -> add -> ReLU dataflow by UID. */
    cudnnBackendDescriptor_t operations[3] = {
        relu_operation, forward_operation, add_operation
    };
    SET_ATTRIBUTE(graph, CUDNN_ATTR_OPERATIONGRAPH_OPS,
                  CUDNN_TYPE_BACKEND_DESCRIPTOR, 3, operations);
    SET_ATTRIBUTE(graph, CUDNN_ATTR_OPERATIONGRAPH_HANDLE,
                  CUDNN_TYPE_HANDLE, 1, &handle);
    FINALIZE(graph);
    if (!run_kernel_cache_binding_tests(&resources, handle, graph,
                                        operations, 3))
        goto cleanup;

    device_output = (float *)device_output_storage + kGuardElements;
    const int64_t variant_uids[4] = {
        kUidOutput, kUidBias, kUidInput, kUidFilter
    };
    void *variant_pointers[4] = {
        device_output,
        (float *)device_bias_storage + kGuardElements,
        (float *)device_input_storage + kGuardElements,
        (float *)device_filter_storage + kGuardElements
    };
    const size_t output_bytes = output_count * sizeof(float);
    if (!run_plan(handle, graph, true, variant_uids, variant_pointers, 4,
                  output_bytes, device_output, sentinel, host_expected,
                  "heuristics A", true) ||
        !run_plan(handle, graph, false, variant_uids, variant_pointers, 4,
                  output_bytes, device_output, sentinel, host_expected,
                  "explicit engine 0", true)) {
        goto cleanup;
    }

    CHECK_CUDA(cudaMemcpy(output_storage, device_output_storage,
                          output_storage_count * sizeof(float),
                          cudaMemcpyDeviceToHost));
    for (size_t index = 0; index < kGuardElements; ++index) {
        if (output_storage[index] != guard ||
            output_storage[kGuardElements + output_count + index] != guard) {
            fprintf(stderr, "output guard changed at %zu\n", index);
            goto cleanup;
        }
    }
    passed = 1;
cleanup:
    destroy_descriptors(&resources);
    if (handle) (void)cudnnDestroy(handle);
    if (stream) (void)cudaStreamDestroy(stream);
    if (device_input_storage) (void)cudaFree(device_input_storage);
    if (device_filter_storage) (void)cudaFree(device_filter_storage);
    if (device_bias_storage) (void)cudaFree(device_bias_storage);
    if (device_output_storage) (void)cudaFree(device_output_storage);
    free(host_input);
    free(host_filter);
    free(host_bias);
    free(host_expected);
    free(input_storage);
    free(filter_storage);
    free(bias_storage);
    free(output_storage);
    return passed;
}


static void initialize_backward_data(float *input, float *filter,
                                     float *output_gradient)
{
    for (size_t index = 0; index < 2u * 4u * 4u; ++index)
        input[index] = (float)((int)(index * 3u % 13u) - 6) * 0.125f;
    for (size_t index = 0; index < 3u * 2u * 3u * 3u; ++index)
        filter[index] = (float)((int)(index * 5u % 17u) - 8) * 0.0625f;
    for (size_t index = 0; index < 3u * 2u * 2u; ++index)
        output_gradient[index] =
            (float)((int)(index * 7u % 11u) - 5) * 0.125f;
}

static void reference_backward_data(const float *filter,
                                   const float *output_gradient,
                                   float *input_gradient)
{
    for (int channel = 0; channel < 2; ++channel) {
        for (int y = 0; y < 4; ++y) {
            for (int x = 0; x < 4; ++x) {
                float sum = 0.0f;
                for (int output_channel = 0; output_channel < 3;
                     ++output_channel) {
                    for (int kernel_y = 0; kernel_y < 3; ++kernel_y) {
                        int output_y = y - kernel_y;
                        if (output_y < 0 || output_y >= 2)
                            continue;
                        for (int kernel_x = 0; kernel_x < 3; ++kernel_x) {
                            int output_x = x - kernel_x;
                            if (output_x < 0 || output_x >= 2)
                                continue;
                            size_t filter_index =
                                (((size_t)output_channel * 2u +
                                  (size_t)channel) *
                                     3u +
                                 (size_t)kernel_y) *
                                    3u +
                                (size_t)kernel_x;
                            size_t gradient_index =
                                ((size_t)output_channel * 2u +
                                 (size_t)output_y) *
                                    2u +
                                (size_t)output_x;
                            sum += filter[filter_index] *
                                   output_gradient[gradient_index];
                        }
                    }
                }
                input_gradient[((size_t)channel * 4u + (size_t)y) * 4u +
                               (size_t)x] = sum;
            }
        }
    }
}

static void reference_backward_filter(const float *input,
                                      const float *output_gradient,
                                      float *filter_gradient)
{
    for (int output_channel = 0; output_channel < 3; ++output_channel) {
        for (int channel = 0; channel < 2; ++channel) {
            for (int kernel_y = 0; kernel_y < 3; ++kernel_y) {
                for (int kernel_x = 0; kernel_x < 3; ++kernel_x) {
                    float sum = 0.0f;
                    for (int output_y = 0; output_y < 2; ++output_y) {
                        for (int output_x = 0; output_x < 2; ++output_x) {
                            size_t input_index =
                                ((size_t)channel * 4u +
                                 (size_t)(output_y + kernel_y)) *
                                    4u +
                                (size_t)(output_x + kernel_x);
                            size_t gradient_index =
                                ((size_t)output_channel * 2u +
                                 (size_t)output_y) *
                                    2u +
                                (size_t)output_x;
                            sum += input[input_index] *
                                   output_gradient[gradient_index];
                        }
                    }
                    size_t filter_index =
                        (((size_t)output_channel * 2u + (size_t)channel) *
                             3u +
                         (size_t)kernel_y) *
                            3u +
                        (size_t)kernel_x;
                    filter_gradient[filter_index] = sum;
                }
            }
        }
    }
}

static int run_backward_graph_case(bool backward_data)
{
    GraphResources resources = {0};
    cudnnHandle_t handle = NULL;
    cudaStream_t stream = NULL;
    cudnnBackendDescriptor_t x_desc = NULL, w_desc = NULL;
    cudnnBackendDescriptor_t dy_desc = NULL, dx_desc = NULL, dw_desc = NULL;
    cudnnBackendDescriptor_t convolution = NULL, operation = NULL;
    cudnnBackendDescriptor_t graph = NULL;
    const size_t x_count = 2u * 4u * 4u;
    const size_t w_count = 3u * 2u * 3u * 3u;
    const size_t dy_count = 3u * 2u * 2u;
    const size_t output_count = backward_data ? x_count : w_count;
    const size_t x_storage_count = x_count + 2u * kGuardElements;
    const size_t w_storage_count = w_count + 2u * kGuardElements;
    const size_t dy_storage_count = dy_count + 2u * kGuardElements;
    const size_t output_storage_count =
        output_count + 2u * kGuardElements;
    const float guard = 2345.5f;
    const float sentinel = -951.25f;
    float *input = NULL, *filter = NULL, *output_gradient = NULL;
    float *expected = NULL, *actual_storage = NULL;
    float *input_storage = NULL, *filter_storage = NULL;
    float *dy_storage = NULL, *output_storage = NULL;
    void *device_x_storage = NULL, *device_w_storage = NULL;
    void *device_dy_storage = NULL, *device_output_storage = NULL;
    int passed = 0;
    const int64_t x_dims[4] = {1, 2, 4, 4};
    const int64_t x_strides[4] = {32, 16, 4, 1};
    const int64_t w_dims[4] = {3, 2, 3, 3};
    const int64_t w_strides[4] = {18, 9, 3, 1};
    const int64_t dy_dims[4] = {1, 3, 2, 2};
    const int64_t dy_strides[4] = {12, 4, 2, 1};
    float alpha = 1.0f, beta = 0.0f;
    int64_t input_uid = 211, filter_uid = 223, dy_uid = 227;
    int64_t output_uid = backward_data ? 229 : 233;
    input = malloc(x_count * sizeof(*input));
    filter = malloc(w_count * sizeof(*filter));
    output_gradient = malloc(dy_count * sizeof(*output_gradient));
    expected = malloc(output_count * sizeof(*expected));
    input_storage = malloc(x_storage_count * sizeof(*input_storage));
    filter_storage = malloc(w_storage_count * sizeof(*filter_storage));
    dy_storage = malloc(dy_storage_count * sizeof(*dy_storage));
    output_storage = malloc(output_storage_count * sizeof(*output_storage));
    actual_storage = malloc(output_storage_count * sizeof(*actual_storage));
    if (!input || !filter || !output_gradient || !expected ||
        !input_storage || !filter_storage || !dy_storage || !output_storage ||
        !actual_storage) {
        fprintf(stderr, "host allocation failed in convolution backward test\n");
        goto cleanup;
    }
    initialize_backward_data(input, filter, output_gradient);
    if (backward_data)
        reference_backward_data(filter, output_gradient, expected);
    else
        reference_backward_filter(input, output_gradient, expected);
    for (size_t index = 0; index < x_storage_count; ++index)
        input_storage[index] = guard;
    for (size_t index = 0; index < w_storage_count; ++index)
        filter_storage[index] = guard;
    for (size_t index = 0; index < dy_storage_count; ++index)
        dy_storage[index] = guard;
    for (size_t index = 0; index < output_storage_count; ++index)
        output_storage[index] = guard;
    for (size_t index = 0; index < output_count; ++index)
        output_storage[kGuardElements + index] = sentinel;
    memcpy(input_storage + kGuardElements, input, x_count * sizeof(float));
    memcpy(filter_storage + kGuardElements, filter, w_count * sizeof(float));
    memcpy(dy_storage + kGuardElements, output_gradient,
           dy_count * sizeof(float));

    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK_CUDNN(cudnnCreate(&handle));
    CHECK_CUDNN(cudnnSetStream(handle, stream));
    CHECK_CUDA(cudaMalloc(&device_x_storage,
                          x_storage_count * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&device_w_storage,
                          w_storage_count * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&device_dy_storage,
                          dy_storage_count * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&device_output_storage,
                          output_storage_count * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(device_x_storage, input_storage,
                          x_storage_count * sizeof(float),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(device_w_storage, filter_storage,
                          w_storage_count * sizeof(float),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(device_dy_storage, dy_storage,
                          dy_storage_count * sizeof(float),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(device_output_storage, output_storage,
                          output_storage_count * sizeof(float),
                          cudaMemcpyHostToDevice));

    x_desc = make_tensor(&resources, input_uid, x_dims, x_strides, false);
    w_desc = make_tensor(&resources, filter_uid, w_dims, w_strides, false);
    dy_desc = make_tensor(&resources, dy_uid, dy_dims, dy_strides, false);
    if (!x_desc || !w_desc || !dy_desc) {
        fprintf(stderr, "could not create backward input descriptors\n");
        goto cleanup;
    }
    const int64_t dx_uid = output_uid;
    const int64_t dw_uid = output_uid;
    if (backward_data) {
        dx_desc = make_tensor(&resources, dx_uid, x_dims, x_strides, false);
        if (!dx_desc) {
            fprintf(stderr, "could not create dx tensor descriptor\n");
            goto cleanup;
        }
    } else {
        dw_desc = make_tensor(&resources, dw_uid, w_dims, w_strides, false);
        if (!dw_desc) {
            fprintf(stderr, "could not create dw tensor descriptor\n");
            goto cleanup;
        }
    }
    convolution = make_convolution(&resources, 0, 0);
    if (!convolution) {
        fprintf(stderr, "could not create backward convolution descriptor\n");
        goto cleanup;
    }
    cudnnBackendDescriptorType_t operation_type = backward_data
        ? CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR
        : CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR;
    if (create_descriptor(&resources, operation_type, &operation) !=
        CUDNN_STATUS_SUCCESS) {
        fprintf(stderr, "could not create backward operation\n");
        goto cleanup;
    }
    if (backward_data) {
        SET_ATTRIBUTE(operation,
                      CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_W,
                      CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &w_desc);
        SET_ATTRIBUTE(operation,
                      CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DY,
                      CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &dy_desc);
        SET_ATTRIBUTE(operation,
                      CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DX,
                      CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &dx_desc);
        SET_ATTRIBUTE(operation,
                      CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_CONV_DESC,
                      CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &convolution);
        SET_ATTRIBUTE(operation, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_ALPHA,
                      CUDNN_TYPE_FLOAT, 1, &alpha);
        SET_ATTRIBUTE(operation, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_BETA,
                      CUDNN_TYPE_FLOAT, 1, &beta);
    } else {
        SET_ATTRIBUTE(operation,
                      CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_X,
                      CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &x_desc);
        SET_ATTRIBUTE(operation,
                      CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DY,
                      CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &dy_desc);
        SET_ATTRIBUTE(operation,
                      CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DW,
                      CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &dw_desc);
        SET_ATTRIBUTE(operation,
                      CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_CONV_DESC,
                      CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &convolution);
        SET_ATTRIBUTE(operation,
                      CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_ALPHA,
                      CUDNN_TYPE_FLOAT, 1, &alpha);
        SET_ATTRIBUTE(operation,
                      CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_BETA,
                      CUDNN_TYPE_FLOAT, 1, &beta);
    }
    FINALIZE(operation);
    if (create_descriptor(&resources, CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR,
                          &graph) != CUDNN_STATUS_SUCCESS) {
        fprintf(stderr, "could not create backward operation graph\n");
        goto cleanup;
    }
    SET_ATTRIBUTE(graph, CUDNN_ATTR_OPERATIONGRAPH_OPS,
                  CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &operation);
    SET_ATTRIBUTE(graph, CUDNN_ATTR_OPERATIONGRAPH_HANDLE,
                  CUDNN_TYPE_HANDLE, 1, &handle);
    FINALIZE(graph);

    const int64_t variant_uids[3] = {
        output_uid,
        backward_data ? dy_uid : input_uid,
        backward_data ? filter_uid : dy_uid
    };
    void *variant_pointers[3] = {
        (float *)device_output_storage + kGuardElements,
        backward_data
            ? (float *)device_dy_storage + kGuardElements
            : (float *)device_x_storage + kGuardElements,
        backward_data
            ? (float *)device_w_storage + kGuardElements
            : (float *)device_dy_storage + kGuardElements
    };
    if (!run_plan(handle, graph, true, variant_uids, variant_pointers, 3,
                  output_count * sizeof(float),
                  (float *)device_output_storage + kGuardElements,
                  sentinel, expected,
                  backward_data ? "convolution backward-data" :
                                  "convolution backward-filter",
                  false))
        goto cleanup;

    CHECK_CUDA(cudaMemcpy(actual_storage, device_output_storage,
                          output_storage_count * sizeof(float),
                          cudaMemcpyDeviceToHost));
    for (size_t index = 0; index < kGuardElements; ++index) {
        if (actual_storage[index] != guard ||
            actual_storage[kGuardElements + output_count + index] != guard) {
            fprintf(stderr, "backward output guard changed at %zu\n", index);
            goto cleanup;
        }
    }
    passed = 1;

cleanup:
    destroy_descriptors(&resources);
    if (handle) (void)cudnnDestroy(handle);
    if (stream) (void)cudaStreamDestroy(stream);
    if (device_x_storage) (void)cudaFree(device_x_storage);
    if (device_w_storage) (void)cudaFree(device_w_storage);
    if (device_dy_storage) (void)cudaFree(device_dy_storage);
    if (device_output_storage) (void)cudaFree(device_output_storage);
    free(input);
    free(filter);
    free(output_gradient);
    free(expected);
    free(actual_storage);
    free(input_storage);
    free(filter_storage);
    free(dy_storage);
    free(output_storage);
    return passed;
}

static size_t matmul_tensor_span(int64_t rank, const int64_t *dimensions,
                                 const int64_t *strides)
{
    size_t last_element = 0;
    if (rank < 2 || rank > 4)
        return 0;
    for (int64_t axis = 0; axis < rank; ++axis) {
        if (dimensions[axis] <= 0 || strides[axis] < 0)
            return 0;
        size_t extent = (size_t)(dimensions[axis] - 1);
        size_t stride = (size_t)strides[axis];
        if (extent && stride > (SIZE_MAX - last_element) / extent)
            return 0;
        last_element += extent * stride;
    }
    return last_element == SIZE_MAX ? 0 : last_element + 1;
}

static size_t matmul_tensor_elements(int64_t rank,
                                     const int64_t *dimensions)
{
    size_t count = 1;
    if (rank < 2 || rank > 4)
        return 0;
    for (int64_t axis = 0; axis < rank; ++axis) {
        if (dimensions[axis] <= 0 ||
            (size_t)dimensions[axis] > SIZE_MAX / count)
            return 0;
        count *= (size_t)dimensions[axis];
    }
    return count;
}

static void matmul_decode_index(size_t linear_index, int64_t rank,
                                const int64_t *dimensions,
                                int64_t *coordinates)
{
    for (int64_t axis = rank - 1; axis >= 0; --axis) {
        coordinates[axis] =
            (int64_t)(linear_index % (size_t)dimensions[axis]);
        linear_index /= (size_t)dimensions[axis];
    }
}

static size_t matmul_offset(int64_t rank, const int64_t *strides,
                            const int64_t *coordinates)
{
    size_t offset = 0;
    for (int64_t axis = 0; axis < rank; ++axis)
        offset += (size_t)strides[axis] * (size_t)coordinates[axis];
    return offset;
}

static void initialize_matmul_tensor(float *storage, int64_t rank,
                                     const int64_t *dimensions,
                                     const int64_t *strides, unsigned seed)
{
    size_t count = matmul_tensor_elements(rank, dimensions);
    for (size_t linear = 0; linear < count; ++linear) {
        int64_t coordinates[4] = {0};
        matmul_decode_index(linear, rank, dimensions, coordinates);
        unsigned pattern = (unsigned)((linear * 7u + seed * 5u) % 19u);
        storage[matmul_offset(rank, strides, coordinates)] =
            (float)((int)pattern - 9) * 0.125f;
    }
}

static void reference_matmul(const MatmulCase *test_case,
                             const float *a, const float *b,
                             float *bias, float *expected,
                             bool *logical_output)
{
    size_t output_count = matmul_tensor_elements(
        test_case->rank, test_case->c_dimensions);
    int64_t contraction =
        test_case->a_dimensions[test_case->rank - 1];
    for (size_t linear = 0; linear < output_count; ++linear) {
        int64_t output_coordinates[4] = {0};
        matmul_decode_index(linear, test_case->rank,
                            test_case->c_dimensions, output_coordinates);
        int64_t a_coordinates[4] = {0};
        int64_t b_coordinates[4] = {0};
        for (int64_t axis = 0; axis < test_case->rank - 2; ++axis) {
            a_coordinates[axis] = test_case->a_dimensions[axis] == 1
                                      ? 0
                                      : output_coordinates[axis];
            b_coordinates[axis] = test_case->b_dimensions[axis] == 1
                                      ? 0
                                      : output_coordinates[axis];
        }
        a_coordinates[test_case->rank - 2] =
            output_coordinates[test_case->rank - 2];
        b_coordinates[test_case->rank - 1] =
            output_coordinates[test_case->rank - 1];

        float sum = 0.0f;
        for (int64_t k = 0; k < contraction; ++k) {
            a_coordinates[test_case->rank - 1] = k;
            b_coordinates[test_case->rank - 2] = k;
            sum += a[matmul_offset(test_case->rank,
                                   test_case->a_strides, a_coordinates)] *
                   b[matmul_offset(test_case->rank,
                                   test_case->b_strides, b_coordinates)];
        }
        if (test_case->fuse_bias_relu) {
            sum += bias[output_coordinates[test_case->rank - 1]];
            sum = sum > 0.0f ? sum : 0.0f;
        }
        size_t output_offset = matmul_offset(
            test_case->rank, test_case->c_strides, output_coordinates);
        expected[output_offset] = sum;
        logical_output[output_offset] = true;
    }
}

static cudnnStatus_t create_matmul_graph_with_state(
    GraphResources *resources, cudnnHandle_t handle,
    const MatmulCase *test_case, const MatmulUids *uids,
    cudnnDataType_t compute_type, bool set_padding_value,
    double padding_value, MatmulBuildState *build_state,
    cudnnBackendDescriptor_t *graph_out)
{
    cudnnBackendDescriptor_t a = NULL, b = NULL, c = NULL;
    cudnnBackendDescriptor_t matmul_desc = NULL, matmul_op = NULL;
    cudnnBackendDescriptor_t graph = NULL;
    cudnnBackendDescriptor_t bias = NULL, added = NULL, output = NULL;
    cudnnBackendDescriptor_t add_pointwise = NULL, relu_pointwise = NULL;
    cudnnBackendDescriptor_t add_op = NULL, relu_op = NULL;
    cudnnStatus_t status = CUDNN_STATUS_SUCCESS;
    if (build_state)
        memset(build_state, 0, sizeof(*build_state));
    a = make_tensor_ranked(resources, uids->a, test_case->a_dimensions,
                           test_case->a_strides, test_case->rank, false);
    b = make_tensor_ranked(resources, uids->b, test_case->b_dimensions,
                           test_case->b_strides, test_case->rank, false);
    c = make_tensor_ranked(resources, uids->c, test_case->c_dimensions,
                           test_case->c_strides, test_case->rank,
                           test_case->fuse_bias_relu);
    if (!a || !b || !c)
        return CUDNN_STATUS_ALLOC_FAILED;

    status = create_descriptor(resources, CUDNN_BACKEND_MATMUL_DESCRIPTOR,
                               &matmul_desc);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    status = cudnnBackendSetAttribute(
        matmul_desc, CUDNN_ATTR_MATMUL_COMP_TYPE, CUDNN_TYPE_DATA_TYPE,
        1, &compute_type);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    if (set_padding_value) {
        status = cudnnBackendSetAttribute(
            matmul_desc, CUDNN_ATTR_MATMUL_PADDING_VALUE, CUDNN_TYPE_DOUBLE,
            1, &padding_value);
        if (status != CUDNN_STATUS_SUCCESS)
            return status;
        if (build_state)
            build_state->padding_attribute_set = true;
    }
    status = cudnnBackendFinalize(matmul_desc);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    if (build_state)
        build_state->descriptor_finalized = true;

    status = create_descriptor(
        resources, CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR, &matmul_op);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    status = cudnnBackendSetAttribute(
        matmul_op, CUDNN_ATTR_OPERATION_MATMUL_ADESC,
        CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &a);
    if (status == CUDNN_STATUS_SUCCESS)
        status = cudnnBackendSetAttribute(
            matmul_op, CUDNN_ATTR_OPERATION_MATMUL_BDESC,
            CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &b);
    if (status == CUDNN_STATUS_SUCCESS)
        status = cudnnBackendSetAttribute(
            matmul_op, CUDNN_ATTR_OPERATION_MATMUL_CDESC,
            CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &c);
    if (status == CUDNN_STATUS_SUCCESS)
        status = cudnnBackendSetAttribute(
            matmul_op, CUDNN_ATTR_OPERATION_MATMUL_DESC,
            CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &matmul_desc);
    if (status == CUDNN_STATUS_SUCCESS)
        status = cudnnBackendFinalize(matmul_op);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;

    cudnnBackendDescriptor_t operations[3] = {matmul_op, NULL, NULL};
    int64_t operation_count = 1;
    if (test_case->fuse_bias_relu) {
        int64_t bias_dimensions[4] = {
            1, 1, 1, test_case->c_dimensions[test_case->rank - 1]
        };
        int64_t bias_strides[4] = {
            bias_dimensions[3], bias_dimensions[3], bias_dimensions[3], 1
        };
        bias = make_tensor_ranked(resources, uids->bias, bias_dimensions,
                                  bias_strides, test_case->rank, false);
        added = make_tensor_ranked(resources, uids->added,
                                   test_case->c_dimensions,
                                   test_case->c_strides, test_case->rank,
                                   true);
        output = make_tensor_ranked(resources, uids->output,
                                    test_case->c_dimensions,
                                    test_case->c_strides, test_case->rank,
                                    false);
        if (!bias || !added || !output)
            return CUDNN_STATUS_ALLOC_FAILED;
        add_pointwise = make_pointwise(resources, CUDNN_POINTWISE_ADD);
        relu_pointwise = make_pointwise(resources, CUDNN_POINTWISE_RELU_FWD);
        if (!add_pointwise || !relu_pointwise)
            return CUDNN_STATUS_ALLOC_FAILED;
        add_op = make_pointwise_operation(resources, add_pointwise, c, bias,
                                          added);
        relu_op = make_pointwise_operation(resources, relu_pointwise, added,
                                           NULL, output);
        if (!add_op || !relu_op)
            return CUDNN_STATUS_ALLOC_FAILED;
        operations[0] = relu_op;
        operations[1] = matmul_op;
        operations[2] = add_op;
        operation_count = 3;
    }

    status = create_descriptor(resources,
                               CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR,
                               &graph);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    *graph_out = graph;
    status = cudnnBackendSetAttribute(
        graph, CUDNN_ATTR_OPERATIONGRAPH_OPS,
        CUDNN_TYPE_BACKEND_DESCRIPTOR, operation_count, operations);
    if (status == CUDNN_STATUS_SUCCESS)
        status = cudnnBackendSetAttribute(
            graph, CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE,
            1, &handle);
    if (status == CUDNN_STATUS_SUCCESS)
        status = cudnnBackendFinalize(graph);
    return status;
}

static cudnnStatus_t create_matmul_graph(
    GraphResources *resources, cudnnHandle_t handle,
    const MatmulCase *test_case, const MatmulUids *uids,
    cudnnDataType_t compute_type, bool set_padding_value,
    double padding_value, cudnnBackendDescriptor_t *graph_out)
{
    return create_matmul_graph_with_state(
        resources, handle, test_case, uids, compute_type, set_padding_value,
        padding_value, NULL, graph_out);
}

static cudnnStatus_t create_engine_zero_plan(
    GraphResources *resources, cudnnHandle_t handle,
    cudnnBackendDescriptor_t graph, cudnnBackendDescriptor_t *plan_out,
    size_t *workspace_size_out)
{
    cudnnBackendDescriptor_t engine = NULL, config = NULL, plan = NULL;
    cudnnStatus_t status = create_descriptor(
        resources, CUDNN_BACKEND_ENGINE_DESCRIPTOR, &engine);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    int64_t global_index = 0;
    status = cudnnBackendSetAttribute(
        engine, CUDNN_ATTR_ENGINE_OPERATION_GRAPH,
        CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &graph);
    if (status == CUDNN_STATUS_SUCCESS)
        status = cudnnBackendSetAttribute(
            engine, CUDNN_ATTR_ENGINE_GLOBAL_INDEX, CUDNN_TYPE_INT64,
            1, &global_index);
    if (status == CUDNN_STATUS_SUCCESS)
        status = cudnnBackendFinalize(engine);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;

    status = create_descriptor(resources, CUDNN_BACKEND_ENGINECFG_DESCRIPTOR,
                               &config);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    status = cudnnBackendSetAttribute(
        config, CUDNN_ATTR_ENGINECFG_ENGINE,
        CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &engine);
    if (status == CUDNN_STATUS_SUCCESS)
        status = cudnnBackendFinalize(config);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;

    status = create_descriptor(resources,
                               CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR,
                               &plan);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    status = cudnnBackendSetAttribute(
        plan, CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE,
        1, &handle);
    if (status == CUDNN_STATUS_SUCCESS)
        status = cudnnBackendSetAttribute(
            plan, CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,
            CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &config);
    if (status == CUDNN_STATUS_SUCCESS)
        status = cudnnBackendFinalize(plan);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;

    int64_t workspace_bytes = 0;
    int64_t returned_count = 1;
    status = cudnnBackendGetAttribute(
        plan, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE, CUDNN_TYPE_INT64,
        1, &returned_count, &workspace_bytes);
    if (status != CUDNN_STATUS_SUCCESS || returned_count != 1 ||
        workspace_bytes < 0 || (uint64_t)workspace_bytes > SIZE_MAX)
        return status == CUDNN_STATUS_SUCCESS ? CUDNN_STATUS_BAD_PARAM : status;
    *plan_out = plan;
    *workspace_size_out = (size_t)workspace_bytes;
    return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t create_graph_variant_pack(
    GraphResources *resources, const int64_t *uids, void *const *pointers,
    int64_t count, void *workspace, cudnnBackendDescriptor_t *pack_out)
{
    cudnnBackendDescriptor_t pack = NULL;
    cudnnStatus_t status = create_descriptor(
        resources, CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR, &pack);
    if (status != CUDNN_STATUS_SUCCESS)
        return status;
    status = cudnnBackendSetAttribute(
        pack, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64,
        count, uids);
    if (status == CUDNN_STATUS_SUCCESS)
        status = cudnnBackendSetAttribute(
            pack, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS,
            CUDNN_TYPE_VOID_PTR, count, pointers);
    if (status == CUDNN_STATUS_SUCCESS)
        status = cudnnBackendSetAttribute(
            pack, CUDNN_ATTR_VARIANT_PACK_WORKSPACE,
            CUDNN_TYPE_VOID_PTR, 1, &workspace);
    if (status == CUDNN_STATUS_SUCCESS)
        status = cudnnBackendFinalize(pack);
    if (status == CUDNN_STATUS_SUCCESS)
        *pack_out = pack;
    return status;
}

static int device_buffer_matches_host(void *device_buffer,
                                      const float *expected,
                                      size_t element_count,
                                      const char *label)
{
    size_t bytes = element_count * sizeof(float);
    float *actual = malloc(bytes);
    if (!actual) {
        fprintf(stderr, "%s verification allocation failed\n", label);
        return 0;
    }
    cudaError_t status = cudaMemcpy(actual, device_buffer, bytes,
                                    cudaMemcpyDeviceToHost);
    if (status != cudaSuccess) {
        fprintf(stderr, "%s readback failed: %s\n", label,
                cudaGetErrorString(status));
        free(actual);
        return 0;
    }
    for (size_t index = 0; index < element_count; ++index) {
        if (actual[index] != expected[index]) {
            fprintf(stderr,
                    "%s changed at element %zu: expected %.9g, got %.9g\n",
                    label, index, expected[index], actual[index]);
            free(actual);
            return 0;
        }
    }
    free(actual);
    return 1;
}

static int validate_matmul_output(const MatmulCase *test_case,
                                  const float *actual_storage,
                                  const float *expected_storage,
                                  const bool *logical_output,
                                  size_t output_span, float guard,
                                  float sentinel)
{
    size_t output_count = matmul_tensor_elements(
        test_case->rank, test_case->c_dimensions);
    for (size_t index = 0; index < kGuardElements; ++index) {
        if (actual_storage[index] != guard ||
            actual_storage[kGuardElements + output_span + index] != guard) {
            fprintf(stderr, "%s output guard changed at %zu\n",
                    test_case->name, index);
            return 0;
        }
    }
    size_t relu_zero_count = 0;
    for (size_t index = 0; index < output_span; ++index) {
        float actual = actual_storage[kGuardElements + index];
        if (!logical_output[index]) {
            if (actual != sentinel) {
                fprintf(stderr, "%s output padding changed at %zu\n",
                        test_case->name, index);
                return 0;
            }
            continue;
        }
        float expected = expected_storage[kGuardElements + index];
        float tolerance = 2.0e-4f + 2.0e-4f * fabsf(expected);
        if (!isfinite(actual) || fabsf(actual - expected) > tolerance) {
            fprintf(stderr,
                    "%s matmul mismatch at storage index %zu: "
                    "expected %.9g, got %.9g\n",
                    test_case->name, index, expected, actual);
            return 0;
        }
        if (test_case->fuse_bias_relu && expected == 0.0f)
            ++relu_zero_count;
    }
    if (test_case->fuse_bias_relu &&
        (relu_zero_count == 0 || relu_zero_count == output_count)) {
        fprintf(stderr, "%s did not exercise both ReLU branches\n",
                test_case->name);
        return 0;
    }
    printf("PASS cuDNN Backend %s, %zu output values", test_case->name,
           output_count);
    if (test_case->fuse_bias_relu)
        printf(", %zu ReLU zeros", relu_zero_count);
    printf("\n");
    return 1;
}

static bool expected_matmul_finalize_rejection(cudnnStatus_t status)
{
    return status == CUDNN_STATUS_BAD_PARAM ||
           status == CUDNN_STATUS_NOT_SUPPORTED ||
           status == CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH ||
           status == CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND;
}

static int run_matmul_case(const MatmulCase *test_case,
                           const MatmulUids *uids,
                           bool run_negative_cases)
{
    GraphResources resources = {0};
    cudnnHandle_t handle = NULL;
    cudaStream_t stream = NULL;
    cudnnBackendDescriptor_t graph = NULL, plan = NULL, variant_pack = NULL;
    void *device_a_storage = NULL, *device_b_storage = NULL;
    void *device_bias_storage = NULL, *device_output_storage = NULL;
    void *device_short_a = NULL, *device_alias_storage = NULL;
    void *workspace = NULL;
    float *host_a_storage = NULL, *host_b_storage = NULL;
    float *host_bias_storage = NULL, *host_output_storage = NULL;
    float *host_expected_storage = NULL, *actual_output_storage = NULL;
    float *host_alias_storage = NULL;
    bool *logical_output = NULL;
    size_t a_span = 0, b_span = 0, c_span = 0, bias_span = 0;
    size_t a_storage_count = 0, b_storage_count = 0;
    size_t bias_storage_count = 0, output_storage_count = 0;
    size_t a_elements = 0, b_elements = 0, c_elements = 0;
    size_t bias_elements = 0, workspace_size = 0;
    float guard = 2167.5f;
    float sentinel = -871.25f;
    int passed = 0;

    a_span = matmul_tensor_span(test_case->rank, test_case->a_dimensions,
                                test_case->a_strides);
    b_span = matmul_tensor_span(test_case->rank, test_case->b_dimensions,
                                test_case->b_strides);
    c_span = matmul_tensor_span(test_case->rank, test_case->c_dimensions,
                                test_case->c_strides);
    a_elements = matmul_tensor_elements(test_case->rank,
                                        test_case->a_dimensions);
    b_elements = matmul_tensor_elements(test_case->rank,
                                        test_case->b_dimensions);
    c_elements = matmul_tensor_elements(test_case->rank,
                                        test_case->c_dimensions);
    if (a_span == 0 || b_span == 0 || c_span == 0 || a_elements == 0 ||
        b_elements == 0 || c_elements == 0 ||
        c_span > SIZE_MAX - 2u * kGuardElements ||
        a_span > SIZE_MAX - 2u * kGuardElements ||
        b_span > SIZE_MAX - 2u * kGuardElements) {
        fprintf(stderr, "%s has invalid or overflowing tensor metadata\n",
                test_case->name);
        goto cleanup;
    }
    a_storage_count = a_span + 2u * kGuardElements;
    b_storage_count = b_span + 2u * kGuardElements;
    output_storage_count = c_span + 2u * kGuardElements;
    if (test_case->fuse_bias_relu) {
        bias_elements = (size_t)test_case->c_dimensions[test_case->rank - 1];
        bias_span = bias_elements;
        bias_storage_count = bias_span + 2u * kGuardElements;
    }

    host_a_storage = malloc(a_storage_count * sizeof(float));
    host_b_storage = malloc(b_storage_count * sizeof(float));
    host_output_storage = malloc(output_storage_count * sizeof(float));
    host_expected_storage = malloc(output_storage_count * sizeof(float));
    actual_output_storage = malloc(output_storage_count * sizeof(float));
    logical_output = calloc(c_span, sizeof(*logical_output));
    if (test_case->fuse_bias_relu)
        host_bias_storage = malloc(bias_storage_count * sizeof(float));
    if (!host_a_storage || !host_b_storage || !host_output_storage ||
        !host_expected_storage || !actual_output_storage || !logical_output ||
        (test_case->fuse_bias_relu && !host_bias_storage)) {
        fprintf(stderr, "%s host allocation failed\n", test_case->name);
        goto cleanup;
    }
    for (size_t index = 0; index < a_storage_count; ++index)
        host_a_storage[index] = guard;
    for (size_t index = 0; index < b_storage_count; ++index)
        host_b_storage[index] = guard;
    for (size_t index = 0; index < output_storage_count; ++index) {
        host_output_storage[index] = guard;
        host_expected_storage[index] = guard;
    }
    for (size_t index = 0; index < c_span; ++index) {
        host_output_storage[kGuardElements + index] = sentinel;
        host_expected_storage[kGuardElements + index] = sentinel;
    }
    initialize_matmul_tensor(host_a_storage + kGuardElements,
                             test_case->rank, test_case->a_dimensions,
                             test_case->a_strides, 11u);
    initialize_matmul_tensor(host_b_storage + kGuardElements,
                             test_case->rank, test_case->b_dimensions,
                             test_case->b_strides, 17u);
    if (test_case->fuse_bias_relu) {
        for (size_t index = 0; index < bias_storage_count; ++index)
            host_bias_storage[index] = guard;
        for (size_t index = 0; index < bias_elements; ++index)
            host_bias_storage[kGuardElements + index] = test_case->bias[index];
    }
    reference_matmul(test_case, host_a_storage + kGuardElements,
                     host_b_storage + kGuardElements,
                     test_case->fuse_bias_relu
                         ? host_bias_storage + kGuardElements
                         : NULL,
                     host_expected_storage + kGuardElements,
                     logical_output);

    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK_CUDNN(cudnnCreate(&handle));
    CHECK_CUDNN(cudnnSetStream(handle, stream));
    CHECK_CUDA(cudaMalloc(&device_a_storage,
                          a_storage_count * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&device_b_storage,
                          b_storage_count * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&device_output_storage,
                          output_storage_count * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(device_a_storage, host_a_storage,
                          a_storage_count * sizeof(float),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(device_b_storage, host_b_storage,
                          b_storage_count * sizeof(float),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(device_output_storage, host_output_storage,
                          output_storage_count * sizeof(float),
                          cudaMemcpyHostToDevice));
    if (test_case->fuse_bias_relu) {
        CHECK_CUDA(cudaMalloc(&device_bias_storage,
                              bias_storage_count * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(device_bias_storage, host_bias_storage,
                              bias_storage_count * sizeof(float),
                              cudaMemcpyHostToDevice));
    }

    cudnnStatus_t status = create_matmul_graph(
        &resources, handle, test_case, uids, CUDNN_DATA_FLOAT, false, 0.0,
        &graph);
    if (status != CUDNN_STATUS_SUCCESS) {
        fprintf(stderr, "%s valid graph creation failed with cuDNN status %d\n",
                test_case->name, (int)status);
        goto cleanup;
    }

    if (run_negative_cases) {
        MatmulCase invalid_shape = *test_case;
        invalid_shape.fuse_bias_relu = false;
        invalid_shape.a_dimensions[invalid_shape.rank - 1] += 1;
        invalid_shape.a_strides[0] += 2;
        MatmulUids invalid_uids = {
            uids->a + 1000, uids->b + 1000, uids->c + 1000,
            uids->bias + 1000, uids->added + 1000, uids->output + 1000
        };
        cudnnBackendDescriptor_t invalid_graph = NULL;
        status = create_matmul_graph(
            &resources, handle, &invalid_shape, &invalid_uids,
            CUDNN_DATA_FLOAT, false, 0.0, &invalid_graph);
        if (!expected_matmul_finalize_rejection(status)) {
            fprintf(stderr,
                    "%s accepted mismatched matrix K dimension (status %d)\n",
                    test_case->name, (int)status);
            goto cleanup;
        }
        if (!device_buffer_matches_host(device_output_storage,
                                        host_output_storage,
                                        output_storage_count,
                                        "shape-rejected matmul output"))
            goto cleanup;
        printf("PASS cuDNN Backend matmul rejects incompatible matrix shape\n");

        cudnnBackendDescriptor_t invalid_precision_graph = NULL;
        status = create_matmul_graph(
            &resources, handle, test_case, &invalid_uids, CUDNN_DATA_HALF,
            false, 0.0, &invalid_precision_graph);
        if (!expected_matmul_finalize_rejection(status)) {
            fprintf(stderr,
                    "%s accepted unsupported half matmul compute type "
                    "(status %d)\n",
                    test_case->name, (int)status);
            goto cleanup;
        }
        if (!device_buffer_matches_host(device_output_storage,
                                        host_output_storage,
                                        output_storage_count,
                                        "precision-rejected matmul output"))
            goto cleanup;
        printf("PASS cuDNN Backend matmul rejects half compute precision\n");

        cudnnBackendDescriptor_t invalid_padding_graph = NULL;
        MatmulBuildState padding_build_state = {0};
        status = create_matmul_graph_with_state(
            &resources, handle, test_case, &invalid_uids, CUDNN_DATA_FLOAT,
            true, 1.0, &padding_build_state, &invalid_padding_graph);
        if (!padding_build_state.padding_attribute_set ||
            !expected_matmul_finalize_rejection(status)) {
            fprintf(stderr,
                    "%s did not reject nonzero DOUBLE padding after "
                    "accepting its attribute (set=%d finalized=%d status=%d)\n",
                    test_case->name,
                    padding_build_state.padding_attribute_set,
                    padding_build_state.descriptor_finalized, (int)status);
            goto cleanup;
        }
        if (!device_buffer_matches_host(device_output_storage,
                                        host_output_storage,
                                        output_storage_count,
                                        "padding-rejected matmul output"))
            goto cleanup;
        printf("PASS cuDNN Backend matmul rejects nonzero DOUBLE padding\n");
    }

    CHECK_CUDNN(create_engine_zero_plan(&resources, handle, graph, &plan,
                                   &workspace_size));
    if (workspace_size > 0)
        CHECK_CUDA(cudaMalloc(&workspace, workspace_size));

    int64_t variant_uids[4];
    void *variant_pointers[4];
    int64_t variant_count = 3;
    if (test_case->fuse_bias_relu) {
        variant_uids[0] = uids->output;
        variant_uids[1] = uids->bias;
        variant_uids[2] = uids->b;
        variant_uids[3] = uids->a;
        variant_pointers[0] = (float *)device_output_storage + kGuardElements;
        variant_pointers[1] =
            (float *)device_bias_storage + kGuardElements;
        variant_pointers[2] = (float *)device_b_storage + kGuardElements;
        variant_pointers[3] = (float *)device_a_storage + kGuardElements;
        variant_count = 4;
    } else {
        variant_uids[0] = uids->c;
        variant_uids[1] = uids->b;
        variant_uids[2] = uids->a;
        variant_pointers[0] = (float *)device_output_storage + kGuardElements;
        variant_pointers[1] = (float *)device_b_storage + kGuardElements;
        variant_pointers[2] = (float *)device_a_storage + kGuardElements;
    }
    CHECK_CUDNN(create_graph_variant_pack(
        &resources, variant_uids, variant_pointers, variant_count, workspace,
        &variant_pack));
    CHECK_CUDNN(cudnnBackendExecute(handle, plan, variant_pack));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaMemcpy(actual_output_storage, device_output_storage,
                          output_storage_count * sizeof(float),
                          cudaMemcpyDeviceToHost));
    if (!validate_matmul_output(test_case, actual_output_storage,
                                host_expected_storage, logical_output,
                                c_span, guard, sentinel))
        goto cleanup;
    if (!device_buffer_matches_host(device_a_storage, host_a_storage,
                                    a_storage_count,
                                    "matmul input A and guards") ||
        !device_buffer_matches_host(device_b_storage, host_b_storage,
                                    b_storage_count,
                                    "matmul input B and guards"))
        goto cleanup;
    if (test_case->fuse_bias_relu &&
        !device_buffer_matches_host(device_bias_storage, host_bias_storage,
                                    bias_storage_count,
                                    "matmul bias and guards"))
        goto cleanup;

    if (run_negative_cases) {
        if (a_span < 2) {
            fprintf(stderr, "matmul input A span too small for short-span test\n");
            goto cleanup;
        }
        CHECK_CUDA(cudaMemcpy(device_output_storage, host_output_storage,
                              output_storage_count * sizeof(float),
                              cudaMemcpyHostToDevice));
        size_t short_a_bytes = (a_span - 1u) * sizeof(float);
        CHECK_CUDA(cudaMalloc(&device_short_a, short_a_bytes));
        CHECK_CUDA(cudaMemset(device_short_a, 0, short_a_bytes));
        cudnnBackendDescriptor_t short_pack = NULL;
        void *short_pointers[3] = {
            (float *)device_output_storage + kGuardElements,
            (float *)device_b_storage + kGuardElements,
            device_short_a
        };
        CHECK_CUDNN(create_graph_variant_pack(
            &resources, variant_uids, short_pointers, 3, workspace,
            &short_pack));
        status = cudnnBackendExecute(handle, plan, short_pack);
        if (status != CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND) {
            if (status == CUDNN_STATUS_SUCCESS)
                (void)cudaStreamSynchronize(stream);
            fprintf(stderr,
                    "%s short pointer span was not rejected as out-of-bound "
                    "(status %d)\n",
                    test_case->name, (int)status);
            goto cleanup;
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
        if (!device_buffer_matches_host(device_output_storage,
                                        host_output_storage,
                                        output_storage_count,
                                        "short-span matmul output"))
            goto cleanup;
        printf("PASS cuDNN Backend matmul rejects undersized pointer span\n");

        CHECK_CUDA(cudaMemcpy(device_output_storage, host_output_storage,
                              output_storage_count * sizeof(float),
                              cudaMemcpyHostToDevice));
        size_t alias_span = a_span > c_span ? a_span : c_span;
        size_t alias_storage_count = alias_span + 2u * kGuardElements;
        host_alias_storage =
            malloc(alias_storage_count * sizeof(*host_alias_storage));
        if (!host_alias_storage) {
            fprintf(stderr, "matmul alias host allocation failed\n");
            goto cleanup;
        }
        for (size_t index = 0; index < alias_storage_count; ++index)
            host_alias_storage[index] = sentinel;
        CHECK_CUDA(cudaMalloc(&device_alias_storage,
                              alias_storage_count * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(device_alias_storage, host_alias_storage,
                              alias_storage_count * sizeof(float),
                              cudaMemcpyHostToDevice));
        cudnnBackendDescriptor_t alias_pack = NULL;
        void *alias_pointer =
            (float *)device_alias_storage + kGuardElements;
        void *alias_pointers[3] = {
            alias_pointer,
            (float *)device_b_storage + kGuardElements,
            alias_pointer
        };
        status = create_graph_variant_pack(
            &resources, variant_uids, alias_pointers, 3, workspace,
            &alias_pack);
        if (status != CUDNN_STATUS_SUCCESS) {
            fprintf(stderr, "matmul alias variant pack failed with %d\n",
                    (int)status);
            goto cleanup;
        }
        status = cudnnBackendExecute(handle, plan, alias_pack);
        if (status == CUDNN_STATUS_SUCCESS) {
            (void)cudaStreamSynchronize(stream);
            fprintf(stderr, "%s accepted overlapping A/C pointers\n",
                    test_case->name);
            goto cleanup;
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
        int alias_untouched = device_buffer_matches_host(
            device_alias_storage, host_alias_storage, alias_storage_count,
            "aliased matmul output");
        if (!alias_untouched)
            goto cleanup;
        printf("PASS cuDNN Backend matmul rejects overlapping A/C pointers\n");
    }

    passed = 1;

cleanup:
    destroy_descriptors(&resources);
    if (handle) (void)cudnnDestroy(handle);
    if (stream) (void)cudaStreamDestroy(stream);
    if (device_a_storage) (void)cudaFree(device_a_storage);
    if (device_b_storage) (void)cudaFree(device_b_storage);
    if (device_bias_storage) (void)cudaFree(device_bias_storage);
    if (device_output_storage) (void)cudaFree(device_output_storage);
    if (device_short_a) (void)cudaFree(device_short_a);
    if (device_alias_storage) (void)cudaFree(device_alias_storage);
    if (workspace) (void)cudaFree(workspace);
    free(host_a_storage);
    free(host_b_storage);
    free(host_bias_storage);
    free(host_output_storage);
    free(host_expected_storage);
    free(actual_output_storage);
    free(host_alias_storage);
    free(logical_output);
    return passed;
}

static int run_batchnorm_graph(void)
{
    GraphResources resources = {0};
    cudnnHandle_t handle = NULL;
    cudaStream_t stream = NULL;
    cudnnBackendDescriptor_t op = NULL, graph = NULL, plan = NULL, pack = NULL;
    void *workspace = NULL;
    size_t workspace_bytes = 0;
    int passed = 0;
    enum { input, left_scale, right_scale, mean, inverse, bias, output, count };
    const int64_t uids[count] = {901, 903, 907, 909, 911, 913, 917};
    void *pointers[count] = {0};
    const float guard = -934.0f;
    const float initial[count][8] = {
        {-2, 1, 3, -3, -1, 2, 4, 0},
        {0.5f, -1.25f}, {1.5f, 0.25f}, {0.25f, 0.5f},
        {0.75f, 0.25f}, {0.5f, -0.25f},
        {guard, guard, guard, guard, guard, guard, guard, guard}
    };
    const int64_t dims[] = {1, 2, 1, 4}, strides[] = {8, 4, 4, 1};
    const int64_t pdims[] = {1, 2, 1, 1}, pstrides[] = {2, 1, 1, 1};
    cudnnBackendDescriptor_t tensors[count] = {0};
    CHECK_CUDNN(cudnnCreate(&handle));
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK_CUDNN(cudnnSetStream(handle, stream));
    for (int i = 0; i < count; ++i) {
        bool data = i == input || i == output;
        tensors[i] = make_tensor_ranked(&resources, uids[i], data ? dims : pdims,
                                        data ? strides : pstrides, 4, false);
        if (!tensors[i])
            goto cleanup;
        CHECK_CUDA(cudaMalloc(&pointers[i], sizeof(initial[i])));
        CHECK_CUDA(cudaMemcpy(pointers[i], initial[i], sizeof(initial[i]), cudaMemcpyHostToDevice));
    }
    cudnnBackendDescriptor_t scale = make_tensor_ranked(&resources, 919, pdims, pstrides, 4, true);
    cudnnBackendDescriptor_t normalized = make_tensor_ranked(&resources, 923, dims, strides, 4, true);
    cudnnBackendDescriptor_t add = make_pointwise(&resources, CUDNN_POINTWISE_ADD);
    cudnnBackendDescriptor_t relu = make_pointwise(&resources, CUDNN_POINTWISE_RELU_FWD);
    if (!scale || !normalized || !add || !relu)
        goto cleanup;
    cudnnBackendDescriptor_t produce_scale = make_pointwise_operation(
        &resources, add, tensors[left_scale], tensors[right_scale], scale);
    cudnnBackendDescriptor_t apply_relu = make_pointwise_operation(
        &resources, relu, normalized, NULL, tensors[output]);
    if (!produce_scale || !apply_relu)
        goto cleanup;

    CHECK_CUDNN(create_descriptor(&resources, CUDNN_BACKEND_OPERATION_NORM_FORWARD_DESCRIPTOR, &op));
    cudnnBackendNormMode_t mode = CUDNN_INSTANCE_NORM;
    const cudnnBackendNormFwdPhase_t phase = CUDNN_NORM_FWD_INFERENCE;
    SET_ATTRIBUTE(op, CUDNN_ATTR_OPERATION_NORM_FWD_MODE, CUDNN_TYPE_NORM_MODE, 1, &mode);
    SET_ATTRIBUTE(op, CUDNN_ATTR_OPERATION_NORM_FWD_PHASE, CUDNN_TYPE_NORM_FWD_PHASE, 1, &phase);
    if (cudnnBackendFinalize(op) != CUDNN_STATUS_NOT_SUPPORTED)
        goto cleanup;
    mode = CUDNN_BATCH_NORM;
    SET_ATTRIBUTE(op, CUDNN_ATTR_OPERATION_NORM_FWD_MODE, CUDNN_TYPE_NORM_MODE, 1, &mode);
    SET_ATTRIBUTE(op, CUDNN_ATTR_OPERATION_NORM_FWD_XDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tensors[input]);
    SET_ATTRIBUTE(op, CUDNN_ATTR_OPERATION_NORM_FWD_SCALE_DESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &scale);
    SET_ATTRIBUTE(op, CUDNN_ATTR_OPERATION_NORM_FWD_MEAN_DESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tensors[mean]);
    SET_ATTRIBUTE(op, CUDNN_ATTR_OPERATION_NORM_FWD_INV_VARIANCE_DESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tensors[inverse]);
    SET_ATTRIBUTE(op, CUDNN_ATTR_OPERATION_NORM_FWD_YDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &normalized);
    if (cudnnBackendFinalize(op) != CUDNN_STATUS_BAD_PARAM)
        goto cleanup;
    SET_ATTRIBUTE(op, CUDNN_ATTR_OPERATION_NORM_FWD_BIAS_DESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tensors[bias]);
    FINALIZE(op);
    CHECK_CUDNN(create_descriptor(&resources, CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR, &graph));
    cudnnBackendDescriptor_t operations[] = {apply_relu, op, produce_scale};
    SET_ATTRIBUTE(graph, CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR, 3, operations);
    SET_ATTRIBUTE(graph, CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, 1, &handle);
    FINALIZE(graph);
    CHECK_CUDNN(create_engine_zero_plan(&resources, handle, graph, &plan, &workspace_bytes));
    if (!workspace_bytes)
        goto cleanup;
    CHECK_CUDA(cudaMalloc(&workspace, workspace_bytes));
    CHECK_CUDNN(create_graph_variant_pack(&resources, uids, pointers, count, workspace, &pack));
    CHECK_CUDNN(cudnnBackendExecute(handle, plan, pack));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    float expected[8];
    for (int i = 0; i < 8; ++i) {
        int channel = i / 4;
        double total_scale = (double)initial[left_scale][channel] + initial[right_scale][channel];
        double normalized_value = ((double)initial[input][i] - initial[mean][channel]) *
            initial[inverse][channel] * total_scale + initial[bias][channel];
        expected[i] = (float)fmax(0.0, normalized_value);
    }
    if (!device_buffer_matches_host(pointers[output], expected, 8, "shuffled batchnorm graph"))
        goto cleanup;
    printf("PASS cuDNN Backend shuffled scale ADD -> batchnorm -> ReLU, 8 values, %zu workspace bytes\n",
           workspace_bytes);
    passed = 1;
cleanup:
    destroy_descriptors(&resources);
    if (handle) cudnnDestroy(handle);
    if (stream) cudaStreamDestroy(stream);
    if (workspace) cudaFree(workspace);
    for (int i = 0; i < count; ++i)
        if (pointers[i]) cudaFree(pointers[i]);
    if (!passed)
        fprintf(stderr, "batchnorm graph test failed\n");
    return passed;
}

static int run_batchnorm_backward_recompute(void)
{
    GraphResources resources = {0};
    cudnnHandle_t handle = NULL;
    cudaStream_t stream = NULL;
    cudnnBackendDescriptor_t op = NULL, graph = NULL, plan = NULL, pack = NULL;
    enum { x, dy, scale, dx, dscale, dbias, epsilon, tensor_count };
    const int64_t uids[tensor_count] = {1001, 1003, 1005, 1007, 1009, 1011, 1013};
    const int64_t dims[] = {1, 2, 1, 4}, stride[] = {8, 4, 4, 1};
    const int64_t params[] = {1, 2, 1, 1}, param_stride[] = {2, 1, 1, 1};
    const int64_t one = 1, scalar_uid = uids[epsilon];
    const bool by_value = true;
    const cudnnDataType_t type = CUDNN_DATA_FLOAT;
    const float initial[epsilon][8] = {
        {-2, 1, 3, -3, -1, 2, 4, 0}, {1, -2, .5, 4, -2, 4, .5, 1},
        {2, -.5}, {0}, {0}, {0}};
    void *pointers[tensor_count] = {0};
    cudnnBackendDescriptor_t tensors[tensor_count] = {0};
    float eps = 0.125f;
    size_t workspace_size = 0;
    int passed = 0;

    CHECK_CUDNN(cudnnCreate(&handle));
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK_CUDNN(cudnnSetStream(handle, stream));
    for (int i = 0; i < epsilon; ++i) {
        const bool data = i == x || i == dy || i == dx;
        tensors[i] = make_tensor_ranked(&resources, uids[i], data ? dims : params,
                                        data ? stride : param_stride, 4, false);
        if (!tensors[i])
            goto cleanup;
        CHECK_CUDA(cudaMalloc(&pointers[i], sizeof(initial[i])));
        CHECK_CUDA(cudaMemcpy(pointers[i], initial[i], sizeof(initial[i]), cudaMemcpyHostToDevice));
    }
    CHECK_CUDNN(create_descriptor(&resources, CUDNN_BACKEND_TENSOR_DESCRIPTOR, &tensors[epsilon]));
    SET_ATTRIBUTE(tensors[epsilon], CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, 1, &scalar_uid);
    SET_ATTRIBUTE(tensors[epsilon], CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, 1, &one);
    SET_ATTRIBUTE(tensors[epsilon], CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, 1, &one);
    SET_ATTRIBUTE(tensors[epsilon], CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, 1, &type);
    SET_ATTRIBUTE(tensors[epsilon], CUDNN_ATTR_TENSOR_IS_BY_VALUE, CUDNN_TYPE_BOOLEAN, 1, &by_value);
    FINALIZE(tensors[epsilon]);
    pointers[epsilon] = &eps;

    CHECK_CUDNN(create_descriptor(&resources, CUDNN_BACKEND_OPERATION_NORM_BACKWARD_DESCRIPTOR, &op));
    const cudnnBackendNormMode_t mode = CUDNN_BATCH_NORM;
    SET_ATTRIBUTE(op, CUDNN_ATTR_OPERATION_NORM_BWD_MODE, CUDNN_TYPE_NORM_MODE, 1, &mode);
    const cudnnBackendAttributeName_t attributes[] = {
        CUDNN_ATTR_OPERATION_NORM_BWD_XDESC, CUDNN_ATTR_OPERATION_NORM_BWD_DYDESC,
        CUDNN_ATTR_OPERATION_NORM_BWD_SCALE_DESC, CUDNN_ATTR_OPERATION_NORM_BWD_DXDESC,
        CUDNN_ATTR_OPERATION_NORM_BWD_DSCALE_DESC, CUDNN_ATTR_OPERATION_NORM_BWD_DBIAS_DESC};
    for (size_t i = 0; i < sizeof(attributes) / sizeof(attributes[0]); ++i)
        SET_ATTRIBUTE(op, attributes[i], CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tensors[i]);
    if (cudnnBackendFinalize(op) != CUDNN_STATUS_BAD_PARAM)
        goto cleanup;
    SET_ATTRIBUTE(op, CUDNN_ATTR_OPERATION_NORM_BWD_EPSILON_DESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1,
                  &tensors[epsilon]);
    FINALIZE(op);

    CHECK_CUDNN(create_descriptor(&resources, CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR, &graph));
    SET_ATTRIBUTE(graph, CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &op);
    SET_ATTRIBUTE(graph, CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, 1, &handle);
    FINALIZE(graph);
    CHECK_CUDNN(create_engine_zero_plan(&resources, handle, graph, &plan, &workspace_size));
    if (workspace_size != 0)
        goto cleanup;
    CHECK_CUDNN(create_graph_variant_pack(&resources, uids, pointers, tensor_count, NULL, &pack));
    eps = -0.125f;
    if (cudnnBackendExecute(handle, plan, pack) != CUDNN_STATUS_BAD_PARAM ||
        !device_buffer_matches_host(pointers[dx], initial[dx], 8, "invalid epsilon dx"))
        goto cleanup;
    eps = 0.125f;
    CHECK_CUDNN(cudnnBackendExecute(handle, plan, pack));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    float expected_dx[8], expected_scale[8] = {0}, expected_bias[8] = {0};
    for (int c = 0; c < 2; ++c) {
        const int start = 4 * c;
        double mean = 0, variance = 0;
        for (int i = start; i < start + 4; ++i)
            mean += initial[x][i] / 4.0;
        for (int i = start; i < start + 4; ++i) {
            const double delta = initial[x][i] - mean;
            variance += delta * delta / 4.0;
        }
        const double inverse = 1 / sqrt(variance + eps);
        double sd = 0, sb = 0;
        for (int i = start; i < start + 4; ++i) {
            sd += initial[dy][i] * (initial[x][i] - mean) * inverse;
            sb += initial[dy][i];
        }
        expected_scale[c] = (float)sd;
        expected_bias[c] = (float)sb;
        for (int i = start; i < start + 4; ++i) {
            const double normalized = (initial[x][i] - mean) * inverse;
            expected_dx[i] = (float)(initial[scale][c] * inverse *
                                    (initial[dy][i] - (sb + normalized * sd) / 4));
        }
    }

    const float *expected[] = {expected_dx, expected_scale, expected_bias};
    for (int j = 0; j < 3; ++j) {
        float actual[8];
        CHECK_CUDA(cudaMemcpy(actual, pointers[dx + j], sizeof(actual), cudaMemcpyDeviceToHost));
        for (int i = 0; i < 8; ++i)
            if (!(fabsf(actual[i] - expected[j][i]) <= 1e-6f))
                goto cleanup;
    }
    puts("PASS cuDNN Backend batchnorm backward without saved statistics, 12 gradients");
    passed = 1;
cleanup:
    destroy_descriptors(&resources);
    if (handle) cudnnDestroy(handle);
    if (stream) cudaStreamDestroy(stream);
    for (int i = 0; i < epsilon; ++i)
        if (pointers[i]) cudaFree(pointers[i]);
    if (!passed)
        fprintf(stderr, "batchnorm backward recompute test failed\n");
    return passed;
}

enum { ResampleStorage = 64 };
static const int64_t resample_x_dims[4] = {1, 2, 4, 5};
static const int64_t resample_y_dims[4] = {1, 2, 2, 3};
static const int64_t resample_x_strides[4] = {64, 1, 13, 2};
static const int64_t resample_y_strides[4] = {64, 1, 9, 2};
static const int64_t resample_dx_strides[4] = {64, 1, 14, 2};
static const int64_t resample_idx_strides[4] = {64, 1, 10, 2};

static size_t resample_offset(int c, int h, int w, const int64_t strides[4])
{
    return (size_t)(c * strides[1] + h * strides[2] + w * strides[3]);
}

/* Scatter each output gradient into the source window using double precision.
 * The GPU kernel gathers overlapping windows per input pixel. */
static void resample_reference(cudnnResampleMode_t mode, const float x[ResampleStorage],
                                const float dy[ResampleStorage], float y[ResampleStorage],
                                float dx[ResampleStorage], int32_t index[ResampleStorage])
{
    double accumulated[ResampleStorage] = {0};
    for (int c = 0; c < 2; ++c)
        for (int h = 0; h < 2; ++h)
            for (int w = 0; w < 3; ++w) {
                const size_t y_offset = resample_offset(c, h, w, resample_y_strides);
                int coords[6][2];
                int count = 0, winner = -1, max_h = 0, max_w = 0;
                double sum = 0;
                float maximum = -INFINITY;
                for (int kh = 0; kh < 2; ++kh)
                    for (int kw = 0; kw < 3; ++kw) {
                        int ih = h * 2 - 1 + kh, iw = w * 2 - 1 + kw;
                        if (ih < 0 || ih >= 4 || iw < 0 || iw >= 5)
                            continue;
                        float value = x[resample_offset(c, ih, iw, resample_x_strides)];
                        coords[count][0] = ih;
                        coords[count++][1] = iw;
                        sum += value;
                        if (winner < 0 || value > maximum) {
                            winner = kh * 3 + kw;
                            maximum = value;
                            max_h = ih;
                            max_w = iw;
                        }
                    }
                if (mode == CUDNN_RESAMPLE_MAXPOOL) {
                    y[y_offset] = maximum;
                    index[resample_offset(c, h, w, resample_idx_strides)] = winner;
                    accumulated[resample_offset(c, max_h, max_w, resample_dx_strides)] += dy[y_offset];
                } else {
                    double divisor = mode == CUDNN_RESAMPLE_AVGPOOL_INCLUDE_PADDING ? 6 : count;
                    y[y_offset] = (float)(sum / divisor);
                    for (int i = 0; i < count; ++i)
                        accumulated[resample_offset(c, coords[i][0], coords[i][1], resample_dx_strides)] +=
                            dy[y_offset] / divisor;
                }
            }
    for (int c = 0; c < 2; ++c)
        for (int h = 0; h < 4; ++h)
            for (int w = 0; w < 5; ++w) {
                size_t offset = resample_offset(c, h, w, resample_dx_strides);
                dx[offset] = (float)accumulated[offset];
            }
}

static int run_resample_graph(cudnnDataType_t type, cudnnResampleMode_t mode,
                              size_t index_width, bool capture)
{
    GraphResources resources = {0};
    cudnnHandle_t handle = NULL;
    cudaStream_t stream = NULL;
    cudaGraph_t captured = NULL;
    cudaGraphExec_t executable = NULL;
    void *device[5] = {0};
    enum { kX, kY, kDY, kDX, kIndex };
    int64_t uids[] = {801, 802, 803, 804, 805};
    const int64_t binding_count = index_width ? 5 : 4;
    float x[ResampleStorage], dy[ResampleStorage], y[ResampleStorage], dx[ResampleStorage];
    float expected_y[ResampleStorage], expected_dx[ResampleStorage];
    int32_t expected_idx[ResampleStorage];
    uint16_t packed[kIndex][ResampleStorage + 2];
    const bool narrow = type != CUDNN_DATA_FLOAT;
    const size_t guard_bytes = narrow ? sizeof(uint16_t) : 0;
    const size_t data_bytes = narrow ? sizeof(packed[0]) : sizeof(x);
    const int64_t alignment = narrow ? 2 : 4;
    const uint16_t guard = UINT16_C(0x2c35);
    unsigned char indices[ResampleStorage * sizeof(int64_t) + 2];
    const size_t index_guard = index_width == 1 ? 1 : 0;
    const size_t index_bytes = ResampleStorage * index_width + 2 * index_guard;
    const float sentinel = -567.0f;
    int passed = 0;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK_CUDNN(cudnnCreate(&handle));
    CHECK_CUDNN(cudnnSetStream(handle, stream));
    cudnnBackendDescriptor_t tensors[5] = {
        make_tensor_typed(&resources, uids[kX], resample_x_dims, resample_x_strides, 4, false, type, alignment),
        make_tensor_typed(&resources, uids[kY], resample_y_dims, resample_y_strides, 4, false, type, alignment),
        make_tensor_typed(&resources, uids[kDY], resample_y_dims, resample_y_strides, 4, false, type, alignment),
        make_tensor_typed(&resources, uids[kDX], resample_x_dims, resample_dx_strides, 4, false, type, alignment),
        NULL};
    if (index_width) {
        const cudnnDataType_t index_type = index_width == 1 ? CUDNN_DATA_INT8
            : index_width == 4 ? CUDNN_DATA_INT32 : CUDNN_DATA_INT64;
        tensors[kIndex] = make_tensor_typed(
            &resources, uids[kIndex], resample_y_dims, resample_idx_strides, 4,
            false, index_type, (int64_t)index_width);
    }
    for (int64_t i = 0; i < binding_count; ++i)
        if (!tensors[i])
            goto cleanup;

    cudnnBackendDescriptor_t resample = NULL, fwd = NULL, bwd = NULL, graph = NULL;
    CHECK_CUDNN(create_descriptor(&resources, CUDNN_BACKEND_RESAMPLE_DESCRIPTOR, &resample));
    cudnnPaddingMode_t padding = mode == CUDNN_RESAMPLE_MAXPOOL ? CUDNN_NEG_INF_PAD : CUDNN_ZERO_PAD;
    int64_t rank = 2, pre[] = {1, 1}, post[] = {0, 2}, stride[] = {2, 2};
    const cudnnFraction_t window[] = {{4, 2}, {3, 1}};
    SET_ATTRIBUTE(resample, CUDNN_ATTR_RESAMPLE_MODE, CUDNN_TYPE_RESAMPLE_MODE, 1, &mode);
    SET_ATTRIBUTE(resample, CUDNN_ATTR_RESAMPLE_PADDING_MODE, CUDNN_TYPE_PADDING_MODE, 1, &padding);
    SET_ATTRIBUTE(resample, CUDNN_ATTR_RESAMPLE_SPATIAL_DIMS, CUDNN_TYPE_INT64, 1, &rank);
    SET_ATTRIBUTE(resample, CUDNN_ATTR_RESAMPLE_PRE_PADDINGS, CUDNN_TYPE_INT64, 2, pre);
    SET_ATTRIBUTE(resample, CUDNN_ATTR_RESAMPLE_POST_PADDINGS, CUDNN_TYPE_INT64, 2, post);
    SET_ATTRIBUTE(resample, CUDNN_ATTR_RESAMPLE_STRIDES, CUDNN_TYPE_INT64, 2, stride);
    SET_ATTRIBUTE(resample, CUDNN_ATTR_RESAMPLE_WINDOW_DIMS, CUDNN_TYPE_FRACTION, 2, window);
    FINALIZE(resample);

    CHECK_CUDNN(create_descriptor(&resources, CUDNN_BACKEND_OPERATION_RESAMPLE_FWD_DESCRIPTOR, &fwd));
    SET_ATTRIBUTE(fwd, CUDNN_ATTR_OPERATION_RESAMPLE_FWD_DESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &resample);
    SET_ATTRIBUTE(fwd, CUDNN_ATTR_OPERATION_RESAMPLE_FWD_XDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tensors[kX]);
    SET_ATTRIBUTE(fwd, CUDNN_ATTR_OPERATION_RESAMPLE_FWD_YDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tensors[kY]);
    if (index_width)
        SET_ATTRIBUTE(fwd, CUDNN_ATTR_OPERATION_RESAMPLE_FWD_IDXDESC,
                      CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tensors[kIndex]);
    FINALIZE(fwd);

    CHECK_CUDNN(create_descriptor(&resources, CUDNN_BACKEND_OPERATION_RESAMPLE_BWD_DESCRIPTOR, &bwd));
    SET_ATTRIBUTE(bwd, CUDNN_ATTR_OPERATION_RESAMPLE_BWD_DESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &resample);
    SET_ATTRIBUTE(bwd, CUDNN_ATTR_OPERATION_RESAMPLE_BWD_DYDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tensors[kDY]);
    SET_ATTRIBUTE(bwd, CUDNN_ATTR_OPERATION_RESAMPLE_BWD_DXDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tensors[kDX]);
    if (index_width) {
        SET_ATTRIBUTE(bwd, CUDNN_ATTR_OPERATION_RESAMPLE_BWD_IDXDESC,
                      CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tensors[kIndex]);
    } else if (mode == CUDNN_RESAMPLE_MAXPOOL) {
        SET_ATTRIBUTE(bwd, CUDNN_ATTR_OPERATION_RESAMPLE_BWD_XDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tensors[kX]);
        SET_ATTRIBUTE(bwd, CUDNN_ATTR_OPERATION_RESAMPLE_BWD_YDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tensors[kY]);
    }
    FINALIZE(bwd);
    CHECK_CUDNN(create_descriptor(&resources, CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR, &graph));
    cudnnBackendDescriptor_t operations[] = {bwd, fwd};
    SET_ATTRIBUTE(graph, CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, 1, &handle);
    SET_ATTRIBUTE(graph, CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR, 2, operations);
    FINALIZE(graph);
    cudnnBackendDescriptor_t plan = NULL, pack = NULL;
    size_t workspace = SIZE_MAX;
    CHECK_CUDNN(create_engine_zero_plan(&resources, handle, graph, &plan, &workspace));
    if (workspace != 0)
        goto cleanup;

    for (int64_t i = 0; i < binding_count; ++i)
        CHECK_CUDA(cudaMalloc(&device[i], i == kIndex ? index_bytes : data_bytes));
    void *bindings[] = {NULL, NULL, NULL, NULL, NULL};
    for (size_t i = 0; i < kIndex; ++i)
        bindings[i] = (unsigned char *)device[i] + guard_bytes;
    if (index_width)
        bindings[kIndex] = (unsigned char *)device[kIndex] + index_guard;
    CHECK_CUDNN(create_graph_variant_pack(&resources, uids, bindings, binding_count, NULL, &pack));
    cudnnBackendDescriptor_t bad_pack = NULL;
    if (index_width == 1 && !narrow) {
        bindings[kIndex] = (unsigned char *)device[kIndex] + index_bytes - 1;
        CHECK_CUDNN(create_graph_variant_pack(
            &resources, uids, bindings, binding_count, NULL, &bad_pack));
    }

    double max_error = 0;
    for (int run = 0; run < (capture ? 2 : 1); ++run) {
        for (size_t i = 0; i < ResampleStorage; ++i) {
            x[i] = (float)((int)((i * 7 + (size_t)run * 5) % 11) - 8);
            dy[i] = (float)((int)(i % 9) - 5) * 0.25f;
            y[i] = dx[i] = expected_y[i] = expected_dx[i] = sentinel;
            expected_idx[i] = -77;
            if (narrow) {
                x[i] = cudnn_test_decode16(type, cudnn_test_encode16(type, x[i] + 0.0013f));
                dy[i] = cudnn_test_decode16(type, cudnn_test_encode16(type, dy[i]));
            }
        }
        memset(indices, 0x59, sizeof(indices));
        resample_reference(mode, x, dy, expected_y, expected_dx, expected_idx);
        const float *host[kIndex] = {x, y, dy, dx};
        for (size_t i = 0; i < kIndex; ++i) {
            const void *upload = host[i];
            if (narrow) {
                packed[i][0] = packed[i][ResampleStorage + 1] = guard;
                for (size_t j = 0; j < ResampleStorage; ++j)
                    packed[i][j + 1] = cudnn_test_encode16(type, host[i][j]);
                upload = packed[i];
            }
            CHECK_CUDA(cudaMemcpy(device[i], upload, data_bytes, cudaMemcpyHostToDevice));
        }
        if (index_width)
            CHECK_CUDA(cudaMemcpy(device[kIndex], indices, index_bytes, cudaMemcpyHostToDevice));
        if (run == 0) {
            if (bad_pack &&
                (cudnnBackendExecute(handle, plan, bad_pack) != CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND ||
                 !device_buffer_matches_host(device[kY], y, ResampleStorage, "resample output") ||
                 !device_buffer_matches_host(device[kDX], dx, ResampleStorage, "resample gradient")))
                goto cleanup;
            CHECK_CUDNN(cudnnBackendExecute(handle, plan, pack));
        } else {
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            CHECK_CUDNN(cudnnBackendExecute(handle, plan, pack));
            CHECK_CUDA(cudaStreamEndCapture(stream, &captured));
            CHECK_CUDA(cudaGraphInstantiateWithFlags(&executable, captured, 0));
            CHECK_CUDA(cudaGraphLaunch(executable, stream));
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
        if (narrow) {
            CHECK_CUDA(cudaMemcpy(packed[kY], device[kY], data_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(packed[kDX], device[kDX], data_bytes, cudaMemcpyDeviceToHost));
            if (packed[kY][0] != guard || packed[kDX][0] != guard ||
                packed[kY][ResampleStorage + 1] != guard || packed[kDX][ResampleStorage + 1] != guard)
                goto cleanup;
            for (size_t i = 0; i < ResampleStorage; ++i) {
                const uint16_t wanted_y = cudnn_test_encode16(type, expected_y[i]);
                const uint16_t wanted_dx = cudnn_test_encode16(type, expected_dx[i]);
                if (packed[kY][i + 1] != wanted_y || packed[kDX][i + 1] != wanted_dx) {
                    fprintf(stderr, "Resample storage type %d offset %zu y %04x/%04x dx %04x/%04x\n",
                            type, i, packed[kY][i + 1], wanted_y, packed[kDX][i + 1], wanted_dx);
                    goto cleanup;
                }
            }
        } else {
            CHECK_CUDA(cudaMemcpy(y, device[kY], sizeof(y), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(dx, device[kDX], sizeof(dx), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < ResampleStorage; ++i) {
                double y_error = fabs((double)y[i] - expected_y[i]);
                double dx_error = fabs((double)dx[i] - expected_dx[i]);
                if (!(y_error <= 1e-6 && dx_error <= 1e-6)) {
                    fprintf(stderr, "Resample tensor offset %zu errors y=%.9g dx=%.9g\n", i, y_error, dx_error);
                    goto cleanup;
                }
                max_error = fmax(max_error, fmax(y_error, dx_error));
            }
        }
        if (index_width) {
            CHECK_CUDA(cudaMemcpy(indices, device[kIndex], index_bytes, cudaMemcpyDeviceToHost));
            if (index_guard && (indices[0] != 0x59 || indices[index_bytes - 1] != 0x59))
                goto cleanup;
            for (size_t i = 0; i < ResampleStorage; ++i) {
                const unsigned char *element = &indices[index_guard + i * index_width];
                if (expected_idx[i] < 0) {
                    for (size_t j = 0; j < index_width; ++j)
                        if (element[j] != 0x59)
                            goto cleanup;
                } else {
                    uint64_t value = 0;
                    memcpy(&value, element, index_width);
                    if (value != (uint64_t)expected_idx[i])
                        goto cleanup;
                }
            }
        }
    }
    const char *format = type == CUDNN_DATA_HALF ? "FP16" :
                         type == CUDNN_DATA_BFLOAT16 ? "BF16" : "FP32";
    printf("PASS cuDNN Resample %s mode %d index bytes %zu, %d outputs and gradients, max storage error %.9g%s\n",
           format, mode, index_width, capture ? 104 : 52, max_error, capture ? ", CUDA Graph replay" : "");
    passed = 1;
cleanup:
    if (!passed)
        fprintf(stderr, "Resample case failed for mode %d and index width %zu\n", mode, index_width);
    if (executable)
        (void)cudaGraphExecDestroy(executable);
    if (captured)
        (void)cudaGraphDestroy(captured);
    for (int64_t i = 0; i < binding_count; ++i)
        (void)cudaFree(device[i]);
    destroy_descriptors(&resources);
    if (handle)
        (void)cudnnDestroy(handle);
    if (stream)
        (void)cudaStreamDestroy(stream);
    return passed;
}

enum { VolumeSpan = 256 };
enum { VolumeX = 0, VolumeY, VolumeDY, VolumeDX, VolumeIndex, VolumeBindings };

typedef struct VolumeSpec {
    int x[5], y[5], xs[5], ys[5], is[5];
    int window[3], pre[3], post[3], steps[3];
} VolumeSpec;

static size_t volume_offset(const int strides[5], int c, int d, int h, int w)
{
    return (size_t)(c * strides[1] + d * strides[2] + h * strides[3] + w * strides[4]);
}

static void volume_reference(const VolumeSpec *spec, cudnnResampleMode_t mode,
                             const float *x, const float *dy, float *y, float *dx,
                             int8_t *indices)
{
    double gradients[VolumeSpan] = {0};
    const int wd = spec->window[0], wh = spec->window[1], ww = spec->window[2];
    for (int c = 0; c < spec->y[1]; ++c)
        for (int d = 0; d < spec->y[2]; ++d)
            for (int h = 0; h < spec->y[3]; ++h)
                for (int w = 0; w < spec->y[4]; ++w) {
                    const int d0 = d * spec->steps[0] - spec->pre[0];
                    const int h0 = h * spec->steps[1] - spec->pre[1];
                    const int w0 = w * spec->steps[2] - spec->pre[2];
                    const size_t out = volume_offset(spec->ys, c, d, h, w);
                    float best = -INFINITY;
                    double sum = 0;
                    int winner = -1, count = 0;
                    size_t offsets[12], winner_offset = 0;
                    for (int kd = 0; kd < wd; ++kd)
                        for (int kh = 0; kh < wh; ++kh)
                            for (int kw = 0; kw < ww; ++kw) {
                                int id = d0 + kd, ih = h0 + kh, iw = w0 + kw;
                                if (id < 0 || id >= spec->x[2] || ih < 0 || ih >= spec->x[3] ||
                                    iw < 0 || iw >= spec->x[4])
                                    continue;
                                const size_t at = volume_offset(spec->xs, c, id, ih, iw);
                                offsets[count++] = at;
                                sum += x[at];
                                if (winner < 0 || x[at] > best) {
                                    best = x[at];
                                    winner = (kd * wh + kh) * ww + kw;
                                    winner_offset = at;
                                }
                            }
                    if (mode == CUDNN_RESAMPLE_MAXPOOL) {
                        y[out] = best;
                        indices[volume_offset(spec->is, c, d, h, w)] = (int8_t)winner;
                        if (winner >= 0)
                            gradients[winner_offset] += dy[out];
                    } else {
                        const double divisor = mode == CUDNN_RESAMPLE_AVGPOOL_INCLUDE_PADDING
                            ? wd * wh * ww : count;
                        y[out] = (float)(sum / divisor);
                        for (int i = 0; i < count; ++i)
                            gradients[offsets[i]] += dy[out] / divisor;
                    }
                }
    for (int c = 0; c < spec->x[1]; ++c)
        for (int d = 0; d < spec->x[2]; ++d)
            for (int h = 0; h < spec->x[3]; ++h)
                for (int w = 0; w < spec->x[4]; ++w) {
                    size_t at = volume_offset(spec->xs, c, d, h, w);
                    dx[at] = (float)gradients[at];
                }
}

static int make_volume_plan(GraphResources *resources, cudnnHandle_t handle,
                            const VolumeSpec *spec, cudnnDataType_t type,
                            cudnnResampleMode_t mode, int64_t uids[VolumeBindings],
                            cudnnBackendDescriptor_t *plan)
{
    cudnnBackendDescriptor_t tensors[VolumeBindings] = {0};
    const int index = mode == CUDNN_RESAMPLE_MAXPOOL;
    const int64_t alignment = type == CUDNN_DATA_FLOAT ? 4 : 2;
    for (int i = 0; i < VolumeBindings; ++i) {
        if (i == VolumeIndex && !index)
            continue;
        const bool input = i == VolumeX || i == VolumeDX;
        const int *shape = input ? spec->x : spec->y;
        const int *strides = input ? spec->xs : i == VolumeIndex ? spec->is : spec->ys;
        int64_t dimensions[5], steps[5];
        for (int axis = 0; axis < 5; ++axis) {
            dimensions[axis] = shape[axis];
            steps[axis] = strides[axis];
        }
        tensors[i] = make_tensor_typed(resources, uids[i], dimensions, steps, 5, false,
                                        i == VolumeIndex ? CUDNN_DATA_INT8 : type,
                                        i == VolumeIndex ? 1 : alignment);
        if (!tensors[i])
            return 0;
    }

    cudnnBackendDescriptor_t resample = NULL, fwd = NULL, bwd = NULL, graph = NULL;
    int64_t spatial_rank = 3;
    int64_t window[3], pre[3], post[3], stride[3];
    for (int axis = 0; axis < 3; ++axis) {
        window[axis] = spec->window[axis];
        pre[axis] = spec->pre[axis];
        post[axis] = spec->post[axis];
        stride[axis] = spec->steps[axis];
    }
    cudnnPaddingMode_t padding = index ? CUDNN_NEG_INF_PAD : CUDNN_ZERO_PAD;
    CHECK_CUDNN(create_descriptor(resources, CUDNN_BACKEND_RESAMPLE_DESCRIPTOR, &resample));
    SET_ATTRIBUTE(resample, CUDNN_ATTR_RESAMPLE_MODE, CUDNN_TYPE_RESAMPLE_MODE, 1, &mode);
    SET_ATTRIBUTE(resample, CUDNN_ATTR_RESAMPLE_PADDING_MODE, CUDNN_TYPE_PADDING_MODE, 1, &padding);
    SET_ATTRIBUTE(resample, CUDNN_ATTR_RESAMPLE_SPATIAL_DIMS, CUDNN_TYPE_INT64, 1, &spatial_rank);
    SET_ATTRIBUTE(resample, CUDNN_ATTR_RESAMPLE_WINDOW_DIMS, CUDNN_TYPE_INT64, 3, window);
    SET_ATTRIBUTE(resample, CUDNN_ATTR_RESAMPLE_PRE_PADDINGS, CUDNN_TYPE_INT64, 3, pre);
    SET_ATTRIBUTE(resample, CUDNN_ATTR_RESAMPLE_POST_PADDINGS, CUDNN_TYPE_INT64, 3, post);
    SET_ATTRIBUTE(resample, CUDNN_ATTR_RESAMPLE_STRIDES, CUDNN_TYPE_INT64, 3, stride);
    FINALIZE(resample);

    CHECK_CUDNN(create_descriptor(resources, CUDNN_BACKEND_OPERATION_RESAMPLE_FWD_DESCRIPTOR, &fwd));
    CHECK_CUDNN(create_descriptor(resources, CUDNN_BACKEND_OPERATION_RESAMPLE_BWD_DESCRIPTOR, &bwd));
    SET_ATTRIBUTE(fwd, CUDNN_ATTR_OPERATION_RESAMPLE_FWD_DESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &resample);
    SET_ATTRIBUTE(fwd, CUDNN_ATTR_OPERATION_RESAMPLE_FWD_XDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tensors[VolumeX]);
    SET_ATTRIBUTE(fwd, CUDNN_ATTR_OPERATION_RESAMPLE_FWD_YDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tensors[VolumeY]);
    SET_ATTRIBUTE(bwd, CUDNN_ATTR_OPERATION_RESAMPLE_BWD_DESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &resample);
    SET_ATTRIBUTE(bwd, CUDNN_ATTR_OPERATION_RESAMPLE_BWD_DYDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tensors[VolumeDY]);
    SET_ATTRIBUTE(bwd, CUDNN_ATTR_OPERATION_RESAMPLE_BWD_DXDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tensors[VolumeDX]);
    if (index) {
        SET_ATTRIBUTE(fwd, CUDNN_ATTR_OPERATION_RESAMPLE_FWD_IDXDESC,
                      CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tensors[VolumeIndex]);
        SET_ATTRIBUTE(bwd, CUDNN_ATTR_OPERATION_RESAMPLE_BWD_IDXDESC,
                      CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tensors[VolumeIndex]);
    }
    FINALIZE(fwd);
    FINALIZE(bwd);
    CHECK_CUDNN(create_descriptor(resources, CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR, &graph));
    cudnnBackendDescriptor_t operations[] = {bwd, fwd};
    SET_ATTRIBUTE(graph, CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, 1, &handle);
    SET_ATTRIBUTE(graph, CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR, 2, operations);
    FINALIZE(graph);
    size_t workspace;
    CHECK_CUDNN(create_engine_zero_plan(resources, handle, graph, plan, &workspace));
    return workspace == 0;
cleanup:
    return 0;
}

static int run_pooling_volume(cudnnHandle_t handle, cudaStream_t stream,
                               cudnnDataType_t type, cudnnResampleMode_t mode,
                               bool backend)
{
    const bool packed = type != CUDNN_DATA_BFLOAT16 && !backend;
    const cudnnTensorFormat_t format = type == CUDNN_DATA_HALF
        ? CUDNN_TENSOR_NHWC : CUDNN_TENSOR_NCHW;
    const bool max = mode == CUDNN_RESAMPLE_MAXPOOL;
    const bool small = type != CUDNN_DATA_FLOAT;
    const bool indexed = backend && max;
    const size_t bytes = VolumeSpan * (small ? sizeof(uint16_t) : sizeof(float));
    const int64_t count = indexed ? VolumeBindings : VolumeIndex;
    VolumeSpec spec = {
        .x = {1, 2, 3, 4, 5}, .y = {1, 2, backend ? 3 : 4, 2, 3},
        .xs = {256, 1, 66, 14, 2}, .ys = {128, 1, 22, 8, 2}, .is = {128, 1, 26, 9, 2},
        .window = {2, 2, 3}, .pre = {1, 0, 1}, .post = {backend ? 0 : 1, 0, 1},
        .steps = {1, 2, 2}
    };
    if (packed) {
        const int xs[] = {120, 60, 20, 5, 1}, ys[] = {48, 24, 6, 3, 1};
        const int xs_last[] = {120, 1, 40, 10, 2}, ys_last[] = {48, 1, 12, 6, 2};
        memcpy(spec.xs, format == CUDNN_TENSOR_NHWC ? xs_last : xs, sizeof(xs));
        memcpy(spec.ys, format == CUDNN_TENSOR_NHWC ? ys_last : ys, sizeof(ys));
    }
    GraphResources resources = {0};
    cudnnPoolingDescriptor_t pool = NULL;
    cudnnTensorDescriptor_t tensor[VolumeIndex] = {0};
    cudnnBackendDescriptor_t plan = NULL, pack = NULL;
    cudaGraph_t captured = NULL;
    cudaGraphExec_t exec = NULL;
    void *device[VolumeBindings] = {0};
    const int64_t fixed_uids[] = {901, 902, 903, 904, 905};
    int64_t uids[VolumeBindings];
    memcpy(uids, fixed_uids, sizeof(uids));
    float source[VolumeIndex][VolumeSpan], expected_y[VolumeSpan], expected_dx[VolumeSpan];
    uint16_t encoded[VolumeIndex][VolumeSpan], narrow[VolumeSpan];
    int8_t expected_index[VolumeSpan], indices[VolumeSpan];
    float actual[VolumeSpan];
    const float sentinel = -123.0f;
    int result = 0;
    CHECK_CUDNN(cudnnSetStream(handle, stream));
    for (int64_t i = 0; i < count; ++i)
        CHECK_CUDA(cudaMalloc(&device[i], i == VolumeIndex ? sizeof(indices) : bytes));
    if (backend) {
        if (!make_volume_plan(&resources, handle, &spec, type, mode, uids, &plan))
            goto cleanup;
        CHECK_CUDNN(create_graph_variant_pack(&resources, uids, device, count, NULL, &pack));
    } else {
        const cudnnPoolingMode_t legacy_mode = max ? CUDNN_POOLING_MAX_DETERMINISTIC :
            mode == CUDNN_RESAMPLE_AVGPOOL_INCLUDE_PADDING ? CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING :
                                                               CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING;
        CHECK_CUDNN(cudnnCreatePoolingDescriptor(&pool));
        CHECK_CUDNN(cudnnSetPoolingNdDescriptor(pool, legacy_mode, CUDNN_NOT_PROPAGATE_NAN,
                                               3, spec.window, spec.pre, spec.steps));
        for (int i = 0; i < VolumeIndex; ++i) {
            const bool input = i == VolumeX || i == VolumeDX;
            const int *dims = input ? spec.x : spec.y, *strides = input ? spec.xs : spec.ys;
            CHECK_CUDNN(cudnnCreateTensorDescriptor(&tensor[i]));
            if (packed) {
                CHECK_CUDNN(cudnnSetTensorNdDescriptorEx(tensor[i], format, type, 5, dims));
            } else {
                CHECK_CUDNN(cudnnSetTensorNdDescriptor(tensor[i], type, 5, dims, strides));
            }
            cudnnDataType_t actual_type;
            int rank, dims_read[5], strides_read[5];
            CHECK_CUDNN(cudnnGetTensorNdDescriptor(tensor[i], 5, &actual_type, &rank, dims_read, strides_read));
            if (rank != 5 || actual_type != type || memcmp(dims_read, dims, sizeof(dims_read)) ||
                memcmp(strides_read, strides, sizeof(strides_read)))
                goto cleanup;
            size_t reported_bytes;
            CHECK_CUDNN(cudnnGetTensorSizeInBytes(tensor[i], &reported_bytes));
            size_t elements = volume_offset(strides, dims[1] - 1, dims[2] - 1, dims[3] - 1, dims[4] - 1) + 1;
            if (reported_bytes != elements * (small ? sizeof(uint16_t) : sizeof(float)))
                goto cleanup;
        }
        int output[5], rank, win[3], pad[3], steps[3];
        cudnnPoolingMode_t returned_mode;
        cudnnNanPropagation_t returned_nan;
        int rejected[4] = {17, 17, 17, 17};
        if (cudnnGetTensor4dDescriptor(tensor[VolumeX], NULL, NULL, NULL, NULL, NULL,
                                      NULL, NULL, NULL, NULL) != CUDNN_STATUS_BAD_PARAM ||
            cudnnGetPoolingNdForwardOutputDim(pool, tensor[VolumeX], 4, rejected) != CUDNN_STATUS_BAD_PARAM)
            goto cleanup;
        for (size_t i = 0; i < sizeof(rejected) / sizeof(rejected[0]); ++i)
            if (rejected[i] != 17)
                goto cleanup;
        CHECK_CUDNN(cudnnGetPoolingNdForwardOutputDim(pool, tensor[VolumeX], 5, output));
        CHECK_CUDNN(cudnnGetPoolingNdDescriptor(pool, 3, &returned_mode, &returned_nan,
                                               &rank, win, pad, steps));
        if (memcmp(output, spec.y, sizeof(output)) || rank != 3 || returned_mode != legacy_mode ||
            returned_nan != CUDNN_NOT_PROPAGATE_NAN || memcmp(win, spec.window, sizeof(win)) ||
            memcmp(pad, spec.pre, sizeof(pad)) || memcmp(steps, spec.steps, sizeof(steps)))
            goto cleanup;
    }

    for (int run = 0; run < (indexed ? 2 : 1); ++run) {
        for (size_t i = 0; i < VolumeSpan; ++i) {
            source[VolumeX][i] = (float)((int)((i * 7 + run) % 17) - 10) * 0.5f;
            source[VolumeDY][i] = (float)((int)(i % 11) - 5) * 0.25f;
            source[VolumeY][i] = source[VolumeDX][i] = expected_y[i] = expected_dx[i] = sentinel;
            expected_index[i] = indices[i] = -93;
        }
        volume_reference(&spec, mode, source[VolumeX], source[VolumeDY], expected_y, expected_dx, expected_index);
        for (size_t i = 0; i < VolumeIndex; ++i) {
            const void *upload = source[i];
            if (small) {
                for (size_t j = 0; j < VolumeSpan; ++j)
                    encoded[i][j] = cudnn_test_encode16(type, source[i][j]);
                upload = encoded[i];
            }
            CHECK_CUDA(cudaMemcpy(device[i], upload, bytes, cudaMemcpyHostToDevice));
        }
        if (indexed)
            CHECK_CUDA(cudaMemcpy(device[VolumeIndex], indices, sizeof(indices), cudaMemcpyHostToDevice));

        if (!backend) {
            const float one = 1, zero = 0;
            CHECK_CUDNN(cudnnPoolingForward(handle, pool, &one, tensor[VolumeX], device[VolumeX], &zero,
                                            tensor[VolumeY], device[VolumeY]));
            CHECK_CUDNN(cudnnPoolingBackward(handle, pool, &one, tensor[VolumeY], device[VolumeY],
                                              tensor[VolumeDY], device[VolumeDY], tensor[VolumeX],
                                              device[VolumeX], &zero, tensor[VolumeDX], device[VolumeDX]));
        } else if (run == 0) {
            CHECK_CUDNN(cudnnBackendExecute(handle, plan, pack));
        } else {
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            CHECK_CUDNN(cudnnBackendExecute(handle, plan, pack));
            CHECK_CUDA(cudaStreamEndCapture(stream, &captured));
            CHECK_CUDA(cudaGraphInstantiateWithFlags(&exec, captured, 0));
            CHECK_CUDA(cudaGraphLaunch(exec, stream));
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
        const float *wants[] = {expected_y, expected_dx};
        for (int output = 0; output < 2; ++output) {
            const int binding = output == 0 ? VolumeY : VolumeDX;
            CHECK_CUDA(cudaMemcpy(small ? (void *)narrow : (void *)actual, device[binding],
                                  bytes, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < VolumeSpan; ++i) {
                bool equal = small ? narrow[i] == cudnn_test_encode16(type, wants[output][i])
                                   : fabsf(actual[i] - wants[output][i]) <= 1e-6f;
                if (!equal) {
                    float value = small ? cudnn_test_decode16(type, narrow[i]) : actual[i];
                    fprintf(stderr, "3D pooling output %d offset %zu was %.9g, expected %.9g\n",
                            binding, i, value, wants[output][i]);
                    goto cleanup;
                }
            }
        }
        if (indexed) {
            CHECK_CUDA(cudaMemcpy(indices, device[VolumeIndex], sizeof(indices), cudaMemcpyDeviceToHost));
            if (memcmp(indices, expected_index, sizeof(indices)) != 0)
                goto cleanup;
        }
    }
    const char *precision = type == CUDNN_DATA_HALF ? "FP16" :
                            type == CUDNN_DATA_BFLOAT16 ? "BF16" : "FP32";
    printf("PASS cuDNN 3D pooling %s %s mode %d, %d outputs and gradients%s\n",
           backend ? "Backend" : "legacy", precision, mode,
           (120 + (backend ? 36 : 48)) * (indexed ? 2 : 1),
           indexed ? ", indices and CUDA Graph replay" : "");
    result = 1;
cleanup:
    if (!result)
        fprintf(stderr, "3D pooling failed for API %d type %d mode %d\n", backend, type, mode);
    if (exec)
        (void)cudaGraphExecDestroy(exec);
    if (captured)
        (void)cudaGraphDestroy(captured);
    for (int64_t i = 0; i < count; ++i)
        (void)cudaFree(device[i]);
    for (int i = 0; i < VolumeIndex; ++i)
        if (tensor[i])
            (void)cudnnDestroyTensorDescriptor(tensor[i]);
    if (pool)
        (void)cudnnDestroyPoolingDescriptor(pool);
    destroy_descriptors(&resources);
    return result;
}

static int test_pooling_volumes(void)
{
    cudnnHandle_t handle = NULL;
    cudaStream_t stream = NULL;
    int passed = 0;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK_CUDNN(cudnnCreate(&handle));
    const cudnnDataType_t types[] = {CUDNN_DATA_FLOAT, CUDNN_DATA_HALF, CUDNN_DATA_BFLOAT16};
    const cudnnResampleMode_t modes[] = {
        CUDNN_RESAMPLE_MAXPOOL, CUDNN_RESAMPLE_AVGPOOL_INCLUDE_PADDING,
        CUDNN_RESAMPLE_AVGPOOL_EXCLUDE_PADDING};
    for (size_t i = 0; i < sizeof(types) / sizeof(types[0]); ++i)
        for (size_t j = 0; j < sizeof(modes) / sizeof(modes[0]); ++j)
            if (!run_pooling_volume(handle, stream, types[i], modes[j], false) ||
                !run_pooling_volume(handle, stream, types[i], modes[j], true))
                goto cleanup;
    passed = 1;
cleanup:
    if (handle)
        (void)cudnnDestroy(handle);
    if (stream)
        (void)cudaStreamDestroy(stream);
    return passed;
}

enum { ConvX, ConvW, ConvDY, ConvDX, ConvDW, ConvY, ConvTensors };
enum { ConvStorage = 1024, ConvGuard = 1 };

typedef struct ConvGeometry {
    int rank;
    int64_t x[5], w[5], y[5];
    int64_t x_first[5], x_last[5], w_first[5], w_last[5], y_first[5], y_last[5];
    int64_t padding[3], stride[3], dilation[3];
} ConvGeometry;

static const ConvGeometry convolution_2d = {
    .rank = 4,
    .x = {2, 4, 1, 4, 5}, .w = {6, 2, 1, 2, 2}, .y = {2, 6, 1, 3, 3},
    .x_first = {102, 24, 20, 5, 1}, .x_last = {104, 1, 100, 25, 4},
    .w_first = {8, 4, 4, 2, 1}, .w_last = {8, 1, 8, 4, 2},
    .y_first = {68, 11, 9, 3, 1}, .y_last = {78, 1, 72, 24, 6},
    .padding = {0, 1, 0}, .stride = {1, 2, 1}, .dilation = {1, 1, 2}
};

static const ConvGeometry convolution_3d = {
    .rank = 5,
    .x = {2, 4, 4, 4, 5}, .w = {6, 2, 2, 2, 2}, .y = {2, 6, 2, 3, 3},
    .x_first = {360, 88, 22, 5, 1}, .x_last = {408, 1, 101, 25, 4},
    .w_first = {16, 8, 4, 2, 1}, .w_last = {16, 1, 8, 4, 2},
    .y_first = {160, 25, 12, 3, 1}, .y_last = {170, 1, 75, 24, 6},
    .padding = {1, 1, 0}, .stride = {2, 2, 1}, .dilation = {2, 1, 2}
};

static size_t convolution_test_offset(const int64_t strides[5],
                                      int n, int c, int d, int h, int w)
{
    return ConvGuard + (size_t)(n * strides[0] + c * strides[1] +
                                d * strides[2] + h * strides[3] + w * strides[4]);
}

static int make_typed_convolution_plan(
    GraphResources *resources, cudnnHandle_t handle,
    const ConvGeometry *g, cudnnBackendDescriptor_t tensors[ConvTensors], bool flip,
    float alpha, float beta, cudnnBackendDescriptor_t *plan)
{
    const int start = 5 - g->rank;
    const cudnnConvolutionMode_t mode = flip ? CUDNN_CONVOLUTION : CUDNN_CROSS_CORRELATION;
    cudnnBackendDescriptor_t conv = make_convolution_ex(
        resources, g->rank - 2, g->padding + start, g->padding + start,
        g->stride + start, g->dilation + start, mode);
    if (!conv)
        return 0;
    const struct {
        cudnnBackendDescriptorType_t type;
        cudnnBackendAttributeName_t conv, alpha, beta, tensors[3];
        int roles[3];
    } specs[] = {
        {CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR,
         CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC,
         CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA,
         {CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W,
          CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y}, {ConvX, ConvW, ConvY}},
        {CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR,
         CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_CONV_DESC,
         CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_ALPHA, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_BETA,
         {CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_W, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DY,
          CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DX}, {ConvW, ConvDY, ConvDX}},
        {CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR,
         CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_CONV_DESC,
         CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_ALPHA, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_BETA,
         {CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_X, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DY,
          CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DW}, {ConvX, ConvDY, ConvDW}}};
    cudnnBackendDescriptor_t operations[3] = {0}, graph = NULL;
    for (size_t i = 0; i < 3; ++i) {
        CHECK_CUDNN(create_descriptor(resources, specs[i].type, &operations[i]));
        SET_ATTRIBUTE(operations[i], specs[i].conv, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &conv);
        SET_ATTRIBUTE(operations[i], specs[i].alpha, CUDNN_TYPE_FLOAT, 1, &alpha);
        SET_ATTRIBUTE(operations[i], specs[i].beta, CUDNN_TYPE_FLOAT, 1, &beta);
        for (size_t tensor = 0; tensor < 3; ++tensor)
            SET_ATTRIBUTE(operations[i], specs[i].tensors[tensor],
                          CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tensors[specs[i].roles[tensor]]);
        FINALIZE(operations[i]);
    }
    CHECK_CUDNN(create_descriptor(resources, CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR, &graph));
    SET_ATTRIBUTE(graph, CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, 1, &handle);
    SET_ATTRIBUTE(graph, CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR, 3, operations);
    FINALIZE(graph);
    size_t workspace;
    CHECK_CUDNN(create_engine_zero_plan(resources, handle, graph, plan, &workspace));
    return workspace == 0;
cleanup:
    return 0;
}

static void convolution_scatter_reference(const ConvGeometry *g,
    const int64_t *const strides[ConvTensors], bool flip,
    const float input[ConvTensors][ConvStorage], double expected[ConvTensors][ConvStorage])
{
    const int channels_per_group = (int)g->w[1];
    const int filters_per_group = (int)g->w[0] / 2;
    for (int n = 0; n < g->y[0]; ++n)
        for (int k = 0; k < g->y[1]; ++k)
            for (int od = 0; od < g->y[2]; ++od)
                for (int oh = 0; oh < g->y[3]; ++oh)
                    for (int ow = 0; ow < g->y[4]; ++ow) {
                        const size_t y = convolution_test_offset(strides[ConvY], n, k, od, oh, ow);
                        const size_t dy = convolution_test_offset(strides[ConvDY], n, k, od, oh, ow);
                        for (int dc = 0; dc < channels_per_group; ++dc)
                            for (int t = 0; t < g->w[2]; ++t)
                                for (int r = 0; r < g->w[3]; ++r)
                                    for (int s = 0; s < g->w[4]; ++s) {
                                        const int id = (int)(od * g->stride[0] - g->padding[0] + t * g->dilation[0]);
                                        const int ih = (int)(oh * g->stride[1] - g->padding[1] + r * g->dilation[1]);
                                        const int iw = (int)(ow * g->stride[2] - g->padding[2] + s * g->dilation[2]);
                                        if (id < 0 || id >= g->x[2] || ih < 0 || ih >= g->x[3] || iw < 0 || iw >= g->x[4])
                                            continue;
                                        const int c = (k / filters_per_group) * channels_per_group + dc;
                                        const int wt = flip ? (int)g->w[2] - 1 - t : t;
                                        const int wr = flip ? (int)g->w[3] - 1 - r : r;
                                        const int ws = flip ? (int)g->w[4] - 1 - s : s;
                                        const size_t x = convolution_test_offset(strides[ConvX], n, c, id, ih, iw);
                                        const size_t w = convolution_test_offset(strides[ConvW], k, dc, wt, wr, ws);
                                        const size_t dx = convolution_test_offset(strides[ConvDX], n, c, id, ih, iw);
                                        const size_t dw = convolution_test_offset(strides[ConvDW], k, dc, wt, wr, ws);
                                        expected[ConvY][y] += (double)input[ConvX][x] * input[ConvW][w];
                                        expected[ConvDX][dx] += (double)input[ConvDY][dy] * input[ConvW][w];
                                        expected[ConvDW][dw] += (double)input[ConvX][x] * input[ConvDY][dy];
                                    }
                    }
}

static int test_typed_convolution(const ConvGeometry *g, cudnnDataType_t type, bool last)
{
    const int64_t *const dims[ConvTensors] = {g->x, g->w, g->y, g->x, g->w, g->y};
    const int64_t *const strides[ConvTensors] = {
        last ? g->x_last : g->x_first, last ? g->w_last : g->w_first, last ? g->y_last : g->y_first,
        last ? g->x_last : g->x_first, last ? g->w_last : g->w_first, last ? g->y_last : g->y_first};
    int64_t uids[ConvTensors] = {901, 902, 903, 904, 905, 906};
    const bool narrow_type = type != CUDNN_DATA_FLOAT;
    const size_t width = narrow_type ? sizeof(uint16_t) : sizeof(float);
    const size_t bytes = ConvStorage * width;
    const float sentinel = -0.375f, alpha = 0.75f, beta = last ? -0.5f : 0.0f;
    const cudnnConvolutionMode_t mode = last ? CUDNN_CONVOLUTION : CUDNN_CROSS_CORRELATION;
    const cudnnTensorFormat_t format = last ? CUDNN_TENSOR_NHWC : CUDNN_TENSOR_NCHW;

    cudnnHandle_t handle = NULL;
    cudaStream_t stream = NULL;
    cudaGraph_t graph = NULL;
    cudaGraphExec_t exec = NULL;
    cudnnConvolutionDescriptor_t conv = NULL;
    cudnnFilterDescriptor_t filter = NULL;
    cudnnTensorDescriptor_t xd = NULL, yd = NULL;
    GraphResources resources = {0};
    cudnnBackendDescriptor_t tensors[ConvTensors] = {0}, plan = NULL, pack = NULL;
    void *allocations[ConvTensors] = {0}, *buffers[ConvTensors] = {0};
    bool logical[ConvTensors][ConvStorage] = {0};
    float host[ConvTensors][ConvStorage];
    uint16_t narrow[ConvStorage];
    float actual[ConvStorage];
    int result = 0;

    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK_CUDNN(cudnnCreate(&handle));
    CHECK_CUDNN(cudnnSetStream(handle, stream));
    CHECK_CUDNN(cudnnCreateConvolutionDescriptor(&conv));
    const int spatial_rank = g->rank - 2, start = 3 - spatial_rank;
    int pad[3], step[3], dilation[3], shapes[ConvTensors][5], pitches[ConvTensors][5];
    for (int axis = 0; axis < spatial_rank; ++axis) {
        pad[axis] = (int)g->padding[axis + start];
        step[axis] = (int)g->stride[axis + start];
        dilation[axis] = (int)g->dilation[axis + start];
    }
    CHECK_CUDNN(cudnnSetConvolutionNdDescriptor(conv, spatial_rank, pad, step, dilation,
                                               mode, CUDNN_DATA_FLOAT));
    CHECK_CUDNN(cudnnSetConvolutionGroupCount(conv, 2));
    CHECK_CUDNN(cudnnCreateFilterDescriptor(&filter));
    CHECK_CUDNN(cudnnCreateTensorDescriptor(&xd));
    CHECK_CUDNN(cudnnCreateTensorDescriptor(&yd));
    size_t compared = 0;
    for (int role = 0; role < ConvTensors; ++role) {
        int64_t shape[5], pitch[5];
        for (int axis = 0; axis < g->rank; ++axis) {
            const int logical_axis = axis < 2 ? axis : axis + start;
            shape[axis] = dims[role][logical_axis];
            pitch[axis] = strides[role][logical_axis];
            shapes[role][axis] = (int)shape[axis];
            pitches[role][axis] = (int)pitch[axis];
        }
        CHECK_CUDA(cudaMalloc(&allocations[role], bytes));
        buffers[role] = (unsigned char *)allocations[role] + ConvGuard * width;
        tensors[role] = make_tensor_typed(&resources, uids[role], shape, pitch,
                                          g->rank, false, type, (int64_t)width);
        if (!tensors[role])
            goto cleanup;
        for (int n = 0; n < dims[role][0]; ++n)
            for (int c = 0; c < dims[role][1]; ++c)
                for (int d = 0; d < dims[role][2]; ++d)
                    for (int h = 0; h < dims[role][3]; ++h)
                        for (int w_index = 0; w_index < dims[role][4]; ++w_index) {
                            const size_t offset = convolution_test_offset(strides[role], n, c, d, h, w_index);
                            if (offset >= ConvStorage - 1 || logical[role][offset])
                                goto cleanup;
                            logical[role][offset] = true;
                            if (role >= ConvDX)
                                ++compared;
                        }
    }

    CHECK_CUDNN(cudnnSetFilterNdDescriptor(filter, type, format, g->rank, shapes[ConvW]));
    CHECK_CUDNN(cudnnSetTensorNdDescriptor(xd, type, g->rank, shapes[ConvX], pitches[ConvX]));
    CHECK_CUDNN(cudnnSetTensorNdDescriptor(yd, type, g->rank, shapes[ConvY], pitches[ConvY]));
    int read_rank = 0, actual_pad[3], actual_stride[3], actual_dilation[3], shape_out[5];
    cudnnDataType_t actual_type;
    cudnnTensorFormat_t actual_format;
    cudnnConvolutionMode_t actual_mode;
    size_t filter_bytes = 0;
    CHECK_CUDNN(cudnnGetFilterNdDescriptor(filter, g->rank, &actual_type, &actual_format,
                                          &read_rank, shape_out));
    CHECK_CUDNN(cudnnGetFilterSizeInBytes(filter, &filter_bytes));
    size_t expected_filter_bytes = width;
    for (int axis = 0; axis < g->rank; ++axis)
        expected_filter_bytes *= (size_t)shapes[ConvW][axis];
    if (read_rank != g->rank || actual_type != type || actual_format != format ||
        memcmp(shape_out, shapes[ConvW], (size_t)g->rank * sizeof(int)) != 0 ||
        filter_bytes != expected_filter_bytes)
        goto cleanup;
    CHECK_CUDNN(cudnnGetConvolutionNdDescriptor(conv, spatial_rank, &read_rank, actual_pad,
        actual_stride, actual_dilation, &actual_mode, &actual_type));
    if (read_rank != spatial_rank || actual_mode != mode || actual_type != CUDNN_DATA_FLOAT)
        goto cleanup;
    for (int axis = 0; axis < spatial_rank; ++axis)
        if (actual_pad[axis] != pad[axis] || actual_stride[axis] != step[axis] ||
            actual_dilation[axis] != dilation[axis])
            goto cleanup;
    CHECK_CUDNN(cudnnGetConvolutionNdForwardOutputDim(conv, xd, filter, g->rank, shape_out));
    if (memcmp(shape_out, shapes[ConvY], (size_t)g->rank * sizeof(int)) != 0)
        goto cleanup;
    if (g->rank == 5) {
        int unused[4] = {-1, -1, -1, -1};
        if (cudnnGetConvolution2dForwardOutputDim(conv, xd, filter, &unused[0],
                &unused[1], &unused[2], &unused[3]) != CUDNN_STATUS_BAD_PARAM ||
            cudnnGetFilter4dDescriptor(filter, NULL, NULL, &unused[0], &unused[1],
                &unused[2], &unused[3]) != CUDNN_STATUS_BAD_PARAM || unused[0] != -1)
            goto cleanup;
    }

    if (!make_typed_convolution_plan(&resources, handle, g, tensors, last, alpha, beta, &plan))
        goto cleanup;
    CHECK_CUDNN(create_descriptor(&resources, CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR, &pack));
    SET_ATTRIBUTE(pack, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, ConvTensors, uids);
    SET_ATTRIBUTE(pack, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, ConvTensors, buffers);
    FINALIZE(pack);

    cudnnConvolutionFwdAlgoPerf_t forward[2];
    cudnnConvolutionBwdDataAlgoPerf_t data[2];
    cudnnConvolutionBwdFilterAlgoPerf_t weights[2];
    const cudnnMathType_t requested_math = last ? CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION
                                               : CUDNN_TENSOR_OP_MATH;
    cudnnMathType_t math;
    CHECK_CUDNN(cudnnGetConvolutionMathType(conv, &math));
    if (math != CUDNN_DEFAULT_MATH)
        goto cleanup;
    CHECK_CUDNN(cudnnSetConvolutionMathType(conv, requested_math));
    if (cudnnSetConvolutionMathType(conv, (cudnnMathType_t)999) != CUDNN_STATUS_BAD_PARAM)
        goto cleanup;
    CHECK_CUDNN(cudnnGetConvolutionMathType(conv, &math));
    if (math != requested_math)
        goto cleanup;

    int forward_max = 0, data_max = 0, weights_max = 0;
    CHECK_CUDNN(cudnnGetConvolutionForwardAlgorithmMaxCount(handle, &forward_max));
    CHECK_CUDNN(cudnnGetConvolutionBackwardDataAlgorithmMaxCount(handle, &data_max));
    CHECK_CUDNN(cudnnGetConvolutionBackwardFilterAlgorithmMaxCount(handle, &weights_max));
    if (forward_max != 1 || data_max != 1 || weights_max != 1)
        goto cleanup;

    int forward_count = -1, data_count = -1, weights_count = -1;
    memset(forward, 0xa5, sizeof(forward));
    memset(data, 0xa5, sizeof(data));
    memset(weights, 0xa5, sizeof(weights));
    unsigned char untouched[sizeof(forward)];
    memset(untouched, 0xa5, sizeof(untouched));
    if (cudnnGetConvolutionForwardAlgorithm_v7(handle, xd, filter, conv, yd, 0,
            &forward_count, forward) != CUDNN_STATUS_BAD_PARAM ||
        cudnnGetConvolutionForwardAlgorithm_v7(handle, xd, filter, conv, xd, 2,
            &forward_count, forward) != CUDNN_STATUS_BAD_PARAM ||
        forward_count != -1 || memcmp(forward, untouched, sizeof(forward)) != 0)
        goto cleanup;
    CHECK_CUDNN(cudnnGetConvolutionForwardAlgorithm_v7(handle, xd, filter, conv, yd,
        2, &forward_count, forward));
    CHECK_CUDNN(cudnnGetConvolutionBackwardDataAlgorithm_v7(handle, filter, yd, conv, xd,
        2, &data_count, data));
    CHECK_CUDNN(cudnnGetConvolutionBackwardFilterAlgorithm_v7(handle, xd, yd, conv, filter,
        2, &weights_count, weights));
    if (forward_count != 1 || data_count != 1 || weights_count != 1 ||
        forward[0].status != CUDNN_STATUS_SUCCESS || data[0].status != CUDNN_STATUS_SUCCESS ||
        weights[0].status != CUDNN_STATUS_SUCCESS ||
        forward[0].algo != CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM ||
        data[0].algo != CUDNN_CONVOLUTION_BWD_DATA_ALGO_1 ||
        weights[0].algo != CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1 ||
        forward[0].memory || data[0].memory || weights[0].memory ||
        forward[0].mathType != CUDNN_FMA_MATH || data[0].mathType != CUDNN_FMA_MATH ||
        weights[0].mathType != CUDNN_FMA_MATH ||
        forward[0].determinism != CUDNN_DETERMINISTIC || data[0].determinism != CUDNN_DETERMINISTIC ||
        weights[0].determinism != CUDNN_DETERMINISTIC ||
        memcmp(&forward[1], untouched, sizeof(forward[1])) != 0 ||
        memcmp(&data[1], untouched, sizeof(data[1])) != 0 ||
        memcmp(&weights[1], untouched, sizeof(weights[1])) != 0)
        goto cleanup;

    float timings[2][3];
    for (int pass = 0; pass < 4; ++pass) {
        double reference[ConvTensors][ConvStorage] = {0};
        for (int role = 0; role < ConvTensors; ++role) {
            for (size_t i = 0; i < ConvStorage; ++i) {
                float value = sentinel;
                if (logical[role][i])
                    value = role < ConvDX
                        ? ((int)((i * 7u + (size_t)(role + pass * 3)) % 19u) - 9) * 0.0625f
                        : beta == 0 ? NAN : 0.5f;
                host[role][i] = value;
                if (narrow_type)
                    narrow[i] = cudnn_test_encode16(type, value);
            }
            CHECK_CUDA(cudaMemcpy(allocations[role], narrow_type ? (void *)narrow : (void *)host[role],
                                  bytes, cudaMemcpyHostToDevice));
        }
        convolution_scatter_reference(g, strides, last, host, reference);
        if (pass == 0) {
            cudnnConvolutionFwdAlgoPerf_t timed_forward[2];
            cudnnConvolutionBwdDataAlgoPerf_t timed_data[2];
            cudnnConvolutionBwdFilterAlgoPerf_t timed_weights[2];
            int invalid_count = -1;
            memset(timed_forward, 0xa5, sizeof(timed_forward));
            memset(timed_data, 0xa5, sizeof(timed_data));
            memset(timed_weights, 0xa5, sizeof(timed_weights));
            if (cudnnFindConvolutionForwardAlgorithm(handle, xd, filter, conv, yd,
                    0, &invalid_count, timed_forward) != CUDNN_STATUS_BAD_PARAM ||
                cudnnFindConvolutionForwardAlgorithmEx(handle, xd, NULL, filter, buffers[ConvW],
                    conv, yd, buffers[ConvY], 2, &invalid_count, timed_forward,
                    NULL, 0) != CUDNN_STATUS_BAD_PARAM ||
                cudnnFindConvolutionBackwardDataAlgorithmEx(handle, filter, buffers[ConvW],
                    yd, buffers[ConvDY], conv, xd, (unsigned char *)allocations[ConvDX] + bytes - width,
                    2, &invalid_count, timed_data, NULL, 0) != CUDNN_STATUS_BAD_PARAM ||
                cudnnFindConvolutionBackwardFilterAlgorithmEx(handle, xd, buffers[ConvX],
                    yd, buffers[ConvDY], conv, filter, buffers[ConvX], 2, &invalid_count,
                    timed_weights, NULL, 0) != CUDNN_STATUS_BAD_PARAM ||
                cudnnFindConvolutionBackwardFilterAlgorithmEx(handle, xd, buffers[ConvX],
                    yd, buffers[ConvDY], conv, filter, buffers[ConvDW], 2, &invalid_count,
                    timed_weights, allocations[ConvY], bytes + 1) != CUDNN_STATUS_BAD_PARAM ||
                invalid_count != -1 ||
                memcmp(timed_forward, untouched, sizeof(timed_forward)) ||
                memcmp(timed_data, untouched, sizeof(timed_data)) ||
                memcmp(timed_weights, untouched, sizeof(timed_weights)))
                goto cleanup;
            if (g->rank == 4 && type == CUDNN_DATA_FLOAT && !last) {
                CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                const cudnnStatus_t find_during_capture = cudnnFindConvolutionForwardAlgorithm(
                    handle, xd, filter, conv, yd, 2, &invalid_count, timed_forward);
                const cudnnStatus_t ex_during_capture = cudnnFindConvolutionForwardAlgorithmEx(
                    handle, xd, buffers[ConvX], filter, buffers[ConvW], conv, yd, buffers[ConvY],
                    2, &invalid_count, timed_forward, NULL, 0);
                CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
                size_t count = 1;
                CHECK_CUDA(cudaGraphGetNodes(graph, NULL, &count));
                if (find_during_capture != CUDNN_STATUS_NOT_SUPPORTED ||
                    ex_during_capture != CUDNN_STATUS_NOT_SUPPORTED || count != 0 ||
                    invalid_count != -1 || memcmp(timed_forward, untouched, sizeof(timed_forward)))
                    goto cleanup;
                CHECK_CUDA(cudaGraphDestroy(graph));
                graph = NULL;
            }
            const cudaStream_t benchmark_stream =
                g->rank == 4 && type == CUDNN_DATA_FLOAT && last ? NULL : stream;
            CHECK_CUDNN(cudnnSetStream(handle, benchmark_stream));
            for (int extended = 0; extended < 2; ++extended) {
                int timings_count[3] = {-1, -1, -1};
                memset(timed_forward, 0xa5, sizeof(timed_forward));
                memset(timed_data, 0xa5, sizeof(timed_data));
                memset(timed_weights, 0xa5, sizeof(timed_weights));
                if (!extended) {
                    CHECK_CUDNN(cudnnFindConvolutionForwardAlgorithm(handle, xd, filter, conv, yd,
                        2, &timings_count[0], timed_forward));
                    CHECK_CUDNN(cudnnFindConvolutionBackwardDataAlgorithm(handle, filter, yd, conv, xd,
                        2, &timings_count[1], timed_data));
                    CHECK_CUDNN(cudnnFindConvolutionBackwardFilterAlgorithm(handle, xd, yd, conv, filter,
                        2, &timings_count[2], timed_weights));
                } else {
                    CHECK_CUDNN(cudnnFindConvolutionForwardAlgorithmEx(handle, xd, buffers[ConvX],
                        filter, buffers[ConvW], conv, yd, buffers[ConvY], 2, &timings_count[0],
                        timed_forward, NULL, 0));
                    CHECK_CUDNN(cudnnFindConvolutionBackwardDataAlgorithmEx(handle, filter, buffers[ConvW],
                        yd, buffers[ConvDY], conv, xd, buffers[ConvDX], 2, &timings_count[1],
                        timed_data, NULL, 64));
                    CHECK_CUDNN(cudnnFindConvolutionBackwardFilterAlgorithmEx(handle, xd, buffers[ConvX],
                        yd, buffers[ConvDY], conv, filter, buffers[ConvDW], 2, &timings_count[2],
                        timed_weights, allocations[ConvY], ConvGuard * width));
                }
                if (cudaStreamQuery(benchmark_stream) != cudaSuccess ||
                    timings_count[0] != 1 || timings_count[1] != 1 || timings_count[2] != 1 ||
                    timed_forward[0].algo != forward[0].algo ||
                    timed_data[0].algo != data[0].algo || timed_weights[0].algo != weights[0].algo ||
                    timed_forward[0].status != CUDNN_STATUS_SUCCESS ||
                    timed_data[0].status != CUDNN_STATUS_SUCCESS ||
                    timed_weights[0].status != CUDNN_STATUS_SUCCESS ||
                    timed_forward[0].memory || timed_data[0].memory || timed_weights[0].memory ||
                    timed_forward[0].mathType != CUDNN_FMA_MATH ||
                    timed_data[0].mathType != CUDNN_FMA_MATH ||
                    timed_weights[0].mathType != CUDNN_FMA_MATH ||
                    timed_forward[0].determinism != CUDNN_DETERMINISTIC ||
                    timed_data[0].determinism != CUDNN_DETERMINISTIC ||
                    timed_weights[0].determinism != CUDNN_DETERMINISTIC ||
                    memcmp(&timed_forward[1], untouched, sizeof(timed_forward[1])) ||
                    memcmp(&timed_data[1], untouched, sizeof(timed_data[1])) ||
                    memcmp(&timed_weights[1], untouched, sizeof(timed_weights[1])))
                    goto cleanup;
                timings[extended][0] = timed_forward[0].time;
                timings[extended][1] = timed_data[0].time;
                timings[extended][2] = timed_weights[0].time;
                for (int direction = 0; direction < 3; ++direction) {
                    if (!isfinite(timings[extended][direction]) || timings[extended][direction] <= 0.0f)
                        goto cleanup;
                }
            }
            CHECK_CUDNN(cudnnSetStream(handle, stream));
            CHECK_CUDNN(cudnnGetConvolutionMathType(conv, &math));
            if (math != requested_math)
                goto cleanup;
        } else if (pass == (g->rank == 5 ? 3 : 1)) {
            if (cudnnConvolutionForward(handle, &alpha, xd, buffers[ConvX], filter,
                    buffers[ConvW], conv, forward[0].algo, NULL, 0,
                    &beta, yd, (unsigned char *)buffers[ConvY] + 1) != CUDNN_STATUS_BAD_PARAM ||
                cudnnConvolutionForward(handle, &alpha, xd, buffers[ConvX], filter,
                    buffers[ConvW], conv, forward[0].algo, NULL, 0,
                    &beta, yd, (unsigned char *)buffers[ConvY] + (ConvStorage - 16) * width) != CUDNN_STATUS_BAD_PARAM)
                goto cleanup;
            CHECK_CUDA(cudaMemcpy(narrow_type ? (void *)narrow : (void *)actual, allocations[ConvY],
                                  bytes, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < ConvStorage; ++i) {
                const float expected = host[ConvY][i];
                if (narrow_type ? narrow[i] != cudnn_test_encode16(type, expected)
                                : memcmp(&actual[i], &expected, sizeof(expected)) != 0)
                    goto cleanup;
            }
            CHECK_CUDNN(cudnnSetConvolutionMathType(conv, forward[0].mathType));
            CHECK_CUDNN(cudnnConvolutionForward(handle, &alpha, xd, buffers[ConvX], filter,
                buffers[ConvW], conv, forward[0].algo, NULL, 0,
                &beta, yd, buffers[ConvY]));
            CHECK_CUDNN(cudnnSetConvolutionMathType(conv, data[0].mathType));
            CHECK_CUDNN(cudnnConvolutionBackwardData(handle, &alpha, filter, buffers[ConvW], yd,
                buffers[ConvDY], conv, data[0].algo, NULL, 0,
                &beta, xd, buffers[ConvDX]));
            CHECK_CUDNN(cudnnSetConvolutionMathType(conv, weights[0].mathType));
            CHECK_CUDNN(cudnnConvolutionBackwardFilter(handle, &alpha, xd, buffers[ConvX], yd,
                buffers[ConvDY], conv, weights[0].algo, NULL, 0,
                &beta, filter, buffers[ConvDW]));
        } else {
            if (!exec) {
                CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                cudnnStatus_t captured = cudnnBackendExecute(handle, plan, pack);
                cudaError_t ended = cudaStreamEndCapture(stream, &graph);
                CHECK_CUDNN(captured);
                CHECK_CUDA(ended);
                size_t nodes = 0;
                CHECK_CUDA(cudaGraphGetNodes(graph, NULL, &nodes));
                if (nodes != 3)
                    goto cleanup;
                CHECK_CUDA(cudaGraphInstantiateWithFlags(&exec, graph, 0));
            }
            CHECK_CUDA(cudaGraphLaunch(exec, stream));
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
        for (int role = ConvDX; role < ConvTensors; ++role) {
            CHECK_CUDA(cudaMemcpy(narrow_type ? (void *)narrow : (void *)actual, allocations[role],
                                  bytes, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < ConvStorage; ++i) {
                float expected = sentinel;
                if (logical[role][i]) {
                    expected = pass == 0 ? (float)reference[role][i] :
                        (float)(alpha * reference[role][i] +
                                (beta == 0 ? 0.0 : beta * host[role][i]));
                }
                if (narrow_type ? narrow[i] != cudnn_test_encode16(type, expected)
                                : actual[i] != expected) {
                    fprintf(stderr, "Convolution role %d offset %zu pass %d expected %g, read %g\n",
                            role, i, pass, expected,
                            narrow_type ? cudnn_test_decode16(type, narrow[i]) : actual[i]);
                    goto cleanup;
                }
            }
        }
    }
    printf("PASS cuDNN %s convolution %s %s, %zu forward/gradient values, guards and two CUDA Graph replays\n",
           g->rank == 5 ? "3D" : "typed",
           type == CUDNN_DATA_HALF ? "FP16" : type == CUDNN_DATA_BFLOAT16 ? "BF16" : "FP32",
           last ? (g->rank == 5 ? "pitched NDHWC/ODHWI" : "pitched NHWC/OHWI")
                : (g->rank == 5 ? "pitched NCDHW/OIDHW" : "pitched NCHW/OIHW"),
           compared * 3);
    printf("PASS cuDNN legacy algorithm query rank %d type %d channels-last %d, forward, dX and dW executed\n",
           g->rank, type, last);
    printf("PASS cuDNN timed convolution search rank %d type %d channels-last %d, "
           "Find %.6f/%.6f/%.6f ms, FindEx %.6f/%.6f/%.6f ms, %zu output values and guards\n",
           g->rank, type, last, timings[0][0], timings[0][1], timings[0][2],
           timings[1][0], timings[1][1], timings[1][2], compared);
    result = 1;
cleanup:
    if (!result)
        fprintf(stderr, "Convolution failed for rank %d, type %d and channels-last %d\n", g->rank, type, last);
    if (exec)
        (void)cudaGraphExecDestroy(exec);
    if (graph)
        (void)cudaGraphDestroy(graph);
    for (int role = 0; role < ConvTensors; ++role)
        if (allocations[role])
            (void)cudaFree(allocations[role]);
    destroy_descriptors(&resources);
    if (xd)
        (void)cudnnDestroyTensorDescriptor(xd);
    if (yd)
        (void)cudnnDestroyTensorDescriptor(yd);
    if (filter)
        (void)cudnnDestroyFilterDescriptor(filter);
    if (conv)
        (void)cudnnDestroyConvolutionDescriptor(conv);
    if (handle)
        (void)cudnnDestroy(handle);
    if (stream)
        (void)cudaStreamDestroy(stream);
    return result;
}

static int test_convolution_bias_gradient(cudnnDataType_t type, bool volume)
{
    enum { Batches = 3, Channels = 3, Rows = 5, InputStorage = 1900, BiasStorage = 16 };
    const int rank = volume ? 5 : 4;
    const int depth = volume ? 5 : 1, columns = volume ? 7 : 13;
    const int volume_shape[] = {Batches, Channels, depth, Rows, columns};
    const int volume_strides[] = {620, 1, 116, 22, 3};
    const int planar_shape[] = {Batches, Channels, Rows, columns};
    const int planar_strides[] = {220, 71, 14, 1};
    const int bias_shape[] = {1, Channels, 1, 1, 1};
    const int bias_strides[] = {9, 3, 1, 1, 1};
    const bool narrow = type != CUDNN_DATA_FLOAT;
    const size_t width = narrow ? sizeof(uint16_t) : sizeof(float);
    const size_t input_bytes = InputStorage * width, bias_bytes = BiasStorage * width;
    const float sentinel = -31.25f, alpha = 0.75f, zero_beta = 0.0f, graph_beta = -0.25f;

    cudnnHandle_t handle = NULL;
    cudaStream_t producer = NULL, stream = NULL;
    cudaEvent_t ready = NULL;
    cudnnTensorDescriptor_t dy_desc = NULL, db_desc = NULL, wrong_shape = NULL;
    cudaGraph_t graph = NULL;
    cudaGraphExec_t executable = NULL;
    void *host_dy = NULL, *device_dy = NULL, *device_db = NULL;
    float db_initial[BiasStorage], db_actual[BiasStorage];
    uint16_t db_initial_bits[BiasStorage], db_actual_bits[BiasStorage];
    int success = 0;

    CHECK_CUDNN(cudnnCreate(&handle));
    CHECK_CUDA(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK_CUDA(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    CHECK_CUDNN(cudnnSetStream(handle, stream));
    CHECK_CUDNN(cudnnCreateTensorDescriptor(&dy_desc));
    CHECK_CUDNN(cudnnCreateTensorDescriptor(&db_desc));
    CHECK_CUDNN(cudnnCreateTensorDescriptor(&wrong_shape));
    CHECK_CUDNN(cudnnSetTensorNdDescriptor(dy_desc, type, rank,
        volume ? volume_shape : planar_shape, volume ? volume_strides : planar_strides));
    CHECK_CUDNN(cudnnSetTensorNdDescriptor(db_desc, type, rank, bias_shape, bias_strides));
    int invalid_shape[] = {1, Channels - 1, 1, 1, 1};
    CHECK_CUDNN(cudnnSetTensorNdDescriptor(wrong_shape, type, rank, invalid_shape, bias_strides));

    CHECK_CUDA(cudaMallocHost(&host_dy, input_bytes));
    CHECK_CUDA(cudaMalloc(&device_dy, input_bytes));
    CHECK_CUDA(cudaMalloc(&device_db, bias_bytes));
    void *dy = (unsigned char *)device_dy + width;
    void *db = (unsigned char *)device_db + width;
    for (int pass = 0; pass < 3; ++pass) {
        double sums[Channels] = {0};
        for (size_t i = 0; i < InputStorage; ++i) {
            if (narrow) ((uint16_t *)host_dy)[i] = cudnn_test_encode16(type, NAN);
            else ((float *)host_dy)[i] = NAN;
        }
        for (int n = 0; n < Batches; ++n)
            for (int c = 0; c < Channels; ++c)
                for (int d = 0; d < depth; ++d)
                    for (int h = 0; h < Rows; ++h)
                        for (int w = 0; w < columns; ++w) {
                            const size_t offset = 1 + (size_t)(volume
                                ? n * 620 + c + d * 116 + h * 22 + w * 3
                                : n * 220 + c * 71 + h * 14 + w);
                            const float value = ((n * 13 + c * 7 + d * 5 + h * 3 + w + pass * 11) % 29 - 13) * 0.0625f;
                            sums[c] += value;
                            if (narrow) ((uint16_t *)host_dy)[offset] = cudnn_test_encode16(type, value);
                            else ((float *)host_dy)[offset] = value;
                        }
        for (size_t i = 0; i < BiasStorage; ++i)
            db_initial[i] = sentinel;
        for (int c = 0; c < Channels; ++c)
            db_initial[1 + c * 3] = pass == 0 ? NAN : (float)(c + pass) * 0.375f;
        for (size_t i = 0; i < BiasStorage; ++i)
            db_initial_bits[i] = cudnn_test_encode16(type, db_initial[i]);
        CHECK_CUDA(cudaMemcpy(device_db, narrow ? (void *)db_initial_bits : (void *)db_initial,
                              bias_bytes, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpyAsync(device_dy, host_dy, input_bytes, cudaMemcpyHostToDevice, producer));
        CHECK_CUDA(cudaEventRecord(ready, producer));
        CHECK_CUDA(cudaStreamWaitEvent(stream, ready, 0));

        if (pass == 0) {
            if (cudnnConvolutionBackwardBias(handle, &alpha, dy_desc, dy, &zero_beta,
                    wrong_shape, db) != CUDNN_STATUS_BAD_PARAM ||
                cudnnConvolutionBackwardBias(handle, &alpha, dy_desc, dy, &zero_beta,
                    db_desc, (unsigned char *)device_db + bias_bytes - width) != CUDNN_STATUS_BAD_PARAM ||
                cudnnConvolutionBackwardBias(handle, &alpha, dy_desc, dy, &zero_beta,
                    db_desc, dy) != CUDNN_STATUS_BAD_PARAM)
                goto cleanup;
            CHECK_CUDA(cudaMemcpy(narrow ? (void *)db_actual_bits : (void *)db_actual,
                                  device_db, bias_bytes, cudaMemcpyDeviceToHost));
            if (memcmp(narrow ? (void *)db_initial_bits : (void *)db_initial,
                       narrow ? (void *)db_actual_bits : (void *)db_actual, bias_bytes) != 0)
                goto cleanup;
            CHECK_CUDNN(cudnnConvolutionBackwardBias(handle, &alpha, dy_desc, dy, &zero_beta, db_desc, db));
        } else {
            if (!executable) {
                CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                const cudnnStatus_t captured = cudnnConvolutionBackwardBias(
                    handle, &alpha, dy_desc, dy, &graph_beta, db_desc, db);
                const cudaError_t ended = cudaStreamEndCapture(stream, &graph);
                CHECK_CUDNN(captured);
                CHECK_CUDA(ended);
                size_t nodes = 0;
                CHECK_CUDA(cudaGraphGetNodes(graph, NULL, &nodes));
                if (nodes != 1)
                    goto cleanup;
                CHECK_CUDA(cudaGraphInstantiateWithFlags(&executable, graph, 0));
            }
            CHECK_CUDA(cudaGraphLaunch(executable, stream));
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaMemcpy(narrow ? (void *)db_actual_bits : (void *)db_actual,
                              device_db, bias_bytes, cudaMemcpyDeviceToHost));
        for (int c = 0; c < Channels; ++c) {
            const size_t offset = 1 + (size_t)c * 3;
            db_initial[offset] = (float)(alpha * sums[c] +
                (pass == 0 ? 0.0 : (double)graph_beta * db_initial[offset]));
        }
        for (size_t i = 0; i < BiasStorage; ++i) {
            if (narrow ? db_actual_bits[i] != cudnn_test_encode16(type, db_initial[i])
                       : db_actual[i] != db_initial[i]) {
                fprintf(stderr, "Bias gradient pass %d offset %zu expected %g, read %g\n",
                        pass, i, db_initial[i],
                        narrow ? cudnn_test_decode16(type, db_actual_bits[i]) : db_actual[i]);
                goto cleanup;
            }
        }
    }
    printf("PASS cuDNN convolution bias gradient %s rank %d, %d inputs per channel, 9 results, event ordering and graph replay\n",
           type == CUDNN_DATA_FLOAT ? "FP32" : type == CUDNN_DATA_HALF ? "FP16" : "BF16",
           rank, Batches * depth * Rows * columns);
    success = 1;
cleanup:
    if (!success)
        fprintf(stderr, "Bias gradient failed for rank %d and type %d\n", rank, type);
    if (executable)
        (void)cudaGraphExecDestroy(executable);
    if (graph)
        (void)cudaGraphDestroy(graph);
    if (producer)
        (void)cudaStreamSynchronize(producer);
    if (stream)
        (void)cudaStreamSynchronize(stream);
    if (ready)
        (void)cudaEventDestroy(ready);
    if (device_dy)
        (void)cudaFree(device_dy);
    if (device_db)
        (void)cudaFree(device_db);
    if (host_dy)
        (void)cudaFreeHost(host_dy);
    if (dy_desc)
        (void)cudnnDestroyTensorDescriptor(dy_desc);
    if (db_desc)
        (void)cudnnDestroyTensorDescriptor(db_desc);
    if (wrong_shape)
        (void)cudnnDestroyTensorDescriptor(wrong_shape);
    if (handle)
        (void)cudnnDestroy(handle);
    if (stream)
        (void)cudaStreamDestroy(stream);
    if (producer)
        (void)cudaStreamDestroy(producer);
    return success;
}

static int run_pointwise_index_compare_select(void)
{
    enum {
        kUidScore = 801,
        kUidIndexRow = 803,
        kUidIndexColumn = 805,
        kUidCompareLeft = 807,
        kUidCompareRight = 809,
        kUidCompareMask = 811,
        kUidSelectFill = 813,
        kUidSelectMask = 815,
        kUidSelectOutput = 817,
        kSequence = 17,
        kRows = 2,
        kMaskBytes = 3,
        kStridedMaskBits = (kSequence - 1) * 2 + 1,
        kStridedMaskBytes = (kStridedMaskBits + 7) / 8,
        kIndexRowSpan = (kRows - 1) * 50 + (kSequence - 1) * 2 + 1,
        kIndexColumnSpan = (kRows - 1) * 30 + (kSequence - 1) + 1,
        kOutputSpan = (kRows - 1) * 24 + (kSequence - 1) + 1
    };
    static const int32_t compare_left[kSequence] = {
        16777216, 16777216, -4, -5, INT32_MAX, INT32_MIN,
        -16777217, 42, 0, -1, 9, 9, 100, -100, 65537, 65536, 0};
    static const int32_t compare_right[kSequence] = {
        16777217, 16777217, -5, -4, INT32_MAX, INT32_MIN,
        -16777216, 41, 0, 0, 8, 9, 101, -101, 65536, 65537, 0};
    const int64_t score_dimensions[4] = {1, 1, kRows, kSequence};
    const int64_t score_strides[4] = {kRows * kSequence, kRows * kSequence,
                                      kSequence, 1};
    const int64_t index_row_strides[4] = {100, 100, 50, 2};
    const int64_t index_column_strides[4] = {60, 60, 30, 1};
    const int64_t compare_dimensions[4] = {1, 1, 1, kSequence};
    const int64_t compare_strides[4] = {kSequence, kSequence, kSequence, 1};
    const int64_t strided_mask_strides[4] = {kSequence * 2, kSequence * 2,
                                             kSequence * 2, 2};
    const int64_t select_output_strides[4] = {48, 48, 24, 1};
    const int64_t alignment_float = sizeof(float);
    const int64_t alignment_int = sizeof(int32_t);
    const int64_t alignment_byte = 1;
    const int64_t uid_score = kUidScore;
    const int64_t uid_index_row = kUidIndexRow;
    const int64_t uid_index_column = kUidIndexColumn;
    const int64_t uid_compare_left = kUidCompareLeft;
    const int64_t uid_compare_right = kUidCompareRight;
    const int64_t uid_compare_mask = kUidCompareMask;
    const int64_t uid_select_mask = kUidSelectMask;
    const int64_t uid_select_output = kUidSelectOutput;
    const cudnnDataType_t float_type = CUDNN_DATA_FLOAT;
    const cudnnDataType_t int_type = CUDNN_DATA_INT32;
    const cudnnDataType_t bool_type = CUDNN_DATA_BOOLEAN;
    const int32_t guard_int = INT32_C(0x5a5a5a5a);
    const unsigned char guard_byte = 0xa5;
    const unsigned char trailing_guard_byte = 0x5a;
    const float output_sentinel = 991.75f;

    GraphResources resources = {0};
    cudnnHandle_t handle = NULL;
    cudaStream_t stream = NULL;
    cudnnBackendDescriptor_t tensors[9] = {0};
    cudnnBackendDescriptor_t pointwise[4] = {0};
    cudnnBackendDescriptor_t operations[4] = {0};
    cudnnBackendDescriptor_t graph = NULL, plan = NULL, pack = NULL;
    void *device_score = NULL, *device_index_row = NULL;
    void *device_index_column = NULL, *device_compare_left = NULL;
    void *device_compare_right = NULL, *device_compare_mask = NULL;
    void *device_select_mask = NULL, *device_select_output = NULL;
    void *workspace = NULL;
    float host_score[kRows * kSequence];
    int32_t host_index_row[kIndexRowSpan + 2];
    int32_t host_index_column[kIndexColumnSpan + 2];
    int32_t host_compare_left[kSequence + 2];
    int32_t host_compare_right[kSequence + 2];
    unsigned char host_compare_mask[kMaskBytes + 2];
    unsigned char host_select_mask[kStridedMaskBytes + 2];
    float host_select_output[kOutputSpan + 2];
    unsigned char expected_mask[kMaskBytes] = {0};
    bool predicate[kSequence];
    float host_fill = -INFINITY;
    size_t workspace_size = 0;
    int passed = 0;

    for (int row = 0; row < kRows; ++row) {
        for (int column = 0; column < kSequence; ++column) {
            const size_t index = (size_t)row * kSequence + (size_t)column;
            host_score[index] = (float)(row * 100 + column) + 0.25f;
        }
    }
    for (size_t index = 0; index < sizeof(host_index_row) / sizeof(host_index_row[0]); ++index)
        host_index_row[index] = guard_int;
    for (size_t index = 0; index < sizeof(host_index_column) / sizeof(host_index_column[0]); ++index)
        host_index_column[index] = guard_int;
    for (size_t index = 0; index < sizeof(host_compare_left) / sizeof(host_compare_left[0]); ++index) {
        host_compare_left[index] = guard_int;
        host_compare_right[index] = guard_int;
    }
    memcpy(host_compare_left + 1, compare_left, sizeof(compare_left));
    memcpy(host_compare_right + 1, compare_right, sizeof(compare_right));
    memset(host_compare_mask, guard_byte, sizeof(host_compare_mask));
    memset(host_select_mask, guard_byte, sizeof(host_select_mask));
    host_compare_mask[0] = guard_byte;
    host_compare_mask[kMaskBytes + 1] = trailing_guard_byte;
    host_select_mask[0] = guard_byte;
    host_select_mask[kStridedMaskBytes + 1] = trailing_guard_byte;
    memset(host_select_mask + 1, 0, kStridedMaskBytes);
    for (size_t index = 0; index < sizeof(host_select_output) / sizeof(host_select_output[0]); ++index)
        host_select_output[index] = output_sentinel;

    for (int index = 0; index < kSequence; ++index) {
        predicate[index] = compare_left[index] >= compare_right[index];
        if (predicate[index]) {
            expected_mask[index / 8] |= (unsigned char)(1u << (index % 8));
            const int bit_offset = index * 2;
            host_select_mask[1 + bit_offset / 8] |=
                (unsigned char)(1u << (bit_offset % 8));
        }
    }

    CHECK_CUDNN(cudnnCreate(&handle));
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK_CUDNN(cudnnSetStream(handle, stream));

    tensors[0] = make_tensor_typed(&resources, uid_score, score_dimensions,
                                   score_strides, 4, false, float_type,
                                   alignment_float);
    tensors[1] = make_tensor_typed(&resources, uid_index_row, score_dimensions,
                                   index_row_strides, 4, false, int_type,
                                   alignment_int);
    tensors[2] = make_tensor_typed(&resources, uid_index_column, score_dimensions,
                                   index_column_strides, 4, false, int_type,
                                   alignment_int);
    tensors[3] = make_tensor_typed(&resources, uid_compare_left, compare_dimensions,
                                   compare_strides, 4, false, int_type,
                                   alignment_int);
    tensors[4] = make_tensor_typed(&resources, uid_compare_right, compare_dimensions,
                                   compare_strides, 4, false, int_type,
                                   alignment_int);
    tensors[5] = make_tensor_typed(&resources, uid_compare_mask, compare_dimensions,
                                   compare_strides, 4, false, bool_type,
                                   alignment_byte);
    tensors[6] = make_by_value_float_scalar(&resources, kUidSelectFill);
    tensors[7] = make_tensor_typed(&resources, uid_select_mask, compare_dimensions,
                                   strided_mask_strides, 4, false, bool_type,
                                   alignment_byte);
    tensors[8] = make_tensor_typed(&resources, uid_select_output, score_dimensions,
                                   select_output_strides, 4, false, float_type,
                                   alignment_float);
    for (size_t index = 0; index < sizeof(tensors) / sizeof(tensors[0]); ++index) {
        if (!tensors[index]) {
            fprintf(stderr, "could not create a pointwise acceptance tensor\n");
            goto cleanup;
        }
    }

    pointwise[0] = make_pointwise_axis(&resources, CUDNN_POINTWISE_GEN_INDEX,
                                       int_type, 2);
    pointwise[1] = make_pointwise_axis(&resources, CUDNN_POINTWISE_GEN_INDEX,
                                       int_type, 3);
    pointwise[2] = make_pointwise_compute(&resources, CUDNN_POINTWISE_CMP_GE,
                                          bool_type);
    pointwise[3] = make_pointwise(&resources, CUDNN_POINTWISE_BINARY_SELECT);
    for (size_t index = 0; index < sizeof(pointwise) / sizeof(pointwise[0]); ++index) {
        if (!pointwise[index]) {
            fprintf(stderr, "could not create a pointwise acceptance mode\n");
            goto cleanup;
        }
    }
    operations[0] = make_pointwise_operation(&resources, pointwise[0],
                                             tensors[0], NULL, tensors[1]);
    operations[1] = make_pointwise_operation(&resources, pointwise[1],
                                             tensors[0], NULL, tensors[2]);
    operations[2] = make_pointwise_operation(&resources, pointwise[2],
                                             tensors[3], tensors[4], tensors[5]);
    operations[3] = make_pointwise_select_operation(
        &resources, pointwise[3], tensors[0], tensors[6], tensors[7], tensors[8]);
    for (size_t index = 0; index < sizeof(operations) / sizeof(operations[0]); ++index) {
        if (!operations[index]) {
            fprintf(stderr, "could not create a pointwise acceptance operation\n");
            goto cleanup;
        }
    }

    CHECK_CUDNN(create_descriptor(&resources,
                                  CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR,
                                  &graph));
    CHECK_CUDNN(cudnnBackendSetAttribute(
        graph, CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR,
        (int64_t)(sizeof(operations) / sizeof(operations[0])), operations));
    CHECK_CUDNN(cudnnBackendSetAttribute(
        graph, CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, 1, &handle));
    CHECK_CUDNN(cudnnBackendFinalize(graph));

    CHECK_CUDA(cudaMalloc(&device_score, sizeof(host_score)));
    CHECK_CUDA(cudaMemcpy(device_score, host_score, sizeof(host_score),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&device_index_row, sizeof(host_index_row)));
    CHECK_CUDA(cudaMemcpy(device_index_row, host_index_row,
                          sizeof(host_index_row), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&device_index_column, sizeof(host_index_column)));
    CHECK_CUDA(cudaMemcpy(device_index_column, host_index_column,
                          sizeof(host_index_column), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&device_compare_left, sizeof(host_compare_left)));
    CHECK_CUDA(cudaMemcpy(device_compare_left, host_compare_left,
                          sizeof(host_compare_left), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&device_compare_right, sizeof(host_compare_right)));
    CHECK_CUDA(cudaMemcpy(device_compare_right, host_compare_right,
                          sizeof(host_compare_right), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&device_compare_mask, sizeof(host_compare_mask)));
    CHECK_CUDA(cudaMemcpy(device_compare_mask, host_compare_mask,
                          sizeof(host_compare_mask), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&device_select_mask, sizeof(host_select_mask)));
    CHECK_CUDA(cudaMemcpy(device_select_mask, host_select_mask,
                          sizeof(host_select_mask), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&device_select_output, sizeof(host_select_output)));
    CHECK_CUDA(cudaMemcpy(device_select_output, host_select_output,
                          sizeof(host_select_output), cudaMemcpyHostToDevice));

    CHECK_CUDNN(create_engine_zero_plan(&resources, handle, graph, &plan,
                                        &workspace_size));
    if (workspace_size > 0)
        CHECK_CUDA(cudaMalloc(&workspace, workspace_size));

    {
        const int64_t uids[] = {
            kUidScore, kUidIndexRow, kUidIndexColumn, kUidCompareLeft,
            kUidCompareRight, kUidCompareMask, kUidSelectFill,
            kUidSelectMask, kUidSelectOutput};
        void *pointers[] = {
            device_score, (int32_t *)device_index_row + 1,
            (int32_t *)device_index_column + 1,
            (int32_t *)device_compare_left + 1,
            (int32_t *)device_compare_right + 1,
            (unsigned char *)device_compare_mask + 1, &host_fill,
            (unsigned char *)device_select_mask + 1,
            (float *)device_select_output + 1};
        CHECK_CUDNN(create_graph_variant_pack(
            &resources, uids, pointers,
            (int64_t)(sizeof(uids) / sizeof(uids[0])), workspace, &pack));
    }
    CHECK_CUDNN(cudnnBackendExecute(handle, plan, pack));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    CHECK_CUDA(cudaMemcpy(host_index_row, device_index_row,
                          sizeof(host_index_row), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(host_index_column, device_index_column,
                          sizeof(host_index_column), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(host_compare_mask, device_compare_mask,
                          sizeof(host_compare_mask), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(host_select_mask, device_select_mask,
                          sizeof(host_select_mask), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(host_select_output, device_select_output,
                          sizeof(host_select_output), cudaMemcpyDeviceToHost));

    if (host_index_row[0] != guard_int ||
        host_index_row[kIndexRowSpan + 1] != guard_int ||
        host_index_column[0] != guard_int ||
        host_index_column[kIndexColumnSpan + 1] != guard_int) {
        fprintf(stderr, "GEN_INDEX changed a pitched output guard\n");
        goto cleanup;
    }
    for (int row = 0; row < kRows; ++row) {
        for (int column = 0; column < kSequence; ++column) {
            const size_t row_offset = 1u + (size_t)row * 50u + (size_t)column * 2u;
            const size_t column_offset = 1u + (size_t)row * 30u + (size_t)column;
            if (host_index_row[row_offset] != row ||
                host_index_column[column_offset] != column) {
                fprintf(stderr,
                        "GEN_INDEX axis result mismatch at (%d,%d)\n",
                        row, column);
                goto cleanup;
            }
        }
    }
    for (size_t offset = 0; offset < kIndexRowSpan; ++offset) {
        bool logical = false;
        for (int row = 0; row < kRows && !logical; ++row)
            for (int column = 0; column < kSequence; ++column)
                if (offset == (size_t)row * 50u + (size_t)column * 2u) {
                    logical = true;
                    break;
                }
        if (!logical && host_index_row[offset + 1] != guard_int) {
            fprintf(stderr, "GEN_INDEX axis 2 changed output padding\n");
            goto cleanup;
        }
    }
    for (size_t offset = 0; offset < kIndexColumnSpan; ++offset) {
        bool logical = false;
        for (int row = 0; row < kRows && !logical; ++row)
            for (int column = 0; column < kSequence; ++column)
                if (offset == (size_t)row * 30u + (size_t)column) {
                    logical = true;
                    break;
                }
        if (!logical && host_index_column[offset + 1] != guard_int) {
            fprintf(stderr, "GEN_INDEX axis 3 changed output padding\n");
            goto cleanup;
        }
    }
    if (host_compare_mask[0] != guard_byte ||
        host_compare_mask[kMaskBytes + 1] != trailing_guard_byte ||
        memcmp(host_compare_mask + 1, expected_mask, sizeof(expected_mask)) != 0 ||
        (host_compare_mask[kMaskBytes] & 0xfeu) != 0) {
        fprintf(stderr,
                "INT32 CMP_GE packed BOOLEAN output mismatch or guard damage\n");
        goto cleanup;
    }
    if (host_select_mask[0] != guard_byte ||
        host_select_mask[kStridedMaskBytes + 1] != trailing_guard_byte) {
        fprintf(stderr, "BINARY_SELECT changed a packed mask guard\n");
        goto cleanup;
    }
    for (int row = 0; row < kRows; ++row) {
        for (int column = 0; column < kSequence; ++column) {
            const size_t output_offset = 1u + (size_t)row * 24u + (size_t)column;
            const size_t mask_bit = (size_t)column * 2u;
            const bool selected =
                ((host_select_mask[1 + mask_bit / 8] >> (mask_bit % 8)) & 1u) != 0;
            const float actual = host_select_output[output_offset];
            if (selected) {
                const float expected = host_score[(size_t)row * kSequence + column];
                if (actual != expected) {
                    fprintf(stderr, "BINARY_SELECT true branch mismatch at (%d,%d)\n",
                            row, column);
                    goto cleanup;
                }
            } else if (!isinf(actual) || !signbit(actual)) {
                fprintf(stderr, "BINARY_SELECT did not preserve negative infinity at (%d,%d)\n",
                        row, column);
                goto cleanup;
            }
        }
    }
    if (host_select_output[0] != output_sentinel ||
        host_select_output[kOutputSpan + 1] != output_sentinel) {
        fprintf(stderr, "BINARY_SELECT changed an output guard\n");
        goto cleanup;
    }
    for (size_t offset = 0; offset < kOutputSpan; ++offset) {
        bool logical = false;
        for (int row = 0; row < kRows && !logical; ++row)
            for (int column = 0; column < kSequence; ++column)
                if (offset == (size_t)row * 24u + (size_t)column) {
                    logical = true;
                    break;
                }
        if (!logical && host_select_output[offset + 1] != output_sentinel) {
            fprintf(stderr, "BINARY_SELECT changed pitched output padding\n");
            goto cleanup;
        }
    }

    printf("PASS cuDNN Backend GEN_INDEX axes 2/3 with pitched INT32 output, "
           "INT32 CMP_GE packed BOOLEAN, broadcast strided-mask BINARY_SELECT\n");
    passed = 1;

cleanup:
    if (workspace)
        (void)cudaFree(workspace);
    if (device_select_output)
        (void)cudaFree(device_select_output);
    if (device_select_mask)
        (void)cudaFree(device_select_mask);
    if (device_compare_mask)
        (void)cudaFree(device_compare_mask);
    if (device_compare_right)
        (void)cudaFree(device_compare_right);
    if (device_compare_left)
        (void)cudaFree(device_compare_left);
    if (device_index_column)
        (void)cudaFree(device_index_column);
    if (device_index_row)
        (void)cudaFree(device_index_row);
    if (device_score)
        (void)cudaFree(device_score);
    destroy_descriptors(&resources);
    if (handle)
        (void)cudnnDestroy(handle);
    if (stream)
        (void)cudaStreamDestroy(stream);
    return passed;
}

static uint32_t rng_mul_hi(uint32_t left, uint32_t right, uint32_t *low)
{
    const uint64_t product = (uint64_t)left * (uint64_t)right;
    *low = (uint32_t)product;
    return (uint32_t)(product >> 32);
}

static uint32_t rng_philox_word(uint64_t counter, uint64_t seed,
                                unsigned lane)
{
    uint32_t c0 = (uint32_t)counter;
    uint32_t c1 = (uint32_t)(counter >> 32);
    uint32_t c2 = 0;
    uint32_t c3 = 0;
    uint32_t key0 = (uint32_t)seed;
    uint32_t key1 = (uint32_t)(seed >> 32);
    for (unsigned round = 0; round < 10; ++round) {
        uint32_t lo0, lo1;
        const uint32_t hi0 = rng_mul_hi(UINT32_C(0xd2511f53), c0, &lo0);
        const uint32_t hi1 = rng_mul_hi(UINT32_C(0xcd9e8d57), c2, &lo1);
        const uint32_t n0 = hi1 ^ c1 ^ key0;
        const uint32_t n1 = lo1;
        const uint32_t n2 = hi0 ^ c3 ^ key1;
        const uint32_t n3 = lo0;
        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;
        key0 += UINT32_C(0x9e3779b9);
        key1 += UINT32_C(0xbb67ae85);
    }
    const uint32_t words[4] = {c0, c1, c2, c3};
    return words[lane & 3u];
}

static int compare_rng_output(const float *storage, const float *expected,
                              size_t span, size_t inner_stride,
                              float guard, float padding)
{
    if (storage[0] != guard || storage[span + 1] != guard) {
        fprintf(stderr, "cuDNN Backend RNG changed an output guard\n");
        return 0;
    }
    for (size_t offset = 0; offset < span; ++offset) {
        const size_t row = offset / inner_stride;
        const size_t column = offset % inner_stride;
        const bool logical = row < 3 && column < 9;
        const float want = logical ? expected[row * 9 + column] : padding;
        if (storage[offset + 1] != want) {
            fprintf(stderr,
                    "cuDNN Backend RNG mismatch at output offset %zu: expected %.1f, got %.1f\n",
                    offset, want, storage[offset + 1]);
            return 0;
        }
    }
    return 1;
}

static int run_backend_rng_bernoulli(bool immediate_seed)
{
    enum {
        kRows = 3,
        kColumns = 9,
        kRowStride = 16,
        kOutputSpan = (kRows - 1) * kRowStride + kColumns,
        kOutputStorage = kOutputSpan + 2
    };
    const int64_t scalar_dimensions[4] = {1, 1, 1, 1};
    const int64_t scalar_strides[4] = {16, 8, 4, 1};
    const int64_t output_dimensions[4] = {1, 1, kRows, kColumns};
    const int64_t output_strides[4] = {kRows * kRowStride, kRows * kRowStride,
                                       kRowStride, 1};
    const int64_t alignment = sizeof(int64_t);
    const int64_t float_alignment = sizeof(float);
    const int64_t seed_uid = 901;
    const int64_t offset_uid = 903;
    const int64_t output_uid = 905;
    const cudnnDataType_t int64_type = CUDNN_DATA_INT64;
    const cudnnDataType_t float_type = CUDNN_DATA_FLOAT;
    const cudnnRngDistribution_t distribution = CUDNN_RNG_DISTRIBUTION_BERNOULLI;
    const double keep_probability = 0.75;
    const int64_t seed = INT64_C(0x123456789abcdef0);
    const int64_t offset_values[] = {13, 37};
    const uint32_t threshold = UINT32_C(0x40000000);
    const float guard = -501.25f;
    const float padding = 631.5f;

    GraphResources resources = {0};
    cudnnHandle_t handle = NULL;
    cudaStream_t stream = NULL;
    cudnnBackendDescriptor_t seed_tensor = NULL, offset_tensor = NULL;
    cudnnBackendDescriptor_t output_tensor = NULL, rng_descriptor = NULL;
    cudnnBackendDescriptor_t rng_operation = NULL, graph = NULL, plan = NULL;
    cudnnBackendDescriptor_t pack = NULL;
    cudaGraph_t captured = NULL;
    cudaGraphExec_t executable = NULL;
    void *workspace = NULL;
    void *device_seed = NULL, *device_offset = NULL, *device_output = NULL;
    size_t workspace_size = 0;
    bool capture_active = false;
    float actual[kOutputStorage];
    float first_replay[kOutputStorage];
    float repeated[kOutputStorage];
    float expected[kRows * kColumns];
    unsigned char masks[2][kRows * kColumns];
    int passed = 0;

    for (size_t pass = 0; pass < 2; ++pass) {
        size_t logical = 0;
        for (size_t row = 0; row < kRows; ++row) {
            for (size_t column = 0; column < kColumns; ++column) {
                const uint64_t draw = (uint64_t)offset_values[pass] + logical;
                const uint32_t value = rng_philox_word(draw >> 2, (uint64_t)seed,
                                                       (unsigned)(draw & 3u));
                masks[pass][logical] = value >= threshold;
                ++logical;
            }
        }
    }
    if (memcmp(masks[0], masks[1], sizeof(masks[0])) == 0) {
        fprintf(stderr, "CPU Philox reference offsets unexpectedly produced identical masks\n");
        goto cleanup;
    }

    CHECK_CUDNN(cudnnCreate(&handle));
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK_CUDNN(cudnnSetStream(handle, stream));
    if (!immediate_seed)
        seed_tensor = make_tensor_typed(&resources, seed_uid, scalar_dimensions,
                                        scalar_strides, 4, false, int64_type, alignment);
    offset_tensor = make_tensor_typed(&resources, offset_uid, scalar_dimensions,
                                      scalar_strides, 1, false, int64_type, alignment);
    output_tensor = make_tensor_typed(&resources, output_uid, output_dimensions,
                                      output_strides, 4, false, float_type,
                                      float_alignment);
    if ((!immediate_seed && !seed_tensor) || !offset_tensor || !output_tensor) {
        fprintf(stderr, "could not create cuDNN Backend RNG tensors\n");
        goto cleanup;
    }

    CHECK_CUDNN(create_descriptor(&resources, CUDNN_BACKEND_RNG_DESCRIPTOR,
                                  &rng_descriptor));
    double inactive_parameter = -1.0;
    SET_ATTRIBUTE(rng_descriptor, CUDNN_ATTR_RNG_DISTRIBUTION,
                  CUDNN_TYPE_RNG_DISTRIBUTION, 1, &distribution);
    const cudnnBackendAttributeName_t distribution_attributes[] = {
        CUDNN_ATTR_RNG_NORMAL_DIST_MEAN,
        CUDNN_ATTR_RNG_NORMAL_DIST_STANDARD_DEVIATION,
        CUDNN_ATTR_RNG_UNIFORM_DIST_MAXIMUM,
        CUDNN_ATTR_RNG_UNIFORM_DIST_MINIMUM,
        CUDNN_ATTR_RNG_BERNOULLI_DIST_PROBABILITY};
    const double distribution_values[] = {
        inactive_parameter, inactive_parameter, inactive_parameter,
        inactive_parameter, keep_probability};
    for (size_t index = 0; index < sizeof(distribution_attributes) /
                                      sizeof(distribution_attributes[0]); ++index)
        SET_ATTRIBUTE(rng_descriptor, distribution_attributes[index],
                      CUDNN_TYPE_DOUBLE, 1, &distribution_values[index]);
    FINALIZE(rng_descriptor);

    CHECK_CUDNN(create_descriptor(&resources, CUDNN_BACKEND_OPERATION_RNG_DESCRIPTOR,
                                  &rng_operation));
    SET_ATTRIBUTE(rng_operation, CUDNN_ATTR_OPERATION_RNG_YDESC,
                  CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &output_tensor);
    SET_ATTRIBUTE(rng_operation, CUDNN_ATTR_OPERATION_RNG_DESC,
                  CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &rng_descriptor);
    SET_ATTRIBUTE(rng_operation, CUDNN_ATTR_OPERATION_RNG_OFFSET_DESC,
                  CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &offset_tensor);
    if (immediate_seed) {
        SET_ATTRIBUTE(rng_operation, CUDNN_ATTR_OPERATION_RNG_SEED,
                      CUDNN_TYPE_INT64, 1, &seed);
    } else {
        SET_ATTRIBUTE(rng_operation, CUDNN_ATTR_OPERATION_RNG_SEED,
                      CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &seed_tensor);
    }
    FINALIZE(rng_operation);

    CHECK_CUDNN(create_descriptor(&resources, CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR,
                                  &graph));
    SET_ATTRIBUTE(graph, CUDNN_ATTR_OPERATIONGRAPH_OPS,
                  CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &rng_operation);
    SET_ATTRIBUTE(graph, CUDNN_ATTR_OPERATIONGRAPH_HANDLE,
                  CUDNN_TYPE_HANDLE, 1, &handle);
    FINALIZE(graph);
    CHECK_CUDNN(create_engine_zero_plan(&resources, handle, graph, &plan,
                                        &workspace_size));
    if (workspace_size && cudaMalloc(&workspace, workspace_size) != cudaSuccess)
        goto cleanup;

    if (!immediate_seed) {
        CHECK_CUDA(cudaMalloc(&device_seed, sizeof(seed)));
        CHECK_CUDA(cudaMemcpy(device_seed, &seed, sizeof(seed), cudaMemcpyHostToDevice));
    }
    CHECK_CUDA(cudaMalloc(&device_offset, sizeof(offset_values[0])));
    CHECK_CUDA(cudaMalloc(&device_output, sizeof(actual)));
    CHECK_CUDA(cudaMemcpy(device_offset, &offset_values[0], sizeof(offset_values[0]),
                          cudaMemcpyHostToDevice));
    for (size_t index = 0; index < kOutputStorage; ++index)
        actual[index] = index == 0 || index == kOutputStorage - 1 ? guard : padding;
    CHECK_CUDA(cudaMemcpy(device_output, actual, sizeof(actual), cudaMemcpyHostToDevice));
    const int64_t uids[3] = {seed_uid, offset_uid, output_uid};
    void *pointers[3] = {device_seed, device_offset,
                         (float *)device_output + 1};
    const size_t first_binding = immediate_seed ? 1 : 0;
    CHECK_CUDNN(create_graph_variant_pack(&resources, uids + first_binding,
                                          pointers + first_binding, 3 - first_binding,
                                          workspace, &pack));

    /* Prepare and allocate driver state before beginning CUDA graph capture. */
    CHECK_CUDNN(cudnnBackendExecute(handle, plan, pack));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaMemcpy((float *)device_output + 1, actual + 1,
                          kOutputSpan * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    capture_active = true;
    CHECK_CUDNN(cudnnBackendExecute(handle, plan, pack));
    CHECK_CUDA(cudaStreamEndCapture(stream, &captured));
    capture_active = false;
    CHECK_CUDA(cudaGraphInstantiateWithFlags(&executable, captured, 0));

    CHECK_CUDA(cudaGraphLaunch(executable, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaMemcpy(actual, device_output, sizeof(actual), cudaMemcpyDeviceToHost));
    for (size_t index = 0; index < kRows * kColumns; ++index)
        expected[index] = masks[0][index] ? 1.0f : 0.0f;
    if (!compare_rng_output(actual, expected, kOutputSpan, kRowStride,
                            guard, padding))
        goto cleanup;
    memcpy(first_replay, actual, sizeof(actual));

    CHECK_CUDA(cudaGraphLaunch(executable, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaMemcpy(repeated, device_output, sizeof(repeated),
                          cudaMemcpyDeviceToHost));
    if (memcmp(first_replay, repeated, sizeof(first_replay)) != 0) {
        fprintf(stderr, "cuDNN Backend RNG graph replay was not deterministic\n");
        goto cleanup;
    }

    CHECK_CUDA(cudaMemcpyAsync(device_offset, &offset_values[1],
                              sizeof(offset_values[1]), cudaMemcpyHostToDevice,
                              stream));
    CHECK_CUDA(cudaGraphLaunch(executable, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaMemcpy(actual, device_output, sizeof(actual), cudaMemcpyDeviceToHost));
    for (size_t index = 0; index < kRows * kColumns; ++index)
        expected[index] = masks[1][index] ? 1.0f : 0.0f;
    if (!compare_rng_output(actual, expected, kOutputSpan, kRowStride,
                            guard, padding))
        goto cleanup;
    printf("PASS cuDNN Backend Bernoulli RNG INT64 %s seed, device offset, Philox reference, pitched FP32 output and graph replay\n",
           immediate_seed ? "immediate" : "device");
    passed = 1;

cleanup:
    if (!passed)
        fprintf(stderr, "cuDNN Backend Bernoulli RNG fixture failed\n");
    if (capture_active && stream) {
        cudaGraph_t incomplete = NULL;
        if (cudaStreamEndCapture(stream, &incomplete) == cudaSuccess && incomplete)
            (void)cudaGraphDestroy(incomplete);
    }
    if (executable)
        (void)cudaGraphExecDestroy(executable);
    if (captured)
        (void)cudaGraphDestroy(captured);
    if (device_output)
        (void)cudaFree(device_output);
    if (device_offset)
        (void)cudaFree(device_offset);
    if (device_seed)
        (void)cudaFree(device_seed);
    if (workspace)
        (void)cudaFree(workspace);
    destroy_descriptors(&resources);
    if (handle)
        (void)cudnnDestroy(handle);
    if (stream)
        (void)cudaStreamDestroy(stream);
    return passed;
}

enum {
    kSoftmaxRows = 4,
    kSoftmaxColumns = 5,
    kSoftmaxGuard = 4,
    kSoftmaxInputSpan = 37,
    kSoftmaxOutputSpan = 41,
    kSoftmaxStatsSpan = 10,
    kSoftmaxMaxSpan = 11,
    kSoftmaxSumSpan = 13,
    kSoftmaxSinkSpan = 4
};

typedef enum SoftmaxSinkMode {
    kSoftmaxSinkAbsent,
    kSoftmaxSinkFinite,
    kSoftmaxSinkNegativeInfinity
} SoftmaxSinkMode;

static size_t softmax_row_offset(size_t row, size_t column,
                                const int64_t strides[4])
{
    return (row / 2) * (size_t)strides[1] +
           (row % 2) * (size_t)strides[2] + column * (size_t)strides[3];
}

static int compare_softmax_storage(const float *actual, const float *expected,
                                   size_t count, const char *label)
{
    for (size_t index = 0; index < count; ++index) {
        if (actual[index] == expected[index])
            continue;
        if (!isfinite(actual[index]) || !isfinite(expected[index]) ||
            fabsf(actual[index] - expected[index]) > 2.0e-5f) {
            fprintf(stderr, "%s mismatch at %zu: expected %.9g, got %.9g\n",
                    label, index, expected[index], actual[index]);
            return 0;
        }
    }
    return 1;
}

static cudnnBackendDescriptor_t make_softmax_operation(
    GraphResources *resources, cudnnBackendDescriptor_t x,
    cudnnBackendDescriptor_t y, cudnnBackendDescriptor_t stats,
    cudnnBackendDescriptor_t max, cudnnBackendDescriptor_t sum_exp,
    bool stats_log2, cudnnBackendDescriptor_t sink)
{
    cudnnBackendDescriptor_t operation = NULL;
    if (create_descriptor(resources, CUDNN_BACKEND_OPERATION_SOFTMAX_DESCRIPTOR,
                          &operation) != CUDNN_STATUS_SUCCESS)
        return NULL;
    if (cudnnBackendSetAttribute(operation, CUDNN_ATTR_OPERATION_SOFTMAX_XDESC,
                                 CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &x) !=
            CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(operation, CUDNN_ATTR_OPERATION_SOFTMAX_YDESC,
                                 CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &y) !=
            CUDNN_STATUS_SUCCESS ||
        (stats && cudnnBackendSetAttribute(
            operation, CUDNN_ATTR_OPERATION_SOFTMAX_STATS_DESC,
            CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &stats) != CUDNN_STATUS_SUCCESS) ||
        (max && cudnnBackendSetAttribute(
            operation, CUDNN_ATTR_OPERATION_SOFTMAX_MAX_DESC,
            CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &max) != CUDNN_STATUS_SUCCESS) ||
        (sum_exp && cudnnBackendSetAttribute(
            operation, CUDNN_ATTR_OPERATION_SOFTMAX_SUM_EXP_DESC,
            CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &sum_exp) != CUDNN_STATUS_SUCCESS) ||
        (stats && cudnnBackendSetAttribute(
            operation, CUDNN_ATTR_OPERATION_SOFTMAX_STATS_LOG2,
            CUDNN_TYPE_BOOLEAN, 1, &stats_log2) != CUDNN_STATUS_SUCCESS) ||
        (sink && cudnnBackendSetAttribute(
            operation, CUDNN_ATTR_OPERATION_SOFTMAX_SINK_DESC,
            CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &sink) != CUDNN_STATUS_SUCCESS) ||
        cudnnBackendFinalize(operation) != CUDNN_STATUS_SUCCESS)
        return NULL;
    return operation;
}

static int run_backend_softmax(bool has_stats, bool has_max, bool has_sum,
                               bool stats_log2, bool graph_replay,
                               SoftmaxSinkMode sink_mode)
{
    static const int64_t input_dimensions[4] = {1, 2, 2, 5};
    static const int64_t input_strides[4] = {48, 24, 8, 1};
    static const int64_t output_strides[4] = {54, 27, 9, 1};
    static const int64_t row_dimensions[4] = {1, 2, 2, 1};
    static const int64_t sink_dimensions[4] = {1, 2, 1, 1};
    static const int64_t sink_strides[4] = {4, 2, 2, 1};
    static const int64_t stats_strides[4] = {12, 6, 3, 1};
    static const int64_t max_strides[4] = {14, 7, 3, 1};
    static const int64_t sum_strides[4] = {16, 8, 4, 1};
    static const float values[kSoftmaxRows][kSoftmaxColumns] = {
        {0.0f, 1.0f, 2.0f, -1.0f, 3.0f},
        {1.0f, 2.0f, 4.0f, 0.0f, -3.0f},
        {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY},
        {-2.0f, -1.0f, 0.0f, 1.0f, 2.0f}
    };
    const float guard = -913.25f;
    const float sentinel = -771.5f;
    const size_t input_count = kSoftmaxGuard + kSoftmaxInputSpan + kSoftmaxGuard;
    const size_t output_count = kSoftmaxGuard + kSoftmaxOutputSpan + kSoftmaxGuard;
    const size_t stats_count = kSoftmaxGuard + kSoftmaxStatsSpan + kSoftmaxGuard;
    const size_t max_count = kSoftmaxGuard + kSoftmaxMaxSpan + kSoftmaxGuard;
    const size_t sum_count = kSoftmaxGuard + kSoftmaxSumSpan + kSoftmaxGuard;
    const size_t sink_count = kSoftmaxGuard + kSoftmaxSinkSpan + kSoftmaxGuard;
    const int64_t uid_input = 9511, uid_output = 9517;
    const int64_t uid_stats = 9521, uid_max = 9527, uid_sum = 9533;
    const int64_t uid_sink = 9539;
    GraphResources resources = {0};
    cudnnHandle_t handle = NULL;
    cudaStream_t stream = NULL;
    cudnnBackendDescriptor_t x = NULL, y = NULL, stats = NULL, max = NULL;
    cudnnBackendDescriptor_t sum_exp = NULL, sink = NULL, operation = NULL;
    cudnnBackendDescriptor_t graph = NULL, plan = NULL, pack = NULL;
    cudaGraph_t captured = NULL;
    cudaGraphExec_t executable = NULL;
    void *device_input = NULL, *device_output = NULL, *device_stats = NULL;
    void *device_max = NULL, *device_sum = NULL, *workspace = NULL;
    void *device_sink = NULL;
    size_t workspace_size = 0;
    bool capture_active = false;
    int passed = 0;
    float input[kSoftmaxGuard + kSoftmaxInputSpan + kSoftmaxGuard];
    float expected_input[kSoftmaxGuard + kSoftmaxInputSpan + kSoftmaxGuard];
    float output[kSoftmaxGuard + kSoftmaxOutputSpan + kSoftmaxGuard];
    float expected_output[kSoftmaxGuard + kSoftmaxOutputSpan + kSoftmaxGuard];
    float stats_output[kSoftmaxGuard + kSoftmaxStatsSpan + kSoftmaxGuard];
    float expected_stats[kSoftmaxGuard + kSoftmaxStatsSpan + kSoftmaxGuard];
    float max_output[kSoftmaxGuard + kSoftmaxMaxSpan + kSoftmaxGuard];
    float expected_max[kSoftmaxGuard + kSoftmaxMaxSpan + kSoftmaxGuard];
    float sum_output[kSoftmaxGuard + kSoftmaxSumSpan + kSoftmaxGuard];
    float expected_sum[kSoftmaxGuard + kSoftmaxSumSpan + kSoftmaxGuard];
    float sink_storage[kSoftmaxGuard + kSoftmaxSinkSpan + kSoftmaxGuard];
    float expected_sink[kSoftmaxGuard + kSoftmaxSinkSpan + kSoftmaxGuard];
    float actual_sink[kSoftmaxGuard + kSoftmaxSinkSpan + kSoftmaxGuard];
    int64_t optional_uids[3];
    void *optional_devices[3];
    size_t optional_count = 0;

    for (size_t index = 0; index < input_count; ++index)
        input[index] = guard;
    for (size_t index = 0; index < input_count; ++index)
        expected_input[index] = guard;
    for (size_t index = 0; index < output_count; ++index)
        output[index] = expected_output[index] = sentinel;
    for (size_t index = 0; index < stats_count; ++index)
        stats_output[index] = expected_stats[index] = sentinel;
    for (size_t index = 0; index < max_count; ++index)
        max_output[index] = expected_max[index] = sentinel;
    for (size_t index = 0; index < sum_count; ++index)
        sum_output[index] = expected_sum[index] = sentinel;
    for (size_t index = 0; index < sink_count; ++index)
        sink_storage[index] = expected_sink[index] = sentinel;
    if (sink_mode == kSoftmaxSinkFinite) {
        sink_storage[kSoftmaxGuard] = 1.75f;
        sink_storage[kSoftmaxGuard + 2] = -0.25f;
    } else if (sink_mode == kSoftmaxSinkNegativeInfinity) {
        sink_storage[kSoftmaxGuard] = -INFINITY;
        sink_storage[kSoftmaxGuard + 2] = -INFINITY;
    }
    memcpy(expected_sink, sink_storage, sizeof(sink_storage));
    for (size_t row = 0; row < kSoftmaxRows; ++row)
        for (size_t column = 0; column < kSoftmaxColumns; ++column)
            input[kSoftmaxGuard + softmax_row_offset(row, column, input_strides)] =
                values[row][column];
    memcpy(expected_input, input, sizeof(input));

    CHECK_CUDNN(cudnnCreate(&handle));
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK_CUDNN(cudnnSetStream(handle, stream));
    x = make_tensor_ranked(&resources, uid_input, input_dimensions,
                           input_strides, 4, false);
    y = make_tensor_ranked(&resources, uid_output, input_dimensions,
                           output_strides, 4, false);
    if (has_stats)
        stats = make_tensor_ranked(&resources, uid_stats, row_dimensions,
                                   stats_strides, 4, false);
    if (has_max)
        max = make_tensor_ranked(&resources, uid_max, row_dimensions,
                                 max_strides, 4, false);
    if (has_sum)
        sum_exp = make_tensor_ranked(&resources, uid_sum, row_dimensions,
                                     sum_strides, 4, false);
    if (sink_mode != kSoftmaxSinkAbsent)
        sink = make_tensor_ranked(&resources, uid_sink, sink_dimensions,
                                  sink_strides, 4, false);
    if (!x || !y || (has_stats && !stats) || (has_max && !max) ||
        (has_sum && !sum_exp) || (sink_mode != kSoftmaxSinkAbsent && !sink)) {
        fprintf(stderr, "could not create standalone SOFTMAX tensors\n");
        goto cleanup;
    }
    operation = make_softmax_operation(&resources, x, y, stats, max, sum_exp,
                                       stats_log2, sink);
    if (!operation) {
        fprintf(stderr, "could not create standalone SOFTMAX operation\n");
        goto cleanup;
    }
    CHECK_CUDNN(create_descriptor(&resources,
                                  CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR,
                                  &graph));
    SET_ATTRIBUTE(graph, CUDNN_ATTR_OPERATIONGRAPH_OPS,
                  CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &operation);
    SET_ATTRIBUTE(graph, CUDNN_ATTR_OPERATIONGRAPH_HANDLE,
                  CUDNN_TYPE_HANDLE, 1, &handle);
    FINALIZE(graph);
    CHECK_CUDNN(create_engine_zero_plan(&resources, handle, graph, &plan,
                                        &workspace_size));

    CHECK_CUDA(cudaMalloc(&device_input, sizeof(input)));
    CHECK_CUDA(cudaMalloc(&device_output, sizeof(output)));
    CHECK_CUDA(cudaMemcpy(device_input, input, sizeof(input), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(device_output, output, sizeof(output), cudaMemcpyHostToDevice));
    if (sink) {
        CHECK_CUDA(cudaMalloc(&device_sink, sizeof(sink_storage)));
        CHECK_CUDA(cudaMemcpy(device_sink, sink_storage, sizeof(sink_storage),
                              cudaMemcpyHostToDevice));
    }
    if (has_stats) {
        CHECK_CUDA(cudaMalloc(&device_stats, sizeof(stats_output)));
        CHECK_CUDA(cudaMemcpy(device_stats, stats_output, sizeof(stats_output),
                              cudaMemcpyHostToDevice));
        optional_uids[optional_count] = uid_stats;
        optional_devices[optional_count++] = device_stats;
    }
    if (has_max) {
        CHECK_CUDA(cudaMalloc(&device_max, sizeof(max_output)));
        CHECK_CUDA(cudaMemcpy(device_max, max_output, sizeof(max_output),
                              cudaMemcpyHostToDevice));
        optional_uids[optional_count] = uid_max;
        optional_devices[optional_count++] = device_max;
    }
    if (has_sum) {
        CHECK_CUDA(cudaMalloc(&device_sum, sizeof(sum_output)));
        CHECK_CUDA(cudaMemcpy(device_sum, sum_output, sizeof(sum_output),
                              cudaMemcpyHostToDevice));
        optional_uids[optional_count] = uid_sum;
        optional_devices[optional_count++] = device_sum;
    }
    {
        const int64_t input_uid[] = {uid_input, uid_output};
        void *input_devices[] = {
            (float *)device_input + kSoftmaxGuard,
            (float *)device_output + kSoftmaxGuard
        };
        int64_t uids[6] = {input_uid[0], input_uid[1]};
        void *devices[6] = {input_devices[0], input_devices[1]};
        size_t binding_count = 2;
        if (sink) {
            uids[binding_count] = uid_sink;
            devices[binding_count++] = (float *)device_sink + kSoftmaxGuard;
        }
        for (size_t index = 0; index < optional_count; ++index) {
            uids[binding_count + index] = optional_uids[index];
            devices[binding_count + index] =
                (float *)optional_devices[index] + kSoftmaxGuard;
        }
        if (workspace_size)
            CHECK_CUDA(cudaMalloc(&workspace, workspace_size));
        CHECK_CUDNN(create_graph_variant_pack(
            &resources, uids, devices, (int64_t)(binding_count + optional_count),
            workspace, &pack));
    }

    /* Warm the plan, then verify the captured graph and a repeated replay. */
    CHECK_CUDNN(cudnnBackendExecute(handle, plan, pack));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    if (graph_replay) {
        CHECK_CUDA(cudaMemcpy(device_output, output, sizeof(output), cudaMemcpyHostToDevice));
        if (has_stats)
            CHECK_CUDA(cudaMemcpy(device_stats, stats_output, sizeof(stats_output), cudaMemcpyHostToDevice));
        if (has_max)
            CHECK_CUDA(cudaMemcpy(device_max, max_output, sizeof(max_output), cudaMemcpyHostToDevice));
        if (has_sum)
            CHECK_CUDA(cudaMemcpy(device_sum, sum_output, sizeof(sum_output), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        capture_active = true;
        CHECK_CUDNN(cudnnBackendExecute(handle, plan, pack));
        CHECK_CUDA(cudaStreamEndCapture(stream, &captured));
        capture_active = false;
        CHECK_CUDA(cudaGraphInstantiateWithFlags(&executable, captured, 0));
        CHECK_CUDA(cudaGraphLaunch(executable, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        if (sink_mode == kSoftmaxSinkFinite) {
            /* Reuse the captured binding while changing its device contents. */
            sink_storage[kSoftmaxGuard] = 3.25f;
            sink_storage[kSoftmaxGuard + 2] = -1.5f;
            memcpy(expected_sink, sink_storage, sizeof(sink_storage));
            CHECK_CUDA(cudaMemcpyAsync(device_sink, sink_storage,
                                      sizeof(sink_storage), cudaMemcpyHostToDevice,
                                      stream));
            for (size_t index = 0; index < output_count; ++index)
                output[index] = sentinel;
            CHECK_CUDA(cudaMemcpyAsync(device_output, output, sizeof(output),
                                      cudaMemcpyHostToDevice, stream));
            if (has_stats) {
                for (size_t index = 0; index < stats_count; ++index)
                    stats_output[index] = sentinel;
                CHECK_CUDA(cudaMemcpyAsync(device_stats, stats_output,
                                          sizeof(stats_output), cudaMemcpyHostToDevice,
                                          stream));
            }
            if (has_max) {
                for (size_t index = 0; index < max_count; ++index)
                    max_output[index] = sentinel;
                CHECK_CUDA(cudaMemcpyAsync(device_max, max_output,
                                          sizeof(max_output), cudaMemcpyHostToDevice,
                                          stream));
            }
            if (has_sum) {
                for (size_t index = 0; index < sum_count; ++index)
                    sum_output[index] = sentinel;
                CHECK_CUDA(cudaMemcpyAsync(device_sum, sum_output,
                                          sizeof(sum_output), cudaMemcpyHostToDevice,
                                          stream));
            }
            CHECK_CUDA(cudaGraphLaunch(executable, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
        } else {
            CHECK_CUDA(cudaGraphLaunch(executable, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
        }
    }

    /* Build an independent CPU reference, including the current sink logits. */
    for (size_t row = 0; row < kSoftmaxRows; ++row) {
        float row_max = values[row][0];
        bool all_negative_infinity = isinf(row_max) && row_max < 0.0f;
        for (size_t column = 1; column < kSoftmaxColumns; ++column) {
            if (values[row][column] > row_max)
                row_max = values[row][column];
            if (!(isinf(values[row][column]) && values[row][column] < 0.0f))
                all_negative_infinity = false;
        }
        const size_t head = row / 2;
        const float sink_logit = sink_mode == kSoftmaxSinkAbsent ? -INFINITY :
            sink_storage[kSoftmaxGuard + head * 2];
        if (sink_logit > row_max)
            row_max = sink_logit;
        if (!(isinf(sink_logit) && sink_logit < 0.0f))
            all_negative_infinity = false;
        double exp_sum = 0.0;
        if (!all_negative_infinity) {
            for (size_t column = 0; column < kSoftmaxColumns; ++column)
                if (!(isinf(values[row][column]) && values[row][column] < 0.0f))
                    exp_sum += exp((double)values[row][column] - row_max);
            if (!(isinf(sink_logit) && sink_logit < 0.0f))
                exp_sum += exp((double)sink_logit - row_max);
        }
        for (size_t column = 0; column < kSoftmaxColumns; ++column) {
            const bool masked = isinf(values[row][column]) && values[row][column] < 0.0f;
            const double probability = all_negative_infinity || masked ? 0.0 :
                exp((double)values[row][column] - row_max) / exp_sum;
            expected_output[kSoftmaxGuard +
                softmax_row_offset(row, column, output_strides)] =
                (float)probability;
        }
        if (has_stats) {
            const double lse = all_negative_infinity ? -INFINITY :
                (double)row_max + log(exp_sum);
            const double result = stats_log2 ? lse * 1.4426950408889634074 : lse;
            expected_stats[kSoftmaxGuard +
                softmax_row_offset(row, 0, stats_strides)] = (float)result;
        }
        if (has_max)
            expected_max[kSoftmaxGuard +
                softmax_row_offset(row, 0, max_strides)] = row_max;
        if (has_sum)
            expected_sum[kSoftmaxGuard +
                softmax_row_offset(row, 0, sum_strides)] = (float)exp_sum;
    }
    CHECK_CUDA(cudaMemcpy(output, device_output, sizeof(output), cudaMemcpyDeviceToHost));
    if (has_stats)
        CHECK_CUDA(cudaMemcpy(stats_output, device_stats, sizeof(stats_output), cudaMemcpyDeviceToHost));
    if (has_max)
        CHECK_CUDA(cudaMemcpy(max_output, device_max, sizeof(max_output), cudaMemcpyDeviceToHost));
    if (has_sum)
        CHECK_CUDA(cudaMemcpy(sum_output, device_sum, sizeof(sum_output), cudaMemcpyDeviceToHost));
    if (sink) {
        CHECK_CUDA(cudaMemcpy(actual_sink, device_sink, sizeof(actual_sink),
                              cudaMemcpyDeviceToHost));
    }
    if (cudaMemcpy(input, device_input, sizeof(input), cudaMemcpyDeviceToHost) != cudaSuccess ||
        memcmp(input, expected_input, sizeof(input)) != 0 ||
        (sink && memcmp(actual_sink, expected_sink, sizeof(actual_sink)) != 0) ||
        !compare_softmax_storage(output, expected_output, output_count, "SOFTMAX Y") ||
        (has_stats && !compare_softmax_storage(stats_output, expected_stats,
                                                stats_count, "SOFTMAX stats")) ||
        (has_max && !compare_softmax_storage(max_output, expected_max,
                                              max_count, "SOFTMAX max")) ||
        (has_sum && !compare_softmax_storage(sum_output, expected_sum,
                                              sum_count, "SOFTMAX sum-exp")))
        goto cleanup;

    printf("PASS cuDNN Backend standalone SOFTMAX rank-4 pitched X/Y%s, %s%s%s%s%s\n",
           sink_mode == kSoftmaxSinkAbsent ? "" : "+pitched sink",
           stats_log2 ? "log2" : "natural-log", has_stats ? "+stats" : "",
           has_max ? "+max" : "", has_sum ? "+sum-exp" : "",
           graph_replay ? ", CUDA graph replay" : "");
    passed = 1;
cleanup:
    if (!passed)
        fprintf(stderr, "cuDNN Backend standalone SOFTMAX fixture failed\n");
    if (capture_active && stream) {
        cudaGraph_t incomplete = NULL;
        if (cudaStreamEndCapture(stream, &incomplete) == cudaSuccess && incomplete)
            (void)cudaGraphDestroy(incomplete);
    }
    if (executable)
        (void)cudaGraphExecDestroy(executable);
    if (captured)
        (void)cudaGraphDestroy(captured);
    if (device_sum)
        (void)cudaFree(device_sum);
    if (device_max)
        (void)cudaFree(device_max);
    if (device_stats)
        (void)cudaFree(device_stats);
    if (device_sink)
        (void)cudaFree(device_sink);
    if (device_output)
        (void)cudaFree(device_output);
    if (device_input)
        (void)cudaFree(device_input);
    if (workspace)
        (void)cudaFree(workspace);
    destroy_descriptors(&resources);
    if (handle)
        (void)cudnnDestroy(handle);
    if (stream)
        (void)cudaStreamDestroy(stream);
    return passed;
}

static int run_backend_pointwise_nan_control(void)
{
    const int64_t dimensions[4] = {1, 1, 1, 2};
    const int64_t strides[4] = {2, 2, 2, 1};
    const int64_t uid_left = 9611, uid_right = 9613;
    const int64_t uid_sub = 9617, uid_div = 9619;
    GraphResources resources = {0};
    cudnnHandle_t handle = NULL;
    cudaStream_t stream = NULL;
    cudnnBackendDescriptor_t left = NULL, right = NULL, sub_output = NULL;
    cudnnBackendDescriptor_t div_output = NULL, sub = NULL, div = NULL;
    cudnnBackendDescriptor_t sub_operation = NULL, div_operation = NULL;
    cudnnBackendDescriptor_t graph = NULL, plan = NULL, pack = NULL;
    void *device_left = NULL, *device_right = NULL, *device_sub = NULL;
    void *device_div = NULL, *workspace = NULL;
    size_t workspace_size = 0;
    float left_host[4] = {-17.0f, -INFINITY, 0.0f, -19.0f};
    float right_host[4] = {-17.0f, -INFINITY, 0.0f, -19.0f};
    float sub_host[4] = {-23.0f, 777.0f, 777.0f, -29.0f};
    float div_host[4] = {-31.0f, 777.0f, 777.0f, -37.0f};
    int passed = 0;

    CHECK_CUDNN(cudnnCreate(&handle));
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK_CUDNN(cudnnSetStream(handle, stream));
    left = make_tensor_ranked(&resources, uid_left, dimensions, strides, 4, false);
    right = make_tensor_ranked(&resources, uid_right, dimensions, strides, 4, false);
    sub_output = make_tensor_ranked(&resources, uid_sub, dimensions, strides, 4, false);
    div_output = make_tensor_ranked(&resources, uid_div, dimensions, strides, 4, false);
    sub = make_pointwise(&resources, CUDNN_POINTWISE_SUB);
    div = make_pointwise(&resources, CUDNN_POINTWISE_DIV);
    if (!left || !right || !sub_output || !div_output || !sub || !div)
        goto cleanup;
    sub_operation = make_pointwise_operation(&resources, sub, left, right, sub_output);
    div_operation = make_pointwise_operation(&resources, div, left, right, div_output);
    if (!sub_operation || !div_operation)
        goto cleanup;
    CHECK_CUDNN(create_descriptor(&resources,
                                  CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR,
                                  &graph));
    {
        cudnnBackendDescriptor_t operations[2] = {sub_operation, div_operation};
        SET_ATTRIBUTE(graph, CUDNN_ATTR_OPERATIONGRAPH_OPS,
                      CUDNN_TYPE_BACKEND_DESCRIPTOR, 2, operations);
    }
    SET_ATTRIBUTE(graph, CUDNN_ATTR_OPERATIONGRAPH_HANDLE,
                  CUDNN_TYPE_HANDLE, 1, &handle);
    FINALIZE(graph);
    CHECK_CUDNN(create_engine_zero_plan(&resources, handle, graph, &plan,
                                        &workspace_size));
    CHECK_CUDA(cudaMalloc(&device_left, sizeof(left_host)));
    CHECK_CUDA(cudaMalloc(&device_right, sizeof(right_host)));
    CHECK_CUDA(cudaMalloc(&device_sub, sizeof(sub_host)));
    CHECK_CUDA(cudaMalloc(&device_div, sizeof(div_host)));
    CHECK_CUDA(cudaMemcpy(device_left, left_host, sizeof(left_host), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(device_right, right_host, sizeof(right_host), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(device_sub, sub_host, sizeof(sub_host), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(device_div, div_host, sizeof(div_host), cudaMemcpyHostToDevice));
    if (workspace_size)
        CHECK_CUDA(cudaMalloc(&workspace, workspace_size));
    {
        const int64_t uids[4] = {uid_left, uid_right, uid_sub, uid_div};
        void *pointers[4] = {
            (float *)device_left + 1, (float *)device_right + 1,
            (float *)device_sub + 1, (float *)device_div + 1
        };
        CHECK_CUDNN(create_graph_variant_pack(&resources, uids, pointers, 4,
                                              workspace, &pack));
    }
    CHECK_CUDNN(cudnnBackendExecute(handle, plan, pack));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaMemcpy(sub_host, device_sub, sizeof(sub_host), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(div_host, device_div, sizeof(div_host), cudaMemcpyDeviceToHost));
    if (sub_host[0] != -23.0f || !isnan(sub_host[1]) || sub_host[2] != 0.0f ||
        sub_host[3] != -29.0f || div_host[0] != -31.0f ||
        !isnan(div_host[1]) || !isnan(div_host[2]) || div_host[3] != -37.0f) {
        fprintf(stderr, "ordinary Backend SUB/DIV did not preserve IEEE NaNs or guards\n");
        goto cleanup;
    }
    puts("PASS cuDNN Backend ordinary SUB/DIV retain IEEE NaNs outside attention");
    passed = 1;
cleanup:
    if (!passed)
        fprintf(stderr, "cuDNN Backend pointwise NaN negative control failed\n");
    if (device_div)
        (void)cudaFree(device_div);
    if (device_sub)
        (void)cudaFree(device_sub);
    if (device_right)
        (void)cudaFree(device_right);
    if (device_left)
        (void)cudaFree(device_left);
    if (workspace)
        (void)cudaFree(workspace);
    destroy_descriptors(&resources);
    if (handle)
        (void)cudnnDestroy(handle);
    if (stream)
        (void)cudaStreamDestroy(stream);
    return passed;
}

int main(void)
{
    const cudnnDataType_t conv_types[] = {CUDNN_DATA_FLOAT, CUDNN_DATA_HALF, CUDNN_DATA_BFLOAT16};
    for (size_t i = 0; i < sizeof(conv_types) / sizeof(conv_types[0]); ++i)
        if (!test_typed_convolution(&convolution_2d, conv_types[i], false) ||
            !test_typed_convolution(&convolution_2d, conv_types[i], true) ||
            !test_typed_convolution(&convolution_3d, conv_types[i], false) ||
            !test_typed_convolution(&convolution_3d, conv_types[i], true) ||
            !test_convolution_bias_gradient(conv_types[i], false) ||
            !test_convolution_bias_gradient(conv_types[i], true))
            return 1;
    if (!test_pooling_volumes())
        return 1;

    if (!run_resample_graph(CUDNN_DATA_FLOAT, CUDNN_RESAMPLE_MAXPOOL, 1, true) ||
        !run_resample_graph(CUDNN_DATA_FLOAT, CUDNN_RESAMPLE_MAXPOOL, 4, false) ||
        !run_resample_graph(CUDNN_DATA_FLOAT, CUDNN_RESAMPLE_MAXPOOL, 8, false) ||
        !run_resample_graph(CUDNN_DATA_FLOAT, CUDNN_RESAMPLE_MAXPOOL, 0, false) ||
        !run_resample_graph(CUDNN_DATA_FLOAT, CUDNN_RESAMPLE_AVGPOOL_INCLUDE_PADDING, 0, false) ||
        !run_resample_graph(CUDNN_DATA_FLOAT, CUDNN_RESAMPLE_AVGPOOL_EXCLUDE_PADDING, 0, false))
        return 1;
    const cudnnDataType_t small_types[] = {CUDNN_DATA_HALF, CUDNN_DATA_BFLOAT16};
    for (size_t i = 0; i < sizeof(small_types) / sizeof(small_types[0]); ++i) {
        const cudnnDataType_t type = small_types[i];
        if (!run_resample_graph(type, CUDNN_RESAMPLE_MAXPOOL, 1, true) ||
            !run_resample_graph(type, CUDNN_RESAMPLE_MAXPOOL, 0, false) ||
            !run_resample_graph(type, CUDNN_RESAMPLE_AVGPOOL_INCLUDE_PADDING, 0, false) ||
            !run_resample_graph(type, CUDNN_RESAMPLE_AVGPOOL_EXCLUDE_PADDING, 0, false))
            return 1;
    }

    static const MatmulCase rank2_matmul = {
        .name = "rank2 standalone matmul",
        .rank = 2,
        .a_dimensions = {2, 2},
        .a_strides = {2, 1},
        .b_dimensions = {2, 2},
        .b_strides = {2, 1},
        .c_dimensions = {2, 2},
        .c_strides = {2, 1},
    };
    static const MatmulUids rank2_uids = {
        .a = 411, .b = 413, .c = 419,
        .bias = 421, .added = 423, .output = 427
    };
    static const MatmulCase rank3_matmul = {
        .name = "rank3 broadcast transpose and pitched output",
        .rank = 3,
        .a_dimensions = {1, 2, 3},
        .a_strides = {10, 1, 3},
        .b_dimensions = {2, 3, 2},
        .b_strides = {12, 1, 4},
        .c_dimensions = {2, 2, 2},
        .c_strides = {10, 4, 1},
    };
    static const MatmulUids rank3_uids = {
        .a = 511, .b = 513, .c = 517,
        .bias = 521, .added = 523, .output = 527
    };
    static const MatmulCase rank3_interleaved_output = {
        .name = "rank3 interleaved output batches",
        .rank = 3,
        .a_dimensions = {2, 2, 2},
        .a_strides = {4, 2, 1},
        .b_dimensions = {2, 2, 3},
        .b_strides = {6, 3, 1},
        .c_dimensions = {2, 2, 3},
        .c_strides = {3, 6, 1},
    };
    static const MatmulUids rank3_interleaved_uids = {
        .a = 711, .b = 713, .c = 717,
        .bias = 719, .added = 723, .output = 727
    };
    static const MatmulCase rank4_matmul_bias_relu = {
        .name = "rank4 attention broadcast matmul+bias+ReLU",
        .rank = 4,
        .a_dimensions = {2, 1, 2, 3},
        .a_strides = {6, 6, 3, 1},
        .b_dimensions = {1, 3, 3, 2},
        .b_strides = {18, 6, 2, 1},
        .c_dimensions = {2, 3, 2, 2},
        .c_strides = {12, 4, 2, 1},
        .fuse_bias_relu = true,
        .bias = {-0.5f, 0.375f},
    };
    static const MatmulUids rank4_uids = {
        .a = 611, .b = 613, .c = 617,
        .bias = 619, .added = 623, .output = 631
    };

    if (!run_batchnorm_graph() ||
        !run_batchnorm_backward_recompute() ||
        !run_fused_conv_bias_relu() ||
        !run_backward_graph_case(true) ||
        !run_backward_graph_case(false) ||
        !run_matmul_case(&rank2_matmul, &rank2_uids, false) ||
        !run_matmul_case(&rank3_matmul, &rank3_uids, true) ||
        !run_matmul_case(&rank3_interleaved_output,
                         &rank3_interleaved_uids, false) ||
        !run_matmul_case(&rank4_matmul_bias_relu, &rank4_uids, false) ||
        !run_pointwise_index_compare_select() ||
        !run_backend_rng_bernoulli(false) ||
        !run_backend_rng_bernoulli(true) ||
        !run_backend_softmax(true, true, true, false, true,
                             kSoftmaxSinkAbsent) ||
        !run_backend_softmax(true, false, false, true, false,
                             kSoftmaxSinkAbsent) ||
        !run_backend_softmax(false, true, false, false, false,
                             kSoftmaxSinkAbsent) ||
        !run_backend_softmax(false, false, true, false, false,
                             kSoftmaxSinkAbsent) ||
        !run_backend_softmax(true, true, true, false, true,
                             kSoftmaxSinkFinite) ||
        !run_backend_softmax(true, true, true, false, false,
                             kSoftmaxSinkNegativeInfinity) ||
        !run_backend_pointwise_nan_control())
        return EXIT_FAILURE;
    return EXIT_SUCCESS;
}
