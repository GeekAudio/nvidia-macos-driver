#include <cudnn.h>
#include <cudnn_backend.h>
#include <cuda_runtime_api.h>

#include <math.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static cudnnBackendDescriptor_t make_tensor(
    GraphResources *resources, int64_t uid, const int64_t *dimensions,
    const int64_t *strides, bool is_virtual)
{
    cudnnBackendDescriptor_t tensor = NULL;
    cudnnDataType_t data_type = CUDNN_DATA_FLOAT;
    int64_t rank = 4;
    int64_t alignment = 4;
    bool virtual_flag = is_virtual;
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

static cudnnBackendDescriptor_t make_convolution(
    GraphResources *resources, int64_t pad_height, int64_t pad_width)
{
    cudnnBackendDescriptor_t convolution = NULL;
    cudnnDataType_t compute_type = CUDNN_DATA_FLOAT;
    cudnnConvolutionMode_t mode = CUDNN_CROSS_CORRELATION;
    int64_t spatial_dimensions = 2;
    int64_t padding[2] = {pad_height, pad_width};
    int64_t stride[2] = {1, 1};
    int64_t dilation[2] = {1, 1};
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
                                 CUDNN_TYPE_INT64, 2,
                                 stride) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(convolution,
                                 CUDNN_ATTR_CONVOLUTION_DILATIONS,
                                 CUDNN_TYPE_INT64, 2,
                                 dilation) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(convolution,
                                 CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS,
                                 CUDNN_TYPE_INT64, 2,
                                 padding) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(convolution,
                                 CUDNN_ATTR_CONVOLUTION_POST_PADDINGS,
                                 CUDNN_TYPE_INT64, 2,
                                 padding) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendFinalize(convolution) != CUDNN_STATUS_SUCCESS)
        return NULL;
    return convolution;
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
    void *workspace = NULL;
    float *sentinel_values = NULL;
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
    float *actual = malloc(output_bytes);
    if (!actual) {
        fprintf(stderr, "could not allocate output result\n");
        goto cleanup;
    }
    copy_status = cudaMemcpy(actual, device_output, output_bytes,
                             cudaMemcpyDeviceToHost);
    if (copy_status != cudaSuccess) {
        free(actual);
        fprintf(stderr, "could not read graph output\n");
        goto cleanup;
    }
    passed = compare_output(actual, expected, output_count, path_name,
                            require_relu_mixture);
    free(actual);

cleanup:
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

int main(void)
{
    if (!run_fused_conv_bias_relu() ||
        !run_backward_graph_case(true) ||
        !run_backward_graph_case(false))
        return EXIT_FAILURE;
    return EXIT_SUCCESS;
}
