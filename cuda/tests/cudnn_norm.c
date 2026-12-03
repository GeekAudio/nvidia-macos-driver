#include <cuda_runtime_api.h>
#include <cudnn.h>
#include <cudnn_backend.h>

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { X, Y, SCALE, BIAS, MEAN, INVERSE, EPSILON, TENSOR_COUNT };
enum { MAX_RANK = 5, DESCRIPTOR_COUNT = TENSOR_COUNT + 10 };

typedef struct TestCase {
    const char *name;
    int rank;
    int64_t shape[MAX_RANK];
    unsigned axes;
    bool rms;
    bool training;
    bool affine;
    bool replay;
    bool relu;
} TestCase;

typedef struct Tensor {
    int64_t shape[MAX_RANK];
    int64_t strides[MAX_RANK];
    size_t storage;
    float *initial;
    float *expected;
    void *device;
    cudnnBackendDescriptor_t descriptor;
} Tensor;

static const float guard = -98765.25f;

#define CHECK_DNN(expression) do { \
    cudnnStatus_t status_ = (expression); \
    if (status_ != CUDNN_STATUS_SUCCESS) { \
        fprintf(stderr, "%s: %s returned %d at line %d\n", test->name, \
                #expression, (int)status_, __LINE__); \
        goto cleanup; \
    } \
} while (0)
#define CHECK_CUDA(expression) do { \
    cudaError_t status_ = (expression); \
    if (status_ != cudaSuccess) { \
        fprintf(stderr, "%s: %s returned %s at line %d\n", test->name, \
                #expression, cudaGetErrorString(status_), __LINE__); \
        goto cleanup; \
    } \
} while (0)
#define REQUIRE(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "%s: check failed at line %d: %s\n", test->name, \
                __LINE__, #condition); \
        goto cleanup; \
    } \
} while (0)
#define SET(desc, attr, type, count, value) \
    CHECK_DNN(cudnnBackendSetAttribute((desc), (attr), (type), (count), (value)))
#define CREATE(desc, type) do { \
    CHECK_DNN(cudnnBackendCreateDescriptor((type), &(desc))); \
    descriptors[descriptor_count++] = (desc); \
} while (0)
#define FINALIZE(desc) CHECK_DNN(cudnnBackendFinalize(desc))

static void coordinates(const TestCase *test, size_t index, int64_t position[MAX_RANK])
{
    for (int axis = test->rank - 1; axis >= 0; --axis) {
        position[axis] = (int64_t)(index % (size_t)test->shape[axis]);
        index /= (size_t)test->shape[axis];
    }
}

static size_t compact_index(const TestCase *test, const int64_t position[MAX_RANK],
                            bool normalized)
{
    size_t offset = 0;
    for (int axis = 0; axis < test->rank; ++axis) {
        if (((test->axes & (1u << axis)) != 0) == normalized)
            offset = offset * (size_t)test->shape[axis] + (size_t)position[axis];
    }
    return offset;
}

static size_t physical_index(const Tensor *tensor, int rank,
                             const int64_t position[MAX_RANK])
{
    size_t offset = 0;
    for (int axis = 0; axis < rank; ++axis) {
        if (tensor->shape[axis] != 1)
            offset += (size_t)(position[axis] * tensor->strides[axis]);
    }
    return offset;
}

static bool allocate_host_tensor(const TestCase *test, Tensor *tensor, int role)
{
    int64_t stride = 1;
    tensor->storage = 4;
    for (int i = 0; i < test->rank; ++i) {
        const int axis = (i + role) % test->rank;
        const bool reduce = (test->axes & (1u << axis)) != 0;
        const bool scalar = role == EPSILON;
        const bool affine_broadcast = (role == SCALE || role == BIAS) && !reduce;
        const bool stats_broadcast = (role == MEAN || role == INVERSE) && reduce;
        const int64_t size = scalar || affine_broadcast || stats_broadcast ? 1 : test->shape[axis];
        tensor->shape[axis] = size;
        tensor->strides[axis] = scalar ? 1 : stride;
        tensor->storage += (size_t)((size - 1) * tensor->strides[axis]);
        stride *= size + 1;
    }
    if (role == EPSILON)
        return true;
    tensor->initial = malloc(tensor->storage * sizeof(float));
    tensor->expected = malloc(tensor->storage * sizeof(float));
    if (!tensor->initial || !tensor->expected)
        return false;
    for (size_t i = 0; i < tensor->storage; ++i) {
        tensor->initial[i] = guard;
        tensor->expected[i] = guard;
    }
    return true;
}

static bool make_reference(const TestCase *test, Tensor tensors[TENSOR_COUNT],
                           size_t logical_count, size_t rows, size_t width, float epsilon)
{
    double *mean = calloc(rows, sizeof(*mean));
    double *variance = calloc(rows, sizeof(*variance));
    if (!mean || !variance) {
        free(mean);
        free(variance);
        return false;
    }
    int64_t position[MAX_RANK];
    for (size_t i = 0; i < logical_count; ++i) {
        coordinates(test, i, position);
        size_t row = compact_index(test, position, false);
        size_t col = compact_index(test, position, true);
        float x = test->rms ? (float)((int)((row + 3 * col) % 17) - 8) / 4.0f
            : 8192.0f + 2.0f * (float)row + (col == 0 ? 0 : col % 2 ? -1.0f : 1.0f);
        tensors[X].initial[physical_index(&tensors[X], test->rank, position)] = x;
        if (!test->rms)
            mean[row] += x;
        if (tensors[SCALE].initial)
            tensors[SCALE].initial[physical_index(&tensors[SCALE], test->rank, position)] =
                0.5f + (float)(col % 7) / 8.0f;
        if (tensors[BIAS].initial)
            tensors[BIAS].initial[physical_index(&tensors[BIAS], test->rank, position)] =
                (float)((int)(col % 5) - 2) / 8.0f;
    }
    for (size_t row = 0; row < rows; ++row)
        mean[row] /= (double)width;
    for (size_t i = 0; i < logical_count; ++i) {
        coordinates(test, i, position);
        size_t row = compact_index(test, position, false);
        double x = tensors[X].initial[physical_index(&tensors[X], test->rank, position)];
        double centered = x - mean[row];
        variance[row] += centered * centered;
    }
    for (size_t row = 0; row < rows; ++row)
        variance[row] = 1.0 / sqrt(variance[row] / (double)width + epsilon);
    for (size_t i = 0; i < logical_count; ++i) {
        coordinates(test, i, position);
        size_t row = compact_index(test, position, false);
        double x = tensors[X].initial[physical_index(&tensors[X], test->rank, position)];
        double scale = tensors[SCALE].initial
            ? tensors[SCALE].initial[physical_index(&tensors[SCALE], test->rank, position)] : 1;
        double bias = tensors[BIAS].initial
            ? tensors[BIAS].initial[physical_index(&tensors[BIAS], test->rank, position)] : 0;
        double output = (x - mean[row]) * variance[row] * scale + bias;
        if (test->relu)
            output = fmax(output, 0.0);
        tensors[Y].expected[physical_index(&tensors[Y], test->rank, position)] = (float)output;
        if (tensors[MEAN].expected)
            tensors[MEAN].expected[physical_index(&tensors[MEAN], test->rank, position)] = (float)mean[row];
        if (tensors[INVERSE].expected)
            tensors[INVERSE].expected[physical_index(&tensors[INVERSE], test->rank, position)] =
                (float)variance[row];
    }
    free(mean);
    free(variance);
    return true;
}

static bool matches(const TestCase *test, const Tensor *tensor, bool comparison, int role)
{
    if (!tensor->device)
        return true;
    const float *expected = comparison ? tensor->expected : tensor->initial;
    size_t bytes = tensor->storage * sizeof(float);
    float *actual = malloc(bytes);
    if (!actual)
        return false;
    bool matched = cudaMemcpy(actual, tensor->device, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    for (size_t i = 0; i < tensor->storage && matched; ++i) {
        if (expected[i] == guard) {
            matched = actual[i] == expected[i];
        } else {
            matched = isfinite(actual[i]) && fabsf(actual[i] - expected[i]) <= 4e-5f;
        }
        if (!matched)
            fprintf(stderr, "%s tensor %d at %zu expected %.9g got %.9g\n",
                    test->name, role, i, expected[i], actual[i]);
    }
    free(actual);
    return matched;
}

static bool run_case(const TestCase *test)
{
    const bool present[TENSOR_COUNT] = {
        true, true, test->affine, test->affine && !test->rms,
        test->training && !test->rms, test->training, true};
    const cudnnBackendAttributeName_t attributes[TENSOR_COUNT] = {
        CUDNN_ATTR_OPERATION_NORM_FWD_XDESC, CUDNN_ATTR_OPERATION_NORM_FWD_YDESC,
        CUDNN_ATTR_OPERATION_NORM_FWD_SCALE_DESC, CUDNN_ATTR_OPERATION_NORM_FWD_BIAS_DESC,
        CUDNN_ATTR_OPERATION_NORM_FWD_MEAN_DESC, CUDNN_ATTR_OPERATION_NORM_FWD_INV_VARIANCE_DESC,
        CUDNN_ATTR_OPERATION_NORM_FWD_EPSILON_DESC};
    Tensor tensors[TENSOR_COUNT] = {0};
    cudnnBackendDescriptor_t descriptors[DESCRIPTOR_COUNT] = {0};
    cudnnHandle_t handle = NULL;
    cudnnBackendDescriptor_t op, graph, engine, config, plan, pack;
    cudnnBackendDescriptor_t normalized = NULL, relu_op = NULL;
    cudaStream_t stream = NULL;
    cudaGraph_t captured = NULL;
    cudaGraphExec_t executable = NULL;
    size_t descriptor_count = 0, logical_count = 1, width = 1;
    bool passed = false, capturing = false;
    float epsilon = 0.0625f;
    cudnnDataType_t fp32 = CUDNN_DATA_FLOAT;
    int64_t binding_count = 0, uids[TENSOR_COUNT];
    void *pointers[TENSOR_COUNT], *workspace = NULL;
    int64_t alignment = 4, workspace_bytes = -1, returned = 0, engine_index = 0;

    for (int axis = 0; axis < test->rank; ++axis) {
        logical_count *= (size_t)test->shape[axis];
        if (test->axes & (1u << axis))
            width *= (size_t)test->shape[axis];
    }
    const size_t rows = logical_count / width;

    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK_DNN(cudnnCreate(&handle));
    CHECK_DNN(cudnnSetStream(handle, stream));
    for (int role = TENSOR_COUNT - 1; role >= 0; --role) {
        if (!present[role])
            continue;
        Tensor *tensor = &tensors[role];
        REQUIRE(allocate_host_tensor(test, tensor, role));
        int64_t uid = 101 + role * 3;
        bool by_value = role == EPSILON;
        CREATE(tensor->descriptor, CUDNN_BACKEND_TENSOR_DESCRIPTOR);
        SET(tensor->descriptor, CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, 1, &fp32);
        SET(tensor->descriptor, CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64,
            test->rank, tensor->shape);
        SET(tensor->descriptor, CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64,
            test->rank, tensor->strides);
        SET(tensor->descriptor, CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, 1, &uid);
        SET(tensor->descriptor, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, 1, &alignment);
        SET(tensor->descriptor, CUDNN_ATTR_TENSOR_IS_BY_VALUE, CUDNN_TYPE_BOOLEAN, 1, &by_value);
        FINALIZE(tensor->descriptor);
        if (!by_value)
            CHECK_CUDA(cudaMalloc(&tensor->device, tensor->storage * sizeof(float)));
        uids[binding_count] = uid;
        pointers[binding_count++] = by_value ? (void *)&epsilon : tensor->device;
    }
    REQUIRE(make_reference(test, tensors, logical_count, rows, width, epsilon));
    for (int role = X; role < EPSILON; ++role) {
        Tensor *tensor = &tensors[role];
        if (tensor->device)
            CHECK_CUDA(cudaMemcpy(tensor->device, tensor->initial,
                                   tensor->storage * sizeof(float), cudaMemcpyHostToDevice));
    }

    if (test->relu) {
        const Tensor *y = &tensors[Y];
        int64_t uid = 991;
        bool virtual_tensor = true;
        CREATE(normalized, CUDNN_BACKEND_TENSOR_DESCRIPTOR);
        SET(normalized, CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, 1, &fp32);
        SET(normalized, CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, test->rank, y->shape);
        SET(normalized, CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, test->rank, y->strides);
        SET(normalized, CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, 1, &uid);
        SET(normalized, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, 1, &alignment);
        SET(normalized, CUDNN_ATTR_TENSOR_IS_VIRTUAL, CUDNN_TYPE_BOOLEAN, 1, &virtual_tensor);
        FINALIZE(normalized);

        cudnnBackendDescriptor_t pointwise;
        cudnnPointwiseMode_t relu = CUDNN_POINTWISE_RELU_FWD;
        CREATE(pointwise, CUDNN_BACKEND_POINTWISE_DESCRIPTOR);
        SET(pointwise, CUDNN_ATTR_POINTWISE_MODE, CUDNN_TYPE_POINTWISE_MODE, 1, &relu);
        SET(pointwise, CUDNN_ATTR_POINTWISE_MATH_PREC, CUDNN_TYPE_DATA_TYPE, 1, &fp32);
        FINALIZE(pointwise);
        CREATE(relu_op, CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR);
        SET(relu_op, CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR,
            CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &pointwise);
        SET(relu_op, CUDNN_ATTR_OPERATION_POINTWISE_XDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR,
            1, &normalized);
        SET(relu_op, CUDNN_ATTR_OPERATION_POINTWISE_YDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR,
            1, &y->descriptor);
        float alpha = 1.0f;
        SET(relu_op, CUDNN_ATTR_OPERATION_POINTWISE_ALPHA1, CUDNN_TYPE_FLOAT, 1, &alpha);
        FINALIZE(relu_op);
    }

    cudnnBackendNormMode_t mode = test->rms ? CUDNN_RMS_NORM : CUDNN_LAYER_NORM;
    cudnnBackendNormFwdPhase_t phase = test->training
        ? CUDNN_NORM_FWD_TRAINING : CUDNN_NORM_FWD_INFERENCE;
    CREATE(op, CUDNN_BACKEND_OPERATION_NORM_FORWARD_DESCRIPTOR);
    SET(op, CUDNN_ATTR_OPERATION_NORM_FWD_MODE, CUDNN_TYPE_NORM_MODE, 1, &mode);
    SET(op, CUDNN_ATTR_OPERATION_NORM_FWD_PHASE, CUDNN_TYPE_NORM_FWD_PHASE, 1, &phase);
    for (int role = 0; role < TENSOR_COUNT; ++role) {
        if (present[role])
            SET(op, attributes[role], CUDNN_TYPE_BACKEND_DESCRIPTOR, 1,
                role == Y && normalized ? &normalized : &tensors[role].descriptor);
    }
    FINALIZE(op);

    CREATE(graph, CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
    cudnnBackendDescriptor_t operations[] = {relu_op, op};
    SET(graph, CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR,
        test->relu ? 2 : 1, test->relu ? operations : &op);
    SET(graph, CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, 1, &handle);
    FINALIZE(graph);
    CREATE(engine, CUDNN_BACKEND_ENGINE_DESCRIPTOR);
    SET(engine, CUDNN_ATTR_ENGINE_OPERATION_GRAPH, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &graph);
    SET(engine, CUDNN_ATTR_ENGINE_GLOBAL_INDEX, CUDNN_TYPE_INT64, 1, &engine_index);
    FINALIZE(engine);
    CREATE(config, CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
    SET(config, CUDNN_ATTR_ENGINECFG_ENGINE, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &engine);
    FINALIZE(config);
    CREATE(plan, CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR);
    SET(plan, CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &config);
    SET(plan, CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, 1, &handle);
    FINALIZE(plan);
    CHECK_DNN(cudnnBackendGetAttribute(plan, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,
                                      CUDNN_TYPE_INT64, 1, &returned, &workspace_bytes));
    REQUIRE(returned == 1 && (test->relu ? workspace_bytes > 0 : workspace_bytes == 0));
    if (workspace_bytes)
        CHECK_CUDA(cudaMalloc(&workspace, (size_t)workspace_bytes));

    CREATE(pack, CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
    SET(pack, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, binding_count, uids);
    SET(pack, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, binding_count, pointers);
    SET(pack, CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, 1, &workspace);
    FINALIZE(pack);

    float valid_epsilon = epsilon;
    epsilon = -1.0f;
    REQUIRE(cudnnBackendExecute(handle, plan, pack) == CUDNN_STATUS_BAD_PARAM);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    REQUIRE(matches(test, &tensors[Y], false, Y));
    REQUIRE(matches(test, &tensors[MEAN], false, MEAN));
    REQUIRE(matches(test, &tensors[INVERSE], false, INVERSE));
    epsilon = valid_epsilon;
    CHECK_DNN(cudnnBackendExecute(handle, plan, pack));
    if (test->replay) {
        CHECK_CUDA(cudaStreamSynchronize(stream));
        for (int role = Y; role < EPSILON; ++role) {
            Tensor *tensor = &tensors[role];
            if (tensor->device && (role == Y || role == MEAN || role == INVERSE))
                CHECK_CUDA(cudaMemcpy(tensor->device, tensor->initial,
                                       tensor->storage * sizeof(float), cudaMemcpyHostToDevice));
        }
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        capturing = true;
        CHECK_DNN(cudnnBackendExecute(handle, plan, pack));
        CHECK_CUDA(cudaStreamEndCapture(stream, &captured));
        capturing = false;
        size_t nodes = 0;
        CHECK_CUDA(cudaGraphGetNodes(captured, NULL, &nodes));
        REQUIRE(nodes == 1);
        CHECK_CUDA(cudaGraphInstantiateWithFlags(&executable, captured, 0));
        epsilon *= 2.0f;
        CHECK_CUDA(cudaGraphLaunch(executable, stream));
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    REQUIRE(matches(test, &tensors[Y], true, Y));
    REQUIRE(matches(test, &tensors[MEAN], true, MEAN));
    REQUIRE(matches(test, &tensors[INVERSE], true, INVERSE));
    REQUIRE(matches(test, &tensors[X], false, X));
    REQUIRE(matches(test, &tensors[SCALE], false, SCALE));
    REQUIRE(matches(test, &tensors[BIAS], false, BIAS));

    printf("PASS cuDNN Backend %s, %zu rows x %zu normalized elements%s, padding and negative epsilon\n",
           test->name, rows, width, test->replay ? ", CUDA Graph replay" : "");
    passed = true;

cleanup:
    if (capturing)
        (void)cudaStreamEndCapture(stream, &captured);
    if (executable)
        (void)cudaGraphExecDestroy(executable);
    if (captured)
        (void)cudaGraphDestroy(captured);
    while (descriptor_count)
        (void)cudnnBackendDestroyDescriptor(descriptors[--descriptor_count]);
    if (handle)
        (void)cudnnDestroy(handle);
    if (stream)
        (void)cudaStreamDestroy(stream);
    if (workspace)
        (void)cudaFree(workspace);
    for (int role = 0; role < TENSOR_COUNT; ++role) {
        if (tensors[role].device)
            (void)cudaFree(tensors[role].device);
        free(tensors[role].initial);
        free(tensors[role].expected);
    }
    return passed;
}

int main(void)
{
    const TestCase cases[] = {
        {"LayerNorm training non-last axis", 3, {2, 257, 3}, 1u << 1,
         false, true, true, true, false},
        {"LayerNorm inference without affine", 2, {3, 137}, 1u << 1,
         false, false, false, false, false},
        {"RMSNorm inference with ReLU virtual intermediate", 4, {3, 1, 5, 7},
         (1u << 2) | (1u << 3), true, false, true, false, true},
        {"RMSNorm training with stats-defined axes", 3, {2, 3, 7}, 1u << 2,
         true, true, false, false, false},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        if (!run_case(&cases[i]))
            return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
