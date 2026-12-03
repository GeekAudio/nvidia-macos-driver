#include <cuda_runtime_api.h>
#include <cudnn.h>
#include <cudnn_backend.h>

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { X, DY, SCALE, MEAN, INVERSE, DX, DSCALE, DBIAS, TENSOR_COUNT };
enum { DESCRIPTOR_COUNT = TENSOR_COUNT + 8 };

typedef struct TestCase {
    const char *name;
    int64_t outer;
    int64_t features;
    int64_t inner;
    bool rms;
    bool affine;
    bool bias;
    bool compact_stats;
    bool replay;
} TestCase;

typedef struct Tensor {
    int64_t rank;
    int64_t shape[3];
    int64_t stride[3];
    size_t size;
    float *input;
    float *expected;
    void *device;
    cudnnBackendDescriptor_t desc;
} Tensor;

static const float guard = -8274.5f;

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
#define CHECK(condition) do { \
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

static bool allocate_tensor(const TestCase *test, Tensor *tensor, int role)
{
    const int64_t r = test->outer;
    const int64_t f = test->features;
    const int64_t c = test->inner;
    tensor->rank = 3;
    if (role == X || role == DY || role == DX) {
        const int64_t layouts[][3] = {
            {f * (c + 2) + 3, c + 2, 1},
            {1, (r + 1) * (c + 1), r + 1},
            {(f + 1) * (c + 1), 1, f + 1}};
        const int layout = role == X ? 0 : role == DY ? 1 : 2;
        tensor->shape[0] = r;
        tensor->shape[1] = f;
        tensor->shape[2] = c;
        memcpy(tensor->stride, layouts[layout], sizeof(tensor->stride));
    } else if (role == MEAN || role == INVERSE) {
        tensor->shape[0] = r;
        tensor->shape[1] = test->compact_stats ? c : 1;
        tensor->shape[2] = test->compact_stats ? 1 : c;
        tensor->rank = test->compact_stats ? 2 : 3;
        tensor->stride[0] = 2 * c + 1;
        tensor->stride[1] = test->compact_stats ? 2 : 1;
        tensor->stride[2] = 2;
    } else {
        tensor->shape[0] = tensor->shape[2] = 1;
        tensor->shape[1] = f;
        tensor->stride[1] = role == SCALE ? 2 : role == DSCALE ? 3 : 4;
        tensor->stride[0] = tensor->stride[1] * f;
        tensor->stride[2] = 1;
    }
    tensor->size = 4;
    for (int64_t axis = 0; axis < tensor->rank; ++axis)
        tensor->size += (size_t)((tensor->shape[axis] - 1) * tensor->stride[axis]);
    tensor->input = malloc(tensor->size * sizeof(float));
    tensor->expected = malloc(tensor->size * sizeof(float));
    if (!tensor->input || !tensor->expected)
        return false;
    for (size_t i = 0; i < tensor->size; ++i) {
        tensor->input[i] = guard;
        tensor->expected[i] = guard;
    }
    return true;
}

static size_t index3(const Tensor *t, int64_t row, int64_t feature, int64_t col)
{
    return (size_t)(row * t->stride[0] + feature * t->stride[1] + col * t->stride[2]);
}

static size_t stat_index(const Tensor *t, int64_t row, int64_t col)
{
    return (size_t)(row * t->stride[0] + col * t->stride[t->rank - 1]);
}

static void make_reference(const TestCase *test, Tensor tensors[TENSOR_COUNT],
                           double *weight_grad, double *bias_grad)
{
    const int64_t features = test->features;
    if (test->affine)
        for (int64_t j = 0; j < features; ++j)
            tensors[SCALE].input[index3(&tensors[SCALE], 0, j, 0)] =
                0.625f + (float)(j % 11) / 16.0f;

    for (int64_t row = 0; row < test->outer; ++row) {
        for (int64_t col = 0; col < test->inner; ++col) {
            double mean = 0;
            double variance = 0;
            for (int64_t j = 0; j < features; ++j) {
                const float x = test->rms ? (float)((row + 3 * j + col) % 37 - 18) / 8.0f
                    : 4096.0f + 2.0f * (float)(row + col) + (j == 0 ? 0 : j % 2 ? 1.0f : -1.0f);
                const float dy = (float)((row * 3 + j * 5 + col * 11) % 27 - 13) / 32.0f;
                tensors[X].input[index3(&tensors[X], row, j, col)] = x;
                tensors[DY].input[index3(&tensors[DY], row, j, col)] = dy;
                if (!test->rms)
                    mean += x;
            }
            mean /= (double)features;
            for (int64_t j = 0; j < features; ++j) {
                double x = tensors[X].input[index3(&tensors[X], row, j, col)];
                variance += (x - mean) * (x - mean);
            }
            float inverse = (float)(1.0 / sqrt(variance / (double)features + 0.0625));
            tensors[INVERSE].input[stat_index(&tensors[INVERSE], row, col)] = inverse;
            if (!test->rms)
                tensors[MEAN].input[stat_index(&tensors[MEAN], row, col)] = (float)mean;
            mean = (float)mean;

            double sum_g = 0;
            double sum_gz = 0;
            for (int64_t j = 0; j < features; ++j) {
                double x = tensors[X].input[index3(&tensors[X], row, j, col)];
                double dy = tensors[DY].input[index3(&tensors[DY], row, j, col)];
                double w = test->affine ? tensors[SCALE].input[index3(&tensors[SCALE], 0, j, 0)] : 1;
                double z = (x - mean) * inverse;
                sum_g += dy * w;
                sum_gz += dy * w * z;
                weight_grad[j] += dy * z;
                bias_grad[j] += dy;
            }
            for (int64_t j = 0; j < features; ++j) {
                double x = tensors[X].input[index3(&tensors[X], row, j, col)];
                double dy = tensors[DY].input[index3(&tensors[DY], row, j, col)];
                double w = test->affine ? tensors[SCALE].input[index3(&tensors[SCALE], 0, j, 0)] : 1;
                double projection = (x - mean) * inverse * sum_gz;
                if (!test->rms)
                    projection += sum_g;
                tensors[DX].expected[index3(&tensors[DX], row, j, col)] =
                    (float)(inverse * (dy * w - projection / (double)features));
            }
        }
    }
    for (int64_t j = 0; j < features; ++j) {
        if (test->affine)
            tensors[DSCALE].expected[index3(&tensors[DSCALE], 0, j, 0)] = (float)weight_grad[j];
        if (test->bias)
            tensors[DBIAS].expected[index3(&tensors[DBIAS], 0, j, 0)] = (float)bias_grad[j];
    }
}

static bool check_buffer(const Tensor *tensor, int role, bool gradient)
{
    if (!tensor->device)
        return true;
    size_t bytes = tensor->size * sizeof(float);
    float *observed = malloc(bytes);
    if (!observed)
        return false;
    bool passed = cudaMemcpy(observed, tensor->device, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    const float *expected = gradient ? tensor->expected : tensor->input;
    for (size_t i = 0; i < tensor->size && passed; ++i) {
        if (gradient && expected[i] != guard)
            passed = isfinite(observed[i]) && fabsf(observed[i] - expected[i]) <= 7e-5f;
        else
            passed = observed[i] == expected[i];
        if (!passed)
            fprintf(stderr, "tensor %d, storage index %zu: expected %.8g, got %.8g\n",
                    role, i, expected[i], observed[i]);
    }
    free(observed);
    return passed;
}

static bool run(const TestCase *test)
{
    const bool present[TENSOR_COUNT] = {true, true, test->affine, !test->rms, true,
                                         true, test->affine, test->bias};
    const cudnnBackendAttributeName_t attributes[TENSOR_COUNT] = {
        CUDNN_ATTR_OPERATION_NORM_BWD_XDESC, CUDNN_ATTR_OPERATION_NORM_BWD_DYDESC,
        CUDNN_ATTR_OPERATION_NORM_BWD_SCALE_DESC, CUDNN_ATTR_OPERATION_NORM_BWD_MEAN_DESC,
        CUDNN_ATTR_OPERATION_NORM_BWD_INV_VARIANCE_DESC, CUDNN_ATTR_OPERATION_NORM_BWD_DXDESC,
        CUDNN_ATTR_OPERATION_NORM_BWD_DSCALE_DESC, CUDNN_ATTR_OPERATION_NORM_BWD_DBIAS_DESC};
    Tensor tensors[TENSOR_COUNT] = {0};
    cudnnHandle_t handle = NULL;
    cudaStream_t stream = NULL;
    cudaGraph_t graph_capture = NULL;
    cudaGraphExec_t executable = NULL;
    cudnnBackendDescriptor_t descriptors[DESCRIPTOR_COUNT] = {0};
    cudnnBackendDescriptor_t op, graph, engine, config, plan, pack;
    bool capturing = false, passed = false;
    size_t descriptor_count = 0;
    double *weight_grad = calloc((size_t)test->features, sizeof(*weight_grad));
    double *bias_grad = calloc((size_t)test->features, sizeof(*bias_grad));
    int64_t uids[TENSOR_COUNT], binding_count = 0;
    void *pointers[TENSOR_COUNT];
    int64_t dx_binding = -1, engine_index = 0, alignment = 4, workspace_bytes = -1;
    void *workspace = NULL;
    cudnnDataType_t fp32 = CUDNN_DATA_FLOAT;
    cudnnBackendNormMode_t mode = test->rms ? CUDNN_RMS_NORM : CUDNN_LAYER_NORM;

    CHECK(weight_grad && bias_grad);
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK_DNN(cudnnCreate(&handle));
    CHECK_DNN(cudnnSetStream(handle, stream));
    for (int role = TENSOR_COUNT - 1; role >= 0; --role) {
        if (!present[role])
            continue;
        Tensor *tensor = &tensors[role];
        CHECK(allocate_tensor(test, tensor, role));
        CHECK_CUDA(cudaMalloc(&tensor->device, tensor->size * sizeof(float)));
        int64_t uid = 701 + role * 3;
        CREATE(tensor->desc, CUDNN_BACKEND_TENSOR_DESCRIPTOR);
        SET(tensor->desc, CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, 1, &uid);
        SET(tensor->desc, CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, 1, &fp32);
        SET(tensor->desc, CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, tensor->rank, tensor->shape);
        SET(tensor->desc, CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, tensor->rank, tensor->stride);
        SET(tensor->desc, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, 1, &alignment);
        FINALIZE(tensor->desc);
        if (role == DX)
            dx_binding = binding_count;
        uids[binding_count] = uid;
        pointers[binding_count++] = tensor->device;
    }

    make_reference(test, tensors, weight_grad, bias_grad);
    for (int role = 0; role < TENSOR_COUNT; ++role) {
        Tensor *tensor = &tensors[role];
        if (tensor->device)
            CHECK_CUDA(cudaMemcpy(tensor->device, tensor->input,
                                   tensor->size * sizeof(float), cudaMemcpyHostToDevice));
    }

    CREATE(op, CUDNN_BACKEND_OPERATION_NORM_BACKWARD_DESCRIPTOR);
    SET(op, CUDNN_ATTR_OPERATION_NORM_BWD_MODE, CUDNN_TYPE_NORM_MODE, 1, &mode);
    for (int role = 0; role < TENSOR_COUNT; ++role)
        if (present[role])
            SET(op, attributes[role], CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tensors[role].desc);
    FINALIZE(op);
    CREATE(graph, CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
    SET(graph, CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, 1, &handle);
    SET(graph, CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &op);
    FINALIZE(graph);
    CREATE(engine, CUDNN_BACKEND_ENGINE_DESCRIPTOR);
    SET(engine, CUDNN_ATTR_ENGINE_OPERATION_GRAPH, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &graph);
    SET(engine, CUDNN_ATTR_ENGINE_GLOBAL_INDEX, CUDNN_TYPE_INT64, 1, &engine_index);
    FINALIZE(engine);
    CREATE(config, CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
    SET(config, CUDNN_ATTR_ENGINECFG_ENGINE, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &engine);
    FINALIZE(config);
    CREATE(plan, CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR);
    SET(plan, CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, 1, &handle);
    SET(plan, CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &config);
    FINALIZE(plan);
    int64_t returned;
    CHECK_DNN(cudnnBackendGetAttribute(plan, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE, CUDNN_TYPE_INT64,
                                      1, &returned, &workspace_bytes));
    CHECK(returned == 1 && workspace_bytes == 0);

    if (test->replay) {
        cudnnBackendDescriptor_t invalid_pack;
        CHECK(dx_binding >= 0 && tensors[X].size >= tensors[DX].size);
        pointers[dx_binding] = tensors[X].device;
        CREATE(invalid_pack, CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
        SET(invalid_pack, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, binding_count, uids);
        SET(invalid_pack, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, binding_count, pointers);
        SET(invalid_pack, CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, 1, &workspace);
        FINALIZE(invalid_pack);
        CHECK(cudnnBackendExecute(handle, plan, invalid_pack) == CUDNN_STATUS_BAD_PARAM);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        for (int role = 0; role < TENSOR_COUNT; ++role)
            CHECK(check_buffer(&tensors[role], role, false));
        pointers[dx_binding] = tensors[DX].device;
    }

    CREATE(pack, CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
    SET(pack, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, binding_count, uids);
    SET(pack, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, binding_count, pointers);
    SET(pack, CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, 1, &workspace);
    FINALIZE(pack);

    CHECK_DNN(cudnnBackendExecute(handle, plan, pack));
    if (test->replay) {
        CHECK_CUDA(cudaStreamSynchronize(stream));
        for (int role = DX; role < TENSOR_COUNT; ++role) {
            Tensor *tensor = &tensors[role];
            if (tensor->device)
                CHECK_CUDA(cudaMemcpy(tensor->device, tensor->input, tensor->size * sizeof(float),
                                       cudaMemcpyHostToDevice));
        }
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        capturing = true;
        CHECK_DNN(cudnnBackendExecute(handle, plan, pack));
        CHECK_CUDA(cudaStreamEndCapture(stream, &graph_capture));
        capturing = false;
        size_t nodes = 0;
        CHECK_CUDA(cudaGraphGetNodes(graph_capture, NULL, &nodes));
        CHECK(nodes == 2);
        CHECK_CUDA(cudaGraphInstantiateWithFlags(&executable, graph_capture, 0));
        CHECK_CUDA(cudaGraphLaunch(executable, stream));
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    for (int role = 0; role < TENSOR_COUNT; ++role)
        CHECK(check_buffer(&tensors[role], role, role >= DX));

    printf("PASS cuDNN Backend %s, %lld rows x %lld features, padding%s\n",
           test->name, (long long)(test->outer * test->inner), (long long)test->features,
           test->replay ? ", invalid alias and CUDA Graph replay" : "");
    passed = true;

cleanup:
    if (capturing)
        (void)cudaStreamEndCapture(stream, &graph_capture);
    if (executable)
        (void)cudaGraphExecDestroy(executable);
    if (graph_capture)
        (void)cudaGraphDestroy(graph_capture);
    while (descriptor_count)
        (void)cudnnBackendDestroyDescriptor(descriptors[--descriptor_count]);
    if (handle)
        (void)cudnnDestroy(handle);
    if (stream)
        (void)cudaStreamDestroy(stream);
    for (int role = 0; role < TENSOR_COUNT; ++role) {
        if (tensors[role].device)
            (void)cudaFree(tensors[role].device);
        free(tensors[role].input);
        free(tensors[role].expected);
    }
    free(weight_grad);
    free(bias_grad);
    return passed;
}

int main(void)
{
    const TestCase cases[] = {
        {"LayerNorm backward", 2, 257, 3, false, true, true, false, true},
        {"RMSNorm backward without affine, compact stats", 2, 7, 3, true, false, false, true, false},
        {"RMSNorm backward without bias gradient", 137, 31, 1, true, true, false, false, false},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i)
        if (!run(&cases[i]))
            return EXIT_FAILURE;
    return EXIT_SUCCESS;
}
