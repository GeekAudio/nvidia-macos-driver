#include <cudnn.h>
#include <cudnn_backend.h>
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { kElements = 64, kDescriptorCapacity = 16 };
enum { kUidX = 201, kUidBias = 203, kUidIntermediate = 207, kUidY = 211 };

typedef struct descriptor_list {
    cudnnBackendDescriptor_t values[kDescriptorCapacity];
    size_t count;
} descriptor_list;

struct clone_request {
    CUcontext context;
    CUgraph source;
    CUgraph clone;
    CUresult result;
};

static void *clone_on_worker(void *opaque)
{
    struct clone_request *request = opaque;
    request->result = cuCtxSetCurrent(request->context);
    if (request->result == CUDA_SUCCESS)
        request->result = cuGraphClone(&request->clone, request->source);
    return NULL;
}

static CUresult clone_from_worker(CUgraph *clone, CUgraph source)
{
    struct clone_request request = {.source = source};
    CUresult result = cuCtxGetCurrent(&request.context);
    if (result != CUDA_SUCCESS)
        return result;
    pthread_t worker;
    if (pthread_create(&worker, NULL, clone_on_worker, &request) != 0 ||
        pthread_join(worker, NULL) != 0)
        return CUDA_ERROR_OPERATING_SYSTEM;
    *clone = request.clone;
    return request.result;
}

#define REQUIRE(condition, label) do { \
    if (!(condition)) { \
        fprintf(stderr, "FAIL %s at line %d\n", (label), __LINE__); \
        goto cleanup; \
    } \
} while (0)

#define CHECK_CUDA(call) do { \
    cudaError_t result_ = (call); \
    if (result_ != cudaSuccess) { \
        fprintf(stderr, "%s: %s (%d) at line %d\n", #call, \
                cudaGetErrorString(result_), (int)result_, __LINE__); \
        goto cleanup; \
    } \
} while (0)

#define CHECK_DRIVER(call) do { \
    CUresult result_ = (call); \
    if (result_ != CUDA_SUCCESS) { \
        fprintf(stderr, "%s returned driver error %d at line %d\n", #call, \
                (int)result_, __LINE__); \
        goto cleanup; \
    } \
} while (0)

#define CHECK_CUDNN(call) do { \
    cudnnStatus_t result_ = (call); \
    if (result_ != CUDNN_STATUS_SUCCESS) { \
        fprintf(stderr, "%s returned %d at line %d\n", #call, \
                (int)result_, __LINE__); \
        goto cleanup; \
    } \
} while (0)

static cudnnStatus_t create_descriptor(
    descriptor_list *list, cudnnBackendDescriptorType_t type,
    cudnnBackendDescriptor_t *out)
{
    if (!list || !out || list->count == kDescriptorCapacity)
        return CUDNN_STATUS_ALLOC_FAILED;
    cudnnStatus_t status = cudnnBackendCreateDescriptor(type, out);
    if (status == CUDNN_STATUS_SUCCESS)
        list->values[list->count++] = *out;
    return status;
}

static void destroy_descriptors(descriptor_list *list)
{
    while (list->count) {
        cudnnBackendDescriptor_t descriptor = list->values[--list->count];
        if (descriptor)
            (void)cudnnBackendDestroyDescriptor(descriptor);
    }
}

static cudnnBackendDescriptor_t create_tensor(
    descriptor_list *list, int64_t uid, bool is_virtual)
{
    const int64_t dimensions[3] = {1, 1, kElements};
    const int64_t strides[3] = {kElements, kElements, 1};
    const int64_t alignment = sizeof(float);
    const cudnnDataType_t data_type = CUDNN_DATA_FLOAT;
    cudnnBackendDescriptor_t tensor = NULL;
    if (create_descriptor(list, CUDNN_BACKEND_TENSOR_DESCRIPTOR,
                          &tensor) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(tensor, CUDNN_ATTR_TENSOR_DATA_TYPE,
                                 CUDNN_TYPE_DATA_TYPE, 1, &data_type) !=
            CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(tensor, CUDNN_ATTR_TENSOR_DIMENSIONS,
                                 CUDNN_TYPE_INT64, 3,
                                 (void *)dimensions) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(tensor, CUDNN_ATTR_TENSOR_STRIDES,
                                 CUDNN_TYPE_INT64, 3,
                                 (void *)strides) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(tensor, CUDNN_ATTR_TENSOR_UNIQUE_ID,
                                 CUDNN_TYPE_INT64, 1, &uid) !=
            CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(tensor, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT,
                                 CUDNN_TYPE_INT64, 1, &alignment) !=
            CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(tensor, CUDNN_ATTR_TENSOR_IS_VIRTUAL,
                                 CUDNN_TYPE_BOOLEAN, 1,
                                 &is_virtual) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendFinalize(tensor) != CUDNN_STATUS_SUCCESS)
        return NULL;
    return tensor;
}

static cudnnBackendDescriptor_t create_pointwise(
    descriptor_list *list, cudnnPointwiseMode_t mode)
{
    const cudnnDataType_t compute_type = CUDNN_DATA_FLOAT;
    cudnnBackendDescriptor_t pointwise = NULL;
    if (create_descriptor(list, CUDNN_BACKEND_POINTWISE_DESCRIPTOR,
                          &pointwise) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(pointwise, CUDNN_ATTR_POINTWISE_MODE,
                                 CUDNN_TYPE_POINTWISE_MODE, 1, &mode) !=
            CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(pointwise, CUDNN_ATTR_POINTWISE_MATH_PREC,
                                 CUDNN_TYPE_DATA_TYPE, 1, &compute_type) !=
            CUDNN_STATUS_SUCCESS ||
        cudnnBackendFinalize(pointwise) != CUDNN_STATUS_SUCCESS)
        return NULL;
    return pointwise;
}

static cudnnBackendDescriptor_t create_pointwise_operation(
    descriptor_list *list, cudnnBackendDescriptor_t pointwise,
    cudnnBackendDescriptor_t x, cudnnBackendDescriptor_t bias,
    cudnnBackendDescriptor_t y)
{
    const float alpha = 1.0f;
    cudnnBackendDescriptor_t operation = NULL;
    if (create_descriptor(list,
                          CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR,
                          &operation) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(
            operation, CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR,
            CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &pointwise) !=
            CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(
            operation, CUDNN_ATTR_OPERATION_POINTWISE_XDESC,
            CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &x) != CUDNN_STATUS_SUCCESS ||
        (bias && cudnnBackendSetAttribute(
            operation, CUDNN_ATTR_OPERATION_POINTWISE_BDESC,
            CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &bias) != CUDNN_STATUS_SUCCESS) ||
        cudnnBackendSetAttribute(
            operation, CUDNN_ATTR_OPERATION_POINTWISE_YDESC,
            CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &y) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(
            operation, CUDNN_ATTR_OPERATION_POINTWISE_ALPHA1,
            CUDNN_TYPE_FLOAT, 1, &alpha) != CUDNN_STATUS_SUCCESS ||
        (bias && cudnnBackendSetAttribute(
            operation, CUDNN_ATTR_OPERATION_POINTWISE_ALPHA2,
            CUDNN_TYPE_FLOAT, 1, &alpha) != CUDNN_STATUS_SUCCESS) ||
        cudnnBackendFinalize(operation) != CUDNN_STATUS_SUCCESS)
        return NULL;
    return operation;
}

static cudnnBackendDescriptor_t create_variant_pack(
    descriptor_list *list, const int64_t *uids, void *const *pointers,
    int64_t count, void *workspace)
{
    cudnnBackendDescriptor_t pack = NULL;
    if (create_descriptor(list, CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR,
                          &pack) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(pack, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS,
                                 CUDNN_TYPE_INT64, count,
                                 (void *)uids) != CUDNN_STATUS_SUCCESS ||
        cudnnBackendSetAttribute(pack, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS,
                                 CUDNN_TYPE_VOID_PTR, count,
                                 (void *)pointers) != CUDNN_STATUS_SUCCESS ||
        (workspace && cudnnBackendSetAttribute(
            pack, CUDNN_ATTR_VARIANT_PACK_WORKSPACE,
            CUDNN_TYPE_VOID_PTR, 1, &workspace) != CUDNN_STATUS_SUCCESS) ||
        cudnnBackendFinalize(pack) != CUDNN_STATUS_SUCCESS)
        return NULL;
    return pack;
}

static int check_result(const float *actual, const float *x,
                        const float *bias)
{
    for (size_t i = 0; i < kElements; ++i) {
        const float expected = fmaxf(x[i] + bias[i], 0.0f);
        if (!isfinite(actual[i]) || fabsf(actual[i] - expected) > 1.0e-6f) {
            fprintf(stderr, "mismatch at %zu: expected %g, got %g\n",
                    i, expected, actual[i]);
            return 0;
        }
    }
    return 1;
}

int main(void)
{
    descriptor_list descriptors = {0};
    cudnnHandle_t handle = NULL;
    cudaStream_t stream = NULL;
    cudaGraph_t graph = NULL, cloned_graph = NULL, cloned_graph2 = NULL;
    cudaGraph_t failed_populate_graph = NULL;
    cudaGraphExec_t executable = NULL, cloned_executable = NULL;
    cudaGraphExec_t cloned_executable2 = NULL;
    cudnnBackendDescriptor_t x_desc = NULL, bias_desc = NULL;
    cudnnBackendDescriptor_t middle_desc = NULL, y_desc = NULL;
    cudnnBackendDescriptor_t add_desc = NULL, relu_desc = NULL;
    cudnnBackendDescriptor_t add_op = NULL, relu_op = NULL;
    cudnnBackendDescriptor_t operation_graph = NULL, engine = NULL;
    cudnnBackendDescriptor_t engine_config = NULL, plan = NULL;
    cudnnBackendDescriptor_t pack_a = NULL, pack_b = NULL, bad_pack = NULL;
    void *x_a_device = NULL, *bias_a_device = NULL, *y_a_device = NULL;
    void *x_b_device = NULL, *bias_b_device = NULL, *y_b_device = NULL;
    void *workspace = NULL;
    size_t workspace_size = 0;
    float x_a[kElements], bias_a[kElements], y_a[kElements];
    float x_b[kElements], bias_b[kElements], y_b[kElements];
    float actual[kElements];
    int passed = 0;

    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK_CUDNN(cudnnCreate(&handle));
    CHECK_CUDNN(cudnnSetStream(handle, stream));

    x_desc = create_tensor(&descriptors, kUidX, false);
    bias_desc = create_tensor(&descriptors, kUidBias, false);
    middle_desc = create_tensor(&descriptors, kUidIntermediate, true);
    y_desc = create_tensor(&descriptors, kUidY, false);
    REQUIRE(x_desc && bias_desc && middle_desc && y_desc,
            "create graph tensors");
    add_desc = create_pointwise(&descriptors, CUDNN_POINTWISE_ADD);
    relu_desc = create_pointwise(&descriptors, CUDNN_POINTWISE_RELU_FWD);
    REQUIRE(add_desc && relu_desc, "create pointwise descriptors");
    add_op = create_pointwise_operation(&descriptors, add_desc, x_desc,
                                        bias_desc, middle_desc);
    relu_op = create_pointwise_operation(&descriptors, relu_desc,
                                         middle_desc, NULL, y_desc);
    REQUIRE(add_op && relu_op, "create pointwise operations");

    size_t operation_graph_index = descriptors.count;
    CHECK_CUDNN(create_descriptor(
        &descriptors, CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR,
        &operation_graph));
    cudnnBackendDescriptor_t operations[2] = {relu_op, add_op};
    CHECK_CUDNN(cudnnBackendSetAttribute(
        operation_graph, CUDNN_ATTR_OPERATIONGRAPH_OPS,
        CUDNN_TYPE_BACKEND_DESCRIPTOR, 2, operations));
    CHECK_CUDNN(cudnnBackendSetAttribute(
        operation_graph, CUDNN_ATTR_OPERATIONGRAPH_HANDLE,
        CUDNN_TYPE_HANDLE, 1, &handle));
    CHECK_CUDNN(cudnnBackendFinalize(operation_graph));

    CHECK_CUDNN(create_descriptor(&descriptors,
                                   CUDNN_BACKEND_ENGINE_DESCRIPTOR, &engine));
    const int64_t engine_index = 0;
    CHECK_CUDNN(cudnnBackendSetAttribute(
        engine, CUDNN_ATTR_ENGINE_OPERATION_GRAPH,
        CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &operation_graph));
    CHECK_CUDNN(cudnnBackendSetAttribute(
        engine, CUDNN_ATTR_ENGINE_GLOBAL_INDEX, CUDNN_TYPE_INT64, 1,
        &engine_index));
    CHECK_CUDNN(cudnnBackendFinalize(engine));
    int64_t note_count = 0;
    CHECK_CUDNN(cudnnBackendGetAttribute(
        engine, CUDNN_ATTR_ENGINE_BEHAVIOR_NOTE, CUDNN_TYPE_BEHAVIOR_NOTE,
        CUDNN_BEHAVIOR_NOTE_TYPE_COUNT, &note_count, NULL));
    REQUIRE(note_count == 1, "engine exposes one behavior note");
    cudnnBackendBehaviorNote_t note;
    CHECK_CUDNN(cudnnBackendGetAttribute(
        engine, CUDNN_ATTR_ENGINE_BEHAVIOR_NOTE, CUDNN_TYPE_BEHAVIOR_NOTE,
        1, &note_count, &note));
    REQUIRE(note == CUDNN_BEHAVIOR_NOTE_SUPPORTS_CUDA_GRAPH_NATIVE_API,
            "pointwise engine advertises native CUDA Graph support");
    CHECK_CUDNN(create_descriptor(&descriptors,
                                   CUDNN_BACKEND_ENGINECFG_DESCRIPTOR,
                                   &engine_config));
    CHECK_CUDNN(cudnnBackendSetAttribute(
        engine_config, CUDNN_ATTR_ENGINECFG_ENGINE,
        CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &engine));
    CHECK_CUDNN(cudnnBackendFinalize(engine_config));

    /* Frameworks may return a config after their graph object's destructor
     * has run. Retrieving its engine must still retain the graph internally. */
    CHECK_CUDNN(cudnnBackendDestroyDescriptor(operation_graph));
    descriptors.values[operation_graph_index] = NULL;
    cudnnBackendDescriptor_t copied_engine = NULL;
    CHECK_CUDNN(create_descriptor(&descriptors, CUDNN_BACKEND_ENGINE_DESCRIPTOR,
                                   &copied_engine));
    REQUIRE(cudnnBackendSetAttribute(
                copied_engine, CUDNN_ATTR_ENGINE_OPERATION_GRAPH,
                CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &operation_graph) ==
                CUDNN_STATUS_BAD_PARAM,
            "a released graph cannot be assigned through the public setter");
    int64_t copied_count = 0;
    CHECK_CUDNN(cudnnBackendGetAttribute(
        engine_config, CUDNN_ATTR_ENGINECFG_ENGINE, CUDNN_TYPE_BACKEND_DESCRIPTOR,
        1, &copied_count, &copied_engine));
    REQUIRE(copied_count == 1, "engine retrieval retains the released graph");
    int64_t copied_index = -1;
    CHECK_CUDNN(cudnnBackendGetAttribute(
        copied_engine, CUDNN_ATTR_ENGINE_GLOBAL_INDEX, CUDNN_TYPE_INT64,
        1, &copied_count, &copied_index));
    REQUIRE(copied_count == 1 && copied_index == engine_index,
            "extracted engine keeps the selected engine index");

    CHECK_CUDNN(create_descriptor(
        &descriptors, CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR, &plan));
    CHECK_CUDNN(cudnnBackendSetAttribute(
        plan, CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, 1,
        &handle));
    CHECK_CUDNN(cudnnBackendSetAttribute(
        plan, CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,
        CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &engine_config));
    CHECK_CUDNN(cudnnBackendFinalize(plan));
    int64_t workspace_bytes = 0;
    int64_t workspace_count = 1;
    CHECK_CUDNN(cudnnBackendGetAttribute(
        plan, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,
        CUDNN_TYPE_INT64, 1, &workspace_count, &workspace_bytes));
    REQUIRE(workspace_count == 1 && workspace_bytes >= 0,
            "query plan workspace size");
    workspace_size = (size_t)workspace_bytes;
    if (workspace_size)
        CHECK_CUDA(cudaMalloc(&workspace, workspace_size));
    cudnnCudaGraphRetention_t retention = CUDNN_CUDA_GRAPH_RETENTION_NONE;
    int64_t retention_count = 1;
    CHECK_CUDNN(cudnnBackendGetAttribute(
        plan, CUDNN_ATTR_EXECUTION_PLAN_CUDA_GRAPH_RETENTION,
        CUDNN_TYPE_CUDA_GRAPH_RETENTION, 1, &retention_count, &retention));
    REQUIRE(retention_count == 1 &&
            retention == CUDNN_CUDA_GRAPH_RETENTION_PER_GRAPH,
            "default graph retention");

    for (size_t i = 0; i < kElements; ++i) {
        x_a[i] = (float)((int)(i % 13) - 6) * 0.25f;
        bias_a[i] = (float)((int)(i % 7) - 3) * 0.5f;
        x_b[i] = (float)((int)(i % 11) - 5) * 0.375f;
        bias_b[i] = (float)((int)(i % 5) - 2) * 0.75f;
        y_a[i] = -99.0f;
        y_b[i] = -99.0f;
    }
    CHECK_CUDA(cudaMalloc(&x_a_device, sizeof(x_a)));
    CHECK_CUDA(cudaMalloc(&bias_a_device, sizeof(bias_a)));
    CHECK_CUDA(cudaMalloc(&y_a_device, sizeof(y_a)));
    CHECK_CUDA(cudaMalloc(&x_b_device, sizeof(x_b)));
    CHECK_CUDA(cudaMalloc(&bias_b_device, sizeof(bias_b)));
    CHECK_CUDA(cudaMalloc(&y_b_device, sizeof(y_b)));
    CHECK_CUDA(cudaMemcpy(x_a_device, x_a, sizeof(x_a), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(bias_a_device, bias_a, sizeof(bias_a), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(y_a_device, y_a, sizeof(y_a), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(x_b_device, x_b, sizeof(x_b), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(bias_b_device, bias_b, sizeof(bias_b), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(y_b_device, y_b, sizeof(y_b), cudaMemcpyHostToDevice));

    const int64_t pack_uids[3] = {kUidX, kUidBias, kUidY};
    void *pack_a_pointers[3] = {x_a_device, bias_a_device, y_a_device};
    void *pack_b_pointers[3] = {x_b_device, bias_b_device, y_b_device};
    void *bad_pointers[3] = {x_b_device, bias_b_device, y_b_device};
    const int64_t bad_uids[3] = {kUidX, kUidBias, 9999};
    pack_a = create_variant_pack(&descriptors, pack_uids, pack_a_pointers, 3,
                                 workspace);
    pack_b = create_variant_pack(&descriptors, pack_uids, pack_b_pointers, 3,
                                 workspace);
    bad_pack = create_variant_pack(&descriptors, bad_uids, bad_pointers, 3,
                                   workspace);
    REQUIRE(pack_a && pack_b && bad_pack, "create variant packs");

    CHECK_CUDA(cudaGraphCreate(&failed_populate_graph, 0));
    REQUIRE(cudnnBackendUpdateCudaGraph(handle, plan, pack_a, failed_populate_graph) ==
                CUDNN_STATUS_BAD_PARAM_CUDA_GRAPH_MISMATCH,
            "updating an unpopulated graph reports graph mismatch");
    cudnnStatus_t failed_status = cudnnBackendPopulateCudaGraph(
        handle, plan, bad_pack, failed_populate_graph);
    REQUIRE(failed_status != CUDNN_STATUS_SUCCESS,
            "invalid populate variant pack rejected");
    size_t node_count = 0;
    CHECK_CUDA(cudaGraphGetNodes(failed_populate_graph, NULL, &node_count));
    REQUIRE(node_count == 0, "failed populate leaves target graph empty");
    CHECK_CUDA(cudaMemcpy(actual, y_b_device, sizeof(actual),
                          cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < kElements; ++i)
        REQUIRE(actual[i] == -99.0f,
                "failed populate does not execute captured GPU work");
    CHECK_CUDA(cudaGraphDestroy(failed_populate_graph));
    failed_populate_graph = NULL;

    CHECK_CUDA(cudaGraphCreate(&graph, 0));
    CHECK_CUDNN(cudnnSetStream(handle, NULL));
    CHECK_CUDNN(cudnnBackendPopulateCudaGraph(handle, plan, pack_a, graph));
    cudaStream_t handle_stream = stream;
    CHECK_CUDNN(cudnnGetStream(handle, &handle_stream));
    REQUIRE(handle_stream == NULL, "populate preserves the default handle stream");
    REQUIRE(cudnnBackendPopulateCudaGraph(handle, plan, pack_a, graph) ==
                CUDNN_STATUS_BAD_PARAM,
            "populating an existing graph is rejected");
    CHECK_CUDNN(cudnnSetStream(handle, stream));
    node_count = 0;
    CHECK_CUDA(cudaGraphGetNodes(graph, NULL, &node_count));
    REQUIRE(node_count == 2, "populate creates two real kernel nodes");
    cudaGraphNode_t nodes_before[2] = {0};
    CHECK_CUDA(cudaGraphGetNodes(graph, nodes_before, &node_count));
    for (size_t i = 0; i < node_count; ++i) {
        enum cudaGraphNodeType type;
        CHECK_CUDA(cudaGraphNodeGetType(nodes_before[i], &type));
        REQUIRE(type == cudaGraphNodeTypeKernel,
                "populated node is a GPU kernel");
    }
    CHECK_CUDA(cudaGraphInstantiateWithFlags(&executable, graph, 0));

    failed_status = cudnnBackendUpdateCudaGraph(handle, plan, bad_pack, graph);
    REQUIRE(failed_status != CUDNN_STATUS_SUCCESS,
            "invalid update variant pack rejected");
    node_count = 2;
    cudaGraphNode_t nodes_after_failure[2] = {0};
    CHECK_CUDA(cudaGraphGetNodes(graph, nodes_after_failure, &node_count));
    REQUIRE(node_count == 2 &&
            nodes_after_failure[0] == nodes_before[0] &&
            nodes_after_failure[1] == nodes_before[1],
            "failed update leaves graph nodes unchanged");
    CHECK_CUDA(cudaMemcpy(actual, y_a_device, sizeof(actual),
                          cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < kElements; ++i)
        REQUIRE(actual[i] == -99.0f,
                "failed update does not execute captured GPU work");

    CHECK_CUDA(cudaGraphLaunch(executable, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaMemcpy(actual, y_a_device, sizeof(actual),
                          cudaMemcpyDeviceToHost));
    REQUIRE(check_result(actual, x_a, bias_a), "initial graph output");

    CHECK_CUDNN(cudnnBackendUpdateCudaGraph(handle, plan, pack_b, graph));
    node_count = 2;
    cudaGraphNode_t nodes_after_update[2] = {0};
    CHECK_CUDA(cudaGraphGetNodes(graph, nodes_after_update, &node_count));
    REQUIRE(node_count == 2 &&
            nodes_after_update[0] == nodes_before[0] &&
            nodes_after_update[1] == nodes_before[1],
            "successful update preserves node tokens");
    cudaGraphExecUpdateResultInfo update_info;
    CHECK_CUDA(cudaGraphExecUpdate(executable, graph, &update_info));
    REQUIRE(update_info.result == cudaGraphExecUpdateSuccess,
            "updated graph executable accepts new parameters");

    /* Clone through the Driver ABI. The cloned graph must keep the cuDNN
     * execution-plan owner and accept a graph update using that plan key. */
    CUgraph driver_clone = NULL;
    CHECK_DRIVER(clone_from_worker(&driver_clone, (CUgraph)graph));
    cloned_graph = (cudaGraph_t)driver_clone;
    REQUIRE(cloned_graph && cloned_graph != graph,
            "Driver graph clone returns an independent graph handle");
    cudaGraphNode_t cloned_nodes[2] = {NULL, NULL};
    node_count = 2;
    CHECK_CUDA(cudaGraphGetNodes(cloned_graph, cloned_nodes, &node_count));
    REQUIRE(node_count == 2 && cloned_nodes[0] != nodes_before[0] &&
            cloned_nodes[1] != nodes_before[1],
            "Driver clone creates independent cuDNN kernel node handles");
    for (size_t i = 0; i < 2; ++i) {
        CUgraphNode mapped = NULL;
        CHECK_DRIVER(cuGraphNodeFindInClone(
            &mapped, (CUgraphNode)nodes_before[i], driver_clone));
        REQUIRE(mapped == (CUgraphNode)cloned_nodes[i],
                "Driver node mapping locates cloned cuDNN node");
    }
    CHECK_CUDNN(cudnnBackendUpdateCudaGraph(
        handle, plan, pack_a, cloned_graph));
    node_count = 2;
    CHECK_CUDA(cudaGraphGetNodes(cloned_graph, cloned_nodes, &node_count));
    REQUIRE(node_count == 2,
            "cuDNN update preserves cloned node mapping entries");
    for (size_t i = 0; i < 2; ++i) {
        CUgraphNode mapped = NULL;
        CHECK_DRIVER(cuGraphNodeFindInClone(
            &mapped, (CUgraphNode)nodes_before[i], driver_clone));
        REQUIRE(mapped == (CUgraphNode)cloned_nodes[i],
                "updated cuDNN clone still maps original node token");
    }

    CUgraph driver_clone2 = NULL;
    CHECK_DRIVER(cuGraphClone(&driver_clone2, (CUgraph)cloned_graph));
    cloned_graph2 = (cudaGraph_t)driver_clone2;
    REQUIRE(cloned_graph2 && cloned_graph2 != cloned_graph,
            "second Driver clone has its own graph token");
    cudaGraphNode_t cloned_nodes2[2] = {NULL, NULL};
    node_count = 2;
    CHECK_CUDA(cudaGraphGetNodes(cloned_graph2, cloned_nodes2, &node_count));
    REQUIRE(node_count == 2 && cloned_nodes2[0] != cloned_nodes[0] &&
            cloned_nodes2[1] != cloned_nodes[1],
            "second clone owns independent cuDNN node tokens");
    for (size_t i = 0; i < 2; ++i) {
        CUgraphNode mapped = NULL;
        CHECK_DRIVER(cuGraphNodeFindInClone(
            &mapped, (CUgraphNode)cloned_nodes[i], driver_clone2));
        REQUIRE(mapped == (CUgraphNode)cloned_nodes2[i],
                "second-generation node mapping uses its immediate source");
    }
    CHECK_CUDNN(cudnnBackendUpdateCudaGraph(
        handle, plan, pack_b, cloned_graph2));
    for (size_t i = 0; i < 2; ++i) {
        CUgraphNode mapped = NULL;
        CHECK_DRIVER(cuGraphNodeFindInClone(
            &mapped, (CUgraphNode)cloned_nodes[i], driver_clone2));
        REQUIRE(mapped == (CUgraphNode)cloned_nodes2[i],
                "second-generation cuDNN update preserves mapping");
    }

    cudnnBackendDescriptor_t retained_plan = plan;
    CHECK_CUDNN(cudnnBackendDestroyDescriptor(retained_plan));
    plan = NULL;
    for (size_t i = 0; i < descriptors.count; ++i)
        if (descriptors.values[i] == retained_plan)
            descriptors.values[i] = NULL;
    CHECK_CUDA(cudaGraphDestroy(graph));
    graph = NULL;
    CUgraph released_plan_clone = NULL;
    CHECK_DRIVER(clone_from_worker(&released_plan_clone, (CUgraph)cloned_graph2));
    CHECK_CUDA(cudaGraphDestroy(cloned_graph2));
    cloned_graph2 = (cudaGraph_t)released_plan_clone;
    /* Instantiate after the plan's client reference and source graph are gone:
     * the clone itself must have retained the plan and its kernel resources. */
    CHECK_CUDA(cudaGraphInstantiateWithFlags(&cloned_executable, cloned_graph, 0));
    CHECK_CUDA(cudaGraphDestroy(cloned_graph));
    cloned_graph = NULL;
    CHECK_CUDA(cudaGraphLaunch(executable, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaMemcpy(actual, y_b_device, sizeof(actual),
                          cudaMemcpyDeviceToHost));
    REQUIRE(check_result(actual, x_b, bias_b),
            "retained executable launches updated graph after plan/graph destroy");

    CHECK_CUDA(cudaGraphLaunch(cloned_executable, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaMemcpy(actual, y_a_device, sizeof(actual),
                          cudaMemcpyDeviceToHost));
    REQUIRE(check_result(actual, x_a, bias_a),
            "cloned graph retains its cuDNN plan and independent variant-pack parameters");

    /* Drop every source/first-generation owner before using generation two.
     * This proves the second clone retained the plan independently. */
    CHECK_CUDA(cudaGraphExecDestroy(executable));
    executable = NULL;
    CHECK_CUDA(cudaGraphExecDestroy(cloned_executable));
    cloned_executable = NULL;
    CHECK_CUDA(cudaGraphInstantiateWithFlags(&cloned_executable2, cloned_graph2, 0));
    CHECK_CUDA(cudaGraphDestroy(cloned_graph2));
    cloned_graph2 = NULL;
    CHECK_CUDA(cudaGraphLaunch(cloned_executable2, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaMemcpy(actual, y_b_device, sizeof(actual),
                          cudaMemcpyDeviceToHost));
    REQUIRE(check_result(actual, x_b, bias_b),
            "second-generation clone retains the plan after its ancestors are destroyed");

    CHECK_CUDA(cudaGraphExecDestroy(cloned_executable2));
    cloned_executable2 = NULL;
    CHECK_CUDA(cudaFree(x_a_device)); x_a_device = NULL;
    CHECK_CUDA(cudaFree(bias_a_device)); bias_a_device = NULL;
    CHECK_CUDA(cudaFree(y_a_device)); y_a_device = NULL;
    CHECK_CUDA(cudaFree(x_b_device)); x_b_device = NULL;
    CHECK_CUDA(cudaFree(bias_b_device)); bias_b_device = NULL;
    CHECK_CUDA(cudaFree(y_b_device)); y_b_device = NULL;
    if (workspace) { CHECK_CUDA(cudaFree(workspace)); workspace = NULL; }
    passed = 1;
    puts("PASS cuDNN CUDA Graph populate/update nodes, validation, atomicity and retention");

cleanup:
    if (failed_populate_graph)
        (void)cudaGraphDestroy(failed_populate_graph);
    if (cloned_executable)
        (void)cudaGraphExecDestroy(cloned_executable);
    if (cloned_executable2)
        (void)cudaGraphExecDestroy(cloned_executable2);
    if (executable)
        (void)cudaGraphExecDestroy(executable);
    if (cloned_graph)
        (void)cudaGraphDestroy(cloned_graph);
    if (cloned_graph2)
        (void)cudaGraphDestroy(cloned_graph2);
    if (graph)
        (void)cudaGraphDestroy(graph);
    if (x_a_device) (void)cudaFree(x_a_device);
    if (bias_a_device) (void)cudaFree(bias_a_device);
    if (y_a_device) (void)cudaFree(y_a_device);
    if (x_b_device) (void)cudaFree(x_b_device);
    if (bias_b_device) (void)cudaFree(bias_b_device);
    if (y_b_device) (void)cudaFree(y_b_device);
    if (workspace) (void)cudaFree(workspace);
    destroy_descriptors(&descriptors);
    if (handle)
        (void)cudnnDestroy(handle);
    if (stream)
        (void)cudaStreamDestroy(stream);
    return passed ? 0 : 1;
}
