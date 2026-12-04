#include <cuda.h>
#include <cuda_runtime_api.h>

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ASSERT(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "line %d: %s\n", __LINE__, #condition); \
        exit(1); \
    } \
} while (0)
#define RT(call) do { \
    cudaError_t result = (call); \
    if (result != cudaSuccess) { \
        fprintf(stderr, "line %d: %s returned %s (%d)\n", __LINE__, #call, \
                cudaGetErrorName(result), result); \
        exit(1); \
    } \
} while (0)
#define DR(call) ASSERT((call) == CUDA_SUCCESS)

enum { Elements = 129, Capacity = Elements + 2, Threads = 64 };
static const size_t vector_bytes = Elements * sizeof(uint32_t);
static const size_t guard_bytes = Capacity * sizeof(uint32_t);
static const uint32_t guard = 0xa5a5a5a5u;

static void check_edges(cudaGraph_t graph, cudaGraphNode_t fork, cudaGraphNode_t join,
                        cudaGraphNode_t finish)
{
    cudaGraphNode_t nodes[7], from[7], to[7];
    cudaGraphEdgeData edges[7];
    memset(edges, 0x5a, sizeof(edges));
    size_t count = 0;
    RT(cudaGraphGetNodes(graph, NULL, &count));
    ASSERT(count == 7);
    RT(cudaGraphGetNodes(graph, nodes, &count));
    size_t kernels = 0, copies = 0, fills = 0, empties = 0;
    for (size_t i = 0; i < count; ++i) {
        enum cudaGraphNodeType type;
        RT(cudaGraphNodeGetType(nodes[i], &type));
        if (type == cudaGraphNodeTypeKernel) {
            cudaKernelNodeAttrValue value;
            memset(&value, 0xa5, sizeof(value));
            RT(cudaGraphKernelNodeGetAttribute(nodes[i], cudaKernelNodeAttributeClusterDimension, &value));
            ASSERT(!value.clusterDim.x && !value.clusterDim.y && !value.clusterDim.z);
            RT(cudaGraphKernelNodeGetAttribute(nodes[i], cudaKernelNodeAttributeCooperative, &value));
            ASSERT(value.cooperative == 0);
            RT(cudaGraphKernelNodeGetAttribute(nodes[i], cudaKernelNodeAttributePriority, &value));
            ASSERT(value.priority == 0);
        }
        kernels += type == cudaGraphNodeTypeKernel;
        copies += type == cudaGraphNodeTypeMemcpy;
        fills += type == cudaGraphNodeTypeMemset;
        empties += type == cudaGraphNodeTypeEmpty;
    }
    ASSERT(kernels == 1 && copies == 4 && fills == 1 && empties == 1);
    RT(cudaGraphGetEdges_v2(graph, from, to, edges, &count));
    ASSERT(count == 7);
    size_t outgoing = 0, incoming = 0, tail = 0;
    const cudaGraphEdgeData zero = {0};
    for (size_t i = 0; i < count; ++i) {
        ASSERT(memcmp(&edges[i], &zero, sizeof(zero)) == 0);
        outgoing += from[i] == fork;
        incoming += to[i] == join;
        tail += to[i] == finish;
    }
    ASSERT(outgoing == 2 && incoming == 2 && tail == 1);
}

static void check_values(const uint32_t *output, const uint32_t *a, const uint32_t *b)
{
    for (size_t i = 0; i < Elements; ++i)
        ASSERT(output[i + 1] == a[i] + b[i]);
    uint32_t first, last;
    memcpy(&first, output, sizeof(first));
    memcpy(&last, output + Capacity - 1, sizeof(last));
    ASSERT(first == guard && last == guard);
}

static void check_capture_errors(cudaStream_t origin, cudaStream_t branch,
                                 cudaEvent_t event, uint32_t *device)
{
    cudaGraph_t graph = NULL;
    RT(cudaStreamBeginCapture(origin, cudaStreamCaptureModeGlobal));
    RT(cudaMemsetAsync(device, 0, vector_bytes, origin));
    RT(cudaEventRecord(event, origin));
    RT(cudaStreamWaitEvent(branch, event, 0));
    RT(cudaMemsetAsync(device, 0, vector_bytes, branch));
    ASSERT(cudaStreamEndCapture(branch, &graph) == cudaErrorStreamCaptureUnmatched);
    ASSERT(!graph);
    ASSERT(cudaStreamEndCapture(origin, &graph) == cudaErrorStreamCaptureUnjoined);
    ASSERT(!graph);
    enum cudaStreamCaptureStatus status;
    RT(cudaStreamIsCapturing(branch, &status));
    ASSERT(status == cudaStreamCaptureStatusNone);

    RT(cudaStreamBeginCapture(origin, cudaStreamCaptureModeGlobal));
    ASSERT(cudaStreamSynchronize(origin) == cudaErrorStreamCaptureUnsupported);
    RT(cudaStreamIsCapturing(origin, &status));
    ASSERT(status == cudaStreamCaptureStatusInvalidated);
    ASSERT(cudaStreamEndCapture(origin, &graph) == cudaErrorStreamCaptureInvalidated);
    ASSERT(!graph);
    RT(cudaStreamSynchronize(origin));

    RT(cudaStreamBeginCapture(origin, cudaStreamCaptureModeGlobal));
    RT(cudaEventRecord(event, origin));
    ASSERT(cudaEventQuery(event) == cudaErrorCapturedEvent);
    ASSERT(cudaStreamEndCapture(origin, &graph) == cudaErrorStreamCaptureInvalidated);
    ASSERT(!graph);

    RT(cudaStreamBeginCapture(origin, cudaStreamCaptureModeGlobal));
    uint32_t *untracked = NULL;
    ASSERT(cudaMalloc((void **)&untracked, vector_bytes) == cudaErrorStreamCaptureUnsupported);
    ASSERT(!untracked);
    ASSERT(cudaStreamEndCapture(origin, &graph) == cudaErrorStreamCaptureInvalidated);
    ASSERT(!graph);

    cudaStream_t blocking;
    RT(cudaStreamCreate(&blocking));
    RT(cudaStreamBeginCapture(blocking, cudaStreamCaptureModeGlobal));
    ASSERT(cudaStreamIsCapturing(cudaStreamLegacy, &status) == cudaErrorStreamCaptureImplicit);
    RT(cudaStreamIsCapturing(blocking, &status));
    ASSERT(status == cudaStreamCaptureStatusActive);
    RT(cudaStreamEndCapture(blocking, &graph));
    RT(cudaGraphDestroy(graph));
    RT(cudaStreamDestroy(blocking));
    (void)cudaGetLastError();
    puts("PASS graph unjoined branch, invalidation, captured event, allocation and legacy isolation");
}

static cudaGraph_t capture_fill(cudaStream_t stream, uint32_t *device, int byte_value)
{
    cudaGraph_t graph;
    RT(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    RT(cudaMemsetAsync(device, byte_value, sizeof(*device), stream));
    RT(cudaStreamEndCapture(stream, &graph));
    return graph;
}

static void check_update(cudaStream_t stream, uint32_t *device)
{
    cudaGraph_t graph = capture_fill(stream, device, 0xca);
    cudaGraphExec_t exec;
    RT(cudaGraphInstantiateWithFlags(&exec, graph, 0));
    RT(cudaGraphDestroy(graph));

    graph = capture_fill(stream, device, 0x27);
    cudaGraphExecUpdateResultInfo info;
    RT(cudaGraphExecUpdate(exec, graph, &info));
    ASSERT(info.result == cudaGraphExecUpdateSuccess && !info.errorNode && !info.errorFromNode);
    RT(cudaGraphDestroy(graph));

    RT(cudaGraphCreate(&graph, 0));
    cudaGraphNode_t mismatched;
    RT(cudaGraphAddEmptyNode(&mismatched, graph, NULL, 0));
    ASSERT(cudaGraphExecUpdate(exec, graph, &info) == cudaErrorGraphExecUpdateFailure);
    ASSERT(info.result == cudaGraphExecUpdateErrorNodeTypeChanged && info.errorNode == mismatched);
    RT(cudaGraphDestroy(graph));

    RT(cudaGraphLaunch(exec, stream));
    RT(cudaGraphExecDestroy(exec));
    RT(cudaStreamSynchronize(stream));
    uint32_t actual;
    RT(cudaMemcpy(&actual, device, sizeof(actual), cudaMemcpyDeviceToHost));
    ASSERT(actual == 0x27272727u);
    (void)cudaGetLastError();
    puts("PASS graph update replaces captured values and preserves the executable after a mismatch");
}

static void check_driver_dependency_mutation(cudaStream_t stream, uint32_t *device)
{
    RT(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    RT(cudaMemsetAsync(device, 0x13, sizeof(*device), stream));
    RT(cudaMemsetAsync(device, 0x35, sizeof(*device), stream));
    cudaGraph_t captured;
    RT(cudaStreamEndCapture(stream, &captured));
    CUgraph graph = (CUgraph)captured;

    CUgraphNode nodes[2];
    size_t count = 0;
    DR(cuGraphGetNodes(graph, NULL, &count));
    ASSERT(count == 2);
    count = 2;
    DR(cuGraphGetNodes(graph, nodes, &count));
    ASSERT(count == 2);

    CUgraphNode dependencies[3] = {0};
    CUgraphEdgeData data[3];
    memset(data, 0xa5, sizeof(data));
    count = 3;
    DR(cuGraphNodeGetDependencies_v2(nodes[1], dependencies, data, &count));
    ASSERT(count == 1 && dependencies[0] == nodes[0]);
    ASSERT(memcmp(&data[0], &(CUgraphEdgeData){0}, sizeof(data[0])) == 0);
    ASSERT(!dependencies[1] && !dependencies[2]);
    ASSERT(memcmp(&data[1], &(CUgraphEdgeData){0}, sizeof(data[1])) == 0);
    ASSERT(memcmp(&data[2], &(CUgraphEdgeData){0}, sizeof(data[2])) == 0);
    CUgraphNode dependents[2] = {0};
    count = 2;
    DR(cuGraphNodeGetDependentNodes(nodes[0], dependents, &count));
    ASSERT(count == 1 && dependents[0] == nodes[1] && !dependents[1]);

    CUgraphNode from = nodes[0], to = nodes[1];
    ASSERT(cuGraphAddDependencies(graph, &from, &to, 1) == CUDA_ERROR_INVALID_VALUE);
    CUgraphNode reverse_from = nodes[1], reverse_to = nodes[0];
    ASSERT(cuGraphAddDependencies(graph, &reverse_from, &reverse_to, 1) ==
           CUDA_ERROR_INVALID_VALUE);
    count = 0;
    DR(cuGraphGetEdges(graph, NULL, NULL, &count));
    ASSERT(count == 1);

    CUgraphExec original_exec;
    DR(cuGraphInstantiateWithFlags(&original_exec, graph, 0));
    DR(cuGraphRemoveDependencies(graph, &from, &to, 1));
    DR(cuGraphAddDependencies(graph, &reverse_from, &reverse_to, 1));
    CUgraphExec reversed_exec;
    DR(cuGraphInstantiateWithFlags(&reversed_exec, graph, 0));

    DR(cuGraphLaunch(original_exec, (CUstream)stream));
    DR(cuStreamSynchronize((CUstream)stream));
    uint32_t actual = 0;
    RT(cudaMemcpy(&actual, device, sizeof(actual), cudaMemcpyDeviceToHost));
    ASSERT(actual == UINT32_C(0x35353535));
    DR(cuGraphLaunch(reversed_exec, (CUstream)stream));
    DR(cuStreamSynchronize((CUstream)stream));
    RT(cudaMemcpy(&actual, device, sizeof(actual), cudaMemcpyDeviceToHost));
    ASSERT(actual == UINT32_C(0x13131313));

    DR(cuGraphExecDestroy(reversed_exec));
    DR(cuGraphExecDestroy(original_exec));
    DR(cuGraphDestroy(graph));
    puts("PASS Driver graph dependency queries, cycle/duplicate rejection and immutable executable topology");
}

static void check_driver_edge_annotations(CUfunction kernel, cudaStream_t stream,
                                          uint32_t *a, uint32_t *b, uint32_t *output)
{
    CUdeviceptr A = (CUdeviceptr)(uintptr_t)a;
    CUdeviceptr B = (CUdeviceptr)(uintptr_t)b;
    CUdeviceptr C = (CUdeviceptr)(uintptr_t)output;
    unsigned length = Elements;
    void *arguments[] = {&A, &B, &C, &length};
    CUstream driver_stream = (CUstream)stream;
    DR(cuStreamBeginCapture(driver_stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
    DR(cuLaunchKernel(kernel, (Elements + Threads - 1) / Threads, 1, 1,
                      Threads, 1, 1, 0, driver_stream, arguments, NULL));
    DR(cuLaunchKernel(kernel, (Elements + Threads - 1) / Threads, 1, 1,
                      Threads, 1, 1, 0, driver_stream, arguments, NULL));
    CUgraph graph;
    DR(cuStreamEndCapture(driver_stream, &graph));

    CUgraphNode nodes[2];
    size_t count = 2;
    DR(cuGraphGetNodes(graph, nodes, &count));
    ASSERT(count == 2);
    CUgraphNode from = nodes[0], to = nodes[1];
    DR(cuGraphRemoveDependencies(graph, &from, &to, 1));
    const CUgraphEdgeData annotated = {
        .from_port = CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC,
        .type = CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC
    };
    DR(cuGraphAddDependencies_v2(graph, &from, &to, &annotated, 1));

    /* v2 keeps the annotation available to query and exact-remove calls.
     * Replay does not implement programmatic overlap, so execution/update
     * must report unsupported instead of silently changing its semantics. */
    CUgraphExec unsupported_exec = (CUgraphExec)(uintptr_t)1;
    ASSERT(cuGraphInstantiateWithFlags(&unsupported_exec, graph, 0) ==
           CUDA_ERROR_NOT_SUPPORTED);
    ASSERT(!unsupported_exec);
    CUgraph plain_graph;
    DR(cuGraphCreate(&plain_graph, 0));
    CUgraphNode plain_nodes[2];
    DR(cuGraphAddEmptyNode(&plain_nodes[0], plain_graph, NULL, 0));
    DR(cuGraphAddEmptyNode(&plain_nodes[1], plain_graph, NULL, 0));
    DR(cuGraphAddDependencies(plain_graph, &plain_nodes[0], &plain_nodes[1], 1));
    CUgraphExec plain_exec;
    DR(cuGraphInstantiateWithFlags(&plain_exec, plain_graph, 0));
    CUgraphExecUpdateResultInfo update_info;
    ASSERT(cuGraphExecUpdate_v2(plain_exec, graph, &update_info) ==
           CUDA_ERROR_NOT_SUPPORTED);
    ASSERT(update_info.result == CU_GRAPH_EXEC_UPDATE_ERROR_NOT_SUPPORTED);
    DR(cuGraphExecDestroy(plain_exec));
    DR(cuGraphDestroy(plain_graph));

    CUgraphNode observed[2] = {0};
    CUgraphEdgeData observed_data[2];
    memset(observed_data, 0xa5, sizeof(observed_data));
    count = 2;
    DR(cuGraphNodeGetDependencies_v2(to, observed, observed_data, &count));
    ASSERT(count == 1 && observed[0] == from && !observed[1]);
    ASSERT(memcmp(&observed_data[0], &annotated, sizeof(annotated)) == 0);
    ASSERT(memcmp(&observed_data[1], &(CUgraphEdgeData){0}, sizeof(annotated)) == 0);
    count = 1;
    DR(cuGraphNodeGetDependencies(to, observed, &count));
    ASSERT(count == 1 && observed[0] == from);
    CUgraphNode outgoing[2] = {0};
    memset(observed_data, 0xa5, sizeof(observed_data));
    count = 2;
    DR(cuGraphNodeGetDependentNodes_v2(from, outgoing, observed_data, &count));
    ASSERT(count == 1 && outgoing[0] == to && !outgoing[1]);
    ASSERT(memcmp(&observed_data[0], &annotated, sizeof(annotated)) == 0);
    ASSERT(memcmp(&observed_data[1], &(CUgraphEdgeData){0}, sizeof(annotated)) == 0);
    CUgraphNode edge_from[2] = {0}, edge_to[2] = {0};
    CUgraphEdgeData edge_data[2];
    memset(edge_data, 0xa5, sizeof(edge_data));
    count = 2;
    DR(cuGraphGetEdges_v2(graph, edge_from, edge_to, edge_data, &count));
    ASSERT(count == 1 && edge_from[0] == nodes[0] && edge_to[0] == nodes[1]);
    ASSERT(memcmp(&edge_data[0], &annotated, sizeof(annotated)) == 0);
    ASSERT(!edge_from[1] && !edge_to[1]);
    ASSERT(memcmp(&edge_data[1], &(CUgraphEdgeData){0}, sizeof(annotated)) == 0);
    count = 1;
    ASSERT(cuGraphNodeGetDependencies_v2(to, observed, NULL, &count) ==
           CUDA_ERROR_LOSSY_QUERY);
    count = 1;
    ASSERT(cuGraphGetEdges_v2(graph, &from, &to, NULL, &count) ==
           CUDA_ERROR_LOSSY_QUERY);
    count = 1;
    DR(cuGraphGetEdges(graph, &from, &to, &count));
    ASSERT(count == 1 && from == nodes[0] && to == nodes[1]);
    count = 1;
    ASSERT(cuGraphRemoveDependencies_v2(graph, &from, &to,
                                        &(CUgraphEdgeData){0}, count) ==
           CUDA_ERROR_INVALID_VALUE);
    count = 1;
    DR(cuGraphRemoveDependencies_v2(graph, &from, &to, &annotated, count));
    count = 0;
    DR(cuGraphGetEdges(graph, NULL, NULL, &count));
    ASSERT(count == 0);
    DR(cuGraphDestroy(graph));
    puts("PASS Driver graph v2 annotation preservation, exact removal and unsupported execution guard");
}

static void check_stream_update_capture_dependencies(CUfunction kernel,
    cudaStream_t stream, cudaStream_t branch, uint32_t *a, uint32_t *b,
    uint32_t *output)
{
    CUstream driver_stream = (CUstream)stream;
    CUdeviceptr A = (CUdeviceptr)(uintptr_t)a;
    CUdeviceptr B = (CUdeviceptr)(uintptr_t)b;
    CUdeviceptr C = (CUdeviceptr)(uintptr_t)output;
    unsigned length = Elements;
    void *arguments[] = {&A, &B, &C, &length};
    CUgraphNode dependencies[2];
    const CUgraphNode *observed = NULL;
    const CUgraphEdgeData *observed_data = NULL;
    CUstreamCaptureStatus status;
    CUgraph graph = NULL;
    size_t count = 0;

    ASSERT(cuStreamUpdateCaptureDependencies(driver_stream, NULL, 0, 0) ==
           CUDA_ERROR_ILLEGAL_STATE);
    RT(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    DR(cuLaunchKernel(kernel, (Elements + Threads - 1) / Threads, 1, 1,
                      Threads, 1, 1, 0, driver_stream, arguments, NULL));
    DR(cuStreamGetCaptureInfo_v3(driver_stream, &status, NULL, &graph,
                                 &observed, &observed_data, &count));
    ASSERT(status == CU_STREAM_CAPTURE_STATUS_ACTIVE && graph && count == 1 &&
           observed && observed_data);
    const CUgraphNode first_kernel = observed[0];

    /* Runtime v1 and Driver v1 are both available while capture is active. */
    dependencies[0] = first_kernel;
    RT(cudaStreamUpdateCaptureDependencies(stream, dependencies, 1,
                                            cudaStreamAddCaptureDependencies));
    DR(cuLaunchKernel(kernel, (Elements + Threads - 1) / Threads, 1, 1,
                      Threads, 1, 1, 0, driver_stream, arguments, NULL));

    const CUgraphEdgeData programmatic = {
        .from_port = CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC,
        .type = CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC
    };
    dependencies[0] = first_kernel;
    RT(cudaStreamUpdateCaptureDependencies_v2(stream, dependencies,
        (const cudaGraphEdgeData *)&programmatic, 1,
        cudaStreamAddCaptureDependencies));
    DR(cuStreamGetCaptureInfo_v3(driver_stream, &status, NULL, NULL,
                                 &observed, &observed_data, &count));
    ASSERT(status == CU_STREAM_CAPTURE_STATUS_ACTIVE && count == 2 &&
           observed[1] == first_kernel);
    const CUgraphEdgeData zero = {0};
    ASSERT(memcmp(&observed_data[0], &zero, sizeof(zero)) == 0);
    ASSERT(memcmp(&observed_data[1], &programmatic, sizeof(programmatic)) == 0);
    const CUgraphNode *lossy_dependencies = NULL;
    ASSERT(cuStreamGetCaptureInfo_v2(driver_stream, &status, NULL, NULL,
        &lossy_dependencies, &count) == CUDA_ERROR_LOSSY_QUERY);

    /* SET removes the prior stream frontier and keeps its v2 edge annotation. */
    dependencies[0] = first_kernel;
    DR(cuStreamUpdateCaptureDependencies_v2(driver_stream, dependencies,
        &programmatic, 1, CU_STREAM_SET_CAPTURE_DEPENDENCIES));
    dependencies[0] = first_kernel;
    ASSERT(cuStreamUpdateCaptureDependencies_v2(driver_stream, dependencies,
        &programmatic, 1, 2) == CUDA_ERROR_INVALID_VALUE);
    DR(cuStreamGetCaptureInfo_v3(driver_stream, &status, NULL, NULL,
                                 &observed, &observed_data, &count));
    ASSERT(status == CU_STREAM_CAPTURE_STATUS_ACTIVE && count == 1 &&
           observed[0] == first_kernel &&
           memcmp(&observed_data[0], &programmatic, sizeof(programmatic)) == 0);

    DR(cuLaunchKernel(kernel, (Elements + Threads - 1) / Threads, 1, 1,
                      Threads, 1, 1, 0, driver_stream, arguments, NULL));
    DR(cuStreamEndCapture(driver_stream, &graph));
    CUgraphNode nodes[3], from[3], to[3];
    CUgraphEdgeData edge_data[3];
    count = 3;
    DR(cuGraphGetNodes(graph, nodes, &count));
    ASSERT(count == 3 && nodes[0] == first_kernel);
    count = 3;
    DR(cuGraphGetEdges_v2(graph, from, to, edge_data, &count));
    ASSERT(count == 2);
    size_t ordinary = 0, annotated = 0;
    for (size_t i = 0; i < count; ++i) {
        ordinary += from[i] == nodes[0] && to[i] == nodes[1] &&
                    memcmp(&edge_data[i], &zero, sizeof(zero)) == 0;
        annotated += from[i] == nodes[0] && to[i] == nodes[2] &&
                     memcmp(&edge_data[i], &programmatic, sizeof(programmatic)) == 0;
    }
    ASSERT(ordinary == 1 && annotated == 1);
    DR(cuGraphDestroy(graph));
    puts("PASS Driver/Runtime stream capture dependency add, set, PTDS-safe ABI and edge metadata");

    /* A programmatic dependency cannot rejoin a branch, whether it is
     * still pending at end capture or already connected to an origin node. */
    cudaEvent_t fork_event;
    RT(cudaEventCreateWithFlags(&fork_event, cudaEventDisableTiming));
    for (int connect_edge = 0; connect_edge < 2; ++connect_edge) {
        RT(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        RT(cudaEventRecord(fork_event, stream));
        RT(cudaStreamWaitEvent(branch, fork_event, 0));
        DR(cuLaunchKernel(kernel, (Elements + Threads - 1) / Threads, 1, 1,
                          Threads, 1, 1, 0, (CUstream)branch, arguments, NULL));
        DR(cuStreamGetCaptureInfo_v3((CUstream)branch, &status, NULL, NULL,
                                     &observed, &observed_data, &count));
        ASSERT(status == CU_STREAM_CAPTURE_STATUS_ACTIVE && count == 1);
        CUgraphNode branch_node = observed[0];
        DR(cuStreamUpdateCaptureDependencies_v2(driver_stream, &branch_node,
            &programmatic, 1, CU_STREAM_ADD_CAPTURE_DEPENDENCIES));
        if (connect_edge)
            DR(cuLaunchKernel(kernel, (Elements + Threads - 1) / Threads, 1, 1,
                              Threads, 1, 1, 0, driver_stream, arguments, NULL));
        ASSERT(cuStreamEndCapture(driver_stream, &graph) ==
               CUDA_ERROR_STREAM_CAPTURE_UNJOINED && !graph);
    }
    RT(cudaEventDestroy(fork_event));
    puts("PASS programmatic capture dependencies require a full branch join");
}

static void run_capture_dependency_detach_case(
    cudaStream_t origin, cudaStream_t first_branch, cudaStream_t second_branch,
    uint32_t *device, bool clear_frontier, bool capture_future_work)
{
    cudaEvent_t fork_event, first_branch_tail, joined_tail;
    RT(cudaEventCreateWithFlags(&fork_event, cudaEventDisableTiming));
    RT(cudaEventCreateWithFlags(&first_branch_tail, cudaEventDisableTiming));
    RT(cudaEventCreateWithFlags(&joined_tail, cudaEventDisableTiming));

    RT(cudaStreamBeginCapture(origin, cudaStreamCaptureModeThreadLocal));
    RT(cudaMemsetAsync(device, 0x31, sizeof(*device), origin));
    RT(cudaEventRecord(fork_event, origin));
    RT(cudaStreamWaitEvent(first_branch, fork_event, 0));
    RT(cudaMemsetAsync(device, 0x42, sizeof(*device), first_branch));
    RT(cudaEventRecord(first_branch_tail, first_branch));
    RT(cudaStreamWaitEvent(second_branch, first_branch_tail, 0));
    RT(cudaMemsetAsync(device, 0x53, sizeof(*device), first_branch));
    RT(cudaEventRecord(joined_tail, first_branch));
    RT(cudaStreamWaitEvent(origin, joined_tail, 0));

    enum cudaStreamCaptureStatus status;
    const cudaGraphNode_t *frontier = NULL;
    size_t count = 0;
    RT(cudaStreamGetCaptureInfo(origin, &status, NULL, NULL, &frontier, &count));
    ASSERT(status == cudaStreamCaptureStatusActive && count == 2 && frontier);
    const cudaGraphNode_t retained_origin_node = frontier[0];
    if (clear_frontier) {
        RT(cudaStreamUpdateCaptureDependencies(origin, NULL, 0,
                                               cudaStreamSetCaptureDependencies));
    } else {
        cudaGraphNode_t retained[] = {retained_origin_node};
        RT(cudaStreamUpdateCaptureDependencies(origin, retained, 1,
                                               cudaStreamSetCaptureDependencies));
    }
    RT(cudaStreamGetCaptureInfo(origin, &status, NULL, NULL, &frontier, &count));
    ASSERT(status == cudaStreamCaptureStatusActive &&
           count == (clear_frontier ? 0u : 1u));
    if (!clear_frontier)
        ASSERT(frontier[0] == retained_origin_node);

    if (capture_future_work)
        RT(cudaMemsetAsync(device, 0x64, sizeof(*device), first_branch));
    cudaGraph_t graph = NULL;
    const cudaError_t end_result = cudaStreamEndCapture(origin, &graph);
    if (capture_future_work) {
        ASSERT(end_result == cudaErrorStreamCaptureUnjoined && graph == NULL);
    } else {
        ASSERT(end_result == cudaSuccess && graph);
        size_t node_count = 0;
        RT(cudaGraphGetNodes(graph, NULL, &node_count));
        ASSERT(node_count == 3);
        cudaGraphExec_t exec;
        RT(cudaGraphInstantiate(&exec, graph, 0));
        uint32_t actual[2] = {0};
        RT(cudaMemsetAsync(device, 0x79, sizeof(actual), origin));
        RT(cudaGraphLaunch(exec, origin));
        RT(cudaStreamSynchronize(origin));
        RT(cudaMemcpy(actual, device, sizeof(actual), cudaMemcpyDeviceToHost));
        ASSERT(actual[0] == UINT32_C(0x53535353) &&
               actual[1] == UINT32_C(0x79797979));
        RT(cudaGraphExecDestroy(exec));
        RT(cudaGraphDestroy(graph));
    }

    RT(cudaEventDestroy(joined_tail));
    RT(cudaEventDestroy(first_branch_tail));
    RT(cudaEventDestroy(fork_event));
}

static void check_capture_dependency_set_detaches(cudaStream_t origin,
                                                   uint32_t *device)
{
    cudaStream_t first_branch, second_branch;
    RT(cudaStreamCreateWithFlags(&first_branch, cudaStreamNonBlocking));
    RT(cudaStreamCreateWithFlags(&second_branch, cudaStreamNonBlocking));

    /* Empty SET keeps the removed tail and its ancestors exempt from UNJOINED. */
    run_capture_dependency_detach_case(origin, first_branch, second_branch,
                                       device, true, false);
    /* Work captured after the removed tail is not covered by that exemption. */
    run_capture_dependency_detach_case(origin, first_branch, second_branch,
                                       device, false, true);

    /* Clearing a participant's dependencies cannot join a different branch
     * that still has an ancestor of the cleared dependency pending. */
    cudaEvent_t fork_event, branch_event;
    RT(cudaEventCreateWithFlags(&fork_event, cudaEventDisableTiming));
    RT(cudaEventCreateWithFlags(&branch_event, cudaEventDisableTiming));
    RT(cudaStreamBeginCapture(origin, cudaStreamCaptureModeThreadLocal));
    RT(cudaMemsetAsync(device, 0x11, sizeof(*device), origin));
    RT(cudaEventRecord(fork_event, origin));
    RT(cudaStreamWaitEvent(first_branch, fork_event, 0));
    RT(cudaMemsetAsync(device, 0x22, sizeof(*device), first_branch));
    RT(cudaEventRecord(branch_event, first_branch));
    RT(cudaStreamWaitEvent(second_branch, branch_event, 0));
    RT(cudaMemsetAsync(device, 0x33, sizeof(*device), first_branch));
    RT(cudaStreamUpdateCaptureDependencies(first_branch, NULL, 0,
                                           cudaStreamSetCaptureDependencies));
    cudaGraph_t graph = NULL;
    ASSERT(cudaStreamEndCapture(origin, &graph) == cudaErrorStreamCaptureUnjoined &&
           graph == NULL);
    RT(cudaEventDestroy(branch_event));
    RT(cudaEventDestroy(fork_event));

    RT(cudaStreamDestroy(second_branch));
    RT(cudaStreamDestroy(first_branch));
    puts("PASS stream dependency SET detached ancestors, guarded GPU replay and future-work rejection");
}

static void check_explicit_event_nodes(cudaStream_t stream)
{
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cudaEvent_t start, source, graph_event, exec_event;
    cudaGraphNode_t start_node, record_node, wait_node;
    RT(cudaGraphCreate(&graph, 0));
    RT(cudaEventCreate(&start));
    RT(cudaEventCreate(&source));
    RT(cudaEventCreate(&graph_event));
    RT(cudaEventCreate(&exec_event));

    RT(cudaGraphAddEventRecordNode(&start_node, graph, NULL, 0, start));
    RT(cudaGraphAddEventRecordNode(&record_node, graph, &start_node, 1, source));
    RT(cudaGraphAddEventWaitNode(&wait_node, graph, &record_node, 1, source));
    cudaGraphNode_t nodes[] = {start_node, record_node, wait_node};
    const enum cudaGraphNodeType types[] = {
        cudaGraphNodeTypeEventRecord, cudaGraphNodeTypeEventRecord,
        cudaGraphNodeTypeWaitEvent
    };
    for (size_t i = 0; i < sizeof(nodes) / sizeof(nodes[0]); ++i) {
        enum cudaGraphNodeType type;
        RT(cudaGraphNodeGetType(nodes[i], &type));
        ASSERT(type == types[i]);
    }

    cudaEvent_t observed = NULL;
    RT(cudaGraphEventRecordNodeGetEvent(record_node, &observed));
    ASSERT(observed == source);
    RT(cudaGraphEventWaitNodeGetEvent(wait_node, &observed));
    ASSERT(observed == source);
    observed = (cudaEvent_t)(uintptr_t)1;
    ASSERT(cudaGraphEventRecordNodeGetEvent(wait_node, &observed) == cudaErrorInvalidValue);
    ASSERT(observed == (cudaEvent_t)(uintptr_t)1);

    RT(cudaGraphEventRecordNodeSetEvent(record_node, graph_event));
    RT(cudaGraphEventWaitNodeSetEvent(wait_node, graph_event));
    RT(cudaGraphEventRecordNodeGetEvent(record_node, &observed));
    ASSERT(observed == graph_event);
    RT(cudaGraphEventWaitNodeGetEvent(wait_node, &observed));
    ASSERT(observed == graph_event);
    RT(cudaGraphInstantiateWithFlags(&exec, graph, 0));

    /* Updating source nodes after instantiation leaves the executable's
     * event selection unchanged. */
    RT(cudaGraphEventRecordNodeSetEvent(record_node, source));
    RT(cudaGraphEventWaitNodeSetEvent(wait_node, source));
    RT(cudaGraphLaunch(exec, stream));
    RT(cudaEventSynchronize(graph_event));
    float elapsed = -1.0f;
    RT(cudaEventElapsedTime(&elapsed, start, graph_event));
    ASSERT(elapsed > 0.0f);
    ASSERT(cudaEventElapsedTime(&elapsed, start, source) == cudaErrorInvalidResourceHandle);

    RT(cudaGraphExecEventRecordNodeSetEvent(exec, record_node, exec_event));
    RT(cudaGraphExecEventWaitNodeSetEvent(exec, wait_node, exec_event));
    RT(cudaGraphLaunch(exec, stream));
    RT(cudaEventSynchronize(exec_event));
    RT(cudaEventElapsedTime(&elapsed, start, exec_event));
    ASSERT(elapsed > 0.0f);
    RT(cudaGraphEventRecordNodeGetEvent(record_node, &observed));
    ASSERT(observed == source);

    RT(cudaGraphExecDestroy(exec));
    RT(cudaGraphDestroy(graph));
    RT(cudaEventDestroy(exec_event));
    RT(cudaEventDestroy(graph_event));
    RT(cudaEventDestroy(source));
    RT(cudaEventDestroy(start));
    puts("PASS CUDA Graph event record/wait nodes, typed accessors, source snapshot and executable event updates");
}

static void check_external_event_capture(cudaStream_t stream)
{
    uint32_t *device;
    uint32_t *actual;
    cudaStream_t producer;
    RT(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
    RT(cudaMalloc((void **)&device, 3 * sizeof(*device)));
    RT(cudaMallocHost((void **)&actual, 3 * sizeof(*actual)));
    RT(cudaMemset(device, 0x6d, 3 * sizeof(*device)));
    cudaEvent_t ready, start, event;
    RT(cudaEventCreate(&ready));
    RT(cudaEventCreate(&start));
    RT(cudaEventCreate(&event));

    ASSERT(cudaEventRecordWithFlags(event, stream, cudaEventRecordExternal) ==
           cudaErrorInvalidValue);
    ASSERT(cudaStreamWaitEvent(stream, event, cudaEventWaitExternal) ==
           cudaErrorInvalidValue);
    (void)cudaGetLastError();

    RT(cudaStreamBeginCapture(producer, cudaStreamCaptureModeThreadLocal));
    RT(cudaEventRecordWithFlags(ready, producer, cudaEventRecordExternal));
    RT(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    RT(cudaStreamWaitEvent(stream, ready, cudaEventWaitExternal));
    RT(cudaEventRecordWithFlags(start, stream, cudaEventRecordExternal));
    RT(cudaMemcpyAsync(device + 1, device, sizeof(*device), cudaMemcpyDeviceToDevice, stream));
    RT(cudaEventRecordWithFlags(event, stream, cudaEventRecordExternal));
    cudaGraph_t graph, producer_graph;
    RT(cudaStreamEndCapture(stream, &graph));
    RT(cudaStreamEndCapture(producer, &producer_graph));
    size_t producer_nodes = 0;
    RT(cudaGraphGetNodes(producer_graph, NULL, &producer_nodes));
    ASSERT(producer_nodes == 1);

    cudaGraphNode_t nodes[4];
    size_t count = 0;
    RT(cudaGraphGetNodes(graph, NULL, &count));
    ASSERT(count == 4);
    RT(cudaGraphGetNodes(graph, nodes, &count));
    const enum cudaGraphNodeType expected[] = {
        cudaGraphNodeTypeWaitEvent, cudaGraphNodeTypeEventRecord,
        cudaGraphNodeTypeMemcpy, cudaGraphNodeTypeEventRecord
    };
    cudaEvent_t observed;
    RT(cudaGraphEventWaitNodeGetEvent(nodes[0], &observed));
    ASSERT(observed == ready);
    RT(cudaGraphEventRecordNodeGetEvent(nodes[3], &observed));
    ASSERT(observed == event);
    for (size_t i = 0; i < count; ++i) {
        enum cudaGraphNodeType type;
        RT(cudaGraphNodeGetType(nodes[i], &type));
        ASSERT(type == expected[i]);
    }

    cudaGraphExec_t exec, producer_exec;
    RT(cudaGraphInstantiateWithFlags(&exec, graph, 0));
    RT(cudaGraphInstantiateWithFlags(&producer_exec, producer_graph, 0));
    RT(cudaGraphDestroy(graph));
    RT(cudaGraphDestroy(producer_graph));
    float elapsed[2];
    const unsigned char patterns[] = {0x3c, 0x56};
    for (size_t pass = 0; pass < sizeof(patterns); ++pass) {
        RT(cudaMemsetAsync(device, patterns[pass], sizeof(*device), producer));
        if (pass == 0)
            RT(cudaEventRecord(ready, producer));
        else
            RT(cudaGraphLaunch(producer_exec, producer));
        RT(cudaGraphLaunch(exec, stream));
        RT(cudaStreamWaitEvent(producer, event, 0));
        RT(cudaMemcpyAsync(actual, device, 3 * sizeof(*actual), cudaMemcpyDeviceToHost, producer));
        RT(cudaStreamSynchronize(producer));
        const uint32_t expected_value = UINT32_C(0x01010101) * patterns[pass];
        ASSERT(actual[0] == expected_value && actual[1] == expected_value &&
               actual[2] == 0x6d6d6d6du);

        float since_ready;
        RT(cudaEventElapsedTime(&since_ready, ready, start));
        RT(cudaEventElapsedTime(&elapsed[pass], start, event));
        ASSERT(since_ready > 0.0f && elapsed[pass] > 0.0f);
    }
    RT(cudaGraphExecDestroy(exec));
    RT(cudaGraphExecDestroy(producer_exec));
    RT(cudaEventDestroy(event));
    RT(cudaEventDestroy(start));
    RT(cudaEventDestroy(ready));
    RT(cudaFreeHost(actual));
    RT(cudaFree(device));
    RT(cudaStreamDestroy(producer));
    printf("PASS CUDA external event record/wait capture, cross-stream results and guards, "
           "two replay GPU intervals %.6f / %.6f ms\n", elapsed[0], elapsed[1]);
}

static void check_stale_event_preflight(cudaStream_t stream)
{
    uint32_t *device;
    RT(cudaMalloc((void **)&device, sizeof(*device)));
    RT(cudaMemset(device, 0x6d, sizeof(*device)));
    cudaEvent_t event;
    RT(cudaEventCreate(&event));
    RT(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    RT(cudaMemsetAsync(device, 0x77, sizeof(*device), stream));
    RT(cudaEventRecordWithFlags(event, stream, cudaEventRecordExternal));
    RT(cudaMemsetAsync(device, 0x11, sizeof(*device), stream));
    cudaGraph_t graph;
    RT(cudaStreamEndCapture(stream, &graph));
    cudaGraphExec_t exec;
    RT(cudaGraphInstantiateWithFlags(&exec, graph, 0));
    cudaGraphNode_t nodes[3];
    size_t count = 3;
    RT(cudaGraphGetNodes(graph, nodes, &count));
    ASSERT(count == 3);
    RT(cudaEventDestroy(event));

    cudaGraphExecUpdateResultInfo update;
    ASSERT(cudaGraphExecUpdate(exec, graph, &update) == cudaErrorGraphExecUpdateFailure);
    ASSERT(update.result == cudaGraphExecUpdateErrorParametersChanged && update.errorNode == nodes[1]);
    ASSERT(cudaGraphLaunch(exec, stream) == cudaErrorInvalidResourceHandle);
    uint32_t actual;
    RT(cudaMemcpy(&actual, device, sizeof(actual), cudaMemcpyDeviceToHost));
    ASSERT(actual == 0x6d6d6d6du);

    RT(cudaEventCreate(&event));
    RT(cudaGraphEventRecordNodeSetEvent(nodes[1], event));
    RT(cudaGraphExecUpdate(exec, graph, &update));
    ASSERT(update.result == cudaGraphExecUpdateSuccess);
    RT(cudaGraphLaunch(exec, stream));
    RT(cudaStreamSynchronize(stream));
    RT(cudaMemcpy(&actual, device, sizeof(actual), cudaMemcpyDeviceToHost));
    ASSERT(actual == 0x11111111u);
    RT(cudaGraphExecDestroy(exec));
    RT(cudaGraphDestroy(graph));
    RT(cudaEventDestroy(event));
    RT(cudaFree(device));
    (void)cudaGetLastError();
    puts("PASS CUDA Graph stale event rejected before submitting any nodes, event replacement recovers");
}

typedef CUresult (*BeginCapture)(CUstream, CUstreamCaptureMode);
typedef CUresult (*CaptureInfo)(CUstream, CUstreamCaptureStatus *, unsigned long long *,
                                CUgraph *, const CUgraphNode **, const CUgraphEdgeData **, size_t *);
typedef CUresult (*EndCapture)(CUstream, CUgraph *);
typedef CUresult (*UpdateCapture)(CUstream, CUgraphNode *, const CUgraphEdgeData *,
                                  size_t, unsigned int);

static void check_driver_ptds(uint32_t *device)
{
    void *address;
    CUdriverProcAddressQueryResult found;
    DR(cuGetProcAddress("cuStreamBeginCapture", &address, 12090,
                        CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM, &found));
    ASSERT(address && found == CU_GET_PROC_ADDRESS_SUCCESS);
    BeginCapture begin = (BeginCapture)address;
    DR(cuGetProcAddress("cuStreamGetCaptureInfo", &address, 12090,
                        CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM, &found));
    ASSERT(address && found == CU_GET_PROC_ADDRESS_SUCCESS);
    CaptureInfo info = (CaptureInfo)address;
    DR(cuGetProcAddress("cuStreamEndCapture", &address, 12090,
                        CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM, &found));
    ASSERT(address && found == CU_GET_PROC_ADDRESS_SUCCESS);
    EndCapture end = (EndCapture)address;
    DR(cuGetProcAddress("cuStreamUpdateCaptureDependencies", &address, 12090,
                        CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM, &found));
    ASSERT(address && found == CU_GET_PROC_ADDRESS_SUCCESS);
    UpdateCapture update = (UpdateCapture)address;

    DR(begin(NULL, CU_STREAM_CAPTURE_MODE_RELAXED));
    DR(cuMemsetD8Async((CUdeviceptr)(uintptr_t)device, 0, vector_bytes, CU_STREAM_PER_THREAD));
    CUstreamCaptureStatus status;
    CUgraph graph;
    size_t count;
    const CUgraphNode *dependencies;
    const CUgraphEdgeData *edges;
    DR(info(NULL, &status, NULL, &graph, &dependencies, &edges, &count));
    ASSERT(status == CU_STREAM_CAPTURE_STATUS_ACTIVE && count == 1 && dependencies && edges);
    const CUgraphEdgeData zero = {0};
    ASSERT(memcmp(edges, &zero, sizeof(zero)) == 0);
    DR(update(NULL, NULL, NULL, 0, CU_STREAM_SET_CAPTURE_DEPENDENCIES));
    DR(info(NULL, &status, NULL, NULL, &dependencies, &edges, &count));
    ASSERT(status == CU_STREAM_CAPTURE_STATUS_ACTIVE && count == 0);
    DR(end(NULL, &graph));
    CUgraphExec exec;
    DR(cuGraphInstantiate(&exec, graph, 0));
    DR(cuGraphDestroy(graph));
    DR(cuGraphLaunch(exec, CU_STREAM_PER_THREAD));
    DR(cuGraphExecDestroy(exec));
    DR(cuStreamSynchronize(CU_STREAM_PER_THREAD));
    puts("PASS CUDA 12.9 Driver lookup, per-thread default capture, and graph execution");
}

int main(int argc, char **argv)
{
    ASSERT(argc == 2);
    uint32_t *d_a, *d_b, *d_output, *d_stage, *a, *b, *output;
    RT(cudaMalloc((void **)&d_a, vector_bytes));
    RT(cudaMalloc((void **)&d_b, vector_bytes));
    RT(cudaMalloc((void **)&d_output, guard_bytes));
    RT(cudaMalloc((void **)&d_stage, guard_bytes));
    RT(cudaMallocHost((void **)&a, vector_bytes));
    RT(cudaMallocHost((void **)&b, vector_bytes));
    RT(cudaMallocHost((void **)&output, guard_bytes));
    memset(output, 0, guard_bytes);
    RT(cudaMemset(d_output, 0x6d, guard_bytes));

    CUmodule module;
    CUfunction kernel;
    DR(cuModuleLoad(&module, argv[1]));
    DR(cuModuleGetFunction(&kernel, module, "vector_add"));
    cudaStream_t origin, branch;
    cudaEvent_t fork_event, join_event, replay_done;
    RT(cudaStreamCreateWithFlags(&origin, cudaStreamNonBlocking));
    RT(cudaStreamCreateWithFlags(&branch, cudaStreamNonBlocking));
    RT(cudaEventCreateWithFlags(&fork_event, cudaEventDisableTiming));
    RT(cudaEventCreateWithFlags(&join_event, cudaEventDisableTiming));
    RT(cudaEventCreateWithFlags(&replay_done, cudaEventDisableTiming));

    RT(cudaStreamBeginCapture(origin, cudaStreamCaptureModeGlobal));
    RT(cudaMemcpyAsync(d_a, a, vector_bytes, cudaMemcpyHostToDevice, origin));
    RT(cudaEventRecord(fork_event, origin));
    RT(cudaStreamWaitEvent(branch, fork_event, 0));
    enum cudaStreamCaptureStatus status;
    unsigned long long origin_id = 0, branch_id = 0;
    size_t count = 0;
    const cudaGraphNode_t *dependencies;
    cudaGraph_t graph = NULL, observed = NULL;
    RT(cudaStreamGetCaptureInfo(origin, &status, &origin_id, &observed, &dependencies, &count));
    ASSERT(status == cudaStreamCaptureStatusActive && origin_id && observed && count == 1);
    cudaGraphNode_t fork = dependencies[0];
    RT(cudaStreamGetCaptureInfo(branch, &status, &branch_id, NULL, &dependencies, &count));
    ASSERT(status == cudaStreamCaptureStatusActive && branch_id == origin_id &&
           count == 1 && dependencies[0] == fork);
    RT(cudaMemcpyAsync(d_b, b, vector_bytes, cudaMemcpyHostToDevice, branch));
    RT(cudaEventRecord(join_event, branch));
    RT(cudaMemsetAsync(d_output, 0xa5, guard_bytes, origin));
    RT(cudaStreamWaitEvent(origin, join_event, 0));
    RT(cudaStreamGetCaptureInfo(origin, &status, NULL, NULL, &dependencies, &count));
    ASSERT(count == 2);

    unsigned length = Elements;
    CUdeviceptr A = (CUdeviceptr)(uintptr_t)d_a;
    CUdeviceptr B = (CUdeviceptr)(uintptr_t)d_b;
    CUdeviceptr C = (CUdeviceptr)(uintptr_t)(d_output + 1);
    void *args[] = {&A, &B, &C, &length};
    DR(cuLaunchKernel(kernel, (Elements + Threads - 1) / Threads, 1, 1,
                      Threads, 1, 1, 0, origin, args, NULL));
    RT(cudaStreamGetCaptureInfo(origin, &status, NULL, NULL, &dependencies, &count));
    ASSERT(count == 1);
    cudaGraphNode_t join = dependencies[0];
    A = B = C = 0;
    length = 0;
    RT(cudaMemcpyAsync(d_stage, d_output, guard_bytes, cudaMemcpyDeviceToDevice, origin));
    RT(cudaMemcpyAsync(output, d_stage, guard_bytes, cudaMemcpyDeviceToHost, origin));
    RT(cudaStreamGetCaptureInfo(origin, &status, NULL, NULL, &dependencies, &count));
    ASSERT(count == 1);
    cudaGraphNode_t last = dependencies[0];
    RT(cudaStreamEndCapture(origin, &graph));
    ASSERT(graph == observed);
    RT(cudaStreamIsCapturing(branch, &status));
    ASSERT(status == cudaStreamCaptureStatusNone);
    RT(cudaStreamSynchronize(origin));
    for (size_t i = 0; i < Capacity; ++i)
        ASSERT(output[i] == 0);
    uint32_t unchanged;
    RT(cudaMemcpy(&unchanged, d_output, sizeof(unchanged), cudaMemcpyDeviceToHost));
    ASSERT(unchanged == 0x6d6d6d6du);

    cudaGraphNode_t finish;
    RT(cudaGraphAddEmptyNode(&finish, graph, &last, 1));
    check_edges(graph, fork, join, finish);
    cudaGraphExec_t exec;
    RT(cudaGraphInstantiate(&exec, graph, 0));
    RT(cudaGraphDestroy(graph));
    RT(cudaEventDestroy(fork_event));
    RT(cudaEventDestroy(join_event));

    for (int run = 0; run < 2; ++run) {
        for (size_t i = 0; i < Elements; ++i) {
            a[i] = 0xffff0001u + (uint32_t)i * 2654435761u + (uint32_t)run;
            b[i] = ((uint32_t)i ^ (0x87654321u + (uint32_t)run)) * 17u;
        }
        cudaStream_t launch = run ? cudaStreamLegacy : branch;
        RT(cudaGraphLaunch(exec, launch));
        RT(cudaEventRecord(replay_done, launch));
        RT(cudaStreamWaitEvent(origin, replay_done, 0));
        RT(cudaStreamSynchronize(origin));
        check_values(output, a, b);
    }
    puts("PASS CUDA Graph two replays, 258 results, guard words, seven DAG nodes and seven edges");

    RT(cudaFree(d_stage));
    RT(cudaMemset(d_output, 0x6d, guard_bytes));
    memset(output, 0, guard_bytes);
    ASSERT(cudaGraphLaunch(exec, branch) == cudaErrorInvalidValue);
    uint32_t before;
    RT(cudaMemcpy(&before, d_output, sizeof(before), cudaMemcpyDeviceToHost));
    ASSERT(before == 0x6d6d6d6du && output[1] == 0);
    puts("PASS graph launch rejects freed storage before submitting any node");

    RT(cudaGraphExecDestroy(exec));
    ASSERT(cudaGraphLaunch(exec, branch) == cudaErrorInvalidValue);
    check_capture_errors(origin, branch, replay_done, d_a);
    check_explicit_event_nodes(origin);
    check_external_event_capture(origin);
    check_stale_event_preflight(origin);
    check_driver_ptds(d_a);
    check_update(origin, d_a);
    check_driver_dependency_mutation(origin, d_a);
    check_driver_edge_annotations(kernel, origin, d_a, d_b, d_output + 1);
    check_stream_update_capture_dependencies(kernel, origin, branch, d_a, d_b, d_output + 1);
    check_capture_dependency_set_detaches(origin, d_a);

    RT(cudaEventDestroy(replay_done));
    RT(cudaStreamDestroy(branch));
    RT(cudaStreamDestroy(origin));
    DR(cuModuleUnload(module));
    RT(cudaFreeHost(output));
    RT(cudaFreeHost(b));
    RT(cudaFreeHost(a));
    RT(cudaFree(d_output));
    RT(cudaFree(d_b));
    RT(cudaFree(d_a));
    return 0;
}
