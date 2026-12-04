#include <cuda.h>
#include <cuda_runtime_api.h>

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ASSERT(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); \
        exit(1); \
    } \
} while (0)

#define DR(call) do { \
    CUresult result_ = (call); \
    if (result_ != CUDA_SUCCESS) { \
        const char *name_ = NULL; \
        (void)cuGetErrorName(result_, &name_); \
        fprintf(stderr, "%s:%d: %s returned %s (%d)\n", __FILE__, __LINE__, \
                #call, name_ ? name_ : "CUDA Driver error", (int)result_); \
        exit(1); \
    } \
} while (0)

#define RT(call) do { \
    cudaError_t result_ = (call); \
    if (result_ != cudaSuccess) { \
        fprintf(stderr, "%s:%d: %s returned %s (%d)\n", __FILE__, __LINE__, \
                #call, cudaGetErrorName(result_), (int)result_); \
        exit(1); \
    } \
} while (0)

static CUgraphNode capture_tail(CUstream stream, CUgraph expected_graph)
{
    CUstreamCaptureStatus status = CU_STREAM_CAPTURE_STATUS_NONE;
    CUgraph graph = NULL;
    const CUgraphNode *dependencies = NULL;
    size_t count = 0;
    DR(cuStreamGetCaptureInfo_v3(stream, &status, NULL, &graph,
                                 &dependencies, NULL, &count));
    ASSERT(status == CU_STREAM_CAPTURE_STATUS_ACTIVE);
    ASSERT(graph == expected_graph && dependencies && count == 1);
    return dependencies[0];
}

static CUgraphNode capture_kernel(CUfunction function, CUstream stream,
                                  CUgraph graph, CUdeviceptr a, CUdeviceptr b,
                                  CUdeviceptr out)
{
    unsigned int count = 1;
    void *arguments[] = {&a, &b, &out, &count};
    DR(cuLaunchKernel(function, 1, 1, 1, 1, 1, 1, 0, stream,
                      arguments, NULL));
    return capture_tail(stream, graph);
}

static void expect_graph(CUgraph graph, const CUgraphNode *expected_nodes,
                         const CUgraphNode *expected_from,
                         const CUgraphNode *expected_to,
                         size_t expected_node_count,
                         size_t expected_edge_count)
{
    CUgraphNode nodes[16], from[16], to[16];
    CUgraphEdgeData edge_data[16];
    size_t node_count = 0;
    DR(cuGraphGetNodes(graph, NULL, &node_count));
    ASSERT(node_count == expected_node_count && node_count <= 16);
    node_count = 16;
    DR(cuGraphGetNodes(graph, nodes, &node_count));
    ASSERT(node_count == expected_node_count);

    size_t kernel_count = 0, memset_count = 0, empty_count = 0;
    for (size_t i = 0; i < node_count; ++i) {
        CUgraphNodeType type;
        DR(cuGraphNodeGetType(nodes[i], &type));
        kernel_count += type == CU_GRAPH_NODE_TYPE_KERNEL;
        memset_count += type == CU_GRAPH_NODE_TYPE_MEMSET;
        empty_count += type == CU_GRAPH_NODE_TYPE_EMPTY;
        bool known = false;
        for (size_t j = 0; j < expected_node_count; ++j)
            known |= nodes[i] == expected_nodes[j];
        ASSERT(known);
    }
    ASSERT(kernel_count == 2 && memset_count == 5 && empty_count == 1);

    size_t edge_count = 16;
    DR(cuGraphGetEdges_v2(graph, from, to, edge_data, &edge_count));
    ASSERT(edge_count == expected_edge_count && edge_count <= 16);
    const CUgraphEdgeData zero = {0};
    bool found[16] = {false};
    for (size_t i = 0; i < edge_count; ++i) {
        ASSERT(memcmp(&edge_data[i], &zero, sizeof(zero)) == 0);
        bool matched = false;
        for (size_t j = 0; j < expected_edge_count; ++j) {
            if (from[i] == expected_from[j] && to[i] == expected_to[j]) {
                ASSERT(!found[j]);
                found[j] = true;
                matched = true;
            }
        }
        ASSERT(matched);
    }
    for (size_t i = 0; i < expected_edge_count; ++i)
        ASSERT(found[i]);
}

static void expect_memset(CUgraphNode node, unsigned int element_size,
                          size_t width, unsigned int value)
{
    CUDA_MEMSET_NODE_PARAMS params;
    memset(&params, 0xa5, sizeof(params));
    DR(cuGraphMemsetNodeGetParams(node, &params));
    ASSERT(params.elementSize == element_size && params.width == width &&
           params.height == 1 && params.value == value);
}

int main(int argc, char **argv)
{
    ASSERT(argc == 2);
    RT(cudaSetDevice(0));

    CUcontext context = NULL;
    DR(cuCtxGetCurrent(&context));
    ASSERT(context);

    uint32_t host_a[] = {7, 13};
    uint32_t host_b[] = {11, 29};
    uint32_t host_out[2] = {0, 0};
    unsigned char host_fills[24] = {0};
    uint32_t *device_a = NULL, *device_b = NULL, *device_out = NULL;
    unsigned char *device_fills = NULL;
    RT(cudaMalloc((void **)&device_a, sizeof(host_a)));
    RT(cudaMalloc((void **)&device_b, sizeof(host_b)));
    RT(cudaMalloc((void **)&device_out, sizeof(host_out)));
    RT(cudaMalloc((void **)&device_fills, sizeof(host_fills)));
    RT(cudaMemcpy(device_a, host_a, sizeof(host_a), cudaMemcpyHostToDevice));
    RT(cudaMemcpy(device_b, host_b, sizeof(host_b), cudaMemcpyHostToDevice));
    RT(cudaMemset(device_out, 0, sizeof(host_out)));
    RT(cudaMemset(device_fills, 0, sizeof(host_fills)));

    CUmodule module = NULL;
    CUfunction kernel = NULL;
    DR(cuModuleLoad(&module, argv[1]));
    DR(cuModuleGetFunction(&kernel, module, "vector_add"));

    CUstream stream = NULL;
    DR(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
    CUgraph graph = NULL;
    DR(cuGraphCreate(&graph, 0));
    CUgraphNode root = NULL;
    DR(cuGraphAddEmptyNode(&root, graph, NULL, 0));

    /* Success-path coverage only: CUDA 12.9.1 documents capture into a caller
     * graph, but does not specify whether that graph survives failed EndCapture. */
    CUgraphNode first_dependency = root;
    DR(cuStreamBeginCaptureToGraph(stream, graph, &first_dependency, NULL, 1,
                                   CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
    CUgraphNode first_kernel = capture_kernel(
        kernel, stream, graph, (CUdeviceptr)(uintptr_t)device_a,
        (CUdeviceptr)(uintptr_t)device_b,
        (CUdeviceptr)(uintptr_t)device_out);
    CUgraphNode fill_d8 = NULL, fill_d16 = NULL, fill_d32 = NULL;
    DR(cuMemsetD8Async((CUdeviceptr)(uintptr_t)device_fills, 0xa5, 4, stream));
    fill_d8 = capture_tail(stream, graph);
    DR(cuMemsetD16Async((CUdeviceptr)(uintptr_t)(device_fills + 4), 0x1234, 2,
                        stream));
    fill_d16 = capture_tail(stream, graph);
    DR(cuMemsetD32Async((CUdeviceptr)(uintptr_t)(device_fills + 8),
                        0x89abcdefu, 2, stream));
    fill_d32 = capture_tail(stream, graph);

    CUgraph captured = NULL;
    DR(cuStreamEndCapture(stream, &captured));
    ASSERT(captured == graph);
    expect_memset(fill_d8, 1, 4, 0xa5);
    expect_memset(fill_d16, 2, 2, 0x1234);
    expect_memset(fill_d32, 4, 2, 0x89abcdefu);

    /* Reuse the same caller-owned graph for a Runtime API capture. */
    cudaGraphNode_t runtime_dependency = (cudaGraphNode_t)fill_d32;
    RT(cudaStreamBeginCaptureToGraph(
        stream, (cudaGraph_t)graph, &runtime_dependency, NULL, 1,
        cudaStreamCaptureModeThreadLocal));
    CUgraphNode second_kernel = capture_kernel(
        kernel, stream, graph, (CUdeviceptr)(uintptr_t)(device_a + 1),
        (CUdeviceptr)(uintptr_t)(device_b + 1),
        (CUdeviceptr)(uintptr_t)(device_out + 1));
    RT(cudaMemsetAsync(device_fills + 16, 0x5c, 4, stream));
    CUgraphNode runtime_fill = capture_tail(stream, graph);
    DR(cuMemsetD32Async((CUdeviceptr)(uintptr_t)(device_fills + 20),
                        0x76543210u, 1, stream));
    CUgraphNode final_fill = capture_tail(stream, graph);
    cudaGraph_t runtime_captured = NULL;
    RT(cudaStreamEndCapture(stream, &runtime_captured));
    ASSERT(runtime_captured == (cudaGraph_t)graph);
    expect_memset(runtime_fill, 1, 4, 0x5c);
    expect_memset(final_fill, 4, 1, 0x76543210u);

    CUgraphNode expected_nodes[] = {root, first_kernel, fill_d8, fill_d16,
                                    fill_d32, second_kernel, runtime_fill,
                                    final_fill};
    CUgraphNode expected_from[] = {root, first_kernel, fill_d8, fill_d16,
                                   fill_d32, second_kernel, runtime_fill};
    CUgraphNode expected_to[] = {first_kernel, fill_d8, fill_d16, fill_d32,
                                 second_kernel, runtime_fill, final_fill};
    expect_graph(graph, expected_nodes, expected_from, expected_to, 8, 7);

    CUgraphExec exec = NULL;
    DR(cuGraphInstantiateWithFlags(&exec, graph, 0));
    DR(cuGraphDestroy(graph));
    DR(cuGraphLaunch(exec, stream));
    DR(cuStreamSynchronize(stream));
    RT(cudaMemcpy(host_out, device_out, sizeof(host_out), cudaMemcpyDeviceToHost));
    RT(cudaMemcpy(host_fills, device_fills, sizeof(host_fills),
                  cudaMemcpyDeviceToHost));
    ASSERT(host_out[0] == 18 && host_out[1] == 42);

    unsigned char expected_fills[24] = {
        0xa5, 0xa5, 0xa5, 0xa5,
        0x34, 0x12, 0x34, 0x12,
        0xef, 0xcd, 0xab, 0x89,
        0xef, 0xcd, 0xab, 0x89,
        0x5c, 0x5c, 0x5c, 0x5c,
        0x10, 0x32, 0x54, 0x76,
    };
    ASSERT(memcmp(host_fills, expected_fills, sizeof(expected_fills)) == 0);

    DR(cuGraphExecDestroy(exec));
    DR(cuStreamDestroy(stream));
    DR(cuModuleUnload(module));
    RT(cudaFree(device_fills));
    RT(cudaFree(device_out));
    RT(cudaFree(device_b));
    RT(cudaFree(device_a));
    puts("PASS Driver/Runtime capture-to-existing-graph append, typed fills, dependencies, returned handle, second capture and executable lifetime");
    return 0;
}
