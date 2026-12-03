#include <cuda.h>
#include <cuda_runtime_api.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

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

static void check_memory_nodes_are_rejected(void)
{
    cudaGraph_t graph = NULL, clone = (cudaGraph_t)(uintptr_t)1;
    cudaGraphNode_t allocation = NULL;
    struct cudaMemAllocNodeParams params = {
        .poolProps = {
            .allocType = cudaMemAllocationTypePinned,
            .location = {cudaMemLocationTypeDevice, 0}
        },
        .bytesize = 256
    };
    RT(cudaGraphCreate(&graph, 0));
    RT(cudaGraphAddMemAllocNode(&allocation, graph, NULL, 0, &params));
    ASSERT(cudaGraphClone(&clone, graph) == cudaErrorInvalidValue);
    ASSERT(clone == NULL);
    RT(cudaGraphDestroy(graph));
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: cuda_graph_clone vector_add.cubin\n");
        return 2;
    }

    int passed = 0;
    CUmodule module = NULL;
    CUfunction function = NULL;
    cudaStream_t stream = NULL;
    cudaGraph_t original = NULL, clone = NULL, grandchild = NULL, unrelated = NULL;
    cudaGraphExec_t executable = NULL;
    void *device_a = NULL, *device_b = NULL, *device_c = NULL;
    const unsigned int a = 17, b = 29, length = 1;
    unsigned int actual = 0;

    RT(cudaMalloc(&device_a, sizeof(a)));
    RT(cudaMalloc(&device_b, sizeof(b)));
    RT(cudaMalloc(&device_c, sizeof(actual)));

    void *address = NULL;
    CUdriverProcAddressQueryResult found = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    DR(cuGetProcAddress("cuGraphClone", &address, 12090,
                        CU_GET_PROC_ADDRESS_DEFAULT, &found));
    ASSERT(address && found == CU_GET_PROC_ADDRESS_SUCCESS);
    address = NULL;
    found = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    DR(cuGetProcAddress("cuGraphNodeFindInClone", &address, 12090,
                        CU_GET_PROC_ADDRESS_DEFAULT, &found));
    ASSERT(address && found == CU_GET_PROC_ADDRESS_SUCCESS);

    RT(cudaMemcpy(device_a, &a, sizeof(a), cudaMemcpyHostToDevice));
    RT(cudaMemcpy(device_b, &b, sizeof(b), cudaMemcpyHostToDevice));
    RT(cudaMemset(device_c, 0, sizeof(actual)));
    DR(cuModuleLoad(&module, argv[1]));
    DR(cuModuleGetFunction(&function, module, "vector_add"));
    RT(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    CUdeviceptr d_a = (CUdeviceptr)(uintptr_t)device_a;
    CUdeviceptr d_b = (CUdeviceptr)(uintptr_t)device_b;
    CUdeviceptr d_c = (CUdeviceptr)(uintptr_t)device_c;
    void *arguments[] = {&d_a, &d_b, &d_c, (void *)&length};
    RT(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    DR(cuLaunchKernel(function, 1, 1, 1, 64, 1, 1, 0, (CUstream)stream,
                      arguments, NULL));
    RT(cudaStreamEndCapture(stream, &original));

    cudaGraphNode_t original_nodes[2] = {NULL, NULL};
    size_t count = 0;
    RT(cudaGraphGetNodes(original, NULL, &count));
    ASSERT(count == 1);
    count = 2;
    RT(cudaGraphGetNodes(original, original_nodes, &count));
    ASSERT(count == 1 && original_nodes[0]);
    RT(cudaGraphAddEmptyNode(&original_nodes[1], original, &original_nodes[0], 1));

    RT(cudaGraphClone(&clone, original));
    ASSERT(clone && clone != original);
    cudaGraphNode_t clone_nodes[2] = {NULL, NULL};
    count = 2;
    RT(cudaGraphGetNodes(clone, clone_nodes, &count));
    ASSERT(count == 2 && clone_nodes[0] && clone_nodes[1]);
    ASSERT(clone_nodes[0] != original_nodes[0] && clone_nodes[1] != original_nodes[1]);

    for (size_t i = 0; i < 2; ++i) {
        cudaGraphNode_t runtime_node = NULL;
        DR(cuGraphNodeFindInClone((CUgraphNode *)&runtime_node,
                                  (CUgraphNode)original_nodes[i], (CUgraph)clone));
        ASSERT(runtime_node == clone_nodes[i]);
        cudaGraphNode_t runtime_mapped = NULL;
        RT(cudaGraphNodeFindInClone(&runtime_mapped, original_nodes[i], clone));
        ASSERT(runtime_mapped == clone_nodes[i]);
    }

    RT(cudaGraphClone(&grandchild, clone));
    cudaGraphNode_t grandchild_nodes[2] = {NULL, NULL};
    count = 2;
    RT(cudaGraphGetNodes(grandchild, grandchild_nodes, &count));
    ASSERT(count == 2 && grandchild_nodes[0] != clone_nodes[0] &&
           grandchild_nodes[1] != clone_nodes[1]);
    for (size_t i = 0; i < 2; ++i) {
        cudaGraphNode_t mapped_grandchild = NULL;
        RT(cudaGraphNodeFindInClone(&mapped_grandchild, clone_nodes[i], grandchild));
        ASSERT(mapped_grandchild == grandchild_nodes[i]);
    }
    cudaGraphNode_t wrong_generation = (cudaGraphNode_t)(uintptr_t)1;
    ASSERT(cudaGraphNodeFindInClone(&wrong_generation, original_nodes[0], grandchild) ==
           cudaErrorInvalidValue);
    ASSERT(wrong_generation == NULL);
    RT(cudaGraphDestroy(grandchild));
    grandchild = NULL;

    enum cudaGraphNodeType type;
    RT(cudaGraphNodeGetType(clone_nodes[0], &type));
    ASSERT(type == cudaGraphNodeTypeKernel);
    RT(cudaGraphNodeGetType(clone_nodes[1], &type));
    ASSERT(type == cudaGraphNodeTypeEmpty);

    cudaGraphNode_t edge_from = NULL, edge_to = NULL;
    count = 1;
    RT(cudaGraphGetEdges(clone, &edge_from, &edge_to, &count));
    ASSERT(count == 1 && edge_from == clone_nodes[0] && edge_to == clone_nodes[1]);

    /* Mutating the source topology cannot alter the clone's copied edge. */
    CUgraphNode source_from = (CUgraphNode)original_nodes[0];
    CUgraphNode source_to = (CUgraphNode)original_nodes[1];
    DR(cuGraphRemoveDependencies((CUgraph)original, &source_from, &source_to, 1));
    DR(cuGraphAddDependencies((CUgraph)original, &source_to, &source_from, 1));
    count = 1;
    RT(cudaGraphGetEdges(clone, &edge_from, &edge_to, &count));
    ASSERT(count == 1 && edge_from == clone_nodes[0] && edge_to == clone_nodes[1]);

    RT(cudaGraphCreate(&unrelated, 0));
    cudaGraphNode_t foreign_node = NULL, mapped = (cudaGraphNode_t)(uintptr_t)1;
    RT(cudaGraphAddEmptyNode(&foreign_node, unrelated, NULL, 0));
    ASSERT(cudaGraphNodeFindInClone(&mapped, foreign_node, clone) == cudaErrorInvalidValue);
    ASSERT(mapped == NULL);
    mapped = (cudaGraphNode_t)(uintptr_t)1;
    ASSERT(cuGraphNodeFindInClone((CUgraphNode *)&mapped, NULL, (CUgraph)clone) ==
           CUDA_ERROR_INVALID_VALUE);
    ASSERT(mapped == NULL);
    RT(cudaGraphDestroy(unrelated));
    unrelated = NULL;

    /* Destroying the source must leave the cloned kernel parameters executable. */
    RT(cudaGraphDestroy(original));
    original = NULL;
    RT(cudaGraphNodeFindInClone(&mapped, original_nodes[0], clone));
    ASSERT(mapped == clone_nodes[0]);
    RT(cudaGraphInstantiateWithFlags(&executable, clone, 0));
    RT(cudaGraphDestroy(clone));
    clone = NULL;
    RT(cudaGraphLaunch(executable, stream));
    RT(cudaStreamSynchronize(stream));
    RT(cudaMemcpy(&actual, device_c, sizeof(actual), cudaMemcpyDeviceToHost));
    ASSERT(actual == a + b);

    RT(cudaGraphExecDestroy(executable));
    executable = NULL;
    check_memory_nodes_are_rejected();
    passed = 1;

    if (stream)
        RT(cudaStreamDestroy(stream));
    if (module)
        DR(cuModuleUnload(module));
    if (device_a)
        RT(cudaFree(device_a));
    if (device_b)
        RT(cudaFree(device_b));
    if (device_c)
        RT(cudaFree(device_c));
    if (passed)
        puts("PASS CUDA Graph clone topology, node mapping, kernel snapshots and memory-node rejection");
    return 0;
}
