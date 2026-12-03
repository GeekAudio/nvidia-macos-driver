#include <cuda.h>
#include <cuda_runtime_api.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef CUresult (*driver_set_enabled_signature)(CUgraphExec, CUgraphNode,
                                                 unsigned int);
typedef CUresult (*driver_get_enabled_signature)(CUgraphExec, CUgraphNode,
                                                 unsigned int *);
typedef cudaError_t (CUDARTAPI *runtime_set_enabled_signature)(
    cudaGraphExec_t, cudaGraphNode_t, unsigned int);
typedef cudaError_t (CUDARTAPI *runtime_get_enabled_signature)(
    cudaGraphExec_t, cudaGraphNode_t, unsigned int *);

_Static_assert(_Generic(&cuGraphNodeSetEnabled,
                        driver_set_enabled_signature: 1, default: 0),
               "CUDA Driver node-enable setter ABI");
_Static_assert(_Generic(&cuGraphNodeGetEnabled,
                        driver_get_enabled_signature: 1, default: 0),
               "CUDA Driver node-enable getter ABI");
_Static_assert(_Generic(&cudaGraphNodeSetEnabled,
                        runtime_set_enabled_signature: 1, default: 0),
               "CUDA Runtime node-enable setter ABI");
_Static_assert(_Generic(&cudaGraphNodeGetEnabled,
                        runtime_get_enabled_signature: 1, default: 0),
               "CUDA Runtime node-enable getter ABI");

#define CHECK_DRIVER(call, expected) do { \
    CUresult actual_ = (call); \
    if (actual_ != (expected)) { \
        fprintf(stderr, "line %d: %s returned %d, expected %d\n", \
                __LINE__, #call, actual_, (expected)); \
        exit(1); \
    } \
} while (0)

#define CHECK_RUNTIME(call) do { \
    cudaError_t actual_ = (call); \
    if (actual_ != cudaSuccess) { \
        fprintf(stderr, "line %d: %s returned %s (%d)\n", __LINE__, #call, \
                cudaGetErrorName(actual_), actual_); \
        exit(1); \
    } \
} while (0)

#define ASSERT(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "line %d: assertion failed: %s\n", \
                __LINE__, #condition); \
        exit(1); \
    } \
} while (0)

enum { ElementCount = 64, Threads = 64 };

static void assert_fill(const uint32_t *values, uint32_t expected)
{
    for (size_t i = 0; i < ElementCount; ++i)
        ASSERT(values[i] == expected);
}

static void assert_sum(const uint32_t *values, const uint32_t *a,
                       const uint32_t *b)
{
    for (size_t i = 0; i < ElementCount; ++i)
        ASSERT(values[i] == a[i] + b[i]);
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: cuda_graph_node_enabled vector_add.sm_86.cubin\n");
        return 2;
    }

    const size_t bytes = ElementCount * sizeof(uint32_t);
    uint32_t host_a[ElementCount], host_b[ElementCount];
    for (size_t i = 0; i < ElementCount; ++i) {
        host_a[i] = (uint32_t)(i + 11);
        host_b[i] = (uint32_t)(3 * i + 5);
    }

    CUmodule module = NULL;
    CUfunction function = NULL;
    CUdeviceptr device_a = 0, device_b = 0, device_out = 0;
    cudaStream_t stream = NULL;
    cudaGraph_t graph = NULL, clone = NULL;
    cudaGraphExec_t driver_exec = NULL, runtime_exec = NULL, clone_exec = NULL;
    cudaGraphNode_t nodes[4] = {NULL, NULL, NULL, NULL};
    cudaGraphNode_t kernel_node = NULL, memset_node = NULL;
    cudaGraphNode_t memcpy_node = NULL, empty_node = NULL;
    uint32_t *host_out = NULL;
    int passed = 0;

    CHECK_RUNTIME(cudaSetDevice(0));
    CHECK_DRIVER(cuModuleLoad(&module, argv[1]), CUDA_SUCCESS);
    CHECK_DRIVER(cuModuleGetFunction(&function, module, "vector_add"), CUDA_SUCCESS);
    CHECK_DRIVER(cuMemAlloc(&device_a, bytes), CUDA_SUCCESS);
    CHECK_DRIVER(cuMemAlloc(&device_b, bytes), CUDA_SUCCESS);
    CHECK_DRIVER(cuMemAlloc(&device_out, bytes), CUDA_SUCCESS);
    CHECK_RUNTIME(cudaHostAlloc((void **)&host_out, bytes, cudaHostAllocDefault));
    CHECK_RUNTIME(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK_RUNTIME(cudaMemcpy((void *)(uintptr_t)device_a, host_a, bytes,
                            cudaMemcpyHostToDevice));
    CHECK_RUNTIME(cudaMemcpy((void *)(uintptr_t)device_b, host_b, bytes,
                            cudaMemcpyHostToDevice));

    void *arguments[] = {&device_a, &device_b, &device_out,
                         (void *)&(const unsigned int){ElementCount}};
    CHECK_RUNTIME(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    CHECK_RUNTIME(cudaMemsetAsync((void *)(uintptr_t)device_a, 0, bytes, stream));
    CHECK_DRIVER(cuLaunchKernel(function, 1, 1, 1, Threads, 1, 1, 0,
                                (CUstream)stream, arguments, NULL), CUDA_SUCCESS);
    CHECK_RUNTIME(cudaMemcpyAsync(host_out, (const void *)(uintptr_t)device_out,
                                  bytes, cudaMemcpyDeviceToHost, stream));
    CHECK_RUNTIME(cudaStreamEndCapture(stream, &graph));

    size_t node_count = 0;
    CHECK_RUNTIME(cudaGraphGetNodes(graph, NULL, &node_count));
    ASSERT(node_count == 3);
    CHECK_RUNTIME(cudaGraphGetNodes(graph, nodes, &node_count));
    ASSERT(node_count == 3);
    for (size_t i = 0; i < node_count; ++i) {
        enum cudaGraphNodeType type;
        CHECK_RUNTIME(cudaGraphNodeGetType(nodes[i], &type));
        switch (type) {
        case cudaGraphNodeTypeKernel: kernel_node = nodes[i]; break;
        case cudaGraphNodeTypeMemset: memset_node = nodes[i]; break;
        case cudaGraphNodeTypeMemcpy: memcpy_node = nodes[i]; break;
        default: ASSERT(0 && "unexpected captured node type");
        }
    }
    ASSERT(kernel_node && memset_node && memcpy_node);
    CHECK_RUNTIME(cudaGraphAddEmptyNode(&empty_node, graph, NULL, 0));

    CHECK_RUNTIME(cudaGraphInstantiateWithFlags(&driver_exec, graph, 0));
    CHECK_RUNTIME(cudaGraphInstantiateWithFlags(&runtime_exec, graph, 0));

    void *address = (void *)(uintptr_t)1;
    CUdriverProcAddressQueryResult proc_status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    CHECK_DRIVER(cuGetProcAddress("cuGraphNodeSetEnabled", &address, 11050,
                                  CU_GET_PROC_ADDRESS_DEFAULT, &proc_status),
                 CUDA_SUCCESS);
    ASSERT(!address && proc_status == CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT);
    address = NULL;
    proc_status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    CHECK_DRIVER(cuGetProcAddress("cuGraphNodeSetEnabled", &address, 11060,
                                  CU_GET_PROC_ADDRESS_DEFAULT, &proc_status),
                 CUDA_SUCCESS);
    ASSERT(address == (void *)cuGraphNodeSetEnabled &&
           proc_status == CU_GET_PROC_ADDRESS_SUCCESS);
    address = NULL;
    proc_status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    CHECK_DRIVER(cuGetProcAddress("cuGraphNodeSetEnabled", &address, 12090,
                                  CU_GET_PROC_ADDRESS_DEFAULT, &proc_status),
                 CUDA_SUCCESS);
    ASSERT(address && proc_status == CU_GET_PROC_ADDRESS_SUCCESS);
    address = NULL;
    proc_status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    CHECK_DRIVER(cuGetProcAddress("cuGraphNodeGetEnabled", &address, 12090,
                                  CU_GET_PROC_ADDRESS_DEFAULT, &proc_status),
                 CUDA_SUCCESS);
    ASSERT(address && proc_status == CU_GET_PROC_ADDRESS_SUCCESS);
    address = NULL;
    proc_status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    CHECK_DRIVER(cuGetProcAddress("cuGraphNodeGetEnabled", &address, 11060,
                                  CU_GET_PROC_ADDRESS_DEFAULT, &proc_status),
                 CUDA_SUCCESS);
    ASSERT(address == (void *)cuGraphNodeGetEnabled &&
           proc_status == CU_GET_PROC_ADDRESS_SUCCESS);
    void *runtime_resolved = NULL;
    enum cudaDriverEntryPointQueryResult runtime_proc_status =
        cudaDriverEntryPointSymbolNotFound;
    CHECK_RUNTIME(cudaGetDriverEntryPointByVersion(
        "cuGraphNodeSetEnabled", &runtime_resolved, 11060,
        cudaEnableDefault, &runtime_proc_status));
    ASSERT(runtime_resolved == (void *)cuGraphNodeSetEnabled &&
           runtime_proc_status == cudaDriverEntryPointSuccess);
    runtime_resolved = NULL;
    runtime_proc_status = cudaDriverEntryPointSymbolNotFound;
    CHECK_RUNTIME(cudaGetDriverEntryPointByVersion(
        "cuGraphNodeGetEnabled", &runtime_resolved, 11060,
        cudaEnableDefault, &runtime_proc_status));
    ASSERT(runtime_resolved == (void *)cuGraphNodeGetEnabled &&
           runtime_proc_status == cudaDriverEntryPointSuccess);

    unsigned int enabled = 99;
    CHECK_DRIVER(cuGraphNodeGetEnabled((CUgraphExec)driver_exec,
                                       (CUgraphNode)kernel_node, &enabled),
                 CUDA_SUCCESS);
    ASSERT(enabled == 1);
    CHECK_RUNTIME(cudaGraphNodeGetEnabled(runtime_exec, kernel_node, &enabled));
    ASSERT(enabled == 1);

    /* The executable owns the flag; another executable from the same graph
     * remains enabled. A disabled kernel is a no-op and its dependent memcpy
     * still runs, preserving the graph's dependency chain. */
    CHECK_DRIVER(cuGraphNodeSetEnabled((CUgraphExec)driver_exec,
                                       (CUgraphNode)kernel_node, 0),
                 CUDA_SUCCESS);
    CHECK_DRIVER(cuGraphNodeGetEnabled((CUgraphExec)driver_exec,
                                      (CUgraphNode)kernel_node, &enabled),
                 CUDA_SUCCESS);
    ASSERT(enabled == 0);
    CHECK_RUNTIME(cudaGraphNodeGetEnabled(runtime_exec, kernel_node, &enabled));
    ASSERT(enabled == 1);
    CHECK_RUNTIME(cudaMemset((void *)(uintptr_t)device_out, 0x5a, bytes));
    CHECK_RUNTIME(cudaGraphLaunch(driver_exec, stream));
    CHECK_RUNTIME(cudaStreamSynchronize(stream));
    assert_fill(host_out, UINT32_C(0x5a5a5a5a));

    /* Nonzero is true. With memset disabled, the kernel observes the input
     * written before launch and produces the independent CPU sum. */
    CHECK_DRIVER(cuGraphNodeSetEnabled((CUgraphExec)driver_exec,
                                       (CUgraphNode)kernel_node, 7),
                 CUDA_SUCCESS);
    CHECK_DRIVER(cuGraphNodeGetEnabled((CUgraphExec)driver_exec,
                                      (CUgraphNode)kernel_node, &enabled),
                 CUDA_SUCCESS);
    ASSERT(enabled == 1);
    CHECK_DRIVER(cuGraphNodeSetEnabled((CUgraphExec)driver_exec,
                                       (CUgraphNode)memset_node, 0),
                 CUDA_SUCCESS);
    CHECK_RUNTIME(cudaMemcpy((void *)(uintptr_t)device_a, host_a, bytes,
                            cudaMemcpyHostToDevice));
    CHECK_RUNTIME(cudaGraphLaunch(driver_exec, stream));
    CHECK_RUNTIME(cudaStreamSynchronize(stream));
    assert_sum(host_out, host_a, host_b);

    /* Runtime toggles affect only its own executable. Skipping D2H leaves the
     * pinned destination untouched; re-enabling it restores the transfer. */
    CHECK_RUNTIME(cudaGraphNodeSetEnabled(runtime_exec, memcpy_node, 0));
    enabled = 1;
    CHECK_RUNTIME(cudaGraphNodeGetEnabled(runtime_exec, memcpy_node, &enabled));
    ASSERT(enabled == 0);
    memset(host_out, 0x6b, bytes);
    CHECK_RUNTIME(cudaGraphLaunch(runtime_exec, stream));
    CHECK_RUNTIME(cudaStreamSynchronize(stream));
    assert_fill(host_out, UINT32_C(0x6b6b6b6b));
    CHECK_RUNTIME(cudaGraphNodeSetEnabled(runtime_exec, memcpy_node, 1));
    enabled = 0;
    CHECK_RUNTIME(cudaGraphNodeGetEnabled(runtime_exec, memcpy_node, &enabled));
    ASSERT(enabled == 1);
    CHECK_RUNTIME(cudaGraphLaunch(runtime_exec, stream));
    CHECK_RUNTIME(cudaStreamSynchronize(stream));
    assert_sum(host_out, host_b, (const uint32_t[ElementCount]){0});

    /* Empty nodes are not in the supported set. Null output and foreign node
     * handles are rejected without changing executable state. */
    enabled = 0;
    CHECK_DRIVER(cuGraphNodeSetEnabled((CUgraphExec)driver_exec,
                                       (CUgraphNode)empty_node, 0),
                 CUDA_ERROR_INVALID_VALUE);
    ASSERT(cudaGraphNodeSetEnabled(runtime_exec, empty_node, 1) ==
           cudaErrorInvalidValue);
    enabled = 77;
    ASSERT(cudaGraphNodeGetEnabled(runtime_exec, empty_node, &enabled) ==
           cudaErrorInvalidValue);
    ASSERT(enabled == 77);
    ASSERT(cudaGraphNodeGetEnabled(runtime_exec, kernel_node, NULL) ==
           cudaErrorInvalidValue);
    CHECK_DRIVER(cuGraphNodeGetEnabled((CUgraphExec)driver_exec,
                                      (CUgraphNode)(uintptr_t)1, &enabled),
                 CUDA_ERROR_INVALID_VALUE);

    /* Clone instantiation starts enabled. A successful whole-graph update
     * preserves the executable's preexisting per-node enabled state and keeps
     * original-graph handles as the public node identity. */
    CHECK_RUNTIME(cudaGraphNodeSetEnabled(runtime_exec, kernel_node, 0));
    CHECK_RUNTIME(cudaGraphClone(&clone, graph));
    size_t clone_count = 4;
    cudaGraphNode_t clone_nodes[4] = {NULL, NULL, NULL, NULL};
    CHECK_RUNTIME(cudaGraphGetNodes(clone, clone_nodes, &clone_count));
    ASSERT(clone_count == 4);
    cudaGraphNode_t clone_kernel = NULL;
    for (size_t i = 0; i < clone_count; ++i) {
        enum cudaGraphNodeType type;
        CHECK_RUNTIME(cudaGraphNodeGetType(clone_nodes[i], &type));
        if (type == cudaGraphNodeTypeKernel)
            clone_kernel = clone_nodes[i];
    }
    ASSERT(clone_kernel && clone_kernel != kernel_node);
    CHECK_RUNTIME(cudaGraphInstantiateWithFlags(&clone_exec, clone, 0));
    CHECK_RUNTIME(cudaGraphNodeGetEnabled(clone_exec, clone_kernel, &enabled));
    ASSERT(enabled == 1);
    ASSERT(cudaGraphNodeGetEnabled(runtime_exec, clone_kernel, &enabled) ==
           cudaErrorInvalidValue);
    cudaGraphExecUpdateResultInfo update_info;
    CHECK_RUNTIME(cudaGraphExecUpdate(runtime_exec, clone, &update_info));
    ASSERT(update_info.result == cudaGraphExecUpdateSuccess);
    CHECK_RUNTIME(cudaGraphNodeGetEnabled(runtime_exec, kernel_node, &enabled));
    ASSERT(enabled == 0);
    ASSERT(cudaGraphNodeGetEnabled(runtime_exec, clone_kernel, &enabled) ==
           cudaErrorInvalidValue);

    /* A source node removed after instantiation is no longer a valid API
     * handle, though executable snapshots keep their copied node state. */
    CHECK_DRIVER(cuGraphDestroyNode((CUgraphNode)kernel_node), CUDA_SUCCESS);
    CHECK_DRIVER(cuGraphNodeGetEnabled((CUgraphExec)driver_exec,
                                       (CUgraphNode)kernel_node, &enabled),
                 CUDA_ERROR_INVALID_VALUE);

    passed = 1;
    if (clone_exec)
        CHECK_RUNTIME(cudaGraphExecDestroy(clone_exec));
    if (runtime_exec)
        CHECK_RUNTIME(cudaGraphExecDestroy(runtime_exec));
    if (driver_exec)
        CHECK_RUNTIME(cudaGraphExecDestroy(driver_exec));
    if (clone)
        CHECK_RUNTIME(cudaGraphDestroy(clone));
    if (graph)
        CHECK_RUNTIME(cudaGraphDestroy(graph));
    if (stream)
        CHECK_RUNTIME(cudaStreamDestroy(stream));
    if (device_a)
        CHECK_DRIVER(cuMemFree(device_a), CUDA_SUCCESS);
    if (device_b)
        CHECK_DRIVER(cuMemFree(device_b), CUDA_SUCCESS);
    if (device_out)
        CHECK_DRIVER(cuMemFree(device_out), CUDA_SUCCESS);
    if (host_out)
        CHECK_RUNTIME(cudaFreeHost(host_out));
    if (module)
        CHECK_DRIVER(cuModuleUnload(module), CUDA_SUCCESS);
    if (passed)
        puts("PASS CUDA Graph executable node enable state, replay, clone, update and ABI");
    return 0;
}
