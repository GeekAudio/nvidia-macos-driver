#include "../cuda_subset.h"
#include "../include/cuda_runtime_api.h"
#include "../runtime_internal.h"

#include <stdio.h>
#include <string.h>

static CUgraphNode expected_driver_node = (CUgraphNode)(uintptr_t)0x10;
static cudaGraph_t expected_graph = (cudaGraph_t)(uintptr_t)0x20;
static cudaGraphNode_t expected_dependency = (cudaGraphNode_t)(uintptr_t)0x30;
static const void *expected_runtime_host_function = (const void *)(uintptr_t)0x40;
static CUfunction expected_runtime_resolved_function = (CUfunction)(uintptr_t)0x41;
static void **expected_kernel_params;
static unsigned int driver_calls;
static CUDA_KERNEL_NODE_PARAMS_v2 observed;
static CUgraphNode *observed_output;
static cudaGraph_t observed_graph;
static cudaGraphNode_t observed_dependency;
static size_t observed_dependency_count;
static unsigned int runtime_context_init_calls;
static NvkCudaGraphRuntimeFunctionToken current_runtime_token;
static NvkCudaGraphRuntimeFunctionToken observed_runtime_token;

static int check(int condition, const char *label)
{
    if (condition)
        return 1;
    fprintf(stderr, "FAIL: %s\n", label);
    return 0;
}

CUresult cuGraphAddKernelNode_v2(CUgraphNode *node, CUgraph graph,
                                 const CUgraphNode *dependencies, size_t count,
                                 const CUDA_KERNEL_NODE_PARAMS_v2 *params)
{
    if (!node || !params)
        return CUDA_ERROR_INVALID_VALUE;
    observed_output = node;
    observed_graph = graph;
    observed_dependency = count ? dependencies[0] : NULL;
    observed_dependency_count = count;
    observed = *params;
    observed_runtime_token = current_runtime_token;
    *node = expected_driver_node;
    ++driver_calls;
    return CUDA_SUCCESS;
}

CUresult cuInit(unsigned int flags)
{
    (void)flags;
    ++runtime_context_init_calls;
    return CUDA_SUCCESS;
}

CUresult cuCtxGetCurrent(CUcontext *context)
{
    if (!context)
        return CUDA_ERROR_INVALID_VALUE;
    ++runtime_context_init_calls;
    *context = NULL;
    return CUDA_SUCCESS;
}

CUresult cuCtxGetDevice(CUdevice *device)
{
    if (!device)
        return CUDA_ERROR_INVALID_VALUE;
    ++runtime_context_init_calls;
    *device = 0;
    return CUDA_SUCCESS;
}

CUresult cuCtxSetCurrent(CUcontext context)
{
    (void)context;
    ++runtime_context_init_calls;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGet(CUdevice *device, int ordinal)
{
    if (!device || ordinal != 0)
        return CUDA_ERROR_INVALID_VALUE;
    ++runtime_context_init_calls;
    *device = 0;
    return CUDA_SUCCESS;
}

CUresult nvkCuRuntimeRetainPrimary(CUcontext *context, CUdevice device)
{
    if (!context || device != 0)
        return CUDA_ERROR_INVALID_VALUE;
    ++runtime_context_init_calls;
    *context = NULL;
    return CUDA_SUCCESS;
}

cudaError_t nvkCudaRuntimeWithFunction(
    const void *host_function,
    cudaError_t (*operation)(CUfunction function, void *data),
    void *data)
{
    if (!host_function || !operation ||
        host_function != expected_runtime_host_function)
        return cudaErrorInvalidValue;
    cudaError_t result = cuda_runtime_ensure_context();
    if (result != cudaSuccess)
        return result;
    return operation(expected_runtime_resolved_function, data);
}

struct RuntimeFunctionExAdapter {
    cudaError_t (*operation)(CUfunction,
                             NvkCudaGraphRuntimeFunctionKind, void *);
    void *data;
};

static cudaError_t runtime_function_ex_adapter(CUfunction function, void *opaque)
{
    struct RuntimeFunctionExAdapter *adapter = opaque;
    return adapter->operation(function, NVK_CUDA_GRAPH_RUNTIME_FUNCTION_HOST,
                              adapter->data);
}

cudaError_t nvkCudaRuntimeWithFunctionEx(
    const void *host_function,
    cudaError_t (*operation)(CUfunction,
                             NvkCudaGraphRuntimeFunctionKind, void *),
    void *data)
{
    struct RuntimeFunctionExAdapter adapter = {
        .operation = operation,
        .data = data
    };
    if (!operation)
        return cudaErrorInvalidValue;
    return nvkCudaRuntimeWithFunction(host_function,
                                      runtime_function_ex_adapter, &adapter);
}

void nvkCudaGraphRuntimeFunctionScopeEnter(
    const void *token, NvkCudaGraphRuntimeFunctionKind kind,
    NvkCudaGraphRuntimeFunctionToken *previous)
{
    if (previous)
        *previous = current_runtime_token;
    current_runtime_token = (NvkCudaGraphRuntimeFunctionToken){token, kind};
}

void nvkCudaGraphRuntimeFunctionScopeLeave(
    const NvkCudaGraphRuntimeFunctionToken *previous)
{
    current_runtime_token = previous ? *previous
        : (NvkCudaGraphRuntimeFunctionToken){0};
}

int main(void)
{
    int passed = 1;
    cudaGraphNode_t node = NULL;
    struct cudaKernelNodeParams params = {
        .func = (void *)expected_runtime_host_function,
        .gridDim = { 2, 3, 4 },
        .blockDim = { 8, 16, 2 },
        .sharedMemBytes = 96,
        .kernelParams = (void **)0x50,
        .extra = NULL
    };
    const cudaGraphNode_t dependency = expected_dependency;
    expected_kernel_params = params.kernelParams;

    passed &= check(cudaGraphAddKernelNode(&node, expected_graph,
                                           &dependency, 1, &params) ==
                        cudaSuccess,
                    "Runtime kernel-node wrapper succeeds on host");
    passed &= check(driver_calls == 1 &&
                        observed_output == (CUgraphNode *)&node &&
                        node == (cudaGraphNode_t)expected_driver_node &&
                        observed_graph == expected_graph &&
                        observed_dependency == expected_dependency &&
                        observed_dependency_count == 1,
                    "Runtime forwards graph and dependency handles");
    passed &= check(observed.func == expected_runtime_resolved_function,
                    "Runtime resolves the entry function before Driver dispatch");
    passed &= check(observed_runtime_token.token == expected_runtime_host_function &&
                        observed_runtime_token.kind ==
                            NVK_CUDA_GRAPH_RUNTIME_FUNCTION_HOST,
                    "Runtime add scopes the original host symbol around Driver creation");
    passed &= check(observed.gridDimX == 2 && observed.gridDimY == 3 &&
                        observed.gridDimZ == 4 && observed.blockDimX == 8 &&
                        observed.blockDimY == 16 && observed.blockDimZ == 2,
                    "Runtime maps grid and block dimensions");
    passed &= check(observed.sharedMemBytes == 96 &&
                        observed.kernelParams == expected_kernel_params &&
                        observed.extra == NULL && !observed.kern &&
                        !observed.ctx,
                    "Runtime maps shared memory and parameter arrays");
    passed &= check(runtime_context_init_calls > 0,
                    "Runtime graph wrapper initializes context before Driver dispatch");
    passed &= check(cudaGraphAddKernelNode(&node, expected_graph, NULL, 0,
                                           NULL) == cudaErrorInvalidValue &&
                        driver_calls == 1,
                    "Runtime rejects a null parameter structure before dispatch");
    if (!passed)
        return 1;
    puts("PASS CUDA Runtime explicit graph-kernel ABI forwarding (host-only)");
    return 0;
}
