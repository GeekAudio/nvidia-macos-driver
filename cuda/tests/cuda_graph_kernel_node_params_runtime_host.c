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
static const void *expected_runtime_kernel_token = (const void *)(uintptr_t)0x70;
static CUfunction expected_runtime_kernel_function = (CUfunction)(uintptr_t)0x71;
static NvkCudaGraphRuntimeFunctionToken current_runtime_token;
static NvkCudaGraphRuntimeFunctionToken stored_runtime_token;
static CUDA_KERNEL_NODE_PARAMS_v2 stored_driver_params;
static CUresult driver_set_result = CUDA_SUCCESS;
static unsigned int driver_get_calls;
static unsigned int driver_set_calls;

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
    stored_driver_params = *params;
    stored_runtime_token = current_runtime_token;
    *node = expected_driver_node;
    ++driver_calls;
    return CUDA_SUCCESS;
}

CUresult cuGraphKernelNodeGetParams_v2(CUgraphNode node,
                                       CUDA_KERNEL_NODE_PARAMS_v2 *params)
{
    if (node != expected_driver_node || !params)
        return CUDA_ERROR_INVALID_VALUE;
    ++driver_get_calls;
    *params = stored_driver_params;
    return CUDA_SUCCESS;
}

CUresult cuGraphKernelNodeSetParams_v2(
    CUgraphNode node, const CUDA_KERNEL_NODE_PARAMS_v2 *params)
{
    if (node != expected_driver_node || !params)
        return CUDA_ERROR_INVALID_VALUE;
    ++driver_set_calls;
    if (driver_set_result == CUDA_SUCCESS) {
        stored_driver_params = *params;
        stored_runtime_token = current_runtime_token;
    }
    return driver_set_result;
}

CUresult cuFuncGetModule(CUmodule *module, CUfunction function)
{
    (void)module;
    (void)function;
    return CUDA_ERROR_INVALID_HANDLE;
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

CUresult nvkCudaGraphRuntimeNodeGetFunctionToken(
    CUgraphNode node, NvkCudaGraphRuntimeFunctionToken *token)
{
    if (node != expected_driver_node || !token)
        return CUDA_ERROR_INVALID_VALUE;
    *token = stored_runtime_token;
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

cudaError_t nvkCudaRuntimeWithFunctionEx(
    const void *host_function,
    cudaError_t (*operation)(CUfunction,
                             NvkCudaGraphRuntimeFunctionKind, void *),
    void *data)
{
    if (!host_function || !operation)
        return cudaErrorInvalidValue;
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    if (host_function == expected_runtime_host_function)
        return operation(expected_runtime_resolved_function,
                         NVK_CUDA_GRAPH_RUNTIME_FUNCTION_HOST, data);
    if (host_function == expected_runtime_kernel_token)
        return operation(expected_runtime_kernel_function,
                         NVK_CUDA_GRAPH_RUNTIME_FUNCTION_KERNEL, data);
    return cudaErrorInvalidDeviceFunction;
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
    struct cudaKernelNodeParams query = {0};
    passed &= check(cudaGraphKernelNodeGetParams(node, &query) == cudaSuccess &&
                        query.func == (void *)expected_runtime_host_function &&
                        query.gridDim.x == 2 && query.blockDim.y == 16 &&
                        query.sharedMemBytes == 96 &&
                        query.kernelParams == params.kernelParams && !query.extra,
                    "Runtime getter returns the exact host token and stored pointer-form arguments");

    void *new_left = (void *)(uintptr_t)0x81;
    void *new_arguments[] = {&new_left};
    struct cudaKernelNodeParams set_params = {
        .func = (void *)expected_runtime_kernel_token,
        .gridDim = { 7, 2, 1 },
        .blockDim = { 32, 1, 1 },
        .sharedMemBytes = 12,
        .kernelParams = new_arguments
    };
    passed &= check(cudaGraphKernelNodeSetParams(node, &set_params) == cudaSuccess &&
                        driver_set_calls == 1 &&
                        stored_driver_params.func == expected_runtime_kernel_function &&
                        stored_runtime_token.token == expected_runtime_kernel_token &&
                        stored_runtime_token.kind ==
                            NVK_CUDA_GRAPH_RUNTIME_FUNCTION_KERNEL,
                    "Runtime setter resolves and stores cudaKernel_t provenance");
    memset(&query, 0, sizeof(query));
    passed &= check(cudaGraphKernelNodeGetParams(node, &query) == cudaSuccess &&
                        query.func == (void *)expected_runtime_kernel_token &&
                        query.gridDim.x == 7 && query.blockDim.x == 32 &&
                        query.kernelParams == stored_driver_params.kernelParams,
                    "Runtime getter returns the updated kernel token and pointer-form arguments");

    const NvkCudaGraphRuntimeFunctionToken previous_token = stored_runtime_token;
    driver_set_result = CUDA_ERROR_INVALID_VALUE;
    set_params.func = (void *)expected_runtime_host_function;
    passed &= check(cudaGraphKernelNodeSetParams(node, &set_params) ==
                        cudaErrorInvalidValue && driver_set_calls == 2 &&
                        stored_runtime_token.token == previous_token.token &&
                        stored_runtime_token.kind == previous_token.kind,
                    "failed Runtime update leaves node-owned provenance unchanged");
    driver_set_result = CUDA_SUCCESS;

    void *extra[] = {
        (void *)(uintptr_t)0x1,
        (void *)(uintptr_t)0x82,
        (void *)(uintptr_t)0x2,
        (void *)(uintptr_t)0x88,
        (void *)(uintptr_t)0x3
    };
    set_params.func = (void *)expected_runtime_host_function;
    set_params.kernelParams = NULL;
    set_params.extra = extra;
    passed &= check(cudaGraphKernelNodeSetParams(node, &set_params) == cudaSuccess &&
                        stored_runtime_token.token == expected_runtime_host_function &&
                        stored_runtime_token.kind ==
                            NVK_CUDA_GRAPH_RUNTIME_FUNCTION_HOST,
                    "Runtime setter stores packed-form host-symbol provenance");
    memset(&query, 0, sizeof(query));
    passed &= check(cudaGraphKernelNodeGetParams(node, &query) == cudaSuccess &&
                        query.func == (void *)expected_runtime_host_function &&
                        query.kernelParams == NULL && query.extra == extra,
                    "Runtime getter preserves the last-used packed argument form");

    passed &= check(cudaGraphAddKernelNode(&node, expected_graph, NULL, 0,
                                           NULL) == cudaErrorInvalidValue &&
                        driver_calls == 1,
                    "Runtime rejects a null parameter structure before dispatch");
    if (!passed)
        return 1;
    puts("PASS CUDA Runtime graph-kernel Get/Set ABI and token provenance (host-only)");
    return 0;
}
