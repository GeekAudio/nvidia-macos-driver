#include <cuda.h>
#include <cuda_runtime_api.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef cuGraphExecKernelNodeSetParams
#undef cuGraphExecKernelNodeSetParams
#endif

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

enum { Threads = 64 };

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: cuda_graph_exec_kernel_params vector_add.cubin\n");
        return 2;
    }

    const uint32_t a = 3, b1 = 4, b2 = 10, b3 = 14;
    const unsigned int length = 1;
    uint32_t *device_a = NULL, *device_b1 = NULL, *device_b2 = NULL;
    uint32_t *device_b3 = NULL, *device_c1 = NULL, *device_c2 = NULL;
    uint32_t *device_c3 = NULL;
    CUmodule module = NULL;
    CUfunction function = NULL;
    cudaStream_t stream = NULL;
    cudaGraph_t graph = NULL;
    cudaGraphExec_t first_exec = NULL, source_exec = NULL;
    cudaGraphNode_t node = NULL;
    int passed = 0;

    CHECK_RUNTIME(cudaMalloc((void **)&device_a, sizeof(a)));
    CHECK_RUNTIME(cudaMalloc((void **)&device_b1, sizeof(b1)));
    CHECK_RUNTIME(cudaMalloc((void **)&device_b2, sizeof(b2)));
    CHECK_RUNTIME(cudaMalloc((void **)&device_b3, sizeof(b3)));
    CHECK_RUNTIME(cudaMalloc((void **)&device_c1, sizeof(uint32_t)));
    CHECK_RUNTIME(cudaMalloc((void **)&device_c2, sizeof(uint32_t)));
    CHECK_RUNTIME(cudaMalloc((void **)&device_c3, sizeof(uint32_t)));
    CHECK_RUNTIME(cudaMemcpy(device_a, &a, sizeof(a), cudaMemcpyHostToDevice));
    CHECK_RUNTIME(cudaMemcpy(device_b1, &b1, sizeof(b1), cudaMemcpyHostToDevice));
    CHECK_RUNTIME(cudaMemcpy(device_b2, &b2, sizeof(b2), cudaMemcpyHostToDevice));
    CHECK_RUNTIME(cudaMemcpy(device_b3, &b3, sizeof(b3), cudaMemcpyHostToDevice));
    CHECK_RUNTIME(cudaMemset(device_c1, 0, sizeof(uint32_t)));
    CHECK_RUNTIME(cudaMemset(device_c2, 0, sizeof(uint32_t)));
    CHECK_RUNTIME(cudaMemset(device_c3, 0, sizeof(uint32_t)));
    CHECK_DRIVER(cuModuleLoad(&module, argv[1]), CUDA_SUCCESS);
    CHECK_DRIVER(cuModuleGetFunction(&function, module, "vector_add"), CUDA_SUCCESS);
    CHECK_RUNTIME(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    CUdeviceptr a_address = (CUdeviceptr)(uintptr_t)device_a;
    CUdeviceptr b1_address = (CUdeviceptr)(uintptr_t)device_b1;
    CUdeviceptr c1_address = (CUdeviceptr)(uintptr_t)device_c1;
    void *arguments[] = {&a_address, &b1_address, &c1_address, (void *)&length};
    CHECK_RUNTIME(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    CHECK_DRIVER(cuLaunchKernel(function, 1, 1, 1, Threads, 1, 1, 0,
                                (CUstream)stream, arguments, NULL), CUDA_SUCCESS);
    CHECK_RUNTIME(cudaStreamEndCapture(stream, &graph));
    size_t count = 0;
    CHECK_RUNTIME(cudaGraphGetNodes(graph, NULL, &count));
    ASSERT(count == 1);
    CHECK_RUNTIME(cudaGraphGetNodes(graph, &node, &count));
    ASSERT(count == 1 && node);
    CHECK_RUNTIME(cudaGraphInstantiateWithFlags(&first_exec, graph, 0));

    CUDA_KERNEL_NODE_PARAMS_v1 invalid_params = {
        .func = function,
        .gridDimX = 1, .gridDimY = 1, .gridDimZ = 1,
        .blockDimX = Threads, .blockDimY = 1, .blockDimZ = 1,
        .sharedMemBytes = 0,
        .kernelParams = NULL,
        .extra = NULL
    };
    CHECK_DRIVER(cuGraphExecKernelNodeSetParams(
                     (CUgraphExec)first_exec, (CUgraphNode)node, &invalid_params),
                 CUDA_ERROR_INVALID_VALUE);

    /* Queue the captured parameters, then replace the executable's node while
     * that launch can still be pending on the stream. The second queued launch
     * must use the new addresses without changing the first launch snapshot. */
    CHECK_RUNTIME(cudaGraphLaunch(first_exec, stream));
    CUdeviceptr b2_address = (CUdeviceptr)(uintptr_t)device_b2;
    CUdeviceptr c2_address = (CUdeviceptr)(uintptr_t)device_c2;
    const unsigned int zero_length = 0;
    void *driver_arguments[] = {
        &a_address, &b2_address, &c2_address, (void *)&length
    };
    const CUDA_KERNEL_NODE_PARAMS_v2 driver_params = {
        .func = function,
        .gridDimX = 1, .gridDimY = 1, .gridDimZ = 1,
        .blockDimX = 32, .blockDimY = 1, .blockDimZ = 1,
        .sharedMemBytes = 0,
        .kernelParams = driver_arguments,
        .extra = NULL,
        .kern = NULL,
        .ctx = NULL
    };
    CHECK_DRIVER(cuGraphExecKernelNodeSetParams_v2(
                     (CUgraphExec)first_exec, (CUgraphNode)node, &driver_params),
                 CUDA_SUCCESS);
    /* The setter must own the values it was given, not these caller buffers. */
    b2_address = (CUdeviceptr)(uintptr_t)device_b1;
    c2_address = (CUdeviceptr)(uintptr_t)device_c1;
    driver_arguments[1] = &b1_address;
    driver_arguments[2] = &c1_address;
    driver_arguments[3] = (void *)&zero_length;
    CHECK_RUNTIME(cudaGraphLaunch(first_exec, stream));

    CUdeviceptr b3_address = (CUdeviceptr)(uintptr_t)device_b3;
    CUdeviceptr c3_address = (CUdeviceptr)(uintptr_t)device_c3;
    void *driver_arguments_v1[] = {
        &a_address, &b3_address, &c3_address, (void *)&length
    };
    const CUDA_KERNEL_NODE_PARAMS_v1 driver_params_v1 = {
        .func = function,
        .gridDimX = 1, .gridDimY = 1, .gridDimZ = 1,
        .blockDimX = 32, .blockDimY = 1, .blockDimZ = 1,
        .sharedMemBytes = 0,
        .kernelParams = driver_arguments_v1,
        .extra = NULL
    };
    CHECK_DRIVER(cuGraphExecKernelNodeSetParams(
                     (CUgraphExec)first_exec, (CUgraphNode)node, &driver_params_v1),
                 CUDA_SUCCESS);

    b3_address = (CUdeviceptr)(uintptr_t)device_b1;
    c3_address = (CUdeviceptr)(uintptr_t)device_c1;
    driver_arguments_v1[1] = &b1_address;
    driver_arguments_v1[2] = &c1_address;
    driver_arguments_v1[3] = (void *)&zero_length;
    CHECK_RUNTIME(cudaGraphLaunch(first_exec, stream));

    CUdeviceptr runtime_b = (CUdeviceptr)(uintptr_t)device_b2;
    CUdeviceptr runtime_c = (CUdeviceptr)(uintptr_t)device_c2;
    void *runtime_arguments[] = {
        &a_address, &runtime_b, &runtime_c, (void *)&length
    };
    const struct cudaKernelNodeParams runtime_params = {
        .func = function,
        .gridDim = {1, 1, 1},
        .blockDim = {32, 1, 1},
        .sharedMemBytes = 0,
        .kernelParams = runtime_arguments,
        .extra = NULL
    };
    CHECK_RUNTIME(cudaGraphExecKernelNodeSetParams(
        first_exec, node, &runtime_params));
    runtime_b = (CUdeviceptr)(uintptr_t)device_b1;
    runtime_c = (CUdeviceptr)(uintptr_t)device_c1;
    runtime_arguments[1] = &b1_address;
    runtime_arguments[2] = &c1_address;
    runtime_arguments[3] = (void *)&zero_length;
    CHECK_RUNTIME(cudaGraphLaunch(first_exec, stream));

    /* Repeatedly replace the same exec node using stack-backed values. Each
     * setter call must copy both the pointer table and argument values, and
     * the executable must not accumulate a retained parameter arena per call. */
    CHECK_RUNTIME(cudaMemsetAsync(device_c3, 0, sizeof(uint32_t), stream));
    CUdeviceptr loop_b = b2_address, loop_c = c2_address;
    unsigned int loop_length = length;
    void *loop_arguments[] = {
        &a_address, &loop_b, &loop_c, &loop_length
    };
    for (unsigned int iteration = 0; iteration < 64; ++iteration) {
        const int select_b3 = (iteration & 1u) != 0;
        loop_b = select_b3 ? (CUdeviceptr)(uintptr_t)device_b3
                           : (CUdeviceptr)(uintptr_t)device_b2;
        loop_c = select_b3 ? (CUdeviceptr)(uintptr_t)device_c3
                           : (CUdeviceptr)(uintptr_t)device_c2;
        loop_length = length;
        loop_arguments[1] = &loop_b;
        loop_arguments[2] = &loop_c;
        loop_arguments[3] = &loop_length;
        const CUDA_KERNEL_NODE_PARAMS_v2 repeated_params = {
            .func = function,
            .gridDimX = 1, .gridDimY = 1, .gridDimZ = 1,
            .blockDimX = 32, .blockDimY = 1, .blockDimZ = 1,
            .sharedMemBytes = 0,
            .kernelParams = loop_arguments,
            .extra = NULL,
            .kern = NULL,
            .ctx = NULL
        };
        CHECK_DRIVER(cuGraphExecKernelNodeSetParams_v2(
                         (CUgraphExec)first_exec, (CUgraphNode)node,
                         &repeated_params), CUDA_SUCCESS);
        loop_b = b1_address;
        loop_c = c1_address;
        loop_length = zero_length;
        loop_arguments[1] = &b1_address;
        loop_arguments[2] = &c1_address;
        loop_arguments[3] = (void *)&zero_length;
    }
    CHECK_RUNTIME(cudaGraphLaunch(first_exec, stream));

    /* A second executable instantiated from the original graph must still
     * contain its original parameters after the first executable is changed. */
    CHECK_RUNTIME(cudaGraphInstantiateWithFlags(&source_exec, graph, 0));
    CHECK_RUNTIME(cudaMemsetAsync(device_c1, 0, sizeof(uint32_t), stream));
    CHECK_RUNTIME(cudaGraphLaunch(source_exec, stream));
    CHECK_RUNTIME(cudaStreamSynchronize(stream));

    uint32_t actual_c1 = 0, actual_c2 = 0, actual_c3 = 0;
    CHECK_RUNTIME(cudaMemcpy(&actual_c1, device_c1, sizeof(actual_c1),
                             cudaMemcpyDeviceToHost));
    CHECK_RUNTIME(cudaMemcpy(&actual_c2, device_c2, sizeof(actual_c2),
                             cudaMemcpyDeviceToHost));
    CHECK_RUNTIME(cudaMemcpy(&actual_c3, device_c3, sizeof(actual_c3),
                             cudaMemcpyDeviceToHost));
    ASSERT(actual_c1 == 7);
    ASSERT(actual_c2 == 13);
    ASSERT(actual_c3 == 17);
    passed = 1;
    puts("PASS exec kernel parameter updates preserve queued launches and source graphs");

    if (source_exec)
        cudaGraphExecDestroy(source_exec);
    if (first_exec)
        cudaGraphExecDestroy(first_exec);
    if (graph)
        cudaGraphDestroy(graph);
    if (stream)
        cudaStreamDestroy(stream);
    if (module)
        cuModuleUnload(module);
    if (device_c3)
        cudaFree(device_c3);
    if (device_c2)
        cudaFree(device_c2);
    if (device_c1)
        cudaFree(device_c1);
    if (device_b3)
        cudaFree(device_b3);
    if (device_b2)
        cudaFree(device_b2);
    if (device_b1)
        cudaFree(device_b1);
    if (device_a)
        cudaFree(device_a);
    return passed ? 0 : 1;
}
