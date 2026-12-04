#include <cuda.h>
#include <cuda_runtime_api.h>

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef cuGraphExecKernelNodeSetParams
#undef cuGraphExecKernelNodeSetParams
#endif
#ifdef cuGraphAddKernelNode
#undef cuGraphAddKernelNode
#endif

/* CUDA 12.9 redirects the unversioned source name to v2 and does not declare
 * the legacy export by its unversioned name. This fixture checks that export. */
extern CUresult cuGraphExecKernelNodeSetParams(
    CUgraphExec, CUgraphNode, const CUDA_KERNEL_NODE_PARAMS_v1 *);
extern CUresult cuGraphAddKernelNode(
    CUgraphNode *, CUgraph, const CUgraphNode *, size_t,
    const CUDA_KERNEL_NODE_PARAMS_v1 *);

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

struct VectorAddParameters {
    CUdeviceptr left;
    CUdeviceptr right;
    CUdeviceptr output;
    unsigned int count;
};

#define VECTOR_ADD_PARAMETER_BYTES (offsetof(struct VectorAddParameters, count) + sizeof(unsigned int))

static void test_explicit_kernel_nodes(const char *vector_cubin)
{
    enum { A, B, First, Second, Third, Guard, Count };
    uint32_t host[Count] = {3, 4, 0, 0, 0, 0xdeadbeef};
    uint32_t *device = NULL;
    CHECK_RUNTIME(cudaMalloc((void **)&device, sizeof(host)));
    CHECK_RUNTIME(cudaMemcpy(device, host, sizeof(host), cudaMemcpyHostToDevice));

    CUlibrary driver_library = NULL;
    CUkernel driver_kernel = NULL;
    CUfunction function = NULL;
    CHECK_DRIVER(cuLibraryLoadFromFile(&driver_library, vector_cubin,
                                      NULL, NULL, 0, NULL, NULL, 0), CUDA_SUCCESS);
    CHECK_DRIVER(cuLibraryGetKernel(&driver_kernel, driver_library, "vector_add"),
                 CUDA_SUCCESS);
    CHECK_DRIVER(cuKernelGetFunction(&function, driver_kernel), CUDA_SUCCESS);
    cudaLibrary_t runtime_library = NULL;
    cudaKernel_t runtime_kernel = NULL;
    CHECK_RUNTIME(cudaLibraryLoadFromFile(&runtime_library, vector_cubin,
                                           NULL, NULL, 0, NULL, NULL, 0));
    CHECK_RUNTIME(cudaLibraryGetKernel(&runtime_kernel, runtime_library, "vector_add"));

    cudaGraph_t graph = NULL;
    cudaGraphNode_t first = NULL, second = NULL, third = NULL;
    CHECK_RUNTIME(cudaGraphCreate(&graph, 0));
    CUdeviceptr left = (CUdeviceptr)(uintptr_t)&device[A];
    CUdeviceptr right = (CUdeviceptr)(uintptr_t)&device[B];
    CUdeviceptr output = (CUdeviceptr)(uintptr_t)&device[First];
    unsigned int length = 1;
    void *arguments[] = {&left, &right, &output, &length};
    const CUDA_KERNEL_NODE_PARAMS_v1 legacy = {
        .func = function, .gridDimX = 1, .gridDimY = 1, .gridDimZ = 1,
        .blockDimX = Threads, .blockDimY = 1, .blockDimZ = 1,
        .kernelParams = arguments
    };
    CHECK_DRIVER(cuGraphAddKernelNode(&first, graph, NULL, 0, &legacy),
                 CUDA_SUCCESS);
    left = output;
    output = (CUdeviceptr)(uintptr_t)&device[Second];
    struct VectorAddParameters packed = {
        (CUdeviceptr)(uintptr_t)&device[A], right, output, length
    };
    const size_t parameter_bytes = VECTOR_ADD_PARAMETER_BYTES;
    size_t supplied_bytes = parameter_bytes - 1;
    void *extra[] = {
        CU_LAUNCH_PARAM_BUFFER_POINTER, &packed,
        CU_LAUNCH_PARAM_BUFFER_SIZE, &supplied_bytes,
        CU_LAUNCH_PARAM_END
    };
    CHECK_DRIVER(cuLaunchKernel(function, 1, 1, 1, Threads, 1, 1, 0,
                                NULL, NULL, extra), CUDA_ERROR_INVALID_VALUE);
    supplied_bytes = parameter_bytes;
    CHECK_DRIVER(cuLaunchKernel(function, 1, 1, 1, Threads, 1, 1, 0,
                                NULL, NULL, extra), CUDA_SUCCESS);
    CHECK_DRIVER(cuCtxSynchronize(), CUDA_SUCCESS);
    uint32_t direct_output = 0;
    CHECK_RUNTIME(cudaMemcpy(&direct_output, &device[Second], sizeof(direct_output),
                             cudaMemcpyDeviceToHost));
    ASSERT(direct_output == 7);
    puts("PASS direct Driver packed launch validates byte extent and writes the expected value");

    packed.left = left;
    supplied_bytes = parameter_bytes - 1;
    CUDA_KERNEL_NODE_PARAMS_v2 modern = {
        .kern = driver_kernel, .gridDimX = 1, .gridDimY = 1, .gridDimZ = 1,
        .blockDimX = Threads, .blockDimY = 1, .blockDimZ = 1,
        .extra = extra
    };
    CHECK_DRIVER(cuGraphAddKernelNode_v2(&second, graph, &first, 1, &modern),
                 CUDA_ERROR_INVALID_VALUE);
    ASSERT(second == NULL);
    supplied_bytes = parameter_bytes;
    modern.kernelParams = arguments;
    CHECK_DRIVER(cuGraphAddKernelNode_v2(&second, graph, &first, 1, &modern),
                 CUDA_ERROR_INVALID_VALUE);
    ASSERT(second == NULL);
    modern.kernelParams = NULL;
    CHECK_DRIVER(cuGraphAddKernelNode_v2(&second, graph, &first, 1, &modern),
                 CUDA_SUCCESS);
    packed.left = packed.output;
    packed.output = (CUdeviceptr)(uintptr_t)&device[Third];
    const struct cudaKernelNodeParams runtime = {
        .func = runtime_kernel, .gridDim = {1, 1, 1}, .blockDim = {Threads, 1, 1},
        .extra = extra
    };
    CHECK_RUNTIME(cudaGraphAddKernelNode(&third, graph, &second, 1, &runtime));
    size_t nodes = 0;
    CHECK_RUNTIME(cudaGraphGetNodes(graph, NULL, &nodes));
    ASSERT(nodes == 3);

    cudaGraphExec_t exec = NULL, updated = NULL;
    cudaStream_t stream = NULL;
    CHECK_RUNTIME(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK_RUNTIME(cudaGraphInstantiateWithFlags(&exec, graph, 0));
    CHECK_RUNTIME(cudaGraphInstantiateWithFlags(&updated, graph, 0));
    packed.left = (CUdeviceptr)(uintptr_t)&device[A];
    packed.output = (CUdeviceptr)(uintptr_t)&device[Second];
    CHECK_DRIVER(cuGraphExecKernelNodeSetParams_v2(updated, second, &modern),
                 CUDA_SUCCESS);
    packed.left = packed.output;
    packed.output = (CUdeviceptr)(uintptr_t)&device[Third];
    CHECK_RUNTIME(cudaGraphExecKernelNodeSetParams(updated, third, &runtime));
    packed = (struct VectorAddParameters){0};
    extra[1] = NULL;
    supplied_bytes = 0;
    length = 0;
    left = right = output = 0;
    CHECK_RUNTIME(cudaGraphDestroy(graph));
    for (unsigned int replay = 0; replay < 2; ++replay) {
        host[A] += replay;
        CHECK_RUNTIME(cudaMemcpy(device, host, sizeof(host), cudaMemcpyHostToDevice));
        CHECK_RUNTIME(cudaGraphLaunch(exec, stream));
        CHECK_RUNTIME(cudaStreamSynchronize(stream));
        CHECK_RUNTIME(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
        ASSERT(host[First] == 7 + replay && host[Second] == 11 + replay);
        ASSERT(host[Third] == 15 + replay && host[Guard] == 0xdeadbeef);
    }
    CHECK_RUNTIME(cudaGraphLaunch(updated, stream));
    CHECK_RUNTIME(cudaStreamSynchronize(stream));
    CHECK_RUNTIME(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    ASSERT(host[First] == 8 && host[Second] == 8);
    ASSERT(host[Third] == 12 && host[Guard] == 0xdeadbeef);
    CHECK_RUNTIME(cudaGraphExecDestroy(updated));
    CHECK_RUNTIME(cudaGraphExecDestroy(exec));
    CHECK_RUNTIME(cudaStreamDestroy(stream));
    CHECK_RUNTIME(cudaLibraryUnload(runtime_library));
    CHECK_DRIVER(cuLibraryUnload(driver_library), CUDA_SUCCESS);
    CHECK_RUNTIME(cudaFree(device));
    puts("PASS explicit Driver v1/v2 and Runtime kernel nodes, packed executable updates, dependencies and guarded replay");
}

typedef struct {
    CUdeviceptr output;
    uint8_t enabled;
    uint16_t bias;
    uint8_t three_bytes[3];
    uint8_t five_bytes[5];
    uint32_t count;
    void *parameters[6];
} LegacyKernelArguments;

static void set_legacy_arguments(LegacyKernelArguments *arguments,
                                 CUdeviceptr output)
{
    arguments->output = output;
    arguments->enabled = 1;
    arguments->bias = 23;
    const uint8_t three_bytes[3] = {2, 3, 4};
    const uint8_t five_bytes[5] = {5, 6, 7, 8, 9};
    for (size_t i = 0; i < sizeof(three_bytes); ++i)
        arguments->three_bytes[i] = three_bytes[i];
    for (size_t i = 0; i < sizeof(five_bytes); ++i)
        arguments->five_bytes[i] = five_bytes[i];
    arguments->count = 1;
    arguments->parameters[0] = &arguments->output;
    arguments->parameters[1] = &arguments->enabled;
    arguments->parameters[2] = &arguments->bias;
    arguments->parameters[3] = arguments->three_bytes;
    arguments->parameters[4] = arguments->five_bytes;
    arguments->parameters[5] = &arguments->count;
}

static void invalidate_legacy_arguments(LegacyKernelArguments *arguments)
{
    arguments->output = 0;
    arguments->enabled = 0;
    arguments->bias = 0;
    for (size_t i = 0; i < sizeof(arguments->three_bytes); ++i)
        arguments->three_bytes[i] = 0;
    for (size_t i = 0; i < sizeof(arguments->five_bytes); ++i)
        arguments->five_bytes[i] = 0;
    arguments->count = 0;
}

static void test_function_replacement(const char *vector_cubin,
                                     const char *legacy_cubin)
{
    const uint32_t a = 3, b = 4;
    const unsigned int length = 1;
    uint32_t *device_a = NULL, *device_b = NULL;
    uint32_t *device_source = NULL, *device_old_driver = NULL;
    uint32_t *device_new_driver = NULL, *device_old_runtime = NULL;
    uint32_t *device_new_runtime = NULL;
    CUmodule vector_module = NULL, legacy_module = NULL, cross_module = NULL;
    CUfunction vector_function = NULL, legacy_function = NULL;
    CUfunction cross_context_function = NULL;
    cudaStream_t stream = NULL;
    cudaGraph_t graph = NULL;
    cudaGraphExec_t driver_exec = NULL, runtime_exec = NULL, source_exec = NULL;
    cudaGraphNode_t node = NULL;
    CUcontext primary = NULL, explicit_context = NULL, popped = NULL;
    CUcontext current = NULL;
    CUdevice device = 0;

    CHECK_RUNTIME(cudaMalloc((void **)&device_a, sizeof(a)));
    CHECK_RUNTIME(cudaMalloc((void **)&device_b, sizeof(b)));
    CHECK_RUNTIME(cudaMalloc((void **)&device_source, sizeof(uint32_t)));
    CHECK_RUNTIME(cudaMalloc((void **)&device_old_driver, sizeof(uint32_t)));
    CHECK_RUNTIME(cudaMalloc((void **)&device_new_driver, sizeof(uint32_t)));
    CHECK_RUNTIME(cudaMalloc((void **)&device_old_runtime, sizeof(uint32_t)));
    CHECK_RUNTIME(cudaMalloc((void **)&device_new_runtime, sizeof(uint32_t)));
    CHECK_RUNTIME(cudaMemcpy(device_a, &a, sizeof(a), cudaMemcpyHostToDevice));
    CHECK_RUNTIME(cudaMemcpy(device_b, &b, sizeof(b), cudaMemcpyHostToDevice));
    CHECK_RUNTIME(cudaMemset(device_source, 0, sizeof(uint32_t)));
    CHECK_RUNTIME(cudaMemset(device_old_driver, 0, sizeof(uint32_t)));
    CHECK_RUNTIME(cudaMemset(device_new_driver, 0, sizeof(uint32_t)));
    CHECK_RUNTIME(cudaMemset(device_old_runtime, 0, sizeof(uint32_t)));
    CHECK_RUNTIME(cudaMemset(device_new_runtime, 0, sizeof(uint32_t)));

    CHECK_DRIVER(cuCtxGetCurrent(&primary), CUDA_SUCCESS);
    CHECK_DRIVER(cuModuleLoad(&vector_module, vector_cubin), CUDA_SUCCESS);
    CHECK_DRIVER(cuModuleGetFunction(&vector_function, vector_module,
                                     "vector_add"), CUDA_SUCCESS);
    CHECK_DRIVER(cuModuleLoad(&legacy_module, legacy_cubin), CUDA_SUCCESS);
    CHECK_DRIVER(cuModuleGetFunction(&legacy_function, legacy_module,
                                     "legacy_argument_sizes_kernel"), CUDA_SUCCESS);
    CHECK_RUNTIME(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    CUdeviceptr a_address = (CUdeviceptr)(uintptr_t)device_a;
    CUdeviceptr b_address = (CUdeviceptr)(uintptr_t)device_b;
    CUdeviceptr source_address = (CUdeviceptr)(uintptr_t)device_source;
    struct VectorAddParameters source = {a_address, b_address, source_address, length};
    size_t source_size = VECTOR_ADD_PARAMETER_BYTES;
    void *source_extra[] = {
        CU_LAUNCH_PARAM_BUFFER_POINTER, &source,
        CU_LAUNCH_PARAM_BUFFER_SIZE, &source_size,
        CU_LAUNCH_PARAM_END
    };
    CHECK_RUNTIME(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    CHECK_DRIVER(cuLaunchKernel(vector_function, 1, 1, 1, Threads, 1, 1, 0,
                                (CUstream)stream, NULL, source_extra),
                 CUDA_SUCCESS);
    CHECK_RUNTIME(cudaStreamEndCapture(stream, &graph));
    source = (struct VectorAddParameters){0};
    size_t node_count = 0;
    CHECK_RUNTIME(cudaGraphGetNodes(graph, NULL, &node_count));
    ASSERT(node_count == 1);
    CHECK_RUNTIME(cudaGraphGetNodes(graph, &node, &node_count));
    ASSERT(node_count == 1 && node);
    CHECK_RUNTIME(cudaGraphInstantiateWithFlags(&driver_exec, graph, 0));
    CHECK_RUNTIME(cudaGraphInstantiateWithFlags(&runtime_exec, graph, 0));

    CUdeviceptr old_driver_address = (CUdeviceptr)(uintptr_t)device_old_driver;
    void *old_driver_arguments[] = {
        &a_address, &b_address, &old_driver_address, (void *)&length
    };
    const CUDA_KERNEL_NODE_PARAMS_v2 old_driver_params = {
        .func = vector_function,
        .gridDimX = 1, .gridDimY = 1, .gridDimZ = 1,
        .blockDimX = Threads, .blockDimY = 1, .blockDimZ = 1,
        .sharedMemBytes = 0,
        .kernelParams = old_driver_arguments,
        .extra = NULL,
        .kern = NULL,
        .ctx = NULL
    };
    CHECK_DRIVER(cuGraphExecKernelNodeSetParams_v2(
                     (CUgraphExec)driver_exec, (CUgraphNode)node,
                     &old_driver_params), CUDA_SUCCESS);
    CHECK_RUNTIME(cudaGraphLaunch(driver_exec, stream));

    LegacyKernelArguments invalid_arguments;
    set_legacy_arguments(&invalid_arguments,
                         (CUdeviceptr)(uintptr_t)device_new_driver);
    invalid_arguments.parameters[4] = NULL;
    const CUDA_KERNEL_NODE_PARAMS_v2 invalid_function_params = {
        .func = legacy_function,
        .gridDimX = 1, .gridDimY = 1, .gridDimZ = 1,
        .blockDimX = 32, .blockDimY = 1, .blockDimZ = 1,
        .sharedMemBytes = 0,
        .kernelParams = invalid_arguments.parameters,
        .extra = NULL,
        .kern = NULL,
        .ctx = NULL
    };
    CHECK_DRIVER(cuGraphExecKernelNodeSetParams_v2(
                     (CUgraphExec)driver_exec, (CUgraphNode)node,
                     &invalid_function_params), CUDA_ERROR_INVALID_VALUE);

    LegacyKernelArguments driver_arguments;
    set_legacy_arguments(&driver_arguments,
                         (CUdeviceptr)(uintptr_t)device_new_driver);
    const CUDA_KERNEL_NODE_PARAMS_v2 driver_params = {
        .func = legacy_function,
        .gridDimX = 1, .gridDimY = 1, .gridDimZ = 1,
        .blockDimX = 32, .blockDimY = 1, .blockDimZ = 1,
        .sharedMemBytes = 0,
        .kernelParams = driver_arguments.parameters,
        .extra = NULL,
        .kern = NULL,
        .ctx = NULL
    };
    CHECK_DRIVER(cuGraphExecKernelNodeSetParams_v2(
                     (CUgraphExec)driver_exec, (CUgraphNode)node,
                     &driver_params), CUDA_SUCCESS);
    invalidate_legacy_arguments(&driver_arguments);
    CHECK_RUNTIME(cudaGraphLaunch(driver_exec, stream));

    CUdeviceptr old_runtime_address = (CUdeviceptr)(uintptr_t)device_old_runtime;
    void *old_runtime_arguments[] = {
        &a_address, &b_address, &old_runtime_address, (void *)&length
    };
    const struct cudaKernelNodeParams old_runtime_params = {
        .func = (void *)vector_function,
        .gridDim = {1, 1, 1},
        .blockDim = {Threads, 1, 1},
        .sharedMemBytes = 0,
        .kernelParams = old_runtime_arguments,
        .extra = NULL
    };
    CHECK_RUNTIME(cudaGraphExecKernelNodeSetParams(
        runtime_exec, node, &old_runtime_params));
    CHECK_RUNTIME(cudaGraphLaunch(runtime_exec, stream));

    LegacyKernelArguments runtime_arguments;
    set_legacy_arguments(&runtime_arguments,
                         (CUdeviceptr)(uintptr_t)device_new_runtime);
    const struct cudaKernelNodeParams runtime_params = {
        .func = (void *)legacy_function,
        .gridDim = {1, 1, 1},
        .blockDim = {32, 1, 1},
        .sharedMemBytes = 0,
        .kernelParams = runtime_arguments.parameters,
        .extra = NULL
    };
    CHECK_RUNTIME(cudaGraphExecKernelNodeSetParams(
        runtime_exec, node, &runtime_params));
    invalidate_legacy_arguments(&runtime_arguments);
    CHECK_RUNTIME(cudaGraphLaunch(runtime_exec, stream));
    CHECK_RUNTIME(cudaStreamSynchronize(stream));

    CHECK_DRIVER(cuDeviceGet(&device, 0), CUDA_SUCCESS);
    CHECK_DRIVER(cuCtxCreate_v2(&explicit_context, 0, device), CUDA_SUCCESS);
    CHECK_DRIVER(cuModuleLoad(&cross_module, legacy_cubin), CUDA_SUCCESS);
    CHECK_DRIVER(cuModuleGetFunction(&cross_context_function, cross_module,
                                     "legacy_argument_sizes_kernel"),
                 CUDA_SUCCESS);
    CHECK_DRIVER(cuCtxPopCurrent_v2(&popped), CUDA_SUCCESS);
    ASSERT(popped == explicit_context);
    CHECK_DRIVER(cuCtxGetCurrent(&current), CUDA_SUCCESS);
    ASSERT(current == primary);

    CHECK_RUNTIME(cudaMemset(device_new_driver, 0, sizeof(uint32_t)));
    LegacyKernelArguments cross_arguments;
    set_legacy_arguments(&cross_arguments,
                         (CUdeviceptr)(uintptr_t)device_new_driver);
    const CUDA_KERNEL_NODE_PARAMS_v2 cross_context_params = {
        .func = cross_context_function,
        .gridDimX = 1, .gridDimY = 1, .gridDimZ = 1,
        .blockDimX = 32, .blockDimY = 1, .blockDimZ = 1,
        .sharedMemBytes = 0,
        .kernelParams = cross_arguments.parameters,
        .extra = NULL,
        .kern = NULL,
        .ctx = NULL
    };
    CHECK_DRIVER(cuGraphExecKernelNodeSetParams_v2(
                     (CUgraphExec)driver_exec, (CUgraphNode)node,
                     &cross_context_params), CUDA_ERROR_INVALID_CONTEXT);

    CHECK_DRIVER(cuCtxPushCurrent_v2(explicit_context), CUDA_SUCCESS);
    CHECK_DRIVER(cuModuleUnload(cross_module), CUDA_SUCCESS);
    CHECK_DRIVER(cuCtxDestroy_v2(explicit_context), CUDA_SUCCESS);
    explicit_context = NULL;
    CHECK_DRIVER(cuCtxGetCurrent(&current), CUDA_SUCCESS);
    ASSERT(current == primary);

    CHECK_RUNTIME(cudaGraphInstantiateWithFlags(&source_exec, graph, 0));
    CHECK_RUNTIME(cudaGraphLaunch(driver_exec, stream));
    CHECK_RUNTIME(cudaGraphLaunch(source_exec, stream));
    CHECK_RUNTIME(cudaStreamSynchronize(stream));

    uint32_t actual_source = 0, actual_old_driver = 0, actual_new_driver = 0;
    uint32_t actual_old_runtime = 0, actual_new_runtime = 0;
    CHECK_RUNTIME(cudaMemcpy(&actual_source, device_source, sizeof(actual_source),
                             cudaMemcpyDeviceToHost));
    CHECK_RUNTIME(cudaMemcpy(&actual_old_driver, device_old_driver,
                             sizeof(actual_old_driver), cudaMemcpyDeviceToHost));
    CHECK_RUNTIME(cudaMemcpy(&actual_new_driver, device_new_driver,
                             sizeof(actual_new_driver), cudaMemcpyDeviceToHost));
    CHECK_RUNTIME(cudaMemcpy(&actual_old_runtime, device_old_runtime,
                             sizeof(actual_old_runtime), cudaMemcpyDeviceToHost));
    CHECK_RUNTIME(cudaMemcpy(&actual_new_runtime, device_new_runtime,
                             sizeof(actual_new_runtime), cudaMemcpyDeviceToHost));
    const uint32_t expected_legacy = 1000u + 23u + 2u * 3u + 3u * 5u + 4u * 7u +
        5u * 11u + 6u * 12u + 7u * 13u + 8u * 14u + 9u * 15u;
    ASSERT(actual_source == 7);
    ASSERT(actual_old_driver == 7);
    ASSERT(actual_new_driver == expected_legacy);
    ASSERT(actual_old_runtime == 7);
    ASSERT(actual_new_runtime == expected_legacy);
    puts("PASS exec kernel function replacement validates signatures and context, preserves queued launches");

    if (source_exec)
        cudaGraphExecDestroy(source_exec);
    if (runtime_exec)
        cudaGraphExecDestroy(runtime_exec);
    if (driver_exec)
        cudaGraphExecDestroy(driver_exec);
    if (graph)
        cudaGraphDestroy(graph);
    if (stream)
        cudaStreamDestroy(stream);
    if (legacy_module)
        cuModuleUnload(legacy_module);
    if (vector_module)
        cuModuleUnload(vector_module);
    if (device_new_runtime)
        cudaFree(device_new_runtime);
    if (device_old_runtime)
        cudaFree(device_old_runtime);
    if (device_new_driver)
        cudaFree(device_new_driver);
    if (device_old_driver)
        cudaFree(device_old_driver);
    if (device_source)
        cudaFree(device_source);
    if (device_b)
        cudaFree(device_b);
    if (device_a)
        cudaFree(device_a);
}

int main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "usage: cuda_graph_exec_kernel_params vector_add.cubin legacy_argument_sizes.cubin\n");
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
    if (passed) {
        test_function_replacement(argv[1], argv[2]);
        test_explicit_kernel_nodes(argv[1]);
    }
    return passed ? 0 : 1;
}
