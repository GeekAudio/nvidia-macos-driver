#define _DARWIN_C_SOURCE 1
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define REQUIRE(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "line %d: %s\n", __LINE__, #condition); \
        goto cleanup; \
    } \
} while (0)

static int read_dot(const char *path, char *text, size_t capacity)
{
    FILE *input = fopen(path, "r");
    if (!input)
        return 0;
    size_t length = fread(text, 1, capacity - 1, input);
    const int complete = feof(input) && !ferror(input);
    const int closed = fclose(input) == 0;
    text[length] = '\0';
    return complete && closed;
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: %s vector_add.sm_86.cubin\n", argv[0]);
        return 2;
    }

    char directory[] = "/tmp/nvk-cuda-dot-test.XXXXXX";
    if (!mkdtemp(directory))
        return 1;
    char output[sizeof(directory) + sizeof("/graph.dot")];
    snprintf(output, sizeof(output), "%s/graph.dot", directory);
    char text[8192];

    enum { ELEMENTS = 4 };
    const size_t bytes = ELEMENTS * sizeof(unsigned int);
    unsigned int count = ELEMENTS;
    unsigned int *host_in = NULL, *host_out = NULL;
    unsigned int *a = NULL, *b = NULL, *c = NULL;
    cudaStream_t stream = NULL;
    cudaGraph_t graph = NULL;
    cudaGraphExec_t exec = NULL;
    CUmodule module = NULL;
    CUfunction kernel = NULL;
    int result = 1;

    REQUIRE(cudaMallocHost((void **)&host_in, bytes) == cudaSuccess);
    REQUIRE(cudaMallocHost((void **)&host_out, bytes) == cudaSuccess);
    REQUIRE(cudaMalloc((void **)&a, bytes) == cudaSuccess);
    REQUIRE(cudaMalloc((void **)&b, bytes) == cudaSuccess);
    REQUIRE(cudaMalloc((void **)&c, bytes) == cudaSuccess);
    REQUIRE(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
    for (unsigned int i = 0; i < count; ++i) {
        host_in[i] = i + 1u;
        host_out[i] = 0xffffffffu;
    }
    REQUIRE(cuModuleLoad(&module, argv[1]) == CUDA_SUCCESS);
    REQUIRE(cuModuleGetFunction(&kernel, module, "vector_add") == CUDA_SUCCESS);
    void *driver_entry = NULL;
    CUdriverProcAddressQueryResult entry_status;
    REQUIRE(cuGetProcAddress_v2("cuGraphDebugDotPrint", &driver_entry, 11030,
                                CU_GET_PROC_ADDRESS_DEFAULT, &entry_status) == CUDA_SUCCESS);
    REQUIRE(entry_status == CU_GET_PROC_ADDRESS_SUCCESS &&
            driver_entry == (void *)cuGraphDebugDotPrint);

    /* The Driver and Runtime must observe the same captured graph. */
    void *arguments[] = {&a, &b, &c, &count};
    REQUIRE(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess);
    REQUIRE(cudaMemcpyAsync(a, host_in, bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess);
    REQUIRE(cudaMemsetAsync(b, 0, bytes, stream) == cudaSuccess);
    REQUIRE(cuLaunchKernel(kernel, 1, 1, 1, ELEMENTS, 1, 1, 0,
                           (CUstream)stream, arguments, NULL) == CUDA_SUCCESS);
    REQUIRE(cudaMemcpyAsync(host_out, c, bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess);
    REQUIRE(cudaStreamEndCapture(stream, &graph) == cudaSuccess);

    REQUIRE(cuGraphDebugDotPrint(graph, output, 0) == CUDA_SUCCESS);
    REQUIRE(read_dot(output, text, sizeof(text)));
    REQUIRE(strstr(text, "digraph CUDA"));
    REQUIRE(strstr(text, "Memcpy 0 HtoD"));
    REQUIRE(strstr(text, "Memset 1"));
    REQUIRE(strstr(text, "Kernel 2\\nvector_add"));
    REQUIRE(strstr(text, "Memcpy 3 DtoH"));
    REQUIRE(strstr(text, "n0 -> n1") && strstr(text, "n1 -> n2") && strstr(text, "n2 -> n3"));
    REQUIRE(!strstr(text, "function=") && !strstr(text, "grid="));

    REQUIRE(cudaGraphDebugDotPrint(graph, output, cudaGraphDebugDotFlagsVerbose) == cudaSuccess);
    REQUIRE(read_dot(output, text, sizeof(text)));
    REQUIRE(strstr(text, "cudaKernelNodeParams grid=(1,1,1) block=(4,1,1)"));
    REQUIRE(strstr(text, "function=") && strstr(text, "node=") && strstr(text, "edge=2"));
    REQUIRE(strstr(text, "bytes=16 value=0") && strstr(text, "priority=0"));

    REQUIRE(cudaGraphDebugDotPrint(graph, directory, 0) == cudaErrorOperatingSystem);
    REQUIRE(cudaGraphDebugDotPrint(graph, output, 1u << 31) == cudaErrorInvalidValue);
    REQUIRE(cuGraphDebugDotPrint(NULL, output, 0) == CUDA_ERROR_INVALID_VALUE);
    REQUIRE(read_dot(output, text, sizeof(text)) && strstr(text, "edge=2"));
    for (unsigned int i = 0; i < count; ++i)
        REQUIRE(host_out[i] == 0xffffffffu);

    REQUIRE(cudaGraphInstantiateWithFlags(&exec, graph, 0) == cudaSuccess);
    REQUIRE(cudaGraphLaunch(exec, stream) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
    for (unsigned int i = 0; i < count; ++i)
        REQUIRE(host_out[i] == host_in[i]);
    puts("PASS CUDA Driver and Runtime DOT output, diagnostics, and graph replay");
    result = 0;

cleanup:
    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
    if (stream) cudaStreamDestroy(stream);
    if (module) cuModuleUnload(module);
    if (c) cudaFree(c);
    if (b) cudaFree(b);
    if (a) cudaFree(a);
    if (host_out) cudaFreeHost(host_out);
    if (host_in) cudaFreeHost(host_in);
    unlink(output);
    rmdir(directory);
    return result;
}
