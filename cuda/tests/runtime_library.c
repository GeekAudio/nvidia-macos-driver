#define _POSIX_C_SOURCE 200809L

#include <cuda_runtime_api.h>

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    kElementCount = 257,
    kThreadsPerBlock = 64,
    kDynamicSharedLimit = 32768,
    kContextSharedLimit = 16384,
    kGuardWord = 0xa5a5a5a5u,
    kUnwrittenWord = 0xdeadbeefu,
    kMaximumImageBytes = 256 * 1024 * 1024
};

typedef struct JitDiagnostics {
    enum cudaJitOption options[5];
    void *values[5];
    char error_log[4096];
    char info_log[8192];
} JitDiagnostics;

static const char *g_case = "Runtime library";

static int runtime_ok(cudaError_t result, const char *operation)
{
    if (result == cudaSuccess)
        return 1;

    fprintf(stderr, "FAIL %s: %s returned %s (%d): %s\n", g_case,
            operation, cudaGetErrorName(result), (int)result,
            cudaGetErrorString(result));
    return 0;
}

#define RT(call) do { \
    if (!runtime_ok((call), #call)) \
        goto cleanup; \
} while (0)

static int expect_error(cudaError_t result, cudaError_t first,
                        cudaError_t second, cudaError_t third,
                        const char *operation)
{
    if (result == first || result == second || result == third) {
        printf("PASS %s: %s returned %s (%d)\n", g_case, operation,
               cudaGetErrorName(result), (int)result);
        (void)cudaGetLastError();
        return 1;
    }

    fprintf(stderr, "FAIL %s: %s returned %s (%d), expected %s, %s or %s\n",
            g_case, operation, cudaGetErrorName(result), (int)result,
            cudaGetErrorName(first), cudaGetErrorName(second),
            cudaGetErrorName(third));
    (void)cudaGetLastError();
    return 0;
}

static int read_image(const char *path, uint8_t **bytes, size_t *length)
{
    FILE *file = fopen(path, "rb");
    if (!file) {
        perror(path);
        return 0;
    }

    if (fseek(file, 0, SEEK_END) != 0) {
        perror("fseek image");
        fclose(file);
        return 0;
    }
    long end = ftell(file);
    if (end <= 0 || end > kMaximumImageBytes ||
        fseek(file, 0, SEEK_SET) != 0) {
        fprintf(stderr, "invalid image size in %s\n", path);
        fclose(file);
        return 0;
    }

    uint8_t *image = malloc((size_t)end + 1);
    if (!image) {
        fprintf(stderr, "out of memory reading %s\n", path);
        fclose(file);
        return 0;
    }
    size_t read_count = fread(image, 1, (size_t)end, file);
    if (read_count != (size_t)end || ferror(file)) {
        fprintf(stderr, "could not read complete image %s\n", path);
        free(image);
        fclose(file);
        return 0;
    }
    fclose(file);

    /* PTX expects NUL termination. The extra byte is ignored for binaries. */
    image[read_count] = 0;
    *bytes = image;
    *length = read_count;
    return 1;
}

static void init_jit_diagnostics(JitDiagnostics *diagnostics)
{
    memset(diagnostics, 0, sizeof(*diagnostics));

    diagnostics->options[0] = cudaJitErrorLogBuffer;
    diagnostics->values[0] = diagnostics->error_log;
    diagnostics->options[1] = cudaJitErrorLogBufferSizeBytes;
    diagnostics->values[1] = (void *)(uintptr_t)sizeof(diagnostics->error_log);
    diagnostics->options[2] = cudaJitInfoLogBuffer;
    diagnostics->values[2] = diagnostics->info_log;
    diagnostics->options[3] = cudaJitInfoLogBufferSizeBytes;
    diagnostics->values[3] = (void *)(uintptr_t)sizeof(diagnostics->info_log);
    diagnostics->options[4] = cudaJitLogVerbose;
    diagnostics->values[4] = (void *)(uintptr_t)1;
}

static void print_jit_diagnostics(const char *source,
                                  const JitDiagnostics *diagnostics)
{
    if (diagnostics->info_log[0])
        fprintf(stdout, "JIT info (%s):\n%s\n", source,
                diagnostics->info_log);
    if (diagnostics->error_log[0])
        fprintf(stderr, "JIT errors (%s):\n%s\n", source,
                diagnostics->error_log);
}

static int load_library_data(const char *path, cudaLibrary_t *library,
                             int preserve_source, uint8_t **source,
                             size_t *source_size)
{
    JitDiagnostics diagnostics;
    init_jit_diagnostics(&diagnostics);
    if (!read_image(path, source, source_size))
        return 0;

    cudaError_t result = cudaLibraryLoadData(
        library, *source, diagnostics.options, diagnostics.values,
        (unsigned int)(sizeof(diagnostics.options) /
                       sizeof(diagnostics.options[0])),
        NULL, NULL, 0);
    print_jit_diagnostics(path, &diagnostics);
    if (!runtime_ok(result, "cudaLibraryLoadData"))
        return 0;

    if (!preserve_source) {
        /* Default semantics require an owned copy, even if JIT loading is lazy. */
        memset(*source, 0, *source_size);
        free(*source);
        *source = NULL;
        *source_size = 0;
        puts("PASS Runtime library: LoadData copied the image before returning");
    }
    return 1;
}

static int load_library_file(const char *path, cudaLibrary_t *library)
{
    JitDiagnostics diagnostics;
    init_jit_diagnostics(&diagnostics);
    cudaError_t result = cudaLibraryLoadFromFile(
        library, path, diagnostics.options, diagnostics.values,
        (unsigned int)(sizeof(diagnostics.options) /
                       sizeof(diagnostics.options[0])),
        NULL, NULL, 0);
    print_jit_diagnostics(path, &diagnostics);
    return runtime_ok(result, "cudaLibraryLoadFromFile");
}

static int check_kernel_metadata(cudaLibrary_t library, cudaKernel_t *kernel_out,
                                 int set_attribute, int *attribute_set)
{
    unsigned int count = 0;
    cudaKernel_t enumerated = NULL;
    cudaKernel_t named = NULL;
    const char *name = NULL;
    struct cudaFuncAttributes attributes;
    const size_t expected_offsets[4] = {0, 8, 16, 24};
    const size_t expected_sizes[4] = {
        sizeof(void *), sizeof(void *), sizeof(void *), sizeof(uint32_t)
    };

    RT(cudaLibraryGetKernelCount(&count, library));
    if (count != 1) {
        fprintf(stderr, "FAIL %s: vector_add image has %u kernels, expected 1\n",
                g_case, count);
        goto cleanup;
    }
    RT(cudaLibraryEnumerateKernels(&enumerated, 1, library));
    RT(cudaLibraryGetKernel(&named, library, "vector_add"));
    if (!enumerated || named != enumerated) {
        fprintf(stderr,
                "FAIL %s: enumeration and name lookup returned different kernel handles\n",
                g_case);
        goto cleanup;
    }

    cudaKernel_t missing = NULL;
    if (!expect_error(cudaLibraryGetKernel(&missing, library,
                                           "missing_runtime_library_kernel"),
                      cudaErrorSymbolNotFound, cudaErrorSymbolNotFound,
                      cudaErrorSymbolNotFound,
                      "cudaLibraryGetKernel(missing name)"))
        goto cleanup;

    RT(cudaFuncGetName(&name, (const void *)named));
    if (!name || strcmp(name, "vector_add") != 0) {
        fprintf(stderr, "FAIL %s: kernel name is %s, expected vector_add\n",
                g_case, name ? name : "NULL");
        goto cleanup;
    }
    RT(cudaFuncGetAttributes(&attributes, (const void *)named));
    if (attributes.maxThreadsPerBlock < (int)kThreadsPerBlock ||
        attributes.binaryVersion != 86) {
        fprintf(stderr,
                "FAIL %s: attributes report maxThreadsPerBlock=%d binaryVersion=%d\n",
                g_case, attributes.maxThreadsPerBlock,
                attributes.binaryVersion);
        goto cleanup;
    }

    for (size_t index = 0; index < 4; ++index) {
        size_t offset = SIZE_MAX;
        size_t size = SIZE_MAX;
        RT(cudaFuncGetParamInfo((const void *)named, index, &offset, &size));
        if (offset != expected_offsets[index] || size != expected_sizes[index]) {
            fprintf(stderr,
                    "FAIL %s: parameter %zu ABI is offset=%zu size=%zu, expected offset=%zu size=%zu\n",
                    g_case, index, offset, size,
                    expected_offsets[index], expected_sizes[index]);
            goto cleanup;
        }
    }

    if (set_attribute) {
        int device = 0;
        RT(cudaGetDevice(&device));
        RT(cudaKernelSetAttributeForDevice(
            named, cudaFuncAttributeMaxDynamicSharedMemorySize,
            kDynamicSharedLimit, device));
        RT(cudaFuncGetAttributes(&attributes, (const void *)named));
        if (attributes.maxDynamicSharedSizeBytes != kDynamicSharedLimit) {
            fprintf(stderr,
                    "FAIL %s: dynamic shared limit is %d after setting %d\n",
                    g_case, attributes.maxDynamicSharedSizeBytes,
                    kDynamicSharedLimit);
            goto cleanup;
        }
        RT(cudaFuncSetAttribute((const void *)named,
                                cudaFuncAttributeMaxDynamicSharedMemorySize,
                                kContextSharedLimit));
        RT(cudaKernelSetAttributeForDevice(
            named, cudaFuncAttributeMaxDynamicSharedMemorySize,
            kDynamicSharedLimit, device));
        RT(cudaFuncGetAttributes(&attributes, (const void *)named));
        if (attributes.maxDynamicSharedSizeBytes != kContextSharedLimit) {
            fprintf(stderr, "FAIL %s: function shared-memory limit took no precedence (got %d)\n",
                    g_case, attributes.maxDynamicSharedSizeBytes);
            goto cleanup;
        }
        if (attribute_set)
            *attribute_set = 1;
        puts("PASS Runtime library: device kernel dynamic shared limit and function override");
    }

    *kernel_out = named;
    printf("PASS Runtime library metadata: %u kernel, name, attributes and four parameter offsets/sizes\n",
           count);
    return 1;

cleanup:
    return 0;
}

static void fill_vectors(uint32_t *a, uint32_t *b, uint32_t *output,
                         unsigned int seed)
{
    for (unsigned int i = 0; i < kElementCount; ++i) {
        a[i] = UINT32_C(0x31415927) + seed + i * UINT32_C(2654435761);
        b[i] = (i ^ (seed + UINT32_C(0x87654321))) * 17u;
    }
    output[0] = kGuardWord;
    output[kElementCount + 1] = kGuardWord;
    for (unsigned int i = 1; i <= kElementCount; ++i)
        output[i] = kUnwrittenWord;
}

static int verify_vector_output(const uint32_t *host_a, const uint32_t *host_b,
                                const uint32_t *host_output, const char *route)
{
    if (host_output[0] != kGuardWord ||
        host_output[kElementCount + 1] != kGuardWord) {
        fprintf(stderr, "FAIL %s: %s changed guards to %08x and %08x\n",
                g_case, route, host_output[0],
                host_output[kElementCount + 1]);
        return 0;
    }
    for (unsigned int i = 0; i < kElementCount; ++i) {
        uint32_t expected = host_a[i] + host_b[i];
        if (host_output[i + 1] != expected) {
            fprintf(stderr, "FAIL %s: %s output[%u]=%08x, expected %08x\n",
                    g_case, route, i, host_output[i + 1], expected);
            return 0;
        }
    }
    printf("PASS %s: %s, n=%u, guards intact\n",
           g_case, route, kElementCount);
    return 1;
}

static int launch_and_verify(cudaKernel_t kernel, cudaStream_t stream,
                             uint32_t *device_a, uint32_t *device_b,
                             uint32_t *device_output, unsigned int seed,
                             const char *route, int use_extended_launch)
{
    uint32_t host_a[kElementCount];
    uint32_t host_b[kElementCount];
    uint32_t host_output[kElementCount + 2];
    uint32_t count = kElementCount;
    uint32_t *output_interior = device_output + 1;
    void *arguments[] = {&device_a, &device_b, &output_interior, &count};
    const dim3 grid = {(kElementCount + kThreadsPerBlock - 1) /
                       kThreadsPerBlock, 1, 1};
    const dim3 block = {kThreadsPerBlock, 1, 1};

    fill_vectors(host_a, host_b, host_output, seed);
    if (!runtime_ok(cudaMemcpyAsync(device_a, host_a, sizeof(host_a),
                                    cudaMemcpyHostToDevice, stream),
                    "cudaMemcpyAsync(input A)") ||
        !runtime_ok(cudaMemcpyAsync(device_b, host_b, sizeof(host_b),
                                    cudaMemcpyHostToDevice, stream),
                    "cudaMemcpyAsync(input B)") ||
        !runtime_ok(cudaMemcpyAsync(device_output, host_output,
                                    sizeof(host_output),
                                    cudaMemcpyHostToDevice, stream),
                    "cudaMemcpyAsync(output guards)"))
        return 0;

    if (use_extended_launch) {
        cudaLaunchConfig_t config;
        memset(&config, 0, sizeof(config));
        config.gridDim = grid;
        config.blockDim = block;
        config.dynamicSmemBytes = 0;
        config.stream = stream;
        if (!runtime_ok(cudaLaunchKernelExC(&config, (const void *)kernel,
                                            arguments),
                        "cudaLaunchKernelExC((cudaKernel_t)kernel)"))
            return 0;
    } else if (!runtime_ok(cudaLaunchKernel((const void *)kernel, grid, block,
                                           arguments, 0, stream),
                          "cudaLaunchKernel((cudaKernel_t)kernel)")) {
        return 0;
    }

    if (!runtime_ok(cudaMemcpyAsync(host_output, device_output,
                                    sizeof(host_output),
                                    cudaMemcpyDeviceToHost, stream),
                    "cudaMemcpyAsync(output)") ||
        !runtime_ok(cudaStreamSynchronize(stream), "cudaStreamSynchronize"))
        return 0;

    return verify_vector_output(host_a, host_b, host_output, route);
}

static int capture_and_replay(cudaKernel_t kernel, cudaStream_t stream,
                              uint32_t *device_a, uint32_t *device_b,
                              uint32_t *device_output)
{
    uint32_t host_a[kElementCount];
    uint32_t host_b[kElementCount];
    uint32_t host_output[kElementCount + 2];
    uint32_t count = kElementCount;
    uint32_t *output_interior = device_output + 1;
    void *arguments[] = {&device_a, &device_b, &output_interior, &count};
    const dim3 grid = {(kElementCount + kThreadsPerBlock - 1) /
                       kThreadsPerBlock, 1, 1};
    const dim3 block = {kThreadsPerBlock, 1, 1};
    cudaGraph_t graph = NULL;
    cudaGraphExec_t executable = NULL;
    int capture_active = 0;
    int succeeded = 0;

    fill_vectors(host_a, host_b, host_output, 0x51u);
    if (!runtime_ok(cudaMemcpyAsync(device_a, host_a, sizeof(host_a),
                                    cudaMemcpyHostToDevice, stream),
                    "cudaMemcpyAsync(graph input A)") ||
        !runtime_ok(cudaMemcpyAsync(device_b, host_b, sizeof(host_b),
                                    cudaMemcpyHostToDevice, stream),
                    "cudaMemcpyAsync(graph input B)") ||
        !runtime_ok(cudaMemcpyAsync(device_output, host_output,
                                    sizeof(host_output),
                                    cudaMemcpyHostToDevice, stream),
                    "cudaMemcpyAsync(graph guards)") ||
        !runtime_ok(cudaStreamSynchronize(stream),
                    "cudaStreamSynchronize(before capture)"))
        goto cleanup;

    if (!runtime_ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
                    "cudaStreamBeginCapture"))
        goto cleanup;
    capture_active = 1;
    if (!runtime_ok(cudaLaunchKernel((const void *)kernel, grid, block,
                                     arguments, 0, stream),
                    "cudaLaunchKernel((cudaKernel_t)kernel) during capture"))
        goto cleanup;
    if (!runtime_ok(cudaStreamEndCapture(stream, &graph), "cudaStreamEndCapture"))
        goto cleanup;
    capture_active = 0;
    if (!graph) {
        fprintf(stderr, "FAIL %s: stream capture returned a NULL graph\n", g_case);
        goto cleanup;
    }
    if (!runtime_ok(cudaGraphInstantiate(&executable, graph, 0),
                    "cudaGraphInstantiate"))
        goto cleanup;

    for (unsigned int replay = 0; replay < 2; ++replay) {
        unsigned int seed = 0x51u + replay;
        fill_vectors(host_a, host_b, host_output, seed);
        if (replay != 0 &&
            (!runtime_ok(cudaMemcpyAsync(device_a, host_a, sizeof(host_a),
                                         cudaMemcpyHostToDevice, stream),
                         "cudaMemcpyAsync(graph replay input A)") ||
             !runtime_ok(cudaMemcpyAsync(device_b, host_b, sizeof(host_b),
                                         cudaMemcpyHostToDevice, stream),
                         "cudaMemcpyAsync(graph replay input B)") ||
             !runtime_ok(cudaMemcpyAsync(device_output, host_output,
                                         sizeof(host_output),
                                         cudaMemcpyHostToDevice, stream),
                         "cudaMemcpyAsync(graph replay guards)")))
            goto cleanup;
        if (!runtime_ok(cudaGraphLaunch(executable, stream), "cudaGraphLaunch") ||
            !runtime_ok(cudaMemcpyAsync(host_output, device_output,
                                        sizeof(host_output),
                                        cudaMemcpyDeviceToHost, stream),
                        "cudaMemcpyAsync(graph output)") ||
            !runtime_ok(cudaStreamSynchronize(stream),
                        "cudaStreamSynchronize(graph replay)"))
            goto cleanup;
        if (!verify_vector_output(host_a, host_b, host_output,
                                  replay == 0 ? "Runtime kernel graph capture/replay"
                                              : "Runtime kernel graph second replay"))
            goto cleanup;
    }
    succeeded = 1;

cleanup:
    if (capture_active) {
        cudaGraph_t abandoned_graph = NULL;
        cudaError_t result = cudaStreamEndCapture(stream, &abandoned_graph);
        if (!runtime_ok(result, "cudaStreamEndCapture(cleanup)"))
            succeeded = 0;
        if (abandoned_graph &&
            !runtime_ok(cudaGraphDestroy(abandoned_graph),
                        "cudaGraphDestroy(abandoned capture)"))
            succeeded = 0;
    }
    if (executable &&
        !runtime_ok(cudaGraphExecDestroy(executable), "cudaGraphExecDestroy"))
        succeeded = 0;
    if (graph &&
        !runtime_ok(cudaGraphDestroy(graph), "cudaGraphDestroy"))
        succeeded = 0;
    return succeeded;
}

static int check_globals(const char *path)
{
    cudaLibrary_t library = NULL;
    uint8_t *source = NULL;
    size_t source_size = 0;
    void *writable = NULL;
    void *constant = NULL;
    size_t writable_size = 0;
    size_t constant_size = 0;
    int succeeded = 0;

    if (!load_library_data(path, &library, 0, &source, &source_size))
        goto cleanup;
    RT(cudaLibraryGetGlobal(&writable, &writable_size, library, "writable_value"));
    RT(cudaLibraryGetGlobal(&constant, &constant_size, library, "constant_value"));
    if (!writable || !constant || writable_size != sizeof(uint32_t) ||
        constant_size != sizeof(uint32_t)) {
        fprintf(stderr,
                "FAIL %s: global addresses/sizes are %p/%zu and %p/%zu, expected 4-byte globals\n",
                g_case, writable, writable_size, constant, constant_size);
        goto cleanup;
    }

    uint32_t value = 0;
    RT(cudaMemcpy(&value, writable, sizeof(value), cudaMemcpyDeviceToHost));
    if (value != 7) {
        fprintf(stderr, "FAIL %s: writable_value starts at %u, expected 7\n",
                g_case, value);
        goto cleanup;
    }
    RT(cudaMemcpy(&value, constant, sizeof(value), cudaMemcpyDeviceToHost));
    if (value != 5) {
        fprintf(stderr, "FAIL %s: constant_value is %u, expected 5\n",
                g_case, value);
        goto cleanup;
    }

    value = 9;
    RT(cudaMemcpy(writable, &value, sizeof(value), cudaMemcpyHostToDevice));
    value = 0;
    RT(cudaMemcpy(&value, writable, sizeof(value), cudaMemcpyDeviceToHost));
    if (value != 9) {
        fprintf(stderr, "FAIL %s: writable_value read back %u after write 9\n",
                g_case, value);
        goto cleanup;
    }

    void *missing = NULL;
    size_t missing_size = 0;
    if (!expect_error(cudaLibraryGetGlobal(&missing, &missing_size, library,
                                            "missing_runtime_library_global"),
                      cudaErrorSymbolNotFound, cudaErrorSymbolNotFound,
                      cudaErrorSymbolNotFound,
                      "cudaLibraryGetGlobal(missing name)"))
        goto cleanup;
    puts("PASS Runtime library globals: address, size, initial data, writable copy and missing-name error");
    succeeded = 1;

cleanup:
    if (source)
        free(source);
    if (library &&
        !runtime_ok(cudaLibraryUnload(library), "cudaLibraryUnload(global image)"))
        succeeded = 0;
    return succeeded;
}

static int allocate_launch_resources(cudaStream_t *stream, uint32_t **device_a,
                                     uint32_t **device_b,
                                     uint32_t **device_output)
{
    RT(cudaStreamCreateWithFlags(stream, cudaStreamNonBlocking));
    RT(cudaMalloc((void **)device_a, kElementCount * sizeof(uint32_t)));
    RT(cudaMalloc((void **)device_b, kElementCount * sizeof(uint32_t)));
    RT(cudaMalloc((void **)device_output,
                  (kElementCount + 2) * sizeof(uint32_t)));
    return 1;

cleanup:
    return 0;
}

static int release_launch_resources(cudaStream_t *stream, uint32_t **device_a,
                                    uint32_t **device_b,
                                    uint32_t **device_output)
{
    int succeeded = 1;
    if (*device_output) {
        if (!runtime_ok(cudaFree(*device_output), "cudaFree(output)"))
            succeeded = 0;
        *device_output = NULL;
    }
    if (*device_b) {
        if (!runtime_ok(cudaFree(*device_b), "cudaFree(input B)"))
            succeeded = 0;
        *device_b = NULL;
    }
    if (*device_a) {
        if (!runtime_ok(cudaFree(*device_a), "cudaFree(input A)"))
            succeeded = 0;
        *device_a = NULL;
    }
    if (*stream) {
        if (!runtime_ok(cudaStreamDestroy(*stream), "cudaStreamDestroy"))
            succeeded = 0;
        *stream = NULL;
    }
    return succeeded;
}

static int run_launch_suite(cudaKernel_t kernel, int include_graph,
                            cudaStream_t *stream, uint32_t **device_a,
                            uint32_t **device_b, uint32_t **device_output)
{
    if (!allocate_launch_resources(stream, device_a, device_b, device_output))
        return 0;
    if (!launch_and_verify(kernel, *stream, *device_a, *device_b,
                           *device_output, 0x11u,
                           "cudaLaunchKernel, explicit nonblocking stream", 0) ||
        !launch_and_verify(kernel, *stream, *device_a, *device_b,
                           *device_output, 0x29u,
                           "cudaLaunchKernelExC, explicit nonblocking stream", 1))
        return 0;
    if (include_graph &&
        !capture_and_replay(kernel, *stream, *device_a, *device_b,
                            *device_output))
        return 0;
    return 1;
}

int main(int argc, char **argv)
{
    const char *image_path = NULL;
    const char *global_image_path = NULL;
    int load_from_file = 0;
    int set_attribute = 0;
    uint8_t *image = NULL;
    size_t image_size = 0;
    cudaLibrary_t library = NULL;
    cudaLibrary_t stale_library = NULL;
    cudaKernel_t kernel = NULL;
    cudaKernel_t stale_kernel = NULL;
    cudaStream_t stream = NULL;
    uint32_t *device_a = NULL;
    uint32_t *device_b = NULL;
    uint32_t *device_output = NULL;
    int attribute_set = 0;
    int exit_status = EXIT_FAILURE;

    if (argc < 2) {
        fprintf(stderr,
                "usage: %s <vector_add.cubin|fatbin|ptx> [--file] [--global-image <device_globals.cubin|ptx>] [--set-attribute]\n",
                argv[0]);
        return 2;
    }
    image_path = argv[1];
    for (int argument = 2; argument < argc; ++argument) {
        if (strcmp(argv[argument], "--file") == 0 && !load_from_file) {
            load_from_file = 1;
        } else if (strcmp(argv[argument], "--set-attribute") == 0 &&
                   !set_attribute) {
            set_attribute = 1;
        } else if (strcmp(argv[argument], "--global-image") == 0 &&
                   !global_image_path && argument + 1 < argc) {
            global_image_path = argv[++argument];
        } else {
            fprintf(stderr,
                    "usage: %s <vector_add.cubin|fatbin|ptx> [--file] [--global-image <device_globals.cubin|ptx>] [--set-attribute]\n",
                    argv[0]);
            return 2;
        }
    }

    if (load_from_file) {
        if (!load_library_file(image_path, &library))
            goto cleanup;
    } else {
        if (!load_library_data(image_path, &library, 0, &image, &image_size))
            goto cleanup;
    }

    if (global_image_path && !check_globals(global_image_path))
        goto cleanup;
    if (!check_kernel_metadata(library, &kernel, set_attribute,
                               &attribute_set))
        goto cleanup;

    if (!run_launch_suite(kernel, 1, &stream, &device_a, &device_b,
                          &device_output))
        goto cleanup;
    if (!release_launch_resources(&stream, &device_a, &device_b,
                                  &device_output))
        goto cleanup;

    /* Reset the Runtime context and query the still-loaded library again. */
    RT(cudaDeviceReset());
    if (!library) {
        fprintf(stderr, "FAIL %s: library handle unexpectedly cleared at reset\n",
                g_case);
        goto cleanup;
    }
    cudaKernel_t reset_kernel = NULL;
    unsigned int reset_count = 0;
    RT(cudaLibraryGetKernelCount(&reset_count, library));
    RT(cudaLibraryGetKernel(&reset_kernel, library, "vector_add"));
    if (reset_count != 1 || reset_kernel != kernel) {
        fprintf(stderr,
                "FAIL %s: library/kernel handle changed after reset (count=%u, old=%p, new=%p)\n",
                g_case, reset_count, (void *)kernel, (void *)reset_kernel);
        goto cleanup;
    }
    if (attribute_set) {
        struct cudaFuncAttributes attributes;
        RT(cudaFuncGetAttributes(&attributes, (const void *)reset_kernel));
        if (attributes.maxDynamicSharedSizeBytes != kDynamicSharedLimit) {
            fprintf(stderr,
                    "FAIL %s: device kernel attribute did not persist after reset (got %d)\n",
                    g_case, attributes.maxDynamicSharedSizeBytes);
            goto cleanup;
        }
    }
    puts("PASS Runtime library: library and kernel handles remain stable across cudaDeviceReset");
    if (!run_launch_suite(reset_kernel, 0, &stream, &device_a, &device_b,
                          &device_output))
        goto cleanup;
    if (!release_launch_resources(&stream, &device_a, &device_b,
                                  &device_output))
        goto cleanup;

    stale_library = library;
    stale_kernel = kernel;
    RT(cudaLibraryUnload(library));
    library = NULL;
    if (!expect_error(cudaLibraryGetKernelCount(&reset_count, stale_library),
                      cudaErrorInvalidResourceHandle, cudaErrorInvalidValue,
                      cudaErrorCudartUnloading,
                      "cudaLibraryGetKernelCount(stale library)"))
        goto cleanup;
    const char *stale_name = NULL;
    if (!expect_error(cudaFuncGetName(&stale_name, (const void *)stale_kernel),
                      cudaErrorInvalidResourceHandle,
                      cudaErrorInvalidDeviceFunction, cudaErrorInvalidValue,
                      "cudaFuncGetName(stale kernel)"))
        goto cleanup;

    puts("PASS Runtime library: load, metadata, launch, graph, reset and stale-handle checks complete");
    exit_status = EXIT_SUCCESS;

cleanup:
    if (image)
        free(image);
    if (!release_launch_resources(&stream, &device_a, &device_b,
                                  &device_output))
        exit_status = EXIT_FAILURE;
    if (library &&
        !runtime_ok(cudaLibraryUnload(library), "cudaLibraryUnload(cleanup)"))
        exit_status = EXIT_FAILURE;
    return exit_status;
}
