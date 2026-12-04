#define _POSIX_C_SOURCE 200809L

#include <cuda.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    kElementCount = 257,
    kThreadsPerBlock = 64,
    kGuardWord = 0xa5a5a5a5u,
    kUnwrittenWord = 0xdeadbeefu
};

static const char *g_case = "Driver library";

static int driver_ok(CUresult result, const char *operation)
{
    if (result == CUDA_SUCCESS)
        return 1;

    const char *name = NULL;
    const char *description = NULL;
    (void)cuGetErrorName(result, &name);
    (void)cuGetErrorString(result, &description);
    fprintf(stderr, "FAIL %s: %s returned %s (%d): %s\n", g_case,
            operation, name ? name : "unknown", (int)result,
            description ? description : "no description");
    return 0;
}

#define DRIVER_CHECK(call) do { \
    if (!driver_ok((call), #call)) \
        goto cleanup; \
} while (0)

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
    if (end <= 0 || end > 256L * 1024 * 1024 ||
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

    /* PTX is a NUL-terminated input; the trailing byte is ignored for binaries. */
    image[read_count] = 0;
    *bytes = image;
    *length = read_count;
    return 1;
}

static int require_no_current_context(const char *operation)
{
    CUcontext current = (CUcontext)(uintptr_t)1;
    if (!driver_ok(cuCtxGetCurrent(&current), operation))
        return 0;
    if (!current)
        return 1;
    fprintf(stderr, "FAIL %s: %s found current context %p\n",
            g_case, operation, (void *)current);
    return 0;
}

static int verify_contextless_metadata(CUlibrary library, CUdevice device,
                                      CUkernel *kernel_out)
{
    unsigned int count = 0;
    CUkernel enumerated = NULL;
    CUkernel named = NULL;
    CUlibrary owner = NULL;
    const char *name = NULL;
    const size_t expected_offsets[4] = {0, 8, 16, 24};
    const size_t expected_sizes[4] = {
        sizeof(CUdeviceptr), sizeof(CUdeviceptr), sizeof(CUdeviceptr),
        sizeof(uint32_t)
    };
    int binary_version = 0;

    DRIVER_CHECK(cuLibraryGetKernelCount(&count, library));
    if (count != 1) {
        fprintf(stderr, "FAIL %s: vector_add library has %u kernels, expected 1\n",
                g_case, count);
        goto cleanup;
    }
    DRIVER_CHECK(cuLibraryEnumerateKernels(&enumerated, 1, library));
    DRIVER_CHECK(cuLibraryGetKernel(&named, library, "vector_add"));
    if (!enumerated || named != enumerated) {
        fprintf(stderr, "FAIL %s: enumeration and name lookup disagree\n", g_case);
        goto cleanup;
    }
    DRIVER_CHECK(cuKernelGetName(&name, named));
    if (!name || strcmp(name, "vector_add") != 0) {
        fprintf(stderr, "FAIL %s: kernel name is %s, expected vector_add\n",
                g_case, name ? name : "NULL");
        goto cleanup;
    }
    DRIVER_CHECK(cuKernelGetLibrary(&owner, named));
    if (owner != library) {
        fprintf(stderr, "FAIL %s: kernel owner differs from loaded library\n", g_case);
        goto cleanup;
    }
    DRIVER_CHECK(cuKernelGetAttribute(&binary_version,
                                      CU_FUNC_ATTRIBUTE_BINARY_VERSION,
                                      named, device));
    if (binary_version != 86) {
        fprintf(stderr,
                "FAIL %s: contextless kernel binary version is %d, expected sm_86 (86)\n",
                g_case, binary_version);
        goto cleanup;
    }

    CUkernel missing = NULL;
    if (cuLibraryGetKernel(&missing, library, "missing_driver_library_kernel") !=
        CUDA_ERROR_NOT_FOUND) {
        fprintf(stderr, "FAIL %s: missing kernel lookup did not return NOT_FOUND\n",
                g_case);
        goto cleanup;
    }

    for (size_t index = 0; index < 4; ++index) {
        size_t offset = SIZE_MAX;
        size_t size = SIZE_MAX;
        DRIVER_CHECK(cuKernelGetParamInfo(named, index, &offset, &size));
        if (offset != expected_offsets[index] || size != expected_sizes[index]) {
            fprintf(stderr,
                    "FAIL %s: parameter %zu ABI is offset=%zu size=%zu, expected offset=%zu size=%zu\n",
                    g_case, index, offset, size,
                    expected_offsets[index], expected_sizes[index]);
            goto cleanup;
        }
    }

    if (!require_no_current_context("metadata queries created a context"))
        goto cleanup;
    *kernel_out = named;
    puts("PASS Driver library metadata: contextless name, enumeration, ownership, sm_86 and parameter ABI");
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

static int launch_and_verify(CUcontext context, CUstream stream,
                             CUdeviceptr device_a, CUdeviceptr device_b,
                             CUdeviceptr device_output,
                             CUfunction function, int use_contextless_kernel,
                             unsigned int seed, const char *route)
{
    uint32_t host_a[kElementCount];
    uint32_t host_b[kElementCount];
    uint32_t host_output[kElementCount + 2];
    uint32_t count = kElementCount;
    CUdeviceptr output_interior = device_output + sizeof(uint32_t);
    void *arguments[] = {&device_a, &device_b, &output_interior, &count};

    fill_vectors(host_a, host_b, host_output, seed);
    if (!driver_ok(cuMemcpyHtoD_v2(device_a, host_a, sizeof(host_a)),
                   "cuMemcpyHtoD_v2(input A)") ||
        !driver_ok(cuMemcpyHtoD_v2(device_b, host_b, sizeof(host_b)),
                   "cuMemcpyHtoD_v2(input B)") ||
        !driver_ok(cuMemcpyHtoD_v2(device_output, host_output,
                                   sizeof(host_output)),
                   "cuMemcpyHtoD_v2(output guards)"))
        return 0;

    CUresult launch_result;
    if (use_contextless_kernel) {
        if (!driver_ok(cuCtxSetCurrent(NULL), "cuCtxSetCurrent(NULL) before CUkernel launch"))
            return 0;
        launch_result = cuLaunchKernel(function,
                                       (kElementCount + kThreadsPerBlock - 1) /
                                           kThreadsPerBlock,
                                       1, 1, kThreadsPerBlock, 1, 1, 0,
                                       stream, arguments, NULL);
        CUresult restore_result = cuCtxSetCurrent(context);
        if (!driver_ok(restore_result, "cuCtxSetCurrent(context) after CUkernel launch"))
            return 0;
        if (!driver_ok(launch_result,
                       "cuLaunchKernel((CUfunction)CUkernel, explicit stream)"))
            return 0;
    } else if (!driver_ok(cuLaunchKernel(function,
                                         (kElementCount + kThreadsPerBlock - 1) /
                                             kThreadsPerBlock,
                                         1, 1, kThreadsPerBlock, 1, 1, 0,
                                         stream, arguments, NULL),
                          "cuLaunchKernel(CUfunction)")) {
        return 0;
    }

    if (!driver_ok(cuStreamSynchronize(stream), "cuStreamSynchronize") ||
        !driver_ok(cuMemcpyDtoH_v2(host_output, device_output,
                                   sizeof(host_output)),
                   "cuMemcpyDtoH_v2(output)"))
        return 0;

    return verify_vector_output(host_a, host_b, host_output, route);
}

static int capture_and_replay(CUstream stream, CUdeviceptr device_a, CUdeviceptr device_b,
                              CUdeviceptr device_output, CUkernel kernel,
                              unsigned int seed)
{
    uint32_t host_a[kElementCount];
    uint32_t host_b[kElementCount];
    uint32_t host_output[kElementCount + 2];
    uint32_t count = kElementCount;
    CUdeviceptr output_interior = device_output + sizeof(uint32_t);
    void *arguments[] = {&device_a, &device_b, &output_interior, &count};
    CUgraph graph = NULL;
    CUgraphExec executable = NULL;
    int capture_active = 0;
    int succeeded = 0;

    fill_vectors(host_a, host_b, host_output, seed);
    if (!driver_ok(cuMemcpyHtoD_v2(device_a, host_a, sizeof(host_a)),
                   "cuMemcpyHtoD_v2(graph input A)") ||
        !driver_ok(cuMemcpyHtoD_v2(device_b, host_b, sizeof(host_b)),
                   "cuMemcpyHtoD_v2(graph input B)") ||
        !driver_ok(cuMemcpyHtoD_v2(device_output, host_output,
                                   sizeof(host_output)),
                   "cuMemcpyHtoD_v2(graph output guards)"))
        goto cleanup;

    if (!driver_ok(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_GLOBAL),
                   "cuStreamBeginCapture"))
        goto cleanup;
    capture_active = 1;
    if (!driver_ok(cuLaunchKernel((CUfunction)kernel,
                                  (kElementCount + kThreadsPerBlock - 1) /
                                      kThreadsPerBlock,
                                  1, 1, kThreadsPerBlock, 1, 1, 0,
                                  stream, arguments, NULL),
                   "cuLaunchKernel((CUfunction)CUkernel) during capture"))
        goto cleanup;
    if (!driver_ok(cuStreamEndCapture(stream, &graph), "cuStreamEndCapture"))
        goto cleanup;
    capture_active = 0;
    if (!graph) {
        fprintf(stderr, "FAIL %s: stream capture returned a NULL graph\n", g_case);
        goto cleanup;
    }
    if (!driver_ok(cuGraphInstantiateWithFlags(&executable, graph, 0),
                   "cuGraphInstantiateWithFlags"))
        goto cleanup;
    if (!driver_ok(cuGraphLaunch(executable, stream), "cuGraphLaunch") ||
        !driver_ok(cuStreamSynchronize(stream), "cuStreamSynchronize(graph replay)") ||
        !driver_ok(cuMemcpyDtoH_v2(host_output, device_output,
                                   sizeof(host_output)),
                   "cuMemcpyDtoH_v2(graph output)"))
        goto cleanup;
    succeeded = verify_vector_output(host_a, host_b, host_output,
                                     "CUkernel capture and graph replay");

cleanup:
    if (capture_active) {
        CUgraph abandoned_graph = NULL;
        CUresult end_result = cuStreamEndCapture(stream, &abandoned_graph);
        if (!driver_ok(end_result, "cuStreamEndCapture(cleanup)"))
            succeeded = 0;
        if (abandoned_graph &&
            !driver_ok(cuGraphDestroy(abandoned_graph), "cuGraphDestroy(abandoned capture)"))
            succeeded = 0;
    }
    if (executable &&
        !driver_ok(cuGraphExecDestroy(executable), "cuGraphExecDestroy"))
        succeeded = 0;
    if (graph &&
        !driver_ok(cuGraphDestroy(graph), "cuGraphDestroy"))
        succeeded = 0;
    return succeeded;
}

static int run_in_context(CUlibrary library, CUkernel kernel,
                          CUcontext context, unsigned int seed,
                          int test_contextless_launch,
                          int test_graph_capture)
{
    CUmodule module = NULL;
    CUmodule same_module = NULL;
    CUfunction kernel_function = NULL;
    CUfunction module_function = NULL;
    CUstream stream = NULL;
    CUdeviceptr device_a = 0;
    CUdeviceptr device_b = 0;
    CUdeviceptr device_output = 0;
    CUresult result;
    int succeeded = 0;

    DRIVER_CHECK(cuCtxSetCurrent(context));
    DRIVER_CHECK(cuLibraryGetModule(&module, library));
    if (!module) {
        fprintf(stderr, "FAIL %s: cuLibraryGetModule returned NULL\n", g_case);
        goto cleanup;
    }
    CUdeviceptr missing_global_address = UINT64_C(0x12345678);
    size_t missing_global_size = 0x8765;
    result = cuLibraryGetGlobal(&missing_global_address, &missing_global_size,
                                library, "missing_driver_library_global");
    if (result != CUDA_ERROR_NOT_FOUND ||
        missing_global_address != UINT64_C(0x12345678) ||
        missing_global_size != 0x8765) {
        fprintf(stderr,
                "FAIL %s: missing library global changed outputs or returned %d\n",
                g_case, (int)result);
        goto cleanup;
    }
    result = cuModuleUnload(module);
    if (result != CUDA_ERROR_NOT_PERMITTED) {
        fprintf(stderr,
                "FAIL %s: unloading a library-owned module returned %d, expected CUDA_ERROR_NOT_PERMITTED\n",
                g_case, (int)result);
        goto cleanup;
    }
    DRIVER_CHECK(cuLibraryGetModule(&same_module, library));
    if (same_module != module) {
        fprintf(stderr, "FAIL %s: library module changed after rejected unload\n", g_case);
        goto cleanup;
    }
    DRIVER_CHECK(cuKernelGetFunction(&kernel_function, kernel));
    DRIVER_CHECK(cuModuleGetFunction(&module_function, module, "vector_add"));
    if (!kernel_function || !module_function) {
        fprintf(stderr, "FAIL %s: context function lookup returned NULL\n", g_case);
        goto cleanup;
    }
    DRIVER_CHECK(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
    DRIVER_CHECK(cuMemAlloc_v2(&device_a, kElementCount * sizeof(uint32_t)));
    DRIVER_CHECK(cuMemAlloc_v2(&device_b, kElementCount * sizeof(uint32_t)));
    DRIVER_CHECK(cuMemAlloc_v2(&device_output,
                               (kElementCount + 2) * sizeof(uint32_t)));

    if (!launch_and_verify(context, stream, device_a, device_b, device_output,
                           kernel_function, 0, seed,
                           "cuKernelGetFunction + cuLaunchKernel"))
        goto cleanup;
    if (!launch_and_verify(context, stream, device_a, device_b, device_output,
                           module_function, 0, seed + 1,
                           "cuLibraryGetModule + cuModuleGetFunction"))
        goto cleanup;
    if (test_contextless_launch &&
        !launch_and_verify(context, stream, device_a, device_b, device_output,
                           (CUfunction)kernel, 1, seed + 2,
                           "contextless CUkernel cast + explicit stream"))
        goto cleanup;
    if (test_graph_capture &&
        !capture_and_replay(stream, device_a, device_b, device_output,
                            kernel, seed + 3))
        goto cleanup;

    succeeded = 1;

cleanup:
    /* Restore the owning context before releasing its stream and allocations. */
    if (context &&
        !driver_ok(cuCtxSetCurrent(context), "cuCtxSetCurrent(context) for cleanup"))
        succeeded = 0;
    if (device_output &&
        !driver_ok(cuMemFree_v2(device_output), "cuMemFree_v2(output)"))
        succeeded = 0;
    if (device_b &&
        !driver_ok(cuMemFree_v2(device_b), "cuMemFree_v2(input B)"))
        succeeded = 0;
    if (device_a &&
        !driver_ok(cuMemFree_v2(device_a), "cuMemFree_v2(input A)"))
        succeeded = 0;
    if (stream &&
        !driver_ok(cuStreamDestroy_v2(stream), "cuStreamDestroy_v2"))
        succeeded = 0;
    if (context &&
        !driver_ok(cuCtxSetCurrent(NULL), "cuCtxSetCurrent(NULL) after context test"))
        succeeded = 0;
    return succeeded;
}

int main(int argc, char **argv)
{
    const char *mode_argument = NULL;
    int load_from_file = 0;
    if (argc < 2 || argc > 4) {
        fprintf(stderr,
                "usage: driver_library <vector_add.cubin|.nvfatbin|.ptx> [--lazy|--eager] [--file]\n");
        return 2;
    }
    for (int argument = 2; argument < argc; ++argument) {
        if (strcmp(argv[argument], "--file") == 0 && !load_from_file) {
            load_from_file = 1;
        } else if ((strcmp(argv[argument], "--lazy") == 0 ||
                    strcmp(argv[argument], "--eager") == 0) &&
                   !mode_argument) {
            mode_argument = argv[argument];
        } else {
            fprintf(stderr,
                    "usage: driver_library <vector_add.cubin|.nvfatbin|.ptx> [--lazy|--eager] [--file]\n");
            return 2;
        }
    }

    uint8_t *image = NULL;
    size_t image_size = 0;
    CUdevice device = 0;
    CUlibrary library = NULL;
    CUlibrary stale_library = NULL;
    CUkernel kernel = NULL;
    CUcontext primary = NULL;
    CUcontext reset_primary = NULL;
    CUcontext preload_context = NULL;
    CUcontext explicit_context = NULL;
    CUmodule live_module = NULL;
    CUfunction live_function = NULL;
    CUfunction live_module_function = NULL;
    CUmoduleLoadingMode loading_mode = CU_MODULE_LAZY_LOADING;
    int primary_retain_count = 0;
    int graph_tested = 0;
    int exit_status = EXIT_FAILURE;

    if (mode_argument) {
        const char *value = strcmp(mode_argument, "--eager") == 0 ? "EAGER" : "LAZY";
        if (setenv("CUDA_MODULE_LOADING", value, 1) != 0) {
            perror("setenv CUDA_MODULE_LOADING");
            goto cleanup;
        }
    }
    if (!load_from_file && !read_image(argv[1], &image, &image_size))
        goto cleanup;
    if (!driver_ok(cuInit(0), "cuInit(0)"))
        goto cleanup;
    DRIVER_CHECK(cuDeviceGet(&device, 0));
    if (!require_no_current_context("post-cuInit context check"))
        goto cleanup;
    CUlibrary rejected_library = NULL;
    if (cuLibraryLoadData(&rejected_library, NULL,
                          NULL, NULL, 0, NULL, NULL, 0) !=
        CUDA_ERROR_INVALID_VALUE) {
        fprintf(stderr, "FAIL %s: NULL library image did not return INVALID_VALUE\n",
                g_case);
        goto cleanup;
    }
    DRIVER_CHECK(cuModuleGetLoadingMode(&loading_mode));
    if (loading_mode != CU_MODULE_EAGER_LOADING &&
        loading_mode != CU_MODULE_LAZY_LOADING) {
        fprintf(stderr, "FAIL %s: unknown module loading mode %d\n",
                g_case, (int)loading_mode);
        goto cleanup;
    }
    if (mode_argument) {
        CUmoduleLoadingMode requested =
            strcmp(mode_argument, "--eager") == 0 ?
                CU_MODULE_EAGER_LOADING : CU_MODULE_LAZY_LOADING;
        if (loading_mode != requested) {
            fprintf(stderr,
                    "FAIL %s: requested loading mode %d, Driver reports %d\n",
                    g_case, (int)requested, (int)loading_mode);
            goto cleanup;
        }
    }

    if (loading_mode == CU_MODULE_EAGER_LOADING) {
        DRIVER_CHECK(cuCtxCreate_v2(&preload_context, 0, device));
        puts("PASS Driver library setup: eager mode has an existing current context before load");
    } else if (!require_no_current_context("initial lazy-mode context check")) {
        goto cleanup;
    }

    char info_log[64] = {0}, error_log[64] = {0};
    CUjit_option jit_options[] = {
        CU_JIT_INFO_LOG_BUFFER, CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
        CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
        CU_JIT_LOG_VERBOSE
    };
    void *jit_values[] = {
        info_log, (void *)(uintptr_t)sizeof(info_log),
        error_log, (void *)(uintptr_t)sizeof(error_log), (void *)(uintptr_t)1
    };
    const unsigned int jit_count = sizeof(jit_options) / sizeof(jit_options[0]);
    if (load_from_file) {
        DRIVER_CHECK(cuLibraryLoadFromFile(&library, argv[1],
                                          jit_options, jit_values, jit_count, NULL, NULL, 0));
    } else {
        /* Default options require the library to own a copy of caller storage. */
        DRIVER_CHECK(cuLibraryLoadData(&library, image,
                                      jit_options, jit_values, jit_count, NULL, NULL, 0));
        memset(image, 0, image_size);
        free(image);
        image = NULL;
    }
    if (!info_log[0] || (uintptr_t)jit_values[1] != strlen(info_log) + 1 ||
        error_log[0] || jit_values[3]) {
        fprintf(stderr, "FAIL %s: library JIT logs or output lengths are invalid\n", g_case);
        goto cleanup;
    }
    if (preload_context)
        DRIVER_CHECK(cuCtxSetCurrent(NULL));
    if (!require_no_current_context("library load created a current context"))
        goto cleanup;
    if (!verify_contextless_metadata(library, device, &kernel))
        goto cleanup;
    printf("PASS Driver library load mode: %s\n",
           loading_mode == CU_MODULE_EAGER_LOADING ? "EAGER" : "LAZY");

    if (preload_context) {
        if (!run_in_context(library, kernel, preload_context, 50, 1, 1))
            goto cleanup;
        graph_tested = 1;
        DRIVER_CHECK(cuCtxDestroy_v2(preload_context));
        preload_context = NULL;
    }

    DRIVER_CHECK(cuDevicePrimaryCtxRetain(&primary, device));
    primary_retain_count = 1;
    if (!run_in_context(library, kernel, primary, 100, 1, !graph_tested))
        goto cleanup;
    graph_tested = 1;

    /* Reset the primary context while the library and stable CUkernel stay live. */
    DRIVER_CHECK(cuDevicePrimaryCtxReset(device));
    DRIVER_CHECK(cuDevicePrimaryCtxRetain(&reset_primary, device));
    primary_retain_count++;
    if (!run_in_context(library, kernel, reset_primary, 200, 1, 0))
        goto cleanup;
    DRIVER_CHECK(cuDevicePrimaryCtxRelease(device));
    primary_retain_count--;
    DRIVER_CHECK(cuDevicePrimaryCtxRelease(device));
    primary_retain_count--;
    primary = NULL;
    reset_primary = NULL;

    /* A distinct explicit context receives its own module/function materialization. */
    DRIVER_CHECK(cuCtxCreate_v2(&explicit_context, 0, device));
    if (!run_in_context(library, kernel, explicit_context, 300, 0, 0))
        goto cleanup;

    /* Keep this module and both function handles live through library unload. */
    DRIVER_CHECK(cuCtxSetCurrent(explicit_context));
    DRIVER_CHECK(cuLibraryGetModule(&live_module, library));
    DRIVER_CHECK(cuKernelGetFunction(&live_function, kernel));
    DRIVER_CHECK(cuModuleGetFunction(&live_module_function, live_module,
                                    "vector_add"));

    stale_library = library;
    DRIVER_CHECK(cuLibraryUnload(library));
    library = NULL;
    CUfunction stale_function = NULL;
    if (cuKernelGetFunction(&stale_function, kernel) != CUDA_ERROR_INVALID_HANDLE) {
        fprintf(stderr, "FAIL %s: unloaded CUkernel still resolved a function\n", g_case);
        goto cleanup;
    }
    if (cuModuleGetFunction(&stale_function, live_module, "vector_add") !=
        CUDA_ERROR_INVALID_HANDLE) {
        fprintf(stderr, "FAIL %s: unloaded borrowed module still resolved a function\n",
                g_case);
        goto cleanup;
    }
    int stale_attribute = 0;
    const char *stale_kernel_name = NULL;
    if (cuFuncGetAttribute(&stale_attribute, CU_FUNC_ATTRIBUTE_BINARY_VERSION,
                           live_function) != CUDA_ERROR_INVALID_HANDLE ||
        cuFuncGetAttribute(&stale_attribute, CU_FUNC_ATTRIBUTE_BINARY_VERSION,
                           live_module_function) != CUDA_ERROR_INVALID_HANDLE) {
        fprintf(stderr, "FAIL %s: unloaded library function handle remained valid\n",
                g_case);
        goto cleanup;
    }
    if (cuKernelGetName(&stale_kernel_name, kernel) != CUDA_ERROR_INVALID_HANDLE) {
        fprintf(stderr, "FAIL %s: stale kernel metadata remained accessible\n", g_case);
        goto cleanup;
    }
    if (cuLibraryUnload(stale_library) != CUDA_ERROR_INVALID_VALUE) {
        fprintf(stderr, "FAIL %s: stale library unload did not return INVALID_VALUE\n", g_case);
        goto cleanup;
    }
    DRIVER_CHECK(cuCtxSetCurrent(NULL));
    DRIVER_CHECK(cuCtxDestroy_v2(explicit_context));
    explicit_context = NULL;
    puts("PASS Driver library lifetime: primary reset, independent context modules, live-handle unload invalidation");
    exit_status = EXIT_SUCCESS;

cleanup:
    if (preload_context &&
        !driver_ok(cuCtxDestroy_v2(preload_context), "cuCtxDestroy_v2(preload cleanup)"))
        exit_status = EXIT_FAILURE;
    if (explicit_context &&
        !driver_ok(cuCtxDestroy_v2(explicit_context), "cuCtxDestroy_v2(cleanup)"))
        exit_status = EXIT_FAILURE;
    while (primary_retain_count > 0) {
        if (!driver_ok(cuDevicePrimaryCtxRelease(device),
                       "cuDevicePrimaryCtxRelease(cleanup)")) {
            exit_status = EXIT_FAILURE;
            break;
        }
        primary_retain_count--;
    }
    if (library &&
        !driver_ok(cuLibraryUnload(library), "cuLibraryUnload(cleanup)"))
        exit_status = EXIT_FAILURE;
    free(image);
    return exit_status;
}
