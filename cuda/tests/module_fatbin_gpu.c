#include <cuda.h>
#include <cuda_runtime_api.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FATBIN_WRAPPER_MAGIC UINT32_C(0x466243b1)
#define ELEMENT_COUNT 257u
#define THREADS_PER_BLOCK 64u
#define GUARD_WORD UINT32_C(0xa5a5a5a5)

typedef struct FatbinWrapper {
    uint32_t magic;
    uint32_t version;
    const void *data;
    const void *filename_or_fatbins;
} FatbinWrapper;

extern void **__cudaRegisterFatBinary(void *fat_binary_wrapper);
extern void __cudaRegisterFunction(void **fat_binary_handle,
                                   const char *host_function,
                                   char *device_function,
                                   const char *device_name,
                                   int thread_limit,
                                   uint3 *thread_id,
                                   uint3 *block_id,
                                   dim3 *block_dimension,
                                   dim3 *grid_dimension,
                                   int *warp_size);
extern void __cudaUnregisterFatBinary(void **fat_binary_handle);

static void host_vector_add_stub(void) {}

static void die_runtime(cudaError_t error, const char *operation)
{
    if (error == cudaSuccess)
        return;
    fprintf(stderr, "%s failed: %s (%d)\n", operation,
            cudaGetErrorString(error), (int)error);
    exit(EXIT_FAILURE);
}

static void die_driver(CUresult result, const char *operation)
{
    if (result == CUDA_SUCCESS)
        return;
    const char *name = NULL;
    const char *description = NULL;
    (void)cuGetErrorName(result, &name);
    (void)cuGetErrorString(result, &description);
    fprintf(stderr, "%s failed: %s (%d): %s\n", operation,
            name ? name : "unknown", result,
            description ? description : "no description");
    exit(EXIT_FAILURE);
}

#define RT(call) die_runtime((call), #call)
#define CU(call) die_driver((call), #call)

static void require_no_current_context(const char *operation)
{
    CUcontext context = (CUcontext)(uintptr_t)1;
    CU(cuCtxGetCurrent(&context));
    if (context != NULL) {
        fprintf(stderr, "%s: expected no current context, found %p\n",
                operation, (void *)context);
        exit(EXIT_FAILURE);
    }
}

static void read_image(const char *path, uint8_t **image, size_t *image_size)
{
    FILE *file = fopen(path, "rb");
    if (!file) {
        perror(path);
        exit(EXIT_FAILURE);
    }
    if (fseek(file, 0, SEEK_END) != 0) {
        perror("fseek");
        exit(EXIT_FAILURE);
    }
    long length = ftell(file);
    if (length < 16 || length > 256L * 1024 * 1024 ||
        fseek(file, 0, SEEK_SET) != 0) {
        fprintf(stderr, "invalid fatbin size in %s\n", path);
        exit(EXIT_FAILURE);
    }
    *image = malloc((size_t)length);
    if (!*image || fread(*image, 1, (size_t)length, file) != (size_t)length) {
        fprintf(stderr, "could not read fatbin %s\n", path);
        exit(EXIT_FAILURE);
    }
    fclose(file);
    *image_size = (size_t)length;
}

static void fill_vectors(uint32_t *a, uint32_t *b, uint32_t *output)
{
    for (unsigned i = 0; i < ELEMENT_COUNT; ++i) {
        a[i] = UINT32_C(0x31415927) + i * UINT32_C(2654435761);
        b[i] = (i ^ UINT32_C(0x87654321)) * 17u;
    }
    output[0] = GUARD_WORD;
    output[ELEMENT_COUNT + 1u] = GUARD_WORD;
    for (unsigned i = 1; i <= ELEMENT_COUNT; ++i)
        output[i] = UINT32_C(0xdeadbeef);
}

static void verify_vectors(const uint32_t *a, const uint32_t *b,
                           const uint32_t *output, const char *route)
{
    if (output[0] != GUARD_WORD || output[ELEMENT_COUNT + 1u] != GUARD_WORD) {
        fprintf(stderr, "%s changed guard words: %08x, %08x\n", route,
                output[0], output[ELEMENT_COUNT + 1u]);
        exit(EXIT_FAILURE);
    }
    for (unsigned i = 0; i < ELEMENT_COUNT; ++i) {
        uint32_t expected = a[i] + b[i];
        if (output[i + 1u] != expected) {
            fprintf(stderr, "%s result[%u]: expected %08x, got %08x\n",
                    route, i, expected, output[i + 1u]);
            exit(EXIT_FAILURE);
        }
    }
    printf("PASS %s: n=%u guards=intact\n", route, ELEMENT_COUNT);
}

static void runtime_round(const char *path, const uint8_t *image,
                          unsigned round, int expect_missing_jit)
{
    int device_count = 0;
    int selected_device = -1;
    uint32_t host_a[ELEMENT_COUNT], host_b[ELEMENT_COUNT];
    uint32_t host_output[ELEMENT_COUNT + 2u];
    void *device_a = NULL, *device_b = NULL, *device_output = NULL;

    require_no_current_context("before Runtime device query");
    RT(cudaGetDeviceCount(&device_count));
    if (device_count < 1) {
        fprintf(stderr, "Runtime reports no CUDA devices\n");
        exit(EXIT_FAILURE);
    }
    require_no_current_context("after cudaGetDeviceCount");

    FatbinWrapper wrapper = {FATBIN_WRAPPER_MAGIC, 1, image, NULL};
    void **registration = __cudaRegisterFatBinary(&wrapper);
    if (!registration) {
        RT(cudaGetLastError());
        fprintf(stderr, "__cudaRegisterFatBinary rejected %s\n", path);
        exit(EXIT_FAILURE);
    }
    RT(cudaGetLastError());
    __cudaRegisterFunction(registration,
                           (const char *)(uintptr_t)&host_vector_add_stub,
                           (char *)"vector_add", "vector_add", -1,
                           NULL, NULL, NULL, NULL, NULL);
    RT(cudaGetLastError());
    require_no_current_context("after Runtime fatbin and function registration");
    puts("PASS Runtime fatbin registration deferred context initialization");

    RT(cudaSetDevice(0));
    RT(cudaGetDevice(&selected_device));
    if (selected_device != 0) {
        fprintf(stderr, "Runtime selected device %d, expected device 0\n",
                selected_device);
        exit(EXIT_FAILURE);
    }
    CUcontext current = NULL;
    CU(cuCtxGetCurrent(&current));
    if (!current) {
        fprintf(stderr, "cudaSetDevice(0) did not bind a current context\n");
        exit(EXIT_FAILURE);
    }
    printf("PASS Runtime selected device %d\n", selected_device);

    fill_vectors(host_a, host_b, host_output);
    RT(cudaMalloc(&device_a, sizeof(host_a)));
    RT(cudaMalloc(&device_b, sizeof(host_b)));
    RT(cudaMalloc(&device_output, sizeof(host_output)));
    RT(cudaMemcpy(device_a, host_a, sizeof(host_a), cudaMemcpyHostToDevice));
    RT(cudaMemcpy(device_b, host_b, sizeof(host_b), cudaMemcpyHostToDevice));
    RT(cudaMemcpy(device_output, host_output, sizeof(host_output),
                  cudaMemcpyHostToDevice));

    unsigned count = ELEMENT_COUNT;
    void *device_output_inner = (uint8_t *)device_output + sizeof(uint32_t);
    void *arguments[] = {&device_a, &device_b, &device_output_inner, &count};
    cudaLaunchConfig_t config = {
        .gridDim = {(ELEMENT_COUNT + THREADS_PER_BLOCK - 1u) /
                        THREADS_PER_BLOCK,
                    1, 1},
        .blockDim = {THREADS_PER_BLOCK, 1, 1},
        .dynamicSmemBytes = 0,
        .stream = NULL,
        .attrs = NULL,
        .numAttrs = 0
    };

    if (expect_missing_jit) {
        const char *configured_linker = getenv("NVK_CUDA_NVJITLINK");
        if (!configured_linker || !configured_linker[0]) {
            fprintf(stderr, "runtime-ptx requires NVK_CUDA_NVJITLINK to name a valid linker\n");
            exit(EXIT_FAILURE);
        }
        char *linker_path = strdup(configured_linker);
        if (!linker_path || unsetenv("NVK_CUDA_NVJITLINK") != 0) {
            fprintf(stderr, "could not clear NVK_CUDA_NVJITLINK for the negative case\n");
            exit(EXIT_FAILURE);
        }
        cudaError_t no_compiler = cudaLaunchKernelExC(
            &config, (const void *)&host_vector_add_stub, arguments);
        if (no_compiler != cudaErrorJitCompilerNotFound) {
            fprintf(stderr, "PTX launch without nvJitLink returned %d (%s), expected %d\n",
                    (int)no_compiler, cudaGetErrorString(no_compiler),
                    (int)cudaErrorJitCompilerNotFound);
            exit(EXIT_FAILURE);
        }
        (void)cudaGetLastError();
        if (setenv("NVK_CUDA_NVJITLINK", linker_path, 1) != 0) {
            perror("setenv NVK_CUDA_NVJITLINK");
            exit(EXIT_FAILURE);
        }
        free(linker_path);
        puts("PASS Runtime PTX launch reports cudaErrorJitCompilerNotFound without nvJitLink");
    }

    RT(cudaLaunchKernelExC(&config, (const void *)&host_vector_add_stub, arguments));
    RT(cudaDeviceSynchronize());
    RT(cudaMemcpy(host_output, device_output, sizeof(host_output),
                  cudaMemcpyDeviceToHost));
    verify_vectors(host_a, host_b, host_output, "Runtime fatbin replay");

    __cudaUnregisterFatBinary(registration);
    RT(cudaGetLastError());
    puts("PASS Runtime __cudaUnregisterFatBinary");
    RT(cudaFree(device_output));
    RT(cudaFree(device_b));
    RT(cudaFree(device_a));
    RT(cudaDeviceReset());
    require_no_current_context("after cudaDeviceReset");
    printf("PASS Runtime reset and re-registration round %u\n", round);
}

static void runtime_test(const char *path, const uint8_t *image, int ptx_retry)
{
    runtime_round(path, image, 1, ptx_retry);
    runtime_round(path, image, 2, 0);
    puts("PASS Runtime registration, unregistration, reset, and re-registration");
}

static void runtime_unregister_retry_test(const uint8_t *image)
{
    FatbinWrapper wrapper = {FATBIN_WRAPPER_MAGIC, 1, image, NULL};
    void **registration = __cudaRegisterFatBinary(&wrapper);
    if (!registration) {
        RT(cudaGetLastError());
        fprintf(stderr, "__cudaRegisterFatBinary rejected retry fixture\n");
        exit(EXIT_FAILURE);
    }
    RT(cudaGetLastError());
    __cudaRegisterFunction(registration,
                           (const char *)(uintptr_t)&host_vector_add_stub,
                           (char *)"vector_add", "vector_add", -1,
                           NULL, NULL, NULL, NULL, NULL);
    RT(cudaGetLastError());
    RT(cudaSetDevice(0));

    uint32_t host_a[ELEMENT_COUNT], host_b[ELEMENT_COUNT];
    uint32_t host_output[ELEMENT_COUNT + 2u];
    void *device_a = NULL, *device_b = NULL, *device_output = NULL;
    fill_vectors(host_a, host_b, host_output);
    RT(cudaMalloc(&device_a, sizeof(host_a)));
    RT(cudaMalloc(&device_b, sizeof(host_b)));
    RT(cudaMalloc(&device_output, sizeof(host_output)));
    RT(cudaMemcpy(device_a, host_a, sizeof(host_a), cudaMemcpyHostToDevice));
    RT(cudaMemcpy(device_b, host_b, sizeof(host_b), cudaMemcpyHostToDevice));
    RT(cudaMemcpy(device_output, host_output, sizeof(host_output),
                  cudaMemcpyHostToDevice));

    unsigned count = ELEMENT_COUNT;
    void *device_output_inner = (uint8_t *)device_output + sizeof(uint32_t);
    void *arguments[] = {&device_a, &device_b, &device_output_inner, &count};
    cudaLaunchConfig_t config = {
        .gridDim = {(ELEMENT_COUNT + THREADS_PER_BLOCK - 1u) /
                        THREADS_PER_BLOCK,
                    1, 1},
        .blockDim = {THREADS_PER_BLOCK, 1, 1},
        .dynamicSmemBytes = 0,
        .stream = NULL,
        .attrs = NULL,
        .numAttrs = 0
    };
    RT(cudaLaunchKernelExC(&config, (const void *)&host_vector_add_stub,
                           arguments));
    RT(cudaDeviceSynchronize());
    RT(cudaMemcpy(host_output, device_output, sizeof(host_output),
                  cudaMemcpyDeviceToHost));
    verify_vectors(host_a, host_b, host_output,
                   "Runtime retry fixture initial materialization");

    cudaStream_t capture = NULL;
    cudaGraph_t graph = NULL;
    RT(cudaStreamCreate(&capture));
    RT(cudaStreamBeginCapture(capture, cudaStreamCaptureModeGlobal));
    __cudaUnregisterFatBinary(registration);
    cudaError_t first_unregister_error = cudaPeekAtLastError();
    if (first_unregister_error != cudaErrorStreamCaptureUnsupported ||
        cudaGetLastError() != cudaErrorStreamCaptureUnsupported) {
        fprintf(stderr,
                "first unregister error was %s (%d), expected stream-capture-unsupported\n",
                cudaGetErrorName(first_unregister_error),
                (int)first_unregister_error);
        exit(EXIT_FAILURE);
    }
    cudaError_t capture_end = cudaStreamEndCapture(capture, &graph);
    if (capture_end != cudaErrorStreamCaptureInvalidated || graph != NULL) {
        fprintf(stderr,
                "end capture returned %s (%d), expected invalidated capture\n",
                cudaGetErrorName(capture_end), (int)capture_end);
        exit(EXIT_FAILURE);
    }
    cudaKernel_t pending_kernel = NULL;
    cudaError_t pending_lookup = cudaGetKernel(
        &pending_kernel, (const void *)&host_vector_add_stub);
    if (pending_lookup != cudaErrorInvalidDeviceFunction || pending_kernel) {
        fprintf(stderr,
                "pending registration lookup returned %s (%d), expected invalid-device-function\n",
                cudaGetErrorName(pending_lookup), (int)pending_lookup);
        exit(EXIT_FAILURE);
    }
    (void)cudaGetLastError();
    cudaError_t pending_launch = cudaLaunchKernelExC(
        &config, (const void *)&host_vector_add_stub, arguments);
    if (pending_launch != cudaErrorInvalidDeviceFunction) {
        fprintf(stderr,
                "pending registration launch returned %s (%d), expected invalid-device-function\n",
                cudaGetErrorName(pending_launch), (int)pending_launch);
        exit(EXIT_FAILURE);
    }
    (void)cudaGetLastError();

    __cudaUnregisterFatBinary(registration);
    RT(cudaGetLastError());
    pending_kernel = NULL;
    if (cudaGetKernel(&pending_kernel,
                      (const void *)&host_vector_add_stub) !=
            cudaErrorInvalidDeviceFunction || pending_kernel) {
        fprintf(stderr,
                "unregistered host kernel identity remained discoverable\n");
        exit(EXIT_FAILURE);
    }
    (void)cudaGetLastError();
    __cudaUnregisterFatBinary(registration);
    if (cudaGetLastError() != cudaErrorInvalidResourceHandle) {
        fprintf(stderr, "completed registration remained discoverable after retry\n");
        exit(EXIT_FAILURE);
    }
    puts("PASS Runtime unregister reports capture failure, retains pending registration, and succeeds on retry");

    RT(cudaStreamDestroy(capture));
    RT(cudaFree(device_output));
    RT(cudaFree(device_b));
    RT(cudaFree(device_a));
    RT(cudaDeviceReset());
}

static CUmodule load_driver_data(const void *image, const char *route)
{
    CUmodule module = NULL;
    char info_log[1024] = {0};
    char error_log[1024] = {0};
    CUjit_option options[] = {
        CU_JIT_INFO_LOG_BUFFER,
        CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
        CU_JIT_ERROR_LOG_BUFFER,
        CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
        CU_JIT_LOG_VERBOSE
    };
    void *values[] = {
        info_log,
        (void *)(uintptr_t)sizeof(info_log),
        error_log,
        (void *)(uintptr_t)sizeof(error_log),
        (void *)(uintptr_t)1
    };
    CU(cuModuleLoadDataEx(&module, image,
                          (unsigned)(sizeof(options) / sizeof(options[0])),
                          options, values));
    const size_t length = strnlen(info_log, sizeof(info_log));
    const int compiler_log = length < sizeof(info_log) &&
                             strncmp(info_log, "ptxas ", 6) == 0;
    const int cubin_log = length < sizeof(info_log) &&
                          strcmp(info_log, "Loaded CUDA module.") == 0;
    if (error_log[0] || (uintptr_t)values[3] != 0 ||
        (uintptr_t)values[1] != length + 1 || (!compiler_log && !cubin_log)) {
        fprintf(stderr, "%s returned unexpected load log contents or sizes\n", route);
        exit(EXIT_FAILURE);
    }
    printf("PASS Driver cuModuleLoadDataEx logs (%s): %s\n",
           route, compiler_log ? "PTX compiler" : "precompiled cubin");
    return module;
}

static void driver_launch(CUmodule module, const char *route)
{
    CUfunction function = NULL;
    CU(cuModuleGetFunction(&function, module, "vector_add"));
    CUdeviceptr device_a = 0, device_b = 0, device_output = 0;
    uint32_t host_a[ELEMENT_COUNT], host_b[ELEMENT_COUNT];
    uint32_t host_output[ELEMENT_COUNT + 2u];
    fill_vectors(host_a, host_b, host_output);
    CU(cuMemAlloc_v2(&device_a, sizeof(host_a)));
    CU(cuMemAlloc_v2(&device_b, sizeof(host_b)));
    CU(cuMemAlloc_v2(&device_output, sizeof(host_output)));
    CU(cuMemcpyHtoD_v2(device_a, host_a, sizeof(host_a)));
    CU(cuMemcpyHtoD_v2(device_b, host_b, sizeof(host_b)));
    CU(cuMemcpyHtoD_v2(device_output, host_output, sizeof(host_output)));

    CUdeviceptr device_output_inner = device_output + sizeof(uint32_t);
    unsigned count = ELEMENT_COUNT;
    void *arguments[] = {&device_a, &device_b, &device_output_inner, &count};
    CU(cuLaunchKernel(function,
                      (ELEMENT_COUNT + THREADS_PER_BLOCK - 1u) /
                          THREADS_PER_BLOCK,
                      1, 1, THREADS_PER_BLOCK, 1, 1, 0, NULL, arguments, NULL));
    CU(cuCtxSynchronize());
    CU(cuMemcpyDtoH_v2(host_output, device_output, sizeof(host_output)));
    verify_vectors(host_a, host_b, host_output, route);
    CU(cuMemFree_v2(device_output));
    CU(cuMemFree_v2(device_b));
    CU(cuMemFree_v2(device_a));
}

static void driver_test(const char *path, const uint8_t *image)
{
    int device_count = 0;
    CUdevice device;
    CUcontext context = NULL;
    char name[256] = {0};
    int major = 0, minor = 0;
    CU(cuInit(0));
    CU(cuDeviceGetCount(&device_count));
    if (device_count < 1) {
        fprintf(stderr, "Driver reports no CUDA devices\n");
        exit(EXIT_FAILURE);
    }
    CU(cuDeviceGet(&device, 0));
    CU(cuDeviceGetName(name, sizeof(name), device));
    CU(cuDeviceComputeCapability(&major, &minor, device));
    printf("GPU: %s; compute capability %d.%d\n", name, major, minor);
    CU(cuCtxCreate_v2(&context, 0, device));

    CUmodule module = load_driver_data(image, "raw fatbin");
    driver_launch(module, "Driver cuModuleLoadDataEx(raw fatbin)");
    CU(cuModuleUnload(module));

    FatbinWrapper wrapper = {FATBIN_WRAPPER_MAGIC, 1, image, NULL};
    module = load_driver_data(&wrapper, "original fatbin wrapper");
    driver_launch(module, "Driver cuModuleLoadDataEx(wrapper)");
    CU(cuModuleUnload(module));

    module = NULL;
    CU(cuModuleLoad(&module, path));
    driver_launch(module, "Driver cuModuleLoad(file)");
    CU(cuModuleUnload(module));
    CU(cuCtxDestroy_v2(context));
}

int main(int argc, char **argv)
{
    if (argc != 3 || (strcmp(argv[1], "all") &&
                      strcmp(argv[1], "runtime") &&
                      strcmp(argv[1], "runtime-ptx") &&
                      strcmp(argv[1], "runtime-unregister-retry") &&
                      strcmp(argv[1], "driver"))) {
        fprintf(stderr,
                "usage: %s {all|runtime|runtime-ptx|runtime-unregister-retry|driver} <vendor-fatbin>\n",
                argv[0]);
        return EXIT_FAILURE;
    }

    uint8_t *image = NULL;
    size_t image_size = 0;
    read_image(argv[2], &image, &image_size);
    if (!strcmp(argv[1], "all") || !strcmp(argv[1], "runtime") ||
        !strcmp(argv[1], "runtime-ptx")) {
        CU(cuInit(0));
        runtime_test(argv[2], image, !strcmp(argv[1], "runtime-ptx"));
    }
    if (!strcmp(argv[1], "runtime-unregister-retry")) {
        CU(cuInit(0));
        runtime_unregister_retry_test(image);
    }
    if (!strcmp(argv[1], "all") || !strcmp(argv[1], "driver"))
        driver_test(argv[2], image);
    printf("PASS vendor fatbin replay: %s (%zu bytes), mode=%s\n",
           argv[2], image_size, argv[1]);
    free(image);
    return EXIT_SUCCESS;
}
