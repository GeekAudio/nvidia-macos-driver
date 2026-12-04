/* Pass vector_add.ptx and set NVK_CUDA_NVJITLINK for the PTX JIT helper. */
#define _POSIX_C_SOURCE 200809L

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ELEMENT_COUNT 257u
#define THREADS_PER_BLOCK 64u
#define GUARD_WORD UINT32_C(0xa5a5a5a5)
#define UNWRITTEN_WORD UINT32_C(0xdeadbeef)
#define MAX_PTX_BYTES (64u * 1024u * 1024u)
#define INFO_LOG_CAPACITY 1024u
#define INFO_LOG_GUARD 0x5au

static int driver_ok(CUresult result, const char *operation)
{
    if (result == CUDA_SUCCESS)
        return 1;
    const char *name = NULL;
    const char *description = NULL;
    (void)cuGetErrorName(result, &name);
    (void)cuGetErrorString(result, &description);
    fprintf(stderr, "FAIL Driver: %s returned %s (%d): %s\n", operation,
            name ? name : "unknown", (int)result,
            description ? description : "no description");
    return 0;
}

static int runtime_ok(cudaError_t result, const char *operation)
{
    if (result == cudaSuccess)
        return 1;
    fprintf(stderr, "FAIL Runtime: %s returned %s (%d): %s\n", operation,
            cudaGetErrorName(result), (int)result,
            cudaGetErrorString(result));
    return 0;
}

#define DRIVER_CHECK(call) do { \
    if (!driver_ok((call), #call)) \
        goto cleanup; \
} while (0)

#define RUNTIME_CHECK(call) do { \
    if (!runtime_ok((call), #call)) \
        goto cleanup; \
} while (0)

static int verify_info_log(const unsigned char *bytes, size_t capacity,
                           size_t written, bool verbose, const char *route)
{
    const char *log = (const char *)bytes;
    const size_t length = strnlen(log, capacity);
    const bool valid = verbose
        ? length >= 6 && length < capacity && written == length + 1 &&
            memcmp(log, "ptxas ", 6) == 0
        : length == 0 && written == 0;
    if (!valid) {
        fprintf(stderr, "FAIL %s JIT info log length or compiler text\n", route);
        return 0;
    }
    for (size_t i = capacity; i < INFO_LOG_CAPACITY + 1; ++i)
        if (bytes[i] != INFO_LOG_GUARD) {
            fprintf(stderr, "FAIL %s JIT info log overrun\n", route);
            return 0;
        }
    printf("PASS %s %s JIT info log (%zu/%zu bytes)\n",
           route, verbose ? "verbose" : "quiet", written, capacity);
    return 1;
}

static int read_ptx(const char *path, uint8_t **bytes_out, size_t *size_out)
{
    FILE *file = fopen(path, "rb");
    if (!file) {
        perror(path);
        return 0;
    }
    if (fseek(file, 0, SEEK_END) != 0) {
        perror("fseek PTX");
        fclose(file);
        return 0;
    }
    long length = ftell(file);
    if (length <= 0 || (unsigned long)length > MAX_PTX_BYTES ||
        fseek(file, 0, SEEK_SET) != 0) {
        fprintf(stderr, "invalid PTX file size: %s\n", path);
        fclose(file);
        return 0;
    }
    uint8_t *bytes = malloc((size_t)length + 1u);
    if (!bytes) {
        fclose(file);
        return 0;
    }
    size_t read_size = fread(bytes, 1, (size_t)length, file);
    if (read_size != (size_t)length || ferror(file)) {
        fprintf(stderr, "could not read complete PTX file: %s\n", path);
        free(bytes);
        fclose(file);
        return 0;
    }
    fclose(file);
    bytes[read_size] = '\0';
    *bytes_out = bytes;
    *size_out = read_size;
    return 1;
}

static void fill_inputs(uint32_t *a, uint32_t *b, uint32_t *output)
{
    for (uint32_t i = 0; i < ELEMENT_COUNT; ++i) {
        a[i] = UINT32_C(0x31415927) + i * UINT32_C(2654435761);
        b[i] = (i ^ UINT32_C(0x87654321)) * 17u;
    }
    output[0] = GUARD_WORD;
    output[ELEMENT_COUNT + 1u] = GUARD_WORD;
    for (uint32_t i = 1; i <= ELEMENT_COUNT; ++i)
        output[i] = UNWRITTEN_WORD;
}

static int verify_output(const uint32_t *a, const uint32_t *b,
                         const uint32_t *output, const char *route)
{
    if (output[0] != GUARD_WORD || output[ELEMENT_COUNT + 1u] != GUARD_WORD) {
        fprintf(stderr, "FAIL %s: guard values changed to %08x and %08x\n",
                route, output[0], output[ELEMENT_COUNT + 1u]);
        return 0;
    }
    for (uint32_t i = 0; i < ELEMENT_COUNT; ++i) {
        uint32_t expected = a[i] + b[i];
        if (output[i + 1u] != expected) {
            fprintf(stderr,
                    "FAIL %s: output[%u]=%08x, expected %08x\n",
                    route, i, output[i + 1u], expected);
            return 0;
        }
    }
    printf("PASS %s: %u vector_add results and both guards\n",
           route, ELEMENT_COUNT);
    return 1;
}

static int run_driver_module(uint8_t *ptx, size_t ptx_size, bool use_linker)
{
    CUdevice device = 0;
    CUcontext context = NULL;
    CUmodule module = NULL;
    CUlinkState link = NULL;
    uint8_t *linked_snapshot = NULL;
    CUfunction function = NULL;
    CUdeviceptr device_a = 0, device_b = 0, device_output = 0;
    uint32_t host_a[ELEMENT_COUNT];
    uint32_t host_b[ELEMENT_COUNT];
    uint32_t host_output[ELEMENT_COUNT + 2u];
    uint32_t count = ELEMENT_COUNT;
    CUresult result;
    int succeeded = 0;
    unsigned char info[INFO_LOG_CAPACITY + 1];
    memset(info, INFO_LOG_GUARD, sizeof(info));

    CUjit_option jit_options[] = {
        CU_JIT_GENERATE_DEBUG_INFO,
        CU_JIT_GENERATE_LINE_INFO,
        CU_JIT_LOG_VERBOSE,
        CU_JIT_INFO_LOG_BUFFER,
        CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
    };
    void *jit_values[] = {
        (void *)(uintptr_t)1,
        (void *)(uintptr_t)1,
        (void *)(uintptr_t)1,
        info,
        (void *)(uintptr_t)INFO_LOG_CAPACITY,
    };

    DRIVER_CHECK(cuInit(0));
    DRIVER_CHECK(cuDeviceGet(&device, 0));
    DRIVER_CHECK(cuCtxCreate_v2(&context, 0, device));
    if (use_linker) {
        void *cubin = NULL;
        size_t cubin_size = 0;
        DRIVER_CHECK(cuLinkCreate(sizeof(jit_options) / sizeof(jit_options[0]),
                                  jit_options, jit_values, &link));
        DRIVER_CHECK(cuLinkAddData(link, CU_JIT_INPUT_PTX, ptx, ptx_size + 1,
                                   "vector_add.ptx", 0, NULL, NULL));
        DRIVER_CHECK(cuLinkComplete(link, &cubin, &cubin_size));
        if (!cubin || !cubin_size)
            goto cleanup;
        if (!verify_info_log(info, INFO_LOG_CAPACITY, (uintptr_t)jit_values[4],
                             true, "Driver linker"))
            goto cleanup;
        linked_snapshot = malloc(cubin_size);
        if (!linked_snapshot)
            goto cleanup;
        memcpy(linked_snapshot, cubin, cubin_size);
        DRIVER_CHECK(cuModuleLoadData(&module, cubin));
        if (memcmp(linked_snapshot, cubin, cubin_size) != 0) {
            fputs("loading the debug cubin modified the linker's output\n", stderr);
            goto cleanup;
        }
    } else {
        DRIVER_CHECK(cuModuleLoadDataEx(&module, ptx, 5, jit_options, jit_values));
        if (!verify_info_log(info, INFO_LOG_CAPACITY, (uintptr_t)jit_values[4],
                             true, "Driver module"))
            goto cleanup;
    }
    DRIVER_CHECK(cuModuleGetFunction(&function, module, "vector_add"));
    DRIVER_CHECK(cuMemAlloc_v2(&device_a, sizeof(host_a)));
    DRIVER_CHECK(cuMemAlloc_v2(&device_b, sizeof(host_b)));
    DRIVER_CHECK(cuMemAlloc_v2(&device_output, sizeof(host_output)));

    fill_inputs(host_a, host_b, host_output);
    DRIVER_CHECK(cuMemcpyHtoD_v2(device_a, host_a, sizeof(host_a)));
    DRIVER_CHECK(cuMemcpyHtoD_v2(device_b, host_b, sizeof(host_b)));
    DRIVER_CHECK(cuMemcpyHtoD_v2(device_output, host_output, sizeof(host_output)));

    CUdeviceptr output_interior = device_output + sizeof(uint32_t);
    void *arguments[] = {&device_a, &device_b, &output_interior, &count};
    unsigned int grid_x = (ELEMENT_COUNT + THREADS_PER_BLOCK - 1u) /
                          THREADS_PER_BLOCK;
    DRIVER_CHECK(cuLaunchKernel(function, grid_x, 1, 1,
                                THREADS_PER_BLOCK, 1, 1, 0, NULL,
                                arguments, NULL));
    DRIVER_CHECK(cuCtxSynchronize());
    DRIVER_CHECK(cuMemcpyDtoH_v2(host_output, device_output,
                                 sizeof(host_output)));
    if (!verify_output(host_a, host_b, host_output,
                       use_linker ? "cuLinkCreate debug+line-info"
                                  : "cuModuleLoadDataEx debug+line-info"))
        goto cleanup;
    succeeded = 1;

cleanup:
    if (device_output &&
        !driver_ok(cuMemFree_v2(device_output), "cuMemFree_v2(output)"))
        succeeded = 0;
    if (device_b && !driver_ok(cuMemFree_v2(device_b), "cuMemFree_v2(input B)"))
        succeeded = 0;
    if (device_a && !driver_ok(cuMemFree_v2(device_a), "cuMemFree_v2(input A)"))
        succeeded = 0;
    if (module && !driver_ok(cuModuleUnload(module), "cuModuleUnload"))
        succeeded = 0;
    if (link && !driver_ok(cuLinkDestroy(link), "cuLinkDestroy"))
        succeeded = 0;
    free(linked_snapshot);
    if (context) {
        result = cuCtxSetCurrent(NULL);
        if (!driver_ok(result, "cuCtxSetCurrent(NULL)"))
            succeeded = 0;
        if (!driver_ok(cuCtxDestroy_v2(context), "cuCtxDestroy_v2"))
            succeeded = 0;
    }
    return succeeded;
}

static int run_runtime_library(const char *ptx_path, const uint8_t *ptx,
                               int load_from_file)
{
    cudaLibrary_t library = NULL;
    cudaKernel_t kernel = NULL;
    uint32_t *device_a = NULL, *device_b = NULL, *device_output = NULL;
    uint32_t host_a[ELEMENT_COUNT];
    uint32_t host_b[ELEMENT_COUNT];
    uint32_t host_output[ELEMENT_COUNT + 2u];
    uint32_t count = ELEMENT_COUNT;
    int succeeded = 0;
    const bool verbose = !load_from_file;
    const size_t log_capacity = 8;
    unsigned char info[INFO_LOG_CAPACITY + 1];
    memset(info, INFO_LOG_GUARD, sizeof(info));

    enum cudaJitOption jit_options[] = {
        cudaJitGenerateDebugInfo,
        cudaJitGenerateLineInfo,
        cudaJitLogVerbose,
        cudaJitInfoLogBuffer,
        cudaJitInfoLogBufferSizeBytes,
    };
    void *jit_values[] = {
        (void *)(uintptr_t)1,
        (void *)(uintptr_t)1,
        (void *)(uintptr_t)verbose,
        info,
        (void *)(uintptr_t)log_capacity,
    };

    RUNTIME_CHECK(cudaSetDevice(0));
    if (load_from_file) {
        RUNTIME_CHECK(cudaLibraryLoadFromFile(
            &library, ptx_path, jit_options, jit_values, 5,
            NULL, NULL, 0));
    } else {
        RUNTIME_CHECK(cudaLibraryLoadData(
            &library, ptx, jit_options, jit_values, 5,
            NULL, NULL, 0));
    }
    if (!verify_info_log(info, log_capacity, (uintptr_t)jit_values[4],
                         verbose, "Runtime library"))
        goto cleanup;
    RUNTIME_CHECK(cudaLibraryGetKernel(&kernel, library, "vector_add"));
    RUNTIME_CHECK(cudaMalloc((void **)&device_a, sizeof(host_a)));
    RUNTIME_CHECK(cudaMalloc((void **)&device_b, sizeof(host_b)));
    RUNTIME_CHECK(cudaMalloc((void **)&device_output, sizeof(host_output)));

    fill_inputs(host_a, host_b, host_output);
    RUNTIME_CHECK(cudaMemcpy(device_a, host_a, sizeof(host_a),
                             cudaMemcpyHostToDevice));
    RUNTIME_CHECK(cudaMemcpy(device_b, host_b, sizeof(host_b),
                             cudaMemcpyHostToDevice));
    RUNTIME_CHECK(cudaMemcpy(device_output, host_output, sizeof(host_output),
                             cudaMemcpyHostToDevice));

    uint32_t *output_interior = device_output + 1u;
    void *arguments[] = {&device_a, &device_b, &output_interior, &count};
    dim3 grid = {(ELEMENT_COUNT + THREADS_PER_BLOCK - 1u) /
                 THREADS_PER_BLOCK, 1, 1};
    dim3 block = {THREADS_PER_BLOCK, 1, 1};
    RUNTIME_CHECK(cudaLaunchKernel((const void *)kernel, grid, block,
                                   arguments, 0, NULL));
    RUNTIME_CHECK(cudaDeviceSynchronize());
    RUNTIME_CHECK(cudaMemcpy(host_output, device_output, sizeof(host_output),
                             cudaMemcpyDeviceToHost));
    if (!verify_output(host_a, host_b, host_output,
                       load_from_file ? "cudaLibraryLoadFromFile debug+line-info"
                                      : "cudaLibraryLoadData debug+line-info"))
        goto cleanup;
    succeeded = 1;

cleanup:
    if (device_output &&
        !runtime_ok(cudaFree(device_output), "cudaFree(output)"))
        succeeded = 0;
    if (device_b && !runtime_ok(cudaFree(device_b), "cudaFree(input B)"))
        succeeded = 0;
    if (device_a && !runtime_ok(cudaFree(device_a), "cudaFree(input A)"))
        succeeded = 0;
    if (library && !runtime_ok(cudaLibraryUnload(library), "cudaLibraryUnload"))
        succeeded = 0;
    return succeeded;
}

int main(int argc, char **argv)
{
    if (argc < 2 || argc > 3 ||
        (argc == 3 && strcmp(argv[2], "--runtime-file") != 0)) {
        fprintf(stderr,
                "usage: %s <vector_add.ptx> [--runtime-file]\n"
                "Set NVK_CUDA_NVJITLINK for the packaged PTX JIT helper.\n",
                argv[0]);
        return 2;
    }

    uint8_t *ptx = NULL;
    size_t ptx_size = 0;
    if (!read_ptx(argv[1], &ptx, &ptx_size))
        return 1;
    const int load_from_file = argc == 3;
    int succeeded = run_driver_module(ptx, ptx_size, false);
    if (succeeded && !load_from_file)
        succeeded = run_driver_module(ptx, ptx_size, true);
    if (succeeded)
        succeeded = run_runtime_library(argv[1], ptx, load_from_file);
    free(ptx);
    return succeeded ? 0 : 1;
}
