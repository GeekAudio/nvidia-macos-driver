#include "cuda_subset.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int check(CUresult result, const char *operation)
{
    if (result == CUDA_SUCCESS)
        return 1;

    const char *name = NULL;
    cuGetErrorName(result, &name);
    fprintf(stderr, "%s failed: %s (%d)\n", operation, name ? name : "unknown", result);
    return 0;
}

#define TRY(call) do { if (!check((call), #call)) goto done; } while (0)

static int load_with_logs(CUmodule *module, const void *image)
{
    char info[8], error[8];
    CUjit_option options[] = {CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
                              CU_JIT_LOG_VERBOSE, CU_JIT_INFO_LOG_BUFFER,
                              CU_JIT_ERROR_LOG_BUFFER, CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES};
    void *values[] = {(void *)(uintptr_t)7, (void *)(uintptr_t)1,
                      info, error, (void *)(uintptr_t)7};
    memset(info, '?', sizeof(info));
    memset(error, '?', sizeof(error));
    CUmodule invalid = NULL;
    static const unsigned char invalid_image[4] = {0};
    if (cuModuleLoadDataEx(&invalid, invalid_image, 5, options, values) != CUDA_ERROR_INVALID_IMAGE ||
        invalid || error[0] == '\0' || error[6] != '\0' || error[7] != '?' ||
        (uintptr_t)values[0] != 7 || info[0] != '\0' || (uintptr_t)values[4] != 0)
        return 0;
    values[0] = values[4] = (void *)(uintptr_t)7;
    if (!check(cuModuleLoadDataEx(module, image, 5, options, values), "cuModuleLoadDataEx"))
        return 0;
    return info[0] != '\0' && info[6] == '\0' && info[7] == '?' &&
           (uintptr_t)values[4] == 7 && error[0] == '\0' &&
           error[7] == '?' && (uintptr_t)values[0] == 0;
}

static int load_from_memory(CUmodule *module, const char *path)
{
    FILE *file = fopen(path, "rb");
    unsigned char *image = NULL;
    int ok = 0;
    if (!file) {
        perror(path);
        return 0;
    }
    if (fseek(file, 0, SEEK_END) != 0) goto done;
    long length = ftell(file);
    if (length <= 0 || length > 256L * 1024 * 1024 || fseek(file, 0, SEEK_SET) != 0)
        goto done;
    image = malloc((size_t)length + 1);
    if (!image || fread(image, 1, (size_t)length, file) != (size_t)length)
        goto done;
    image[length] = 0;  /* PTX is passed as a NUL-terminated string. */
    ok = load_with_logs(module, image);
done:
    if (!ok) fprintf(stderr, "Cannot load module from memory: %s\n", path);
    free(image);
    fclose(file);
    return ok;
}

int main(int argc, char **argv)
{
    int from_memory = argc == 3 && strcmp(argv[1], "--memory") == 0;
    int import_only = argc == 4 && strcmp(argv[1], "--import-only") == 0;
    int from_file = argc == 2 && strcmp(argv[1], "--memory") != 0 &&
                    strcmp(argv[1], "--import-only") != 0;
    if (!from_file && !from_memory && !import_only) {
        fprintf(stderr, "usage: %s --probe | --probe-target | [--memory] vector_add_module | --import-only module entry\n",
                argv[0]);
        return EXIT_FAILURE;
    }

    enum { capacity = 4099, threads = 64 };
    const unsigned counts[] = {1, 64, 65, capacity};
    const uint32_t sentinel = 0xbad00bad;
    uint32_t a[capacity], b[capacity], output[capacity + 2];
    CUdevice dev;
    CUcontext ctx = NULL;
    CUmodule module = NULL;
    CUfunction add;
    CUdeviceptr da = 0, db = 0, storage = 0;
    char name[256];
    int status = EXIT_FAILURE;
    int devices = 0;

    TRY(cuInit(0));
    TRY(cuDeviceGetCount(&devices));
    if (!devices) goto done;
    TRY(cuDeviceGet(&dev, 0));
    if (strcmp(argv[1], "--probe-target") == 0) {
        int major = 0, minor = 0;
        TRY(cuDeviceComputeCapability(&major, &minor, dev));
        printf("CUDA target: sm_%d%d\n", major, minor);
        status = EXIT_SUCCESS;
        goto done;
    }
    TRY(cuDeviceGetName(name, sizeof(name), dev));
    printf("GPU: %s\n", name);
    fflush(stdout);
    TRY(cuCtxCreate_v2(&ctx, 0, dev));
    if (strcmp(argv[1], "--probe") == 0) {
        size_t bytes = 0;
        int threads_per_block = 0;
        int major = 0, minor = 0;
        TRY(cuDeviceTotalMem_v2(&bytes, dev));
        TRY(cuDeviceGetAttribute(&threads_per_block, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, dev));
        printf("Device-local memory: %zu MiB; maximum threads per block: %d\n",
               bytes / (1024 * 1024), threads_per_block);
        if (cuDeviceComputeCapability(&major, &minor, dev) == CUDA_SUCCESS)
            printf("Compute capability: %d.%d\n", major, minor);
        status = EXIT_SUCCESS;
        goto done;
    }

    if (import_only) {
        TRY(cuModuleLoad(&module, argv[2]));
        TRY(cuModuleGetFunction(&add, module, argv[3]));
        printf("PASS CUDA module import and entry resolution: %s\n", argv[3]);
        status = EXIT_SUCCESS;
        goto done;
    } else if (from_memory) {
        if (!load_from_memory(&module, argv[2])) goto done;
    } else {
        TRY(cuModuleLoad(&module, argv[1]));
    }
    TRY(cuModuleGetFunction(&add, module, "vector_add"));
    TRY(cuMemAlloc_v2(&da, sizeof(a)));
    TRY(cuMemAlloc_v2(&db, sizeof(b)));
    TRY(cuMemAlloc_v2(&storage, sizeof(output)));
    CUdeviceptr dc = storage + sizeof(output[0]);

    for (unsigned run = 0; run < sizeof(counts) / sizeof(counts[0]); run++) {
        unsigned n = counts[run];
        for (unsigned i = 0; i < n; i++) {
            a[i] = 0xffff0001u + i * 2654435761u + run;
            b[i] = (i ^ (0x87654321u + run * 97u)) * 17u;
        }
        for (unsigned i = 0; i < capacity + 2; i++) output[i] = sentinel;
        TRY(cuMemcpyHtoD_v2(da, a, n * sizeof(a[0])));
        TRY(cuMemcpyHtoD_v2(db, b, n * sizeof(b[0])));
        TRY(cuMemcpyHtoD_v2(storage, output, sizeof(output)));
        void *args[] = {&da, &db, &dc, &n};
        TRY(cuLaunchKernel(add, (n + threads - 1) / threads, 1, 1,
                           threads, 1, 1, 0, NULL, args, NULL));
        TRY(cuCtxSynchronize());
        TRY(cuMemcpyDtoH_v2(output, storage, sizeof(output)));
        for (unsigned i = 0; i < capacity + 2; i++) {
            uint32_t want = (i > 0 && i <= n) ? a[i - 1] + b[i - 1] : sentinel;
            if (output[i] != want) {
                fprintf(stderr, "n=%u index=%u expected=%08x got=%08x\n",
                        n, i, want, output[i]);
                goto done;
            }
        }
        printf("PASS vector_add n=%u block=%u (results and guard words)\n", n, threads);
        fflush(stdout);
    }
    status = EXIT_SUCCESS;

done:
    if (storage && !check(cuMemFree_v2(storage), "free output")) status = EXIT_FAILURE;
    if (db && !check(cuMemFree_v2(db), "free b")) status = EXIT_FAILURE;
    if (da && !check(cuMemFree_v2(da), "free a")) status = EXIT_FAILURE;
    if (module && !check(cuModuleUnload(module), "unload module")) status = EXIT_FAILURE;
    if (ctx && !check(cuCtxDestroy_v2(ctx), "destroy context")) status = EXIT_FAILURE;
    return status;
}
