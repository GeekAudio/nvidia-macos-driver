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

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: %s --probe | vector_add.sm_86.cubin\n", argv[0]);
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
    TRY(cuDeviceGetName(name, sizeof(name), dev));
    printf("GPU: %s\n", name);
    fflush(stdout);
    TRY(cuCtxCreate_v2(&ctx, 0, dev));
    if (strcmp(argv[1], "--probe") == 0) {
        status = EXIT_SUCCESS;
        goto done;
    }

    TRY(cuModuleLoad(&module, argv[1]));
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
