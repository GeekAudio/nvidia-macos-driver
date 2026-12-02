#include <cuda.h>

#include <stdio.h>
#include <stdlib.h>

static int check(CUresult result, const char *operation)
{
    if (result == CUDA_SUCCESS)
        return 1;
    const char *name = NULL;
    const char *description = NULL;
    cuGetErrorName(result, &name);
    cuGetErrorString(result, &description);
    fprintf(stderr, "%s failed: %s (%s)\n", operation,
            name ? name : "unknown CUDA error",
            description ? description : "no description");
    return 0;
}

int main(int argc, char **argv)
{
    CUdevice device = 0;
    CUcontext context = NULL;
    CUmodule module = NULL;
    CUfunction function = NULL;
    int status = EXIT_FAILURE;
    int expected_max_threads = 0;

    if (argc > 2) {
        fprintf(stderr, "usage: %s [vector_add.sm_86.cubin]\n", argv[0]);
        return EXIT_FAILURE;
    }
    const char *cubin_path = argc == 2 ? argv[1]
                                       : "kernels/vector_add.sm_86.cubin";
    if (!check(cuInit(0), "cuInit") ||
        !check(cuDeviceGet(&device, 0), "cuDeviceGet") ||
        !check(cuCtxCreate_v2(&context, 0, device), "cuCtxCreate") ||
        !check(cuDeviceGetAttribute(&expected_max_threads,
                                    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                                    device), "cuDeviceGetAttribute") ||
        !check(cuModuleLoad(&module, cubin_path), "cuModuleLoad") ||
        !check(cuModuleGetFunction(&function, module, "vector_add"),
               "cuModuleGetFunction"))
        goto done;

    const struct {
        CUfunction_attribute attribute;
        int expected;
        const char *name;
    } expectations[] = {
        { CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, expected_max_threads,
          "maximum threads per block" },
        { CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, 0, "static shared bytes" },
        { CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES, 380, "per-function constant bytes" },
        { CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, 0, "local bytes per thread" },
        { CU_FUNC_ATTRIBUTE_NUM_REGS, 12, "registers per thread" }
    };
    for (size_t index = 0;
         index < sizeof(expectations) / sizeof(expectations[0]);
         ++index) {
        int value = -1;
        if (!check(cuFuncGetAttribute(&value, expectations[index].attribute,
                                     function),
                   expectations[index].name))
            goto done;
        if (value != expectations[index].expected) {
            fprintf(stderr, "%s: expected %d, got %d\n",
                    expectations[index].name, expectations[index].expected,
                    value);
            goto done;
        }
        printf("PASS %s=%d\n", expectations[index].name, value);
    }

    if (!check(cuModuleUnload(module), "cuModuleUnload"))
        goto done;
    module = NULL;
    int stale_value = -1;
    if (cuFuncGetAttribute(&stale_value, CU_FUNC_ATTRIBUTE_NUM_REGS,
                           function) != CUDA_ERROR_INVALID_HANDLE) {
        fprintf(stderr, "stale function handle was not rejected\n");
        goto done;
    }
    puts("PASS stale function handle rejected");
    status = EXIT_SUCCESS;

done:
    if (module && !check(cuModuleUnload(module), "cleanup cuModuleUnload"))
        status = EXIT_FAILURE;
    if (context && !check(cuCtxDestroy_v2(context), "cuCtxDestroy"))
        status = EXIT_FAILURE;
    return status;
}
