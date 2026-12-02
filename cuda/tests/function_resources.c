#include <cuda.h>

#include <limits.h>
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
    int expected_local_bytes = 0;
    int expected_registers = 12;
    int expected_constant_bytes = 380;
    const char *kernel_name = "vector_add";

    if (argc != 1 && argc != 2 && argc != 6) {
        fprintf(stderr,
                "usage: %s [cubin_path [kernel local_bytes registers constant_bytes]]\n",
                argv[0]);
        return EXIT_FAILURE;
    }
    const char *cubin_path = argc == 2 ? argv[1]
                                       : "kernels/vector_add.sm_86.cubin";
    if (argc == 6) {
        char *end = NULL;
        long parsed_local = strtol(argv[3], &end, 10);
        if (!end || *end || parsed_local < 0 || parsed_local > INT_MAX) {
            fprintf(stderr, "invalid expected local byte count: %s\n", argv[3]);
            return EXIT_FAILURE;
        }
        long parsed_registers = strtol(argv[4], &end, 10);
        if (!end || *end || parsed_registers < 0 || parsed_registers > INT_MAX) {
            fprintf(stderr, "invalid expected register count: %s\n", argv[4]);
            return EXIT_FAILURE;
        }
        long parsed_constants = strtol(argv[5], &end, 10);
        if (!end || *end || parsed_constants < 0 || parsed_constants > INT_MAX) {
            fprintf(stderr, "invalid expected constant byte count: %s\n", argv[5]);
            return EXIT_FAILURE;
        }
        kernel_name = argv[2];
        expected_local_bytes = (int)parsed_local;
        expected_registers = (int)parsed_registers;
        expected_constant_bytes = (int)parsed_constants;
    }
    if (!check(cuInit(0), "cuInit") ||
        !check(cuDeviceGet(&device, 0), "cuDeviceGet") ||
        !check(cuCtxCreate_v2(&context, 0, device), "cuCtxCreate") ||
        !check(cuDeviceGetAttribute(&expected_max_threads,
                                    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                                    device), "cuDeviceGetAttribute") ||
        !check(cuModuleLoad(&module, cubin_path), "cuModuleLoad") ||
        !check(cuModuleGetFunction(&function, module, kernel_name),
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
        { CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES, expected_constant_bytes,
          "per-function constant bytes" },
        { CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, expected_local_bytes,
          "local bytes per thread" },
        { CU_FUNC_ATTRIBUTE_NUM_REGS, expected_registers,
          "registers per thread" }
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
