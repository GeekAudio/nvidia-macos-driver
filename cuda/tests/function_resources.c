#include <cuda.h>

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static int check_parameter_info(CUfunction function)
{
    void *entry = NULL;
    CUdriverProcAddressQueryResult query_status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    if (!check(cuGetProcAddress_v2("cuFuncGetParamInfo", &entry, 12040,
                                   CU_GET_PROC_ADDRESS_DEFAULT, &query_status),
               "cuGetProcAddress_v2(cuFuncGetParamInfo)"))
        return 0;
    if (query_status != CU_GET_PROC_ADDRESS_SUCCESS ||
        entry != (void *)cuFuncGetParamInfo) {
        fprintf(stderr, "cuFuncGetParamInfo resolver did not return its public entry\n");
        return 0;
    }
    entry = (void *)(uintptr_t)UINTPTR_MAX;
    query_status = CU_GET_PROC_ADDRESS_SUCCESS;
    if (!check(cuGetProcAddress_v2("cuFuncGetParamInfo", &entry, 12039,
                                   CU_GET_PROC_ADDRESS_DEFAULT, &query_status),
               "cuGetProcAddress_v2(cuFuncGetParamInfo old version)"))
        return 0;
    if (query_status != CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT || entry) {
        fprintf(stderr, "cuFuncGetParamInfo resolver version gate was not applied\n");
        return 0;
    }

    static const size_t expected_offsets[] = { 0, 8, 16, 24 };
    static const size_t expected_sizes[] = { 8, 8, 8, 4 };
    for (size_t index = 0;
         index < sizeof(expected_offsets) / sizeof(expected_offsets[0]);
         ++index) {
        size_t offset = SIZE_MAX;
        size_t size = SIZE_MAX;
        if (!check(cuFuncGetParamInfo(function, index, &offset, &size),
                   "cuFuncGetParamInfo"))
            return 0;
        if (offset != expected_offsets[index] || size != expected_sizes[index]) {
            fprintf(stderr,
                    "parameter %zu: expected offset=%zu size=%zu, got offset=%zu size=%zu\n",
                    index, expected_offsets[index], expected_sizes[index], offset, size);
            return 0;
        }
    }

    size_t offset_only = SIZE_MAX;
    if (!check(cuFuncGetParamInfo(function, 2, &offset_only, NULL),
               "cuFuncGetParamInfo(offset only)"))
        return 0;
    if (offset_only != expected_offsets[2]) {
        fprintf(stderr, "offset-only query expected %zu, got %zu\n",
                expected_offsets[2], offset_only);
        return 0;
    }

    size_t guarded_offset = 0x13579u;
    size_t guarded_size = 0x2468u;
    CUresult invalid_index = cuFuncGetParamInfo(function, SIZE_MAX,
                                                &guarded_offset, &guarded_size);
    if (invalid_index != CUDA_ERROR_INVALID_VALUE ||
        guarded_offset != 0x13579u || guarded_size != 0x2468u) {
        fprintf(stderr,
                "out-of-range index changed output or returned unexpected status: result=%d offset=%zu size=%zu\n",
                invalid_index, guarded_offset, guarded_size);
        return 0;
    }

    CUresult null_function = cuFuncGetParamInfo(NULL, 0,
                                                &guarded_offset, &guarded_size);
    if (null_function != CUDA_ERROR_INVALID_VALUE ||
        guarded_offset != 0x13579u || guarded_size != 0x2468u) {
        fprintf(stderr,
                "null function changed output or returned unexpected status: result=%d\n",
                null_function);
        return 0;
    }
    CUresult null_offset = cuFuncGetParamInfo(function, 0, NULL, &guarded_size);
    if (null_offset != CUDA_ERROR_INVALID_VALUE || guarded_size != 0x2468u) {
        fprintf(stderr,
                "null offset changed size guard or returned unexpected status: result=%d size=%zu\n",
                null_offset, guarded_size);
        return 0;
    }

    CUfunction bogus_function = (CUfunction)(uintptr_t)UINTPTR_MAX;
    CUresult invalid_function = cuFuncGetParamInfo(bogus_function, 0,
                                                   &guarded_offset, &guarded_size);
    if (invalid_function != CUDA_ERROR_INVALID_VALUE ||
        guarded_offset != 0x13579u || guarded_size != 0x2468u) {
        fprintf(stderr,
                "bogus function changed output or returned unexpected status: result=%d\n",
                invalid_function);
        return 0;
    }

    puts("PASS Driver parameter offsets/sizes, optional size, SIZE_MAX and output guards");
    return 1;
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
    int check_expected_ptx = 0;
    int expected_ptx = 0;
    int check_expected_cache = 0;
    int expected_cache_unsupported = 0;
    int expected_cache_mode = 0;
    const char *kernel_name = "vector_add";

    if (argc != 1 && argc != 2 && argc != 6 && argc != 8) {
        fprintf(stderr,
                "usage: %s [cubin_path [kernel local_bytes registers constant_bytes [ptx_version cache_mode]]]\n"
                "       cache_mode is 0, 1, or unsupported\n",
                argv[0]);
        return EXIT_FAILURE;
    }
    const char *cubin_path = argc >= 2 ? argv[1]
                                       : "kernels/vector_add.sm_86.cubin";
    const int known_vector_fixture =
        strcmp(cubin_path, "kernels/vector_add.sm_86.cubin") == 0 ||
        strcmp(cubin_path, "cuda/kernels/vector_add.sm_86.cubin") == 0;
    const int default_fixture = argc == 1 || (known_vector_fixture && argc != 8);
    if (argc == 6 || argc == 8) {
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

        if (argc == 8) {
            long parsed_ptx = strtol(argv[6], &end, 10);
            if (!end || *end || parsed_ptx < 0 || parsed_ptx > INT_MAX) {
                fprintf(stderr, "invalid expected PTX version: %s\n", argv[6]);
                return EXIT_FAILURE;
            }
            expected_ptx = (int)parsed_ptx;
            check_expected_ptx = 1;
            check_expected_cache = 1;
            if (strcmp(argv[7], "unsupported") == 0) {
                expected_cache_unsupported = 1;
            } else {
                long parsed_cache = strtol(argv[7], &end, 10);
                if (!end || *end || (parsed_cache != 0 && parsed_cache != 1)) {
                    fprintf(stderr,
                            "invalid expected cache mode (use 0, 1, or unsupported): %s\n",
                            argv[7]);
                    return EXIT_FAILURE;
                }
                expected_cache_mode = (int)parsed_cache;
            }
        }
    } else if (default_fixture) {
        /* This checked-in ABI 7 vector cubin targets virtual and physical sm_86.
         * It has no tkinfo ptxas record, so the Driver cache-mode query is
         * unsupported and must leave the output value untouched. */
        check_expected_ptx = 1;
        expected_ptx = 86;
        check_expected_cache = 1;
        expected_cache_unsupported = 1;
    }
    if (!check(cuInit(0), "cuInit") ||
        !check(cuDeviceGet(&device, 0), "cuDeviceGet") ||
        !check(cuCtxCreate_v2(&context, 0, device), "cuCtxCreate") ||
        !check(cuDeviceGetAttribute(&expected_max_threads,
                                    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                                    device), "cuDeviceGetAttribute") ||
        !check(cuModuleLoad(&module, cubin_path), "cuModuleLoad") ||
        !check(cuModuleGetFunction(&function, module, kernel_name),
               "cuModuleGetFunction") ||
        !check_parameter_info(function))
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
    int static_shared_bytes = -1;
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
        if (expectations[index].attribute == CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)
            static_shared_bytes = value;
        printf("PASS %s=%d\n", expectations[index].name, value);
    }

    int ptx_version = -1;
    if (!check(cuFuncGetAttribute(&ptx_version, CU_FUNC_ATTRIBUTE_PTX_VERSION,
                                  function),
               "PTX version"))
        goto done;
    if (check_expected_ptx && ptx_version != expected_ptx) {
        fprintf(stderr, "PTX version: expected %d, got %d\n",
                expected_ptx, ptx_version);
        goto done;
    }
    printf("PASS PTX version=%d%s\n", ptx_version,
           check_expected_ptx ? " (expected)" : "");

    int binary_version = -1;
    if (!check(cuFuncGetAttribute(&binary_version, CU_FUNC_ATTRIBUTE_BINARY_VERSION,
                                  function),
               "binary version"))
        goto done;
    if ((default_fixture || check_expected_ptx) && binary_version != 86) {
        fprintf(stderr, "binary version: expected 86, got %d\n", binary_version);
        goto done;
    }
    printf("PASS binary version=%d%s\n", binary_version,
           (default_fixture || check_expected_ptx) ? " (expected sm_86)" : "");

    const int cache_sentinel = 0x5a5a;
    int cache_mode = cache_sentinel;
    CUresult cache_result = cuFuncGetAttribute(&cache_mode,
                                               CU_FUNC_ATTRIBUTE_CACHE_MODE_CA,
                                               function);
    if (check_expected_cache && expected_cache_unsupported) {
        if (cache_result != CUDA_ERROR_NOT_SUPPORTED || cache_mode != cache_sentinel) {
            const char *name = NULL;
            cuGetErrorName(cache_result, &name);
            fprintf(stderr,
                    "cache mode: expected CUDA_ERROR_NOT_SUPPORTED with output unchanged; got %s value=%d\n",
                    name ? name : "unknown CUDA error", cache_mode);
            goto done;
        }
        puts("PASS cache mode unsupported; output sentinel preserved");
    } else if (check_expected_cache) {
        if (cache_result != CUDA_SUCCESS || cache_mode != expected_cache_mode) {
            const char *name = NULL;
            cuGetErrorName(cache_result, &name);
            fprintf(stderr, "cache mode: expected success value=%d; got %s value=%d\n",
                    expected_cache_mode,
                    name ? name : "unknown CUDA error", cache_mode);
            goto done;
        }
        printf("PASS cache mode CA=%d (expected)\n", cache_mode);
    } else if (cache_result == CUDA_ERROR_NOT_SUPPORTED) {
        if (cache_mode != cache_sentinel) {
            fprintf(stderr, "unsupported cache-mode query changed its output\n");
            goto done;
        }
        puts("PASS cache mode unsupported; output sentinel preserved");
    } else if (cache_result == CUDA_SUCCESS) {
        printf("PASS cache mode CA=%d\n", cache_mode);
    } else {
        if (!check(cache_result, "cache mode"))
            goto done;
    }

    int max_dynamic_shared_bytes = -1;
    if (!check(cuFuncGetAttribute(&max_dynamic_shared_bytes,
                                  CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                  function),
               "maximum dynamic shared bytes"))
        goto done;
    int device_shared_limit = 0;
    if (!check(cuDeviceGetAttribute(&device_shared_limit,
                                    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
                                    device),
               "maximum shared memory per block"))
        goto done;
    if (static_shared_bytes < 0 || max_dynamic_shared_bytes < 0 ||
        device_shared_limit < static_shared_bytes ||
        max_dynamic_shared_bytes > device_shared_limit - static_shared_bytes) {
        fprintf(stderr,
                "invalid shared-memory limits: static=%d dynamic=%d device=%d\n",
                static_shared_bytes, max_dynamic_shared_bytes, device_shared_limit);
        goto done;
    }
    if (default_fixture && max_dynamic_shared_bytes != 49152) {
        fprintf(stderr, "maximum dynamic shared bytes: expected 49152, got %d\n",
                max_dynamic_shared_bytes);
        goto done;
    }
    printf("PASS maximum dynamic shared bytes=%d%s\n",
           max_dynamic_shared_bytes,
           default_fixture ? " (expected)" : "");

    if (max_dynamic_shared_bytes > 0) {
        CUfunction second = NULL;
        int updated_limit = -1;
        if (!check(cuModuleGetFunction(&second, module, kernel_name), "resolve same entry again") ||
            !check(cuFuncSetAttribute(second, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 0),
                   "set dynamic shared limit to zero") ||
            !check(cuFuncGetAttribute(&updated_limit, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                      function), "read shared limit through original handle") ||
            updated_limit != 0 ||
            cuLaunchKernel(function, 1, 1, 1, 1, 1, 1, 1, NULL, NULL, NULL) != CUDA_ERROR_INVALID_VALUE ||
            !check(cuFuncSetAttribute(function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                      max_dynamic_shared_bytes), "restore shared limit"))
            goto done;
    }
    const int64_t over_limit_dynamic =
        (int64_t)device_shared_limit - static_shared_bytes + 1;
    if (over_limit_dynamic <= max_dynamic_shared_bytes ||
        over_limit_dynamic > UINT_MAX) {
        fprintf(stderr, "cannot construct an over-limit shared-memory launch\n");
        goto done;
    }
    /* cuLaunchKernel must reject this on the host before argument validation
     * or queue submission: static shared plus dynamic shared exceeds the
     * device block limit by one byte. */
    CUresult over_limit_result = cuLaunchKernel(function,
                                                1, 1, 1, 1, 1, 1,
                                                (unsigned int)over_limit_dynamic,
                                                NULL, NULL, NULL);
    if (over_limit_result != CUDA_ERROR_INVALID_VALUE) {
        const char *name = NULL;
        cuGetErrorName(over_limit_result, &name);
        fprintf(stderr,
                "over-limit shared launch: expected CUDA_ERROR_INVALID_VALUE, got %s\n",
                name ? name : "unknown CUDA error");
        goto done;
    }
    printf("PASS static %d + dynamic %lld exceeds block limit %d; host rejected launch\n",
           static_shared_bytes, (long long)over_limit_dynamic, device_shared_limit);

    if (!check(cuModuleUnload(module), "cuModuleUnload"))
        goto done;
    module = NULL;
    int stale_value = -1;
    if (cuFuncGetAttribute(&stale_value, CU_FUNC_ATTRIBUTE_NUM_REGS,
                           function) != CUDA_ERROR_INVALID_HANDLE) {
        fprintf(stderr, "stale function handle was not rejected\n");
        goto done;
    }
    size_t stale_offset = 0x13579u;
    size_t stale_size = 0x2468u;
    CUresult stale_param_result = cuFuncGetParamInfo(function, 0,
                                                      &stale_offset,
                                                      &stale_size);
    if (stale_param_result != CUDA_ERROR_INVALID_VALUE ||
        stale_offset != 0x13579u || stale_size != 0x2468u) {
        fprintf(stderr,
                "stale parameter query changed guards or returned %d\n",
                stale_param_result);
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
