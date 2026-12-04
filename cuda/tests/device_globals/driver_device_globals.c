#define _POSIX_C_SOURCE 200809L

#include <cuda.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int report_cuda_error(CUresult result, const char *operation)
{
    if (result == CUDA_SUCCESS)
        return 1;

    const char *name = NULL;
    const char *description = NULL;
    (void)cuGetErrorName(result, &name);
    (void)cuGetErrorString(result, &description);
    fprintf(stderr, "%s failed: %s (%s), status=%d\n", operation,
            name ? name : "unknown", description ? description : "no description",
            (int)result);
    return 0;
}

#define DRIVER_CHECK(expression) do { \
    if (!report_cuda_error((expression), #expression)) \
        goto cleanup; \
} while (0)

static int read_cubin(const char *path, uint8_t **bytes, size_t *size)
{
    FILE *input = fopen(path, "rb");
    if (!input) {
        perror("fopen cubin");
        return 0;
    }

    if (fseek(input, 0, SEEK_END) != 0) {
        perror("fseek cubin");
        fclose(input);
        return 0;
    }
    long end = ftell(input);
    if (end <= 0 || fseek(input, 0, SEEK_SET) != 0) {
        fprintf(stderr, "invalid cubin size\n");
        fclose(input);
        return 0;
    }

    uint8_t *contents = malloc((size_t)end);
    if (!contents) {
        fprintf(stderr, "out of memory reading cubin\n");
        fclose(input);
        return 0;
    }
    size_t count = fread(contents, 1, (size_t)end, input);
    if (count != (size_t)end || ferror(input)) {
        fprintf(stderr, "could not read complete cubin\n");
        free(contents);
        fclose(input);
        return 0;
    }
    fclose(input);
    *bytes = contents;
    *size = count;
    return 1;
}

static int check_values(const unsigned int *actual, unsigned int writable,
                        unsigned int constant, unsigned int updated,
                        unsigned int launch)
{
    const unsigned int expected[3] = {writable, constant, updated};
    for (size_t index = 0; index < 3; ++index) {
        if (actual[index] == expected[index])
            continue;
        fprintf(stderr,
                "launch %u output[%zu]: expected %u, got %u\n",
                launch, index, expected[index], actual[index]);
        return 0;
    }
    return 1;
}

typedef CUresult (*get_global_fn)(CUdeviceptr *, size_t *, CUmodule,
                                  const char *);

static CUresult query_global(get_global_fn get_global, CUmodule module, CUlibrary library,
                             CUdeviceptr *address, size_t *size, const char *name)
{
    return library ? cuLibraryGetGlobal(address, size, library, name)
                   : get_global(address, size, module, name);
}

static int check_global_addresses(CUmodule module, CUlibrary library, CUdeviceptr output,
                                  CUdeviceptr *writable, unsigned *initial)
{
    void *entrypoint = NULL;
    CUdriverProcAddressQueryResult query;
    DRIVER_CHECK(cuGetProcAddress_v2("cuModuleGetGlobal", &entrypoint, 12090,
                                   CU_GET_PROC_ADDRESS_DEFAULT, &query));
    if (!entrypoint || query != CU_GET_PROC_ADDRESS_SUCCESS) {
        fputs("cuModuleGetGlobal is unavailable\n", stderr);
        return 0;
    }
    get_global_fn get_global = (get_global_fn)entrypoint;

    size_t size = 0;
    DRIVER_CHECK(query_global(get_global, module, library, NULL, &size, "writable_value"));
    if (size != sizeof(uint32_t))
        return 0;
    DRIVER_CHECK(query_global(get_global, module, library, writable, NULL, "writable_value"));
    CUdeviceptr constant = 0;
    DRIVER_CHECK(query_global(get_global, module, library, &constant, &size, "constant_value"));
    if (!*writable || !constant || *writable == constant ||
        size != sizeof(uint32_t))
        return 0;

    CUdeviceptr missing = *writable;
    if (query_global(get_global, module, library, &missing, &size, "missing_symbol") !=
            CUDA_ERROR_NOT_FOUND ||
        missing != *writable || size != sizeof(uint32_t)) {
        fputs("missing symbol lookup changed an output or returned the wrong status\n", stderr);
        return 0;
    }
    if (cuMemFree_v2(*writable) != CUDA_ERROR_INVALID_VALUE) {
        fputs("cuMemFree accepted borrowed module storage\n", stderr);
        return 0;
    }

    unsigned value = 0;
    DRIVER_CHECK(cuMemcpyDtoH_v2(&value, *writable, sizeof(value)));
    if (value != 7)
        return 0;
    DRIVER_CHECK(cuMemcpyDtoD_v2(output, constant, sizeof(value)));
    DRIVER_CHECK(cuMemcpyDtoH_v2(&value, output, sizeof(value)));
    if (value != 5)
        return 0;

    value = 19;
    DRIVER_CHECK(cuMemcpyHtoD_v2(*writable, &value, sizeof(value)));
    const uint8_t second_byte = 1;
    DRIVER_CHECK(cuMemcpyHtoD_v2(*writable + 1, &second_byte, sizeof(second_byte)));
    *initial = 275;
    DRIVER_CHECK(cuMemcpyDtoH_v2(&value, *writable, sizeof(value)));
    if (value != *initial)
        return 0;
    return 1;

cleanup:
    return 0;
}

int main(int argc, char **argv)
{
    const int library_mode = argc == 3 && strcmp(argv[2], "--library-address-api") == 0;
    if (argc < 2 || argc > 3 || (argc == 3 && !library_mode && strcmp(argv[2], "--address-api"))) {
        fprintf(stderr, "usage: driver_device_globals <device_globals.sm_86.cubin> "
                        "[--address-api|--library-address-api]\n");
        return 2;
    }

    uint8_t *cubin = NULL;
    size_t cubin_size = 0;
    CUdevice device = 0;
    CUcontext context = NULL;
    CUmodule module = NULL;
    CUlibrary library = NULL;
    CUfunction function = NULL;
    CUdeviceptr device_output = 0;
    CUdeviceptr writable = 0;
    unsigned initial = 7;
    int exit_status = EXIT_FAILURE;

    if (!read_cubin(argv[1], &cubin, &cubin_size))
        goto cleanup;

    DRIVER_CHECK(cuInit(0));
    DRIVER_CHECK(cuDeviceGet(&device, 0));
    if (library_mode)
        DRIVER_CHECK(cuLibraryLoadData(&library, cubin, NULL, NULL, 0, NULL, NULL, 0));
    DRIVER_CHECK(cuCtxCreate_v2(&context, 0, device));
    if (library)
        DRIVER_CHECK(cuLibraryGetModule(&module, library));
    else
        DRIVER_CHECK(cuModuleLoadData(&module, cubin));
    DRIVER_CHECK(cuMemAlloc_v2(&device_output, 3 * sizeof(unsigned int)));
    if (argc == 3 &&
        !check_global_addresses(module, library, device_output, &writable, &initial)) {
        fputs("Driver global address and copy checks failed\n", stderr);
        goto cleanup;
    }
    DRIVER_CHECK(cuModuleGetFunction(&function, module, "device_globals_probe"));

    void *arguments[] = {&device_output};
    for (unsigned int launch = 0; launch < 2; ++launch) {
        DRIVER_CHECK(cuLaunchKernel(function, 1, 1, 1, 1, 1, 1, 0,
                                    NULL, arguments, NULL));
        DRIVER_CHECK(cuCtxSynchronize());

        unsigned int output[3] = {0, 0, 0};
        DRIVER_CHECK(cuMemcpyDtoH_v2(output, device_output, sizeof(output)));
        if (!check_values(output, initial + launch, 5, initial + launch + 1, launch))
            goto cleanup;
    }

    if (writable) {
        if (library) {
            DRIVER_CHECK(cuLibraryUnload(library));
            library = NULL;
        } else {
            DRIVER_CHECK(cuModuleUnload(module));
        }
        module = NULL;
        unsigned value = 0;
        if (cuMemcpyDtoH_v2(&value, writable, sizeof(value)) != CUDA_ERROR_INVALID_VALUE) {
            fputs("unloaded module still exposes its global storage\n", stderr);
            goto cleanup;
        }
        if (library_mode)
            puts("PASS Driver library global addresses: writable and constant copies, partial writes, and unload");
        else
            puts("PASS Driver global addresses: writable and constant copies, partial writes, and module lifetime");
    }
    puts("PASS Driver cubin globals: initial data and persistent mutation across two launches");
    exit_status = EXIT_SUCCESS;

cleanup:
    if (device_output &&
        !report_cuda_error(cuMemFree_v2(device_output), "cuMemFree_v2"))
        exit_status = EXIT_FAILURE;
    if (library &&
        !report_cuda_error(cuLibraryUnload(library), "cuLibraryUnload"))
        exit_status = EXIT_FAILURE;
    if (module && !library &&
        !report_cuda_error(cuModuleUnload(module), "cuModuleUnload"))
        exit_status = EXIT_FAILURE;
    if (context &&
        !report_cuda_error(cuCtxDestroy_v2(context), "cuCtxDestroy_v2"))
        exit_status = EXIT_FAILURE;
    free(cubin);
    return exit_status;
}
