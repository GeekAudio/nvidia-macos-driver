#include <cuda.h>

#include <stdint.h>
#include <stdio.h>

/* Private libcuda_nvk bridge for the ggml CUDA host adapter. This is not part
 * of the NVIDIA CUDA Driver API and is intentionally absent from public
 * CUDA headers. */
extern CUresult nvkCudaDeviceGetMaxAllocationSize(size_t *bytes,
                                                   CUdevice device);

static int
check(CUresult actual, CUresult expected, const char *operation)
{
    if (actual == expected)
        return 1;
    fprintf(stderr, "%s: expected CUDA status %d, got %d\n",
            operation, expected, actual);
    return 0;
}

int
main(void)
{
    size_t bytes = SIZE_MAX;
    if (!check(nvkCudaDeviceGetMaxAllocationSize(&bytes, 0),
               CUDA_ERROR_NOT_INITIALIZED,
               "query before cuInit") || bytes != SIZE_MAX)
        return 1;

    if (!check(cuInit(0), CUDA_SUCCESS, "cuInit"))
        return 1;

    int device_count = 0;
    if (!check(cuDeviceGetCount(&device_count), CUDA_SUCCESS,
               "cuDeviceGetCount") || device_count != 1) {
        fprintf(stderr, "expected one NVK device, got %d\n", device_count);
        return 1;
    }

    if (!check(nvkCudaDeviceGetMaxAllocationSize(NULL, 0),
               CUDA_ERROR_INVALID_VALUE,
               "null output") ||
        !check(nvkCudaDeviceGetMaxAllocationSize(&bytes, 1),
               CUDA_ERROR_INVALID_DEVICE,
               "invalid device") || bytes != SIZE_MAX)
        return 1;

    if (!check(nvkCudaDeviceGetMaxAllocationSize(&bytes, 0), CUDA_SUCCESS,
               "max allocation size"))
        return 1;

    const size_t four_gib = (size_t)4 * 1024 * 1024 * 1024;
    if (bytes == 0 || bytes > four_gib) {
        fprintf(stderr,
                "reported limit %zu is outside the expected nonzero <= 4 GiB range\n",
                bytes);
        return 1;
    }

    printf("NVK max single allocation: %zu bytes\n", bytes);
    return 0;
}
