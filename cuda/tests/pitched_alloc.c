#include <cuda.h>
#include <cuda_runtime_api.h>

#include <stdint.h>
#include <stdio.h>

#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition); \
        return 1; \
    } \
} while (0)

int main(void)
{
    CHECK(cuInit(0) == CUDA_SUCCESS);
    CUdevice device = 0;
    CHECK(cuDeviceGet(&device, 0) == CUDA_SUCCESS);
    CUcontext context = NULL;
    CHECK(cuDevicePrimaryCtxRetain(&context, device) == CUDA_SUCCESS);
    CHECK(cuCtxSetCurrent(context) == CUDA_SUCCESS);

    int max_pitch = 0;
    CHECK(cuDeviceGetAttribute(&max_pitch,
                               CU_DEVICE_ATTRIBUTE_MAX_PITCH,
                               device) == CUDA_SUCCESS);
    CHECK(max_pitch > 0);

    CUdeviceptr driver_pointer = UINT64_C(0x1234);
    size_t driver_pitch = 77;
    CHECK(cuMemAllocPitch_v2(&driver_pointer, &driver_pitch, 64, 2, 3) ==
          CUDA_ERROR_INVALID_VALUE);
    CHECK(driver_pointer == UINT64_C(0x1234) && driver_pitch == 77);
    CHECK(cuMemAllocPitch_v2(&driver_pointer, &driver_pitch, 0, 2, 4) ==
          CUDA_ERROR_INVALID_VALUE);
    CHECK(driver_pointer == UINT64_C(0x1234) && driver_pitch == 77);
    CHECK(cuMemAllocPitch_v2(&driver_pointer, &driver_pitch,
                             64, 0, 4) == CUDA_ERROR_INVALID_VALUE);
    CHECK(driver_pointer == UINT64_C(0x1234) && driver_pitch == 77);
    CHECK(cuMemAllocPitch_v2(NULL, &driver_pitch, 64, 2, 4) ==
          CUDA_ERROR_INVALID_VALUE);
    CHECK(cuMemAllocPitch_v2(&driver_pointer, NULL, 64, 2, 4) ==
          CUDA_ERROR_INVALID_VALUE);

    const size_t rejected_width =
        ((size_t)max_pitch / 512u) * 512u + 1u;
    CHECK(cuMemAllocPitch_v2(&driver_pointer, &driver_pitch,
                             rejected_width, 1, 4) == CUDA_ERROR_INVALID_VALUE);
    CHECK(driver_pointer == UINT64_C(0x1234) && driver_pitch == 77);
    CHECK(cuMemAllocPitch_v2(&driver_pointer, &driver_pitch,
                             64, SIZE_MAX, 4) == CUDA_ERROR_INVALID_VALUE);
    CHECK(driver_pointer == UINT64_C(0x1234) && driver_pitch == 77);

    const unsigned int element_sizes[] = { 4, 8, 16 };
    for (size_t index = 0;
         index < sizeof(element_sizes) / sizeof(element_sizes[0]);
         ++index) {
        driver_pointer = 0;
        driver_pitch = 0;
        CHECK(cuMemAllocPitch_v2(&driver_pointer, &driver_pitch,
                                 1001, 3, element_sizes[index]) == CUDA_SUCCESS);
        CHECK(driver_pointer != 0 && driver_pitch >= 1001 &&
              driver_pitch % 512 == 0);
        CHECK(cuMemFree_v2(driver_pointer) == CUDA_SUCCESS);
    }

    int runtime_max_pitch = 0;
    CHECK(cudaDeviceGetAttribute(&runtime_max_pitch, cudaDevAttrMaxPitch, 0) ==
          cudaSuccess);
    CHECK(runtime_max_pitch == max_pitch);

    void *runtime_pointer = (void *)(uintptr_t)0x5678;
    size_t runtime_pitch = 91;
    CHECK(cudaMallocPitch(&runtime_pointer, &runtime_pitch, 0, 2) ==
          cudaErrorInvalidValue);
    CHECK(runtime_pointer == (void *)(uintptr_t)0x5678 && runtime_pitch == 91);
    CHECK(cudaMallocPitch(&runtime_pointer, &runtime_pitch, 1001, 3) == cudaSuccess);
    CHECK(runtime_pointer != NULL && runtime_pitch >= 1001 && runtime_pitch % 512 == 0);
    CHECK(cudaFree(runtime_pointer) == cudaSuccess);

    CHECK(cuCtxSetCurrent(NULL) == CUDA_SUCCESS);
    CHECK(cuDevicePrimaryCtxRelease_v2(device) == CUDA_SUCCESS);
    puts("pitched allocation checks passed");
    return 0;
}
