#include "cuda_subset.h"
#include "driver_state_lock.h"

#include <stdint.h>

/* Keep the SDK's row pitch aligned to 512 bytes. This is an explicit NVK SDK
 * policy for its allocator; it is not a claim about NVIDIA's required
 * hardware alignment. CUDA documents a padded pitch without prescribing a
 * fixed numeric alignment. */
#define NVK_PITCH_ALIGNMENT ((size_t)512)

CUresult cuMemAllocPitch_v2(CUdeviceptr *device_pointer,
                            size_t *pitch,
                            size_t width,
                            size_t height,
                            unsigned int element_size)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!device_pointer || !pitch || width == 0 || height == 0 ||
        (element_size != 4 && element_size != 8 && element_size != 16))
        return CUDA_ERROR_INVALID_VALUE;

    if (width > SIZE_MAX - (NVK_PITCH_ALIGNMENT - 1))
        return CUDA_ERROR_INVALID_VALUE;

    const size_t aligned_pitch =
        (width + NVK_PITCH_ALIGNMENT - 1) & ~(NVK_PITCH_ALIGNMENT - 1);
    if (aligned_pitch == 0 || height > SIZE_MAX / aligned_pitch)
        return CUDA_ERROR_INVALID_VALUE;

    CUdevice device = 0;
    CUresult result = cuCtxGetDevice(&device);
    if (result != CUDA_SUCCESS)
        return result;

    int max_pitch_value = 0;
    result = cuDeviceGetAttribute(&max_pitch_value,
                                  CU_DEVICE_ATTRIBUTE_MAX_PITCH,
                                  device);
    if (result != CUDA_SUCCESS)
        return result;
    if (max_pitch_value <= 0 || aligned_pitch > (size_t)max_pitch_value)
        return CUDA_ERROR_INVALID_VALUE;

    CUdeviceptr allocated_pointer = 0;
    result = cuMemAlloc_v2(&allocated_pointer, aligned_pitch * height);
    if (result != CUDA_SUCCESS)
        return result;

    *device_pointer = allocated_pointer;
    *pitch = aligned_pitch;
    return CUDA_SUCCESS;
}
