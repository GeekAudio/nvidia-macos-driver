#define CUDA_SUBSET_NO_V2_SOURCE_ALIASES
#include "cuda_subset.h"
#include "driver_state_lock.h"

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

_Static_assert(sizeof(CUDA_MEMCPY3D) == 200,
               "CUDA 12.9 CUDA_MEMCPY3D ABI size");
_Static_assert(_Alignof(CUDA_MEMCPY3D) == 8,
               "CUDA 12.9 CUDA_MEMCPY3D ABI alignment");
_Static_assert(offsetof(CUDA_MEMCPY3D, srcMemoryType) == 32,
               "CUDA 12.9 CUDA_MEMCPY3D srcMemoryType offset");
_Static_assert(offsetof(CUDA_MEMCPY3D, srcPitch) == 72,
               "CUDA 12.9 CUDA_MEMCPY3D srcPitch offset");
_Static_assert(offsetof(CUDA_MEMCPY3D, dstMemoryType) == 120,
               "CUDA 12.9 CUDA_MEMCPY3D dstMemoryType offset");
_Static_assert(offsetof(CUDA_MEMCPY3D, WidthInBytes) == 176,
               "CUDA 12.9 CUDA_MEMCPY3D WidthInBytes offset");
_Static_assert(offsetof(CUDA_MEMCPY3D, Depth) == 192,
               "CUDA 12.9 CUDA_MEMCPY3D Depth offset");
_Static_assert(sizeof(CUDA_MEMCPY2D) == 128,
               "CUDA 12.9 CUDA_MEMCPY2D ABI size");
_Static_assert(_Alignof(CUDA_MEMCPY2D) == 8,
               "CUDA 12.9 CUDA_MEMCPY2D ABI alignment");
_Static_assert(offsetof(CUDA_MEMCPY2D, srcMemoryType) == 16,
               "CUDA 12.9 CUDA_MEMCPY2D srcMemoryType offset");
_Static_assert(offsetof(CUDA_MEMCPY2D, srcPitch) == 48,
               "CUDA 12.9 CUDA_MEMCPY2D srcPitch offset");
_Static_assert(offsetof(CUDA_MEMCPY2D, dstMemoryType) == 72,
               "CUDA 12.9 CUDA_MEMCPY2D dstMemoryType offset");
_Static_assert(offsetof(CUDA_MEMCPY2D, dstPitch) == 104,
               "CUDA 12.9 CUDA_MEMCPY2D dstPitch offset");
_Static_assert(offsetof(CUDA_MEMCPY2D, WidthInBytes) == 112,
               "CUDA 12.9 CUDA_MEMCPY2D WidthInBytes offset");
_Static_assert(offsetof(CUDA_MEMCPY2D, Height) == 120,
               "CUDA 12.9 CUDA_MEMCPY2D Height offset");

typedef enum DriverCopy3DKind {
    DRIVER_COPY3D_HOST_TO_HOST,
    DRIVER_COPY3D_HOST_TO_DEVICE,
    DRIVER_COPY3D_DEVICE_TO_HOST,
    DRIVER_COPY3D_DEVICE_TO_DEVICE
} DriverCopy3DKind;

typedef struct DriverCopy3DPlan {
    uintptr_t source;
    uintptr_t destination;
    size_t source_pitch;
    size_t destination_pitch;
    size_t source_slice_pitch;
    size_t destination_slice_pitch;
    size_t width;
    size_t height;
    size_t depth;
    DriverCopy3DKind kind;
} DriverCopy3DPlan;

static bool add_checked(size_t left, size_t right, size_t *result)
{
    if (right > SIZE_MAX - left)
        return false;
    *result = left + right;
    return true;
}

static bool multiply_checked(size_t left, size_t right, size_t *result)
{
    if (left != 0 && right > SIZE_MAX / left)
        return false;
    *result = left * right;
    return true;
}

static CUresult validate_linear_operand(CUdeviceptr device,
                                        const void *host,
                                        size_t x,
                                        size_t y,
                                        size_t z,
                                        size_t pitch,
                                        size_t row_count,
                                        size_t depth_count,
                                        size_t height,
                                        size_t width,
                                        uintptr_t *first,
                                        size_t *slice_pitch)
{
    if ((!device && !host) || (device && host) || !first || !slice_pitch)
        return CUDA_ERROR_INVALID_VALUE;

    size_t x_end = 0;
    size_t y_end = 0;
    if (!add_checked(x, width, &x_end) || !add_checked(y, row_count, &y_end))
        return CUDA_ERROR_INVALID_VALUE;
    if (pitch == 0 || pitch < x_end)
        return CUDA_ERROR_INVALID_VALUE;
    if (height != 0 && y_end > height)
        return CUDA_ERROR_INVALID_VALUE;
    if (height == 0 && (z != 0 || depth_count != 1))
        return CUDA_ERROR_INVALID_VALUE;

    size_t effective_height = height ? height : y_end;
    size_t plane_stride = 0;
    if ((z != 0 || depth_count > 1) &&
        !multiply_checked(pitch, effective_height, &plane_stride))
        return CUDA_ERROR_INVALID_VALUE;

    size_t z_offset = 0;
    size_t y_offset = 0;
    size_t first_offset = 0;
    if (!multiply_checked(z, plane_stride, &z_offset) ||
        !multiply_checked(y, pitch, &y_offset) ||
        !add_checked(z_offset, y_offset, &first_offset) ||
        !add_checked(first_offset, x, &first_offset))
        return CUDA_ERROR_INVALID_VALUE;

    size_t last_z = 0;
    size_t last_y = 0;
    size_t last_z_offset = 0;
    size_t last_y_offset = 0;
    size_t last_end = 0;
    if (!add_checked(z, depth_count - 1, &last_z) ||
        !add_checked(y, row_count - 1, &last_y) ||
        !multiply_checked(last_z, plane_stride, &last_z_offset) ||
        !multiply_checked(last_y, pitch, &last_y_offset) ||
        !add_checked(last_z_offset, last_y_offset, &last_end) ||
        !add_checked(last_end, x, &last_end) ||
        !add_checked(last_end, width, &last_end))
        return CUDA_ERROR_INVALID_VALUE;

    uintptr_t base = device ? (uintptr_t)device : (uintptr_t)host;
    if (first_offset > UINTPTR_MAX - base || last_end > UINTPTR_MAX - base)
        return CUDA_ERROR_INVALID_VALUE;
    *first = base + first_offset;
    *slice_pitch = plane_stride;
    return CUDA_SUCCESS;
}

static CUresult prepare_copy3d(const CUDA_MEMCPY3D *copy,
                               DriverCopy3DPlan *plan)
{
    if (!copy || !plan)
        return CUDA_ERROR_INVALID_VALUE;
    if (copy->WidthInBytes == 0 || copy->Height == 0 || copy->Depth == 0)
        return CUDA_SUCCESS;

    if (copy->srcArray || copy->dstArray ||
        copy->srcMemoryType == CU_MEMORYTYPE_ARRAY ||
        copy->dstMemoryType == CU_MEMORYTYPE_ARRAY)
        return CUDA_ERROR_NOT_SUPPORTED;
    if (copy->srcMemoryType == CU_MEMORYTYPE_UNIFIED ||
        copy->dstMemoryType == CU_MEMORYTYPE_UNIFIED)
        return CUDA_ERROR_NOT_SUPPORTED;
    if (copy->srcMemoryType != CU_MEMORYTYPE_HOST &&
        copy->srcMemoryType != CU_MEMORYTYPE_DEVICE)
        return CUDA_ERROR_INVALID_VALUE;
    if (copy->dstMemoryType != CU_MEMORYTYPE_HOST &&
        copy->dstMemoryType != CU_MEMORYTYPE_DEVICE)
        return CUDA_ERROR_INVALID_VALUE;
    if (copy->reserved0 || copy->reserved1 || copy->srcLOD || copy->dstLOD)
        return CUDA_ERROR_INVALID_VALUE;

    bool source_is_device = copy->srcMemoryType == CU_MEMORYTYPE_DEVICE;
    bool destination_is_device = copy->dstMemoryType == CU_MEMORYTYPE_DEVICE;
    if ((source_is_device && (copy->srcHost || !copy->srcDevice)) ||
        (!source_is_device && (copy->srcDevice || !copy->srcHost)) ||
        (destination_is_device && (copy->dstHost || !copy->dstDevice)) ||
        (!destination_is_device && (copy->dstDevice || !copy->dstHost)))
        return CUDA_ERROR_INVALID_VALUE;

    *plan = (DriverCopy3DPlan){
        .width = copy->WidthInBytes,
        .height = copy->Height,
        .depth = copy->Depth,
        .kind = source_is_device
            ? (destination_is_device ? DRIVER_COPY3D_DEVICE_TO_DEVICE
                                     : DRIVER_COPY3D_DEVICE_TO_HOST)
            : (destination_is_device ? DRIVER_COPY3D_HOST_TO_DEVICE
                                     : DRIVER_COPY3D_HOST_TO_HOST),
        .source_pitch = copy->srcPitch,
        .destination_pitch = copy->dstPitch
    };

    CUresult result = validate_linear_operand(
        source_is_device ? copy->srcDevice : 0,
        source_is_device ? NULL : copy->srcHost,
        copy->srcXInBytes, copy->srcY, copy->srcZ, copy->srcPitch,
        copy->Height, copy->Depth, copy->srcHeight, copy->WidthInBytes,
        &plan->source, &plan->source_slice_pitch);
    if (result != CUDA_SUCCESS)
        return result;
    return validate_linear_operand(
        destination_is_device ? copy->dstDevice : 0,
        destination_is_device ? NULL : copy->dstHost,
        copy->dstXInBytes, copy->dstY, copy->dstZ, copy->dstPitch,
        copy->Height, copy->Depth, copy->dstHeight, copy->WidthInBytes,
        &plan->destination, &plan->destination_slice_pitch);
}

static uintptr_t row_address(uintptr_t first, size_t pitch,
                             size_t slice_pitch, size_t row, size_t slice)
{
    return first + slice * slice_pitch + row * pitch;
}

static bool regions_overlap(const DriverCopy3DPlan *plan)
{
    size_t source_slice = 0;
    size_t source_row = 0;
    size_t destination_slice = 0;
    size_t destination_row = 0;

    while (source_slice < plan->depth && destination_slice < plan->depth) {
        uintptr_t source = row_address(plan->source, plan->source_pitch,
                                       plan->source_slice_pitch,
                                       source_row, source_slice);
        uintptr_t destination = row_address(plan->destination,
                                           plan->destination_pitch,
                                           plan->destination_slice_pitch,
                                           destination_row, destination_slice);
        uintptr_t source_end = source + plan->width;
        uintptr_t destination_end = destination + plan->width;
        if (source < destination_end && destination < source_end)
            return true;

        if (destination_end <= source) {
            if (++destination_row == plan->height) {
                destination_row = 0;
                ++destination_slice;
            }
        } else {
            if (++source_row == plan->height) {
                source_row = 0;
                ++source_slice;
            }
        }
    }
    return false;
}

static CUresult preflight_copy3d(const DriverCopy3DPlan *plan,
                                 CUstream stream,
                                 bool asynchronous)
{
    CUdeviceptr device_source = 0;
    const void *host_source = NULL;
    CUdeviceptr device_destination = 0;
    void *host_destination = NULL;
    bool source_device = plan->kind == DRIVER_COPY3D_DEVICE_TO_HOST ||
                         plan->kind == DRIVER_COPY3D_DEVICE_TO_DEVICE;
    bool destination_device = plan->kind == DRIVER_COPY3D_HOST_TO_DEVICE ||
                              plan->kind == DRIVER_COPY3D_DEVICE_TO_DEVICE;

    for (size_t z = 0; z < plan->depth; ++z) {
        for (size_t y = 0; y < plan->height; ++y) {
            uintptr_t source = row_address(plan->source, plan->source_pitch,
                                           plan->source_slice_pitch, y, z);
            uintptr_t destination = row_address(
                plan->destination, plan->destination_pitch,
                plan->destination_slice_pitch, y, z);
            device_source = source_device ? (CUdeviceptr)source : 0;
            host_source = source_device ? NULL : (const void *)source;
            device_destination = destination_device
                ? (CUdeviceptr)destination : 0;
            host_destination = destination_device
                ? NULL : (void *)destination;
            CUresult result = nvkCuMemcpy3DPreflight(
                stream, device_source, host_source, device_destination,
                host_destination, plan->width, asynchronous ? 1 : 0);
            if (result != CUDA_SUCCESS)
                return result;
        }
    }
    return CUDA_SUCCESS;
}

static CUresult execute_copy3d(const DriverCopy3DPlan *plan,
                               CUstream stream,
                               bool asynchronous)
{
    CUresult result = preflight_copy3d(plan, stream, asynchronous);
    if (result != CUDA_SUCCESS)
        return result;

    bool same_address_space = plan->kind == DRIVER_COPY3D_DEVICE_TO_DEVICE ||
                              plan->kind == DRIVER_COPY3D_HOST_TO_HOST;
    if (same_address_space && regions_overlap(plan))
        return CUDA_ERROR_INVALID_VALUE;

    if (plan->kind == DRIVER_COPY3D_HOST_TO_HOST) {
        result = cuStreamSynchronize(stream);
        if (result != CUDA_SUCCESS)
            return result;
        for (size_t z = 0; z < plan->depth; ++z) {
            for (size_t y = 0; y < plan->height; ++y) {
                uintptr_t source = row_address(
                    plan->source, plan->source_pitch,
                    plan->source_slice_pitch, y, z);
                uintptr_t destination = row_address(
                    plan->destination, plan->destination_pitch,
                    plan->destination_slice_pitch, y, z);
                memmove((void *)destination, (const void *)source, plan->width);
            }
        }
        return CUDA_SUCCESS;
    }

    for (size_t z = 0; z < plan->depth; ++z) {
        for (size_t y = 0; y < plan->height; ++y) {
            uintptr_t source = row_address(plan->source, plan->source_pitch,
                                           plan->source_slice_pitch, y, z);
            uintptr_t destination = row_address(
                plan->destination, plan->destination_pitch,
                plan->destination_slice_pitch, y, z);
            switch (plan->kind) {
            case DRIVER_COPY3D_HOST_TO_DEVICE:
                result = cuMemcpyHtoDAsync_v2(
                    (CUdeviceptr)destination, (const void *)source,
                    plan->width, stream);
                break;
            case DRIVER_COPY3D_DEVICE_TO_HOST:
                result = cuMemcpyDtoHAsync_v2(
                    (void *)destination, (CUdeviceptr)source,
                    plan->width, stream);
                break;
            case DRIVER_COPY3D_DEVICE_TO_DEVICE:
                result = cuMemcpyDtoDAsync_v2(
                    (CUdeviceptr)destination, (CUdeviceptr)source,
                    plan->width, stream);
                break;
            case DRIVER_COPY3D_HOST_TO_HOST:
                return CUDA_ERROR_INVALID_VALUE;
            }
            if (result != CUDA_SUCCESS)
                return result;
        }
    }
    return asynchronous ? CUDA_SUCCESS : cuStreamSynchronize(stream);
}

CUresult cuMemcpy3DAsync_v2(const CUDA_MEMCPY3D *copy, CUstream stream)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!copy)
        return CUDA_ERROR_INVALID_VALUE;
    if (copy->WidthInBytes == 0 || copy->Height == 0 || copy->Depth == 0)
        return CUDA_SUCCESS;

    DriverCopy3DPlan plan = {0};
    CUresult result = prepare_copy3d(copy, &plan);
    if (result != CUDA_SUCCESS)
        return result;
    return execute_copy3d(&plan, stream ? stream : CU_STREAM_LEGACY, true);
}

CUresult cuMemcpy3D_v2(const CUDA_MEMCPY3D *copy)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!copy)
        return CUDA_ERROR_INVALID_VALUE;
    if (copy->WidthInBytes == 0 || copy->Height == 0 || copy->Depth == 0)
        return CUDA_SUCCESS;

    DriverCopy3DPlan plan = {0};
    CUresult result = prepare_copy3d(copy, &plan);
    if (result != CUDA_SUCCESS)
        return result;
    return execute_copy3d(&plan, CU_STREAM_LEGACY, false);
}

CUresult cuMemcpy3DAsync_v2_ptsz(const CUDA_MEMCPY3D *copy, CUstream stream)
{
    return cuMemcpy3DAsync_v2(copy, stream ? stream : CU_STREAM_PER_THREAD);
}

CUresult cuMemcpy3D_v2_ptds(const CUDA_MEMCPY3D *copy)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!copy)
        return CUDA_ERROR_INVALID_VALUE;
    if (copy->WidthInBytes == 0 || copy->Height == 0 || copy->Depth == 0)
        return CUDA_SUCCESS;

    DriverCopy3DPlan plan = {0};
    CUresult result = prepare_copy3d(copy, &plan);
    if (result != CUDA_SUCCESS)
        return result;
    return execute_copy3d(&plan, CU_STREAM_PER_THREAD, false);
}

static CUresult prepare_copy2d(const CUDA_MEMCPY2D *copy,
                               CUDA_MEMCPY3D *volume,
                               DriverCopy3DPlan *plan)
{
    if (!copy || !volume || !plan)
        return CUDA_ERROR_INVALID_VALUE;
    *volume = (CUDA_MEMCPY3D){
        .srcXInBytes = copy->srcXInBytes,
        .srcY = copy->srcY,
        .srcZ = 0,
        .srcLOD = 0,
        .srcMemoryType = copy->srcMemoryType,
        .srcHost = copy->srcHost,
        .srcDevice = copy->srcDevice,
        .srcArray = copy->srcArray,
        .reserved0 = NULL,
        .srcPitch = copy->srcPitch,
        /* CUDA_MEMCPY2D has no allocation-height member. Depth and Z are
         * fixed to one and zero, so the 3D validator's documented zero
         * srcHeight/dstHeight form preserves the 2D address calculation. */
        .srcHeight = 0,
        .dstXInBytes = copy->dstXInBytes,
        .dstY = copy->dstY,
        .dstZ = 0,
        .dstLOD = 0,
        .dstMemoryType = copy->dstMemoryType,
        .dstHost = copy->dstHost,
        .dstDevice = copy->dstDevice,
        .dstArray = copy->dstArray,
        .reserved1 = NULL,
        .dstPitch = copy->dstPitch,
        .dstHeight = 0,
        .WidthInBytes = copy->WidthInBytes,
        .Height = copy->Height,
        .Depth = 1
    };
    return prepare_copy3d(volume, plan);
}

static CUresult validate_2d_pitch_limit(const CUDA_MEMCPY2D *copy)
{
    CUdevice device = 0;
    CUresult result = cuCtxGetDevice(&device);
    if (result != CUDA_SUCCESS)
        return result;
    int max_pitch = 0;
    result = cuDeviceGetAttribute(&max_pitch,
                                  CU_DEVICE_ATTRIBUTE_MAX_PITCH,
                                  device);
    if (result != CUDA_SUCCESS)
        return result;
    if (max_pitch <= 0 || copy->srcPitch > (size_t)max_pitch ||
        copy->dstPitch > (size_t)max_pitch)
        return CUDA_ERROR_INVALID_VALUE;
    return CUDA_SUCCESS;
}

static CUresult copy2d(const CUDA_MEMCPY2D *copy,
                       CUstream stream,
                       bool asynchronous)
{
    if (!copy)
        return CUDA_ERROR_INVALID_VALUE;
    if (copy->WidthInBytes == 0 || copy->Height == 0)
        return CUDA_SUCCESS;

    CUDA_MEMCPY3D volume = {0};
    DriverCopy3DPlan plan = {0};
    CUresult result = prepare_copy2d(copy, &volume, &plan);
    if (result != CUDA_SUCCESS)
        return result;
    result = validate_2d_pitch_limit(copy);
    if (result != CUDA_SUCCESS)
        return result;
    /* The backend copies linear byte rows and imposes no NVIDIA-native pitch
     * alignment requirement. The distinct Unaligned ABI therefore uses the
     * same validated executor while retaining its own exported entry point. */
    return execute_copy3d(&plan, stream, asynchronous);
}

CUresult cuMemcpy2D_v2(const CUDA_MEMCPY2D *copy)
{
    NVK_CUDA_DRIVER_GUARD();
    return copy2d(copy, CU_STREAM_LEGACY, false);
}

CUresult cuMemcpy2DUnaligned_v2(const CUDA_MEMCPY2D *copy)
{
    NVK_CUDA_DRIVER_GUARD();
    return copy2d(copy, CU_STREAM_LEGACY, false);
}

CUresult cuMemcpy2DAsync_v2(const CUDA_MEMCPY2D *copy, CUstream stream)
{
    NVK_CUDA_DRIVER_GUARD();
    return copy2d(copy, stream ? stream : CU_STREAM_LEGACY, true);
}

CUresult cuMemcpy2DAsync_v2_ptsz(const CUDA_MEMCPY2D *copy, CUstream stream)
{
    NVK_CUDA_DRIVER_GUARD();
    return copy2d(copy, stream ? stream : CU_STREAM_PER_THREAD, true);
}

CUresult cuMemcpy2D_v2_ptds(const CUDA_MEMCPY2D *copy)
{
    NVK_CUDA_DRIVER_GUARD();
    return copy2d(copy, CU_STREAM_PER_THREAD, false);
}

CUresult cuMemcpy2DUnaligned_v2_ptds(const CUDA_MEMCPY2D *copy)
{
    NVK_CUDA_DRIVER_GUARD();
    return copy2d(copy, CU_STREAM_PER_THREAD, false);
}
