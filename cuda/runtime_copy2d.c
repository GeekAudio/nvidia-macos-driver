#include "include/cuda_runtime_api.h"

#include "cuda_subset.h"
#include "runtime_internal.h"

#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

typedef struct Runtime2DRect {
    uintptr_t address;
    size_t pitch;
    size_t width;
    size_t height;
    size_t span;
} Runtime2DRect;

typedef struct Runtime2DPlan {
    Runtime2DRect destination;
    Runtime2DRect source;
    RuntimeCopyPointerInfo destination_info;
    RuntimeCopyPointerInfo source_info;
    cudaMemcpyKind kind;
    bool contiguous;
} Runtime2DPlan;

static cudaError_t return_error(cudaError_t status)
{
    if (status == cudaSuccess)
        return status;
    return nvkCudaRuntimeSetLastError(status);
}

static cudaError_t driver_error(CUresult result)
{
    return return_error(nvkCudaRuntimeFromDriver(result));
}

static cudaError_t make_rect(const void *pointer,
                             size_t pitch,
                             size_t width,
                             size_t height,
                             Runtime2DRect *rect)
{
    if (!pointer || !rect || width == 0 || height == 0 || pitch < width)
        return cudaErrorInvalidValue;

    size_t preceding_rows = height - 1;
    if (preceding_rows != 0 && pitch > (SIZE_MAX - width) / preceding_rows)
        return cudaErrorInvalidValue;
    size_t span = preceding_rows * pitch + width;
    uintptr_t begin = (uintptr_t)pointer;
    if (span > UINTPTR_MAX - begin)
        return cudaErrorInvalidValue;

    rect->address = begin;
    rect->pitch = pitch;
    rect->width = width;
    rect->height = height;
    rect->span = span;
    return cudaSuccess;
}

static cudaError_t validate_device_rect(const Runtime2DRect *rect)
{
    CUdeviceptr allocation_base = 0;
    size_t allocation_size = 0;
    CUresult result = cuMemGetAddressRange_v2(
        &allocation_base, &allocation_size, (CUdeviceptr)rect->address);
    if (result != CUDA_SUCCESS)
        return nvkCudaRuntimeFromDriver(result);

    if (allocation_base > UINTPTR_MAX ||
        rect->address < (uintptr_t)allocation_base)
        return cudaErrorInvalidValue;
    size_t offset = rect->address - (uintptr_t)allocation_base;
    if (offset > allocation_size || rect->span > allocation_size - offset)
        return cudaErrorInvalidValue;
    return cudaSuccess;
}

static cudaError_t validate_host_rect(const Runtime2DRect *rect,
                                      const RuntimeCopyPointerInfo *info,
                                      bool destination,
                                      bool runtime_initialized)
{
    if (!rect || !info || info->type == RUNTIME_COPY_DEVICE)
        return cudaErrorInvalidValue;

    return nvkRuntimeValidateHostCopyEndpoint(
        (const void *)rect->address, rect->span, destination, info,
        runtime_initialized && info->type == RUNTIME_COPY_HOST_PAGEABLE);
}

static bool rectangles_overlap(const Runtime2DRect *destination,
                               const Runtime2DRect *source)
{
    if (destination->height == 1 ||
        (destination->pitch == destination->width &&
         source->pitch == source->width)) {
        uintptr_t destination_end = destination->address + destination->span;
        uintptr_t source_end = source->address + source->span;
        return destination->address < source_end &&
               source->address < destination_end;
    }

    size_t destination_row = 0;
    size_t source_row = 0;
    while (destination_row < destination->height &&
           source_row < source->height) {
        uintptr_t destination_begin = destination->address +
                                      destination_row * destination->pitch;
        uintptr_t source_begin = source->address + source_row * source->pitch;
        uintptr_t destination_end = destination_begin + destination->width;
        uintptr_t source_end = source_begin + source->width;

        if (destination_begin < source_end && source_begin < destination_end)
            return true;
        if (destination_end <= source_begin)
            ++destination_row;
        else
            ++source_row;
    }
    return false;
}

static cudaError_t get_max_pitch(size_t *max_pitch)
{
    int device_max_pitch = 0;
    cudaError_t status = cudaDeviceGetAttribute(
        &device_max_pitch, cudaDevAttrMaxPitch, 0);
    if (status != cudaSuccess)
        return status;
    if (device_max_pitch <= 0)
        return cudaErrorNotSupported;
    *max_pitch = (size_t)device_max_pitch;
    return cudaSuccess;
}

static cudaError_t validate_rect_endpoint(const Runtime2DRect *rect,
                                          const RuntimeCopyPointerInfo *info,
                                          bool destination,
                                          bool runtime_initialized)
{
    if (info->type == RUNTIME_COPY_DEVICE)
        return validate_device_rect(rect);
    return validate_host_rect(rect, info, destination, runtime_initialized);
}

static cudaError_t prepare_plan(Runtime2DPlan *plan,
                                void *destination,
                                size_t destination_pitch,
                                const void *source,
                                size_t source_pitch,
                                size_t width,
                                size_t height,
                                cudaMemcpyKind kind,
                                bool async,
                                cudaStream_t stream,
                                bool runtime_initialized)
{
    if (!plan || kind < cudaMemcpyHostToHost || kind > cudaMemcpyDefault)
        return kind < cudaMemcpyHostToHost || kind > cudaMemcpyDefault
                   ? cudaErrorInvalidMemcpyDirection : cudaErrorInvalidValue;

    if (width == 0 || height == 0)
        return cudaSuccess;

    if (!destination || !source)
        return cudaErrorInvalidValue;
    if (destination_pitch < width || source_pitch < width)
        return cudaErrorInvalidPitchValue;

    cudaError_t status = make_rect(destination, destination_pitch,
                                   width, height, &plan->destination);
    if (status != cudaSuccess)
        return status;
    status = make_rect(source, source_pitch, width, height, &plan->source);
    if (status != cudaSuccess)
        return status;

    if (async || kind != cudaMemcpyHostToHost || runtime_initialized) {
        status = cuda_runtime_ensure_context();
        if (status != cudaSuccess)
            return status;
        size_t max_pitch = 0;
        status = get_max_pitch(&max_pitch);
        if (status != cudaSuccess)
            return status;
        if (destination_pitch > max_pitch || source_pitch > max_pitch)
            return cudaErrorInvalidPitchValue;
    } else {
        /* The only supported device reports memPitch no larger than INT32_MAX.
         * A host-to-host copy before cuInit retains the Runtime's CPU-only path. */
        if (destination_pitch > INT32_MAX || source_pitch > INT32_MAX)
            return cudaErrorInvalidPitchValue;
    }

    if (async) {
        unsigned int ignored_flags = 0;
        CUresult result = cuStreamGetFlags(stream, &ignored_flags);
        if (result != CUDA_SUCCESS)
            return nvkCudaRuntimeFromDriver(result);
    }

    if (!runtime_initialized && kind == cudaMemcpyHostToHost) {
        plan->destination_info.type = RUNTIME_COPY_HOST_PAGEABLE;
        plan->source_info.type = RUNTIME_COPY_HOST_PAGEABLE;
        plan->destination_info.range_start = 0;
        plan->destination_info.range_size = 0;
        plan->source_info.range_start = 0;
        plan->source_info.range_size = 0;
        plan->kind = cudaMemcpyHostToHost;
    } else {
        status = nvkRuntimeClassifyCopyPointer(destination,
                                               &plan->destination_info);
        if (status != cudaSuccess)
            return status;
        status = nvkRuntimeClassifyCopyPointer(source, &plan->source_info);
        if (status != cudaSuccess)
            return status;
        status = nvkRuntimeResolveCopyKind(&plan->destination_info,
                                           &plan->source_info, &plan->kind);
        if (status != cudaSuccess)
            return status;
    }

    status = validate_rect_endpoint(
        &plan->destination, &plan->destination_info,
        plan->kind == cudaMemcpyHostToHost ||
            plan->kind == cudaMemcpyDeviceToHost, runtime_initialized);
    if (status != cudaSuccess)
        return status;
    status = validate_rect_endpoint(
        &plan->source, &plan->source_info,
        false, runtime_initialized);
    if (status != cudaSuccess)
        return status;

    if (plan->kind == cudaMemcpyHostToHost ||
        plan->kind == cudaMemcpyDeviceToDevice) {
        if (rectangles_overlap(&plan->destination, &plan->source))
            return cudaErrorInvalidValue;
    }

    plan->contiguous = height == 1 ||
                       (destination_pitch == width && source_pitch == width);
    return cudaSuccess;
}

static CUresult copy_row(void *destination,
                         const void *source,
                         size_t bytes,
                         cudaMemcpyKind kind,
                         bool async,
                         cudaStream_t stream)
{
    CUdeviceptr destination_device = (CUdeviceptr)(uintptr_t)destination;
    CUdeviceptr source_device = (CUdeviceptr)(uintptr_t)source;
    if (!async) {
        switch (kind) {
        case cudaMemcpyHostToHost:
            memmove(destination, source, bytes);
            return CUDA_SUCCESS;
        case cudaMemcpyHostToDevice:
            return stream == cudaStreamPerThread
                ? cuMemcpyHtoD_v2_ptds(destination_device, source, bytes)
                : cuMemcpyHtoD_v2(destination_device, source, bytes);
        case cudaMemcpyDeviceToHost:
            return stream == cudaStreamPerThread
                ? cuMemcpyDtoH_v2_ptds(destination, source_device, bytes)
                : cuMemcpyDtoH_v2(destination, source_device, bytes);
        case cudaMemcpyDeviceToDevice:
            return stream == cudaStreamPerThread
                ? cuMemcpyDtoD_v2_ptds(destination_device, source_device, bytes)
                : cuMemcpyDtoD_v2(destination_device, source_device, bytes);
        default:
            return CUDA_ERROR_INVALID_VALUE;
        }
    }

    switch (kind) {
    case cudaMemcpyHostToHost:
        return CUDA_SUCCESS;
    case cudaMemcpyHostToDevice:
        return cuMemcpyHtoDAsync_v2(destination_device, source, bytes, stream);
    case cudaMemcpyDeviceToHost:
        return cuMemcpyDtoHAsync_v2(destination, source_device, bytes, stream);
    case cudaMemcpyDeviceToDevice:
        return cuMemcpyDtoDAsync_v2(destination_device, source_device,
                                    bytes, stream);
    default:
        return CUDA_ERROR_INVALID_VALUE;
    }
}

static cudaError_t execute_plan(const Runtime2DPlan *plan,
                                bool async,
                                cudaStream_t stream)
{
    if (async && plan->kind == cudaMemcpyHostToHost) {
        CUresult result = cuStreamSynchronize(stream);
        if (result != CUDA_SUCCESS)
            return nvkCudaRuntimeFromDriver(result);
        async = false;
    }

    if (plan->contiguous) {
        size_t bytes = plan->destination.span;
        CUresult result = copy_row(
            (void *)plan->destination.address,
            (const void *)plan->source.address,
            bytes, plan->kind, async, stream);
        return nvkCudaRuntimeFromDriver(result);
    }

    for (size_t row = 0; row < plan->destination.height; ++row) {
        uintptr_t destination = plan->destination.address +
                               row * plan->destination.pitch;
        uintptr_t source = plan->source.address + row * plan->source.pitch;
        CUresult result = copy_row((void *)destination, (const void *)source,
                                   plan->destination.width, plan->kind,
                                   async, stream);
        if (result != CUDA_SUCCESS)
            return nvkCudaRuntimeFromDriver(result);
    }
    return cudaSuccess;
}

static bool runtime_was_initialized_for_host_copy(void)
{
    CUcontext current = NULL;
    CUresult result = cuCtxGetCurrent(&current);
    if (result == CUDA_ERROR_NOT_INITIALIZED)
        return false;
    return true;
}

static cudaError_t memcpy2d_sync(void *destination,
                                 size_t destination_pitch,
                                 const void *source,
                                 size_t source_pitch,
                                 size_t width,
                                 size_t height,
                                 cudaMemcpyKind kind,
                                 cudaStream_t stream)
{
    if (kind < cudaMemcpyHostToHost || kind > cudaMemcpyDefault)
        return return_error(cudaErrorInvalidMemcpyDirection);
    if (width == 0 || height == 0)
        return cudaSuccess;

    bool initialized = true;
    if (kind == cudaMemcpyHostToHost)
        initialized = runtime_was_initialized_for_host_copy();

    Runtime2DPlan plan = { .kind = kind };
    cudaError_t status = prepare_plan(
        &plan, destination, destination_pitch, source, source_pitch,
        width, height, kind, false, stream, initialized);
    if (status != cudaSuccess)
        return return_error(status);

    if (initialized && plan.kind == cudaMemcpyHostToHost) {
        CUresult result = cuStreamSynchronize(stream);
        if (result != CUDA_SUCCESS)
            return driver_error(result);
    }

    status = execute_plan(&plan, false, stream);
    return return_error(status);
}

cudaError_t CUDARTAPI cudaMemcpy2D(void *destination,
                                   size_t destination_pitch,
                                   const void *source,
                                   size_t source_pitch,
                                   size_t width,
                                   size_t height,
                                   cudaMemcpyKind kind)
{
    return memcpy2d_sync(destination, destination_pitch, source, source_pitch,
                         width, height, kind, cudaStreamLegacy);
}

cudaError_t CUDARTAPI cudaMemcpy2D_ptds(void *destination,
                                        size_t destination_pitch,
                                        const void *source,
                                        size_t source_pitch,
                                        size_t width,
                                        size_t height,
                                        cudaMemcpyKind kind)
{
    return memcpy2d_sync(destination, destination_pitch, source, source_pitch,
                         width, height, kind, cudaStreamPerThread);
}

cudaError_t CUDARTAPI cudaMemcpy2DAsync(void *destination,
                                        size_t destination_pitch,
                                        const void *source,
                                        size_t source_pitch,
                                        size_t width,
                                        size_t height,
                                        cudaMemcpyKind kind,
                                        cudaStream_t stream)
{
    if (kind < cudaMemcpyHostToHost || kind > cudaMemcpyDefault)
        return return_error(cudaErrorInvalidMemcpyDirection);
    if (width == 0 || height == 0)
        return cudaSuccess;

    Runtime2DPlan plan = { .kind = kind };
    cudaError_t status = prepare_plan(
        &plan, destination, destination_pitch, source, source_pitch,
        width, height, kind, true, stream, true);
    if (status != cudaSuccess)
        return return_error(status);

    status = execute_plan(&plan, true, stream);
    return return_error(status);
}

cudaError_t CUDARTAPI cudaMemcpy2DAsync_ptsz(void *destination,
                                             size_t destination_pitch,
                                             const void *source,
                                             size_t source_pitch,
                                             size_t width,
                                             size_t height,
                                             cudaMemcpyKind kind,
                                             cudaStream_t stream)
{
    return cudaMemcpy2DAsync(destination, destination_pitch, source,
                             source_pitch, width, height, kind,
                             stream ? stream : cudaStreamPerThread);
}

static cudaError_t memset_pitched(void *pointer, int value, size_t width,
                                   size_t height, size_t depth, size_t pitch,
                                   size_t slice_pitch, cudaStream_t stream,
                                   bool synchronous)
{
    if (!width || !height || !depth)
        return cudaSuccess;
    cudaError_t result = cuda_runtime_ensure_context();
    if (result != cudaSuccess)
        return return_error(result);

    return driver_error(nvkCuMemsetPitched((CUdeviceptr)(uintptr_t)pointer,
                                          (unsigned char)value, width, height,
                                          depth, pitch, slice_pitch, stream,
                                          synchronous));
}

cudaError_t CUDARTAPI cudaMemset2D(void *pointer, size_t pitch, int value,
                                   size_t width, size_t height)
{
    return memset_pitched(pointer, value, width, height, 1, pitch, 0,
                          cudaStreamLegacy, true);
}

cudaError_t CUDARTAPI cudaMemset2D_ptds(void *pointer, size_t pitch, int value,
                                        size_t width, size_t height)
{
    return memset_pitched(pointer, value, width, height, 1, pitch, 0,
                          cudaStreamPerThread, true);
}

cudaError_t CUDARTAPI cudaMemset2DAsync(void *pointer, size_t pitch, int value,
                                        size_t width, size_t height,
                                        cudaStream_t stream)
{
    return memset_pitched(pointer, value, width, height, 1, pitch, 0, stream,
                          false);
}

cudaError_t CUDARTAPI cudaMemset2DAsync_ptsz(void *pointer, size_t pitch,
                                             int value, size_t width, size_t height,
                                             cudaStream_t stream)
{
    return cudaMemset2DAsync(pointer, pitch, value, width, height,
                             stream ? stream : cudaStreamPerThread);
}

static cudaError_t memset3d(struct cudaPitchedPtr pitched, int value,
                             struct cudaExtent extent, cudaStream_t stream,
                             bool synchronous)
{
    if (!extent.width || !extent.height || !extent.depth)
        return cudaSuccess;
    size_t slice_pitch = 0;
    if (extent.depth > 1) {
        if (!pitched.pitch || pitched.ysize < extent.height ||
            pitched.ysize > SIZE_MAX / pitched.pitch)
            return return_error(cudaErrorInvalidValue);
        slice_pitch = pitched.pitch * pitched.ysize;
    }
    return memset_pitched(pitched.ptr, value, extent.width, extent.height,
                          extent.depth, pitched.pitch, slice_pitch, stream,
                          synchronous);
}

cudaError_t CUDARTAPI cudaMemset3D(struct cudaPitchedPtr pitched, int value,
                                   struct cudaExtent extent)
{
    return memset3d(pitched, value, extent, cudaStreamLegacy, true);
}

cudaError_t CUDARTAPI cudaMemset3D_ptds(struct cudaPitchedPtr pitched, int value,
                                        struct cudaExtent extent)
{
    return memset3d(pitched, value, extent, cudaStreamPerThread, true);
}

cudaError_t CUDARTAPI cudaMemset3DAsync(struct cudaPitchedPtr pitched, int value,
                                        struct cudaExtent extent,
                                        cudaStream_t stream)
{
    return memset3d(pitched, value, extent, stream, false);
}

cudaError_t CUDARTAPI cudaMemset3DAsync_ptsz(struct cudaPitchedPtr pitched,
                                             int value, struct cudaExtent extent,
                                             cudaStream_t stream)
{
    return cudaMemset3DAsync(pitched, value, extent,
                             stream ? stream : cudaStreamPerThread);
}

typedef struct Runtime3DPlan {
    uintptr_t destination;
    uintptr_t source;
    size_t destination_plane_stride;
    size_t source_plane_stride;
    bool runtime_initialized;
    cudaMemcpyKind resolved_kind;
} Runtime3DPlan;

static bool add_size_checked(size_t left, size_t right, size_t *result)
{
    if (right > SIZE_MAX - left)
        return false;
    *result = left + right;
    return true;
}

static cudaError_t validate_pitched_3d_region(
    const struct cudaPitchedPtr *pitched, const struct cudaPos *position,
    const struct cudaExtent *extent, uintptr_t *first_row,
    size_t *plane_stride)
{
    if (!pitched || !position || !extent || !first_row || !plane_stride ||
        !pitched->ptr)
        return cudaErrorInvalidValue;
    if (pitched->pitch < pitched->xsize)
        return cudaErrorInvalidPitchValue;
    if (position->x > pitched->xsize ||
        extent->width > pitched->xsize - position->x ||
        position->y > pitched->ysize ||
        extent->height > pitched->ysize - position->y)
        return cudaErrorInvalidValue;
    if (pitched->pitch == 0 || pitched->ysize == 0 ||
        pitched->pitch > SIZE_MAX / pitched->ysize)
        return cudaErrorInvalidPitchValue;

    size_t row_offset = position->y * pitched->pitch;
    size_t first_offset = 0;
    if (!add_size_checked(position->x, row_offset, &first_offset))
        return cudaErrorInvalidValue;
    size_t stride = pitched->pitch * pitched->ysize;
    if (position->z > SIZE_MAX / stride)
        return cudaErrorInvalidValue;
    size_t first_slice_offset = position->z * stride;
    if (!add_size_checked(first_offset, first_slice_offset, &first_offset))
        return cudaErrorInvalidValue;

    size_t last_z = 0;
    if (!add_size_checked(position->z, extent->depth - 1, &last_z) ||
        last_z > SIZE_MAX / stride)
        return cudaErrorInvalidValue;
    size_t last_slice_offset = last_z * stride;
    size_t last_row_offset = 0;
    if (extent->height - 1 > SIZE_MAX / pitched->pitch)
        return cudaErrorInvalidValue;
    last_row_offset = (extent->height - 1) * pitched->pitch;
    size_t last_byte_offset = last_slice_offset;
    if (!add_size_checked(last_byte_offset, row_offset, &last_byte_offset) ||
        !add_size_checked(last_byte_offset, last_row_offset,
                          &last_byte_offset) ||
        !add_size_checked(last_byte_offset, position->x, &last_byte_offset) ||
        !add_size_checked(last_byte_offset, extent->width, &last_byte_offset))
        return cudaErrorInvalidValue;

    uintptr_t base = (uintptr_t)pitched->ptr;
    if (first_offset > UINTPTR_MAX - base ||
        last_byte_offset > UINTPTR_MAX - base)
        return cudaErrorInvalidValue;
    *first_row = base + first_offset;
    *plane_stride = stride;
    return cudaSuccess;
}

static bool pitched_3d_regions_overlap(const Runtime3DPlan *plan,
                                      const struct cudaMemcpy3DParms *p)
{
    size_t destination_z = 0;
    size_t destination_y = 0;
    size_t source_z = 0;
    size_t source_y = 0;
    size_t destination_row_offset = 0;
    size_t source_row_offset = 0;

    while (destination_z < p->extent.depth && source_z < p->extent.depth) {
        uintptr_t destination_row = plan->destination +
            destination_z * plan->destination_plane_stride +
            destination_row_offset;
        uintptr_t source_row = plan->source +
            source_z * plan->source_plane_stride + source_row_offset;
        uintptr_t destination_end = destination_row + p->extent.width;
        uintptr_t source_end = source_row + p->extent.width;
        if (destination_row < source_end && source_row < destination_end)
            return true;

        if (destination_end <= source_row) {
            if (++destination_y == p->extent.height) {
                destination_y = 0;
                ++destination_z;
                destination_row_offset = 0;
            } else {
                destination_row_offset += p->dstPtr.pitch;
            }
        } else {
            if (++source_y == p->extent.height) {
                source_y = 0;
                ++source_z;
                source_row_offset = 0;
            } else {
                source_row_offset += p->srcPtr.pitch;
            }
        }
    }
    return false;
}

static cudaError_t prepare_3d_plan(const struct cudaMemcpy3DParms *p,
                                   bool async,
                                   cudaStream_t stream,
                                   Runtime3DPlan *plan)
{
    if (!p || !plan)
        return cudaErrorInvalidValue;
    if (p->kind < cudaMemcpyHostToHost || p->kind > cudaMemcpyDefault)
        return cudaErrorInvalidMemcpyDirection;
    if (p->extent.width == 0 || p->extent.height == 0 ||
        p->extent.depth == 0)
        return cudaSuccess;

    bool source_is_array = p->srcArray != NULL;
    bool source_is_pointer = p->srcPtr.ptr != NULL;
    bool destination_is_array = p->dstArray != NULL;
    bool destination_is_pointer = p->dstPtr.ptr != NULL;
    if (source_is_array == source_is_pointer ||
        destination_is_array == destination_is_pointer)
        return cudaErrorInvalidValue;
    /* Array endpoints are intentionally outside this linear-memory path. */
    if (source_is_array || destination_is_array)
        return cudaErrorNotSupported;

    cudaError_t status = validate_pitched_3d_region(
        &p->srcPtr, &p->srcPos, &p->extent,
        &plan->source, &plan->source_plane_stride);
    if (status != cudaSuccess)
        return status;
    status = validate_pitched_3d_region(
        &p->dstPtr, &p->dstPos, &p->extent,
        &plan->destination, &plan->destination_plane_stride);
    if (status != cudaSuccess)
        return status;

    plan->runtime_initialized = async || p->kind != cudaMemcpyHostToHost ||
        runtime_was_initialized_for_host_copy();

    for (size_t z = 0; z < p->extent.depth; ++z) {
        Runtime2DPlan slice = { .kind = p->kind };
        uintptr_t destination = plan->destination +
            z * plan->destination_plane_stride;
        uintptr_t source = plan->source + z * plan->source_plane_stride;
        status = prepare_plan(
            &slice, (void *)destination, p->dstPtr.pitch,
            (const void *)source, p->srcPtr.pitch,
            p->extent.width, p->extent.height, p->kind, async, stream,
            plan->runtime_initialized);
        if (status != cudaSuccess)
            return status;
        if (z == 0)
            plan->resolved_kind = slice.kind;
        else if (plan->resolved_kind != slice.kind)
            return cudaErrorInvalidValue;
    }

    if ((plan->resolved_kind == cudaMemcpyHostToHost ||
         plan->resolved_kind == cudaMemcpyDeviceToDevice) &&
        pitched_3d_regions_overlap(plan, p))
        return cudaErrorInvalidValue;

    return cudaSuccess;
}

static cudaError_t memcpy3d(const struct cudaMemcpy3DParms *p,
                            bool async,
                            cudaStream_t stream)
{
    Runtime3DPlan plan = { .destination = 0 };
    cudaError_t status = prepare_3d_plan(p, async, stream, &plan);
    if (status != cudaSuccess)
        return return_error(status);
    if (p->extent.width == 0 || p->extent.height == 0 ||
        p->extent.depth == 0)
        return cudaSuccess;

    for (size_t z = 0; z < p->extent.depth; ++z) {
        Runtime2DPlan slice = { .kind = p->kind };
        uintptr_t destination = plan.destination +
            z * plan.destination_plane_stride;
        uintptr_t source = plan.source + z * plan.source_plane_stride;
        status = prepare_plan(
            &slice, (void *)destination, p->dstPtr.pitch,
            (const void *)source, p->srcPtr.pitch,
            p->extent.width, p->extent.height, p->kind, async, stream,
            plan.runtime_initialized);
        if (status != cudaSuccess)
            return return_error(status);
        status = execute_plan(&slice, async, stream);
        if (status != cudaSuccess)
            return return_error(status);
    }
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemcpy3D(const struct cudaMemcpy3DParms *p)
{
    if (!p)
        return return_error(cudaErrorInvalidValue);
    return memcpy3d(p, false, cudaStreamLegacy);
}

cudaError_t CUDARTAPI cudaMemcpy3D_ptds(const struct cudaMemcpy3DParms *p)
{
    if (!p)
        return return_error(cudaErrorInvalidValue);
    return memcpy3d(p, false, cudaStreamPerThread);
}

cudaError_t CUDARTAPI cudaMemcpy3DAsync(const struct cudaMemcpy3DParms *p,
                                        cudaStream_t stream)
{
    if (!p)
        return return_error(cudaErrorInvalidValue);
    return memcpy3d(p, true, stream ? stream : cudaStreamLegacy);
}

cudaError_t CUDARTAPI cudaMemcpy3DAsync_ptsz(
    const struct cudaMemcpy3DParms *p, cudaStream_t stream)
{
    if (!p)
        return return_error(cudaErrorInvalidValue);
    return memcpy3d(p, true, stream ? stream : cudaStreamPerThread);
}
