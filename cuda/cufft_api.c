#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "include/cufft.h"
#include "include/cufftXt.h"
#include "cufft_rank3_internal.h"
#include "cufft_estimate_internal.h"
#include "kernels/cufft/fft_embedded_abi.h"

#include <dlfcn.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CUFFT_KERNEL_ENV "NVK_CUFFT_CUBIN"
#define CUFFT_BLOCK_SIZE 128u
#define CUFFT_MAX_FALLBACK_LENGTH 512u

/* Public wrappers serialize all plan/context registry access. Rename the
 * implementation entrypoints before their definitions so internal API
 * composition (PlanMany cleanup and Xt forwarding) calls the implementation
 * directly while retaining the outer wrapper's lock. */
#define cufftPlan1d nvk_cufft_plan1d_impl
#define cufftPlan2d nvk_cufft_plan2d_impl
#define cufftPlan3d nvk_cufft_plan3d_impl
#define cufftCreate nvk_cufft_create_impl
#define cufftPlanMany nvk_cufft_plan_many_impl
#define cufftMakePlanMany nvk_cufft_make_plan_many_impl
#define cufftMakePlanMany64 nvk_cufft_make_plan_many64_impl
#define cufftGetSizeMany nvk_cufft_get_size_many_impl
#define cufftGetSizeMany64 nvk_cufft_get_size_many64_impl
#define cufftSetAutoAllocation nvk_cufft_set_auto_allocation_impl
#define cufftGetSize nvk_cufft_get_size_impl
#define cufftSetWorkArea nvk_cufft_set_work_area_impl
#define cufftSetStream nvk_cufft_set_stream_impl
#define cufftDestroy nvk_cufft_destroy_impl
#define cufftExecC2C nvk_cufft_exec_c2c_impl
#define cufftExecR2C nvk_cufft_exec_r2c_impl
#define cufftExecC2R nvk_cufft_exec_c2r_impl
#define cufftExecZ2Z nvk_cufft_exec_z2z_impl
#define cufftExecD2Z nvk_cufft_exec_d2z_impl
#define cufftExecZ2D nvk_cufft_exec_z2d_impl
#define cufftXtMakePlanMany nvk_cufft_xt_make_plan_many_impl
#define cufftXtExec nvk_cufft_xt_exec_impl

cufftResult CUFFTAPI nvk_cufft_plan1d_impl(cufftHandle *, int, cufftType, int);
cufftResult CUFFTAPI nvk_cufft_plan2d_impl(cufftHandle *, int, int, cufftType);
cufftResult CUFFTAPI nvk_cufft_plan3d_impl(
    cufftHandle *, int, int, int, cufftType);
cufftResult CUFFTAPI nvk_cufft_create_impl(cufftHandle *);
cufftResult CUFFTAPI nvk_cufft_plan_many_impl(
    cufftHandle *, int, int *, int *, int, int, int *, int, int,
    cufftType, int);
cufftResult CUFFTAPI nvk_cufft_make_plan_many_impl(
    cufftHandle, int, int *, int *, int, int, int *, int, int,
    cufftType, int, size_t *);
cufftResult CUFFTAPI nvk_cufft_make_plan_many64_impl(
    cufftHandle, int, long long int *, long long int *, long long int,
    long long int, long long int *, long long int, long long int,
    cufftType, long long int, size_t *);
cufftResult CUFFTAPI nvk_cufft_get_size_many_impl(
    cufftHandle, int, int *, int *, int, int, int *, int, int,
    cufftType, int, size_t *);
cufftResult CUFFTAPI nvk_cufft_get_size_many64_impl(
    cufftHandle, int, long long int *, long long int *, long long int,
    long long int, long long int *, long long int, long long int,
    cufftType, long long int, size_t *);
cufftResult CUFFTAPI nvk_cufft_set_auto_allocation_impl(cufftHandle, int);
cufftResult CUFFTAPI nvk_cufft_get_size_impl(cufftHandle, size_t *);
cufftResult CUFFTAPI nvk_cufft_set_work_area_impl(cufftHandle, void *);
cufftResult CUFFTAPI nvk_cufft_set_stream_impl(cufftHandle, cudaStream_t);
cufftResult CUFFTAPI nvk_cufft_destroy_impl(cufftHandle);
cufftResult CUFFTAPI nvk_cufft_exec_c2c_impl(
    cufftHandle, cufftComplex *, cufftComplex *, int);
cufftResult CUFFTAPI nvk_cufft_exec_r2c_impl(
    cufftHandle, cufftReal *, cufftComplex *);
cufftResult CUFFTAPI nvk_cufft_exec_c2r_impl(
    cufftHandle, cufftComplex *, cufftReal *);
cufftResult CUFFTAPI nvk_cufft_exec_z2z_impl(
    cufftHandle, cufftDoubleComplex *, cufftDoubleComplex *, int);
cufftResult CUFFTAPI nvk_cufft_exec_d2z_impl(
    cufftHandle, cufftDoubleReal *, cufftDoubleComplex *);
cufftResult CUFFTAPI nvk_cufft_exec_z2d_impl(
    cufftHandle, cufftDoubleComplex *, cufftDoubleReal *);
cufftResult CUFFTAPI nvk_cufft_xt_make_plan_many_impl(
    cufftHandle, int, long long int *, long long int *, long long int,
    long long int, cudaDataType, long long int *, long long int,
    long long int, cudaDataType, long long int, size_t *, cudaDataType);
cufftResult CUFFTAPI nvk_cufft_xt_exec_impl(
    cufftHandle, void *, void *, int);

struct nvk_cufft_plan {
    cufftHandle id;
    bool configured;
    bool auto_allocate;
    bool owns_scratch;
    bool external_work_area;
    int rank;
    int length;
    int batch;
    int dimensions[3];
    cufftType type;
    bool double_precision;
    bool advanced_layout;
    bool rank2_explicit_layout;
    bool embedded_complex;
    enum nvk_cufft_rank3_layout rank3_layout;
    struct nvk_cufft_embedded_layout embedded_input;
    struct nvk_cufft_embedded_layout embedded_output;
    int input_stride;
    int output_stride;
    int input_distance;
    int output_distance;
    size_t input_span_bytes;
    size_t output_span_bytes;
    CUcontext context;
    unsigned long long context_id;
    cudaStream_t stream;
    CUmodule module;
    CUfunction bit_reverse;
    CUfunction radix2_stage;
    CUfunction dft_fallback;
    CUfunction expand_real;
    CUfunction pack_hermitian;
    CUfunction expand_hermitian;
    CUfunction expand_hermitian3d;
    CUfunction extract_real;
    CUfunction bit_reverse_z;
    CUfunction radix2_stage_z;
    CUfunction dft_fallback_z;
    CUfunction expand_real_z;
    CUfunction pack_hermitian_z;
    CUfunction expand_hermitian_z;
    CUfunction extract_real_z;
    CUfunction transpose;
    CUfunction transpose_z;
    CUfunction permute3d;
    CUfunction copy_embedded;
    CUdeviceptr roots_third;
    CUdeviceptr roots;
    CUdeviceptr roots_aux;
    CUdeviceptr scratch[3];
    CUdeviceptr real_scratch;
    CUdeviceptr retired_scratch[3];
    CUdeviceptr retired_real_scratch;
    CUdeviceptr work_area;
    size_t complex_bytes;
    size_t real_bytes;
    size_t complex_element_bytes;
    size_t real_element_bytes;
    size_t work_area_size;
    struct nvk_cufft_plan *next;
};

static CUcontext g_context;
static unsigned long long g_context_id;
static uint32_t g_max_kernel_elements;
static cufftHandle g_next_handle = 1;
static struct nvk_cufft_plan *g_plans;
static pthread_mutex_t g_cufft_api_mutex = PTHREAD_MUTEX_INITIALIZER;

/* Primary and explicit contexts can both remain live. Keep plans bound to
 * either one; discard only host records whose owning context no longer exists.
 * Context destruction already released every module and device allocation, so
 * stale GPU handles must not be passed back to the Driver. */
static void discard_destroyed_context_plans(void)
{
    struct nvk_cufft_plan **link = &g_plans;
    while (*link) {
        struct nvk_cufft_plan *plan = *link;
        unsigned long long context_id = 0;
        CUresult result = cuCtxGetId(plan->context, &context_id);
        if (result == CUDA_SUCCESS && context_id == plan->context_id) {
            link = &plan->next;
            continue;
        }
        if (result != CUDA_ERROR_INVALID_CONTEXT) {
            link = &plan->next;
            continue;
        }
        *link = plan->next;
        free(plan);
    }
}

static cufftResult map_driver_error(CUresult result)
{
    switch (result) {
    case CUDA_SUCCESS:
        return CUFFT_SUCCESS;
    case CUDA_ERROR_OUT_OF_MEMORY:
        return CUFFT_ALLOC_FAILED;
    case CUDA_ERROR_FILE_NOT_FOUND:
    case CUDA_ERROR_INVALID_IMAGE:
    case CUDA_ERROR_INVALID_PTX:
    case CUDA_ERROR_JIT_COMPILER_NOT_FOUND:
    case CUDA_ERROR_NOT_SUPPORTED:
        return CUFFT_NOT_SUPPORTED;
    case CUDA_ERROR_INVALID_VALUE:
    case CUDA_ERROR_INVALID_HANDLE:
    case CUDA_ERROR_INVALID_CONTEXT:
    case CUDA_ERROR_INVALID_DEVICE:
        return CUFFT_INVALID_VALUE;
    case CUDA_ERROR_NOT_INITIALIZED:
    case CUDA_ERROR_DEINITIALIZED:
        return CUFFT_SETUP_FAILED;
    default:
        return CUFFT_EXEC_FAILED;
    }
}

static cufftResult map_runtime_error(cudaError_t error)
{
    switch (error) {
    case cudaSuccess:
        return CUFFT_SUCCESS;
    case cudaErrorMemoryAllocation:
        return CUFFT_ALLOC_FAILED;
    case cudaErrorNotSupported:
        return CUFFT_NOT_SUPPORTED;
    case cudaErrorInvalidValue:
    case cudaErrorInvalidDevicePointer:
    case cudaErrorInvalidMemcpyDirection:
    case cudaErrorInvalidResourceHandle:
        return CUFFT_INVALID_VALUE;
    default:
        return CUFFT_SETUP_FAILED;
    }
}

static cufftResult query_kernel_element_limit(int device,
                                              uint32_t *limit_out)
{
    CUdevice driver_device = 0;
    CUresult result = cuDeviceGet(&driver_device, device);
    if (result != CUDA_SUCCESS)
        return map_driver_error(result);
    int max_grid_x = 0;
    result = cuDeviceGetAttribute(&max_grid_x,
                                  CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
                                  driver_device);
    if (result != CUDA_SUCCESS)
        return map_driver_error(result);
    if (max_grid_x <= 0)
        return CUFFT_SETUP_FAILED;
    uint64_t max_elements = (uint64_t)(unsigned int)max_grid_x *
                            CUFFT_BLOCK_SIZE;
    if (max_elements > UINT32_MAX)
        max_elements = UINT32_MAX;
    *limit_out = (uint32_t)max_elements;
    return CUFFT_SUCCESS;
}

/* Resolve the calling thread's current context on every entrypoint. The
 * public wrappers hold g_cufft_api_mutex while this cache and the shared plan
 * registry are inspected or updated; plans remain bound to their context. */
static cufftResult require_owner(void)
{
    int device = 0;
    cudaError_t cuda_error = cudaGetDevice(&device);
    if (cuda_error != cudaSuccess)
        return map_runtime_error(cuda_error);
    CUcontext current_context = NULL;
    CUresult result = cuCtxGetCurrent(&current_context);
    if (result != CUDA_SUCCESS || !current_context)
        return result != CUDA_SUCCESS ? map_driver_error(result)
                                      : CUFFT_SETUP_FAILED;
    unsigned long long current_context_id = 0;
    result = cuCtxGetId(current_context, &current_context_id);
    if (result != CUDA_SUCCESS)
        return map_driver_error(result);

    if (current_context != g_context || current_context_id != g_context_id) {
        uint32_t element_limit = 0;
        cufftResult status = query_kernel_element_limit(device, &element_limit);
        if (status != CUFFT_SUCCESS)
            return status;
        g_context = current_context;
        g_context_id = current_context_id;
        g_max_kernel_elements = element_limit;
    }
    discard_destroyed_context_plans();
    return CUFFT_SUCCESS;
}

static bool valid_length(int length)
{
    return nvk_cufft_valid_length(length);
}

static cufftResult checked_transform_geometry(int length, int batch,
                                               bool double_precision,
                                               uint32_t *elements_out,
                                               size_t *complex_bytes_out,
                                               size_t *real_bytes_out)
{
    return nvk_cufft_checked_transform_geometry(
        length, batch, double_precision, elements_out, complex_bytes_out,
        real_bytes_out);
}

static struct nvk_cufft_plan *find_plan(cufftHandle id)
{
    for (struct nvk_cufft_plan *plan = g_plans; plan; plan = plan->next) {
        if (plan->id == id)
            return plan;
    }
    return NULL;
}

static cufftResult validate_plan(cufftHandle id, struct nvk_cufft_plan **out)
{
    cufftResult status = require_owner();
    if (status != CUFFT_SUCCESS)
        return status;
    struct nvk_cufft_plan *plan = find_plan(id);
    if (!plan || !plan->configured)
        return CUFFT_INVALID_PLAN;
    if (plan->context != g_context || plan->context_id != g_context_id)
        return CUFFT_INVALID_PLAN;
    *out = plan;
    return CUFFT_SUCCESS;
}

static cufftResult validate_plan_record(cufftHandle id,
                                        struct nvk_cufft_plan **out)
{
    cufftResult status = require_owner();
    if (status != CUFFT_SUCCESS)
        return status;
    struct nvk_cufft_plan *plan = find_plan(id);
    if (!plan)
        return CUFFT_INVALID_PLAN;
    if (plan->context != g_context || plan->context_id != g_context_id)
        return CUFFT_INVALID_PLAN;
    *out = plan;
    return CUFFT_SUCCESS;
}

static bool layout_span_elements(int batch, int distance, int count,
                                 int stride, uint64_t *span_out)
{
    if (batch <= 0 || distance <= 0 || count <= 0 || stride <= 0)
        return false;
    uint64_t row_span = (uint64_t)(unsigned int)(count - 1) *
                        (uint64_t)(unsigned int)stride + 1u;
    if (batch > 1 && (uint64_t)(unsigned int)distance < row_span)
        return false;
    uint64_t last_batch = (uint64_t)(unsigned int)(batch - 1) *
                          (uint64_t)(unsigned int)distance;
    if (last_batch > UINT64_MAX - row_span)
        return false;
    *span_out = last_batch + row_span;
    return true;
}

static cufftResult configure_plan_layout(struct nvk_cufft_plan *plan,
                                         int *inembed, int istride, int idist,
                                         int *onembed, int ostride, int odist)
{
    const bool real_forward = plan->type == CUFFT_R2C || plan->type == CUFFT_D2Z;
    const bool real_inverse = plan->type == CUFFT_C2R || plan->type == CUFFT_Z2D;
    const int input_count = real_inverse ? plan->length / 2 + 1 : plan->length;
    const int output_count = real_forward ? plan->length / 2 + 1 : plan->length;
    const int input_default_distance = input_count;
    const int output_default_distance = output_count;
    /* NVIDIA cuFFT ignores all advanced layout arguments if either embed is
     * NULL; in that case both arrays use the contiguous default layout. */
    const bool use_advanced_layout = inembed && onembed;

    plan->input_stride = use_advanced_layout ? istride : 1;
    plan->input_distance = use_advanced_layout ? idist : input_default_distance;
    plan->output_stride = use_advanced_layout ? ostride : 1;
    plan->output_distance = use_advanced_layout ? odist : output_default_distance;
    plan->advanced_layout = plan->input_stride != 1 ||
        plan->input_distance != input_default_distance ||
        plan->output_stride != 1 ||
        plan->output_distance != output_default_distance;

    if (use_advanced_layout && inembed[0] < input_count)
        return CUFFT_INVALID_SIZE;
    if (use_advanced_layout && onembed[0] < output_count)
        return CUFFT_INVALID_SIZE;
    uint64_t input_elements = 0, output_elements = 0;
    if (!layout_span_elements(plan->batch, plan->input_distance, input_count,
                              plan->input_stride, &input_elements) ||
        !layout_span_elements(plan->batch, plan->output_distance, output_count,
                              plan->output_stride, &output_elements))
        return CUFFT_INVALID_SIZE;
    const size_t input_element_bytes = real_forward || real_inverse
        ? (real_inverse ? plan->complex_element_bytes : plan->real_element_bytes)
        : plan->complex_element_bytes;
    const size_t output_element_bytes = real_forward || real_inverse
        ? (real_forward ? plan->complex_element_bytes : plan->real_element_bytes)
        : plan->complex_element_bytes;
    if (input_elements > SIZE_MAX / input_element_bytes ||
        output_elements > SIZE_MAX / output_element_bytes)
        return CUFFT_INVALID_SIZE;

    if (real_forward || real_inverse) {
        plan->input_span_bytes = (size_t)input_elements *
            (real_inverse ? plan->complex_element_bytes : plan->real_element_bytes);
        plan->output_span_bytes = (size_t)output_elements *
            (real_forward ? plan->complex_element_bytes : plan->real_element_bytes);
    } else {
        plan->input_span_bytes = (size_t)input_elements * plan->complex_element_bytes;
        plan->output_span_bytes = (size_t)output_elements * plan->complex_element_bytes;
    }
    return CUFFT_SUCCESS;
}

static cufftResult check_device_span(const void *pointer, size_t bytes)
{
    if (!pointer || bytes == 0)
        return CUFFT_INVALID_VALUE;
    CUdeviceptr base = 0;
    size_t allocation_size = 0;
    CUdeviceptr address = (CUdeviceptr)(uintptr_t)pointer;
    CUresult result = cuMemGetAddressRange_v2(&base, &allocation_size, address);
    if (result != CUDA_SUCCESS)
        return map_driver_error(result);
    if (address < base)
        return CUFFT_INVALID_VALUE;
    uint64_t offset = address - base;
    if (offset > allocation_size || bytes > allocation_size - (size_t)offset)
        return CUFFT_INVALID_VALUE;
    return CUFFT_SUCCESS;
}

static bool ranges_overlap(const void *left, size_t left_bytes,
                           const void *right, size_t right_bytes)
{
    uintptr_t left_begin = (uintptr_t)left;
    uintptr_t right_begin = (uintptr_t)right;
    if (left_bytes > UINTPTR_MAX - left_begin ||
        right_bytes > UINTPTR_MAX - right_begin)
        return true;
    uintptr_t left_end = left_begin + left_bytes;
    uintptr_t right_end = right_begin + right_bytes;
    return left_begin < right_end && right_begin < left_end;
}

static bool real_transform_type(cufftType type)
{
    return type == CUFFT_R2C || type == CUFFT_C2R ||
           type == CUFFT_D2Z || type == CUFFT_Z2D;
}

static cufftResult calculate_work_area_size(struct nvk_cufft_plan *plan)
{
    int dimensions[3] = {plan->length, 0, 0};
    if (plan->rank >= 2) {
        dimensions[0] = plan->dimensions[0];
        dimensions[1] = plan->dimensions[1];
    }
    if (plan->rank == 3)
        dimensions[2] = plan->dimensions[2];
    return nvk_cufft_work_area_size(
        plan->rank, dimensions, plan->type, plan->complex_bytes,
        plan->real_bytes, &plan->work_area_size);
}

static void free_owned_scratch(struct nvk_cufft_plan *plan)
{
    if (!plan->owns_scratch)
        return;
    for (size_t index = 0; index < 3; ++index) {
        if (plan->scratch[index])
            (void)cuMemFree_v2(plan->scratch[index]);
        plan->scratch[index] = 0;
    }
    if (plan->real_scratch)
        (void)cuMemFree_v2(plan->real_scratch);
    plan->real_scratch = 0;
    plan->owns_scratch = false;
}

static void retire_owned_scratch(struct nvk_cufft_plan *plan)
{
    if (!plan->owns_scratch)
        return;
    for (size_t index = 0; index < 3; ++index) {
        plan->retired_scratch[index] = plan->scratch[index];
        plan->scratch[index] = 0;
    }
    plan->retired_real_scratch = plan->real_scratch;
    plan->real_scratch = 0;
    plan->owns_scratch = false;
}

static void free_retired_scratch(struct nvk_cufft_plan *plan)
{
    for (size_t index = 0; index < 3; ++index) {
        if (plan->retired_scratch[index])
            (void)cuMemFree_v2(plan->retired_scratch[index]);
        plan->retired_scratch[index] = 0;
    }
    if (plan->retired_real_scratch)
        (void)cuMemFree_v2(plan->retired_real_scratch);
    plan->retired_real_scratch = 0;
}

static cufftResult bind_external_work_area(struct nvk_cufft_plan *plan,
                                           void *work_area)
{
    const size_t required = plan->work_area_size;
    if (required == 0) {
        retire_owned_scratch(plan);
        plan->scratch[0] = 0;
        plan->scratch[1] = 0;
        plan->scratch[2] = 0;
        plan->real_scratch = 0;
        plan->work_area = (CUdeviceptr)(uintptr_t)work_area;
        plan->external_work_area = work_area != NULL;
        plan->auto_allocate = false;
        return CUFFT_SUCCESS;
    }
    if (!work_area ||
        ((uintptr_t)work_area % plan->complex_element_bytes) != 0)
        return CUFFT_INVALID_VALUE;
    cufftResult status = check_device_span(work_area, required);
    if (status != CUFFT_SUCCESS)
        return CUFFT_INVALID_VALUE;

    const CUdeviceptr base = (CUdeviceptr)(uintptr_t)work_area;
    if (plan->roots &&
        ranges_overlap(work_area, required,
                       (const void *)(uintptr_t)plan->roots,
                       (size_t)plan->length * plan->complex_element_bytes))
        return CUFFT_INVALID_VALUE;
    if (plan->roots_aux && plan->rank >= 2 &&
        ranges_overlap(work_area, required,
                       (const void *)(uintptr_t)plan->roots_aux,
                       (size_t)plan->dimensions[1] *
                           plan->complex_element_bytes))
        return CUFFT_INVALID_VALUE;
    if (plan->roots_third && plan->rank == 3 &&
        ranges_overlap(work_area, required,
                       (const void *)(uintptr_t)plan->roots_third,
                       (size_t)plan->dimensions[2] *
                           plan->complex_element_bytes))
        return CUFFT_INVALID_VALUE;

    /* Executions and captured graphs keep the old pointer value. Retain the
     * auto-allocated area until plan destruction instead of synchronizing a
     * stream here (which would also make SetWorkArea fail during capture). */
    retire_owned_scratch(plan);
    plan->scratch[0] = base;
    plan->scratch[1] = base + plan->complex_bytes;
    plan->scratch[2] = plan->rank >= 2
        ? base + 2u * plan->complex_bytes : 0;
    plan->real_scratch = real_transform_type(plan->type)
        ? base + (plan->rank >= 2 ? 3u : 2u) * plan->complex_bytes
        : 0;
    plan->work_area = base;
    plan->external_work_area = true;
    plan->work_area_size = required;
    plan->auto_allocate = false;
    return CUFFT_SUCCESS;
}

static cufftResult validate_work_area(const struct nvk_cufft_plan *plan)
{
    if (plan->work_area_size == 0 || plan->owns_scratch)
        return CUFFT_SUCCESS;
    if (!plan->external_work_area || !plan->work_area)
        return CUFFT_NO_WORKSPACE;
    return check_device_span((const void *)(uintptr_t)plan->work_area,
                             plan->work_area_size);
}

static cufftResult validate_external_work_area_overlap(
    const struct nvk_cufft_plan *plan, const void *input, size_t input_bytes,
    const void *output, size_t output_bytes)
{
    if (!plan->external_work_area || plan->work_area_size == 0)
        return CUFFT_SUCCESS;
    const void *area = (const void *)(uintptr_t)plan->work_area;
    if (ranges_overlap(area, plan->work_area_size, input, input_bytes) ||
        ranges_overlap(area, plan->work_area_size, output, output_bytes))
        return CUFFT_INVALID_VALUE;
    return CUFFT_SUCCESS;
}

static bool find_kernel_path(char *path, size_t capacity)
{
    const char *override = getenv(CUFFT_KERNEL_ENV);
    if (override && *override) {
        int length = snprintf(path, capacity, "%s", override);
        return length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0;
    }

    Dl_info info;
    char library_path[PATH_MAX];
    if (dladdr((const void *)(uintptr_t)cufftPlan1d, &info) == 0 ||
        !info.dli_fname || strlen(info.dli_fname) >= sizeof(library_path))
        return false;
    memcpy(library_path, info.dli_fname, strlen(info.dli_fname) + 1);
    char *slash = strrchr(library_path, '/');
    if (!slash)
        return false;
    *slash = '\0';

    static const char *const candidates[] = {
        "../kernels/cufft/fft_kernels.sm_86.cubin",
        "../cuda/kernels/cufft/fft_kernels.sm_86.cubin",
        "kernels/cufft/fft_kernels.sm_86.cubin",
        "../share/nvk-cuda/kernels/cufft/fft_kernels.sm_86.cubin",
    };
    for (size_t index = 0; index < sizeof(candidates) / sizeof(candidates[0]);
         ++index) {
        int length = snprintf(path, capacity, "%s/%s", library_path,
                              candidates[index]);
        if (length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static CUresult resolve_functions(struct nvk_cufft_plan *plan)
{
    struct function_entry {
        const char *name;
        CUfunction *destination;
    } entries[] = {
        {"nvk_cufft_bit_reverse", &plan->bit_reverse},
        {"nvk_cufft_radix2_stage", &plan->radix2_stage},
        {"nvk_cufft_dft_fallback", &plan->dft_fallback},
        {"nvk_cufft_expand_real", &plan->expand_real},
        {"nvk_cufft_pack_hermitian", &plan->pack_hermitian},
        {"nvk_cufft_expand_hermitian", &plan->expand_hermitian},
        {"nvk_cufft_extract_real", &plan->extract_real},
        {"nvk_cufft_bit_reverse_z", &plan->bit_reverse_z},
        {"nvk_cufft_radix2_stage_z", &plan->radix2_stage_z},
        {"nvk_cufft_dft_fallback_z", &plan->dft_fallback_z},
        {"nvk_cufft_expand_real_z", &plan->expand_real_z},
        {"nvk_cufft_pack_hermitian_z", &plan->pack_hermitian_z},
        {"nvk_cufft_expand_hermitian_z", &plan->expand_hermitian_z},
        {"nvk_cufft_extract_real_z", &plan->extract_real_z},
    };
    for (size_t index = 0; index < sizeof(entries) / sizeof(entries[0]); ++index) {
        CUresult result = cuModuleGetFunction(entries[index].destination,
                                              plan->module,
                                              entries[index].name);
        if (result != CUDA_SUCCESS)
            return result;
    }
    return CUDA_SUCCESS;
}

static cufftResult load_plan_module(struct nvk_cufft_plan *plan)
{
    char path[PATH_MAX];
    if (!find_kernel_path(path, sizeof(path)))
        return CUFFT_NOT_SUPPORTED;
    CUresult result = cuModuleLoad(&plan->module, path);
    if (result != CUDA_SUCCESS)
        return map_driver_error(result);
    result = resolve_functions(plan);
    if (result != CUDA_SUCCESS)
        return map_driver_error(result);
    return CUFFT_SUCCESS;
}

static CUresult allocate_device(CUdeviceptr *pointer, size_t bytes)
{
    *pointer = 0;
    return cuMemAlloc_v2(pointer, bytes);
}

static void release_plan_resources(struct nvk_cufft_plan *plan)
{
    if (plan->roots)
        (void)cuMemFree_v2(plan->roots);
    if (plan->roots_aux)
        (void)cuMemFree_v2(plan->roots_aux);
    if (plan->roots_third)
        (void)cuMemFree_v2(plan->roots_third);
    free_owned_scratch(plan);
    free_retired_scratch(plan);
    if (plan->module)
        (void)cuModuleUnload(plan->module);
}

static cufftResult launch_kernel(struct nvk_cufft_plan *plan,
                                 CUfunction function,
                                 uint32_t element_count,
                                 void **parameters)
{
    if (element_count == 0)
        return CUFFT_INVALID_SIZE;
    uint64_t blocks = ((uint64_t)element_count + CUFFT_BLOCK_SIZE - 1u) /
                      CUFFT_BLOCK_SIZE;
    if (blocks > UINT_MAX)
        return CUFFT_INVALID_SIZE;
    CUresult result = cuLaunchKernel(function, (unsigned int)blocks, 1, 1,
                                     CUFFT_BLOCK_SIZE, 1, 1, 0,
                                     (CUstream)plan->stream, parameters, NULL);
    return map_driver_error(result);
}

static cufftResult launch_bit_reverse(struct nvk_cufft_plan *plan,
                                      CUdeviceptr input,
                                      CUdeviceptr output)
{
    CUdeviceptr input_arg = input;
    CUdeviceptr output_arg = output;
    uint32_t length = (uint32_t)plan->length;
    uint32_t batch = (uint32_t)plan->batch;
    void *parameters[] = {&input_arg, &output_arg, &length, &batch};
    return launch_kernel(plan, plan->double_precision
                                  ? plan->bit_reverse_z : plan->bit_reverse,
                         (uint32_t)((uint64_t)length * batch),
                         parameters);
}

static cufftResult launch_radix_stage(struct nvk_cufft_plan *plan,
                                      CUdeviceptr input,
                                      CUdeviceptr output,
                                      uint32_t stage,
                                      uint32_t inverse)
{
    CUdeviceptr input_arg = input;
    CUdeviceptr output_arg = output;
    CUdeviceptr roots_arg = plan->roots;
    uint32_t length = (uint32_t)plan->length;
    uint32_t batch = (uint32_t)plan->batch;
    CUfunction function = plan->double_precision
        ? plan->radix2_stage_z : plan->radix2_stage;
    void *parameters[] = {&input_arg, &output_arg, &roots_arg, &length,
                          &batch, &stage, &inverse};
    uint32_t butterflies = (uint32_t)(((uint64_t)length * batch) / 2u);
    return launch_kernel(plan, function, butterflies, parameters);
}

static cufftResult launch_dft(struct nvk_cufft_plan *plan,
                              CUdeviceptr input,
                              CUdeviceptr output,
                              uint32_t inverse)
{
    CUdeviceptr input_arg = input;
    CUdeviceptr output_arg = output;
    CUdeviceptr roots_arg = plan->roots;
    uint32_t length = (uint32_t)plan->length;
    uint32_t batch = (uint32_t)plan->batch;
    CUfunction function = plan->double_precision
        ? plan->dft_fallback_z : plan->dft_fallback;
    void *parameters[] = {&input_arg, &output_arg, &roots_arg, &length,
                          &batch, &inverse};
    return launch_kernel(plan, function,
                         (uint32_t)((uint64_t)length * batch), parameters);
}

static cufftResult launch_expand_real(struct nvk_cufft_plan *plan,
                                      CUdeviceptr input,
                                      CUdeviceptr output)
{
    CUdeviceptr input_arg = input;
    CUdeviceptr output_arg = output;
    uint32_t length = (uint32_t)plan->length;
    uint32_t batch = (uint32_t)plan->batch;
    void *parameters[] = {&input_arg, &output_arg, &length, &batch};
    return launch_kernel(plan, plan->double_precision
                                  ? plan->expand_real_z : plan->expand_real,
                         (uint32_t)((uint64_t)length * batch), parameters);
}

static cufftResult launch_pack_hermitian(struct nvk_cufft_plan *plan,
                                         CUdeviceptr input,
                                         CUdeviceptr output)
{
    CUdeviceptr input_arg = input;
    CUdeviceptr output_arg = output;
    uint32_t length = (uint32_t)plan->length;
    uint32_t batch = (uint32_t)plan->batch;
    void *parameters[] = {&input_arg, &output_arg, &length, &batch};
    uint32_t half_elements = (uint32_t)(((uint64_t)length / 2u + 1u) * batch);
    return launch_kernel(plan, plan->double_precision
                                  ? plan->pack_hermitian_z
                                  : plan->pack_hermitian,
                         half_elements, parameters);
}

static cufftResult launch_expand_hermitian(struct nvk_cufft_plan *plan,
                                           CUdeviceptr input,
                                           CUdeviceptr output)
{
    CUdeviceptr input_arg = input;
    CUdeviceptr output_arg = output;
    uint32_t length = (uint32_t)plan->length;
    uint32_t batch = (uint32_t)plan->batch;
    void *parameters[] = {&input_arg, &output_arg, &length, &batch};
    return launch_kernel(plan, plan->double_precision
                                  ? plan->expand_hermitian_z
                                  : plan->expand_hermitian,
                         (uint32_t)((uint64_t)length * batch), parameters);
}

static cufftResult launch_expand_hermitian3d(
    struct nvk_cufft_plan *plan, CUdeviceptr input, CUdeviceptr output)
{
    CUdeviceptr input_arg = input;
    CUdeviceptr output_arg = output;
    uint32_t x = (uint32_t)plan->dimensions[0];
    uint32_t y = (uint32_t)plan->dimensions[1];
    uint32_t z = (uint32_t)plan->dimensions[2];
    uint32_t batch = (uint32_t)plan->batch;
    void *parameters[] = {&input_arg, &output_arg, &x, &y, &z, &batch};
    const uint32_t elements = (uint32_t)((uint64_t)x * y * z * batch);
    return launch_kernel(plan, plan->expand_hermitian3d, elements, parameters);
}

static cufftResult launch_extract_real(struct nvk_cufft_plan *plan,
                                       CUdeviceptr input,
                                       CUdeviceptr output)
{
    CUdeviceptr input_arg = input;
    CUdeviceptr output_arg = output;
    uint32_t length = (uint32_t)plan->length;
    uint32_t batch = (uint32_t)plan->batch;
    void *parameters[] = {&input_arg, &output_arg, &length, &batch};
    return launch_kernel(plan, plan->double_precision
                                  ? plan->extract_real_z : plan->extract_real,
                         (uint32_t)((uint64_t)length * batch), parameters);
}

/* Read full-complex values from scratch[0], perform the planned transform,
 * and leave the final contiguous batch in one of the two private buffers. */
static cufftResult transform_full_spectrum(struct nvk_cufft_plan *plan,
                                           uint32_t inverse,
                                           CUdeviceptr *output)
{
    cufftResult status;
    CUdeviceptr source = plan->scratch[0];
    const bool power_of_two = (((uint32_t)plan->length &
                                ((uint32_t)plan->length - 1u)) == 0);
    if (!power_of_two) {
        status = launch_dft(plan, source, plan->scratch[1], inverse);
        if (status == CUFFT_SUCCESS)
            *output = plan->scratch[1];
        return status;
    }

    status = launch_bit_reverse(plan, source, plan->scratch[1]);
    if (status != CUFFT_SUCCESS)
        return status;
    source = plan->scratch[1];
    uint32_t stages = 0;
    for (uint32_t value = (uint32_t)plan->length; value > 1u; value >>= 1u)
        ++stages;
    for (uint32_t stage = 1; stage <= stages; ++stage) {
        CUdeviceptr destination = source == plan->scratch[0]
                                      ? plan->scratch[1]
                                      : plan->scratch[0];
        status = launch_radix_stage(plan, source, destination, stage, inverse);
        if (status != CUFFT_SUCCESS)
            return status;
        source = destination;
    }
    *output = source;
    return CUFFT_SUCCESS;
}

static cufftResult queue_copy(CUdeviceptr destination,
                              CUdeviceptr source,
                              size_t bytes,
                              cudaStream_t stream)
{
    return map_driver_error(cuMemcpyDtoDAsync_v2(destination, source, bytes,
                                                  (CUstream)stream));
}

static cufftResult launch_transpose(struct nvk_cufft_plan *plan,
                                    CUdeviceptr input,
                                    CUdeviceptr output,
                                    int rows,
                                    int columns,
                                    int batch)
{
    CUdeviceptr input_arg = input;
    CUdeviceptr output_arg = output;
    if (rows <= 0 || columns <= 0 || batch <= 0)
        return CUFFT_INVALID_SIZE;
    uint32_t rows_arg = (uint32_t)rows;
    uint32_t columns_arg = (uint32_t)columns;
    uint32_t batch_arg = (uint32_t)batch;
    uint64_t matrix_elements = (uint64_t)rows_arg * columns_arg;
    if (matrix_elements > UINT32_MAX / batch_arg)
        return CUFFT_INVALID_SIZE;
    uint64_t element_count = matrix_elements * batch_arg;
    void *parameters[] = {&input_arg, &output_arg, &rows_arg, &columns_arg,
                          &batch_arg};
    return launch_kernel(plan, plan->double_precision
                                  ? plan->transpose_z : plan->transpose,
                         (uint32_t)element_count, parameters);
}

static cufftResult launch_permute_3d(struct nvk_cufft_plan *plan,
                                     CUdeviceptr input,
                                     CUdeviceptr output,
                                     int x, int y, int z, int batch,
                                     uint32_t order0, uint32_t order1,
                                     uint32_t order2)
{
    if (x <= 0 || y <= 0 || z <= 0 || batch <= 0 ||
        order0 > 2 || order1 > 2 || order2 > 2 ||
        order0 == order1 || order0 == order2 || order1 == order2)
        return CUFFT_INVALID_SIZE;

    uint64_t elements = (uint64_t)(unsigned int)x *
                        (uint64_t)(unsigned int)y;
    if (elements > UINT32_MAX / (uint64_t)(unsigned int)z)
        return CUFFT_INVALID_SIZE;
    elements *= (uint64_t)(unsigned int)z;
    if (elements > UINT32_MAX / (uint64_t)(unsigned int)batch)
        return CUFFT_INVALID_SIZE;
    elements *= (uint64_t)(unsigned int)batch;

    CUdeviceptr input_arg = input;
    CUdeviceptr output_arg = output;
    uint32_t x_arg = (uint32_t)x;
    uint32_t y_arg = (uint32_t)y;
    uint32_t z_arg = (uint32_t)z;
    uint32_t batch_arg = (uint32_t)batch;
    void *parameters[] = {&input_arg, &output_arg, &x_arg, &y_arg, &z_arg,
                          &batch_arg, &order0, &order1, &order2};
    return launch_kernel(plan, plan->permute3d, (uint32_t)elements, parameters);
}

static cufftResult transform_2d_dense(struct nvk_cufft_plan *plan,
                                     uint32_t inverse,
                                     CUdeviceptr *output)
{
    const int rows = plan->dimensions[0];
    const int columns = plan->dimensions[1];
    const int matrix_batch = plan->batch;
    const int saved_length = plan->length;
    const int saved_batch = plan->batch;
    const CUdeviceptr saved_roots = plan->roots;
    CUdeviceptr first_pass = 0;
    CUdeviceptr second_pass = 0;
    cufftResult status;

    /* Axis 1 is contiguous: transform each row, then transpose so each
     * original column is a contiguous row for the second 1-D pass. */
    plan->length = columns;
    plan->batch = rows * matrix_batch;
    plan->roots = plan->roots_aux;
    status = transform_full_spectrum(plan, inverse, &first_pass);
    if (status != CUFFT_SUCCESS)
        goto cleanup;
    status = launch_transpose(plan, first_pass, plan->scratch[2], rows,
                              columns, matrix_batch);
    if (status != CUFFT_SUCCESS)
        goto cleanup;
    status = queue_copy(plan->scratch[0], plan->scratch[2],
                        plan->complex_bytes, plan->stream);
    if (status != CUFFT_SUCCESS)
        goto cleanup;

    plan->length = rows;
    plan->batch = columns * matrix_batch;
    plan->roots = saved_roots;
    status = transform_full_spectrum(plan, inverse, &second_pass);
    if (status != CUFFT_SUCCESS)
        goto cleanup;
    status = launch_transpose(plan, second_pass, plan->scratch[2], columns,
                              rows, matrix_batch);
    if (status == CUFFT_SUCCESS)
        *output = plan->scratch[2];

cleanup:
    plan->length = saved_length;
    plan->batch = saved_batch;
    plan->roots = saved_roots;
    return status;
}

static cufftResult transform_3d_dense(struct nvk_cufft_plan *plan,
                                      uint32_t inverse,
                                      CUdeviceptr *output)
{
    const int x = plan->dimensions[0];
    const int y = plan->dimensions[1];
    const int z = plan->dimensions[2];
    const int matrix_batch = plan->batch;
    const int saved_length = plan->length;
    const int saved_batch = plan->batch;
    const CUdeviceptr saved_roots = plan->roots;
    CUdeviceptr pass_result = 0;
    cufftResult status;

    /* Transform contiguous z rows, then reorder [x,y,z] to [z,y,x] so x is
     * contiguous for the second pass. */
    plan->length = z;
    plan->batch = (int)((uint64_t)(unsigned int)x *
                        (uint64_t)(unsigned int)y *
                        (uint64_t)(unsigned int)matrix_batch);
    plan->roots = plan->roots_third;
    status = transform_full_spectrum(plan, inverse, &pass_result);
    if (status != CUFFT_SUCCESS)
        goto cleanup;
    status = launch_permute_3d(plan, pass_result, plan->scratch[2],
                               x, y, z, matrix_batch, 2u, 1u, 0u);
    if (status != CUFFT_SUCCESS)
        goto cleanup;
    status = queue_copy(plan->scratch[0], plan->scratch[2],
                        plan->complex_bytes, plan->stream);
    if (status != CUFFT_SUCCESS)
        goto cleanup;

    /* After the first reorder data is [z,y,x]. Transform x, then swap the
     * last two axes to [z,x,y] for the final one-dimensional pass. */
    plan->length = x;
    plan->batch = (int)((uint64_t)(unsigned int)y *
                        (uint64_t)(unsigned int)z *
                        (uint64_t)(unsigned int)matrix_batch);
    plan->roots = saved_roots;
    status = transform_full_spectrum(plan, inverse, &pass_result);
    if (status != CUFFT_SUCCESS)
        goto cleanup;
    status = launch_permute_3d(plan, pass_result, plan->scratch[2],
                               z, y, x, matrix_batch, 0u, 2u, 1u);
    if (status != CUFFT_SUCCESS)
        goto cleanup;
    status = queue_copy(plan->scratch[0], plan->scratch[2],
                        plan->complex_bytes, plan->stream);
    if (status != CUFFT_SUCCESS)
        goto cleanup;

    /* Transform y in [z,x,y], then restore the caller's [x,y,z] packing. */
    plan->length = y;
    plan->batch = (int)((uint64_t)(unsigned int)z *
                        (uint64_t)(unsigned int)x *
                        (uint64_t)(unsigned int)matrix_batch);
    plan->roots = plan->roots_aux;
    status = transform_full_spectrum(plan, inverse, &pass_result);
    if (status != CUFFT_SUCCESS)
        goto cleanup;
    status = launch_permute_3d(plan, pass_result, plan->scratch[2],
                               z, x, y, matrix_batch, 1u, 2u, 0u);
    if (status == CUFFT_SUCCESS)
        *output = plan->scratch[2];

cleanup:
    plan->length = saved_length;
    plan->batch = saved_batch;
    plan->roots = saved_roots;
    return status;
}

static cufftResult transfer_complex_embedding(
    struct nvk_cufft_plan *plan, CUdeviceptr embedded, CUdeviceptr dense,
    const struct nvk_cufft_embedded_layout *layout, bool to_dense)
{
    if (!plan->embedded_complex || layout->packed) {
        return to_dense
            ? queue_copy(dense, embedded, plan->complex_bytes, plan->stream)
            : queue_copy(embedded, dense, plan->complex_bytes, plan->stream);
    }
    const int rank = plan->rank;
    struct nvk_cufft_copy_embedded_params params = {
        .embedded = embedded,
        .dense = dense,
        .x_stride = layout->x_stride,
        .y_stride = layout->y_stride,
        .z_stride = layout->z_stride,
        .batch_distance = layout->batch_distance,
        .nx = rank == 3 ? (uint32_t)plan->dimensions[0] : 1u,
        .ny = (uint32_t)plan->dimensions[rank - 2],
        .nz = (uint32_t)plan->dimensions[rank - 1],
        .count = (uint32_t)plan->batch,
        .words = (uint32_t)(plan->complex_element_bytes / sizeof(uint32_t)),
        .to_dense = to_dense,
    };
    void *arguments[] = {&params};
    const uint32_t elements =
        (uint32_t)(plan->complex_bytes / plan->complex_element_bytes);
    return launch_kernel(plan, plan->copy_embedded, elements, arguments);
}

static cufftResult execute_complex_nd(struct nvk_cufft_plan *plan,
                                      void *input,
                                      void *output,
                                      int direction)
{
    const size_t input_span = plan->embedded_complex
        ? plan->embedded_input.span_bytes : plan->complex_bytes;
    const size_t output_span = plan->embedded_complex
        ? plan->embedded_output.span_bytes : plan->complex_bytes;
    cufftResult status = check_device_span(input, input_span);
    if (status != CUFFT_SUCCESS)
        return status;
    status = check_device_span(output, output_span);
    if (status != CUFFT_SUCCESS)
        return status;
    status = validate_external_work_area_overlap(
        plan, input, input_span, output, output_span);
    if (status != CUFFT_SUCCESS)
        return status;
    if (input != output && ranges_overlap(input, input_span, output, output_span))
        return CUFFT_INVALID_VALUE;
    if (plan->embedded_complex &&
        ((uintptr_t)input % sizeof(uint32_t) || (uintptr_t)output % sizeof(uint32_t)))
        return CUFFT_INVALID_VALUE;

    status = transfer_complex_embedding(
        plan, (CUdeviceptr)(uintptr_t)input, plan->scratch[0],
        &plan->embedded_input, true);
    if (status != CUFFT_SUCCESS)
        return status;
    const uint32_t inverse = direction == CUFFT_INVERSE ? 1u : 0u;
    CUdeviceptr result = 0;
    status = plan->rank == 2
        ? transform_2d_dense(plan, inverse, &result)
        : transform_3d_dense(plan, inverse, &result);
    if (status != CUFFT_SUCCESS)
        return status;
    return transfer_complex_embedding(
        plan, (CUdeviceptr)(uintptr_t)output, result, &plan->embedded_output, false);
}

static cufftResult copy_layout_to_dense(struct nvk_cufft_plan *plan,
                                        CUdeviceptr dense,
                                        CUdeviceptr external,
                                        int logical_count,
                                        int stride,
                                        int distance,
                                        size_t element_bytes)
{
    for (int batch = 0; batch < plan->batch; ++batch) {
        CUdeviceptr source_row = external + (CUdeviceptr)batch *
            (CUdeviceptr)distance * element_bytes;
        CUdeviceptr dense_row = dense + (CUdeviceptr)batch *
            (CUdeviceptr)logical_count * element_bytes;
        if (stride == 1) {
            cufftResult status = queue_copy(dense_row, source_row,
                (size_t)logical_count * element_bytes, plan->stream);
            if (status != CUFFT_SUCCESS)
                return status;
            continue;
        }
        for (int index = 0; index < logical_count; ++index) {
            cufftResult status = queue_copy(
                dense_row + (CUdeviceptr)index * element_bytes,
                source_row + (CUdeviceptr)index *
                    (CUdeviceptr)stride * element_bytes,
                element_bytes, plan->stream);
            if (status != CUFFT_SUCCESS)
                return status;
        }
    }
    return CUFFT_SUCCESS;
}

static cufftResult copy_dense_to_layout(struct nvk_cufft_plan *plan,
                                        CUdeviceptr external,
                                        CUdeviceptr dense,
                                        int logical_count,
                                        int stride,
                                        int distance,
                                        size_t element_bytes)
{
    for (int batch = 0; batch < plan->batch; ++batch) {
        CUdeviceptr destination_row = external + (CUdeviceptr)batch *
            (CUdeviceptr)distance * element_bytes;
        CUdeviceptr dense_row = dense + (CUdeviceptr)batch *
            (CUdeviceptr)logical_count * element_bytes;
        if (stride == 1) {
            cufftResult status = queue_copy(destination_row, dense_row,
                (size_t)logical_count * element_bytes, plan->stream);
            if (status != CUFFT_SUCCESS)
                return status;
            continue;
        }
        for (int index = 0; index < logical_count; ++index) {
            cufftResult status = queue_copy(
                destination_row + (CUdeviceptr)index *
                    (CUdeviceptr)stride * element_bytes,
                dense_row + (CUdeviceptr)index * element_bytes,
                element_bytes, plan->stream);
            if (status != CUFFT_SUCCESS)
                return status;
        }
    }
    return CUFFT_SUCCESS;
}

static cufftResult copy_padded_real_rows(const struct nvk_cufft_plan *plan,
                                          CUdeviceptr user_buffer,
                                          size_t depth, size_t rows,
                                          bool to_padded_layout)
{
    const size_t row_bytes = depth * plan->real_element_bytes;
    const size_t padded_row_bytes =
        (depth / 2u + 1u) * 2u * plan->real_element_bytes;
    for (size_t row = 0; row < rows; ++row) {
        CUdeviceptr user_row = user_buffer + row * padded_row_bytes;
        CUdeviceptr scratch_row = plan->real_scratch + row * row_bytes;
        cufftResult status = to_padded_layout
            ? queue_copy(user_row, scratch_row, row_bytes, plan->stream)
            : queue_copy(scratch_row, user_row, row_bytes, plan->stream);
        if (status != CUFFT_SUCCESS)
            return status;
    }
    return CUFFT_SUCCESS;
}

static cufftResult plan_1d_internal(cufftHandle *plan_out, int nx,
                                    cufftType type, int batch,
                                    bool auto_allocate)
{
    if (!plan_out)
        return CUFFT_INVALID_VALUE;
    *plan_out = 0;
    const bool double_precision =
        type == CUFFT_Z2Z || type == CUFFT_D2Z || type == CUFFT_Z2D;
    if (type != CUFFT_C2C && type != CUFFT_R2C && type != CUFFT_C2R &&
        !double_precision)
        return CUFFT_INVALID_TYPE;

    uint32_t elements = 0;
    size_t complex_bytes = 0;
    size_t real_bytes = 0;
    cufftResult status = checked_transform_geometry(nx, batch,
                                                     double_precision,
                                                     &elements,
                                                     &complex_bytes,
                                                     &real_bytes);
    if (status != CUFFT_SUCCESS)
        return status;
    status = require_owner();
    if (status != CUFFT_SUCCESS)
        return status;
    if (elements > g_max_kernel_elements)
        return CUFFT_INVALID_SIZE;

    struct nvk_cufft_plan *plan = calloc(1, sizeof(*plan));
    if (!plan)
        return CUFFT_ALLOC_FAILED;
    plan->rank = 1;
    plan->auto_allocate = auto_allocate;
    plan->length = nx;
    plan->batch = batch;
    plan->type = type;
    plan->double_precision = double_precision;
    plan->context = g_context;
    plan->context_id = g_context_id;
    plan->complex_bytes = complex_bytes;
    plan->real_bytes = real_bytes;
    plan->complex_element_bytes = double_precision
        ? sizeof(cufftDoubleComplex) : sizeof(cufftComplex);
    plan->real_element_bytes = double_precision
        ? sizeof(cufftDoubleReal) : sizeof(cufftReal);
    plan->input_stride = 1;
    plan->output_stride = 1;
    plan->input_distance = nx;
    plan->output_distance = (type == CUFFT_R2C || type == CUFFT_D2Z)
        ? nx / 2 + 1
        : nx;
    plan->input_span_bytes = (type == CUFFT_C2R || type == CUFFT_Z2D)
        ? ((size_t)nx / 2u + 1u) * (size_t)batch * plan->complex_element_bytes
        : plan->real_bytes;
    plan->output_span_bytes = (type == CUFFT_R2C || type == CUFFT_D2Z)
        ? ((size_t)nx / 2u + 1u) * (size_t)batch * plan->complex_element_bytes
        : plan->real_bytes;

    status = calculate_work_area_size(plan);
    if (status != CUFFT_SUCCESS)
        goto fail;

    status = load_plan_module(plan);
    if (status != CUFFT_SUCCESS)
        goto fail;

    CUresult result = allocate_device(&plan->roots,
                                      (size_t)nx *
                                          plan->complex_element_bytes);
    if (result != CUDA_SUCCESS) {
        status = map_driver_error(result);
        goto fail;
    }
    if (auto_allocate && plan->work_area_size != 0) {
        plan->owns_scratch = true;
        result = allocate_device(&plan->scratch[0], complex_bytes);
        if (result != CUDA_SUCCESS) {
            status = map_driver_error(result);
            goto fail;
        }
        result = allocate_device(&plan->scratch[1], complex_bytes);
        if (result != CUDA_SUCCESS) {
            status = map_driver_error(result);
            goto fail;
        }
        if (real_transform_type(type)) {
            result = allocate_device(&plan->real_scratch, real_bytes);
            if (result != CUDA_SUCCESS) {
                status = map_driver_error(result);
                goto fail;
            }
        }
    }

    void *host_roots = malloc((size_t)nx * plan->complex_element_bytes);
    if (!host_roots) {
        status = CUFFT_ALLOC_FAILED;
        goto fail;
    }
    const double tau = 6.283185307179586476925286766559;
    if (double_precision) {
        cufftDoubleComplex *roots = host_roots;
        for (int index = 0; index < nx; ++index) {
            double angle = -tau * (double)index / (double)nx;
            roots[index].x = cos(angle);
            roots[index].y = sin(angle);
        }
    } else {
        cufftComplex *roots = host_roots;
        for (int index = 0; index < nx; ++index) {
            double angle = -tau * (double)index / (double)nx;
            roots[index].x = (float)cos(angle);
            roots[index].y = (float)sin(angle);
        }
    }
    result = cuMemcpyHtoD_v2(plan->roots, host_roots,
                             (size_t)nx * plan->complex_element_bytes);
    free(host_roots);
    if (result != CUDA_SUCCESS) {
        status = map_driver_error(result);
        goto fail;
    }

    if (g_next_handle <= 0 || g_next_handle == INT_MAX) {
        status = CUFFT_ALLOC_FAILED;
        goto fail;
    }
    plan->id = g_next_handle++;
    plan->configured = true;
    plan->next = g_plans;
    g_plans = plan;
    *plan_out = plan->id;
    return CUFFT_SUCCESS;

fail:
    release_plan_resources(plan);
    free(plan);
    return status;
}

cufftResult CUFFTAPI cufftPlan1d(cufftHandle *plan_out, int nx,
                                 cufftType type, int batch)
{
    return plan_1d_internal(plan_out, nx, type, batch, true);
}

cufftResult CUFFTAPI cufftCreate(cufftHandle *plan_out)
{
    if (!plan_out)
        return CUFFT_INVALID_VALUE;
    *plan_out = 0;
    cufftResult status = require_owner();
    if (status != CUFFT_SUCCESS)
        return status;
    if (g_next_handle <= 0 || g_next_handle == INT_MAX)
        return CUFFT_ALLOC_FAILED;
    struct nvk_cufft_plan *plan = calloc(1, sizeof(*plan));
    if (!plan)
        return CUFFT_ALLOC_FAILED;
    plan->id = g_next_handle++;
    plan->auto_allocate = true;
    plan->context = g_context;
    plan->context_id = g_context_id;
    plan->next = g_plans;
    g_plans = plan;
    *plan_out = plan->id;
    return CUFFT_SUCCESS;
}

static cufftResult plan_2d_internal(cufftHandle *plan_out, int nx, int ny,
                                    cufftType type, int batch,
                                    bool auto_allocate)
{
    if (type != CUFFT_C2C && type != CUFFT_Z2Z &&
        type != CUFFT_R2C && type != CUFFT_C2R &&
        type != CUFFT_D2Z && type != CUFFT_Z2D)
        return CUFFT_INVALID_TYPE;
    const bool double_precision = type == CUFFT_Z2Z ||
                                  type == CUFFT_D2Z ||
                                  type == CUFFT_Z2D;
    const int dimensions[2] = {nx, ny};
    struct nvk_cufft_estimate_geometry geometry;
    cufftResult status = nvk_cufft_rank2_geometry(
        dimensions, batch, double_precision, &geometry);
    if (status != CUFFT_SUCCESS)
        return status;
    const size_t complex_bytes = geometry.complex_bytes;
    const size_t real_bytes = geometry.real_bytes;
    const int column_batch = geometry.axis_batches[0];

    status = plan_1d_internal(plan_out, nx, type, column_batch,
                              auto_allocate);
    if (status != CUFFT_SUCCESS)
        return status;
    struct nvk_cufft_plan *plan = find_plan(*plan_out);
    if (!plan || !plan->configured) {
        (void)cufftDestroy(*plan_out);
        *plan_out = 0;
        return CUFFT_INTERNAL_ERROR;
    }
    CUresult resolve_result = cuModuleGetFunction(&plan->transpose, plan->module,
                                                   "nvk_cufft_transpose");
    if (resolve_result == CUDA_SUCCESS)
        resolve_result = cuModuleGetFunction(&plan->transpose_z, plan->module,
                                              "nvk_cufft_transpose_z");
    if (resolve_result != CUDA_SUCCESS) {
        status = resolve_result == CUDA_ERROR_NOT_FOUND
            ? CUFFT_NOT_SUPPORTED : map_driver_error(resolve_result);
        (void)cufftDestroy(*plan_out);
        *plan_out = 0;
        return status;
    }
    if (plan->complex_bytes != complex_bytes) {
        (void)cufftDestroy(*plan_out);
        *plan_out = 0;
        return CUFFT_INTERNAL_ERROR;
    }

    CUresult result = CUDA_SUCCESS;
    if (auto_allocate && plan->work_area_size != 0) {
        result = allocate_device(&plan->scratch[2], complex_bytes);
        if (result != CUDA_SUCCESS) {
            status = map_driver_error(result);
            (void)cufftDestroy(*plan_out);
            *plan_out = 0;
            return status;
        }
    }
    result = allocate_device(&plan->roots_aux,
                             (size_t)ny * plan->complex_element_bytes);
    if (result != CUDA_SUCCESS) {
        status = map_driver_error(result);
        (void)cufftDestroy(*plan_out);
        *plan_out = 0;
        return status;
    }
    void *host_roots = malloc((size_t)ny * plan->complex_element_bytes);
    if (!host_roots) {
        (void)cufftDestroy(*plan_out);
        *plan_out = 0;
        return CUFFT_ALLOC_FAILED;
    }
    const double tau = 6.283185307179586476925286766559;
    if (double_precision) {
        cufftDoubleComplex *roots = host_roots;
        for (int index = 0; index < ny; ++index) {
            const double angle = -tau * (double)index / (double)ny;
            roots[index].x = cos(angle);
            roots[index].y = sin(angle);
        }
    } else {
        cufftComplex *roots = host_roots;
        for (int index = 0; index < ny; ++index) {
            const double angle = -tau * (double)index / (double)ny;
            roots[index].x = (float)cos(angle);
            roots[index].y = (float)sin(angle);
        }
    }
    result = cuMemcpyHtoD_v2(plan->roots_aux, host_roots,
                             (size_t)ny * plan->complex_element_bytes);
    free(host_roots);
    if (result != CUDA_SUCCESS) {
        status = map_driver_error(result);
        (void)cufftDestroy(*plan_out);
        *plan_out = 0;
        return status;
    }

    plan->rank = 2;
    plan->auto_allocate = auto_allocate;
    plan->dimensions[0] = nx;
    plan->dimensions[1] = ny;
    plan->length = nx;
    plan->batch = batch;
    plan->advanced_layout = false;
    plan->input_stride = 1;
    plan->output_stride = 1;
    const bool real_forward = type == CUFFT_R2C || type == CUFFT_D2Z;
    const bool real_inverse = type == CUFFT_C2R || type == CUFFT_Z2D;
    const size_t half = (size_t)ny / 2u + 1u;
    const size_t packed_elements = (size_t)nx * half * (size_t)batch;
    if (packed_elements > SIZE_MAX / plan->complex_element_bytes) {
        (void)cufftDestroy(*plan_out);
        *plan_out = 0;
        return CUFFT_INVALID_SIZE;
    }
    const size_t packed_bytes = packed_elements * plan->complex_element_bytes;
    if (real_forward) {
        plan->input_span_bytes = real_bytes;
        plan->output_span_bytes = packed_bytes;
    } else if (real_inverse) {
        plan->input_span_bytes = packed_bytes;
        plan->output_span_bytes = real_bytes;
    } else {
        plan->input_span_bytes = complex_bytes;
        plan->output_span_bytes = complex_bytes;
    }
    return calculate_work_area_size(plan);
}

cufftResult CUFFTAPI cufftPlan2d(cufftHandle *plan_out, int nx, int ny,
                                 cufftType type)
{
    if (!plan_out)
        return CUFFT_INVALID_VALUE;
    *plan_out = 0;
    return plan_2d_internal(plan_out, nx, ny, type, 1, true);
}

static cufftResult upload_complex_roots(struct nvk_cufft_plan *plan,
                                        CUdeviceptr *roots_out, int length)
{
    if (length <= 0 || (size_t)length >
            SIZE_MAX / plan->complex_element_bytes)
        return CUFFT_INVALID_SIZE;
    const size_t root_bytes = (size_t)length * plan->complex_element_bytes;
    CUresult result = allocate_device(roots_out, root_bytes);
    if (result != CUDA_SUCCESS)
        return map_driver_error(result);
    void *host_roots = malloc(root_bytes);
    if (!host_roots)
        return CUFFT_ALLOC_FAILED;
    const double tau = 6.283185307179586476925286766559;
    if (plan->double_precision) {
        cufftDoubleComplex *roots = host_roots;
        for (int index = 0; index < length; ++index) {
            const double angle = -tau * (double)index / (double)length;
            roots[index].x = cos(angle);
            roots[index].y = sin(angle);
        }
    } else {
        cufftComplex *roots = host_roots;
        for (int index = 0; index < length; ++index) {
            const double angle = -tau * (double)index / (double)length;
            roots[index].x = (float)cos(angle);
            roots[index].y = (float)sin(angle);
        }
    }
    result = cuMemcpyHtoD_v2(*roots_out, host_roots, root_bytes);
    free(host_roots);
    return map_driver_error(result);
}

static cufftResult check_rank3_geometry(
    const int dimensions[3], cufftType type, int batch,
    struct nvk_cufft_rank3_geometry *geometry)
{
    if (type != CUFFT_C2C && type != CUFFT_Z2Z &&
        type != CUFFT_R2C && type != CUFFT_C2R &&
        type != CUFFT_D2Z && type != CUFFT_Z2D)
        return CUFFT_INVALID_TYPE;
    if (!valid_length(dimensions[0]) || !valid_length(dimensions[1]) ||
        !valid_length(dimensions[2]))
        return CUFFT_INVALID_SIZE;
    const size_t complex_element_bytes =
        (type == CUFFT_Z2Z || type == CUFFT_D2Z || type == CUFFT_Z2D)
        ? sizeof(cufftDoubleComplex) : sizeof(cufftComplex);
    return nvk_cufft_rank3_geometry(dimensions, batch, complex_element_bytes,
                                    geometry);
}

static cufftResult plan_3d_internal(cufftHandle *plan_out,
                                    int nx, int ny, int nz, cufftType type,
                                    int batch, bool auto_allocate,
                                    enum nvk_cufft_rank3_layout layout)
{
    if (!plan_out)
        return CUFFT_INVALID_VALUE;
    *plan_out = 0;
    const int dimensions[3] = {nx, ny, nz};
    struct nvk_cufft_rank3_geometry geometry;
    cufftResult status = check_rank3_geometry(dimensions, type, batch, &geometry);
    if (status != CUFFT_SUCCESS)
        return status;

    status = plan_1d_internal(plan_out, nx, type, geometry.axis_batches[0],
                              auto_allocate);
    if (status != CUFFT_SUCCESS)
        return status;
    struct nvk_cufft_plan *plan = find_plan(*plan_out);
    if (!plan || !plan->configured) {
        (void)cufftDestroy(*plan_out);
        *plan_out = 0;
        return CUFFT_INTERNAL_ERROR;
    }

    const bool double_precision = type == CUFFT_Z2Z ||
        type == CUFFT_D2Z || type == CUFFT_Z2D;
    const char *permutation_name = double_precision
        ? "nvk_cufft_permute3d_z" : "nvk_cufft_permute3d";
    CUresult result = cuModuleGetFunction(
        &plan->permute3d, plan->module, permutation_name);
    if (result == CUDA_SUCCESS && (type == CUFFT_C2R || type == CUFFT_Z2D)) {
        const char *expansion_name = double_precision
            ? "nvk_cufft_expand_hermitian3d_z" : "nvk_cufft_expand_hermitian3d";
        result = cuModuleGetFunction(&plan->expand_hermitian3d, plan->module,
                                     expansion_name);
    }
    if (result != CUDA_SUCCESS) {
        status = result == CUDA_ERROR_NOT_FOUND
            ? CUFFT_NOT_SUPPORTED : map_driver_error(result);
        (void)cufftDestroy(*plan_out);
        *plan_out = 0;
        return status;
    }
    if (plan->complex_bytes != geometry.complex_bytes) {
        (void)cufftDestroy(*plan_out);
        *plan_out = 0;
        return CUFFT_INTERNAL_ERROR;
    }

    status = upload_complex_roots(plan, &plan->roots_aux, ny);
    if (status == CUFFT_SUCCESS)
        status = upload_complex_roots(plan, &plan->roots_third, nz);
    if (status != CUFFT_SUCCESS) {
        (void)cufftDestroy(*plan_out);
        *plan_out = 0;
        return status;
    }

    plan->rank = 3;
    plan->auto_allocate = auto_allocate;
    memcpy(plan->dimensions, dimensions, sizeof(dimensions));
    plan->length = nx;
    plan->batch = batch;
    plan->type = type;
    plan->double_precision = double_precision;
    plan->advanced_layout = false;
    plan->rank2_explicit_layout = false;
    plan->rank3_layout = layout;
    plan->input_stride = 1;
    plan->output_stride = 1;
    plan->input_distance = 0;
    plan->output_distance = 0;
    if (real_transform_type(type)) {
        const uint64_t packed_elements =
            ((uint64_t)geometry.elements / (uint64_t)(unsigned int)nz) *
            (uint64_t)(unsigned int)(nz / 2 + 1);
        if (packed_elements > SIZE_MAX / plan->complex_element_bytes) {
            (void)cufftDestroy(*plan_out);
            *plan_out = 0;
            return CUFFT_INVALID_SIZE;
        }
        const size_t packed_bytes =
            (size_t)packed_elements * plan->complex_element_bytes;
        plan->input_span_bytes = type == CUFFT_R2C || type == CUFFT_D2Z
            ? plan->real_bytes : packed_bytes;
        plan->output_span_bytes = type == CUFFT_R2C || type == CUFFT_D2Z
            ? packed_bytes : plan->real_bytes;
    } else {
        plan->input_span_bytes = geometry.complex_bytes;
        plan->output_span_bytes = geometry.complex_bytes;
    }
    status = calculate_work_area_size(plan);
    size_t expected_work_area = 0;
    if (status == CUFFT_SUCCESS)
        status = nvk_cufft_work_area_size(
            3, dimensions, type, geometry.complex_bytes, plan->real_bytes,
            &expected_work_area);
    if (status != CUFFT_SUCCESS ||
        plan->work_area_size != expected_work_area) {
        (void)cufftDestroy(*plan_out);
        *plan_out = 0;
        return status != CUFFT_SUCCESS ? status : CUFFT_INTERNAL_ERROR;
    }

    if (auto_allocate && plan->work_area_size != 0) {
        plan->owns_scratch = true;
        for (size_t index = 0; index < 3; ++index) {
            if (plan->scratch[index])
                continue;
            result = allocate_device(&plan->scratch[index],
                                     geometry.complex_bytes);
            if (result != CUDA_SUCCESS) {
                status = map_driver_error(result);
                (void)cufftDestroy(*plan_out);
                *plan_out = 0;
                return status;
            }
        }
    }
    return CUFFT_SUCCESS;
}

cufftResult CUFFTAPI cufftPlan3d(cufftHandle *plan_out,
                                 int nx, int ny, int nz,
                                 cufftType type)
{
    return plan_3d_internal(plan_out, nx, ny, nz, type, 1, true,
                            NVK_CUFFT_RANK3_DEFAULT);
}

cufftResult CUFFTAPI cufftEstimate1d(int nx, cufftType type, int batch,
                                     size_t *work_size)
{
    return nvk_cufft_estimate_many(1, &nx, NULL, 1, 1, NULL, 1, 1,
                                   type, batch, work_size);
}

cufftResult CUFFTAPI cufftEstimate2d(int nx, int ny, cufftType type,
                                     size_t *work_size)
{
    const int dimensions[2] = {nx, ny};
    return nvk_cufft_estimate_many(2, dimensions, NULL, 1, 1, NULL, 1, 1,
                                   type, 1, work_size);
}

cufftResult CUFFTAPI cufftEstimate3d(int nx, int ny, int nz, cufftType type,
                                     size_t *work_size)
{
    const int dimensions[3] = {nx, ny, nz};
    return nvk_cufft_estimate_many(3, dimensions, NULL, 1, 1, NULL, 1, 1,
                                   type, 1, work_size);
}

cufftResult CUFFTAPI cufftEstimateMany(
    int rank, int *dimensions, int *input_embed, int input_stride,
    int input_distance, int *output_embed, int output_stride,
    int output_distance, cufftType type, int batch, size_t *work_size)
{
    return nvk_cufft_estimate_many(
        rank, dimensions, input_embed, input_stride, input_distance,
        output_embed, output_stride, output_distance, type, batch, work_size);
}

static cufftResult plan_many_complex_embedded(
    cufftHandle *plan_out, int rank, const int *dimensions,
    const int *input_embed, int input_stride, int input_distance,
    const int *output_embed, int output_stride, int output_distance,
    cufftType type, int batch, bool auto_allocate)
{
    const size_t element_bytes = type == CUFFT_Z2Z
        ? sizeof(cufftDoubleComplex) : sizeof(cufftComplex);
    struct nvk_cufft_embedded_layout input_layout, output_layout;
    cufftResult status = nvk_cufft_complex_embedded_layout(
        rank, dimensions, input_embed, input_stride, input_distance,
        batch, element_bytes, false, &input_layout);
    if (status != CUFFT_SUCCESS)
        return status;
    status = nvk_cufft_complex_embedded_layout(
        rank, dimensions, output_embed, output_stride, output_distance,
        batch, element_bytes, true, &output_layout);
    if (status != CUFFT_SUCCESS)
        return status;
    status = rank == 2
        ? plan_2d_internal(plan_out, dimensions[0], dimensions[1], type,
                           batch, auto_allocate)
        : plan_3d_internal(plan_out, dimensions[0], dimensions[1], dimensions[2],
                           type, batch, auto_allocate, NVK_CUFFT_RANK3_DEFAULT);
    if (status != CUFFT_SUCCESS || (input_layout.packed && output_layout.packed))
        return status;

    struct nvk_cufft_plan *plan = find_plan(*plan_out);
    if (!plan) {
        status = CUFFT_INTERNAL_ERROR;
        goto fail;
    }
    /* Unit transforms have no dense work area and copy batches directly. */
    if (plan->work_area_size != 0) {
        const CUresult driver_status = cuModuleGetFunction(
            &plan->copy_embedded, plan->module, "nvk_cufft_copy_embedded");
        if (driver_status != CUDA_SUCCESS) {
            status = driver_status == CUDA_ERROR_NOT_FOUND
                ? CUFFT_NOT_SUPPORTED : map_driver_error(driver_status);
            goto fail;
        }
    }
    plan->embedded_complex = true;
    plan->embedded_input = input_layout;
    plan->embedded_output = output_layout;
    return CUFFT_SUCCESS;

fail:
    (void)cufftDestroy(*plan_out);
    *plan_out = 0;
    return status;
}

static cufftResult plan_many_internal(
    cufftHandle *plan_out, int rank, int *n, int *inembed, int istride,
    int idist, int *onembed, int ostride, int odist, cufftType type,
    int batch, bool auto_allocate)
{
    if (!plan_out)
        return CUFFT_INVALID_VALUE;
    *plan_out = 0;
    if (rank <= 0)
        return CUFFT_INVALID_VALUE;
    if (rank > 3)
        return CUFFT_NOT_SUPPORTED;
    if (!n)
        return CUFFT_INVALID_VALUE;
    if (rank >= 2 && inembed && onembed &&
        (type == CUFFT_C2C || type == CUFFT_Z2Z))
        return plan_many_complex_embedded(
            plan_out, rank, n, inembed, istride, idist, onembed, ostride, odist,
            type, batch, auto_allocate);
    if (rank == 3) {
        enum nvk_cufft_rank3_layout layout;
        cufftResult status = nvk_cufft_validate_rank3_layout(
            n, batch, type, inembed, istride, idist, onembed, ostride,
            odist, &layout);
        if (status != CUFFT_SUCCESS)
            return status;
        return plan_3d_internal(plan_out, n[0], n[1], n[2], type,
                                batch, auto_allocate, layout);
    }
    if (rank == 2) {
        if (inembed && onembed) {
            if (n[0] <= 0 || n[1] <= 0 || inembed[0] <= 0 ||
                inembed[1] <= 0 || onembed[0] <= 0 || onembed[1] <= 0 ||
                istride <= 0 || ostride <= 0 || idist <= 0 || odist <= 0)
                return CUFFT_INVALID_VALUE;
            const bool real_forward = type == CUFFT_R2C || type == CUFFT_D2Z;
            const bool real_inverse = type == CUFFT_C2R || type == CUFFT_Z2D;
            const int input_y = real_inverse ? n[1] / 2 + 1 : n[1];
            const int output_y = real_forward ? n[1] / 2 + 1 : n[1];
            const uint64_t input_distance =
                (uint64_t)(unsigned int)n[0] * (uint64_t)(unsigned int)input_y;
            const uint64_t output_distance =
                (uint64_t)(unsigned int)n[0] * (uint64_t)(unsigned int)output_y;
            if (inembed[0] < n[0] || inembed[1] < input_y ||
                onembed[0] < n[0] || onembed[1] < output_y)
                return CUFFT_INVALID_SIZE;
            if (inembed[0] != n[0] || inembed[1] != input_y ||
                onembed[0] != n[0] || onembed[1] != output_y ||
                istride != 1 || ostride != 1 ||
                input_distance > INT_MAX || output_distance > INT_MAX ||
                idist != (int)input_distance ||
                odist != (int)output_distance)
                return CUFFT_NOT_SUPPORTED;
        }
        cufftResult status = plan_2d_internal(plan_out, n[0], n[1], type,
                                               batch, auto_allocate);
        if (status == CUFFT_SUCCESS && inembed && onembed) {
            struct nvk_cufft_plan *plan = find_plan(*plan_out);
            if (!plan) {
                (void)cufftDestroy(*plan_out);
                *plan_out = 0;
                return CUFFT_INTERNAL_ERROR;
            }
            plan->rank2_explicit_layout = true;
        }
        return status;
    }
    cufftResult status = plan_1d_internal(plan_out, n[0], type, batch,
                                          auto_allocate);
    if (status != CUFFT_SUCCESS)
        return status;
    struct nvk_cufft_plan *plan = find_plan(*plan_out);
    if (!plan) {
        (void)cufftDestroy(*plan_out);
        *plan_out = 0;
        return CUFFT_INTERNAL_ERROR;
    }
    status = configure_plan_layout(plan, inembed, istride, idist,
                                   onembed, ostride, odist);
    if (status != CUFFT_SUCCESS) {
        (void)cufftDestroy(*plan_out);
        *plan_out = 0;
    }
    return status;
}

cufftResult CUFFTAPI cufftPlanMany(cufftHandle *plan_out, int rank, int *n,
                                  int *inembed, int istride, int idist,
                                  int *onembed, int ostride, int odist,
                                  cufftType type, int batch)
{
    return plan_many_internal(plan_out, rank, n, inembed, istride, idist,
                              onembed, ostride, odist, type, batch, true);
}

cufftResult CUFFTAPI cufftMakePlanMany(cufftHandle id,
                                       int rank,
                                       int *n,
                                       int *inembed, int istride, int idist,
                                       int *onembed, int ostride, int odist,
                                       cufftType type,
                                       int batch,
                                       size_t *workSize)
{
    if (!workSize)
        return CUFFT_INVALID_VALUE;
    *workSize = 0;
    struct nvk_cufft_plan *plan = NULL;
    cufftResult status = validate_plan_record(id, &plan);
    if (status != CUFFT_SUCCESS)
        return status;
    if (plan->configured)
        return CUFFT_INVALID_PLAN;
    if (rank <= 0)
        return CUFFT_INVALID_VALUE;
    if (rank > 3)
        return CUFFT_NOT_SUPPORTED;
    if (!n)
        return CUFFT_INVALID_VALUE;

    cufftHandle replacement_id = 0;
    status = plan_many_internal(&replacement_id, rank, n, inembed, istride,
                                idist, onembed, ostride, odist, type, batch,
                                plan->auto_allocate);
    if (status != CUFFT_SUCCESS)
        return status;
    struct nvk_cufft_plan *replacement = find_plan(replacement_id);
    if (!replacement) {
        (void)cufftDestroy(replacement_id);
        return CUFFT_INTERNAL_ERROR;
    }
    const size_t required_work_area_size = replacement->work_area_size;
    struct nvk_cufft_plan **link = &g_plans;
    while (*link && *link != replacement)
        link = &(*link)->next;
    if (!*link) {
        (void)cufftDestroy(replacement_id);
        return CUFFT_INTERNAL_ERROR;
    }

    *link = replacement->next;
    struct nvk_cufft_plan *next = plan->next;
    const cudaStream_t stream = plan->stream;
    *plan = *replacement;
    plan->id = id;
    plan->stream = stream;
    plan->next = next;
    free(replacement);
    *workSize = required_work_area_size;
    return CUFFT_SUCCESS;
}

cufftResult CUFFTAPI cufftSetAutoAllocation(cufftHandle id, int auto_allocate)
{
    if (auto_allocate != 0 && auto_allocate != 1)
        return CUFFT_INVALID_VALUE;
    struct nvk_cufft_plan *plan = NULL;
    cufftResult status = validate_plan_record(id, &plan);
    if (status != CUFFT_SUCCESS)
        return status;
    if (plan->configured)
        return CUFFT_INVALID_PLAN;
    plan->auto_allocate = auto_allocate != 0;
    return CUFFT_SUCCESS;
}

cufftResult CUFFTAPI cufftSetWorkArea(cufftHandle id, void *work_area)
{
    struct nvk_cufft_plan *plan = NULL;
    cufftResult status = validate_plan(id, &plan);
    if (status != CUFFT_SUCCESS)
        return status;
    return bind_external_work_area(plan, work_area);
}

cufftResult CUFFTAPI cufftGetSize(cufftHandle id, size_t *work_size)
{
    if (!work_size)
        return CUFFT_INVALID_VALUE;
    struct nvk_cufft_plan *plan = NULL;
    cufftResult status = validate_plan(id, &plan);
    if (status == CUFFT_SUCCESS)
        *work_size = plan->work_area_size;
    return status;
}

static cufftResult xt_type_mapping(cudaDataType input_type,
                                   cudaDataType output_type,
                                   cudaDataType execution_type,
                                   cufftType *type_out)
{
    if (!type_out)
        return CUFFT_INVALID_VALUE;
    if (input_type == CUDA_C_32F && output_type == CUDA_C_32F &&
        execution_type == CUDA_C_32F) {
        *type_out = CUFFT_C2C;
        return CUFFT_SUCCESS;
    }
    if (input_type == CUDA_R_32F && output_type == CUDA_C_32F &&
        execution_type == CUDA_C_32F) {
        *type_out = CUFFT_R2C;
        return CUFFT_SUCCESS;
    }
    if (input_type == CUDA_C_32F && output_type == CUDA_R_32F &&
        execution_type == CUDA_C_32F) {
        *type_out = CUFFT_C2R;
        return CUFFT_SUCCESS;
    }
    if (input_type == CUDA_C_64F && output_type == CUDA_C_64F &&
        execution_type == CUDA_C_64F) {
        *type_out = CUFFT_Z2Z;
        return CUFFT_SUCCESS;
    }
    if (input_type == CUDA_R_64F && output_type == CUDA_C_64F &&
        execution_type == CUDA_C_64F) {
        *type_out = CUFFT_D2Z;
        return CUFFT_SUCCESS;
    }
    if (input_type == CUDA_C_64F && output_type == CUDA_R_64F &&
        execution_type == CUDA_C_64F) {
        *type_out = CUFFT_Z2D;
        return CUFFT_SUCCESS;
    }
    if ((input_type == CUDA_C_16F && output_type == CUDA_C_16F &&
         execution_type == CUDA_C_16F) ||
        (input_type == CUDA_R_16F && output_type == CUDA_C_16F &&
         execution_type == CUDA_C_16F) ||
        (input_type == CUDA_C_16F && output_type == CUDA_R_16F &&
         execution_type == CUDA_C_16F) ||
        (input_type == CUDA_C_16BF && output_type == CUDA_C_16BF &&
         execution_type == CUDA_C_16BF) ||
        (input_type == CUDA_R_16BF && output_type == CUDA_C_16BF &&
         execution_type == CUDA_C_16BF) ||
        (input_type == CUDA_C_16BF && output_type == CUDA_R_16BF &&
         execution_type == CUDA_C_16BF))
        return CUFFT_NOT_SUPPORTED;
    return CUFFT_INVALID_TYPE;
}

static bool long_long_to_int(long long int value, int *out)
{
    if (!out || value < INT_MIN || value > INT_MAX)
        return false;
    *out = (int)value;
    return true;
}

struct cufft_many_int_arguments {
    int dimensions[3];
    int input_embed[3];
    int output_embed[3];
    int input_stride;
    int input_distance;
    int output_stride;
    int output_distance;
    int batch;
    bool advanced_layout;
};

static cufftResult convert_plan_many64_arguments(
    int rank, long long int *n, long long int *inembed,
    long long int istride, long long int idist,
    long long int *onembed, long long int ostride, long long int odist,
    long long int batch, struct cufft_many_int_arguments *arguments)
{
    if (!arguments)
        return CUFFT_INVALID_VALUE;
    if (rank <= 0)
        return CUFFT_INVALID_VALUE;
    if (rank > 3)
        return CUFFT_NOT_SUPPORTED;
    if (!n)
        return CUFFT_INVALID_VALUE;

    memset(arguments, 0, sizeof(*arguments));
    arguments->input_stride = 1;
    arguments->input_distance = 1;
    arguments->output_stride = 1;
    arguments->output_distance = 1;
    for (int axis = 0; axis < rank; ++axis)
        if (!long_long_to_int(n[axis], &arguments->dimensions[axis]))
            return CUFFT_INVALID_SIZE;

    /* cuFFT ignores every advanced-layout parameter unless both embed arrays
     * are present. Do not narrow ignored 64-bit stride values. */
    arguments->advanced_layout = inembed && onembed;
    if (arguments->advanced_layout) {
        for (int axis = 0; axis < rank; ++axis)
            if (!long_long_to_int(inembed[axis],
                                  &arguments->input_embed[axis]) ||
                !long_long_to_int(onembed[axis],
                                  &arguments->output_embed[axis]))
                return CUFFT_INVALID_SIZE;
        if (!long_long_to_int(istride, &arguments->input_stride) ||
            !long_long_to_int(idist, &arguments->input_distance) ||
            !long_long_to_int(ostride, &arguments->output_stride) ||
            !long_long_to_int(odist, &arguments->output_distance))
            return CUFFT_INVALID_SIZE;
    }
    if (!long_long_to_int(batch, &arguments->batch))
        return CUFFT_INVALID_SIZE;
    return CUFFT_SUCCESS;
}

cufftResult CUFFTAPI cufftMakePlanMany64(
    cufftHandle id, int rank, long long int *n, long long int *inembed,
    long long int istride, long long int idist, long long int *onembed,
    long long int ostride, long long int odist, cufftType type,
    long long int batch, size_t *work_size)
{
    if (!work_size)
        return CUFFT_INVALID_VALUE;
    *work_size = 0;
    struct nvk_cufft_plan *plan = NULL;
    cufftResult status = validate_plan_record(id, &plan);
    if (status != CUFFT_SUCCESS)
        return status;
    if (plan->configured)
        return CUFFT_INVALID_PLAN;

    struct cufft_many_int_arguments arguments;
    status = convert_plan_many64_arguments(
        rank, n, inembed, istride, idist, onembed, ostride, odist, batch,
        &arguments);
    if (status != CUFFT_SUCCESS)
        return status;
    return nvk_cufft_make_plan_many_impl(
        id, rank, arguments.dimensions,
        arguments.advanced_layout ? arguments.input_embed : NULL,
        arguments.input_stride, arguments.input_distance,
        arguments.advanced_layout ? arguments.output_embed : NULL,
        arguments.output_stride, arguments.output_distance, type,
        arguments.batch, work_size);
}

cufftResult CUFFTAPI cufftGetSizeMany(
    cufftHandle id, int rank, int *n, int *inembed,
    int istride, int idist, int *onembed, int ostride, int odist,
    cufftType type, int batch, size_t *work_size)
{
    if (!work_size)
        return CUFFT_INVALID_VALUE;
    *work_size = 0;
    struct nvk_cufft_plan *plan = NULL;
    cufftResult status = validate_plan_record(id, &plan);
    if (status != CUFFT_SUCCESS)
        return status;
    if (rank <= 0)
        return CUFFT_INVALID_VALUE;
    if (rank > 3)
        return CUFFT_NOT_SUPPORTED;
    if (!n)
        return CUFFT_INVALID_VALUE;

    long long int dimensions[3] = {0, 0, 0};
    long long int input_embed[3] = {0, 0, 0};
    long long int output_embed[3] = {0, 0, 0};
    const bool advanced_layout = inembed && onembed;
    for (int axis = 0; axis < rank; ++axis) {
        dimensions[axis] = n[axis];
        if (advanced_layout) {
            input_embed[axis] = inembed[axis];
            output_embed[axis] = onembed[axis];
        }
    }

    return nvk_cufft_get_size_many64_impl(
        id, rank, dimensions, advanced_layout ? input_embed : NULL,
        istride, idist, advanced_layout ? output_embed : NULL,
        ostride, odist, type, batch, work_size);
}

cufftResult CUFFTAPI cufftGetSizeMany64(
    cufftHandle id, int rank, long long int *n, long long int *inembed,
    long long int istride, long long int idist, long long int *onembed,
    long long int ostride, long long int odist, cufftType type,
    long long int batch, size_t *work_size)
{
    if (!work_size)
        return CUFFT_INVALID_VALUE;
    *work_size = 0;
    struct nvk_cufft_plan *plan = NULL;
    cufftResult status = validate_plan_record(id, &plan);
    if (status != CUFFT_SUCCESS)
        return status;

    struct cufft_many_int_arguments arguments;
    status = convert_plan_many64_arguments(
        rank, n, inembed, istride, idist, onembed, ostride, odist, batch,
        &arguments);
    if (status != CUFFT_SUCCESS)
        return status;

    /* Measure the same internal geometry with automatic work area allocation
     * disabled. The query leaves the supplied plan unchanged. */
    cufftHandle estimate_id = 0;
    status = plan_many_internal(
        &estimate_id, rank, arguments.dimensions,
        arguments.advanced_layout ? arguments.input_embed : NULL,
        arguments.input_stride, arguments.input_distance,
        arguments.advanced_layout ? arguments.output_embed : NULL,
        arguments.output_stride, arguments.output_distance, type,
        arguments.batch, false);
    if (status != CUFFT_SUCCESS) {
        if (estimate_id)
            (void)nvk_cufft_destroy_impl(estimate_id);
        return status;
    }
    struct nvk_cufft_plan *estimate = find_plan(estimate_id);
    if (!estimate) {
        (void)nvk_cufft_destroy_impl(estimate_id);
        return CUFFT_INTERNAL_ERROR;
    }
    *work_size = estimate->work_area_size;
    status = nvk_cufft_destroy_impl(estimate_id);
    if (status != CUFFT_SUCCESS)
        *work_size = 0;
    return status;
}

cufftResult CUFFTAPI cufftXtMakePlanMany(
    cufftHandle id, int rank, long long int *n, long long int *inembed,
    long long int istride, long long int idist, cudaDataType input_type,
    long long int *onembed, long long int ostride, long long int odist,
    cudaDataType output_type, long long int batch, size_t *work_size,
    cudaDataType execution_type)
{
    if (!work_size)
        return CUFFT_INVALID_VALUE;
    *work_size = 0;
    if (rank <= 0)
        return CUFFT_INVALID_VALUE;
    if (rank > 3)
        return CUFFT_NOT_SUPPORTED;
    if (!n)
        return CUFFT_INVALID_VALUE;

    cufftType type;
    cufftResult status = xt_type_mapping(input_type, output_type,
                                         execution_type, &type);
    if (status != CUFFT_SUCCESS)
        return status;

    int dimensions[3] = {0};
    int input_embed[3] = {0};
    int output_embed[3] = {0};
    for (int axis = 0; axis < rank; ++axis)
        if (!long_long_to_int(n[axis], &dimensions[axis]))
            return CUFFT_INVALID_SIZE;

    const bool advanced_layout = inembed && onembed;
    if (advanced_layout) {
        for (int axis = 0; axis < rank; ++axis)
            if (!long_long_to_int(inembed[axis], &input_embed[axis]) ||
                !long_long_to_int(onembed[axis], &output_embed[axis]))
                return CUFFT_INVALID_SIZE;
    }

    int input_stride = 1;
    int input_distance = 1;
    int output_stride = 1;
    int output_distance = 1;
    int int_batch = 0;
    if (!long_long_to_int(batch, &int_batch))
        return CUFFT_INVALID_SIZE;
    if (advanced_layout &&
        (!long_long_to_int(istride, &input_stride) ||
         !long_long_to_int(idist, &input_distance) ||
         !long_long_to_int(ostride, &output_stride) ||
         !long_long_to_int(odist, &output_distance)))
        return CUFFT_INVALID_SIZE;

    return cufftMakePlanMany(
        id, rank, dimensions, advanced_layout ? input_embed : NULL,
        input_stride, input_distance,
        advanced_layout ? output_embed : NULL, output_stride, output_distance,
        type, int_batch, work_size);
}

cufftResult CUFFTAPI cufftXtExec(cufftHandle id, void *input, void *output,
                                int direction)
{
    struct nvk_cufft_plan *plan = NULL;
    cufftResult status = validate_plan(id, &plan);
    if (status != CUFFT_SUCCESS)
        return status;
    switch (plan->type) {
    case CUFFT_C2C:
        return cufftExecC2C(id, (cufftComplex *)input,
                            (cufftComplex *)output, direction);
    case CUFFT_R2C:
        return cufftExecR2C(id, (cufftReal *)input, (cufftComplex *)output);
    case CUFFT_C2R:
        return cufftExecC2R(id, (cufftComplex *)input, (cufftReal *)output);
    case CUFFT_Z2Z:
        return cufftExecZ2Z(id, (cufftDoubleComplex *)input,
                            (cufftDoubleComplex *)output, direction);
    case CUFFT_D2Z:
        return cufftExecD2Z(id, (cufftDoubleReal *)input,
                            (cufftDoubleComplex *)output);
    case CUFFT_Z2D:
        return cufftExecZ2D(id, (cufftDoubleComplex *)input,
                            (cufftDoubleReal *)output);
    default:
        return CUFFT_INVALID_TYPE;
    }
}

cufftResult CUFFTAPI cufftSetStream(cufftHandle id, cudaStream_t stream)
{
    struct nvk_cufft_plan *plan = NULL;
    cufftResult status = validate_plan_record(id, &plan);
    if (status != CUFFT_SUCCESS)
        return status;
    if (stream) {
        unsigned int flags = 0;
        CUresult result = cuStreamGetFlags((CUstream)stream, &flags);
        if (result != CUDA_SUCCESS)
            return CUFFT_INVALID_VALUE;
    }
    plan->stream = stream;
    return CUFFT_SUCCESS;
}

static cufftResult execute_complex(cufftHandle id,
                                   void *input,
                                   void *output,
                                   int direction,
                                   cufftType expected_type)
{
    struct nvk_cufft_plan *plan = NULL;
    cufftResult status = validate_plan(id, &plan);
    if (status != CUFFT_SUCCESS)
        return status;
    if (plan->type != expected_type)
        return CUFFT_INVALID_TYPE;
    if (direction != CUFFT_FORWARD && direction != CUFFT_INVERSE)
        return CUFFT_INVALID_VALUE;
    status = validate_work_area(plan);
    if (status != CUFFT_SUCCESS)
        return status;

    const bool unit_complex =
        (plan->rank == 1 && plan->length == 1) ||
        (plan->rank == 2 && plan->dimensions[0] == 1 &&
         plan->dimensions[1] == 1) ||
        (plan->rank == 3 && plan->dimensions[0] == 1 &&
         plan->dimensions[1] == 1 && plan->dimensions[2] == 1);
    if (unit_complex) {
        if (!input || !output)
            return CUFFT_INVALID_VALUE;
        size_t input_span = plan->advanced_layout
            ? plan->input_span_bytes : plan->complex_bytes;
        size_t output_span = plan->advanced_layout
            ? plan->output_span_bytes : plan->complex_bytes;
        if (plan->embedded_complex) {
            input_span = plan->embedded_input.span_bytes;
            output_span = plan->embedded_output.span_bytes;
        }
        status = check_device_span(input, input_span);
        if (status != CUFFT_SUCCESS)
            return status;
        status = check_device_span(output, output_span);
        if (status != CUFFT_SUCCESS)
            return status;
        status = validate_external_work_area_overlap(
            plan, input, input_span, output, output_span);
        if (status != CUFFT_SUCCESS)
            return status;
        const bool in_place = input == output;
        if (plan->advanced_layout && in_place)
            return CUFFT_NOT_SUPPORTED;
        if (plan->embedded_complex && in_place && plan->batch > 1 &&
            plan->embedded_input.batch_distance != plan->embedded_output.batch_distance)
            return CUFFT_NOT_SUPPORTED;
        if (!in_place && ranges_overlap(input, input_span,
                                        output, output_span))
            return CUFFT_INVALID_VALUE;
        if (in_place)
            return CUFFT_SUCCESS;
        if (!plan->advanced_layout && !plan->embedded_complex)
            return queue_copy((CUdeviceptr)(uintptr_t)output,
                              (CUdeviceptr)(uintptr_t)input,
                              plan->complex_bytes, plan->stream);
        const CUdeviceptr input_address = (CUdeviceptr)(uintptr_t)input;
        const CUdeviceptr output_address = (CUdeviceptr)(uintptr_t)output;
        const uint64_t input_distance = plan->embedded_complex
            ? plan->embedded_input.batch_distance : (uint64_t)plan->input_distance;
        const uint64_t output_distance = plan->embedded_complex
            ? plan->embedded_output.batch_distance : (uint64_t)plan->output_distance;
        for (int batch = 0; batch < plan->batch; ++batch) {
            status = queue_copy(
                output_address + (CUdeviceptr)batch *
                    output_distance * plan->complex_element_bytes,
                input_address + (CUdeviceptr)batch *
                    input_distance * plan->complex_element_bytes,
                plan->complex_element_bytes, plan->stream);
            if (status != CUFFT_SUCCESS)
                return status;
        }
        return CUFFT_SUCCESS;
    }
    if (plan->rank >= 2)
        return execute_complex_nd(plan, input, output, direction);
    if (plan->advanced_layout && input == output)
        return CUFFT_NOT_SUPPORTED;
    const size_t input_span = plan->advanced_layout
        ? plan->input_span_bytes : plan->complex_bytes;
    const size_t output_span = plan->advanced_layout
        ? plan->output_span_bytes : plan->complex_bytes;
    status = check_device_span(input, input_span);
    if (status != CUFFT_SUCCESS)
        return status;
    status = check_device_span(output, output_span);
    if (status != CUFFT_SUCCESS)
        return status;
    status = validate_external_work_area_overlap(
        plan, input, input_span, output, output_span);
    if (status != CUFFT_SUCCESS)
        return status;

    const bool in_place = input == output;
    if (!in_place && ranges_overlap(input, input_span, output, output_span))
        return CUFFT_INVALID_VALUE;

    CUdeviceptr input_address = (CUdeviceptr)(uintptr_t)input;
    CUdeviceptr output_address = (CUdeviceptr)(uintptr_t)output;
    const uint32_t inverse = direction == CUFFT_INVERSE ? 1u : 0u;
    const bool power_of_two = (((uint32_t)plan->length &
                                ((uint32_t)plan->length - 1u)) == 0);

    if (plan->advanced_layout) {
        status = copy_layout_to_dense(plan, plan->scratch[0], input_address,
                                      plan->length, plan->input_stride,
                                      plan->input_distance,
                                      plan->complex_element_bytes);
        if (status != CUFFT_SUCCESS)
            return status;
        CUdeviceptr result = 0;
        status = transform_full_spectrum(plan, inverse, &result);
        if (status != CUFFT_SUCCESS)
            return status;
        return copy_dense_to_layout(plan, output_address, result, plan->length,
                                    plan->output_stride,
                                    plan->output_distance,
                                    plan->complex_element_bytes);
    }

    if (!power_of_two) {
        CUdeviceptr destination = in_place ? plan->scratch[0] : output_address;
        status = launch_dft(plan, input_address, destination, inverse);
        if (status == CUFFT_SUCCESS && in_place)
            status = queue_copy(output_address, destination,
                                plan->complex_bytes, plan->stream);
        return status;
    }

    status = launch_bit_reverse(plan, input_address, plan->scratch[0]);
    if (status != CUFFT_SUCCESS)
        return status;
    CUdeviceptr source = plan->scratch[0];
    uint32_t stages = 0;
    for (uint32_t value = (uint32_t)plan->length; value > 1u; value >>= 1u)
        ++stages;
    for (uint32_t stage = 1; stage <= stages; ++stage) {
        const bool last = stage == stages;
        CUdeviceptr destination = last && !in_place
            ? output_address
            : (source == plan->scratch[0] ? plan->scratch[1]
                                           : plan->scratch[0]);
        status = launch_radix_stage(plan, source, destination, stage, inverse);
        if (status != CUFFT_SUCCESS)
            return status;
        source = destination;
    }
    if (stages == 0)
        source = plan->scratch[0];
    return (in_place || stages == 0)
        ? queue_copy(output_address, source, plan->complex_bytes, plan->stream)
        : CUFFT_SUCCESS;
}

cufftResult CUFFTAPI cufftExecC2C(cufftHandle id,
                                 cufftComplex *input,
                                 cufftComplex *output,
                                 int direction)
{
    return execute_complex(id, input, output, direction, CUFFT_C2C);
}

cufftResult CUFFTAPI cufftExecZ2Z(cufftHandle id,
                                 cufftDoubleComplex *input,
                                 cufftDoubleComplex *output,
                                 int direction)
{
    return execute_complex(id, input, output, direction, CUFFT_Z2Z);
}

static cufftResult execute_real_to_complex_2d(struct nvk_cufft_plan *plan,
                                              void *input,
                                              void *output)
{
    cufftResult status = validate_work_area(plan);
    if (status != CUFFT_SUCCESS)
        return status;
    const int nx = plan->dimensions[0];
    const int ny = plan->dimensions[1];
    const int matrices = plan->batch;
    const int rows = nx * matrices;
    const int columns = ny * matrices;
    const size_t half = (size_t)ny / 2u + 1u;
    const size_t packed_row_bytes = half * plan->complex_element_bytes;
    const size_t padded_row_bytes = 2u * half * plan->real_element_bytes;
    const size_t packed_bytes = (size_t)rows * packed_row_bytes;
    const bool in_place = input == output;
    if (in_place && plan->rank2_explicit_layout)
        return CUFFT_NOT_SUPPORTED;
    const size_t input_span = in_place ? packed_bytes : plan->real_bytes;
    const size_t output_span = in_place ? packed_bytes : plan->output_span_bytes;
    status = check_device_span(input, input_span);
    if (status != CUFFT_SUCCESS)
        return status;
    status = check_device_span(output, output_span);
    if (status != CUFFT_SUCCESS)
        return status;
    status = validate_external_work_area_overlap(
        plan, input, input_span, output, output_span);
    if (status != CUFFT_SUCCESS)
        return status;
    if (!in_place && ranges_overlap(input, input_span, output, output_span))
        return CUFFT_INVALID_VALUE;

    const int saved_length = plan->length;
    const int saved_batch = plan->batch;
    CUdeviceptr input_address = (CUdeviceptr)(uintptr_t)input;
    CUdeviceptr output_address = (CUdeviceptr)(uintptr_t)output;
    if (in_place) {
        for (int row = 0; row < rows; ++row) {
            CUdeviceptr source_row = input_address +
                (CUdeviceptr)row * padded_row_bytes;
            CUdeviceptr dense_row = plan->real_scratch +
                (CUdeviceptr)row * (CUdeviceptr)ny *
                    plan->real_element_bytes;
            status = queue_copy(dense_row, source_row,
                (size_t)ny * plan->real_element_bytes, plan->stream);
            if (status != CUFFT_SUCCESS)
                goto cleanup;
        }
    } else {
        status = queue_copy(plan->real_scratch, input_address,
                            plan->real_bytes, plan->stream);
        if (status != CUFFT_SUCCESS)
            goto cleanup;
    }

    /* Expand all real elements into a dense full-complex matrix, then use the
     * same two separable FFT passes as rank-2 C2C/Z2Z. */
    plan->length = nx;
    plan->batch = columns;
    status = launch_expand_real(plan, plan->real_scratch, plan->scratch[0]);
    if (status != CUFFT_SUCCESS)
        goto cleanup;
    plan->batch = matrices;
    CUdeviceptr full_spectrum = 0;
    status = transform_2d_dense(plan, 0u, &full_spectrum);
    if (status != CUFFT_SUCCESS)
        goto cleanup;

    plan->length = ny;
    plan->batch = rows;
    if (in_place) {
        status = launch_pack_hermitian(plan, full_spectrum, plan->scratch[1]);
        if (status != CUFFT_SUCCESS)
            goto cleanup;
        for (int row = 0; row < rows; ++row) {
            CUdeviceptr source_row = plan->scratch[1] +
                (CUdeviceptr)row * packed_row_bytes;
            CUdeviceptr destination_row = output_address +
                (CUdeviceptr)row * padded_row_bytes;
            status = queue_copy(destination_row, source_row,
                                packed_row_bytes, plan->stream);
            if (status != CUFFT_SUCCESS)
                goto cleanup;
        }
    } else {
        status = launch_pack_hermitian(plan, full_spectrum, output_address);
    }

cleanup:
    plan->length = saved_length;
    plan->batch = saved_batch;
    return status;
}

static cufftResult prepare_rank3_real_buffers(
    const struct nvk_cufft_plan *plan, const void *real, const void *packed,
    size_t packed_bytes, bool *padded_real)
{
    const bool in_place = real == packed;
    if (in_place && plan->rank3_layout == NVK_CUFFT_RANK3_COMPACT)
        return CUFFT_NOT_SUPPORTED;
    if (in_place && (uintptr_t)real % plan->complex_element_bytes != 0)
        return CUFFT_INVALID_VALUE;
    *padded_real = in_place ||
        plan->rank3_layout == NVK_CUFFT_RANK3_PADDED_REAL;
    const size_t depth = (size_t)plan->dimensions[2];
    const size_t padding = (2u - depth % 2u) * plan->real_element_bytes;
    /* Row padding between signals participates in the pitch, but the last
     * real row needs only its signal values. The packed side uses every bin. */
    const size_t real_bytes = *padded_real
        ? packed_bytes - padding : plan->real_bytes;
    cufftResult status = check_device_span(real, real_bytes);
    if (status != CUFFT_SUCCESS)
        return status;
    status = check_device_span(packed, packed_bytes);
    if (status != CUFFT_SUCCESS)
        return status;
    if (!in_place && ranges_overlap(real, real_bytes, packed, packed_bytes))
        return CUFFT_INVALID_VALUE;
    return validate_external_work_area_overlap(
        plan, real, real_bytes, packed, packed_bytes);
}

static cufftResult execute_real_to_complex_3d(struct nvk_cufft_plan *plan,
                                             void *input,
                                             void *output)
{
    bool padded_real;
    cufftResult status = prepare_rank3_real_buffers(
        plan, input, output, plan->output_span_bytes, &padded_real);
    if (status != CUFFT_SUCCESS)
        return status;

    const int x = plan->dimensions[0];
    const int y = plan->dimensions[1];
    const int z = plan->dimensions[2];
    const int saved_length = plan->length;
    const int saved_batch = plan->batch;
    const size_t rows = (size_t)x * (size_t)y * (size_t)saved_batch;
    const CUdeviceptr input_address = (CUdeviceptr)(uintptr_t)input;
    status = padded_real
        ? copy_padded_real_rows(plan, input_address, (size_t)z, rows, false)
        : queue_copy(plan->real_scratch, input_address,
                     plan->real_bytes, plan->stream);
    if (status != CUFFT_SUCCESS)
        goto cleanup;

    plan->length = x;
    plan->batch = (int)((uint64_t)(unsigned int)y *
                        (uint64_t)(unsigned int)z *
                        (uint64_t)(unsigned int)saved_batch);
    status = launch_expand_real(plan, plan->real_scratch, plan->scratch[0]);
    if (status != CUFFT_SUCCESS)
        goto cleanup;

    plan->length = saved_length;
    plan->batch = saved_batch;
    CUdeviceptr full_spectrum = 0;
    status = transform_3d_dense(plan, 0u, &full_spectrum);
    if (status != CUFFT_SUCCESS)
        goto cleanup;

    plan->length = z;
    plan->batch = (int)rows;
    status = launch_pack_hermitian(
        plan, full_spectrum, (CUdeviceptr)(uintptr_t)output);

cleanup:
    plan->length = saved_length;
    plan->batch = saved_batch;
    return status;
}

static cufftResult execute_real_to_complex(cufftHandle id,
                                           void *input,
                                           void *output,
                                           cufftType expected_type)
{
    struct nvk_cufft_plan *plan = NULL;
    cufftResult status = validate_plan(id, &plan);
    if (status != CUFFT_SUCCESS)
        return status;
    if (plan->type != expected_type)
        return CUFFT_INVALID_TYPE;
    if (!input || !output)
        return CUFFT_INVALID_VALUE;
    status = validate_work_area(plan);
    if (status != CUFFT_SUCCESS)
        return status;
    if (plan->rank == 3)
        return execute_real_to_complex_3d(plan, input, output);
    if (plan->rank == 2)
        return execute_real_to_complex_2d(plan, input, output);

    const size_t half = (size_t)plan->length / 2u + 1u;
    const size_t output_bytes = half * (size_t)plan->batch *
                                plan->complex_element_bytes;
    const size_t padded_real_bytes = half * 2u * (size_t)plan->batch *
                                     plan->real_element_bytes;
    const bool in_place = (const void *)input == (const void *)output;
    if (plan->advanced_layout && in_place)
        return CUFFT_NOT_SUPPORTED;
    const size_t input_span = plan->advanced_layout
        ? plan->input_span_bytes
        : (in_place ? padded_real_bytes : plan->real_bytes);
    const size_t output_span = plan->advanced_layout
        ? plan->output_span_bytes : output_bytes;
    status = check_device_span(input, input_span);
    if (status != CUFFT_SUCCESS)
        return status;
    status = check_device_span(output, output_span);
    if (status != CUFFT_SUCCESS)
        return status;
    status = validate_external_work_area_overlap(
        plan, input, input_span, output, output_span);
    if (status != CUFFT_SUCCESS)
        return status;
    if (!in_place && ranges_overlap(input, input_span,
                                    output, output_span))
        return CUFFT_INVALID_VALUE;

    CUdeviceptr real_input = (CUdeviceptr)(uintptr_t)input;
    if (plan->advanced_layout) {
        status = copy_layout_to_dense(plan, plan->real_scratch, real_input,
                                      plan->length, plan->input_stride,
                                      plan->input_distance,
                                      plan->real_element_bytes);
        if (status != CUFFT_SUCCESS)
            return status;
        real_input = plan->real_scratch;
    } else if (in_place) {
        status = copy_padded_real_rows(plan, real_input, (size_t)plan->length,
                                       (size_t)plan->batch, false);
        if (status != CUFFT_SUCCESS)
            return status;
        real_input = plan->real_scratch;
    }

    status = launch_expand_real(plan, real_input, plan->scratch[0]);
    if (status != CUFFT_SUCCESS)
        return status;
    CUdeviceptr full_spectrum = 0;
    status = transform_full_spectrum(plan, 0u, &full_spectrum);
    if (status != CUFFT_SUCCESS)
        return status;
    if (!plan->advanced_layout)
        return launch_pack_hermitian(plan, full_spectrum,
                                     (CUdeviceptr)(uintptr_t)output);
    CUdeviceptr packed = full_spectrum == plan->scratch[0]
        ? plan->scratch[1] : plan->scratch[0];
    status = launch_pack_hermitian(plan, full_spectrum, packed);
    if (status != CUFFT_SUCCESS)
        return status;
    return copy_dense_to_layout(plan, (CUdeviceptr)(uintptr_t)output, packed,
                                (int)half, plan->output_stride,
                                plan->output_distance,
                                plan->complex_element_bytes);
}

cufftResult CUFFTAPI cufftExecR2C(cufftHandle id,
                                 cufftReal *input,
                                 cufftComplex *output)
{
    return execute_real_to_complex(id, input, output, CUFFT_R2C);
}

cufftResult CUFFTAPI cufftExecD2Z(cufftHandle id,
                                 cufftDoubleReal *input,
                                 cufftDoubleComplex *output)
{
    return execute_real_to_complex(id, input, output, CUFFT_D2Z);
}

static cufftResult execute_complex_to_real_2d(struct nvk_cufft_plan *plan,
                                              void *input,
                                              void *output)
{
    cufftResult status = validate_work_area(plan);
    if (status != CUFFT_SUCCESS)
        return status;
    const int nx = plan->dimensions[0];
    const int ny = plan->dimensions[1];
    const int matrices = plan->batch;
    const int rows = nx * matrices;
    const int columns = ny * matrices;
    const size_t half = (size_t)ny / 2u + 1u;
    const size_t packed_row_bytes = half * plan->complex_element_bytes;
    const size_t padded_row_bytes = 2u * half * plan->real_element_bytes;
    const size_t packed_bytes = (size_t)rows * packed_row_bytes;
    const bool in_place = input == output;
    if (in_place && plan->rank2_explicit_layout)
        return CUFFT_NOT_SUPPORTED;
    const size_t input_span = packed_bytes;
    const size_t output_span = in_place ? packed_bytes : plan->real_bytes;
    status = check_device_span(input, input_span);
    if (status != CUFFT_SUCCESS)
        return status;
    status = check_device_span(output, output_span);
    if (status != CUFFT_SUCCESS)
        return status;
    status = validate_external_work_area_overlap(
        plan, input, input_span, output, output_span);
    if (status != CUFFT_SUCCESS)
        return status;
    if (!in_place && ranges_overlap(input, input_span, output, output_span))
        return CUFFT_INVALID_VALUE;

    const int saved_length = plan->length;
    const int saved_batch = plan->batch;
    CUdeviceptr input_address = (CUdeviceptr)(uintptr_t)input;
    CUdeviceptr output_address = (CUdeviceptr)(uintptr_t)output;
    const size_t full_row_bytes = (size_t)ny * plan->complex_element_bytes;
    const size_t low_row_bytes = half * plan->complex_element_bytes;
    const size_t high_row_bytes = ((size_t)ny - half) *
                                  plan->complex_element_bytes;

    /* The packed 2-D Hermitian rule mirrors both axes for negative ky:
     * X[kx,ky] = conj(X[-kx, ny-ky]). Reorder rows by -kx, apply the existing
     * one-dimensional expansion, then splice its negative-ky halves together
     * with the original positive-ky rows. */
    for (int row = 0; row < rows; ++row) {
        const int matrix = row / nx;
        const int kx = row % nx;
        const int mirrored_kx = (nx - kx) % nx;
        const int mirrored_row = matrix * nx + mirrored_kx;
        const CUdeviceptr source_row = input_address +
            (CUdeviceptr)mirrored_row *
                (in_place ? padded_row_bytes : packed_row_bytes);
        const CUdeviceptr gathered_row = plan->scratch[2] +
            (CUdeviceptr)row * packed_row_bytes;
        status = queue_copy(gathered_row, source_row, packed_row_bytes,
                            plan->stream);
        if (status != CUFFT_SUCCESS)
            goto cleanup;
    }

    plan->length = ny;
    plan->batch = rows;
    status = launch_expand_hermitian(plan, plan->scratch[2], plan->scratch[1]);
    if (status != CUFFT_SUCCESS)
        goto cleanup;
    for (int row = 0; row < rows; ++row) {
        const CUdeviceptr original_row = input_address +
            (CUdeviceptr)row *
                (in_place ? padded_row_bytes : packed_row_bytes);
        const CUdeviceptr full_row = plan->scratch[0] +
            (CUdeviceptr)row * full_row_bytes;
        status = queue_copy(full_row, original_row, low_row_bytes,
                            plan->stream);
        if (status != CUFFT_SUCCESS)
            goto cleanup;
        if (high_row_bytes != 0) {
            const CUdeviceptr expanded_row = plan->scratch[1] +
                (CUdeviceptr)row * full_row_bytes;
            status = queue_copy(full_row + low_row_bytes,
                                expanded_row + low_row_bytes,
                                high_row_bytes, plan->stream);
            if (status != CUFFT_SUCCESS)
                goto cleanup;
        }
    }

    plan->length = nx;
    plan->batch = matrices;
    CUdeviceptr full_spectrum = 0;
    status = transform_2d_dense(plan, 1u, &full_spectrum);
    if (status != CUFFT_SUCCESS)
        goto cleanup;
    plan->length = nx;
    plan->batch = columns;
    status = launch_extract_real(plan, full_spectrum, plan->real_scratch);
    if (status != CUFFT_SUCCESS)
        goto cleanup;
    if (in_place) {
        for (int row = 0; row < rows; ++row) {
            const CUdeviceptr dense_row = plan->real_scratch +
                (CUdeviceptr)row * (CUdeviceptr)ny *
                    plan->real_element_bytes;
            const CUdeviceptr padded_row = output_address +
                (CUdeviceptr)row * padded_row_bytes;
            status = queue_copy(padded_row, dense_row,
                                (size_t)ny * plan->real_element_bytes,
                                plan->stream);
            if (status != CUFFT_SUCCESS)
                goto cleanup;
        }
    } else {
        status = queue_copy(output_address, plan->real_scratch,
                            plan->real_bytes, plan->stream);
    }

cleanup:
    plan->length = saved_length;
    plan->batch = saved_batch;
    return status;
}

static cufftResult execute_complex_to_real_3d(struct nvk_cufft_plan *plan,
                                             void *input,
                                             void *output)
{
    bool padded_real;
    cufftResult status = prepare_rank3_real_buffers(
        plan, output, input, plan->input_span_bytes, &padded_real);
    if (status != CUFFT_SUCCESS)
        return status;

    const int x = plan->dimensions[0];
    const int y = plan->dimensions[1];
    const int z = plan->dimensions[2];
    const int saved_length = plan->length;
    const int saved_batch = plan->batch;
    status = launch_expand_hermitian3d(
        plan, (CUdeviceptr)(uintptr_t)input, plan->scratch[0]);
    if (status != CUFFT_SUCCESS)
        goto cleanup;

    CUdeviceptr full_spectrum = 0;
    status = transform_3d_dense(plan, 1u, &full_spectrum);
    if (status != CUFFT_SUCCESS)
        goto cleanup;

    plan->length = x;
    plan->batch = (int)((uint64_t)(unsigned int)y *
                        (uint64_t)(unsigned int)z *
                        (uint64_t)(unsigned int)saved_batch);
    status = launch_extract_real(plan, full_spectrum, plan->real_scratch);
    if (status != CUFFT_SUCCESS)
        goto cleanup;
    const CUdeviceptr output_address = (CUdeviceptr)(uintptr_t)output;
    const size_t rows = (size_t)x * (size_t)y * (size_t)saved_batch;
    status = padded_real
        ? copy_padded_real_rows(plan, output_address, (size_t)z, rows, true)
        : queue_copy(output_address, plan->real_scratch,
                     plan->real_bytes, plan->stream);

cleanup:
    plan->length = saved_length;
    plan->batch = saved_batch;
    return status;
}

static cufftResult execute_complex_to_real(cufftHandle id,
                                           void *input,
                                           void *output,
                                           cufftType expected_type)
{
    struct nvk_cufft_plan *plan = NULL;
    cufftResult status = validate_plan(id, &plan);
    if (status != CUFFT_SUCCESS)
        return status;
    if (plan->type != expected_type)
        return CUFFT_INVALID_TYPE;
    if (!input || !output)
        return CUFFT_INVALID_VALUE;
    status = validate_work_area(plan);
    if (status != CUFFT_SUCCESS)
        return status;
    if (plan->rank == 3)
        return execute_complex_to_real_3d(plan, input, output);
    if (plan->rank == 2)
        return execute_complex_to_real_2d(plan, input, output);

    const size_t half = (size_t)plan->length / 2u + 1u;
    const size_t input_bytes = half * (size_t)plan->batch *
                               plan->complex_element_bytes;
    const size_t padded_real_bytes = half * 2u * (size_t)plan->batch *
                                     plan->real_element_bytes;
    const bool in_place = (const void *)input == (const void *)output;
    if (plan->advanced_layout && in_place)
        return CUFFT_NOT_SUPPORTED;
    const size_t input_span = plan->advanced_layout
        ? plan->input_span_bytes : input_bytes;
    const size_t output_span = plan->advanced_layout
        ? plan->output_span_bytes
        : (in_place ? padded_real_bytes : plan->real_bytes);
    status = check_device_span(input, input_span);
    if (status != CUFFT_SUCCESS)
        return status;
    status = check_device_span(output, output_span);
    if (status != CUFFT_SUCCESS)
        return status;
    status = validate_external_work_area_overlap(
        plan, input, input_span, output, output_span);
    if (status != CUFFT_SUCCESS)
        return status;
    if (!in_place && ranges_overlap(input, input_span, output, output_span))
        return CUFFT_INVALID_VALUE;

    CUdeviceptr complex_input = (CUdeviceptr)(uintptr_t)input;
    if (plan->advanced_layout) {
        status = copy_layout_to_dense(plan, plan->scratch[1], complex_input,
                                      (int)half, plan->input_stride,
                                      plan->input_distance,
                                      plan->complex_element_bytes);
        if (status != CUFFT_SUCCESS)
            return status;
        complex_input = plan->scratch[1];
    }
    status = launch_expand_hermitian(plan,
        complex_input, plan->scratch[0]);
    if (status != CUFFT_SUCCESS)
        return status;
    CUdeviceptr full_spectrum = 0;
    status = transform_full_spectrum(plan, 1u, &full_spectrum);
    if (status != CUFFT_SUCCESS)
        return status;
    CUdeviceptr real_output = (in_place || plan->advanced_layout)
        ? plan->real_scratch
        : (CUdeviceptr)(uintptr_t)output;
    status = launch_extract_real(plan, full_spectrum, real_output);
    if (status != CUFFT_SUCCESS)
        return status;
    if (plan->advanced_layout)
        return copy_dense_to_layout(plan, (CUdeviceptr)(uintptr_t)output,
                                    real_output, plan->length,
                                    plan->output_stride, plan->output_distance,
                                    plan->real_element_bytes);
    return in_place ? copy_padded_real_rows(
                          plan, (CUdeviceptr)(uintptr_t)output,
                          (size_t)plan->length, (size_t)plan->batch, true)
                    : CUFFT_SUCCESS;
}

cufftResult CUFFTAPI cufftExecC2R(cufftHandle id,
                                 cufftComplex *input,
                                 cufftReal *output)
{
    return execute_complex_to_real(id, input, output, CUFFT_C2R);
}

cufftResult CUFFTAPI cufftExecZ2D(cufftHandle id,
                                 cufftDoubleComplex *input,
                                 cufftDoubleReal *output)
{
    return execute_complex_to_real(id, input, output, CUFFT_Z2D);
}

cufftResult CUFFTAPI cufftDestroy(cufftHandle id)
{
    struct nvk_cufft_plan *plan = NULL;
    cufftResult status = validate_plan_record(id, &plan);
    if (status != CUFFT_SUCCESS)
        return status;

    if (!plan->configured) {
        struct nvk_cufft_plan **empty_link = &g_plans;
        while (*empty_link && *empty_link != plan)
            empty_link = &(*empty_link)->next;
        if (*empty_link)
            *empty_link = plan->next;
        free(plan);
        return CUFFT_SUCCESS;
    }
    CUresult sync_result = plan->stream
        ? cuStreamSynchronize((CUstream)plan->stream)
        : cuCtxSynchronize();
    cufftResult sync_status = map_driver_error(sync_result);
    if (sync_result != CUDA_SUCCESS && cuCtxSynchronize() != CUDA_SUCCESS)
        return sync_status;

    struct nvk_cufft_plan **link = &g_plans;
    while (*link && *link != plan)
        link = &(*link)->next;
    if (*link)
        *link = plan->next;
    release_plan_resources(plan);
    free(plan);
    return sync_status;
}

cufftResult CUFFTAPI cufftGetVersion(int *version)
{
    if (!version)
        return CUFFT_INVALID_VALUE;
    *version = CUFFT_VERSION;
    return CUFFT_SUCCESS;
}

cufftResult CUFFTAPI cufftGetProperty(libraryPropertyType type, int *value)
{
    if (!value)
        return CUFFT_INVALID_VALUE;
    switch (type) {
    case MAJOR_VERSION:
        *value = CUFFT_VER_MAJOR;
        return CUFFT_SUCCESS;
    case MINOR_VERSION:
        *value = CUFFT_VER_MINOR;
        return CUFFT_SUCCESS;
    case PATCH_LEVEL:
        *value = CUFFT_VER_PATCH;
        return CUFFT_SUCCESS;
    default:
        return CUFFT_INVALID_TYPE;
    }
}

#undef cufftPlan1d
#undef cufftPlan2d
#undef cufftPlan3d
#undef cufftCreate
#undef cufftPlanMany
#undef cufftMakePlanMany
#undef cufftMakePlanMany64
#undef cufftGetSizeMany
#undef cufftGetSizeMany64
#undef cufftSetAutoAllocation
#undef cufftGetSize
#undef cufftSetWorkArea
#undef cufftSetStream
#undef cufftDestroy
#undef cufftExecC2C
#undef cufftExecR2C
#undef cufftExecC2R
#undef cufftExecZ2Z
#undef cufftExecD2Z
#undef cufftExecZ2D
#undef cufftXtMakePlanMany
#undef cufftXtExec

/* Internal calls above are renamed to *_impl, so a plain mutex protects the
 * entire public operation, including plan lifetime and context-cache updates,
 * without making nested public wrappers recursively acquire it. */
#define CUFFT_LOCKED_API(name, implementation, parameters, arguments) \
    cufftResult CUFFTAPI name parameters \
    { \
        if (pthread_mutex_lock(&g_cufft_api_mutex) != 0) \
            return CUFFT_INTERNAL_ERROR; \
        cufftResult result = implementation arguments; \
        if (pthread_mutex_unlock(&g_cufft_api_mutex) != 0) \
            return CUFFT_INTERNAL_ERROR; \
        return result; \
    }

CUFFT_LOCKED_API(cufftPlan1d, nvk_cufft_plan1d_impl,
                 (cufftHandle *plan_out, int nx, cufftType type, int batch),
                 (plan_out, nx, type, batch))
CUFFT_LOCKED_API(cufftCreate, nvk_cufft_create_impl,
                 (cufftHandle *plan_out), (plan_out))
CUFFT_LOCKED_API(cufftPlan2d, nvk_cufft_plan2d_impl,
                 (cufftHandle *plan_out, int nx, int ny, cufftType type),
                 (plan_out, nx, ny, type))
CUFFT_LOCKED_API(cufftPlan3d, nvk_cufft_plan3d_impl,
                 (cufftHandle *plan_out, int nx, int ny, int nz,
                  cufftType type),
                 (plan_out, nx, ny, nz, type))
cufftResult CUFFTAPI cufftMakePlan3d(cufftHandle id, int nx, int ny, int nz,
                                     cufftType type, size_t *work_size)
{
    int dimensions[3] = {nx, ny, nz};
    return cufftMakePlanMany(id, 3, dimensions, NULL, 1, 1, NULL, 1, 1,
                             type, 1, work_size);
}

cufftResult CUFFTAPI cufftGetSize3d(cufftHandle id, int nx, int ny, int nz,
                                    cufftType type, size_t *work_size)
{
    int dimensions[3] = {nx, ny, nz};
    return cufftGetSizeMany(id, 3, dimensions, NULL, 1, 1, NULL, 1, 1,
                            type, 1, work_size);
}

CUFFT_LOCKED_API(cufftPlanMany, nvk_cufft_plan_many_impl,
                 (cufftHandle *plan_out, int rank, int *n, int *inembed,
                  int istride, int idist, int *onembed, int ostride,
                  int odist, cufftType type, int batch),
                 (plan_out, rank, n, inembed, istride, idist, onembed,
                  ostride, odist, type, batch))
CUFFT_LOCKED_API(cufftMakePlanMany, nvk_cufft_make_plan_many_impl,
                 (cufftHandle id, int rank, int *n, int *inembed,
                  int istride, int idist, int *onembed, int ostride,
                  int odist, cufftType type, int batch, size_t *work_size),
                 (id, rank, n, inembed, istride, idist, onembed, ostride,
                  odist, type, batch, work_size))
CUFFT_LOCKED_API(cufftMakePlanMany64, nvk_cufft_make_plan_many64_impl,
                 (cufftHandle id, int rank, long long int *n,
                  long long int *inembed, long long int istride,
                  long long int idist, long long int *onembed,
                  long long int ostride, long long int odist,
                  cufftType type, long long int batch, size_t *work_size),
                 (id, rank, n, inembed, istride, idist, onembed, ostride,
                  odist, type, batch, work_size))
CUFFT_LOCKED_API(cufftGetSizeMany, nvk_cufft_get_size_many_impl,
                 (cufftHandle id, int rank, int *n, int *inembed,
                  int istride, int idist, int *onembed, int ostride,
                  int odist, cufftType type, int batch, size_t *work_size),
                 (id, rank, n, inembed, istride, idist, onembed, ostride,
                  odist, type, batch, work_size))
CUFFT_LOCKED_API(cufftGetSizeMany64, nvk_cufft_get_size_many64_impl,
                 (cufftHandle id, int rank, long long int *n,
                  long long int *inembed, long long int istride,
                  long long int idist, long long int *onembed,
                  long long int ostride, long long int odist,
                  cufftType type, long long int batch, size_t *work_size),
                 (id, rank, n, inembed, istride, idist, onembed, ostride,
                  odist, type, batch, work_size))
CUFFT_LOCKED_API(cufftXtMakePlanMany, nvk_cufft_xt_make_plan_many_impl,
                 (cufftHandle id, int rank, long long int *n,
                  long long int *inembed, long long int istride,
                  long long int idist, cudaDataType input_type,
                  long long int *onembed, long long int ostride,
                  long long int odist, cudaDataType output_type,
                  long long int batch, size_t *work_size,
                  cudaDataType execution_type),
                 (id, rank, n, inembed, istride, idist, input_type, onembed,
                  ostride, odist, output_type, batch, work_size,
                  execution_type))
CUFFT_LOCKED_API(cufftXtExec, nvk_cufft_xt_exec_impl,
                 (cufftHandle id, void *input, void *output, int direction),
                 (id, input, output, direction))
CUFFT_LOCKED_API(cufftSetAutoAllocation, nvk_cufft_set_auto_allocation_impl,
                 (cufftHandle id, int auto_allocate), (id, auto_allocate))
CUFFT_LOCKED_API(cufftSetWorkArea, nvk_cufft_set_work_area_impl,
                 (cufftHandle id, void *work_area), (id, work_area))
CUFFT_LOCKED_API(cufftGetSize, nvk_cufft_get_size_impl,
                 (cufftHandle id, size_t *work_size), (id, work_size))
CUFFT_LOCKED_API(cufftSetStream, nvk_cufft_set_stream_impl,
                 (cufftHandle id, cudaStream_t stream), (id, stream))
CUFFT_LOCKED_API(cufftExecC2C, nvk_cufft_exec_c2c_impl,
                 (cufftHandle id, cufftComplex *input,
                  cufftComplex *output, int direction),
                 (id, input, output, direction))
CUFFT_LOCKED_API(cufftExecR2C, nvk_cufft_exec_r2c_impl,
                 (cufftHandle id, cufftReal *input, cufftComplex *output),
                 (id, input, output))
CUFFT_LOCKED_API(cufftExecC2R, nvk_cufft_exec_c2r_impl,
                 (cufftHandle id, cufftComplex *input, cufftReal *output),
                 (id, input, output))
CUFFT_LOCKED_API(cufftExecZ2Z, nvk_cufft_exec_z2z_impl,
                 (cufftHandle id, cufftDoubleComplex *input,
                  cufftDoubleComplex *output, int direction),
                 (id, input, output, direction))
CUFFT_LOCKED_API(cufftExecD2Z, nvk_cufft_exec_d2z_impl,
                 (cufftHandle id, cufftDoubleReal *input,
                  cufftDoubleComplex *output),
                 (id, input, output))
CUFFT_LOCKED_API(cufftExecZ2D, nvk_cufft_exec_z2d_impl,
                 (cufftHandle id, cufftDoubleComplex *input,
                  cufftDoubleReal *output),
                 (id, input, output))
CUFFT_LOCKED_API(cufftDestroy, nvk_cufft_destroy_impl,
                 (cufftHandle id), (id))

#undef CUFFT_LOCKED_API
